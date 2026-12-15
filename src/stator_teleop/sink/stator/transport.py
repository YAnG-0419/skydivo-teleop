"""gRPC client transport, lease management, discovery, and time-sync helpers for StatorControlSink."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
import logging
import math
import re
import threading
from typing import Any, Literal

from stator.client import RobotClient
from stator.core.acquisition import AcquisitionServiceInfo
from stator.core.control import StopResult, ToolCallResult
from stator.core.errors import (
    StatorLeaseError,
    StatorTimeoutUnknownError,
    StatorTransportError,
)
from stator.core.faults import Fault, FaultId
from stator.core.tls import TlsConfig
from stator_teleop.core import (
    AcquireMode,
    AcquisitionStateEvent,
    ActiveFault,
    ArmControlSpace,
    ArmSide,
    EmbodimentProfile,
    FaultSeverity,
    TlsSettings,
    profile_from_embodiment_spec,
)

logger = logging.getLogger(__name__)

_TRANSPORT_GRPC_CODES: frozenset[str] = frozenset({"UNAVAILABLE", "DEADLINE_EXCEEDED"})
_UNSAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")
DEFAULT_TIME_SYNC_INTERVAL_S: float = 15.0
DEFAULT_TIME_SYNC_INITIAL_SAMPLES: int = 3


def serialize_clock_quality(quality: Any) -> dict[str, Any] | None:
    if quality is None:
        return None
    server_wall_ns = getattr(quality, "server_wall_ns", None)
    return {
        "source": str(getattr(quality, "source", "unknown")),
        "synchronized": bool(getattr(quality, "synchronized", False)),
        "server_wall_ns": (int(server_wall_ns) if server_wall_ns is not None else None),
        "estimated_error_ns": int(getattr(quality, "estimated_error_ns", 0)),
        "host_boot_id": str(getattr(quality, "host_boot_id", "")),
    }


def sanitize_producer_id(raw: str | None) -> str:
    cleaned = _UNSAFE_SEGMENT_RE.sub("_", (raw or "").strip())
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = cleaned.strip(".")
    return cleaned or "stator_teleop"


def _resolve_tls_config(tls: TlsConfig | TlsSettings | None) -> TlsConfig | None:
    if tls is None:
        return None
    if isinstance(tls, TlsConfig):
        return tls
    if isinstance(tls, TlsSettings):
        return TlsConfig(
            ca_cert_path=(
                str(tls.ca_cert_path) if tls.ca_cert_path is not None else None
            ),
            cert_path=str(tls.cert_path) if tls.cert_path is not None else None,
            key_path=str(tls.key_path) if tls.key_path is not None else None,
            server_name_override=tls.server_name_override,
        )
    raise TypeError(f"Unsupported tls config type: {type(tls).__name__}")


def acquisition_service_info_to_dict(info: AcquisitionServiceInfo) -> dict[str, Any]:
    return {
        "collection_modes": list(info.collection_modes),
        "min_free_bytes": int(info.min_free_bytes),
        "free_bytes": int(info.free_bytes),
        "embodiment_ready": bool(info.embodiment_ready),
        "embodiment_sha256": info.embodiment_sha256,
        "recorded_topics": list(info.recorded_topics),
    }


_PROTO_SEVERITY_MAP: dict[int, FaultSeverity] = {
    1: "info",
    2: "warn",
    3: "error",
    4: "critical",
}


def normalize_fault_severity(raw: Any) -> FaultSeverity | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return _PROTO_SEVERITY_MAP.get(raw)
    name = getattr(raw, "name", None)
    text = str(name if isinstance(name, str) else raw).strip().lower()
    if text.startswith("fault_severity_"):
        text = text.removeprefix("fault_severity_")
    if text == "warning":
        return "warn"
    if text in ("info", "warn", "error", "critical"):
        return text  # type: ignore[return-value]
    return None


def parse_active_fault(fault: Any) -> ActiveFault:
    if isinstance(fault, ActiveFault):
        return fault
    fault_id = getattr(fault, "fault_id", None)
    alarm_id = getattr(fault_id, "alarm_id", None)
    raw_sev = getattr(fault, "severity", None)
    sev = normalize_fault_severity(raw_sev)
    if isinstance(alarm_id, str) and alarm_id:
        return ActiveFault(
            alarm_id=alarm_id,
            severity=sev or "error",
            origin=str(getattr(fault, "origin", "") or ""),
            title=str(getattr(fault, "title", "") or ""),
        )
    text = str(fault).strip()
    prefix, sep, rest = text.partition(":")
    if sep:
        parsed_sev = normalize_fault_severity(prefix)
        if parsed_sev is not None and rest:
            return ActiveFault(alarm_id=rest, severity=parsed_sev)
    return ActiveFault(alarm_id=text, severity=sev or "error")


def format_fault(fault: Any) -> str:
    fault_id = getattr(fault, "fault_id", None)
    alarm_id = getattr(fault_id, "alarm_id", None)
    if isinstance(alarm_id, str) and alarm_id:
        raw_sev = getattr(fault, "severity", "")
        sev = normalize_fault_severity(raw_sev)
        sev_label = sev if sev is not None else (str(raw_sev) if raw_sev else "")
        return f"{sev_label}:{alarm_id}" if sev_label else alarm_id
    return str(fault)


def _acquisition_event_from_snapshot(snap: Any) -> AcquisitionStateEvent:
    active_acq = getattr(snap, "active_acquisition", None)
    if active_acq is None:
        return AcquisitionStateEvent(run_id=None, state="idle", episode_uuid=None)
    raw_run_id = getattr(active_acq, "run_id", "")
    run_id = str(raw_run_id).strip() or None
    raw_state = getattr(active_acq, "state", "idle")
    state = str(raw_state).strip().lower() if raw_state else "idle"
    raw_uuid = getattr(active_acq, "episode_uuid", "")
    episode_uuid = str(raw_uuid).strip() or None
    return AcquisitionStateEvent(
        run_id=run_id,
        state=state,
        episode_uuid=episode_uuid,
    )


class _AcquisitionWatchStream:
    """Thread-safe closeable iterator yielding AcquisitionStateEvent from StreamState."""

    def __init__(
        self,
        inner: Any,
        *,
        on_snapshot: Callable[[Any], None] | None = None,
    ) -> None:
        self._inner = inner
        self._on_snapshot = on_snapshot
        self._lock = threading.Lock()
        self._closed = False

    def __iter__(self) -> Iterator[AcquisitionStateEvent]:
        return self

    def __next__(self) -> AcquisitionStateEvent:
        if self._closed:
            raise StopIteration
        snap = next(self._inner)
        if self._closed:
            raise StopIteration
        if self._on_snapshot is not None:
            try:
                self._on_snapshot(snap)
            except Exception:
                pass
        return _acquisition_event_from_snapshot(snap)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            inner = self._inner
        close_fn = getattr(inner, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except ValueError:
                pass
            except Exception:
                pass

    def __enter__(self) -> _AcquisitionWatchStream:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def is_transport_error(exc: BaseException) -> bool:
    """Return True if *exc* indicates a transport disconnect rather than a robot/controller fault."""
    if isinstance(exc, StatorTransportError):
        return True
    if isinstance(exc, (StatorTimeoutUnknownError, StatorLeaseError)):
        return False
    if isinstance(exc, ConnectionError):
        return True
    code = getattr(exc, "status_code", None)
    if code is None:
        code_fn = getattr(exc, "code", None)
        if callable(code_fn):
            try:
                code = code_fn()
            except Exception:
                code = None
    code_name = getattr(code, "name", None)
    if isinstance(code_name, str) and code_name.upper() in _TRANSPORT_GRPC_CODES:
        return True
    return False


class StatorTransport:
    """Manages RobotClient connection, leases, discovery, tools, and time sync."""

    def __init__(
        self,
        *,
        target: str,
        client_id: str,
        lease_s: float,
        rpc_timeout_s: float,
        client_factory: Callable[..., Any] | None = None,
        tls: TlsConfig | TlsSettings | None = None,
        time_sync_enabled: bool = True,
        time_sync_interval_s: float = DEFAULT_TIME_SYNC_INTERVAL_S,
        time_sync_initial_samples: int = DEFAULT_TIME_SYNC_INITIAL_SAMPLES,
    ) -> None:
        self.target = target
        self.client_id = client_id
        self.lease_s = lease_s
        self.rpc_timeout_s = rpc_timeout_s
        self._client_factory = client_factory or RobotClient
        self._tls = _resolve_tls_config(tls)
        self._time_sync_enabled = bool(time_sync_enabled)
        self._time_sync_interval_s = float(time_sync_interval_s)
        self._time_sync_initial_samples = int(time_sync_initial_samples)
        self._client_lock = threading.Lock()
        self.client: Any | None = None
        self.spec: Any | None = None
        self.lease_epochs: dict[str, int] = {}
        self.auto_recording_lease: bool = False
        self._observed_recording_lease_epoch: int | None = None
        self._observed_recording_lease_client_id: str | None = None
        self._observed_acquisition_active: bool = False
        self._ignored_recording_lease_error: Exception | None = None

    def require_client(self) -> Any:
        if self.client is None:
            raise RuntimeError(
                "StatorControlSink is not connected; call connect() first"
            )
        return self.client

    @staticmethod
    def unwrap_tool_result(tool_name: str, res: ToolCallResult) -> dict[str, Any]:
        if not res.ok:
            code = f" [{res.error_code}]" if res.error_code else ""
            msg = res.error_message or "tool call failed"
            raise RuntimeError(f"{tool_name} failed{code}: {msg}")
        if isinstance(res.result, Mapping):
            return dict(res.result)
        if res.result is None:
            return {}
        return {"result": res.result}

    def observe_active_leases(
        self,
        active_leases: Mapping[str, Any] | None,
        *,
        active_acquisition: Any | None = None,
    ) -> None:
        """Cache latest observed 'recording' lease holder/epoch and active state for HANDOFF."""
        acq_active: bool | None = None
        if active_acquisition is not None:
            raw_state = (
                str(getattr(active_acquisition, "state", "idle") or "idle")
                .strip()
                .lower()
            )
            acq_active = raw_state in ("starting", "recording", "finalizing")
        with self._client_lock:
            if acq_active is not None:
                self._observed_acquisition_active = acq_active
            if isinstance(active_leases, Mapping):
                rec = active_leases.get("recording")
                if rec is None:
                    self._observed_recording_lease_epoch = None
                    self._observed_recording_lease_client_id = None
                    return
                raw_epoch = getattr(rec, "lease_epoch", None)
                raw_client = getattr(rec, "client_id", None)
                if isinstance(raw_epoch, int) and raw_epoch > 0:
                    self._observed_recording_lease_epoch = raw_epoch
                    self._observed_recording_lease_client_id = (
                        str(raw_client) if raw_client else None
                    )

    def _is_remote_acquisition_active(self, client: Any) -> bool:
        acq = getattr(client, "acquisition", None)
        get_status = getattr(acq, "get_status", None)
        if callable(get_status):
            try:
                status = get_status()
                state = (
                    str(
                        getattr(getattr(status, "summary", None), "state", "idle")
                        or "idle"
                    )
                    .strip()
                    .lower()
                )
                active = state in ("starting", "recording", "finalizing")
                with self._client_lock:
                    self._observed_acquisition_active = active
                return active
            except Exception:
                pass
        with self._client_lock:
            return self._observed_acquisition_active

    def _on_recording_lease_lost(self, exc: Exception) -> None:
        """Ignore recording lease handoff errors when 'body' motion lease stays healthy."""
        with self._client_lock:
            self.lease_epochs.pop("recording", None)
            self.auto_recording_lease = False
            self._ignored_recording_lease_error = exc

    def _acquire_recording_lease_call(
        self,
        client: Any,
        *,
        mode: AcquireMode,
        auto_renew: bool,
        expected_epoch: int | None = None,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "resource": "recording",
            "mode": mode,
            "auto_renew": auto_renew,
        }
        if expected_epoch is not None:
            kwargs["expected_epoch"] = int(expected_epoch)
        if auto_renew:
            kwargs["on_lease_lost"] = self._on_recording_lease_lost
        try:
            return client.acquire_lease(**kwargs)
        except TypeError:
            kwargs.pop("on_lease_lost", None)
            return client.acquire_lease(**kwargs)

    @staticmethod
    def _conflicting_recording_epoch(exc: BaseException) -> int | None:
        conflicts = getattr(exc, "conflicting_leases", None) or ()
        for item in conflicts:
            if getattr(item, "resource", None) == "recording":
                epoch = getattr(item, "lease_epoch", None)
                if isinstance(epoch, int) and epoch > 0:
                    return epoch
        return None

    @staticmethod
    def _list_recording_lease_epoch(client: Any) -> int | None:
        list_fn = getattr(client, "list_leases", None)
        if not callable(list_fn):
            return None
        try:
            leases = list_fn(resource="recording")
        except Exception:
            return None
        for item in leases or ():
            if getattr(item, "resource", None) == "recording":
                epoch = getattr(item, "lease_epoch", None)
                if isinstance(epoch, int) and epoch > 0:
                    return epoch
        return None

    def acquire_recording_lease(
        self,
        client: Any,
        *,
        auto_renew: bool,
        allow_handoff_while_recording: bool = False,
    ) -> bool:
        """Acquire 'recording' lease using HANDOFF(expected_epoch) when held, or EXCLUSIVE when free."""
        if self.has_recording_lease(client):
            return False

        with self._client_lock:
            observed_epoch = self._observed_recording_lease_epoch
            observed_client = self._observed_recording_lease_client_id
            self._ignored_recording_lease_error = None

        use_handoff_first = (
            observed_epoch is not None
            and observed_epoch > 0
            and observed_client != self.client_id
            and (
                allow_handoff_while_recording
                or not self._is_remote_acquisition_active(client)
            )
        )

        info: Any | None = None
        if use_handoff_first:
            try:
                info = self._acquire_recording_lease_call(
                    client,
                    mode="handoff",
                    expected_epoch=observed_epoch,
                    auto_renew=auto_renew,
                )
            except StatorLeaseError as exc:
                code = str(getattr(exc, "code", "") or "").upper()
                conflict_epoch = self._conflicting_recording_epoch(exc)
                if conflict_epoch is not None and conflict_epoch != observed_epoch:
                    if (
                        not allow_handoff_while_recording
                        and self._is_remote_acquisition_active(client)
                    ):
                        raise
                    info = self._acquire_recording_lease_call(
                        client,
                        mode="handoff",
                        expected_epoch=conflict_epoch,
                        auto_renew=auto_renew,
                    )
                elif code == "LEASE_REQUIRED":
                    with self._client_lock:
                        self._observed_recording_lease_epoch = None
                        self._observed_recording_lease_client_id = None
                    info = self._acquire_recording_lease_call(
                        client,
                        mode="exclusive",
                        auto_renew=auto_renew,
                    )
                else:
                    raise
        else:
            try:
                info = self._acquire_recording_lease_call(
                    client,
                    mode="exclusive",
                    auto_renew=auto_renew,
                )
            except StatorLeaseError as exc:
                if (
                    not allow_handoff_while_recording
                    and self._is_remote_acquisition_active(client)
                ):
                    raise
                conflict_epoch = self._conflicting_recording_epoch(exc)
                if conflict_epoch is None:
                    conflict_epoch = self._list_recording_lease_epoch(client)
                if conflict_epoch is not None:
                    info = self._acquire_recording_lease_call(
                        client,
                        mode="handoff",
                        expected_epoch=conflict_epoch,
                        auto_renew=auto_renew,
                    )
                else:
                    raise

        epoch = int(info.lease_epoch)
        with self._client_lock:
            self.lease_epochs["recording"] = epoch
            self._observed_recording_lease_epoch = epoch
            self._observed_recording_lease_client_id = self.client_id
        return True

    def has_recording_lease(self, client: Any) -> bool:
        lease_for = getattr(client, "lease_for", None)
        if callable(lease_for):
            return lease_for("recording") is not None or lease_for("all") is not None
        return "recording" in self.lease_epochs or "all" in self.lease_epochs

    def has_body_lease(self, client: Any) -> bool:
        lease_for = getattr(client, "lease_for", None)
        if callable(lease_for):
            return lease_for("body") is not None or lease_for("all") is not None
        return "body" in self.lease_epochs or "all" in self.lease_epochs

    def release_recording_lease_best_effort(self, client: Any) -> None:
        with self._client_lock:
            self.lease_epochs.pop("recording", None)
            self.auto_recording_lease = False
            if self._observed_recording_lease_client_id == self.client_id:
                self._observed_recording_lease_epoch = None
                self._observed_recording_lease_client_id = None
        try:
            client.release_lease(resource="recording")
        except Exception:
            pass

    def _start_time_sync(self, client: Any) -> None:
        if not self._time_sync_enabled:
            return
        ts = getattr(client, "time_sync", None)
        if ts is None:
            return
        start_bg = getattr(ts, "start_background_resync", None)
        if callable(start_bg):
            try:
                start_bg(
                    interval_s=self._time_sync_interval_s,
                    initial_samples=self._time_sync_initial_samples,
                )
            except Exception as exc:
                logger.debug(
                    "TimeSyncClient background resync unavailable for %s (non-fatal): %s",
                    self.target,
                    exc,
                )

    @staticmethod
    def _stop_time_sync(client: Any) -> None:
        ts = getattr(client, "time_sync", None)
        if ts is None:
            return
        stop_bg = getattr(ts, "stop_background_resync", None)
        if callable(stop_bg):
            try:
                stop_bg()
            except Exception:
                pass

    def connect(self) -> None:
        init_kwargs: dict[str, Any] = {
            "target": self.target,
            "client_id": self.client_id,
            "lease_s": self.lease_s,
            "acquire_lease": False,
            "rpc_timeout_s": self.rpc_timeout_s,
        }
        if self._tls is not None:
            init_kwargs["tls"] = self._tls
        client = self._client_factory(**init_kwargs)
        try:
            spec = client.describe()
        except Exception:
            try:
                client.close()
            except Exception:
                pass
            raise
        with self._client_lock:
            self.client = client
            self.spec = spec
        self._start_time_sync(client)

    def detach_client(self) -> Any | None:
        """Atomically detach the current client without touching any future replacement."""
        with self._client_lock:
            client = self.client
            self.client = None
            self.spec = None
            self.lease_epochs.clear()
            self.auto_recording_lease = False
            self._observed_recording_lease_epoch = None
            self._observed_recording_lease_client_id = None
            self._observed_acquisition_active = False
            self._ignored_recording_lease_error = None
            return client

    @classmethod
    def close_detached_client(cls, client: Any | None) -> None:
        if client is not None:
            cls._stop_time_sync(client)
            try:
                client.close()
            except Exception:
                pass

    def disconnect_client(self) -> None:
        client = self.detach_client()
        self.close_detached_client(client)

    def describe_spec(self) -> Any:
        client = self.require_client()
        if self.spec is None:
            self.spec = client.describe()
        if self.spec is None:
            raise RuntimeError("Workcell Describe() did not return an EmbodimentSpec")
        return self.spec

    def describe_profile(
        self,
        *,
        control_space_override: ArmControlSpace
        | Mapping[ArmSide, ArmControlSpace]
        | None = None,
    ) -> EmbodimentProfile:
        return profile_from_embodiment_spec(
            self.describe_spec(),
            control_space_override=control_space_override,
        )

    def time_sync_metadata(self) -> dict[str, Any] | None:
        client = self.client
        if client is None:
            return None
        ts = getattr(client, "time_sync", None)
        if ts is None:
            return None
        est = getattr(ts, "best_estimate", None)
        if est is None:
            return None
        quality = getattr(est, "server_clock_quality", None) or getattr(
            ts, "clock_quality", None
        )
        drift_ppm = getattr(est, "clock_drift_ppm", None)
        return {
            "clock_skew_ns": int(est.clock_skew_ns),
            "clock_rtt_ns": int(est.round_trip_ns),
            "clock_drift_ppm": float(drift_ppm) if drift_ppm is not None else None,
            "clock_quality": serialize_clock_quality(quality),
        }

    @property
    def lease_error(self) -> Exception | None:
        client = self.client
        if client is None:
            return None
        err = getattr(client, "lease_error", None)
        if not isinstance(err, Exception):
            return None
        if err is self._ignored_recording_lease_error and self.has_body_lease(client):
            return None
        return err

    def list_tools(self) -> tuple[str, ...]:
        client = self.client
        if client is None:
            return ()
        try:
            tool_specs = client.tools.list()
        except Exception:
            return ()
        return tuple(str(tool.name) for tool in tool_specs)

    def call_tool(
        self, name: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        client = self.require_client()
        res = client.tools.call(name, dict(payload) if payload is not None else {})
        return self.unwrap_tool_result(name, res)

    def trigger_service_fault(
        self,
        *,
        source: str,
        code: str,
        severity: Literal["info", "warn"] = "warn",
        title: str,
        message: str = "",
        instance: str = "",
        ttl_s: float = 5.0,
    ) -> None:
        if severity not in ("info", "warn"):
            raise ValueError(
                f"Teleop service faults must use 'info' or 'warn' severity, got {severity!r}"
            )
        ttl = float(ttl_s)
        if not math.isfinite(ttl) or ttl <= 0.0:
            raise ValueError(
                f"Service fault ttl_s must be finite and > 0, got {ttl_s!r}"
            )
        client = self.require_client()
        faults_client = getattr(client, "faults", None)
        if faults_client is None or not callable(
            getattr(faults_client, "trigger", None)
        ):
            return
        faults_client.trigger(
            Fault(
                fault_id=FaultId(source=source, code=code, instance=instance),
                origin="service",
                severity=severity,
                title=title,
                message=message,
                ttl_s=ttl,
            )
        )

    def clear_service_fault(
        self,
        *,
        source: str,
        code: str,
        instance: str = "",
    ) -> None:
        client = self.require_client()
        faults_client = getattr(client, "faults", None)
        if faults_client is None or not callable(getattr(faults_client, "clear", None)):
            return
        faults_client.clear(FaultId(source=source, code=code, instance=instance))

    def inspect(self) -> dict[str, Any]:
        client = self.require_client()
        result = client.inspect()
        leases_out: dict[str, dict[str, Any]] = {}
        for res_name, info in result.active_leases.items():
            leases_out[res_name] = {
                "lease_id": info.lease_id,
                "client_id": info.client_id,
                "lease_epoch": int(info.lease_epoch),
                "resource": info.resource,
                "duration_s": float(info.duration_s),
            }
        acq_summary = result.active_acquisition
        acq_out: dict[str, Any] | None = None
        if acq_summary is not None:
            acq_out = {
                "run_id": acq_summary.run_id,
                "episode_uuid": acq_summary.episode_uuid,
                "state": acq_summary.state,
                "dropped_messages": int(acq_summary.dropped_messages),
                "bytes_written": int(acq_summary.bytes_written),
            }
        return {
            "session_id": result.session_id,
            "phase": result.phase,
            "operational_mode": result.operational_mode,
            "active_leases": leases_out,
            "active_operations": dict(result.active_operations),
            "last_operation_id": result.last_operation_id,
            "active_acquisition": acq_out,
        }

    def check_capabilities(
        self,
        arm_groups: Sequence[str],
        hand_groups: Sequence[str],
        *,
        arm_spaces: Mapping[str, ArmControlSpace] | None = None,
    ) -> dict[str, Any]:
        client = self.require_client()
        spec = client.spec
        groups_by_name = {grp.name: grp for grp in spec.model.groups}

        issues: list[str] = []
        arms_info: dict[str, dict[str, Any]] = {}
        hands_info: dict[str, dict[str, Any]] = {}

        for name in arm_groups:
            space: ArmControlSpace = (
                arm_spaces.get(name, "cartesian")
                if arm_spaces is not None
                else "cartesian"
            )
            required_cap = "servo_joint" if space == "joint" else "servo_pose"
            grp = groups_by_name.get(name)
            if grp is None:
                arms_info[name] = {
                    "exists": False,
                    "control_space": space,
                    "supports_servo_pose": False,
                    "supports_servo_joint": False,
                    "capabilities": [],
                    "allowed_modes": [],
                    "base_frame": None,
                    "tip_frame": None,
                    "dof": 0,
                }
                issues.append(f"arm group {name!r} not found in robot spec")
                continue

            caps = list(grp.capabilities)
            modes = list(grp.allowed_modes)
            supports_pose = bool(grp.supports("servo_pose"))
            supports_joint = bool(grp.supports("servo_joint"))
            arms_info[name] = {
                "exists": True,
                "control_space": space,
                "supports_servo_pose": supports_pose,
                "supports_servo_joint": supports_joint,
                "capabilities": caps,
                "allowed_modes": modes,
                "base_frame": grp.base_frame,
                "tip_frame": grp.tip_frame,
                "dof": len(grp.joints),
            }
            has_required = supports_joint if space == "joint" else supports_pose
            if not has_required:
                issues.append(
                    f"arm group {name!r} missing required capability {required_cap!r} "
                    f"(capabilities={caps}, allowed_modes={modes})"
                )

        for name in hand_groups:
            grp = groups_by_name.get(name)
            if grp is None:
                hands_info[name] = {
                    "exists": False,
                    "supports_servo_joint": False,
                    "capabilities": [],
                    "allowed_modes": [],
                    "dof": 0,
                }
                issues.append(f"hand group {name!r} not found in robot spec")
                continue

            caps = list(grp.capabilities)
            modes = list(grp.allowed_modes)
            supports_joint = bool(grp.supports("servo_joint"))
            hands_info[name] = {
                "exists": True,
                "supports_servo_joint": supports_joint,
                "capabilities": caps,
                "allowed_modes": modes,
                "dof": len(grp.joints),
            }
            if not supports_joint:
                issues.append(
                    f"hand group {name!r} missing required capability 'servo_joint' "
                    f"(capabilities={caps}, allowed_modes={modes})"
                )

        acquisition_info: dict[str, Any] | None = None
        recorder_available = False
        acq_client = getattr(client, "acquisition", None)
        if acq_client is not None:
            try:
                svc_info = acq_client.get_service_info()
                acquisition_info = acquisition_service_info_to_dict(svc_info)
                recorder_available = True
            except Exception:
                recorder_available = False

        tree = spec.lease_resource_tree
        lease_resources = sorted(tree.all_resources()) if tree is not None else []
        station = spec.station
        provenance = spec.provenance

        report: dict[str, Any] = {
            "ok": not issues,
            "protocol_revision": int(spec.protocol_revision),
            "robot_type": station.robot_type,
            "robot_id": station.robot_id,
            "station": {
                "robot_type": station.robot_type,
                "robot_id": station.robot_id,
                "site": station.site,
                "area": station.area,
                "cell": station.cell,
                "station_id": station.station_id,
                "node_id": station.node_id,
            },
            "provenance": {
                "spec_version": provenance.spec_version,
                "release_id": provenance.release_id,
                "host_boot_id": provenance.host_boot_id,
                "embodiment_sha256": provenance.embodiment_sha256,
                "calibration_digest": provenance.calibration_digest,
                "calibration_status": provenance.calibration_status,
                "use_sim_time": bool(provenance.use_sim_time),
            },
            "lease_resources": lease_resources,
            "arms": arms_info,
            "hands": hands_info,
            "recorder_available": recorder_available,
            "issues": issues,
        }
        if acquisition_info is not None:
            report["acquisition_info"] = acquisition_info
        return report

    def acquire_lease(
        self,
        *,
        resource: str = "body",
        mode: AcquireMode = "exclusive",
        stop_on_takeover: bool = True,
    ) -> int:
        client = self.require_client()
        info = client.acquire_lease(
            resource=resource,
            mode=mode,
            stop_on_takeover=stop_on_takeover,
            auto_renew=True,
        )
        epoch = int(info.lease_epoch)
        self.lease_epochs[resource] = epoch
        return epoch

    def revoke_body_epoch(self, epoch: int) -> StopResult | None:
        if self.lease_epochs.get("body") != epoch:
            raise RuntimeError("No matching body lease to revoke")
        self.lease_epochs.pop("body")
        return self.require_client().release_lease(resource="body", lease_epoch=epoch)

    def release_lease(self, *, resource: str = "body") -> None:
        client = self.client
        lease_for = getattr(client, "lease_for", None)
        client_holds = (
            lease_for(resource) is not None
            if callable(lease_for)
            else (
                resource == "body"
                and client is not None
                and getattr(client, "lease", None) is not None
            )
        )
        had_lease = resource in self.lease_epochs or client_holds
        self.lease_epochs.pop(resource, None)
        if resource == "recording":
            self.auto_recording_lease = False
        if client is not None and had_lease:
            client.release_lease(resource=resource)

    def watch_acquisition(
        self,
        *,
        rate_hz: float = 10.0,
    ) -> _AcquisitionWatchStream | None:
        client = self.client
        if client is None:
            return None
        stream_fn = getattr(client, "stream_state", None)
        if not callable(stream_fn):
            return None
        raw_stream = stream_fn(
            groups=(),
            sensors=(),
            rate_hz=float(rate_hz),
            include_image_manifest=False,
        )
        return _AcquisitionWatchStream(
            raw_stream,
            on_snapshot=lambda snap: self.observe_active_leases(
                getattr(snap, "active_leases", None),
                active_acquisition=getattr(snap, "active_acquisition", None),
            ),
        )
