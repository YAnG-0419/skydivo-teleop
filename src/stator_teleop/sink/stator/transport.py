"""gRPC client transport, lease management, discovery, and time-sync helpers for StatorControlSink."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
import logging
import re
import threading
from typing import Any

from stator.client import RobotClient
from stator.core.acquisition import AcquisitionServiceInfo
from stator.core.control import ToolCallResult
from stator.core.errors import (
    StatorLeaseError,
    StatorTimeoutUnknownError,
    StatorTransportError,
)
from stator.core.tls import TlsConfig
from stator_teleop.core import (
    AcquireMode,
    AcquisitionStateEvent,
    ArmControlSpace,
    ArmSide,
    EmbodimentProfile,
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


def format_fault(fault: Any) -> str:
    fault_id = getattr(fault, "fault_id", None)
    alarm_id = getattr(fault_id, "alarm_id", None)
    if isinstance(alarm_id, str) and alarm_id:
        severity = getattr(fault, "severity", "")
        return f"{severity}:{alarm_id}" if severity else alarm_id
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

    def __init__(self, inner: Any) -> None:
        self._inner = inner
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

    def has_recording_lease(self, client: Any) -> bool:
        lease_for = getattr(client, "lease_for", None)
        if callable(lease_for):
            return lease_for("recording") is not None or lease_for("all") is not None
        return "recording" in self.lease_epochs or "all" in self.lease_epochs

    def release_recording_lease_best_effort(self, client: Any) -> None:
        self.lease_epochs.pop("recording", None)
        self.auto_recording_lease = False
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
        return err if isinstance(err, Exception) else None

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
        return _AcquisitionWatchStream(raw_stream)
