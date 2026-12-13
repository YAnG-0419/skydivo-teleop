from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar
import logging
from pathlib import Path
import re
import threading
from typing import Any

from stator.client import RobotClient
from stator.core.acquisition import (
    AcquisitionServiceInfo,
    AcquisitionStatus,
    SidecarChunk,
    SidecarResult,
)
from stator.core.control import ServoCommand, ServoSetpoint, ServoTarget, ToolCallResult
from stator.core.errors import (
    StatorLeaseError,
    StatorTimeoutUnknownError,
    StatorTransportError,
    StatorValidationError,
)
from stator.core.geometry import Pose3D as StatorPose3D
from stator.core.tls import TlsConfig
from stator_teleop.core import (
    AcquireMode,
    AcquisitionStateEvent,
    ArmControlSpace,
    ArmSide,
    EmbodimentProfile,
    EpisodeKind,
    EpisodeOutcome,
    Pose,
    RetentionPolicy,
    RobotStateSnapshot,
    ServoTelemetry,
    TeleopCommand,
    TlsSettings,
    profile_from_embodiment_spec,
    validate_traceparent,
)

from .sidecar import DEFAULT_RUN_DIR_SIDECAR_FILENAME

logger = logging.getLogger(__name__)

_TRANSPORT_GRPC_CODES: frozenset[str] = frozenset({"UNAVAILABLE", "DEADLINE_EXCEEDED"})
_UNSAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")
_DEFAULT_TIME_SYNC_INTERVAL_S: float = 15.0
_DEFAULT_TIME_SYNC_INITIAL_SAMPLES: int = 3
_ACTIVE_GRPC_TRACEPARENT: ContextVar[str | None] = ContextVar(
    "_stator_teleop_grpc_traceparent", default=None
)


class _TraceparentAcquisitionStub:
    """Thin proxy over DataAcquisitionServiceStub injecting W3C traceparent gRPC metadata."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def StartAcquisition(self, request: Any, *args: Any, **kwargs: Any) -> Any:
        tp = _ACTIVE_GRPC_TRACEPARENT.get()
        if tp:
            existing = tuple(kwargs.get("metadata") or ())
            if not any(str(k).lower() == "traceparent" for k, _ in existing):
                kwargs["metadata"] = (*existing, ("traceparent", tp))
        return self._inner.StartAcquisition(request, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _install_traceparent_stub_wrapper(client: Any) -> None:
    acq = getattr(client, "acquisition", None)
    if acq is None:
        return
    stub = getattr(acq, "_stub", None)
    if (
        stub is None
        or isinstance(stub, _TraceparentAcquisitionStub)
        or not callable(getattr(stub, "StartAcquisition", None))
    ):
        return
    try:
        acq._stub = _TraceparentAcquisitionStub(stub)
    except Exception:
        pass


def _serialize_clock_quality(quality: Any) -> dict[str, Any] | None:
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


def _sanitize_producer_id(raw: str | None) -> str:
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


def _acquisition_service_info_to_dict(info: AcquisitionServiceInfo) -> dict[str, Any]:
    return {
        "collection_modes": list(info.collection_modes),
        "min_free_bytes": int(info.min_free_bytes),
        "free_bytes": int(info.free_bytes),
        "embodiment_ready": bool(info.embodiment_ready),
        "embodiment_sha256": info.embodiment_sha256,
        "recorded_topics": list(info.recorded_topics),
    }


def _acquisition_status_to_dict(status: AcquisitionStatus) -> dict[str, Any]:
    summary = status.summary
    recording = summary.state in ("starting", "recording", "finalizing")
    out: dict[str, Any] = {
        "ok": status.op_status in ("succeeded", "accepted"),
        "recording": recording,
        "state": summary.state,
        "status": summary.state,
        "run_id": summary.run_id,
        "active_run_id": summary.run_id if recording else None,
        "episode_uuid": summary.episode_uuid,
        "run_dir": status.run_dir,
        "embodiment_sha256": status.embodiment_sha256,
        "dropped_messages": int(summary.dropped_messages),
        "bytes_written": int(summary.bytes_written),
        "op_status": status.op_status,
        "replayed": bool(status.replayed),
    }
    if summary.started_wall_ns is not None:
        out["started_wall_ns"] = int(summary.started_wall_ns)
    if status.outcome is not None:
        out["outcome"] = status.outcome
    return out


def _sidecar_result_to_dict(result: SidecarResult) -> dict[str, Any]:
    return {
        "run_id": result.run_id,
        "relative_path": result.relative_path,
        "bytes_written": int(result.bytes_written),
        "sha256_hex": result.sha256_hex,
    }


def _format_fault(fault: Any) -> str:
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
                # CloseableStream.close() cancels the underlying gRPC call before
                # closing its generator; if the reader thread is mid-next(),
                # generator.close() raises ValueError after cancel() already fired.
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


class StatorControlSink:
    """ControlSink implementation over rev 3 stator.client.RobotClient."""

    def __init__(
        self,
        target: str,
        client_id: str = "stator_teleop",
        lease_s: float = 15.0,
        rpc_timeout_s: float = 10.0,
        client_factory: Callable[..., Any] | None = None,
        tls: TlsConfig | TlsSettings | None = None,
        *,
        time_sync_enabled: bool = True,
        time_sync_interval_s: float = _DEFAULT_TIME_SYNC_INTERVAL_S,
        time_sync_initial_samples: int = _DEFAULT_TIME_SYNC_INITIAL_SAMPLES,
    ) -> None:
        self._target = target
        self._client_id = client_id
        self._lease_s = lease_s
        self._rpc_timeout_s = rpc_timeout_s
        self._client_factory = client_factory or RobotClient
        self._tls = _resolve_tls_config(tls)
        self._time_sync_enabled = bool(time_sync_enabled)
        self._time_sync_interval_s = float(time_sync_interval_s)
        self._time_sync_initial_samples = int(time_sync_initial_samples)
        self._client: Any | None = None
        self._spec: Any | None = None
        self._servo: Any | None = None
        self._lease_epoch: int | None = None
        self._lease_epochs: dict[str, int] = {}
        self._auto_recording_lease: bool = False
        self._stats_lock = threading.Lock()
        self._observe_errors: int = 0
        self._send_errors: int = 0

    def __enter__(self) -> StatorControlSink:
        self.connect()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _require_client(self) -> Any:
        if self._client is None:
            raise RuntimeError(
                "StatorControlSink is not connected; call connect() first"
            )
        return self._client

    def _close_servo(self, *, suppress_errors: bool = False) -> None:
        servo = self._servo
        self._servo = None
        if servo is None:
            return
        try:
            servo.close()
        except Exception:
            if not suppress_errors:
                raise

    @staticmethod
    def _unwrap_tool_result(tool_name: str, res: ToolCallResult) -> dict[str, Any]:
        if not res.ok:
            code = f" [{res.error_code}]" if res.error_code else ""
            msg = res.error_message or "tool call failed"
            raise RuntimeError(f"{tool_name} failed{code}: {msg}")
        if isinstance(res.result, Mapping):
            return dict(res.result)
        if res.result is None:
            return {}
        return {"result": res.result}

    def _has_recording_lease(self, client: Any) -> bool:
        lease_for = getattr(client, "lease_for", None)
        if callable(lease_for):
            return lease_for("recording") is not None or lease_for("all") is not None
        return "recording" in self._lease_epochs or "all" in self._lease_epochs

    def _release_recording_lease_best_effort(self, client: Any) -> None:
        self._lease_epochs.pop("recording", None)
        self._auto_recording_lease = False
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
                    self._target,
                    exc,
                )
            return
        establish_fn = getattr(ts, "establish", None)
        if callable(establish_fn):
            try:
                establish_fn(samples=self._time_sync_initial_samples)
            except Exception as exc:
                logger.debug(
                    "TimeSyncClient establish unavailable for %s (non-fatal): %s",
                    self._target,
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
        if self._client is not None:
            self.disconnect()
        init_kwargs: dict[str, Any] = {
            "target": self._target,
            "client_id": self._client_id,
            "lease_s": self._lease_s,
            "acquire_lease": False,
            "rpc_timeout_s": self._rpc_timeout_s,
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
        _install_traceparent_stub_wrapper(client)
        self._client = client
        self._spec = spec if spec is not None else getattr(client, "spec", None)
        self._start_time_sync(client)

    def disconnect(self) -> None:
        """Tear down servo, time sync, and client safely so connect() can be retried cleanly."""
        self._close_servo(suppress_errors=True)
        client = self._client
        self._client = None
        self._spec = None
        self._lease_epoch = None
        self._lease_epochs.clear()
        self._auto_recording_lease = False
        if client is not None:
            self._stop_time_sync(client)
            try:
                client.close()
            except Exception:
                pass

    def describe_spec(self) -> Any:
        """Return the cached EmbodimentSpec from Describe(), querying if needed."""
        client = self._require_client()
        if self._spec is None:
            spec = client.describe()
            self._spec = spec if spec is not None else getattr(client, "spec", None)
        if self._spec is None:
            raise RuntimeError("Workcell Describe() did not return an EmbodimentSpec")
        return self._spec

    def describe_profile(
        self,
        *,
        control_space_override: ArmControlSpace
        | Mapping[ArmSide, ArmControlSpace]
        | None = None,
    ) -> EmbodimentProfile:
        """Dynamically synthesize an EmbodimentProfile from Describe()."""
        return profile_from_embodiment_spec(
            self.describe_spec(),
            control_space_override=control_space_override,
        )

    def time_sync_metadata(self) -> dict[str, Any] | None:
        """Return latest clock skew, RTT, drift, and ClockQuality telemetry, or None."""
        client = self._client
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
            "clock_quality": _serialize_clock_quality(quality),
        }

    @property
    def lease_error(self) -> Exception | None:
        client = self._client
        if client is None:
            return None
        err = getattr(client, "lease_error", None)
        return err if isinstance(err, Exception) else None

    def list_tools(self) -> tuple[str, ...]:
        client = self._client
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
        client = self._require_client()
        res = client.tools.call(name, dict(payload) if payload is not None else {})
        return self._unwrap_tool_result(name, res)

    def inspect(self) -> dict[str, Any]:
        """Query server session state and multi-resource active_leases via Inspect."""
        client = self._require_client()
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
        client = self._require_client()
        spec = client.spec
        model_groups = spec.model.groups
        groups_by_name = {grp.name: grp for grp in model_groups}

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
            supports_pose = (
                bool(grp.supports("servo_pose"))
                if hasattr(grp, "supports")
                else "servo_pose" in caps
            )
            supports_joint = (
                bool(grp.supports("servo_joint"))
                if hasattr(grp, "supports")
                else "servo_joint" in caps
            )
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
            supports_joint = (
                bool(grp.supports("servo_joint"))
                if hasattr(grp, "supports")
                else "servo_joint" in caps
            )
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
                acquisition_info = _acquisition_service_info_to_dict(svc_info)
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
        client = self._require_client()
        info = client.acquire_lease(
            resource=resource,
            mode=mode,
            stop_on_takeover=stop_on_takeover,
            auto_renew=True,
        )
        epoch = int(info.lease_epoch)
        self._lease_epochs[resource] = epoch
        if resource in ("body", "all"):
            self._lease_epoch = epoch
        return epoch

    def release_lease(self, *, resource: str = "body") -> None:
        try:
            if resource in ("body", "all"):
                self._close_servo(suppress_errors=True)
        finally:
            client = self._client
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
            had_lease = resource in self._lease_epochs or client_holds
            self._lease_epochs.pop(resource, None)
            if resource in ("body", "all"):
                self._lease_epoch = None
            if resource == "recording":
                self._auto_recording_lease = False
            if client is not None and had_lease:
                client.release_lease(resource=resource)

    def observe(
        self, arm_groups: Sequence[str], hand_groups: Sequence[str]
    ) -> RobotStateSnapshot:
        client = self._require_client()
        requested_groups = list(dict.fromkeys([*arm_groups, *hand_groups]))
        try:
            snap = client.observe(groups=requested_groups, include_image_manifest=False)
        except Exception:
            with self._stats_lock:
                self._observe_errors += 1
            raise

        arm_poses: dict[str, Pose] = {}
        arm_joints: dict[str, tuple[float, ...]] = {}
        snap_groups = getattr(snap, "groups", None)
        latest_sample_mono_ns = 0
        for group in arm_groups:
            try:
                q_arm = snap.q(group)
            except StatorValidationError:
                q_arm = None
            if q_arm is not None and len(q_arm) > 0:
                arm_joints[group] = tuple(float(v) for v in q_arm)

            if isinstance(snap_groups, Mapping):
                sample = snap_groups.get(group)
                if sample is not None:
                    sample_mono = getattr(sample.stamp, "server_monotonic_ns", None)
                    if (
                        isinstance(sample_mono, int)
                        and sample_mono > latest_sample_mono_ns
                    ):
                        latest_sample_mono_ns = sample_mono
                if sample is None or sample.tcp_pose is None:
                    continue
            try:
                p = snap.pose(group)
            except StatorValidationError:
                continue
            if p is None:
                continue
            arm_poses[group] = Pose(
                frame_id=p.frame_id,
                x=float(p.x),
                y=float(p.y),
                z=float(p.z),
                qx=float(p.qx),
                qy=float(p.qy),
                qz=float(p.qz),
                qw=float(p.qw),
            )

        hand_positions: dict[str, tuple[float, ...]] = {}
        for group in hand_groups:
            if isinstance(snap_groups, Mapping):
                sample = snap_groups.get(group)
                if sample is not None:
                    sample_mono = getattr(sample.stamp, "server_monotonic_ns", None)
                    if (
                        isinstance(sample_mono, int)
                        and sample_mono > latest_sample_mono_ns
                    ):
                        latest_sample_mono_ns = sample_mono
            try:
                q = snap.q(group)
            except StatorValidationError:
                continue
            hand_positions[group] = tuple(float(v) for v in q)

        raw_mono_ns = getattr(snap, "server_monotonic_ns", None)
        if isinstance(raw_mono_ns, int) and raw_mono_ns > 0:
            server_monotonic_ns = raw_mono_ns
        elif latest_sample_mono_ns > 0:
            server_monotonic_ns = latest_sample_mono_ns
        else:
            server_monotonic_ns = 0
        stamp_s = (
            server_monotonic_ns * 1e-9
            if server_monotonic_ns > 0
            else float(getattr(snap, "server_monotonic_s", 0.0))
        )

        raw_faults = getattr(snap, "active_faults", ()) or ()
        active_faults = tuple(_format_fault(f) for f in raw_faults)

        active_acq = getattr(snap, "active_acquisition", None)
        active_run_id: str | None = None
        if (
            active_acq is not None
            and getattr(active_acq, "state", "idle")
            in ("starting", "recording", "finalizing")
            and getattr(active_acq, "run_id", "")
        ):
            active_run_id = str(active_acq.run_id)

        return RobotStateSnapshot(
            arm_poses=arm_poses,
            hand_positions=hand_positions,
            stamp_s=stamp_s,
            arm_joints=arm_joints,
            server_monotonic_ns=server_monotonic_ns,
            active_faults=active_faults,
            active_run_id=active_run_id,
        )

    def start_servo(self, groups: Sequence[str], *, ttl_s: float) -> None:
        client = self._require_client()
        self._close_servo(suppress_errors=True)
        session = client.servo_session(
            groups=list(groups),
            ttl_s=ttl_s,
            stop_on_exit=True,
        )
        if hasattr(session, "__enter__"):
            session = session.__enter__()
        self._servo = session

    def send_servo(self, command: TeleopCommand) -> None:
        if command.is_empty():
            return
        if self._servo is None:
            raise RuntimeError("Servo session is not active; call start_servo() first")
        targets: list[ServoTarget] = []
        for group, pose in command.arm_poses.items():
            targets.append(
                ServoTarget(
                    group=group,
                    pose=StatorPose3D(
                        frame_id=pose.frame_id,
                        x=pose.x,
                        y=pose.y,
                        z=pose.z,
                        qx=pose.qx,
                        qy=pose.qy,
                        qz=pose.qz,
                        qw=pose.qw,
                    ),
                    max_linear_step_m=command.max_linear_step_m,
                    max_angular_step_rad=command.max_angular_step_rad,
                )
            )
        for group, joints in command.arm_joints.items():
            targets.append(
                ServoTarget(
                    group=group,
                    joints=list(joints),
                    max_joint_step_rad=command.max_joint_step_rad,
                )
            )
        for group, joints in command.hand_joints.items():
            targets.append(
                ServoTarget(
                    group=group,
                    joints=list(joints),
                    max_joint_step_rad=command.max_joint_step_rad,
                )
            )
        servo_cmd = ServoCommand(
            setpoint=ServoSetpoint(targets=tuple(targets)),
            ttl_s=command.ttl_s,
        )
        try:
            self._servo.send(servo_cmd)
        except Exception:
            with self._stats_lock:
                self._send_errors += 1
            raise

    def servo_stats(self) -> ServoTelemetry | None:
        """Read client-side servo RPC stats and observe/send error counters."""
        servo = self._servo
        with self._stats_lock:
            observe_errors = self._observe_errors
            send_errors = self._send_errors

        if servo is None:
            if observe_errors == 0 and send_errors == 0:
                return None
            return ServoTelemetry(
                observe_errors=observe_errors,
                send_errors=send_errors,
            )

        raw = getattr(servo, "stats", None)
        if callable(raw):
            raw = raw()
        if raw is None:
            return ServoTelemetry(
                observe_errors=observe_errors,
                send_errors=send_errors,
            )

        return ServoTelemetry(
            frames_sent=int(getattr(raw, "frames_sent", 0)),
            accepted_count=int(getattr(raw, "accepted_count", 0)),
            rejected_count=int(getattr(raw, "rejected_count", 0)),
            avg_rtt_ms=float(getattr(raw, "avg_rtt_ms", 0.0)),
            p99_rtt_ms=float(getattr(raw, "p99_rtt_ms", 0.0)),
            max_rtt_ms=float(getattr(raw, "max_rtt_ms", 0.0)),
            last_rtt_ms=float(getattr(raw, "last_rtt_ms", 0.0)),
            max_gap_ms=float(getattr(raw, "max_gap_ms", 0.0)),
            last_error_code=str(getattr(raw, "last_error_code", "")),
            observe_errors=observe_errors,
            send_errors=send_errors,
        )

    def stop(
        self, level: str = "controlled_stop", groups: Sequence[str] | None = None
    ) -> None:
        client = self._require_client()
        client.stop(
            level,
            groups=list(groups) if groups is not None else None,
        )

    def start_recording(
        self,
        *,
        run_id: str | None = None,
        collection_mode: str = "teleop",
        task: str | None = None,
        task_id: str | None = None,
        operator_id: str | None = None,
        tags: Mapping[str, str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        episode_kind: EpisodeKind | None = None,
        contains_recovery: bool | None = None,
        failure_mode: str | None = None,
        retention_policy: RetentionPolicy | None = None,
        assignment_id: str | None = None,
        scene_id: str | None = None,
        traceparent: str | None = None,
    ) -> dict[str, Any]:
        client = self._require_client()
        validated_tp = (
            validate_traceparent(traceparent) if traceparent is not None else None
        )
        acquired_here = False
        if not self._has_recording_lease(client):
            info = client.acquire_lease(
                resource="recording",
                mode="exclusive",
                auto_renew=True,
            )
            self._lease_epochs["recording"] = int(info.lease_epoch)
            self._auto_recording_lease = True
            acquired_here = True

        merged_metadata: dict[str, Any] | None = (
            dict(metadata) if metadata is not None else None
        )
        if contains_recovery is not None or failure_mode is not None:
            merged_metadata = dict(merged_metadata or {})
            if contains_recovery is not None:
                merged_metadata.setdefault("contains_recovery", bool(contains_recovery))
            if failure_mode is not None:
                merged_metadata.setdefault("failure_mode", failure_mode)

        acq_kwargs: dict[str, Any] = {
            "run_id": run_id or "",
            "collection_mode": collection_mode,
            "task": task or "",
            "task_id": task_id or "",
            "scene_id": scene_id or "",
            "operator_id": operator_id or "",
            "assignment_id": assignment_id or "",
            "episode_kind": episode_kind,
            "retention_policy": retention_policy,
            "tags": dict(tags) if tags is not None else None,
            "metadata": merged_metadata,
        }
        if validated_tp is not None:
            acq_kwargs["trace_id"] = validated_tp

        tp_token = (
            _ACTIVE_GRPC_TRACEPARENT.set(validated_tp)
            if validated_tp is not None
            else None
        )
        try:
            status = client.acquisition.start(**acq_kwargs)
        except Exception:
            if acquired_here:
                self._release_recording_lease_best_effort(client)
            raise
        finally:
            if tp_token is not None:
                _ACTIVE_GRPC_TRACEPARENT.reset(tp_token)
        return _acquisition_status_to_dict(status)

    def mark_recording(
        self,
        kind: str,
        payload: Mapping[str, Any] | None = None,
        *,
        expected_run_id: str | None = None,
    ) -> dict[str, Any]:
        client = self._require_client()
        res = client.acquisition.mark_event(
            kind,
            payload=dict(payload or {}),
            expected_run_id=expected_run_id or "",
        )
        return {
            "ok": True,
            "run_id": res.run_id,
            "kind": res.kind,
            "server_monotonic_ns": res.stamp.server_monotonic_ns,
            "wall_time_ns": res.stamp.wall_time_ns,
        }

    def stop_recording(
        self,
        *,
        outcome: EpisodeOutcome | None = None,
        outcome_reason: str | None = None,
        tags_update: Mapping[str, str] | None = None,
        metadata_update: Mapping[str, Any] | None = None,
        diagnose: bool = False,
        expected_run_id: str | None = None,
        episode_kind: EpisodeKind | None = None,
        contains_recovery: bool | None = None,
        failure_mode: str | None = None,
        retention_policy: RetentionPolicy | None = None,
        assignment_id: str | None = None,
        sidecar_drain_timeout_s: float | None = None,
    ) -> dict[str, Any]:
        client = self._require_client()
        acquired_temp = False
        if not self._has_recording_lease(client):
            info = client.acquire_lease(
                resource="recording",
                mode="exclusive",
                auto_renew=False,
            )
            self._lease_epochs["recording"] = int(info.lease_epoch)
            acquired_temp = True

        merged_metadata: dict[str, Any] | None = (
            dict(metadata_update) if metadata_update is not None else None
        )
        if assignment_id is not None or diagnose:
            merged_metadata = dict(merged_metadata or {})
            if assignment_id is not None:
                merged_metadata.setdefault("assignment_id", assignment_id)
            if diagnose:
                merged_metadata.setdefault("diagnose", True)

        try:
            status = client.acquisition.stop(
                expected_run_id=expected_run_id or "",
                outcome=outcome or "success",
                outcome_reason=outcome_reason or "",
                episode_kind=episode_kind,
                contains_recovery=contains_recovery,
                failure_mode=failure_mode or "",
                retention_policy=retention_policy,
                tags_update=dict(tags_update) if tags_update is not None else None,
                metadata_update=merged_metadata,
                sidecar_drain_timeout_s=sidecar_drain_timeout_s,
            )
        finally:
            if acquired_temp or self._auto_recording_lease:
                self._release_recording_lease_best_effort(client)
        return _acquisition_status_to_dict(status)

    def cancel_recording(
        self,
        *,
        expected_run_id: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        client = self._require_client()
        acquired_temp = False
        if not self._has_recording_lease(client):
            info = client.acquire_lease(
                resource="recording",
                mode="exclusive",
                auto_renew=False,
            )
            self._lease_epochs["recording"] = int(info.lease_epoch)
            acquired_temp = True

        try:
            status = client.acquisition.cancel(
                expected_run_id=expected_run_id or "",
                reason=reason or "",
            )
        finally:
            if acquired_temp or self._auto_recording_lease:
                self._release_recording_lease_best_effort(client)
        return _acquisition_status_to_dict(status)

    def status_recording(self, *, run_id: str = "") -> dict[str, Any]:
        client = self._require_client()
        status = client.acquisition.get_status(run_id=run_id)
        return _acquisition_status_to_dict(status)

    def upload_sidecar(
        self,
        *,
        run_id: str,
        payload: bytes,
        stream_name: str = DEFAULT_RUN_DIR_SIDECAR_FILENAME,
        producer_id: str | None = None,
        media_type: str = "application/jsonl",
        chunk_size: int = 64 * 1024,
    ) -> dict[str, Any]:
        """Push a sidecar payload via StreamSidecar by run_id (no recording lease required)."""
        client = self._require_client()
        res = client.acquisition.upload_sidecar(
            run_id=run_id,
            producer_id=_sanitize_producer_id(producer_id or self._client_id),
            stream_name=stream_name,
            payload=payload,
            media_type=media_type,
            chunk_size=chunk_size,
        )
        return _sidecar_result_to_dict(res)

    def upload_sidecar_file(
        self,
        *,
        run_id: str,
        path: Path | str,
        stream_name: str = DEFAULT_RUN_DIR_SIDECAR_FILENAME,
        producer_id: str | None = None,
        media_type: str = "application/jsonl",
        chunk_size: int = 64 * 1024,
    ) -> dict[str, Any]:
        """Read a local sidecar file and push it via StreamSidecar."""
        payload = Path(path).read_bytes()
        return self.upload_sidecar(
            run_id=run_id,
            payload=payload,
            stream_name=stream_name,
            producer_id=producer_id,
            media_type=media_type,
            chunk_size=chunk_size,
        )

    @property
    def sidecar_producer_id(self) -> str:
        return _sanitize_producer_id(self._client_id)

    @property
    def supports_live_sidecar(self) -> bool:
        """Return True when the connected client supports streaming StreamSidecar chunks."""
        client = self._client
        if client is None:
            return False
        acq = getattr(client, "acquisition", None)
        if acq is None:
            return False
        stub = getattr(acq, "stub", None) or getattr(acq, "_stub", None)
        if stub is not None and callable(getattr(stub, "StreamSidecar", None)):
            return True
        return callable(getattr(acq, "stream_sidecar", None))

    def watch_acquisition(
        self,
        *,
        rate_hz: float = 10.0,
    ) -> _AcquisitionWatchStream | None:
        """Subscribe to StreamState and yield AcquisitionStateEvent updates.

        Uses ``rate_hz > 0`` by default (with ``include_image_manifest=False``) so
        transitions on ``active_acquisition`` are delivered reliably on both
        stator-server 0.8.0 and newer change-driven servers.
        Returns None when the underlying client does not implement ``stream_state``.
        """
        client = self._client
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

    def stream_sidecar(
        self,
        chunks: Iterable[SidecarChunk],
        *,
        live: bool = False,
        on_cancel_handle: Callable[[Callable[[], None] | None], None] | None = None,
    ) -> dict[str, Any]:
        """Stream pre-chunked SidecarChunk records via DataAcquisitionService.StreamSidecar.

        When ``live=True``, opens a cancellable client-streaming RPC without the short
        unary ``rpc_timeout_s`` deadline so multi-minute episodes can stream continuously.
        """
        client = self._require_client()
        acq = getattr(client, "acquisition", None)
        if live and acq is not None:
            stub = getattr(acq, "stub", None) or getattr(acq, "_stub", None)
            if stub is not None and callable(getattr(stub, "StreamSidecar", None)):
                res = self._stream_sidecar_live_stub(
                    stub,
                    chunks,
                    on_cancel_handle=on_cancel_handle,
                )
                return _sidecar_result_to_dict(res)
        res = client.acquisition.stream_sidecar(chunks)
        return _sidecar_result_to_dict(res)

    def _stream_sidecar_live_stub(
        self,
        stub: Any,
        chunks: Iterable[SidecarChunk],
        *,
        on_cancel_handle: Callable[[Callable[[], None] | None], None] | None = None,
    ) -> SidecarResult:
        import grpc

        from stator.api.v1 import data_acquisition_pb2 as acq_pb
        from stator.client.acquisition import (
            check_response_header,
            make_request_header,
            raise_for_rpc_error,
            sidecar_chunk_to_pb,
            sidecar_result_from_pb,
        )

        client_id = self._client_id

        def _reqs() -> Iterator[Any]:
            for chunk in chunks:
                yield acq_pb.StreamSidecarRequest(
                    header=make_request_header(
                        client_id=client_id,
                        include_timestamp=False,
                    ),
                    chunk=sidecar_chunk_to_pb(chunk),
                )

        future_fn = getattr(stub.StreamSidecar, "future", None)
        if callable(future_fn):
            call = future_fn(_reqs(), timeout=None)
            cancel_fn = getattr(call, "cancel", None)
            if on_cancel_handle is not None and callable(cancel_fn):
                on_cancel_handle(cancel_fn)
            try:
                resp = call.result()
            except grpc.FutureCancelledError as exc:
                raise StatorTransportError("StreamSidecar cancelled") from exc
            except grpc.RpcError as exc:
                raise_for_rpc_error(exc, "StreamSidecar")
            finally:
                if on_cancel_handle is not None:
                    on_cancel_handle(None)
        else:
            try:
                resp = stub.StreamSidecar(_reqs(), timeout=None)
            except grpc.RpcError as exc:
                raise_for_rpc_error(exc, "StreamSidecar")
        check_response_header(resp.header, "StreamSidecar")
        return sidecar_result_from_pb(resp)

    def close(self) -> None:
        try:
            self.release_lease(resource="body")
        except Exception:
            pass
        if self._client is not None and (
            self._auto_recording_lease
            or "recording" in self._lease_epochs
            or self._has_recording_lease(self._client)
        ):
            try:
                self.release_lease(resource="recording")
            except Exception:
                pass
        client = self._client
        self._client = None
        self._spec = None
        self._lease_epoch = None
        self._lease_epochs.clear()
        self._auto_recording_lease = False
        if client is not None:
            self._stop_time_sync(client)
            try:
                client.close()
            except Exception:
                pass
