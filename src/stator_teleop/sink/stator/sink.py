"""Public StatorControlSink facade composing transport, servo, and acquisition adapters."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Literal

from stator.core.acquisition import SidecarChunk
from stator.core.control import JointVector, OperationResult
from stator.core.geometry import Stamp
from stator.core.state import ImageBatch, StateSnapshot
from stator.core.tls import TlsConfig
from stator_teleop.core import (
    AcquireMode,
    ArmControlSpace,
    ArmSide,
    EmbodimentProfile,
    EpisodeKind,
    EpisodeOutcome,
    RetentionPolicy,
    RobotStateSnapshot,
    ServoTelemetry,
    TeleopCommand,
    TlsSettings,
)

from ..base import verify_stop_confirmed
from ..sidecar import DEFAULT_RUN_DIR_SIDECAR_FILENAME
from .acquisition import StatorAcquisition
from .servo import StatorServo
from .transport import (
    DEFAULT_TIME_SYNC_INITIAL_SAMPLES,
    DEFAULT_TIME_SYNC_INTERVAL_S,
    StatorTransport,
    _AcquisitionWatchStream,
)


class StatorControlSink:
    """ControlSink implementation over stator.client.RobotClient."""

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
        time_sync_interval_s: float = DEFAULT_TIME_SYNC_INTERVAL_S,
        time_sync_initial_samples: int = DEFAULT_TIME_SYNC_INITIAL_SAMPLES,
        servo_reply_timeout_s: float | None = None,
    ) -> None:
        self._transport = StatorTransport(
            target=target,
            client_id=client_id,
            lease_s=lease_s,
            rpc_timeout_s=rpc_timeout_s,
            client_factory=client_factory,
            tls=tls,
            time_sync_enabled=time_sync_enabled,
            time_sync_interval_s=time_sync_interval_s,
            time_sync_initial_samples=time_sync_initial_samples,
        )
        self._servo_ctl = StatorServo(
            self._transport,
            servo_reply_timeout_s=servo_reply_timeout_s,
        )
        self._acquisition = StatorAcquisition(self._transport)

    def __enter__(self) -> StatorControlSink:
        self.connect()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def connect(self) -> None:
        if self._transport.client is not None:
            self.disconnect()
        self._transport.connect()

    def detach_connection(self) -> Callable[[], None]:
        """Atomically detach current servo and client into an instance-bound teardown closure."""
        servo = self._servo_ctl.detach_servo()
        client = self._transport.detach_client()

        def _teardown() -> None:
            self._servo_ctl.close_detached_servo(
                servo, suppress_errors=True, cancel=True
            )
            self._transport.close_detached_client(client)

        return _teardown

    def disconnect(self) -> None:
        """Tear down servo, time sync, and client safely so connect() can be retried cleanly."""
        self.detach_connection()()

    def describe_spec(self) -> Any:
        return self._transport.describe_spec()

    def describe_profile(
        self,
        *,
        control_space_override: ArmControlSpace
        | Mapping[ArmSide, ArmControlSpace]
        | None = None,
    ) -> EmbodimentProfile:
        return self._transport.describe_profile(
            control_space_override=control_space_override
        )

    def time_sync_metadata(self) -> dict[str, Any] | None:
        return self._transport.time_sync_metadata()

    @property
    def lease_error(self) -> Exception | None:
        return self._transport.lease_error

    def list_tools(self) -> tuple[str, ...]:
        return self._transport.list_tools()

    def call_tool(
        self, name: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        return self._transport.call_tool(name, payload)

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
        self._transport.trigger_service_fault(
            source=source,
            code=code,
            severity=severity,
            title=title,
            message=message,
            instance=instance,
            ttl_s=ttl_s,
        )

    def clear_service_fault(
        self,
        *,
        source: str,
        code: str,
        instance: str = "",
    ) -> None:
        self._transport.clear_service_fault(
            source=source,
            code=code,
            instance=instance,
        )

    def inspect(self) -> dict[str, Any]:
        return self._transport.inspect()

    def check_capabilities(
        self,
        arm_groups: Sequence[str],
        hand_groups: Sequence[str],
        *,
        arm_spaces: Mapping[str, ArmControlSpace] | None = None,
    ) -> dict[str, Any]:
        return self._transport.check_capabilities(
            arm_groups, hand_groups, arm_spaces=arm_spaces
        )

    def acquire_lease(
        self,
        *,
        resource: str = "body",
        mode: AcquireMode = "exclusive",
        stop_on_takeover: bool = True,
    ) -> int:
        return self._transport.acquire_lease(
            resource=resource,
            mode=mode,
            stop_on_takeover=stop_on_takeover,
        )

    def release_lease(self, *, resource: str = "body") -> None:
        try:
            if resource in ("body", "all"):
                self._servo_ctl.close_servo(suppress_errors=True, cancel=True)
        finally:
            self._transport.release_lease(resource=resource)

    def observe(
        self, arm_groups: Sequence[str], hand_groups: Sequence[str]
    ) -> RobotStateSnapshot:
        return self._servo_ctl.observe(arm_groups, hand_groups)

    def revoke_joint_lease(self, epoch: int) -> bool:
        """Release only this command's epoch, never issue an unscoped Stop."""
        result = self._transport.revoke_body_epoch(epoch)
        if result is None:
            # A server with no active groups can release without a Stop summary.
            return False
        verify_stop_confirmed(result)
        return True

    def joint_snapshot(self, groups: Sequence[str]) -> StateSnapshot:
        """Retain named samples, individual timestamps, faults and lease epochs."""
        return self._transport.require_client().observe(
            groups=groups, include_image_manifest=False
        )

    def rgb_images(self, sensors: Sequence[str]) -> ImageBatch:
        return self._transport.require_client().get_images(
            sensors=sensors, rgb_format="jpeg", use_cache=False
        )

    def move_joints(
        self,
        groups: Mapping[str, Mapping[str, float]],
        *,
        stamp: Stamp,
        duration_s: float,
        max_age_s: float,
        dry_run: bool,
    ) -> OperationResult:
        targets = {
            group: JointVector(
                positions=tuple(q.values()), joints=tuple(q), units=("rad",) * len(q)
            )
            for group, q in groups.items()
        }
        return self._transport.require_client().move_ptp(
            targets,
            duration_s=duration_s,
            obs_stamp=stamp,
            stale_after_s=max_age_s,
            wait=True,
            dry_run=dry_run,
        )

    def start_servo(
        self,
        groups: Sequence[str],
        *,
        ttl_s: float,
        reply_timeout_s: float | None = None,
    ) -> None:
        self._servo_ctl.start_servo(
            groups, ttl_s=ttl_s, reply_timeout_s=reply_timeout_s
        )

    def send_servo(self, command: TeleopCommand) -> None:
        self._servo_ctl.send_servo(command)

    def cancel_servo(self, *, only_if_in_flight: bool = False) -> None:
        self._servo_ctl.cancel_servo(only_if_in_flight=only_if_in_flight)

    def servo_stats(self) -> ServoTelemetry | None:
        return self._servo_ctl.servo_stats()

    def stop(
        self, level: str = "controlled_stop", groups: Sequence[str] | None = None
    ) -> None:
        self._servo_ctl.stop(level, groups=groups)

    def start_recording(
        self,
        *,
        run_id: str | None = None,
        collection_mode: str = "teleop",
        task: str | None = None,
        task_id: str | None = None,
        task_description: str | None = None,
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
        require_action_source: bool = False,
    ) -> dict[str, Any]:
        return self._acquisition.start_recording(
            run_id=run_id,
            collection_mode=collection_mode,
            task=task,
            task_id=task_id,
            task_description=task_description,
            operator_id=operator_id,
            tags=tags,
            metadata=metadata,
            episode_kind=episode_kind,
            contains_recovery=contains_recovery,
            failure_mode=failure_mode,
            retention_policy=retention_policy,
            assignment_id=assignment_id,
            scene_id=scene_id,
            traceparent=traceparent,
            require_action_source=require_action_source,
        )

    def mark_recording(
        self,
        kind: str,
        payload: Mapping[str, Any] | None = None,
        *,
        expected_run_id: str | None = None,
    ) -> dict[str, Any]:
        return self._acquisition.mark_recording(
            kind, payload=payload, expected_run_id=expected_run_id
        )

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
        return self._acquisition.stop_recording(
            outcome=outcome,
            outcome_reason=outcome_reason,
            tags_update=tags_update,
            metadata_update=metadata_update,
            diagnose=diagnose,
            expected_run_id=expected_run_id,
            episode_kind=episode_kind,
            contains_recovery=contains_recovery,
            failure_mode=failure_mode,
            retention_policy=retention_policy,
            assignment_id=assignment_id,
            sidecar_drain_timeout_s=sidecar_drain_timeout_s,
        )

    def cancel_recording(
        self,
        *,
        expected_run_id: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        return self._acquisition.cancel_recording(
            expected_run_id=expected_run_id, reason=reason
        )

    def status_recording(self, *, run_id: str = "") -> dict[str, Any]:
        return self._acquisition.status_recording(run_id=run_id)

    def upload_sidecar(
        self,
        *,
        run_id: str,
        payload: bytes,
        stream_name: str = DEFAULT_RUN_DIR_SIDECAR_FILENAME,
        producer_id: str | None = None,
        media_type: str = "application/jsonl",
        chunk_size: int = 64 * 1024,
        traceparent: str | None = None,
    ) -> dict[str, Any]:
        return self._acquisition.upload_sidecar(
            run_id=run_id,
            payload=payload,
            stream_name=stream_name,
            producer_id=producer_id,
            media_type=media_type,
            chunk_size=chunk_size,
            traceparent=traceparent,
        )

    @property
    def sidecar_producer_id(self) -> str:
        return self._acquisition.sidecar_producer_id

    @property
    def supports_live_sidecar(self) -> bool:
        return self._acquisition.supports_live_sidecar

    def watch_acquisition(
        self,
        *,
        rate_hz: float = 10.0,
    ) -> _AcquisitionWatchStream | None:
        return self._transport.watch_acquisition(rate_hz=rate_hz)

    def stream_sidecar(
        self,
        chunks: Iterable[SidecarChunk],
        *,
        live: bool = False,
        on_cancel_handle: Callable[[Callable[[], None] | None], None] | None = None,
        traceparent: str | None = None,
    ) -> dict[str, Any]:
        return self._acquisition.stream_sidecar(
            chunks,
            live=live,
            on_cancel_handle=on_cancel_handle,
            traceparent=traceparent,
        )

    def close(self) -> None:
        try:
            self.release_lease(resource="body")
        except Exception:
            pass
        client = self._transport.client
        if client is not None and (
            self._transport.auto_recording_lease
            or "recording" in self._transport.lease_epochs
            or self._transport.has_recording_lease(client)
        ):
            try:
                self.release_lease(resource="recording")
            except Exception:
                pass
        self._servo_ctl.close_servo(suppress_errors=True, cancel=True)
        self._transport.disconnect_client()
