from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from stator_teleop.core import (
    AcquireMode,
    ArmControlSpace,
    ArmSide,
    EmbodimentProfile,
    EpisodeKind,
    EpisodeOutcome,
    RetentionPolicy,
    RobotStateSnapshot,
    TeleopCommand,
)


class ControlSink(Protocol):
    """Robot control & Bronze recording transport boundary (implemented over stator-client)."""

    def connect(self) -> None: ...

    def check_capabilities(
        self,
        arm_groups: Sequence[str],
        hand_groups: Sequence[str],
        *,
        arm_spaces: Mapping[str, ArmControlSpace] | None = None,
    ) -> dict[str, Any]: ...

    def acquire_lease(
        self,
        *,
        resource: str = "body",
        mode: AcquireMode = "exclusive",
        stop_on_takeover: bool = True,
    ) -> int: ...

    def release_lease(self, *, resource: str = "body") -> None: ...

    def observe(
        self, arm_groups: Sequence[str], hand_groups: Sequence[str]
    ) -> RobotStateSnapshot: ...

    def start_servo(self, groups: Sequence[str], *, ttl_s: float) -> None: ...

    def send_servo(self, command: TeleopCommand) -> None: ...

    def cancel_servo(self, *, only_if_in_flight: bool = False) -> None:
        del only_if_in_flight
        return None

    def stop(
        self, level: str = "controlled_stop", groups: Sequence[str] | None = None
    ) -> None: ...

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
        require_action_source: bool = False,
    ) -> dict[str, Any]: ...

    def mark_recording(
        self,
        kind: str,
        payload: Mapping[str, Any] | None = None,
        *,
        expected_run_id: str | None = None,
    ) -> dict[str, Any]: ...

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
    ) -> dict[str, Any]: ...

    def cancel_recording(
        self,
        *,
        expected_run_id: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        return {}

    def status_recording(self, *, run_id: str = "") -> dict[str, Any]:
        return {}

    def upload_sidecar(
        self,
        *,
        run_id: str,
        payload: bytes,
        stream_name: str = "teleop_input.jsonl",
        producer_id: str | None = None,
        media_type: str = "application/jsonl",
        chunk_size: int = 64 * 1024,
    ) -> dict[str, Any]:
        return {}

    def stream_sidecar(
        self,
        chunks: Any,
        *,
        live: bool = False,
        on_cancel_handle: Any = None,
    ) -> dict[str, Any]:
        del chunks, live, on_cancel_handle
        return {}

    def watch_acquisition(self, *, rate_hz: float = 10.0) -> Any:
        del rate_hz
        return None

    def inspect(self) -> dict[str, Any]:
        return {}

    def describe_profile(
        self,
        *,
        control_space_override: ArmControlSpace
        | Mapping[ArmSide, ArmControlSpace]
        | None = None,
    ) -> EmbodimentProfile | None:
        del control_space_override
        return None

    def time_sync_metadata(self) -> dict[str, Any] | None:
        return None

    def list_tools(self) -> tuple[str, ...]:
        return ()

    def call_tool(
        self, name: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]: ...

    def disconnect(self) -> None:
        return None

    @property
    def lease_error(self) -> Exception | None:
        return None

    def close(self) -> None: ...
