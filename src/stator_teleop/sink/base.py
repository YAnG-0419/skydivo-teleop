from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol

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


def verify_stop_confirmed(
    result: Any,
    *,
    level: str = "controlled_stop",
    requested_groups: Sequence[str] | None = None,
    allow_none: bool = False,
) -> None:
    """Verify that a Stop RPC result explicitly confirmed motion stopped.

    Requires aggregate ``stop_confirmed == "true"``, an ok status
    (``"succeeded"`` or ``"accepted"``), and no contradictory or missing
    ``per_group_confirmed`` entries when per-group confirmations are returned.
    """
    if result is None:
        if allow_none:
            return
        raise RuntimeError(f"Stop ({level}) returned no stop confirmation result")
    if not hasattr(result, "stop_confirmed"):
        if allow_none:
            return
        raise RuntimeError(
            f"Stop ({level}) returned result without stop_confirmed attribute: {type(result).__name__}"
        )
    status = getattr(result, "status", None)
    if status not in ("succeeded", "accepted"):
        detail = getattr(result, "error", "") or ""
        raise RuntimeError(
            f"Stop ({level}) did not succeed (status={status!r}, error={detail!r})"
        )
    stop_confirmed = getattr(result, "stop_confirmed", None)
    if stop_confirmed != "true":
        detail = getattr(result, "error", "") or ""
        raise RuntimeError(
            f"Stop ({level}) was not confirmed stopped "
            f"(stop_confirmed={stop_confirmed!r}, status={status!r}, error={detail!r})"
        )
    per_group = getattr(result, "per_group_confirmed", None)
    if isinstance(per_group, Mapping) and per_group:
        unconfirmed = {
            str(group): val for group, val in per_group.items() if val != "true"
        }
        if unconfirmed:
            raise RuntimeError(
                f"Stop ({level}) had unconfirmed per-group results: {unconfirmed}"
            )
        if requested_groups:
            missing = [g for g in requested_groups if g not in per_group]
            if missing:
                raise RuntimeError(
                    f"Stop ({level}) per_group_confirmed omitted requested groups: {missing}"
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
        traceparent: str | None = None,
    ) -> dict[str, Any]:
        del traceparent
        return {}

    def stream_sidecar(
        self,
        chunks: Any,
        *,
        live: bool = False,
        on_cancel_handle: Any = None,
        traceparent: str | None = None,
    ) -> dict[str, Any]:
        del chunks, live, on_cancel_handle, traceparent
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
        del source, code, severity, title, message, instance, ttl_s
        return None

    def clear_service_fault(
        self,
        *,
        source: str,
        code: str,
        instance: str = "",
    ) -> None:
        del source, code, instance
        return None

    def disconnect(self) -> None:
        return None

    @property
    def lease_error(self) -> Exception | None:
        return None

    def close(self) -> None: ...
