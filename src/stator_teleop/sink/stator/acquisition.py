"""DataAcquisitionService and sidecar streaming adapter over stator-client."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import inspect
from typing import Any

from stator.core.acquisition import (
    AcquisitionStatus,
    SidecarChunk,
    SidecarResult,
)
from stator_teleop.core import (
    EpisodeKind,
    EpisodeOutcome,
    RetentionPolicy,
    validate_traceparent,
)

from ..sidecar import DEFAULT_RUN_DIR_SIDECAR_FILENAME
from .transport import StatorTransport, sanitize_producer_id


def acquisition_status_to_dict(status: AcquisitionStatus) -> dict[str, Any]:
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


def sidecar_result_to_dict(result: SidecarResult) -> dict[str, Any]:
    return {
        "run_id": result.run_id,
        "relative_path": result.relative_path,
        "bytes_written": int(result.bytes_written),
        "sha256_hex": result.sha256_hex,
    }


def _callable_accepts_kwarg(fn: Any, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg_name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


class StatorAcquisition:
    """Routes recording lifecycle and live/batch sidecars directly through DataAcquisitionClient."""

    def __init__(self, transport: StatorTransport) -> None:
        self._transport = transport

    @property
    def sidecar_producer_id(self) -> str:
        return sanitize_producer_id(self._transport.client_id)

    @property
    def supports_live_sidecar(self) -> bool:
        client = self._transport.client
        if client is None:
            return False
        acq = getattr(client, "acquisition", None)
        if acq is None:
            return False
        return callable(getattr(acq, "stream_sidecar", None))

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
        client = self._transport.require_client()
        validated_tp = (
            validate_traceparent(traceparent) if traceparent is not None else None
        )
        acquired_here = self._transport.acquire_recording_lease(
            client,
            auto_renew=True,
            allow_handoff_while_recording=False,
        )
        if acquired_here:
            self._transport.auto_recording_lease = True

        merged_metadata: dict[str, Any] | None = (
            dict(metadata) if metadata is not None else None
        )
        if contains_recovery is not None or failure_mode is not None:
            merged_metadata = dict(merged_metadata or {})
            if contains_recovery is not None:
                merged_metadata.setdefault("contains_recovery", bool(contains_recovery))
            if failure_mode is not None:
                merged_metadata.setdefault("failure_mode", failure_mode)

        effective_task_desc = task_description if task_description is not None else task
        acq_kwargs: dict[str, Any] = {
            "run_id": run_id or "",
            "collection_mode": collection_mode,
            "task": (task if task is not None else effective_task_desc) or "",
            "task_id": task_id or "",
            "scene_id": scene_id or "",
            "operator_id": operator_id or "",
            "assignment_id": assignment_id or "",
            "episode_kind": episode_kind,
            "retention_policy": retention_policy,
            "require_action_source": bool(require_action_source),
            "tags": dict(tags) if tags is not None else None,
            "metadata": merged_metadata,
        }
        if effective_task_desc is not None and _callable_accepts_kwarg(
            client.acquisition.start, "task_description"
        ):
            acq_kwargs["task_description"] = effective_task_desc
        if validated_tp is not None:
            acq_kwargs["trace_id"] = validated_tp
            acq_kwargs["traceparent"] = validated_tp

        try:
            status = client.acquisition.start(**acq_kwargs)
        except Exception:
            if acquired_here:
                self._transport.release_recording_lease_best_effort(client)
            raise
        return acquisition_status_to_dict(status)

    def mark_recording(
        self,
        kind: str,
        payload: Mapping[str, Any] | None = None,
        *,
        expected_run_id: str | None = None,
    ) -> dict[str, Any]:
        client = self._transport.require_client()
        mark_kwargs: dict[str, Any] = {
            "payload": dict(payload or {}),
            "expected_run_id": expected_run_id or "",
        }
        if (
            not self._transport.has_recording_lease(client)
            and self._transport.has_body_lease(client)
            and _callable_accepts_kwarg(client.acquisition.mark_event, "lease_resource")
        ):
            mark_kwargs["lease_resource"] = "body"
            if _callable_accepts_kwarg(client.acquisition.mark_event, "lease_epoch"):
                body_epoch = self._transport.lease_epochs.get("body")
                lease_for = getattr(client, "lease_for", None)
                if callable(lease_for):
                    body_info = lease_for("body")
                    if body_info is not None:
                        body_epoch = int(body_info.lease_epoch)
                if body_epoch is not None and body_epoch > 0:
                    mark_kwargs["lease_epoch"] = int(body_epoch)
        res = client.acquisition.mark_event(kind, **mark_kwargs)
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
        client = self._transport.require_client()
        acquired_temp = self._transport.acquire_recording_lease(
            client,
            auto_renew=False,
            allow_handoff_while_recording=True,
        )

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
            if acquired_temp or self._transport.auto_recording_lease:
                self._transport.release_recording_lease_best_effort(client)
        return acquisition_status_to_dict(status)

    def cancel_recording(
        self,
        *,
        expected_run_id: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        client = self._transport.require_client()
        acquired_temp = self._transport.acquire_recording_lease(
            client,
            auto_renew=False,
            allow_handoff_while_recording=True,
        )

        succeeded = False
        terminal = False
        try:
            status = client.acquisition.cancel(
                expected_run_id=expected_run_id or "",
                reason=reason or "",
            )
            succeeded = True
            terminal = status.summary.state not in (
                "starting",
                "recording",
                "finalizing",
            )
        finally:
            if (succeeded and terminal and self._transport.auto_recording_lease) or (
                acquired_temp and not self._transport.auto_recording_lease
            ):
                self._transport.release_recording_lease_best_effort(client)
        return acquisition_status_to_dict(status)

    def status_recording(self, *, run_id: str = "") -> dict[str, Any]:
        client = self._transport.require_client()
        status = client.acquisition.get_status(run_id=run_id)
        return acquisition_status_to_dict(status)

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
        client = self._transport.require_client()
        upload_kwargs: dict[str, Any] = {
            "run_id": run_id,
            "producer_id": sanitize_producer_id(
                producer_id or self._transport.client_id
            ),
            "stream_name": stream_name,
            "payload": payload,
            "media_type": media_type,
            "chunk_size": chunk_size,
        }
        if traceparent is not None:
            validated_tp = validate_traceparent(traceparent)
            upload_kwargs["trace_id"] = validated_tp
            upload_kwargs["traceparent"] = validated_tp
        res = client.acquisition.upload_sidecar(**upload_kwargs)
        return sidecar_result_to_dict(res)

    def stream_sidecar(
        self,
        chunks: Iterable[SidecarChunk],
        *,
        live: bool = False,
        on_cancel_handle: Callable[[Callable[[], None] | None], None] | None = None,
        traceparent: str | None = None,
    ) -> dict[str, Any]:
        client = self._transport.require_client()
        stream_kwargs: dict[str, Any] = {
            "live": live,
            "on_cancel_handle": on_cancel_handle,
        }
        if traceparent is not None:
            validated_tp = validate_traceparent(traceparent)
            stream_kwargs["trace_id"] = validated_tp
            stream_kwargs["traceparent"] = validated_tp
        res = client.acquisition.stream_sidecar(chunks, **stream_kwargs)
        return sidecar_result_to_dict(res)
