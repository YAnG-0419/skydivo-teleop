"""Shared sidecar placement, live stream opening, and typed finalization for RecordingCoordinator."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import shutil
from typing import Any

from stator_teleop.core import EventLevel, RecordingConfig
from stator_teleop.sink import (
    DEFAULT_RUN_DIR_SIDECAR_FILENAME,
    JsonlInputSidecar,
    LiveSidecarStream,
)

logger = logging.getLogger(__name__)


def is_run_dir_sentinel(path: Path | None) -> bool:
    return path is not None and str(path).strip().lower() == "run_dir"


def is_local_writable_dir(path: Path) -> bool:
    return path.is_dir() and os.access(path, os.W_OK | os.X_OK)


def cleanup_staging_dir(staging_dir: Path | None) -> None:
    if staging_dir is not None:
        shutil.rmtree(staging_dir, ignore_errors=True)


def close_detached_sidecar_resources(
    sidecar: JsonlInputSidecar | None,
    live_stream: LiveSidecarStream | None,
    staging_dir: Path | None,
    *,
    live_join_timeout_s: float = 0.5,
) -> None:
    """Best-effort close/abort/cleanup of detached sidecar resources."""
    if sidecar is not None:
        try:
            sidecar.close()
        except Exception:
            pass
    if live_stream is not None:
        try:
            live_stream.abort(join_timeout_s=live_join_timeout_s)
        except Exception:
            pass
    cleanup_staging_dir(staging_dir)


@dataclass(frozen=True, slots=True)
class SidecarFinalizeResult:
    """Typed outcome returned by the shared sidecar finalizer."""

    upload_res: dict[str, Any] | None = None
    sidecar_stats: dict[str, Any] | None = None
    manifest_path: str | None = None
    sidecar_origin: str | None = None
    error: Exception | None = None


def resolve_sidecar_placement(
    rec: RecordingConfig,
    *,
    effective_run_id: str,
    raw_run_dir: Any,
    sent_start_sidecar_path: bool,
) -> tuple[Path | None, str | None, str | None, bool]:
    run_dir_str = raw_run_dir.strip() if isinstance(raw_run_dir, str) else ""
    run_dir_path = Path(run_dir_str) if run_dir_str else None
    sidecar_dir = rec.sidecar_dir

    if sidecar_dir is None or is_run_dir_sentinel(sidecar_dir):
        wants_run_dir = is_run_dir_sentinel(sidecar_dir) or rec.sidecar_in_run_dir
        if not wants_run_dir or run_dir_path is None:
            return None, None, None, False
        if is_local_writable_dir(run_dir_path):
            local_path = (run_dir_path / DEFAULT_RUN_DIR_SIDECAR_FILENAME).resolve()
            return local_path, DEFAULT_RUN_DIR_SIDECAR_FILENAME, None, False
        if is_run_dir_sentinel(sidecar_dir):
            logger.warning(
                "Requested run_dir sidecar placement, but %s is not locally writable",
                run_dir_path,
            )
        return None, None, None, False

    local_path = (Path(sidecar_dir) / f"{effective_run_id}.jsonl").resolve()
    if run_dir_path is not None and not run_dir_path.is_dir():
        logger.info(
            "Cross-host recording detected (run_dir %s not mounted locally); "
            "keeping sidecar local at %s and marking teleop_sidecar_origin='remote_host'",
            run_dir_path,
            local_path,
        )
        return local_path, None, "remote_host", sent_start_sidecar_path

    if run_dir_path is not None:
        resolved_run_dir = run_dir_path.resolve()
        if local_path.is_relative_to(resolved_run_dir):
            rel_path = local_path.relative_to(resolved_run_dir).as_posix()
            return local_path, rel_path, None, False

    return local_path, str(local_path), None, False


def open_live_sidecar_for_run(
    run_id: str,
    *,
    local_path: Path | None,
    metadata: Mapping[str, Any],
    producer_id: str,
    stream_sidecar_fn: Callable[..., dict[str, Any]],
    episode_uuid: str | None = None,
    traceparent: str | None = None,
) -> tuple[JsonlInputSidecar, LiveSidecarStream]:
    live_ref: list[LiveSidecarStream] = []

    def _stream_live(chunks: Any) -> dict[str, Any]:
        cancel_cb = live_ref[0].set_cancel_callback if live_ref else None
        return stream_sidecar_fn(
            chunks,
            live=True,
            on_cancel_handle=cancel_cb,
            traceparent=traceparent,
        )

    live_stream = LiveSidecarStream(
        stream_fn=_stream_live,
        run_id=run_id,
        producer_id=producer_id,
        stream_name=DEFAULT_RUN_DIR_SIDECAR_FILENAME,
    )
    live_ref.append(live_stream)
    live_stream.start()
    try:
        sidecar = JsonlInputSidecar(
            local_path,
            run_id=run_id,
            metadata=metadata,
            episode_uuid=episode_uuid,
            on_line=live_stream.enqueue,
        )
    except Exception:
        live_stream.abort()
        raise
    return sidecar, live_stream


def finalize_sidecar(
    *,
    run_id: str,
    sidecar: JsonlInputSidecar | None,
    live_stream: LiveSidecarStream | None,
    staging_dir: Path | None,
    upload_sidecar_fn: Callable[..., dict[str, Any]],
    supports_upload: bool,
    record_event: Callable[[EventLevel, str, str], None],
    stream_name: str = DEFAULT_RUN_DIR_SIDECAR_FILENAME,
    use_stream_sidecar: bool = True,
    abort: bool = False,
    end_state: str = "finalizing",
    timeout_s: float = 10.0,
    traceparent: str | None = None,
    event_source: str = "sidecar",
    sidecar_origin: str | None = None,
    require_upload_on_mismatch: bool = False,
) -> SidecarFinalizeResult:
    """Single shared sidecar finalizer for watched, owned, and explicitly attached runs.

    Handles abort, dropped-line fallback upload, live EOF finish, EOF-failure local
    fallback retry even at zero counted drops (R14), and batch upload while forwarding
    episode traceparent (R13).
    """
    upload_res: dict[str, Any] | None = None
    sidecar_stats: dict[str, Any] | None = None
    manifest_path: str | None = None
    eff_origin = sidecar_origin
    final_error: Exception | None = None
    local_close_error: Exception | None = None

    try:
        if sidecar is not None:
            try:
                sidecar.close()
            except Exception as exc:
                local_close_error = exc
                logger.warning(
                    "Local sidecar close failed for %s: %s", run_id, local_close_error
                )

        if abort:
            if live_stream is not None:
                live_stream.abort(join_timeout_s=1.0)
                record_event(
                    "INFO",
                    event_source,
                    f"Closed live sidecar for {run_id} (remote state={end_state})",
                )
            return SidecarFinalizeResult(sidecar_origin=eff_origin)

        has_local_path = sidecar is not None and sidecar.path is not None
        local_fallback = (
            sidecar.path
            if local_close_error is None
            and sidecar is not None
            and sidecar.path is not None
            and sidecar.path.is_file()
            else None
        )

        live_matches = (
            live_stream is not None
            and run_id == live_stream.run_id
            and stream_name == DEFAULT_RUN_DIR_SIDECAR_FILENAME
        )
        if live_matches and live_stream is not None:
            sidecar_stats = live_stream.stats()
            dropped = int(sidecar_stats.get("dropped_chunks", 0))
            if (
                dropped > 0
                and has_local_path
                and (local_fallback is not None or local_close_error is not None)
            ):
                live_stream.abort(join_timeout_s=1.0)
                if local_close_error is not None or local_fallback is None:
                    err = local_close_error or RuntimeError(
                        f"Local sidecar fallback unavailable for {run_id}"
                    )
                    sidecar_stats["fallback_uploaded"] = False
                    sidecar_stats["complete"] = False
                    sidecar_stats["fallback_error"] = str(err)
                    sidecar_stats["local_close_error"] = str(err)
                    final_error = err
                    if staging_dir is None:
                        eff_origin = "remote_host"
                    record_event(
                        "WARN",
                        event_source,
                        f"Live sidecar dropped {dropped} lines for {run_id} and local "
                        f"fallback close failed ({err}); marking sidecar incomplete",
                    )
                else:
                    try:
                        upload_res = upload_sidecar_fn(
                            run_id=run_id,
                            payload=local_fallback.read_bytes(),
                            stream_name=stream_name,
                            traceparent=traceparent,
                        )
                        sidecar_stats["fallback_uploaded"] = True
                        sidecar_stats["complete"] = True
                        record_event(
                            "WARN",
                            event_source,
                            f"Live sidecar dropped {dropped} lines for {run_id}; "
                            "uploaded complete local fallback file",
                        )
                    except Exception as exc:
                        sidecar_stats["fallback_uploaded"] = False
                        sidecar_stats["complete"] = False
                        sidecar_stats["fallback_error"] = str(exc)
                        final_error = exc
                        if staging_dir is None:
                            eff_origin = "remote_host"
            else:
                try:
                    upload_res = live_stream.finish(timeout_s=timeout_s)
                    sidecar_stats = live_stream.stats()
                    if local_close_error is not None:
                        sidecar_stats["local_close_error"] = str(local_close_error)
                        record_event(
                            "WARN",
                            event_source,
                            f"Local sidecar close failed for {run_id}: {local_close_error}",
                        )
                    if int(sidecar_stats.get("dropped_chunks", 0)) > 0:
                        record_event(
                            "WARN",
                            event_source,
                            f"Live sidecar for {run_id} dropped "
                            f"{sidecar_stats['dropped_chunks']} lines "
                            "(no local fallback file)",
                        )
                except Exception as finish_exc:
                    sidecar_stats = live_stream.stats()
                    sidecar_stats["live_finish_error"] = str(finish_exc)
                    if local_close_error is not None:
                        sidecar_stats["local_close_error"] = str(local_close_error)
                    # R14: Even with zero counted drops, retry complete local copy while open.
                    if local_fallback is not None and supports_upload:
                        live_stream.abort(join_timeout_s=0.5)
                        try:
                            upload_res = upload_sidecar_fn(
                                run_id=run_id,
                                payload=local_fallback.read_bytes(),
                                stream_name=stream_name,
                                traceparent=traceparent,
                            )
                            sidecar_stats["fallback_uploaded"] = True
                            sidecar_stats["complete"] = True
                            record_event(
                                "WARN",
                                event_source,
                                f"Live sidecar finish failed for {run_id} ({finish_exc}); "
                                "uploaded complete local fallback file",
                            )
                        except Exception as fb_exc:
                            sidecar_stats["fallback_uploaded"] = False
                            sidecar_stats["complete"] = False
                            sidecar_stats["fallback_error"] = str(fb_exc)
                            final_error = fb_exc
                            if staging_dir is None:
                                eff_origin = "remote_host"
                    else:
                        sidecar_stats["complete"] = False
                        if (
                            local_close_error is not None
                            and has_local_path
                            and supports_upload
                        ):
                            live_stream.abort(join_timeout_s=0.5)
                            sidecar_stats["fallback_uploaded"] = False
                            sidecar_stats["fallback_error"] = str(local_close_error)
                            final_error = local_close_error
                            record_event(
                                "WARN",
                                event_source,
                                f"Live sidecar finish failed for {run_id} ({finish_exc}) "
                                f"and local fallback close failed ({local_close_error}); "
                                "marking sidecar incomplete",
                            )
                        else:
                            final_error = finish_exc
                        if staging_dir is None:
                            eff_origin = "remote_host"
        elif live_stream is not None and require_upload_on_mismatch:
            sidecar_stats = live_stream.stats()
            live_stream.abort(join_timeout_s=0.5)
            if local_close_error is not None:
                sidecar_stats["fallback_uploaded"] = False
                sidecar_stats["complete"] = False
                sidecar_stats["fallback_error"] = str(local_close_error)
                sidecar_stats["local_close_error"] = str(local_close_error)
                final_error = local_close_error
            elif local_fallback is None:
                sidecar_stats["complete"] = False
                final_error = RuntimeError(
                    "Cannot re-upload live-only sidecar to a different run_id or stream_name"
                )
            else:
                try:
                    upload_res = upload_sidecar_fn(
                        run_id=run_id,
                        payload=local_fallback.read_bytes(),
                        stream_name=stream_name,
                        traceparent=traceparent,
                    )
                    sidecar_stats["fallback_uploaded"] = True
                    sidecar_stats["complete"] = True
                except Exception as exc:
                    sidecar_stats["fallback_uploaded"] = False
                    sidecar_stats["complete"] = False
                    sidecar_stats["fallback_error"] = str(exc)
                    final_error = exc
        elif use_stream_sidecar and has_local_path:
            if local_close_error is not None:
                sidecar_stats = {
                    "complete": False,
                    "fallback_uploaded": False,
                    "fallback_error": str(local_close_error),
                    "local_close_error": str(local_close_error),
                }
                final_error = local_close_error
                if staging_dir is None:
                    eff_origin = "remote_host"
            elif local_fallback is not None:
                try:
                    upload_res = upload_sidecar_fn(
                        run_id=run_id,
                        payload=local_fallback.read_bytes(),
                        stream_name=stream_name,
                        traceparent=traceparent,
                    )
                except Exception as exc:
                    final_error = exc
                    if staging_dir is None:
                        eff_origin = "remote_host"
        elif local_close_error is not None:
            sidecar_stats = {
                "complete": False,
                "local_close_error": str(local_close_error),
            }
            final_error = local_close_error
    finally:
        cleanup_staging_dir(staging_dir)

    if upload_res is not None:
        upload_record = dict(upload_res)
        if sidecar_stats is not None:
            upload_record["sidecar_stats"] = dict(sidecar_stats)
            upload_record["dropped_chunks"] = int(
                sidecar_stats.get("dropped_chunks", 0)
            )
            upload_record["complete"] = bool(sidecar_stats.get("complete", True))
        manifest_path = str(upload_record.get("relative_path") or "") or None
        upload_res = upload_record

    return SidecarFinalizeResult(
        upload_res=upload_res,
        sidecar_stats=sidecar_stats,
        manifest_path=manifest_path,
        sidecar_origin=eff_origin,
        error=final_error,
    )
