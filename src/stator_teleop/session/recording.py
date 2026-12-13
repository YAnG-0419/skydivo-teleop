"""Serialized off-tick recording, sidecar streaming, marker worker, and acquisition auto-follow."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from typing import Any

from stator_teleop.core import (
    AcquisitionStateEvent,
    ArmInputFrame,
    ArmSide,
    EmbodimentProfile,
    EpisodeKind,
    EpisodeOutcome,
    EventLevel,
    HandInputFrame,
    RetentionPolicy,
    SessionConfig,
    TeleopCommand,
    TriggerEvent,
    generate_traceparent,
    validate_traceparent,
)
from stator_teleop.session.telemetry import SessionStats, trace_scope_cm
from stator_teleop.sink import (
    DEFAULT_RUN_DIR_SIDECAR_FILENAME,
    ControlSink,
    JsonlInputSidecar,
    LiveSidecarStream,
)

logger = logging.getLogger(__name__)


def _is_run_dir_sentinel(path: Path | None) -> bool:
    return path is not None and str(path).strip().lower() == "run_dir"


def _is_local_writable_dir(path: Path) -> bool:
    return path.is_dir() and os.access(path, os.W_OK | os.X_OK)


@dataclass(frozen=True, slots=True)
class RecordingErrorEvent:
    exc: Exception
    context: str


class RecordingCoordinator:
    """Owns all episode recording, sidecar I/O, marker worker, and acquisition watcher state.

    Keeps blocking recording RPCs and sidecar drains strictly off the 60 Hz ``step()`` tick
    via a single-threaded serialized recording worker queue, while preserving direct
    synchronous ``start_episode()`` / ``stop_episode()`` / ``cancel_episode()`` calls.
    """

    def __init__(
        self,
        *,
        sink: ControlSink,
        stats: SessionStats,
        get_config: Callable[[], SessionConfig],
        get_profile: Callable[[], EmbodimentProfile],
        is_connected: Callable[[], bool],
        is_closed: Callable[[], bool],
        ensure_trace_id: Callable[[], str],
        record_event: Callable[[EventLevel, str, str], None],
        set_recording_started: Callable[[float | None], None],
        input_device_names: Callable[[], dict[str, Any]],
        hand_retargeter_metadata: Callable[[], dict[str, Any]],
        reset_hand_retargeters: Callable[[Sequence[ArmSide] | None], None],
    ) -> None:
        self._sink = sink
        self._stats = stats
        self._get_config = get_config
        self._get_profile = get_profile
        self._is_connected = is_connected
        self._is_closed = is_closed
        self._ensure_trace_id = ensure_trace_id
        self._record_event = record_event
        self._set_recording_started = set_recording_started
        self._input_device_names = input_device_names
        self._hand_retargeter_metadata = hand_retargeter_metadata
        self._reset_hand_retargeters = reset_hand_retargeters

        self.recording_active: bool = False
        self.active_run_id: str | None = None
        self.active_episode_uuid: str | None = None
        self.active_traceparent: str | None = None
        self.sidecar: JsonlInputSidecar | None = None
        self.sidecar_lock = threading.RLock()
        self.live_sidecar: LiveSidecarStream | None = None
        self._active_sidecar_manifest_path: str | None = None
        self._active_sidecar_origin: str | None = None
        self._clear_start_sidecar_path: bool = False
        self._sidecar_staging_dir: Path | None = None
        self._sidecar_stream_enabled: bool = False
        self._attached_run_id: str | None = None
        self._attached_episode_uuid: str | None = None
        self._attached_seen_active: bool = False
        self._teleop_starting_recording: bool = False
        self._completed_sidecar_runs: deque[str] = deque(maxlen=128)
        self._sidecar_uploads: list[dict[str, Any]] = []
        self._interrupted_run_id: str | None = None
        self._last_sidecar_arm_stamp: dict[ArmSide, float] = {}

        # Acquisition state watcher (Hub-and-Spoke live sidecar auto-follow).
        self._acq_watch_lock = threading.Lock()
        self._acq_watch_stop: threading.Event | None = None
        self._acq_watch_stream: Any | None = None
        self.acq_watch_thread: threading.Thread | None = None
        self._acq_watch_generation: int = 0

        # Background marker worker.
        self._marker_cond = threading.Condition()
        self._marker_queue: deque[
            tuple[str, dict[str, Any], str, str | None] | None
        ] = deque()
        self._marker_in_flight: int = 0
        self._marker_thread: threading.Thread | None = None
        self._marker_stopped: bool = False
        self._marker_max_queue: int = 256

        # F5: Single-threaded serialized recording worker for off-tick start/stop/drain.
        self._op_exec_lock = threading.RLock()
        self._op_cond = threading.Condition()
        self._op_queue: deque[tuple[str, Callable[[], None]] | None] = deque()
        self._op_in_flight: int = 0
        self._op_pending_starts: int = 0
        self._op_thread: threading.Thread | None = None
        self._op_stopped: bool = False
        self._pending_errors: deque[RecordingErrorEvent] = deque(maxlen=32)

    @property
    def attached_run_id(self) -> str | None:
        with self.sidecar_lock:
            return self._attached_run_id

    @property
    def sidecar_uploads(self) -> tuple[dict[str, Any], ...]:
        with self.sidecar_lock:
            return tuple(dict(entry) for entry in self._sidecar_uploads)

    @property
    def recording_active_or_starting(self) -> bool:
        with self._op_cond:
            pending_start = self._op_pending_starts > 0
        return self.recording_active or self._teleop_starting_recording or pending_start

    @property
    def interrupted_run_id(self) -> str | None:
        with self.sidecar_lock:
            return self._interrupted_run_id

    def pop_interrupted_run_id(self) -> str | None:
        with self.sidecar_lock:
            run_id = self._interrupted_run_id
            self._interrupted_run_id = None
            return run_id

    def effective_recording_status(self) -> tuple[bool, str | None, str | None]:
        with self.sidecar_lock:
            if self.recording_active:
                return True, self.active_run_id, self.active_episode_uuid
            if self._attached_run_id is not None:
                return True, self._attached_run_id, self._attached_episode_uuid
            return False, None, None

    def reset_for_start(self) -> None:
        with self._marker_cond:
            self._marker_stopped = False
        with self._op_cond:
            self._op_stopped = False

    # ------------------------------------------------------------------
    # Hot-path non-blocking sidecar writers (called inside step())
    # ------------------------------------------------------------------

    def write_arm_samples(self, arm_samples: Mapping[ArmSide, ArmInputFrame]) -> None:
        with self.sidecar_lock:
            if self.sidecar is not None and not self.sidecar.closed:
                for side, sample in arm_samples.items():
                    if self._last_sidecar_arm_stamp.get(side) != sample.stamp_s:
                        self._last_sidecar_arm_stamp[side] = sample.stamp_s
                        self.sidecar.write_arm(sample)

    def write_hand_samples(
        self, hand_samples: Mapping[ArmSide, HandInputFrame]
    ) -> None:
        with self.sidecar_lock:
            if self.sidecar is not None and not self.sidecar.closed:
                for sample in hand_samples.values():
                    self.sidecar.write_hand(sample)

    def write_trigger(self, event: TriggerEvent) -> None:
        with self.sidecar_lock:
            if self.sidecar is not None and not self.sidecar.closed:
                self.sidecar.write_trigger(event)

    def record_command(self, tick_s: float, command: TeleopCommand) -> None:
        with self.sidecar_lock:
            if self.sidecar is not None and not self.sidecar.closed:
                self.sidecar.record_command(tick_s, command)

    # ------------------------------------------------------------------
    # F5 Serialized off-tick recording worker
    # ------------------------------------------------------------------

    def _ensure_op_worker_locked(self) -> None:
        if self._op_thread is not None and self._op_thread.is_alive():
            return
        thread = threading.Thread(
            target=self._op_worker_loop,
            name="teleop-recording-worker",
            daemon=True,
        )
        self._op_thread = thread
        thread.start()

    def _op_worker_loop(self) -> None:
        while True:
            with self._op_cond:
                while not self._op_queue:
                    self._op_cond.wait()
                item = self._op_queue.popleft()
            if item is None:
                return
            context, fn = item
            try:
                fn()
            except Exception as exc:
                with self._op_cond:
                    self._pending_errors.append(
                        RecordingErrorEvent(exc=exc, context=context)
                    )
            finally:
                with self._op_cond:
                    self._op_in_flight = max(0, self._op_in_flight - 1)
                    if context == "start_episode":
                        self._op_pending_starts = max(0, self._op_pending_starts - 1)
                    if self._op_in_flight == 0:
                        self._op_cond.notify_all()

    def _enqueue_op(self, context: str, fn: Callable[[], None]) -> bool:
        with self._op_cond:
            if self._op_stopped or self._is_closed():
                return False
            self._ensure_op_worker_locked()
            self._op_queue.append((context, fn))
            self._op_in_flight += 1
            if context == "start_episode":
                self._op_pending_starts += 1
            self._op_cond.notify_all()
            return True

    def enqueue_start_episode(
        self,
        *,
        run_id: str | None = None,
        extra_tags: Mapping[str, str] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
        trigger_event: TriggerEvent | None = None,
    ) -> bool:
        tags_copy = dict(extra_tags) if extra_tags is not None else None
        meta_copy = dict(extra_metadata) if extra_metadata is not None else None

        def _run() -> None:
            if self._is_closed() or not self._is_connected() or self.recording_active:
                return
            self.start_episode(
                run_id=run_id,
                extra_tags=tags_copy,
                extra_metadata=meta_copy,
            )
            if trigger_event is not None:
                self.write_trigger(trigger_event)

        return self._enqueue_op("start_episode", _run)

    def enqueue_stop_episode(
        self,
        *,
        outcome: EpisodeOutcome = "success",
        outcome_reason: str | None = None,
    ) -> bool:
        def _run() -> None:
            if not self.recording_active:
                return
            self.stop_episode(
                outcome=outcome,
                outcome_reason=outcome_reason,
            )

        return self._enqueue_op("stop_episode", _run)

    def enqueue_attach_sidecar(self, run_id: str) -> bool:
        def _run() -> None:
            if (
                self._is_closed()
                or not self._is_connected()
                or self.recording_active
                or self.attached_run_id is not None
            ):
                return
            self.attach_sidecar(run_id)

        return self._enqueue_op("attach_sidecar", _run)

    def enqueue_cleanup_orphaned(self, interrupted_run_id: str) -> bool:
        def _run() -> None:
            if self._is_closed() or not self._is_connected():
                return
            self.cleanup_orphaned_recording(interrupted_run_id)

        return self._enqueue_op("cleanup_orphaned_recording", _run)

    def drain_errors(self) -> list[RecordingErrorEvent]:
        with self._op_cond:
            if not self._pending_errors:
                return []
            out = list(self._pending_errors)
            self._pending_errors.clear()
            return out

    def flush_ops(self, timeout_s: float = 5.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._op_cond:
            while self._op_in_flight > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._op_cond.wait(timeout=remaining)
            return True

    def _discard_queued_ops(self) -> None:
        with self._op_cond:
            dropped = 0
            dropped_starts = 0
            kept: deque[tuple[str, Callable[[], None]] | None] = deque()
            for item in self._op_queue:
                if item is None:
                    kept.append(None)
                else:
                    dropped += 1
                    if item[0] == "start_episode":
                        dropped_starts += 1
            self._op_queue = kept
            if dropped:
                self._op_in_flight = max(0, self._op_in_flight - dropped)
                self._op_pending_starts = max(
                    0, self._op_pending_starts - dropped_starts
                )
                self._op_cond.notify_all()

    def stop_worker(self, timeout_s: float = 2.0) -> None:
        with self._op_cond:
            self._op_stopped = True
            worker = self._op_thread
            if worker is None:
                return
            self._op_queue.append(None)
            self._op_cond.notify_all()
        if worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=float(timeout_s))
        with self._op_cond:
            if self._op_thread is worker and not worker.is_alive():
                self._op_thread = None

    # ------------------------------------------------------------------
    # Sink recording & sidecar helpers
    # ------------------------------------------------------------------

    def _sink_time_sync_metadata(self) -> dict[str, Any] | None:
        fn = getattr(self._sink, "time_sync_metadata", None)
        if not callable(fn):
            return None
        try:
            raw = fn()
        except Exception:
            return None
        return dict(raw) if isinstance(raw, Mapping) else None

    def _resolve_episode_traceparent(self, override: str | None = None) -> str:
        if override is not None:
            return validate_traceparent(override)
        cfg_tp = self._get_config().recording.traceparent
        if cfg_tp is not None:
            return validate_traceparent(cfg_tp)
        return generate_traceparent()

    def _sink_mark_recording(
        self,
        kind: str,
        payload: Mapping[str, Any] | None = None,
        *,
        expected_run_id: str | None = None,
    ) -> dict[str, Any]:
        return self._sink.mark_recording(
            kind,
            payload,
            expected_run_id=expected_run_id,
        )

    def _sink_stop_recording(
        self,
        *,
        outcome: EpisodeOutcome | None = None,
        outcome_reason: str | None = None,
        metadata_update: Mapping[str, Any] | None = None,
        expected_run_id: str | None = None,
        episode_kind: EpisodeKind | None = None,
        contains_recovery: bool | None = None,
        failure_mode: str | None = None,
        retention_policy: RetentionPolicy | None = None,
        assignment_id: str | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "outcome": outcome,
            "outcome_reason": outcome_reason,
            "metadata_update": metadata_update,
        }
        optional_fields: dict[str, Any] = {
            "expected_run_id": expected_run_id,
            "episode_kind": episode_kind,
            "contains_recovery": contains_recovery,
            "failure_mode": failure_mode,
            "retention_policy": retention_policy,
            "assignment_id": assignment_id,
        }
        for key, value in optional_fields.items():
            if value is not None:
                kwargs[key] = value
        return self._sink.stop_recording(**kwargs)

    def _sink_supports_upload_sidecar(self) -> bool:
        return callable(getattr(self._sink, "upload_sidecar", None))

    def _sink_supports_live_sidecar(self) -> bool:
        supports_attr = getattr(self._sink, "supports_live_sidecar", None)
        if supports_attr is not None:
            return bool(supports_attr)
        return callable(getattr(self._sink, "stream_sidecar", None))

    def _sink_sidecar_producer_id(self) -> str:
        raw = getattr(self._sink, "sidecar_producer_id", None)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        return self._get_config().client_id or "stator_teleop"

    def _sink_stream_sidecar(
        self,
        chunks: Any,
        *,
        live: bool = False,
        on_cancel_handle: Callable[[Callable[[], None] | None], None] | None = None,
    ) -> dict[str, Any]:
        stream_fn = getattr(self._sink, "stream_sidecar", None)
        if not callable(stream_fn):
            raise RuntimeError("ControlSink does not support stream_sidecar()")
        res = stream_fn(chunks, live=live, on_cancel_handle=on_cancel_handle)
        return dict(res) if isinstance(res, Mapping) else {}

    def _should_stream_live_sidecar(self) -> bool:
        rec = self._get_config().recording
        return (
            rec.stream_sidecar
            and self._sink_supports_live_sidecar()
            and (rec.sidecar_dir is not None or rec.sidecar_in_run_dir)
        )

    def _sink_upload_sidecar(
        self,
        *,
        run_id: str,
        payload: bytes,
        stream_name: str = DEFAULT_RUN_DIR_SIDECAR_FILENAME,
    ) -> dict[str, Any]:
        upload_fn = getattr(self._sink, "upload_sidecar", None)
        if not callable(upload_fn):
            raise RuntimeError("ControlSink does not support upload_sidecar()")
        res = upload_fn(
            run_id=run_id,
            payload=payload,
            stream_name=stream_name,
        )
        return dict(res) if isinstance(res, Mapping) else {}

    def _sink_cancel_recording(
        self,
        *,
        expected_run_id: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        cancel_fn = getattr(self._sink, "cancel_recording", None)
        if callable(cancel_fn):
            res = cancel_fn(expected_run_id=expected_run_id, reason=reason)
            return dict(res) if isinstance(res, Mapping) else {}
        return self._sink_stop_recording(
            outcome="aborted",
            outcome_reason=reason,
            expected_run_id=expected_run_id,
        )

    def _sink_status_recording(self) -> dict[str, Any] | None:
        status_fn = getattr(self._sink, "status_recording", None)
        if not callable(status_fn):
            return None
        result = status_fn()
        return dict(result) if isinstance(result, Mapping) else None

    def _cleanup_sidecar_staging_dir(self, staging_dir: Path | None = None) -> None:
        target = self._sidecar_staging_dir if staging_dir is None else staging_dir
        if staging_dir is None or staging_dir == self._sidecar_staging_dir:
            self._sidecar_staging_dir = None
        if target is not None:
            shutil.rmtree(target, ignore_errors=True)

    def _build_sidecar_metadata(
        self,
        *,
        extra_metadata: Mapping[str, Any] | None = None,
        traceparent: str | None = None,
    ) -> tuple[dict[str, Any], str]:
        episode_traceparent = self._resolve_episode_traceparent(traceparent)
        cfg = self._get_config()
        metadata: dict[str, Any] = {
            **cfg.recording.metadata,
            **(dict(extra_metadata) if extra_metadata is not None else {}),
            "profile": self._get_profile().name,
            "trace_id": self._ensure_trace_id(),
            "traceparent": episode_traceparent,
            "input_devices": self._input_device_names(),
            "hand_retargeters": self._hand_retargeter_metadata(),
        }
        time_sync_meta = self._sink_time_sync_metadata()
        if time_sync_meta is not None:
            metadata.update(time_sync_meta)
        return metadata, episode_traceparent

    def _open_live_sidecar_for_run(
        self,
        run_id: str,
        *,
        local_path: Path | None,
        metadata: Mapping[str, Any],
        episode_uuid: str | None = None,
    ) -> tuple[JsonlInputSidecar, LiveSidecarStream]:
        live_ref: list[LiveSidecarStream] = []

        def _stream_live(chunks: Any) -> dict[str, Any]:
            cancel_cb = live_ref[0].set_cancel_callback if live_ref else None
            return self._sink_stream_sidecar(
                chunks,
                live=True,
                on_cancel_handle=cancel_cb,
            )

        live_stream = LiveSidecarStream(
            stream_fn=_stream_live,
            run_id=run_id,
            producer_id=self._sink_sidecar_producer_id(),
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

    # ------------------------------------------------------------------
    # Marker background worker
    # ------------------------------------------------------------------

    def _ensure_marker_worker_locked(self) -> None:
        if self._marker_thread is not None and self._marker_thread.is_alive():
            return
        thread = threading.Thread(
            target=self._marker_worker,
            name="teleop-recorder-mark",
            daemon=True,
        )
        self._marker_thread = thread
        thread.start()

    def _marker_worker(self) -> None:
        while True:
            with self._marker_cond:
                while not self._marker_queue:
                    self._marker_cond.wait()
                item = self._marker_queue.popleft()
            if item is None:
                return
            kind, data, trace_id, expected_run_id = item
            try:
                with trace_scope_cm(trace_id):
                    self._sink_mark_recording(
                        kind, data, expected_run_id=expected_run_id
                    )
            except Exception as exc:
                logger.warning("Failed to emit recording marker %r: %s", kind, exc)
                self._record_event(
                    "WARN",
                    "recorder",
                    f"Marker {kind} failed: {exc}",
                )
            finally:
                with self._marker_cond:
                    self._marker_in_flight = max(0, self._marker_in_flight - 1)
                    if self._marker_in_flight == 0:
                        self._marker_cond.notify_all()

    def emit_marker(self, kind: str, payload: Mapping[str, Any] | None = None) -> None:
        if not self.recording_active or not self._is_connected():
            return
        trace_id = self._ensure_trace_id()
        expected_run_id = self.active_run_id
        data = dict(payload or {})
        with self._marker_cond:
            if self._marker_stopped:
                return
            if len(self._marker_queue) >= self._marker_max_queue:
                logger.warning(
                    "Dropping recording marker %r: marker queue full (%d)",
                    kind,
                    self._marker_max_queue,
                )
                return
            self._ensure_marker_worker_locked()
            self._marker_queue.append((kind, data, trace_id, expected_run_id))
            self._marker_in_flight += 1
            self._marker_cond.notify_all()

    def flush_markers(self, timeout_s: float = 1.0) -> bool:
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._marker_cond:
            while self._marker_in_flight > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._marker_cond.wait(timeout=remaining)
            return True

    def discard_queued_markers(self) -> None:
        with self._marker_cond:
            dropped = 0
            kept: deque[tuple[str, dict[str, Any], str, str | None] | None] = deque()
            for item in self._marker_queue:
                if item is None:
                    kept.append(None)
                else:
                    dropped += 1
            self._marker_queue = kept
            if dropped:
                self._marker_in_flight = max(0, self._marker_in_flight - dropped)
                self._marker_cond.notify_all()

    def stop_marker_worker(self, timeout_s: float = 0.5) -> None:
        with self._marker_cond:
            self._marker_stopped = True
            worker = self._marker_thread
            if worker is None:
                return
            self._marker_queue.append(None)
            self._marker_cond.notify_all()
        if worker.is_alive():
            worker.join(timeout=timeout_s)
        with self._marker_cond:
            if self._marker_thread is worker and not worker.is_alive():
                self._marker_thread = None

    # ------------------------------------------------------------------
    # Acquisition state watcher (Hub-and-Spoke live sidecar auto-follow)
    # ------------------------------------------------------------------

    def start_acquisition_watcher(self) -> None:
        if self._is_closed() or not self._is_connected():
            return
        if not self._should_stream_live_sidecar():
            return
        with self._acq_watch_lock:
            if self.acq_watch_thread is not None and self.acq_watch_thread.is_alive():
                return
            self._acq_watch_generation += 1
            generation = self._acq_watch_generation
            stop_event = threading.Event()
            self._acq_watch_stop = stop_event
            thread = threading.Thread(
                target=self._acquisition_watcher_loop,
                args=(generation, stop_event),
                name="teleop-acq-watcher",
                daemon=True,
            )
            self.acq_watch_thread = thread
        thread.start()

    def stop_acquisition_watcher(self, *, join_timeout_s: float = 0.0) -> None:
        with self._acq_watch_lock:
            self._acq_watch_generation += 1
            stop_event = self._acq_watch_stop
            self._acq_watch_stop = None
            if stop_event is not None:
                stop_event.set()
            stream = self._acq_watch_stream
            self._acq_watch_stream = None
            thread = self.acq_watch_thread
            self.acq_watch_thread = None
        if stream is not None:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        if (
            join_timeout_s > 0.0
            and thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=float(join_timeout_s))

    def _acquisition_watcher_loop(
        self, generation: int, stop_event: threading.Event
    ) -> None:
        try:
            while not stop_event.is_set() and not self._is_closed():
                with self._acq_watch_lock:
                    if generation != self._acq_watch_generation:
                        return
                if not self._is_connected():
                    return

                watch_fn = getattr(self._sink, "watch_acquisition", None)
                stream: Any = None
                if callable(watch_fn):
                    try:
                        stream = watch_fn()
                    except Exception as exc:
                        if not stop_event.is_set() and not self._is_closed():
                            logger.debug("watch_acquisition() failed: %s", exc)
                        stream = None

                if stream is not None:
                    with self._acq_watch_lock:
                        if (
                            generation != self._acq_watch_generation
                            or stop_event.is_set()
                        ):
                            close_fn = getattr(stream, "close", None)
                            if callable(close_fn):
                                try:
                                    close_fn()
                                except Exception:
                                    pass
                            return
                        self._acq_watch_stream = stream
                    try:
                        for event in stream:
                            if stop_event.is_set() or self._is_closed():
                                return
                            with self._acq_watch_lock:
                                if generation != self._acq_watch_generation:
                                    return
                            if isinstance(event, AcquisitionStateEvent):
                                self._handle_acquisition_event(event)
                    except Exception as exc:
                        if not stop_event.is_set() and not self._is_closed():
                            logger.debug("Acquisition watcher stream ended: %s", exc)
                    finally:
                        with self._acq_watch_lock:
                            if self._acq_watch_stream is stream:
                                self._acq_watch_stream = None
                        close_fn = getattr(stream, "close", None)
                        if callable(close_fn):
                            try:
                                close_fn()
                            except Exception:
                                pass
                    if stop_event.wait(0.1):
                        return
                    continue

                status_fn = getattr(self._sink, "status_recording", None)
                if not callable(status_fn):
                    return
                try:
                    status = self._sink_status_recording()
                except Exception:
                    status = None
                if isinstance(status, Mapping):
                    raw_state = (
                        str(status.get("state") or status.get("status") or "idle")
                        .strip()
                        .lower()
                    )
                    raw_run_id = status.get("active_run_id") or status.get("run_id")
                    run_id = (
                        str(raw_run_id).strip()
                        if isinstance(raw_run_id, str) and raw_run_id.strip()
                        else None
                    )
                    raw_uuid = status.get("episode_uuid")
                    ep_uuid = (
                        str(raw_uuid).strip()
                        if isinstance(raw_uuid, str) and raw_uuid.strip()
                        else None
                    )
                    self._handle_acquisition_event(
                        AcquisitionStateEvent(
                            run_id=run_id,
                            state=raw_state,
                            episode_uuid=ep_uuid,
                        )
                    )
                if stop_event.wait(0.2):
                    return
        finally:
            with self._acq_watch_lock:
                if self.acq_watch_thread is threading.current_thread():
                    self.acq_watch_thread = None
                if self._acq_watch_stop is stop_event:
                    self._acq_watch_stop = None

    def _handle_acquisition_event(self, event: AcquisitionStateEvent) -> None:
        state = event.state
        if state == "recording" and event.run_id:
            self._on_external_acquisition_recording(event.run_id, event.episode_uuid)
        elif state == "finalizing":
            self._on_external_acquisition_finalizing(event.run_id)
        elif state in ("canceled", "failed", "complete", "idle"):
            self._on_external_acquisition_ended(event.run_id, state)

    def _on_external_acquisition_recording(
        self, run_id: str, episode_uuid: str | None
    ) -> None:
        old_sidecar: JsonlInputSidecar | None = None
        old_live: LiveSidecarStream | None = None
        old_staging: Path | None = None
        old_run_id: str | None = None

        with self.sidecar_lock:
            if (
                self._is_closed()
                or self.recording_active
                or self._teleop_starting_recording
            ):
                return
            if run_id in self._completed_sidecar_runs:
                return
            if self._attached_run_id == run_id and self.sidecar is not None:
                self._attached_seen_active = True
                if episode_uuid and not self._attached_episode_uuid:
                    self._attached_episode_uuid = episode_uuid
                return
            if self._attached_run_id is not None and self._attached_run_id != run_id:
                old_sidecar = self.sidecar
                old_live = self.live_sidecar
                old_staging = self._sidecar_staging_dir
                old_run_id = self._attached_run_id
                self.sidecar = None
                self.live_sidecar = None
                self._sidecar_staging_dir = None
                self._attached_run_id = None
                self._attached_episode_uuid = None
                self._attached_seen_active = False
                self._completed_sidecar_runs.append(old_run_id)

        if old_sidecar is not None or old_live is not None:
            self._finalize_detached_sidecar(
                old_run_id or "",
                old_sidecar,
                old_live,
                old_staging,
                abort=False,
            )

        if self._is_closed() or not self._is_connected():
            return

        sidecar_dir = self._get_config().recording.sidecar_dir
        local_path: Path | None = None
        if sidecar_dir is not None and not _is_run_dir_sentinel(sidecar_dir):
            local_path = (Path(sidecar_dir) / f"{run_id}.jsonl").resolve()

        sidecar_metadata, _ = self._build_sidecar_metadata()
        try:
            new_sidecar, new_live = self._open_live_sidecar_for_run(
                run_id,
                local_path=local_path,
                metadata=sidecar_metadata,
                episode_uuid=episode_uuid,
            )
        except Exception as exc:
            logger.warning(
                "Auto-follow live sidecar open failed for %s: %s", run_id, exc
            )
            self._record_event(
                "WARN",
                "sidecar",
                f"Auto-follow sidecar open failed for {run_id}: {exc}",
            )
            return

        installed = False
        with self.sidecar_lock:
            if (
                not self._is_closed()
                and not self.recording_active
                and not self._teleop_starting_recording
                and self._attached_run_id is None
                and run_id not in self._completed_sidecar_runs
            ):
                self.sidecar = new_sidecar
                self.live_sidecar = new_live
                self._sidecar_staging_dir = None
                self._last_sidecar_arm_stamp.clear()
                self._attached_run_id = run_id
                self._attached_episode_uuid = episode_uuid
                self._attached_seen_active = True
                installed = True

        if not installed:
            try:
                new_sidecar.close()
            except Exception:
                pass
            new_live.abort(join_timeout_s=0.5)
            return

        self._record_event(
            "INFO",
            "sidecar",
            f"Auto-attached live sidecar to external recording run: {run_id}",
        )
        logger.info("Auto-attached live sidecar to external run %s", run_id)

    def _on_external_acquisition_finalizing(self, run_id: str | None) -> None:
        with self.sidecar_lock:
            if self.recording_active or self._attached_run_id is None:
                return
            if run_id is not None and run_id != self._attached_run_id:
                return
            target_run_id = self._attached_run_id
            sidecar = self.sidecar
            live_stream = self.live_sidecar
            staging_dir = self._sidecar_staging_dir
            self.sidecar = None
            self.live_sidecar = None
            self._sidecar_staging_dir = None
            self._attached_run_id = None
            self._attached_episode_uuid = None
            self._attached_seen_active = False
            self._completed_sidecar_runs.append(target_run_id)

        self._finalize_detached_sidecar(
            target_run_id, sidecar, live_stream, staging_dir, abort=False
        )

    def _on_external_acquisition_ended(self, run_id: str | None, state: str) -> None:
        with self.sidecar_lock:
            if self.recording_active or self._attached_run_id is None:
                return
            target_run_id = self._attached_run_id
            matches = (run_id is not None and run_id == target_run_id) or (
                self._attached_seen_active
                and (run_id is None or run_id != target_run_id)
            )
            if not matches:
                return
            sidecar = self.sidecar
            live_stream = self.live_sidecar
            staging_dir = self._sidecar_staging_dir
            self.sidecar = None
            self.live_sidecar = None
            self._sidecar_staging_dir = None
            self._attached_run_id = None
            self._attached_episode_uuid = None
            self._attached_seen_active = False
            self._completed_sidecar_runs.append(target_run_id)

        self._finalize_detached_sidecar(
            target_run_id,
            sidecar,
            live_stream,
            staging_dir,
            abort=True,
            end_state=state,
        )

    def _finalize_detached_sidecar(
        self,
        run_id: str,
        sidecar: JsonlInputSidecar | None,
        live_stream: LiveSidecarStream | None,
        staging_dir: Path | None,
        *,
        abort: bool,
        end_state: str = "finalizing",
    ) -> dict[str, Any] | None:
        upload_res: dict[str, Any] | None = None
        sidecar_stats: dict[str, Any] | None = None
        try:
            if sidecar is not None:
                try:
                    sidecar.close()
                except Exception:
                    pass
            if live_stream is not None:
                if abort:
                    live_stream.abort(join_timeout_s=1.0)
                    self._record_event(
                        "INFO",
                        "sidecar",
                        f"Closed live sidecar for {run_id} (remote state={end_state})",
                    )
                else:
                    sidecar_stats = live_stream.stats()
                    dropped = int(sidecar_stats.get("dropped_chunks", 0))
                    local_fallback = (
                        sidecar.path
                        if sidecar is not None
                        and sidecar.path is not None
                        and sidecar.path.is_file()
                        else None
                    )
                    try:
                        if dropped > 0 and local_fallback is not None:
                            live_stream.abort(join_timeout_s=1.0)
                            upload_res = self._sink_upload_sidecar(
                                run_id=run_id,
                                payload=local_fallback.read_bytes(),
                                stream_name=DEFAULT_RUN_DIR_SIDECAR_FILENAME,
                            )
                            sidecar_stats["fallback_uploaded"] = True
                            sidecar_stats["complete"] = True
                            self._record_event(
                                "WARN",
                                "sidecar",
                                f"Live sidecar dropped {dropped} lines for {run_id}; "
                                "uploaded complete local fallback file",
                            )
                        else:
                            upload_res = live_stream.finish(timeout_s=10.0)
                            sidecar_stats = live_stream.stats()
                            if int(sidecar_stats.get("dropped_chunks", 0)) > 0:
                                self._record_event(
                                    "WARN",
                                    "sidecar",
                                    f"Live sidecar for {run_id} dropped "
                                    f"{sidecar_stats['dropped_chunks']} lines "
                                    "(no local fallback file)",
                                )
                        upload_record = dict(upload_res)
                        upload_record["sidecar_stats"] = dict(sidecar_stats)
                        upload_record["dropped_chunks"] = int(
                            sidecar_stats.get("dropped_chunks", 0)
                        )
                        upload_record["complete"] = bool(
                            sidecar_stats.get("complete", True)
                        )
                        upload_res = upload_record
                        with self.sidecar_lock:
                            self._sidecar_uploads.append(dict(upload_record))
                        self._record_event(
                            "INFO",
                            "sidecar",
                            f"Finalized live sidecar for {run_id} "
                            f"({upload_res.get('bytes_written', 0)} bytes)",
                        )
                        logger.info(
                            "Finalized live sidecar for %s (%d bytes, sha256=%s, dropped=%d)",
                            run_id,
                            int(upload_res.get("bytes_written", 0)),
                            upload_res.get("sha256_hex", ""),
                            int(sidecar_stats.get("dropped_chunks", 0)),
                        )
                    except Exception as exc:
                        logger.warning(
                            "Failed finalizing live sidecar for %s: %s", run_id, exc
                        )
                        self._record_event(
                            "WARN",
                            "sidecar",
                            f"Failed finalizing live sidecar for {run_id}: {exc}",
                        )
        finally:
            self._cleanup_sidecar_staging_dir(staging_dir)
        return upload_res

    def cleanup_orphaned_recording(self, interrupted_run_id: str) -> None:
        try:
            status = self._sink_status_recording()
        except Exception as exc:
            logger.warning(
                "Reconnect acquisition status check failed for %s: %s",
                interrupted_run_id,
                exc,
            )
            return
        if not status or not bool(status.get("recording")):
            return
        remote_run_id = status.get("active_run_id") or status.get("run_id")
        if remote_run_id != interrupted_run_id:
            return
        try:
            self._sink_stop_recording(
                outcome="aborted",
                outcome_reason="transport_disconnect",
                expected_run_id=interrupted_run_id,
            )
            self._record_event(
                "WARN",
                "recorder",
                f"Stopped orphaned remote recording {interrupted_run_id} after reconnect",
            )
            logger.warning(
                "Stopped orphaned remote recording %s after reconnect",
                interrupted_run_id,
            )
        except Exception as exc:
            logger.warning(
                "Failed to stop orphaned remote recording %s after reconnect: %s",
                interrupted_run_id,
                exc,
            )
            self._record_event(
                "WARN",
                "recorder",
                f"Failed to stop orphaned recording {interrupted_run_id}: {exc}",
            )

    def _resolve_sidecar_placement(
        self,
        *,
        effective_run_id: str,
        raw_run_dir: Any,
        sent_start_sidecar_path: bool,
    ) -> tuple[Path | None, str | None, str | None, bool]:
        run_dir_str = raw_run_dir.strip() if isinstance(raw_run_dir, str) else ""
        run_dir_path = Path(run_dir_str) if run_dir_str else None
        rec = self._get_config().recording
        sidecar_dir = rec.sidecar_dir

        if sidecar_dir is None or _is_run_dir_sentinel(sidecar_dir):
            wants_run_dir = _is_run_dir_sentinel(sidecar_dir) or rec.sidecar_in_run_dir
            if not wants_run_dir or run_dir_path is None:
                return None, None, None, False
            if _is_local_writable_dir(run_dir_path):
                local_path = (run_dir_path / DEFAULT_RUN_DIR_SIDECAR_FILENAME).resolve()
                return local_path, DEFAULT_RUN_DIR_SIDECAR_FILENAME, None, False
            if _is_run_dir_sentinel(sidecar_dir):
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

    # ------------------------------------------------------------------
    # Synchronous episode & sidecar lifecycle API
    # ------------------------------------------------------------------

    def start_episode(
        self,
        run_id: str | None = None,
        extra_tags: Mapping[str, str] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
        *,
        episode_kind: EpisodeKind | None = None,
        contains_recovery: bool | None = None,
        failure_mode: str | None = None,
        retention_policy: RetentionPolicy | None = None,
        assignment_id: str | None = None,
        scene_id: str | None = None,
        traceparent: str | None = None,
    ) -> dict[str, Any]:
        with self._op_exec_lock:
            with self.sidecar_lock:
                if self.recording_active:
                    raise RuntimeError("Recording episode is already active")
                if self._attached_run_id is not None:
                    raise RuntimeError(
                        "External sidecar is attached; call push_sidecar() before starting a teleop-owned episode"
                    )
                self._teleop_starting_recording = True

            rec = self._get_config().recording
            try:
                self._reset_hand_retargeters(None)
                tags: dict[str, str] = {
                    **rec.tags,
                    **(dict(extra_tags) if extra_tags is not None else {}),
                }
                metadata, episode_traceparent = self._build_sidecar_metadata(
                    extra_metadata=extra_metadata,
                    traceparent=traceparent,
                )
                use_live_sidecar = self._should_stream_live_sidecar()
                use_stream_sidecar = use_live_sidecar or (
                    rec.stream_sidecar
                    and self._sink_supports_upload_sidecar()
                    and (rec.sidecar_dir is not None or rec.sidecar_in_run_dir)
                )
                sidecar_expected = bool(
                    use_stream_sidecar
                    or rec.sidecar_dir is not None
                    or rec.sidecar_in_run_dir
                )
                metadata["teleop_sidecar_expected"] = sidecar_expected
                sent_start_sidecar_path = False
                if (
                    not use_stream_sidecar
                    and rec.sidecar_dir is not None
                    and not _is_run_dir_sentinel(rec.sidecar_dir)
                    and run_id is not None
                ):
                    metadata["teleop_sidecar_path"] = str(
                        (Path(rec.sidecar_dir) / f"{run_id}.jsonl").resolve()
                    )
                    sent_start_sidecar_path = True

                start_kwargs: dict[str, Any] = {
                    "run_id": run_id,
                    "collection_mode": rec.collection_mode,
                    "tags": tags,
                    "metadata": metadata,
                    "traceparent": episode_traceparent,
                    "require_action_source": bool(rec.require_action_source),
                }
                if rec.task is not None:
                    start_kwargs["task"] = rec.task
                if rec.task_id is not None:
                    start_kwargs["task_id"] = rec.task_id
                if rec.operator_id is not None:
                    start_kwargs["operator_id"] = rec.operator_id

                for key, value in (
                    (
                        "episode_kind",
                        episode_kind if episode_kind is not None else rec.episode_kind,
                    ),
                    (
                        "contains_recovery",
                        contains_recovery
                        if contains_recovery is not None
                        else rec.contains_recovery,
                    ),
                    (
                        "failure_mode",
                        failure_mode if failure_mode is not None else rec.failure_mode,
                    ),
                    (
                        "retention_policy",
                        retention_policy
                        if retention_policy is not None
                        else rec.retention_policy,
                    ),
                    (
                        "assignment_id",
                        assignment_id
                        if assignment_id is not None
                        else rec.assignment_id,
                    ),
                    ("scene_id", scene_id if scene_id is not None else rec.scene_id),
                ):
                    if value is not None:
                        start_kwargs[key] = value

                res = self._sink.start_recording(**start_kwargs)
                effective_run_id = str(
                    res.get("run_id")
                    or run_id
                    or f"episode_{self._stats.episodes_started + 1}"
                )

                staging_dir: Path | None = None
                if use_stream_sidecar:
                    sidecar_dir = rec.sidecar_dir
                    if sidecar_dir is not None and not _is_run_dir_sentinel(
                        sidecar_dir
                    ):
                        local_sidecar_path: Path | None = (
                            Path(sidecar_dir) / f"{effective_run_id}.jsonl"
                        ).resolve()
                    elif use_live_sidecar:
                        local_sidecar_path = None
                    else:
                        staging_dir = Path(
                            tempfile.mkdtemp(prefix="stator_teleop_sidecar_")
                        )
                        local_sidecar_path = (
                            staging_dir / DEFAULT_RUN_DIR_SIDECAR_FILENAME
                        ).resolve()
                    manifest_sidecar_path: str | None = None
                    sidecar_origin: str | None = None
                    clear_start_path = False
                else:
                    (
                        local_sidecar_path,
                        manifest_sidecar_path,
                        sidecar_origin,
                        clear_start_path,
                    ) = self._resolve_sidecar_placement(
                        effective_run_id=effective_run_id,
                        raw_run_dir=res.get("run_dir"),
                        sent_start_sidecar_path=sent_start_sidecar_path,
                    )

                raw_episode_uuid = res.get("episode_uuid")
                episode_uuid = (
                    raw_episode_uuid.strip()
                    if isinstance(raw_episode_uuid, str) and raw_episode_uuid.strip()
                    else None
                )

                new_sidecar: JsonlInputSidecar | None = None
                new_live: LiveSidecarStream | None = None
                if local_sidecar_path is not None or use_live_sidecar:
                    sidecar_metadata = dict(metadata)
                    if manifest_sidecar_path is not None:
                        sidecar_metadata["teleop_sidecar_path"] = manifest_sidecar_path
                    elif clear_start_path:
                        sidecar_metadata.pop("teleop_sidecar_path", None)
                    if sidecar_origin is not None:
                        sidecar_metadata["teleop_sidecar_origin"] = sidecar_origin
                    try:
                        if use_live_sidecar:
                            new_sidecar, new_live = self._open_live_sidecar_for_run(
                                effective_run_id,
                                local_path=local_sidecar_path,
                                metadata=sidecar_metadata,
                                episode_uuid=episode_uuid,
                            )
                        else:
                            assert local_sidecar_path is not None
                            new_sidecar = JsonlInputSidecar(
                                local_sidecar_path,
                                run_id=effective_run_id,
                                metadata=sidecar_metadata,
                                episode_uuid=episode_uuid,
                            )
                    except Exception as exc:
                        if staging_dir is not None:
                            self._cleanup_sidecar_staging_dir(staging_dir)
                        logger.error(
                            "Sidecar init failed for %s at %s (%s); rolling back remote recording",
                            effective_run_id,
                            local_sidecar_path,
                            exc,
                        )
                        try:
                            self._sink_stop_recording(
                                outcome="aborted",
                                outcome_reason="sidecar_init_failed",
                                expected_run_id=effective_run_id,
                            )
                        except Exception as rollback_exc:
                            logger.warning(
                                "Rollback stop_recording failed for %s: %s",
                                effective_run_id,
                                rollback_exc,
                            )
                        self._record_event(
                            "ERROR",
                            "recorder",
                            f"Sidecar init failed for {effective_run_id}; aborted remote recording",
                        )
                        raise

                with self.sidecar_lock:
                    prev_sidecar = self.sidecar
                    prev_live = self.live_sidecar
                    self.sidecar = new_sidecar
                    self.live_sidecar = new_live
                    self._last_sidecar_arm_stamp.clear()
                    prev_staging = self._sidecar_staging_dir
                    self._sidecar_staging_dir = staging_dir
                    self._sidecar_stream_enabled = use_stream_sidecar
                    self._active_sidecar_manifest_path = manifest_sidecar_path
                    self._active_sidecar_origin = sidecar_origin
                    self._clear_start_sidecar_path = clear_start_path
                    self._interrupted_run_id = None
                    self.recording_active = True
                    self.active_run_id = effective_run_id
                    self.active_episode_uuid = episode_uuid
                    self.active_traceparent = episode_traceparent
                if prev_sidecar is not None:
                    prev_sidecar.close()
                if prev_live is not None:
                    prev_live.abort(join_timeout_s=0.5)
                if prev_staging is not None and prev_staging != staging_dir:
                    self._cleanup_sidecar_staging_dir(prev_staging)
            finally:
                with self.sidecar_lock:
                    self._teleop_starting_recording = False

            self._set_recording_started(time.monotonic())
            self._stats.episodes_started += 1
            self._record_event(
                "INFO", "recorder", f"Episode started: {effective_run_id}"
            )

            try:
                self._sink_mark_recording(
                    "episode_start",
                    {
                        "collection_mode": rec.collection_mode,
                        "run_id": effective_run_id,
                    },
                    expected_run_id=effective_run_id,
                )
            except Exception as exc:
                logger.warning("Failed to emit episode_start marker: %s", exc)
                self._record_event(
                    "WARN",
                    "recorder",
                    f"Marker episode_start failed: {exc}",
                )

            return res

    def stop_episode(
        self,
        *,
        outcome: EpisodeOutcome = "success",
        outcome_reason: str | None = None,
        episode_kind: EpisodeKind | None = None,
        contains_recovery: bool | None = None,
        failure_mode: str | None = None,
        retention_policy: RetentionPolicy | None = None,
        assignment_id: str | None = None,
    ) -> dict[str, Any] | None:
        with self._op_exec_lock:
            if not self.recording_active:
                return None

            run_id = self.active_run_id
            active_traceparent = self.active_traceparent
            with self.sidecar_lock:
                sidecar = self.sidecar
                live_stream = self.live_sidecar
                sidecar_path = (
                    str(sidecar.path.resolve())
                    if sidecar is not None and sidecar.path is not None
                    else None
                )
                manifest_sidecar_path = self._active_sidecar_manifest_path
                sidecar_origin = self._active_sidecar_origin
                clear_start_sidecar_path = self._clear_start_sidecar_path
                use_stream_sidecar = self._sidecar_stream_enabled
                staging_dir = self._sidecar_staging_dir

            mark_payload: dict[str, Any] = {"outcome": outcome}
            if outcome_reason is not None:
                mark_payload["outcome_reason"] = outcome_reason
            if run_id is not None:
                mark_payload["run_id"] = run_id

            res: dict[str, Any]
            upload_res: dict[str, Any] | None = None
            sidecar_stats: dict[str, Any] | None = None
            try:
                self.flush_markers(timeout_s=1.0)
                try:
                    self._sink_mark_recording(
                        "episode_end",
                        mark_payload,
                        expected_run_id=run_id,
                    )
                except Exception as exc:
                    logger.warning("Failed to emit episode_end marker: %s", exc)
                    self._record_event(
                        "WARN",
                        "recorder",
                        f"Marker episode_end failed: {exc}",
                    )
                finally:
                    self._reset_hand_retargeters(None)
                    with self.sidecar_lock:
                        self.sidecar = None
                        self.live_sidecar = None
                        if run_id is not None:
                            self._completed_sidecar_runs.append(run_id)
                    if sidecar is not None:
                        sidecar.close()

                if live_stream is not None and run_id is not None:
                    sidecar_stats = live_stream.stats()
                    dropped = int(sidecar_stats.get("dropped_chunks", 0))
                    local_fallback = (
                        sidecar.path
                        if sidecar is not None
                        and sidecar.path is not None
                        and sidecar.path.is_file()
                        else None
                    )
                    if dropped > 0 and local_fallback is not None:
                        live_stream.abort(join_timeout_s=1.0)
                        try:
                            upload_res = self._sink_upload_sidecar(
                                run_id=run_id,
                                payload=local_fallback.read_bytes(),
                                stream_name=DEFAULT_RUN_DIR_SIDECAR_FILENAME,
                            )
                            sidecar_stats["fallback_uploaded"] = True
                            sidecar_stats["complete"] = True
                            manifest_sidecar_path = str(
                                upload_res.get("relative_path") or ""
                            )
                            if not manifest_sidecar_path:
                                manifest_sidecar_path = None
                            self._record_event(
                                "WARN",
                                "recorder",
                                f"Live sidecar dropped {dropped} lines for {run_id}; "
                                "uploaded complete local fallback file",
                            )
                        except Exception as exc:
                            sidecar_stats["fallback_uploaded"] = False
                            logger.warning(
                                "Fallback local sidecar upload failed for %s: %s",
                                run_id,
                                exc,
                            )
                            self._record_event(
                                "WARN",
                                "recorder",
                                f"Fallback sidecar upload failed for {run_id}: {exc}",
                            )
                            if staging_dir is None:
                                sidecar_origin = "remote_host"
                    else:
                        try:
                            upload_res = live_stream.finish(timeout_s=10.0)
                            sidecar_stats = live_stream.stats()
                            if int(sidecar_stats.get("dropped_chunks", 0)) > 0:
                                self._record_event(
                                    "WARN",
                                    "recorder",
                                    f"Live sidecar dropped {sidecar_stats['dropped_chunks']} "
                                    f"lines for {run_id} (no local fallback file)",
                                )
                            manifest_sidecar_path = str(
                                upload_res.get("relative_path") or ""
                            )
                            if not manifest_sidecar_path:
                                manifest_sidecar_path = None
                        except Exception as exc:
                            sidecar_stats = live_stream.stats()
                            sidecar_stats["complete"] = False
                            logger.warning(
                                "Live StreamSidecar finish failed for %s: %s",
                                run_id,
                                exc,
                            )
                            self._record_event(
                                "WARN",
                                "recorder",
                                f"StreamSidecar upload failed for {run_id}: {exc}",
                            )
                            if staging_dir is None:
                                sidecar_origin = "remote_host"
                elif (
                    use_stream_sidecar
                    and sidecar is not None
                    and sidecar.path is not None
                    and run_id is not None
                ):
                    try:
                        payload = sidecar.path.read_bytes()
                        upload_res = self._sink_upload_sidecar(
                            run_id=run_id,
                            payload=payload,
                            stream_name=DEFAULT_RUN_DIR_SIDECAR_FILENAME,
                        )
                        manifest_sidecar_path = str(
                            upload_res.get("relative_path") or ""
                        )
                        if not manifest_sidecar_path:
                            manifest_sidecar_path = None
                    except Exception as exc:
                        logger.warning(
                            "StreamSidecar upload failed for %s: %s", run_id, exc
                        )
                        self._record_event(
                            "WARN",
                            "recorder",
                            f"StreamSidecar upload failed for {run_id}: {exc}",
                        )
                        if staging_dir is None:
                            sidecar_origin = "remote_host"

                metadata_update: dict[str, Any] = {
                    "hand_retargeters": self._hand_retargeter_metadata(),
                }
                time_sync_meta = self._sink_time_sync_metadata()
                if time_sync_meta is not None:
                    metadata_update.update(time_sync_meta)
                if manifest_sidecar_path is not None:
                    metadata_update["teleop_sidecar_path"] = manifest_sidecar_path
                elif clear_start_sidecar_path:
                    metadata_update["teleop_sidecar_path"] = None
                elif (
                    sidecar_path is not None
                    and sidecar_origin is None
                    and staging_dir is None
                ):
                    metadata_update["teleop_sidecar_path"] = sidecar_path
                if upload_res is not None:
                    if upload_res.get("sha256_hex"):
                        metadata_update["teleop_sidecar_sha256"] = upload_res[
                            "sha256_hex"
                        ]
                    if "bytes_written" in upload_res:
                        metadata_update["teleop_sidecar_bytes"] = int(
                            upload_res["bytes_written"]
                        )
                if sidecar_stats is not None:
                    metadata_update["teleop_sidecar_stats"] = dict(sidecar_stats)
                    metadata_update["teleop_sidecar_dropped_chunks"] = int(
                        sidecar_stats.get("dropped_chunks", 0)
                    )
                    metadata_update["teleop_sidecar_complete"] = bool(
                        sidecar_stats.get("complete", True)
                    )
                if sidecar_origin is not None:
                    metadata_update["teleop_sidecar_origin"] = sidecar_origin

                res = self._sink_stop_recording(
                    outcome=outcome,
                    outcome_reason=outcome_reason,
                    metadata_update=metadata_update,
                    expected_run_id=run_id,
                    episode_kind=episode_kind,
                    contains_recovery=contains_recovery,
                    failure_mode=failure_mode,
                    retention_policy=retention_policy,
                    assignment_id=assignment_id,
                )
            finally:
                with self.sidecar_lock:
                    self.recording_active = False
                    self.active_run_id = None
                    self.active_episode_uuid = None
                    self.active_traceparent = None
                    self._active_sidecar_manifest_path = None
                    self._active_sidecar_origin = None
                    self._clear_start_sidecar_path = False
                    self._sidecar_stream_enabled = False
                self._cleanup_sidecar_staging_dir(staging_dir)
                self._set_recording_started(None)

            summary: dict[str, Any] = dict(res)
            if run_id is not None:
                summary.setdefault("run_id", run_id)
            if active_traceparent is not None:
                summary["traceparent"] = active_traceparent
            summary["outcome"] = outcome
            if outcome_reason is not None:
                summary["outcome_reason"] = outcome_reason
            if upload_res is not None:
                summary["sidecar_upload"] = dict(upload_res)
                summary["sidecar_path"] = (
                    upload_res.get("relative_path") or sidecar_path
                )
                with self.sidecar_lock:
                    self._sidecar_uploads.append(dict(upload_res))
            elif sidecar_path is not None and staging_dir is None:
                summary["sidecar_path"] = sidecar_path
            if sidecar_stats is not None:
                summary["sidecar_stats"] = dict(sidecar_stats)
                summary["sidecar_dropped_chunks"] = int(
                    sidecar_stats.get("dropped_chunks", 0)
                )
                summary["sidecar_complete"] = bool(sidecar_stats.get("complete", True))
            self._stats.recording_runs.append(summary)

            if outcome == "discard":
                self._stats.episodes_discarded += 1
            elif outcome in ("success", "fail"):
                self._stats.episodes_completed += 1

            ev_level: EventLevel = (
                "WARN" if outcome in ("discard", "fail", "aborted") else "INFO"
            )
            self._record_event(
                ev_level,
                "recorder",
                f"Episode stopped ({outcome}): {run_id or 'unknown'}",
            )
            return res

    def cancel_episode(self, *, reason: str | None = None) -> dict[str, Any] | None:
        with self._op_exec_lock:
            if not self.recording_active:
                return None

            with self.sidecar_lock:
                run_id = self.active_run_id
                sidecar = self.sidecar
                live_stream = self.live_sidecar
                staging_dir = self._sidecar_staging_dir
                self.sidecar = None
                self.live_sidecar = None
                if run_id is not None:
                    self._completed_sidecar_runs.append(run_id)
            try:
                self.discard_queued_markers()
                self._reset_hand_retargeters(None)
                if sidecar is not None:
                    sidecar.close()
                if live_stream is not None:
                    live_stream.abort(join_timeout_s=1.0)
                res = self._sink_cancel_recording(expected_run_id=run_id, reason=reason)
            finally:
                with self.sidecar_lock:
                    self.recording_active = False
                    self.active_run_id = None
                    self.active_episode_uuid = None
                    self.active_traceparent = None
                    self._active_sidecar_manifest_path = None
                    self._active_sidecar_origin = None
                    self._clear_start_sidecar_path = False
                    self._sidecar_stream_enabled = False
                self._cleanup_sidecar_staging_dir(staging_dir)
                self._set_recording_started(None)

            self._record_event(
                "WARN",
                "recorder",
                f"Episode canceled: {run_id or 'unknown'} ({reason or 'canceled'})",
            )
            return res

    def attach_sidecar(
        self,
        run_id: str,
        *,
        episode_uuid: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        traceparent: str | None = None,
    ) -> JsonlInputSidecar:
        cleaned_run_id = run_id.strip() if isinstance(run_id, str) else ""
        if not cleaned_run_id:
            raise ValueError("run_id must be a non-empty string")
        with self.sidecar_lock:
            if self.recording_active:
                raise RuntimeError(
                    "Cannot attach external sidecar while teleop owns an active recording"
                )
            if self._attached_run_id is not None:
                raise RuntimeError(
                    f"External sidecar already attached to run_id {self._attached_run_id!r}"
                )

        use_live = self._is_connected() and self._should_stream_live_sidecar()
        staging_dir: Path | None = None
        sidecar_dir = self._get_config().recording.sidecar_dir
        local_path: Path | None
        if sidecar_dir is not None and not _is_run_dir_sentinel(sidecar_dir):
            local_path = (Path(sidecar_dir) / f"{cleaned_run_id}.jsonl").resolve()
        elif use_live:
            local_path = None
        else:
            staging_dir = Path(tempfile.mkdtemp(prefix="stator_teleop_sidecar_"))
            local_path = (staging_dir / DEFAULT_RUN_DIR_SIDECAR_FILENAME).resolve()

        sidecar_metadata, _ = self._build_sidecar_metadata(
            extra_metadata=metadata,
            traceparent=traceparent,
        )
        new_live: LiveSidecarStream | None = None
        try:
            if use_live:
                new_sidecar, new_live = self._open_live_sidecar_for_run(
                    cleaned_run_id,
                    local_path=local_path,
                    metadata=sidecar_metadata,
                    episode_uuid=episode_uuid,
                )
            else:
                assert local_path is not None
                new_sidecar = JsonlInputSidecar(
                    local_path,
                    run_id=cleaned_run_id,
                    metadata=sidecar_metadata,
                    episode_uuid=episode_uuid,
                )
        except Exception:
            if staging_dir is not None:
                self._cleanup_sidecar_staging_dir(staging_dir)
            raise

        race_error: str | None = None
        with self.sidecar_lock:
            if self._is_closed():
                race_error = "Cannot attach external sidecar after session close"
            elif self.recording_active or self._teleop_starting_recording:
                race_error = "Cannot attach external sidecar while teleop owns an active recording"
            elif self._attached_run_id is not None:
                race_error = f"External sidecar already attached to run_id {self._attached_run_id!r}"
            else:
                self.sidecar = new_sidecar
                self.live_sidecar = new_live
                self._last_sidecar_arm_stamp.clear()
                self._attached_run_id = cleaned_run_id
                self._attached_episode_uuid = episode_uuid
                self._attached_seen_active = False
                self._sidecar_staging_dir = staging_dir
        if race_error is not None:
            try:
                new_sidecar.close()
            except Exception:
                pass
            if new_live is not None:
                new_live.abort(join_timeout_s=0.5)
            if staging_dir is not None:
                self._cleanup_sidecar_staging_dir(staging_dir)
            raise RuntimeError(race_error)
        self._record_event(
            "INFO",
            "sidecar",
            f"Attached sidecar to external recording run: {cleaned_run_id}",
        )
        return new_sidecar

    def push_sidecar(
        self,
        *,
        run_id: str | None = None,
        stream_name: str = DEFAULT_RUN_DIR_SIDECAR_FILENAME,
        timeout_s: float = 10.0,
    ) -> dict[str, Any] | None:
        with self.sidecar_lock:
            target_run_id = run_id or self._attached_run_id
            sidecar = self.sidecar
            live_stream = self.live_sidecar
            staging_dir = self._sidecar_staging_dir
            if sidecar is None or not target_run_id:
                return None
            self.sidecar = None
            self.live_sidecar = None
            self._attached_run_id = None
            self._attached_episode_uuid = None
            self._attached_seen_active = False
            self._sidecar_staging_dir = None
            self._completed_sidecar_runs.append(target_run_id)

        sidecar_stats: dict[str, Any] | None = None
        try:
            sidecar.close()
            if (
                live_stream is not None
                and target_run_id == live_stream.run_id
                and stream_name == DEFAULT_RUN_DIR_SIDECAR_FILENAME
            ):
                sidecar_stats = live_stream.stats()
                dropped = int(sidecar_stats.get("dropped_chunks", 0))
                local_fallback = (
                    sidecar.path
                    if sidecar.path is not None and sidecar.path.is_file()
                    else None
                )
                if dropped > 0 and local_fallback is not None:
                    live_stream.abort(join_timeout_s=0.5)
                    upload_res = self._sink_upload_sidecar(
                        run_id=target_run_id,
                        payload=local_fallback.read_bytes(),
                        stream_name=stream_name,
                    )
                    sidecar_stats["fallback_uploaded"] = True
                    sidecar_stats["complete"] = True
                else:
                    upload_res = live_stream.finish(timeout_s=timeout_s)
                    sidecar_stats = live_stream.stats()
            else:
                if live_stream is not None:
                    sidecar_stats = live_stream.stats()
                    live_stream.abort(join_timeout_s=0.5)
                if sidecar.path is None:
                    raise RuntimeError(
                        "Cannot re-upload live-only sidecar to a different run_id or stream_name"
                    )
                payload = sidecar.path.read_bytes()
                upload_res = self._sink_upload_sidecar(
                    run_id=target_run_id,
                    payload=payload,
                    stream_name=stream_name,
                )
                if sidecar_stats is not None:
                    sidecar_stats["fallback_uploaded"] = True
                    sidecar_stats["complete"] = True
        finally:
            self._cleanup_sidecar_staging_dir(staging_dir)

        if sidecar_stats is not None:
            upload_res = dict(upload_res)
            upload_res["sidecar_stats"] = dict(sidecar_stats)
            upload_res["dropped_chunks"] = int(sidecar_stats.get("dropped_chunks", 0))
            upload_res["complete"] = bool(sidecar_stats.get("complete", True))
        with self.sidecar_lock:
            self._sidecar_uploads.append(dict(upload_res))
        self._record_event(
            "INFO",
            "sidecar",
            f"Pushed sidecar for {target_run_id} ({upload_res.get('bytes_written', 0)} bytes)",
        )
        return upload_res

    # ------------------------------------------------------------------
    # Transport-drop & close cleanup
    # ------------------------------------------------------------------

    def on_transport_drop(self) -> None:
        self.stop_acquisition_watcher(join_timeout_s=0.0)
        self._discard_queued_ops()
        with self.sidecar_lock:
            dropped_sidecar = self.sidecar
            dropped_live = self.live_sidecar
            dropped_staging = self._sidecar_staging_dir
            self.sidecar = None
            self.live_sidecar = None
            self._sidecar_staging_dir = None
            was_recording = self.recording_active
            was_attached = self._attached_run_id is not None
            interrupted_run_id = self.active_run_id
            if was_recording:
                self._active_sidecar_manifest_path = None
                self._active_sidecar_origin = None
                self._clear_start_sidecar_path = False
                self._sidecar_stream_enabled = False
                self._interrupted_run_id = interrupted_run_id
                self.recording_active = False
                self.active_run_id = None
                self.active_episode_uuid = None
            if was_attached:
                self._attached_run_id = None
                self._attached_episode_uuid = None
                self._attached_seen_active = False
        if was_recording:
            self.discard_queued_markers()
            self._set_recording_started(None)
            self._record_event(
                "WARN",
                "recorder",
                "Recording interrupted by server disconnect; local sidecar closed",
            )
        if dropped_sidecar is not None:
            try:
                dropped_sidecar.close()
            except Exception:
                pass
        if dropped_live is not None:
            dropped_live.abort(join_timeout_s=0.0)
        if dropped_staging is not None:
            self._cleanup_sidecar_staging_dir(dropped_staging)

    def close(self, *, is_connected: bool) -> None:
        self.stop_acquisition_watcher(join_timeout_s=1.0)
        self.stop_worker(timeout_s=2.0)

        if self.recording_active:
            if is_connected:
                try:
                    self.stop_episode(
                        outcome="aborted",
                        outcome_reason="session_closed",
                    )
                except Exception:
                    self.recording_active = False
                    self.active_run_id = None
                    self.active_episode_uuid = None
                    self.active_traceparent = None
            else:
                self.recording_active = False
                self.active_run_id = None
                self.active_episode_uuid = None
                self.active_traceparent = None
        elif self._attached_run_id is not None and self.sidecar is not None:
            if is_connected and (
                self.live_sidecar is not None or self._sink_supports_upload_sidecar()
            ):
                try:
                    self.push_sidecar(timeout_s=2.5)
                except Exception as exc:
                    logger.warning("Failed to push attached sidecar on close: %s", exc)
            else:
                with self.sidecar_lock:
                    self._attached_run_id = None
                    self._attached_episode_uuid = None
                    self._attached_seen_active = False

        self.stop_marker_worker(timeout_s=0.5)
        self._interrupted_run_id = None

        with self.sidecar_lock:
            rem_sidecar = self.sidecar
            rem_live = self.live_sidecar
            self.sidecar = None
            self.live_sidecar = None
        if rem_sidecar is not None:
            try:
                rem_sidecar.close()
            except Exception:
                pass
        if rem_live is not None:
            rem_live.abort(join_timeout_s=0.5)
        self._cleanup_sidecar_staging_dir()
