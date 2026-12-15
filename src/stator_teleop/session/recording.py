"""Serialized off-tick recording, sidecar streaming, marker worker, and acquisition auto-follow."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import inspect
import logging
from pathlib import Path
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
from stator_teleop.session.recording_workers import (
    AcquisitionWatcher,
    DetachedCleanupWorker,
    MarkerWorker,
)
from stator_teleop.session.sidecar_finalizer import (
    SidecarFinalizeResult,
    cleanup_staging_dir,
    close_detached_sidecar_resources,
    finalize_sidecar,
    is_run_dir_sentinel,
    open_live_sidecar_for_run,
    resolve_sidecar_placement,
)
from stator_teleop.session.supervisor_task import ActiveTask, fetch_active_task
from stator_teleop.session.telemetry import SessionStats
from stator_teleop.sink import (
    DEFAULT_RUN_DIR_SIDECAR_FILENAME,
    ControlSink,
    JsonlInputSidecar,
    LiveSidecarStream,
)

logger = logging.getLogger(__name__)

_TERMINAL_ACQ_STATES: frozenset[str] = frozenset(
    {"idle", "canceled", "cancelled", "failed", "complete", "completed", "aborted"}
)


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


@dataclass(frozen=True, slots=True)
class RecordingErrorEvent:
    exc: Exception
    context: str
    generation: int = 0


@dataclass(slots=True)
class _RecordingOp:
    context: str
    generation: int
    fn: Callable[[], Any]
    done: threading.Event | None = None
    result: Any = None
    error: BaseException | None = None
    episode_token: int | None = None


@dataclass(slots=True)
class _WorkerQueue:
    queue: deque[_RecordingOp | None]
    in_flight: int = 0
    thread: threading.Thread | None = None


class RecordingCoordinator:
    """Owns episode recording, sidecar I/O, marker worker, and acquisition watcher state.

    Serializes both off-tick trigger intents and direct synchronous episode lifecycle
    calls through a single generation-fenced worker queue so pending stops never drop
    subsequent starts, stale RPCs cannot publish across reconnect/close, and slow
    sidecar fsyncs never block the 60 Hz control tick.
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
        request_hand_retargeter_reset: Callable[[], None],
        fetch_active_task_fn: Callable[..., ActiveTask | None] = fetch_active_task,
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
        self._request_hand_retargeter_reset = request_hand_retargeter_reset
        self._fetch_active_task = fetch_active_task_fn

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
        self._attached_traceparent: str | None = None
        self._attached_seen_active: bool = False
        self._teleop_starting_count: int = 0
        self._completed_sidecar_runs: deque[str] = deque(maxlen=128)
        self._sidecar_uploads: list[dict[str, Any]] = []
        self._interrupted_run_ids: deque[str] = deque(maxlen=32)
        self._last_sidecar_arm_stamp: dict[ArmSide, float] = {}

        # Session generation fence (R08) & closed marker.
        self._session_generation: int = 0
        self._session_closed: bool = False

        # Background workers: acquisition watcher, marker dispatcher, off-tick file cleanup.
        self._acq_watcher = AcquisitionWatcher(
            is_closed=self._is_closed,
            is_connected=self._is_connected,
            watch_fn=self._open_watch_stream,
            status_fn=self._sink_status_recording,
            has_status_fn=lambda: callable(
                getattr(self._sink, "status_recording", None)
            ),
            on_event=self._handle_acquisition_event,
        )
        self._marker_worker = MarkerWorker(
            mark_fn=lambda kind, data, expected_run_id: self._sink.mark_recording(
                kind, data, expected_run_id=expected_run_id
            ),
            is_stale_gen=self._is_generation_stale,
            record_event=self._record_event,
        )
        self._cleanup_worker = DetachedCleanupWorker()

        # F5 / R08 / R09 / D01: Single serialized recording worker with per-worker queue,
        # intended state, and episode tokens.
        self._op_exec_lock = threading.RLock()
        self._op_cond = threading.Condition()
        self._worker: _WorkerQueue | None = None
        self._op_stopped: bool = False
        self._next_episode_token: int = 0
        self._active_episode_token: int | None = None
        self._intended_active: bool = False
        self._intended_episode_token: int | None = None
        self._pending_errors: deque[RecordingErrorEvent] = deque(maxlen=32)

    @property
    def _teleop_starting_recording(self) -> bool:
        return self._teleop_starting_count > 0

    @property
    def acq_watch_thread(self) -> threading.Thread | None:
        return self._acq_watcher.thread

    @property
    def session_generation(self) -> int:
        with self._op_cond:
            return self._session_generation

    @property
    def attached_run_id(self) -> str | None:
        with self.sidecar_lock:
            return self._attached_run_id

    @property
    def sidecar_uploads(self) -> tuple[dict[str, Any], ...]:
        with self.sidecar_lock:
            return tuple(dict(entry) for entry in self._sidecar_uploads)

    @property
    def intended_recording_active(self) -> bool:
        with self._op_cond:
            return self._intended_active

    @property
    def recording_active_or_starting(self) -> bool:
        return self.intended_recording_active

    @property
    def interrupted_run_id(self) -> str | None:
        with self.sidecar_lock:
            return self._interrupted_run_ids[-1] if self._interrupted_run_ids else None

    def _record_interrupted_run_id(self, run_id: str | None) -> None:
        if run_id:
            with self.sidecar_lock:
                if run_id not in self._interrupted_run_ids:
                    self._interrupted_run_ids.append(run_id)

    def pop_interrupted_run_id(self) -> str | None:
        with self.sidecar_lock:
            return (
                self._interrupted_run_ids.popleft()
                if self._interrupted_run_ids
                else None
            )

    def pop_interrupted_run_ids(self) -> tuple[str, ...]:
        with self.sidecar_lock:
            out = tuple(self._interrupted_run_ids)
            self._interrupted_run_ids.clear()
            return out

    def effective_recording_status(self) -> tuple[bool, str | None, str | None]:
        with self.sidecar_lock:
            if self.recording_active:
                return True, self.active_run_id, self.active_episode_uuid
            if self._attached_run_id is not None:
                return True, self._attached_run_id, self._attached_episode_uuid
            return False, None, None

    def reset_for_start(self) -> None:
        self._marker_worker.reset()
        self._cleanup_worker.reset()
        self._discard_queued_ops(reason="session restarted")
        with self._op_cond:
            if self._worker is not None:
                self._worker.queue.append(None)
                self._worker = None
                self._op_cond.notify_all()
            self._op_exec_lock = threading.RLock()
            self._session_generation += 1
            self._session_closed = False
            self._op_stopped = False
            self._intended_active = False
            self._intended_episode_token = None
            self._pending_errors.clear()

    def _is_generation_stale(self, expected_generation: int | None) -> bool:
        if self._is_closed() or self._session_closed:
            return True
        if expected_generation is None:
            return False
        with self._op_cond:
            return expected_generation != self._session_generation

    def _clear_active_recording_state_locked(self) -> None:
        self.recording_active = False
        self.active_run_id = None
        self.active_episode_uuid = None
        self.active_traceparent = None
        self._active_sidecar_manifest_path = None
        self._active_sidecar_origin = None
        self._clear_start_sidecar_path = False
        self._sidecar_stream_enabled = False
        self._active_episode_token = None

    def _cleanup_sidecar_staging_dir(self, staging_dir: Path | None = None) -> None:
        target = self._sidecar_staging_dir if staging_dir is None else staging_dir
        if staging_dir is None or staging_dir == self._sidecar_staging_dir:
            self._sidecar_staging_dir = None
        cleanup_staging_dir(target)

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

    def flush_cleanup(self, timeout_s: float = 2.0) -> bool:
        return self._cleanup_worker.flush(timeout_s=timeout_s)

    def stop_cleanup_worker(self, timeout_s: float = 1.0) -> None:
        self._cleanup_worker.stop(timeout_s=timeout_s)

    # ------------------------------------------------------------------
    # F5 / R08 / R09: Serialized generation-fenced recording worker
    # ------------------------------------------------------------------

    def _op_worker_loop(self, worker_state: _WorkerQueue) -> None:
        while True:
            with self._op_cond:
                while not worker_state.queue:
                    self._op_cond.wait()
                op = worker_state.queue.popleft()
            if op is None:
                return
            try:
                with self._op_cond:
                    stale = (
                        self._session_closed
                        or op.generation != self._session_generation
                    )
                if stale:
                    if op.done is not None:
                        op.error = RuntimeError(
                            "Recording operation superseded by disconnect or close"
                        )
                    continue
                op.result = op.fn()
            except Exception as exc:
                if op.done is not None:
                    op.error = exc
                else:
                    with self._op_cond:
                        if (
                            not self._session_closed
                            and op.generation == self._session_generation
                        ):
                            self._pending_errors.append(
                                RecordingErrorEvent(
                                    exc=exc,
                                    context=op.context,
                                    generation=op.generation,
                                )
                            )
            finally:
                if op.done is not None:
                    op.done.set()
                with self._op_cond:
                    worker_state.in_flight = max(0, worker_state.in_flight - 1)
                    if worker_state.in_flight == 0:
                        self._op_cond.notify_all()

    def _reconcile_failed_start_intent(
        self, episode_token: int, expected_generation: int | None = None
    ) -> None:
        with self.sidecar_lock:
            with self._op_cond:
                stale = (
                    self._session_closed
                    or self._is_closed()
                    or (
                        expected_generation is not None
                        and expected_generation != self._session_generation
                    )
                )
                if stale:
                    return
                if self._intended_episode_token == episode_token:
                    if self.recording_active and self._active_episode_token is not None:
                        self._intended_active = True
                        self._intended_episode_token = self._active_episode_token
                    else:
                        self._intended_active = False
                        self._intended_episode_token = None

    def _enqueue_op_locked(self, op: _RecordingOp) -> None:
        worker = self._worker
        if worker is None or worker.thread is None or not worker.thread.is_alive():
            worker = _WorkerQueue(queue=deque())
            thread = threading.Thread(
                target=self._op_worker_loop,
                args=(worker,),
                name="teleop-recording-worker",
                daemon=True,
            )
            worker.thread = thread
            self._worker = worker
            thread.start()
        worker.queue.append(op)
        worker.in_flight += 1
        self._op_cond.notify_all()

    def _enqueue_start_locked(
        self,
        *,
        run_id: str | None = None,
        extra_tags: Mapping[str, str] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
        trigger_event: TriggerEvent | None = None,
    ) -> bool:
        if self._op_stopped or self._is_closed() or self._session_closed:
            return False
        if self._intended_active:
            return False
        self._next_episode_token += 1
        tok = self._next_episode_token
        self._intended_active = True
        self._intended_episode_token = tok
        op_gen = self._session_generation
        tags_copy = dict(extra_tags) if extra_tags is not None else None
        meta_copy = dict(extra_metadata) if extra_metadata is not None else None

        def _run() -> None:
            res = self._start_episode_impl(
                run_id=run_id,
                extra_tags=tags_copy,
                extra_metadata=meta_copy,
                expected_generation=op_gen,
                episode_token=tok,
                require_connected=True,
            )
            if res is not None and trigger_event is not None:
                self.write_trigger(trigger_event)

        self._enqueue_op_locked(
            _RecordingOp(
                context="start_episode",
                generation=op_gen,
                fn=_run,
                episode_token=tok,
            )
        )
        return True

    def _enqueue_stop_locked(
        self,
        *,
        outcome: EpisodeOutcome = "success",
        outcome_reason: str | None = None,
        trigger_event: TriggerEvent | None = None,
    ) -> bool:
        if self._op_stopped or self._is_closed() or self._session_closed:
            return False
        if not self._intended_active or self._intended_episode_token is None:
            return False
        target_token = self._intended_episode_token
        self._intended_active = False
        self._intended_episode_token = None
        op_gen = self._session_generation

        def _run() -> None:
            if trigger_event is not None:
                self.write_trigger(trigger_event)
            self._stop_episode_impl(
                outcome=outcome,
                outcome_reason=outcome_reason,
                expected_generation=op_gen,
                expected_token=target_token,
            )

        self._enqueue_op_locked(
            _RecordingOp(
                context="stop_episode",
                generation=op_gen,
                fn=_run,
                episode_token=target_token,
            )
        )
        return True

    def _submit_sync_op(
        self,
        *,
        context: str,
        fn_factory: Callable[[int, int | None], Callable[[], Any]],
        allocate_start_token: bool = False,
        consume_stop_token: bool = False,
    ) -> Any:
        """Execute a synchronous lifecycle call through the single serialized queue."""
        current = threading.current_thread()
        with self._op_cond:
            on_worker = self._worker is not None and current is self._worker.thread
            done = None if on_worker else threading.Event()
            if not on_worker and (self._op_stopped or self._session_closed):
                if consume_stop_token:
                    return None
                raise RuntimeError("RecordingCoordinator is closed")
            gen = self._session_generation
            tok: int | None = None
            if allocate_start_token:
                if self._intended_active:
                    raise RuntimeError("Recording episode is already active")
                self._next_episode_token += 1
                tok = self._next_episode_token
                self._intended_active = True
                self._intended_episode_token = tok
            elif consume_stop_token:
                if not self._intended_active:
                    return None
                tok = self._intended_episode_token
                self._intended_active = False
                self._intended_episode_token = None
            if on_worker:
                fn = fn_factory(gen, tok)
            else:
                op = _RecordingOp(
                    context=context,
                    generation=gen,
                    fn=fn_factory(gen, tok),
                    done=done,
                    episode_token=tok,
                )
                self._enqueue_op_locked(op)
        if on_worker:
            return fn()
        assert done is not None
        done.wait()
        if op.error is not None:
            raise op.error
        return op.result

    def enqueue_start_episode(
        self,
        *,
        run_id: str | None = None,
        extra_tags: Mapping[str, str] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
        trigger_event: TriggerEvent | None = None,
    ) -> bool:
        with self._op_cond:
            return self._enqueue_start_locked(
                run_id=run_id,
                extra_tags=extra_tags,
                extra_metadata=extra_metadata,
                trigger_event=trigger_event,
            )

    def _enqueue_stop_attached_locked(
        self,
        *,
        attached_run_id: str,
        outcome: EpisodeOutcome = "success",
        outcome_reason: str | None = None,
        trigger_event: TriggerEvent | None = None,
    ) -> bool:
        if self._op_stopped or self._is_closed() or self._session_closed:
            return False
        op_gen = self._session_generation

        def _run() -> None:
            if trigger_event is not None:
                self.write_trigger(trigger_event)
            self._stop_attached_episode_impl(
                expected_run_id=attached_run_id,
                outcome=outcome,
                outcome_reason=outcome_reason,
                expected_generation=op_gen,
            )

        self._enqueue_op_locked(
            _RecordingOp(
                context="stop_attached_episode",
                generation=op_gen,
                fn=_run,
            )
        )
        return True

    def enqueue_stop_episode(
        self,
        *,
        outcome: EpisodeOutcome = "success",
        outcome_reason: str | None = None,
    ) -> bool:
        with self._op_cond:
            if self._intended_active:
                return self._enqueue_stop_locked(
                    outcome=outcome, outcome_reason=outcome_reason
                )
            with self.sidecar_lock:
                attached_run_id = self._attached_run_id
            if attached_run_id is not None:
                return self._enqueue_stop_attached_locked(
                    attached_run_id=attached_run_id,
                    outcome=outcome,
                    outcome_reason=outcome_reason,
                )
            return False

    def enqueue_toggle_recording(
        self,
        *,
        outcome: EpisodeOutcome = "success",
        outcome_reason: str | None = None,
        trigger_event: TriggerEvent | None = None,
    ) -> bool:
        """Atomically enqueue either a start or a run-identified stop based on intended state."""
        with self._op_cond:
            if not self._intended_active:
                with self.sidecar_lock:
                    attached_run_id = self._attached_run_id
                if attached_run_id is not None:
                    self._enqueue_stop_attached_locked(
                        attached_run_id=attached_run_id,
                        outcome=outcome,
                        outcome_reason=outcome_reason,
                        trigger_event=trigger_event,
                    )
                    return False
                payload = trigger_event.payload if trigger_event is not None else {}
                raw_run_id = payload.get("run_id")
                extra_tags = payload.get("tags")
                extra_metadata = payload.get("metadata")
                return self._enqueue_start_locked(
                    run_id=str(raw_run_id) if raw_run_id is not None else None,
                    extra_tags=extra_tags if isinstance(extra_tags, Mapping) else None,
                    extra_metadata=(
                        extra_metadata if isinstance(extra_metadata, Mapping) else None
                    ),
                    trigger_event=trigger_event,
                )
            self._enqueue_stop_locked(
                outcome=outcome,
                outcome_reason=outcome_reason,
                trigger_event=trigger_event,
            )
            return False

    def enqueue_attach_sidecar(self, run_id: str) -> bool:
        with self._op_cond:
            if self._op_stopped or self._is_closed() or self._session_closed:
                return False
            op_gen = self._session_generation

            def _run() -> None:
                if (
                    self._is_generation_stale(op_gen)
                    or not self._is_connected()
                    or self.recording_active
                    or self.attached_run_id is not None
                ):
                    return
                self.attach_sidecar(run_id)

            self._enqueue_op_locked(
                _RecordingOp(context="attach_sidecar", generation=op_gen, fn=_run)
            )
            return True

    def enqueue_cleanup_orphaned(self, interrupted_run_id: str) -> bool:
        with self._op_cond:
            if self._op_stopped or self._is_closed() or self._session_closed:
                return False
            op_gen = self._session_generation

            def _run() -> None:
                if self._is_generation_stale(op_gen) or not self._is_connected():
                    return
                self.cleanup_orphaned_recording(interrupted_run_id)

            self._enqueue_op_locked(
                _RecordingOp(
                    context="cleanup_orphaned_recording",
                    generation=op_gen,
                    fn=_run,
                )
            )
            return True

    def drain_errors(self) -> list[RecordingErrorEvent]:
        with self._op_cond:
            if not self._pending_errors:
                return []
            current_gen = self._session_generation
            out = [ev for ev in self._pending_errors if ev.generation == current_gen]
            self._pending_errors.clear()
            return out

    def flush_ops(self, timeout_s: float = 5.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._op_cond:
            while True:
                worker = self._worker
                if worker is None or worker.in_flight <= 0:
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._op_cond.wait(timeout=remaining)

    def _discard_queued_ops(self, *, reason: str = "transport disconnected") -> None:
        discarded_sync: list[_RecordingOp] = []
        with self._op_cond:
            worker = self._worker
            if worker is not None:
                dropped = 0
                kept: deque[_RecordingOp | None] = deque()
                for item in worker.queue:
                    if item is None:
                        kept.append(None)
                    else:
                        dropped += 1
                        if item.done is not None:
                            discarded_sync.append(item)
                worker.queue = kept
                if dropped:
                    worker.in_flight = max(0, worker.in_flight - dropped)
                    self._op_cond.notify_all()
        for op in discarded_sync:
            op.error = RuntimeError(f"Recording operation canceled: {reason}")
            if op.done is not None:
                op.done.set()

    def stop_worker(self, timeout_s: float = 2.0) -> bool:
        with self._op_cond:
            self._op_stopped = True
            worker = self._worker
            self._worker = None
            if worker is None or worker.thread is None:
                return True
            worker.queue.append(None)
            self._op_cond.notify_all()
            thread = worker.thread
        if thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=float(timeout_s))
        return not thread.is_alive()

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
        for key, value in (
            ("expected_run_id", expected_run_id),
            ("episode_kind", episode_kind),
            ("contains_recovery", contains_recovery),
            ("failure_mode", failure_mode),
            ("retention_policy", retention_policy),
            ("assignment_id", assignment_id),
        ):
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

    def _should_stream_live_sidecar(self) -> bool:
        rec = self._get_config().recording
        return (
            rec.stream_sidecar
            and self._sink_supports_live_sidecar()
            and (rec.sidecar_dir is not None or rec.sidecar_in_run_dir)
        )

    def _sink_stream_sidecar(
        self,
        chunks: Any,
        *,
        live: bool = False,
        on_cancel_handle: Callable[[Callable[[], None] | None], None] | None = None,
        traceparent: str | None = None,
    ) -> dict[str, Any]:
        stream_fn = getattr(self._sink, "stream_sidecar", None)
        if not callable(stream_fn):
            raise RuntimeError("ControlSink does not support stream_sidecar()")
        kwargs: dict[str, Any] = {"live": live, "on_cancel_handle": on_cancel_handle}
        if traceparent is not None:
            kwargs["traceparent"] = traceparent
        res = stream_fn(chunks, **kwargs)
        return dict(res) if isinstance(res, Mapping) else {}

    def _sink_upload_sidecar(
        self,
        *,
        run_id: str,
        payload: bytes,
        stream_name: str = DEFAULT_RUN_DIR_SIDECAR_FILENAME,
        traceparent: str | None = None,
    ) -> dict[str, Any]:
        upload_fn = getattr(self._sink, "upload_sidecar", None)
        if not callable(upload_fn):
            raise RuntimeError("ControlSink does not support upload_sidecar()")
        kwargs: dict[str, Any] = {
            "run_id": run_id,
            "payload": payload,
            "stream_name": stream_name,
        }
        if traceparent is not None:
            kwargs["traceparent"] = traceparent
        res = upload_fn(**kwargs)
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
            outcome="aborted", outcome_reason=reason, expected_run_id=expected_run_id
        )

    def _sink_status_recording(self) -> dict[str, Any] | None:
        status_fn = getattr(self._sink, "status_recording", None)
        if not callable(status_fn):
            return None
        result = status_fn()
        return dict(result) if isinstance(result, Mapping) else None

    def _release_recording_lease_best_effort(self) -> None:
        release_fn = getattr(self._sink, "release_lease", None)
        if callable(release_fn):
            try:
                release_fn(resource="recording")
            except Exception:
                pass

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

    def _run_finalize_sidecar(
        self,
        *,
        staging_dir: Path | None,
        **kwargs: Any,
    ) -> SidecarFinalizeResult:
        if staging_dir == self._sidecar_staging_dir:
            self._sidecar_staging_dir = None
        return finalize_sidecar(
            staging_dir=staging_dir,
            upload_sidecar_fn=self._sink_upload_sidecar,
            supports_upload=self._sink_supports_upload_sidecar(),
            record_event=self._record_event,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Marker & Acquisition watcher delegation
    # ------------------------------------------------------------------

    def emit_marker(self, kind: str, payload: Mapping[str, Any] | None = None) -> None:
        # R09 / Bug #1: Atomically capture owned OR externally-attached run_id before enqueuing marker.
        with self.sidecar_lock:
            if self.recording_active and self.active_run_id:
                expected_run_id = self.active_run_id
            elif self._attached_run_id:
                expected_run_id = self._attached_run_id
            else:
                return
        with self._op_cond:
            op_gen = self._session_generation
        if not self._is_connected():
            return
        self._marker_worker.enqueue(
            kind,
            dict(payload or {}),
            self._ensure_trace_id(),
            expected_run_id,
            op_gen,
        )

    def flush_markers(self, timeout_s: float = 1.0) -> bool:
        return self._marker_worker.flush(timeout_s=timeout_s)

    def discard_queued_markers(self) -> None:
        self._marker_worker.discard_queued()

    def stop_marker_worker(self, timeout_s: float = 0.5) -> None:
        self._marker_worker.stop(timeout_s=timeout_s)

    def _open_watch_stream(self) -> Any:
        watch_fn = getattr(self._sink, "watch_acquisition", None)
        return watch_fn() if callable(watch_fn) else None

    def start_acquisition_watcher(self) -> None:
        if (
            self._is_closed()
            or not self._is_connected()
            or not self._should_stream_live_sidecar()
        ):
            return
        self._acq_watcher.start()

    def stop_acquisition_watcher(self, *, join_timeout_s: float = 0.0) -> None:
        self._acq_watcher.stop(join_timeout_s=join_timeout_s)

    def _handle_acquisition_event(self, event: AcquisitionStateEvent) -> None:
        if event.state == "recording" and event.run_id:
            self._on_external_acquisition_recording(event.run_id, event.episode_uuid)
        elif event.state == "finalizing":
            self._on_external_acquisition_finalizing(event.run_id)
        elif event.state in ("canceled", "failed", "complete", "idle"):
            self._on_external_acquisition_ended(event.run_id, event.state)

    def _finish_watched_sidecar(
        self,
        run_id: str,
        sidecar: JsonlInputSidecar | None,
        live_stream: LiveSidecarStream | None,
        staging_dir: Path | None,
        *,
        abort: bool,
        end_state: str = "finalizing",
        traceparent: str | None = None,
    ) -> dict[str, Any] | None:
        fin = self._run_finalize_sidecar(
            run_id=run_id,
            sidecar=sidecar,
            live_stream=live_stream,
            staging_dir=staging_dir,
            use_stream_sidecar=False,
            abort=abort,
            end_state=end_state,
            traceparent=traceparent,
            event_source="sidecar",
        )
        if fin.error is not None:
            logger.warning(
                "Failed finalizing live sidecar for %s: %s", run_id, fin.error
            )
            self._record_event(
                "WARN",
                "sidecar",
                f"Failed finalizing live sidecar for {run_id}: {fin.error}",
            )
            return None
        if fin.upload_res is not None:
            with self.sidecar_lock:
                self._sidecar_uploads.append(dict(fin.upload_res))
            self._record_event(
                "INFO",
                "sidecar",
                f"Finalized live sidecar for {run_id} ({fin.upload_res.get('bytes_written', 0)} bytes)",
            )
            logger.info(
                "Finalized live sidecar for %s (%d bytes, sha256=%s, dropped=%d)",
                run_id,
                int(fin.upload_res.get("bytes_written", 0)),
                fin.upload_res.get("sha256_hex", ""),
                int((fin.sidecar_stats or {}).get("dropped_chunks", 0)),
            )
        return fin.upload_res

    def _detach_attached_locked(
        self,
    ) -> tuple[
        str,
        JsonlInputSidecar | None,
        LiveSidecarStream | None,
        Path | None,
        str | None,
    ]:
        assert self._attached_run_id is not None
        out = (
            self._attached_run_id,
            self.sidecar,
            self.live_sidecar,
            self._sidecar_staging_dir,
            self._attached_traceparent,
        )
        self.sidecar = None
        self.live_sidecar = None
        self._sidecar_staging_dir = None
        self._attached_run_id = None
        self._attached_episode_uuid = None
        self._attached_traceparent = None
        self._attached_seen_active = False
        self._completed_sidecar_runs.append(out[0])
        return out

    def _on_external_acquisition_recording(
        self, run_id: str, episode_uuid: str | None
    ) -> None:
        detached: (
            tuple[
                str,
                JsonlInputSidecar | None,
                LiveSidecarStream | None,
                Path | None,
                str | None,
            ]
            | None
        ) = None
        watch_gen = self.session_generation

        with self.sidecar_lock:
            if (
                self._is_generation_stale(watch_gen)
                or self.recording_active
                or self._teleop_starting_recording
                or run_id in self._completed_sidecar_runs
            ):
                return
            if self._attached_run_id == run_id and self.sidecar is not None:
                self._attached_seen_active = True
                if episode_uuid and not self._attached_episode_uuid:
                    self._attached_episode_uuid = episode_uuid
                return
            if self._attached_run_id is not None and self._attached_run_id != run_id:
                detached = self._detach_attached_locked()

        if detached is not None:
            old_id, old_sc, old_live, old_stage, old_tp = detached
            if old_sc is not None or old_live is not None:
                self._finish_watched_sidecar(
                    old_id, old_sc, old_live, old_stage, abort=False, traceparent=old_tp
                )

        if self._is_generation_stale(watch_gen) or not self._is_connected():
            return

        sidecar_dir = self._get_config().recording.sidecar_dir
        local_path = (
            (Path(sidecar_dir) / f"{run_id}.jsonl").resolve()
            if sidecar_dir is not None and not is_run_dir_sentinel(sidecar_dir)
            else None
        )
        sidecar_metadata, episode_traceparent = self._build_sidecar_metadata()
        try:
            new_sidecar, new_live = open_live_sidecar_for_run(
                run_id,
                local_path=local_path,
                metadata=sidecar_metadata,
                producer_id=self._sink_sidecar_producer_id(),
                stream_sidecar_fn=self._sink_stream_sidecar,
                episode_uuid=episode_uuid,
                traceparent=episode_traceparent,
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
                not self._is_generation_stale(watch_gen)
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
                self._attached_traceparent = episode_traceparent
                self._attached_seen_active = True
                installed = True

        if not installed:
            close_detached_sidecar_resources(new_sidecar, new_live, None)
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
            target_id, sidecar, live_stream, staging_dir, attached_tp = (
                self._detach_attached_locked()
            )
        self._finish_watched_sidecar(
            target_id,
            sidecar,
            live_stream,
            staging_dir,
            abort=False,
            traceparent=attached_tp,
        )

    def _on_external_acquisition_ended(self, run_id: str | None, state: str) -> None:
        with self.sidecar_lock:
            if self.recording_active or self._attached_run_id is None:
                return
            target_id = self._attached_run_id
            matches = (run_id is not None and run_id == target_id) or (
                self._attached_seen_active and (run_id is None or run_id != target_id)
            )
            if not matches:
                return
            target_id, sidecar, live_stream, staging_dir, attached_tp = (
                self._detach_attached_locked()
            )
        self._finish_watched_sidecar(
            target_id,
            sidecar,
            live_stream,
            staging_dir,
            abort=True,
            end_state=state,
            traceparent=attached_tp,
        )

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

    def _reconcile_stale_start(self, effective_run_id: str) -> None:
        if self._is_closed() or self._session_closed:
            if self._is_connected():
                try:
                    self._sink_stop_recording(
                        outcome="aborted",
                        outcome_reason="session_closed",
                        expected_run_id=effective_run_id,
                    )
                except Exception:
                    pass
            return
        if self._is_connected():
            self.enqueue_cleanup_orphaned(effective_run_id)
        else:
            self._record_interrupted_run_id(effective_run_id)

    # ------------------------------------------------------------------
    # Synchronous & serialized episode & sidecar lifecycle API
    # ------------------------------------------------------------------

    def start_episode(
        self,
        run_id: str | None = None,
        extra_tags: Mapping[str, str] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        def _factory(gen: int, tok: int | None) -> Callable[[], Any]:
            def _run() -> dict[str, Any]:
                res = self._start_episode_impl(
                    run_id=run_id,
                    extra_tags=extra_tags,
                    extra_metadata=extra_metadata,
                    expected_generation=gen,
                    episode_token=tok,
                    require_connected=False,
                    **kwargs,
                )
                if res is None:
                    raise RuntimeError(
                        "Session disconnected or closed during start_episode"
                    )
                return res

            return _run

        return self._submit_sync_op(
            context="start_episode", fn_factory=_factory, allocate_start_token=True
        )

    def _start_episode_impl(
        self,
        *,
        run_id: str | None = None,
        extra_tags: Mapping[str, str] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
        task_id: str | None = None,
        task_description: str | None = None,
        episode_kind: EpisodeKind | None = None,
        contains_recovery: bool | None = None,
        failure_mode: str | None = None,
        retention_policy: RetentionPolicy | None = None,
        assignment_id: str | None = None,
        scene_id: str | None = None,
        traceparent: str | None = None,
        expected_generation: int | None = None,
        episode_token: int | None = None,
        require_connected: bool = False,
    ) -> dict[str, Any] | None:
        with self._op_exec_lock:
            if self._is_generation_stale(expected_generation) or (
                require_connected and not self._is_connected()
            ):
                if episode_token is not None:
                    self._reconcile_failed_start_intent(
                        episode_token, expected_generation
                    )
                return None

            with self.sidecar_lock:
                if self.recording_active:
                    if episode_token is not None:
                        self._reconcile_failed_start_intent(
                            episode_token, expected_generation
                        )
                    raise RuntimeError("Recording episode is already active")
                if self._attached_run_id is not None:
                    if episode_token is not None:
                        self._reconcile_failed_start_intent(
                            episode_token, expected_generation
                        )
                    raise RuntimeError(
                        "External sidecar is attached; call push_sidecar() before starting a teleop-owned episode"
                    )
                self._teleop_starting_count += 1

            rec = self._get_config().recording
            published = False
            try:
                # R10: Never invoke retargeter.reset() on the worker thread.
                self._request_hand_retargeter_reset()
                tags = {
                    **rec.tags,
                    **(dict(extra_tags) if extra_tags is not None else {}),
                }
                metadata, episode_traceparent = self._build_sidecar_metadata(
                    extra_metadata=extra_metadata, traceparent=traceparent
                )
                use_live = self._should_stream_live_sidecar()
                use_stream = use_live or (
                    rec.stream_sidecar
                    and self._sink_supports_upload_sidecar()
                    and (rec.sidecar_dir is not None or rec.sidecar_in_run_dir)
                )
                metadata["teleop_sidecar_expected"] = bool(
                    use_stream or rec.sidecar_dir is not None or rec.sidecar_in_run_dir
                )
                sent_start_path = False
                if (
                    not use_stream
                    and rec.sidecar_dir is not None
                    and not is_run_dir_sentinel(rec.sidecar_dir)
                    and run_id is not None
                ):
                    metadata["teleop_sidecar_path"] = str(
                        (Path(rec.sidecar_dir) / f"{run_id}.jsonl").resolve()
                    )
                    sent_start_path = True

                active_task: ActiveTask | None = None
                if rec.supervisor_socket is not None or (
                    rec.supervisor_url is not None and rec.supervisor_url.strip()
                ):
                    active_task = self._fetch_active_task(
                        supervisor_url=rec.supervisor_url,
                        supervisor_socket=rec.supervisor_socket,
                        timeout_s=rec.supervisor_timeout_s,
                    )

                resolved_task_id = (
                    task_id
                    if task_id is not None
                    else (
                        active_task.task_id
                        if active_task is not None and active_task.task_id is not None
                        else rec.task_id
                    )
                )
                resolved_task_description = (
                    task_description
                    if task_description is not None
                    else (
                        active_task.task_description
                        if active_task is not None
                        and active_task.task_description is not None
                        else (
                            rec.task_description
                            if rec.task_description is not None
                            else rec.task
                        )
                    )
                )
                resolved_scene_id = (
                    scene_id
                    if scene_id is not None
                    else (
                        active_task.scene_id
                        if active_task is not None and active_task.scene_id is not None
                        else rec.scene_id
                    )
                )
                resolved_assignment_id = (
                    assignment_id
                    if assignment_id is not None
                    else (
                        active_task.assignment_id
                        if active_task is not None
                        and active_task.assignment_id is not None
                        else rec.assignment_id
                    )
                )

                start_kwargs: dict[str, Any] = {
                    "run_id": run_id,
                    "collection_mode": rec.collection_mode,
                    "tags": tags,
                    "metadata": metadata,
                    "traceparent": episode_traceparent,
                    "require_action_source": bool(rec.require_action_source),
                }
                for key, value in (
                    ("task", resolved_task_description),
                    ("task_id", resolved_task_id),
                    ("operator_id", rec.operator_id),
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
                    ("assignment_id", resolved_assignment_id),
                    ("scene_id", resolved_scene_id),
                ):
                    if value is not None:
                        start_kwargs[key] = value
                if resolved_task_description is not None and _callable_accepts_kwarg(
                    self._sink.start_recording, "task_description"
                ):
                    start_kwargs["task_description"] = resolved_task_description

                res = self._sink.start_recording(**start_kwargs)
                effective_run_id = str(
                    res.get("run_id")
                    or run_id
                    or f"episode_{self._stats.episodes_started + 1}"
                )

                if self._is_generation_stale(expected_generation):
                    self._reconcile_stale_start(effective_run_id)
                    return None

                staging_dir: Path | None = None
                if use_stream:
                    sidecar_dir = rec.sidecar_dir
                    if sidecar_dir is not None and not is_run_dir_sentinel(sidecar_dir):
                        local_path: Path | None = (
                            Path(sidecar_dir) / f"{effective_run_id}.jsonl"
                        ).resolve()
                    elif use_live:
                        local_path = None
                    else:
                        staging_dir = Path(
                            tempfile.mkdtemp(prefix="stator_teleop_sidecar_")
                        )
                        local_path = (
                            staging_dir / DEFAULT_RUN_DIR_SIDECAR_FILENAME
                        ).resolve()
                    manifest_path, sidecar_origin, clear_start_path = None, None, False
                else:
                    local_path, manifest_path, sidecar_origin, clear_start_path = (
                        resolve_sidecar_placement(
                            rec,
                            effective_run_id=effective_run_id,
                            raw_run_dir=res.get("run_dir"),
                            sent_start_sidecar_path=sent_start_path,
                        )
                    )

                raw_uuid = res.get("episode_uuid")
                episode_uuid = (
                    raw_uuid.strip()
                    if isinstance(raw_uuid, str) and raw_uuid.strip()
                    else None
                )

                new_sidecar: JsonlInputSidecar | None = None
                new_live: LiveSidecarStream | None = None
                if local_path is not None or use_live:
                    sidecar_meta = dict(metadata)
                    if manifest_path is not None:
                        sidecar_meta["teleop_sidecar_path"] = manifest_path
                    elif clear_start_path:
                        sidecar_meta.pop("teleop_sidecar_path", None)
                    if sidecar_origin is not None:
                        sidecar_meta["teleop_sidecar_origin"] = sidecar_origin
                    try:
                        if use_live:
                            new_sidecar, new_live = open_live_sidecar_for_run(
                                effective_run_id,
                                local_path=local_path,
                                metadata=sidecar_meta,
                                producer_id=self._sink_sidecar_producer_id(),
                                stream_sidecar_fn=self._sink_stream_sidecar,
                                episode_uuid=episode_uuid,
                                traceparent=episode_traceparent,
                            )
                        else:
                            assert local_path is not None
                            new_sidecar = JsonlInputSidecar(
                                local_path,
                                run_id=effective_run_id,
                                metadata=sidecar_meta,
                                episode_uuid=episode_uuid,
                            )
                    except Exception as exc:
                        cleanup_staging_dir(staging_dir)
                        logger.error(
                            "Sidecar init failed for %s at %s (%s); rolling back remote recording",
                            effective_run_id,
                            local_path,
                            exc,
                        )
                        try:
                            self._sink_stop_recording(
                                outcome="aborted",
                                outcome_reason="sidecar_init_failed",
                                expected_run_id=effective_run_id,
                            )
                        except Exception as rb_exc:
                            logger.warning(
                                "Rollback stop_recording failed for %s: %s",
                                effective_run_id,
                                rb_exc,
                            )
                        self._record_event(
                            "ERROR",
                            "recorder",
                            f"Sidecar init failed for {effective_run_id}; aborted remote recording",
                        )
                        raise

                prev_sidecar: JsonlInputSidecar | None = None
                prev_live: LiveSidecarStream | None = None
                prev_staging: Path | None = None
                with self.sidecar_lock:
                    stale_at_publish = self._is_generation_stale(expected_generation)
                    if not stale_at_publish:
                        prev_sidecar = self.sidecar
                        prev_live = self.live_sidecar
                        prev_staging = self._sidecar_staging_dir
                        self.sidecar = new_sidecar
                        self.live_sidecar = new_live
                        self._last_sidecar_arm_stamp.clear()
                        self._sidecar_staging_dir = staging_dir
                        self._sidecar_stream_enabled = use_stream
                        self._active_sidecar_manifest_path = manifest_path
                        self._active_sidecar_origin = sidecar_origin
                        self._clear_start_sidecar_path = clear_start_path
                        self._interrupted_run_ids.clear()
                        self.recording_active = True
                        self.active_run_id = effective_run_id
                        self.active_episode_uuid = episode_uuid
                        self.active_traceparent = episode_traceparent
                        self._active_episode_token = episode_token
                        published = True

                if stale_at_publish:
                    close_detached_sidecar_resources(new_sidecar, new_live, staging_dir)
                    self._reconcile_stale_start(effective_run_id)
                    return None

                close_detached_sidecar_resources(
                    prev_sidecar,
                    prev_live,
                    prev_staging if prev_staging != staging_dir else None,
                )
            finally:
                with self.sidecar_lock:
                    self._teleop_starting_count = max(
                        0, self._teleop_starting_count - 1
                    )
                if not published and episode_token is not None:
                    self._reconcile_failed_start_intent(
                        episode_token, expected_generation
                    )

            self._set_recording_started(time.monotonic())
            self._stats.episodes_started += 1
            self._record_event(
                "INFO", "recorder", f"Episode started: {effective_run_id}"
            )
            try:
                self._sink.mark_recording(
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
                    "WARN", "recorder", f"Marker episode_start failed: {exc}"
                )
            return res

    def stop_episode(
        self,
        *,
        outcome: EpisodeOutcome = "success",
        outcome_reason: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any] | None:
        return self._submit_sync_op(
            context="stop_episode",
            fn_factory=lambda gen, tok: (
                lambda: self._stop_episode_impl(
                    outcome=outcome,
                    outcome_reason=outcome_reason,
                    expected_generation=gen,
                    expected_token=tok,
                    **kwargs,
                )
            ),
            consume_stop_token=True,
        )

    def _stop_episode_impl(
        self,
        *,
        outcome: EpisodeOutcome = "success",
        outcome_reason: str | None = None,
        episode_kind: EpisodeKind | None = None,
        contains_recovery: bool | None = None,
        failure_mode: str | None = None,
        retention_policy: RetentionPolicy | None = None,
        assignment_id: str | None = None,
        expected_generation: int | None = None,
        expected_token: int | None = None,
    ) -> dict[str, Any] | None:
        with self._op_exec_lock:
            if expected_generation is not None and self._is_generation_stale(
                expected_generation
            ):
                return None
            with self.sidecar_lock:
                if not self.recording_active:
                    return None
                if (
                    expected_token is not None
                    and self._active_episode_token is not None
                    and self._active_episode_token != expected_token
                ):
                    return None
                run_id = self.active_run_id
                active_token = self._active_episode_token
                active_traceparent = self.active_traceparent
                sidecar = self.sidecar
                live_stream = self.live_sidecar
                sidecar_path = (
                    str(sidecar.path.resolve())
                    if sidecar is not None and sidecar.path is not None
                    else None
                )
                manifest_path = self._active_sidecar_manifest_path
                sidecar_origin = self._active_sidecar_origin
                clear_start_path = self._clear_start_sidecar_path
                use_stream = self._sidecar_stream_enabled
                staging_dir = self._sidecar_staging_dir

            mark_payload: dict[str, Any] = {"outcome": outcome}
            if outcome_reason is not None:
                mark_payload["outcome_reason"] = outcome_reason
            if run_id is not None:
                mark_payload["run_id"] = run_id

            fin = SidecarFinalizeResult(sidecar_origin=sidecar_origin)
            try:
                self.flush_markers(timeout_s=1.0)
                try:
                    self._sink.mark_recording(
                        "episode_end", mark_payload, expected_run_id=run_id
                    )
                except Exception as exc:
                    logger.warning("Failed to emit episode_end marker: %s", exc)
                    self._record_event(
                        "WARN", "recorder", f"Marker episode_end failed: {exc}"
                    )
                finally:
                    self._request_hand_retargeter_reset()
                    with self.sidecar_lock:
                        self.sidecar = None
                        self.live_sidecar = None
                        if run_id is not None:
                            self._completed_sidecar_runs.append(run_id)

                if run_id is not None and (
                    live_stream is not None
                    or sidecar is not None
                    or staging_dir is not None
                ):
                    fin = self._run_finalize_sidecar(
                        run_id=run_id,
                        sidecar=sidecar,
                        live_stream=live_stream,
                        staging_dir=staging_dir,
                        use_stream_sidecar=use_stream,
                        abort=False,
                        traceparent=active_traceparent,
                        event_source="recorder",
                        sidecar_origin=sidecar_origin,
                    )
                    if fin.manifest_path is not None:
                        manifest_path = fin.manifest_path
                    sidecar_origin = fin.sidecar_origin
                    if fin.error is not None:
                        logger.warning(
                            "StreamSidecar upload failed for %s: %s", run_id, fin.error
                        )
                        self._record_event(
                            "WARN",
                            "recorder",
                            f"StreamSidecar upload failed for {run_id}: {fin.error}",
                        )
                elif sidecar is not None:
                    sidecar.close()

                metadata_update: dict[str, Any] = {
                    "hand_retargeters": self._hand_retargeter_metadata(),
                }
                time_sync_meta = self._sink_time_sync_metadata()
                if time_sync_meta is not None:
                    metadata_update.update(time_sync_meta)
                if manifest_path is not None:
                    metadata_update["teleop_sidecar_path"] = manifest_path
                elif clear_start_path:
                    metadata_update["teleop_sidecar_path"] = None
                elif (
                    sidecar_path is not None
                    and sidecar_origin is None
                    and staging_dir is None
                ):
                    metadata_update["teleop_sidecar_path"] = sidecar_path
                if fin.upload_res is not None:
                    if fin.upload_res.get("sha256_hex"):
                        metadata_update["teleop_sidecar_sha256"] = fin.upload_res[
                            "sha256_hex"
                        ]
                    if "bytes_written" in fin.upload_res:
                        metadata_update["teleop_sidecar_bytes"] = int(
                            fin.upload_res["bytes_written"]
                        )
                if fin.sidecar_stats is not None:
                    metadata_update["teleop_sidecar_stats"] = dict(fin.sidecar_stats)
                    metadata_update["teleop_sidecar_dropped_chunks"] = int(
                        fin.sidecar_stats.get("dropped_chunks", 0)
                    )
                    metadata_update["teleop_sidecar_complete"] = bool(
                        fin.sidecar_stats.get("complete", True)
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
                cleared = False
                with self.sidecar_lock:
                    stale = expected_generation is not None and (
                        self._is_generation_stale(expected_generation)
                    )
                    if (
                        not stale
                        and self.recording_active
                        and self._active_episode_token == active_token
                    ):
                        self._clear_active_recording_state_locked()
                        cleared = True
                if staging_dir is not None:
                    self._cleanup_sidecar_staging_dir(staging_dir)
                if cleared:
                    self._set_recording_started(None)

            summary: dict[str, Any] = dict(res)
            if run_id is not None:
                summary.setdefault("run_id", run_id)
            if active_traceparent is not None:
                summary["traceparent"] = active_traceparent
            summary["outcome"] = outcome
            if outcome_reason is not None:
                summary["outcome_reason"] = outcome_reason
            if fin.upload_res is not None:
                summary["sidecar_upload"] = dict(fin.upload_res)
                summary["sidecar_path"] = (
                    fin.upload_res.get("relative_path") or sidecar_path
                )
                with self.sidecar_lock:
                    self._sidecar_uploads.append(dict(fin.upload_res))
            elif sidecar_path is not None and staging_dir is None:
                summary["sidecar_path"] = sidecar_path
            if fin.sidecar_stats is not None:
                summary["sidecar_stats"] = dict(fin.sidecar_stats)
                summary["sidecar_dropped_chunks"] = int(
                    fin.sidecar_stats.get("dropped_chunks", 0)
                )
                summary["sidecar_complete"] = bool(
                    fin.sidecar_stats.get("complete", True)
                )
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

    def _stop_attached_episode_impl(
        self,
        *,
        expected_run_id: str,
        outcome: EpisodeOutcome = "success",
        outcome_reason: str | None = None,
        expected_generation: int | None = None,
    ) -> dict[str, Any] | None:
        with self._op_exec_lock:
            if expected_generation is not None and self._is_generation_stale(
                expected_generation
            ):
                return None
            with self.sidecar_lock:
                if self.recording_active or self._attached_run_id != expected_run_id:
                    return None
                target_id, sidecar, live_stream, staging_dir, attached_tp = (
                    self._detach_attached_locked()
                )

            mark_payload: dict[str, Any] = {
                "outcome": outcome,
                "run_id": target_id,
            }
            if outcome_reason is not None:
                mark_payload["outcome_reason"] = outcome_reason

            self.flush_markers(timeout_s=1.0)
            try:
                self._sink.mark_recording(
                    "episode_end", mark_payload, expected_run_id=target_id
                )
            except Exception as exc:
                logger.warning("Failed to emit episode_end marker: %s", exc)
            self._request_hand_retargeter_reset()

            if (
                sidecar is not None
                or live_stream is not None
                or staging_dir is not None
            ):
                self._finish_watched_sidecar(
                    target_id,
                    sidecar,
                    live_stream,
                    staging_dir,
                    abort=False,
                    traceparent=attached_tp,
                )

            res = self._sink_stop_recording(
                outcome=outcome,
                outcome_reason=outcome_reason,
                expected_run_id=target_id,
            )
            summary: dict[str, Any] = dict(res)
            summary.setdefault("run_id", target_id)
            summary["outcome"] = outcome
            if outcome_reason is not None:
                summary["outcome_reason"] = outcome_reason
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
                f"Episode stopped ({outcome}): {target_id}",
            )
            return res

    def _is_backend_run_confirmed_terminal(self, run_id: str | None) -> bool:
        try:
            status = self._sink_status_recording()
        except Exception:
            return False
        if not isinstance(status, Mapping) or not status:
            return False
        raw_state = (
            str(status.get("state") or status.get("status") or "").strip().lower()
        )
        if status.get("recording") is False or raw_state in _TERMINAL_ACQ_STATES:
            return True
        remote_run_id = status.get("active_run_id") or status.get("run_id")
        return bool(
            run_id is not None
            and isinstance(remote_run_id, str)
            and remote_run_id.strip()
            and remote_run_id.strip() != run_id
        )

    def cancel_episode(self, *, reason: str | None = None) -> dict[str, Any] | None:
        return self._submit_sync_op(
            context="cancel_episode",
            fn_factory=lambda gen, tok: (
                lambda: self._cancel_episode_impl(
                    reason=reason, expected_generation=gen, expected_token=tok
                )
            ),
            consume_stop_token=True,
        )

    def _cancel_episode_impl(
        self,
        *,
        reason: str | None = None,
        expected_generation: int | None = None,
        expected_token: int | None = None,
    ) -> dict[str, Any] | None:
        with self._op_exec_lock:
            if expected_generation is not None and self._is_generation_stale(
                expected_generation
            ):
                return None
            with self.sidecar_lock:
                if not self.recording_active:
                    return None
                if (
                    expected_token is not None
                    and self._active_episode_token is not None
                    and self._active_episode_token != expected_token
                ):
                    return None
                run_id = self.active_run_id
                active_token = self._active_episode_token
                sidecar = self.sidecar
                live_stream = self.live_sidecar
                staging_dir = self._sidecar_staging_dir
                self.sidecar = None
                self.live_sidecar = None
                self._sidecar_staging_dir = None
                if run_id is not None:
                    self._completed_sidecar_runs.append(run_id)

            self.discard_queued_markers()
            self._request_hand_retargeter_reset()
            close_detached_sidecar_resources(
                sidecar, live_stream, staging_dir, live_join_timeout_s=1.0
            )

            try:
                res = self._sink_cancel_recording(expected_run_id=run_id, reason=reason)
            except Exception as cancel_exc:
                # R07: Reconcile backend state before forgetting the run.
                if self._is_backend_run_confirmed_terminal(run_id):
                    cleared = False
                    with self.sidecar_lock:
                        stale = expected_generation is not None and (
                            self._is_generation_stale(expected_generation)
                        )
                        if (
                            not stale
                            and self.recording_active
                            and self._active_episode_token == active_token
                        ):
                            self._clear_active_recording_state_locked()
                            cleared = True
                    if cleared:
                        self._set_recording_started(None)
                        self._release_recording_lease_best_effort()
                        self._record_event(
                            "WARN",
                            "recorder",
                            f"Cancel failed for {run_id or 'unknown'} ({cancel_exc}); "
                            "backend confirmed terminal state",
                        )
                else:
                    # R08 + R09: Only restore active intent if this generation and active
                    # run are still live (never into cleared post-drop/closed state), and
                    # reject any queued episode ops predicated on this cancel succeeding.
                    rejected_sync: list[tuple[_RecordingOp, BaseException | None]] = []
                    restored = False
                    with self.sidecar_lock:
                        with self._op_cond:
                            stale = (
                                self._session_closed
                                or self._is_closed()
                                or (
                                    expected_generation is not None
                                    and expected_generation != self._session_generation
                                )
                            )
                            if (
                                not stale
                                and self.recording_active
                                and self._active_episode_token == active_token
                            ):
                                restored = True
                                worker = self._worker
                                if worker is not None:
                                    dropped = 0
                                    kept: deque[_RecordingOp | None] = deque()
                                    for item in worker.queue:
                                        if (
                                            item is not None
                                            and item.generation
                                            == self._session_generation
                                            and item.episode_token is not None
                                            and item.episode_token != active_token
                                        ):
                                            dropped += 1
                                            if item.context == "start_episode":
                                                err = RuntimeError(
                                                    "Recording episode is already active"
                                                )
                                                if item.done is not None:
                                                    rejected_sync.append((item, err))
                                                else:
                                                    self._pending_errors.append(
                                                        RecordingErrorEvent(
                                                            exc=err,
                                                            context=item.context,
                                                            generation=item.generation,
                                                        )
                                                    )
                                            elif item.done is not None:
                                                rejected_sync.append((item, None))
                                        else:
                                            kept.append(item)
                                    worker.queue = kept
                                    if dropped:
                                        worker.in_flight = max(
                                            0, worker.in_flight - dropped
                                        )
                                        self._op_cond.notify_all()
                                self._intended_active = True
                                self._intended_episode_token = active_token
                    for item, err in rejected_sync:
                        if err is not None:
                            item.error = err
                        else:
                            item.result = None
                        if item.done is not None:
                            item.done.set()
                    if restored:
                        self._record_event(
                            "WARN",
                            "recorder",
                            f"Cancel failed for {run_id or 'unknown'} ({cancel_exc}); "
                            "retaining active run tracking for retry",
                        )
                raise

            cleared = False
            with self.sidecar_lock:
                stale = expected_generation is not None and self._is_generation_stale(
                    expected_generation
                )
                if (
                    not stale
                    and self.recording_active
                    and self._active_episode_token == active_token
                ):
                    self._clear_active_recording_state_locked()
                    cleared = True
            if cleared:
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
        attach_gen = self.session_generation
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
        if sidecar_dir is not None and not is_run_dir_sentinel(sidecar_dir):
            local_path: Path | None = (
                Path(sidecar_dir) / f"{cleaned_run_id}.jsonl"
            ).resolve()
        elif use_live:
            local_path = None
        else:
            staging_dir = Path(tempfile.mkdtemp(prefix="stator_teleop_sidecar_"))
            local_path = (staging_dir / DEFAULT_RUN_DIR_SIDECAR_FILENAME).resolve()

        sidecar_metadata, attached_traceparent = self._build_sidecar_metadata(
            extra_metadata=metadata, traceparent=traceparent
        )
        new_live: LiveSidecarStream | None = None
        try:
            if use_live:
                new_sidecar, new_live = open_live_sidecar_for_run(
                    cleaned_run_id,
                    local_path=local_path,
                    metadata=sidecar_metadata,
                    producer_id=self._sink_sidecar_producer_id(),
                    stream_sidecar_fn=self._sink_stream_sidecar,
                    episode_uuid=episode_uuid,
                    traceparent=attached_traceparent,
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
            cleanup_staging_dir(staging_dir)
            raise

        race_error: str | None = None
        with self.sidecar_lock:
            if self._is_generation_stale(attach_gen):
                race_error = (
                    "Cannot attach external sidecar after session close or disconnect"
                )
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
                self._attached_traceparent = attached_traceparent
                self._attached_seen_active = False
                self._sidecar_staging_dir = staging_dir
        if race_error is not None:
            close_detached_sidecar_resources(new_sidecar, new_live, staging_dir)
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
            attached_tp = self._attached_traceparent
            if sidecar is None or not target_run_id:
                return None
            self.sidecar = None
            self.live_sidecar = None
            self._attached_run_id = None
            self._attached_episode_uuid = None
            self._attached_traceparent = None
            self._attached_seen_active = False
            self._sidecar_staging_dir = None
            self._completed_sidecar_runs.append(target_run_id)

        fin = self._run_finalize_sidecar(
            run_id=target_run_id,
            sidecar=sidecar,
            live_stream=live_stream,
            staging_dir=staging_dir,
            stream_name=stream_name,
            use_stream_sidecar=True,
            abort=False,
            timeout_s=timeout_s,
            traceparent=attached_tp,
            event_source="sidecar",
            require_upload_on_mismatch=True,
        )
        if fin.error is not None:
            raise fin.error
        if fin.upload_res is None:
            return None
        with self.sidecar_lock:
            self._sidecar_uploads.append(dict(fin.upload_res))
        self._record_event(
            "INFO",
            "sidecar",
            f"Pushed sidecar for {target_run_id} ({fin.upload_res.get('bytes_written', 0)} bytes)",
        )
        return fin.upload_res

    # ------------------------------------------------------------------
    # Transport-drop & close cleanup
    # ------------------------------------------------------------------

    def on_transport_drop(self) -> None:
        """Non-blocking disconnect handler: fences generation & queues file cleanup off-tick."""
        self.stop_acquisition_watcher(join_timeout_s=0.0)
        with self._op_cond:
            self._session_generation += 1
            self._intended_active = False
            self._intended_episode_token = None
            self._pending_errors.clear()
        self._discard_queued_ops(reason="transport disconnected")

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
                self._clear_active_recording_state_locked()
                self._record_interrupted_run_id(interrupted_run_id)
            if was_attached:
                self._attached_run_id = None
                self._attached_episode_uuid = None
                self._attached_traceparent = None
                self._attached_seen_active = False

        if was_recording:
            self.discard_queued_markers()
            self._set_recording_started(None)
            self._record_event(
                "WARN",
                "recorder",
                "Recording interrupted by server disconnect; local sidecar detached for cleanup",
            )
        # R24: Never call sidecar.close() (fsync) or rmtree synchronously on the 60 Hz tick.
        if dropped_live is not None:
            dropped_live.abort(join_timeout_s=0.0)
        self._cleanup_worker.enqueue(dropped_sidecar, dropped_live, dropped_staging)

    def close(self, *, is_connected: bool) -> None:
        self.stop_acquisition_watcher(join_timeout_s=1.0)
        self._discard_queued_ops(reason="session closed")
        self.stop_worker(timeout_s=2.0)

        with self._op_cond:
            self._intended_active = False
            self._intended_episode_token = None
            self._pending_errors.clear()

        if self.recording_active:
            if is_connected:
                try:
                    self._stop_episode_impl(
                        outcome="aborted",
                        outcome_reason="session_closed",
                        expected_generation=None,
                        expected_token=None,
                    )
                except Exception:
                    with self.sidecar_lock:
                        self._clear_active_recording_state_locked()
            else:
                with self.sidecar_lock:
                    self._clear_active_recording_state_locked()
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
                    self._attached_traceparent = None
                    self._attached_seen_active = False

        # R08: Advance generation & mark closed so any late unjoined worker cannot publish.
        with self.sidecar_lock:
            with self._op_cond:
                self._session_closed = True
                self._session_generation += 1
            self._interrupted_run_ids.clear()
            rem_sidecar = self.sidecar
            rem_live = self.live_sidecar
            self.sidecar = None
            self.live_sidecar = None

        self.stop_marker_worker(timeout_s=0.5)
        close_detached_sidecar_resources(rem_sidecar, rem_live, None)
        self._cleanup_sidecar_staging_dir()
        self.stop_cleanup_worker(timeout_s=1.0)
