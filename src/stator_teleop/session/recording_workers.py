"""Background worker helpers for RecordingCoordinator (markers, detached cleanup, acquisition watcher)."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
import logging
from pathlib import Path
import threading
import time
from typing import Any

from stator_teleop.core import AcquisitionStateEvent, EventLevel
from stator_teleop.session.sidecar_finalizer import close_detached_sidecar_resources
from stator_teleop.session.telemetry import trace_scope_cm
from stator_teleop.sink import JsonlInputSidecar, LiveSidecarStream

logger = logging.getLogger(__name__)


class DetachedCleanupWorker:
    """Off-tick worker closing detached sidecars (fsync) and removing staging dirs (R24)."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._queue: deque[
            tuple[JsonlInputSidecar | None, LiveSidecarStream | None, Path | None]
            | None
        ] = deque()
        self._in_flight: int = 0
        self._thread: threading.Thread | None = None
        self._stopped: bool = False

    def reset(self) -> None:
        with self._cond:
            self._stopped = False

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue:
                    self._cond.wait()
                item = self._queue.popleft()
            if item is None:
                return
            sidecar, live_stream, staging_dir = item
            try:
                close_detached_sidecar_resources(sidecar, live_stream, staging_dir)
            finally:
                with self._cond:
                    self._in_flight = max(0, self._in_flight - 1)
                    if self._in_flight == 0:
                        self._cond.notify_all()

    def enqueue(
        self,
        sidecar: JsonlInputSidecar | None,
        live_stream: LiveSidecarStream | None,
        staging_dir: Path | None,
    ) -> None:
        if sidecar is None and live_stream is None and staging_dir is None:
            return
        with self._cond:
            run_inline = self._stopped
            if not run_inline:
                if self._thread is None or not self._thread.is_alive():
                    self._thread = threading.Thread(
                        target=self._loop,
                        name="teleop-sidecar-cleanup",
                        daemon=True,
                    )
                    self._thread.start()
                self._queue.append((sidecar, live_stream, staging_dir))
                self._in_flight += 1
                self._cond.notify_all()
        if run_inline:
            close_detached_sidecar_resources(sidecar, live_stream, staging_dir)

    def flush(self, timeout_s: float = 2.0) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            while self._in_flight > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._cond.wait(timeout=remaining)
            return True

    def stop(self, timeout_s: float = 1.0) -> None:
        with self._cond:
            self._stopped = True
            worker = self._thread
            if worker is None:
                return
            self._queue.append(None)
            self._cond.notify_all()
        if worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=float(timeout_s))
        with self._cond:
            if self._thread is worker and not worker.is_alive():
                self._thread = None


class MarkerWorker:
    """Bounded off-tick recording marker dispatcher with generation fencing."""

    def __init__(
        self,
        *,
        mark_fn: Callable[[str, Mapping[str, Any], str], Any],
        is_stale_gen: Callable[[int], bool],
        record_event: Callable[[EventLevel, str, str], None],
        max_queue: int = 256,
    ) -> None:
        self._mark_fn = mark_fn
        self._is_stale_gen = is_stale_gen
        self._record_event = record_event
        self._max_queue = max_queue
        self._cond = threading.Condition()
        self._queue: deque[tuple[str, dict[str, Any], str, str, int] | None] = deque()
        self._in_flight: int = 0
        self._thread: threading.Thread | None = None
        self._stopped: bool = False

    def reset(self) -> None:
        with self._cond:
            self._stopped = False

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._queue:
                    self._cond.wait()
                item = self._queue.popleft()
            if item is None:
                return
            kind, data, trace_id, expected_run_id, op_gen = item
            try:
                if self._is_stale_gen(op_gen):
                    continue
                with trace_scope_cm(trace_id):
                    self._mark_fn(kind, data, expected_run_id)
            except Exception as exc:
                logger.warning("Failed to emit recording marker %r: %s", kind, exc)
                self._record_event("WARN", "recorder", f"Marker {kind} failed: {exc}")
            finally:
                with self._cond:
                    self._in_flight = max(0, self._in_flight - 1)
                    if self._in_flight == 0:
                        self._cond.notify_all()

    def enqueue(
        self,
        kind: str,
        data: dict[str, Any],
        trace_id: str,
        expected_run_id: str,
        generation: int,
    ) -> None:
        with self._cond:
            if self._stopped:
                return
            if len(self._queue) >= self._max_queue:
                logger.warning(
                    "Dropping recording marker %r: marker queue full (%d)",
                    kind,
                    self._max_queue,
                )
                return
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._loop,
                    name="teleop-recorder-mark",
                    daemon=True,
                )
                self._thread.start()
            self._queue.append((kind, data, trace_id, expected_run_id, generation))
            self._in_flight += 1
            self._cond.notify_all()

    def flush(self, timeout_s: float = 1.0) -> bool:
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._cond:
            while self._in_flight > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._cond.wait(timeout=remaining)
            return True

    def discard_queued(self) -> None:
        with self._cond:
            dropped = 0
            kept: deque[tuple[str, dict[str, Any], str, str, int] | None] = deque()
            for item in self._queue:
                if item is None:
                    kept.append(None)
                else:
                    dropped += 1
            self._queue = kept
            if dropped:
                self._in_flight = max(0, self._in_flight - dropped)
                self._cond.notify_all()

    def stop(self, timeout_s: float = 0.5) -> None:
        with self._cond:
            self._stopped = True
            worker = self._thread
            if worker is None:
                return
            self._queue.append(None)
            self._cond.notify_all()
        if worker.is_alive():
            worker.join(timeout=timeout_s)
        with self._cond:
            if self._thread is worker and not worker.is_alive():
                self._thread = None


class AcquisitionWatcher:
    """Watches external DataAcquisitionService state transitions for live sidecar auto-follow."""

    def __init__(
        self,
        *,
        is_closed: Callable[[], bool],
        is_connected: Callable[[], bool],
        watch_fn: Callable[[], Any],
        status_fn: Callable[[], dict[str, Any] | None],
        has_status_fn: Callable[[], bool],
        on_event: Callable[[AcquisitionStateEvent], None],
    ) -> None:
        self._is_closed = is_closed
        self._is_connected = is_connected
        self._watch_fn = watch_fn
        self._status_fn = status_fn
        self._has_status_fn = has_status_fn
        self._on_event = on_event
        self._lock = threading.Lock()
        self._stop_event: threading.Event | None = None
        self._stream: Any | None = None
        self.thread: threading.Thread | None = None
        self._generation: int = 0

    @staticmethod
    def _close_stream(stream: Any) -> None:
        close_fn = getattr(stream, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    def start(self) -> None:
        with self._lock:
            if self.thread is not None and self.thread.is_alive():
                return
            self._generation += 1
            generation = self._generation
            stop_event = threading.Event()
            self._stop_event = stop_event
            thread = threading.Thread(
                target=self._loop,
                args=(generation, stop_event),
                name="teleop-acq-watcher",
                daemon=True,
            )
            self.thread = thread
        thread.start()

    def stop(self, *, join_timeout_s: float = 0.0) -> None:
        with self._lock:
            self._generation += 1
            stop_event = self._stop_event
            self._stop_event = None
            if stop_event is not None:
                stop_event.set()
            stream = self._stream
            self._stream = None
            thread = self.thread
            self.thread = None
        if stream is not None:
            self._close_stream(stream)
        if (
            join_timeout_s > 0.0
            and thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=float(join_timeout_s))

    def _loop(self, generation: int, stop_event: threading.Event) -> None:
        try:
            while not stop_event.is_set() and not self._is_closed():
                with self._lock:
                    if generation != self._generation:
                        return
                if not self._is_connected():
                    return

                stream: Any = None
                try:
                    stream = self._watch_fn()
                except Exception as exc:
                    if not stop_event.is_set() and not self._is_closed():
                        logger.debug("watch_acquisition() failed: %s", exc)

                if stream is not None:
                    with self._lock:
                        if generation != self._generation or stop_event.is_set():
                            self._close_stream(stream)
                            return
                        self._stream = stream
                    try:
                        for event in stream:
                            if stop_event.is_set() or self._is_closed():
                                return
                            with self._lock:
                                if generation != self._generation:
                                    return
                            if isinstance(event, AcquisitionStateEvent):
                                self._on_event(event)
                    except Exception as exc:
                        if not stop_event.is_set() and not self._is_closed():
                            logger.debug("Acquisition watcher stream ended: %s", exc)
                    finally:
                        with self._lock:
                            if self._stream is stream:
                                self._stream = None
                        self._close_stream(stream)
                    if stop_event.wait(0.1):
                        return
                    continue

                if not self._has_status_fn():
                    return
                try:
                    status = self._status_fn()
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
                    self._on_event(
                        AcquisitionStateEvent(
                            run_id=run_id, state=raw_state, episode_uuid=ep_uuid
                        )
                    )
                if stop_event.wait(0.2):
                    return
        finally:
            with self._lock:
                if self.thread is threading.current_thread():
                    self.thread = None
                if self._stop_event is stop_event:
                    self._stop_event = None
