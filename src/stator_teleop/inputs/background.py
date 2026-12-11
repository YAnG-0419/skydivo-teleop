from __future__ import annotations

from collections.abc import Callable
import threading
import time


class BackgroundPoller[T]:
    """Daemon polling buffer keeping blocking hardware I/O off the control loop."""

    def __init__(
        self,
        read_fn: Callable[[], T | None],
        *,
        name: str = "input-poller",
        interval_s: float = 0.001,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if interval_s < 0.0:
            raise ValueError("interval_s must be >= 0.0")
        self._read_fn = read_fn
        self._name = name
        self._interval_s = float(interval_s)
        self._clock_fn = clock_fn
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: T | None = None
        self._latest_stamp_s: float | None = None
        self._last_error: Exception | None = None
        self._read_count: int = 0

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._latest = None
            self._latest_stamp_s = None
            self._last_error = None
            self._read_count = 0
            thread = threading.Thread(
                target=self._loop,
                name=self._name,
                daemon=True,
            )
            self._thread = thread
        thread.start()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                sample = self._read_fn()
            except Exception as exc:
                with self._lock:
                    self._last_error = exc
            else:
                if sample is not None:
                    stamp = float(self._clock_fn())
                    with self._lock:
                        self._latest = sample
                        self._latest_stamp_s = stamp
                        self._last_error = None
                        self._read_count += 1
            if self._interval_s > 0.0:
                self._stop_event.wait(self._interval_s)

    def snapshot(self) -> tuple[T | None, float | None, Exception | None]:
        """Non-blocking read of the most recent cached sample, monotonic stamp, and error."""
        with self._lock:
            return self._latest, self._latest_stamp_s, self._last_error

    @property
    def read_count(self) -> int:
        with self._lock:
            return self._read_count

    @property
    def alive(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def stop(self, timeout_s: float = 0.5) -> None:
        self._stop_event.set()
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)
