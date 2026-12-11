from __future__ import annotations

from collections import deque
from collections.abc import Callable
import threading
import time

from stator_teleop.core import ArmSide, InputHealth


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
        self._last_error_message: str | None = None
        self._read_count: int = 0
        self._error_count: int = 0
        self._null_read_count: int = 0
        self._sample_stamps: deque[float] = deque(maxlen=32)

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._latest = None
            self._latest_stamp_s = None
            self._last_error = None
            self._last_error_message = None
            self._read_count = 0
            self._error_count = 0
            self._null_read_count = 0
            self._sample_stamps.clear()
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
                msg = str(exc) or type(exc).__name__
                with self._lock:
                    self._last_error = exc
                    self._last_error_message = msg
                    self._error_count += 1
            else:
                if sample is not None:
                    stamp = float(self._clock_fn())
                    with self._lock:
                        self._latest = sample
                        self._latest_stamp_s = stamp
                        self._last_error = None
                        self._read_count += 1
                        self._sample_stamps.append(stamp)
                else:
                    with self._lock:
                        self._null_read_count += 1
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
    def error_count(self) -> int:
        with self._lock:
            return self._error_count

    @property
    def null_read_count(self) -> int:
        with self._lock:
            return self._null_read_count

    @property
    def last_error_message(self) -> str | None:
        with self._lock:
            return self._last_error_message

    @property
    def alive(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def health(
        self,
        device: str,
        side: ArmSide | None = None,
        stale_timeout_s: float = 0.25,
        *,
        glitch_count: int = 0,
        dropped_count: int = 0,
        extra_error_count: int = 0,
        extra_last_error: str | None = None,
    ) -> InputHealth:
        """Build an immutable InputHealth snapshot without blocking I/O."""
        now = float(self._clock_fn())
        with self._lock:
            latest_stamp_s = self._latest_stamp_s
            read_count = self._read_count
            error_count = self._error_count
            last_error_message = self._last_error_message
            stamps = tuple(self._sample_stamps)

        sample_age_s = (
            max(0.0, now - latest_stamp_s) if latest_stamp_s is not None else None
        )
        stale = sample_age_s is None or sample_age_s > stale_timeout_s
        hz = 0.0
        if not stale and len(stamps) >= 2:
            span = stamps[-1] - stamps[0]
            if span > 0.0:
                hz = (len(stamps) - 1) / span

        return InputHealth(
            device=device,
            side=side,
            alive=self.alive,
            hz=hz,
            sample_age_s=sample_age_s,
            stale=stale,
            read_count=read_count,
            error_count=error_count + int(extra_error_count),
            glitch_count=int(glitch_count),
            dropped_count=int(dropped_count),
            last_error=last_error_message or extra_last_error,
        )

    def stop(self, timeout_s: float = 0.5) -> None:
        self._stop_event.set()
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)
