from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
import hashlib
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, TextIO

from stator.core.acquisition import SidecarChunk
from stator_teleop.core import (
    ArmInputFrame,
    ArmInputSample,
    ArmJointSample,
    HandInputFrame,
    HandInputSample,
    HumanHandFrame,
    TeleopCommand,
    TriggerEvent,
)

logger = logging.getLogger(__name__)

SIDECAR_SCHEMA_VERSION = "teleop.sidecar.v1"
DEFAULT_RUN_DIR_SIDECAR_FILENAME = "teleop_input.jsonl"
_LINUX_BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")
_DEFAULT_LIVE_CHUNK_SIZE = 16 * 1024
_DEFAULT_LIVE_FLUSH_INTERVAL_S = 0.1
_DEFAULT_LIVE_MAX_QUEUE_ITEMS = 8192


def _read_host_boot_id() -> str | None:
    try:
        raw = _LINUX_BOOT_ID_PATH.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return raw or None


class JsonlInputSidecar:
    """Lightweight pure-Python JSONL recorder for raw operator inputs."""

    def __init__(
        self,
        path: Path | None,
        *,
        run_id: str,
        metadata: Mapping[str, Any] | None = None,
        episode_uuid: str | None = None,
        overwrite: bool = False,
        on_line: Callable[[bytes], Any] | None = None,
    ) -> None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if path is None and on_line is None:
            raise ValueError("JsonlInputSidecar requires path or on_line")
        self._path: Path | None = Path(path) if path is not None else None
        self._run_id = run_id
        self._episode_uuid = episode_uuid
        self._on_line = on_line
        self._lock = threading.Lock()
        self._closed_flag = False
        self._fh: TextIO | None = None
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            mode = "w" if overwrite else "x"
            self._fh = self._path.open(mode, encoding="utf-8")
        try:
            self._write_record(
                {
                    "kind": "header",
                    "schema_version": SIDECAR_SCHEMA_VERSION,
                    "run_id": run_id,
                    "unix_wall_s": time.time(),
                    "monotonic_s": time.monotonic(),
                    "host_boot_id": _read_host_boot_id(),
                    "episode_uuid": episode_uuid,
                    "metadata": dict(metadata) if metadata is not None else {},
                }
            )
            self.flush()
        except Exception:
            self._closed_flag = True
            fh = self._fh
            self._fh = None
            if fh is not None:
                fh.close()
            raise

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def episode_uuid(self) -> str | None:
        return self._episode_uuid

    @property
    def closed(self) -> bool:
        return self._closed_flag

    def __enter__(self) -> JsonlInputSidecar:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _write_record(self, record: Mapping[str, Any]) -> None:
        line = json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n"
        encoded = line.encode("utf-8") if self._on_line is not None else None
        with self._lock:
            if self._closed_flag:
                raise RuntimeError("JsonlInputSidecar is closed")
            if self._fh is not None:
                self._fh.write(line)
            if self._on_line is not None and encoded is not None:
                self._on_line(encoded)

    def flush(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.flush()

    def write_arm(self, sample: ArmInputFrame) -> None:
        if isinstance(sample, ArmInputSample):
            self._write_record(
                {
                    "kind": "arm",
                    "side": sample.side,
                    "stamp_s": float(sample.stamp_s),
                    "gripped": bool(sample.gripped),
                    "raw_grip": (
                        None if sample.raw_grip is None else float(sample.raw_grip)
                    ),
                    "pose": {
                        "frame_id": sample.pose.frame_id,
                        "x": float(sample.pose.x),
                        "y": float(sample.pose.y),
                        "z": float(sample.pose.z),
                        "qx": float(sample.pose.qx),
                        "qy": float(sample.pose.qy),
                        "qz": float(sample.pose.qz),
                        "qw": float(sample.pose.qw),
                    },
                }
            )
        elif isinstance(sample, ArmJointSample):
            self._write_record(
                {
                    "kind": "arm_joint",
                    "side": sample.side,
                    "stamp_s": float(sample.stamp_s),
                    "gripped": bool(sample.gripped),
                    "joint_names": list(sample.joint_names),
                    "positions": [float(v) for v in sample.positions],
                    "gripper": (
                        None if sample.gripper is None else float(sample.gripper)
                    ),
                }
            )
        else:
            raise TypeError(f"Unsupported ArmInputFrame type: {type(sample).__name__}")

    def write_hand(self, sample: HandInputFrame) -> None:
        if isinstance(sample, HandInputSample):
            self._write_record(
                {
                    "kind": "hand",
                    "side": sample.side,
                    "stamp_s": float(sample.stamp_s),
                    "joint_names": list(sample.joint_names),
                    "positions": [float(v) for v in sample.positions],
                }
            )
        elif isinstance(sample, HumanHandFrame):
            self._write_record(
                {
                    "kind": "human_hand",
                    "side": sample.side,
                    "stamp_s": float(sample.stamp_s),
                    "schema_id": sample.schema_id,
                    "frame_id": sample.frame_id,
                    "keypoint_names": list(sample.keypoint_names),
                    "positions": sample.positions.tolist(),
                    "orientations_xyzw": (
                        None
                        if sample.orientations_xyzw is None
                        else sample.orientations_xyzw.tolist()
                    ),
                }
            )
        else:
            raise TypeError(f"Unsupported HandInputFrame type: {type(sample).__name__}")

    def write_trigger(self, event: TriggerEvent) -> None:
        self._write_record(
            {
                "kind": "trigger",
                "trigger_kind": event.kind,
                "stamp_s": float(event.stamp_s),
                "side": event.side,
                "source": event.source,
                "payload": dict(event.payload),
            }
        )

    def record_command(self, stamp_s: float, command: TeleopCommand) -> None:
        """Record dispatched arm and hand targets without flushing on every line."""
        if self._closed_flag:
            raise RuntimeError("JsonlInputSidecar is closed")
        stamp = float(stamp_s)
        for group, pose in command.arm_poses.items():
            self._write_record(
                {
                    "kind": "arm_target",
                    "group": group,
                    "stamp_s": stamp,
                    "pose": {
                        "frame_id": pose.frame_id,
                        "x": float(pose.x),
                        "y": float(pose.y),
                        "z": float(pose.z),
                        "qx": float(pose.qx),
                        "qy": float(pose.qy),
                        "qz": float(pose.qz),
                        "qw": float(pose.qw),
                    },
                }
            )
        for group, positions in command.arm_joints.items():
            self._write_record(
                {
                    "kind": "arm_target",
                    "group": group,
                    "stamp_s": stamp,
                    "positions": [float(v) for v in positions],
                }
            )
        for group, positions in command.hand_joints.items():
            self._write_record(
                {
                    "kind": "hand_target",
                    "group": group,
                    "stamp_s": stamp,
                    "positions": [float(v) for v in positions],
                }
            )

    def close(self) -> None:
        with self._lock:
            self._closed_flag = True
            fh = self._fh
            self._fh = None
            if fh is not None:
                try:
                    fh.flush()
                    try:
                        fd = fh.fileno()
                    except (AttributeError, OSError, ValueError):
                        fd = None
                    if fd is not None:
                        os.fsync(fd)
                finally:
                    fh.close()


class LiveSidecarStream:
    """Non-blocking, chunked client-streaming StreamSidecar producer for one episode.

    Opens a live StreamSidecar RPC on ``start()``, immediately emits ``seq=0`` once
    the first bytes (header) arrive so the server increments ``active_sidecars``,
    streams subsequent JSONL lines incrementally in bounded chunks, and on
    ``finish()`` flushes remaining bytes with an incremental SHA-256 digest and
    ``eof=True``.
    """

    def __init__(
        self,
        *,
        stream_fn: Callable[[Iterable[SidecarChunk]], Mapping[str, Any]],
        run_id: str,
        producer_id: str,
        stream_name: str = DEFAULT_RUN_DIR_SIDECAR_FILENAME,
        media_type: str = "application/jsonl",
        chunk_size: int = _DEFAULT_LIVE_CHUNK_SIZE,
        flush_interval_s: float = _DEFAULT_LIVE_FLUSH_INTERVAL_S,
        max_queue_items: int = _DEFAULT_LIVE_MAX_QUEUE_ITEMS,
    ) -> None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if flush_interval_s <= 0.0:
            raise ValueError("flush_interval_s must be > 0")
        if max_queue_items <= 0:
            raise ValueError("max_queue_items must be > 0")
        self._stream_fn = stream_fn
        self._run_id = run_id
        self._producer_id = producer_id
        self._stream_name = stream_name
        self._media_type = media_type
        self._chunk_size = int(chunk_size)
        self._flush_interval_s = float(flush_interval_s)
        self._max_queue_items = int(max_queue_items)

        self._cond = threading.Condition()
        self._queue: deque[bytes] = deque()
        self._finishing = False
        self._aborted = False
        self._cancel_rpc: Callable[[], None] | None = None
        self._lines_attempted = 0
        self._lines_accepted = 0
        self._lines_dropped = 0
        self._first_drop_seq: int | None = None
        self._bytes_enqueued = 0
        self._first_chunk_sent = threading.Event()
        self._done_event = threading.Event()
        self._result: dict[str, Any] | None = None
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def done(self) -> bool:
        return self._done_event.is_set()

    @property
    def first_chunk_sent(self) -> bool:
        return self._first_chunk_sent.is_set()

    @property
    def lines_attempted(self) -> int:
        with self._cond:
            return self._lines_attempted

    @property
    def lines_accepted(self) -> int:
        with self._cond:
            return self._lines_accepted

    @property
    def lines_dropped(self) -> int:
        with self._cond:
            return self._lines_dropped

    @property
    def dropped_chunks(self) -> int:
        with self._cond:
            return self._lines_dropped

    @property
    def first_drop_seq(self) -> int | None:
        with self._cond:
            return self._first_drop_seq

    @property
    def bytes_enqueued(self) -> int:
        with self._cond:
            return self._bytes_enqueued

    def stats(self) -> dict[str, Any]:
        """Return an atomic producer-side completeness snapshot."""
        with self._cond:
            return {
                "lines_attempted": self._lines_attempted,
                "lines_accepted": self._lines_accepted,
                "lines_dropped": self._lines_dropped,
                "dropped_chunks": self._lines_dropped,
                "first_drop_seq": self._first_drop_seq,
                "bytes_enqueued": self._bytes_enqueued,
                "complete": self._lines_dropped == 0,
            }

    @property
    def result(self) -> dict[str, Any] | None:
        return dict(self._result) if self._result is not None else None

    @property
    def error(self) -> Exception | None:
        return self._error

    def start(self) -> None:
        with self._cond:
            if self._thread is not None:
                return
            thread = threading.Thread(
                target=self._worker,
                name=f"teleop-sidecar-{self._run_id[:24]}",
                daemon=True,
            )
            self._thread = thread
        thread.start()

    def enqueue(self, data: bytes) -> bool:
        """Append encoded JSONL bytes without blocking the control loop."""
        if not data:
            return True
        with self._cond:
            line_seq = self._lines_attempted
            self._lines_attempted += 1
            if self._finishing or self._aborted or self._done_event.is_set():
                self._lines_dropped += 1
                if self._first_drop_seq is None:
                    self._first_drop_seq = line_seq
                return False
            if len(self._queue) >= self._max_queue_items:
                self._lines_dropped += 1
                if self._first_drop_seq is None:
                    self._first_drop_seq = line_seq
                if self._lines_dropped == 1 or self._lines_dropped % 100 == 0:
                    logger.warning(
                        "LiveSidecarStream(%s) queue full (%d); dropped %d lines",
                        self._run_id,
                        self._max_queue_items,
                        self._lines_dropped,
                    )
                return False
            self._queue.append(data)
            self._lines_accepted += 1
            self._bytes_enqueued += len(data)
            self._cond.notify()
            return True

    def _make_chunk(
        self,
        *,
        seq: int,
        data: bytes,
        eof: bool = False,
        sha256_hex: str = "",
    ) -> SidecarChunk:
        return SidecarChunk(
            run_id=self._run_id,
            producer_id=self._producer_id,
            stream_name=self._stream_name,
            seq=seq,
            data=data,
            media_type=self._media_type,
            eof=eof,
            sha256_hex=sha256_hex,
        )

    def _chunk_iterator(self) -> Iterator[SidecarChunk]:
        seq = 0
        hasher = hashlib.sha256()
        buf = bytearray()
        last_flush = time.monotonic()

        while True:
            emit_chunks: list[tuple[bytes, bool]] = []
            with self._cond:
                while self._queue:
                    buf.extend(self._queue.popleft())

                if self._aborted:
                    return

                now = time.monotonic()
                finishing_empty = self._finishing and not self._queue

                if finishing_empty:
                    if len(buf) <= self._chunk_size:
                        emit_chunks.append((bytes(buf), True))
                        buf.clear()
                    else:
                        offset = 0
                        total = len(buf)
                        while offset < total:
                            end = min(offset + self._chunk_size, total)
                            is_last = end >= total
                            emit_chunks.append((bytes(buf[offset:end]), is_last))
                            offset = end
                        buf.clear()
                elif (
                    (seq == 0 and len(buf) > 0)
                    or len(buf) >= self._chunk_size
                    or (len(buf) > 0 and (now - last_flush) >= self._flush_interval_s)
                ):
                    offset = 0
                    total = len(buf)
                    while offset < total:
                        end = min(offset + self._chunk_size, total)
                        emit_chunks.append((bytes(buf[offset:end]), False))
                        offset = end
                    buf.clear()
                    last_flush = now
                else:
                    wait_s = (
                        max(0.005, self._flush_interval_s - (now - last_flush))
                        if buf
                        else 0.25
                    )
                    self._cond.wait(timeout=wait_s)
                    continue

            for payload, is_eof in emit_chunks:
                if payload:
                    hasher.update(payload)
                sha_hex = hasher.hexdigest() if is_eof else ""
                chunk = self._make_chunk(
                    seq=seq,
                    data=payload,
                    eof=is_eof,
                    sha256_hex=sha_hex,
                )
                seq += 1
                if seq == 1:
                    self._first_chunk_sent.set()
                yield chunk
                if is_eof:
                    return

    def set_cancel_callback(self, cancel_fn: Callable[[], None] | None) -> None:
        """Register or clear an active RPC cancellation callback for immediate abort()."""
        should_cancel = False
        with self._cond:
            self._cancel_rpc = cancel_fn
            should_cancel = self._aborted and cancel_fn is not None
        if should_cancel and cancel_fn is not None:
            try:
                cancel_fn()
            except Exception:
                pass

    def _worker(self) -> None:
        try:
            raw = self._stream_fn(self._chunk_iterator())
            self._result = dict(raw) if isinstance(raw, Mapping) else {}
        except Exception as exc:
            with self._cond:
                aborted = self._aborted
            if not aborted:
                self._error = exc
        finally:
            with self._cond:
                self._cancel_rpc = None
            self._done_event.set()

    def wait_first_chunk(self, timeout_s: float = 1.0) -> bool:
        return self._first_chunk_sent.wait(timeout=max(0.0, float(timeout_s)))

    def finish(self, *, timeout_s: float = 10.0) -> dict[str, Any]:
        """Flush buffered bytes, send eof=True + SHA-256, and await server commit."""
        with self._cond:
            self._finishing = True
            self._cond.notify_all()
            thread = self._thread
        finished = self._done_event.wait(timeout=max(0.0, float(timeout_s)))
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.5)
        if not finished:
            self.abort(join_timeout_s=0.5)
            raise TimeoutError(
                f"Timed out after {timeout_s:.3g}s finalizing live sidecar for {self._run_id!r}"
            )
        if self._error is not None:
            raise self._error
        return dict(self._result or {})

    def abort(self, *, join_timeout_s: float = 0.0) -> None:
        """Terminate and cancel the live stream without eof=True so the server discards staging."""
        with self._cond:
            self._aborted = True
            cancel_fn = self._cancel_rpc
            self._cond.notify_all()
            thread = self._thread
        if cancel_fn is not None:
            try:
                cancel_fn()
            except Exception:
                pass
        if join_timeout_s > 0.0 and thread is not None and thread.is_alive():
            thread.join(timeout=float(join_timeout_s))
