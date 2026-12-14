"""Layer 4 non-blocking async Sharpa V4 hand retargeting adapter.

Isolates the optional zero-ROS ``litchi_hardware.sharpa.SharpaV4Retargeter``
(CPython 3.10 CasADi/IPOPT Unix-socket worker) behind a dedicated daemon thread
with latest-frame coalescing per hand side so the 60 Hz control tick never blocks.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any, Final, Protocol, Self, runtime_checkable

from stator_teleop.core.profiles import HandGroupProfile
from stator_teleop.core.types import (
    MANUS_25_KEYPOINT_NAMES,
    ArmSide,
    HandInputFrame,
    HumanHandFrame,
)

logger = logging.getLogger(__name__)

SHARPA_V4_RETARGETER_NAME: Final[str] = "sharpa-v4"
V4_KEYPOINT_COUNT: Final[int] = 25
V4_KEYPOINT_COLS: Final[int] = 7
SHARPA_V4_DOF: Final[int] = 22
DEFAULT_ERROR_LOG_INTERVAL_S: Final[float] = 2.0


@runtime_checkable
class SharpaV4Backend(Protocol):
    """Minimal synchronous backend protocol satisfied by ``SharpaV4Retargeter``."""

    def retarget(
        self,
        side: str,
        keypoints_25x7: Iterable[Iterable[float]],
    ) -> Sequence[float]: ...

    def reset(self, side: str | None = None) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class _LoadedSharpaV4Api:
    retargeter_cls: Any
    config_cls: Any
    resolve_assets_fn: Any
    default_python_fn: Any


def _load_sharpa_v4_api() -> _LoadedSharpaV4Api:
    """Lazily import the optional zero-ROS Sharpa V4 API from ``litchi_hardware.sharpa``."""
    from litchi_hardware.sharpa import (  # type: ignore[import-not-found]
        SharpaV4Retargeter,
        V4RetargetingConfig,
        default_worker_python,
        resolve_v4_assets,
    )

    return _LoadedSharpaV4Api(
        retargeter_cls=SharpaV4Retargeter,
        config_cls=V4RetargetingConfig,
        resolve_assets_fn=resolve_v4_assets,
        default_python_fn=default_worker_python,
    )


def human_hand_frame_to_v4_keypoints(frame: HumanHandFrame) -> list[list[float]]:
    """Convert a 25-keypoint ``HumanHandFrame`` into V4 ``[x, y, z, qw, qx, qy, qz]`` rows.

    Reorders rows to ``MANUS_25_KEYPOINT_NAMES`` when needed, converts quaternion order
    from ``xyzw`` to ``wxyz``, and substitutes identity ``[1.0, 0.0, 0.0, 0.0]`` when
    ``orientations_xyzw`` is ``None``.
    """
    if not frame.is_valid():
        raise ValueError("HumanHandFrame is invalid")

    positions = frame.positions
    orientations = frame.orientations_xyzw

    if frame.keypoint_names == MANUS_25_KEYPOINT_NAMES:
        indices: Sequence[int] = range(V4_KEYPOINT_COUNT)
    else:
        index_by_name = {name: idx for idx, name in enumerate(frame.keypoint_names)}
        missing = [
            name for name in MANUS_25_KEYPOINT_NAMES if name not in index_by_name
        ]
        if missing:
            raise ValueError(
                f"HumanHandFrame missing required Manus-25 keypoints: {missing}"
            )
        indices = [index_by_name[name] for name in MANUS_25_KEYPOINT_NAMES]

    if len(indices) != V4_KEYPOINT_COUNT:
        raise ValueError(
            f"Expected {V4_KEYPOINT_COUNT} keypoints for Sharpa V4, got {len(indices)}"
        )

    rows: list[list[float]] = []
    if orientations is None:
        for idx in indices:
            pos = positions[idx]
            rows.append(
                [
                    float(pos[0]),
                    float(pos[1]),
                    float(pos[2]),
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                ]
            )
    else:
        for idx in indices:
            pos = positions[idx]
            ori = orientations[idx]
            rows.append(
                [
                    float(pos[0]),
                    float(pos[1]),
                    float(pos[2]),
                    float(ori[3]),
                    float(ori[0]),
                    float(ori[1]),
                    float(ori[2]),
                ]
            )
    return rows


def probe_sharpa_v4_available(
    *,
    assets_dir: str | Path | None = None,
    worker_python: str | Path | None = None,
) -> tuple[bool, str]:
    """Check whether ``litchi_hardware.sharpa`` V4, staged assets, and worker Python exist."""
    try:
        api = _load_sharpa_v4_api()
    except ImportError as exc:
        return (
            False,
            f"litchi-hardware-sharpa V4 retargeter is not installed ({exc})",
        )

    resolved_assets_dir = assets_dir if assets_dir else None
    try:
        api.resolve_assets_fn(assets_dir=resolved_assets_dir)
    except Exception as exc:
        return (False, str(exc))

    if worker_python:
        py_path = Path(worker_python).expanduser().resolve()
        if not py_path.is_file():
            return (False, f"Sharpa V4 worker Python does not exist: {py_path}")
    else:
        try:
            py_path = Path(api.default_python_fn())
        except Exception as exc:
            return (False, str(exc))
        if not py_path.is_file():
            return (False, f"Sharpa V4 worker Python does not exist: {py_path}")

    return (True, "")


@dataclass(frozen=True, slots=True)
class _PendingSolve:
    side: ArmSide
    keypoints: list[list[float]]
    joint_limits: tuple[tuple[float, float], ...]
    generation: int


def _validate_and_clamp_positions(
    raw_positions: Sequence[float],
    joint_limits: tuple[tuple[float, float], ...],
) -> tuple[float, ...] | None:
    try:
        values = tuple(float(v) for v in raw_positions)
    except (TypeError, ValueError):
        return None
    if len(values) != SHARPA_V4_DOF or not all(math.isfinite(v) for v in values):
        return None
    if not joint_limits:
        return values
    if len(joint_limits) != len(values):
        return None
    return tuple(
        min(hi, max(lo, val))
        for val, (lo, hi) in zip(values, joint_limits, strict=True)
    )


class AsyncSharpaV4HandRetargeter:
    """Non-blocking background-worker adapter for ``litchi_hardware.sharpa.SharpaV4Retargeter``.

    ``retarget()`` enqueues the latest 25x7 keypoint frame per hand side (coalescing any
    unprocessed intermediate frame for that side) and immediately returns the most recent
    solved 22-DOF vector without waiting on CasADi/Unix-socket RPCs.
    """

    name: str = SHARPA_V4_RETARGETER_NAME
    supported_models: tuple[str, ...] = ("sharpa",)

    def __init__(
        self,
        *,
        backend: SharpaV4Backend | None = None,
        assets_dir: str | Path | None = None,
        worker_python: str | Path | None = None,
        filter_alpha: float = 1.0,
        startup_timeout_s: float = 30.0,
        response_timeout_s: float = 2.0,
        error_log_interval_s: float = DEFAULT_ERROR_LOG_INTERVAL_S,
    ) -> None:
        if (
            isinstance(filter_alpha, bool)
            or not isinstance(filter_alpha, int | float)
            or not math.isfinite(filter_alpha)
            or not (0.0 < float(filter_alpha) <= 1.0)
        ):
            raise ValueError("filter_alpha must be finite and in (0.0, 1.0]")
        if error_log_interval_s < 0.0 or not math.isfinite(error_log_interval_s):
            raise ValueError("error_log_interval_s must be finite and >= 0.0")

        self._error_log_interval_s = float(error_log_interval_s)
        self._last_error_log_s: float = -math.inf

        if backend is None:
            available, reason = probe_sharpa_v4_available(
                assets_dir=assets_dir,
                worker_python=worker_python,
            )
            if not available:
                raise RuntimeError(f"Sharpa V4 retargeter unavailable: {reason}")
            api = _load_sharpa_v4_api()
            v4_cfg = api.config_cls(
                filter_alpha=float(filter_alpha),
                worker_python=str(worker_python) if worker_python else "",
                startup_timeout_s=float(startup_timeout_s),
                response_timeout_s=float(response_timeout_s),
            )
            backend = api.retargeter_cls(
                v4_cfg,
                assets_dir=assets_dir if assets_dir else None,
            )

        self._backend: SharpaV4Backend = backend
        self._cond = threading.Condition()
        self._close_lock = threading.Lock()
        self._closed: bool = False
        self._pending_frames: dict[ArmSide, _PendingSolve] = {}
        self._latest_results: dict[ArmSide, tuple[float, ...]] = {}
        self._generations: dict[ArmSide, int] = {"left": 0, "right": 0}
        self._pending_reset_all: bool = False
        self._pending_reset_sides: set[ArmSide] = set()
        self._last_served_side: ArmSide | None = None

        self._worker = threading.Thread(
            target=self._worker_loop,
            name="teleop-sharpa-v4-worker",
            daemon=True,
        )
        self._worker.start()

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    def retarget(
        self,
        sample: HandInputFrame,
        profile: HandGroupProfile,
    ) -> tuple[float, ...] | None:
        """Submit the latest frame for *sample.side* and immediately return the latest solution."""
        if not isinstance(sample, HumanHandFrame) or not sample.is_valid():
            return None
        if sample.side not in ("left", "right"):
            return None
        try:
            keypoints = human_hand_frame_to_v4_keypoints(sample)
        except ValueError:
            return None

        side: ArmSide = sample.side
        with self._cond:
            if self._closed:
                return None
            generation = self._generations.get(side, 0)
            self._pending_frames[side] = _PendingSolve(
                side=side,
                keypoints=keypoints,
                joint_limits=profile.joint_limits,
                generation=generation,
            )
            latest = self._latest_results.get(side)
            self._cond.notify()
        return latest

    def reset(self, side: ArmSide | None = None) -> None:
        """Clear cached output for *side* (or both hands) and queue an async backend reset."""
        if side is not None and side not in ("left", "right"):
            raise ValueError(f"Invalid hand side for reset: {side!r}")
        with self._cond:
            if side is None:
                for target_side in ("left", "right"):
                    self._generations[target_side] = (
                        self._generations.get(target_side, 0) + 1
                    )
                self._latest_results.clear()
                self._pending_frames.clear()
                self._pending_reset_sides.clear()
                self._pending_reset_all = True
            else:
                self._generations[side] = self._generations.get(side, 0) + 1
                self._latest_results.pop(side, None)
                self._pending_frames.pop(side, None)
                if not self._pending_reset_all:
                    self._pending_reset_sides.add(side)
            if not self._closed:
                self._cond.notify()

    def close(self, *, join_timeout_s: float = 2.0) -> None:
        """Stop the worker thread and close the underlying V4 subprocess idempotently."""
        with self._close_lock:
            with self._cond:
                if self._closed:
                    return
                self._closed = True
                self._pending_frames.clear()
                self._pending_reset_sides.clear()
                self._pending_reset_all = False
                self._latest_results.clear()
                self._cond.notify_all()
            if (
                self._worker.is_alive()
                and self._worker is not threading.current_thread()
            ):
                self._worker.join(timeout=join_timeout_s)
            close_fn = getattr(self._backend, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception as exc:
                    logger.warning("Ignoring Sharpa V4 backend close error: %s", exc)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _pick_next_side_locked(self) -> ArmSide:
        if len(self._pending_frames) == 1:
            return next(iter(self._pending_frames))
        if self._last_served_side == "left" and "right" in self._pending_frames:
            return "right"
        if "left" in self._pending_frames:
            return "left"
        return next(iter(self._pending_frames))

    def _log_backend_error(
        self, operation: str, side: ArmSide | None, exc: Exception
    ) -> None:
        now_s = time.monotonic()
        if (now_s - self._last_error_log_s) >= self._error_log_interval_s:
            self._last_error_log_s = now_s
            logger.warning(
                "Sharpa V4 backend %s failed (side=%s): %s",
                operation,
                side or "both",
                exc,
            )

    def _run_backend_reset(self, side: ArmSide | None) -> None:
        reset_fn = getattr(self._backend, "reset", None)
        if not callable(reset_fn):
            return
        try:
            reset_fn(side)
        except TypeError:
            if side is None:
                try:
                    reset_fn()
                except Exception as exc:
                    self._log_backend_error("reset", side, exc)
        except Exception as exc:
            self._log_backend_error("reset", side, exc)

    def _run_backend_retarget(self, work: _PendingSolve) -> None:
        try:
            raw_positions = self._backend.retarget(work.side, work.keypoints)
        except Exception as exc:
            self._log_backend_error("retarget", work.side, exc)
            return

        clamped = _validate_and_clamp_positions(raw_positions, work.joint_limits)
        if clamped is None:
            self._log_backend_error(
                "retarget",
                work.side,
                ValueError(
                    f"expected {SHARPA_V4_DOF} finite Sharpa joints, got {raw_positions!r}"
                ),
            )
            return

        with self._cond:
            if (
                not self._closed
                and self._generations.get(work.side, 0) == work.generation
            ):
                self._latest_results[work.side] = clamped

    def _worker_loop(self) -> None:
        while True:
            reset_all = False
            reset_sides: tuple[ArmSide, ...] = ()
            work: _PendingSolve | None = None

            with self._cond:
                while (
                    not self._closed
                    and not self._pending_reset_all
                    and not self._pending_reset_sides
                    and not self._pending_frames
                ):
                    self._cond.wait()

                if self._closed:
                    return

                if self._pending_reset_all:
                    reset_all = True
                    self._pending_reset_all = False
                    self._pending_reset_sides.clear()
                elif self._pending_reset_sides:
                    reset_sides = tuple(sorted(self._pending_reset_sides))
                    self._pending_reset_sides.clear()
                elif self._pending_frames:
                    side = self._pick_next_side_locked()
                    work = self._pending_frames.pop(side)
                    self._last_served_side = side

            if reset_all:
                self._run_backend_reset(None)
                continue

            if reset_sides:
                for target_side in reset_sides:
                    self._run_backend_reset(target_side)
                continue

            if work is not None:
                self._run_backend_retarget(work)


class SideScopedHandRetargeter:
    """Per-side view over a shared ``AsyncSharpaV4HandRetargeter`` for LPF decorators."""

    def __init__(self, shared: AsyncSharpaV4HandRetargeter, side: ArmSide) -> None:
        self._shared = shared
        self._side: ArmSide = side

    @property
    def inner(self) -> AsyncSharpaV4HandRetargeter:
        return self._shared

    @property
    def name(self) -> str:
        return self._shared.name

    @property
    def supported_models(self) -> tuple[str, ...]:
        return self._shared.supported_models

    def retarget(
        self,
        sample: HandInputFrame,
        profile: HandGroupProfile,
    ) -> tuple[float, ...] | None:
        return self._shared.retarget(sample, profile)

    def reset(self) -> None:
        self._shared.reset(self._side)


__all__ = [
    "DEFAULT_ERROR_LOG_INTERVAL_S",
    "SHARPA_V4_DOF",
    "SHARPA_V4_RETARGETER_NAME",
    "V4_KEYPOINT_COLS",
    "V4_KEYPOINT_COUNT",
    "AsyncSharpaV4HandRetargeter",
    "SharpaV4Backend",
    "SideScopedHandRetargeter",
    "human_hand_frame_to_v4_keypoints",
    "probe_sharpa_v4_available",
]
