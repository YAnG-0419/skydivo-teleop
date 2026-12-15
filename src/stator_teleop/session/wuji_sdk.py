"""Layer 4 synchronous Wuji SDK hand retargeting adapter.

Isolates the optional zero-ROS ``wuji-sdk`` (``wuji_sdk.RetargetSession``)
dependency in Layer 4 so Layer 2 ``stator_teleop.mapping`` remains pure numpy.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import logging
import math
import time
from typing import Any, Final, Protocol, runtime_checkable

import numpy as np

from stator_teleop.core.profiles import HandGroupProfile
from stator_teleop.core.types import (
    MANUS_25_KEYPOINT_NAMES,
    ArmSide,
    HandInputFrame,
    HumanHandFrame,
)

logger = logging.getLogger(__name__)

WUJI_SDK_RETARGETER_NAME: Final[str] = "wuji-sdk"
WUJI_SDK_DOF: Final[int] = 20
MEDIAPIPE_KEYPOINT_COUNT: Final[int] = 21
MANUS_TO_MEDIAPIPE_INDICES: Final[tuple[int, ...]] = (
    0,
    1,
    2,
    3,
    4,
    6,
    7,
    8,
    9,
    11,
    12,
    13,
    14,
    16,
    17,
    18,
    19,
    21,
    22,
    23,
    24,
)
DEFAULT_ERROR_LOG_INTERVAL_S: Final[float] = 2.0


@runtime_checkable
class WujiSdkSession(Protocol):
    """Minimal synchronous session protocol satisfied by ``wuji_sdk.RetargetSession``."""

    def step(self, keypoints: np.ndarray) -> Sequence[float] | np.ndarray: ...

    def reset(self) -> None: ...


@dataclass(frozen=True, slots=True)
class _LoadedWujiSdkApi:
    handedness_enum: Any
    hand_model_enum: Any
    retarget_session_cls: Any


def _load_wuji_sdk_api() -> _LoadedWujiSdkApi:
    """Lazily import the optional official ``wuji_sdk`` retargeting symbols."""
    from wuji_sdk import (  # type: ignore[import-not-found]
        Handedness,
        HandModel,
        RetargetSession,
    )

    return _LoadedWujiSdkApi(
        handedness_enum=Handedness,
        hand_model_enum=HandModel,
        retarget_session_cls=RetargetSession,
    )


def human_hand_frame_to_mediapipe_21(frame: HumanHandFrame) -> np.ndarray:
    """Convert a 25-keypoint ``HumanHandFrame`` into a ``(21, 3)`` ``float32`` MediaPipe array.

    Reorders rows to ``MANUS_25_KEYPOINT_NAMES`` when needed, drops the 4 non-thumb
    metacarpal keypoints via ``MANUS_TO_MEDIAPIPE_INDICES``, and verifies all output
    coordinates are finite ``float32`` values.
    """
    if not frame.is_valid():
        raise ValueError("HumanHandFrame is invalid")

    if frame.keypoint_names == MANUS_25_KEYPOINT_NAMES:
        indices: Sequence[int] = MANUS_TO_MEDIAPIPE_INDICES
    else:
        index_by_name = {name: idx for idx, name in enumerate(frame.keypoint_names)}
        missing = [
            name for name in MANUS_25_KEYPOINT_NAMES if name not in index_by_name
        ]
        if missing:
            raise ValueError(
                f"HumanHandFrame missing required Manus-25 keypoints: {missing}"
            )
        ordered_25 = [index_by_name[name] for name in MANUS_25_KEYPOINT_NAMES]
        indices = [ordered_25[idx] for idx in MANUS_TO_MEDIAPIPE_INDICES]

    with np.errstate(over="ignore"):
        keypoints = np.asarray(frame.positions[list(indices)], dtype=np.float32)
    if keypoints.shape != (MEDIAPIPE_KEYPOINT_COUNT, 3):
        raise ValueError(
            f"Expected ({MEDIAPIPE_KEYPOINT_COUNT}, 3) keypoints for Wuji SDK, "
            f"got {keypoints.shape}"
        )
    if not bool(np.all(np.isfinite(keypoints))):
        raise ValueError("Wuji SDK keypoints must be finite float32 values")
    return keypoints


def probe_wuji_sdk_available() -> tuple[bool, str]:
    """Check whether official ``wuji-sdk`` retargeting symbols are importable."""
    try:
        _load_wuji_sdk_api()
    except ImportError as exc:
        return (
            False,
            f"wuji-sdk is not installed ({exc}); install with: uv sync --extra wuji",
        )
    return (True, "")


def _validate_and_clamp_positions(
    raw_positions: Sequence[float] | np.ndarray,
    joint_limits: tuple[tuple[float, float], ...],
) -> tuple[float, ...] | None:
    if isinstance(raw_positions, np.ndarray) and raw_positions.ndim != 1:
        return None
    try:
        values = tuple(float(v) for v in raw_positions)
    except (TypeError, ValueError):
        return None
    if len(values) != WUJI_SDK_DOF or not all(math.isfinite(v) for v in values):
        return None
    if not joint_limits:
        return values
    if len(joint_limits) != len(values):
        return None
    return tuple(
        min(hi, max(lo, val))
        for val, (lo, hi) in zip(values, joint_limits, strict=True)
    )


class WujiSdkHandRetargeter:
    """Synchronous in-process adapter over official ``wuji_sdk.RetargetSession``."""

    name: str = WUJI_SDK_RETARGETER_NAME
    supported_models: tuple[str, ...] = ("wuji",)

    def __init__(
        self,
        *,
        sides: Sequence[ArmSide] = ("left", "right"),
        session_factory: Callable[[ArmSide], WujiSdkSession] | None = None,
        error_log_interval_s: float = DEFAULT_ERROR_LOG_INTERVAL_S,
    ) -> None:
        sides_tuple = tuple(sides)
        if not sides_tuple:
            raise ValueError("sides must be a non-empty subset of ('left', 'right')")
        if any(side not in ("left", "right") for side in sides_tuple):
            raise ValueError(f"Invalid hand sides: {sides_tuple!r}")
        if len(set(sides_tuple)) != len(sides_tuple):
            raise ValueError(f"Duplicate hand sides are not allowed: {sides_tuple!r}")
        if (
            isinstance(error_log_interval_s, bool)
            or not isinstance(error_log_interval_s, int | float)
            or not math.isfinite(error_log_interval_s)
            or error_log_interval_s < 0.0
        ):
            raise ValueError("error_log_interval_s must be finite and >= 0.0")

        self._error_log_interval_s = float(error_log_interval_s)
        self._last_error_log_s: float = -math.inf

        factory: Callable[[ArmSide], WujiSdkSession]
        if session_factory is None:
            available, reason = probe_wuji_sdk_available()
            if not available:
                raise RuntimeError(f"Wuji SDK retargeter unavailable: {reason}")
            api = _load_wuji_sdk_api()

            def _create_official_session(side: ArmSide) -> WujiSdkSession:
                handedness = (
                    api.handedness_enum.Left
                    if side == "left"
                    else api.handedness_enum.Right
                )
                return api.retarget_session_cls.for_hand(
                    api.hand_model_enum.WujiHand2,
                    side=handedness,
                )

            factory = _create_official_session
        else:
            factory = session_factory

        self._sessions: dict[ArmSide, WujiSdkSession] = {}
        for side in sides_tuple:
            try:
                self._sessions[side] = factory(side)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to initialize wuji-sdk retargeting session for {side} hand: {exc}"
                ) from exc

    def _log_backend_error(self, operation: str, side: ArmSide, exc: Exception) -> None:
        now_s = time.monotonic()
        if (now_s - self._last_error_log_s) >= self._error_log_interval_s:
            self._last_error_log_s = now_s
            logger.warning(
                "Wuji SDK backend %s failed (side=%s): %s",
                operation,
                side,
                exc,
            )

    def retarget(
        self,
        sample: HandInputFrame,
        profile: HandGroupProfile,
    ) -> tuple[float, ...] | None:
        """Retarget a 25-keypoint ``HumanHandFrame`` into 20 Wuji Hand 2 joint radians."""
        if not isinstance(sample, HumanHandFrame) or not sample.is_valid():
            return None
        session = self._sessions.get(sample.side)
        if session is None:
            return None
        try:
            keypoints = human_hand_frame_to_mediapipe_21(sample)
        except ValueError:
            return None
        try:
            raw_positions = session.step(keypoints)
        except Exception as exc:
            self._log_backend_error("step", sample.side, exc)
            return None

        clamped = _validate_and_clamp_positions(raw_positions, profile.joint_limits)
        if clamped is None:
            self._log_backend_error(
                "step",
                sample.side,
                ValueError(
                    f"expected {WUJI_SDK_DOF} finite Wuji joints, got {raw_positions!r}"
                ),
            )
            return None
        return clamped

    def reset(self, side: ArmSide | None = None) -> None:
        """Reset underlying ``wuji_sdk.RetargetSession`` state for one or all sides."""
        if side is not None and side not in ("left", "right"):
            raise ValueError(f"Invalid hand side for reset: {side!r}")
        target_sides: tuple[ArmSide, ...]
        if side is None:
            target_sides = tuple(self._sessions.keys())
        elif side in self._sessions:
            target_sides = (side,)
        else:
            target_sides = ()

        for target_side in target_sides:
            session = self._sessions[target_side]
            reset_fn = getattr(session, "reset", None)
            if callable(reset_fn):
                try:
                    reset_fn()
                except Exception as exc:
                    self._log_backend_error("reset", target_side, exc)


__all__ = [
    "DEFAULT_ERROR_LOG_INTERVAL_S",
    "MANUS_TO_MEDIAPIPE_INDICES",
    "MEDIAPIPE_KEYPOINT_COUNT",
    "WUJI_SDK_DOF",
    "WUJI_SDK_RETARGETER_NAME",
    "WujiSdkHandRetargeter",
    "WujiSdkSession",
    "human_hand_frame_to_mediapipe_21",
    "probe_wuji_sdk_available",
]
