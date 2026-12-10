from __future__ import annotations

from collections.abc import Callable, Sequence
import inspect
import logging
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np

from stator_teleop.core import (
    MANUS_25_KEYPOINT_NAMES,
    ArmSide,
    HumanHandFrame,
)

logger = logging.getLogger(__name__)

_VALID_SIDES: tuple[ArmSide, ...] = ("left", "right")
_VALID_TRANSPORTS: tuple[Literal["native", "zmq"], ...] = ("native", "zmq")
_EXPECTED_KEYPOINT_COUNT = len(MANUS_25_KEYPOINT_NAMES)
_DEFAULT_SCHEMA_ID = "manus_sharpa_25_v1"
_DEFAULT_FRAME_ID = "wrist"

__all__ = [
    "ManusHandInput",
    "manus_frame_to_human_hand",
]


def _normalize_side(raw_side: Any) -> ArmSide:
    if hasattr(raw_side, "value"):
        raw_side = raw_side.value
    if isinstance(raw_side, str):
        lowered = raw_side.strip().lower()
        if lowered == "left":
            return "left"
        if lowered == "right":
            return "right"
    raise ValueError(
        f"Unsupported Manus hand side {raw_side!r}; expected 'left' or 'right'"
    )


def _extract_vector(raw: Any, expected_len: int, field_name: str) -> tuple[float, ...]:
    if callable(raw):
        raw = raw()
    if isinstance(raw, str | bytes) or raw is None:
        raise ValueError(f"Manus keypoint {field_name} must be a {expected_len}-vector")
    try:
        values = tuple(float(v) for v in raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Manus keypoint {field_name} must contain numeric values"
        ) from exc
    if len(values) != expected_len:
        raise ValueError(
            f"Manus keypoint {field_name} expects {expected_len} values, "
            f"received {len(values)}"
        )
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"Manus keypoint {field_name} contains non-finite values")
    return values


def _extract_position(keypoint: Any) -> tuple[float, float, float]:
    if hasattr(keypoint, "position"):
        vals = _extract_vector(keypoint.position, 3, "position")
        return vals[0], vals[1], vals[2]
    if all(hasattr(keypoint, attr) for attr in ("x", "y", "z")):
        vals = _extract_vector((keypoint.x, keypoint.y, keypoint.z), 3, "position")
        return vals[0], vals[1], vals[2]
    raise ValueError(
        "Manus keypoint must expose '.position' or ('.x', '.y', '.z') coordinates"
    )


def _extract_orientation(keypoint: Any) -> tuple[float, float, float, float] | None:
    for attr in ("orientation", "orientation_xyzw", "quaternion_xyzw"):
        if hasattr(keypoint, attr):
            raw = getattr(keypoint, attr)
            if raw is None:
                return None
            vals = _extract_vector(raw, 4, "orientation")
            return vals[0], vals[1], vals[2], vals[3]
    if all(hasattr(keypoint, attr) for attr in ("qx", "qy", "qz", "qw")):
        vals = _extract_vector(
            (keypoint.qx, keypoint.qy, keypoint.qz, keypoint.qw),
            4,
            "orientation",
        )
        return vals[0], vals[1], vals[2], vals[3]
    return None


def manus_frame_to_human_hand(frame: Any, *, fallback_stamp_s: float) -> HumanHandFrame:
    """Convert a `litchi_hardware.types.HandTrackingFrame` into a `HumanHandFrame`.

    Accepts real `litchi_hardware.types.HandTrackingFrame` objects or duck-typed
    equivalents exposing `.side`, `.keypoints`, and optional `.timestamp_s`,
    `.schema`, and `.frame_id`.
    """
    side = _normalize_side(getattr(frame, "side", None))

    raw_keypoints = getattr(frame, "keypoints", None)
    if raw_keypoints is None or isinstance(raw_keypoints, str | bytes):
        raise ValueError("Manus frame must provide a sequence of 25 keypoints")
    try:
        keypoints = tuple(raw_keypoints)
    except TypeError as exc:
        raise ValueError("Manus frame keypoints must be iterable") from exc
    if len(keypoints) != _EXPECTED_KEYPOINT_COUNT:
        raise ValueError(
            f"Manus frame expects {_EXPECTED_KEYPOINT_COUNT} keypoints, "
            f"received {len(keypoints)}"
        )

    pos_rows: list[tuple[float, float, float]] = []
    ori_rows: list[tuple[float, float, float, float]] = []
    missing_orientation = 0
    for kp in keypoints:
        pos_rows.append(_extract_position(kp))
        ori = _extract_orientation(kp)
        if ori is None:
            missing_orientation += 1
        else:
            ori_rows.append(ori)

    if 0 < missing_orientation < _EXPECTED_KEYPOINT_COUNT:
        raise ValueError(
            "Manus frame keypoints must either all include orientations or all omit them"
        )

    positions = np.asarray(pos_rows, dtype=np.float64)
    orientations_xyzw = (
        np.asarray(ori_rows, dtype=np.float64) if missing_orientation == 0 else None
    )

    schema = getattr(frame, "schema", None)
    keypoint_names: tuple[str, ...] = MANUS_25_KEYPOINT_NAMES
    schema_id = _DEFAULT_SCHEMA_ID
    if schema is not None:
        raw_schema_id = getattr(schema, "id", None)
        if isinstance(raw_schema_id, str) and raw_schema_id:
            schema_id = raw_schema_id
        raw_names = getattr(schema, "keypoint_names", None)
        if raw_names is not None:
            names = tuple(str(name) for name in raw_names)
            if len(names) != _EXPECTED_KEYPOINT_COUNT:
                raise ValueError(
                    f"Manus schema expects {_EXPECTED_KEYPOINT_COUNT} keypoint names, "
                    f"received {len(names)}"
                )
            keypoint_names = names
    else:
        raw_schema_id = getattr(frame, "schema_id", None)
        if isinstance(raw_schema_id, str) and raw_schema_id:
            schema_id = raw_schema_id

    raw_frame_id = getattr(frame, "frame_id", None)
    frame_id = (
        raw_frame_id
        if isinstance(raw_frame_id, str) and raw_frame_id
        else _DEFAULT_FRAME_ID
    )

    raw_ts = getattr(frame, "timestamp_s", None)
    stamp_s: float
    if raw_ts is not None:
        try:
            candidate_ts = float(raw_ts)
        except (TypeError, ValueError):
            candidate_ts = float("nan")
        if math.isfinite(candidate_ts) and candidate_ts > 0.0:
            stamp_s = candidate_ts
        else:
            stamp_s = float(fallback_stamp_s)
    else:
        stamp_s = float(fallback_stamp_s)

    if not math.isfinite(stamp_s):
        raise ValueError("Manus frame timestamp_s and fallback_stamp_s must be finite")

    return HumanHandFrame(
        side=side,
        positions=positions,
        stamp_s=stamp_s,
        keypoint_names=keypoint_names,
        orientations_xyzw=orientations_xyzw,
        schema_id=schema_id,
        frame_id=frame_id,
    )


def _frame_dedup_key(frame: Any) -> tuple[str, Any] | None:
    sequence = getattr(frame, "sequence", None)
    if sequence is not None:
        return ("seq", sequence)
    raw_ts = getattr(frame, "timestamp_s", None)
    if raw_ts is not None:
        try:
            ts = float(raw_ts)
        except (TypeError, ValueError):
            return None
        if math.isfinite(ts):
            return ("ts", ts)
    return None


def _invoke_reader(reader: Callable[..., Any], side: ArmSide) -> Any:
    try:
        sig = inspect.signature(reader)
    except (TypeError, ValueError):
        return reader(side, timeout_s=0.0)

    params = list(sig.parameters.values())
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
    has_var_pos = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params)
    pos_params = [
        p
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    kw_names = {
        p.name
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }

    kwargs: dict[str, Any] = {}
    if "timeout_s" in kw_names or has_var_kw:
        kwargs["timeout_s"] = 0.0

    non_timeout_pos = [p for p in pos_params if p.name != "timeout_s"]
    if non_timeout_pos or has_var_pos:
        return reader(side, **kwargs)
    return reader(**kwargs)


def _read_glove_nonblocking(glove: Any, side: ArmSide) -> Any | None:
    reader = getattr(glove, "read_frame", None)
    if not callable(reader):
        reader = getattr(glove, "read", None)
    if not callable(reader):
        raise TypeError(
            f"Manus glove handle {glove!r} must expose callable read_frame() or read()"
        )
    try:
        return _invoke_reader(reader, side)
    except (TimeoutError, BlockingIOError):
        return None


def _connect_glove(glove: Any) -> None:
    connect_fn = getattr(glove, "connect", None)
    if callable(connect_fn):
        connect_fn()
        return
    open_fn = getattr(glove, "open", None)
    if callable(open_fn):
        open_fn()


def _disconnect_glove_quietly(glove: Any) -> None:
    disconnect_fn = getattr(glove, "disconnect", None)
    if callable(disconnect_fn):
        try:
            disconnect_fn()
        except Exception:
            logger.exception("Disconnecting Manus glove handle failed")
        return
    close_fn = getattr(glove, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            logger.exception("Closing Manus glove handle failed")


class ManusHandInput:
    """Read-only Manus MetaGlove hand tracking adapter producing `HumanHandFrame`."""

    def __init__(
        self,
        sides: Sequence[ArmSide] = ("left", "right"),
        *,
        transport: Literal["native", "zmq"] = "zmq",
        zmq_endpoint: str | None = None,
        calibration_dir: str | Path | None = None,
        stale_timeout_s: float = 0.25,
        glove_factory: Callable[[ArmSide], Any] | None = None,
    ) -> None:
        if transport not in _VALID_TRANSPORTS:
            raise ValueError(
                f"Unknown Manus transport {transport!r}; "
                f"expected one of {_VALID_TRANSPORTS!r}"
            )
        if not math.isfinite(stale_timeout_s) or stale_timeout_s <= 0.0:
            raise ValueError("stale_timeout_s must be finite and > 0.0")
        if zmq_endpoint is not None and not str(zmq_endpoint).strip():
            raise ValueError("zmq_endpoint must be non-empty when provided")
        if calibration_dir is not None and not str(calibration_dir).strip():
            raise ValueError("calibration_dir must be non-empty when provided")

        validated_sides: list[ArmSide] = []
        for side in sides:
            if side not in _VALID_SIDES:
                raise ValueError(
                    f"Unknown hand side {side!r}; expected one of {_VALID_SIDES!r}"
                )
            if side not in validated_sides:
                validated_sides.append(side)

        self._sides: tuple[ArmSide, ...] = tuple(validated_sides)
        self._transport: Literal["native", "zmq"] = transport
        self._zmq_endpoint = zmq_endpoint
        self._calibration_dir = calibration_dir
        self._stale_timeout_s = float(stale_timeout_s)
        self._glove_factory = glove_factory

        self._started = False
        self._gloves: dict[ArmSide, Any] = {}
        self._unique_gloves: list[Any] = []
        self._latest: dict[ArmSide, HumanHandFrame] = {}
        self._last_fresh_s: dict[ArmSide, float] = {}
        self._last_frame_key: dict[ArmSide, tuple[str, Any]] = {}

    @property
    def name(self) -> str:
        return "manus"

    def start(self) -> None:
        if self._started:
            return

        gloves_by_side: dict[ArmSide, Any] = {}
        unique_gloves: list[Any] = []
        seen_ids: set[int] = set()

        if self._glove_factory is not None:
            for side in self._sides:
                glove = self._glove_factory(side)
                gloves_by_side[side] = glove
                glove_id = id(glove)
                if glove_id not in seen_ids:
                    seen_ids.add(glove_id)
                    unique_gloves.append(glove)
        else:
            try:
                from litchi_hardware import manus as manus_sdk
            except ImportError as exc:
                raise RuntimeError(
                    "litchi-hardware-manus is required for ManusHandInput when no "
                    "glove_factory is provided. Install from internal PyPI with: "
                    "uv pip install litchi-hardware-manus"
                ) from exc

            if self._sides:
                glove = self._build_sdk_glove(manus_sdk)
                unique_gloves.append(glove)
                for side in self._sides:
                    gloves_by_side[side] = glove

        connected: list[Any] = []
        try:
            for glove in unique_gloves:
                _connect_glove(glove)
                connected.append(glove)
        except Exception:
            for glove in reversed(connected):
                _disconnect_glove_quietly(glove)
            raise

        self._gloves = gloves_by_side
        self._unique_gloves = unique_gloves
        self._latest.clear()
        self._last_fresh_s.clear()
        self._last_frame_key.clear()
        self._started = True

    def _build_sdk_glove(self, manus_sdk: Any) -> Any:
        kwargs: dict[str, Any] = {}
        if self._calibration_dir is not None:
            kwargs["calibration_dir"] = self._calibration_dir
        if self._transport == "native":
            return manus_sdk.ManusGlove(**kwargs)
        if self._zmq_endpoint is not None:
            kwargs["endpoint"] = self._zmq_endpoint
        return manus_sdk.ManusZmqGlove(**kwargs)

    def poll(self, now_s: float) -> dict[ArmSide, HumanHandFrame]:
        if not self._started:
            raise RuntimeError("ManusHandInput is not started; call start() first")
        if not math.isfinite(now_s):
            return {}

        now_f = float(now_s)
        out: dict[ArmSide, HumanHandFrame] = {}

        for side in self._sides:
            glove = self._gloves[side]
            raw_frame = _read_glove_nonblocking(glove, side)
            if raw_frame is not None:
                frame_key = _frame_dedup_key(raw_frame)
                if frame_key is None or frame_key != self._last_frame_key.get(side):
                    try:
                        converted = manus_frame_to_human_hand(
                            raw_frame, fallback_stamp_s=now_f
                        )
                    except ValueError as exc:
                        logger.warning(
                            "Dropping invalid ManusHandInput frame for %s: %s",
                            side,
                            exc,
                        )
                    else:
                        if converted.side != side:
                            logger.warning(
                                "Dropping mismatched ManusHandInput frame: "
                                "requested %s, got %s",
                                side,
                                converted.side,
                            )
                        else:
                            self._latest[side] = converted
                            self._last_fresh_s[side] = now_f
                            if frame_key is not None:
                                self._last_frame_key[side] = frame_key

            cached = self._latest.get(side)
            last_fresh = self._last_fresh_s.get(side)
            if cached is None or last_fresh is None:
                continue
            if now_f < last_fresh or (now_f - last_fresh) > self._stale_timeout_s:
                self._latest.pop(side, None)
                self._last_fresh_s.pop(side, None)
                continue
            out[side] = cached

        return out

    def close(self) -> None:
        gloves = list(self._unique_gloves)
        self._gloves.clear()
        self._unique_gloves.clear()
        self._latest.clear()
        self._last_fresh_s.clear()
        self._last_frame_key.clear()
        self._started = False
        for glove in gloves:
            _disconnect_glove_quietly(glove)
