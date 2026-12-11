from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import inspect
import logging
import math
import time
from typing import Any

import numpy as np

from stator_teleop.core import MANUS_25_KEYPOINT_NAMES, ArmSide, HumanHandFrame
from stator_teleop.inputs.background import BackgroundPoller

logger = logging.getLogger(__name__)

_VALID_SIDES: tuple[ArmSide, ...] = ("left", "right")
_DEFAULT_SCHEMA_ID = "litchi_glove_v1"
_METACARPAL_WRIST_WEIGHT = 0.35
_METACARPAL_MCP_WEIGHT = 0.65

# (manus25_start_index, mediapipe21_start_index) for index, middle, ring, pinky.
_FINGER_INDEX_MAP: tuple[tuple[int, int], ...] = (
    (5, 5),
    (10, 9),
    (15, 13),
    (20, 17),
)

MEDIAPIPE_21_KEYPOINT_NAMES: tuple[str, ...] = (
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
)

GloveReaderFactory = Callable[[ArmSide, Mapping[str, Any]], Any]


def mediapipe21_to_manus25(pts_21: np.ndarray) -> np.ndarray:
    """Convert a 21-keypoint MediaPipe hand skeleton to canonical wrist-relative 25-keypoint order."""
    pts = np.asarray(pts_21, dtype=np.float64)
    if pts.ndim != 2 or pts.shape != (21, 3):
        raise ValueError(f"Expected pts_21 with shape (21, 3), got shape {pts.shape!r}")
    if not bool(np.all(np.isfinite(pts))):
        raise ValueError("pts_21 must contain only finite coordinates")

    rel = pts - pts[0]
    rel[0] = 0.0

    out = np.empty((25, 3), dtype=np.float64)
    out[0:5] = rel[0:5]
    for manus_start, mp_start in _FINGER_INDEX_MAP:
        out[manus_start] = (
            _METACARPAL_WRIST_WEIGHT * rel[0] + _METACARPAL_MCP_WEIGHT * rel[mp_start]
        )
        out[manus_start + 1 : manus_start + 5] = rel[mp_start : mp_start + 4]
    return out


def _normalize_orientations(
    orientations_xyzw: np.ndarray | None,
    *,
    input_point_count: int,
) -> np.ndarray | None:
    if orientations_xyzw is None:
        return None
    ori = np.asarray(orientations_xyzw, dtype=np.float64)
    if ori.ndim != 2 or ori.shape[1] != 4:
        raise ValueError(
            f"Expected orientations_xyzw with shape (N, 4), got {ori.shape!r}"
        )
    if not bool(np.all(np.isfinite(ori))):
        raise ValueError("orientations_xyzw must contain only finite values")

    if ori.shape[0] == 25:
        return ori
    if input_point_count == 21 and ori.shape[0] == 21:
        expanded = np.empty((25, 4), dtype=np.float64)
        expanded[0:5] = ori[0:5]
        for manus_start, mp_start in _FINGER_INDEX_MAP:
            expanded[manus_start] = ori[0]
            expanded[manus_start + 1 : manus_start + 5] = ori[mp_start : mp_start + 4]
        return expanded
    raise ValueError(
        f"orientations_xyzw length {ori.shape[0]} is incompatible with "
        f"{input_point_count}-keypoint skeleton"
    )


def normalize_glove_skeleton(
    points: np.ndarray,
    *,
    side: ArmSide,
    stamp_s: float,
    orientations_xyzw: np.ndarray | None = None,
    scale_to_meters: float = 1.0,
    schema_id: str = _DEFAULT_SCHEMA_ID,
) -> HumanHandFrame:
    """Normalize a 21- or 25-keypoint glove skeleton into a wrist-relative HumanHandFrame."""
    if side not in _VALID_SIDES:
        raise ValueError(
            f"Unknown hand side {side!r}; expected one of {_VALID_SIDES!r}"
        )
    if not math.isfinite(stamp_s):
        raise ValueError(f"stamp_s must be finite, got {stamp_s!r}")
    if not math.isfinite(scale_to_meters) or scale_to_meters <= 0.0:
        raise ValueError(
            f"scale_to_meters must be finite and > 0.0, got {scale_to_meters!r}"
        )
    if not schema_id:
        raise ValueError("schema_id must be non-empty")

    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] not in (21, 25):
        raise ValueError(
            f"Expected points with shape (21, 3) or (25, 3), got {pts.shape!r}"
        )
    if not bool(np.all(np.isfinite(pts))):
        raise ValueError("points must contain only finite coordinates")

    scaled = pts * float(scale_to_meters)
    if not bool(np.all(np.isfinite(scaled))):
        raise ValueError("Scaled points overflowed to non-finite values")

    if scaled.shape[0] == 21:
        positions = mediapipe21_to_manus25(scaled)
    else:
        positions = scaled - scaled[0]
        positions[0] = 0.0

    norm_orientations = _normalize_orientations(
        orientations_xyzw,
        input_point_count=pts.shape[0],
    )

    frame = HumanHandFrame(
        side=side,
        positions=positions,
        stamp_s=float(stamp_s),
        keypoint_names=MANUS_25_KEYPOINT_NAMES,
        orientations_xyzw=norm_orientations,
        schema_id=schema_id,
        frame_id="wrist",
    )
    if not frame.is_valid():
        raise ValueError("Normalized HumanHandFrame failed validation")
    return frame


def _invoke_callable_with_optional_arg(fn: Callable[..., Any], arg: Any) -> Any:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn()

    accepts_positional = any(
        p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
        for p in sig.parameters.values()
    )
    if accepts_positional:
        return fn(arg)
    return fn()


def _read_raw_frame(reader: Any, now_s: float) -> Any:
    read_fn = getattr(reader, "read", None)
    if callable(read_fn):
        return read_fn()
    poll_fn = getattr(reader, "poll", None)
    if callable(poll_fn):
        return _invoke_callable_with_optional_arg(poll_fn, now_s)
    get_frame_fn = getattr(reader, "get_frame", None)
    if callable(get_frame_fn):
        return get_frame_fn()
    get_latest_fn = getattr(reader, "get_latest_frame", None)
    if callable(get_latest_fn):
        return get_latest_fn()
    if callable(reader):
        return reader()
    raise TypeError(
        f"Glove reader {type(reader).__name__!r} has no read/poll/get_frame method"
    )


def _unpack_raw_frame(
    raw: Any,
) -> tuple[Any, Any | None, float | None, str]:
    if isinstance(raw, Mapping):
        if "positions" not in raw:
            raise ValueError("Glove frame mapping must contain a 'positions' key")
        positions = raw["positions"]
        orientations = raw.get("orientations_xyzw")
        raw_stamp = raw["timestamp_s"] if "timestamp_s" in raw else raw.get("stamp_s")
        schema_id = str(raw.get("schema_id") or _DEFAULT_SCHEMA_ID)
    elif hasattr(raw, "positions") and not isinstance(raw, np.ndarray | list | tuple):
        positions = raw.positions
        orientations = getattr(raw, "orientations_xyzw", None)
        raw_stamp = getattr(raw, "timestamp_s", None)
        if raw_stamp is None:
            raw_stamp = getattr(raw, "stamp_s", None)
        raw_schema = getattr(raw, "schema_id", None)
        schema_id = str(raw_schema) if raw_schema else _DEFAULT_SCHEMA_ID
    else:
        positions = raw
        orientations = None
        raw_stamp = None
        schema_id = _DEFAULT_SCHEMA_ID

    timestamp_s: float | None
    if raw_stamp is None:
        timestamp_s = None
    else:
        timestamp_s = float(raw_stamp)
        if not math.isfinite(timestamp_s):
            raise ValueError(f"Frame timestamp_s must be finite, got {raw_stamp!r}")

    return positions, orientations, timestamp_s, schema_id


def _close_reader(reader: Any) -> None:
    for method_name in ("close", "stop", "disconnect"):
        fn = getattr(reader, method_name, None)
        if callable(fn):
            fn()
            return


def _open_sdk_reader(
    sdk_module: Any,
    side: ArmSide,
    config: Mapping[str, Any],
) -> Any:
    for attr in (
        "open_reader",
        "create_reader",
        "GloveReader",
        "LitchiGloveReader",
        "Glove",
    ):
        factory = getattr(sdk_module, attr, None)
        if callable(factory):
            return factory(side=side, **dict(config))
    raise RuntimeError(
        "litchi_glove_sdk does not expose a recognized reader constructor "
        "(expected one of open_reader, create_reader, GloveReader, "
        "LitchiGloveReader, Glove); pass an explicit reader_factory instead."
    )


@dataclass(frozen=True, slots=True)
class _PolledGloveSample:
    frame: HumanHandFrame
    source_stamp: float | None
    bg_stamp_s: float
    seq: int


class LitchiGloveHandInput:
    """Read-only Litchi self-developed glove hand input adapter."""

    def __init__(
        self,
        sides: Sequence[ArmSide] = ("left", "right"),
        *,
        device_configs: Mapping[ArmSide, Mapping[str, Any]] | None = None,
        scale_to_meters: float = 1.0,
        stale_timeout_s: float = 0.25,
        reader_factory: GloveReaderFactory | None = None,
        background: bool = True,
        poll_interval_s: float = 0.001,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if not math.isfinite(scale_to_meters) or scale_to_meters <= 0.0:
            raise ValueError("scale_to_meters must be finite and > 0.0")
        if not math.isfinite(stale_timeout_s) or stale_timeout_s <= 0.0:
            raise ValueError("stale_timeout_s must be finite and > 0.0")
        if not math.isfinite(poll_interval_s) or poll_interval_s < 0.0:
            raise ValueError("poll_interval_s must be finite and >= 0.0")

        validated_sides: list[ArmSide] = []
        for side in sides:
            if side not in _VALID_SIDES:
                raise ValueError(
                    f"Unknown hand side {side!r}; expected one of {_VALID_SIDES!r}"
                )
            if side not in validated_sides:
                validated_sides.append(side)

        copied_configs: dict[ArmSide, dict[str, Any]] = {}
        if device_configs is not None:
            for side_key, cfg in device_configs.items():
                if side_key not in _VALID_SIDES:
                    raise ValueError(
                        f"Unknown device_configs side {side_key!r}; "
                        f"expected one of {_VALID_SIDES!r}"
                    )
                copied_configs[side_key] = dict(cfg)

        self._sides: tuple[ArmSide, ...] = tuple(validated_sides)
        self._device_configs = copied_configs
        self._scale_to_meters = float(scale_to_meters)
        self._stale_timeout_s = float(stale_timeout_s)
        self._reader_factory = reader_factory
        self._background = bool(background)
        self._poll_interval_s = float(poll_interval_s)
        self._clock_fn = clock_fn

        self._readers: dict[ArmSide, Any] = {}
        self._pollers: list[BackgroundPoller[dict[ArmSide, _PolledGloveSample]]] = []
        self._poller_by_side: dict[
            ArmSide, BackgroundPoller[dict[ArmSide, _PolledGloveSample]]
        ] = {}
        self._started = False
        self._last_frame: dict[ArmSide, HumanHandFrame] = {}
        self._last_fresh_s: dict[ArmSide, float] = {}
        self._last_bg_stamp_s: dict[ArmSide, float] = {}
        self._last_source_stamp: dict[ArmSide, float] = {}
        self._seen_seq: dict[ArmSide, int] = {}
        self._last_logged_error: dict[ArmSide, Exception] = {}

    @property
    def name(self) -> str:
        return "litchi_glove"

    def start(self) -> None:
        if self._started:
            return

        if self._reader_factory is not None:
            factory = self._reader_factory
        else:
            try:
                import litchi_glove_sdk  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "litchi_glove_sdk is required for LitchiGloveHandInput when no "
                    "reader_factory is provided. Install the self-developed glove SDK "
                    "package (litchi-glove-sdk) on the operator host."
                ) from exc

            def factory(side: ArmSide, cfg: Mapping[str, Any]) -> Any:
                return _open_sdk_reader(litchi_glove_sdk, side, cfg)

        opened: dict[ArmSide, Any] = {}
        try:
            for side in self._sides:
                cfg = dict(self._device_configs.get(side, {}))
                reader = factory(side, cfg)
                start_fn = getattr(reader, "start", None)
                if callable(start_fn):
                    start_fn()
                opened[side] = reader
        except Exception:
            for reader in opened.values():
                try:
                    _close_reader(reader)
                except Exception:
                    logger.warning(
                        "Failed to close Litchi glove reader during start rollback",
                        exc_info=True,
                    )
            raise

        self._readers = opened
        self._last_frame.clear()
        self._last_fresh_s.clear()
        self._last_bg_stamp_s.clear()
        self._last_source_stamp.clear()
        self._seen_seq.clear()
        self._last_logged_error.clear()
        self._pollers.clear()
        self._poller_by_side.clear()

        if self._background:
            unique_readers: list[Any] = []
            seen_ids: set[int] = set()
            sides_by_reader_id: dict[int, list[ArmSide]] = {}
            for side in self._sides:
                reader = opened.get(side)
                if reader is None:
                    continue
                rid = id(reader)
                if rid not in seen_ids:
                    seen_ids.add(rid)
                    unique_readers.append(reader)
                sides_by_reader_id.setdefault(rid, []).append(side)

            started_pollers: list[
                BackgroundPoller[dict[ArmSide, _PolledGloveSample]]
            ] = []
            try:
                for idx, reader in enumerate(unique_readers):
                    group_sides = tuple(sides_by_reader_id.get(id(reader), ()))
                    if not group_sides:
                        continue
                    poller: BackgroundPoller[dict[ArmSide, _PolledGloveSample]] = (
                        BackgroundPoller(
                            self._make_reader_poller_fn(reader, group_sides),
                            name=f"litchi-glove-poller-{idx}",
                            interval_s=self._poll_interval_s,
                            clock_fn=self._clock_fn,
                        )
                    )
                    poller.start()
                    started_pollers.append(poller)
                    for side in group_sides:
                        self._poller_by_side[side] = poller
            except Exception:
                for poller in reversed(started_pollers):
                    poller.stop()
                self._poller_by_side.clear()
                for reader in opened.values():
                    try:
                        _close_reader(reader)
                    except Exception:
                        logger.warning(
                            "Failed to close Litchi glove reader during start rollback",
                            exc_info=True,
                        )
                self._readers.clear()
                raise
            self._pollers = started_pollers

        self._started = True

    def _make_reader_poller_fn(
        self,
        reader: Any,
        sides: tuple[ArmSide, ...],
    ) -> Callable[[], dict[ArmSide, _PolledGloveSample] | None]:
        local_latest: dict[ArmSide, _PolledGloveSample] = {}
        local_source_stamp: dict[ArmSide, float] = {}
        seq = 0

        def _read_once() -> dict[ArmSide, _PolledGloveSample] | None:
            nonlocal seq
            updated = False
            for side in sides:
                bg_now = float(self._clock_fn())
                try:
                    raw = _read_raw_frame(reader, bg_now)
                except Exception as exc:
                    logger.warning(
                        "LitchiGloveHandInput reader error for %s: %s",
                        side,
                        exc,
                    )
                    continue

                if raw is None:
                    continue

                try:
                    positions, orientations, source_stamp, schema_id = (
                        _unpack_raw_frame(raw)
                    )
                except Exception as exc:
                    logger.warning(
                        "Dropping malformed LitchiGloveHandInput frame for %s: %s",
                        side,
                        exc,
                    )
                    continue

                effective_stamp = source_stamp if source_stamp is not None else bg_now
                try:
                    frame = normalize_glove_skeleton(
                        positions,
                        side=side,
                        stamp_s=effective_stamp,
                        orientations_xyzw=orientations,
                        scale_to_meters=self._scale_to_meters,
                        schema_id=schema_id,
                    )
                except Exception as exc:
                    logger.warning(
                        "Dropping invalid LitchiGloveHandInput skeleton for %s: %s",
                        side,
                        exc,
                    )
                    continue

                if source_stamp is not None:
                    prev_source = local_source_stamp.get(side)
                    if prev_source is not None and source_stamp <= prev_source:
                        continue
                    local_source_stamp[side] = source_stamp
                else:
                    local_source_stamp.pop(side, None)

                seq += 1
                local_latest[side] = _PolledGloveSample(
                    frame=frame,
                    source_stamp=source_stamp,
                    bg_stamp_s=bg_now,
                    seq=seq,
                )
                updated = True

            if not updated:
                return None
            return dict(local_latest)

        return _read_once

    def _expire_if_stale(self, side: ArmSide, now_f: float) -> HumanHandFrame | None:
        cached = self._last_frame.get(side)
        last_fresh = self._last_fresh_s.get(side)
        if cached is None or last_fresh is None:
            self._last_frame.pop(side, None)
            self._last_fresh_s.pop(side, None)
            self._last_bg_stamp_s.pop(side, None)
            return None

        if now_f < last_fresh or (now_f - last_fresh) > self._stale_timeout_s:
            self._last_frame.pop(side, None)
            self._last_fresh_s.pop(side, None)
            self._last_bg_stamp_s.pop(side, None)
            return None

        if now_f >= cached.stamp_s and (now_f - cached.stamp_s) > self._stale_timeout_s:
            self._last_frame.pop(side, None)
            self._last_fresh_s.pop(side, None)
            self._last_bg_stamp_s.pop(side, None)
            return None

        return cached

    def _poll_background(self, now_f: float) -> dict[ArmSide, HumanHandFrame]:
        out: dict[ArmSide, HumanHandFrame] = {}
        bg_now = float(self._clock_fn())

        for side in self._sides:
            poller = self._poller_by_side.get(side)
            if poller is None:
                continue

            snap, _, bg_err = poller.snapshot()
            if bg_err is not None and bg_err is not self._last_logged_error.get(side):
                self._last_logged_error[side] = bg_err
                logger.warning(
                    "LitchiGloveHandInput background reader error for %s: %s",
                    side,
                    bg_err,
                )

            if snap is not None and side in snap:
                sample = snap[side]
                if sample.seq != self._seen_seq.get(side):
                    self._seen_seq[side] = sample.seq
                    if (
                        sample.source_stamp is not None
                        and now_f >= sample.source_stamp
                        and (now_f - sample.source_stamp) > self._stale_timeout_s
                    ):
                        self._last_frame.pop(side, None)
                        self._last_fresh_s.pop(side, None)
                        self._last_bg_stamp_s.pop(side, None)
                    else:
                        self._last_frame[side] = sample.frame
                        self._last_fresh_s[side] = now_f
                        self._last_bg_stamp_s[side] = sample.bg_stamp_s

            cached = self._expire_if_stale(side, now_f)
            last_bg = self._last_bg_stamp_s.get(side)
            if (
                cached is None
                or last_bg is None
                or bg_now < last_bg
                or (bg_now - last_bg) > self._stale_timeout_s
            ):
                self._last_frame.pop(side, None)
                self._last_fresh_s.pop(side, None)
                self._last_bg_stamp_s.pop(side, None)
                continue
            out[side] = cached

        return out

    def _poll_sync(self, now_f: float) -> dict[ArmSide, HumanHandFrame]:
        out: dict[ArmSide, HumanHandFrame] = {}

        for side in self._sides:
            reader = self._readers.get(side)
            if reader is None:
                continue

            try:
                raw = _read_raw_frame(reader, now_f)
            except Exception as exc:
                logger.warning(
                    "LitchiGloveHandInput reader error for %s: %s",
                    side,
                    exc,
                )
                self._expire_if_stale(side, now_f)
                continue

            if raw is None:
                cached = self._expire_if_stale(side, now_f)
                if cached is not None:
                    out[side] = cached
                continue

            try:
                positions, orientations, source_stamp, schema_id = _unpack_raw_frame(
                    raw
                )
            except Exception as exc:
                logger.warning(
                    "Dropping malformed LitchiGloveHandInput frame for %s: %s",
                    side,
                    exc,
                )
                self._expire_if_stale(side, now_f)
                continue

            if (
                source_stamp is not None
                and now_f >= source_stamp
                and (now_f - source_stamp) > self._stale_timeout_s
            ):
                self._last_frame.pop(side, None)
                self._last_fresh_s.pop(side, None)
                continue

            effective_stamp = source_stamp if source_stamp is not None else now_f
            try:
                frame = normalize_glove_skeleton(
                    positions,
                    side=side,
                    stamp_s=effective_stamp,
                    orientations_xyzw=orientations,
                    scale_to_meters=self._scale_to_meters,
                    schema_id=schema_id,
                )
            except Exception as exc:
                logger.warning(
                    "Dropping invalid LitchiGloveHandInput skeleton for %s: %s",
                    side,
                    exc,
                )
                self._expire_if_stale(side, now_f)
                continue

            if source_stamp is not None:
                prev_source = self._last_source_stamp.get(side)
                if prev_source is not None and source_stamp <= prev_source:
                    cached = self._expire_if_stale(side, now_f)
                    if cached is not None:
                        out[side] = cached
                    continue
                self._last_source_stamp[side] = source_stamp
            else:
                self._last_source_stamp.pop(side, None)

            self._last_frame[side] = frame
            self._last_fresh_s[side] = now_f
            out[side] = frame

        return out

    def poll(self, now_s: float) -> dict[ArmSide, HumanHandFrame]:
        if not self._started or not math.isfinite(now_s):
            return {}

        now_f = float(now_s)
        if self._background:
            return self._poll_background(now_f)
        return self._poll_sync(now_f)

    def close(self) -> None:
        pollers = list(self._pollers)
        self._pollers.clear()
        self._poller_by_side.clear()
        for poller in pollers:
            poller.stop()

        unique_readers: list[Any] = []
        seen_ids: set[int] = set()
        for reader in self._readers.values():
            rid = id(reader)
            if rid not in seen_ids:
                seen_ids.add(rid)
                unique_readers.append(reader)
        self._readers.clear()
        self._started = False
        self._last_frame.clear()
        self._last_fresh_s.clear()
        self._last_bg_stamp_s.clear()
        self._last_source_stamp.clear()
        self._seen_seq.clear()
        self._last_logged_error.clear()
        for reader in unique_readers:
            try:
                _close_reader(reader)
            except Exception:
                logger.warning(
                    "Error while closing LitchiGloveHandInput reader",
                    exc_info=True,
                )


__all__ = [
    "GloveReaderFactory",
    "LitchiGloveHandInput",
    "MEDIAPIPE_21_KEYPOINT_NAMES",
    "mediapipe21_to_manus25",
    "normalize_glove_skeleton",
]
