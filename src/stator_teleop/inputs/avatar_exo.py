from __future__ import annotations

from collections.abc import Callable, Sequence
import inspect
import json
import logging
import math
from pathlib import Path
import threading
from typing import Any

from stator_teleop.core import SHARPA_UNPREFIXED_JOINTS, ArmSide, HandInputSample
from stator_teleop.mapping import ordered_sharpa_positions

logger = logging.getLogger(__name__)

_VALID_SIDES: tuple[ArmSide, ...] = ("left", "right")
FrameDecoder = Callable[[bytes], tuple[Sequence[str], Sequence[float]]]


def _extract_payload_bytes(sample: Any) -> bytes:
    payload = getattr(sample, "payload", sample)
    if isinstance(payload, bytes | bytearray | memoryview):
        return bytes(payload)
    to_bytes = getattr(payload, "to_bytes", None)
    if callable(to_bytes):
        return bytes(to_bytes())
    return bytes(payload)


def _decode_json_frame(payload: bytes) -> tuple[Sequence[str], Sequence[float]]:
    data = json.loads(payload.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Avatar JSON payload must be a JSON object")
    names = data.get("name", data.get("joint_names"))
    positions = data.get("position", data.get("positions"))
    if not isinstance(names, list) or not isinstance(positions, list):
        raise ValueError("Avatar JSON payload must contain 'name' and 'position' lists")
    return names, positions


def _default_decode_frame(payload: bytes) -> tuple[Sequence[str], Sequence[float]]:
    stripped = payload.lstrip()
    if not stripped.startswith(b"{"):
        try:
            import avatar_pb2  # type: ignore[import-not-found]
        except ImportError:
            pass
        else:
            try:
                frame = avatar_pb2.AvatarDataFrame.FromString(payload)
                joint_state = getattr(frame, "joint_state", None)
                if joint_state is not None and getattr(joint_state, "name", None):
                    return list(joint_state.name), list(joint_state.position)
                names = getattr(frame, "name", None) or getattr(
                    frame, "joint_names", None
                )
                positions = getattr(frame, "position", None) or getattr(
                    frame, "positions", None
                )
                if names and positions:
                    return list(names), list(positions)
            except Exception:
                # Fall through to JSON decoding if the payload is not valid protobuf.
                pass

    return _decode_json_frame(payload)


def _invoke_session_factory(
    factory: Callable[..., Any],
    config_path: str | Path | None,
) -> Any:
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(config_path)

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
        return factory(config_path)
    return factory()


class AvatarExoHandInput:
    """Read-only Avatar exoskeleton glove hand input over Zenoh."""

    def __init__(
        self,
        zenoh_config_path: str | Path | None = None,
        sides: Sequence[ArmSide] = ("left", "right"),
        session_factory: Callable[..., Any] | None = None,
        decoder: FrameDecoder | None = None,
        key_prefix: str = "glove/robot",
    ) -> None:
        cleaned_prefix = key_prefix.strip("/")
        if not cleaned_prefix:
            raise ValueError("key_prefix must be non-empty")

        validated_sides: list[ArmSide] = []
        for side in sides:
            if side not in _VALID_SIDES:
                raise ValueError(
                    f"Unknown hand side {side!r}; expected one of {_VALID_SIDES!r}"
                )
            if side not in validated_sides:
                validated_sides.append(side)

        self._zenoh_config_path = zenoh_config_path
        self._sides: tuple[ArmSide, ...] = tuple(validated_sides)
        self._session_factory = session_factory
        self._decoder: FrameDecoder = (
            _default_decode_frame if decoder is None else decoder
        )
        self._key_prefix = cleaned_prefix

        self._session: Any | None = None
        self._subscribers: list[Any] = []
        self._lock = threading.Lock()
        self._latest: dict[ArmSide, tuple[tuple[float, ...], float | None]] = {}

    @property
    def name(self) -> str:
        return "avatar_exo"

    def start(self) -> None:
        if self._session is not None:
            return

        if self._session_factory is not None:
            session = _invoke_session_factory(
                self._session_factory,
                self._zenoh_config_path,
            )
        else:
            try:
                import zenoh
            except ImportError as exc:
                raise RuntimeError(
                    "eclipse-zenoh is required for AvatarExoHandInput when no "
                    "session_factory is provided. Install with: uv sync --extra zenoh"
                ) from exc
            if self._zenoh_config_path is not None:
                config = zenoh.Config.from_file(str(self._zenoh_config_path))
            else:
                config = zenoh.Config()
            session = zenoh.open(config)

        subscribers: list[Any] = []
        try:
            for side in self._sides:
                key = f"{self._key_prefix}/{side}"
                sub = session.declare_subscriber(
                    key,
                    lambda sample, bound_side=side: self._on_sample(bound_side, sample),
                )
                subscribers.append(sub)
        except Exception:
            for sub in subscribers:
                self._close_subscriber(sub)
            close_fn = getattr(session, "close", None)
            if callable(close_fn):
                close_fn()
            raise

        self._session = session
        self._subscribers = subscribers

    def _on_sample(self, side: ArmSide, zenoh_sample: Any) -> None:
        try:
            raw_bytes = _extract_payload_bytes(zenoh_sample)
            names, positions = self._decoder(raw_bytes)
            ordered = ordered_sharpa_positions(names, positions, side=side)
        except Exception as exc:
            logger.warning(
                "Dropping invalid AvatarExoHandInput frame for %s: %s",
                side,
                exc,
            )
            return

        with self._lock:
            self._latest[side] = (ordered, None)

    def poll(self, now_s: float) -> dict[ArmSide, HandInputSample]:
        if not math.isfinite(now_s):
            return {}
        now_f = float(now_s)
        out: dict[ArmSide, HandInputSample] = {}
        with self._lock:
            for side in self._sides:
                entry = self._latest.get(side)
                if entry is None:
                    continue
                positions, stamp_s = entry
                if stamp_s is None:
                    stamp_s = now_f
                    self._latest[side] = (positions, stamp_s)
                out[side] = HandInputSample(
                    side=side,
                    joint_names=SHARPA_UNPREFIXED_JOINTS,
                    positions=positions,
                    stamp_s=stamp_s,
                )
        return out

    @staticmethod
    def _close_subscriber(sub: Any) -> None:
        undeclare = getattr(sub, "undeclare", None)
        if callable(undeclare):
            undeclare()
            return
        close_fn = getattr(sub, "close", None)
        if callable(close_fn):
            close_fn()

    def close(self) -> None:
        for sub in self._subscribers:
            self._close_subscriber(sub)
        self._subscribers.clear()
        if self._session is not None:
            close_fn = getattr(self._session, "close", None)
            if callable(close_fn):
                close_fn()
            self._session = None
        with self._lock:
            self._latest.clear()
