from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

from stator_teleop.core import ArmInputSample, ArmSide
from stator_teleop.mapping import GripHysteresis, openxr_to_torso_pose

_VALID_SIDES: tuple[ArmSide, ...] = ("left", "right")


class PicoArmInput:
    """Read-only Pico VR controller arm input adapter over xrobotoolkit_sdk."""

    def __init__(
        self,
        sdk: Any | None = None,
        sides: Sequence[ArmSide] = ("left", "right"),
        operator_frame: str = "torso",
        low: float = 0.35,
        high: float = 0.65,
        stale_timeout_s: float = 0.2,
    ) -> None:
        if not operator_frame:
            raise ValueError("operator_frame must be non-empty")
        if not math.isfinite(stale_timeout_s) or stale_timeout_s <= 0.0:
            raise ValueError("stale_timeout_s must be finite and > 0.0")

        validated_sides: list[ArmSide] = []
        for side in sides:
            if side not in _VALID_SIDES:
                raise ValueError(
                    f"Unknown arm side {side!r}; expected one of {_VALID_SIDES!r}"
                )
            if side not in validated_sides:
                validated_sides.append(side)

        self._sdk: Any | None = sdk
        self._sides: tuple[ArmSide, ...] = tuple(validated_sides)
        self._operator_frame = operator_frame
        self._stale_timeout_s = float(stale_timeout_s)
        self._hysteresis: dict[ArmSide, GripHysteresis] = {
            side: GripHysteresis(
                low=low,
                high=high,
                stale_timeout_s=stale_timeout_s,
            )
            for side in self._sides
        }
        self._started = False
        self._last_stamp_ns: int = 0
        self._last_fresh_s: float | None = None

    @property
    def name(self) -> str:
        return "pico"

    def start(self) -> None:
        if self._sdk is None:
            try:
                import xrobotoolkit_sdk as sdk_module
            except ImportError as exc:
                raise RuntimeError(
                    "xrobotoolkit_sdk is required for PicoArmInput when no sdk is "
                    "injected. Install the Pico XRoboToolkit Python SDK on the "
                    "operator host."
                ) from exc
            self._sdk = sdk_module

        self._sdk.init()
        self._started = True
        self._last_stamp_ns = 0
        self._last_fresh_s = None
        for hyst in self._hysteresis.values():
            hyst.reset()

    def _mark_all_stale(self) -> None:
        for hyst in self._hysteresis.values():
            hyst.mark_stale()

    def poll(self, now_s: float) -> dict[ArmSide, ArmInputSample]:
        if self._sdk is None:
            raise RuntimeError("PicoArmInput is not started; call start() first")
        if not math.isfinite(now_s):
            self._mark_all_stale()
            return {}

        now_f = float(now_s)
        stamp_ns = int(self._sdk.get_time_stamp_ns())
        if stamp_ns <= 0 or stamp_ns <= self._last_stamp_ns:
            if (
                self._last_fresh_s is None
                or now_f < self._last_fresh_s
                or (now_f - self._last_fresh_s) > self._stale_timeout_s
            ):
                self._mark_all_stale()
            return {}

        self._last_stamp_ns = stamp_ns
        self._last_fresh_s = now_f

        samples: dict[ArmSide, ArmInputSample] = {}
        for side in self._sides:
            raw_pose = (
                self._sdk.get_left_controller_pose()
                if side == "left"
                else self._sdk.get_right_controller_pose()
            )
            raw_grip_obj = (
                self._sdk.get_left_grip()
                if side == "left"
                else self._sdk.get_right_grip()
            )
            if raw_pose is None:
                self._hysteresis[side].mark_stale()
                continue
            try:
                pose = openxr_to_torso_pose(raw_pose, frame_id=self._operator_frame)
            except (TypeError, ValueError):
                self._hysteresis[side].mark_stale()
                continue

            if raw_grip_obj is None:
                raw_grip: float | None = None
                gripped = self._hysteresis[side].update(float("nan"), now_f)
            else:
                raw_grip = float(raw_grip_obj)
                gripped = self._hysteresis[side].update(raw_grip, now_f)

            samples[side] = ArmInputSample(
                side=side,
                pose=pose,
                gripped=gripped,
                stamp_s=now_f,
                raw_grip=raw_grip,
            )
        return samples

    def close(self) -> None:
        if self._sdk is not None and self._started:
            self._sdk.close()
        self._started = False
        self._last_stamp_ns = 0
        self._last_fresh_s = None
        for hyst in self._hysteresis.values():
            hyst.reset()
