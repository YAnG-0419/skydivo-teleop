from __future__ import annotations

from typing import Protocol

from stator_teleop.core import ArmInputFrame, ArmSide, HandInputFrame, TriggerEvent


class ArmInputAdapter(Protocol):
    """Read-only arm input provider (never writes torque or haptic commands)."""

    @property
    def name(self) -> str: ...

    def start(self) -> None: ...

    def poll(self, now_s: float) -> dict[ArmSide, ArmInputFrame]: ...

    def close(self) -> None: ...


class HandInputAdapter(Protocol):
    """Read-only dexterous hand input provider (never writes torque or haptic commands)."""

    @property
    def name(self) -> str: ...

    def start(self) -> None: ...

    def poll(self, now_s: float) -> dict[ArmSide, HandInputFrame]: ...

    def close(self) -> None: ...


class TriggerSource(Protocol):
    """Read-only discrete operator trigger provider (foot pedal, keyboard, UI, scripted)."""

    @property
    def name(self) -> str: ...

    def start(self) -> None: ...

    def poll(self, now_s: float) -> list[TriggerEvent]: ...

    def close(self) -> None: ...
