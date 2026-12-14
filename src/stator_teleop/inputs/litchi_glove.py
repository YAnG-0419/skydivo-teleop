from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from stator_teleop.core import ArmSide, HumanHandFrame

_VALID_SIDES: tuple[ArmSide, ...] = ("left", "right")


class LitchiGloveHandInput:
    """Placeholder read-only hand input slot reserved for the Litchi glove."""

    def __init__(
        self,
        sides: Sequence[ArmSide] = ("left", "right"),
        **_kwargs: Any,
    ) -> None:
        validated_sides: list[ArmSide] = []
        for side in sides:
            if side not in _VALID_SIDES:
                raise ValueError(
                    f"Unknown hand side {side!r}; expected one of {_VALID_SIDES!r}"
                )
            if side not in validated_sides:
                validated_sides.append(side)
        self._sides: tuple[ArmSide, ...] = tuple(validated_sides)

    @property
    def name(self) -> str:
        return "litchi_glove"

    def start(self) -> None:
        raise NotImplementedError(
            "LitchiGloveHandInput is a placeholder; integrate the active "
            "Litchi glove SDK once its interface is finalized."
        )

    def poll(self, now_s: float) -> dict[ArmSide, HumanHandFrame]:
        del now_s
        return {}

    def close(self) -> None:
        return None


__all__ = ["LitchiGloveHandInput"]
