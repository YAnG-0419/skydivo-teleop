from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .types import ArmSide

SHARPA_UNPREFIXED_JOINTS: tuple[str, ...] = (
    "thumb_CMC_FE",
    "thumb_CMC_AA",
    "thumb_MCP_FE",
    "thumb_MCP_AA",
    "thumb_IP",
    "index_MCP_FE",
    "index_MCP_AA",
    "index_PIP",
    "index_DIP",
    "middle_MCP_FE",
    "middle_MCP_AA",
    "middle_PIP",
    "middle_DIP",
    "ring_MCP_FE",
    "ring_MCP_AA",
    "ring_PIP",
    "ring_DIP",
    "pinky_CMC",
    "pinky_MCP_FE",
    "pinky_MCP_AA",
    "pinky_PIP",
    "pinky_DIP",
)


@dataclass(frozen=True, slots=True)
class ArmGroupProfile:
    side: ArmSide
    group: str
    base_frame: str
    tip_frame: str


@dataclass(frozen=True, slots=True)
class HandGroupProfile:
    side: ArmSide
    group: str
    canonical_joints: tuple[str, ...]
    home_positions: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class EmbodimentProfile:
    name: str
    arms: Mapping[ArmSide, ArmGroupProfile]
    hands: Mapping[ArmSide, HandGroupProfile]
    operator_frame: str = "torso"

    def all_groups(self) -> tuple[str, ...]:
        return (
            *(a.group for a in self.arms.values()),
            *(h.group for h in self.hands.values()),
        )

    def arm_groups(self) -> tuple[str, ...]:
        return tuple(a.group for a in self.arms.values())

    def hand_groups(self) -> tuple[str, ...]:
        return tuple(h.group for h in self.hands.values())


TIANJI_SHARPA_PROFILE = EmbodimentProfile(
    name="tianji-sharpa",
    operator_frame="torso",
    arms={
        "left": ArmGroupProfile(
            side="left",
            group="left_arm",
            base_frame="torso",
            tip_frame="TCP_Link_L",
        ),
        "right": ArmGroupProfile(
            side="right",
            group="right_arm",
            base_frame="torso",
            tip_frame="TCP_Link_R",
        ),
    },
    hands={
        "left": HandGroupProfile(
            side="left",
            group="left_hand",
            canonical_joints=tuple(f"left_{j}" for j in SHARPA_UNPREFIXED_JOINTS),
            home_positions=(0.0,) * len(SHARPA_UNPREFIXED_JOINTS),
        ),
        "right": HandGroupProfile(
            side="right",
            group="right_hand",
            canonical_joints=tuple(f"right_{j}" for j in SHARPA_UNPREFIXED_JOINTS),
            home_positions=(0.0,) * len(SHARPA_UNPREFIXED_JOINTS),
        ),
    },
)

PROFILES: dict[str, EmbodimentProfile] = {
    TIANJI_SHARPA_PROFILE.name: TIANJI_SHARPA_PROFILE,
}


def get_profile(name: str) -> EmbodimentProfile:
    if name not in PROFILES:
        supported = ", ".join(sorted(PROFILES))
        raise KeyError(f"Unknown embodiment profile {name!r}; supported: {supported}")
    return PROFILES[name]
