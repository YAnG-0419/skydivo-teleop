from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .types import ArmControlSpace, ArmSide, HandUnit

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

WUJI_UNPREFIXED_JOINTS: tuple[str, ...] = (
    "thumb_cmc_flex",
    "thumb_cmc_abd",
    "thumb_mcp",
    "thumb_ip",
    "index_finger_mcp_flex",
    "index_finger_mcp_abd",
    "index_finger_pip",
    "index_finger_dip",
    "middle_finger_mcp_flex",
    "middle_finger_mcp_abd",
    "middle_finger_pip",
    "middle_finger_dip",
    "ring_finger_mcp_flex",
    "ring_finger_mcp_abd",
    "ring_finger_pip",
    "ring_finger_dip",
    "pinky_mcp_flex",
    "pinky_mcp_abd",
    "pinky_pip",
    "pinky_dip",
)

# Joint limits from Wuji Hand 2 URDF (wuji_description/hand2/hand2_beta2/body/urdf/{left,right}-ros.urdf)
_WUJI_HAND2_FINGER_LIMITS: tuple[tuple[float, float], ...] = (
    (-1.047, 1.570),  # mcp_flex
    (-0.698, 0.698),  # mcp_abd
    (-1.047, 2.094),  # pip
    (-1.047, 1.570),  # dip
)

WUJI_HAND2_JOINT_LIMITS: tuple[tuple[float, float], ...] = (
    (-1.187, 1.291),  # thumb_cmc_flex
    (-1.484, 0.698),  # thumb_cmc_abd
    (-1.047, 1.570),  # thumb_mcp
    (-1.047, 1.570),  # thumb_ip
    *_WUJI_HAND2_FINGER_LIMITS,  # index
    *_WUJI_HAND2_FINGER_LIMITS,  # middle
    *_WUJI_HAND2_FINGER_LIMITS,  # ring
    *_WUJI_HAND2_FINGER_LIMITS,  # pinky
)

LINKER_G20_UNPREFIXED_JOINTS: tuple[str, ...] = (
    "thumb_base",
    "index_finger_base",
    "middle_finger_base",
    "ring_finger_base",
    "pinky_finger_base",
    "thumb_abduction",
    "index_finger_abduction",
    "middle_finger_abduction",
    "ring_finger_abduction",
    "pinky_finger_abduction",
    "thumb_horizontal_abduction",
    "thumb_tip",
    "index_finger_tip",
    "middle_finger_tip",
    "ring_finger_tip",
    "pinky_finger_tip",
)

LINKER_O30I_UNPREFIXED_JOINTS: tuple[str, ...] = (
    "thumb_cmc_roll",
    "thumb_cmc_yaw",
    "index_mcp_roll",
    "middle_mcp_roll",
    "ring_mcp_roll",
    "pinky_mcp_roll",
    "thumb_mcp",
    "index_mcp_pitch",
    "middle_mcp_pitch",
    "ring_mcp_pitch",
    "pinky_mcp_pitch",
    "index_pip",
    "middle_pip",
    "ring_pip",
    "pinky_pip",
    "thumb_ip",
    "index_dip",
    "middle_dip",
    "ring_dip",
    "pinky_dip",
)

UR6_UNPREFIXED_JOINTS: tuple[str, ...] = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)


@dataclass(frozen=True, slots=True)
class ArmGroupProfile:
    side: ArmSide
    group: str
    base_frame: str
    tip_frame: str
    control_space: ArmControlSpace = "cartesian"
    joint_names: tuple[str, ...] = ()
    joint_limits: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True, slots=True)
class HandGroupProfile:
    side: ArmSide
    group: str
    canonical_joints: tuple[str, ...]
    home_positions: tuple[float, ...]
    hand_model: str = "sharpa"
    unit: HandUnit = "rad"
    joint_limits: tuple[tuple[float, float], ...] = ()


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


def _fr3_arm(side: ArmSide) -> ArmGroupProfile:
    return ArmGroupProfile(
        side=side,
        group=f"{side}_arm",
        base_frame="robot_root",
        tip_frame=f"{side}_fr3v2_link8",
        control_space="joint",
        joint_names=tuple(f"{side}_fr3v2_joint{i}" for i in range(1, 8)),
    )


def _fr3_arms(
    sides: Sequence[ArmSide] = ("left", "right"),
) -> dict[ArmSide, ArmGroupProfile]:
    return {side: _fr3_arm(side) for side in sides}


def _sharpa_hand(side: ArmSide) -> HandGroupProfile:
    return HandGroupProfile(
        side=side,
        group=f"{side}_hand",
        canonical_joints=tuple(f"{side}_{j}" for j in SHARPA_UNPREFIXED_JOINTS),
        home_positions=(0.0,) * len(SHARPA_UNPREFIXED_JOINTS),
        hand_model="sharpa",
        unit="rad",
    )


def _wuji_hand(side: ArmSide) -> HandGroupProfile:
    short = "l" if side == "left" else "r"
    return HandGroupProfile(
        side=side,
        group=f"{side}_hand",
        canonical_joints=tuple(f"{short}_{j}" for j in WUJI_UNPREFIXED_JOINTS),
        home_positions=(0.0,) * len(WUJI_UNPREFIXED_JOINTS),
        hand_model="wuji",
        unit="rad",
        joint_limits=WUJI_HAND2_JOINT_LIMITS,
    )


def _ur_arm(side: ArmSide) -> ArmGroupProfile:
    return ArmGroupProfile(
        side=side,
        group=f"{side}_arm",
        base_frame="robot_root",
        tip_frame=f"{side}_tool0",
        control_space="joint",
        joint_names=tuple(f"{side}_{j}" for j in UR6_UNPREFIXED_JOINTS),
    )


def _ur_arms(
    sides: Sequence[ArmSide] = ("left", "right"),
) -> dict[ArmSide, ArmGroupProfile]:
    return {side: _ur_arm(side) for side in sides}


def _linker_g20_hand(side: ArmSide) -> HandGroupProfile:
    dof = len(LINKER_G20_UNPREFIXED_JOINTS)
    return HandGroupProfile(
        side=side,
        group=f"{side}_hand",
        canonical_joints=tuple(f"{side}_{j}" for j in LINKER_G20_UNPREFIXED_JOINTS),
        home_positions=(0.0,) * dof,
        hand_model="linker_g20",
        unit="normalized",
        joint_limits=((0.0, 1.0),) * dof,
    )


def _linker_o30i_hand(side: ArmSide) -> HandGroupProfile:
    dof = len(LINKER_O30I_UNPREFIXED_JOINTS)
    return HandGroupProfile(
        side=side,
        group=f"{side}_hand",
        canonical_joints=tuple(f"{side}_{j}" for j in LINKER_O30I_UNPREFIXED_JOINTS),
        home_positions=(0.0,) * dof,
        hand_model="linker_o30i",
        unit="normalized",
        joint_limits=((0.0, 1.0),) * dof,
    )


def _tianji_arms() -> dict[ArmSide, ArmGroupProfile]:
    return {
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
    }


TIANJI_SHARPA_PROFILE = EmbodimentProfile(
    name="tianji-sharpa",
    operator_frame="torso",
    arms=_tianji_arms(),
    hands={
        "left": _sharpa_hand("left"),
        "right": _sharpa_hand("right"),
    },
)

TIANJI_WUJI_PROFILE = EmbodimentProfile(
    name="tianji-wuji",
    operator_frame="torso",
    arms=_tianji_arms(),
    hands={
        "left": _wuji_hand("left"),
        "right": _wuji_hand("right"),
    },
)

FRANKA_SHARPA_PROFILE = EmbodimentProfile(
    name="franka-sharpa",
    operator_frame="robot_root",
    arms=_fr3_arms(),
    hands={
        "left": _sharpa_hand("left"),
        "right": _sharpa_hand("right"),
    },
)

FRANKA_WUJI_PROFILE = EmbodimentProfile(
    name="franka-wuji",
    operator_frame="robot_root",
    arms=_fr3_arms(),
    hands={
        "left": _wuji_hand("left"),
        "right": _wuji_hand("right"),
    },
)

FRANKA_LSHARPA_RG20_PROFILE = EmbodimentProfile(
    name="franka-lsharpa-rg20",
    operator_frame="robot_root",
    arms=_fr3_arms(),
    hands={
        "left": _sharpa_hand("left"),
        "right": _linker_g20_hand("right"),
    },
)

FRANKA_LEFT_PROFILE = EmbodimentProfile(
    name="franka-left",
    operator_frame="robot_root",
    arms=_fr3_arms(("left",)),
    hands={},
)

FRANKA_RIGHT_PROFILE = EmbodimentProfile(
    name="franka-right",
    operator_frame="robot_root",
    arms=_fr3_arms(("right",)),
    hands={},
)

FRANKA_LEFT_WUJI_PROFILE = EmbodimentProfile(
    name="franka-left-wuji",
    operator_frame="robot_root",
    arms=_fr3_arms(("left",)),
    hands={"left": _wuji_hand("left")},
)

FRANKA_RIGHT_WUJI_PROFILE = EmbodimentProfile(
    name="franka-right-wuji",
    operator_frame="robot_root",
    arms=_fr3_arms(("right",)),
    hands={"right": _wuji_hand("right")},
)

UR6_JOINT_PROFILE = EmbodimentProfile(
    name="ur6-joint",
    operator_frame="robot_root",
    arms=_ur_arms(),
    hands={},
)

UR5E_O30I_PROFILE = EmbodimentProfile(
    name="ur5e-o30i",
    operator_frame="robot_root",
    arms=_ur_arms(),
    hands={
        "left": _linker_o30i_hand("left"),
        "right": _linker_o30i_hand("right"),
    },
)

UR7E_O30I_PROFILE = EmbodimentProfile(
    name="ur7e-o30i",
    operator_frame="robot_root",
    arms=_ur_arms(),
    hands={
        "left": _linker_o30i_hand("left"),
        "right": _linker_o30i_hand("right"),
    },
)

UR5E_LEFT_O30I_PROFILE = EmbodimentProfile(
    name="ur5e-left-o30i",
    operator_frame="robot_root",
    arms=_ur_arms(("left",)),
    hands={"left": _linker_o30i_hand("left")},
)

UR5E_RIGHT_O30I_PROFILE = EmbodimentProfile(
    name="ur5e-right-o30i",
    operator_frame="robot_root",
    arms=_ur_arms(("right",)),
    hands={"right": _linker_o30i_hand("right")},
)

PROFILES: dict[str, EmbodimentProfile] = {
    TIANJI_SHARPA_PROFILE.name: TIANJI_SHARPA_PROFILE,
    TIANJI_WUJI_PROFILE.name: TIANJI_WUJI_PROFILE,
    FRANKA_SHARPA_PROFILE.name: FRANKA_SHARPA_PROFILE,
    FRANKA_WUJI_PROFILE.name: FRANKA_WUJI_PROFILE,
    FRANKA_LSHARPA_RG20_PROFILE.name: FRANKA_LSHARPA_RG20_PROFILE,
    FRANKA_LEFT_PROFILE.name: FRANKA_LEFT_PROFILE,
    FRANKA_RIGHT_PROFILE.name: FRANKA_RIGHT_PROFILE,
    FRANKA_LEFT_WUJI_PROFILE.name: FRANKA_LEFT_WUJI_PROFILE,
    FRANKA_RIGHT_WUJI_PROFILE.name: FRANKA_RIGHT_WUJI_PROFILE,
    UR6_JOINT_PROFILE.name: UR6_JOINT_PROFILE,
    UR5E_O30I_PROFILE.name: UR5E_O30I_PROFILE,
    UR7E_O30I_PROFILE.name: UR7E_O30I_PROFILE,
    UR5E_LEFT_O30I_PROFILE.name: UR5E_LEFT_O30I_PROFILE,
    UR5E_RIGHT_O30I_PROFILE.name: UR5E_RIGHT_O30I_PROFILE,
}


def register_profile(profile: EmbodimentProfile) -> None:
    if not profile.name:
        raise ValueError("EmbodimentProfile.name must be non-empty")
    PROFILES[profile.name] = profile


def get_profile(name: str) -> EmbodimentProfile:
    if name not in PROFILES:
        supported = ", ".join(sorted(PROFILES))
        raise KeyError(f"Unknown embodiment profile {name!r}; supported: {supported}")
    return PROFILES[name]
