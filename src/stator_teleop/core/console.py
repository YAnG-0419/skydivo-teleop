"""Named, absolute radian targets for the Franka-Wuji station."""

from collections.abc import Mapping
from dataclasses import dataclass
import math

from .profiles import FRANKA_WUJI_PROFILE, WUJI_HAND2_JOINT_LIMITS

GROUPS = {
    **{arm.group: arm.joint_names for arm in FRANKA_WUJI_PROFILE.arms.values()},
    **{
        hand.group: hand.canonical_joints for hand in FRANKA_WUJI_PROFILE.hands.values()
    },
}
CAMERAS = ("cam_wrist_left", "cam_head", "cam_wrist_right")
type Limits = dict[str, tuple[float, float]]
type Positions = dict[str, float]

# Both FR3v2 arms from stator-workcell 4c9d48a, dual_fr3.urdf.xacro
# left_hand:=wuji right_hand:=wuji. The car gateway may omit Xacro bounds.
_FR3V2_RAD = (
    (-2.9007400166666666, 2.9007400166666666),
    (-1.8360900166666667, 1.8360900166666667),
    (-2.9007400166666666, 2.9007400166666666),
    (-3.077020016666667, -0.11693708333333333),
    (-2.87630335, 2.87630335),
    (0.43982265, 4.62163335),
    (-3.05083335, 3.05083335),
)
CAR_LIMITS: Limits = {
    joint: interval
    for group, names in GROUPS.items()
    for joint, interval in zip(
        names,
        _FR3V2_RAD if group.endswith("_arm") else WUJI_HAND2_JOINT_LIMITS,
        strict=True,
    )
}


def finite(value: object) -> bool:
    return (type(value) is float and math.isfinite(value)) or (
        type(value) is int and value.bit_length() <= 53
    )


@dataclass(frozen=True, slots=True)
class ControlPolicy:
    """Operator-approved per-station parameters. No defaults for connected motion."""

    robot_id: str
    max_step_rad: float
    duration_s: float
    max_age_s: float
    tolerance_rad: float

    def __post_init__(self) -> None:
        if not isinstance(self.robot_id, str) or not self.robot_id.strip():
            raise ValueError("Missing robot_id")
        for key in ("max_step_rad", "duration_s", "max_age_s", "tolerance_rad"):
            v = getattr(self, key)
            if not finite(v) or v <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if self.tolerance_rad >= self.max_step_rad:
            raise ValueError("tolerance_rad must be below max_step_rad")


def validate_state(positions: Mapping[str, float], limits: Limits) -> None:
    if positions.keys() != limits.keys():
        raise ValueError("Incomplete or unexpected joint feedback")
    for name, value in positions.items():
        lo, hi = limits[name]
        if not finite(value) or not lo <= value <= hi:
            raise ValueError(f"{name}: {value} rad outside [{lo}, {hi}]")


def resolve_targets(
    current: Positions, changes: Positions, limits: Limits, policy: ControlPolicy | None
) -> dict[str, Positions]:
    """Only touched groups are sent. All other axes in them follow measured feedback."""
    if (
        not isinstance(changes, dict)
        or not changes
        or not changes.keys() <= limits.keys()
    ):
        raise ValueError("Expected nonempty targets_rad keyed by known joint names")
    validate_state(current, limits)
    validate_state(current | changes, limits)
    if policy:
        for joint, value in changes.items():
            step = abs(value - current[joint])
            if step > policy.max_step_rad:
                raise ValueError(
                    f"{joint}: step {step:.6f} exceeds {policy.max_step_rad} rad"
                )
    return {
        group: {j: changes.get(j, current[j]) for j in names}
        for group, names in GROUPS.items()
        if not changes.keys().isdisjoint(names)
    }
