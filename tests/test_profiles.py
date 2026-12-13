from __future__ import annotations

from collections.abc import Mapping, Sequence
import importlib
import json
from pathlib import Path
from typing import Any

import pytest

from stator_teleop.cli import main as cli_main
from stator_teleop.core import (
    FRANKA_LEFT_PROFILE,
    FRANKA_LEFT_WUJI_PROFILE,
    FRANKA_LSHARPA_RG20_PROFILE,
    FRANKA_RIGHT_PROFILE,
    FRANKA_RIGHT_WUJI_PROFILE,
    FRANKA_SHARPA_PROFILE,
    FRANKA_WUJI_PROFILE,
    PROFILES,
    TIANJI_SHARPA_PROFILE,
    TIANJI_WUJI_PROFILE,
    TRON2A_WUJI_PROFILE,
    UR6_JOINT_PROFILE,
    WUJI_HAND2_JOINT_LIMITS,
    WUJI_UNPREFIXED_JOINTS,
    AcquireMode,
    ArmControlSpace,
    ArmSide,
    EpisodeOutcome,
    JointArmMappingConfig,
    RobotStateSnapshot,
    SessionConfig,
    TeleopCommand,
    get_profile,
)
from stator_teleop.inputs import (
    GelloArmInput,
    PicoArmInput,
    SyntheticArmInput,
    SyntheticSkeletonHandInput,
    create_arm_input,
    franka7_gello_config,
    save_gello_yaml,
)
from stator_teleop.inputs.gello import (
    FRANKA7_START_JOINTS_DUO_LEFT,
    FRANKA7_START_JOINTS_DUO_RIGHT,
    FRANKA7_START_JOINTS_SINGLE,
)
from stator_teleop.session import TeleopSession

cli_main_module = importlib.import_module("stator_teleop.cli.main")


class _FakeJointHandSink:
    def __init__(self, arm_positions: Mapping[str, tuple[float, ...]]) -> None:
        self._arm_positions = dict(arm_positions)
        self.servo_starts: list[tuple[str, ...]] = []
        self.sent_commands: list[TeleopCommand] = []
        self.closed = False

    def connect(self) -> None:
        return None

    def check_capabilities(
        self,
        arm_groups: Sequence[str],
        hand_groups: Sequence[str],
        *,
        arm_spaces: Mapping[str, ArmControlSpace] | None = None,
    ) -> dict[str, Any]:
        return {
            "ok": True,
            "robot_type": "franka_single",
            "robot_id": "sim_single",
            "arms": {g: {"ok": True} for g in arm_groups},
            "hands": {g: {"ok": True} for g in hand_groups},
            "recorder_available": False,
            "issues": [],
        }

    def acquire_lease(
        self,
        *,
        resource: str = "body",
        mode: AcquireMode = "exclusive",
        stop_on_takeover: bool = True,
    ) -> int:
        del resource, mode, stop_on_takeover
        return 1

    def release_lease(self, *, resource: str = "body") -> None:
        del resource
        return None

    def observe(
        self, arm_groups: Sequence[str], hand_groups: Sequence[str]
    ) -> RobotStateSnapshot:
        return RobotStateSnapshot(
            arm_poses={},
            arm_joints={
                g: self._arm_positions[g]
                for g in arm_groups
                if g in self._arm_positions
            },
            hand_positions={},
            stamp_s=1.0,
        )

    def start_servo(self, groups: Sequence[str], *, ttl_s: float) -> None:
        self.servo_starts.append(tuple(groups))

    def send_servo(self, command: TeleopCommand) -> None:
        self.sent_commands.append(command)

    def stop(
        self, level: str = "controlled_stop", groups: Sequence[str] | None = None
    ) -> None:
        return None

    def start_recording(
        self,
        *,
        run_id: str | None = None,
        collection_mode: str = "teleop",
        tags: Mapping[str, str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        traceparent: str | None = None,
        **_extra: Any,
    ) -> dict[str, Any]:
        del collection_mode, tags, metadata, traceparent, _extra
        return {"run_id": run_id or "run_001", "status": "recording"}

    def mark_recording(
        self,
        kind: str,
        payload: Mapping[str, Any] | None = None,
        *,
        expected_run_id: str | None = None,
    ) -> dict[str, Any]:
        del kind, payload, expected_run_id
        return {"ok": True}

    def stop_recording(
        self,
        *,
        outcome: EpisodeOutcome | None = None,
        outcome_reason: str | None = None,
        tags_update: Mapping[str, str] | None = None,
        metadata_update: Mapping[str, Any] | None = None,
        expected_run_id: str | None = None,
        **_extra: Any,
    ) -> dict[str, Any]:
        del outcome_reason, tags_update, metadata_update, expected_run_id, _extra
        return {"status": "stopped", "outcome": outcome}

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize(
    ("name", "expected_profile", "side", "has_wuji"),
    [
        ("franka-left", FRANKA_LEFT_PROFILE, "left", False),
        ("franka-right", FRANKA_RIGHT_PROFILE, "right", False),
        ("franka-left-wuji", FRANKA_LEFT_WUJI_PROFILE, "left", True),
        ("franka-right-wuji", FRANKA_RIGHT_WUJI_PROFILE, "right", True),
    ],
)
def test_single_arm_franka_profiles_registered_and_well_formed(
    name: str,
    expected_profile: Any,
    side: ArmSide,
    has_wuji: bool,
) -> None:
    profile = get_profile(name)
    assert profile is expected_profile
    assert name in PROFILES
    assert profile.operator_frame == "robot_root"

    assert list(profile.arms) == [side]
    arm = profile.arms[side]
    assert arm.side == side
    assert arm.group == f"{side}_arm"
    assert arm.base_frame == "robot_root"
    assert arm.tip_frame == f"{side}_fr3v2_link8"
    assert arm.control_space == "joint"
    assert arm.joint_names == tuple(f"{side}_fr3v2_joint{i}" for i in range(1, 8))
    assert profile.arm_groups() == (f"{side}_arm",)

    if has_wuji:
        short = "l" if side == "left" else "r"
        assert list(profile.hands) == [side]
        hand = profile.hands[side]
        assert hand.side == side
        assert hand.group == f"{side}_hand"
        assert hand.hand_model == "wuji"
        assert hand.unit == "rad"
        assert hand.canonical_joints == tuple(
            f"{short}_{j}" for j in WUJI_UNPREFIXED_JOINTS
        )
        assert len(hand.canonical_joints) == 20
        assert hand.joint_limits == WUJI_HAND2_JOINT_LIMITS
        assert profile.hand_groups() == (f"{side}_hand",)
        assert profile.all_groups() == (f"{side}_arm", f"{side}_hand")
    else:
        assert dict(profile.hands) == {}
        assert profile.hand_groups() == ()
        assert profile.all_groups() == (f"{side}_arm",)


def test_existing_dual_arm_profiles_unchanged_and_list_profiles_cli(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert get_profile("tianji-sharpa") is TIANJI_SHARPA_PROFILE
    assert get_profile("tianji-wuji") is TIANJI_WUJI_PROFILE
    assert get_profile("tron2a-wuji") is TRON2A_WUJI_PROFILE
    assert get_profile("franka-sharpa") is FRANKA_SHARPA_PROFILE
    assert get_profile("franka-wuji") is FRANKA_WUJI_PROFILE
    assert get_profile("franka-lsharpa-rg20") is FRANKA_LSHARPA_RG20_PROFILE
    assert get_profile("ur6-joint") is UR6_JOINT_PROFILE

    assert set(FRANKA_WUJI_PROFILE.arms) == {"left", "right"}
    assert set(FRANKA_WUJI_PROFILE.hands) == {"left", "right"}

    rc = cli_main(["list-profiles"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    names = {entry["name"] for entry in payload}
    assert {
        "tianji-sharpa",
        "tianji-wuji",
        "tron2a-wuji",
        "franka-left",
        "franka-right",
        "franka-left-wuji",
        "franka-right-wuji",
        "franka-wuji",
    }.issubset(names)


def test_tianji_wuji_profile_and_wuji_hand2_urdf_limits() -> None:
    profile = get_profile("tianji-wuji")
    assert profile is TIANJI_WUJI_PROFILE
    assert profile.operator_frame == "torso"
    assert profile.arm_groups() == ("left_arm", "right_arm")
    assert profile.hand_groups() == ("left_hand", "right_hand")
    assert profile.all_groups() == ("left_arm", "right_arm", "left_hand", "right_hand")

    for side, expected_tip in (("left", "TCP_Link_L"), ("right", "TCP_Link_R")):
        arm = profile.arms[side]
        assert arm.side == side
        assert arm.group == f"{side}_arm"
        assert arm.base_frame == "torso"
        assert arm.tip_frame == expected_tip
        assert arm.control_space == "cartesian"

        hand = profile.hands[side]
        short = "l" if side == "left" else "r"
        assert hand.side == side
        assert hand.group == f"{side}_hand"
        assert hand.hand_model == "wuji"
        assert hand.unit == "rad"
        assert hand.canonical_joints == tuple(
            f"{short}_{j}" for j in WUJI_UNPREFIXED_JOINTS
        )
        assert len(hand.joint_limits) == 20
        assert hand.joint_limits == WUJI_HAND2_JOINT_LIMITS

    # Verify exact Wuji Hand 2 URDF bounds on thumb and four fingers.
    assert WUJI_HAND2_JOINT_LIMITS[:4] == (
        (-1.187, 1.291),
        (-1.484, 0.698),
        (-1.047, 1.570),
        (-1.047, 1.570),
    )
    for finger_idx in range(4):
        base = 4 + finger_idx * 4
        assert WUJI_HAND2_JOINT_LIMITS[base : base + 4] == (
            (-1.047, 1.570),
            (-0.698, 0.698),
            (-1.047, 2.094),
            (-1.047, 1.570),
        )


def test_tron2a_wuji_profile_and_list_profiles_cli(
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile = get_profile("tron2a-wuji")
    assert profile is TRON2A_WUJI_PROFILE
    assert "tron2a-wuji" in PROFILES
    assert profile.operator_frame == "base_Link"
    assert profile.arm_groups() == ("left_arm", "right_arm")
    assert profile.hand_groups() == ("left_hand", "right_hand")
    assert profile.all_groups() == ("left_arm", "right_arm", "left_hand", "right_hand")
    # 2-DOF head is held fixed in Phase 1 (head teleop is deferred).
    assert "head" not in profile.all_groups()

    for side, expected_tip in (("left", "TCP_Link_L"), ("right", "TCP_Link_R")):
        arm = profile.arms[side]
        assert arm.side == side
        assert arm.group == f"{side}_arm"
        assert arm.base_frame == "base_Link"
        assert arm.tip_frame == expected_tip
        assert arm.control_space == "cartesian"

        hand = profile.hands[side]
        short = "l" if side == "left" else "r"
        assert hand.side == side
        assert hand.group == f"{side}_hand"
        assert hand.hand_model == "wuji"
        assert hand.unit == "rad"
        assert hand.canonical_joints == tuple(
            f"{short}_{j}" for j in WUJI_UNPREFIXED_JOINTS
        )
        assert len(hand.canonical_joints) == 20
        assert hand.joint_limits == WUJI_HAND2_JOINT_LIMITS

    rc = cli_main(["list-profiles"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    entry = next(item for item in payload if item["name"] == "tron2a-wuji")
    assert entry == {
        "name": "tron2a-wuji",
        "operator_frame": "base_Link",
        "arms": {
            "left": {
                "group": "left_arm",
                "base_frame": "base_Link",
                "tip_frame": "TCP_Link_L",
                "control_space": "cartesian",
            },
            "right": {
                "group": "right_arm",
                "base_frame": "base_Link",
                "tip_frame": "TCP_Link_R",
                "control_space": "cartesian",
            },
        },
        "hands": {
            "left": {
                "group": "left_hand",
                "hand_model": "wuji",
                "unit": "rad",
                "dof": 20,
            },
            "right": {
                "group": "right_hand",
                "hand_model": "wuji",
                "unit": "rad",
                "dof": 20,
            },
        },
    }


def test_cli_wires_tron2a_operator_frame_to_pico_and_synthetic_arm_inputs(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from stator_teleop.cli import cmd_run as cli_cmd_run_module

    captured: dict[str, Any] = {}
    factory_kwargs: dict[str, dict[str, Any]] = {}
    real_create_arm_input = cli_cmd_run_module.create_arm_input

    def _recording_create_arm_input(name: str, **kwargs: Any) -> Any:
        factory_kwargs[name] = dict(kwargs)
        return real_create_arm_input(name, **kwargs)

    class _CapturingSession:
        def __init__(
            self,
            profile: Any,
            config: SessionConfig,
            sink: Any,
            **kwargs: Any,
        ) -> None:
            captured["profile"] = profile
            captured["config"] = config
            captured["arm_input"] = kwargs.get("arm_input")

        def run(self, **kwargs: Any) -> Any:
            from stator_teleop.session.session import SessionStats

            return SessionStats(ticks=1)

    monkeypatch.setattr(cli_main_module, "TeleopSession", _CapturingSession)
    monkeypatch.setattr(
        cli_cmd_run_module, "create_arm_input", _recording_create_arm_input
    )

    rc_pico = cli_main(
        [
            "run",
            "--profile",
            "tron2a-wuji",
            "--arm-input",
            "pico",
            "--pico-calibrate-heading",
            "--no-tui",
            "--max-ticks",
            "1",
        ]
    )
    assert rc_pico == 0
    capsys.readouterr()
    assert captured["profile"] is TRON2A_WUJI_PROFILE
    assert captured["config"].arm_mapping.operator_frame == "base_Link"
    pico_in = captured["arm_input"]
    assert isinstance(pico_in, PicoArmInput)
    assert factory_kwargs["pico"]["operator_frame"] == "base_Link"
    assert factory_kwargs["pico"]["sides"] == ("left", "right")
    assert pico_in.heading_ready is False

    rc_syn = cli_main(
        [
            "run",
            "--profile",
            "tron2a-wuji",
            "--arm-input",
            "synthetic",
            "--no-tui",
            "--max-ticks",
            "1",
        ]
    )
    assert rc_syn == 0
    capsys.readouterr()
    assert captured["config"].arm_mapping.operator_frame == "base_Link"
    syn_in = captured["arm_input"]
    assert isinstance(syn_in, SyntheticArmInput)
    syn_in.start()
    try:
        samples = syn_in.poll(1.0)
    finally:
        syn_in.close()
    assert set(samples) == {"left", "right"}
    assert samples["left"].pose.frame_id == "base_Link"
    assert samples["right"].pose.frame_id == "base_Link"


@pytest.mark.parametrize(
    ("profile_name", "side"),
    [
        ("franka-left-wuji", "left"),
        ("franka-right-wuji", "right"),
    ],
)
def test_teleop_session_single_arm_and_single_hand_operation(
    profile_name: str,
    side: ArmSide,
) -> None:
    profile = get_profile(profile_name)
    arm_group = f"{side}_arm"
    hand_group = f"{side}_hand"
    absent_side: ArmSide = "right" if side == "left" else "left"

    arm_input = create_arm_input("synthetic-joint", profile=profile)
    assert arm_input is not None
    hand_input = SyntheticSkeletonHandInput(sides=(side,))
    sink = _FakeJointHandSink(arm_positions={arm_group: FRANKA7_START_JOINTS_SINGLE})

    config = SessionConfig(
        rate_hz=50.0,
        joint_arm_mapping=JointArmMappingConfig(
            start_align_tol_rad=0.5,
            one_euro=None,
        ),
        hand_retargeter_config={"lp_alpha": 0.5},
    )

    session = TeleopSession(
        profile,
        config,
        sink,
        arm_input=arm_input,
        hand_input=hand_input,
    )
    try:
        session.start()
        assert sink.servo_starts == [(arm_group, hand_group)]
        for idx in range(5):
            session.step(now_s=1.0 + idx * 0.02)
    finally:
        session.close()

    assert sink.sent_commands
    for cmd in sink.sent_commands:
        assert set(cmd.arm_joints) == {arm_group}
        assert len(cmd.arm_joints[arm_group]) == 7
        assert set(cmd.hand_joints) == {hand_group}
        assert len(cmd.hand_joints[hand_group]) == 20
        assert f"{absent_side}_arm" not in cmd.arm_joints
        assert f"{absent_side}_hand" not in cmd.hand_joints


def test_default_gello_franka_is_side_aware() -> None:
    # Single left arm (by profile name and EmbodimentProfile)
    left_arm = create_arm_input("gello-franka", profile="franka-left-wuji")
    assert isinstance(left_arm, GelloArmInput)
    assert list(left_arm.arm_configs) == ["left"]
    assert left_arm.arm_configs["left"].port == "/dev/ttyUSB0"
    assert left_arm.arm_configs["left"].start_joints == FRANKA7_START_JOINTS_SINGLE

    # Single right arm defaults to /dev/ttyUSB0 and single start pose
    right_arm = create_arm_input("gello-franka", profile=FRANKA_RIGHT_WUJI_PROFILE)
    assert isinstance(right_arm, GelloArmInput)
    assert list(right_arm.arm_configs) == ["right"]
    assert right_arm.arm_configs["right"].port == "/dev/ttyUSB0"
    assert right_arm.arm_configs["right"].start_joints == FRANKA7_START_JOINTS_SINGLE

    # Single right arm respects explicit right_port override
    right_custom = create_arm_input(
        "gello-franka",
        profile="franka-right",
        right_port="/dev/ttyUSB9",
    )
    assert isinstance(right_custom, GelloArmInput)
    assert right_custom.arm_configs["right"].port == "/dev/ttyUSB9"

    # Explicit sides override works even with dual profile
    sides_override = create_arm_input(
        "gello-franka",
        profile="franka-wuji",
        sides=("right",),
    )
    assert isinstance(sides_override, GelloArmInput)
    assert list(sides_override.arm_configs) == ["right"]
    assert sides_override.arm_configs["right"].port == "/dev/ttyUSB0"
    assert (
        sides_override.arm_configs["right"].start_joints == FRANKA7_START_JOINTS_SINGLE
    )

    # Dual arm (profile omitted or dual-arm profile)
    for dual in (
        create_arm_input("gello-franka"),
        create_arm_input("gello-franka", profile="franka-wuji"),
    ):
        assert isinstance(dual, GelloArmInput)
        assert list(dual.arm_configs) == ["left", "right"]
        assert dual.arm_configs["left"].port == "/dev/ttyUSB0"
        assert dual.arm_configs["right"].port == "/dev/ttyUSB1"
        assert dual.arm_configs["left"].start_joints == FRANKA7_START_JOINTS_DUO_LEFT
        assert dual.arm_configs["right"].start_joints == FRANKA7_START_JOINTS_DUO_RIGHT

    with pytest.raises(ValueError, match="sides"):
        create_arm_input("gello-franka", sides=())


def test_cli_build_arm_input_passes_profile_for_gello_franka_and_preserves_yaml_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class _CapturingSession:
        def __init__(
            self,
            profile: Any,
            config: SessionConfig,
            sink: Any,
            **kwargs: Any,
        ) -> None:
            captured["profile"] = profile
            captured["arm_input"] = kwargs.get("arm_input")

        def run(self, **kwargs: Any) -> Any:
            from stator_teleop.session.session import SessionStats

            return SessionStats(ticks=1)

    monkeypatch.setattr(cli_main_module, "TeleopSession", _CapturingSession)

    rc = cli_main(
        [
            "run",
            "--profile",
            "franka-right-wuji",
            "--arm-input",
            "gello-franka",
            "--no-tui",
            "--max-ticks",
            "1",
        ]
    )
    assert rc == 0
    arm_input = captured["arm_input"]
    assert isinstance(arm_input, GelloArmInput)
    assert list(arm_input.arm_configs) == ["right"]
    assert arm_input.arm_configs["right"].port == "/dev/ttyUSB0"
    assert arm_input.arm_configs["right"].start_joints == FRANKA7_START_JOINTS_SINGLE

    # Explicit --gello-config works cleanly for both gello and gello-franka.
    yaml_path = tmp_path / "single_left_gello.yaml"
    save_gello_yaml(
        yaml_path,
        (franka7_gello_config("left", port="/dev/ttyUSB4"),),
    )
    for kind in ("gello", "gello-franka"):
        rc_yaml = cli_main(
            [
                "run",
                "--profile",
                "franka-left-wuji",
                "--arm-input",
                kind,
                "--gello-config",
                str(yaml_path),
                "--no-tui",
                "--max-ticks",
                "1",
            ]
        )
        assert rc_yaml == 0
        yaml_arm = captured["arm_input"]
        assert isinstance(yaml_arm, GelloArmInput)
        assert list(yaml_arm.arm_configs) == ["left"]
        assert yaml_arm.arm_configs["left"].port == "/dev/ttyUSB4"


_EXPECTED_HAND_MODEL_SPEC: dict[str, tuple[int, str]] = {
    "sharpa": (22, "rad"),
    "wuji": (20, "rad"),
    "linker_g20": (16, "normalized"),
    "linker_o30i": (20, "normalized"),
    "dm_gripper": (1, "rad"),
}


@pytest.mark.parametrize("profile", list(PROFILES.values()), ids=list(PROFILES))
def test_builtin_profile_invariants(profile: Any) -> None:
    """M07: Every built-in EmbodimentProfile satisfies structural and DOF/unit invariants."""
    assert profile.name in PROFILES
    assert PROFILES[profile.name] is profile

    all_groups = profile.all_groups()
    assert len(all_groups) == len(set(all_groups)), (
        f"Duplicate motion group names in profile {profile.name!r}: {all_groups}"
    )

    for key, arm in profile.arms.items():
        assert arm.side == key
        if arm.control_space == "joint":
            assert len(arm.joint_names) > 0
            assert len(arm.joint_names) == len(set(arm.joint_names))
            if arm.joint_limits:
                assert len(arm.joint_limits) == len(arm.joint_names)
                assert all(lo <= hi for lo, hi in arm.joint_limits)

    for key, hand in profile.hands.items():
        assert hand.side == key
        assert len(hand.canonical_joints) == len(set(hand.canonical_joints))
        assert len(hand.home_positions) == len(hand.canonical_joints)
        if hand.joint_limits:
            assert len(hand.joint_limits) == len(hand.canonical_joints)
            assert all(lo <= hi for lo, hi in hand.joint_limits)
        assert hand.hand_model in _EXPECTED_HAND_MODEL_SPEC
        expected_dof, expected_unit = _EXPECTED_HAND_MODEL_SPEC[hand.hand_model]
        assert len(hand.canonical_joints) == expected_dof
        assert hand.unit == expected_unit
