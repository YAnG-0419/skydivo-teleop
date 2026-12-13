"""In-process rev 3 gRPC E2E tests for LimX TRON2A + Wuji Hand 2 (`tron2a-wuji`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import threading
from typing import Any

import pytest

stator_server = pytest.importorskip("stator.server")

from stator.client import RobotClient  # noqa: E402
from stator.core.embodiment import (  # noqa: E402
    PROTOCOL_REVISION,
    EmbodimentSpec,
    JointSpec,
    MotionGroupSpec,
    RobotModel,
    SoftwareProvenance,
    StationIdentity,
)
from stator.core.geometry import Pose3D  # noqa: E402
from stator.server import (  # noqa: E402
    BackendGroupState,
    BackendObservation,
    ExecutionOutcome,
    PlannedMove,
    PlannedServo,
    StatorServer,
    StopOutcome,
)
from stator_teleop.cli import main as cli_main  # noqa: E402
from stator_teleop.core import (  # noqa: E402
    TRON2A_WUJI_PROFILE,
    WUJI_HAND2_JOINT_LIMITS,
    WUJI_UNPREFIXED_JOINTS,
    ArmMappingConfig,
    OneEuroConfig,
    SessionConfig,
    get_profile,
)
from stator_teleop.inputs import PicoArmInput, SyntheticSkeletonHandInput  # noqa: E402
from stator_teleop.session import TeleopSession  # noqa: E402
from stator_teleop.sink import StatorControlSink  # noqa: E402

_TRON2A_LEFT_ARM_JOINTS: tuple[str, ...] = (
    "proximal_pitch_L_Joint",
    "proximal_roll_L_Joint",
    "proximal_yaw_L_Joint",
    "elbow_L_Joint",
    "wrist_yaw_L_Joint",
    "wrist_pitch_L_Joint",
    "wrist_roll_L_Joint",
)

_TRON2A_RIGHT_ARM_JOINTS: tuple[str, ...] = (
    "proximal_pitch_R_Joint",
    "proximal_roll_R_Joint",
    "proximal_yaw_R_Joint",
    "elbow_R_Joint",
    "wrist_yaw_R_Joint",
    "wrist_pitch_R_Joint",
    "wrist_roll_R_Joint",
)


class _Tron2aWujiTestBackend:
    """In-memory rev 3 RobotBackend matching the 54-DOF `tron2a_wuji` wire contract."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.servo_commands: list[PlannedServo] = []
        self.stops: list[tuple[str, tuple[str, ...] | None]] = []
        self._left_pose = Pose3D("base_Link", 0.35, 0.22, 0.15, 0.0, 0.0, 0.0, 1.0)
        self._right_pose = Pose3D("base_Link", 0.35, -0.22, 0.15, 0.0, 0.0, 0.0, 1.0)
        self._left_arm_q = {j: 0.0 for j in _TRON2A_LEFT_ARM_JOINTS}
        self._right_arm_q = {j: 0.0 for j in _TRON2A_RIGHT_ARM_JOINTS}
        self._left_hand_q = {f"l_{j}": 0.0 for j in WUJI_UNPREFIXED_JOINTS}
        self._right_hand_q = {f"r_{j}": 0.0 for j in WUJI_UNPREFIXED_JOINTS}

    def describe(self) -> EmbodimentSpec:
        return EmbodimentSpec(
            protocol_revision=PROTOCOL_REVISION,
            station=StationIdentity(
                robot_type="tron2a_wuji",
                robot_id="tron2a-sim-01",
                site="hq",
                area="teleop_lab",
                cell="cell_02",
                station_id="st_tron2a_01",
                node_id="node_tron2a_01",
            ),
            provenance=SoftwareProvenance(
                spec_version="v3.0.0",
                release_id="rel-rev3",
                calibration_status="valid",
                use_sim_time=True,
            ),
            model=RobotModel(
                groups=(
                    MotionGroupSpec(
                        name="left_arm",
                        joints=tuple(
                            JointSpec(j, "rad") for j in _TRON2A_LEFT_ARM_JOINTS
                        ),
                        allowed_modes=("servo_pose", "joint_trajectory"),
                        base_frame="base_Link",
                        tip_frame="TCP_Link_L",
                        supported_spaces=("joint", "cartesian"),
                        capabilities=("servo_pose", "move_ptp"),
                    ),
                    MotionGroupSpec(
                        name="right_arm",
                        joints=tuple(
                            JointSpec(j, "rad") for j in _TRON2A_RIGHT_ARM_JOINTS
                        ),
                        allowed_modes=("servo_pose", "joint_trajectory"),
                        base_frame="base_Link",
                        tip_frame="TCP_Link_R",
                        supported_spaces=("joint", "cartesian"),
                        capabilities=("servo_pose", "move_ptp"),
                    ),
                    MotionGroupSpec(
                        name="left_hand",
                        joints=tuple(
                            JointSpec(f"l_{j}", "rad") for j in WUJI_UNPREFIXED_JOINTS
                        ),
                        allowed_modes=("servo_joint",),
                        supported_spaces=("joint",),
                        capabilities=("servo_joint",),
                    ),
                    MotionGroupSpec(
                        name="right_hand",
                        joints=tuple(
                            JointSpec(f"r_{j}", "rad") for j in WUJI_UNPREFIXED_JOINTS
                        ),
                        allowed_modes=("servo_joint",),
                        supported_spaces=("joint",),
                        capabilities=("servo_joint",),
                    ),
                ),
                sensors=(),
            ),
        )

    def observe(self) -> BackendObservation:
        with self._lock:
            return BackendObservation(
                groups={
                    "left_arm": BackendGroupState(
                        positions=dict(self._left_arm_q),
                        control_mode="servo_pose",
                        tcp_pose=self._left_pose,
                    ),
                    "right_arm": BackendGroupState(
                        positions=dict(self._right_arm_q),
                        control_mode="servo_pose",
                        tcp_pose=self._right_pose,
                    ),
                    "left_hand": BackendGroupState(
                        positions=dict(self._left_hand_q),
                        control_mode="servo_joint",
                    ),
                    "right_hand": BackendGroupState(
                        positions=dict(self._right_hand_q),
                        control_mode="servo_joint",
                    ),
                }
            )

    def get_image(self, sensor: str) -> Any:
        del sensor
        return None

    def execute_move(
        self,
        planned: PlannedMove,
        *,
        wait: bool = True,
        timeout_s: float | None = None,
    ) -> ExecutionOutcome:
        del planned, wait, timeout_s
        return ExecutionOutcome("succeeded")

    def execute_servo(self, planned: PlannedServo) -> ExecutionOutcome:
        with self._lock:
            self.servo_commands.append(planned)
        return ExecutionOutcome("succeeded")

    def set_control_mode(
        self,
        group: str,
        mode: str,
        *,
        verify_feedback: bool = True,
        timeout_s: float | None = None,
    ) -> ExecutionOutcome:
        del group, mode, verify_feedback, timeout_s
        return ExecutionOutcome("succeeded")

    def stop(self, level: str, groups: tuple[str, ...] | None = None) -> StopOutcome:
        with self._lock:
            self.stops.append((level, groups))
        return StopOutcome("true", "succeeded")


class _MockPicoSDK:
    """In-memory stand-in for xrobotoolkit_sdk."""

    def __init__(self) -> None:
        self.inited = False
        self.closed = False
        self.stamp_ns = 0
        self.headset_pose: list[float] | None = [0.0, 1.6, 0.0, 0.0, 0.0, 0.0, 1.0]
        self.left_pose: list[float] | None = [-0.2, 1.1, -0.3, 0.0, 0.0, 0.0, 1.0]
        self.right_pose: list[float] | None = [0.2, 1.1, -0.3, 0.0, 0.0, 0.0, 1.0]
        self.left_grip: float = 0.0
        self.right_grip: float = 0.0
        self.a_button: bool = False
        self.b_button: bool = False

    def init(self) -> None:
        self.inited = True

    def close(self) -> None:
        self.closed = True

    def get_time_stamp_ns(self) -> int:
        return self.stamp_ns

    def get_headset_pose(self) -> list[float] | None:
        return self.headset_pose

    def get_left_controller_pose(self) -> list[float] | None:
        return self.left_pose

    def get_right_controller_pose(self) -> list[float] | None:
        return self.right_pose

    def get_left_grip(self) -> float:
        return self.left_grip

    def get_right_grip(self) -> float:
        return self.right_grip

    def get_A_button(self) -> bool:
        return self.a_button

    def get_B_button(self) -> bool:
        return self.b_button


def _targets_by_group(servo_commands: list[PlannedServo]) -> dict[str, list[Any]]:
    by_group: dict[str, list[Any]] = {}
    for cmd in servo_commands:
        if cmd.setpoint is None:
            continue
        for target in cmd.setpoint.targets:
            by_group.setdefault(target.group, []).append(target)
    return by_group


def test_tron2a_wuji_check_station_rev3(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify check-station --profile tron2a-wuji against a 54-DOF rev 3 StatorServer."""
    backend = _Tron2aWujiTestBackend()
    total_dof = sum(len(grp.joints) for grp in backend.describe().model.groups)
    assert (
        total_dof == 54
    )  # 7L arm + 7R arm + 20L Wuji + 20R Wuji (2-DOF head fixed in Phase 1)

    server = StatorServer(backend, acquisition_dir=tmp_path / "runs")
    with server.serve_in_background("127.0.0.1:0") as host:
        for profile_arg in ("tron2a-wuji", "tron2a_wuji", "auto"):
            rc = cli_main(
                [
                    "check-station",
                    "--target",
                    host,
                    "--profile",
                    profile_arg,
                ]
            )
            assert rc == 0
            report = json.loads(capsys.readouterr().out)
            assert report["ok"] is True
            assert report["profile"] == "tron2a-wuji"
            assert report["protocol_revision"] == PROTOCOL_REVISION
            assert report["robot_type"] == "tron2a_wuji"
            assert report["issues"] == []

            for side, tip in (("left", "TCP_Link_L"), ("right", "TCP_Link_R")):
                arm_info = report["arms"][f"{side}_arm"]
                assert arm_info["exists"] is True
                assert arm_info["control_space"] == "cartesian"
                assert arm_info["supports_servo_pose"] is True
                assert arm_info["base_frame"] == "base_Link"
                assert arm_info["tip_frame"] == tip
                assert arm_info["dof"] == 7

                hand_info = report["hands"][f"{side}_hand"]
                assert hand_info["exists"] is True
                assert hand_info["supports_servo_joint"] is True
                assert hand_info["dof"] == 20


def test_tron2a_wuji_dynamic_describe_auto_profile_e2e(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Prove dynamic Describe() (--profile auto) matches tron2a-wuji and drives rev 3 servo."""
    assert get_profile("tron2a_wuji") is TRON2A_WUJI_PROFILE

    backend = _Tron2aWujiTestBackend()
    server = StatorServer(backend, acquisition_dir=tmp_path / "runs")

    with server.serve_in_background("127.0.0.1:0") as host:
        with StatorControlSink(
            target=host,
            client_id="tron2a_describe_probe",
            time_sync_enabled=False,
        ) as sink:
            dyn = sink.describe_profile()

        assert dyn.name == "tron2a-wuji"
        assert dyn.operator_frame == "base_Link"
        assert dyn.arm_groups() == ("left_arm", "right_arm")
        assert dyn.hand_groups() == ("left_hand", "right_hand")
        assert dyn.arms["left"].control_space == "cartesian"
        assert dyn.arms["left"].base_frame == "base_Link"
        assert dyn.arms["left"].tip_frame == "TCP_Link_L"
        assert dyn.arms["left"].joint_names == _TRON2A_LEFT_ARM_JOINTS
        assert dyn.arms["right"].control_space == "cartesian"
        assert dyn.arms["right"].base_frame == "base_Link"
        assert dyn.arms["right"].tip_frame == "TCP_Link_R"
        assert dyn.arms["right"].joint_names == _TRON2A_RIGHT_ARM_JOINTS
        for side, prefix in (("left", "l"), ("right", "r")):
            hand = dyn.hands[side]
            assert hand.hand_model == "wuji"
            assert hand.unit == "rad"
            assert hand.canonical_joints == tuple(
                f"{prefix}_{j}" for j in WUJI_UNPREFIXED_JOINTS
            )
            assert hand.joint_limits == WUJI_HAND2_JOINT_LIMITS

        # Drive live CLI run with --profile auto end-to-end against StatorServer.
        rc = cli_main(
            [
                "run",
                "--target",
                host,
                "--profile",
                "auto",
                "--arm-input",
                "synthetic",
                "--hand-input",
                "synthetic-skeleton",
                "--no-tui",
                "--max-ticks",
                "4",
                "--rate-hz",
                "100",
            ]
        )
        assert rc == 0
        stats = json.loads(capsys.readouterr().out)
        assert stats["ticks"] == 4

        by_group = _targets_by_group(backend.servo_commands)
        for arm_grp in ("left_arm", "right_arm"):
            assert len(by_group[arm_grp]) >= 2
            assert all(
                tgt.pose is not None and tgt.pose.frame_id == "base_Link"
                for tgt in by_group[arm_grp]
            )
        for hand_grp in ("left_hand", "right_hand"):
            assert len(by_group[hand_grp]) >= 2
            for tgt in by_group[hand_grp]:
                assert tgt.joints is not None
                assert len(tgt.joints.positions) == 20
                for q, (lo, hi) in zip(
                    tgt.joints.positions, WUJI_HAND2_JOINT_LIMITS, strict=True
                ):
                    assert math.isfinite(q)
                    assert lo - 1e-9 <= q <= hi + 1e-9

        with RobotClient(host, client_id="verifier", acquire_lease=False) as check:
            assert check.inspect().active_leases == {}


def test_tron2a_wuji_pico_heading_and_wuji_skeleton_rev3_e2e(tmp_path: Path) -> None:
    """Live rev 3 E2E: PicoArmInput (heading cal + grip) + wuji-skeleton -> StatorServer."""
    backend = _Tron2aWujiTestBackend()
    server = StatorServer(backend, acquisition_dir=tmp_path / "runs")

    sdk = _MockPicoSDK()
    # Operator faces +90 deg yaw (+Y in uncalibrated REP-103 => OpenXR qy=+sin(pi/4)).
    sin45 = math.sin(math.pi / 4.0)
    cos45 = math.cos(math.pi / 4.0)
    sdk.headset_pose = [0.0, 1.6, 0.0, 0.0, sin45, 0.0, cos45]

    arm_input = PicoArmInput(
        sdk=sdk,
        sides=("left", "right"),
        operator_frame=TRON2A_WUJI_PROFILE.operator_frame,
        calibrate_heading=True,
    )
    hand_input = SyntheticSkeletonHandInput(
        sides=("left", "right"),
        max_curl=0.85,
        period_s=2.0,
    )

    with server.serve_in_background("127.0.0.1:0") as host:
        sink = StatorControlSink(
            target=host,
            client_id="tron2a_teleop_e2e",
            lease_s=15.0,
        )
        session = TeleopSession(
            TRON2A_WUJI_PROFILE,
            SessionConfig(
                target=host,
                client_id="tron2a_teleop_e2e",
                rate_hz=50.0,
                require_grip=True,
                arm_mapping=ArmMappingConfig(
                    operator_frame=TRON2A_WUJI_PROFILE.operator_frame,
                    position_scale=1.0,
                    one_euro=OneEuroConfig(min_cutoff=2.5, beta=0.7, d_cutoff=1.0),
                ),
                hand_retargeter="auto",  # auto-resolves to wuji-skeleton
                hand_retargeter_config={"lp_alpha": 0.6},
            ),
            sink,
            arm_input=arm_input,
            hand_input=hand_input,
        )
        session.start()
        try:
            t = 1.0
            tick_ns = 1_000_000_000

            def _advance(dt_s: float = 0.02) -> Any:
                nonlocal t, tick_ns
                t += dt_s
                tick_ns += int(dt_s * 1e9)
                sdk.stamp_ns = tick_ns
                return session.step(t)

            # 1. Before heading calibration: even with grips pressed, no arm ServoPose is emitted.
            sdk.left_grip = 0.9
            sdk.right_grip = 0.9
            _advance()
            assert arm_input.heading_ready is False
            by_group_pre = _targets_by_group(backend.servo_commands)
            assert "left_arm" not in by_group_pre
            assert "right_arm" not in by_group_pre

            # 2. Release grips, press right A to capture headset yaw, release A -> heading ready.
            sdk.left_grip = 0.0
            sdk.right_grip = 0.0
            _advance()  # neutral baseline frame for heading state machine
            sdk.a_button = True
            _advance()  # rising edge captures yaw
            assert arm_input.heading_ready is False
            sdk.a_button = False
            _advance()  # release A completes calibration (also arms grip hysteresis at 0.0)
            assert arm_input.heading_ready is True

            # 3. Engage both grips -> arms anchor to observed base_Link TCP poses.
            sdk.left_grip = 0.95
            sdk.right_grip = 0.95
            cmd_anchor = _advance()
            assert cmd_anchor is not None
            assert set(cmd_anchor.arm_poses) == {"left_arm", "right_arm"}
            assert cmd_anchor.arm_poses["left_arm"].frame_id == "base_Link"
            assert cmd_anchor.arm_poses["right_arm"].frame_id == "base_Link"

            # 4. Move controllers forward along operator's calibrated heading
            #    (operator faces +90 deg yaw => OpenXR -X maps to REP-103 +Y, rotated -90 deg -> +X in base_Link).
            for step_idx in range(1, 5):
                delta = 0.015 * step_idx
                sdk.left_pose = [-0.2 - delta, 1.1, -0.3, 0.0, 0.0, 0.0, 1.0]
                sdk.right_pose = [0.2 - delta, 1.1, -0.3, 0.0, 0.0, 0.0, 1.0]
                cmd_move = _advance()
                assert cmd_move is not None
                assert set(cmd_move.arm_poses) == {"left_arm", "right_arm"}
                assert set(cmd_move.hand_joints) == {"left_hand", "right_hand"}

            # Verify server received real base_Link ServoPose moving in +X and 20-DOF Wuji ServoJoint within limits.
            by_group_engaged = _targets_by_group(backend.servo_commands)
            assert len(by_group_engaged["left_arm"]) >= 5
            assert len(by_group_engaged["right_arm"]) >= 5
            for grp in ("left_arm", "right_arm"):
                poses = [tgt.pose for tgt in by_group_engaged[grp]]
                assert all(p is not None and p.frame_id == "base_Link" for p in poses)
                # Heading calibration maps OpenXR -X motion into positive +X in base_Link.
                assert poses[-1].x > poses[0].x + 0.02
                assert abs(poses[-1].y - poses[0].y) < 1e-3

            for hand_grp in ("left_hand", "right_hand"):
                hand_targets = by_group_engaged[hand_grp]
                assert len(hand_targets) >= 5
                for tgt in hand_targets:
                    assert tgt.joints is not None
                    positions = tgt.joints.positions
                    assert len(positions) == 20
                    for q, (lo, hi) in zip(
                        positions, WUJI_HAND2_JOINT_LIMITS, strict=True
                    ):
                        assert math.isfinite(q)
                        assert lo - 1e-9 <= q <= hi + 1e-9

            # 5. Release left grip -> left_arm clutches while right_arm keeps servoing.
            pre_release_count = len(backend.servo_commands)
            sdk.left_grip = 0.0
            sdk.right_grip = 0.95
            sdk.right_pose = [0.2 - 0.08, 1.1, -0.3, 0.0, 0.0, 0.0, 1.0]
            cmd_right_only = _advance()
            assert cmd_right_only is not None
            assert "left_arm" not in cmd_right_only.arm_poses
            assert "right_arm" in cmd_right_only.arm_poses

            new_cmds = backend.servo_commands[pre_release_count:]
            by_group_after_left_release = _targets_by_group(new_cmds)
            assert "left_arm" not in by_group_after_left_release
            assert "right_arm" in by_group_after_left_release

            # 6. Release right grip as well -> no arm ServoPose emitted.
            pre_both_release_count = len(backend.servo_commands)
            sdk.right_grip = 0.0
            cmd_disengaged = _advance()
            if cmd_disengaged is not None:
                assert cmd_disengaged.arm_poses == {}
            by_group_after_both_release = _targets_by_group(
                backend.servo_commands[pre_both_release_count:]
            )
            assert "left_arm" not in by_group_after_both_release
            assert "right_arm" not in by_group_after_both_release
        finally:
            session.close()

        # Verify leases are cleanly released on close.
        with RobotClient(host, client_id="verifier", acquire_lease=False) as check:
            assert check.inspect().active_leases == {}
