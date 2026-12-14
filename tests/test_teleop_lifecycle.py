"""Upstream teleop lifecycle tests: hands_follow_arms, pedal B PackML Hold, Hold-to-Home, CLI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import importlib
from pathlib import Path
from typing import Any

import pytest

from stator_teleop.core import (
    TIANJI_SHARPA_PROFILE,
    ArmControlSpace,
    ArmInputSample,
    ArmMappingConfig,
    ArmSide,
    HandGroupProfile,
    HandInputFrame,
    HandInputSample,
    Pose,
    RobotStateSnapshot,
    SessionConfig,
    TeleopCommand,
    TriggerEvent,
    TriggerKind,
)
from stator_teleop.inputs import (
    COLLEAGUE_PEDAL_KEYCODE_MAP,
    PicoArmInput,
    PicoTriggerSource,
    UsbPedalTriggerSource,
)
from stator_teleop.session import HoldToHomeController, TeleopSession


class _QueueTriggerSource:
    def __init__(self, name: str = "usb_pedal") -> None:
        self._name = name
        self._queue: list[TriggerEvent] = []

    @property
    def name(self) -> str:
        return self._name

    def start(self) -> None:
        return None

    def push(
        self,
        kind: TriggerKind,
        stamp_s: float,
        *,
        side: ArmSide | None = None,
    ) -> None:
        self._queue.append(
            TriggerEvent(kind=kind, stamp_s=stamp_s, side=side, source=self._name)
        )

    def poll(self, now_s: float) -> list[TriggerEvent]:
        del now_s
        events = list(self._queue)
        self._queue.clear()
        return events

    def close(self) -> None:
        return None


class _ConstantArmInput:
    name = "pico"

    def start(self) -> None:
        return None

    def poll(self, now_s: float) -> dict[ArmSide, ArmInputSample]:
        return {
            "left": ArmInputSample(
                side="left",
                pose=Pose("torso", 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 1.0),
                gripped=False,
                stamp_s=now_s,
                raw_grip=0.0,
            ),
            "right": ArmInputSample(
                side="right",
                pose=Pose("torso", 0.3, -0.2, 0.1, 0.0, 0.0, 0.0, 1.0),
                gripped=False,
                stamp_s=now_s,
                raw_grip=0.0,
            ),
        }

    def close(self) -> None:
        return None


class _ConstantHandInput:
    name = "manus"

    def start(self) -> None:
        return None

    def poll(self, now_s: float) -> dict[ArmSide, HandInputSample]:
        return {
            side: HandInputSample(
                side=side,
                joint_names=TIANJI_SHARPA_PROFILE.hands[side].canonical_joints,
                positions=(0.1,) * 22,
                stamp_s=now_s,
            )
            for side in ("left", "right")
        }

    def close(self) -> None:
        return None


class _SimulatedLifecycleSink:
    """In-memory ControlSink that tracks commanded joints, stops, and fault injection."""

    def __init__(
        self,
        *,
        arm_joints: Mapping[str, tuple[float, ...]] | None = None,
        hand_positions: Mapping[str, tuple[float, ...]] | None = None,
        follow_commands: bool = True,
    ) -> None:
        self.arm_poses: dict[str, Pose] = {
            "left_arm": Pose("torso", 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 1.0),
            "right_arm": Pose("torso", 0.3, -0.2, 0.1, 0.0, 0.0, 0.0, 1.0),
        }
        self.arm_joints: dict[str, tuple[float, ...]] = dict(
            arm_joints
            if arm_joints is not None
            else {
                "left_arm": (0.4, -0.3, 0.2, -0.5, 0.1, 0.2, 0.0),
                "right_arm": (-0.4, 0.3, -0.2, 0.5, -0.1, -0.2, 0.0),
            }
        )
        self.hand_positions: dict[str, tuple[float, ...]] = dict(
            hand_positions
            if hand_positions is not None
            else {
                "left_hand": (0.2,) * 22,
                "right_hand": (0.2,) * 22,
            }
        )
        self.follow_commands = follow_commands
        self.active_faults: tuple[str, ...] = ()
        self.send_servo_error: Exception | None = None
        self.stop_calls: list[tuple[str, tuple[str, ...] | None]] = []
        self.sent_commands: list[TeleopCommand] = []

    def connect(self) -> None:
        return None

    def check_capabilities(
        self,
        arm_groups: Sequence[str],
        hand_groups: Sequence[str],
        *,
        arm_spaces: Mapping[str, ArmControlSpace] | None = None,
    ) -> dict[str, Any]:
        del arm_groups, hand_groups, arm_spaces
        return {"ok": True}

    def acquire_lease(
        self,
        *,
        resource: str = "body",
        mode: Any = "exclusive",
        stop_on_takeover: bool = True,
    ) -> int:
        del resource, mode, stop_on_takeover
        return 1

    def release_lease(self, *, resource: str = "body") -> None:
        del resource

    def observe(
        self, arm_groups: Sequence[str], hand_groups: Sequence[str]
    ) -> RobotStateSnapshot:
        return RobotStateSnapshot(
            arm_poses={g: self.arm_poses[g] for g in arm_groups if g in self.arm_poses},
            arm_joints={
                g: self.arm_joints[g] for g in arm_groups if g in self.arm_joints
            },
            hand_positions={
                g: self.hand_positions[g]
                for g in hand_groups
                if g in self.hand_positions
            },
            active_faults=self.active_faults,
        )

    def start_servo(self, groups: Sequence[str], *, ttl_s: float) -> None:
        del groups, ttl_s

    def send_servo(self, command: TeleopCommand) -> None:
        if self.send_servo_error is not None:
            raise self.send_servo_error
        self.sent_commands.append(command)
        if self.follow_commands:
            for g, q in command.arm_joints.items():
                self.arm_joints[g] = q
            for g, q in command.hand_joints.items():
                self.hand_positions[g] = q

    def stop(
        self, level: str = "controlled_stop", groups: Sequence[str] | None = None
    ) -> None:
        self.stop_calls.append((level, None if groups is None else tuple(groups)))

    def close(self) -> None:
        return None


def test_hands_follow_arms_with_start_clutched_couples_each_side() -> None:
    sink = _SimulatedLifecycleSink()
    trig = _QueueTriggerSource("usb_pedal")
    cfg = SessionConfig(
        start_clutched=True,
        hands_follow_arms=True,
        require_grip=True,
    )
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        cfg,
        sink,
        arm_input=_ConstantArmInput(),
        hand_input=_ConstantHandInput(),
        triggers=[trig],
    )
    session.start()

    # Startup: arms clutched -> zero commands for arms OR hands.
    assert session.step(1.0) is None
    assert sink.sent_commands == []
    assert session.phase == "running"

    # Toggle left clutch (A): left_arm + left_hand engage together; right stays idle.
    trig.push("left_clutch_toggle", 1.02)
    cmd_l = session.step(1.02)
    assert cmd_l is not None
    assert set(cmd_l.arm_poses) == {"left_arm"}
    assert set(cmd_l.hand_joints) == {"left_hand"}
    assert "right_arm" not in cmd_l.arm_poses
    assert "right_hand" not in cmd_l.hand_joints

    # Toggle left clutch again (A): disengages left_arm + left_hand, stays in app.
    trig.push("left_clutch_toggle", 1.04)
    cmd_off = session.step(1.04)
    assert cmd_off is None
    assert session.phase == "running"
    assert sink.stop_calls[-1] == ("controlled_stop", ("left_arm", "left_hand"))

    # Toggle right clutch (C): right_arm + right_hand engage together.
    trig.push("right_clutch_toggle", 1.06)
    cmd_r = session.step(1.06)
    assert cmd_r is not None
    assert set(cmd_r.arm_poses) == {"right_arm"}
    assert set(cmd_r.hand_joints) == {"right_hand"}
    session.close()


def test_pedal_b_hold_toggle_engages_packml_hold_and_resumes_without_exit() -> None:
    sink = _SimulatedLifecycleSink()
    trig = _QueueTriggerSource("usb_pedal")
    cfg = SessionConfig(
        start_clutched=True,
        hands_follow_arms=True,
        require_grip=True,
    )
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        cfg,
        sink,
        arm_input=_ConstantArmInput(),
        hand_input=_ConstantHandInput(),
        triggers=[trig],
    )
    session.start()

    # Engage left side so robot is actively servoing.
    trig.push("left_clutch_toggle", 1.0)
    cmd_live = session.step(1.0)
    assert cmd_live is not None
    assert "left_arm" in cmd_live.arm_poses and "left_hand" in cmd_live.hand_joints

    # Press middle pedal B (hold_toggle): PackML Hold stops all groups, NEVER exits.
    trig.push("hold_toggle", 1.05)
    res_held = session.step(1.05)
    assert res_held is not None and res_held.is_empty()
    assert session.phase == "running"
    assert session.held is True
    assert session.motion_stopped is True
    assert sink.stop_calls[-1][0] == "controlled_stop"
    assert set(sink.stop_calls[-1][1] or ()) >= {
        "left_arm",
        "right_arm",
        "left_hand",
        "right_hand",
    }

    # While held, clutch engagement is blocked and session stays alive.
    sent_before = len(sink.sent_commands)
    trig.push("left_clutch_toggle", 1.10)
    session.step(1.10)
    assert len(sink.sent_commands) == sent_before
    assert session.held is True
    assert session.phase == "running"

    # Press middle pedal B again (hold_toggle): resumes cleanly into safe clutched idle.
    trig.push("hold_toggle", 1.15)
    session.step(1.15)
    assert session.held is False
    assert session.phase == "running"
    assert len(sink.sent_commands) == sent_before
    assert session.arm_states == {"left": "clutched", "right": "clutched"}

    # After resume, operator can re-engage A (arm + hand together) without restarting app.
    trig.push("left_clutch_toggle", 1.20)
    cmd_again = session.step(1.20)
    assert cmd_again is not None
    assert set(cmd_again.arm_poses) == {"left_arm"}
    assert set(cmd_again.hand_joints) == {"left_hand"}
    assert session.phase == "running"

    # Only explicit stop ('q') exits the session.
    trig.push("stop", 1.25)
    assert session.step(1.25) is None
    assert session.phase == "stopped"
    session.close()


def test_hold_to_home_threshold_completion_and_no_retrigger() -> None:
    home_target = {
        "left_arm": (0.0,) * 7,
        "right_arm": (0.0,) * 7,
    }
    sink = _SimulatedLifecycleSink(
        arm_joints={
            "left_arm": (0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            "right_arm": (-0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        }
    )
    trig = _QueueTriggerSource("pico")
    cfg = SessionConfig(
        start_clutched=True,
        hands_follow_arms=True,
        home_joints=home_target,
        home_hold_s=0.8,
        home_max_speed_rad_s=0.35,
    )
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        cfg,
        sink,
        arm_input=_ConstantArmInput(),
        hand_input=_ConstantHandInput(),
        triggers=[trig],
    )
    session.start()

    # Engage left arm first to confirm Hold-to-Home auto-disengages clutches.
    trig.push("left_clutch_toggle", 1.0)
    assert session.step(1.0) is not None
    assert session.arm_states["left"] == "engaged"

    # Press and release before 0.8 s -> disarms cleanly, zero homing commands.
    trig.push("home_hold", 2.0)
    session.step(2.0)
    assert session.homing_state == "arming"
    session.step(2.5)
    assert session.homing_state == "arming"
    trig.push("home_release", 2.7)
    session.step(2.7)
    assert session.homing_state == "idle"
    assert session.phase == "running"

    # Hold continuously past 0.8 s -> disengages teleop clutches and interpolates smoothly.
    trig.push("home_hold", 3.0)
    session.step(3.0)
    assert session.homing_state == "arming"

    # Still < 0.8s at 3.75s
    session.step(3.75)
    assert session.homing_state == "arming"

    # At 3.80s (>= 0.8s): homing starts, teleop clutches disengaged.
    cmd0 = session.step(3.80)
    assert cmd0 is not None
    assert session.homing_state == "moving"
    assert session.arm_states == {"left": "clutched", "right": "clutched"}
    assert set(cmd0.arm_joints) == {"left_arm", "right_arm"}

    # Step smoothly at 50 Hz until completion; verify bounded joint velocity.
    t = 3.80
    prev_q = cmd0.arm_joints["left_arm"]
    max_observed_vel = 0.0
    for _ in range(120):
        t += 0.02
        cmd = session.step(t)
        if cmd is not None and "left_arm" in cmd.arm_joints:
            curr_q = cmd.arm_joints["left_arm"]
            step_vel = (
                max(abs(a - b) for a, b in zip(curr_q, prev_q, strict=True)) / 0.02
            )
            max_observed_vel = max(max_observed_vel, step_vel)
            prev_q = curr_q
        if session.homing_state == "completed_wait_release":
            break

    assert session.homing_state == "completed_wait_release"
    assert session.phase == "running"
    assert max_observed_vel <= cfg.home_max_speed_rad_s + 0.02
    assert sink.arm_joints["left_arm"] == pytest.approx((0.0,) * 7, abs=1e-6)
    assert sink.arm_joints["right_arm"] == pytest.approx((0.0,) * 7, abs=1e-6)
    assert sink.stop_calls[-1] == ("controlled_stop", ("left_arm", "right_arm"))

    # Holding trigger further does NOT re-trigger homing.
    cmds_after_done = len(sink.sent_commands)
    session.step(t + 1.0)
    assert len(sink.sent_commands) == cmds_after_done
    assert session.homing_state == "completed_wait_release"

    # Releasing returns cleanly to clutched idle.
    trig.push("home_release", t + 1.02)
    session.step(t + 1.02)
    assert session.homing_state == "idle"
    assert session.arm_states == {"left": "clutched", "right": "clutched"}
    assert session.phase == "running"
    session.close()


def test_hold_to_home_early_release_cancels_with_controlled_stop_without_exit() -> None:
    sink = _SimulatedLifecycleSink(
        arm_joints={"left_arm": (0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)}
    )
    trig = _QueueTriggerSource("pico")
    cfg = SessionConfig(
        start_clutched=True,
        home_joints={"left_arm": (0.0,) * 7},
        home_hold_s=0.8,
        home_max_speed_rad_s=0.35,
    )
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        cfg,
        sink,
        arm_input=_ConstantArmInput(),
        triggers=[trig],
    )
    session.start()

    trig.push("home_hold", 1.0)
    session.step(1.0)
    session.step(1.85)  # starts moving
    assert session.homing_state == "moving"
    session.step(2.05)  # mid-move
    assert session.homing_state == "moving"

    # Release mid-move -> immediate controlled_stop, clutched idle, NEVER exits.
    trig.push("home_release", 2.10)
    session.step(2.10)
    assert session.homing_state == "idle"
    assert session.phase == "running"
    assert sink.stop_calls[-1] == ("controlled_stop", ("left_arm",))
    # Stopped mid-way, did NOT jump to 0.0.
    assert sink.arm_joints["left_arm"][0] > 0.1
    session.close()


def test_hold_to_home_missing_config_fault_tracking_lag_and_sink_error_never_exit() -> (
    None
):
    # 1. Missing home_joints -> safe no-op warning, zero commands, stays running.
    sink_empty = _SimulatedLifecycleSink()
    trig_empty = _QueueTriggerSource("pico")
    session_empty = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(start_clutched=True, home_joints={}, home_hold_s=0.2),
        sink_empty,
        arm_input=_ConstantArmInput(),
        triggers=[trig_empty],
    )
    session_empty.start()
    trig_empty.push("home_hold", 1.0)
    session_empty.step(1.0)
    session_empty.step(1.25)
    assert session_empty.phase == "running"
    assert session_empty.homing_state == "completed_wait_release"
    assert sink_empty.sent_commands == []
    trig_empty.push("home_release", 1.30)
    session_empty.step(1.30)
    assert session_empty.homing_state == "idle"
    session_empty.close()

    # 2. Tracking lag (frozen robot) cancels homing cleanly with controlled_stop, never exits.
    sink_lag = _SimulatedLifecycleSink(
        arm_joints={"left_arm": (1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)},
        follow_commands=False,
    )
    trig_lag = _QueueTriggerSource("pico")
    session_lag = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            start_clutched=True,
            home_joints={"left_arm": (0.0,) * 7},
            home_hold_s=0.2,
            home_max_speed_rad_s=1.0,
        ),
        sink_lag,
        arm_input=_ConstantArmInput(),
        triggers=[trig_lag],
    )
    session_lag.start()
    trig_lag.push("home_hold", 1.0)
    session_lag.step(1.0)
    t = 1.25
    for _ in range(80):
        session_lag.step(t)
        if session_lag.homing_state == "completed_wait_release":
            break
        t += 0.05
    assert session_lag.homing_state == "completed_wait_release"
    assert session_lag.phase == "running"
    assert sink_lag.stop_calls[-1] == ("controlled_stop", ("left_arm",))
    session_lag.close()

    # 3. Non-transport send_servo error cancels cleanly without raising or exiting.
    sink_err = _SimulatedLifecycleSink(
        arm_joints={"left_arm": (0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)}
    )
    sink_err.send_servo_error = RuntimeError("controller rejected setpoint")
    trig_err = _QueueTriggerSource("pico")
    session_err = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            start_clutched=True,
            home_joints={"left_arm": (0.0,) * 7},
            home_hold_s=0.2,
        ),
        sink_err,
        arm_input=_ConstantArmInput(),
        triggers=[trig_err],
    )
    session_err.start()
    trig_err.push("home_hold", 1.0)
    session_err.step(1.0)
    session_err.step(1.25)
    assert session_err.phase == "running"
    assert session_err.homing_state == "idle"
    assert sink_err.stop_calls[-1] == ("controlled_stop", ("left_arm",))
    session_err.close()

    # 4. Direct unit check of HoldToHomeController timeout & fault cancellation.
    ctrl = HoldToHomeController(hold_s=0.1, max_speed_rad_s=0.5, timeout_margin_s=0.5)
    ctrl.on_hold_pressed(0.0)
    sink_fault = _SimulatedLifecycleSink(
        arm_joints={"left_arm": (0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)}
    )
    res_start = ctrl.tick(
        0.15,
        profile=TIANJI_SHARPA_PROFILE,
        home_joints={"left_arm": (0.0,) * 7},
        observe_fn=sink_fault.observe,
        ttl_s=0.15,
    )
    assert res_start.outcome is not None and res_start.outcome.kind == "started"
    sink_fault.active_faults = ("error:overcurrent",)
    res_fault = ctrl.tick(
        0.45,
        profile=TIANJI_SHARPA_PROFILE,
        home_joints={"left_arm": (0.0,) * 7},
        observe_fn=sink_fault.observe,
        ttl_s=0.15,
    )
    assert res_fault.outcome is not None and res_fault.outcome.kind == "cancelled"
    assert "active faults" in res_fault.outcome.reason


def test_cli_flags_wire_pico_ignore_grip_hands_follow_arms_and_home_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home_yaml = tmp_path / "home.yaml"
    home_yaml.write_text(
        "home_joints:\n"
        "  left_arm: [0.0, -0.2, 0.0, -1.2, 0.0, 0.8, 0.0]\n"
        "  right_arm: [0.0, -0.2, 0.0, -1.2, 0.0, 0.8, 0.0]\n",
        encoding="utf-8",
    )

    captured: dict[str, Any] = {}

    class _FakeSession:
        def __init__(
            self, profile: Any, config: SessionConfig, sink: Any, **kwargs: Any
        ) -> None:
            captured["profile"] = profile
            captured["config"] = config
            captured["sink"] = sink
            captured["kwargs"] = kwargs

        def run(self, **_: Any) -> Any:
            from stator_teleop.session import SessionStats

            return SessionStats()

    cli_main_module = importlib.import_module("stator_teleop.cli.main")
    monkeypatch.setattr(cli_main_module, "TeleopSession", _FakeSession)
    monkeypatch.setattr(
        cli_main_module,
        "StatorControlSink",
        lambda **_: _SimulatedLifecycleSink(),
    )

    rc = cli_main_module.main(
        [
            "run",
            "--profile",
            "tianji-sharpa",
            "--arm-input",
            "pico",
            "--pico-calibrate-heading",
            "--pico-ignore-grip",
            "--start-clutched",
            "--hands-follow-arms",
            "--home-config",
            str(home_yaml),
            "--home-hold-s",
            "0.9",
            "--home-max-speed-rad-s",
            "0.4",
            "--trigger",
            "pedal",
            "--pedal-keymap",
            "colleague",
            "--no-tui",
        ]
    )
    assert rc == 0
    capsys.readouterr()

    cfg: SessionConfig = captured["config"]
    assert cfg.pico_ignore_grip is True
    assert cfg.hands_follow_arms is True
    assert cfg.start_clutched is True
    assert cfg.home_hold_s == pytest.approx(0.9)
    assert cfg.home_max_speed_rad_s == pytest.approx(0.4)
    assert set(cfg.home_joints) == {"left_arm", "right_arm"}
    assert len(cfg.home_joints["left_arm"]) == 7

    arm_input = captured["kwargs"]["arm_input"]
    assert isinstance(arm_input, PicoArmInput)
    assert arm_input._ignore_grip is True

    triggers = captured["kwargs"]["triggers"]
    assert len(triggers) == 2
    assert isinstance(triggers[0], UsbPedalTriggerSource)
    assert isinstance(triggers[1], PicoTriggerSource)
    assert triggers[1]._button_map == {}
    assert triggers[1]._hold_map == {"LEFT_TRIGGER": ("home_hold", "home_release")}


def test_cli_trigger_comma_separated_dedup_and_explicit_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home_yaml = tmp_path / "home.yaml"
    home_yaml.write_text(
        "home_joints:\n  left_arm: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]\n",
        encoding="utf-8",
    )

    captured_triggers: list[tuple[Any, ...]] = []

    class _FakeSession:
        def __init__(
            self, profile: Any, config: SessionConfig, sink: Any, **kwargs: Any
        ) -> None:
            del profile, config, sink
            captured_triggers.append(tuple(kwargs.get("triggers", ())))

        def run(self, **_: Any) -> Any:
            from stator_teleop.session import SessionStats

            return SessionStats()

    cli_main_module = importlib.import_module("stator_teleop.cli.main")
    monkeypatch.setattr(cli_main_module, "TeleopSession", _FakeSession)
    monkeypatch.setattr(
        cli_main_module,
        "StatorControlSink",
        lambda **_: _SimulatedLifecycleSink(),
    )

    # Comma-separated + duplicate repeatable trigger deduplicates and preserves full PicoTriggerSource.
    rc = cli_main_module.main(
        [
            "run",
            "--profile",
            "tianji-sharpa",
            "--arm-input",
            "pico",
            "--home-config",
            str(home_yaml),
            "--trigger",
            "pedal,pico",
            "--trigger",
            "pico",
            "--pedal-keymap",
            "colleague",
            "--no-tui",
        ]
    )
    assert rc == 0
    capsys.readouterr()
    assert len(captured_triggers[-1]) == 2
    assert isinstance(captured_triggers[-1][0], UsbPedalTriggerSource)
    assert isinstance(captured_triggers[-1][1], PicoTriggerSource)
    assert set(captured_triggers[-1][1]._button_map) == {"X", "Y"}
    assert "LEFT_TRIGGER" in captured_triggers[-1][1]._hold_map

    # Explicit --trigger none suppresses auto-composed PicoTriggerSource.
    rc_none = cli_main_module.main(
        [
            "run",
            "--profile",
            "tianji-sharpa",
            "--arm-input",
            "pico",
            "--home-config",
            str(home_yaml),
            "--trigger",
            "none",
            "--no-tui",
        ]
    )
    assert rc_none == 0
    capsys.readouterr()
    assert captured_triggers[-1] == ()

    # Invalid comma-separated trigger token fails argparse validation cleanly.
    parser = cli_main_module.build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["run", "--trigger", "pedal,bogus"])
    assert exc_info.value.code == 2
    capsys.readouterr()


def test_multi_trigger_pedal_and_pico_hold_to_home_simultaneously() -> None:
    class _RawEv:
        def __init__(self, code: int, value: int) -> None:
            self.type = 1
            self.code = code
            self.value = value

    class _FakeEvdev:
        def __init__(self) -> None:
            self.events: list[_RawEv] = []

        def push(self, code: int, value: int = 1) -> None:
            self.events.append(_RawEv(code, value))

        def read(self) -> list[_RawEv]:
            batch = list(self.events)
            self.events.clear()
            return batch

        def close(self) -> None:
            return None

    class _FakePicoSdk:
        def __init__(self) -> None:
            self.stamp_ns = 0
            self.left_trigger = 0.0

        def init(self) -> None:
            return None

        def close(self) -> None:
            return None

        def advance(self, left_trigger: float) -> None:
            self.stamp_ns += 10_000_000
            self.left_trigger = left_trigger

        def get_time_stamp_ns(self) -> int:
            return self.stamp_ns

        def get_left_trigger(self) -> float:
            return self.left_trigger

    fake_evdev = _FakeEvdev()
    fake_sdk = _FakePicoSdk()
    pedal = UsbPedalTriggerSource(
        device_path="/dev/fake-pedal",
        keycode_map=COLLEAGUE_PEDAL_KEYCODE_MAP,
        device_factory=lambda _p: fake_evdev,
        grab=False,
    )
    pico_trig = PicoTriggerSource(sdk=fake_sdk, button_map={})
    sink = _SimulatedLifecycleSink(
        arm_joints={
            "left_arm": (0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            "right_arm": (-0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        }
    )
    cfg = SessionConfig(
        start_clutched=True,
        hands_follow_arms=True,
        home_joints={"left_arm": (0.0,) * 7, "right_arm": (0.0,) * 7},
        home_hold_s=0.8,
        home_max_speed_rad_s=0.5,
    )
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        cfg,
        sink,
        arm_input=_ConstantArmInput(),
        hand_input=_ConstantHandInput(),
        triggers=(pedal, pico_trig),
    )
    session.start()

    try:
        # Arm PICO trigger baseline (released -> armed).
        fake_sdk.advance(0.0)
        assert session.step(1.0) is None

        # Pedal A (KEY_A=30) engages left arm + left hand together.
        fake_evdev.push(30, 1)
        fake_sdk.advance(0.0)
        cmd_left = session.step(1.05)
        assert cmd_left is not None
        assert set(cmd_left.arm_poses) == {"left_arm"}
        assert set(cmd_left.hand_joints) == {"left_hand"}

        # Pedal B (KEY_B=48) triggers PackML Hold without exiting, then resumes on second press.
        fake_evdev.push(48, 1)
        fake_sdk.advance(0.0)
        session.step(1.10)
        assert session.held is True
        assert session.phase == "running"

        fake_evdev.push(48, 1)
        fake_sdk.advance(0.0)
        session.step(1.15)
        assert session.held is False
        assert session.phase == "running"

        # PICO left trigger held >= 0.8s starts Hold-to-Home while pedal source is also active.
        fake_sdk.advance(0.95)
        session.step(2.0)
        assert session.homing_state == "arming"

        fake_sdk.advance(0.95)
        cmd_home = session.step(2.85)
        assert cmd_home is not None
        assert session.homing_state == "moving"
        assert set(cmd_home.arm_joints) == {"left_arm", "right_arm"}

        # Releasing PICO left trigger cancels homing cleanly with controlled_stop, never exits.
        fake_sdk.advance(0.0)
        session.step(3.0)
        assert session.homing_state == "idle"
        assert session.phase == "running"
        assert sink.stop_calls[-1] == ("controlled_stop", ("left_arm", "right_arm"))

        # Pedal C (KEY_C=46) still works immediately after homing release.
        fake_evdev.push(46, 1)
        fake_sdk.advance(0.0)
        cmd_right = session.step(3.05)
        assert cmd_right is not None
        assert set(cmd_right.arm_poses) == {"right_arm"}
        assert set(cmd_right.hand_joints) == {"right_hand"}
    finally:
        session.close()


def test_hands_follow_arms_grip_release_and_timeout_stop_coupled_hand_groups() -> None:
    class _ControllableArmInput:
        name = "pico"

        def __init__(self) -> None:
            self.gripped: dict[ArmSide, bool] = {"left": True, "right": True}
            self.frozen_stamp: dict[ArmSide, float | None] = {
                "left": None,
                "right": None,
            }

        def start(self) -> None:
            return None

        def poll(self, now_s: float) -> dict[ArmSide, ArmInputSample]:
            return {
                "left": ArmInputSample(
                    side="left",
                    pose=Pose("torso", 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 1.0),
                    gripped=self.gripped["left"],
                    stamp_s=(
                        now_s
                        if self.frozen_stamp["left"] is None
                        else self.frozen_stamp["left"]
                    ),
                    raw_grip=1.0 if self.gripped["left"] else 0.0,
                ),
                "right": ArmInputSample(
                    side="right",
                    pose=Pose("torso", 0.3, -0.2, 0.1, 0.0, 0.0, 0.0, 1.0),
                    gripped=self.gripped["right"],
                    stamp_s=(
                        now_s
                        if self.frozen_stamp["right"] is None
                        else self.frozen_stamp["right"]
                    ),
                    raw_grip=1.0 if self.gripped["right"] else 0.0,
                ),
            }

        def close(self) -> None:
            return None

    class _CountingHandRetargeter:
        name = "counting-passthrough"
        supported_models = ("sharpa",)

        def __init__(self) -> None:
            self.reset_count = 0

        def retarget(
            self, sample: HandInputFrame, profile: HandGroupProfile
        ) -> tuple[float, ...] | None:
            del profile
            if isinstance(sample, HandInputSample):
                return sample.positions
            return None

        def reset(self) -> None:
            self.reset_count += 1

    sink = _SimulatedLifecycleSink()
    arm_in = _ControllableArmInput()
    left_ret = _CountingHandRetargeter()
    right_ret = _CountingHandRetargeter()
    cfg = SessionConfig(
        start_clutched=False,
        hands_follow_arms=True,
        require_grip=True,
        arm_mapping=ArmMappingConfig(input_timeout_s=0.1),
    )
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        cfg,
        sink,
        arm_input=arm_in,
        hand_input=_ConstantHandInput(),
        hand_retargeters={"left": left_ret, "right": right_ret},
    )
    session.start()

    try:
        # Both grips squeezed -> both arms and coupled hands engage.
        cmd_both = session.step(1.0)
        assert cmd_both is not None
        assert set(cmd_both.arm_poses) == {"left_arm", "right_arm"}
        assert set(cmd_both.hand_joints) == {"left_hand", "right_hand"}
        assert session.motion_stopped is False

        # 1. Grip release on left arm -> stops BOTH left_arm and coupled left_hand, resets left retargeter.
        arm_in.gripped["left"] = False
        cmd_right_only = session.step(1.02)
        assert cmd_right_only is not None
        assert session.arm_states == {"left": "clutched", "right": "engaged"}
        assert set(cmd_right_only.arm_poses) == {"right_arm"}
        assert set(cmd_right_only.hand_joints) == {"right_hand"}
        assert sink.stop_calls[-1] == ("controlled_stop", ("left_arm", "left_hand"))
        assert left_ret.reset_count == 1
        assert right_ret.reset_count == 0
        assert "left_arm" not in session._hold.unstopped_groups
        assert "left_hand" not in session._hold.unstopped_groups

        # 2. Arm input timeout on right arm -> stops BOTH right_arm and coupled right_hand, resets right retargeter.
        arm_in.frozen_stamp["right"] = 1.02
        cmd_timeout = session.step(1.25)
        assert cmd_timeout is None
        assert session.arm_states["right"] == "paused"
        assert sink.stop_calls[-1] == ("controlled_stop", ("right_arm", "right_hand"))
        assert right_ret.reset_count == 1
        assert session.motion_stopped is True
    finally:
        session.close()
