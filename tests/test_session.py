from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import importlib
import json
from pathlib import Path
from typing import Any

import pytest

from stator_teleop.cli import main as cli_main
from stator_teleop.core import (
    FRANKA_WUJI_PROFILE,
    SHARPA_UNPREFIXED_JOINTS,
    TIANJI_SHARPA_PROFILE,
    WUJI_UNPREFIXED_JOINTS,
    AcquireMode,
    ArmControlSpace,
    ArmInputSample,
    ArmJointSample,
    ArmMappingConfig,
    ArmSide,
    EpisodeOutcome,
    HandInputSample,
    JointArmMappingConfig,
    OneEuroConfig,
    Pose,
    RecordingConfig,
    RobotStateSnapshot,
    SessionConfig,
    TeleopCommand,
    TriggerEvent,
)
from stator_teleop.session import SessionStats, TeleopSession

cli_main_module = importlib.import_module("stator_teleop.cli.main")


_UNSET: Any = object()


class FakeControlSink:
    """In-memory ControlSink recording all calls for behavioral verification."""

    def __init__(
        self,
        *,
        arm_poses: dict[str, Pose] | None = None,
        capabilities_report: dict[str, Any] | None = None,
    ) -> None:
        self.connected = False
        self.closed = False
        self.lease_held = False
        self.lease_epoch = 0
        self.acquire_calls: list[dict[str, Any]] = []
        self.servo_starts: list[dict[str, Any]] = []
        self.sent_commands: list[TeleopCommand] = []
        self.stop_calls: list[dict[str, Any]] = []
        self.observe_calls: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        self.recording_starts: list[dict[str, Any]] = []
        self.recording_marks: list[dict[str, Any]] = []
        self.recording_stops: list[dict[str, Any]] = []
        self._run_counter = 0
        self.arm_poses: dict[str, Pose] = arm_poses or {
            "left_arm": Pose("torso", 0.3, 0.25, 0.1, 0.0, 0.0, 0.0, 1.0),
            "right_arm": Pose("torso", 0.3, -0.25, 0.1, 0.0, 0.0, 0.0, 1.0),
        }
        self._capabilities_report = capabilities_report or {
            "ok": True,
            "robot_type": "tianji_sharpa",
            "robot_id": "sim_01",
            "arms": {},
            "hands": {},
            "recorder_available": True,
            "issues": [],
        }

    def __enter__(self) -> FakeControlSink:
        self.connect()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def connect(self) -> None:
        self.connected = True

    def check_capabilities(
        self,
        arm_groups: Sequence[str],
        hand_groups: Sequence[str],
        *,
        arm_spaces: Mapping[str, ArmControlSpace] | None = None,
    ) -> dict[str, Any]:
        return {
            **self._capabilities_report,
            "checked_arm_groups": list(arm_groups),
            "checked_hand_groups": list(hand_groups),
            "checked_arm_spaces": dict(arm_spaces) if arm_spaces is not None else None,
        }

    def acquire_lease(
        self,
        *,
        resource: str = "body",
        mode: AcquireMode = "exclusive",
        stop_on_takeover: bool = True,
    ) -> int:
        del resource
        self.lease_epoch += 1
        self.lease_held = True
        self.acquire_calls.append(
            {
                "mode": mode,
                "stop_on_takeover": stop_on_takeover,
                "epoch": self.lease_epoch,
            }
        )
        return self.lease_epoch

    def release_lease(self, *, resource: str = "body") -> None:
        del resource
        self.lease_held = False

    def observe(
        self, arm_groups: Sequence[str], hand_groups: Sequence[str]
    ) -> RobotStateSnapshot:
        self.observe_calls.append((tuple(arm_groups), tuple(hand_groups)))
        return RobotStateSnapshot(
            arm_poses={g: self.arm_poses[g] for g in arm_groups if g in self.arm_poses},
            hand_positions={},
            stamp_s=1.0,
        )

    def start_servo(self, groups: Sequence[str], *, ttl_s: float) -> None:
        self.servo_starts.append({"groups": tuple(groups), "ttl_s": ttl_s})

    def send_servo(self, command: TeleopCommand) -> None:
        self.sent_commands.append(command)

    def stop(
        self, level: str = "controlled_stop", groups: Sequence[str] | None = None
    ) -> None:
        self.stop_calls.append(
            {
                "level": level,
                "groups": tuple(groups) if groups is not None else None,
            }
        )

    def start_recording(
        self,
        *,
        run_id: str | None = None,
        collection_mode: str = "teleop",
        task: str | None = _UNSET,
        task_id: str | None = _UNSET,
        operator_id: str | None = _UNSET,
        tags: Mapping[str, str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        traceparent: str | None = None,
        episode_kind: Any = None,
        contains_recovery: Any = None,
        failure_mode: Any = None,
        retention_policy: Any = None,
        assignment_id: Any = None,
        scene_id: Any = None,
        require_action_source: bool = False,
    ) -> dict[str, Any]:
        del (
            require_action_source,
            traceparent,
            episode_kind,
            contains_recovery,
            failure_mode,
            retention_policy,
            assignment_id,
            scene_id,
        )
        self._run_counter += 1
        effective_id = run_id or f"run_{self._run_counter:03d}"
        entry: dict[str, Any] = {
            "run_id": effective_id,
            "collection_mode": collection_mode,
            "tags": dict(tags or {}),
            "metadata": dict(metadata or {}),
        }
        if task is not _UNSET:
            entry["task"] = task
        if task_id is not _UNSET:
            entry["task_id"] = task_id
        if operator_id is not _UNSET:
            entry["operator_id"] = operator_id
        self.recording_starts.append(entry)
        return {"run_id": effective_id, "status": "recording"}

    def mark_recording(
        self,
        kind: str,
        payload: Mapping[str, Any] | None = None,
        *,
        expected_run_id: str | None = None,
    ) -> dict[str, Any]:
        del expected_run_id
        entry = {"kind": kind, "payload": dict(payload or {})}
        self.recording_marks.append(entry)
        return {"ok": True}

    def stop_recording(
        self,
        *,
        outcome: EpisodeOutcome | None = None,
        outcome_reason: str | None = None,
        tags_update: Mapping[str, str] | None = None,
        metadata_update: Mapping[str, Any] | None = None,
        expected_run_id: str | None = None,
        episode_kind: Any = None,
        contains_recovery: Any = None,
        failure_mode: Any = None,
        retention_policy: Any = None,
        assignment_id: Any = None,
    ) -> dict[str, Any]:
        del (
            expected_run_id,
            episode_kind,
            contains_recovery,
            failure_mode,
            retention_policy,
            assignment_id,
        )
        entry = {
            "outcome": outcome,
            "outcome_reason": outcome_reason,
            "tags_update": dict(tags_update) if tags_update is not None else None,
            "metadata_update": (
                dict(metadata_update) if metadata_update is not None else None
            ),
        }
        self.recording_stops.append(entry)
        return {"status": "stopped", "outcome": outcome}

    def close(self) -> None:
        self.release_lease()
        self.closed = True


class FakeArmInput:
    def __init__(self, *, name: str = "fake_arm", raise_on_close: bool = False) -> None:
        self._name = name
        self._raise_on_close = raise_on_close
        self.started = False
        self.closed = False
        self.samples: dict[ArmSide, ArmInputSample] = {}

    @property
    def name(self) -> str:
        return self._name

    def start(self) -> None:
        self.started = True

    def poll(self, now_s: float) -> dict[ArmSide, ArmInputSample]:
        return {
            side: ArmInputSample(
                side=sample.side,
                pose=sample.pose,
                gripped=sample.gripped,
                stamp_s=now_s if sample.stamp_s < 0 else sample.stamp_s,
                raw_grip=sample.raw_grip,
            )
            for side, sample in self.samples.items()
        }

    def close(self) -> None:
        self.closed = True
        if self._raise_on_close:
            raise RuntimeError("simulated close failure")


class FakeHandInput:
    def __init__(self, *, name: str = "fake_hand") -> None:
        self._name = name
        self.started = False
        self.closed = False
        self.samples: dict[ArmSide, HandInputSample] = {}

    @property
    def name(self) -> str:
        return self._name

    def start(self) -> None:
        self.started = True

    def poll(self, now_s: float) -> dict[ArmSide, HandInputSample]:
        return {
            side: HandInputSample(
                side=sample.side,
                joint_names=sample.joint_names,
                positions=sample.positions,
                stamp_s=now_s if sample.stamp_s < 0 else sample.stamp_s,
            )
            for side, sample in self.samples.items()
        }

    def close(self) -> None:
        self.closed = True


class FakeTriggerSource:
    def __init__(self, *, name: str = "fake_trigger") -> None:
        self._name = name
        self.started = False
        self.closed = False
        self._queue: list[TriggerEvent] = []

    @property
    def name(self) -> str:
        return self._name

    def start(self) -> None:
        self.started = True

    def emit(self, event: TriggerEvent) -> None:
        self._queue.append(event)

    def poll(self, now_s: float) -> list[TriggerEvent]:
        events = list(self._queue)
        self._queue.clear()
        return events

    def close(self) -> None:
        self.closed = True


def _make_hand_sample(
    side: ArmSide, offset: float = 0.0, *, reversed_order: bool = False
) -> HandInputSample:
    names = tuple(f"{side}_{j}" for j in SHARPA_UNPREFIXED_JOINTS)
    positions = tuple(round(offset + 0.01 * i, 4) for i in range(len(names)))
    if reversed_order:
        names = tuple(reversed(names))
        positions = tuple(reversed(positions))
    return HandInputSample(
        side=side,
        joint_names=names,
        positions=positions,
        stamp_s=-1.0,
    )


def test_clutch_engage_anchors_live_pose_and_dispatches_heterogeneous_command() -> None:
    sink = FakeControlSink()
    arm_in = FakeArmInput()
    hand_in = FakeHandInput()
    config = SessionConfig(
        servo_ttl_s=0.2,
        max_linear_step_m=0.04,
        max_angular_step_rad=0.2,
        max_joint_step_rad=0.3,
        require_grip=True,
        arm_mapping=ArmMappingConfig(position_scale=1.0),
    )
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        config,
        sink,
        arm_input=arm_in,
        hand_input=hand_in,
    )
    session.start()

    # Ungripped tick: nothing observed or sent.
    arm_in.samples = {
        "left": ArmInputSample(
            "left", Pose("torso", 0.0, 0.2, 0.0), gripped=False, stamp_s=-1.0
        ),
        "right": ArmInputSample(
            "right", Pose("torso", 0.0, -0.2, 0.0), gripped=False, stamp_s=-1.0
        ),
    }
    hand_in.samples = {
        "left": _make_hand_sample("left", offset=0.1, reversed_order=True),
        "right": _make_hand_sample("right", offset=0.2, reversed_order=True),
    }
    assert session.step(1.0) is None
    assert sink.observe_calls == []
    assert sink.sent_commands == []
    assert session.arm_states == {"left": "clutched", "right": "clutched"}

    # Engage both arms via grip: single observe(), zero-jump anchor + canonical 22-DOF hands in one command.
    arm_in.samples = {
        "left": ArmInputSample(
            "left", Pose("torso", 0.1, 0.2, 0.3), gripped=True, stamp_s=-1.0
        ),
        "right": ArmInputSample(
            "right", Pose("torso", 0.1, -0.2, 0.3), gripped=True, stamp_s=-1.0
        ),
    }
    cmd1 = session.step(1.02)
    assert cmd1 is not None
    assert len(sink.observe_calls) == 1
    assert sink.observe_calls[0] == (("left_arm", "right_arm"), ())
    assert session.arm_states == {"left": "engaged", "right": "engaged"}

    assert cmd1.ttl_s == pytest.approx(0.2)
    assert cmd1.max_linear_step_m == pytest.approx(0.04)
    assert cmd1.max_angular_step_rad == pytest.approx(0.2)
    assert cmd1.max_joint_step_rad == pytest.approx(0.3)

    # First engaged pose equals live robot anchor (zero jump).
    assert cmd1.arm_poses["left_arm"].x == pytest.approx(0.3)
    assert cmd1.arm_poses["left_arm"].y == pytest.approx(0.25)
    assert cmd1.arm_poses["right_arm"].y == pytest.approx(-0.25)

    # Reversed input joints are reordered into canonical 22-DOF Sharpa order in the same command.
    assert set(cmd1.hand_joints.keys()) == {"left_hand", "right_hand"}
    assert len(cmd1.hand_joints["left_hand"]) == 22
    assert cmd1.hand_joints["left_hand"][0] == pytest.approx(0.1)
    assert cmd1.hand_joints["left_hand"][-1] == pytest.approx(0.31)
    assert cmd1.hand_joints["right_hand"][0] == pytest.approx(0.2)

    # Incremental move: no second observe(), arm advances along +X.
    arm_in.samples = {
        "left": ArmInputSample(
            "left", Pose("torso", 0.2, 0.2, 0.3), gripped=True, stamp_s=-1.0
        ),
        "right": ArmInputSample(
            "right", Pose("torso", 0.1, -0.2, 0.3), gripped=True, stamp_s=-1.0
        ),
    }
    cmd2 = session.step(1.04)
    assert cmd2 is not None
    assert len(sink.observe_calls) == 1
    assert cmd2.arm_poses["left_arm"].x > 0.3
    assert cmd2.arm_poses["right_arm"].x == pytest.approx(0.3)
    assert session.stats.commands_sent == 2
    session.close()


def test_clutch_release_stops_and_reengage_reanchors_with_zero_jump() -> None:
    sink = FakeControlSink()
    arm_in = FakeArmInput()
    trig = FakeTriggerSource()
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(require_grip=True),
        sink,
        arm_input=arm_in,
        triggers=(trig,),
    )
    session.start()

    arm_in.samples = {
        "left": ArmInputSample(
            "left", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=-1.0
        ),
        "right": ArmInputSample(
            "right", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=-1.0
        ),
    }
    cmd1 = session.step(1.0)
    assert cmd1 is not None
    assert cmd1.arm_poses["left_arm"].x == pytest.approx(0.3)

    # Release via trigger even while sample.gripped remains True.
    trig.emit(TriggerEvent(kind="clutch_release", stamp_s=1.02, source="pedal"))
    assert session.step(1.02) is None
    assert len(sink.stop_calls) == 1
    assert sink.stop_calls[0]["level"] == "controlled_stop"
    assert sink.stop_calls[0]["groups"] == ("left_arm", "right_arm")
    assert session.arm_states == {"left": "clutched", "right": "clutched"}
    assert not session.clutch_engaged

    # Next tick with gripped still True must NOT auto-re-engage (latch held until release or clutch_hold).
    assert session.step(1.04) is None
    assert session.arm_states == {"left": "clutched", "right": "clutched"}

    # Simulate robot moved elsewhere and operator repositioned hands while clutched.
    sink.arm_poses["left_arm"] = Pose("torso", 1.5, -0.4, 0.8, 0.0, 0.0, 0.0, 1.0)
    sink.arm_poses["right_arm"] = Pose("torso", 1.2, 0.5, 0.9, 0.0, 0.0, 0.0, 1.0)
    arm_in.samples = {
        "left": ArmInputSample(
            "left", Pose("torso", 2.0, 3.0, 4.0), gripped=False, stamp_s=-1.0
        ),
        "right": ArmInputSample(
            "right", Pose("torso", -2.0, -3.0, 4.0), gripped=False, stamp_s=-1.0
        ),
    }

    # Re-engage via clutch_hold (pedal override works even when sample.gripped=False).
    trig.emit(TriggerEvent(kind="clutch_hold", stamp_s=1.06, source="pedal"))
    cmd2 = session.step(1.06)
    assert cmd2 is not None
    assert len(sink.observe_calls) == 2
    assert cmd2.arm_poses["left_arm"].x == pytest.approx(1.5)
    assert cmd2.arm_poses["left_arm"].y == pytest.approx(-0.4)
    assert cmd2.arm_poses["left_arm"].z == pytest.approx(0.8)
    assert cmd2.arm_poses["right_arm"].x == pytest.approx(1.2)

    # Toggle clutch off then back on for single side ("left").
    trig.emit(
        TriggerEvent(kind="clutch_toggle", stamp_s=1.08, side="left", source="kb")
    )
    cmd3 = session.step(1.08)
    assert cmd3 is not None
    assert "left_arm" not in cmd3.arm_poses
    assert "right_arm" in cmd3.arm_poses
    assert sink.stop_calls[-1]["groups"] == ("left_arm",)
    assert session.arm_states == {"left": "clutched", "right": "engaged"}

    trig.emit(
        TriggerEvent(kind="clutch_toggle", stamp_s=1.10, side="left", source="kb")
    )
    cmd4 = session.step(1.10)
    assert cmd4 is not None
    assert "left_arm" in cmd4.arm_poses
    assert session.arm_states == {"left": "engaged", "right": "engaged"}
    session.close()


def test_takeover_trigger_reacquires_lease_restarts_servo_and_marks_recording() -> None:
    sink = FakeControlSink()
    arm_in = FakeArmInput()
    trig = FakeTriggerSource()
    config = SessionConfig(
        acquire_mode="exclusive",
        recording=RecordingConfig(enabled=True),
    )
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        config,
        sink,
        arm_input=arm_in,
        triggers=(trig,),
    )
    session.start()

    arm_in.samples = {
        "left": ArmInputSample(
            "left", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=-1.0
        ),
        "right": ArmInputSample(
            "right", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=-1.0
        ),
    }
    assert session.step(1.0) is not None
    assert session.stats.lease_epoch == 1
    assert len(sink.servo_starts) == 1

    # Simulate robot pose shift upon takeover stop.
    sink.arm_poses["left_arm"] = Pose("torso", 0.55, 0.25, 0.15, 0.0, 0.0, 0.0, 1.0)
    trig.emit(TriggerEvent(kind="takeover", stamp_s=1.02, source="pedal"))
    cmd = session.step(1.02)

    assert cmd is not None
    assert session.stats.takeovers == 1
    assert session.stats.lease_epoch == 2
    assert sink.acquire_calls[-1] == {
        "mode": "takeover",
        "stop_on_takeover": True,
        "epoch": 2,
    }
    assert len(sink.servo_starts) == 2
    assert session._recording.flush_markers(timeout_s=1.0)
    assert any(m["kind"] == "takeover" for m in sink.recording_marks)
    # Re-anchored cleanly to post-takeover robot pose.
    assert len(sink.observe_calls) == 2
    assert cmd.arm_poses["left_arm"].x == pytest.approx(0.55)
    session.close()


def test_episode_lifecycle_discard_then_success_with_jsonl_sidecar(
    tmp_path: Path,
) -> None:
    sidecar_dir = tmp_path / "sidecars"
    sink = FakeControlSink()
    arm_in = FakeArmInput(name="pico_sim")
    hand_in = FakeHandInput(name="exo_sim")
    trig = FakeTriggerSource(name="pedal_sim")
    config = SessionConfig(
        recording=RecordingConfig(
            enabled=False,
            collection_mode="teleop",
            tags={"station": "sim01"},
            metadata={"operator": "alice"},
            sidecar_dir=sidecar_dir,
        )
    )
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        config,
        sink,
        arm_input=arm_in,
        hand_input=hand_in,
        triggers=(trig,),
    )
    session.start()

    arm_in.samples = {
        "left": ArmInputSample(
            "left", Pose("torso", 0.1, 0.2, 0.3), gripped=False, stamp_s=-1.0
        ),
    }
    hand_in.samples = {
        "left": _make_hand_sample("left", offset=0.05),
    }

    # Episode 1: start -> flush off-tick recording worker -> clutch_hold -> mode_next -> discard.
    trig.emit(TriggerEvent(kind="episode_start", stamp_s=1.0, source="pedal"))
    session.step(1.0)
    assert session.flush_recording_ops(timeout_s=2.0)
    assert session.recording_active
    assert session.active_run_id == "run_001"
    trig.emit(TriggerEvent(kind="clutch_hold", stamp_s=1.01, source="pedal"))
    cmd1 = session.step(1.01)
    assert cmd1 is not None
    assert sink.recording_starts[0]["metadata"]["input_devices"] == {
        "arm": "pico_sim",
        "hand": "exo_sim",
        "triggers": ["pedal_sim"],
    }
    assert sink.recording_starts[0]["tags"] == {"station": "sim01"}

    trig.emit(TriggerEvent(kind="mode_next", stamp_s=1.02, source="kb"))
    trig.emit(TriggerEvent(kind="episode_discard", stamp_s=1.02, source="pedal"))
    session.step(1.02)
    assert session.flush_recording_ops(timeout_s=2.0)

    assert not session.recording_active
    assert session.sidecar is None
    assert session.stats.episodes_started == 1
    assert session.stats.episodes_discarded == 1
    assert session.stats.episodes_completed == 0
    assert sink.recording_stops[0]["outcome"] == "discard"
    assert sink.recording_stops[0]["outcome_reason"] == "operator_discard"

    # Episode 2: start -> step -> success.
    trig.emit(TriggerEvent(kind="episode_start", stamp_s=1.04, source="pedal"))
    session.step(1.04)
    assert session.flush_recording_ops(timeout_s=2.0)
    assert session.recording_active
    assert session.active_run_id == "run_002"

    trig.emit(TriggerEvent(kind="episode_success", stamp_s=1.06, source="pedal"))
    session.step(1.06)
    assert session.flush_recording_ops(timeout_s=2.0)

    assert not session.recording_active
    assert session.stats.episodes_started == 2
    assert session.stats.episodes_discarded == 1
    assert session.stats.episodes_completed == 1
    assert len(session.stats.recording_runs) == 2
    assert [r["outcome"] for r in session.stats.recording_runs] == [
        "discard",
        "success",
    ]

    mark_kinds = [m["kind"] for m in sink.recording_marks]
    assert mark_kinds == [
        "episode_start",
        "clutch_engaged",
        "mode_next",
        "episode_end",
        "episode_start",
        "episode_end",
    ]
    assert sink.recording_marks[1]["payload"] == {
        "side": "both",
        "target": "arm",
        "source": "pedal",
    }

    # Verify both JSONL sidecar files contain valid structured records and stop metadata links them.
    sidecar1 = sidecar_dir / "run_001.jsonl"
    sidecar2 = sidecar_dir / "run_002.jsonl"
    assert sidecar1.exists()
    assert sidecar2.exists()
    assert sink.recording_stops[0]["metadata_update"]["teleop_sidecar_path"] == str(
        sidecar1.resolve()
    )
    assert sink.recording_stops[1]["metadata_update"]["teleop_sidecar_path"] == str(
        sidecar2.resolve()
    )

    records1 = [
        json.loads(line) for line in sidecar1.read_text(encoding="utf-8").splitlines()
    ]
    kinds1 = [r["kind"] for r in records1]
    assert kinds1[0] == "header"
    assert records1[0]["run_id"] == "run_001"
    assert "trigger" in kinds1
    assert "arm" in kinds1
    assert "hand" in kinds1

    records2 = [
        json.loads(line) for line in sidecar2.read_text(encoding="utf-8").splitlines()
    ]
    assert records2[0]["kind"] == "header"
    assert records2[0]["run_id"] == "run_002"
    session.close()


def test_drop_proof_close_aborts_recording_and_releases_lease_idempotently(
    tmp_path: Path,
) -> None:
    sink = FakeControlSink()
    arm_in = FakeArmInput(raise_on_close=True)
    hand_in = FakeHandInput()
    trig = FakeTriggerSource()
    config = SessionConfig(
        recording=RecordingConfig(
            enabled=True,
            run_id="abort_test",
            sidecar_dir=tmp_path / "sidecars",
        )
    )
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        config,
        sink,
        arm_input=arm_in,
        hand_input=hand_in,
        triggers=(trig,),
    )
    session.start()
    assert session.recording_active
    assert sink.lease_held
    sidecar = session.sidecar
    assert sidecar is not None

    session.close()
    # Second close must be an idempotent no-op.
    session.close()

    assert session.phase == "stopped"
    assert not session.recording_active
    assert session.sidecar is None
    assert sidecar.closed
    assert arm_in.closed
    assert hand_in.closed
    assert trig.closed
    assert sink.closed
    assert not sink.lease_held
    assert len(sink.recording_stops) == 1
    assert sink.recording_stops[0]["outcome"] == "aborted"
    assert sink.recording_stops[0]["outcome_reason"] == "session_closed"
    assert session.stats.episodes_completed == 0
    assert session.stats.episodes_discarded == 0


def test_run_loop_respects_max_ticks_and_stop_trigger() -> None:
    sink = FakeControlSink()
    trig = FakeTriggerSource()
    t = 10.0

    def fake_clock() -> float:
        return t

    def fake_sleep(dt: float) -> None:
        nonlocal t
        t += dt

    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(rate_hz=50.0),
        sink,
        triggers=(trig,),
    )
    stats = session.run(max_ticks=3, sleep_fn=fake_sleep, clock_fn=fake_clock)
    assert isinstance(stats, SessionStats)
    assert stats.ticks == 3
    assert session.phase == "stopped"
    assert sink.closed

    # Stop trigger terminates run() before max_ticks.
    sink2 = FakeControlSink()
    trig2 = FakeTriggerSource()
    trig2.emit(TriggerEvent(kind="stop", stamp_s=10.0, source="kb"))
    session2 = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(rate_hz=50.0),
        sink2,
        triggers=(trig2,),
    )
    stats2 = session2.run(max_ticks=10, sleep_fn=fake_sleep, clock_fn=fake_clock)
    assert stats2.ticks == 1
    assert session2.phase == "stopped"
    assert sink2.stop_calls[-1]["level"] == "controlled_stop"
    assert sink2.closed


def test_hand_only_session_and_stale_arm_pause_safety() -> None:
    # Hand-only session dispatches without arms.
    sink = FakeControlSink()
    hand_in = FakeHandInput()
    hand_in.samples = {"right": _make_hand_sample("right", offset=0.3)}
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(),
        sink,
        hand_input=hand_in,
    )
    session.start()
    assert sink.servo_starts[0]["groups"] == ("left_hand", "right_hand")
    cmd = session.step(1.0)
    assert cmd is not None
    assert not cmd.arm_poses
    assert len(cmd.hand_joints["right_hand"]) == 22
    session.close()

    # Stale arm input transitions engaged arm -> paused and stops that arm group.
    sink2 = FakeControlSink()
    arm_in = FakeArmInput()
    session2 = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(arm_mapping=ArmMappingConfig(input_timeout_s=0.1)),
        sink2,
        arm_input=arm_in,
    )
    session2.start()
    arm_in.samples = {
        "left": ArmInputSample(
            "left", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=1.0
        )
    }
    assert session2.step(1.0) is not None
    assert session2.arm_states["left"] == "engaged"

    # Sample timestamp stays at 1.0 while tick is 1.5 (> 0.1 timeout).
    assert session2.step(1.5) is None
    assert session2.arm_states["left"] == "paused"
    assert sink2.stop_calls[-1] == {
        "level": "controlled_stop",
        "groups": ("left_arm",),
    }
    session2.close()


def test_cli_list_profiles_and_check_station_and_run_smoke(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # list-profiles
    rc = cli_main(["list-profiles"])
    assert rc == 0
    profiles_out = json.loads(capsys.readouterr().out)
    assert len(profiles_out) >= 1
    tianji = next(p for p in profiles_out if p["name"] == "tianji-sharpa")
    assert tianji["operator_frame"] == "torso"
    assert tianji["arms"]["left"]["group"] == "left_arm"
    assert tianji["hands"]["right"]["dof"] == 22

    # check-station (ok=True -> exit 0)
    ok_sink = FakeControlSink(capabilities_report={"ok": True, "issues": []})
    monkeypatch.setattr(
        cli_main_module,
        "StatorControlSink",
        lambda **_kwargs: ok_sink,
    )
    rc_ok = cli_main(
        ["check-station", "--target", "sim:50051", "--profile", "tianji-sharpa"]
    )
    assert rc_ok == 0
    report_ok = json.loads(capsys.readouterr().out)
    assert report_ok["ok"] is True
    assert report_ok["checked_arm_groups"] == ["left_arm", "right_arm"]
    assert report_ok["checked_hand_groups"] == ["left_hand", "right_hand"]
    assert ok_sink.closed

    # check-station (ok=False -> exit 1)
    bad_sink = FakeControlSink(
        capabilities_report={"ok": False, "issues": ["missing left_arm"]}
    )
    monkeypatch.setattr(
        cli_main_module,
        "StatorControlSink",
        lambda **_kwargs: bad_sink,
    )
    rc_bad = cli_main(
        ["check-station", "--target", "sim:50051", "--profile", "tianji-sharpa"]
    )
    assert rc_bad == 1
    report_bad = json.loads(capsys.readouterr().out)
    assert report_bad["ok"] is False
    assert bad_sink.closed

    # run smoke test with --arm-input none --hand-input none
    run_sink = FakeControlSink()
    monkeypatch.setattr(
        cli_main_module,
        "StatorControlSink",
        lambda **_kwargs: run_sink,
    )
    rc_run = cli_main(
        [
            "run",
            "--target",
            "sim:50051",
            "--profile",
            "tianji-sharpa",
            "--arm-input",
            "none",
            "--hand-input",
            "none",
            "--trigger",
            "none",
            "--rate-hz",
            "200",
            "--max-ticks",
            "2",
            "--record",
            "--acquire-mode",
            "takeover",
        ]
    )
    assert rc_run == 0
    stats_out = json.loads(capsys.readouterr().out)
    assert stats_out["ticks"] == 2
    assert stats_out["episodes_started"] == 1
    assert run_sink.acquire_calls[0]["mode"] == "takeover"
    assert run_sink.closed


def test_start_clutched_per_arm_clutch_hand_hold_and_record_toggle(
    tmp_path: Path,
) -> None:
    class _JointFakeSink(FakeControlSink):
        def __init__(self, arm_joints: dict[str, tuple[float, ...]]) -> None:
            super().__init__()
            self.arm_joints = dict(arm_joints)

        def observe(
            self, arm_groups: Sequence[str], hand_groups: Sequence[str]
        ) -> RobotStateSnapshot:
            self.observe_calls.append((tuple(arm_groups), tuple(hand_groups)))
            return RobotStateSnapshot(
                arm_poses={},
                arm_joints={
                    g: self.arm_joints[g] for g in arm_groups if g in self.arm_joints
                },
                hand_positions={},
                stamp_s=0.0,
            )

    class _MutableJointArmInput:
        name = "test_gello"

        def __init__(self) -> None:
            self.left_q: tuple[float, ...] = (1.0, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0)
            self.right_q: tuple[float, ...] = (-1.0, 0.0, 0.0, -1.5, 0.0, 1.5, 0.0)
            self.gripped = False

        def start(self) -> None:
            pass

        def poll(self, now_s: float) -> dict[ArmSide, ArmJointSample]:
            return {
                "left": ArmJointSample("left", self.left_q, self.gripped, now_s),
                "right": ArmJointSample("right", self.right_q, self.gripped, now_s),
            }

        def close(self) -> None:
            pass

    class _StaticWujiHandInput:
        name = "test_wuji_hand"

        def start(self) -> None:
            pass

        def poll(self, now_s: float) -> dict[ArmSide, HandInputSample]:
            return {
                "left": HandInputSample(
                    "left",
                    tuple(f"l_{j}" for j in WUJI_UNPREFIXED_JOINTS),
                    (0.2,) * 20,
                    now_s,
                ),
                "right": HandInputSample(
                    "right",
                    tuple(f"r_{j}" for j in WUJI_UNPREFIXED_JOINTS),
                    (0.3,) * 20,
                    now_s,
                ),
            }

        def close(self) -> None:
            pass

    class _CountingRetargeter:
        name = "counting_retargeter"

        def __init__(self) -> None:
            self.reset_count = 0

        def reset(self) -> None:
            self.reset_count += 1

        def retarget(self, sample: Any, hand_prof: Any) -> tuple[float, ...] | None:
            return tuple(sample.positions)

    class _QueueTrigger:
        name = "usb_pedal"

        def __init__(self) -> None:
            self.pending: list[TriggerEvent] = []

        def start(self) -> None:
            pass

        def poll(self, _now_s: float) -> list[TriggerEvent]:
            out = list(self.pending)
            self.pending.clear()
            return out

        def close(self) -> None:
            pass

    left_robot_q = (0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.0)
    right_robot_q = (0.2, -0.4, 0.1, -1.8, 0.0, 1.4, 0.1)
    sink = _JointFakeSink({"left_arm": left_robot_q, "right_arm": right_robot_q})
    arm_in = _MutableJointArmInput()
    hand_in = _StaticWujiHandInput()
    left_ret = _CountingRetargeter()
    right_ret = _CountingRetargeter()
    trig = _QueueTrigger()
    sidecar_dir = tmp_path / "sidecars"

    cfg = SessionConfig(
        start_clutched=True,
        require_grip=True,
        joint_arm_mapping=JointArmMappingConfig(
            mode="relative",
            one_euro=OneEuroConfig(min_cutoff=0.0),
        ),
        recording=RecordingConfig(enabled=False, sidecar_dir=sidecar_dir),
    )
    session = TeleopSession(
        FRANKA_WUJI_PROFILE,
        cfg,
        sink,
        arm_input=arm_in,
        hand_input=hand_in,
        triggers=(trig,),
        hand_retargeters={"left": left_ret, "right": right_ret},
    )
    session.start()

    # Initial state: arms clutched and hands held -> zero commands even if gripped=True
    arm_in.gripped = True
    assert session.hands_clutched is True
    assert session.arm_states == {"left": "clutched", "right": "clutched"}
    assert session.step(1.0) is None
    assert sink.sent_commands == []

    # Toggle recording ON via record_toggle
    trig.pending.append(
        TriggerEvent(kind="record_toggle", stamp_s=1.05, source="usb_pedal")
    )
    assert session.step(1.05) is None
    assert session.flush_recording_ops(timeout_s=2.0)
    assert session.recording_active is True
    assert session.stats.episodes_started == 1

    # Engage ONLY left arm via left_clutch_toggle; hands remain held!
    trig.pending.append(
        TriggerEvent(kind="left_clutch_toggle", stamp_s=1.10, source="usb_pedal")
    )
    cmd_l0 = session.step(1.10)
    assert cmd_l0 is not None
    assert session.arm_states == {"left": "engaged", "right": "clutched"}
    assert list(cmd_l0.arm_joints) == ["left_arm"]
    assert cmd_l0.arm_joints["left_arm"] == pytest.approx(left_robot_q, abs=1e-12)
    assert cmd_l0.hand_joints == {}

    # Un-clutch hands -> both hands stream independently even while right arm is clutched
    trig.pending.append(
        TriggerEvent(kind="hand_clutch_toggle", stamp_s=1.15, source="usb_pedal")
    )
    cmd_h_on = session.step(1.15)
    assert session.hands_clutched is False
    assert cmd_h_on is not None
    assert list(cmd_h_on.arm_joints) == ["left_arm"]
    assert set(cmd_h_on.hand_joints) == {"left_hand", "right_hand"}

    # Engage right arm -> both arms and hands stream
    trig.pending.append(
        TriggerEvent(kind="right_clutch_toggle", stamp_s=1.20, source="usb_pedal")
    )
    cmd_both = session.step(1.20)
    assert cmd_both is not None
    assert session.arm_states == {"left": "engaged", "right": "engaged"}
    assert set(cmd_both.arm_joints) == {"left_arm", "right_arm"}
    assert set(cmd_both.hand_joints) == {"left_hand", "right_hand"}
    assert cmd_both.arm_joints["right_arm"] == pytest.approx(right_robot_q, abs=1e-12)

    # Release ONLY left arm via left_clutch_toggle -> stops ONLY left_arm; hands keep streaming
    prev_stops = len(sink.stop_calls)
    prev_left_resets = left_ret.reset_count
    prev_right_resets = right_ret.reset_count
    trig.pending.append(
        TriggerEvent(kind="left_clutch_toggle", stamp_s=1.25, source="usb_pedal")
    )
    cmd_right_only = session.step(1.25)
    assert cmd_right_only is not None
    assert session.arm_states == {"left": "clutched", "right": "engaged"}
    assert list(cmd_right_only.arm_joints) == ["right_arm"]
    assert set(cmd_right_only.hand_joints) == {"left_hand", "right_hand"}
    assert len(sink.stop_calls) == prev_stops + 1
    assert sink.stop_calls[-1]["groups"] == ("left_arm",)
    assert left_ret.reset_count == prev_left_resets
    assert right_ret.reset_count == prev_right_resets

    # Reposition left GELLO far away while clutched, then re-engage -> re-anchors at new robot pose with zero jump
    arm_in.left_q = (3.5, 1.2, -2.0, 0.5, 0.8, -0.4, 1.1)
    new_left_robot_q = (0.3, -0.2, 0.1, -1.9, 0.0, 1.6, 0.2)
    sink.arm_joints["left_arm"] = new_left_robot_q
    trig.pending.append(
        TriggerEvent(kind="left_clutch_toggle", stamp_s=1.30, source="usb_pedal")
    )
    cmd_reanchor = session.step(1.30)
    assert cmd_reanchor is not None
    assert session.arm_states["left"] == "engaged"
    assert cmd_reanchor.arm_joints["left_arm"] == pytest.approx(
        new_left_robot_q, abs=1e-12
    )

    # Toggle hands clutched while BOTH arms stay engaged -> stops ONLY hand groups & resets retargeters
    prev_stops = len(sink.stop_calls)
    prev_left_resets = left_ret.reset_count
    prev_right_resets = right_ret.reset_count
    trig.pending.append(
        TriggerEvent(kind="hand_clutch_toggle", stamp_s=1.35, source="usb_pedal")
    )
    cmd_hands_held = session.step(1.35)
    assert session.hands_clutched is True
    assert cmd_hands_held is not None
    assert set(cmd_hands_held.arm_joints) == {"left_arm", "right_arm"}
    assert cmd_hands_held.hand_joints == {}
    assert len(sink.stop_calls) == prev_stops + 1
    assert set(sink.stop_calls[-1]["groups"]) == {"left_hand", "right_hand"}
    assert left_ret.reset_count == prev_left_resets + 1
    assert right_ret.reset_count == prev_right_resets + 1

    # Toggle hands back ON -> both hands resume
    trig.pending.append(
        TriggerEvent(kind="hand_clutch_toggle", stamp_s=1.40, source="usb_pedal")
    )
    cmd_hands_resumed = session.step(1.40)
    assert session.hands_clutched is False
    assert cmd_hands_resumed is not None
    assert set(cmd_hands_resumed.hand_joints) == {"left_hand", "right_hand"}

    # Toggle recording OFF via record_toggle -> episode completes with success
    trig.pending.append(
        TriggerEvent(kind="record_toggle", stamp_s=1.45, source="usb_pedal")
    )
    session.step(1.45)
    assert session.flush_recording_ops(timeout_s=2.0)
    assert session.recording_active is False
    assert session.stats.episodes_completed == 1
    assert sink.recording_stops[-1]["outcome"] == "success"

    # Verify recording marks captured arm and hand clutch_engaged / clutch_paused transitions
    arm_engaged = [
        m
        for m in sink.recording_marks
        if m["kind"] == "clutch_engaged" and m["payload"].get("target") == "arm"
    ]
    arm_paused = [
        m
        for m in sink.recording_marks
        if m["kind"] == "clutch_paused" and m["payload"].get("target") == "arm"
    ]
    hand_engaged = [
        m
        for m in sink.recording_marks
        if m["kind"] == "clutch_engaged" and m["payload"].get("target") == "hand"
    ]
    hand_paused = [
        m
        for m in sink.recording_marks
        if m["kind"] == "clutch_paused" and m["payload"].get("target") == "hand"
    ]
    assert len(arm_engaged) == 3
    assert len(arm_paused) == 1
    assert arm_paused[0]["payload"] == {
        "side": "left",
        "target": "arm",
        "source": "pedal",
    }
    assert len(hand_engaged) == 2
    assert len(hand_paused) == 1
    assert hand_paused[0]["payload"] == {
        "side": "both",
        "target": "hand",
        "source": "pedal",
    }

    session.close()


def test_independent_hand_teleop_while_arms_clutched() -> None:
    class _JointFakeSink(FakeControlSink):
        def __init__(self, arm_joints: dict[str, tuple[float, ...]]) -> None:
            super().__init__()
            self.arm_joints = dict(arm_joints)

        def observe(
            self, arm_groups: Sequence[str], hand_groups: Sequence[str]
        ) -> RobotStateSnapshot:
            self.observe_calls.append((tuple(arm_groups), tuple(hand_groups)))
            return RobotStateSnapshot(
                arm_poses={},
                arm_joints={
                    g: self.arm_joints[g] for g in arm_groups if g in self.arm_joints
                },
                hand_positions={},
                stamp_s=0.0,
            )

    class _JointArmInput:
        name = "test_gello"

        def start(self) -> None:
            pass

        def poll(self, now_s: float) -> dict[ArmSide, ArmJointSample]:
            return {
                "left": ArmJointSample(
                    "left", (0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.0), False, now_s
                ),
                "right": ArmJointSample(
                    "right", (0.2, -0.4, 0.1, -1.8, 0.0, 1.4, 0.1), False, now_s
                ),
            }

        def close(self) -> None:
            pass

    class _WujiHandInput:
        name = "test_wuji_hand"

        def start(self) -> None:
            pass

        def poll(self, now_s: float) -> dict[ArmSide, HandInputSample]:
            return {
                "left": HandInputSample(
                    "left",
                    tuple(f"l_{j}" for j in WUJI_UNPREFIXED_JOINTS),
                    (0.25,) * 20,
                    now_s,
                ),
                "right": HandInputSample(
                    "right",
                    tuple(f"r_{j}" for j in WUJI_UNPREFIXED_JOINTS),
                    (0.35,) * 20,
                    now_s,
                ),
            }

        def close(self) -> None:
            pass

    class _CountingRetargeter:
        name = "counting_retargeter"

        def __init__(self) -> None:
            self.reset_count = 0

        def reset(self) -> None:
            self.reset_count += 1

        def retarget(self, sample: Any, _hand_prof: Any) -> tuple[float, ...] | None:
            return tuple(sample.positions)

    left_q = (0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.0)
    right_q = (0.2, -0.4, 0.1, -1.8, 0.0, 1.4, 0.1)
    sink = _JointFakeSink({"left_arm": left_q, "right_arm": right_q})
    arm_in = _JointArmInput()
    hand_in = _WujiHandInput()
    left_ret = _CountingRetargeter()
    right_ret = _CountingRetargeter()
    trig = FakeTriggerSource(name="usb_pedal")

    cfg = SessionConfig(
        start_clutched=True,
        require_grip=True,
        joint_arm_mapping=JointArmMappingConfig(
            mode="relative",
            one_euro=OneEuroConfig(min_cutoff=0.0),
        ),
    )
    session = TeleopSession(
        FRANKA_WUJI_PROFILE,
        cfg,
        sink,
        arm_input=arm_in,
        hand_input=hand_in,
        triggers=(trig,),
        hand_retargeters={"left": left_ret, "right": right_ret},
    )
    session.start()

    # 1. Start clutched: neither arms nor hands move.
    assert session.step(1.0) is None
    assert session.arm_states == {"left": "clutched", "right": "clutched"}
    assert session.hands_clutched is True

    # 2. Toggle hands ON while both arms remain clutched -> both hands move, zero arm commands.
    trig.emit(TriggerEvent(kind="hand_clutch_toggle", stamp_s=1.05, source="usb_pedal"))
    cmd_hands_only = session.step(1.05)
    assert cmd_hands_only is not None
    assert session.hands_clutched is False
    assert session.arm_states == {"left": "clutched", "right": "clutched"}
    assert cmd_hands_only.arm_joints == {}
    assert cmd_hands_only.arm_poses == {}
    assert set(cmd_hands_only.hand_joints) == {"left_hand", "right_hand"}
    assert cmd_hands_only.hand_joints["left_hand"] == pytest.approx((0.25,) * 20)
    assert cmd_hands_only.hand_joints["right_hand"] == pytest.approx((0.35,) * 20)
    assert sink.observe_calls == []

    # 3. Engage left arm, then toggle left_clutch_toggle OFF -> stops left_arm ONLY, hands keep moving.
    trig.emit(TriggerEvent(kind="left_clutch_toggle", stamp_s=1.10, source="usb_pedal"))
    cmd_left_and_hands = session.step(1.10)
    assert cmd_left_and_hands is not None
    assert list(cmd_left_and_hands.arm_joints) == ["left_arm"]
    assert set(cmd_left_and_hands.hand_joints) == {"left_hand", "right_hand"}

    trig.emit(TriggerEvent(kind="left_clutch_toggle", stamp_s=1.15, source="usb_pedal"))
    cmd_hands_still_on = session.step(1.15)
    assert cmd_hands_still_on is not None
    assert session.arm_states == {"left": "clutched", "right": "clutched"}
    assert cmd_hands_still_on.arm_joints == {}
    assert set(cmd_hands_still_on.hand_joints) == {"left_hand", "right_hand"}
    assert sink.stop_calls[-1]["groups"] == ("left_arm",)
    assert left_ret.reset_count == 0
    assert right_ret.reset_count == 0

    # 4. Engage right arm, then toggle hand_clutch_toggle OFF -> stops hands ONLY, right arm keeps moving.
    trig.emit(
        TriggerEvent(kind="right_clutch_toggle", stamp_s=1.20, source="usb_pedal")
    )
    cmd_right_and_hands = session.step(1.20)
    assert cmd_right_and_hands is not None
    assert list(cmd_right_and_hands.arm_joints) == ["right_arm"]
    assert set(cmd_right_and_hands.hand_joints) == {"left_hand", "right_hand"}

    trig.emit(TriggerEvent(kind="hand_clutch_toggle", stamp_s=1.25, source="usb_pedal"))
    cmd_right_only = session.step(1.25)
    assert cmd_right_only is not None
    assert session.hands_clutched is True
    assert session.arm_states == {"left": "clutched", "right": "engaged"}
    assert list(cmd_right_only.arm_joints) == ["right_arm"]
    assert cmd_right_only.hand_joints == {}
    assert set(sink.stop_calls[-1]["groups"]) == {"left_hand", "right_hand"}
    assert left_ret.reset_count == 1
    assert right_ret.reset_count == 1

    # 5. Global stop trigger stops all active groups cleanly.
    trig.emit(TriggerEvent(kind="stop", stamp_s=1.30, source="keyboard"))
    assert session.step(1.30) is None
    assert session.phase == "stopped"
    assert session.arm_states == {"left": "clutched", "right": "clutched"}
    assert session.hands_clutched is True
    assert set(sink.stop_calls[-1]["groups"]) == {
        "left_arm",
        "right_arm",
        "left_hand",
        "right_hand",
    }
    session.close()


class _ResilientFakeSink(FakeControlSink):
    """FakeControlSink with programmable failures, disconnect tracking, and tool calls."""

    def __init__(
        self,
        *,
        tools: Sequence[str] = (),
        connect_failures: int = 0,
        arm_joints: dict[str, tuple[float, ...]] | None = None,
    ) -> None:
        super().__init__()
        self.tools: tuple[str, ...] = tuple(tools)
        self.connect_failures_remaining = connect_failures
        self.connect_attempts = 0
        self.disconnect_calls = 0
        self.tool_calls: list[tuple[str, dict[str, Any]]] = []
        self.tool_errors: dict[str, Exception] = {}
        self.send_error: Exception | None = None
        self.stop_error: Exception | None = None
        self.observe_error: Exception | None = None
        self._lease_error: Exception | None = None
        self.arm_joints: dict[str, tuple[float, ...]] = dict(arm_joints or {})

    @property
    def lease_error(self) -> Exception | None:
        return self._lease_error

    def connect(self) -> None:
        from stator.core.errors import StatorTransportError

        self.connect_attempts += 1
        if self.connect_failures_remaining > 0:
            self.connect_failures_remaining -= 1
            raise StatorTransportError("Channel unavailable")
        self.connected = True

    def disconnect(self) -> None:
        self.disconnect_calls += 1
        self.connected = False
        self.lease_held = False

    def list_tools(self) -> tuple[str, ...]:
        return self.tools

    def call_tool(
        self, name: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        args = dict(payload or {})
        self.tool_calls.append((name, args))
        err = self.tool_errors.get(name)
        if err is not None:
            raise err
        return {"success": True, "message": f"{name} ok"}

    def observe(
        self, arm_groups: Sequence[str], hand_groups: Sequence[str]
    ) -> RobotStateSnapshot:
        if self.observe_error is not None:
            err = self.observe_error
            self.observe_error = None
            raise err
        if self.arm_joints:
            self.observe_calls.append((tuple(arm_groups), tuple(hand_groups)))
            return RobotStateSnapshot(
                arm_poses={},
                arm_joints={
                    g: self.arm_joints[g] for g in arm_groups if g in self.arm_joints
                },
                hand_positions={},
                stamp_s=1.0,
            )
        return super().observe(arm_groups, hand_groups)

    def send_servo(self, command: TeleopCommand) -> None:
        if self.send_error is not None:
            err = self.send_error
            self.send_error = None
            raise err
        super().send_servo(command)

    def stop(
        self, level: str = "controlled_stop", groups: Sequence[str] | None = None
    ) -> None:
        super().stop(level, groups)
        if self.stop_error is not None:
            err = self.stop_error
            self.stop_error = None
            raise err


def _wait_step_until(
    session: TeleopSession,
    predicate: Any,
    *,
    tick_s: float = 1.0,
    timeout_s: float = 2.0,
) -> bool:
    import time

    deadline = time.monotonic() + timeout_s
    t = tick_s
    while time.monotonic() < deadline:
        session.step(t)
        if predicate():
            return True
        time.sleep(0.005)
        t += 0.005
    return bool(predicate())


def test_wait_for_server_starts_nonblocking_retries_and_connects_clutched() -> None:
    sink = _ResilientFakeSink(
        tools=("arm.left.recover", "arm.right.recover"),
        connect_failures=1,
    )
    arm_in = FakeArmInput()
    hand_in = FakeHandInput()
    trig = FakeTriggerSource(name="keyboard")

    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            wait_for_server=True,
            reconnect_interval_s=1.0,
            start_clutched=True,
        ),
        sink,
        arm_input=arm_in,
        hand_input=hand_in,
        triggers=(trig,),
    )
    session.start()
    try:
        # Local inputs and triggers started immediately even before server connects
        assert arm_in.started is True
        assert hand_in.started is True
        assert trig.started is True
        assert session.phase == "connecting"
        assert session.connection_state == "connecting"

        # First connect attempt fails -> transitions cleanly to reconnecting
        assert _wait_step_until(
            session,
            lambda: session.connection_state == "reconnecting",
            tick_s=10.0,
        )
        snap = session.snapshot()
        assert snap.connection_state == "reconnecting"
        assert snap.connection_error is not None
        assert "StatorTransportError" in snap.connection_error
        assert snap.next_retry_s is not None and snap.next_retry_s > 0.0
        assert sink.sent_commands == []
        assert sink.disconnect_calls >= 1

        # While disconnected before retry deadline, step returns empty TeleopCommand
        cmd_disc = session.step(10.2)
        assert cmd_disc is not None and cmd_disc.is_empty()
        assert sink.sent_commands == []
        assert sink.connect_attempts == 1

        # After retry interval elapses, retries automatically and connects safely clutched
        assert _wait_step_until(
            session,
            lambda: session.connection_state == "connected",
            tick_s=12.0,
        )
        assert session.phase == "running"
        assert session.available_tools == ("arm.left.recover", "arm.right.recover")
        assert session.arm_states == {"left": "clutched", "right": "clutched"}
        assert session.hands_clutched is True
        assert sink.connect_attempts == 2
    finally:
        session.close()


def test_clean_stop_exit_while_disconnected() -> None:
    sink = _ResilientFakeSink(connect_failures=99)
    arm_in = FakeArmInput()
    trig = FakeTriggerSource(name="keyboard")
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(wait_for_server=True, reconnect_interval_s=5.0, rate_hz=100.0),
        sink,
        arm_input=arm_in,
        triggers=(trig,),
    )
    trig.emit(TriggerEvent(kind="stop", stamp_s=1.0, source="keyboard"))
    stats = session.run(max_ticks=10)
    assert stats.ticks == 1
    assert session.phase == "stopped"
    assert arm_in.started is True
    assert arm_in.closed is True
    assert trig.closed is True
    assert sink.closed is True


def test_mid_session_non_transport_fault_clutches_and_keeps_session_alive() -> None:
    from stator.core.errors import StatorMotionError, StatorTimeoutUnknownError

    sink = _ResilientFakeSink()
    arm_in = FakeArmInput()
    trig = FakeTriggerSource(name="keyboard")
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(require_grip=True),
        sink,
        arm_input=arm_in,
        triggers=(trig,),
    )
    session.start()
    try:
        arm_in.samples = {
            "left": ArmInputSample(
                "left", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=-1.0
            ),
        }
        assert session.step(1.0) is not None
        assert session.arm_states["left"] == "engaged"

        # Non-transport motion error on send_servo clutches arm & stays alive
        sink.send_error = StatorMotionError("Franka reflex triggered")
        assert session.step(1.02) is None
        assert session.phase == "running"
        assert session.connection_state == "connected"
        assert session.arm_states["left"] == "clutched"
        events_text = " | ".join(ev.message for ev in session.snapshot().events)
        assert "press 'f' to recover" in events_text

        # Non-transport StatorTimeoutUnknownError on stop does NOT crash
        trig.emit(TriggerEvent(kind="clutch_hold", stamp_s=1.04, source="keyboard"))
        assert session.step(1.04) is not None
        sink.stop_error = StatorTimeoutUnknownError("Stop confirmation timed out")
        trig.emit(TriggerEvent(kind="clutch_release", stamp_s=1.06, source="keyboard"))
        assert session.step(1.06) is None
        assert session.phase == "running"
        assert session.connection_state == "connected"
        assert session.arm_states["left"] == "clutched"
        assert any(
            "Stop confirmation timed out" in ev.message
            for ev in session.snapshot().events
        )
    finally:
        session.close()


def test_mid_session_transport_drop_and_lease_error_reconnect_clutched() -> None:
    from stator.core.errors import StatorTransportError

    sink = _ResilientFakeSink()
    arm_in = FakeArmInput()
    trig = FakeTriggerSource(name="keyboard")
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            require_grip=True, start_clutched=False, reconnect_interval_s=0.5
        ),
        sink,
        arm_input=arm_in,
        triggers=(trig,),
    )
    session.start()
    try:
        arm_in.samples = {
            "left": ArmInputSample(
                "left", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=-1.0
            ),
        }
        assert session.step(1.0) is not None
        assert session.arm_states["left"] == "engaged"

        # Mid-session StatorTransportError -> clutches locally, disconnects, transitions to reconnecting
        sink.send_error = StatorTransportError("gRPC UNAVAILABLE")
        cmd = session.step(1.05)
        assert cmd is not None and cmd.is_empty()
        assert session.connection_state == "reconnecting"
        assert session.phase == "connecting"
        assert session.arm_states == {"left": "clutched", "right": "clutched"}
        assert session.hands_clutched is True

        # Trigger manual reconnect ('x') -> reconnects and keeps arms safely clutched (no jump!)
        trig.emit(TriggerEvent(kind="reconnect", stamp_s=1.1, source="keyboard"))
        assert _wait_step_until(
            session,
            lambda: session.connection_state == "connected",
            tick_s=1.1,
        )
        assert session.phase == "running"
        assert session.arm_states == {"left": "clutched", "right": "clutched"}
        assert session.hands_clutched is True

        # Lease error on sink also transitions cleanly to reconnecting
        sink._lease_error = RuntimeError("lease renewal failed")
        cmd_lease = session.step(2.0)
        assert cmd_lease is not None and cmd_lease.is_empty()
        assert session.connection_state == "reconnecting"
    finally:
        session.close()


def test_recover_arms_clutches_and_invokes_recover_tools_in_background() -> None:
    sink = _ResilientFakeSink(tools=("arm.left.recover", "arm.right.recover"))
    arm_in = FakeArmInput()
    trig = FakeTriggerSource(name="keyboard")
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(require_grip=True),
        sink,
        arm_input=arm_in,
        triggers=(trig,),
    )
    session.start()
    try:
        arm_in.samples = {
            "left": ArmInputSample(
                "left", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=-1.0
            ),
        }
        assert session.step(1.0) is not None
        assert session.arm_states["left"] == "engaged"

        trig.emit(TriggerEvent(kind="recover_arms", stamp_s=1.05, source="keyboard"))
        session.step(1.05)
        # Immediately clutched locally for safety
        assert session.arm_states == {"left": "clutched", "right": "clutched"}

        assert _wait_step_until(
            session,
            lambda: session.pending_action is None and len(sink.tool_calls) == 2,
            tick_s=1.1,
        )
        assert sink.tool_calls == [
            ("arm.left.recover", {}),
            ("arm.right.recover", {}),
        ]
        assert any("arm.left.recover" in ev.message for ev in session.snapshot().events)
    finally:
        session.close()

    # Workcell without recover tools logs clear warning without crashing
    no_tools_sink = _ResilientFakeSink(tools=())
    trig2 = FakeTriggerSource(name="keyboard")
    session2 = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(),
        no_tools_sink,
        triggers=(trig2,),
    )
    session2.start()
    try:
        trig2.emit(TriggerEvent(kind="recover_arms", stamp_s=1.0, source="keyboard"))
        session2.step(1.0)
        assert any(
            "No arm.*.recover tools exposed" in ev.message
            for ev in session2.snapshot().events
        )
    finally:
        session2.close()


def test_teach_toggle_free_drive_guard_exit_and_close_teardown() -> None:
    sink = _ResilientFakeSink(tools=("arm.left.free_drive", "arm.right.free_drive"))
    arm_in = FakeArmInput()
    trig = FakeTriggerSource(name="keyboard")
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(require_grip=True),
        sink,
        arm_input=arm_in,
        triggers=(trig,),
    )
    session.start()
    try:
        arm_in.samples = {
            "left": ArmInputSample(
                "left", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=-1.0
            ),
        }
        assert session.step(1.0) is not None
        assert session.arm_states["left"] == "engaged"

        # Enable teach mode (g) -> clutches arms & calls free_drive with {"data": True}
        trig.emit(TriggerEvent(kind="teach_toggle", stamp_s=1.05, source="keyboard"))
        session.step(1.05)
        assert session.arm_states == {"left": "clutched", "right": "clutched"}
        assert _wait_step_until(
            session,
            lambda: (
                session.free_drive_active is True and session.pending_action is None
            ),
            tick_s=1.1,
        )
        assert sink.tool_calls == [
            ("arm.left.free_drive", {"data": True}),
            ("arm.right.free_drive", {"data": True}),
        ]
        snap = session.snapshot()
        assert snap.free_drive_active is True
        assert snap.arms["left"].free_drive is True
        assert snap.arms["right"].free_drive is True

        # Safety guard: all arm engage triggers ignored while in teach mode
        for kind in (
            "left_clutch_toggle",
            "right_clutch_toggle",
            "clutch_toggle",
            "clutch_hold",
        ):
            trig.emit(TriggerEvent(kind=kind, stamp_s=1.2, source="keyboard"))
            session.step(1.2)
            assert session.arm_states == {"left": "clutched", "right": "clutched"}
        assert any(
            "Exit teach mode (g) before engaging arms" in ev.message
            for ev in session.snapshot().events
        )

        # Disable teach mode (g) -> calls free_drive with {"data": False}, arms stay clutched
        trig.emit(TriggerEvent(kind="teach_toggle", stamp_s=1.3, source="keyboard"))
        assert _wait_step_until(
            session,
            lambda: (
                session.free_drive_active is False and session.pending_action is None
            ),
            tick_s=1.3,
        )
        assert sink.tool_calls[-2:] == [
            ("arm.left.free_drive", {"data": False}),
            ("arm.right.free_drive", {"data": False}),
        ]
        assert session.arm_states == {"left": "clutched", "right": "clutched"}

        # Re-enable teach mode and verify close() best-effort disables free_drive
        trig.emit(TriggerEvent(kind="teach_toggle", stamp_s=1.4, source="keyboard"))
        assert _wait_step_until(
            session,
            lambda: (
                session.free_drive_active is True and session.pending_action is None
            ),
            tick_s=1.4,
        )
        calls_before_close = len(sink.tool_calls)
    finally:
        session.close()

    assert sink.tool_calls[calls_before_close:] == [
        ("arm.left.free_drive", {"data": False}),
        ("arm.right.free_drive", {"data": False}),
    ]
    assert session.free_drive_active is False


def test_cli_run_forwards_task_operator_and_sidecar_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sidecar_dir = tmp_path / "bronze_sidecars"
    run_sink = FakeControlSink()
    monkeypatch.setattr(
        cli_main_module,
        "StatorControlSink",
        lambda **_kwargs: run_sink,
    )
    rc = cli_main(
        [
            "run",
            "--target",
            "sim:50051",
            "--profile",
            "tianji-sharpa",
            "--arm-input",
            "none",
            "--hand-input",
            "none",
            "--trigger",
            "none",
            "--rate-hz",
            "200",
            "--max-ticks",
            "2",
            "--record",
            "--run-id",
            "ep_bronze_01",
            "--task",
            "pick and place red cube",
            "--task-id",
            "pick_place_cube_v1",
            "--operator-id",
            "op_alice",
            "--sidecar-dir",
            str(sidecar_dir),
            "--no-tui",
        ]
    )
    assert rc == 0
    _ = json.loads(capsys.readouterr().out)

    expected_sidecar = str((sidecar_dir / "ep_bronze_01.jsonl").resolve())
    assert len(run_sink.recording_starts) == 1
    start_call = run_sink.recording_starts[0]
    assert start_call["run_id"] == "ep_bronze_01"
    assert start_call["task"] == "pick and place red cube"
    assert start_call["task_id"] == "pick_place_cube_v1"
    assert start_call["operator_id"] == "op_alice"
    assert start_call["metadata"]["teleop_sidecar_path"] == expected_sidecar

    assert len(run_sink.recording_stops) == 1
    assert (
        run_sink.recording_stops[0]["metadata_update"]["teleop_sidecar_path"]
        == expected_sidecar
    )

    # Omitting --task / --task-id / --operator-id omits them from start_recording (older gateway compat)
    compat_sink = FakeControlSink()
    monkeypatch.setattr(
        cli_main_module,
        "StatorControlSink",
        lambda **_kwargs: compat_sink,
    )
    rc2 = cli_main(
        [
            "run",
            "--target",
            "sim:50051",
            "--profile",
            "tianji-sharpa",
            "--arm-input",
            "none",
            "--hand-input",
            "none",
            "--trigger",
            "none",
            "--rate-hz",
            "200",
            "--max-ticks",
            "2",
            "--record",
            "--no-tui",
        ]
    )
    assert rc2 == 0
    _ = json.loads(capsys.readouterr().out)
    assert "task" not in compat_sink.recording_starts[0]
    assert "task_id" not in compat_sink.recording_starts[0]
    assert "operator_id" not in compat_sink.recording_starts[0]
    assert "teleop_sidecar_path" not in compat_sink.recording_starts[0]["metadata"]
    assert (
        "teleop_sidecar_path" not in compat_sink.recording_stops[0]["metadata_update"]
    )


def test_sidecar_linkage_for_server_generated_and_explicit_run_ids(
    tmp_path: Path,
) -> None:
    sidecar_dir = tmp_path / "nested" / "sidecars"
    sink = FakeControlSink()
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=False,
                task="fold towel",
                task_id="fold_towel_v2",
                operator_id="op_bob",
                sidecar_dir=sidecar_dir,
            )
        ),
        sink,
    )
    session.start()
    try:
        # 1. Server-generated run_id (run_id=None): not guessed on start, resolved & linked on stop
        session.start_episode()
        assert "teleop_sidecar_path" not in sink.recording_starts[0]["metadata"]
        assert sink.recording_starts[0]["task"] == "fold towel"
        assert sink.recording_starts[0]["task_id"] == "fold_towel_v2"
        assert sink.recording_starts[0]["operator_id"] == "op_bob"
        session.stop_episode(outcome="success")

        expected_gen = str((sidecar_dir / "run_001.jsonl").resolve())
        assert (
            sink.recording_stops[0]["metadata_update"]["teleop_sidecar_path"]
            == expected_gen
        )
        assert Path(expected_gen).exists()

        # 2. Explicit run_id: linked on both start_recording metadata and stop_recording metadata_update
        session.start_episode(run_id="explicit_42")
        expected_exp = str((sidecar_dir / "explicit_42.jsonl").resolve())
        assert (
            sink.recording_starts[1]["metadata"]["teleop_sidecar_path"] == expected_exp
        )
        session.stop_episode(outcome="success")
        assert (
            sink.recording_stops[1]["metadata_update"]["teleop_sidecar_path"]
            == expected_exp
        )
        assert Path(expected_exp).exists()
    finally:
        session.close()


def test_recording_markers_only_on_transitions_and_never_when_idle() -> None:
    sink = _ResilientFakeSink(
        tools=(
            "arm.left.recover",
            "arm.right.recover",
            "arm.left.free_drive",
            "arm.right.free_drive",
        )
    )
    arm_in = FakeArmInput()
    hand_in = FakeHandInput()
    trig = FakeTriggerSource(name="keyboard")
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(start_clutched=True, require_grip=True),
        sink,
        arm_input=arm_in,
        hand_input=hand_in,
        triggers=(trig,),
    )
    session.start()
    try:
        arm_in.samples = {
            "left": ArmInputSample(
                "left", Pose("torso", 0.0, 0.0, 0.0), gripped=False, stamp_s=-1.0
            ),
            "right": ArmInputSample(
                "right", Pose("torso", 0.0, 0.0, 0.0), gripped=False, stamp_s=-1.0
            ),
        }

        # While NOT recording: clutch, hand toggle, recovery, and free-drive emit ZERO markers
        trig.emit(
            TriggerEvent(kind="left_clutch_toggle", stamp_s=1.0, source="usb_pedal")
        )
        session.step(1.0)
        trig.emit(
            TriggerEvent(kind="hand_clutch_toggle", stamp_s=1.02, source="keyboard")
        )
        session.step(1.02)
        trig.emit(TriggerEvent(kind="recover_arms", stamp_s=1.04, source="keyboard"))
        assert _wait_step_until(
            session,
            lambda: session.pending_action is None and len(sink.tool_calls) == 2,
            tick_s=1.04,
        )
        trig.emit(TriggerEvent(kind="teach_toggle", stamp_s=1.2, source="keyboard"))
        assert _wait_step_until(
            session,
            lambda: (
                session.free_drive_active is True and session.pending_action is None
            ),
            tick_s=1.2,
        )
        trig.emit(TriggerEvent(kind="teach_toggle", stamp_s=1.4, source="keyboard"))
        assert _wait_step_until(
            session,
            lambda: (
                session.free_drive_active is False and session.pending_action is None
            ),
            tick_s=1.4,
        )
        assert sink.recording_marks == []

        # Start recording: emit markers ONLY on actual state transitions, never per tick
        session.start_episode(run_id="ep_markers")

        # Engage left arm once, then run multiple steady ticks + redundant clutch_hold -> only 1 marker
        trig.emit(
            TriggerEvent(
                kind="clutch_hold", stamp_s=2.0, side="left", source="usb_pedal"
            )
        )
        session.step(2.0)
        for i in range(5):
            session.step(2.02 + 0.02 * i)
        trig.emit(
            TriggerEvent(
                kind="clutch_hold", stamp_s=2.14, side="left", source="usb_pedal"
            )
        )
        session.step(2.14)

        # Release left arm once, then redundant clutch_release -> only 1 pause marker
        trig.emit(
            TriggerEvent(
                kind="clutch_release", stamp_s=2.16, side="left", source="usb_pedal"
            )
        )
        session.step(2.16)
        trig.emit(
            TriggerEvent(
                kind="clutch_release", stamp_s=2.18, side="left", source="usb_pedal"
            )
        )
        session.step(2.18)

        # Hand clutch toggle OFF -> ON -> OFF (hands started LIVE from idle toggle above -> toggle pauses then engages)
        assert session.hands_clutched is False
        trig.emit(
            TriggerEvent(kind="hand_clutch_toggle", stamp_s=2.20, source="keyboard")
        )
        session.step(2.20)
        trig.emit(
            TriggerEvent(kind="hand_clutch_toggle", stamp_s=2.22, source="keyboard")
        )
        session.step(2.22)

        # Arm fault recovery (success)
        prev_calls = len(sink.tool_calls)
        trig.emit(TriggerEvent(kind="recover_arms", stamp_s=2.24, source="keyboard"))
        assert _wait_step_until(
            session,
            lambda: (
                session.pending_action is None
                and len(sink.tool_calls) == prev_calls + 2
            ),
            tick_s=2.24,
        )

        # Arm fault recovery (partial failure -> ok=False)
        sink.tool_errors["arm.right.recover"] = RuntimeError("brake fault")
        prev_calls = len(sink.tool_calls)
        trig.emit(TriggerEvent(kind="recover_arms", stamp_s=2.50, source="keyboard"))
        assert _wait_step_until(
            session,
            lambda: (
                session.pending_action is None
                and len(sink.tool_calls) == prev_calls + 2
            ),
            tick_s=2.50,
        )
        sink.tool_errors.clear()

        # Free-drive teach enter -> exit
        trig.emit(TriggerEvent(kind="teach_toggle", stamp_s=2.80, source="keyboard"))
        assert _wait_step_until(
            session,
            lambda: (
                session.free_drive_active is True and session.pending_action is None
            ),
            tick_s=2.80,
        )
        trig.emit(TriggerEvent(kind="teach_toggle", stamp_s=3.00, source="keyboard"))
        assert _wait_step_until(
            session,
            lambda: (
                session.free_drive_active is False and session.pending_action is None
            ),
            tick_s=3.00,
        )

        session.stop_episode(outcome="success")

        expected = [
            ("episode_start", {"collection_mode": "teleop", "run_id": "ep_markers"}),
            ("clutch_engaged", {"side": "left", "target": "arm", "source": "pedal"}),
            ("clutch_paused", {"side": "left", "target": "arm", "source": "pedal"}),
            ("clutch_paused", {"side": "both", "target": "hand", "source": "keyboard"}),
            (
                "clutch_engaged",
                {"side": "both", "target": "hand", "source": "keyboard"},
            ),
            ("arm_recovery_started", {"side": "both", "source": "keyboard"}),
            ("arm_recovery_completed", {"side": "both", "ok": True}),
            ("arm_recovery_started", {"side": "both", "source": "keyboard"}),
            ("arm_recovery_completed", {"side": "both", "ok": False}),
            ("free_drive_entered", {"side": "both", "ok": True}),
            ("free_drive_exited", {"side": "both", "ok": True}),
            ("episode_end", {"outcome": "success", "run_id": "ep_markers"}),
        ]
        observed = [(m["kind"], m["payload"]) for m in sink.recording_marks]
        assert observed == expected
    finally:
        session.close()


def test_recording_marker_failures_and_slow_rpc_never_crash_or_stall_loop() -> None:
    import time

    class _SlowFailingMarkSink(FakeControlSink):
        def __init__(self) -> None:
            super().__init__()
            self.mark_delay_s = 0.0
            self.fail_marks = False

        def mark_recording(
            self,
            kind: str,
            payload: Mapping[str, Any] | None = None,
            *,
            expected_run_id: str | None = None,
        ) -> dict[str, Any]:
            if self.mark_delay_s > 0.0:
                time.sleep(self.mark_delay_s)
            if self.fail_marks:
                raise RuntimeError(f"transient marker RPC failure for {kind}")
            return super().mark_recording(
                kind, payload, expected_run_id=expected_run_id
            )

    sink = _SlowFailingMarkSink()
    arm_in = FakeArmInput()
    trig = FakeTriggerSource(name="usb_pedal")
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(start_clutched=True, require_grip=True),
        sink,
        arm_input=arm_in,
        triggers=(trig,),
    )
    session.start()
    try:
        arm_in.samples = {
            "left": ArmInputSample(
                "left", Pose("torso", 0.0, 0.0, 0.0), gripped=False, stamp_s=-1.0
            ),
        }
        session.start_episode(run_id="ep_nonblock")

        # 1. Slow 250ms mark_recording RPC must not block step()
        sink.mark_delay_s = 0.25
        trig.emit(
            TriggerEvent(kind="left_clutch_toggle", stamp_s=1.0, source="usb_pedal")
        )
        t0 = time.perf_counter()
        cmd = session.step(1.0)
        elapsed_s = time.perf_counter() - t0
        assert cmd is not None
        assert elapsed_s < 0.05, (
            f"step() stalled on mark_recording RPC: {elapsed_s:.3f}s"
        )

        # Wait for slow marker to complete cleanly, then test transient failures
        assert _wait_step_until(
            session,
            lambda: any(m["kind"] == "clutch_engaged" for m in sink.recording_marks),
            tick_s=1.05,
        )

        # 2. Transient mark_recording failure logs warning and never crashes or drops episode stop
        sink.mark_delay_s = 0.0
        sink.fail_marks = True
        trig.emit(
            TriggerEvent(kind="left_clutch_toggle", stamp_s=2.0, source="usb_pedal")
        )
        session.step(2.0)
        assert session.phase == "running"
        assert session.recording_active is True

        res = session.stop_episode(outcome="success")
        assert res is not None
        assert session.recording_active is False
        assert len(sink.recording_stops) == 1
        assert any(
            "Marker clutch_paused failed" in ev.message
            for ev in session.snapshot().events
        )
    finally:
        session.close()


def test_f5_step_never_blocks_on_recording_start_stop_and_drain(
    tmp_path: Path,
) -> None:
    """F5: Episode start/stop RPCs and sidecar drains run off-tick on RecordingCoordinator."""
    import time

    class _SlowRecordingSink(FakeControlSink):
        def __init__(self) -> None:
            super().__init__()
            self.start_delay_s = 0.25
            self.stop_delay_s = 0.25

        def start_recording(self, **kwargs: Any) -> dict[str, Any]:
            time.sleep(self.start_delay_s)
            return super().start_recording(**kwargs)

        def stop_recording(self, **kwargs: Any) -> dict[str, Any]:
            time.sleep(self.stop_delay_s)
            return super().stop_recording(**kwargs)

    sink = _SlowRecordingSink()
    arm_in = FakeArmInput()
    trig = FakeTriggerSource()
    arm_in.samples = {
        "left": ArmInputSample(
            "left", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=1.0
        )
    }
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            rate_hz=60.0,
            require_grip=True,
            recording=RecordingConfig(enabled=False, sidecar_dir=tmp_path / "sc"),
        ),
        sink,
        arm_input=arm_in,
        triggers=(trig,),
    )
    session.start()
    try:
        # 1. Slow 250ms start_recording RPC must not block step()
        trig.emit(TriggerEvent(kind="episode_start", stamp_s=1.0, source="pedal"))
        t0 = time.perf_counter()
        cmd = session.step(1.0)
        start_elapsed = time.perf_counter() - t0
        assert cmd is not None
        assert start_elapsed < 0.05, (
            f"step() stalled on episode_start RPC: {start_elapsed:.3f}s"
        )
        assert session.flush_recording_ops(timeout_s=2.0)
        assert session.recording_active is True

        # 2. Slow 250ms stop_recording + drain must not block step()
        trig.emit(TriggerEvent(kind="episode_success", stamp_s=1.05, source="pedal"))
        arm_in.samples = {
            "left": ArmInputSample(
                "left", Pose("torso", 0.01, 0.0, 0.0), gripped=True, stamp_s=1.05
            )
        }
        t1 = time.perf_counter()
        cmd2 = session.step(1.05)
        stop_elapsed = time.perf_counter() - t1
        assert cmd2 is not None
        assert stop_elapsed < 0.05, (
            f"step() stalled on episode_success RPC: {stop_elapsed:.3f}s"
        )
        assert session.flush_recording_ops(timeout_s=2.0)
        assert session.recording_active is False
        assert session.stats.episodes_completed == 1
    finally:
        session.close()


def test_f5_request_hold_and_close_cancel_stalled_servo_lock_free() -> None:
    """F5: Lock-free cancel_servo() unblocks a stalled send_servo() on hold and shutdown."""
    import threading
    import time

    from stator.core.errors import StatorTransportError

    class _StallableServoSink(FakeControlSink):
        def __init__(self) -> None:
            super().__init__()
            self.send_started = threading.Event()
            self.cancelled = threading.Event()
            self.cancel_calls = 0

        def send_servo(self, command: TeleopCommand) -> None:
            del command
            self.send_started.set()
            if self.cancelled.wait(timeout=2.0):
                raise StatorTransportError("StreamExecute stream cancelled")
            raise TimeoutError("servo send was never cancelled")

        def cancel_servo(self, *, only_if_in_flight: bool = False) -> None:
            del only_if_in_flight
            self.cancel_calls += 1
            self.cancelled.set()

    sink = _StallableServoSink()
    arm_in = FakeArmInput()
    arm_in.samples = {
        "left": ArmInputSample(
            "left", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=1.0
        )
    }
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(require_grip=True),
        sink,
        arm_input=arm_in,
    )
    session.start()
    try:
        step_done = threading.Event()

        def _run_step() -> None:
            session.step(1.0)
            step_done.set()

        th = threading.Thread(target=_run_step, daemon=True)
        th.start()
        assert sink.send_started.wait(timeout=1.0)

        # request_hold() from an external thread cancels the stalled servo immediately
        t0 = time.perf_counter()
        session.request_hold(reason="e_stop_test", timeout_s=0.05)
        assert step_done.wait(timeout=1.0)
        elapsed = time.perf_counter() - t0
        th.join(timeout=1.0)
        assert sink.cancel_calls >= 1
        assert elapsed < 0.5
    finally:
        session.close()


def test_r07_cancel_episode_reconciles_backend_state_and_retains_uncertain_run() -> (
    None
):
    """R07: Failed cancel retains run tracking when backend is still active or unknown, clears if terminal."""

    class _CancelReconcileSink(FakeControlSink):
        def __init__(self) -> None:
            super().__init__()
            self.fail_cancel: bool = True
            self.backend_status: dict[str, Any] | None = {
                "recording": True,
                "state": "recording",
                "active_run_id": "ep_r07",
            }
            self.cancel_calls: list[tuple[str | None, str | None]] = []
            self.released_resources: list[str] = []

        def cancel_recording(
            self, *, expected_run_id: str | None = None, reason: str | None = None
        ) -> dict[str, Any]:
            self.cancel_calls.append((expected_run_id, reason))
            if self.fail_cancel:
                raise RuntimeError("backend rejected cancel")
            return {"ok": True, "state": "canceled", "run_id": expected_run_id}

        def status_recording(self, *, run_id: str = "") -> dict[str, Any]:
            del run_id
            if self.backend_status is None:
                raise RuntimeError("status unavailable")
            return dict(self.backend_status)

        def release_lease(self, *, resource: str = "body") -> None:
            self.released_resources.append(resource)
            super().release_lease(resource=resource)

    sink = _CancelReconcileSink()
    session = TeleopSession(TIANJI_SHARPA_PROFILE, SessionConfig(), sink)
    session.start()
    try:
        session.start_episode(run_id="ep_r07")
        assert session.recording_active is True
        assert session.active_run_id == "ep_r07"

        # 1. Cancel fails while backend still reports ep_r07 active -> retained for retry
        with pytest.raises(RuntimeError, match="backend rejected cancel"):
            session.cancel_episode(reason="op_abort")
        assert session.recording_active is True
        assert session.active_run_id == "ep_r07"
        with pytest.raises(RuntimeError, match="already active"):
            session.start_episode(run_id="ep_blocked")

        # 2. Cancel fails and status check raises (unknown) -> still retained
        sink.backend_status = None
        with pytest.raises(RuntimeError, match="backend rejected cancel"):
            session.cancel_episode(reason="op_abort_2")
        assert session.recording_active is True
        assert session.active_run_id == "ep_r07"

        # 3. Retry succeeds against the exact same run_id
        sink.fail_cancel = False
        res = session.cancel_episode(reason="op_abort_retry")
        assert res is not None and res["ok"] is True
        assert session.recording_active is False
        assert session.active_run_id is None
        assert [c[0] for c in sink.cancel_calls] == ["ep_r07", "ep_r07", "ep_r07"]

        # 4. Cancel fails when backend already confirmed terminal -> clears local run & releases lease
        session.start_episode(run_id="ep_r07_terminal")
        sink.fail_cancel = True
        sink.backend_status = {
            "recording": False,
            "state": "canceled",
            "active_run_id": None,
        }
        with pytest.raises(RuntimeError, match="backend rejected cancel"):
            session.cancel_episode(reason="late_abort")
        assert session.recording_active is False
        assert session.active_run_id is None
        assert "recording" in sink.released_resources
    finally:
        session.close()


def test_r08_late_start_and_stale_error_fenced_across_drop_reconnect_and_close() -> (
    None
):
    """R08: Stale start_recording result/error from an old generation never publishes or kills replacement."""
    import threading
    import time

    from stator.core.errors import StatorTransportError

    class _BlockedStartSink(FakeControlSink):
        def __init__(self) -> None:
            super().__init__()
            self.start_entered = threading.Event()
            self.start_gate = threading.Event()
            self.start_error: Exception | None = None
            self.remote_active: str | None = None
            self.stopped_expected_ids: list[str | None] = []
            self._lease_error: Exception | None = None

        @property
        def lease_error(self) -> Exception | None:
            return self._lease_error

        def start_recording(self, **kwargs: Any) -> dict[str, Any]:
            self.start_entered.set()
            self.start_gate.wait(timeout=3.0)
            if self.start_error is not None:
                raise self.start_error
            run_id = str(kwargs.get("run_id") or "ep_stale")
            self.remote_active = run_id
            return super().start_recording(**kwargs)

        def status_recording(self, *, run_id: str = "") -> dict[str, Any]:
            del run_id
            return {
                "recording": self.remote_active is not None,
                "state": "recording" if self.remote_active else "idle",
                "active_run_id": self.remote_active,
            }

        def stop_recording(self, **kwargs: Any) -> dict[str, Any]:
            self.stopped_expected_ids.append(kwargs.get("expected_run_id"))
            if kwargs.get("expected_run_id") == self.remote_active:
                self.remote_active = None
            return super().stop_recording(**kwargs)

    # Case A: Late start result after transport drop + reconnect never publishes & gets reconciled
    sink = _BlockedStartSink()
    trig = FakeTriggerSource()
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(reconnect_interval_s=0.02),
        sink,
        triggers=(trig,),
    )
    session.start()
    try:
        trig.emit(
            TriggerEvent(
                kind="episode_start",
                stamp_s=1.0,
                payload={"run_id": "ep_stale_gen0"},
            )
        )
        session.step(1.0)
        assert sink.start_entered.wait(timeout=2.0)

        # Drop transport while start_recording is blocked
        sink._lease_error = StatorTransportError("gen0 link lost")
        session.step(1.1)
        assert session.connection_state == "reconnecting"

        # Clear fault and reconnect onto gen1
        sink._lease_error = None
        deadline = time.monotonic() + 2.0
        now = 1.2
        while session.connection_state != "connected" and time.monotonic() < deadline:
            now += 0.05
            session.step(now)
            time.sleep(0.005)
        assert session.connection_state == "connected"

        # Now unblock gen0's late start_recording() -> MUST NOT publish on gen1!
        sink.start_gate.set()
        assert session.flush_recording_ops(timeout_s=2.0)
        assert session.recording_active is False
        assert session.active_run_id is None
        assert session.sidecar is None
        # Exact stale run was reconciled/aborted
        assert sink.remote_active is None
        assert "ep_stale_gen0" in sink.stopped_expected_ids
    finally:
        sink.start_gate.set()
        session.close()

    # Case B: Late transport error from gen0 never tears down replacement gen1 connection
    sink_err = _BlockedStartSink()
    sink_err.start_error = StatorTransportError("stale gen0 rpc error")
    trig_err = FakeTriggerSource()
    session_err = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(reconnect_interval_s=0.02),
        sink_err,
        triggers=(trig_err,),
    )
    session_err.start()
    try:
        trig_err.emit(
            TriggerEvent(
                kind="episode_start", stamp_s=1.0, payload={"run_id": "ep_err_gen0"}
            )
        )
        session_err.step(1.0)
        assert sink_err.start_entered.wait(timeout=2.0)

        sink_err._lease_error = StatorTransportError("gen0 drop")
        session_err.step(1.1)
        assert session_err.connection_state == "reconnecting"

        sink_err._lease_error = None
        deadline = time.monotonic() + 2.0
        now = 1.2
        while (
            session_err.connection_state != "connected" and time.monotonic() < deadline
        ):
            now += 0.05
            session_err.step(now)
            time.sleep(0.005)
        assert session_err.connection_state == "connected"

        sink_err.start_gate.set()
        assert session_err.flush_recording_ops(timeout_s=2.0)
        session_err.step(now + 0.05)
        assert session_err.connection_state == "connected"
    finally:
        sink_err.start_gate.set()
        session_err.close()

    # Case C: Late start returning after session.close() never marks closed session active
    sink_cls = _BlockedStartSink()
    trig_cls = FakeTriggerSource()
    session_cls = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(),
        sink_cls,
        triggers=(trig_cls,),
    )
    session_cls.start()
    trig_cls.emit(
        TriggerEvent(
            kind="episode_start", stamp_s=1.0, payload={"run_id": "ep_late_close"}
        )
    )
    session_cls.step(1.0)
    assert sink_cls.start_entered.wait(timeout=2.0)

    close_done = threading.Event()

    def _do_close() -> None:
        session_cls.close()
        close_done.set()

    closer = threading.Thread(target=_do_close, daemon=True)
    closer.start()
    time.sleep(0.05)
    sink_cls.start_gate.set()
    assert close_done.wait(timeout=3.0)
    assert session_cls.recording_active is False
    assert session_cls.active_run_id is None
    assert session_cls.sidecar is None


def test_r09_ordered_recording_intents_pending_stop_never_drops_start_or_stops_wrong_run() -> (
    None
):
    """R09: While A is stopping, explicit B start and record_toggle queue cleanly behind STOP(A)."""
    import threading

    class _SlowStopSink(FakeControlSink):
        def __init__(self) -> None:
            super().__init__()
            self.stop_entered = threading.Event()
            self.stop_gate = threading.Event()
            self.timeline: list[tuple[str, str | None]] = []

        def start_recording(self, **kwargs: Any) -> dict[str, Any]:
            res = super().start_recording(**kwargs)
            self.timeline.append(("start", str(res["run_id"])))
            return res

        def stop_recording(self, **kwargs: Any) -> dict[str, Any]:
            exp = kwargs.get("expected_run_id")
            if exp == "ep_A":
                self.stop_entered.set()
                self.stop_gate.wait(timeout=3.0)
            self.timeline.append(("stop", exp))
            return super().stop_recording(**kwargs)

    # Sequence 1: STOP(A) in flight -> explicit episode_start(B) queued behind it
    sink = _SlowStopSink()
    trig = FakeTriggerSource()
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE, SessionConfig(), sink, triggers=(trig,)
    )
    session.start()
    try:
        session.start_episode(run_id="ep_A")
        assert session.active_run_id == "ep_A"

        trig.emit(TriggerEvent(kind="episode_success", stamp_s=1.0))
        session.step(1.0)
        assert sink.stop_entered.wait(timeout=2.0)

        # While STOP(A) is blocked, explicit start B MUST be queued (not swallowed!)
        trig.emit(
            TriggerEvent(kind="episode_start", stamp_s=1.1, payload={"run_id": "ep_B"})
        )
        session.step(1.1)
        assert session._recording.intended_recording_active is True

        # Unblock STOP(A) -> STOP(A) completes, then START(B) runs!
        sink.stop_gate.set()
        assert session.flush_recording_ops(timeout_s=3.0)
        assert sink.timeline == [
            ("start", "ep_A"),
            ("stop", "ep_A"),
            ("start", "ep_B"),
        ]
        assert session.recording_active is True
        assert session.active_run_id == "ep_B"
    finally:
        sink.stop_gate.set()
        session.close()

    # Sequence 2: STOP(A) in flight -> record_toggle starts B (instead of queuing a second stop)
    sink2 = _SlowStopSink()
    trig2 = FakeTriggerSource()
    session2 = TeleopSession(
        TIANJI_SHARPA_PROFILE, SessionConfig(), sink2, triggers=(trig2,)
    )
    session2.start()
    try:
        session2.start_episode(run_id="ep_A")
        trig2.emit(TriggerEvent(kind="record_toggle", stamp_s=1.0))
        session2.step(1.0)
        assert sink2.stop_entered.wait(timeout=2.0)

        trig2.emit(
            TriggerEvent(
                kind="record_toggle",
                stamp_s=1.1,
                payload={"run_id": "ep_B_toggle"},
            )
        )
        session2.step(1.1)

        sink2.stop_gate.set()
        assert session2.flush_recording_ops(timeout_s=3.0)
        assert sink2.timeline == [
            ("start", "ep_A"),
            ("stop", "ep_A"),
            ("start", "ep_B_toggle"),
        ]
        assert session2.recording_active is True
        assert session2.active_run_id == "ep_B_toggle"
    finally:
        sink2.stop_gate.set()
        session2.close()

    # Sequence 3: Direct sync start_episode("ep_B_sync") serializes behind queued STOP(A)
    sink3 = _SlowStopSink()
    trig3 = FakeTriggerSource()
    session3 = TeleopSession(
        TIANJI_SHARPA_PROFILE, SessionConfig(), sink3, triggers=(trig3,)
    )
    session3.start()
    try:
        session3.start_episode(run_id="ep_A")
        trig3.emit(TriggerEvent(kind="episode_success", stamp_s=1.0))
        session3.step(1.0)
        assert sink3.stop_entered.wait(timeout=2.0)

        sync_res: list[dict[str, Any]] = []

        def _direct_start() -> None:
            sync_res.append(session3.start_episode(run_id="ep_B_sync"))

        th = threading.Thread(target=_direct_start, daemon=True)
        th.start()
        sink3.stop_gate.set()
        th.join(timeout=3.0)
        assert len(sync_res) == 1
        assert sink3.timeline == [
            ("start", "ep_A"),
            ("stop", "ep_A"),
            ("start", "ep_B_sync"),
        ]
        assert session3.recording_active is True
        assert session3.active_run_id == "ep_B_sync"
    finally:
        sink3.stop_gate.set()
        session3.close()


def test_r10_recording_worker_never_resets_live_retargeters_off_tick() -> None:
    """R10: Live hand retargeter resets execute strictly on the 60 Hz tick thread, never on worker."""
    import threading

    class _ThreadCheckingRetargeter:
        name = "thread_checked_hand"

        def __init__(self) -> None:
            self.retarget_threads: list[int] = []
            self.reset_threads: list[int] = []

        def retarget(self, sample: Any, profile: Any) -> tuple[float, ...]:
            del sample
            self.retarget_threads.append(threading.get_ident())
            return (0.1,) * len(profile.canonical_joints)

        def reset(self) -> None:
            self.reset_threads.append(threading.get_ident())

    retargeter = _ThreadCheckingRetargeter()
    sink = FakeControlSink()
    arm_in = FakeArmInput()
    hand_in = FakeHandInput()
    trig = FakeTriggerSource()
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(require_grip=True, start_clutched=False),
        sink,
        arm_input=arm_in,
        hand_input=hand_in,
        triggers=(trig,),
        hand_retargeter=retargeter,
    )
    tick_tid = threading.get_ident()
    session.start()
    try:
        # Step on main/tick thread so tick_thread_id is bound
        arm_in.samples = {
            "left": ArmInputSample(
                "left", Pose("torso", 0.3, 0.2, 0.4), gripped=True, stamp_s=1.0
            )
        }
        hand_in.samples = {
            "left": HandInputSample(
                side="left",
                joint_names=TIANJI_SHARPA_PROFILE.hands["left"].canonical_joints,
                positions=(0.1,) * 22,
                stamp_s=1.0,
            )
        }
        session.step(1.0)
        session.step(1.02)
        assert retargeter.retarget_threads

        # Trigger start & stop via async recording worker
        trig.emit(
            TriggerEvent(
                kind="episode_start", stamp_s=1.04, payload={"run_id": "ep_r10"}
            )
        )
        session.step(1.04)
        assert session.flush_recording_ops(timeout_s=2.0)
        # Worker MUST NOT have called reset() directly!
        assert retargeter.reset_threads == []

        # Next tick drains the reset strictly on the tick thread
        session.step(1.06)
        assert retargeter.reset_threads == [tick_tid]

        trig.emit(TriggerEvent(kind="episode_success", stamp_s=1.08))
        session.step(1.08)
        assert session.flush_recording_ops(timeout_s=2.0)
        assert len(retargeter.reset_threads) == 1

        session.step(1.10)
        assert retargeter.reset_threads == [tick_tid, tick_tid]
        assert set(retargeter.reset_threads) == {tick_tid}
        assert set(retargeter.retarget_threads) == {tick_tid}
    finally:
        session.close()


def test_r24_disconnect_detaches_sidecar_and_never_fsyncs_on_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R24: Slow os.fsync during transport drop runs off-tick and never delays HOLD drop wakeup."""
    import os
    import threading
    import time

    from stator.core.errors import StatorTransportError

    fsync_calls: list[int] = []
    orig_fsync = os.fsync

    def _slow_fsync(fd: int) -> None:
        fsync_calls.append(threading.get_ident())
        time.sleep(0.25)
        orig_fsync(fd)

    class _LeaseDropSink(FakeControlSink):
        def __init__(self) -> None:
            super().__init__()
            self._lease_error: Exception | None = None

        @property
        def lease_error(self) -> Exception | None:
            return self._lease_error

    sink = _LeaseDropSink()
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            reconnect_interval_s=60.0,
            recording=RecordingConfig(
                enabled=True,
                run_id="ep_r24",
                sidecar_dir=tmp_path / "sidecars",
            ),
        ),
        sink,
    )
    session.start()
    try:
        sidecar = session.sidecar
        assert sidecar is not None and not sidecar.closed

        # Queue a HOLD waiter so we prove drop notification isn't delayed by fsync
        hold_res: list[dict[str, Any]] = []
        hold_thread = threading.Thread(
            target=lambda: hold_res.append(
                session.request_hold(reason="r24_check", timeout_s=3.0)
            ),
            daemon=True,
        )
        hold_thread.start()
        deadline = time.monotonic() + 1.0
        while not session._hold.needs_apply and time.monotonic() < deadline:
            time.sleep(0.002)
        assert session._hold.needs_apply

        monkeypatch.setattr(os, "fsync", _slow_fsync)
        tick_tid = threading.get_ident()
        sink._lease_error = StatorTransportError("transport dropped")

        t0 = time.perf_counter()
        session.step(1.0)
        step_elapsed_s = time.perf_counter() - t0

        hold_thread.join(timeout=1.0)
        wake_elapsed_s = time.perf_counter() - t0

        # Tick and HOLD wakeup complete immediately without waiting for 250ms fsync!
        assert step_elapsed_s < 0.1
        assert wake_elapsed_s < 0.1
        assert len(hold_res) == 1
        assert hold_res[0]["ok"] is False
        assert hold_res[0]["status_code"] == 503
        assert session.sidecar is None

        # Off-tick cleanup worker finishes closing/fsyncing the detached sidecar cleanly
        assert session._recording.flush_cleanup(timeout_s=2.0)
        assert sidecar.closed is True
        assert fsync_calls and all(tid != tick_tid for tid in fsync_calls)
    finally:
        session.close()


def test_r09_emit_marker_never_emits_unscoped_expected_run_id_across_transitions() -> (
    None
):
    """R09: Atomic ownership capture prevents emit_marker from ever sending expected_run_id=None."""
    import threading

    class _MarkerCaptureSink(FakeControlSink):
        def __init__(self) -> None:
            super().__init__()
            self.seen_expected_ids: list[str | None] = []

        def mark_recording(
            self,
            kind: str,
            payload: Any = None,
            *,
            expected_run_id: str | None = None,
        ) -> dict[str, Any]:
            self.seen_expected_ids.append(expected_run_id)
            return super().mark_recording(
                kind, payload, expected_run_id=expected_run_id
            )

    sink = _MarkerCaptureSink()
    session = TeleopSession(TIANJI_SHARPA_PROFILE, SessionConfig(), sink)
    session.start()
    stop_flag = threading.Event()
    try:

        def _spam_markers() -> None:
            while not stop_flag.is_set():
                session._emit_recording_marker("ping", {"k": 1})

        t = threading.Thread(target=_spam_markers, daemon=True)
        t.start()
        for i in range(15):
            session.start_episode(run_id=f"ep_marker_{i}")
            session.stop_episode(outcome="success")
        stop_flag.set()
        t.join(timeout=2.0)
        assert session._recording.flush_markers(timeout_s=2.0)
        assert sink.seen_expected_ids
        assert all(isinstance(rid, str) and bool(rid) for rid in sink.seen_expected_ids)
    finally:
        stop_flag.set()
        session.close()


def test_d01_restart_after_timed_out_close_join_uses_fresh_worker_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D01: Restarting after a timed-out close() join spawns a fresh worker/queue and never hangs."""
    import threading

    class _HungFirstStartSink(FakeControlSink):
        def __init__(self) -> None:
            super().__init__()
            self.old_start_entered = threading.Event()
            self.old_start_gate = threading.Event()
            self.started_ids: list[str] = []

        def start_recording(self, **kwargs: Any) -> dict[str, Any]:
            rid = str(kwargs.get("run_id") or "")
            if rid == "ep_d01_old":
                self.old_start_entered.set()
                self.old_start_gate.wait(timeout=5.0)
            self.started_ids.append(rid)
            return super().start_recording(**kwargs)

    sink = _HungFirstStartSink()
    trig = FakeTriggerSource()
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(),
        sink,
        triggers=(trig,),
    )
    orig_stop_worker = session._recording.stop_worker
    monkeypatch.setattr(
        session._recording,
        "stop_worker",
        lambda timeout_s=2.0: orig_stop_worker(timeout_s=0.05),
    )

    session.start()
    old_worker_thread: threading.Thread | None = None
    try:
        trig.emit(
            TriggerEvent(
                kind="episode_start",
                stamp_s=1.0,
                payload={"run_id": "ep_d01_old"},
            )
        )
        session.step(1.0)
        assert sink.old_start_entered.wait(timeout=2.0)
        assert session._recording._worker is not None
        old_worker_thread = session._recording._worker.thread
        assert old_worker_thread is not None and old_worker_thread.is_alive()

        # close() times out joining the old worker while its RPC is still blocked
        session.close()
        assert old_worker_thread.is_alive()

        # Restart session and run a synchronous start_episode()
        session.start()
        restart_res: list[dict[str, Any]] = []
        restart_err: list[BaseException] = []

        def _sync_start() -> None:
            try:
                restart_res.append(session.start_episode(run_id="ep_d01_restarted"))
            except BaseException as exc:
                restart_err.append(exc)

        starter = threading.Thread(target=_sync_start, daemon=True)
        starter.start()
        starter.join(timeout=2.0)

        assert not starter.is_alive(), (
            "Restarted start_episode() hung behind old sentinel"
        )
        assert restart_err == []
        assert len(restart_res) == 1
        assert session.recording_active is True
        assert session.active_run_id == "ep_d01_restarted"
        assert session._recording._worker is not None
        assert session._recording._worker.thread is not old_worker_thread

        # Unblock the old RPC so the retiring worker pops its own sentinel and exits
        # without corrupting the active episode on the fresh worker.
        sink.old_start_gate.set()
        old_worker_thread.join(timeout=2.0)
        assert not old_worker_thread.is_alive()
        assert session.recording_active is True
        assert session.active_run_id == "ep_d01_restarted"

        stopped = session.stop_episode(outcome="success")
        assert stopped is not None
        assert session.recording_active is False
    finally:
        sink.old_start_gate.set()
        session.close()


def test_r09_failed_cancel_with_queued_start_retains_active_run_for_cleanup() -> None:
    """R09: Queuing start(B) while cancel(A) fails never loses A's active tracking or retry RPC."""
    import threading
    import time

    class _BlockedCancelSink(FakeControlSink):
        def __init__(self) -> None:
            super().__init__()
            self.cancel_entered = threading.Event()
            self.cancel_gate = threading.Event()
            self.fail_cancel: bool = True
            self.started_ids: list[str] = []
            self.cancel_calls: list[str | None] = []
            self.stop_calls: list[str | None] = []
            self.remote_active: str | None = None

        def start_recording(self, **kwargs: Any) -> dict[str, Any]:
            res = super().start_recording(**kwargs)
            rid = str(res["run_id"])
            self.started_ids.append(rid)
            self.remote_active = rid
            return res

        def cancel_recording(
            self, *, expected_run_id: str | None = None, reason: str | None = None
        ) -> dict[str, Any]:
            del reason
            self.cancel_calls.append(expected_run_id)
            if self.fail_cancel:
                self.cancel_entered.set()
                self.cancel_gate.wait(timeout=3.0)
                raise RuntimeError("backend rejected cancel")
            if expected_run_id == self.remote_active:
                self.remote_active = None
            return {"ok": True, "state": "canceled", "run_id": expected_run_id}

        def stop_recording(self, **kwargs: Any) -> dict[str, Any]:
            exp = kwargs.get("expected_run_id")
            self.stop_calls.append(exp)
            if exp == self.remote_active:
                self.remote_active = None
            return super().stop_recording(**kwargs)

        def status_recording(self, *, run_id: str = "") -> dict[str, Any]:
            del run_id
            return {
                "recording": self.remote_active is not None,
                "state": "recording" if self.remote_active else "idle",
                "active_run_id": self.remote_active,
            }

    # Case 1: Async episode_start(B) queued while cancel(A) fails -> retry cancel(A) sends RPC
    sink = _BlockedCancelSink()
    trig = FakeTriggerSource()
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE, SessionConfig(), sink, triggers=(trig,)
    )
    session.start()
    try:
        session.start_episode(run_id="ep_A")
        cancel_errs: list[BaseException] = []

        def _do_cancel() -> None:
            try:
                session.cancel_episode(reason="abort_A")
            except BaseException as exc:
                cancel_errs.append(exc)

        t_cancel = threading.Thread(target=_do_cancel, daemon=True)
        t_cancel.start()
        assert sink.cancel_entered.wait(timeout=2.0)

        # Queue B while cancel(A) is in flight
        trig.emit(
            TriggerEvent(kind="episode_start", stamp_s=1.0, payload={"run_id": "ep_B"})
        )
        session.step(1.0)
        assert session._recording.intended_recording_active is True

        # Fail cancel(A)
        sink.cancel_gate.set()
        t_cancel.join(timeout=2.0)
        assert len(cancel_errs) == 1
        assert session.flush_recording_ops(timeout_s=2.0)

        # B must NOT have started, and A must remain tracked as active/intended
        assert "ep_B" not in sink.started_ids
        assert session.recording_active is True
        assert session.active_run_id == "ep_A"
        assert session._recording.intended_recording_active is True

        # Subsequent cancel MUST send the RPC for ep_A (never silently return None)
        sink.fail_cancel = False
        retry_res = session.cancel_episode(reason="retry_abort_A")
        assert retry_res is not None and retry_res["ok"] is True
        assert sink.cancel_calls == ["ep_A", "ep_A"]
        assert session.recording_active is False
        assert session.active_run_id is None
    finally:
        sink.cancel_gate.set()
        session.close()

    # Case 2: Sync start_episode(B) queued while cancel(A) fails -> stop_episode(A) sends RPC
    sink2 = _BlockedCancelSink()
    session2 = TeleopSession(TIANJI_SHARPA_PROFILE, SessionConfig(), sink2)
    session2.start()
    try:
        session2.start_episode(run_id="ep_A2")
        cancel_errs2: list[BaseException] = []
        start_b_errs: list[BaseException] = []

        t_cancel2 = threading.Thread(
            target=lambda: _capture_error(
                lambda: session2.cancel_episode(reason="abort_A2"), cancel_errs2
            ),
            daemon=True,
        )
        t_cancel2.start()
        assert sink2.cancel_entered.wait(timeout=2.0)

        t_start_b = threading.Thread(
            target=lambda: _capture_error(
                lambda: session2.start_episode(run_id="ep_B2"), start_b_errs
            ),
            daemon=True,
        )
        t_start_b.start()
        deadline = time.monotonic() + 2.0
        while not session2._recording.intended_recording_active and (
            time.monotonic() < deadline
        ):
            time.sleep(0.002)
        assert session2._recording.intended_recording_active is True

        sink2.cancel_gate.set()
        t_cancel2.join(timeout=2.0)
        t_start_b.join(timeout=2.0)
        assert len(cancel_errs2) == 1
        assert len(start_b_errs) == 1
        assert "already active" in str(start_b_errs[0])
        assert "ep_B2" not in sink2.started_ids
        assert session2.recording_active is True
        assert session2.active_run_id == "ep_A2"
        assert session2._recording.intended_recording_active is True

        # Subsequent stop_episode MUST send stop_recording RPC for ep_A2
        stop_res = session2.stop_episode(outcome="aborted")
        assert stop_res is not None
        assert sink2.stop_calls == ["ep_A2"]
        assert session2.recording_active is False
    finally:
        sink2.cancel_gate.set()
        session2.close()


def _capture_error(fn: Callable[[], Any], sink_list: list[BaseException]) -> None:
    try:
        fn()
    except BaseException as exc:
        sink_list.append(exc)


def test_r08_failed_cancel_after_transport_drop_does_not_block_post_reconnect_start() -> (
    None
):
    """R08: Cancel failing after transport drop with unavailable status never restores stale intent."""
    import threading
    import time

    from stator.core.errors import StatorTransportError

    class _DropDuringCancelSink(FakeControlSink):
        def __init__(self) -> None:
            super().__init__()
            self.cancel_entered = threading.Event()
            self.cancel_gate = threading.Event()
            self._lease_error: Exception | None = None
            self.status_unavailable: bool = False
            self.remote_active: str | None = None

        @property
        def lease_error(self) -> Exception | None:
            return self._lease_error

        def start_recording(self, **kwargs: Any) -> dict[str, Any]:
            res = super().start_recording(**kwargs)
            self.remote_active = str(res["run_id"])
            return res

        def cancel_recording(
            self, *, expected_run_id: str | None = None, reason: str | None = None
        ) -> dict[str, Any]:
            del expected_run_id, reason
            self.cancel_entered.set()
            self.cancel_gate.wait(timeout=3.0)
            raise StatorTransportError("transport dropped during cancel")

        def status_recording(self, *, run_id: str = "") -> dict[str, Any]:
            del run_id
            if self.status_unavailable:
                raise StatorTransportError("status unavailable while disconnected")
            return {
                "recording": self.remote_active is not None,
                "state": "recording" if self.remote_active else "idle",
                "active_run_id": self.remote_active,
            }

        def stop_recording(self, **kwargs: Any) -> dict[str, Any]:
            if kwargs.get("expected_run_id") == self.remote_active:
                self.remote_active = None
            return super().stop_recording(**kwargs)

    sink = _DropDuringCancelSink()
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(reconnect_interval_s=0.02),
        sink,
    )
    session.start()
    try:
        session.start_episode(run_id="ep_r08_A")
        assert session.recording_active is True

        cancel_errs: list[BaseException] = []
        t_cancel = threading.Thread(
            target=lambda: _capture_error(
                lambda: session.cancel_episode(reason="abort_before_drop"), cancel_errs
            ),
            daemon=True,
        )
        t_cancel.start()
        assert sink.cancel_entered.wait(timeout=2.0)

        # Drop transport while cancel_recording() is still in flight
        sink.status_unavailable = True
        sink._lease_error = StatorTransportError("gen0 link lost")
        session.step(1.0)
        assert session.connection_state == "reconnecting"
        assert session.recording_active is False
        assert session._recording.intended_recording_active is False

        # Now let the stale gen0 cancel fail with unavailable status
        sink.cancel_gate.set()
        t_cancel.join(timeout=2.0)
        assert len(cancel_errs) == 1
        assert session.recording_active is False
        assert session._recording.intended_recording_active is False

        # Reconnect onto gen1 and start a brand new episode immediately
        sink.status_unavailable = False
        sink._lease_error = None
        deadline = time.monotonic() + 2.0
        now = 1.1
        while session.connection_state != "connected" and time.monotonic() < deadline:
            now += 0.05
            session.step(now)
            time.sleep(0.005)
        assert session.connection_state == "connected"
        assert session.flush_recording_ops(timeout_s=2.0)

        res = session.start_episode(run_id="ep_r08_B")
        assert res["run_id"] == "ep_r08_B"
        assert session.recording_active is True
        assert session.active_run_id == "ep_r08_B"
    finally:
        sink.cancel_gate.set()
        session.close()
