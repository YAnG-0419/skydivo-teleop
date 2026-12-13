"""Unit tests for Phase 2B Track P2B-2: C06 TimeSync, C30 dynamic Describe() profiles, C40 W3C traceparent."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import importlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from stator.core.acquisition import (
    AcquisitionStatus,
    ActiveAcquisitionSummary,
)
from stator.core.control import LeaseInfo
from stator.core.embodiment import (
    PROTOCOL_REVISION,
    EmbodimentSpec,
    JointSpec,
    MotionGroupSpec,
    RobotModel,
    SoftwareProvenance,
    StationIdentity,
)
from stator.core.time_sync import ClockQuality, TimeSyncEstimate
from stator_teleop.cli.main import main as cli_main
from stator_teleop.core import (
    DM_GRIPPER_JOINT_LIMITS,
    PROFILES,
    SHARPA_UNPREFIXED_JOINTS,
    TIANJI_M6S809_DM_PROFILE,
    TIANJI_SHARPA_PROFILE,
    WUJI_HAND2_JOINT_LIMITS,
    WUJI_UNPREFIXED_JOINTS,
    Pose,
    RecordingConfig,
    RobotStateSnapshot,
    SessionConfig,
    TeleopCommand,
    generate_traceparent,
    get_profile,
    is_valid_traceparent,
    profile_from_embodiment_spec,
    validate_traceparent,
)
from stator_teleop.session import TeleopSession
from stator_teleop.sink import StatorControlSink

_SCHEMA_PATH = (
    Path(__file__).resolve().parents[1] / "contracts" / "teleop_sidecar_v1.schema.json"
)


def _load_sidecar_validator() -> Any:
    mod_path = Path(__file__).resolve().parent / "test_bronze_contract_v1.py"
    spec = importlib.util.spec_from_file_location("_sidecar_schema_mod", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._validate_schema


_validate_schema = _load_sidecar_validator()


class _MinimalFakeAcquisitionClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def start(self, **kwargs: Any) -> AcquisitionStatus:
        self.calls.append(("start", dict(kwargs)))
        run_id = kwargs.get("run_id") or "ep-001"
        return AcquisitionStatus(
            summary=ActiveAcquisitionSummary(
                run_id=run_id, episode_uuid="uuid-001", state="recording"
            ),
        )


class _MinimalFakeRobotClient:
    def __init__(
        self,
        *,
        spec: EmbodimentSpec | None = None,
        acquisition: _MinimalFakeAcquisitionClient | None = None,
        time_sync: Any = None,
    ) -> None:
        self._spec = spec or EmbodimentSpec(
            protocol_revision=PROTOCOL_REVISION,
            station=StationIdentity(robot_type="tianji_sharpa", robot_id="tj-01"),
            provenance=SoftwareProvenance(spec_version="3.0"),
            model=RobotModel(
                groups=(
                    MotionGroupSpec(
                        name="left_arm",
                        joints=(JointSpec("left_j1", "rad"),),
                        base_frame="torso",
                        tip_frame="TCP_Link_L",
                        capabilities=("servo_pose",),
                    ),
                )
            ),
        )
        self.acquisition = acquisition or _MinimalFakeAcquisitionClient()
        if time_sync is not None:
            self.time_sync = time_sync
        self.leases: dict[str, LeaseInfo] = {}
        self._epoch = 0

    def __call__(self, **_kwargs: Any) -> _MinimalFakeRobotClient:
        return self

    @property
    def spec(self) -> EmbodimentSpec:
        return self._spec

    def describe(self) -> EmbodimentSpec:
        return self._spec

    def lease_for(self, resource: str = "body") -> LeaseInfo | None:
        return self.leases.get(resource)

    def acquire_lease(
        self,
        *,
        resource: str = "body",
        mode: str = "exclusive",
        stop_on_takeover: bool = False,
        auto_renew: bool = True,
    ) -> LeaseInfo:
        del mode, stop_on_takeover, auto_renew
        self._epoch += 1
        info = LeaseInfo(
            lease_id=f"lease-{self._epoch}",
            client_id="stator_teleop",
            lease_epoch=self._epoch,
            session_id="sess-1",
            acquired_monotonic_s=0.0,
            expires_monotonic_s=15.0,
            duration_s=15.0,
            resource=resource,
        )
        self.leases[resource] = info
        return info

    def release_lease(self, *, resource: str = "body") -> None:
        self.leases.pop(resource, None)

    def close(self) -> None:
        return None


class _BaseRecordingFakeSink:
    def __init__(self) -> None:
        self.recording_starts: list[dict[str, Any]] = []
        self.recording_stops: list[dict[str, Any]] = []
        self.traceparents: list[str | None] = []

    def connect(self) -> None:
        return None

    def check_capabilities(
        self,
        arm_groups: Sequence[str],
        hand_groups: Sequence[str],
        *,
        arm_spaces: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        del arm_groups, hand_groups, arm_spaces
        return {"ok": True, "issues": []}

    def acquire_lease(
        self,
        *,
        resource: str = "body",
        mode: str = "exclusive",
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
        del hand_groups
        return RobotStateSnapshot(
            arm_poses={g: Pose("torso", 0.3, 0.0, 0.4) for g in arm_groups},
            stamp_s=0.0,
        )

    def start_servo(self, groups: Sequence[str], *, ttl_s: float) -> None:
        del groups, ttl_s

    def send_servo(self, command: TeleopCommand) -> None:
        del command

    def stop(
        self, level: str = "controlled_stop", groups: Sequence[str] | None = None
    ) -> None:
        del level, groups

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
        self.traceparents.append(traceparent)
        self.recording_starts.append(
            {
                "run_id": run_id,
                "collection_mode": collection_mode,
                "tags": dict(tags or {}),
                "metadata": dict(metadata or {}),
                "traceparent": traceparent,
            }
        )
        return {"run_id": run_id or "ep_001", "status": "recording"}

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
        outcome: str | None = None,
        outcome_reason: str | None = None,
        metadata_update: Mapping[str, Any] | None = None,
        **_extra: Any,
    ) -> dict[str, Any]:
        self.recording_stops.append(
            {
                "outcome": outcome,
                "outcome_reason": outcome_reason,
                "metadata_update": dict(metadata_update or {}),
            }
        )
        return {"status": "stopped", "outcome": outcome}

    def close(self) -> None:
        return None


class _FakeTimeSyncClient:
    def __init__(
        self,
        *,
        estimate: TimeSyncEstimate | None = None,
        quality: ClockQuality | None = None,
        start_error: Exception | None = None,
    ) -> None:
        self.best_estimate = estimate
        self.clock_quality = quality
        self._start_error = start_error
        self.started_calls: list[dict[str, Any]] = []
        self.stopped_count = 0

    def start_background_resync(
        self, *, interval_s: float = 15.0, initial_samples: int = 0
    ) -> None:
        self.started_calls.append(
            {"interval_s": interval_s, "initial_samples": initial_samples}
        )
        if self._start_error is not None:
            raise self._start_error

    def stop_background_resync(self) -> None:
        self.stopped_count += 1


class _FakeClientWithTimeSync(_MinimalFakeRobotClient):
    def __init__(self, time_sync: _FakeTimeSyncClient, **kwargs: Any) -> None:
        super().__init__(time_sync=time_sync, **kwargs)


# ---------------------------------------------------------------------------
# C06: TimeSyncClient wiring & skew/quality telemetry
# ---------------------------------------------------------------------------


def test_c06_sink_starts_and_stops_time_sync_and_exposes_metadata() -> None:
    quality = ClockQuality(
        source="ptp",
        synchronized=True,
        server_wall_ns=1_750_000_000_000_000_000,
        estimated_error_ns=1200,
        host_boot_id="boot-uuid-workcell-01",
    )
    est = TimeSyncEstimate(
        round_trip_ns=450_000,
        clock_skew_ns=-12_345,
        clock_identifier="clk_ptp_01",
        clock_drift_ppm=0.85,
        server_clock_quality=quality,
    )
    ts = _FakeTimeSyncClient(estimate=est, quality=quality)
    client = _FakeClientWithTimeSync(ts)

    sink = StatorControlSink(
        target="10.0.0.2:50051",
        client_factory=client,
        time_sync_interval_s=5.0,
        time_sync_initial_samples=3,
    )
    assert sink.time_sync_metadata() is None

    sink.connect()
    assert ts.started_calls == [{"interval_s": 5.0, "initial_samples": 3}]
    meta = sink.time_sync_metadata()
    assert meta == {
        "clock_skew_ns": -12_345,
        "clock_rtt_ns": 450_000,
        "clock_drift_ppm": pytest.approx(0.85),
        "clock_quality": {
            "source": "ptp",
            "synchronized": True,
            "server_wall_ns": 1_750_000_000_000_000_000,
            "estimated_error_ns": 1200,
            "host_boot_id": "boot-uuid-workcell-01",
        },
    }

    sink.disconnect()
    assert ts.stopped_count == 1
    assert sink.time_sync_metadata() is None

    # Reconnect and close cleanly stops time sync again.
    sink.connect()
    assert len(ts.started_calls) == 2
    sink.close()
    assert ts.stopped_count == 2


def test_c06_sink_degrades_gracefully_when_time_sync_unsupported_or_fails() -> None:
    # 1. Minimal test double with no time_sync attribute at all.
    minimal_client = _MinimalFakeRobotClient()
    sink_min = StatorControlSink(
        target="localhost:50051", client_factory=minimal_client
    )
    sink_min.connect()
    assert sink_min.time_sync_metadata() is None
    sink_min.close()

    # 2. Server raises on TimeSyncService (e.g. UNIMPLEMENTED): connect still succeeds.
    failing_ts = _FakeTimeSyncClient(start_error=RuntimeError("UNIMPLEMENTED"))
    client_fail = _FakeClientWithTimeSync(failing_ts)
    sink_fail = StatorControlSink(target="localhost:50051", client_factory=client_fail)
    sink_fail.connect()
    assert len(failing_ts.started_calls) == 1
    assert sink_fail.time_sync_metadata() is None
    sink_fail.close()
    assert failing_ts.stopped_count == 1


def test_c06_session_records_clock_sync_and_traceparent_matching_sidecar_schema(
    tmp_path: Path,
) -> None:
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))

    class _ClockAwareFakeSink(_BaseRecordingFakeSink):
        def time_sync_metadata(self) -> dict[str, Any]:
            return {
                "clock_skew_ns": 9876,
                "clock_rtt_ns": 321_000,
                "clock_drift_ppm": -1.25,
                "clock_quality": {
                    "source": "ntp",
                    "synchronized": True,
                    "server_wall_ns": 1_750_000_000_000_000_000,
                    "estimated_error_ns": 50_000,
                    "host_boot_id": "boot-station-99",
                },
            }

    sink = _ClockAwareFakeSink()
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=False,
                sidecar_dir=tmp_path,
                stream_sidecar=False,
            )
        ),
        sink,
    )
    session.start()
    try:
        session.start_episode(run_id="ep_clock_01")
        tp1 = session.active_traceparent
        assert tp1 is not None and is_valid_traceparent(tp1)
        assert sink.traceparents == [tp1]
        session.stop_episode(outcome="success")
        assert session.active_traceparent is None

        # Consecutive episode auto-generates a distinct W3C traceparent.
        session.start_episode(run_id="ep_clock_02")
        tp2 = session.active_traceparent
        assert tp2 is not None and is_valid_traceparent(tp2)
        assert tp2 != tp1
        assert sink.traceparents == [tp1, tp2]
        session.stop_episode(outcome="success")
    finally:
        session.close()

    sidecar_file = tmp_path / "ep_clock_01.jsonl"
    header = json.loads(sidecar_file.read_text(encoding="utf-8").splitlines()[0])
    assert _validate_schema(schema, schema, header) == []
    meta = header["metadata"]
    assert meta["traceparent"] == tp1
    assert meta["clock_skew_ns"] == 9876
    assert meta["clock_rtt_ns"] == 321_000
    assert meta["clock_drift_ppm"] == pytest.approx(-1.25)
    assert meta["clock_quality"]["source"] == "ntp"
    assert meta["clock_quality"]["synchronized"] is True
    assert meta["clock_quality"]["host_boot_id"] == "boot-station-99"

    # Also verified in StartAcquisition metadata and StopAcquisition metadata_update.
    assert sink.recording_starts[0]["metadata"]["clock_skew_ns"] == 9876
    assert sink.recording_starts[0]["metadata"]["traceparent"] == tp1
    assert sink.recording_stops[0]["metadata_update"]["clock_rtt_ns"] == 321_000


# ---------------------------------------------------------------------------
# C30: Dynamic embodiment profile derivation from Describe()
# ---------------------------------------------------------------------------


def test_c30_dynamic_profile_derivation_unknown_custom_humanoid_spec() -> None:
    """An unknown EmbodimentSpec (not in PROFILES) resolves cleanly from Describe()."""
    assert "nova-humanoid-x7" not in PROFILES
    assert "nova_humanoid_x7" not in PROFILES

    custom_spec = EmbodimentSpec(
        protocol_revision=PROTOCOL_REVISION,
        station=StationIdentity(
            robot_type="nova_humanoid_x7",
            robot_id="nova-cell-42",
        ),
        provenance=SoftwareProvenance(spec_version="3.0"),
        model=RobotModel(
            groups=(
                MotionGroupSpec(
                    name="left_arm",
                    joints=tuple(
                        JointSpec(f"nova_l_j{i}", "rad", lower=-2.5, upper=2.5)
                        for i in range(1, 8)
                    ),
                    allowed_modes=("servo_joint",),
                    base_frame="pelvis",
                    tip_frame="nova_l_wrist",
                    supported_spaces=("joint",),
                    capabilities=("servo_joint",),
                ),
                MotionGroupSpec(
                    name="right_arm",
                    joints=tuple(
                        JointSpec(f"nova_r_j{i}", "rad", lower=-2.5, upper=2.5)
                        for i in range(1, 8)
                    ),
                    allowed_modes=("servo_pose",),
                    base_frame="pelvis",
                    tip_frame="nova_r_wrist",
                    supported_spaces=("cartesian",),
                    capabilities=("servo_pose",),
                ),
                MotionGroupSpec(
                    name="left_gripper",
                    joints=(
                        JointSpec("nova_l_finger", "normalized", lower=0.0, upper=1.0),
                    ),
                    allowed_modes=("servo_joint",),
                    supported_spaces=("joint",),
                    capabilities=("servo_joint",),
                ),
                MotionGroupSpec(
                    name="right_hand",
                    joints=tuple(
                        JointSpec(f"nova_r_h{i}", "rad", lower=0.0, upper=1.2)
                        for i in range(1, 7)
                    ),
                    allowed_modes=("servo_joint",),
                    supported_spaces=("joint",),
                    capabilities=("servo_joint",),
                ),
                # Auxiliary humanoid groups must be ignored cleanly.
                MotionGroupSpec(
                    name="head",
                    joints=(
                        JointSpec("head_yaw", "rad"),
                        JointSpec("head_pitch", "rad"),
                    ),
                    capabilities=("servo_joint",),
                ),
                MotionGroupSpec(
                    name="torso",
                    joints=(JointSpec("waist_yaw", "rad"),),
                    capabilities=("servo_joint",),
                ),
            ),
            sensors=(),
        ),
    )

    profile = profile_from_embodiment_spec(custom_spec)
    assert profile.name == "nova-humanoid-x7"
    assert profile.operator_frame == "pelvis"
    assert set(profile.arms) == {"left", "right"}
    assert set(profile.hands) == {"left", "right"}

    # Left arm supports only servo_joint -> joint control space with limits preserved.
    l_arm = profile.arms["left"]
    assert l_arm.group == "left_arm"
    assert l_arm.base_frame == "pelvis"
    assert l_arm.tip_frame == "nova_l_wrist"
    assert l_arm.control_space == "joint"
    assert l_arm.joint_names == tuple(f"nova_l_j{i}" for i in range(1, 8))
    assert l_arm.joint_limits == ((-2.5, 2.5),) * 7

    # Right arm supports only servo_pose -> cartesian control space.
    r_arm = profile.arms["right"]
    assert r_arm.group == "right_arm"
    assert r_arm.control_space == "cartesian"

    # Left gripper -> 1-DOF normalized gripper; right hand -> 6-DOF generic hand.
    l_hand = profile.hands["left"]
    assert l_hand.group == "left_gripper"
    assert l_hand.unit == "normalized"
    assert l_hand.hand_model == "gripper"
    assert l_hand.canonical_joints == ("nova_l_finger",)
    assert l_hand.joint_limits == ((0.0, 1.0),)

    r_hand = profile.hands["right"]
    assert r_hand.group == "right_hand"
    assert r_hand.unit == "rad"
    assert r_hand.hand_model == "generic"
    assert len(r_hand.canonical_joints) == 6
    assert r_hand.joint_limits == ((0.0, 1.2),) * 6

    # Also works through StatorControlSink.describe_profile() directly.
    fake = _MinimalFakeRobotClient(spec=custom_spec)
    sink = StatorControlSink(target="localhost:50051", client_factory=fake)
    sink.connect()
    derived = sink.describe_profile()
    assert derived == profile
    sink.close()


def test_c30_tianji_m6s809_dm_dynamic_and_offline_preset_and_thin_overrides() -> None:
    # Offline preset works with both hyphen and underscore names.
    assert get_profile("tianji-m6s809-dm") is TIANJI_M6S809_DM_PROFILE
    assert get_profile("tianji_m6s809_dm") is TIANJI_M6S809_DM_PROFILE
    assert TIANJI_M6S809_DM_PROFILE.hands["left"].hand_model == "dm_gripper"
    assert (
        TIANJI_M6S809_DM_PROFILE.hands["left"].joint_limits == DM_GRIPPER_JOINT_LIMITS
    )

    # Dynamic derivation from Describe() for tianji_m6s809_dm matches offline preset.
    spec = EmbodimentSpec(
        protocol_revision=PROTOCOL_REVISION,
        station=StationIdentity(
            robot_type="tianji_m6s809_dm",
            robot_id="tianji-dm-01",
        ),
        model=RobotModel(
            groups=(
                MotionGroupSpec(
                    name="left_arm",
                    joints=tuple(
                        JointSpec(f"left_arm_joint{i}", "rad") for i in range(1, 8)
                    ),
                    base_frame="torso",
                    tip_frame="TCP_Link_L",
                    capabilities=("servo_pose", "move_ptp"),
                ),
                MotionGroupSpec(
                    name="right_arm",
                    joints=tuple(
                        JointSpec(f"right_arm_joint{i}", "rad") for i in range(1, 8)
                    ),
                    base_frame="torso",
                    tip_frame="TCP_Link_R",
                    capabilities=("servo_pose", "move_ptp"),
                ),
                MotionGroupSpec(
                    name="left_hand",
                    joints=(JointSpec("left_gripper_joint", "rad", 0.0, 1.6),),
                    capabilities=("servo_joint",),
                ),
                MotionGroupSpec(
                    name="right_hand",
                    joints=(JointSpec("right_gripper_joint", "rad", 0.0, 1.6),),
                    capabilities=("servo_joint",),
                ),
            )
        ),
    )
    derived = profile_from_embodiment_spec(spec)
    assert derived == TIANJI_M6S809_DM_PROFILE

    # Thin teleop overrides: Franka advertising both spaces prefers joint; Wuji gets URDF limits; Sharpa inferred.
    franka_dual_spec = EmbodimentSpec(
        station=StationIdentity(robot_type="franka_wuji", robot_id="fr3-01"),
        model=RobotModel(
            groups=(
                MotionGroupSpec(
                    name="left_arm",
                    joints=tuple(
                        JointSpec(f"left_fr3v2_joint{i}", "rad") for i in range(1, 8)
                    ),
                    base_frame="robot_root",
                    tip_frame="left_fr3v2_link8",
                    capabilities=("servo_pose", "servo_joint"),
                ),
                MotionGroupSpec(
                    name="left_hand",
                    joints=tuple(
                        JointSpec(f"l_{j}", "rad") for j in WUJI_UNPREFIXED_JOINTS
                    ),
                    capabilities=("servo_joint",),
                ),
                MotionGroupSpec(
                    name="right_hand",
                    joints=tuple(
                        JointSpec(f"right_{j}", "rad") for j in SHARPA_UNPREFIXED_JOINTS
                    ),
                    capabilities=("servo_joint",),
                ),
            )
        ),
    )
    fr_prof = profile_from_embodiment_spec(franka_dual_spec)
    assert fr_prof.arms["left"].control_space == "joint"
    assert fr_prof.hands["left"].hand_model == "wuji"
    assert fr_prof.hands["left"].joint_limits == WUJI_HAND2_JOINT_LIMITS
    assert fr_prof.hands["right"].hand_model == "sharpa"

    # Explicit control_space_override overrides thin default.
    fr_cart = profile_from_embodiment_spec(
        franka_dual_spec, control_space_override="cartesian"
    )
    assert fr_cart.arms["left"].control_space == "cartesian"

    # Spec with no arm/hand groups fails loudly.
    empty_spec = EmbodimentSpec(
        station=StationIdentity(robot_type="mobile_only", robot_id="base-1"),
        model=RobotModel(
            groups=(
                MotionGroupSpec(
                    name="mobile_base",
                    joints=(JointSpec("vx", "m"),),
                    capabilities=("servo_joint",),
                ),
            )
        ),
    )
    with pytest.raises(ValueError, match="no arm or hand"):
        profile_from_embodiment_spec(empty_spec)


def test_c30_dynamic_profile_two_pass_side_assignment_and_single_right_arm() -> None:
    # Single right_arm + unsided gripper must pair both on the "right" side.
    single_right_spec = EmbodimentSpec(
        station=StationIdentity(robot_type="single_right_station", robot_id="sr-01"),
        model=RobotModel(
            groups=(
                MotionGroupSpec(
                    name="right_arm",
                    joints=(JointSpec("r_j1", "rad", lower=-2.0, upper=2.0),),
                    base_frame="base_link",
                    tip_frame="r_ee",
                    capabilities=("servo_pose",),
                ),
                MotionGroupSpec(
                    name="gripper",
                    joints=(JointSpec("finger_joint", "normalized", 0.0, 1.0),),
                    capabilities=("servo_joint",),
                ),
            )
        ),
    )
    sr_profile = profile_from_embodiment_spec(single_right_spec)
    assert set(sr_profile.arms) == {"right"}
    assert set(sr_profile.hands) == {"right"}
    assert sr_profile.arms["right"].group == "right_arm"
    assert sr_profile.arms["right"].side == "right"
    assert sr_profile.hands["right"].group == "gripper"
    assert sr_profile.hands["right"].side == "right"

    # Unsided arm/hand listed before explicit left_arm/left_hand must not be dropped.
    unsided_before_explicit_spec = EmbodimentSpec(
        station=StationIdentity(robot_type="mixed_order_dual", robot_id="mo-01"),
        model=RobotModel(
            groups=(
                MotionGroupSpec(
                    name="arm",
                    joints=(JointSpec("arm_j1", "rad"),),
                    capabilities=("servo_pose",),
                ),
                MotionGroupSpec(
                    name="left_arm",
                    joints=(JointSpec("left_j1", "rad"),),
                    capabilities=("servo_pose",),
                ),
                MotionGroupSpec(
                    name="gripper",
                    joints=(JointSpec("gripper_j1", "normalized"),),
                    capabilities=("servo_joint",),
                ),
                MotionGroupSpec(
                    name="left_hand",
                    joints=(JointSpec("left_hand_j1", "rad", 0.0, 1.5),),
                    capabilities=("servo_joint",),
                ),
            )
        ),
    )
    mixed_profile = profile_from_embodiment_spec(unsided_before_explicit_spec)
    assert set(mixed_profile.arms) == {"left", "right"}
    assert mixed_profile.arms["left"].group == "left_arm"
    assert mixed_profile.arms["right"].group == "arm"
    assert set(mixed_profile.hands) == {"left", "right"}
    assert mixed_profile.hands["left"].group == "left_hand"
    assert mixed_profile.hands["right"].group == "gripper"


def test_c30_dynamic_profile_ignores_degenerate_zero_joint_limits() -> None:
    degenerate_spec = EmbodimentSpec(
        station=StationIdentity(robot_type="tianji_dm_zero_limits", robot_id="zl-01"),
        model=RobotModel(
            groups=(
                MotionGroupSpec(
                    name="left_arm",
                    joints=(
                        JointSpec("left_j1", "rad", lower=0.0, upper=0.0),
                        JointSpec("left_j2", "rad", lower=0.0, upper=0.0),
                    ),
                    capabilities=("servo_joint",),
                ),
                MotionGroupSpec(
                    name="left_hand",
                    joints=(
                        JointSpec("left_gripper_joint", "rad", lower=0.0, upper=0.0),
                    ),
                    capabilities=("servo_joint",),
                ),
                MotionGroupSpec(
                    name="right_gripper",
                    joints=(
                        JointSpec("right_finger", "normalized", lower=0.0, upper=0.0),
                    ),
                    capabilities=("servo_joint",),
                ),
            )
        ),
    )
    prof = profile_from_embodiment_spec(degenerate_spec)
    assert prof.arms["left"].joint_limits == ()
    assert prof.hands["left"].hand_model == "dm_gripper"
    assert prof.hands["left"].joint_limits == DM_GRIPPER_JOINT_LIMITS
    assert prof.hands["right"].unit == "normalized"
    assert prof.hands["right"].joint_limits == ((0.0, 1.0),)


# ---------------------------------------------------------------------------
# C40: W3C traceparent validation, config, CLI & propagation
# ---------------------------------------------------------------------------


def test_c40_traceparent_generation_and_validation() -> None:
    tp = generate_traceparent()
    assert is_valid_traceparent(tp)
    assert tp.startswith("00-") and tp.endswith("-01")
    assert len(tp) == 55
    assert validate_traceparent(f"  {tp}  ") == tp

    unsampled = generate_traceparent(sampled=False)
    assert is_valid_traceparent(unsampled)
    assert unsampled.endswith("-00")

    for bad in (
        "",
        "teleop-1234567890ab",
        "01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",  # wrong version
        "00-00000000000000000000000000000000-00f067aa0ba902b7-01",  # zero trace-id
        "00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01",  # zero span-id
        "00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01",  # uppercase
        "00-short-00f067aa0ba902b7-01",
    ):
        assert not is_valid_traceparent(bad)
        with pytest.raises(ValueError, match="traceparent"):
            validate_traceparent(bad)

    with pytest.raises(ValueError, match="traceparent"):
        RecordingConfig(traceparent="not-a-traceparent")


def test_c40_sink_propagates_traceparent_to_acquisition_and_stub_metadata() -> None:
    tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    acq = _MinimalFakeAcquisitionClient()
    fake = _MinimalFakeRobotClient(acquisition=acq)
    sink = StatorControlSink(target="localhost:50051", client_factory=fake)
    sink.connect()
    try:
        sink.start_recording(run_id="ep_tp_unit", traceparent=tp)
    finally:
        sink.close()

    method, kwargs = acq.calls[-1]
    assert method == "start"
    assert kwargs["trace_id"] == tp
    assert kwargs["traceparent"] == tp


def test_c40_cli_traceparent_flag_wires_into_recording_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli_mod = importlib.import_module("stator_teleop.cli.main")
    captured: dict[str, Any] = {}

    class _CapturingSession:
        def __init__(
            self, profile: Any, config: SessionConfig, sink: Any, **_kw: Any
        ) -> None:
            captured["profile"] = profile
            captured["config"] = config

        def run(self, **_kw: Any) -> Any:
            from stator_teleop.session.session import SessionStats

            return SessionStats(ticks=1)

    monkeypatch.setattr(cli_mod, "TeleopSession", _CapturingSession)

    external_tp = "00-11112222333344445555666677778888-9999aaaabbbbcccc-01"
    rc = cli_main(
        [
            "run",
            "--profile",
            "tianji-sharpa",
            "--no-tui",
            "--max-ticks",
            "1",
            "--traceparent",
            external_tp,
        ]
    )
    assert rc == 0
    assert captured["config"].recording.traceparent == external_tp

    # Invalid CLI --traceparent fails fast with ValueError.
    with pytest.raises(ValueError, match="traceparent"):
        cli_main(
            [
                "run",
                "--profile",
                "tianji-sharpa",
                "--no-tui",
                "--max-ticks",
                "1",
                "--traceparent",
                "invalid-traceparent",
            ]
        )


def test_c40_external_traceparent_override_in_session_and_attach_sidecar(
    tmp_path: Path,
) -> None:
    ext_tp = "00-abcdef0123456789abcdef0123456789-0123456789abcdef-01"
    explicit_tp = "00-fedcba9876543210fedcba9876543210-fedcba9876543210-01"

    class _SpySink(_BaseRecordingFakeSink):
        def upload_sidecar(
            self,
            *,
            run_id: str,
            payload: bytes,
            stream_name: str = "teleop_input.jsonl",
            traceparent: str | None = None,
        ) -> dict[str, Any]:
            del traceparent
            return {
                "run_id": run_id,
                "relative_path": f"sidecars/test/{stream_name}",
                "bytes_written": len(payload),
                "sha256_hex": "deadbeef",
            }

    sink = _SpySink()
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=False,
                sidecar_dir=tmp_path,
                stream_sidecar=False,
                traceparent=ext_tp,
            )
        ),
        sink,
    )
    session.start()
    try:
        # Uses RecordingConfig.traceparent when not explicitly overridden.
        session.start_episode(run_id="ep_cfg_tp")
        assert session.active_traceparent == ext_tp
        session.stop_episode(outcome="success")

        # Explicit start_episode(traceparent=...) overrides RecordingConfig.traceparent.
        session.start_episode(run_id="ep_exp_tp", traceparent=explicit_tp)
        assert session.active_traceparent == explicit_tp
        session.stop_episode(outcome="success")

        # attach_sidecar records traceparent in sidecar header metadata too.
        session.attach_sidecar("sup_tp_01", traceparent=explicit_tp)
        session.push_sidecar()
    finally:
        session.close()

    assert sink.traceparents == [ext_tp, explicit_tp]
    for run_name, expected in (
        ("ep_cfg_tp", ext_tp),
        ("ep_exp_tp", explicit_tp),
        ("sup_tp_01", explicit_tp),
    ):
        hdr = json.loads(
            (tmp_path / f"{run_name}.jsonl").read_text(encoding="utf-8").splitlines()[0]
        )
        assert isinstance(hdr, Mapping)
        assert hdr["metadata"]["traceparent"] == expected
