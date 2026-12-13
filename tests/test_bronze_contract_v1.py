from __future__ import annotations

from collections.abc import Mapping, Sequence
import importlib
import json
import os
from pathlib import Path
import signal
import threading
import time
from typing import Any

import numpy as np
import pytest

from stator.core.acquisition import (
    AcquisitionServiceInfo,
    AcquisitionStatus,
    ActiveAcquisitionSummary,
    MarkEventResult,
    SidecarResult,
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
from stator.core.errors import StatorTransportError
from stator.core.geometry import Stamp
from stator_teleop.cli.main import main as cli_main
from stator_teleop.core import (
    MANUS_25_KEYPOINT_NAMES,
    SHARPA_UNPREFIXED_JOINTS,
    TIANJI_SHARPA_PROFILE,
    ArmInputSample,
    ArmJointSample,
    ArmSide,
    EpisodeKind,
    EpisodeOutcome,
    HandInputSample,
    HumanHandFrame,
    Pose,
    RecordingConfig,
    RetentionPolicy,
    RobotStateSnapshot,
    SessionConfig,
    TeleopCommand,
    TriggerEvent,
)
from stator_teleop.session import TeleopSession
from stator_teleop.sink import (
    DEFAULT_RUN_DIR_SIDECAR_FILENAME,
    SIDECAR_SCHEMA_VERSION,
    JsonlInputSidecar,
    StatorControlSink,
)

_SCHEMA_PATH = (
    Path(__file__).resolve().parents[1] / "contracts" / "teleop_sidecar_v1.schema.json"
)


def _resolve_json_pointer(root: Mapping[str, Any], ref: str) -> Mapping[str, Any]:
    if not ref.startswith("#/"):
        raise ValueError(f"Unsupported $ref: {ref!r}")
    node: Any = root
    for part in ref[2:].split("/"):
        node = node[part]
    assert isinstance(node, Mapping)
    return node


def _matches_type(value: Any, expected: str | Sequence[str]) -> bool:
    if isinstance(expected, str):
        types = (expected,)
    else:
        types = tuple(expected)
    for typ in types:
        if typ == "null" and value is None:
            return True
        if typ == "boolean" and isinstance(value, bool):
            return True
        if typ == "integer" and isinstance(value, int) and not isinstance(value, bool):
            return True
        if (
            typ == "number"
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
        ):
            return True
        if typ == "string" and isinstance(value, str):
            return True
        if typ == "array" and isinstance(value, list):
            return True
        if typ == "object" and isinstance(value, dict):
            return True
    return False


def _validate_schema(
    root: Mapping[str, Any],
    schema: Mapping[str, Any],
    value: Any,
    path: str = "$",
) -> list[str]:
    errors: list[str] = []

    if "$ref" in schema:
        target = _resolve_json_pointer(root, str(schema["$ref"]))
        errors.extend(_validate_schema(root, target, value, path))

    if "type" in schema and not _matches_type(value, schema["type"]):
        errors.append(
            f"{path}: value {value!r} ({type(value).__name__}) does not match type {schema['type']!r}"
        )
        return errors

    if "const" in schema and (
        type(value) is not type(schema["const"]) or value != schema["const"]
    ):
        errors.append(f"{path}: got {value!r}, expected const {schema['const']!r}")

    if "enum" in schema:
        allowed = schema["enum"]
        if not any(
            (v is None and value is None) or (type(v) is type(value) and v == value)
            for v in allowed
        ):
            errors.append(f"{path}: got {value!r}, not in enum {allowed!r}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            errors.append(
                f"{path}: string length {len(value)} < minLength {schema['minLength']}"
            )

    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            errors.append(
                f"{path}: array length {len(value)} < minItems {schema['minItems']}"
            )
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            errors.append(
                f"{path}: array length {len(value)} > maxItems {schema['maxItems']}"
            )
        if "items" in schema:
            for idx, item in enumerate(value):
                errors.extend(
                    _validate_schema(root, schema["items"], item, f"{path}[{idx}]")
                )

    if isinstance(value, dict):
        for req in schema.get("required", ()):
            if req not in value:
                errors.append(f"{path}: missing required key {req!r}")
        props = schema.get("properties", {})
        for key, prop_schema in props.items():
            if key in value:
                errors.extend(
                    _validate_schema(root, prop_schema, value[key], f"{path}.{key}")
                )
        if schema.get("additionalProperties") is False:
            extra = set(value) - set(props)
            if extra:
                errors.append(
                    f"{path}: unexpected additional properties {sorted(extra)}"
                )

    for sub in schema.get("allOf", ()):
        errors.extend(_validate_schema(root, sub, value, path))

    if "if" in schema:
        if_errors = _validate_schema(root, schema["if"], value, path)
        if not if_errors and "then" in schema:
            errors.extend(_validate_schema(root, schema["then"], value, path))
        elif if_errors and "else" in schema:
            errors.extend(_validate_schema(root, schema["else"], value, path))

    if "oneOf" in schema:
        matches = sum(
            1
            for branch in schema["oneOf"]
            if not _validate_schema(root, branch, value, path)
        )
        if matches != 1:
            errors.append(f"{path}: matched {matches} oneOf branches (expected 1)")

    return errors


class _FakeAcquisitionClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._active_run_id: str | None = None

    def get_service_info(self) -> AcquisitionServiceInfo:
        return AcquisitionServiceInfo(
            collection_modes=("teleop", "autonomous"),
            embodiment_ready=True,
        )

    def start(self, **kwargs: Any) -> AcquisitionStatus:
        self.calls.append(("start", dict(kwargs)))
        run_id = kwargs.get("run_id") or "r1"
        self._active_run_id = run_id
        return AcquisitionStatus(
            summary=ActiveAcquisitionSummary(
                run_id=run_id, episode_uuid="ep-uuid-1", state="recording"
            ),
        )

    def mark_event(
        self,
        kind: str,
        *,
        payload: Mapping[str, Any] | None = None,
        expected_run_id: str = "",
    ) -> MarkEventResult:
        self.calls.append(
            (
                "mark_event",
                {
                    "kind": kind,
                    "payload": dict(payload or {}),
                    "expected_run_id": expected_run_id,
                },
            )
        )
        return MarkEventResult(
            run_id=expected_run_id or self._active_run_id or "r1",
            kind=kind,
            stamp=Stamp(
                source_ns=None, clock_domain="monotonic", server_monotonic_ns=1234
            ),
        )

    def stop(self, **kwargs: Any) -> AcquisitionStatus:
        self.calls.append(("stop", dict(kwargs)))
        run_id = kwargs.get("expected_run_id") or self._active_run_id or "r1"
        self._active_run_id = None
        return AcquisitionStatus(
            summary=ActiveAcquisitionSummary(
                run_id=run_id, episode_uuid="ep-uuid-1", state="complete"
            ),
            outcome=kwargs.get("outcome", "success"),
        )

    def cancel(
        self, *, expected_run_id: str = "", reason: str = ""
    ) -> AcquisitionStatus:
        self.calls.append(
            ("cancel", {"expected_run_id": expected_run_id, "reason": reason})
        )
        run_id = expected_run_id or self._active_run_id or "r1"
        self._active_run_id = None
        return AcquisitionStatus(
            summary=ActiveAcquisitionSummary(run_id=run_id, state="canceled"),
            outcome="aborted",
            op_status="canceled",
        )

    def get_status(self, *, run_id: str = "") -> AcquisitionStatus:
        self.calls.append(("get_status", {"run_id": run_id}))
        return AcquisitionStatus(
            summary=ActiveAcquisitionSummary(
                run_id=run_id or self._active_run_id or "r1",
                state="recording",
            ),
        )

    def upload_sidecar(
        self,
        *,
        run_id: str,
        producer_id: str,
        stream_name: str,
        payload: bytes,
        media_type: str = "application/jsonl",
        chunk_size: int = 64 * 1024,
    ) -> SidecarResult:
        self.calls.append(
            (
                "upload_sidecar",
                {
                    "run_id": run_id,
                    "producer_id": producer_id,
                    "stream_name": stream_name,
                    "payload": payload,
                    "media_type": media_type,
                    "chunk_size": chunk_size,
                },
            )
        )
        return SidecarResult(
            run_id=run_id,
            relative_path=f"sidecars/{producer_id}/{stream_name}",
            bytes_written=len(payload),
            sha256_hex="abc123",
        )


class _FakeRobotClient:
    def __init__(self) -> None:
        self._spec = EmbodimentSpec(
            station=StationIdentity(
                robot_type="tianji_sharpa",
                robot_id="tianji-01",
            ),
            provenance=SoftwareProvenance(spec_version="3.0", use_sim_time=False),
            model=RobotModel(
                groups=(
                    MotionGroupSpec(
                        name="left_arm",
                        joints=(JointSpec(name="left_j1", unit="rad"),),
                        allowed_modes=("servo_pose",),
                        base_frame="torso",
                        tip_frame="TCP_Link_L",
                        supported_spaces=("cartesian",),
                        capabilities=("servo_pose",),
                    ),
                ),
                sensors=(),
            ),
            protocol_revision=PROTOCOL_REVISION,
        )
        self.acquisition = _FakeAcquisitionClient()
        self.leases: dict[str, LeaseInfo] = {}
        self._epoch = 0

    def __call__(self, **_kwargs: Any) -> _FakeRobotClient:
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


class _FakeArmInput:
    def __init__(self, *, name: str = "fake_arm") -> None:
        self._name = name
        self.samples: dict[ArmSide, ArmInputSample] = {}

    @property
    def name(self) -> str:
        return self._name

    def start(self) -> None:
        return None

    def poll(self, now_s: float) -> dict[ArmSide, ArmInputSample]:
        del now_s
        return dict(self.samples)

    def close(self) -> None:
        return None


class _FakeTriggerSource:
    def __init__(self, *, name: str = "keyboard") -> None:
        self._name = name
        self._queue: list[TriggerEvent] = []

    @property
    def name(self) -> str:
        return self._name

    def emit(self, event: TriggerEvent) -> None:
        self._queue.append(event)

    def start(self) -> None:
        return None

    def poll(self, now_s: float) -> list[TriggerEvent]:
        del now_s
        events = list(self._queue)
        self._queue.clear()
        return events

    def close(self) -> None:
        return None


class _RecordingV1FakeSink:
    """Self-contained ControlSink test double for Wave 1B recording contracts."""

    def __init__(
        self,
        *,
        run_dir: Path | str | None = None,
        episode_uuid: str | None = None,
        status_response: dict[str, Any] | None = None,
    ) -> None:
        self.run_dir = run_dir
        self.episode_uuid = episode_uuid
        self.status_response: dict[str, Any] = (
            dict(status_response)
            if status_response is not None
            else {"ok": True, "recording": False, "active_run_id": None}
        )
        self._run_counter = 0
        self.status_calls = 0
        self.recording_starts: list[dict[str, Any]] = []
        self.recording_marks: list[dict[str, Any]] = []
        self.recording_stops: list[dict[str, Any]] = []

    def connect(self) -> None:
        return None

    def disconnect(self) -> None:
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

    def list_tools(self) -> tuple[str, ...]:
        return ()

    def call_tool(
        self, name: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        del name, payload
        return {"ok": True}

    @property
    def lease_error(self) -> Exception | None:
        return None

    def start_recording(
        self,
        *,
        run_id: str | None = None,
        collection_mode: str = "teleop",
        task: str | None = None,
        task_id: str | None = None,
        operator_id: str | None = None,
        tags: Mapping[str, str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        episode_kind: EpisodeKind | None = None,
        contains_recovery: bool | None = None,
        failure_mode: str | None = None,
        retention_policy: RetentionPolicy | None = None,
        assignment_id: str | None = None,
        scene_id: str | None = None,
        traceparent: str | None = None,
        require_action_source: bool = False,
    ) -> dict[str, Any]:
        del traceparent, require_action_source
        self._run_counter += 1
        effective_id = run_id or f"run_{self._run_counter:03d}"
        entry: dict[str, Any] = {
            "run_id": effective_id,
            "collection_mode": collection_mode,
            "tags": dict(tags or {}),
            "metadata": dict(metadata or {}),
        }
        for key, value in (
            ("task", task),
            ("task_id", task_id),
            ("operator_id", operator_id),
            ("episode_kind", episode_kind),
            ("contains_recovery", contains_recovery),
            ("failure_mode", failure_mode),
            ("retention_policy", retention_policy),
            ("assignment_id", assignment_id),
            ("scene_id", scene_id),
        ):
            if value is not None:
                entry[key] = value
        self.recording_starts.append(entry)
        res: dict[str, Any] = {"run_id": effective_id, "status": "recording"}
        if self.run_dir is not None:
            res["run_dir"] = str(self.run_dir)
        if self.episode_uuid is not None:
            res["episode_uuid"] = self.episode_uuid
        return res

    def mark_recording(
        self,
        kind: str,
        payload: Mapping[str, Any] | None = None,
        *,
        expected_run_id: str | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {"kind": kind, "payload": dict(payload or {})}
        if expected_run_id is not None:
            entry["expected_run_id"] = expected_run_id
        self.recording_marks.append(entry)
        return {"ok": True}

    def stop_recording(
        self,
        *,
        outcome: EpisodeOutcome | None = None,
        outcome_reason: str | None = None,
        tags_update: Mapping[str, str] | None = None,
        metadata_update: Mapping[str, Any] | None = None,
        diagnose: bool = False,
        expected_run_id: str | None = None,
        episode_kind: EpisodeKind | None = None,
        contains_recovery: bool | None = None,
        failure_mode: str | None = None,
        retention_policy: RetentionPolicy | None = None,
        assignment_id: str | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "outcome": outcome,
            "outcome_reason": outcome_reason,
            "tags_update": dict(tags_update) if tags_update is not None else None,
            "metadata_update": (
                dict(metadata_update) if metadata_update is not None else None
            ),
            "diagnose": diagnose,
        }
        for key, value in (
            ("expected_run_id", expected_run_id),
            ("episode_kind", episode_kind),
            ("contains_recovery", contains_recovery),
            ("failure_mode", failure_mode),
            ("retention_policy", retention_policy),
            ("assignment_id", assignment_id),
        ):
            if value is not None:
                entry[key] = value
        self.recording_stops.append(entry)
        return {"status": "stopped", "outcome": outcome}

    def status_recording(self) -> dict[str, Any]:
        self.status_calls += 1
        return dict(self.status_response)

    def close(self) -> None:
        return None


def _wait_step_until(
    session: TeleopSession,
    predicate: Any,
    *,
    tick_s: float = 0.0,
    timeout_s: float = 2.0,
) -> bool:
    deadline = time.monotonic() + timeout_s
    t = tick_s
    while time.monotonic() < deadline:
        session.step(t)
        if predicate():
            return True
        time.sleep(0.005)
        t += 0.01
    return bool(predicate())


def test_teleop_sidecar_v1_schema_validates_all_real_records_and_rejects_invalid(
    tmp_path: Path,
) -> None:
    assert _SCHEMA_PATH.is_file()
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"

    sidecar_path = tmp_path / "full_records.jsonl"
    hand_names = tuple(f"left_{n}" for n in SHARPA_UNPREFIXED_JOINTS)
    kps = np.zeros((len(MANUS_25_KEYPOINT_NAMES), 3), dtype=np.float64)
    ori = np.tile(
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
        (len(MANUS_25_KEYPOINT_NAMES), 1),
    )

    with JsonlInputSidecar(
        sidecar_path,
        run_id="run_schema_01",
        metadata={"profile": "tianji-sharpa"},
        episode_uuid="ep-uuid-0001",
    ) as sidecar:
        assert sidecar.episode_uuid == "ep-uuid-0001"
        sidecar.write_arm(
            ArmInputSample(
                side="left",
                pose=Pose("torso", 0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0),
                gripped=True,
                stamp_s=10.1,
                raw_grip=0.8,
            )
        )
        sidecar.write_arm(
            ArmJointSample(
                side="right",
                positions=(0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.0),
                gripped=True,
                stamp_s=10.2,
                joint_names=tuple(f"j{i}" for i in range(1, 8)),
                gripper=0.5,
            )
        )
        sidecar.write_hand(
            HandInputSample(
                side="left",
                joint_names=hand_names,
                positions=tuple(0.01 * i for i in range(len(hand_names))),
                stamp_s=10.3,
            )
        )
        sidecar.write_hand(
            HumanHandFrame(
                side="right",
                positions=kps,
                orientations_xyzw=ori,
                stamp_s=10.4,
            )
        )
        sidecar.write_hand(
            HumanHandFrame(
                side="left",
                positions=kps,
                orientations_xyzw=None,
                stamp_s=10.45,
            )
        )
        sidecar.write_trigger(
            TriggerEvent(
                kind="episode_start",
                stamp_s=10.5,
                side=None,
                source="keyboard",
                payload={"note": "go"},
            )
        )
        sidecar.record_command(
            10.6,
            TeleopCommand(
                arm_poses={
                    "left_arm": Pose("torso", 0.2, 0.1, 0.4, 0.0, 0.0, 0.0, 1.0)
                },
                arm_joints={"right_arm": (0.1, 0.2, 0.3)},
                hand_joints={"left_hand": (0.4, 0.5, 0.6)},
            ),
        )

    records = [
        json.loads(line)
        for line in sidecar_path.read_text(encoding="utf-8").splitlines()
    ]
    kinds = [r["kind"] for r in records]
    assert kinds == [
        "header",
        "arm",
        "arm_joint",
        "hand",
        "human_hand",
        "human_hand",
        "trigger",
        "arm_target",
        "arm_target",
        "hand_target",
    ]
    header = records[0]
    assert header["schema_version"] == SIDECAR_SCHEMA_VERSION
    assert header["episode_uuid"] == "ep-uuid-0001"
    assert header["host_boot_id"] is None or isinstance(header["host_boot_id"], str)

    for idx, rec in enumerate(records):
        errs = _validate_schema(schema, schema, rec, f"$[{idx}]")
        assert errs == [], f"Record {idx} ({rec['kind']}) failed schema: {errs}"

    # Negative schema checks prove the validator and schema enforce constraints.
    invalid_records = [
        {"kind": "unknown_kind", "stamp_s": 1.0},
        {
            "kind": "header",
            "run_id": "run_1",
            "unix_wall_s": 1.0,
            "monotonic_s": 2.0,
            "metadata": {},
        },  # missing schema_version
        {
            "kind": "header",
            "schema_version": "teleop.sidecar.v99",
            "run_id": "run_1",
            "unix_wall_s": 1.0,
            "monotonic_s": 2.0,
            "metadata": {},
        },  # wrong schema_version
        {
            "kind": "header",
            "schema_version": "teleop.sidecar.v1",
            "run_id": "",
            "unix_wall_s": 1.0,
            "monotonic_s": 2.0,
            "metadata": {},
        },  # empty run_id
        {
            "kind": "arm_target",
            "group": "left_arm",
            "stamp_s": 1.0,
        },  # neither pose nor positions
        {
            "kind": "arm_target",
            "group": "left_arm",
            "stamp_s": 1.0,
            "pose": {
                "frame_id": "torso",
                "x": 0.0,
                "y": 0.0,
                "z": 0.0,
                "qx": 0.0,
                "qy": 0.0,
                "qz": 0.0,
                "qw": 1.0,
            },
            "positions": [0.1, 0.2],
        },  # both pose and positions violates oneOf
    ]
    for bad in invalid_records:
        assert _validate_schema(schema, schema, bad) != [], (
            f"Expected invalid record to fail schema: {bad}"
        )


def test_sidecar_safe_creation_and_fsync_only_on_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "durable.jsonl"
    fsync_fds: list[int] = []
    real_fsync = os.fsync

    def _spy_fsync(fd: int) -> None:
        fsync_fds.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _spy_fsync)

    with pytest.raises(ValueError, match="run_id"):
        JsonlInputSidecar(tmp_path / "empty_id.jsonl", run_id="  ")

    sidecar = JsonlInputSidecar(path, run_id="run_durable")
    expected_fd = sidecar._fh.fileno() if sidecar._fh is not None else -1
    sidecar.write_arm(ArmInputSample("left", Pose("torso", 0.1, 0.2, 0.3), True, 1.0))
    sidecar.write_trigger(TriggerEvent(kind="mode_next", stamp_s=1.1, source="kb"))
    sidecar.record_command(1.2, TeleopCommand(hand_joints={"left_hand": (0.1, 0.2)}))
    sidecar.flush()
    assert fsync_fds == []

    sidecar.close()
    assert fsync_fds == [expected_fd]

    # Idempotent second close does not fsync again.
    sidecar.close()
    assert fsync_fds == [expected_fd]

    # Default overwrite=False refuses silent clobber of an existing sidecar.
    with pytest.raises(FileExistsError):
        JsonlInputSidecar(path, run_id="run_durable_2")

    # Explicit overwrite=True permits replacement.
    with JsonlInputSidecar(path, run_id="run_durable_2", overwrite=True) as sc2:
        assert sc2.run_id == "run_durable_2"


def test_sink_recording_v1_fields_diagnose_expected_run_id_and_status() -> None:
    fake = _FakeRobotClient()
    sink = StatorControlSink(target="localhost:50051", client_factory=fake)
    sink.connect()

    sink.start_recording(
        run_id="r1",
        episode_kind="recovery",
        contains_recovery=True,
        failure_mode="slip_drop",
        retention_policy="retain_recovery",
        assignment_id="assign-42",
        scene_id="kitchen_counter_03",
    )
    assert "recording" in fake.leases
    method, start_args = fake.acquisition.calls[-1]
    assert method == "start"
    assert start_args["run_id"] == "r1"
    assert start_args["collection_mode"] == "teleop"
    assert start_args["episode_kind"] == "recovery"
    assert start_args["retention_policy"] == "retain_recovery"
    assert start_args["assignment_id"] == "assign-42"
    assert start_args["scene_id"] == "kitchen_counter_03"
    assert start_args["metadata"]["contains_recovery"] is True
    assert start_args["metadata"]["failure_mode"] == "slip_drop"

    mark = sink.mark_recording("clutch_paused", {"side": "left"}, expected_run_id="r1")
    assert mark["ok"] is True
    assert mark["server_monotonic_ns"] == 1234
    assert fake.acquisition.calls[-1] == (
        "mark_event",
        {
            "kind": "clutch_paused",
            "payload": {"side": "left"},
            "expected_run_id": "r1",
        },
    )

    status = sink.status_recording()
    assert status["ok"] is True
    assert status["recording"] is True
    assert status["active_run_id"] == "r1"
    assert fake.acquisition.calls[-1] == ("get_status", {"run_id": ""})

    sink.stop_recording(
        outcome="success",
        expected_run_id="r1",
        episode_kind="recovery",
        contains_recovery=True,
        failure_mode="slip_drop",
        retention_policy="retain_recovery",
        assignment_id="assign-42",
    )
    assert "recording" not in fake.leases
    method, stop_args = fake.acquisition.calls[-1]
    assert method == "stop"
    assert stop_args["outcome"] == "success"
    assert stop_args["expected_run_id"] == "r1"
    assert stop_args["episode_kind"] == "recovery"
    assert stop_args["contains_recovery"] is True
    assert stop_args["failure_mode"] == "slip_drop"
    assert stop_args["retention_policy"] == "retain_recovery"
    assert stop_args["metadata_update"]["assignment_id"] == "assign-42"

    sink.stop_recording(diagnose=True)
    method, diag_args = fake.acquisition.calls[-1]
    assert method == "stop"
    assert diag_args["metadata_update"]["diagnose"] is True


def test_session_colocated_run_dir_sidecar_relative_path_and_episode_uuid(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "bronze" / "run_001"
    run_dir.mkdir(parents=True)
    sink = _RecordingV1FakeSink(
        run_dir=run_dir,
        episode_uuid="uuid-colocated-99",
    )
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=False,
                scene_id="tabletop_bin_01",
            )
        ),
        sink,
    )
    session.start()
    try:
        session.start_episode()
        assert session.sidecar is not None
        expected_file = (run_dir / DEFAULT_RUN_DIR_SIDECAR_FILENAME).resolve()
        assert session.sidecar.path == expected_file
        assert session.sidecar.episode_uuid == "uuid-colocated-99"
        assert sink.recording_starts[0]["scene_id"] == "tabletop_bin_01"

        session.stop_episode(outcome="success")

        assert expected_file.is_file()
        assert (
            sink.recording_stops[0]["metadata_update"]["teleop_sidecar_path"]
            == DEFAULT_RUN_DIR_SIDECAR_FILENAME
        )
        assert "teleop_sidecar_origin" not in sink.recording_stops[0]["metadata_update"]
        assert sink.recording_stops[0]["expected_run_id"] == "run_001"
        assert all(
            mark["expected_run_id"] == "run_001" for mark in sink.recording_marks
        )

        schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
        lines = [
            json.loads(line)
            for line in expected_file.read_text(encoding="utf-8").splitlines()
        ]
        assert lines[0]["schema_version"] == SIDECAR_SCHEMA_VERSION
        assert lines[0]["episode_uuid"] == "uuid-colocated-99"
        assert lines[0]["metadata"]["teleop_sidecar_path"] == "teleop_input.jsonl"
        assert _validate_schema(schema, schema, lines[0]) == []
    finally:
        session.close()

    # Explicit sidecar_dir=Path("run_dir") works even when sidecar_in_run_dir=False.
    run_dir2 = tmp_path / "bronze" / "run_002"
    run_dir2.mkdir(parents=True)
    sink2 = _RecordingV1FakeSink(run_dir=run_dir2)
    session2 = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=False,
                sidecar_dir=Path("run_dir"),
                sidecar_in_run_dir=False,
            )
        ),
        sink2,
    )
    session2.start()
    try:
        session2.start_episode(run_id="run_002")
        assert "teleop_sidecar_path" not in sink2.recording_starts[0]["metadata"]
        session2.stop_episode(outcome="success")
        assert (run_dir2 / "teleop_input.jsonl").is_file()
        assert (
            sink2.recording_stops[0]["metadata_update"]["teleop_sidecar_path"]
            == "teleop_input.jsonl"
        )
    finally:
        session2.close()

    # Opting out via sidecar_in_run_dir=False with sidecar_dir=None writes no sidecar.
    run_dir3 = tmp_path / "bronze" / "run_003"
    run_dir3.mkdir(parents=True)
    sink3 = _RecordingV1FakeSink(run_dir=run_dir3)
    session3 = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=False,
                sidecar_dir=None,
                sidecar_in_run_dir=False,
            )
        ),
        sink3,
    )
    session3.start()
    try:
        session3.start_episode(run_id="run_003")
        assert session3.sidecar is None
        session3.stop_episode(outcome="success")
        assert not (run_dir3 / "teleop_input.jsonl").exists()
        assert "teleop_sidecar_path" not in sink3.recording_stops[0]["metadata_update"]
    finally:
        session3.close()


def test_session_cross_host_sidecar_sets_remote_origin_and_avoids_unreachable_path(
    tmp_path: Path,
) -> None:
    op_sidecar_dir = tmp_path / "operator_local_sidecars"
    remote_run_dir = tmp_path / "does_not_exist_on_operator_host" / "run_001"
    sink = _RecordingV1FakeSink(run_dir=remote_run_dir)
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            recording=RecordingConfig(
                enabled=False,
                sidecar_dir=op_sidecar_dir,
            )
        ),
        sink,
    )
    session.start()
    try:
        # Server-generated run_id: local sidecar still written, manifest omits unreachable path.
        session.start_episode()
        session.stop_episode(outcome="success")
        assert (op_sidecar_dir / "run_001.jsonl").is_file()
        stop_meta_1 = sink.recording_stops[0]["metadata_update"]
        assert stop_meta_1["teleop_sidecar_origin"] == "remote_host"
        assert "teleop_sidecar_path" not in stop_meta_1

        # Explicit run_id: start sent optimistic path, stop clears it to None + sets remote_host.
        session.start_episode(run_id="explicit_remote_02")
        session.stop_episode(outcome="success")
        assert (op_sidecar_dir / "explicit_remote_02.jsonl").is_file()
        stop_meta_2 = sink.recording_stops[1]["metadata_update"]
        assert stop_meta_2["teleop_sidecar_origin"] == "remote_host"
        assert stop_meta_2["teleop_sidecar_path"] is None
    finally:
        session.close()


def test_session_partial_start_rollback_on_sidecar_init_failure(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "bronze" / "run_clash"
    run_dir.mkdir(parents=True)
    # Pre-create teleop_input.jsonl so JsonlInputSidecar raises FileExistsError.
    (run_dir / DEFAULT_RUN_DIR_SIDECAR_FILENAME).write_text(
        "existing\n", encoding="utf-8"
    )

    sink = _RecordingV1FakeSink(run_dir=run_dir)
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(recording=RecordingConfig(enabled=False)),
        sink,
    )
    session.start()
    try:
        with pytest.raises(FileExistsError):
            session.start_episode(run_id="run_clash")

        assert session.recording_active is False
        assert session.active_run_id is None
        assert session.sidecar is None
        assert session.stats.episodes_started == 0
        assert len(sink.recording_stops) == 1
        assert sink.recording_stops[0]["outcome"] == "aborted"
        assert sink.recording_stops[0]["outcome_reason"] == "sidecar_init_failed"
        assert sink.recording_stops[0]["expected_run_id"] == "run_clash"
    finally:
        session.close()


def test_session_reconnect_orphan_recording_cleanup(tmp_path: Path) -> None:
    run_dir = tmp_path / "bronze" / "ep_orphan"
    run_dir.mkdir(parents=True)
    sink = _RecordingV1FakeSink(
        run_dir=run_dir,
        status_response={
            "ok": True,
            "recording": True,
            "active_run_id": "ep_orphan",
        },
    )
    arm_in = _FakeArmInput()
    trig = _FakeTriggerSource(name="keyboard")
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            wait_for_server=True,
            reconnect_interval_s=0.05,
            require_grip=True,
            start_clutched=False,
        ),
        sink,
        arm_input=arm_in,
        triggers=(trig,),
    )
    session.start()
    try:
        assert _wait_step_until(
            session, lambda: session.connection_state == "connected"
        )
        session.start_episode(run_id="ep_orphan")
        assert session.recording_active is True

        # Simulate transport drop mid-episode on observe/send_servo.
        def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise StatorTransportError("grpc stream reset")

        orig_observe = sink.observe
        sink.observe = _boom  # type: ignore[method-assign]
        arm_in.samples = {
            "left": ArmInputSample(
                "left", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=1.0
            )
        }
        session.step(1.0)
        assert session.connection_state == "reconnecting"
        assert session.recording_active is False
        assert session.active_run_id is None

        # Restore transport and reconnect -> should query status_recording and stop orphan!
        sink.observe = orig_observe  # type: ignore[method-assign]
        trig.emit(TriggerEvent(kind="reconnect", stamp_s=1.1, source="keyboard"))
        assert _wait_step_until(
            session, lambda: session.connection_state == "connected", tick_s=1.1
        )
        assert session.flush_recording_ops(timeout_s=2.0)
        assert sink.status_calls == 1
        assert len(sink.recording_stops) == 1
        assert sink.recording_stops[0]["outcome"] == "aborted"
        assert sink.recording_stops[0]["outcome_reason"] == "transport_disconnect"
        assert sink.recording_stops[0]["expected_run_id"] == "ep_orphan"

        # If remote status reports a DIFFERENT run_id, do NOT stop it.
        sink.status_response = {
            "ok": True,
            "recording": True,
            "active_run_id": "different_operator_run",
        }
        run_dir2 = tmp_path / "bronze" / "ep_mine_2"
        run_dir2.mkdir(parents=True)
        sink.run_dir = run_dir2
        session.start_episode(run_id="ep_mine_2")
        # Release grip once after reconnect-clutch safety hold, then engage to trigger observe().
        arm_in.samples = {
            "left": ArmInputSample(
                "left", Pose("torso", 0.0, 0.0, 0.0), gripped=False, stamp_s=1.9
            )
        }
        session.step(1.9)
        sink.observe = _boom  # type: ignore[method-assign]
        arm_in.samples = {
            "left": ArmInputSample(
                "left", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=2.0
            )
        }
        session.step(2.0)
        assert session.connection_state == "reconnecting"

        sink.observe = orig_observe  # type: ignore[method-assign]
        trig.emit(TriggerEvent(kind="reconnect", stamp_s=2.1, source="keyboard"))
        assert _wait_step_until(
            session, lambda: session.connection_state == "connected", tick_s=2.1
        )
        assert session.flush_recording_ops(timeout_s=2.0)
        assert sink.status_calls == 2
        assert len(sink.recording_stops) == 1  # untouched!
    finally:
        session.close()


def test_cli_and_session_forward_recovery_tags_and_scene_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_dir = tmp_path / "bronze" / "ep_rec_01"
    run_dir.mkdir(parents=True)
    run_sink = _RecordingV1FakeSink(run_dir=run_dir, episode_uuid="ep-uuid-cli")
    cli_main_module = importlib.import_module("stator_teleop.cli.main")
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
            "ep_rec_01",
            "--episode-kind",
            "recovery",
            "--contains-recovery",
            "--failure-mode",
            "grasp_slip",
            "--retention-policy",
            "retain_recovery",
            "--assignment-id",
            "assign-77",
            "--scene-id",
            "lab_table_02",
            "--no-tui",
        ]
    )
    assert rc == 0
    _ = json.loads(capsys.readouterr().out)

    start_call = run_sink.recording_starts[0]
    assert start_call["episode_kind"] == "recovery"
    assert start_call["contains_recovery"] is True
    assert start_call["failure_mode"] == "grasp_slip"
    assert start_call["retention_policy"] == "retain_recovery"
    assert start_call["assignment_id"] == "assign-77"
    assert start_call["scene_id"] == "lab_table_02"
    assert (
        run_sink.recording_stops[0]["metadata_update"]["teleop_sidecar_path"]
        == "teleop_input.jsonl"
    )
    assert (run_dir / "teleop_input.jsonl").is_file()

    # Verify stop_episode explicit tagging overrides forward cleanly.
    sink2 = _RecordingV1FakeSink()
    session2 = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(recording=RecordingConfig(enabled=False)),
        sink2,
    )
    session2.start()
    try:
        session2.start_episode(run_id="ep_tag_stop")
        session2.stop_episode(
            outcome="success",
            episode_kind="recovery",
            contains_recovery=True,
            failure_mode="re_grasp",
            retention_policy="retain_recovery",
            assignment_id="assign-88",
        )
        stop_call = sink2.recording_stops[0]
        assert stop_call["episode_kind"] == "recovery"
        assert stop_call["contains_recovery"] is True
        assert stop_call["failure_mode"] == "re_grasp"
        assert stop_call["retention_policy"] == "retain_recovery"
        assert stop_call["assignment_id"] == "assign-88"
        assert stop_call["expected_run_id"] == "ep_tag_stop"
    finally:
        session2.close()


def test_sink_stop_recording_typed_acquisition_fields_and_sidecar_upload() -> None:
    fake = _FakeRobotClient()
    sink = StatorControlSink(target="localhost:50051", client_factory=fake)
    sink.connect()

    upload_res = sink.upload_sidecar(
        run_id="ep_01",
        payload=b'{"kind":"header","run_id":"ep_01"}\n',
    )
    assert upload_res["relative_path"] == "sidecars/stator_teleop/teleop_input.jsonl"
    # StreamSidecar does NOT acquire or require 'recording' lease.
    assert "recording" not in fake.leases

    sink.stop_recording(
        outcome="success",
        outcome_reason="clean_grasp",
        tags_update={"reviewer": "op_1"},
        metadata_update={"teleop_sidecar_path": upload_res["relative_path"]},
        diagnose=False,
        expected_run_id="ep_01",
        episode_kind="recovery",
        contains_recovery=True,
        failure_mode="grasp_slip",
        retention_policy="retain_recovery",
        assignment_id="assign-42",
        sidecar_drain_timeout_s=2.0,
    )
    method, stop_args = fake.acquisition.calls[-1]
    assert method == "stop"
    assert stop_args["expected_run_id"] == "ep_01"
    assert stop_args["outcome"] == "success"
    assert stop_args["outcome_reason"] == "clean_grasp"
    assert stop_args["episode_kind"] == "recovery"
    assert stop_args["contains_recovery"] is True
    assert stop_args["failure_mode"] == "grasp_slip"
    assert stop_args["retention_policy"] == "retain_recovery"
    assert stop_args["tags_update"] == {"reviewer": "op_1"}
    assert stop_args["sidecar_drain_timeout_s"] == pytest.approx(2.0)
    assert stop_args["metadata_update"] == {
        "teleop_sidecar_path": "sidecars/stator_teleop/teleop_input.jsonl",
        "assignment_id": "assign-42",
    }


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_session_run_graceful_shutdown_on_signal_tears_down_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sig: signal.Signals,
) -> None:
    run_dir = tmp_path / "bronze" / f"ep_sig_{sig.value}"
    run_dir.mkdir(parents=True)

    fsync_fds: list[int] = []
    real_fsync = os.fsync

    def _spy_fsync(fd: int) -> None:
        fsync_fds.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", _spy_fsync)

    class _SignalTeardownSink(_RecordingV1FakeSink):
        def __init__(self, *, run_dir: Path) -> None:
            super().__init__(run_dir=run_dir, episode_uuid="ep-uuid-signal")
            self.tool_calls: list[tuple[str, dict[str, Any]]] = []
            self.lease_released = False
            self.closed = False

        def list_tools(self) -> tuple[str, ...]:
            return ("arm.left.free_drive",)

        def call_tool(
            self, name: str, payload: Mapping[str, Any] | None = None
        ) -> dict[str, Any]:
            self.tool_calls.append((name, dict(payload or {})))
            return {"ok": True}

        def release_lease(self, *, resource: str = "body") -> None:
            del resource
            self.lease_released = True

        def close(self) -> None:
            self.release_lease()
            self.closed = True

    sink = _SignalTeardownSink(run_dir=run_dir)
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            rate_hz=20.0,
            recording=RecordingConfig(enabled=True, run_id=f"ep_sig_{sig.value}"),
        ),
        sink,
    )
    prev_handler = signal.getsignal(sig)
    signalled = False

    def _sleep_and_signal(dt: float) -> None:
        nonlocal signalled
        del dt
        if not signalled:
            signalled = True
            # Simulate active free-drive when supervisor/systemd sends SIGTERM/SIGINT.
            session._free_drive_active = True
            os.kill(os.getpid(), sig)

    # Also test real background-thread signal wakeup with default time.sleep when sig == SIGTERM.
    if sig == signal.SIGTERM:
        fired = threading.Event()

        def _send_sigterm() -> None:
            deadline = time.monotonic() + 2.0
            while not session.recording_active and time.monotonic() < deadline:
                time.sleep(0.005)
            session._free_drive_active = True
            fired.set()
            os.kill(os.getpid(), signal.SIGTERM)

        th = threading.Thread(target=_send_sigterm, daemon=True)
        th.start()
        t0 = time.monotonic()
        stats = session.run(duration_s=10.0)
        elapsed = time.monotonic() - t0
        th.join(timeout=2.0)
        assert fired.is_set()
        assert elapsed < 2.0, f"SIGTERM shutdown stalled {elapsed:.2f}s"
    else:
        stats = session.run(max_ticks=50, sleep_fn=_sleep_and_signal)
        assert signalled is True

    assert stats.ticks >= 1
    assert session.phase == "stopped"
    assert session.recording_active is False
    assert session.free_drive_active is False
    assert session.sidecar is None
    assert sink.closed is True
    assert sink.lease_released is True
    assert ("arm.left.free_drive", {"data": False}) in sink.tool_calls
    assert len(sink.recording_stops) == 1
    assert sink.recording_stops[0]["outcome"] == "aborted"
    assert sink.recording_stops[0]["outcome_reason"] == "session_closed"
    assert (run_dir / DEFAULT_RUN_DIR_SIDECAR_FILENAME).is_file()
    assert len(fsync_fds) >= 1
    assert signal.getsignal(sig) is prev_handler
