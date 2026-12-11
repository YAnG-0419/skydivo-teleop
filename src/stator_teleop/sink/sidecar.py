from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import threading
import time
from typing import Any, TextIO

from stator_teleop.core import (
    ArmInputFrame,
    ArmInputSample,
    ArmJointSample,
    HandInputFrame,
    HandInputSample,
    HumanHandFrame,
    TeleopCommand,
    TriggerEvent,
)


class JsonlInputSidecar:
    """Lightweight pure-Python JSONL recorder for raw operator inputs."""

    def __init__(
        self,
        path: Path,
        *,
        run_id: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self._path = Path(path)
        self._run_id = run_id
        self._lock = threading.Lock()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: TextIO | None = self._path.open("w", encoding="utf-8")
        self._write_record(
            {
                "kind": "header",
                "run_id": run_id,
                "unix_wall_s": time.time(),
                "monotonic_s": time.monotonic(),
                "metadata": dict(metadata) if metadata is not None else {},
            }
        )
        self.flush()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def closed(self) -> bool:
        return self._fh is None

    def __enter__(self) -> JsonlInputSidecar:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _write_record(self, record: Mapping[str, Any]) -> None:
        line = json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n"
        with self._lock:
            if self._fh is None:
                raise RuntimeError("JsonlInputSidecar is closed")
            self._fh.write(line)

    def flush(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.flush()

    def write_arm(self, sample: ArmInputFrame) -> None:
        if isinstance(sample, ArmInputSample):
            self._write_record(
                {
                    "kind": "arm",
                    "side": sample.side,
                    "stamp_s": float(sample.stamp_s),
                    "gripped": bool(sample.gripped),
                    "raw_grip": (
                        None if sample.raw_grip is None else float(sample.raw_grip)
                    ),
                    "pose": {
                        "frame_id": sample.pose.frame_id,
                        "x": float(sample.pose.x),
                        "y": float(sample.pose.y),
                        "z": float(sample.pose.z),
                        "qx": float(sample.pose.qx),
                        "qy": float(sample.pose.qy),
                        "qz": float(sample.pose.qz),
                        "qw": float(sample.pose.qw),
                    },
                }
            )
        elif isinstance(sample, ArmJointSample):
            self._write_record(
                {
                    "kind": "arm_joint",
                    "side": sample.side,
                    "stamp_s": float(sample.stamp_s),
                    "gripped": bool(sample.gripped),
                    "joint_names": list(sample.joint_names),
                    "positions": [float(v) for v in sample.positions],
                    "gripper": (
                        None if sample.gripper is None else float(sample.gripper)
                    ),
                }
            )
        else:
            raise TypeError(f"Unsupported ArmInputFrame type: {type(sample).__name__}")

    def write_hand(self, sample: HandInputFrame) -> None:
        if isinstance(sample, HandInputSample):
            self._write_record(
                {
                    "kind": "hand",
                    "side": sample.side,
                    "stamp_s": float(sample.stamp_s),
                    "joint_names": list(sample.joint_names),
                    "positions": [float(v) for v in sample.positions],
                }
            )
        elif isinstance(sample, HumanHandFrame):
            self._write_record(
                {
                    "kind": "human_hand",
                    "side": sample.side,
                    "stamp_s": float(sample.stamp_s),
                    "schema_id": sample.schema_id,
                    "frame_id": sample.frame_id,
                    "keypoint_names": list(sample.keypoint_names),
                    "positions": sample.positions.tolist(),
                    "orientations_xyzw": (
                        None
                        if sample.orientations_xyzw is None
                        else sample.orientations_xyzw.tolist()
                    ),
                }
            )
        else:
            raise TypeError(f"Unsupported HandInputFrame type: {type(sample).__name__}")

    def write_trigger(self, event: TriggerEvent) -> None:
        self._write_record(
            {
                "kind": "trigger",
                "trigger_kind": event.kind,
                "stamp_s": float(event.stamp_s),
                "side": event.side,
                "source": event.source,
                "payload": dict(event.payload),
            }
        )

    def record_command(self, stamp_s: float, command: TeleopCommand) -> None:
        """Record dispatched arm and hand targets without flushing on every line."""
        if self._fh is None:
            raise RuntimeError("JsonlInputSidecar is closed")
        stamp = float(stamp_s)
        for group, pose in command.arm_poses.items():
            self._write_record(
                {
                    "kind": "arm_target",
                    "group": group,
                    "stamp_s": stamp,
                    "pose": {
                        "frame_id": pose.frame_id,
                        "x": float(pose.x),
                        "y": float(pose.y),
                        "z": float(pose.z),
                        "qx": float(pose.qx),
                        "qy": float(pose.qy),
                        "qz": float(pose.qz),
                        "qw": float(pose.qw),
                    },
                }
            )
        for group, positions in command.arm_joints.items():
            self._write_record(
                {
                    "kind": "arm_target",
                    "group": group,
                    "stamp_s": stamp,
                    "positions": [float(v) for v in positions],
                }
            )
        for group, positions in command.hand_joints.items():
            self._write_record(
                {
                    "kind": "hand_target",
                    "group": group,
                    "stamp_s": stamp,
                    "positions": [float(v) for v in positions],
                }
            )

    def close(self) -> None:
        with self._lock:
            fh = self._fh
            self._fh = None
            if fh is not None:
                fh.flush()
                fh.close()
