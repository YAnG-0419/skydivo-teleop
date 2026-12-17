"""Persistent Wuji hand pose presets with names and operator notes."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import re
import secrets
import threading
from typing import Any

from stator_teleop.core.console import CAR_LIMITS, GROUPS, finite

LEFT_JOINTS = tuple(GROUPS["left_hand"])
RIGHT_JOINTS = tuple(GROUPS["right_hand"])
UNPREFIXED_JOINTS = tuple(j.removeprefix("l_") for j in LEFT_JOINTS)
UNPREFIXED_LIMITS = {j.removeprefix("l_"): CAR_LIMITS[j] for j in LEFT_JOINTS}
VALID_SIDES = frozenset({"left", "right", "both", "any"})
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _expected_limits(side: str) -> dict[str, tuple[float, float]]:
    if side == "left":
        return {j: CAR_LIMITS[j] for j in LEFT_JOINTS}
    if side == "right":
        return {j: CAR_LIMITS[j] for j in RIGHT_JOINTS}
    if side == "both":
        return {j: CAR_LIMITS[j] for j in (*LEFT_JOINTS, *RIGHT_JOINTS)}
    if side == "any":
        return UNPREFIXED_LIMITS
    raise ValueError("side must be one of: left, right, both, any")


def validate_preset(
    payload: Mapping[str, Any], *, existing_id: str | None = None
) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError("Expected preset JSON object")
    allowed = {"id", "name", "note", "side", "joints_rad"}
    if not set(payload) <= allowed:
        raise ValueError("Unexpected preset fields")
    raw_id = payload.get("id", existing_id)
    if raw_id is None or raw_id == "":
        preset_id = f"hp_{secrets.token_hex(6)}"
    elif isinstance(raw_id, str) and _ID_RE.fullmatch(raw_id):
        preset_id = raw_id
    else:
        raise ValueError("Invalid preset id")
    name = payload.get("name")
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 64:
        raise ValueError("Preset name must be 1-64 characters")
    note = payload.get("note", "")
    if not isinstance(note, str) or len(note.strip()) > 200:
        raise ValueError("Preset note must be at most 200 characters")
    side = payload.get("side")
    if not isinstance(side, str) or side not in VALID_SIDES:
        raise ValueError("side must be one of: left, right, both, any")
    joints = payload.get("joints_rad")
    expected = _expected_limits(side)
    if not isinstance(joints, Mapping) or set(joints) != set(expected):
        raise ValueError(
            f"joints_rad must contain all {len(expected)} joints for side={side}"
        )
    clean_joints: dict[str, float] = {}
    for joint, (lo, hi) in expected.items():
        val = joints[joint]
        if not finite(val) or not lo <= float(val) <= hi:
            raise ValueError(f"{joint}: {val} rad outside [{lo}, {hi}]")
        clean_joints[joint] = float(val)
    return {
        "id": preset_id,
        "name": name.strip(),
        "note": note.strip(),
        "side": side,
        "joints_rad": clean_joints,
        "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


class HandPresetStore:
    """Thread-safe JSON-backed store for named Wuji hand pose presets."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._presets: list[dict[str, Any]] = []
        if self.path is not None and self.path.exists():
            self._load()

    def _load(self) -> None:
        assert self.path is not None
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        items = raw.get("presets", []) if isinstance(raw, dict) else []
        loaded: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                clean = validate_preset(
                    {
                        k: item[k]
                        for k in ("id", "name", "note", "side", "joints_rad")
                        if k in item
                    }
                )
            except ValueError:
                continue
            if clean["id"] in seen:
                continue
            if isinstance(item.get("updated_at"), str):
                clean["updated_at"] = item["updated_at"]
            seen.add(clean["id"])
            loaded.append(clean)
        self._presets = loaded

    def _persist_locked(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        data = json.dumps(
            {"schema_version": 1, "presets": self._presets},
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        tmp.write_text(data + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [{**p, "joints_rad": dict(p["joints_rad"])} for p in self._presets]

    def save(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        preset = validate_preset(payload)
        with self._lock:
            idx = next(
                (i for i, p in enumerate(self._presets) if p["id"] == preset["id"]),
                None,
            )
            if idx is None:
                self._presets.append(preset)
            else:
                self._presets[idx] = preset
            self._persist_locked()
            snapshot = [
                {**p, "joints_rad": dict(p["joints_rad"])} for p in self._presets
            ]
        return {
            "preset": {**preset, "joints_rad": dict(preset["joints_rad"])},
            "presets": snapshot,
        }

    def delete(self, preset_id: str) -> dict[str, Any]:
        if not isinstance(preset_id, str) or not _ID_RE.fullmatch(preset_id):
            raise ValueError("Invalid preset id")
        with self._lock:
            before = len(self._presets)
            self._presets = [p for p in self._presets if p["id"] != preset_id]
            if len(self._presets) == before:
                raise ValueError("Hand preset not found")
            self._persist_locked()
            snapshot = [
                {**p, "joints_rad": dict(p["joints_rad"])} for p in self._presets
            ]
        return {"deleted": preset_id, "presets": snapshot}
