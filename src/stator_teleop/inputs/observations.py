"""Receive measured, named Pi05 observation records on a private local socket.

One-way preview only. Never open devices or forward values to a command path.
"""

from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
from socketserver import StreamRequestHandler, ThreadingUnixStreamServer
import struct
import threading
import time

from stator_teleop.core.console import CAR_LIMITS, GROUPS, finite

LOG = logging.getLogger(__name__)


def names_for(group: str) -> dict[str, str]:
    # Pi05 read_arms.cpp uses the pre-v2 prefix for the same FR3 q[0:7].
    return {name.replace("_fr3v2_joint", "_fr3_joint"): name for name in GROUPS[group]}


class Observations:
    def __init__(self, max_age_s: float):
        if not finite(max_age_s) or max_age_s <= 0:
            raise ValueError("A positive preview age in seconds is required")
        self.max_age_s = max_age_s
        self.lock = threading.Lock()
        self.groups = {}

    def accept(self, record: dict, owner: object):
        group = record["source"]
        mapping = names_for(group)
        names, q = record["names"], record["positions"]
        stamp = record["stamp"]
        expected = (
            "franka_host_receive" if group.endswith("_arm") else "wuji_sdk_synced_host"
        )
        if (
            record.get("measured") is not True
            or record["units"] != "radian"
            or record["stamp_basis"] != expected
            or record.get("payload_bytes") != 0
            or not isinstance(names, list)
            or not isinstance(q, list)
            or set(names) != mapping.keys()
            or len(names) != len(mapping)
            or len(q) != len(names)
            or not all(map(finite, q))
            or not finite(stamp)
            or stamp <= 0
        ):
            raise ValueError(f"{group}: invalid measured joint record")
        positions = {mapping[j]: v for j, v in zip(names, q, strict=True)}
        with self.lock:
            wall, now = time.time(), time.monotonic()
            if wall - stamp > self.max_age_s:
                return  # Old queued records cannot claim a group or refresh its age.
            if stamp > wall + self.max_age_s:
                raise ValueError(f"{group}: observation clock ahead of host")
            old = self.groups.get(group)
            if old and (
                (old[0] is not owner and now - old[2] <= self.max_age_s)
                or stamp <= old[1]
            ):
                raise ValueError(f"{group}: conflicting source or non-advancing clock")
            self.groups[group] = (owner, stamp, now, positions)

    def drop(self, owner):
        with self.lock:
            self.groups = {g: v for g, v in self.groups.items() if v[0] is not owner}

    def state(self):
        positions, ages = {}, {}
        with self.lock:
            for group, (_, stamp, received, q) in self.groups.items():
                age = max(time.time() - stamp, time.monotonic() - received)
                if stamp <= time.time() and age <= self.max_age_s:
                    positions.update(q)
                    ages[group] = age
        return {
            "groups": GROUPS,
            "positions_rad": positions,
            "limits_rad": CAR_LIMITS,
            "group_age_s": ages,
            "max_age_s": self.max_age_s,
        }


class Receiver(StreamRequestHandler):
    def handle(self):
        observations = self.server.observations
        group = "unknown"
        try:
            while header := self.rfile.read(4):
                (size,) = struct.unpack("!I", header)
                if not 0 < size <= 16384:
                    raise ValueError("Invalid record length")
                record = json.loads(self.rfile.read(size))
                if not isinstance(record, dict):
                    raise ValueError("Expected observation object")
                group = record.get("source", "unknown")
                observations.accept(record, self)
        except (OSError, ValueError, TypeError, KeyError, struct.error) as exc:
            LOG.exception(
                "socket=%r group=%r tick=%d phase=receive code=%s %s",
                self.server.server_address,
                group,
                time.monotonic_ns(),
                getattr(exc, "errno", None) or "none",
                exc,
            )
        finally:
            observations.drop(self)


@contextmanager
def listen(path: Path, max_age_s: float):
    parent = path.parent.stat()
    if not path.is_absolute() or parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        raise ValueError(
            "Use an absolute observation socket in a private directory (0700)"
        )
    observations = Observations(max_age_s)
    with ThreadingUnixStreamServer(str(path), Receiver) as server:
        server.observations = observations
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield observations
        finally:
            server.shutdown()
            thread.join()
            path.unlink(missing_ok=True)
