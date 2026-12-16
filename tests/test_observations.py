"""Offline Pi05 stream checks. No SDK, network or hardware."""

import json
import socket
import struct
import time

import pytest

from stator_teleop.cli.console.server import Cameras, ConsoleServer, demo_console
from stator_teleop.cli.main import main
from stator_teleop.core.console import GROUPS
from stator_teleop.inputs.observations import Observations, listen


def record(group):
    names = [j.replace("_fr3v2_", "_fr3_") for j in reversed(GROUPS[group])]
    return dict(
        source=group,
        names=names,
        positions=[i * 0.01 for i in range(len(names))],
        stamp=time.time(),
        stamp_basis="franka_host_receive"
        if group.endswith("arm")
        else "wuji_sdk_synced_host",
        units="radian",
        measured=True,
        payload_bytes=0,
    )


def test_named_read_only_telemetry(monkeypatch):
    view = Observations(1.0)
    left, right = object(), object()
    for group in GROUPS:
        view.accept(record(group), left if group.startswith("left") else right)
    s = view.state()
    assert len(s["positions_rad"]) == 54
    assert s["positions_rad"]["left_fr3v2_joint1"] == 0.06
    assert s["positions_rad"]["r_pinky_dip"] == 0
    assert s["positions_rad"]["r_thumb_cmc_flex"] == 0.19
    with pytest.raises(ValueError, match="conflicting"):
        view.accept(record("left_arm"), right)
    view.drop(left)
    assert set(view.state()["group_age_s"]) == {"right_arm", "right_hand"}
    later = time.monotonic() + 2
    monkeypatch.setattr(time, "monotonic", lambda: later)
    assert not view.state()["positions_rad"]


@pytest.mark.parametrize(
    "bad",
    [
        dict(names=["a"] * 20),
        dict(positions=[float("nan")] * 20),
        dict(units="degree"),
        dict(measured=False),
        dict(stamp_basis="bad"),
        dict(payload_bytes=1),
    ],
)
def test_reject_invalid_records(bad):
    with pytest.raises(ValueError):
        Observations(1).accept(record("left_hand") | bad, object())


def test_preview_stream_and_disconnect(tmp_path):
    path = tmp_path / "records.sock"
    tmp_path.chmod(0o700)
    with listen(path, 2) as view:
        with socket.socket(socket.AF_UNIX) as sock:
            sock.connect(str(path))
            data = json.dumps(record("right_arm")).encode()
            sock.sendall(struct.pack("!I", len(data)) + data)
            for _ in range(100):
                if view.state()["positions_rad"]:
                    break
                time.sleep(0.005)
            assert len(view.state()["positions_rad"]) == 7
        for _ in range(100):
            if not view.state()["positions_rad"]:
                break
            time.sleep(0.005)
        assert not view.state()["positions_rad"]
    assert not path.exists()
    tmp_path.chmod(0o755)
    with pytest.raises(ValueError, match="private"), listen(path, 1):
        pytest.fail("public input")


def test_no_control_with_observations():
    with pytest.raises(ValueError, match="preview only"):
        ConsoleServer(0, demo_console(), Cameras(None), "", "demo", Observations(1))
    with pytest.raises(SystemExit, match="requires"):
        main(
            ["console", "--observation-socket", "/tmp/fake", "--target", "unreachable"]
        )


def test_stale_socket_does_not_own_group(monkeypatch):
    view = Observations(1)
    old, fresh = object(), object()
    view.accept(record("left_arm") | {"stamp": time.time() - 3}, old)
    view.accept(record("left_arm"), fresh)
    later = time.monotonic() + 2
    monkeypatch.setattr(time, "monotonic", lambda: later)
    view.accept(record("left_arm"), old)
    view.drop(fresh)
    assert len(view.state()["positions_rad"]) == 7
