"""Offline HTTP, typed Stator 0.8.x RPC and fault-injection tests. No hardware."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.client import HTTPConnection
import json
import threading

import numpy as np
import pytest

from stator.server import (
    BackendGroupState,
    BackendObservation,
    EmbodimentSpec,
    ExecutionOutcome,
    JointSpec,
    MotionGroupSpec,
    RawImage,
    RobotModel,
    SensorSpec,
    Stamp,
    StationIdentity,
    StatorServer,
    StopOutcome,
)
from stator_teleop.cli.console.server import Cameras, ConsoleServer, demo_console
from stator_teleop.core.console import CAMERAS, GROUPS, ControlPolicy
from stator_teleop.session.console import JointConsole
from stator_teleop.sink import StatorControlSink

# These numbers belong only to the in-memory test backend.
POLICY = ControlPolicy("loopback", 0.2, 0.5, 2, 0.001)
ARM = "left_fr3v2_joint1"
FINGER = "r_pinky_dip"


class Station:
    def __init__(self):
        demo = demo_console()
        self.q = demo.state()["positions_rad"]
        self.limits = demo.limits
        self.moves = []
        self.stops = []
        self.drop = None
        self.ignore = False

    def describe(self):
        return EmbodimentSpec(
            station=StationIdentity(robot_type="franka_wuji", robot_id="loopback"),
            model=RobotModel(
                groups=tuple(
                    MotionGroupSpec(
                        name,
                        tuple(
                            JointSpec(j, "rad", *self.limits[j])
                            for j in reversed(names)
                        ),
                        supported_spaces=("joint",),
                        capabilities=("move_ptp",),
                    )
                    for name, names in GROUPS.items()
                ),
                sensors=tuple(
                    SensorSpec(name, "rgb", name, 32, 24, "rgb8", 1) for name in CAMERAS
                ),
            ),
        )

    def observe(self):
        return BackendObservation(
            groups={
                g: BackendGroupState(
                    positions={j: self.q[j] for j in names}, holding=True
                )
                for g, names in GROUPS.items()
            }
        )

    def get_image(self, sensor):
        if sensor == self.drop:
            return None
        return RawImage(
            np.full((24, 32, 3), 35 + CAMERAS.index(sensor) * 50, dtype="uint8"),
            encoding="rgb8",
        )

    def execute_move(self, planned, **kwargs):
        self.moves.append(planned)
        if not self.ignore:
            for goal in planned.segments[0].goals:
                vec = goal.primitive.joints
                self.q.update(zip(vec.joints, vec.positions, strict=True))
        return ExecutionOutcome("succeeded")

    def stop(self, level, groups=None):
        self.stops.append((level, groups))
        return StopOutcome("true", "succeeded")


@pytest.fixture
def connected(tmp_path):
    backend = Station()
    server = StatorServer(backend, acquisition_dir=tmp_path / "runs")
    with (
        server.serve_in_background("127.0.0.1:0") as host,
        StatorControlSink(host, time_sync_enabled=False) as sink,
    ):
        yield backend, sink


def test_demo_all_axes_and_replay():
    ui = demo_console()
    s = ui.state()
    assert len(s["positions_rad"]) == 54
    changes = {name: (lo + hi) / 2 for name, (lo, hi) in ui.limits.items()}
    ui.move(s["sample"], changes)
    assert ui.state()["positions_rad"] == changes
    with pytest.raises(ValueError):
        ui.move(s["sample"], changes)
    for name in CAMERAS:
        assert Cameras(None).frame(name)[0][:2] == b"\xff\xd8"


@pytest.mark.parametrize("bad", [True, None, "0", float("nan"), float("inf"), -1e3])
def test_bad_targets(bad):
    ui = demo_console()
    with pytest.raises(ValueError):
        ui.move(ui.state()["sample"], {ARM: bad})


def test_monitor_and_rgb(connected):
    station, sink = connected
    ui = JointConsole(sink=sink)
    assert ui.state()["sample"] is None
    with pytest.raises(ValueError):
        ui.move("", {ARM: 0})
    with pytest.raises(ValueError):
        ui.stop()
    assert not station.moves and not station.stops
    cams = Cameras(sink)
    assert len({cams.frame(name)[0] for name in CAMERAS}) == 3
    with cams.locks[CAMERAS[0]]:
        with pytest.raises(RuntimeError, match="in flight"):
            cams.frame(CAMERAS[0])
        assert cams.frame(CAMERAS[1])[0].startswith(b"\xff\xd8")


def test_named_ptp_and_lease(connected):
    station, sink = connected
    ui = JointConsole(sink=sink, policy=POLICY)
    state = ui.state()
    changes = {ARM: 0.16, FINGER: 0.1}
    result = ui.move(state["sample"], changes)
    assert result["operation_id"] and result["error_rad"] == 0
    assert station.q == state["positions_rad"] | changes
    assert len(station.moves) == 1
    assert set(station.moves[0].groups) == {"left_arm", "right_hand"}
    assert not sink.joint_snapshot(tuple(GROUPS)).active_leases


def test_faults_and_replay(connected, monkeypatch):
    station, sink = connected
    with pytest.raises(ValueError):
        JointConsole(sink=sink, policy=replace(POLICY, robot_id="other"))
    ui = JointConsole(sink=sink, policy=POLICY)
    s = ui.state()
    for bad in ({"bad": 0.1}, {ARM: 1.0}, {}, []):
        with pytest.raises(ValueError):
            ui.move(s["sample"], bad)
    snap = sink.joint_snapshot(tuple(GROUPS))
    monkeypatch.setattr(sink, "joint_snapshot", lambda _: snap)
    old = ui.state()
    with pytest.raises(ValueError, match="advance"):
        ui.move(old["sample"], {ARM: 0.16})
    monkeypatch.setattr(
        sink, "joint_snapshot", lambda _: replace(snap, session_id="changed")
    )
    with pytest.raises(ValueError, match="session changed"):
        ui.state()
    assert not station.moves


def test_bad_feedback(connected, monkeypatch):
    _, sink = connected
    ui = JointConsole(sink=sink, policy=POLICY)
    snap = sink.joint_snapshot(tuple(GROUPS))
    arm = snap.groups["left_arm"]
    for bad in [
        replace(arm, positions={}),
        replace(arm, units={}),
        replace(arm, positions=arm.positions | {ARM: float("nan")}),
        replace(arm, stamp=Stamp(0, "monotonic")),
    ]:
        snap.groups["left_arm"] = bad
        monkeypatch.setattr(sink, "joint_snapshot", lambda _, snap=snap: snap)
        with pytest.raises(ValueError):
            ui.state()
    snap.groups["left_arm"] = replace(arm, stamp=replace(arm.stamp, age_s=3))
    assert ui.state()["sample"] is None


def test_feedback_must_confirm_move(connected):
    station, sink = connected
    station.ignore = True
    ui = JointConsole(sink=sink, policy=POLICY)
    with pytest.raises(RuntimeError, match="feedback error"):
        ui.move(ui.state()["sample"], {ARM: 0.16})
    assert ui.state()["sample"] is None


def test_stop_during_dispatch(connected, monkeypatch):
    station, sink = connected
    ui = JointConsole(sink=sink, policy=POLICY)
    entered, go = threading.Event(), threading.Event()
    run = sink.move_joints

    def delayed(*args, **kwargs):
        if not kwargs["dry_run"]:
            entered.set()
            assert go.wait(3)
        return run(*args, **kwargs)

    monkeypatch.setattr(sink, "move_joints", delayed)
    with ThreadPoolExecutor() as pool:
        task = pool.submit(ui.move, ui.state()["sample"], {ARM: 0.16})
        try:
            assert entered.wait(2)
            assert ui.state()["busy"]
            assert ui.stop()["locked"]
        finally:
            go.set()
        with pytest.raises((RuntimeError, ValueError)):
            task.result()
    assert not station.moves and not ui.state()["sample"]


def test_http_auth_and_json():
    token = "contract-test"
    with ConsoleServer(0, demo_console(), Cameras(None), token, "test") as http:
        t = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": 0.01})
        t.start()

        def call(path, data=None, **headers):
            c = HTTPConnection("127.0.0.1", http.server_port, timeout=3)
            try:
                c.request(
                    "GET" if data is None else "POST",
                    "/api/v1/" + path,
                    body=data,
                    headers={
                        "Authorization": "Bearer " + token,
                        "Content-Type": "application/json",
                        **headers,
                    },
                )
                res = c.getresponse()
                return res.status, json.loads(res.read())
            finally:
                c.close()

        try:
            assert call("state", Authorization="")[0] == 401
            assert call("state", Host="external.test")[0] == 403
            assert call("stop", "{}", Origin="https://foreign.test")[0] == 403
            assert call("move", '{"a":0,"a":1}')[0] == 409
            s = call("state")[1]
            payload = json.dumps(
                {"sample": s["sample"], "targets_rad": {ARM: 0.11, FINGER: 0.12}}
            )
            assert call("move", payload)[0] == 200
            assert call("move", payload)[0] == 409
            assert call("state")[1]["positions_rad"][FINGER] == 0.12
            s = call("state")[1]
            arms = {}
            for side, key in (("left", "rpy_rad"), ("right", "quat_xyzw")):
                pose = s["poses_6dof"]["cam_head"][side]
                pose["xyz_m"][0] += 0.005
                arms[side] = {"xyz_m": pose["xyz_m"], key: pose[key]}
            body = dict(frame="cam_head", arms=arms, hands_rad={FINGER: 0.2})
            assert call("ik", json.dumps(body))[1]["reachable"]
            assert call("move_pose", json.dumps(body))[0] == 409
            body["sample"] = s["sample"]
            raw = json.dumps(body)
            code, preview = call("ik", raw)
            assert code == 200 and preview["policy_ok"]
            assert len(preview["targets_rad"]) == 15
            assert call("state")[1]["positions_rad"] == s["positions_rad"]
            bad = json.dumps(
                body | {"arms": {"left": {"xyz_m": [5, 0, 0], "rpy_rad": [0, 0, 0]}}}
            )
            assert not call("ik", bad)[1]["reachable"]
            assert call("move_pose", bad)[0] == 409
            assert call("move_pose", raw)[0] == 200
            assert call("move_pose", raw)[0] == 409
            assert (
                call("state")[1]["positions_rad"]
                == s["positions_rad"] | preview["targets_rad"]
            )
        finally:
            http.shutdown()
            t.join()


def test_server_advertised_car_defaults_and_legacy_names(connected, monkeypatch):
    _, sink = connected
    original = sink.describe_spec()
    groups = tuple(
        replace(g, joints=tuple(replace(j, lower=None, upper=None) for j in g.joints))
        for g in original.groups
    )
    sensors = tuple(replace(s, name=f"cam{i}") for i, s in enumerate(original.sensors))
    car = replace(
        original,
        station=replace(original.station, robot_id="car"),
        model=replace(original.model, groups=groups, sensors=sensors),
    )
    monkeypatch.setattr(sink, "describe_spec", lambda: car)
    ui = JointConsole(sink=sink, policy=replace(POLICY, robot_id="car"))
    assert len(ui.limits) == 54
    assert Cameras(sink).sources == {
        "cam_head": "cam0",
        "cam_wrist_left": "cam1",
        "cam_wrist_right": "cam2",
    }
    other = replace(original, model=car.model)
    monkeypatch.setattr(sink, "describe_spec", lambda: other)
    with pytest.raises(ValueError, match="limits"):
        JointConsole(sink=sink, policy=POLICY)


def test_release_failure_locks_console(connected, monkeypatch):
    _, sink = connected
    ui = JointConsole(sink=sink, policy=POLICY)
    revoke = sink.revoke_joint_lease

    def lost_ack(epoch):
        revoke(epoch)
        raise RuntimeError("release ack lost")

    monkeypatch.setattr(sink, "revoke_joint_lease", lost_ack)
    with pytest.raises(RuntimeError, match="release ack lost"):
        ui.move(ui.state()["sample"], {ARM: 0.16})
    locked = ui.state()
    assert "release ack lost" in locked["error"] and not locked["sample"]


def test_rejects_expired_and_changed_pose(connected):
    station, sink = connected
    ui = JointConsole(sink=sink, policy=POLICY)
    token = ui.state()["sample"]
    ui._samples[token] = replace(ui._samples[token], age=3.0)
    with pytest.raises(ValueError, match="expired"):
        ui.move(token, {ARM: 0.16})
    token = ui.state()["sample"]
    station.q[ARM] += 0.02
    with pytest.raises(ValueError, match="changed"):
        ui.move(token, {ARM: 0.16})
    assert not station.moves


def test_camera_failure_is_local(connected):
    station, sink = connected
    station.drop = "cam_wrist_left"
    cams = Cameras(sink)
    with pytest.raises(RuntimeError, match="cam_wrist_left"):
        cams.frame("cam_wrist_left")
    for name in ("cam_head", "cam_wrist_right"):
        assert cams.frame(name)[0].startswith(b"\xff\xd8")


def test_camera_only_auth_frames_and_no_motion(tmp_path, monkeypatch):
    from contextlib import closing

    from stator.client import RobotClient
    from stator_teleop.sink.stator.images import StatorImages

    backend = Station()
    server = StatorServer(backend, acquisition_dir=tmp_path / "runs")

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected connection to the control plane")

    for name in ("describe", "acquire_lease", "observe"):
        monkeypatch.setattr(RobotClient, name, forbidden)

    with (
        server.serve_in_background("127.0.0.1:0") as addr,
        closing(StatorImages(addr)) as images,
        ConsoleServer(0, None, Cameras(images), "test", addr) as http,
    ):
        with pytest.raises(ValueError, match="token"):
            ConsoleServer(0, None, Cameras(images), "", addr)
        with pytest.raises(ValueError, match="live"):
            ConsoleServer(0, None, Cameras(None), "test", addr)
        thread = threading.Thread(target=http.serve_forever, args=(0.01,))
        thread.start()

        def call(path, method="GET", token="test", body=None):
            with closing(
                HTTPConnection("127.0.0.1", http.server_port, timeout=3)
            ) as conn:
                conn.request(
                    method,
                    "/api/v1/" + path,
                    body=body,
                    headers={
                        "Authorization": "Bearer " + token,
                        "Content-Type": "application/json",
                    },
                )
                res = conn.getresponse()
                return res.status, res.getheader("X-Frame-Ns"), res.read()

        try:
            assert call("state", token="bad")[0] == 401
            state = json.loads(call("state")[2])
            assert state["mode"] == "cameras" and state["sample"] is None
            assert "positions_rad" not in state
            assert call("move_pose", "POST")[0] == 403
            import time

            from stator_teleop.inputs.observations import Observations
            from stator_teleop.session.poses import BUNDLED, PoseFrames

            view = Observations(2)
            owner = object()
            names = GROUPS["left_arm"]
            view.accept(
                dict(
                    source="left_arm",
                    names=[j.replace("_fr3v2_", "_fr3_") for j in names],
                    positions=[backend.q[j] for j in names],
                    stamp=time.time(),
                    stamp_basis="franka_host_receive",
                    units="radian",
                    measured=True,
                    payload_bytes=0,
                ),
                owner,
            )
            http.observations = view
            http.frames = PoseFrames("observations", BUNDLED)
            observed = json.loads(call("state")[2])
            assert observed["sample"] is None
            for frame, values in observed["poses_6dof"].items():
                assert values == {
                    "left": demo_console().state()["poses_6dof"][frame]["left"]
                }
            assert call("move_pose", "POST")[0] == 403
            p = observed["poses_6dof"]["cam_head"]["left"]
            body = json.dumps(
                dict(
                    frame="cam_head",
                    arms={"left": dict(xyz_m=p["xyz_m"], quat_xyzw=p["quat_xyzw"])},
                )
            )
            code, _, raw = call("ik", "POST", body=body)
            assert code == 200 and json.loads(raw)["policy_ok"]
            view.drop(owner)
            assert call("ik", "POST", body=body)[0] == 409
            assert not json.loads(call("state")[2])["poses_6dof"]["arm_base"]
            for name in CAMERAS:
                path = f"cameras/{name}.jpg"
                assert call(path, token="bad")[0] == 401
                code, stamp, data = call(path)
                assert code == 200 and int(stamp) > 0 and data.startswith(b"\xff\xd8")
            assert call("stop", "POST")[0] == call("move", "POST")[0] == 403
            backend.drop = CAMERAS[0]
            assert call(f"cameras/{CAMERAS[0]}.jpg")[0] == 503
            assert call(f"cameras/{CAMERAS[1]}.jpg")[0] == 200
            assert not backend.moves and not backend.stops
        finally:
            http.shutdown()
            thread.join()


def test_camera_only_cannot_enable_control():
    from stator_teleop.cli.main import main

    with pytest.raises(SystemExit, match="requires --target"):
        main(["console", "--image-target", "unused", "--control-config", "none"])
    with pytest.raises(SystemExit):
        main(["console", "--image-target", "unused", "--target", "unused"])
    with pytest.raises(SystemExit, match="nonempty"):
        main(["console", "--image-target", ""])


def test_pose_gates(connected):
    station, sink = connected
    ui = JointConsole(sink=sink, policy=POLICY)
    s = ui.state()
    p = s["poses_6dof"]["arm_base"]["left"]
    target = dict(xyz_m=p["xyz_m"], rpy_rad=p["rpy_rad"])
    target["xyz_m"][1] += 0.003
    body = dict(frame="arm_base", sample=s["sample"], arms={"left": target})
    for bad in (
        dict(frame="cam_head"),
        dict(hands_rad={ARM: 0}),
        dict(arms={"left": target | {"quat_xyzw": [0] * 4}}),
    ):
        with pytest.raises(ValueError):
            ui.move_pose(body | bad)
    large = body | dict(hands_rad={FINGER: 0.6})
    preview = ui.ik(large)
    assert preview["limits_ok"] and not preview["policy_ok"]
    assert "step" in preview["reason"]
    assert not ui.ik(body | dict(hands_rad={FINGER: 999}))["limits_ok"]
    with pytest.raises(ValueError, match="step"):
        ui.move_pose(large)
    assert not station.moves
    result = ui.ik(body)
    assert result["policy_ok"] and not station.moves
    ui.move_pose(body)
    assert station.q == s["positions_rad"] | result["targets_rad"]
    assert len(station.moves) == 1
    body["sample"] = ui.state()["sample"]
    ui.stop()
    with pytest.raises(ValueError):
        ui.move_pose(body)
    assert len(station.moves) == 1
    assert ui.state()["locked"] is True
    assert ui.unlock()["locked"] is False
    assert ui.state()["sample"] is not None


def test_live_demo_target_and_jog():
    ui = demo_console()
    with pytest.raises(ValueError, match="not active"):
        ui.live_target({"targets_rad": {FINGER: 0.2}})
    assert ui.live_start()["live"] is True
    s = ui.state()
    assert s["live"] is True and s["sample"] is None
    res = ui.live_target({"targets_rad": {FINGER: 0.25}})
    assert res["ok"] is True
    assert abs(ui.state()["positions_rad"][FINGER] - 0.25) < 1e-9
    before = ui.state()["poses_6dof"]["cam_head"]["left"]["xyz_m"]
    jogged = ui.live_jog(
        {
            "side": "left",
            "frame": "cam_head",
            "dxyz_m": [0.005, 0.0, 0.0],
            "drpy_rad": [0.0, 0.0, 0.0],
        }
    )
    assert jogged["ok"] is True
    after = ui.state()["poses_6dof"]["cam_head"]["left"]["xyz_m"]
    assert abs((after[0] - before[0]) - 0.005) < 2e-4
    assert ui.live_stop()["live"] is False
    assert ui.state()["locked"] is False and ui.state()["sample"] is not None


def test_live_servo_streaming_and_unlock(connected, monkeypatch):
    station, sink = connected
    ui = JointConsole(sink=sink, policy=POLICY)
    sent_cmds = []
    started_groups = []
    monkeypatch.setattr(
        sink,
        "start_servo",
        lambda groups, **kwargs: started_groups.append(tuple(groups)),
    )

    def fake_send_servo(cmd):
        sent_cmds.append(cmd)
        # Apply commanded joints respecting reversed group order in Station.
        for g, vals in {**cmd.arm_joints, **cmd.hand_joints}.items():
            for j, v in zip(ui._group_order[g], vals, strict=True):
                station.q[j] = v

    monkeypatch.setattr(sink, "send_servo", fake_send_servo)
    assert ui.live_start()["live"] is True
    assert started_groups == [tuple(GROUPS)]
    try:
        ui.live_target({"targets_rad": {FINGER: 0.2}})
        # Give the 30 Hz servo loop a moment to dispatch at least one command.
        import time

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and abs(station.q[FINGER] - 0.2) > 1e-3:
            time.sleep(0.02)
        assert sent_cmds
        assert abs(station.q[FINGER] - 0.2) < 1e-3
    finally:
        stop_res = ui.live_stop()
    assert stop_res["live"] is False and stop_res["locked"] is False
    assert not sink.joint_snapshot(tuple(GROUPS)).active_leases


def test_hand_presets_persistence_and_http(tmp_path):
    store_path = tmp_path / "hand_presets.json"
    demo = demo_console()
    q = demo.state()["positions_rad"]
    left_q = {j: q[j] for j in GROUPS["left_hand"]}
    unprefixed_q = {j.removeprefix("l_"): q[j] for j in GROUPS["left_hand"]}
    with ConsoleServer(
        0, demo, Cameras(None), "", "demo", hand_presets=store_path
    ) as http:
        t = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": 0.01})
        t.start()

        def call(method, path, payload=None):
            c = HTTPConnection("127.0.0.1", http.server_port, timeout=3)
            try:
                body = json.dumps(payload) if payload is not None else None
                headers = {"Content-Type": "application/json"} if body else {}
                c.request(method, "/api/v1/" + path, body=body, headers=headers)
                res = c.getresponse()
                return res.status, json.loads(res.read())
            finally:
                c.close()

        try:
            assert call("GET", "hand_presets") == (200, {"presets": []})
            code, created = call(
                "POST",
                "hand_presets",
                {
                    "name": "捏取番茄",
                    "note": "拇指食指对捏",
                    "side": "left",
                    "joints_rad": left_q,
                },
            )
            assert code == 200
            pid = created["preset"]["id"]
            assert created["preset"]["name"] == "捏取番茄"
            assert created["preset"]["note"] == "拇指食指对捏"
            # Update note in place by id
            code, updated = call(
                "POST",
                "hand_presets",
                {
                    "id": pid,
                    "name": "捏取番茄",
                    "note": "改用轻力对捏",
                    "side": "left",
                    "joints_rad": left_q,
                },
            )
            assert code == 200 and len(updated["presets"]) == 1
            assert updated["preset"]["note"] == "改用轻力对捏"
            # Universal preset ("any")
            code, univ = call(
                "POST",
                "hand_presets",
                {
                    "name": "张开",
                    "note": "五指伸直",
                    "side": "any",
                    "joints_rad": unprefixed_q,
                },
            )
            assert code == 200 and len(univ["presets"]) == 2
            # Reject out-of-range joint values
            bad_q = dict(left_q)
            bad_q[GROUPS["left_hand"][0]] = 999.0
            assert (
                call(
                    "POST",
                    "hand_presets",
                    {"name": "坏", "side": "left", "joints_rad": bad_q},
                )[0]
                == 409
            )
            # Delete one preset
            code, deleted = call("DELETE", f"hand_presets/{pid}")
            assert code == 200 and deleted["deleted"] == pid
            assert len(deleted["presets"]) == 1
        finally:
            http.shutdown()
            t.join()

    # Reload from disk into a fresh server instance
    with ConsoleServer(
        0, demo_console(), Cameras(None), "", "demo", hand_presets=store_path
    ) as http2:
        reloaded = http2.hand_presets.list()
        assert len(reloaded) == 1 and reloaded[0]["name"] == "张开"
        assert reloaded[0]["note"] == "五指伸直"
