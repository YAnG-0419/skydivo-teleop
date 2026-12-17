"""Local SDP, decoded media and shared ImageService cache contracts."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from http.client import HTTPConnection
import json
import sys
import threading
import time

import pytest
from test_console import POLICY, Station
from test_console import connected as connected

from stator.server import StatorServer
from stator_teleop.cli.console.server import Cameras, ConsoleServer, demo_console
from stator_teleop.core.console import CAMERAS
from stator_teleop.session.console import JointConsole
from stator_teleop.sink.stator.images import StatorImages

OFFER = "webrtc/offer"


@contextmanager
def serving(sink=None, policy=None, **kwargs):
    if isinstance(sink, StatorImages):
        console = None
    else:
        console = JointConsole(sink=sink, policy=policy) if sink else demo_console()
    with ConsoleServer(0, console, Cameras(sink), "test", "local", **kwargs) as http:
        worker = threading.Thread(target=http.serve_forever, args=(0.01,))
        worker.start()
        try:
            yield http
        finally:
            http.shutdown()
            worker.join()


def call(http, path="state", payload=None, code=200, **headers):
    with closing(HTTPConnection("127.0.0.1", http.server_port, timeout=5)) as conn:
        conn.request(
            "GET" if payload is None else "POST",
            "/api/v1/" + path,
            body=None if payload is None else json.dumps(payload),
            headers={
                "Authorization": "Bearer test",
                "Content-Type": "application/json",
                **headers,
            },
        )
        res = conn.getresponse()
        body = res.read()
        assert res.status == code, body
        return body if path.endswith(".jpg") else json.loads(body)


@pytest.fixture
def preview(tmp_path):
    server = StatorServer(Station(), acquisition_dir=tmp_path / "preview")
    with (
        server.serve_in_background("127.0.0.1:0") as addr,
        closing(StatorImages(addr)) as images,
    ):
        yield images


@pytest.mark.parametrize("mode", ["demo", "monitor", "cameras", "control"])
def test_three_decoded_tracks(request, mode):
    rtc = pytest.importorskip("aiortc")
    sink = None
    if mode == "cameras":
        sink = request.getfixturevalue("preview")
    elif mode != "demo":
        sink = request.getfixturevalue("connected")[1]

    async def receive():
        pc = rtc.RTCPeerConnection(rtc.RTCConfiguration(iceServers=[]))
        try:
            with serving(sink, policy=POLICY if mode == "control" else None) as http:
                manager = http.rtc
                state = call(http)
                assert state["mode"] == mode and state["webrtc_available"]
                assert list(state["camera_status"]) == list(CAMERAS)
                for _ in CAMERAS:
                    transceiver = pc.addTransceiver("video", direction="recvonly")
                    if mode == "monitor":
                        transceiver.setCodecPreferences(
                            [
                                c
                                for c in rtc.RTCRtpReceiver.getCapabilities(
                                    "video"
                                ).codecs
                                if c.mimeType == "video/VP8"
                            ]
                        )
                await pc.setLocalDescription(await pc.createOffer())
                payload = dict(type="offer", sdp=pc.localDescription.sdp)
                call(http, OFFER, payload, 401, Authorization="bad")
                call(http, OFFER, payload, 403, Origin="https://example.org")
                call(http, OFFER, dict(payload, type="answer"), 409)
                answer = await asyncio.to_thread(call, http, OFFER, payload)
                assert answer.pop("tracks") == list(CAMERAS)
                await pc.setRemoteDescription(rtc.RTCSessionDescription(**answer))
                async with asyncio.timeout(8):
                    frames = await asyncio.gather(
                        *(r.track.recv() for r in pc.getReceivers())
                    )
                assert len(frames) == 3
                for name, frame in zip(CAMERAS, frames, strict=True):
                    assert (frame.height, frame.width) == http.cameras.latest(
                        name
                    ).rgb.shape[:2]
                    if sink:
                        assert frame.to_ndarray(format="rgb24").mean() == pytest.approx(
                            35 + CAMERAS.index(name) * 50, abs=5
                        )
                assert len(manager.peers) == 1
            assert not manager.peers and not manager.thread.is_alive()
            assert manager.loop.is_closed()
            assert all(not t.is_alive() for t in http.cameras.threads)
        finally:
            await pc.close()

    asyncio.run(receive())


@pytest.mark.parametrize("disabled", [False, True])
def test_http_only(disabled, monkeypatch):
    if not disabled:
        monkeypatch.setitem(sys.modules, "stator_teleop.cli.console.webrtc", None)
    with serving(webrtc=not disabled) as http:
        state = call(http)
        assert not state["webrtc_available"]
        assert all(s["ok"] for s in state["camera_status"].values())
        call(http, OFFER, {"type": "offer", "sdp": "unused"}, 503)
        assert call(http, "cameras/cam_head.jpg").startswith(b"\xff\xd8")


def test_concurrent_jpeg_and_health(connected, monkeypatch):
    backend, sink = connected
    name = CAMERAS[0]
    frozen = sink.rgb_images((name,))
    read = sink.rgb_images
    monkeypatch.setattr(
        sink,
        "rgb_images",
        lambda sensors: frozen if sensors == (name,) else read(sensors),
    )
    with serving(sink, webrtc=False) as http:
        cams = http.cameras
        path = f"cameras/{name}.jpg"
        with cams.locks[name], ThreadPoolExecutor(6) as pool:
            results = list(
                pool.map(lambda _: call(http, path, **{"X-Frame-Ns": "0"}), range(18))
            )
        assert len(set(results)) == 1 and results[0].startswith(b"\xff\xd8")
        assert cams.latest(name).jpeg == results[0]
        backend.drop = CAMERAS[1]
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            status = call(http)["camera_status"]
            if not status[name]["ok"] and not status[CAMERAS[1]]["ok"]:
                break
            time.sleep(0.05)
        assert "stale" in status[name]["error"]
        assert status[CAMERAS[1]]["error"]
        assert status[CAMERAS[2]]["ok"]
    assert len(cams.threads) == 3 and not any(t.is_alive() for t in cams.threads)
