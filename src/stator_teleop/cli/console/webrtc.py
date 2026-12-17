"""Optional, send-only video transport for the console."""

import asyncio
from fractions import Fraction
import threading
import time

from aiortc import (
    MediaStreamTrack,
    RTCConfiguration,
    RTCPeerConnection,
    RTCRtpSender,
    RTCSessionDescription,
)
from aiortc.sdp import SessionDescription
from av import VideoFrame

from stator_teleop.core.console import CAMERAS


class CameraTrack(MediaStreamTrack):
    kind = "video"

    def __init__(self, cameras, name):
        super().__init__()
        self.cameras = cameras
        self.name = name
        self.period = 1 / 30 if cameras.sink else 1 / 5
        self.start = time.monotonic()
        self.next_frame = self.start
        self.last = None

    async def recv(self):
        while True:
            await asyncio.sleep(max(0, self.next_frame - time.monotonic()))
            frame = self.cameras.latest(self.name)
            now = time.monotonic()
            if frame and (frame.stamp is None or frame.stamp != self.last):
                break
            # No queue and no repetition of stale frames during outages.
            self.next_frame = now + 0.008
        self.next_frame = now + self.period
        self.last = frame.stamp
        video = VideoFrame.from_ndarray(frame.rgb, format="rgb24")
        video.pts = int((now - self.start) * 90000)
        video.time_base = Fraction(1, 90000)
        return video


class WebRTCManager:
    def __init__(self, cameras):
        self.cameras = cameras
        self.peers = set()
        self.stop = asyncio.Event()
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, name="console-webrtc")
        self.thread.start()

    def _run(self):
        with asyncio.Runner(loop_factory=lambda: self.loop) as runner:
            runner.run(self._serve())

    async def _serve(self):
        await self.stop.wait()
        await asyncio.gather(*(pc.close() for pc in list(self.peers)))
        self.peers.clear()

    def close(self):
        if self.thread.is_alive():
            self.loop.call_soon_threadsafe(lambda: self.stop.set())
            self.thread.join()

    def answer(self, payload):
        if (
            not isinstance(payload, dict)
            or set(payload) != {"type", "sdp"}
            or payload["type"] != "offer"
            or not isinstance(payload["sdp"], str)
        ):
            raise ValueError("Expected SDP offer")
        future = asyncio.run_coroutine_threadsafe(
            self._answer(payload["sdp"]), self.loop
        )
        try:
            return future.result(timeout=4)
        except TimeoutError as exc:
            future.cancel()
            raise RuntimeError("WebRTC signaling timed out") from exc

    async def _answer(self, sdp):
        if len(self.peers) >= 6:
            raise RuntimeError("WebRTC peer limit reached")
        try:
            media = SessionDescription.parse(sdp).media
        except Exception as exc:
            raise ValueError("Invalid SDP") from exc
        if len(media) != len(CAMERAS) or any(
            m.kind != "video" or m.direction != "recvonly" or not m.port for m in media
        ):
            raise ValueError("Expected three recvonly video tracks")
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.peers.add(pc)

        @pc.on("connectionstatechange")
        @pc.on("iceconnectionstatechange")
        async def changed():
            terminal = {"failed", "closed", "disconnected"}
            if pc.connectionState in terminal or pc.iceConnectionState in terminal:
                await pc.close()
                self.peers.discard(pc)

        async def expire():
            if pc.connectionState != "connected":
                await pc.close()
                self.peers.discard(pc)

        try:
            codecs = sorted(
                RTCRtpSender.getCapabilities("video").codecs,
                key=lambda c: c.mimeType != "video/H264",
            )
            for name in CAMERAS:
                t = pc.addTransceiver(
                    CameraTrack(self.cameras, name), direction="sendonly"
                )
                t.setCodecPreferences(codecs)
            async with asyncio.timeout(2.5):
                await pc.setRemoteDescription(
                    RTCSessionDescription(sdp=sdp, type="offer")
                )
                await pc.setLocalDescription(await pc.createAnswer())
            self.loop.call_later(8, lambda: asyncio.create_task(expire()))
            return dict(sdp=pc.localDescription.sdp, type="answer", tracks=CAMERAS)
        except BaseException:
            await pc.close()
            self.peers.discard(pc)
            raise
