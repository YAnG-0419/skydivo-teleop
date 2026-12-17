"""Loopback-only, non-real-time UI and versioned joint API."""

import argparse
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import re
import secrets
import signal
import threading
import time
from typing import Any

import numpy as np
from PIL import Image

from stator_teleop.cli.cmd_inspect import build_tls_settings
from stator_teleop.core.console import CAMERAS, ControlPolicy, finite
from stator_teleop.inputs.observations import Observations, listen
from stator_teleop.session.console import JointConsole
from stator_teleop.session.hand_presets import HandPresetStore
from stator_teleop.session.poses import PoseFrames
from stator_teleop.sink import StatorControlSink
from stator_teleop.sink.stator.images import StatorImages

DEFAULT_HAND_PRESETS_PATH = (
    Path.home() / ".config" / "stator-teleop" / "hand_presets.json"
)

ROOT = Path(__file__).parent
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}
LOG = logging.getLogger(__name__)


def demo_console(calibration: Path | None = None) -> JointConsole:
    return JointConsole(
        calibration=calibration, demo=json.loads((ROOT / "demo.json").read_text())
    )


@dataclass
class Frame:
    rgb: np.ndarray
    stamp: int | None
    captured: float
    jpeg: bytes | None = None
    encoding: threading.Lock = field(default_factory=threading.Lock)

    def encoded(self):
        with self.encoding:
            if self.jpeg is None:
                buf = BytesIO()
                Image.fromarray(self.rgb).save(buf, format="JPEG", quality=86)
                self.jpeg = buf.getvalue()
            return self.jpeg, str(self.stamp or "demo")


class Cameras:
    """Dedicated ImageService connection, no actuation lease or shared state lock."""

    def __init__(self, sink: StatorControlSink | StatorImages | None):
        self.sink = sink
        self.locks = {name: threading.Lock() for name in CAMERAS}
        self.sources = {name: name for name in CAMERAS}
        self.specs = {}
        if isinstance(sink, StatorImages):
            self.specs = {s.name: s for s in sink.list_sources()}
            if not any(
                s.name in CAMERAS and s.kind == "rgb" for s in self.specs.values()
            ):
                raise ValueError("No named Franka-Wuji RGB sources on ImageService")
        elif sink:
            spec = sink.describe_spec()
            self.specs = {s.name: s for s in spec.sensors}
            rgb = {s.name for s in spec.sensors if s.kind == "rgb"}
            # Previous car configuration used cam0=head, cam1=left, cam2=right.
            if (
                spec.robot_id == "car"
                and rgb.isdisjoint(CAMERAS)
                and {"cam0", "cam1", "cam2"} <= rgb
            ):
                self.sources = {
                    "cam_head": "cam0",
                    "cam_wrist_left": "cam1",
                    "cam_wrist_right": "cam2",
                }

        self.changed = threading.Condition()
        self.stop = threading.Event()
        self.threads = []
        self.frames = {}
        self.errors = {}
        self.started = {}

    def _pull(self, name):
        if not self.sink:
            data = (ROOT / "static" / f"{name}.jpg").read_bytes()
            with Image.open(BytesIO(data)) as image:
                return Frame(
                    np.asarray(image.convert("RGB")), None, time.monotonic(), data
                )
        source = self.sources[name]
        spec = self.specs.get(source)
        if spec is None or spec.kind != "rgb":
            raise ValueError(f"{name}: expected RGB")
        started = time.monotonic()
        batch = self.sink.rgb_images((source,))
        if source in batch.errors:
            err = batch.errors[source]
            raise RuntimeError(f"{name} {err.code}: {err.message}")
        image = batch.get(source)
        if image is None or image.sensor != source or image.kind != "rgb":
            raise RuntimeError(f"Missing RGB frame: {name}")
        stamp = image.stamp
        if (
            not stamp.server_monotonic_ns
            or stamp.server_monotonic_ns < 0
            or not finite(stamp.age_s)
            or stamp.age_s < 0
        ):
            raise RuntimeError(f"{name}: invalid image stamp")
        a = image.array
        if a.dtype != "uint8" or a.ndim != 3 or a.shape[-1] != 3:
            raise RuntimeError(f"{name}: unexpected {a.shape} {a.dtype}")

        frame = Frame(a, stamp.server_monotonic_ns, started - stamp.age_s)
        if self._stale(name, frame):
            raise RuntimeError(f"{name}: stale frame")
        return frame

    def _stale(self, name, frame):
        spec = self.specs.get(self.sources[name])
        if not spec:
            return False
        limit = spec.max_age_s if spec.max_age_s > 0 else 1.2
        return time.monotonic() - frame.captured > limit

    def frame(self, name: str) -> tuple[bytes, str]:
        """Synchronous diagnostic read, independent of the HTTP/RTC cache."""
        if name not in CAMERAS:
            raise ValueError("Unknown camera")
        if not self.locks[name].acquire(blocking=False):
            raise RuntimeError(f"{name}: frame request already in flight")
        try:
            return self._pull(name).encoded()
        finally:
            self.locks[name].release()

    def start(self):
        for name in CAMERAS:
            if not self.sink:
                self.frames[name] = self._pull(name)
                continue
            worker = threading.Thread(
                target=self._grab, args=(name,), name=f"video-{name}"
            )
            worker.start()
            self.threads.append(worker)

    def close(self):
        self.stop.set()
        for worker in self.threads:
            worker.join()

    def _grab(self, name):
        while not self.stop.is_set():
            started = time.monotonic()
            try:
                frame = self._pull(name)
                previous = self.frames.get(name)
                if previous and frame.stamp < previous.stamp:
                    raise RuntimeError(f"{name}: backwards image stamp")
                if previous and frame.stamp == previous.stamp:
                    frame = previous
                error = None
            except Exception as exc:
                frame = None
                error = str(exc) or type(exc).__name__
            with self.changed:
                if frame:
                    self.frames[name] = frame
                self.errors[name] = error
                self.started[name] = started
                self.changed.notify_all()
            self.stop.wait(started + (0.2 if error else 1 / 30) - time.monotonic())

    def _error(self, name, frame):
        if self.errors.get(name):
            return self.errors[name]
        if frame is None:
            return "Waiting for RGB frame"
        if self._stale(name, frame):
            return f"{name}: stale frame"
        return None

    def status(self):
        result = {}
        with self.changed:
            for name in CAMERAS:
                frame = self.frames.get(name)
                error = self._error(name, frame)
                result[name] = dict(
                    ok=not error,
                    error=error,
                    width=frame.rgb.shape[1] if frame else None,
                    height=frame.rgb.shape[0] if frame else None,
                    stamp_ns=str(frame.stamp) if frame and frame.stamp else None,
                    age_s=time.monotonic() - frame.captured
                    if frame and frame.stamp
                    else None,
                )
        return result

    def latest(self, name):
        with self.changed:
            frame = self.frames.get(name)
            return None if self._error(name, frame) else frame

    def jpeg(self, name, after):
        if name not in CAMERAS:
            raise ValueError("Unknown camera")
        start = time.monotonic()

        def ready():
            # Legacy snapshots request a fresh capture. Pollers can immediately
            # consume any cached frame newer than their last displayed stamp.
            if after is None:
                return self.started.get(name, 0) >= start
            return self.errors.get(name) or (
                name in self.frames and str(self.frames[name].stamp) != after
            )

        with self.changed:
            if self.sink:
                self.changed.wait_for(ready, timeout=0.075)
            frame = self.frames.get(name)
            error = self._error(name, frame)
            if error:
                raise RuntimeError(error)
        data = frame.encoded()
        if self._stale(name, frame):
            raise RuntimeError(f"{name}: stale frame")
        return data


class ConsoleServer(ThreadingHTTPServer):
    request_queue_size = 64
    daemon_threads = False
    allow_reuse_address = True

    def __init__(
        self,
        port: int,
        console: JointConsole | None,
        cameras: Cameras,
        token: str,
        target: str,
        observations: Observations | None = None,
        calibration: Path | None = None,
        hand_presets: Path | None = None,
        webrtc: bool = True,
    ):
        if observations is not None and console is not None:
            raise ValueError("Observation inputs are preview only")
        self.observations = observations
        self.frames = (
            console.frames if console else PoseFrames("observations", calibration)
        )
        self.hand_presets = HandPresetStore(hand_presets)
        if console is None and not isinstance(cameras.sink, StatorImages):
            raise ValueError("Camera preview requires a live ImageService")
        if (
            console is None or console.mode != "demo" or cameras.sink is not None
        ) and not token:
            raise ValueError("Missing API token")
        self.console, self.cameras, self.token, self.target = (
            console,
            cameras,
            token,
            target,
        )
        self.rtc = None
        super().__init__(("127.0.0.1", port), Handler)
        try:
            cameras.start()
            if webrtc:
                try:
                    from .webrtc import WebRTCManager
                except (ImportError, OSError):
                    LOG.info("WebRTC unavailable, using HTTP JPEG")
                else:
                    self.rtc = WebRTCManager(cameras)
        except BaseException:
            self.server_close()
            raise

    def video_state(self):
        return dict(
            cameras=CAMERAS,
            camera_status=self.cameras.status(),
            webrtc_available=self.rtc is not None,
        )

    def server_close(self):
        super().server_close()
        if self.rtc:
            self.rtc.close()
        self.cameras.close()


def unique_keys(items: list[tuple[str, Any]]) -> dict[str, Any]:
    data = dict(items)
    if len(data) != len(items):
        raise ValueError("Duplicate keys")
    return data


class Handler(BaseHTTPRequestHandler):
    server: ConsoleServer
    timeout = 5

    def log_message(self, format, *args):
        LOG.debug(format, *args)

    def reply(
        self,
        code: int,
        data: dict | bytes,
        mime: str = "application/json",
        stamp: str = "",
    ) -> None:
        body = (
            data
            if isinstance(data, bytes)
            else json.dumps(data, allow_nan=False).encode()
        )
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        if stamp:
            self.send_header("X-Frame-Ns", stamp)
        self.end_headers()
        self.wfile.write(body)

    def route(self) -> None:
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        if not re.fullmatch(r"(?:localhost|127\.0\.0\.1)(?::[0-9]+)?", host) or (
            origin and origin != "http://" + host
        ):
            return self.reply(403, {"error": "Loopback origin required"})
        get = self.command == "GET"
        if get and self.path == "/favicon.ico":
            return self.reply(204, b"")
        if get and self.path in ASSETS:
            file, mime = ASSETS[self.path]
            return self.reply(200, (ROOT / "static" / file).read_bytes(), mime)
        token = self.server.token
        if token and not secrets.compare_digest(
            self.headers.get("Authorization", "").encode(), f"Bearer {token}".encode()
        ):
            return self.reply(401, {"error": "Token required"})
        console = self.server.console
        offer = self.command == "POST" and self.path == "/api/v1/webrtc/offer"
        if console is None and not offer:
            if not get and (self.path != "/api/v1/ik" or not self.server.observations):
                return self.reply(403, {"error": "Camera preview is read-only"})
            if self.path == "/api/v1/state":
                obs = (
                    self.server.observations.state() if self.server.observations else {}
                )
                return self.reply(
                    200,
                    dict(
                        mode="cameras",
                        **self.server.video_state(),
                        seq=time.monotonic_ns() // 1000,
                        sample=None,
                        **obs,
                        **self.server.frames.state(obs.get("positions_rad", {})),
                    ),
                )
        elif get and self.path == "/api/v1/state":
            return self.reply(200, console.state() | self.server.video_state())
        if get and self.path == "/api/v1/hand_presets":
            return self.reply(200, {"presets": self.server.hand_presets.list()})
        if self.command == "DELETE" and self.path.startswith("/api/v1/hand_presets/"):
            if console is None or console.mode == "monitor":
                return self.reply(403, {"error": "Read-only mode"})
            preset_id = self.path.removeprefix("/api/v1/hand_presets/")
            return self.reply(200, self.server.hand_presets.delete(preset_id))
        if get and self.path.startswith("/api/v1/cameras/"):
            name = self.path.removeprefix("/api/v1/cameras/").removesuffix(".jpg")
            data, stamp = self.server.cameras.jpeg(name, self.headers.get("X-Frame-Ns"))
            return self.reply(200, data, "image/jpeg", stamp)
        if self.command == "POST" and self.path in (
            "/api/v1/webrtc/offer",
            "/api/v1/move",
            "/api/v1/stop",
            "/api/v1/unlock",
            "/api/v1/ik",
            "/api/v1/move_pose",
            "/api/v1/live/start",
            "/api/v1/live/stop",
            "/api/v1/live/target",
            "/api/v1/live/jog",
            "/api/v1/hand_presets",
        ):
            if (
                self.headers.get_content_type() != "application/json"
                or self.headers.get("Transfer-Encoding")
            ):
                return self.reply(415, {"error": "JSON required"})
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= (65536 if offer else 16384):
                raise ValueError("Invalid request length")
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError("Incomplete body")
            payload = json.loads(raw, object_pairs_hook=unique_keys)
            if offer:
                if not self.server.rtc:
                    return self.reply(503, {"error": "WebRTC unavailable"})
                return self.reply(200, self.server.rtc.answer(payload))
            if self.path == "/api/v1/hand_presets":
                if console is None or console.mode == "monitor":
                    return self.reply(403, {"error": "Read-only mode"})
                return self.reply(200, self.server.hand_presets.save(payload))
            if self.path in ("/api/v1/ik", "/api/v1/move_pose"):
                if (
                    not isinstance(payload, dict)
                    or not payload.keys() <= {"frame", "sample", "arms", "hands_rad"}
                    or (
                        payload.get("sample") is not None
                        and not isinstance(payload["sample"], str)
                    )
                ):
                    raise ValueError("Unexpected pose request schema")
                if console is None:
                    if payload.get("sample") is not None:
                        raise ValueError("Observation preview has no sample")
                    obs = self.server.observations.state()
                    return self.reply(
                        200,
                        self.server.frames.preview(
                            payload, obs["positions_rad"], obs["limits_rad"]
                        ),
                    )
                return self.reply(
                    200,
                    console.ik(payload)
                    if self.path == "/api/v1/ik"
                    else console.move_pose(payload),
                )
            if self.path == "/api/v1/stop" and payload == {}:
                return self.reply(200, console.stop())
            if self.path == "/api/v1/unlock" and payload == {}:
                return self.reply(200, console.unlock())
            if self.path == "/api/v1/live/start" and payload == {}:
                return self.reply(200, console.live_start())
            if self.path == "/api/v1/live/stop" and payload == {}:
                return self.reply(200, console.live_stop())
            if (
                self.path == "/api/v1/live/target"
                and isinstance(payload, dict)
                and payload.keys() <= {"targets_rad", "frame", "arms", "hands_rad"}
                and bool(payload)
            ):
                return self.reply(200, console.live_target(payload))
            if (
                self.path == "/api/v1/live/jog"
                and isinstance(payload, dict)
                and payload.keys() <= {"side", "frame", "dxyz_m", "drpy_rad"}
                and "side" in payload
            ):
                return self.reply(200, console.live_jog(payload))
            if (
                self.path == "/api/v1/move"
                and isinstance(payload, dict)
                and set(payload) == {"sample", "targets_rad"}
                and isinstance(payload["sample"], str)
            ):
                return self.reply(
                    200, console.move(payload["sample"], payload["targets_rad"])
                )
            raise ValueError("Unexpected request schema")
        self.reply(404, {"error": "Not found"})

    def do_GET(self) -> None:
        try:
            self.route()
        except (BrokenPipeError, ConnectionResetError) as exc:
            LOG.info(
                "target=%s tick=%d phase=response code=%s %s",
                self.server.target,
                time.monotonic_ns(),
                exc.errno,
                exc,
            )
        except Exception as exc:
            LOG.warning(
                "target=%s tick=%d phase=%r code=%s %s",
                self.server.target,
                time.monotonic_ns(),
                self.path,
                getattr(exc, "error_code", None) or getattr(exc, "errno", "none"),
                exc,
                exc_info=True,
            )
            self.reply(409 if isinstance(exc, ValueError) else 503, {"error": str(exc)})

    do_POST = do_GET
    do_DELETE = do_GET


def cmd_console(args: argparse.Namespace) -> int:
    if (
        args.observation_socket is not None or args.observation_max_age_s is not None
    ) and not (
        args.image_target
        and args.observation_socket
        and args.observation_max_age_s is not None
    ):
        raise SystemExit(
            "--observation-socket requires --image-target and --observation-max-age-s"
        )
    if args.image_target is not None and not args.image_target.strip():
        raise SystemExit("--image-target requires a nonempty address")
    if args.control_config and not args.target:
        raise SystemExit("--control-config requires --target")
    logging.basicConfig(
        format="%(levelname)s %(name)s %(filename)s:%(lineno)d %(funcName)s %(message)s"
    )
    with ExitStack() as stack:
        token = ""
        target = args.target or args.image_target
        if target:
            token = os.environ.get("STATOR_CONSOLE_TOKEN") or secrets.token_urlsafe(24)
            if (
                len(token) < 24
                or not token.isascii()
                or not token.isprintable()
                or " " in token
            ):
                raise SystemExit(
                    "Use a random ASCII STATOR_CONSOLE_TOKEN (24+ characters, no spaces)"
                )
        if args.image_target:
            console = None
            images = stack.enter_context(
                closing(StatorImages(target, build_tls_settings(args)))
            )
            cameras = Cameras(images)
        elif args.target:
            policy = (
                ControlPolicy(
                    **json.loads(
                        args.control_config.read_text(), object_pairs_hook=unique_keys
                    )
                )
                if args.control_config
                else None
            )

            def connect(role: str) -> StatorControlSink:
                return stack.enter_context(
                    StatorControlSink(
                        args.target,
                        client_id=f"wuji_console_{role}_{secrets.token_hex(4)}",
                        tls=build_tls_settings(args),
                        time_sync_enabled=False,
                        rpc_timeout_s=2.0 if role == "video" else 10.0,
                    )
                )

            console = JointConsole(
                sink=connect("joints"), policy=policy, calibration=args.calibration
            )
            video = connect("video")
            if (
                video.describe_spec().robot_id != console.robot_id
                or video.describe_spec().robot_type
                != console.sink.describe_spec().robot_type
            ):
                raise ValueError("Camera and control station mismatch")
            cameras = Cameras(video)
        else:
            console, cameras = demo_console(args.calibration), Cameras(None)
        if token and not os.environ.get("STATOR_CONSOLE_TOKEN"):
            print(f"Session token: {token}", flush=True)
        mode = console.mode if console is not None else "cameras"
        observations = (
            stack.enter_context(
                listen(args.observation_socket, args.observation_max_age_s)
            )
            if args.observation_socket
            else None
        )
        http = stack.enter_context(
            ConsoleServer(
                args.port,
                console,
                cameras,
                token,
                target or "demo",
                observations,
                args.calibration,
                args.hand_presets or DEFAULT_HAND_PRESETS_PATH,
                webrtc=not args.no_webrtc,
            )
        )
        print(
            f"Franka-Wuji [{mode}] http://127.0.0.1:{http.server_port}/",
            flush=True,
        )

        # Interrupt serve_forever on the main thread. Stop before joining HTTP workers.
        def interrupt(*_):
            raise KeyboardInterrupt

        previous = signal.signal(signal.SIGTERM, interrupt)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            LOG.info(
                "target=%s tick=%d phase=shutdown code=none",
                target,
                time.monotonic_ns(),
            )
        finally:
            signal.signal(signal.SIGTERM, previous)
            if console is not None and console.mode == "control":
                console.stop()
    return 0
