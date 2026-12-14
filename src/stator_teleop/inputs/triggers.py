from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import errno
import io
import logging
import math
import os
import queue
import select
import sys
from typing import Any

from stator_teleop.core import ArmSide, TriggerEvent, TriggerKind

logger = logging.getLogger(__name__)

_VALID_SIDES: tuple[ArmSide, ...] = ("left", "right")
_EV_KEY = 1

DEFAULT_KEYBOARD_KEY_MAP: dict[str, TriggerKind] = {
    "s": "episode_start",
    "e": "episode_success",
    "d": "episode_discard",
    "c": "clutch_toggle",
    "t": "takeover",
    "m": "mode_next",
    "f": "recover_arms",
    "g": "teach_toggle",
    "x": "reconnect",
    "q": "stop",
}

COLLEAGUE_KEYBOARD_KEY_MAP: dict[str, TriggerKind] = {
    **DEFAULT_KEYBOARD_KEY_MAP,
    "1": "left_clutch_toggle",
    "2": "right_clutch_toggle",
    "b": "hold_toggle",
    "h": "hand_clutch_toggle",
    "r": "record_toggle",
}

DEFAULT_PEDAL_KEYCODE_MAP: dict[int, tuple[TriggerKind, TriggerKind | None]] = {
    30: ("clutch_hold", "clutch_release"),  # KEY_A
    57: ("clutch_hold", "clutch_release"),  # KEY_SPACE
    272: ("clutch_hold", "clutch_release"),  # BTN_LEFT
    48: ("episode_start", None),  # KEY_B
    46: ("episode_success", None),  # KEY_C
    32: ("episode_discard", None),  # KEY_D
    20: ("takeover", None),  # KEY_T
}

COLLEAGUE_PEDAL_KEYCODE_MAP: dict[int, tuple[TriggerKind, TriggerKind | None]] = {
    30: ("left_clutch_toggle", None),  # KEY_A (press only)
    48: ("hold_toggle", None),  # KEY_B (press only; PackML hold/resume without exit)
    46: ("right_clutch_toggle", None),  # KEY_C (press only; car right arm pedal)
    16: ("right_clutch_toggle", None),  # KEY_Q (press only; alt right arm pedal)
    57: ("hand_clutch_toggle", None),  # KEY_SPACE (press only)
    38: ("record_toggle", None),  # KEY_L (press only)
}


class ScriptedTriggerSource:
    """Deterministic time-offset trigger source for tests and headless runs."""

    def __init__(
        self,
        events: Sequence[
            tuple[float, TriggerKind, ArmSide | None, Mapping[str, Any]]
        ] = (),
    ) -> None:
        normalized: list[
            tuple[float, int, TriggerKind, ArmSide | None, dict[str, Any]]
        ] = []
        for idx, (offset_s, kind, side, payload) in enumerate(events):
            if not math.isfinite(offset_s) or offset_s < 0.0:
                raise ValueError("Trigger event offset_s must be finite and >= 0.0")
            if side is not None and side not in _VALID_SIDES:
                raise ValueError(
                    f"Unknown trigger side {side!r}; expected None or {_VALID_SIDES!r}"
                )
            normalized.append((float(offset_s), idx, kind, side, dict(payload)))

        normalized.sort(key=lambda item: (item[0], item[1]))
        self._events = tuple(
            (offset_s, kind, side, payload)
            for offset_s, _, kind, side, payload in normalized
        )
        self._t0: float | None = None
        self._next_idx = 0

    @property
    def name(self) -> str:
        return "scripted"

    def start(self) -> None:
        self._t0 = None
        self._next_idx = 0

    def poll(self, now_s: float) -> list[TriggerEvent]:
        if not math.isfinite(now_s):
            return []
        now_f = float(now_s)
        if self._t0 is None:
            self._t0 = now_f

        elapsed = now_f - self._t0
        emitted: list[TriggerEvent] = []
        while self._next_idx < len(self._events):
            offset_s, kind, side, payload = self._events[self._next_idx]
            if elapsed < offset_s:
                break
            emitted.append(
                TriggerEvent(
                    kind=kind,
                    stamp_s=now_f,
                    side=side,
                    source=self.name,
                    payload=payload,
                )
            )
            self._next_idx += 1
        return emitted

    def close(self) -> None:
        self._t0 = None
        self._next_idx = 0


def _flatten_keys(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, bytes | bytearray):
        return list(raw.decode("utf-8", errors="ignore"))
    if isinstance(raw, str):
        return list(raw)
    if isinstance(raw, Iterable):
        chars: list[str] = []
        for item in raw:
            chars.extend(_flatten_keys(item))
        return chars
    return []


class KeyboardTriggerSource:
    """Non-blocking keyboard trigger source supporting tty/pipe, queue, or callable."""

    def __init__(
        self,
        stream: Any | None = None,
        key_map: Mapping[str, TriggerKind] | None = None,
        *,
        echo: bool = True,
    ) -> None:
        self._configured_stream = stream
        self._stream: Any | None = stream
        self._key_map: dict[str, TriggerKind] = dict(
            DEFAULT_KEYBOARD_KEY_MAP if key_map is None else key_map
        )
        self._echo = bool(echo)
        self._tty_fd: int | None = None
        self._saved_termios: Any | None = None

    @property
    def name(self) -> str:
        return "keyboard"

    def start(self) -> None:
        stream = (
            sys.stdin if self._configured_stream is None else self._configured_stream
        )
        self._stream = stream

        isatty = getattr(stream, "isatty", None)
        fileno = getattr(stream, "fileno", None)
        if callable(isatty) and callable(fileno):
            try:
                if isatty():
                    fd = int(fileno())
                    import termios
                    import tty

                    self._saved_termios = termios.tcgetattr(fd)
                    tty.setcbreak(fd)
                    if not self._echo:
                        attrs = termios.tcgetattr(fd)
                        attrs[3] &= ~termios.ECHO
                        termios.tcsetattr(fd, termios.TCSADRAIN, attrs)
                    self._tty_fd = fd
            except (ImportError, OSError, io.UnsupportedOperation):
                self._tty_fd = None
                self._saved_termios = None

    def _read_keys(self) -> list[str]:
        stream = self._stream
        if stream is None:
            return []

        if callable(stream):
            return _flatten_keys(stream())

        get_nowait = getattr(stream, "get_nowait", None)
        if callable(get_nowait):
            chars: list[str] = []
            while True:
                try:
                    item = get_nowait()
                except queue.Empty:
                    break
                chars.extend(_flatten_keys(item))
            return chars

        popleft = getattr(stream, "popleft", None)
        if callable(popleft):
            chars = []
            while True:
                try:
                    item = popleft()
                except IndexError:
                    break
                chars.extend(_flatten_keys(item))
            return chars

        fileno = getattr(stream, "fileno", None)
        if callable(fileno):
            try:
                fd = int(fileno())
            except (OSError, io.UnsupportedOperation, ValueError):
                fd = -1
            if fd >= 0:
                chunks: list[bytes] = []
                while True:
                    ready, _, _ = select.select([fd], [], [], 0.0)
                    if not ready:
                        break
                    try:
                        chunk = os.read(fd, 1)
                    except BlockingIOError:
                        break
                    if not chunk:
                        break
                    chunks.append(chunk)
                return _flatten_keys(b"".join(chunks))

        read_fn = getattr(stream, "read", None)
        if callable(read_fn):
            return _flatten_keys(read_fn())

        return []

    def poll(self, now_s: float) -> list[TriggerEvent]:
        if not math.isfinite(now_s):
            return []
        now_f = float(now_s)
        events: list[TriggerEvent] = []
        for ch in self._read_keys():
            kind = self._key_map.get(ch)
            if kind is None:
                kind = self._key_map.get(ch.lower())
            if kind is None:
                continue
            events.append(
                TriggerEvent(
                    kind=kind,
                    stamp_s=now_f,
                    side=None,
                    source=self.name,
                    payload={"key": ch},
                )
            )
        return events

    def close(self) -> None:
        if self._tty_fd is not None and self._saved_termios is not None:
            try:
                import termios

                termios.tcsetattr(self._tty_fd, termios.TCSADRAIN, self._saved_termios)
            except (ImportError, OSError):
                pass
        self._tty_fd = None
        self._saved_termios = None


def _discover_pedal_devices(evdev_module: Any) -> list[str]:
    keywords = ("pedal", "foot", "pcsensor", "footswitch")
    found: list[str] = []
    for path in evdev_module.list_devices():
        dev = evdev_module.InputDevice(path)
        try:
            dev_name = str(getattr(dev, "name", "")).lower()
            if any(word in dev_name for word in keywords):
                found.append(str(path))
        finally:
            close_fn = getattr(dev, "close", None)
            if callable(close_fn):
                close_fn()
    if not found:
        raise RuntimeError(
            "No USB foot pedal evdev device found; pass device_path or device_paths explicitly."
        )
    return found


class UsbPedalTriggerSource:
    """Read-only Linux evdev USB foot pedal trigger source (single or multi-device)."""

    def __init__(
        self,
        device_path: str | None = None,
        keycode_map: Mapping[int, tuple[TriggerKind, TriggerKind | None]] | None = None,
        device_factory: Callable[[str], Any] | None = None,
        *,
        device_paths: Sequence[str] | None = None,
        grab: bool = True,
    ) -> None:
        if device_path is not None and device_paths is not None:
            raise ValueError("Specify at most one of device_path or device_paths")

        normalized_paths: tuple[str, ...] | None = None
        if device_paths is not None:
            if isinstance(device_paths, str | bytes):
                raise ValueError("device_paths must be a sequence of path strings")
            cleaned: list[str] = []
            for idx, p in enumerate(device_paths):
                if not isinstance(p, str) or not p.strip():
                    raise ValueError(
                        f"device_paths[{idx}] must be a non-empty string, got {p!r}"
                    )
                cleaned.append(p)
            if not cleaned:
                raise ValueError("device_paths must be non-empty when provided")
            normalized_paths = tuple(cleaned)

        self._device_path = device_path
        self._device_paths: tuple[str, ...] | None = normalized_paths
        self._keycode_map: dict[int, tuple[TriggerKind, TriggerKind | None]] = dict(
            DEFAULT_PEDAL_KEYCODE_MAP if keycode_map is None else keycode_map
        )
        self._device_factory = device_factory
        self._grab = bool(grab)
        self._devices: list[Any] = []
        self._grabbed_devices: list[Any] = []

    @property
    def name(self) -> str:
        return "usb_pedal"

    @property
    def device_paths(self) -> tuple[str, ...]:
        if self._device_paths is not None:
            return self._device_paths
        if self._device_path is not None:
            return (self._device_path,)
        return ()

    def _try_grab_device(self, device: Any, path: str) -> bool:
        if not self._grab:
            return False
        grab_fn = getattr(device, "grab", None)
        if not callable(grab_fn):
            return False
        try:
            grab_fn()
            return True
        except OSError as exc:
            logger.warning(
                "Could not exclusively grab USB pedal device %s "
                "(pedal keystrokes may leak to focused terminal): %s",
                path,
                exc,
            )
            return False

    @staticmethod
    def _release_devices(devices: Sequence[Any], grabbed: Sequence[Any]) -> None:
        for dev in grabbed:
            ungrab_fn = getattr(dev, "ungrab", None)
            if callable(ungrab_fn):
                try:
                    ungrab_fn()
                except OSError:
                    pass
        for dev in devices:
            close_fn = getattr(dev, "close", None)
            if callable(close_fn):
                close_fn()

    def start(self) -> None:
        if self._devices:
            return

        if self._device_factory is not None:
            paths = (
                list(self._device_paths)
                if self._device_paths is not None
                else [self._device_path or ""]
            )
            opened: list[Any] = []
            grabbed: list[Any] = []
            try:
                for path in paths:
                    device = self._device_factory(path)
                    opened.append(device)
                    if self._try_grab_device(device, path):
                        grabbed.append(device)
            except Exception:
                self._release_devices(opened, grabbed)
                raise
            self._devices = opened
            self._grabbed_devices = grabbed
            return

        if sys.platform != "linux":
            raise RuntimeError(
                "UsbPedalTriggerSource requires Linux evdev when no device_factory "
                "is provided."
            )

        try:
            import evdev
        except ImportError as exc:
            raise RuntimeError(
                "evdev is required for UsbPedalTriggerSource on Linux when no "
                "device_factory is provided. Install with: uv sync --extra pedal"
            ) from exc

        if self._device_paths is not None:
            paths = list(self._device_paths)
        elif self._device_path is not None:
            paths = [self._device_path]
        else:
            paths = _discover_pedal_devices(evdev)

        opened = []
        grabbed = []
        try:
            for path in paths:
                device = evdev.InputDevice(path)
                opened.append(device)
                if self._try_grab_device(device, path):
                    grabbed.append(device)
                fd = getattr(device, "fd", None)
                if isinstance(fd, int) and fd >= 0:
                    os.set_blocking(fd, False)
        except Exception:
            self._release_devices(opened, grabbed)
            raise
        self._devices = opened
        self._grabbed_devices = grabbed

    def _read_raw_events(self) -> list[Any]:
        if not self._devices:
            return []

        fd_devices: dict[int, Any] = {}
        non_fd_devices: list[Any] = []
        for device in self._devices:
            fd = getattr(device, "fd", None)
            if isinstance(fd, int) and fd >= 0:
                fd_devices[fd] = device
            else:
                non_fd_devices.append(device)

        to_read: list[Any] = []
        if fd_devices:
            ready_fds, _, _ = select.select(list(fd_devices), [], [], 0.0)
            for fd in ready_fds:
                to_read.append(fd_devices[fd])
        to_read.extend(non_fd_devices)

        events: list[Any] = []
        for device in to_read:
            try:
                raw = device.read()
            except BlockingIOError:
                continue
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    continue
                raise
            if raw is not None:
                events.extend(raw)
        return events

    def poll(self, now_s: float) -> list[TriggerEvent]:
        if not math.isfinite(now_s) or not self._devices:
            return []

        now_f = float(now_s)
        events: list[TriggerEvent] = []
        for raw_ev in self._read_raw_events():
            if int(getattr(raw_ev, "type", -1)) != _EV_KEY:
                continue
            code = int(getattr(raw_ev, "code", -1))
            mapping = self._keycode_map.get(code)
            if mapping is None:
                continue
            press_kind, release_kind = mapping
            value = int(getattr(raw_ev, "value", -1))
            if value == 1:
                events.append(
                    TriggerEvent(
                        kind=press_kind,
                        stamp_s=now_f,
                        side=None,
                        source=self.name,
                        payload={"code": code, "value": 1},
                    )
                )
            elif value == 0 and release_kind is not None:
                events.append(
                    TriggerEvent(
                        kind=release_kind,
                        stamp_s=now_f,
                        side=None,
                        source=self.name,
                        payload={"code": code, "value": 0},
                    )
                )
        return events

    def close(self) -> None:
        devices = self._devices
        grabbed = self._grabbed_devices
        self._devices = []
        self._grabbed_devices = []
        self._release_devices(devices, grabbed)
