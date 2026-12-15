"""Pure-stdlib local HTTP/1.1 session control bridge (litchi.teleop.session_control.v1).

Exposes confirmed PackML HOLD/UNHOLD endpoints over a local Unix Domain Socket
(or loopback TCP for tests) with zero third-party dependencies and zero blocking
I/O on the teleop control-loop thread.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
import http.server
import ipaddress
import json
import logging
import math
import os
from pathlib import Path
import socketserver
import stat
import threading
from typing import Any, Protocol
from urllib.parse import urlsplit

from stator_teleop.core import DEFAULT_CONTROL_SOCKET_MODE
from stator_teleop.core.telemetry import timestamp_ns_to_rfc3339

logger = logging.getLogger(__name__)

SESSION_CONTROL_SCHEMA_VERSION = "litchi.teleop.session_control.v1"
DEFAULT_HOLD_TIMEOUT_S = 5.0
_MAX_BODY_BYTES = 65_536


def utc_now_rfc3339() -> str:
    """Return the current UTC wall-clock timestamp formatted as RFC 3339."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _normalize_last_event(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    raw_seq = raw.get("seq")
    if isinstance(raw_seq, bool) or not isinstance(raw_seq, int) or raw_seq < 1:
        seq = 1
    else:
        seq = raw_seq
    raw_at = raw.get("at")
    if isinstance(raw_at, str) and raw_at.strip():
        at = raw_at
    else:
        raw_ts_ns = raw.get("timestamp_ns")
        if not isinstance(raw_ts_ns, bool) and isinstance(raw_ts_ns, int):
            at = timestamp_ns_to_rfc3339(raw_ts_ns)
        else:
            at = utc_now_rfc3339()
    raw_params = raw.get("params")
    params = dict(raw_params) if isinstance(raw_params, Mapping) else {}
    return {
        "seq": seq,
        "code": str(raw.get("code") or ""),
        "message": str(raw.get("message") or ""),
        "params": params,
        "at": at,
    }


class SessionControlTarget(Protocol):
    """Thread-safe control surface implemented by TeleopSession."""

    def control_status(self) -> dict[str, Any]: ...

    def request_hold(
        self,
        *,
        reason: str | None = None,
        request_id: str | None = None,
        timeout_s: float = DEFAULT_HOLD_TIMEOUT_S,
    ) -> dict[str, Any]: ...

    def request_resume(
        self,
        *,
        reason: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]: ...


if hasattr(socketserver, "UnixStreamServer"):

    class _ThreadingUnixHTTPServer(
        socketserver.ThreadingMixIn, socketserver.UnixStreamServer
    ):
        daemon_threads = True
        allow_reuse_address = True

        def __init__(
            self,
            server_address: str,
            handler_cls: type[http.server.BaseHTTPRequestHandler],
            *,
            target: SessionControlTarget,
            default_hold_timeout_s: float,
        ) -> None:
            self.control_target = target
            self.default_hold_timeout_s = default_hold_timeout_s
            super().__init__(server_address, handler_cls)
else:
    _ThreadingUnixHTTPServer = None  # type: ignore[assignment,misc]


class _ThreadingTCPHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[http.server.BaseHTTPRequestHandler],
        *,
        target: SessionControlTarget,
        default_hold_timeout_s: float,
    ) -> None:
        self.control_target = target
        self.default_hold_timeout_s = default_hold_timeout_s
        super().__init__(server_address, handler_cls)


class _SessionControlRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def address_string(self) -> str:
        addr = self.client_address
        if isinstance(addr, tuple) and addr:
            return str(addr[0])
        return "unix"

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("control_bridge %s - " + format, self.address_string(), *args)

    def _control_target(self) -> SessionControlTarget:
        return self.server.control_target  # type: ignore[attr-defined]

    def _default_hold_timeout_s(self) -> float:
        return float(self.server.default_hold_timeout_s)  # type: ignore[attr-defined]

    def _send_json(self, status_code: int, payload: Mapping[str, Any]) -> None:
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode(
            "utf-8"
        )
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _read_optional_json_body(self) -> tuple[dict[str, Any] | None, str | None, int]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None or raw_len.strip() == "":
            return {}, None, 200
        try:
            length = int(raw_len.strip())
        except ValueError:
            return None, "invalid Content-Length header", 400
        if length < 0:
            return None, "negative Content-Length header", 400
        if length > _MAX_BODY_BYTES:
            return None, f"request body exceeds {_MAX_BODY_BYTES} bytes", 413
        if length == 0:
            return {}, None, 200
        body = self.rfile.read(length)
        if not body.strip():
            return {}, None, 200
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, f"invalid JSON body: {exc}", 400
        if not isinstance(parsed, dict):
            return None, "JSON body must be an object", 400
        return parsed, None, 200

    @staticmethod
    def _extract_optional_str(
        body: Mapping[str, Any], field: str
    ) -> tuple[str | None, str | None]:
        val = body.get(field)
        if val is None:
            return None, None
        if not isinstance(val, str):
            return None, f"field {field!r} must be a string"
        return val, None

    def _extract_optional_timeout_s(
        self, body: Mapping[str, Any]
    ) -> tuple[float, str | None]:
        val = body.get("timeout_s")
        if val is None:
            return self._default_hold_timeout_s(), None
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return 0.0, "field 'timeout_s' must be a positive number"
        timeout = float(val)
        if not math.isfinite(timeout) or timeout <= 0.0:
            return 0.0, "field 'timeout_s' must be finite and > 0"
        return timeout, None

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/v1/session/status":
            try:
                status = self._control_target().control_status()
            except Exception as exc:
                self._send_json(
                    503,
                    {
                        "schema_version": SESSION_CONTROL_SCHEMA_VERSION,
                        "ok": False,
                        "error": str(exc),
                    },
                )
                return
            self._send_json(
                200,
                {
                    "schema_version": SESSION_CONTROL_SCHEMA_VERSION,
                    "ok": True,
                    "held": bool(status["held"]),
                    "motion_stopped": bool(status["motion_stopped"]),
                    "recording_active": bool(status["recording_active"]),
                    "active_run_id": status.get("active_run_id"),
                    "active_episode_uuid": status.get("active_episode_uuid"),
                    "updated_at": str(status.get("updated_at") or utc_now_rfc3339()),
                    "homing_state": str(status.get("homing_state") or "idle"),
                    "clutch_engaged": (
                        {
                            str(side): bool(engaged)
                            for side, engaged in status["clutch_engaged"].items()
                        }
                        if isinstance(status.get("clutch_engaged"), Mapping)
                        else {}
                    ),
                    "last_event": _normalize_last_event(status.get("last_event")),
                },
            )
            return

        if path in ("/v1/session/hold", "/v1/session/resume"):
            self._send_json(
                405,
                {
                    "schema_version": SESSION_CONTROL_SCHEMA_VERSION,
                    "ok": False,
                    "error": "method not allowed",
                },
            )
            return

        self._send_json(
            404,
            {
                "schema_version": SESSION_CONTROL_SCHEMA_VERSION,
                "ok": False,
                "error": "not found",
            },
        )

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path == "/v1/session/status":
            self._send_json(
                405,
                {
                    "schema_version": SESSION_CONTROL_SCHEMA_VERSION,
                    "ok": False,
                    "error": "method not allowed",
                },
            )
            return

        if path not in ("/v1/session/hold", "/v1/session/resume"):
            self._send_json(
                404,
                {
                    "schema_version": SESSION_CONTROL_SCHEMA_VERSION,
                    "ok": False,
                    "error": "not found",
                },
            )
            return

        body, err, err_code = self._read_optional_json_body()
        if err is not None or body is None:
            self._send_json(
                err_code,
                {
                    "schema_version": SESSION_CONTROL_SCHEMA_VERSION,
                    "ok": False,
                    "error": err or "invalid request body",
                },
            )
            return

        reason, reason_err = self._extract_optional_str(body, "reason")
        if reason_err is not None:
            self._send_json(
                400,
                {
                    "schema_version": SESSION_CONTROL_SCHEMA_VERSION,
                    "ok": False,
                    "error": reason_err,
                },
            )
            return

        request_id, req_id_err = self._extract_optional_str(body, "request_id")
        if req_id_err is not None:
            self._send_json(
                400,
                {
                    "schema_version": SESSION_CONTROL_SCHEMA_VERSION,
                    "ok": False,
                    "error": req_id_err,
                },
            )
            return

        if path == "/v1/session/hold":
            timeout_s, timeout_err = self._extract_optional_timeout_s(body)
            if timeout_err is not None:
                self._send_json(
                    400,
                    {
                        "schema_version": SESSION_CONTROL_SCHEMA_VERSION,
                        "ok": False,
                        "error": timeout_err,
                    },
                )
                return
            try:
                res = self._control_target().request_hold(
                    reason=reason,
                    request_id=request_id,
                    timeout_s=timeout_s,
                )
            except Exception as exc:
                self._send_json(
                    503,
                    {
                        "schema_version": SESSION_CONTROL_SCHEMA_VERSION,
                        "ok": False,
                        "held": False,
                        "motion_stopped": False,
                        "error": str(exc),
                    },
                )
                return

            if (
                bool(res.get("ok"))
                and bool(res.get("held"))
                and bool(res.get("motion_stopped"))
            ):
                self._send_json(
                    200,
                    {
                        "schema_version": SESSION_CONTROL_SCHEMA_VERSION,
                        "ok": True,
                        "held": True,
                        "motion_stopped": True,
                        "confirmed_at": str(
                            res.get("confirmed_at") or utc_now_rfc3339()
                        ),
                        "recording_active": bool(res.get("recording_active", False)),
                        "active_run_id": res.get("active_run_id"),
                    },
                )
                return

            status_code = 503 if res.get("status_code") == 503 else 504
            default_error = (
                "failed to confirm session hold"
                if status_code == 503
                else "timed out confirming session hold"
            )
            self._send_json(
                status_code,
                {
                    "schema_version": SESSION_CONTROL_SCHEMA_VERSION,
                    "ok": False,
                    "held": False,
                    "motion_stopped": False,
                    "error": str(res.get("error") or default_error),
                },
            )
            return

        # POST /v1/session/resume
        try:
            res = self._control_target().request_resume(
                reason=reason,
                request_id=request_id,
            )
        except Exception as exc:
            self._send_json(
                503,
                {
                    "schema_version": SESSION_CONTROL_SCHEMA_VERSION,
                    "ok": False,
                    "error": str(exc),
                },
            )
            return

        self._send_json(
            200,
            {
                "schema_version": SESSION_CONTROL_SCHEMA_VERSION,
                "ok": True,
                "held": False,
                "confirmed_at": str(res.get("confirmed_at") or utc_now_rfc3339()),
                "recording_active": bool(res.get("recording_active", False)),
                "active_run_id": res.get("active_run_id"),
            },
        )


def _remove_stale_socket(socket_path: Path) -> None:
    try:
        st = os.lstat(socket_path)
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(st.st_mode):
        raise RuntimeError(
            f"Refusing to overwrite existing non-socket path: {socket_path}"
        )
    socket_path.unlink()


class SessionControlBridge:
    """Background HTTP/1.1 server for local PackML HOLD/UNHOLD confirmation."""

    def __init__(
        self,
        target: SessionControlTarget,
        *,
        socket_path: Path | str | None = None,
        tcp_address: tuple[str, int] | None = None,
        socket_mode: int = DEFAULT_CONTROL_SOCKET_MODE,
        default_hold_timeout_s: float = DEFAULT_HOLD_TIMEOUT_S,
    ) -> None:
        if (socket_path is None) == (tcp_address is None):
            raise ValueError("Provide exactly one of socket_path or tcp_address")
        if tcp_address is not None:
            host = str(tcp_address[0]).strip()
            if host.lower() != "localhost":
                try:
                    addr = ipaddress.ip_address(host)
                except ValueError as exc:
                    raise ValueError(
                        f"tcp_address host must be loopback ('localhost' or loopback IP), got {host!r}"
                    ) from exc
                if not addr.is_loopback:
                    raise ValueError(
                        f"tcp_address host must be loopback ('localhost' or loopback IP), got {host!r}"
                    )
        if (
            isinstance(socket_mode, bool)
            or not isinstance(socket_mode, int)
            or not (0 <= socket_mode <= 0o777)
        ):
            raise ValueError("socket_mode must be an octal mode in 0o000..0o777")
        if not math.isfinite(default_hold_timeout_s) or default_hold_timeout_s <= 0.0:
            raise ValueError("default_hold_timeout_s must be finite and > 0")
        self._target = target
        self._socket_path = Path(socket_path) if socket_path is not None else None
        self._tcp_address = tcp_address
        self._socket_mode = socket_mode
        self._default_hold_timeout_s = float(default_hold_timeout_s)
        self._lock = threading.Lock()
        self._server: _ThreadingUnixHTTPServer | _ThreadingTCPHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def socket_path(self) -> Path | None:
        return self._socket_path

    @property
    def tcp_address(self) -> tuple[str, int] | None:
        with self._lock:
            if isinstance(self._server, _ThreadingTCPHTTPServer):
                host, port = self._server.server_address[:2]
                return (str(host), int(port))
        return self._tcp_address

    @property
    def running(self) -> bool:
        with self._lock:
            return self._server is not None and (
                self._thread is not None and self._thread.is_alive()
            )

    def __enter__(self) -> SessionControlBridge:
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def start(self) -> None:
        with self._lock:
            if self._server is not None:
                return
            server: _ThreadingUnixHTTPServer | _ThreadingTCPHTTPServer
            if self._socket_path is not None:
                if _ThreadingUnixHTTPServer is None:
                    raise RuntimeError(
                        "Unix domain sockets are not supported on this platform"
                    )
                self._socket_path.parent.mkdir(parents=True, exist_ok=True)
                _remove_stale_socket(self._socket_path)
                server = _ThreadingUnixHTTPServer(
                    str(self._socket_path),
                    _SessionControlRequestHandler,
                    target=self._target,
                    default_hold_timeout_s=self._default_hold_timeout_s,
                )
                try:
                    os.chmod(self._socket_path, self._socket_mode)
                except Exception:
                    server.server_close()
                    _remove_stale_socket(self._socket_path)
                    raise
                thread_name = "teleop-control-unix"
            else:
                assert self._tcp_address is not None
                server = _ThreadingTCPHTTPServer(
                    self._tcp_address,
                    _SessionControlRequestHandler,
                    target=self._target,
                    default_hold_timeout_s=self._default_hold_timeout_s,
                )
                thread_name = "teleop-control-tcp"

            thread = threading.Thread(
                target=server.serve_forever,
                kwargs={"poll_interval": 0.05},
                name=thread_name,
                daemon=True,
            )
            self._server = server
            self._thread = thread
            thread.start()

    def stop(self) -> None:
        with self._lock:
            server = self._server
            thread = self._thread
            self._server = None
            self._thread = None

        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass

        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

        if self._socket_path is not None:
            try:
                _remove_stale_socket(self._socket_path)
            except Exception as exc:
                logger.warning(
                    "Failed to remove control socket %s on stop: %s",
                    self._socket_path,
                    exc,
                )

    def close(self) -> None:
        self.stop()
