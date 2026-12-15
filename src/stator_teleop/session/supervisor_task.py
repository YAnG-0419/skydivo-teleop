"""Pure-stdlib HTTP / Unix Domain Socket client for fetching the active task from litchi-supervisor.

Implements ADR-2026-12-15-01 C2: before headless StartAcquisition, stator-teleop
reads GET /v1/tasks/active ({task_id, task_description, scene_id, assignment_id})
from litchi-supervisor and falls back cleanly to CLI flags when standalone or unreachable.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import http.client
import json
import logging
import math
from pathlib import Path
import socket
import ssl
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

ACTIVE_TASK_PATH: str = "/v1/tasks/active"
DEFAULT_SUPERVISOR_TIMEOUT_S: float = 1.5
_MAX_RESPONSE_BYTES: int = 256 * 1024


@dataclass(frozen=True, slots=True)
class ActiveTask:
    """Active station task metadata returned by litchi-supervisor GET /v1/tasks/active."""

    task_id: str | None = None
    task_description: str | None = None
    scene_id: str | None = None
    assignment_id: str | None = None

    def is_empty(self) -> bool:
        return (
            self.task_id is None
            and self.task_description is None
            and self.scene_id is None
            and self.assignment_id is None
        )


def _clean_optional_str(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    return cleaned if cleaned else None


def parse_active_task_payload(payload: Any) -> ActiveTask | None:
    """Parse JSON body from GET /v1/tasks/active into an ActiveTask or None."""
    if not isinstance(payload, Mapping):
        return None
    body: Mapping[str, Any] = payload
    for wrapper_key in ("active_task", "task"):
        nested = payload.get(wrapper_key)
        if isinstance(nested, Mapping):
            body = nested
            break

    task_id = _clean_optional_str(body.get("task_id"))
    task_description = _clean_optional_str(
        body.get("task_description")
    ) or _clean_optional_str(body.get("description"))
    if task_description is None:
        raw_task = body.get("task")
        if isinstance(raw_task, str):
            task_description = _clean_optional_str(raw_task)
    scene_id = _clean_optional_str(body.get("scene_id"))
    assignment_id = _clean_optional_str(body.get("assignment_id"))
    result = ActiveTask(
        task_id=task_id,
        task_description=task_description,
        scene_id=scene_id,
        assignment_id=assignment_id,
    )
    return None if result.is_empty() else result


class _UnixHTTPConnection(http.client.HTTPConnection):
    """Minimal stdlib HTTP/1.1 client over an AF_UNIX socket."""

    def __init__(self, socket_path: str, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect(self._socket_path)
        except Exception:
            sock.close()
            raise
        self.sock = sock


def _read_json_response(conn: http.client.HTTPConnection, path: str) -> Any | None:
    conn.request(
        "GET", path, headers={"Accept": "application/json", "Connection": "close"}
    )
    resp = conn.getresponse()
    raw = resp.read(_MAX_RESPONSE_BYTES + 1)
    if len(raw) > _MAX_RESPONSE_BYTES:
        raise ValueError("Supervisor response exceeded maximum size")
    if resp.status in (204, 404):
        return None
    if resp.status != 200:
        raise RuntimeError(f"Supervisor returned HTTP {resp.status} for {path}")
    if not raw.strip():
        return None
    return json.loads(raw.decode("utf-8"))


def _fetch_over_unix_socket(socket_path: Path, timeout_s: float) -> ActiveTask | None:
    conn = _UnixHTTPConnection(str(socket_path), timeout=timeout_s)
    try:
        payload = _read_json_response(conn, ACTIVE_TASK_PATH)
    finally:
        conn.close()
    return parse_active_task_payload(payload)


def _fetch_over_http_url(url: str, timeout_s: float) -> ActiveTask | None:
    parsed = urlsplit(url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported supervisor URL scheme {parsed.scheme!r}")
    if not parsed.hostname:
        raise ValueError(f"Supervisor URL missing hostname: {url!r}")

    base_path = parsed.path.rstrip("/")
    req_path = (
        base_path
        if base_path.endswith(ACTIVE_TASK_PATH)
        else f"{base_path}{ACTIVE_TASK_PATH}"
    )
    if not req_path.startswith("/"):
        req_path = f"/{req_path}"

    conn: http.client.HTTPConnection
    if scheme == "https":
        conn = http.client.HTTPSConnection(
            parsed.hostname,
            parsed.port,
            timeout=timeout_s,
            context=ssl.create_default_context(),
        )
    else:
        conn = http.client.HTTPConnection(
            parsed.hostname,
            parsed.port,
            timeout=timeout_s,
        )
    try:
        payload = _read_json_response(conn, req_path)
    finally:
        conn.close()
    return parse_active_task_payload(payload)


def fetch_active_task(
    *,
    supervisor_url: str | None = None,
    supervisor_socket: Path | str | None = None,
    timeout_s: float = DEFAULT_SUPERVISOR_TIMEOUT_S,
) -> ActiveTask | None:
    """Fetch active task from litchi-supervisor, returning None on standalone/unreachable."""
    if not math.isfinite(timeout_s) or timeout_s <= 0.0:
        timeout_s = DEFAULT_SUPERVISOR_TIMEOUT_S

    if supervisor_socket is not None:
        sock_path = Path(supervisor_socket)
        try:
            task = _fetch_over_unix_socket(sock_path, timeout_s=float(timeout_s))
            if task is not None or not supervisor_url:
                return task
        except Exception as exc:
            logger.warning(
                "Supervisor active task fetch over UDS %s failed (falling back): %s",
                sock_path,
                exc,
            )

    if supervisor_url is not None and supervisor_url.strip():
        try:
            return _fetch_over_http_url(supervisor_url, timeout_s=float(timeout_s))
        except Exception as exc:
            logger.warning(
                "Supervisor active task fetch over %s failed (falling back): %s",
                supervisor_url,
                exc,
            )

    return None


__all__ = [
    "ACTIVE_TASK_PATH",
    "DEFAULT_SUPERVISOR_TIMEOUT_S",
    "ActiveTask",
    "fetch_active_task",
    "parse_active_task_payload",
]
