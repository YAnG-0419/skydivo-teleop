from __future__ import annotations

import re
import secrets

_TRACEPARENT_RE = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")
_ZERO_TRACE_ID = "0" * 32
_ZERO_SPAN_ID = "0" * 16


def generate_traceparent(*, sampled: bool = True) -> str:
    """Generate a valid W3C Trace Context Level 1 ``traceparent`` header value."""
    trace_id = secrets.token_hex(16)
    while trace_id == _ZERO_TRACE_ID:
        trace_id = secrets.token_hex(16)
    span_id = secrets.token_hex(8)
    while span_id == _ZERO_SPAN_ID:
        span_id = secrets.token_hex(8)
    flags = "01" if sampled else "00"
    return f"00-{trace_id}-{span_id}-{flags}"


def is_valid_traceparent(value: str) -> bool:
    """Return True if *value* is a valid W3C ``traceparent`` (version 00)."""
    if not isinstance(value, str):
        return False
    match = _TRACEPARENT_RE.fullmatch(value)
    if match is None:
        return False
    trace_id, span_id, _flags = match.groups()
    return trace_id != _ZERO_TRACE_ID and span_id != _ZERO_SPAN_ID


def validate_traceparent(value: str) -> str:
    """Validate and return a W3C ``traceparent`` string, raising ValueError if invalid."""
    if not isinstance(value, str):
        raise ValueError(
            f"traceparent must be a str matching 00-<32hex>-<16hex>-<2hex>, got {type(value).__name__}"
        )
    cleaned = value.strip()
    if not is_valid_traceparent(cleaned):
        raise ValueError(
            f"Invalid W3C traceparent {value!r}; expected '00-<32 lowercase hex>-<16 lowercase hex>-<2 lowercase hex>' with non-zero trace/span IDs"
        )
    return cleaned
