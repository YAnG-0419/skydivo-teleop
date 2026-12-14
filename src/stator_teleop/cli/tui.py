from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from datetime import datetime
import logging
import threading
from typing import Any, Literal

from rich.console import Console, Group, RenderableType
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from stator_teleop.core import (
    ArmTelemetry,
    EventEntry,
    EventLevel,
    HandTelemetry,
    InputHealth,
    ServoTelemetry,
    SessionSnapshot,
)


def format_controls_legend(
    trigger_names: Sequence[str],
    *,
    pedal_keymap: Literal["default", "colleague"] = "default",
    use_colleague_keyboard: bool = False,
    pico_calibrate_heading: bool = False,
    compact: bool = False,
) -> str:
    """Build a concise legend matching the active trigger and pedal keymap config."""
    parts: list[str] = []
    if "usb_pedal" in trigger_names:
        if pedal_keymap == "colleague":
            parts.append(
                "Pedal: A=L B=Hold C/Q=R Spc=H L=Rec"
                if compact
                else "Pedals: A=L-arm B=hold C/Q=R-arm Space=hands L=rec"
            )
        else:
            parts.append(
                "Pedal: A/Spc=Clutch B=Rec C=Ok D=Disc"
                if compact
                else "Pedals: A/Space=clutch B=start C=ok D=disc"
            )
    pico_items: list[str] = []
    if pico_calibrate_heading:
        pico_items.append("A/B=Head" if compact else "A=cal-head B=recal")
    if "pico" in trigger_names:
        pico_items.append("X=Rec Y=Disc" if compact else "X=rec Y=disc")
    if pico_items:
        prefix = "Pico:" if compact else "PICO:"
        parts.append(f"{prefix} {' '.join(pico_items)}")
    if "keyboard" in trigger_names:
        if pedal_keymap == "colleague" or use_colleague_keyboard:
            parts.append(
                "Key: 1=L 2=R h=H r=Rec f=recover g=teach x=reconnect q=Quit"
                if compact
                else "Keys: 1=L-arm 2=R-arm c=both h=hands r=rec f=recover g=teach x=reconnect q=quit"
            )
        else:
            parts.append(
                "Key: c=Clutch s=Rec e=Ok d=Disc f=recover g=teach x=reconnect q=Quit"
                if compact
                else "Keys: c=clutch s=start e=ok d=disc f=recover g=teach x=reconnect q=quit"
            )
    if not parts:
        return "No triggers active | Ctrl+C=quit"
    return " | ".join(parts)


def _format_duration_mmss(elapsed_s: float | None) -> str:
    if elapsed_s is None or elapsed_s < 0.0:
        return "00:00"
    total_s = int(elapsed_s)
    mins, secs = divmod(total_s, 60)
    return f"{mins:02d}:{secs:02d}"


def _format_phase_badge(phase: str) -> Text:
    if phase == "running":
        return Text(" RUNNING ", style="bold black on green")
    if phase == "connecting":
        return Text(" CONNECTING ", style="bold black on yellow")
    if phase == "paused":
        return Text(" PAUSED ", style="bold black on yellow")
    if phase == "stopped":
        return Text(" STOPPED ", style="bold white on red")
    return Text(f" {phase.upper()} ", style="bold white on bright_black")


def _format_connection_pill(connection_state: str) -> Text:
    if connection_state == "connected":
        return Text(" CONNECTED ", style="bold black on green")
    if connection_state == "connecting":
        return Text(" CONNECTING ", style="bold black on yellow")
    if connection_state == "reconnecting":
        return Text(" RECONNECTING ", style="bold white on red")
    return Text(" DISCONNECTED ", style="bold white on bright_black")


def _format_arm_state(
    state: str, *, free_drive: bool = False, compact: bool = False
) -> Text:
    if free_drive:
        return Text("TEACH", style="bold magenta")
    styles = {
        "engaged": "bold green",
        "aligning": "bold cyan",
        "clutched": "yellow",
        "paused": "bold red",
        "idle": "dim",
    }
    labels = {
        "engaged": "ENGAGED",
        "aligning": "ALIGN" if compact else "ALIGNING",
        "clutched": "CLUTCH" if compact else "CLUTCHED",
        "paused": "PAUSED",
        "idle": "IDLE",
    }
    return Text(labels.get(state, state.upper()), style=styles.get(state, "white"))


def _format_hand_state(hand: HandTelemetry, *, compact: bool = False) -> Text:
    if hand.active:
        return Text("ACTIVE", style="bold green")
    if hand.clutched:
        return Text("CLUTCH" if compact else "CLUTCHED", style="yellow")
    return Text("IDLE", style="dim")


def _format_input_health(health: InputHealth | None, *, compact: bool) -> Text:
    if health is None:
        return Text("-", style="dim")
    txt = Text()
    if health.stale:
        if health.sample_age_s is None:
            txt.append("NONE" if compact else "NO DATA", style="bold red")
        elif compact:
            txt.append("STALE", style="bold red")
        else:
            txt.append(f"STALE {health.sample_age_s * 1000.0:.0f}ms", style="bold red")
    else:
        age_ms = (health.sample_age_s or 0.0) * 1000.0
        unit = "m" if compact else "ms"
        txt.append(f"{health.hz:.0f}Hz", style="green")
        txt.append(f" {age_ms:.0f}{unit}", style="dim")
    if health.error_count > 0:
        txt.append(f" e{health.error_count}", style="bold red")
    if health.glitch_count > 0:
        txt.append(f" j{health.glitch_count}", style="yellow")
    if health.dropped_count > 0:
        txt.append(f" d{health.dropped_count}", style="yellow")
    return txt


def _format_arm_flags(arm: ArmTelemetry, *, compact: bool) -> Text:
    txt = Text()
    parts: list[tuple[str, str]] = []
    if arm.state == "aligning" and arm.align_error_rad is not None:
        parts.append((f"a={arm.align_error_rad:.2f}", "cyan"))
    elif arm.max_delta_rad is not None:
        parts.append((f"Δ{arm.max_delta_rad:.2f}", "white"))
    if arm.clamped_limits:
        parts.append(("LIM", "bold red"))
    if arm.slew_clamped:
        parts.append(("VEL", "bold yellow"))
    if arm.delta_clamped:
        parts.append(("ΔM" if compact else "ΔMAX", "bold magenta"))
    if not parts:
        return Text("-", style="dim")
    for idx, (label, style) in enumerate(parts):
        if idx > 0:
            txt.append(" ")
        txt.append(label, style=style)
    return txt


def _build_header(snapshot: SessionSnapshot, *, compact: bool) -> Panel:
    line1 = Text(no_wrap=True, overflow="ellipsis")
    if snapshot.phase == "connecting":
        line1.append_text(_format_connection_pill(snapshot.connection_state))
    else:
        line1.append_text(_format_phase_badge(snapshot.phase))
        line1.append(" ")
        line1.append_text(_format_connection_pill(snapshot.connection_state))
    if snapshot.free_drive_active:
        line1.append(" ")
        line1.append(" TEACH ", style="bold white on magenta")
    if snapshot.pending_action:
        label = snapshot.pending_action.rstrip(".")
        line1.append(" ")
        line1.append(f" {label}... ", style="bold black on cyan")
    line1.append(" ")
    line1.append(snapshot.profile, style="bold white")
    line1.append(" @ ", style="dim")
    line1.append(snapshot.target, style="cyan")
    line1.append(
        f"  L={snapshot.lease_epoch}" if compact else f"  lease={snapshot.lease_epoch}",
        style="dim",
    )
    if snapshot.trace_id:
        trace_label = (
            snapshot.trace_id[-12:]
            if compact and len(snapshot.trace_id) > 12
            else snapshot.trace_id
        )
        line1.append(f"  tr={trace_label}", style="dim")

    loop = snapshot.loop
    line2 = Text(no_wrap=True, overflow="ellipsis")
    hz_style = (
        "green" if loop.actual_hz >= 0.85 * loop.rate_hz or loop.ticks < 2 else "yellow"
    )
    if compact:
        line2.append(f"{loop.actual_hz:.1f}/{loop.rate_hz:.0f}Hz", style=hz_style)
        line2.append(f" {loop.step_ms_avg:.1f}/{loop.step_ms_max:.1f}ms", style="white")
        ovr_style = "bold red" if loop.overrun_count > 0 else "dim"
        line2.append(f" ovr:{loop.overrun_count}", style=ovr_style)
        line2.append(f" tx:{loop.commands_sent} ", style="dim")
    else:
        line2.append("Loop ", style="bold")
        line2.append(f"{loop.actual_hz:.1f}/{loop.rate_hz:.0f}Hz", style=hz_style)
        line2.append(
            f"  step {loop.step_ms_avg:.2f}/{loop.step_ms_max:.2f}ms", style="white"
        )
        ovr_style = "bold red" if loop.overrun_count > 0 else "dim"
        line2.append(f"  ovr:{loop.overrun_count}", style=ovr_style)
        line2.append(f"  tx:{loop.commands_sent}   ", style="dim")

    if snapshot.recording_active:
        rec_id = snapshot.recording_run_id or "active"
        dur = _format_duration_mmss(snapshot.recording_elapsed_s)
        line2.append(f" ● REC {rec_id} {dur} ", style="bold white on red")
    else:
        line2.append(" IDLE ", style="bold white on bright_black")
    line2.append(
        f" ep {snapshot.episodes_completed}/{snapshot.episodes_discarded}",
        style="dim",
    )

    if snapshot.recording_active or snapshot.connection_state == "reconnecting":
        border = "red"
    elif snapshot.free_drive_active:
        border = "magenta"
    elif snapshot.connection_state == "connecting":
        border = "yellow"
    else:
        border = "cyan"
    return Panel(
        Group(line1, line2),
        border_style=border,
        padding=(0, 1),
    )


def _build_arms_panel(snapshot: SessionSnapshot, *, compact: bool) -> Panel:
    table = Table(
        expand=True,
        box=None,
        pad_edge=False,
        collapse_padding=True,
        padding=(0, 1),
        show_header=True,
    )
    table.add_column("", style="bold", no_wrap=True, width=1)
    table.add_column("State", no_wrap=True, min_width=7)
    if not compact:
        table.add_column("Mode", style="dim", no_wrap=True)
    table.add_column("Input", no_wrap=True)
    table.add_column("Δq/Flags" if compact else "Δq / Flags", no_wrap=True)

    mode_short = {"relative": "rel", "absolute": "abs", "incremental": "se3"}
    arm_modes: set[str] = set()
    if not snapshot.arms:
        if compact:
            table.add_row("-", Text("NONE", style="dim"), "-", "-")
        else:
            table.add_row("-", Text("NONE", style="dim"), "-", "-", "-")
    else:
        for side in ("left", "right"):
            arm = snapshot.arms.get(side)
            if arm is None:
                continue
            mode_label = mode_short.get(arm.mapping_mode, arm.mapping_mode[:3])
            arm_modes.add(mode_label)
            if compact:
                table.add_row(
                    side[0].upper(),
                    _format_arm_state(
                        arm.state, free_drive=arm.free_drive, compact=True
                    ),
                    _format_input_health(arm.input_health, compact=True),
                    _format_arm_flags(arm, compact=True),
                )
            else:
                table.add_row(
                    side[0].upper(),
                    _format_arm_state(
                        arm.state, free_drive=arm.free_drive, compact=False
                    ),
                    mode_label,
                    _format_input_health(arm.input_health, compact=False),
                    _format_arm_flags(arm, compact=False),
                )

    body_items: list[RenderableType] = [table]
    joint_lines: list[Text] = []
    for side in ("left", "right"):
        arm = snapshot.arms.get(side)
        if arm is None or not arm.target_joints:
            continue
        fmt = "{:.1f}" if compact else "{:+.2f}"
        vals = " ".join(fmt.format(q) for q in arm.target_joints)
        jline = Text(no_wrap=True, overflow="ellipsis")
        jline.append(f"{side[0].upper()}q:", style="bold cyan")
        jline.append(f"[{vals}]", style="dim")
        joint_lines.append(jline)

    if joint_lines:
        body_items.append(Rule(style="dim"))
        body_items.extend(joint_lines)

    title = (
        f"Arms ({'/'.join(sorted(arm_modes))}) & Input"
        if compact and arm_modes
        else "Arms & Input"
    )
    return Panel(
        Group(*body_items),
        title=title,
        title_align="left",
        border_style="blue",
        padding=(0, 1),
    )


def _build_connection_block(
    snapshot: SessionSnapshot, *, compact: bool
) -> RenderableType:
    lines: list[RenderableType] = []

    status_line = Text(no_wrap=True, overflow="ellipsis")
    if snapshot.connection_state == "connecting":
        status_line.append("CONNECTING", style="bold yellow")
        status_line.append("  ", style="dim")
        status_line.append(snapshot.target, style="cyan")
    elif snapshot.connection_state == "reconnecting":
        status_line.append("RECONNECTING", style="bold red")
        if snapshot.next_retry_s is not None:
            status_line.append(
                f" (retry in {snapshot.next_retry_s:.1f}s)", style="yellow"
            )
    else:
        status_line.append("DISCONNECTED", style="bold dim")
        status_line.append("  ", style="dim")
        status_line.append(snapshot.target, style="cyan")
    lines.append(status_line)

    if snapshot.connection_state == "reconnecting":
        target_line = Text(no_wrap=True, overflow="ellipsis")
        target_line.append("Target: ", style="dim")
        target_line.append(snapshot.target, style="cyan")
        lines.append(target_line)

    if snapshot.connection_error:
        err_line = Text(no_wrap=True, overflow="ellipsis")
        err_line.append("Err: ", style="bold red")
        err_line.append(snapshot.connection_error, style="red")
        lines.append(err_line)

    hint = Text(
        "Press x to retry now, q to quit",
        style="bold cyan" if not compact else "cyan",
        no_wrap=True,
        overflow="ellipsis",
    )
    lines.append(hint)
    return Group(*lines)


def _build_servo_block(
    servo: ServoTelemetry | None, *, compact: bool
) -> RenderableType:
    if servo is None:
        return Text("Servo RPC: inactive", style="dim")

    line1 = Text(no_wrap=True, overflow="ellipsis")
    line1.append("Servo ", style="bold")
    line1.append(f"{servo.frames_sent}  " if compact else f"sent:{servo.frames_sent}  ")
    line1.append(f"ok:{servo.accepted_count}", style="green")
    line1.append("  ")
    rej_style = "bold red" if servo.rejected_count > 0 else "dim"
    line1.append(f"rej:{servo.rejected_count}", style=rej_style)

    line2 = Text(no_wrap=True, overflow="ellipsis")
    if compact:
        line2.append("RTT ", style="bold")
        line2.append(
            f"{servo.avg_rtt_ms:.1f}/{servo.p99_rtt_ms:.1f}/{servo.max_rtt_ms:.1f}ms"
        )
        line2.append(f" g:{servo.max_gap_ms:.0f}m", style="dim")
    else:
        line2.append("RTT   ", style="bold")
        line2.append(
            f"{servo.avg_rtt_ms:.1f} / p99:{servo.p99_rtt_ms:.1f} / max:{servo.max_rtt_ms:.1f}ms"
        )
        line2.append(f"  gap:{servo.max_gap_ms:.1f}ms", style="dim")

    lines: list[RenderableType] = [line1, line2]
    if servo.last_error_code or servo.observe_errors > 0 or servo.send_errors > 0:
        err_line = Text(no_wrap=True, overflow="ellipsis")
        err_line.append("Err   " if not compact else "Err ", style="bold red")
        details: list[str] = []
        if servo.last_error_code:
            details.append(f"last={servo.last_error_code}")
        if servo.observe_errors > 0:
            details.append(f"obs={servo.observe_errors}")
        if servo.send_errors > 0:
            details.append(f"send={servo.send_errors}")
        err_line.append(" ".join(details), style="red")
        lines.append(err_line)

    return Group(*lines)


def _build_hands_and_servo_panel(snapshot: SessionSnapshot, *, compact: bool) -> Panel:
    table = Table(
        expand=True,
        box=None,
        pad_edge=False,
        collapse_padding=True,
        padding=(0, 1),
        show_header=True,
    )
    table.add_column("", style="bold", no_wrap=True, width=1)
    table.add_column("State", no_wrap=True, min_width=6)
    table.add_column("Input", no_wrap=True)
    if not compact:
        table.add_column("Retarget", style="dim", no_wrap=True)
    table.add_column("Rad", no_wrap=True)

    retargeters: set[str] = set()
    if not snapshot.hands:
        if compact:
            table.add_row("-", Text("NONE", style="dim"), "-", "-")
        else:
            table.add_row("-", Text("NONE", style="dim"), "-", "-", "-")
    else:
        for side in ("left", "right"):
            hand = snapshot.hands.get(side)
            if hand is None:
                continue
            retargeters.add(hand.retargeter)
            ret_label = hand.retargeter
            if hand.retarget_drops > 0:
                ret_label = f"{ret_label}(-{hand.retarget_drops})"
            if hand.min_rad is not None and hand.max_rad is not None:
                range_str = (
                    f"[{hand.min_rad:.1f},{hand.max_rad:.1f}]"
                    if compact
                    else f"[{hand.min_rad:.2f},{hand.max_rad:.2f}]"
                )
                range_txt = Text(range_str, style="white")
            else:
                range_txt = Text("-", style="dim")

            if compact:
                table.add_row(
                    side[0].upper(),
                    _format_hand_state(hand, compact=True),
                    _format_input_health(hand.input_health, compact=True),
                    range_txt,
                )
            else:
                table.add_row(
                    side[0].upper(),
                    _format_hand_state(hand, compact=False),
                    _format_input_health(hand.input_health, compact=False),
                    ret_label,
                    range_txt,
                )

    hand_mode = "indep" if snapshot.hands_independent else "coupled"
    if compact and retargeters:
        ret_summary = "/".join(sorted(retargeters))
        title = f"Hands ({ret_summary}) & Servo"
    else:
        title = f"Hands ({hand_mode}) & Servo RPC"
    servo_or_conn = (
        _build_connection_block(snapshot, compact=compact)
        if snapshot.connection_state != "connected"
        else _build_servo_block(snapshot.servo, compact=compact)
    )
    return Panel(
        Group(
            table,
            Rule(style="dim"),
            servo_or_conn,
        ),
        title=title,
        title_align="left",
        border_style="magenta",
        padding=(0, 1),
    )


def _merge_events(
    session_events: Sequence[EventEntry],
    log_events: Sequence[EventEntry],
    *,
    max_items: int,
) -> list[EventEntry]:
    combined = [*session_events, *log_events]
    combined.sort(key=lambda e: e.timestamp_s)
    deduped: list[EventEntry] = []
    for ev in combined:
        if (
            deduped
            and deduped[-1].message == ev.message
            and abs(deduped[-1].timestamp_s - ev.timestamp_s) < 0.05
        ):
            continue
        deduped.append(ev)
    return deduped[-max_items:] if max_items > 0 else []


def _build_events_panel(
    snapshot: SessionSnapshot,
    log_events: Sequence[EventEntry],
    *,
    max_lines: int,
) -> Panel:
    recent = _merge_events(snapshot.events, log_events, max_items=max_lines)
    if not recent:
        content: RenderableType = Text("No events yet", style="dim")
    else:
        level_styles = {
            "INFO": "cyan",
            "WARN": "bold yellow",
            "ERROR": "bold red",
        }
        lines: list[Text] = []
        for ev in recent:
            ts = datetime.fromtimestamp(ev.timestamp_s).strftime("%H:%M:%S")
            line = Text(no_wrap=True, overflow="ellipsis")
            line.append(f"{ts} ", style="dim")
            line.append(f"{ev.level:<5} ", style=level_styles.get(ev.level, "white"))
            if ev.source:
                line.append(f"{ev.source}: ", style="bold dim")
            line.append(
                ev.message,
                style="white"
                if ev.level == "INFO"
                else level_styles.get(ev.level, "white"),
            )
            lines.append(line)
        content = Group(*lines)

    return Panel(
        content,
        title="Events & Warnings",
        title_align="left",
        border_style="bright_black",
        padding=(0, 1),
    )


def _build_footer(controls_legend: str) -> Panel:
    legend = controls_legend or "Ctrl+C=quit"
    return Panel(
        Text(legend, style="bold white"),
        title="Controls",
        title_align="left",
        border_style="bright_blue",
        padding=(0, 1),
    )


def render_dashboard(
    snapshot: SessionSnapshot,
    *,
    controls_legend: str = "",
    compact_controls_legend: str | None = None,
    log_events: Sequence[EventEntry] = (),
    width: int = 100,
    height: int = 30,
) -> Layout:
    """Render the full teleop dashboard Layout adapted to terminal dimensions."""
    compact = width < 92
    footer_text = (
        compact_controls_legend
        if compact and compact_controls_legend is not None
        else controls_legend
    )
    inner_width = max(1, width - 4)
    effective_footer = footer_text or "Ctrl+C=quit"
    footer_lines = 2 if len(effective_footer) > inner_width else 1
    footer_size = footer_lines + 2
    events_size = 9 if height >= 30 else (7 if height >= 27 else 5)
    max_event_lines = max(2, events_size - 2)

    root = Layout(name="root")
    root.split_column(
        Layout(_build_header(snapshot, compact=compact), name="header", size=4),
        Layout(name="body", ratio=1, minimum_size=8),
        Layout(
            _build_events_panel(snapshot, log_events, max_lines=max_event_lines),
            name="events",
            size=events_size,
        ),
        Layout(_build_footer(footer_text), name="footer", size=footer_size),
    )
    root["body"].split_row(
        Layout(_build_arms_panel(snapshot, compact=compact), name="arms", ratio=1),
        Layout(
            _build_hands_and_servo_panel(snapshot, compact=compact),
            name="right",
            ratio=1,
        ),
    )
    return root


class _TuiLogHandler(logging.Handler):
    """Thread-safe bounded logging handler forwarding records into the TUI events panel."""

    def __init__(self, maxlen: int = 40) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._records: deque[EventEntry] = deque(maxlen=maxlen)

    def emit(self, record: logging.LogRecord) -> None:
        level: EventLevel
        if record.levelno >= logging.ERROR:
            level = "ERROR"
        elif record.levelno >= logging.WARNING:
            level = "WARN"
        else:
            level = "INFO"
        source = record.name.removeprefix("stator_teleop.")
        if source == "stator_teleop":
            source = "teleop"
        entry = EventEntry(
            timestamp_s=float(record.created),
            level=level,
            source=source,
            message=record.getMessage(),
        )
        with self._lock:
            self._records.append(entry)

    def snapshot(self) -> tuple[EventEntry, ...]:
        with self._lock:
            return tuple(self._records)


class TeleopTui:
    """Lightweight 10 Hz Rich Live TUI context manager for a TeleopSession."""

    def __init__(
        self,
        session: Any,
        *,
        controls_legend: str = "",
        compact_controls_legend: str | None = None,
        refresh_hz: float = 10.0,
        console: Console | None = None,
        logger_name: str = "stator_teleop",
        screen: bool = True,
    ) -> None:
        if refresh_hz <= 0.0:
            raise ValueError("refresh_hz must be > 0")
        self._session = session
        self._controls_legend = controls_legend
        self._compact_controls_legend = compact_controls_legend
        self._refresh_interval_s = 1.0 / float(refresh_hz)
        self._console = console if console is not None else Console(stderr=True)
        self._logger_name = logger_name
        self._screen = bool(screen)

        self._log_handler = _TuiLogHandler(maxlen=40)
        self._saved_handlers: list[logging.Handler] = []
        self._saved_propagate: bool = True
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._live: Live | None = None

    def _render_once(self) -> Layout:
        snap = self._session.snapshot()
        size = self._console.size
        return render_dashboard(
            snap,
            controls_legend=self._controls_legend,
            compact_controls_legend=self._compact_controls_legend,
            log_events=self._log_handler.snapshot(),
            width=size.width,
            height=size.height,
        )

    def _loop(self) -> None:
        while not self._stop_event.wait(self._refresh_interval_s):
            live = self._live
            if live is None:
                break
            try:
                live.update(self._render_once(), refresh=True)
            except Exception:
                pass

    def __enter__(self) -> TeleopTui:
        pkg_logger = logging.getLogger(self._logger_name)
        self._saved_handlers = list(pkg_logger.handlers)
        self._saved_propagate = pkg_logger.propagate
        for handler in self._saved_handlers:
            pkg_logger.removeHandler(handler)
        pkg_logger.addHandler(self._log_handler)
        pkg_logger.propagate = False
        if pkg_logger.level == logging.NOTSET:
            pkg_logger.setLevel(logging.INFO)

        self._stop_event.clear()
        live = Live(
            self._render_once(),
            console=self._console,
            screen=self._screen,
            auto_refresh=False,
        )
        live.start()
        self._live = live

        thread = threading.Thread(
            target=self._loop,
            name="teleop-tui-render",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop_event.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)

        live = self._live
        self._live = None
        if live is not None:
            try:
                live.update(self._render_once(), refresh=True)
            except Exception:
                pass
            live.stop()

        pkg_logger = logging.getLogger(self._logger_name)
        pkg_logger.removeHandler(self._log_handler)
        for handler in self._saved_handlers:
            pkg_logger.addHandler(handler)
        pkg_logger.propagate = self._saved_propagate
        self._saved_handlers = []
