from __future__ import annotations

import importlib
import io
import json
import logging
import sys
import time
from typing import Any

import pytest
from rich.console import Console

from stator_teleop.cli import (
    TeleopTui,
    build_parser,
    format_controls_legend,
    main,
    render_dashboard,
)
from stator_teleop.core import (
    FRANKA_WUJI_PROFILE,
    ArmTelemetry,
    EventEntry,
    HandTelemetry,
    InputHealth,
    LoopTelemetry,
    Pose,
    RobotStateSnapshot,
    ServoTelemetry,
    SessionConfig,
    SessionSnapshot,
    TeleopCommand,
)
from stator_teleop.inputs.pico import PicoArmInput, PicoTriggerSource
from stator_teleop.inputs.triggers import KeyboardTriggerSource
from stator_teleop.session import TeleopSession

cli_main_module = importlib.import_module("stator_teleop.cli.main")


def _sample_snapshot(
    *,
    recording: bool = True,
    stale_right: bool = False,
    with_servo: bool = True,
) -> SessionSnapshot:
    now = 1_700_000_100.0
    return SessionSnapshot(
        profile="franka-wuji",
        target="192.168.1.20:50051",
        phase="running",
        trace_id="teleop-a1b2c3d4e5f6",
        lease_epoch=4,
        recording_active=recording,
        recording_run_id="car_ep_007" if recording else None,
        recording_elapsed_s=73.4 if recording else None,
        episodes_started=4,
        episodes_completed=3,
        episodes_discarded=1,
        hands_clutched=False,
        hands_independent=True,
        loop=LoopTelemetry(
            rate_hz=60.0,
            actual_hz=59.8,
            ticks=4320,
            commands_sent=4300,
            step_ms_avg=1.42,
            step_ms_max=4.85,
            overrun_count=1,
        ),
        arms={
            "left": ArmTelemetry(
                side="left",
                state="engaged",
                control_space="joint",
                mapping_mode="relative",
                align_error_rad=0.0,
                max_delta_rad=0.14,
                clamped_limits=True,
                slew_clamped=True,
                delta_clamped=True,
                target_joints=(-1.57, -0.80, 1.80, -3.00, 1.40, 1.50, -2.10),
                input_health=InputHealth(
                    device="gello",
                    side="left",
                    alive=True,
                    hz=125.0,
                    sample_age_s=0.004,
                    stale=False,
                    read_count=9000,
                    error_count=0,
                    glitch_count=1,
                ),
            ),
            "right": ArmTelemetry(
                side="right",
                state="aligning" if stale_right else "clutched",
                control_space="joint",
                mapping_mode="relative",
                align_error_rad=0.31 if stale_right else None,
                max_delta_rad=None,
                clamped_limits=False,
                slew_clamped=False,
                delta_clamped=False,
                target_joints=(),
                input_health=InputHealth(
                    device="gello",
                    side="right",
                    alive=True,
                    hz=0.0 if stale_right else 124.0,
                    sample_age_s=0.52 if stale_right else 0.005,
                    stale=stale_right,
                    read_count=8950,
                    error_count=2 if stale_right else 0,
                    glitch_count=0,
                ),
            ),
        },
        hands={
            "left": HandTelemetry(
                side="left",
                clutched=False,
                active=True,
                retargeter="wuji_manus",
                dof=20,
                min_rad=-0.12,
                max_rad=1.28,
                retarget_drops=1,
                input_health=InputHealth(
                    device="manus",
                    side="left",
                    alive=True,
                    hz=90.0,
                    sample_age_s=0.009,
                    stale=False,
                    read_count=6500,
                    error_count=0,
                    dropped_count=2,
                ),
            ),
            "right": HandTelemetry(
                side="right",
                clutched=True,
                active=False,
                retargeter="wuji_manus",
                dof=20,
                min_rad=None,
                max_rad=None,
                retarget_drops=0,
                input_health=InputHealth(
                    device="manus",
                    side="right",
                    alive=False,
                    hz=0.0,
                    sample_age_s=None,
                    stale=True,
                    read_count=0,
                    error_count=0,
                    dropped_count=0,
                ),
            ),
        },
        servo=(
            ServoTelemetry(
                frames_sent=4300,
                accepted_count=4298,
                rejected_count=2,
                avg_rtt_ms=1.1,
                p99_rtt_ms=3.4,
                max_rtt_ms=7.2,
                last_rtt_ms=1.0,
                max_gap_ms=19.2,
                last_error_code="deadline_exceeded",
                observe_errors=1,
                send_errors=0,
            )
            if with_servo
            else None
        ),
        events=(
            EventEntry(now - 8.0, "INFO", "usb_pedal", "left_clutch_toggle"),
            EventEntry(now - 5.0, "INFO", "recorder", "Episode started: car_ep_007"),
            EventEntry(now - 2.0, "WARN", "gello", "Glitch jump rejected"),
        ),
    )


class TestRenderDashboard:
    @pytest.mark.parametrize(("width", "height"), [(100, 30), (80, 24)])
    def test_renders_all_panels_cleanly_at_standard_and_compact_sizes(
        self, width: int, height: int
    ) -> None:
        snap = _sample_snapshot(recording=True, stale_right=True, with_servo=True)
        legend = format_controls_legend(
            ["usb_pedal", "keyboard"],
            pedal_keymap="colleague",
            use_colleague_keyboard=True,
        )
        compact_legend = format_controls_legend(
            ["usb_pedal", "keyboard"],
            pedal_keymap="colleague",
            use_colleague_keyboard=True,
            compact=True,
        )
        log_events = (
            EventEntry(1_700_000_099.0, "ERROR", "sink", "Transient RPC timeout"),
        )

        console = Console(file=io.StringIO(), record=True, width=width, height=height)
        layout = render_dashboard(
            snap,
            controls_legend=legend,
            compact_controls_legend=compact_legend,
            log_events=log_events,
            width=width,
            height=height,
        )
        console.print(layout)
        text = console.export_text()

        # Header
        assert "RUNNING" in text
        assert "franka-wuji" in text
        assert "192.168.1.20:50051" in text
        assert "59.8/60Hz" in text
        assert "REC car_ep_007 01:13" in text
        assert "ep 3/1" in text

        # Arms & Input
        assert "Arms" in text
        assert "ENGAGED" in text
        assert "125Hz" in text
        assert "LIM" in text
        assert "VEL" in text
        assert "STALE" in text

        # Hands & Servo RPC
        assert "Hands" in text
        assert "ACTIVE" in text
        assert "90Hz" in text
        assert "wuji_manus" in text
        assert "4300" in text
        assert "ok:4298" in text
        assert "rej:2" in text
        assert "deadline_exceeded" in text

        # Events & Warnings + Controls pinned footer
        assert "Events & Warnings" in text
        assert "Glitch jump rejected" in text
        assert "Transient RPC timeout" in text
        assert "Controls" in text
        if width >= 92:
            assert "Pedals: A=L-arm" in text
            assert "Keys: 1=L-arm" in text
        else:
            assert "Pedal: A=L" in text
            assert "Key: 1=L" in text

    def test_renders_idle_empty_snapshot_without_servo_or_events(self) -> None:
        snap = SessionSnapshot(
            profile="tianji-sharpa",
            target="localhost:50051",
            phase="idle",
            trace_id="",
            lease_epoch=0,
            recording_active=False,
            recording_run_id=None,
            recording_elapsed_s=None,
            episodes_started=0,
            episodes_completed=0,
            episodes_discarded=0,
            hands_clutched=True,
            hands_independent=False,
            loop=LoopTelemetry(
                rate_hz=60.0,
                actual_hz=0.0,
                ticks=0,
                commands_sent=0,
                step_ms_avg=0.0,
                step_ms_max=0.0,
                overrun_count=0,
            ),
            arms={},
            hands={},
            servo=None,
            events=(),
        )
        console = Console(file=io.StringIO(), record=True, width=100, height=30)
        console.print(render_dashboard(snap, width=100, height=30))
        text = console.export_text()

        assert "IDLE" in text
        assert "Servo RPC: inactive" in text
        assert "No events yet" in text
        assert "Ctrl+C=quit" in text


class _TuiFakeSink:
    def connect(self) -> None:
        pass

    def check_capabilities(self, *_: Any, **__: Any) -> dict[str, Any]:
        return {"ok": True}

    def acquire_lease(self, **_: Any) -> int:
        return 1

    def release_lease(self) -> None:
        pass

    def observe(self, arm_groups: Any, hand_groups: Any) -> RobotStateSnapshot:
        return RobotStateSnapshot(
            arm_poses={
                g: Pose("torso", 0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 1.0) for g in arm_groups
            },
            arm_joints={g: (0.0,) * 7 for g in arm_groups},
            hand_positions={},
            stamp_s=1.0,
        )

    def start_servo(self, *_: Any, **__: Any) -> None:
        pass

    def send_servo(self, _cmd: TeleopCommand) -> None:
        pass

    def stop(self, *_: Any, **__: Any) -> None:
        pass

    def start_recording(self, **_: Any) -> dict[str, Any]:
        return {"run_id": "run_001"}

    def mark_recording(self, *_: Any, **__: Any) -> dict[str, Any]:
        return {"ok": True}

    def stop_recording(self, **_: Any) -> dict[str, Any]:
        return {"ok": True}

    def close(self) -> None:
        pass


class TestTeleopTuiContextManager:
    def test_captures_logs_and_restores_logger_handlers_on_exit(self) -> None:
        logger_name = "stator_teleop.test_tui_capture"
        test_logger = logging.getLogger(logger_name)
        orig_handler = logging.NullHandler()
        test_logger.handlers = [orig_handler]
        test_logger.propagate = True

        session = TeleopSession(
            FRANKA_WUJI_PROFILE,
            SessionConfig(target="localhost:50051", rate_hz=60.0),
            _TuiFakeSink(),
        )
        console = Console(file=io.StringIO(), record=True, width=100, height=30)

        with TeleopTui(
            session,
            controls_legend="Keys: q=quit",
            refresh_hz=20.0,
            console=console,
            logger_name=logger_name,
            screen=False,
        ) as tui:
            assert orig_handler not in test_logger.handlers
            assert test_logger.propagate is False
            test_logger.warning("sample warning inside tui")
            time.sleep(0.08)
            captured = tui._log_handler.snapshot()
            assert any("sample warning inside tui" in ev.message for ev in captured)

        assert test_logger.handlers == [orig_handler]
        assert test_logger.propagate is True
        output = console.export_text()
        assert "sample warning inside tui" in output
        assert "Keys: q=quit" in output

    def test_rejects_non_positive_refresh_hz(self) -> None:
        session = TeleopSession(
            FRANKA_WUJI_PROFILE,
            SessionConfig(),
            _TuiFakeSink(),
        )
        with pytest.raises(ValueError, match="refresh_hz"):
            TeleopTui(session, refresh_hz=0.0)


class TestKeyboardTriggerEcho:
    def test_echo_false_disables_termios_echo_and_restores_on_close(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        echo_flag = 0x0008
        tcsadrain = 1
        current_attrs = [0, 0, 0, echo_flag | 0x0002, 0, 0, []]
        tcsetattr_calls: list[tuple[int, int, list[Any]]] = []
        setcbreak_calls: list[int] = []

        class _FakeTermios:
            ECHO = echo_flag
            TCSADRAIN = tcsadrain

            @staticmethod
            def tcgetattr(_fd: int) -> list[Any]:
                return list(current_attrs)

            @staticmethod
            def tcsetattr(fd: int, when: int, attrs: list[Any]) -> None:
                tcsetattr_calls.append((fd, when, list(attrs)))
                current_attrs[:] = list(attrs)

        class _FakeTty:
            @staticmethod
            def setcbreak(fd: int) -> None:
                setcbreak_calls.append(fd)

        class _FakeTtyStream:
            def isatty(self) -> bool:
                return True

            def fileno(self) -> int:
                return 9

        monkeypatch.setitem(sys.modules, "termios", _FakeTermios)
        monkeypatch.setitem(sys.modules, "tty", _FakeTty)

        src = KeyboardTriggerSource(stream=_FakeTtyStream(), echo=False)
        src.start()
        assert setcbreak_calls == [9]
        assert len(tcsetattr_calls) == 1
        assert (tcsetattr_calls[0][2][3] & echo_flag) == 0

        src.close()
        assert len(tcsetattr_calls) == 2
        assert (tcsetattr_calls[1][2][3] & echo_flag) == echo_flag

    def test_echo_true_leaves_termios_echo_intact(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        echo_flag = 0x0008
        tcsadrain = 1
        tcsetattr_calls: list[tuple[int, int, list[Any]]] = []

        class _FakeTermios:
            ECHO = echo_flag
            TCSADRAIN = tcsadrain

            @staticmethod
            def tcgetattr(_fd: int) -> list[Any]:
                return [0, 0, 0, echo_flag, 0, 0, []]

            @staticmethod
            def tcsetattr(fd: int, when: int, attrs: list[Any]) -> None:
                tcsetattr_calls.append((fd, when, list(attrs)))

        class _FakeTty:
            @staticmethod
            def setcbreak(_fd: int) -> None:
                pass

        class _FakeTtyStream:
            def isatty(self) -> bool:
                return True

            def fileno(self) -> int:
                return 7

        monkeypatch.setitem(sys.modules, "termios", _FakeTermios)
        monkeypatch.setitem(sys.modules, "tty", _FakeTty)

        src = KeyboardTriggerSource(stream=_FakeTtyStream(), echo=True)
        src.start()
        assert tcsetattr_calls == []
        src.close()
        assert len(tcsetattr_calls) == 1


class TestCliTuiFlags:
    def test_parser_supports_tui_and_no_tui_flags(self) -> None:
        parser = build_parser()
        assert parser.parse_args(["run"]).tui is None
        assert parser.parse_args(["run", "--tui"]).tui is True
        assert parser.parse_args(["run", "--no-tui"]).tui is False
        assert parser.parse_args(["run"]).pico_calibrate_heading is False
        parsed = parser.parse_args(
            [
                "run",
                "--profile",
                "tianji-wuji",
                "--arm-input",
                "pico",
                "--pico-calibrate-heading",
                "--trigger",
                "pico",
                "--trigger",
                "keyboard",
            ]
        )
        assert parsed.profile == "tianji-wuji"
        assert parsed.arm_input == "pico"
        assert parsed.pico_calibrate_heading is True
        assert parsed.trigger == ["pico", "keyboard"]

    def test_cli_wires_pico_heading_calibration_triggers_and_legend(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        captured: dict[str, Any] = {}

        class _CapturingSession:
            def __init__(
                self,
                profile: Any,
                config: SessionConfig,
                sink: Any,
                **kwargs: Any,
            ) -> None:
                captured["profile"] = profile
                captured["config"] = config
                captured["arm_input"] = kwargs.get("arm_input")
                captured["triggers"] = kwargs.get("triggers")

            def run(self, **kwargs: Any) -> Any:
                from stator_teleop.session.session import SessionStats

                return SessionStats(ticks=1)

        monkeypatch.setattr(cli_main_module, "TeleopSession", _CapturingSession)
        monkeypatch.setattr(
            cli_main_module, "StatorControlSink", lambda **_: _TuiFakeSink()
        )

        rc = main(
            [
                "run",
                "--profile",
                "tianji-wuji",
                "--arm-input",
                "pico",
                "--pico-calibrate-heading",
                "--trigger",
                "pico",
                "--trigger",
                "keyboard",
                "--no-tui",
                "--max-ticks",
                "1",
            ]
        )
        assert rc == 0
        capsys.readouterr()
        assert captured["profile"].name == "tianji-wuji"
        assert captured["config"].arm_mapping.one_euro.min_cutoff == pytest.approx(2.5)
        assert captured["config"].arm_mapping.one_euro.beta == pytest.approx(0.7)
        assert isinstance(captured["arm_input"], PicoArmInput)
        assert captured["arm_input"].heading_ready is False
        triggers = captured["triggers"]
        assert len(triggers) == 2
        assert isinstance(triggers[0], PicoTriggerSource)
        assert isinstance(triggers[1], KeyboardTriggerSource)

        rc_plain = main(
            [
                "run",
                "--profile",
                "tianji-wuji",
                "--arm-input",
                "pico",
                "--arm-filter-cutoff",
                "3.5",
                "--arm-filter-beta",
                "0.9",
                "--no-tui",
                "--max-ticks",
                "1",
            ]
        )
        assert rc_plain == 0
        capsys.readouterr()
        assert captured["config"].arm_mapping.one_euro.min_cutoff == pytest.approx(3.5)
        assert captured["config"].arm_mapping.one_euro.beta == pytest.approx(0.9)
        assert isinstance(captured["arm_input"], PicoArmInput)
        assert captured["arm_input"].heading_ready is True

        rc_syn = main(
            [
                "run",
                "--profile",
                "tianji-wuji",
                "--arm-input",
                "synthetic",
                "--no-tui",
                "--max-ticks",
                "1",
            ]
        )
        assert rc_syn == 0
        capsys.readouterr()
        assert captured["config"].arm_mapping.one_euro.min_cutoff == pytest.approx(1.0)
        assert captured["config"].arm_mapping.one_euro.beta == pytest.approx(0.5)

        rc_dev = main(["list-devices"])
        assert rc_dev == 0
        devices = json.loads(capsys.readouterr().out)
        assert "pico" in devices["arm_inputs"]
        assert "pico" in devices["trigger_sources"]

        legend = format_controls_legend(
            ["pico", "keyboard"], pico_calibrate_heading=True
        )
        assert "PICO: A=cal-head B=recal X=rec Y=disc" in legend
        compact = format_controls_legend(
            ["pico", "keyboard"], pico_calibrate_heading=True, compact=True
        )
        assert "Pico: A/B=Head X=Rec Y=Disc" in compact

    def test_cli_run_no_tui_skips_tui_and_outputs_json_stats(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        tui_entered: list[bool] = []

        class _BoomTui:
            def __init__(self, *_: Any, **__: Any) -> None:
                tui_entered.append(True)

            def __enter__(self) -> _BoomTui:
                return self

            def __exit__(self, *_: Any) -> None:
                pass

        monkeypatch.setattr(cli_main_module, "TeleopTui", _BoomTui)
        monkeypatch.setattr(
            cli_main_module, "StatorControlSink", lambda **_: _TuiFakeSink()
        )

        rc = main(
            [
                "run",
                "--profile",
                "franka-wuji",
                "--arm-input",
                "synthetic-joint",
                "--no-tui",
                "--max-ticks",
                "2",
                "--rate-hz",
                "200",
            ]
        )
        assert rc == 0
        assert tui_entered == []
        payload = json.loads(capsys.readouterr().out)
        assert payload["ticks"] == 2
        assert payload["trace_id"].startswith("teleop-")

    def test_cli_run_tui_enters_tui_and_disables_keyboard_echo(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        tui_calls: list[dict[str, Any]] = []
        created_triggers: list[Any] = []
        orig_build_triggers = cli_main_module._build_triggers

        def _spy_build_triggers(*args: Any, **kwargs: Any) -> Any:
            res = orig_build_triggers(*args, **kwargs)
            created_triggers.append((kwargs.get("keyboard_echo"), res))
            return res

        class _SpyTui:
            def __init__(self, session: Any, **kwargs: Any) -> None:
                self.entered = False
                self.exited = False
                tui_calls.append({"session": session, "kwargs": kwargs, "tui": self})

            def __enter__(self) -> _SpyTui:
                self.entered = True
                return self

            def __exit__(self, *_: Any) -> None:
                self.exited = True

        monkeypatch.setattr(cli_main_module, "TeleopTui", _SpyTui)
        monkeypatch.setattr(cli_main_module, "_build_triggers", _spy_build_triggers)
        monkeypatch.setattr(
            cli_main_module, "StatorControlSink", lambda **_: _TuiFakeSink()
        )
        monkeypatch.setattr(sys, "stdin", io.StringIO(""))

        rc = main(
            [
                "run",
                "--profile",
                "franka-wuji",
                "--arm-input",
                "synthetic-joint",
                "--trigger",
                "keyboard",
                "--tui",
                "--max-ticks",
                "2",
                "--rate-hz",
                "200",
            ]
        )
        assert rc == 0
        assert len(tui_calls) == 1
        assert tui_calls[0]["tui"].entered is True
        assert tui_calls[0]["tui"].exited is True
        assert "Keys:" in tui_calls[0]["kwargs"]["controls_legend"]
        assert created_triggers[0][0] is False
        assert isinstance(created_triggers[0][1][0], KeyboardTriggerSource)
        assert created_triggers[0][1][0]._echo is False

        payload = json.loads(capsys.readouterr().out)
        assert payload["ticks"] == 2
        assert payload["trace_id"].startswith("teleop-")

    @pytest.mark.parametrize(("width", "height"), [(100, 30), (80, 24)])
    def test_renders_connecting_reconnecting_teach_and_recovering_states(
        self, width: int, height: int
    ) -> None:
        from dataclasses import replace

        legend = format_controls_legend(
            ["usb_pedal", "keyboard"],
            pedal_keymap="colleague",
            use_colleague_keyboard=True,
        )
        compact_legend = format_controls_legend(
            ["usb_pedal", "keyboard"],
            pedal_keymap="colleague",
            use_colleague_keyboard=True,
            compact=True,
        )

        # 1. CONNECTING state with live GELLO & Manus diagnostics still visible
        base = _sample_snapshot(recording=False, stale_right=False, with_servo=False)
        connecting_snap = replace(
            base,
            phase="connecting",
            connection_state="connecting",
            connection_error=None,
            next_retry_s=None,
        )
        c1 = Console(file=io.StringIO(), record=True, width=width, height=height)
        c1.print(
            render_dashboard(
                connecting_snap,
                controls_legend=legend,
                compact_controls_legend=compact_legend,
                width=width,
                height=height,
            )
        )
        t1 = c1.export_text()
        assert "CONNECTING" in t1
        assert "125Hz" in t1
        assert "90Hz" in t1
        assert "Press x to retry now, q to quit" in t1
        assert "f=recover" in t1
        assert "g=teach" in t1
        assert "x=reconnect" in t1

        # 2. RECONNECTING state with error and countdown
        reconnecting_snap = replace(
            base,
            phase="connecting",
            connection_state="reconnecting",
            connection_error="StatorTransportError: Channel unavailable",
            next_retry_s=1.5,
        )
        c2 = Console(file=io.StringIO(), record=True, width=width, height=height)
        c2.print(
            render_dashboard(
                reconnecting_snap,
                controls_legend=legend,
                compact_controls_legend=compact_legend,
                width=width,
                height=height,
            )
        )
        t2 = c2.export_text()
        assert "RECONNECTING" in t2
        assert "retry in 1.5s" in t2
        assert "Press x to retry now, q to quit" in t2
        assert "125Hz" in t2

        # 3. TEACH mode + RECOVERING pending badge
        teach_arms = {
            side: replace(arm, state="clutched", free_drive=True)
            for side, arm in base.arms.items()
        }
        teach_snap = replace(
            base,
            phase="running",
            connection_state="connected",
            free_drive_active=True,
            pending_action="RECOVERING",
            arms=teach_arms,
        )
        c3 = Console(file=io.StringIO(), record=True, width=width, height=height)
        c3.print(
            render_dashboard(
                teach_snap,
                controls_legend=legend,
                compact_controls_legend=compact_legend,
                width=width,
                height=height,
            )
        )
        t3 = c3.export_text()
        assert "CONNECTED" in t3
        assert "TEACH" in t3
        assert "RECOVERING..." in t3

    def test_cli_run_tui_opens_immediately_when_server_offline_and_exits_cleanly_on_q(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from stator.core.errors import StatorTransportError

        class _OfflineSink(_TuiFakeSink):
            def connect(self) -> None:
                raise StatorTransportError("Connection refused")

        entered_phases: list[str] = []

        class _SpyTui:
            def __init__(self, session: Any, **_kwargs: Any) -> None:
                self._session = session

            def __enter__(self) -> _SpyTui:
                entered_phases.append(self._session.phase)
                return self

            def __exit__(self, *_: Any) -> None:
                pass

        monkeypatch.setattr(cli_main_module, "TeleopTui", _SpyTui)
        monkeypatch.setattr(
            cli_main_module, "StatorControlSink", lambda **_: _OfflineSink()
        )
        monkeypatch.setattr(sys, "stdin", io.StringIO("q"))

        rc = main(
            [
                "run",
                "--profile",
                "franka-wuji",
                "--arm-input",
                "synthetic-joint",
                "--trigger",
                "keyboard",
                "--tui",
                "--rate-hz",
                "100",
            ]
        )
        assert rc == 0
        assert len(entered_phases) == 1
        payload = json.loads(capsys.readouterr().out)
        assert payload["ticks"] >= 1
        assert payload["trace_id"].startswith("teleop-")
