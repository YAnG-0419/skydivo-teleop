"""Thin CLI entrypoint dispatching subcommands to cli/{cmd_inspect,cmd_run,cmd_calibrate}."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from stator_teleop.cli.cmd_calibrate import (
    GelloPreset,
    cmd_calibrate_gello,
    run_calibrate_gello,
)
from stator_teleop.cli.cmd_inspect import (
    cmd_check_station,
    cmd_list_devices,
    cmd_list_profiles,
)
from stator_teleop.cli.cmd_run import build_triggers as _build_triggers
from stator_teleop.cli.cmd_run import cmd_run
from stator_teleop.cli.parser import build_parser as _build_cli_parser
from stator_teleop.cli.tui import TeleopTui
from stator_teleop.session import TeleopSession
from stator_teleop.sink import StatorControlSink


def _cmd_check_station(args: argparse.Namespace) -> int:
    return cmd_check_station(args, sink_cls=StatorControlSink)


def _cmd_run(args: argparse.Namespace) -> int:
    return cmd_run(
        args,
        sink_cls=StatorControlSink,
        session_cls=TeleopSession,
        tui_cls=TeleopTui,
        build_triggers_fn=_build_triggers,
    )


def build_parser() -> argparse.ArgumentParser:
    return _build_cli_parser(
        handlers={
            "list-profiles": cmd_list_profiles,
            "list-devices": cmd_list_devices,
            "check-station": _cmd_check_station,
            "run": _cmd_run,
            "calibrate-gello": cmd_calibrate_gello,
        }
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


__all__ = [
    "GelloPreset",
    "StatorControlSink",
    "TeleopSession",
    "TeleopTui",
    "build_parser",
    "main",
    "run_calibrate_gello",
]


if __name__ == "__main__":
    raise SystemExit(main())
