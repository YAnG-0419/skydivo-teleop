"""Architectural boundary tests backing plumb.toml and pyproject.toml invariants."""

from __future__ import annotations

from pathlib import Path
import re
import tomllib
from typing import Any

from plumb import BUILTIN_RULE_FACTORIES, build_default_engine, load_config_into_engine
from plumb.testing import make_repo
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PLUMB_TOML = _REPO_ROOT / "plumb.toml"
_TELEOP_RULES_PATH = _REPO_ROOT / "tools" / "teleop_rules.py"
_PYPROJECT_TOML = _REPO_ROOT / "pyproject.toml"

_FORBIDDEN_ROS_PACKAGES: frozenset[str] = frozenset(
    {
        "rclpy",
        "ros2-control",
        "ros2cli",
        "rosbag2-py",
        "sensor-msgs",
        "geometry-msgs",
        "trajectory-msgs",
        "diagnostic-msgs",
        "std-msgs",
        "std-srvs",
        "tf2-ros",
        "controller-manager-msgs",
        "stator-interfaces",
    }
)

_FORBIDDEN_ML_PACKAGES: frozenset[str] = frozenset(
    {
        "torch",
        "torchvision",
        "jax",
        "flax",
        "tensorflow",
        "transformers",
        "diffusers",
        "ultralytics",
        "stator-oip",
        "stator-perception",
    }
)

_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def _normalize_dist_name(requirement: str) -> str:
    match = _REQ_NAME_RE.match(requirement)
    if match is None:
        raise ValueError(f"Unparseable PEP 508 requirement: {requirement!r}")
    return re.sub(r"[-_.]+", "-", match.group(1)).lower()


def _check_declared_dependencies(pyproject: dict[str, Any]) -> list[str]:
    project = pyproject.get("project", {})
    groups: list[tuple[str, list[str]]] = [
        ("dependencies", list(project.get("dependencies", ()))),
    ]
    for extra, reqs in project.get("optional-dependencies", {}).items():
        groups.append((f"optional-dependencies.{extra}", list(reqs)))

    violations: list[str] = []
    for section, reqs in groups:
        for req in reqs:
            dist = _normalize_dist_name(req)
            if dist in _FORBIDDEN_ROS_PACKAGES:
                violations.append(
                    f"{section}: forbidden ROS dependency {req!r}; ROS 2 / controller "
                    "dependencies belong in stator-workcell."
                )
            elif dist in _FORBIDDEN_ML_PACKAGES:
                violations.append(
                    f"{section}: forbidden ML/perception dependency {req!r}; ML and "
                    "perception dependencies belong in stator-agent / Plane 2."
                )
    return violations


def _run_repo_plumb_rules(tmp_path: Path, files: dict[str, str]) -> Any:
    plumb_text = _PLUMB_TOML.read_text(encoding="utf-8").replace(
        'plugins = ["tools/teleop_rules.py"]',
        f'plugins = ["{_TELEOP_RULES_PATH.as_posix()}"]',
    )
    repo_root = make_repo(
        tmp_path,
        {
            "plumb.toml": plumb_text,
            "justfile": "check:\n\t@true\n",
            **files,
        },
    )
    engine = build_default_engine()
    load_config_into_engine(engine, repo_root, rule_factories=BUILTIN_RULE_FACTORIES)
    return engine.run(repo_root, audit_rules=False)


def test_pyproject_declares_zero_ros_or_ml_dependencies() -> None:
    pyproject = tomllib.loads(_PYPROJECT_TOML.read_text(encoding="utf-8"))
    assert _check_declared_dependencies(pyproject) == []

    # Negative control: ensure ROS and ML dependencies are caught with clear ownership hints
    bad_pyproject = {
        "project": {
            "dependencies": ["ros2_control>=1.0"],
            "optional-dependencies": {"ml": ["torch>=2.4"]},
        }
    }
    violations = _check_declared_dependencies(bad_pyproject)
    assert len(violations) == 2
    assert any("stator-workcell" in v for v in violations)
    assert any("stator-agent" in v for v in violations)


@pytest.mark.parametrize(
    ("rel_path", "source", "expected_code"),
    [
        (
            "src/stator_teleop/inputs/bad_ros.py",
            "import ros2_control\n",
            "TELEOP001",
        ),
        (
            "src/stator_teleop/_version.py",
            "import rich\n__version__ = '0.0.0'\n",
            "TELEOP005",
        ),
        (
            "src/stator_teleop/core/bad_rel.py",
            "from ..cli.main import main\n",
            "TELEOP006",
        ),
        (
            "src/stator_teleop/core/bad_tc.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from ..cli.main import main\n",
            "TELEOP006",
        ),
        (
            "src/stator_teleop/mapping/bad_io.py",
            "import socket\n",
            "TELEOP007",
        ),
        (
            "src/stator_teleop/session/tick.py",
            "import stator_teleop.session.console\n",
            "TELEOP013",
        ),
        (
            "src/stator_teleop/session/bad_transport.py",
            "import stator.client\n",
            "TELEOP012",
        ),
        (
            "src/stator_teleop/cli/bad_grpc.py",
            "import grpc\n",
            "TELEOP012",
        ),
    ],
)
def test_plumb_rules_catch_boundary_violations(
    tmp_path: Path,
    rel_path: str,
    source: str,
    expected_code: str,
) -> None:
    result = _run_repo_plumb_rules(tmp_path, {rel_path: source})
    codes = {d.code for d in result.diagnostics}
    assert expected_code in codes, (
        f"Expected {expected_code} for {rel_path}, got {[d.format_text() for d in result.diagnostics]}"
    )


def test_plumb_teleop012_allows_stator_sink_transport(tmp_path: Path) -> None:
    result = _run_repo_plumb_rules(
        tmp_path,
        {
            "src/stator_teleop/sink/stator/transport.py": (
                "import grpc\nimport stator.client\n"
            )
        },
    )
    teleop012 = [d for d in result.diagnostics if d.code == "TELEOP012"]
    assert teleop012 == []


def test_plumb_teleop012_rejects_transport_outside_sink_stator(tmp_path: Path) -> None:
    result = _run_repo_plumb_rules(
        tmp_path,
        {
            "src/stator_teleop/sink/other_transport.py": (
                "import grpc\nimport stator.client\n"
            )
        },
    )
    teleop012 = [d for d in result.diagnostics if d.code == "TELEOP012"]
    assert len(teleop012) >= 2
