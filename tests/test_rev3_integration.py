"""End-to-end integration tests for stator-teleop against a real rev 3 StatorServer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import socket
import subprocess
import threading
import time
from typing import Any

import pytest

stator_server = pytest.importorskip("stator.server")

from stator.client import Fault, FaultId, RobotClient, StatorLeaseError  # noqa: E402
from stator.core.embodiment import (  # noqa: E402
    PROTOCOL_REVISION,
    EmbodimentSpec,
    JointSpec,
    MotionGroupSpec,
    RobotModel,
    SoftwareProvenance,
    StationIdentity,
)
from stator.core.geometry import Pose3D  # noqa: E402
from stator.core.tls import TlsConfig  # noqa: E402
from stator.server import (  # noqa: E402
    BackendGroupState,
    BackendObservation,
    ExecutionOutcome,
    PlannedMove,
    PlannedServo,
    StatorServer,
    StopOutcome,
)
from stator_teleop.cli import main as cli_main  # noqa: E402
from stator_teleop.core import (  # noqa: E402
    SHARPA_UNPREFIXED_JOINTS,
    TIANJI_SHARPA_PROFILE,
    ArmInputSample,
    ArmSide,
    HandInputSample,
    Pose,
    RecordingConfig,
    SessionConfig,
    TriggerEvent,
)
from stator_teleop.session import TeleopSession  # noqa: E402
from stator_teleop.sink import (  # noqa: E402
    DEFAULT_RUN_DIR_SIDECAR_FILENAME,
    SIDECAR_SCHEMA_VERSION,
    StatorControlSink,
)


class _TianjiSharpaTestBackend:
    """In-memory rev 3 RobotBackend matching TIANJI_SHARPA_PROFILE."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.servo_commands: list[PlannedServo] = []
        self.stops: list[tuple[str, tuple[str, ...] | None]] = []
        self._left_pose = Pose3D("torso", 0.35, 0.25, 0.45, 0.0, 0.0, 0.0, 1.0)
        self._right_pose = Pose3D("torso", 0.35, -0.25, 0.45, 0.0, 0.0, 0.0, 1.0)
        self._left_arm_q = {f"left_j{i}": 0.0 for i in range(1, 8)}
        self._right_arm_q = {f"right_j{i}": 0.0 for i in range(1, 8)}
        self._left_hand_q = {f"left_{j}": 0.0 for j in SHARPA_UNPREFIXED_JOINTS}
        self._right_hand_q = {f"right_{j}": 0.0 for j in SHARPA_UNPREFIXED_JOINTS}

    def describe(self) -> EmbodimentSpec:
        return EmbodimentSpec(
            protocol_revision=PROTOCOL_REVISION,
            station=StationIdentity(
                robot_type="tianji_sharpa",
                robot_id="tianji-sim-01",
                site="hq",
                area="teleop_lab",
                cell="cell_01",
                station_id="st_01",
                node_id="node_01",
            ),
            provenance=SoftwareProvenance(
                spec_version="v3.0.0",
                release_id="rel-rev3",
                calibration_status="valid",
                use_sim_time=True,
            ),
            model=RobotModel(
                groups=(
                    MotionGroupSpec(
                        name="left_arm",
                        joints=tuple(
                            JointSpec(f"left_j{i}", "rad") for i in range(1, 8)
                        ),
                        allowed_modes=("servo_pose", "joint_trajectory"),
                        base_frame="torso",
                        tip_frame="TCP_Link_L",
                        supported_spaces=("joint", "cartesian"),
                        capabilities=("servo_pose", "move_ptp"),
                    ),
                    MotionGroupSpec(
                        name="right_arm",
                        joints=tuple(
                            JointSpec(f"right_j{i}", "rad") for i in range(1, 8)
                        ),
                        allowed_modes=("servo_pose", "joint_trajectory"),
                        base_frame="torso",
                        tip_frame="TCP_Link_R",
                        supported_spaces=("joint", "cartesian"),
                        capabilities=("servo_pose", "move_ptp"),
                    ),
                    MotionGroupSpec(
                        name="left_hand",
                        joints=tuple(
                            JointSpec(f"left_{j}", "rad")
                            for j in SHARPA_UNPREFIXED_JOINTS
                        ),
                        allowed_modes=("servo_joint",),
                        supported_spaces=("joint",),
                        capabilities=("servo_joint",),
                    ),
                    MotionGroupSpec(
                        name="right_hand",
                        joints=tuple(
                            JointSpec(f"right_{j}", "rad")
                            for j in SHARPA_UNPREFIXED_JOINTS
                        ),
                        allowed_modes=("servo_joint",),
                        supported_spaces=("joint",),
                        capabilities=("servo_joint",),
                    ),
                ),
                sensors=(),
            ),
        )

    def observe(self) -> BackendObservation:
        with self._lock:
            return BackendObservation(
                groups={
                    "left_arm": BackendGroupState(
                        positions=dict(self._left_arm_q),
                        control_mode="servo_pose",
                        tcp_pose=self._left_pose,
                    ),
                    "right_arm": BackendGroupState(
                        positions=dict(self._right_arm_q),
                        control_mode="servo_pose",
                        tcp_pose=self._right_pose,
                    ),
                    "left_hand": BackendGroupState(
                        positions=dict(self._left_hand_q),
                        control_mode="servo_joint",
                    ),
                    "right_hand": BackendGroupState(
                        positions=dict(self._right_hand_q),
                        control_mode="servo_joint",
                    ),
                }
            )

    def get_image(self, sensor: str) -> Any:
        del sensor
        return None

    def execute_move(
        self,
        planned: PlannedMove,
        *,
        wait: bool = True,
        timeout_s: float | None = None,
    ) -> ExecutionOutcome:
        del planned, wait, timeout_s
        return ExecutionOutcome("succeeded")

    def execute_servo(self, planned: PlannedServo) -> ExecutionOutcome:
        with self._lock:
            self.servo_commands.append(planned)
        return ExecutionOutcome("succeeded")

    def set_control_mode(
        self,
        group: str,
        mode: str,
        *,
        verify_feedback: bool = True,
        timeout_s: float | None = None,
    ) -> ExecutionOutcome:
        del group, mode, verify_feedback, timeout_s
        return ExecutionOutcome("succeeded")

    def stop(self, level: str, groups: tuple[str, ...] | None = None) -> StopOutcome:
        with self._lock:
            self.stops.append((level, groups))
        return StopOutcome("true", "succeeded")


class _ScriptedArmInput:
    def __init__(self) -> None:
        self.samples: dict[ArmSide, ArmInputSample] = {}

    @property
    def name(self) -> str:
        return "scripted_arm"

    def start(self) -> None:
        return None

    def poll(self, now_s: float) -> dict[ArmSide, ArmInputSample]:
        return {
            side: ArmInputSample(
                side=s.side,
                pose=s.pose,
                gripped=s.gripped,
                stamp_s=now_s,
                raw_grip=s.raw_grip,
            )
            for side, s in self.samples.items()
        }

    def close(self) -> None:
        return None


class _ScriptedHandInput:
    def __init__(self) -> None:
        self.samples: dict[ArmSide, HandInputSample] = {}

    @property
    def name(self) -> str:
        return "scripted_hand"

    def start(self) -> None:
        return None

    def poll(self, now_s: float) -> dict[ArmSide, HandInputSample]:
        return {
            side: HandInputSample(
                side=s.side,
                joint_names=s.joint_names,
                positions=s.positions,
                stamp_s=now_s,
            )
            for side, s in self.samples.items()
        }

    def close(self) -> None:
        return None


class _ScriptedTriggers:
    def __init__(self) -> None:
        self._queue: list[TriggerEvent] = []

    @property
    def name(self) -> str:
        return "scripted_trigger"

    def emit(self, ev: TriggerEvent) -> None:
        self._queue.append(ev)

    def start(self) -> None:
        return None

    def poll(self, now_s: float) -> list[TriggerEvent]:
        del now_s
        out = list(self._queue)
        self._queue.clear()
        return out

    def close(self) -> None:
        return None


def _hand_sample(side: ArmSide, base: float = 0.05) -> HandInputSample:
    names = tuple(f"{side}_{j}" for j in SHARPA_UNPREFIXED_JOINTS)
    positions = tuple(round(base + 0.005 * i, 4) for i in range(len(names)))
    return HandInputSample(
        side=side, joint_names=names, positions=positions, stamp_s=0.0
    )


def test_rev3_full_teleop_session_acquisition_and_stream_sidecar_sha256(
    tmp_path: Path,
) -> None:
    """Full teleop session + DataAcquisitionService start/mark/stop + StreamSidecar SHA-256."""
    acq_root = tmp_path / "workcell_runs"
    backend = _TianjiSharpaTestBackend()
    server = StatorServer(backend, acquisition_dir=acq_root)

    with server.serve_in_background("127.0.0.1:0") as host:
        sink = StatorControlSink(
            target=host,
            client_id="teleop_e2e",
            lease_s=15.0,
        )
        arm_in = _ScriptedArmInput()
        hand_in = _ScriptedHandInput()
        trig = _ScriptedTriggers()

        session = TeleopSession(
            TIANJI_SHARPA_PROFILE,
            SessionConfig(
                target=host,
                client_id="teleop_e2e",
                rate_hz=50.0,
                require_grip=True,
                recording=RecordingConfig(
                    enabled=True,
                    run_id="teleop_e2e_01",
                    collection_mode="teleop",
                    task="fold towel",
                    task_id="fold_01",
                    operator_id="op_alice",
                    scene_id="table_01",
                    episode_kind="nominal",
                    retention_policy="standard",
                    stream_sidecar=True,
                ),
            ),
            sink,
            arm_input=arm_in,
            hand_input=hand_in,
            triggers=(trig,),
        )
        session.start()
        try:
            assert session.recording_active is True
            assert session.active_run_id == "teleop_e2e_01"

            # Both 'body' and 'recording' leases are held independently on the server.
            inspected = sink.inspect()
            assert set(inspected["active_leases"]) == {"body", "recording"}
            assert inspected["active_leases"]["body"]["client_id"] == "teleop_e2e"
            assert inspected["active_leases"]["recording"]["client_id"] == "teleop_e2e"
            assert inspected["active_acquisition"]["run_id"] == "teleop_e2e_01"
            assert inspected["active_acquisition"]["state"] == "recording"

            # Engage arms + hands and drive 3 servo ticks + a marker trigger.
            arm_in.samples = {
                "left": ArmInputSample(
                    "left", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=0.0
                ),
                "right": ArmInputSample(
                    "right", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=0.0
                ),
            }
            hand_in.samples = {
                "left": _hand_sample("left", base=0.05),
                "right": _hand_sample("right", base=0.10),
            }
            trig.emit(TriggerEvent(kind="mode_next", stamp_s=1.0, source="pedal"))

            cmd1 = session.step(1.0)
            assert cmd1 is not None
            arm_in.samples["left"] = ArmInputSample(
                "left", Pose("torso", 0.02, 0.0, 0.0), gripped=True, stamp_s=0.0
            )
            cmd2 = session.step(1.02)
            assert cmd2 is not None
            assert len(backend.servo_commands) >= 2

            stop_res = session.stop_episode(
                outcome="success",
                outcome_reason="clean_fold",
                contains_recovery=False,
            )
            assert stop_res is not None
            assert stop_res["state"] == "complete"
            assert stop_res["outcome"] == "success"
            assert session.recording_active is False

            # Recording lease released after stop; body lease remains active.
            post_stop = sink.inspect()
            assert set(post_stop["active_leases"]) == {"body"}

            # Verify StreamSidecar pushed teleop_input.jsonl with matching SHA-256.
            assert len(session.stats.recording_runs) == 1
            run_summary = session.stats.recording_runs[0]
            upload = run_summary["sidecar_upload"]
            expected_rel = f"sidecars/teleop_e2e/{DEFAULT_RUN_DIR_SIDECAR_FILENAME}"
            assert upload["relative_path"] == expected_rel

            committed_file = acq_root / "teleop_e2e_01" / expected_rel
            assert committed_file.is_file()
            disk_bytes = committed_file.read_bytes()
            expected_sha = hashlib.sha256(disk_bytes).hexdigest()
            assert upload["bytes_written"] == len(disk_bytes)
            assert upload["sha256_hex"] == expected_sha

            records = [
                json.loads(line) for line in disk_bytes.decode("utf-8").splitlines()
            ]
            kinds = [r["kind"] for r in records]
            assert records[0]["kind"] == "header"
            assert records[0]["schema_version"] == SIDECAR_SCHEMA_VERSION
            assert records[0]["run_id"] == "teleop_e2e_01"
            assert records[0]["episode_uuid"]
            assert "arm" in kinds
            assert "hand" in kinds
            assert "trigger" in kinds
            assert "arm_target" in kinds
            assert "hand_target" in kinds
        finally:
            session.close()

        # After session.close(), all leases are cleanly released.
        with RobotClient(host, client_id="verifier", acquire_lease=False) as check:
            assert check.inspect().active_leases == {}


def test_rev3_supervisor_owned_recording_and_teleop_stream_sidecar_no_lease_conflict(
    tmp_path: Path,
) -> None:
    """Supervisor holds 'recording' lease; teleop holds 'body' lease and pushes sidecar by run_id."""
    acq_root = tmp_path / "workcell_runs"
    op_local_cache = tmp_path / "remote_operator_cache"
    backend = _TianjiSharpaTestBackend()
    server = StatorServer(backend, acquisition_dir=acq_root)

    with server.serve_in_background("127.0.0.1:0") as host:
        with RobotClient(
            host, client_id="litchi_supervisor", acquire_lease=False
        ) as supervisor:
            # 1. Supervisor acquires ONLY 'recording' lease and starts acquisition.
            sup_lease = supervisor.acquire_lease(resource="recording")
            assert sup_lease.resource == "recording"
            started = supervisor.acquisition.start(
                run_id="sup_run_99",
                collection_mode="teleop",
                task="supervisor_owned_demo",
            )
            assert started.run_id == "sup_run_99"
            assert started.state == "recording"

            # 2. Remote teleop acquires 'body' lease and attaches sidecar by run_id (no lease conflict!).
            sink = StatorControlSink(
                target=host,
                client_id="remote_operator_pc",
                lease_s=15.0,
            )
            arm_in = _ScriptedArmInput()
            hand_in = _ScriptedHandInput()
            session = TeleopSession(
                TIANJI_SHARPA_PROFILE,
                SessionConfig(
                    target=host,
                    client_id="remote_operator_pc",
                    require_grip=True,
                    recording=RecordingConfig(
                        enabled=False,
                        attach_run_id="sup_run_99",
                        sidecar_dir=op_local_cache,
                    ),
                ),
                sink,
                arm_input=arm_in,
                hand_input=hand_in,
            )
            session.start()
            try:
                assert session.recording_active is False
                assert session.sidecar is not None

                # Both clients hold disjoint leases simultaneously in the ResourceTree antichain.
                inspected = sink.inspect()
                assert set(inspected["active_leases"]) == {"body", "recording"}
                assert (
                    inspected["active_leases"]["body"]["client_id"]
                    == "remote_operator_pc"
                )
                assert (
                    inspected["active_leases"]["recording"]["client_id"]
                    == "litchi_supervisor"
                )

                # observe() sees server_monotonic_ns and the supervisor's active_run_id.
                obs = sink.observe(("left_arm",), ("left_hand",))
                assert obs.server_monotonic_ns > 0
                assert obs.active_run_id == "sup_run_99"

                # Attempting start_recording from teleop is rejected (recording lease held by supervisor)
                # without disturbing teleop's 'body' lease.
                with pytest.raises(StatorLeaseError):
                    sink.start_recording(run_id="conflict_run")
                assert (
                    sink.inspect()["active_leases"]["body"]["client_id"]
                    == "remote_operator_pc"
                )

                # Drive teleop motion ticks while recording inputs into attached sidecar.
                arm_in.samples = {
                    "left": ArmInputSample(
                        "left", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=0.0
                    ),
                }
                hand_in.samples = {"left": _hand_sample("left")}
                assert session.step(2.0) is not None
                arm_in.samples["left"] = ArmInputSample(
                    "left", Pose("torso", 0.03, 0.0, 0.0), gripped=True, stamp_s=0.0
                )
                assert session.step(2.02) is not None
                assert len(backend.servo_commands) >= 2

                # Push teleop_input.jsonl via StreamSidecar WITHOUT holding 'recording' lease!
                upload = session.push_sidecar()
                assert upload is not None
                expected_rel = (
                    f"sidecars/remote_operator_pc/{DEFAULT_RUN_DIR_SIDECAR_FILENAME}"
                )
                assert upload["run_id"] == "sup_run_99"
                assert upload["relative_path"] == expected_rel

                local_copy = op_local_cache / "sup_run_99.jsonl"
                committed_file = acq_root / "sup_run_99" / expected_rel
                assert local_copy.is_file()
                assert committed_file.is_file()
                disk_bytes = committed_file.read_bytes()
                assert disk_bytes == local_copy.read_bytes()
                assert upload["bytes_written"] == len(disk_bytes)
                assert upload["sha256_hex"] == hashlib.sha256(disk_bytes).hexdigest()
            finally:
                session.close()

            # 3. Supervisor stops acquisition cleanly and releases 'recording' lease.
            stopped = supervisor.acquisition.stop(
                expected_run_id="sup_run_99",
                outcome="success",
            )
            assert stopped.state == "complete"
            assert stopped.outcome == "success"
            supervisor.release_lease(resource="recording")


def test_rev3_cancel_faults_check_station_and_cli_tls_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify CancelAcquisition, StateSnapshot.active_faults, check-station CLI, and TLS CLI flags."""
    acq_root = tmp_path / "workcell_runs"
    backend = _TianjiSharpaTestBackend()
    server = StatorServer(backend, acquisition_dir=acq_root)

    with server.serve_in_background("127.0.0.1:0") as host:
        # 1. check-station CLI against real rev 3 server.
        rc = cli_main(
            [
                "check-station",
                "--target",
                host,
                "--profile",
                "tianji-sharpa",
            ]
        )
        assert rc == 0
        report = json.loads(capsys.readouterr().out)
        assert report["ok"] is True
        assert report["protocol_revision"] == PROTOCOL_REVISION
        assert report["recorder_available"] is True
        assert "recording" in report["lease_resources"]
        assert "body" in report["lease_resources"]
        assert report["active_leases"] == {}
        assert report["station"]["station_id"] == "st_01"
        assert report["provenance"]["spec_version"] == "v3.0.0"

        # 2. FaultService -> StateSnapshot.active_faults visible via sink.observe().
        with RobotClient(host, client_id="fault_injector", acquire_lease=False) as cli:
            fault = Fault(
                fault_id=FaultId(source="arm_left", code="OVERHEAT"),
                origin="service",
                severity="error",
                title="Left arm joint overheat",
            )
            cli.faults.trigger(fault)

            with StatorControlSink(target=host, client_id="teleop_fault_test") as sink:
                obs = sink.observe(("left_arm",), ("left_hand",))
                assert obs.server_monotonic_ns > 0
                assert "error:arm_left:OVERHEAT" in obs.active_faults

                cli.faults.clear(fault.fault_id)
                obs2 = sink.observe(("left_arm",), ("left_hand",))
                assert obs2.active_faults == ()

        # 3. CancelAcquisition via TeleopSession.cancel_episode().
        sink = StatorControlSink(target=host, client_id="teleop_cancel_test")
        session = TeleopSession(
            TIANJI_SHARPA_PROFILE,
            SessionConfig(target=host, client_id="teleop_cancel_test"),
            sink,
        )
        session.start()
        try:
            session.start_episode(run_id="cancel_me_01")
            assert session.recording_active is True
            canceled = session.cancel_episode(reason="operator_abort")
            assert canceled is not None
            assert canceled["state"] == "canceled"
            assert session.recording_active is False
            assert sink.status_recording(run_id="cancel_me_01")["state"] == "canceled"
            assert set(sink.inspect()["active_leases"]) == {"body"}
        finally:
            session.close()

    # 4. CLI --tls-* flags wire TlsSettings -> StatorControlSink -> TlsConfig cleanly.
    captured_kwargs: dict[str, Any] = {}

    class _CapturingSink:
        def __init__(self, **kwargs: Any) -> None:
            captured_kwargs.update(kwargs)

        def __enter__(self) -> _CapturingSink:
            return self

        def __exit__(self, *_: Any) -> None:
            return None

        def check_capabilities(self, *_: Any, **__: Any) -> dict[str, Any]:
            return {"ok": True, "recorder_available": False, "issues": []}

    import importlib

    cli_main_mod = importlib.import_module("stator_teleop.cli.main")
    monkeypatch.setattr(cli_main_mod, "StatorControlSink", _CapturingSink)

    ca = tmp_path / "root_ca.pem"
    cert = tmp_path / "op.pem"
    key = tmp_path / "op.key"
    rc_tls = cli_main(
        [
            "check-station",
            "--target",
            "cell-01.litchi.internal:50051",
            "--tls-ca-cert",
            str(ca),
            "--tls-cert",
            str(cert),
            "--tls-key",
            str(key),
            "--tls-server-name",
            "cell-01.litchi.internal",
        ]
    )
    assert rc_tls == 0
    _ = capsys.readouterr()
    tls_settings = captured_kwargs["tls"]
    assert tls_settings.ca_cert_path == ca
    assert tls_settings.cert_path == cert
    assert tls_settings.key_path == key
    assert tls_settings.server_name_override == "cell-01.litchi.internal"

    # Verify conversion to stator.core.tls.TlsConfig inside StatorControlSink.
    from stator_teleop.sink.stator.transport import _resolve_tls_config

    assert _resolve_tls_config(tls_settings) == TlsConfig(
        ca_cert_path=str(ca),
        cert_path=str(cert),
        key_path=str(key),
        server_name_override="cell-01.litchi.internal",
    )

    # Reject half-configured mTLS (cert without key).
    with pytest.raises(ValueError, match="cert_path and key_path"):
        cli_main(
            [
                "check-station",
                "--target",
                "cell-01.litchi.internal:50051",
                "--tls-cert",
                str(cert),
            ]
        )


def _generate_ephemeral_mtls_certs(cert_dir: Path) -> dict[str, Path]:
    """Generate a self-contained CA, server cert (SAN=localhost/127.0.0.1), and client cert."""
    cert_dir.mkdir(parents=True, exist_ok=True)
    ca_key = cert_dir / "ca.key"
    ca_crt = cert_dir / "ca.crt"
    srv_key = cert_dir / "server.key"
    srv_csr = cert_dir / "server.csr"
    srv_crt = cert_dir / "server.crt"
    srv_ext = cert_dir / "server.ext"
    cli_key = cert_dir / "client.key"
    cli_csr = cert_dir / "client.csr"
    cli_crt = cert_dir / "client.crt"

    srv_ext.write_text(
        "subjectAltName=DNS:localhost,IP:127.0.0.1\nextendedKeyUsage=serverAuth\n",
        encoding="utf-8",
    )
    cmds = [
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(ca_key),
            "-out",
            str(ca_crt),
            "-days",
            "1",
            "-subj",
            "/CN=stator-test-ca",
        ],
        [
            "openssl",
            "req",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(srv_key),
            "-out",
            str(srv_csr),
            "-subj",
            "/CN=localhost",
        ],
        [
            "openssl",
            "x509",
            "-req",
            "-in",
            str(srv_csr),
            "-CA",
            str(ca_crt),
            "-CAkey",
            str(ca_key),
            "-CAcreateserial",
            "-out",
            str(srv_crt),
            "-days",
            "1",
            "-extfile",
            str(srv_ext),
        ],
        [
            "openssl",
            "req",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(cli_key),
            "-out",
            str(cli_csr),
            "-subj",
            "/CN=teleop-client",
        ],
        [
            "openssl",
            "x509",
            "-req",
            "-in",
            str(cli_csr),
            "-CA",
            str(ca_crt),
            "-CAkey",
            str(ca_key),
            "-CAcreateserial",
            "-out",
            str(cli_crt),
            "-days",
            "1",
        ],
    ]
    for cmd in cmds:
        subprocess.run(cmd, check=True, capture_output=True)
    return {
        "ca_crt": ca_crt,
        "srv_key": srv_key,
        "srv_crt": srv_crt,
        "cli_key": cli_key,
        "cli_crt": cli_crt,
    }


def test_rev3_mtls_handshake_and_auto_push_on_close(tmp_path: Path) -> None:
    """Real mTLS handshake between StatorControlSink and StatorServer + auto StreamSidecar on close."""
    if shutil.which("openssl") is None:
        pytest.skip("openssl binary not available")

    certs = _generate_ephemeral_mtls_certs(tmp_path / "certs")
    acq_root = tmp_path / "mtls_runs"
    server_tls = TlsConfig(
        ca_cert_path=str(certs["ca_crt"]),
        cert_path=str(certs["srv_crt"]),
        key_path=str(certs["srv_key"]),
        require_client_cert=True,
    )
    client_tls = TlsConfig(
        ca_cert_path=str(certs["ca_crt"]),
        cert_path=str(certs["cli_crt"]),
        key_path=str(certs["cli_key"]),
        server_name_override="localhost",
    )

    backend = _TianjiSharpaTestBackend()
    server = StatorServer(backend, acquisition_dir=acq_root, tls=server_tls)
    with server.serve_in_background("127.0.0.1:0") as host:
        with RobotClient(
            host, client_id="mtls_supervisor", acquire_lease=False, tls=client_tls
        ) as supervisor:
            supervisor.acquire_lease(resource="recording")
            supervisor.acquisition.start(run_id="mtls_run_01", collection_mode="teleop")

            sink = StatorControlSink(
                target=host,
                client_id="mtls_teleop",
                tls=client_tls,
            )
            session = TeleopSession(
                TIANJI_SHARPA_PROFILE,
                SessionConfig(
                    target=host,
                    client_id="mtls_teleop",
                    recording=RecordingConfig(
                        enabled=False,
                        attach_run_id="mtls_run_01",
                    ),
                ),
                sink,
            )
            session.start()
            caps = sink.check_capabilities(("left_arm",), ("left_hand",))
            assert caps["ok"] is True
            assert caps["recorder_available"] is True
            # Closing session auto-pushes attached sidecar via mTLS StreamSidecar.
            session.close()

            committed = (
                acq_root
                / "mtls_run_01"
                / "sidecars"
                / "mtls_teleop"
                / DEFAULT_RUN_DIR_SIDECAR_FILENAME
            )
            assert committed.is_file()
            header = json.loads(committed.read_text(encoding="utf-8").splitlines()[0])
            assert header["kind"] == "header"
            assert header["run_id"] == "mtls_run_01"

            supervisor.acquisition.stop(
                expected_run_id="mtls_run_01", outcome="success"
            )
            supervisor.release_lease(resource="recording")


def test_rev3_timesync_resync_and_w3c_traceparent_over_real_grpc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end rev 3 StatorServer test for C06 TimeSyncClient + C40 W3C traceparent."""
    import importlib.util
    import time

    from stator.server.runtime import servicers as _servicers
    from stator_teleop.core import is_valid_traceparent

    schema_path = (
        Path(__file__).resolve().parents[1]
        / "contracts"
        / "teleop_sidecar_v1.schema.json"
    )
    validator_mod_path = Path(__file__).resolve().parent / "test_bronze_contract_v1.py"
    validator_spec = importlib.util.spec_from_file_location(
        "_rev3_sidecar_schema_mod", validator_mod_path
    )
    assert validator_spec is not None and validator_spec.loader is not None
    validator_mod = importlib.util.module_from_spec(validator_spec)
    validator_spec.loader.exec_module(validator_mod)
    _validate_schema = validator_mod._validate_schema

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    observed_start_rpcs: list[tuple[str, dict[str, str]]] = []
    orig_start = _servicers._DataAcquisitionServicer.StartAcquisition

    orig_stream = _servicers._DataAcquisitionServicer.StreamSidecar
    observed_stream_rpcs: list[dict[str, str]] = []

    def _spy_start(self_srv: Any, request: Any, context: Any) -> Any:
        md = {str(k).lower(): str(v) for k, v in (context.invocation_metadata() or ())}
        observed_start_rpcs.append((str(request.header.trace_id), md))
        return orig_start(self_srv, request, context)

    def _spy_stream(self_srv: Any, request_iterator: Any, context: Any) -> Any:
        md = {str(k).lower(): str(v) for k, v in (context.invocation_metadata() or ())}
        observed_stream_rpcs.append(md)
        return orig_stream(self_srv, request_iterator, context)

    monkeypatch.setattr(
        _servicers._DataAcquisitionServicer, "StartAcquisition", _spy_start
    )
    monkeypatch.setattr(
        _servicers._DataAcquisitionServicer, "StreamSidecar", _spy_stream
    )

    acq_root = tmp_path / "p2b_runs"
    backend = _TianjiSharpaTestBackend()
    server = StatorServer(
        backend,
        acquisition_dir=acq_root,
        clock_sync_source="ptp",
    )

    external_tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    with server.serve_in_background("127.0.0.1:0") as host:
        sink = StatorControlSink(
            target=host,
            client_id="teleop_p2b",
            lease_s=15.0,
            time_sync_interval_s=0.05,
            time_sync_initial_samples=3,
        )
        session = TeleopSession(
            TIANJI_SHARPA_PROFILE,
            SessionConfig(
                target=host,
                client_id="teleop_p2b",
                recording=RecordingConfig(
                    enabled=False,
                    stream_sidecar=True,
                ),
            ),
            sink,
        )
        session.start()
        ts_client = sink._transport.client.time_sync
        try:
            # 1. Verify initial 3 TimeSync samples populated skew, RTT, drift, and ClockQuality.
            assert ts_client.update_count >= 3
            meta = sink.time_sync_metadata()
            assert meta is not None
            assert isinstance(meta["clock_skew_ns"], int)
            assert isinstance(meta["clock_rtt_ns"], int) and meta["clock_rtt_ns"] >= 0
            assert meta["clock_drift_ppm"] is not None
            assert meta["clock_quality"]["source"] == "ptp"
            assert meta["clock_quality"]["synchronized"] is True
            assert meta["clock_quality"]["host_boot_id"]

            # 2. Verify periodic background resync actually ticks beyond initial 3 samples.
            deadline = time.monotonic() + 1.0
            while ts_client.update_count <= 3 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert ts_client.update_count > 3

            # 3. Episode 1: auto-generated W3C traceparent propagates in header + gRPC metadata + sidecar.
            session.start_episode(run_id="p2b_auto_tp")
            auto_tp = session.active_traceparent
            assert auto_tp is not None and is_valid_traceparent(auto_tp)
            session.stop_episode(outcome="success")

            # 4. Episode 2: externally supplied W3C traceparent propagates verbatim.
            session.start_episode(run_id="p2b_ext_tp", traceparent=external_tp)
            assert session.active_traceparent == external_tp
            session.stop_episode(outcome="success")
        finally:
            session.close()

        # 5. Verify background resync thread stopped cleanly on close().
        assert ts_client._resync_thread is None
        final_count = ts_client.update_count
        time.sleep(0.12)
        assert ts_client.update_count == final_count

        # 6. Verify real gRPC server saw traceparent on StartAcquisition AND StreamSidecar (R13).
        assert len(observed_start_rpcs) == 2
        assert observed_start_rpcs[0][0] == auto_tp
        assert observed_start_rpcs[0][1].get("traceparent") == auto_tp
        assert observed_start_rpcs[1][0] == external_tp
        assert observed_start_rpcs[1][1].get("traceparent") == external_tp
        assert len(observed_stream_rpcs) == 2
        assert observed_stream_rpcs[0].get("traceparent") == auto_tp
        assert observed_stream_rpcs[1].get("traceparent") == external_tp

        # 7. Verify both streamed teleop_input.jsonl headers match teleop_sidecar_v1.schema.json.
        for run_id, expected_tp in (
            ("p2b_auto_tp", auto_tp),
            ("p2b_ext_tp", external_tp),
        ):
            committed = (
                acq_root
                / run_id
                / "sidecars"
                / "teleop_p2b"
                / DEFAULT_RUN_DIR_SIDECAR_FILENAME
            )
            assert committed.is_file()
            header = json.loads(committed.read_text(encoding="utf-8").splitlines()[0])
            assert _validate_schema(schema, schema, header) == []
            h_meta = header["metadata"]
            assert h_meta["traceparent"] == expected_tp
            assert isinstance(h_meta["clock_skew_ns"], int)
            assert isinstance(h_meta["clock_rtt_ns"], int)
            assert h_meta["clock_drift_ppm"] is not None
            assert h_meta["clock_quality"]["source"] == "ptp"
            assert h_meta["clock_quality"]["synchronized"] is True


def test_rev3_dynamic_describe_profile_auto_check_and_run_for_unknown_robot(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Unknown custom EmbodimentSpec resolves end-to-end via Describe() without hardcoded PROFILES."""
    from stator_teleop.core import PROFILES

    assert "custom-atlas-v9" not in PROFILES

    class _UnknownCustomBackend(_TianjiSharpaTestBackend):
        def describe(self) -> EmbodimentSpec:
            return EmbodimentSpec(
                protocol_revision=PROTOCOL_REVISION,
                station=StationIdentity(
                    robot_type="custom_atlas_v9",
                    robot_id="atlas-cell-09",
                ),
                provenance=SoftwareProvenance(spec_version="v3.0.0", use_sim_time=True),
                model=RobotModel(
                    groups=(
                        MotionGroupSpec(
                            name="left_arm",
                            joints=tuple(
                                JointSpec(f"atlas_l_j{i}", "rad", -3.0, 3.0)
                                for i in range(1, 8)
                            ),
                            allowed_modes=("servo_pose",),
                            base_frame="pelvis",
                            tip_frame="atlas_l_tcp",
                            supported_spaces=("cartesian",),
                            capabilities=("servo_pose",),
                        ),
                        MotionGroupSpec(
                            name="right_arm",
                            joints=tuple(
                                JointSpec(f"atlas_r_j{i}", "rad", -3.0, 3.0)
                                for i in range(1, 8)
                            ),
                            allowed_modes=("servo_pose",),
                            base_frame="pelvis",
                            tip_frame="atlas_r_tcp",
                            supported_spaces=("cartesian",),
                            capabilities=("servo_pose",),
                        ),
                        MotionGroupSpec(
                            name="left_gripper",
                            joints=(JointSpec("atlas_l_grip", "rad", 0.0, 1.5),),
                            allowed_modes=("servo_joint",),
                            supported_spaces=("joint",),
                            capabilities=("servo_joint",),
                        ),
                        MotionGroupSpec(
                            name="head",
                            joints=(JointSpec("atlas_head_yaw", "rad"),),
                            capabilities=("servo_joint",),
                        ),
                    )
                ),
            )

        def observe(self) -> BackendObservation:
            return BackendObservation(
                groups={
                    "left_arm": BackendGroupState(
                        positions={f"atlas_l_j{i}": 0.0 for i in range(1, 8)},
                        control_mode="servo_pose",
                        tcp_pose=Pose3D("pelvis", 0.3, 0.2, 0.4, 0.0, 0.0, 0.0, 1.0),
                    ),
                    "right_arm": BackendGroupState(
                        positions={f"atlas_r_j{i}": 0.0 for i in range(1, 8)},
                        control_mode="servo_pose",
                        tcp_pose=Pose3D("pelvis", 0.3, -0.2, 0.4, 0.0, 0.0, 0.0, 1.0),
                    ),
                    "left_gripper": BackendGroupState(
                        positions={"atlas_l_grip": 0.0},
                        control_mode="servo_joint",
                    ),
                    "head": BackendGroupState(
                        positions={"atlas_head_yaw": 0.0},
                        control_mode="servo_joint",
                    ),
                }
            )

    backend = _UnknownCustomBackend()
    server = StatorServer(backend)
    with server.serve_in_background("127.0.0.1:0") as host:
        # 1. check-station --profile auto resolves unknown custom robot dynamically.
        rc_chk = cli_main(["check-station", "--target", host, "--profile", "auto"])
        assert rc_chk == 0
        report = json.loads(capsys.readouterr().out)
        assert report["ok"] is True
        assert report["profile"] == "custom-atlas-v9"
        assert set(report["arms"]) == {"left_arm", "right_arm"}
        assert set(report["hands"]) == {"left_gripper"}

        # 2. run --profile auto connects, synthesizes profile from Describe(), and drives servo commands.
        rc_run = cli_main(
            [
                "run",
                "--target",
                host,
                "--profile",
                "auto",
                "--arm-input",
                "synthetic",
                "--no-tui",
                "--max-ticks",
                "15",
                "--rate-hz",
                "100",
            ]
        )
        assert rc_run == 0
        run_stats = json.loads(capsys.readouterr().out)
        assert run_stats["ticks"] >= 1
        assert len(backend.servo_commands) >= 1


def _wait_until(
    predicate: Any, *, timeout_s: float = 3.0, step_s: float = 0.01
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step_s)
    return bool(predicate())


def test_rev3_multi_episode_operation_app_auto_follow_live_stream_sidecar(
    tmp_path: Path,
) -> None:
    """Single stator-teleop process auto-follows Operation App episodes via live StreamSidecar."""
    acq_root = tmp_path / "workcell_runs"
    backend = _TianjiSharpaTestBackend()
    server = StatorServer(backend, acquisition_dir=acq_root)

    with server.serve_in_background("127.0.0.1:0") as host:
        sink = StatorControlSink(
            target=host,
            client_id="teleop_daemon",
            lease_s=15.0,
        )
        arm_in = _ScriptedArmInput()
        hand_in = _ScriptedHandInput()
        session = TeleopSession(
            TIANJI_SHARPA_PROFILE,
            SessionConfig(
                target=host,
                client_id="teleop_daemon",
                rate_hz=50.0,
                require_grip=True,
                recording=RecordingConfig(
                    enabled=False,
                    attach_run_id=None,
                    stream_sidecar=True,
                ),
            ),
            sink,
            arm_input=arm_in,
            hand_input=hand_in,
        )
        session.start()
        try:
            assert session.recording_active is False
            assert session.attached_run_id is None
            assert session.control_status()["recording_active"] is False
            assert session.control_status()["active_run_id"] is None

            arm_in.samples = {
                "left": ArmInputSample(
                    "left", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=0.0
                ),
                "right": ArmInputSample(
                    "right", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=0.0
                ),
            }
            hand_in.samples = {
                "left": _hand_sample("left", base=0.05),
                "right": _hand_sample("right", base=0.10),
            }

            with RobotClient(
                host, client_id="operation_app", acquire_lease=False
            ) as op_app:
                # Operation App acquires 'recording' lease ONCE for the entire multi-episode shift.
                op_app.acquire_lease(resource="recording")

                # --- Episode 1 ---
                st1 = op_app.acquisition.start(
                    run_id="ep_001",
                    collection_mode="teleop",
                    task="pick_cube_1",
                )
                assert st1.state == "recording"
                assert _wait_until(lambda: session.attached_run_id == "ep_001")
                assert session._live_sidecar is not None
                assert session._live_sidecar.wait_first_chunk(timeout_s=2.0)
                assert session.recording_active is False
                ctrl1 = session.control_status()
                assert ctrl1["recording_active"] is True
                assert ctrl1["active_run_id"] == "ep_001"

                assert session.step(1.0) is not None
                arm_in.samples["left"] = ArmInputSample(
                    "left", Pose("torso", 0.02, 0.0, 0.0), gripped=True, stamp_s=0.0
                )
                assert session.step(1.02) is not None

                stop1 = op_app.acquisition.stop(
                    expected_run_id="ep_001",
                    outcome="success",
                )
                assert stop1.state == "complete"
                assert _wait_until(lambda: session.attached_run_id is None)
                assert session.control_status()["recording_active"] is False

                # --- Episode 2 (ZERO teleop restart!) ---
                st2 = op_app.acquisition.start(
                    run_id="ep_002",
                    collection_mode="teleop",
                    task="pick_cube_2",
                )
                assert st2.state == "recording"
                assert _wait_until(lambda: session.attached_run_id == "ep_002")
                assert session._live_sidecar is not None
                assert session._live_sidecar.wait_first_chunk(timeout_s=2.0)
                assert session.control_status()["active_run_id"] == "ep_002"

                arm_in.samples["left"] = ArmInputSample(
                    "left", Pose("torso", 0.04, 0.01, 0.0), gripped=True, stamp_s=0.0
                )
                assert session.step(2.0) is not None
                arm_in.samples["left"] = ArmInputSample(
                    "left", Pose("torso", 0.06, 0.01, 0.0), gripped=True, stamp_s=0.0
                )
                assert session.step(2.02) is not None

                stop2 = op_app.acquisition.stop(
                    expected_run_id="ep_002",
                    outcome="success",
                )
                assert stop2.state == "complete"
                assert _wait_until(lambda: session.attached_run_id is None)

                # --- Episode 3 canceled -> Episode 4 still auto-follows cleanly ---
                st3 = op_app.acquisition.start(
                    run_id="ep_003_cancel",
                    collection_mode="teleop",
                )
                assert st3.state == "recording"
                assert _wait_until(lambda: session.attached_run_id == "ep_003_cancel")
                assert session._live_sidecar is not None
                assert session._live_sidecar.wait_first_chunk(timeout_s=2.0)
                assert session.step(3.0) is not None
                can3 = op_app.acquisition.cancel(
                    expected_run_id="ep_003_cancel", reason="operator_abort"
                )
                assert can3.state == "canceled"
                assert _wait_until(lambda: session.attached_run_id is None)

                st4 = op_app.acquisition.start(
                    run_id="ep_004",
                    collection_mode="teleop",
                    task="pick_cube_4",
                )
                assert st4.state == "recording"
                assert _wait_until(lambda: session.attached_run_id == "ep_004")
                assert session._live_sidecar is not None
                assert session._live_sidecar.wait_first_chunk(timeout_s=2.0)
                assert session.step(4.0) is not None
                stop4 = op_app.acquisition.stop(
                    expected_run_id="ep_004",
                    outcome="success",
                )
                assert stop4.state == "complete"
                assert _wait_until(lambda: session.attached_run_id is None)
                op_app.release_lease(resource="recording")

            # Verify committed sidecars and SHA-256 digests for ep_001, ep_002, ep_004
            expected_rel = f"sidecars/teleop_daemon/{DEFAULT_RUN_DIR_SIDECAR_FILENAME}"
            uploads_by_run = {u["run_id"]: u for u in session.sidecar_uploads}
            assert set(uploads_by_run) == {"ep_001", "ep_002", "ep_004"}

            for run_id in ("ep_001", "ep_002", "ep_004"):
                committed_file = acq_root / run_id / expected_rel
                assert committed_file.is_file(), f"Missing sidecar for {run_id}"
                disk_bytes = committed_file.read_bytes()
                expected_sha = hashlib.sha256(disk_bytes).hexdigest()
                upload = uploads_by_run[run_id]
                assert upload["relative_path"] == expected_rel
                assert upload["bytes_written"] == len(disk_bytes)
                assert upload["sha256_hex"] == expected_sha

                records = [
                    json.loads(line) for line in disk_bytes.decode("utf-8").splitlines()
                ]
                kinds = [r["kind"] for r in records]
                assert records[0]["kind"] == "header"
                assert records[0]["schema_version"] == SIDECAR_SCHEMA_VERSION
                assert records[0]["run_id"] == run_id
                assert "arm" in kinds
                assert "hand" in kinds
                assert "arm_target" in kinds
                assert "hand_target" in kinds

            # Canceled episode did not commit a sidecar file
            assert not (acq_root / "ep_003_cancel" / expected_rel).exists()
        finally:
            session.close()


def test_auto_follow_polling_fallback_minimal_mock_sink() -> None:
    """Minimal mock sink without watch_acquisition() falls back to status_recording() polling."""
    from stator_teleop.core import RobotStateSnapshot

    class _PollingFallbackSink:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self.remote_state: dict[str, Any] = {"state": "idle", "run_id": None}
            self.committed: dict[str, tuple[bytes, str]] = {}

        def connect(self) -> None:
            return None

        def acquire_lease(self, **_: Any) -> int:
            return 1

        def release_lease(self, **_: Any) -> None:
            return None

        def observe(self, *_: Any) -> RobotStateSnapshot:
            return RobotStateSnapshot(
                arm_poses={"left_arm": Pose("torso", 0.3, 0.2, 0.4)}
            )

        def start_servo(self, *_: Any, **__: Any) -> None:
            return None

        def send_servo(self, *_: Any) -> None:
            return None

        def stop(self, *_: Any, **__: Any) -> None:
            return None

        def status_recording(self, *, run_id: str = "") -> dict[str, Any]:
            del run_id
            with self._lock:
                return dict(self.remote_state)

        def stream_sidecar(
            self,
            chunks: Any,
            *,
            live: bool = False,
            on_cancel_handle: Any = None,
            traceparent: str | None = None,
        ) -> dict[str, Any]:
            del live, on_cancel_handle, traceparent
            buf = bytearray()
            run_id = ""
            eof_sha = ""
            eof_seen = False
            for chunk in chunks:
                run_id = chunk.run_id
                if chunk.data:
                    buf.extend(chunk.data)
                if chunk.eof:
                    eof_seen = True
                    eof_sha = chunk.sha256_hex
                    break
            assert eof_seen is True
            actual_sha = hashlib.sha256(bytes(buf)).hexdigest()
            assert eof_sha == actual_sha
            with self._lock:
                self.committed[run_id] = (bytes(buf), actual_sha)
            return {
                "run_id": run_id,
                "relative_path": f"sidecars/mock/{DEFAULT_RUN_DIR_SIDECAR_FILENAME}",
                "bytes_written": len(buf),
                "sha256_hex": actual_sha,
            }

        def close(self) -> None:
            return None

    sink = _PollingFallbackSink()
    arm_in = _ScriptedArmInput()
    arm_in.samples = {
        "left": ArmInputSample(
            "left", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=0.0
        )
    }
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            rate_hz=50.0,
            require_grip=True,
            recording=RecordingConfig(enabled=False, stream_sidecar=True),
        ),
        sink,  # type: ignore[arg-type]
        arm_input=arm_in,
    )
    session.start()
    try:
        for idx, run_id in enumerate(("poll_ep_1", "poll_ep_2"), start=1):
            with sink._lock:
                sink.remote_state = {"state": "recording", "run_id": run_id}
            assert _wait_until(lambda rid=run_id: session.attached_run_id == rid)
            assert session.step(float(idx)) is not None
            with sink._lock:
                sink.remote_state = {"state": "finalizing", "run_id": run_id}
            assert _wait_until(lambda rid=run_id: rid in sink.committed)
            with sink._lock:
                sink.remote_state = {"state": "idle", "run_id": None}
            assert _wait_until(lambda: session.attached_run_id is None)

        for run_id in ("poll_ep_1", "poll_ep_2"):
            payload, sha = sink.committed[run_id]
            assert sha == hashlib.sha256(payload).hexdigest()
            records = [
                json.loads(line) for line in payload.decode("utf-8").splitlines()
            ]
            assert records[0]["kind"] == "header"
            assert records[0]["run_id"] == run_id
            assert any(r["kind"] == "arm" for r in records)
    finally:
        session.close()


def test_rev3_profile_auto_nonblocking_delayed_server_startup(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --profile auto waits for server started 300ms later instead of crashing upfront."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
        probe_sock.bind(("127.0.0.1", 0))
        port = int(probe_sock.getsockname()[1])
    host = f"127.0.0.1:{port}"

    backend = _TianjiSharpaTestBackend()
    server = StatorServer(backend, acquisition_dir=tmp_path / "runs")
    stop_server = threading.Event()
    server_ready = threading.Event()
    server_errors: list[BaseException] = []

    def _delayed_server() -> None:
        try:
            time.sleep(0.30)
            with server.serve_in_background(host):
                server_ready.set()
                stop_server.wait(timeout=5.0)
        except BaseException as exc:  # pragma: no cover
            server_errors.append(exc)

    srv_thread = threading.Thread(target=_delayed_server, daemon=True)
    srv_thread.start()
    try:
        t0 = time.monotonic()
        rc = cli_main(
            [
                "run",
                "--target",
                host,
                "--profile",
                "auto",
                "--arm-input",
                "synthetic",
                "--hand-input",
                "synthetic-skeleton",
                "--reconnect-interval-s",
                "0.05",
                "--no-tui",
                "--duration-s",
                "1.1",
                "--rate-hz",
                "50",
            ]
        )
        elapsed_s = time.monotonic() - t0
        assert rc == 0
        assert not server_errors
        assert server_ready.is_set()
        assert elapsed_s >= 0.30
        stats = json.loads(capsys.readouterr().out)
        assert stats["ticks"] >= 10
        assert stats["commands_sent"] >= 2
        assert len(backend.servo_commands) >= 2
    finally:
        stop_server.set()
        srv_thread.join(timeout=3.0)


def test_acquisition_watcher_survives_fast_reconnect_with_slow_exiting_old_watcher() -> (
    None
):
    """[H3-P0-1] Fast reconnect spawns a fresh watcher even while old generation is still exiting."""
    import queue as queue_mod

    from stator_teleop.core import AcquisitionStateEvent, RobotStateSnapshot

    release_old_watcher = threading.Event()
    old_close_entered = threading.Event()

    class _StreamHandle:
        def __init__(self, *, slow_exit: bool) -> None:
            self._q: queue_mod.Queue[AcquisitionStateEvent | None] = queue_mod.Queue()
            self._slow_exit = slow_exit
            self._closed = False

        def push(self, ev: AcquisitionStateEvent | None) -> None:
            self._q.put(ev)

        def __iter__(self) -> Any:
            return self

        def __next__(self) -> AcquisitionStateEvent:
            item = self._q.get()
            if item is None:
                if self._slow_exit:
                    old_close_entered.set()
                    release_old_watcher.wait(timeout=3.0)
                raise StopIteration
            return item

        def close(self) -> None:
            if not self._closed:
                self._closed = True
                self._q.put(None)

    class _FastReconnectSink:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self.fail_next_send = False
            self.streams: list[_StreamHandle] = []
            self.committed: dict[str, tuple[bytes, str]] = {}

        def connect(self) -> None:
            return None

        def disconnect(self) -> None:
            return None

        def acquire_lease(self, **_: Any) -> int:
            return 1

        def release_lease(self, **_: Any) -> None:
            return None

        def observe(self, *_: Any) -> RobotStateSnapshot:
            return RobotStateSnapshot(
                arm_poses={"left_arm": Pose("torso", 0.3, 0.2, 0.4)}
            )

        def start_servo(self, *_: Any, **__: Any) -> None:
            return None

        def send_servo(self, *_: Any) -> None:
            if self.fail_next_send:
                self.fail_next_send = False
                raise ConnectionError("simulated_drop")

        def stop(self, *_: Any, **__: Any) -> None:
            return None

        def watch_acquisition(self, *, rate_hz: float = 10.0) -> _StreamHandle:
            del rate_hz
            with self._lock:
                is_first = len(self.streams) == 0
                handle = _StreamHandle(slow_exit=is_first)
                self.streams.append(handle)
                return handle

        def stream_sidecar(
            self,
            chunks: Any,
            *,
            live: bool = False,
            on_cancel_handle: Any = None,
            traceparent: str | None = None,
        ) -> dict[str, Any]:
            del live, on_cancel_handle, traceparent
            buf = bytearray()
            run_id = ""
            eof_sha = ""
            eof_seen = False
            for chunk in chunks:
                run_id = chunk.run_id
                if chunk.data:
                    buf.extend(chunk.data)
                if chunk.eof:
                    eof_seen = True
                    eof_sha = chunk.sha256_hex
                    break
            if not eof_seen:
                return {}
            actual_sha = hashlib.sha256(bytes(buf)).hexdigest()
            assert eof_sha == actual_sha
            with self._lock:
                self.committed[run_id] = (bytes(buf), actual_sha)
            return {
                "run_id": run_id,
                "relative_path": f"sidecars/mock/{DEFAULT_RUN_DIR_SIDECAR_FILENAME}",
                "bytes_written": len(buf),
                "sha256_hex": actual_sha,
            }

        def close(self) -> None:
            return None

    sink = _FastReconnectSink()
    arm_in = _ScriptedArmInput()
    arm_in.samples = {
        "left": ArmInputSample(
            "left", Pose("torso", 0.0, 0.0, 0.0), gripped=True, stamp_s=0.0
        )
    }
    session = TeleopSession(
        TIANJI_SHARPA_PROFILE,
        SessionConfig(
            rate_hz=50.0,
            require_grip=True,
            wait_for_server=True,
            reconnect_interval_s=0.02,
            recording=RecordingConfig(enabled=False, stream_sidecar=True),
        ),
        sink,  # type: ignore[arg-type]
        arm_input=arm_in,
    )
    session.start()
    try:
        t = 1.0
        assert _wait_until(
            lambda: (
                session.step(t)
                or True
                and session.connection_state == "connected"
                and len(sink.streams) == 1
            )
        )
        # Drop transport while old watcher thread is still blocked in teardown!
        sink.fail_next_send = True
        t += 0.02
        session.step(t)
        assert session.connection_state == "reconnecting"
        assert old_close_entered.wait(timeout=1.5)

        # Fast reconnect BEFORE old watcher exits!
        def _step_until_reconnected() -> bool:
            nonlocal t
            t += 0.05
            session.step(t)
            return session.connection_state == "connected" and len(sink.streams) == 2

        assert _wait_until(_step_until_reconnected, timeout_s=2.0)

        # Now let the old dying watcher finish unwinding.
        release_old_watcher.set()
        time.sleep(0.05)

        # New watcher must still be alive and auto-follow subsequent episodes.
        assert session._acq_watch_thread is not None
        assert session._acq_watch_thread.is_alive()

        sink.streams[1].push(
            AcquisitionStateEvent(run_id="ep_after_reconnect", state="recording")
        )
        assert _wait_until(lambda: session.attached_run_id == "ep_after_reconnect")
        t += 0.02
        session.step(t)
        sink.streams[1].push(
            AcquisitionStateEvent(run_id="ep_after_reconnect", state="finalizing")
        )
        assert _wait_until(lambda: "ep_after_reconnect" in sink.committed)
        payload, sha = sink.committed["ep_after_reconnect"]
        assert sha == hashlib.sha256(payload).hexdigest()
        records = [json.loads(line) for line in payload.decode("utf-8").splitlines()]
        assert records[0]["run_id"] == "ep_after_reconnect"
    finally:
        release_old_watcher.set()
        session.close()


def test_bind_profile_concurrent_snapshot_no_keyerror_race() -> None:
    """[H3-P0-2] Concurrent snapshot() never sees KeyError during _bind_profile()."""
    from stator_teleop.core import EmbodimentProfile, RobotStateSnapshot

    class _NoopSink:
        def connect(self) -> None:
            return None

        def acquire_lease(self, **_: Any) -> int:
            return 1

        def release_lease(self, **_: Any) -> None:
            return None

        def observe(self, *_: Any) -> RobotStateSnapshot:
            return RobotStateSnapshot()

        def start_servo(self, *_: Any, **__: Any) -> None:
            return None

        def send_servo(self, *_: Any) -> None:
            return None

        def stop(self, *_: Any, **__: Any) -> None:
            return None

        def close(self) -> None:
            return None

    session = TeleopSession(
        None,
        SessionConfig(wait_for_server=False),
        _NoopSink(),  # type: ignore[arg-type]
    )
    empty_profile = EmbodimentProfile(
        name="auto",
        operator_frame="torso",
        arms={},
        hands={},
    )
    stop_readers = threading.Event()
    errors: list[BaseException] = []
    observed_profiles: set[str] = set()
    total_snaps = 0
    obs_lock = threading.Lock()

    def _reader() -> None:
        nonlocal total_snaps
        local_snaps = 0
        local_profiles: set[str] = set()
        while not stop_readers.is_set():
            try:
                snap = session.snapshot()
                local_snaps += 1
                local_profiles.add(snap.profile)
                if snap.profile == TIANJI_SHARPA_PROFILE.name:
                    assert set(snap.arms.keys()) == set(
                        TIANJI_SHARPA_PROFILE.arms.keys()
                    )
                elif snap.profile == "auto":
                    assert snap.arms == {}
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)
                stop_readers.set()
                return
        with obs_lock:
            total_snaps += local_snaps
            observed_profiles.update(local_profiles)

    readers = [threading.Thread(target=_reader, daemon=True) for _ in range(2)]
    for r in readers:
        r.start()
    try:
        for _ in range(120):
            if stop_readers.is_set():
                break
            session._bind_profile(TIANJI_SHARPA_PROFILE)
            assert session.profile.name == TIANJI_SHARPA_PROFILE.name
            session._bind_profile(empty_profile)
            assert session.profile.name == "auto"
    finally:
        stop_readers.set()
        for r in readers:
            r.join(timeout=2.0)

    assert all(not r.is_alive() for r in readers)
    assert errors == []
    assert total_snaps > 0
    assert observed_profiles <= {TIANJI_SHARPA_PROFILE.name, "auto"}


def test_live_sidecar_abort_cancels_stalled_grpc_stream_immediately(
    tmp_path: Path,
) -> None:
    """[H3-P1-1] LiveSidecarStream.abort() cancels a hung StreamSidecar gRPC future immediately."""
    from stator_teleop.sink import LiveSidecarStream

    acq_root = tmp_path / "workcell_runs"
    backend = _TianjiSharpaTestBackend()
    server = StatorServer(backend, acquisition_dir=acq_root)

    first_chunk_arrived = threading.Event()
    release_hung_server = threading.Event()
    orig_stream_sidecar = server._acquisition.stream_sidecar

    def _hung_stream_sidecar(request_iterator: Any) -> Any:
        for _req in request_iterator:
            first_chunk_arrived.set()
            break
        # Deliberately stall response even if client half-closes request_iterator
        release_hung_server.wait(timeout=15.0)
        return orig_stream_sidecar(iter(()))

    server._acquisition.stream_sidecar = _hung_stream_sidecar  # type: ignore[method-assign]

    with server.serve_in_background("127.0.0.1:0") as host:
        with StatorControlSink(
            target=host,
            client_id="teleop_abort_test",
            time_sync_enabled=False,
        ) as sink:
            live_ref: list[LiveSidecarStream] = []

            def _run_live(chunks: Any) -> dict[str, Any]:
                return sink.stream_sidecar(
                    chunks,
                    live=True,
                    on_cancel_handle=live_ref[0].set_cancel_callback,
                )

            live = LiveSidecarStream(
                stream_fn=_run_live,
                run_id="hung_ep_01",
                producer_id="teleop_abort_test",
            )
            live_ref.append(live)
            live.start()
            live.enqueue(b'{"kind":"header","run_id":"hung_ep_01"}\n')
            assert first_chunk_arrived.wait(timeout=2.0)

            try:
                t0 = time.monotonic()
                live.abort(join_timeout_s=0.5)
                elapsed_s = time.monotonic() - t0
                assert elapsed_s < 0.4, f"abort() stalled for {elapsed_s:.3f}s"
                assert live.done is True
                assert live._thread is not None
                assert not live._thread.is_alive()
            finally:
                release_hung_server.set()
