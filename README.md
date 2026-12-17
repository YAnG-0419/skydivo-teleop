# stator-teleop

Zero-ROS human teleoperation, input retargeting, and operator interaction layer for the Stator stack.

`stator-teleop` runs on the operator host (Linux/macOS) as a pure-Python `uv` package and communicates with any `stator_control_server` workcell (physical robot or MuJoCo simulation) strictly over `stator.api.v1` gRPC.

## Franka-Wuji Browser Console (Skydivo-Ready)

Single-window 54-DOF workstation for dual Franka FR3 arms + dual Wuji Hand 2 hands + three RGB cameras (`cam_head`, `cam_wrist_left`, `cam_wrist_right`):

- **Dual-arm 6DoF & 7-axis control**: Calibrated `cam_head` (`fr3-cam0-eye-to-hand-20260919`, [configs/franka_wuji_car_calibration.yaml](configs/franka_wuji_car_calibration.yaml)) and `arm_base` FK/IK ([mapping/fr3.py](src/stator_teleop/mapping/fr3.py)), discrete check-before-move, **one-click real-time 30 Hz servo (`开始控制`)**, and **2D + Z + Yaw mouse joystick** control.
- **Persistent Wuji hand presets**: Save, annotate with remarks, manage, and apply 20-DOF / 40-DOF / bilateral hand poses via UI or `/api/v1/hand_presets` ([session/hand_presets.py](src/stator_teleop/session/hand_presets.py)).
- **Low-latency 3-camera WebRTC**: Optional `[webrtc]` transport ([cli/console/webrtc.py](src/stator_teleop/cli/console/webrtc.py)) multiplexing all three cameras over a single `RTCPeerConnection` (H.264/VP8, zero-bandwidth zoom reuse) with shared background frame caching and automatic HTTP JPEG fallback.
- **Skydivo versioned HTTP API**: `/api/v1/state`, `/api/v1/ik`, `/api/v1/move`, `/api/v1/move_pose`, `/api/v1/live/{start,stop,target,jog}`, `/api/v1/unlock`, `/api/v1/stop`, `/api/v1/hand_presets`, and `/api/v1/webrtc/offer`.

```bash
# Offline demo (with WebRTC):
uv sync --frozen --extra webrtc
uv run --frozen --extra webrtc stator-teleop console

# Connected live control station:
uv run --frozen --extra webrtc stator-teleop console \
  --target 127.0.0.1:50051 \
  --control-config /path/to/control-policy.json \
  --calibration configs/franka_wuji_car_calibration.yaml
```

Open `http://127.0.0.1:8787/` (or forward `:8787` over SSH). See [docs/franka-wuji-console.md](docs/franka-wuji-console.md) for the complete operator guide, calibration notes, WebRTC/SSH setup, and Skydivo HTTP API.

## Architecture (Plumb-Enforced Acyclic Layers)

```text
src/stator_teleop/
├── core/        # Layer 1: pure domain types, profiles, joint limits, config (zero I/O)
├── mapping/     # Layer 2: pure NumPy math — SE(3), FR3 FK/Jacobian/IK, filters, retargeters
├── inputs/      # Layer 3: read-only non-blocking input adapters (GELLO, PICO, Manus, observations)
├── sink/        # Layer 4: single gRPC/Stator transport boundary (stator.api.v1, leases, servo, images)
├── session/     # Layer 4: teleop FSM, console controller, 30 Hz live servo, poses, hand presets
└── cli/         # Layer 5: CLI entrypoints, TUI, and browser console HTTP + optional WebRTC server
```

All boundaries are verified by `just check` (`ruff` + `plumb check --audit-rules` + `pytest`).

## Repository Boundaries

### In Scope
- **Read-only human input adapters (`inputs/`)**: Non-blocking operator arm, hand, and discrete trigger adapters.
- **Pure retargeting and filtering math (`mapping/`)**: Frame transforms, SE(3)/joint filtering, incremental/joint arm mapping, and hand retargeters.
- **Session FSM & gRPC control sink (`session/`, `sink/`)**: Multi-resource leasing, clutching/takeover, episode recording, and raw-input sidecar streaming.

### Explicitly Out of Scope
- **ROS 2 & robot controllers**: Hardware bridges, controllers, collision avoidance, and watchdog stops live in `stator-workcell`.
- **ML / VLM / Perception**: Autonomous orchestration, inference, and perception live in `stator-agent` and Plane 2 services.
- **Bilateral force-feedback closed loops**: High-rate 500 Hz–1 kHz torque/haptic control loops live in C++ controllers inside `stator-workcell`.

## Supported Devices & Embodiments

- **Embodiments**: Run `uv run --frozen stator-teleop list-profiles` (or `--profile auto` for dynamic `Describe()` discovery).
- **Devices & retargeters**: Run `uv run --frozen stator-teleop list-devices` for supported arm inputs, hand inputs, hand retargeters, and triggers.
- **Operator controls**: PICO VR supports `--pico-calibrate-heading` (right `A`/`B`) and `--trigger pico` (`X=record_toggle`, `Y=episode_discard`); calibrate GELLO leader arms via `stator-teleop calibrate-gello`.

## Quickstart

```bash
just sync
just check
```

Check a live workcell gateway (physical or MuJoCo simulation):

```bash
uv run --frozen stator-teleop check-station --target localhost:50051 --profile tianji-sharpa
```

Run synthetic teleop against a headless Tianji-Sharpa MuJoCo simulation:

```bash
# In stator-workcell (Terminal 1):
#   just plant tianji-sharpa mujoco --headless --no-cameras
# In stator-workcell (Terminal 2):
#   just up tianji-sharpa mujoco control_mode:=cartesian_pose start_image:=false start_recorder:=true

uv run --frozen stator-teleop run \
  --target localhost:50051 \
  --profile tianji-sharpa \
  --arm-input synthetic \
  --hand-input synthetic \
  --duration-s 3.0 \
  --record
```

Calibrate a GELLO leader arm ($\pi/2$ offset rounding + optional gripper) into YAML and run with `--gello-config` (templates in [configs/gello_franka_duo.example.yaml](configs/gello_franka_duo.example.yaml) and [configs/gello_ur6.example.yaml](configs/gello_ur6.example.yaml)):

```bash
uv run --frozen stator-teleop calibrate-gello \
  --preset franka7 \
  --side left \
  --port /dev/serial/by-id/usb-ROBOTIS_OpenRB-150_... \
  --output configs/my_gello.yaml

uv run --frozen stator-teleop run \
  --target localhost:50051 \
  --profile franka-wuji \
  --arm-input gello \
  --gello-config configs/my_gello.yaml \
  --hand-input manus
```

Run Tianji-Wuji teleop with PICO VR controllers (headset yaw heading calibration via `A`/`B`, recording toggle/discard via `X`/`Y`) and Manus MetaGloves:

```bash
uv sync --frozen --extra pico --extra manus --extra wuji
uv run --frozen stator-teleop run \
  --target localhost:50051 \
  --profile tianji-wuji \
  --arm-input pico \
  --pico-calibrate-heading \
  --hand-input manus \
  --trigger pico \
  --trigger keyboard
```

Run LimX TRON2A + Wuji Hand 2 teleop with PICO VR controllers (`servo_pose` in `base_Link`) and Manus MetaGloves (2-DOF head is held fixed in Phase 1 and head teleop is deferred):

```bash
uv run --frozen stator-teleop check-station --target localhost:50051 --profile tron2a-wuji
uv run --frozen stator-teleop run \
  --target localhost:50051 \
  --profile tron2a-wuji \
  --arm-input pico \
  --pico-calibrate-heading \
  --hand-input manus \
  --trigger pico \
  --trigger keyboard
```
