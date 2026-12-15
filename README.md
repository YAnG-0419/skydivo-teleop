# stator-teleop

Zero-ROS human teleoperation, input retargeting, and operator interaction layer for the Stator stack.

`stator-teleop` runs on the operator host (Linux/macOS) as a pure-Python `uv` package and communicates with any `stator_control_server` workcell (physical robot or MuJoCo simulation) strictly over `stator.api.v1` gRPC.

## Franka-Wuji browser console

Run `uv run --frozen stator-teleop console` and open `http://127.0.0.1:8787/` for the offline 54-axis demo. Add `--target 127.0.0.1:50051` for read-only joint feedback and three RGB cameras. See the [operator guide and Skydivo HTTP API](docs/franka-wuji-console.md) for SSH access, station configuration, and explicit control mode.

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
