# stator-teleop

Zero-ROS human teleoperation, input retargeting, and operator interaction layer for the Stator stack.

`stator-teleop` runs on the operator host (Linux/macOS/Windows) as a pure-Python `uv` package and communicates with any `stator_control_server` workcell (physical robot or MuJoCo simulation) strictly over `stator.api.v1` gRPC.

## Repository Boundaries

### In Scope
- **Read-only human input adapters (`inputs/`)**: Pico VR (`xrobotoolkit_sdk`), AvatarEXO wireless Sharpa glove (`zenoh`), synthetic operator, and unified discrete triggers (USB foot pedal, keyboard, scripted triggers).
- **Pure retargeting and incremental pose math (`mapping/`)**: OpenXR-to-`torso` basis transform, grip hysteresis, SE(3) One-Euro filter, anchor-based incremental Cartesian mapping, and 22-DOF Sharpa hand joint normalization.
- **Session state machine & gRPC control sink (`session/`, `sink/`)**: Multi-resource `Lease` (`"body"`, `"recording"`) / `Takeover` management, clutch anchoring via `observe()`, `ServoSession` streaming, Bronze Medallion episode recording via typed `DataAcquisitionService`, and raw-input `teleop_input.jsonl` sidecar streaming via `StreamSidecar`.

### Explicitly Out of Scope (Enforced by `plumb.toml`)
- **Zero ROS 2**: Never import `rclpy`, `ros2_control`, `sensor_msgs`, or `geometry_msgs` (`TELEOP001`). Hardware bridges, controllers, collision avoidance, and watchdog stops live in `stator-workcell`.
- **Zero ML / VLM / Perception**: Never import `torch`, `jax`, `transformers`, or perception models (`TELEOP002`). Autonomous orchestration and perception live in `stator-agent`.
- **No bilateral force-feedback closed loops**: Input adapters are strictly read-only (`TELEOP003` forbids `*.haptic` / `*.force_control` imports). Sub-millisecond 500 Hz–1 kHz bilateral torque/haptic loops must run in C++ `ros2_control` controllers inside `stator-workcell`.
- **Non-blocking control loop (`TELEOP011`)**: `poll()` and `step()` under `inputs/` and `session/` must never invoke blocking sleeps, serial/Dynamixel I/O, or blocking socket reads (enforced by [tools/teleop_rules.py](tools/teleop_rules.py) and `BackgroundPoller`).
- **No hardware vendor SDK wrappers**: Low-level vendor drivers live in `litchi_hardware` or dedicated native SDKs (`litchi-glove-sdk`).

## Internal Shearing Layers

Imports flow strictly downward (enforced by `TELEOP004`–`TELEOP010` in [plumb.toml](plumb.toml)):

```text
L5  cli/        Thin CLI entry point (stator-teleop)
L4  session/    TeleopSession FSM (clutch, takeover, episode recording)
    sink/       StatorControlSink (stator-client gRPC) + raw-input sidecar
L3  inputs/     Read-only InputAdapter & TriggerSource (pico, avatar_exo, pedal, synthetic)
L2  mapping/    Pure SE(3) One-Euro, incremental pose map, Sharpa 22-DOF map
L1  core/       Pure immutable domain types, configs, Tianji-Sharpa profile
L0  _version.py Package version constant
```

## Supported Devices & Embodiments

- **Embodiments (`stator-teleop list-profiles`)**:
  - `tianji-sharpa`: Tianji dual-arm Cartesian (`servo_pose` in `torso`) + dual 22-DOF Sharpa hands (`servo_joint`).
  - `tianji-wuji`: Tianji dual-arm Cartesian (`servo_pose` in `torso`) + dual 20-DOF Wuji Hand 2 hands (`servo_joint` in `rad` with Wuji Hand 2 URDF joint limits).
  - `tron2a-wuji`: LimX Dynamics TRON2A dual-arm Cartesian (`servo_pose` in `base_Link` → `TCP_Link_L`/`TCP_Link_R`) + dual 20-DOF Wuji Hand 2 hands (`servo_joint` in `rad` with Wuji Hand 2 URDF joint limits; 54 active DOF; 2-DOF head is held fixed in Phase 1 and head teleop is deferred).
  - `franka-sharpa`: Dual FR3 7-DOF joint-space (`servo_joint`) + dual 22-DOF Sharpa hands.
  - `franka-wuji`: Dual FR3 7-DOF joint-space (`servo_joint`) + dual 20-DOF Wuji Hand 2 hands (`rad`).
  - `franka-lsharpa-rg20`: Dual FR3 7-DOF joint-space (`servo_joint`) + left 22-DOF Sharpa (`rad`) + right 16-DOF Linker G20 (`normalized [0,1]`).
  - `ur6-joint`: Dual UR 6-DOF joint-space (`servo_joint`).
  - `ur5e-o30i` / `ur7e-o30i`: Dual UR5e/UR7e 6-DOF joint-space (`servo_joint`) + dual 20-DOF LinkerHand O30i (`normalized [0,1]`).
  - `ur5e-left-o30i` / `ur5e-right-o30i`: Single-arm UR5e 6-DOF joint-space + single 20-DOF LinkerHand O30i.
- **Arm Inputs**: Pico VR (`xrobotoolkit-sdk` via `--extra pico`, optional headset yaw heading calibration with `--pico-calibrate-heading`: right `A` calibrates, right `B` recalibrates), GELLO (`gello` / `gello-franka` 7-DOF & `gello-ur` 6-DOF read-only Dynamixel Protocol 2.0 with `BackgroundPoller`, startup torque-disable `TORQUE_ENABLE=0`, optional gripper channel, YAML calibration via `calibrate-gello`, and leader/follower alignment gate), Synthetic Cartesian & Joint operators.
- **Hand Inputs**: AvatarEXO wireless Sharpa glove (`zenoh`), Manus MetaGlove (`litchi-hardware-manus` → 25-keypoint `HumanHandFrame`), Litchi self-developed glove (`litchi_glove_sdk` 21/25-keypoint → `HumanHandFrame`), Synthetic Sharpa & Synthetic Skeleton hands.
- **Hand Retargeters (`stator-teleop list-devices`)**: `auto`, `sharpa-direct`, `direct-joint`, `sharpa-skeleton` (22-DOF rad), `wuji-skeleton` (20-DOF rad), `linker_g20-skeleton` (16-DOF `[0,1]`), `linker_o30i-skeleton` (20-DOF `[0,1]`).
- **Trigger Sources**: PICO VR buttons (`--trigger pico`: `X=record_toggle`, `Y=episode_discard`), USB foot pedal (`evdev`), Keyboard, Scripted triggers (`CLUTCH_HOLD`, `CLUTCH_RELEASE`, `RECORD_TOGGLE`, `EPISODE_START`, `EPISODE_SUCCESS`, `EPISODE_DISCARD`, `TAKEOVER`, `STOP`, `MODE_NEXT`).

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
uv sync --frozen --extra pico --extra manus
uv run --frozen stator-teleop run \
  --target localhost:50051 \
  --profile tianji-wuji \
  --arm-input pico \
  --pico-calibrate-heading \
  --hand-input manus \
  --trigger pico \
  --trigger keyboard
```

Run LimX TRON2A + Wuji Hand 2 teleop with PICO VR controllers (`servo_pose` in `base_Link`) and Manus MetaGloves (or `--hand-input litchi-glove`; 2-DOF head is held fixed in Phase 1 and head teleop is deferred):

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
