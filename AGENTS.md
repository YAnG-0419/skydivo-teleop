# stator-teleop

## Commands

- Run `just check` before every commit or handoff.

## Judgment calls & boundaries

- Keep input adapters strictly read-only; never expose torque/haptic write loops here (bilateral 500 Hz–1 kHz force feedback belongs in `stator-workcell` C++ controllers).
- Keep all robot motion commands and recording flowing through `StatorControlSink` (`stator-client`); never bypass `stator_control_server` with raw ROS topics.
