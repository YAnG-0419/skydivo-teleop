# stator-teleop

Zero-ROS human teleoperation, retargeting, and operator interaction layer over `stator.api.v1`. See [README.md](README.md) for package boundaries and quickstart commands.

## Commands

- Manage deps via `pyproject.toml` and `uv.lock`; run workflows through `just` (`uv run --frozen`).
- Run `just check` (format, lint, `plumb check --audit-rules`, `pytest`) before every commit or handoff.

## Judgment calls & boundaries

- Keep input adapters strictly read-only; never expose torque/haptic write loops here (bilateral 500 Hz–1 kHz force feedback belongs in `stator-workcell` C++ controllers).
- Keep all robot motion commands and recording flowing through `stator-client` (`Lease`, `ServoSession`, `Stop`, `DataAcquisitionService`, `StreamSidecar`); never bypass `stator_control_server` with raw ROS topics.
- Keep `core/` and `mapping/` pure and I/O-free so retargeting and safety math stay unit-testable without hardware or network dependencies.

## Enforced rules

| Boundary / invariant | Enforcer |
| --- | --- |
| Zero ROS, zero ML, zero haptic/force-control imports (`TELEOP001`–`TELEOP003`) | `just arch-check` (`plumb.toml`) |
| Acyclic Shearing Layers L0→L5 (`TELEOP004`–`TELEOP010`) | `just arch-check` (`plumb.toml`) |
| Non-blocking `poll()` / `step()` control loops (`TELEOP011`) | `just arch-check` (`tools/teleop_rules.py`) + `tests/test_nonblocking_contract.py` |
| Python formatting and lint | `just format-check` / `just lint` (`ruff.toml`) |
| Markdown links & documented `just` recipes (`DOC001`–`DOC002`) | `just arch-check` (`plumb.toml`) |
