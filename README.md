# ReBot Hub — B601-RS Embodied AI Unified Platform

Independent, plugin-based full-stack robotics platform for **Seeed Studio reBot Arm B601-RS** (6-DoF no-brake RobStride MIT force-control arm + dual-finger 4×8 DFRobot SEN0705 tactile arrays + Orbbec Gemini 2 / Gemini 305 or RealSense D435i / D405 RGB-D cameras).

[硬件换装与校准指南](docs/HARDWARE_ASSEMBLY.md) · [V13 + Gemini 2 仿真预览](docs/v13_gemini2_mujoco.png)

## Quick Start (Phase 0)

```bash
# 1. Initialize read-only external asset symlinks at /home/tony/wey/rebot_assets
bash scripts/setup_assets.sh

# 2. Build 100% standalone project-local uv environments (.envs/rt & .envs/hub)
bash scripts/setup_envs.sh

# 3. Run full diagnostics
.envs/hub/bin/rebot doctor --check

# 4. Run full Phase 0 offline/MuJoCo verification suite
.envs/rt/bin/pytest -v tests/test_rt_daemon_core.py tests/test_rt_fault_injection.py
.envs/hub/bin/pytest -v tests/test_contracts_and_shm.py tests/test_urdf_studio.py tests/test_sensor_daemon.py tests/test_calibration_and_autotuner.py
```

## 真机版 CAN 自动初始化

连接 USB-CAN 后打开 **ReBot Hub Studio (Real B601-RS)**。真机版默认检查 `can0`，接口为 DOWN 时自动配置 1 Mbps 并拉起，首次需要配置时由 Ubuntu 弹窗授权。已就绪的接口直接复用。电机保持失能。

在「电机与总线 → CAN 总线管理」可查看七轴反馈、开关自动初始化或在插入适配器后手动重试。详见 [SocketCAN 操作和故障排查](docs/RUNBOOK_STEP_BY_STEP.md#socketcan)。

## Documentation

- [分步操作手册与后续开发路线图 (`docs/RUNBOOK_STEP_BY_STEP.md`)](docs/RUNBOOK_STEP_BY_STEP.md) — 包含 Phase 0 实机验收打卡步骤（串口权限、只读探针、Gemini 305/触觉接入、键盘急停演练、URDF 自动装配、MIT `kp`/`kd` 自动调参）以及 Phase 1–3 完整实施清单。
