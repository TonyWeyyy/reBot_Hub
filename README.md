# ReBot Hub v2.0 — B601-RS 具身智能统一平台

> **v2.0（2026-12-23）重点升级**：完成 10 大核心功能全面排查与重构——**手掌追踪 J7 安全隔离 + 3 档夹爪速度 + L0 无条件右墙屏障**、**数字孪生 V15 双模式（预演执行 + ARM 实时联动）**、**TCP 定点拖动引导锚点向导**、**12-DoF SE(3) ESKF + 完整 6D 相机 HUD 叠加 + FoundationPose :5055 托管客户端**、**全景桌面扫描修复（上限 8 视角/删清/深度融合）**、**人机柔顺递物完整闭环（多命名递物点 + CBF/触觉 + 松手前 `gripper_force_release`）**、**视触觉抓放 V13.1 指尖对中（`+11.56 mm`）+ 清零全部自动填目标 + 参数微调工具 + 全局打开夹爪**、**多物智能分拣（VLM Qwen3-VL SoM + 规则兜底 + 2×N 槽位网格 + `force_tier="auto"` 动态柔顺重路由）**、**MIT `kp/kd` 双向近远位验证与 `_nominal_*` 原子应用/6 轴报告**、**夹爪触觉闭环自检与渐进式 6 步触觉标定向导（热重载 `tactile_v13_calib.json`）**。

面向 **Seeed Studio reBot Arm B601-RS**（6-DoF 无抱闸 RobStride MIT 力控机械臂 + 双指 4×8 DFRobot SEN0705 触觉阵列 + Orbbec Gemini 2 / Gemini 305 或 RealSense D435i / D405 腕部 RGB-D 相机）的独立、插件化全栈机器人平台。

当前默认工作站装配：**自研触觉夹爪 V13.1 + Orbbec Gemini 2 + V1 15° 支架 + 双侧 SEN0705**（编译模型哈希 `6ef3290d0bf0`，装配编译器 v9）。

[阶段状态总览](docs/PROJECT_STATUS.md) · [Agent 使用与开发指南](docs/AGENT_GUIDE.md) · [分步操作手册](docs/RUNBOOK_STEP_BY_STEP.md) · [硬件换装与校准](docs/HARDWARE_ASSEMBLY.md) · [腕部支架与离线验收](docs/wrist_mounts.md) · [工作站安全与验收](docs/WORKCELL_SAFETY_V13.md) · [拖动示教与路径回放](docs/TEACH_PATHS.md)

## 文档索引

| 文档 | 内容说明 |
| --- | --- |
| [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) | 架构图、10 个核心包 / 5 组插件 / 25 个技能 / 7 个隔离 Worker 清单、里程碑变更、API 与验收边界 |
| [`docs/AGENT_GUIDE.md`](docs/AGENT_GUIDE.md) | ReBot Agent 五类模式、8 组工具、知识库索引、多会话记忆、按次联网/云端授权与 Bubblewrap 隔离开发 |
| [`docs/RUNBOOK_STEP_BY_STEP.md`](docs/RUNBOOK_STEP_BY_STEP.md) | Phase 0 实机验收打卡、Phase 1–4 启动流程、常用命令与故障排查、重力标定路径现场验收、总进度表 |
| [`docs/HARDWARE_ASSEMBLY.md`](docs/HARDWARE_ASSEMBLY.md) | 硬爪 / 软爪 / V13.1 与 4 款腕部相机换装流程、分件称重与标定隔离、URDF/MJCF 生成与回滚 |
| [`docs/wrist_mounts.md`](docs/wrist_mounts.md) | 4 款 CAD 支架与 7 组相机配对（共 24 套装配）的参数表、预览图、Pinocchio/MuJoCo 离线校验报告与[模型包](docs/B601-RS-wrist-models.zip) |
| [`docs/WORKCELL_SAFETY_V13.md`](docs/WORKCELL_SAFETY_V13.md) | V15 双向数字孪生、右侧 340 mm 工作空间边界、V14 手掌追踪 60 FPS 要求、V13.1 双指触觉 L1–L6 阈值 |
| [`docs/TEACH_PATHS.md`](docs/TEACH_PATHS.md) | 交互式拖动示教录制（`Space` / `G` / `Enter`）、`teach_paths/` 存储、影子预演与真机回放接口 |
| [`docs/YAHBOOM_REBOT_FIRMWARE_GUIDE.md`](docs/YAHBOOM_REBOT_FIRMWARE_GUIDE.md) | Yahboom YB-MAE01 (CI1302) 离线语音模块刷入 ReBot 专属原生词条指南 |

## 目录结构

```text
rebot_hub/
├── packages/          # 10 个核心 Python 包（contracts, rt/sensor daemon, core, urdf_studio, gateway, agent, voice, mlops, rl）
├── plugins/           # 5 组功能插件（calibration, force_control, grasp, perception, teleop）
├── skills/            # 25 个具身技能（SKILL.md + workflow.yaml）
├── workers/           # 7 个版本隔离的外部 Worker 清单（lerobot_v2/v3/vnext, groot, foundationpose, vllm, rl_sim）
├── apps/              # Web Studio（React/Three.js）、desktop-tauri、mobile-capacitor 及共享 sdk/ui-kit/graph-editor
├── configs/           # hub.yaml、assets.yaml、workers.yaml、语音词表与 4 套硬件 profile
├── scripts/           # 环境构建、资产初始化、桌面入口、CAD/支架导出与离线验证脚本
├── docs/              # 文档、腕部支架验收清单（wrist_catalog.json）与离线模型包
└── tests/             # 39 个 pytest 测试模块与故障复盘 fixtures
```

## 快速开始

```bash
# 1. 初始化只读外部资产软链接（默认 /home/tony/wey/rebot_assets）
bash scripts/setup_assets.sh

# 2. 构建完全独立的项目本地 uv 环境（.envs/rt 与 .envs/hub）
bash scripts/setup_envs.sh

# 3. 环境与硬件体检
.envs/hub/bin/rebot doctor --check

# 4. 离线编译当前工作站 URDF / MJCF
.envs/hub/bin/rebot urdf build --profile b601_rs_workstation

# 5. 启动全栈仿真 Web Studio（无硬件可运行）
.envs/hub/bin/rebot up --profile b601_rs_workstation --backend mujoco --mock-sensors --port 8080
```

## 真机版 CAN 自动初始化

连接 USB-CAN 后打开 **ReBot Hub Studio (Real B601-RS)**。真机版默认检查 `can0`，接口为 DOWN 时自动配置 1 Mbps 并拉起，首次需要配置时由 Ubuntu 弹窗授权。已就绪的接口直接复用，电机保持失能。

在「电机与总线 → CAN 总线管理」可查看七轴反馈、开关自动初始化或在插入适配器后手动重试。详见 [SocketCAN 操作和故障排查](docs/RUNBOOK_STEP_BY_STEP.md#step-03--socketcan-can0-与-7-轴电机只读探针零力矩安全检查)。

## 离线验证与前端构建

```bash
# RT 实时核心与故障注入
.envs/rt/bin/pytest -v tests/test_rt_daemon_core.py tests/test_rt_fault_injection.py

# Hub 核心、装配、示教、手掌追踪与右墙/重力验收等全量测试
.envs/hub/bin/python -m pytest -q --tb=short

# 静止模拟工况控制周期检查
.envs/rt/bin/python scripts/verify_workcell_offline.py

# Web 与移动端 TypeScript 检查及生产构建
(cd apps && npm run typecheck && npm run build)
```

> 提示：真机运动前须完成 [工作站安全与验收](docs/WORKCELL_SAFETY_V13.md) 与 [重力标定路径现场验收](docs/RUNBOOK_STEP_BY_STEP.md#重力标定路径现场验收)，离线验证结果不能直接代替现场实测与独立急停。
