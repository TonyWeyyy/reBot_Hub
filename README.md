# ReBot Hub v3.0 — B601-RS 具身智能统一平台

> **v3.0.0** · `2026-12-26` · 面向 **Seeed Studio reBot Arm B601-RS** 的独立、插件化全栈具身智能控制与研发工作站

<p align="center">
  <img src="docs/media/rebot_hub_v3_demo.gif" alt="ReBot Hub v3.0 工作站演示" width="900" />
</p>

面向 **Seeed Studio reBot Arm B601-RS**（6-DoF 无抱闸 RobStride MIT 力控机械臂 + 双指 4×8 DFRobot SEN0705 触觉阵列 + Orbbec Gemini 2 / Gemini 305 或 RealSense D435i / D405 腕部 RGB-D 相机）的独立、插件化全栈机器人平台。

当前默认工作站装配：**自研触觉夹爪 V13.1 + Orbbec Gemini 2 + V1 15° 支架 + 双侧 SEN0705**（编译模型哈希 `6ef3290d0bf0`，装配编译器 v9；实测夹爪行程 `0°–310°`）。

[更新日志](CHANGELOG.md) · [阶段状态总览](docs/PROJECT_STATUS.md) · [无级触觉力控说明](docs/STEPLESS_TACTILE.md) · [工作站升级记录](docs/WORKSTATION_UPGRADE_20261226.md) · [Agent 使用与开发指南](docs/AGENT_GUIDE.md) · [分步操作手册](docs/RUNBOOK_STEP_BY_STEP.md)

## v3.0 核心亮点

- **L0/L1/L2 实时安全架构与网关运动授权**：受保护真机请求采用 HTTP 428 本机审批确认卡、一次性消费与连续控制心跳，拒绝与中止分离；普通任务移除固定右墙边界副作用，保留重力标定路径安全规划与独立急停看门狗。
- **双指触觉力控体系（L1–L6 + 无级 AUTO）**：统一系统设置、五联监控与视觉抓取的力控偏好，提供渐进式 6 步触觉标定向导（1–3 必做解锁热重载，4–6 可选可跳过），强化单指偏载、滑移、过压与失联保护；开放视觉抓取通用与杯体独立 XYZ 补偿参数。
- **按需视觉生命周期与动态 6D 追踪**：打开工作站不常驻后台目标检测模型，按功能按需加载与释放；重构动态 6D 位姿追踪流程，同时支持无模型 ICP+ESKF 与 FoundationPose 双方案、`LOCKED`/`PREDICTING` 同帧 HUD 及动态 CBF 避障抓放。
- **现代 Studio 工作站与双轨 ReAct Agent**：升级 9 大功能面板视觉层级与动态质感（五联监控、3D 数字孪生、技能库、混合任务图、URDF 硬件装配、电机与总线、标定与调参、ML & RL 工坊、黑盒与设置），配合 V15 双向数字孪生、V14 高帧率手掌追踪、拖动示教、26 个具身技能与桌面/移动端协同。
- **运行日志、故障诊断与定时清理（v2）**：记录结构化事件与故障前后事故快照，内置中文根因诊断报告引擎、跨进程链路追踪（`trace_id` / `op_id` / `run_id`）及脱敏导出；支持持久化定时留存与轮转清理策略（默认 14 天 / 30 会话 / 2 GB / 30 分钟巡检），保护活跃会话、置顶会话、手动归档及 MCAP/标定资产。

## 文档索引

| 文档 | 内容说明 |
| --- | --- |
| [`CHANGELOG.md`](CHANGELOG.md) | v1.0 → v3.0.0 版本变更日志 |
| [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) | 架构图、10 个核心包 / 5 组插件 / 26 个技能 / 7 个隔离 Worker / 312 条网关路由清单与验收边界 |
| [`docs/STEPLESS_TACTILE.md`](docs/STEPLESS_TACTILE.md) | V13.1 六档（L1–L6）与无级 AUTO 触觉力控操作、开关说明、异常处理与离线复核 |
| [`docs/WORKSTATION_UPGRADE_20261226.md`](docs/WORKSTATION_UPGRADE_20261226.md) | 运动授权、任务图隔离、感知/控制/Agent/平台升级边界与回归数据 |
| [`docs/HUB_COMMISSIONING_ZH.md`](docs/HUB_COMMISSIONING_ZH.md) | 现场调试与验收说明 |
| [`docs/AGENT_GUIDE.md`](docs/AGENT_GUIDE.md) | ReBot Agent 五类模式、8 组工具、知识库索引、多会话记忆与 Bubblewrap 隔离开发 |
| [`docs/RUNBOOK_STEP_BY_STEP.md`](docs/RUNBOOK_STEP_BY_STEP.md) | Phase 0 实机验收打卡、Phase 1–4 启动流程、常用命令与故障排查、重力标定路径现场验收 |
| [`docs/HARDWARE_ASSEMBLY.md`](docs/HARDWARE_ASSEMBLY.md) | 硬爪 / 软爪 / V13.1 与 4 款腕部相机换装流程、分件称重与标定隔离、URDF/MJCF 生成与回滚 |
| [`docs/wrist_mounts.md`](docs/wrist_mounts.md) | 4 款 CAD 支架与 7 组相机配对（共 24 套装配）的参数表、预览图、离线校验报告与[模型包](docs/B601-RS-wrist-models.zip) |
| [`docs/WORKCELL_SAFETY_V13.md`](docs/WORKCELL_SAFETY_V13.md) | V15 双向数字孪生、工作空间边界、V14 手掌追踪 60 FPS 要求、V13.1 双指触觉阈值 |
| [`docs/TEACH_PATHS.md`](docs/TEACH_PATHS.md) | 交互式拖动示教录制（`Space` / `G` / `Enter`）、`teach_paths/` 存储、影子预演与真机回放接口 |
| [`docs/YAHBOOM_REBOT_FIRMWARE_GUIDE.md`](docs/YAHBOOM_REBOT_FIRMWARE_GUIDE.md) | Yahboom YB-MAE01 (CI1302) 离线语音模块刷入 ReBot 专属原生词条指南 |
| [`docs/V212.md`](docs/V212.md) · [`docs/V211.md`](docs/V211.md) · [`docs/V21.md`](docs/V21.md) | v2.1–v2.1.2 历史排查、追踪说明与现场验收记录 |

## 目录结构

```text
rebot_hub/
├── packages/          # 10 个核心 Python 包（contracts, rt/sensor daemon, core, urdf_studio, gateway[312 路由], agent, voice, mlops, rl）
├── plugins/           # 5 组功能插件（calibration, force_control, grasp, perception, teleop）
├── skills/            # 26 个具身技能（SKILL.md + workflow.yaml）
├── workers/           # 7 个版本隔离的外部 Worker 清单（lerobot_v2/v3/vnext, groot, foundationpose, vllm, rl_sim）
├── apps/              # Web Studio（React/Three.js）、desktop-tauri、mobile-capacitor 及共享 sdk/ui-kit/graph-editor
├── configs/           # hub.yaml、assets.yaml、workers.yaml、语音词表与 4 套硬件 profile
├── scripts/           # 环境构建、资产初始化、桌面入口、CAD/支架导出、基准与离线验证脚本
├── docs/              # 文档、演示动图（docs/media/）、腕部支架清单（wrist_catalog.json）与离线模型包
└── tests/             # 72 个 pytest 测试模块与故障复盘 fixtures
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

## 运行日志与存储清理 CLI

在 Web 端「黑盒与设置 → 运行日志与诊断 → 存储与清理」可可视化查看配额、预览清理项、置顶保护重要会话或调整定时策略；也可通过 CLI 操作：

```bash
# 查看会话列表、汇总与自动中文根因诊断报告
.envs/hub/bin/rebot logs list
.envs/hub/bin/rebot logs summary
.envs/hub/bin/rebot logs diagnose --refresh

# 查看或调整持久化留存清理策略（默认 14 天 / 30 会话 / 2048 MB / 30 分钟巡检）
.envs/hub/bin/rebot logs policy
.envs/hub/bin/rebot logs policy --enable --days 14 --keep 30 --max-mb 2048 --interval-min 30

# 预览或执行日志清理（支持置顶保护 / 删除指定会话）
.envs/hub/bin/rebot logs clean --dry-run
.envs/hub/bin/rebot logs clean --pin <session_id>
.envs/hub/bin/rebot logs clean --yes
```

## 离线验证与前端构建

```bash
# RT 实时核心、故障注入与日志开销检查
.envs/rt/bin/pytest -v tests/test_rt_daemon_core.py tests/test_rt_fault_injection.py tests/test_rt_logging_overhead_and_incidents.py

# Hub 全量测试
.envs/hub/bin/python -m pytest -q --tb=short

# 静止模拟工况控制周期与无级触觉基准
.envs/rt/bin/python scripts/verify_workcell_offline.py
.envs/rt/bin/python scripts/benchmark_tactile_offline.py

# Web 与移动端 TypeScript 检查、生产构建及离屏布局巡检
(cd apps && npm run typecheck && npm run build)
.envs/desktop/bin/python -B scripts/check_workstation_layout.py
```

> 提示：真机运动前须完成 [工作站安全与验收](docs/WORKCELL_SAFETY_V13.md) 与 [重力标定路径现场验收](docs/RUNBOOK_STEP_BY_STEP.md#重力标定路径现场验收)，离线验证结果不能直接代替现场实测与独立急停。
