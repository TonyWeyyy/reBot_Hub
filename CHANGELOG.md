# Changelog

All notable changes to **ReBot Hub** are documented in this file.

## [3.0.0] - 2026-12-26

### Highlights
- **双指触觉力控体系升级**：支持六档力控（L1–L6）与无级 AUTO 力控统一偏好与实时微调，完善渐进式 6 步触觉标定向导（1–3 必做解锁热重载，4–6 可选可跳过），强化单指偏载、滑移、过压、接触丢失及失联保护。
- **按需视觉生命周期与动态 6D 追踪**：相机检测模型改为按需加载与释放（默认打开工作站不常驻后台检测），避免模型抢占与效果冲突；重构动态 6D 位姿追踪流程，同时支持无模型 ICP+ESKF 与 FoundationPose 双方案及动态 CBF 避障抓放。
- **网关运动授权与安全架构收紧**：落地本机审批确认卡（HTTP 428）、一次性消费与连续控制心跳，拒绝与中止分离；普通任务移除固定右墙边界副作用，保留重力标定路径安全规划与独立急停看门狗。
- **工作站交互与任务图完善**：升级整体视觉层级与动态交互质感，优化力控模式选择器、视觉抓取参数配置（通用与杯体独立 XYZ 补偿）、MCAP 录像管理（支持删除）、技能库积木衔接契约校验与混合任务图运行隔离。
- **运行日志、故障诊断与定时清理系统（v2）**：引入结构化运行事件、故障前后事故快照、根因诊断报告引擎、Web `运行日志与诊断中心` 及持久化定时留存/轮转清理策略。

### Added
- **日志与诊断中心 (`RuntimeLogCenter`)**：新增 `packages/rebot_contracts/src/rebot_contracts/{diagnosis_engine,diagnostics,incidents}.py`，支持 `events.jsonl` / `errors.log` / `incidents/` 聚合查询、操作链路追踪（`trace_id` / `op_id` / `run_id`）及脱敏诊断包导出。
- **定时清理与存储配额控制**：新增 `hub_log/.retention_policy.json` 持久化策略（默认 14 天 / 30 会话 / 2 GB / 30 分钟巡检），保护活跃会话、存活 PID、置顶会话、手动归档与 MCAP/标定资产；新增 `GET/POST /api/logs/retention`、`POST /api/logs/cleanup`、`DELETE /api/logs/sessions/{session_id}`、`POST /api/logs/sessions/delete_batch`、`POST /api/logs/sessions/{session_id}/pin` 与 `rebot logs policy` / `rebot logs clean` CLI，Web 端增加「存储与清理」子标签页。
- **无级触觉力控与参数契约**：新增 `stepless.py`、`stepless_guard.py`、`tactile_primitives.py`、`control_parameters.py` 及 `scripts/generate_control_parameters.py`，将 Python 控制参数同步生成至 TypeScript SDK。
- **动态 6D 避障抓放框架**：新增 `rebot_core/dynamic_cbf/`（感知、SE(3) EKF、CBF-QP 避障、抓取与放置规划、HUD）、`tracking_hud.py`、`object_mesh_scanner.py`、`vision_lifecycle.py` 与技能 `dynamic_6d_cbf_pick_place`。
- **运动授权与工作站复盘工具**：新增 `authorization.py`、`intent.py`、`motion.py`、`telemetry.py`、`WorkstationReview.tsx`、`scripts/check_workstation_layout.py` 与 `scripts/review_workstation.py`。
- **回归测试与文档**：新增 `test_v213`–`test_v220`、`test_stepless_tactile_force_control.py`、`test_logging_and_diagnosis_v2.py`、`test_log_retention_and_cleanup.py`、`test_rt_logging_overhead_and_incidents.py`、`test_workstation_upgrade.py` 等模块（共 72 个测试文件）；新增 [`docs/STEPLESS_TACTILE.md`](docs/STEPLESS_TACTILE.md)、[`docs/WORKSTATION_UPGRADE_20261226.md`](docs/WORKSTATION_UPGRADE_20261226.md)、[`docs/HUB_COMMISSIONING_ZH.md`](docs/HUB_COMMISSIONING_ZH.md) 与 `README.md` 演示动图。

### Changed
- **夹爪开合行程与手掌追踪速度**：修复夹爪高开度段无法完全打开问题，当前工作站实测标定 `open_deg: 310.0`、`closed_deg: 0.0`；对齐手掌追踪开合速度，消除闭合明显慢于开启的异常。
- **视觉抓取参数面板与杯体补偿**：开放通用与杯体独立的 XYZ 补偿参数配置，优化桌面间隙表达与参数微调抽屉，修复无级力控抓取卡死及归位夹爪未闭合问题。
- **前端与桌面体验**：统一三套主题下的排版、控件质感与过渡动效，增加 `ErrorBoundary`、`TaskCamera` 与 `TrackingStatus`，修复输入技能关键词导致界面白屏卡死问题，升级 `desktop_startup.py` 本地启动诊断页。
- **版本与仓库规范**：统一网关 `APP_VERSION` 与根 `pyproject.toml` 为 `3.0.0`；`.gitignore` 排除全部 `/backups/` 本地备份目录。

### Fixed
- 修复触觉空载归零标定唤起错误面板问题，自动联动右侧「标定与调参 → SEN0705 触觉归零与左右指核验」。
- 修复动态 6D 追踪画面闪烁与断流丢框，区分 `LOCKED` 实测锁定与短时 `PREDICTING` 预测显示。
- 修复日志留存清理在同秒关机场景下 `ended_at` 与 `created_ts` 浮点精度导致的排序偏差。
- 修复任务图与插件衔接校验、MCAP 录像删除入口及跨模块共享遥测状态覆盖问题。

## [2.0.0] - 2026-12-23
- 完成 10 大子系统全面修复与升级：TCP 定点多姿态环绕 3 步向导、12-DoF SE(3) ESKF 动态 6D 追踪、桌面多物分类收纳（SoM VLM + 动态力控重路由）、全景桌面扫描、人机柔顺递物、视触觉闭环抓放、手掌追踪隔离与三档夹爪速率、MIT `kp`/`kd` 自动调参、夹爪自检与渐进式触觉标定、V15 双向 3D 数字孪生修复。
- 完成 Phase 6 硬件装配工作台升级与双轨 ReAct Agent（8 组工具 + DevJobs 隔离开发任务）重构。

## [1.0.0] - 2026-12-21
- 完成腕部相机支架 CAD 参数化装配（v9，24 组离线验证）。
- 新增右侧工作空间边界与重力标定路径现场验收。
- 引入 V14 手掌视觉追踪独立 Worker 与原生 Orbbec Gemini 2 驱动。
- 引入交互式拖动示教录制与已命名路径回放。
