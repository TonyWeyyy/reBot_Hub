# ReBot Hub 当前阶段状态与架构总览

> 快照日期：2026-12-26 · **v3.0 正式版（`3.0.0`）**（默认工作站装配模型：`6ef3290d0bf0`；历史记录见 [CHANGELOG.md](../CHANGELOG.md)、[V21.md](V21.md)、[V211.md](V211.md)、[V212.md](V212.md)）

## 0. v3.0 核心升级摘要

1. **双指触觉力控体系升级（L1–L6 + 无级 AUTO）**：统一系统设置、五联监控与视觉抓取力控偏好；引入 `stepless.py` / `stepless_guard.py` / `tactile_primitives.py`，支持渐进式 6 步触觉标定向导（1–3 必做解锁热重载，4–6 可选可跳过），强化单指偏载、滑移、过压与失联保护；开放视觉抓取通用与杯体独立 XYZ 补偿参数。详见 [`docs/STEPLESS_TACTILE.md`](STEPLESS_TACTILE.md)。
2. **按需视觉生命周期与动态 6D 避障抓放**：新增 `vision_lifecycle.py` 实现检测模型按需加载/释放（默认打开软件不常驻后台检测）；引入 `rebot_core/dynamic_cbf/` 与 `skills/dynamic_6d_cbf_pick_place`，支持无模型 ICP+ESKF 与 FoundationPose 双方案、`LOCKED`/`PREDICTING` 同帧 HUD 及动态 CBF 避障抓放。
3. **网关运动授权与工作站安全加固**：新增 `authorization.py` / `intent.py` / `motion.py` / `telemetry.py`，真机受保护请求采用 HTTP 428 本机审批确认卡、一次性消费与连续控制心跳；普通任务移除固定右墙边界副作用，保留重力标定路径安全规划与独立急停看门狗。详见 [`docs/WORKSTATION_UPGRADE_20261226.md`](WORKSTATION_UPGRADE_20261226.md)。
4. **现代 Studio 工作站与任务图一致性**：升级整体界面视觉层级、主题质感与动态效果，优化力控选择器与 MCAP 录像管理（支持删除），补齐 `ErrorBoundary`、`TaskCamera`、`TrackingStatus`、`WorkstationReview`；完成技能库积木衔接契约校验（`graph_contracts.py`）与混合任务图运行隔离。
5. **运行日志、故障诊断与定时清理（v2）**：新增 `diagnosis_engine.py`、`diagnostics.py`、`incidents.py` 与前端 `RuntimeLogCenter.tsx`，支持故障前后事故快照、跨进程链路追踪（`trace_id` / `op_id` / `run_id`）、中文诊断报告与脱敏包导出；支持持久化定时留存清理策略（默认 14 天 / 30 会话 / 2 GB / 30 分钟巡检），保护活跃会话、置顶会话、手动归档与 MCAP/标定资产，并提供 `rebot logs policy` / `rebot logs clean` CLI 与 Web「存储与清理」面板。
6. **夹爪标定与手掌追踪对齐**：修复高开度段夹爪行程限制（工作站当前实测 `open_deg: 310.0`、`closed_deg: 0.0`），对齐手掌追踪开合速度，消除闭合慢于开启问题。

## 0.1 v2.0 十项全面修复与升级摘要（历史里程碑）

1. **TCP 定点多姿态环绕 (`tcp_pivot_multi_pose`)**：新增拖动引导锚点→锁定预检→原地启动 3 步向导（`/api/control/tcp_pivot/{enter_drag,lock_anchor}`、`TcpPivotWizardCard`），默认 `soft_fingertip` 与 `move_to_home=false`。
2. **动态目标 6D 位姿追踪 (`track_moving_target_6d`)**：新增 12-DoF `SE3ESKF`（`rebot_core/se3_eskf.py`）与 `FoundationPoseClient`（`:5055` 托管启停 + Mesh 扫描），在 `/stream/rgb` 与 `/stream/cam/{cam_id}` 恢复完整 6D HUD（2D 框、3D 青色 OBB、5.5 cm RGB XYZ 轴、品红前瞻箭头、障碍物框、224×126 Turbo 深度 PiP、双行 HUD），支持拖动对准流程。
3. **桌面多物分类收纳 (`tabletop_bin_sorting`)**：修复 `SortingCard` 字段错配，补齐 `tray/plate/container/basket` 类别，新增 `VLMService`（本地 `Qwen3-VL` SoM + 规则兜底 + 一键启停），启用 `force_tier="auto"` 刚度探测动态重路由、`2×N` 槽位网格排布、ROI 区域排除与异步完成同步。
4. **全景桌面扫描 (`scene_scan_and_obstacle_map`)**：补齐 `ws_telemetry` 6 大缺失状态切片防止 140 ms 覆写；统一 `id`/`vp_id`/`wp_id` 兼容；视角上限提升至 8，支持单个删除与清空全部；默认 `use_depth_fusion=True` 并暂停 `world_watcher`。
5. **人机柔顺递物 (`safe_handover_to_human`)**：支持多命名递物点 `handover_points`；升级工作流为 检测→规划→V13.1 触觉抓取→`cbf_enabled=True` + `tactile_guard_enabled=True` 递送→三重触发释放（松爪前必调 `gripper_force_release()`）→安全退回。
6. **视触觉闭环抓放 (`pick_and_place_tactile`)**：修正 V13.1 SEN0705 指尖常量（`V13_PAD_CENTER_X=0.01156`、`V13_TIP_X=0.02406`），移除 SideCup `-0.010` 短停，GraspNet/AnyGrasp 保留 `g.depth`，升级指尖感知桌面间隙；**彻底禁止持久化/自动填写 `selected_target`**；新增可折叠参数微调抽屉、Agent `update_visual_grasp_params` / `open_gripper` 工具及 5 处全局 `打开夹爪` 按钮。
7. **手掌追踪 (`palm_vision_tracking`)**：J7 跳变本地限幅隔离绝不触发全臂急停；`kd7 >= 1.8`、反馈超前 `<= 22°`；`TELEOP_STREAM` & `VISUAL_SERVO` 无条件启用 L0 `RightWall` 屏障；默认臂速 `low`，新增 3 档夹爪速度（`slow 90 / medium 180 / fast 280 deg/s`，经 POSIX SHM `gripper_max_rate_deg_s` 透传）；Gemini 2 深度范围 `[0.15, 1.50]`；解冻重置 `OneEuro` + 3 帧空间重捕获门控。
8. **MIT `kp`/`kd` 自动调参 (`calibrate_and_autotune`)**：`set_mit_gains(..., update_nominal=True)` 同步 `_nominal_*` 防 Safe Home 覆盖；双向 + `q_near`/`q_far` 双构型验证；原子更新与完整 `previous_gains` 回滚；`/tweak` 单轴微调与 `/verify_real` `±2°` 复核；Doctor `"OK"` 大小写修复；Agent 输出 6 轴 Before→After→Δ% Markdown 报告。
9. **夹爪自检与触觉标定 (`gripper_cycle_check`, `auto_tactile_zero_calib`)**：解除 `v13.py` 硬编码支持动态 `reload_calibration()`；新增 `calibration.gripper_tactile_self_check` 插件与 `GripperCheckCard`；修复 `tactile_calib.py` 原始基线噪声计算与 `motors_enabled` 死锁；新增渐进式 6 步 `TactileCalibCard`（1–3 必做解锁热重载，4–6 可选可跳过）。
10. **双向 3D 数字孪生控制 (`digital_twin_teleop_v15`)**：修复 `TwinHold` Tick #1 获租约后未清空 `_last_sf` 致命 Bug #1 与每 20 ms 持锁全量 MuJoCo 扫描 Bug #2；修复收纳零位展开微步擦边误判；升级双模式交互（默认预演确认执行 + `arm_live` 实时联动跟随 + 顶部红条 `Space/Esc` 解除 + `锁定末端姿态` + `一键抬至工作位` + `打开夹爪`）。

本文档记录 ReBot Hub 当前阶段的系统架构、模块清单、近期里程碑变更、API / Agent 扩展及待完成的真机验收边界。分步操作见 [RUNBOOK_STEP_BY_STEP.md](RUNBOOK_STEP_BY_STEP.md)，专项说明见各对应文档。

## 1. 系统架构

```mermaid
flowchart TB
    subgraph Clients["交互层 (apps/)"]
        Web["Web Studio (React + Three.js STL)"]
        Desktop["Desktop (Tauri / Qt)"]
        Mobile["Mobile Companion (Capacitor Android)"]
        MCP["MCP / Agent 调度"]
    end

    subgraph Gateway["网关与编排层 (L2/L3)"]
        GW["rebot_gateway (FastAPI, 312 条路由)"]
        Agent["rebot_agent (ReAct / 工具注册 / 审批卡片)"]
        Core["rebot_core (TaskGraph / PluginRegistry / Teach / CanonicalStore)"]
        Voice["rebot_voice (双源语音 / E-Stop 直通)"]
        URDF["rebot_urdf_studio (v9 CAD 装配 / MJCF / 校验)"]
    end

    subgraph Plugins["能力层 (plugins/ + skills/)"]
        P_Calib["calibration (重力/摩擦/右墙验收/手眼/触觉)"]
        P_Teleop["teleop (V15 孪生 / V14 手掌 Worker / 示教)"]
        P_Grasp["grasp (IK / 视触觉抓放)"]
        P_Force["force_control (GMO-OSC / 笛卡尔阻抗)"]
        P_Perc["perception (3D 检测 / VLM 开放词表)"]
    end

    subgraph Daemons["实时与感知守护进程 (POSIX SHM 隔离)"]
        RT["rebot_rt_daemon (.envs/rt, SocketCAN / MuJoCo / 急停看门狗)"]
        Sensor["rebot_sensor_daemon (Gemini 2/305, D435i/D405, SEN0705)"]
    end

    subgraph Offline["训练与隔离 Worker (workers/)"]
        MLOps["rebot_mlops / rebot_rl"]
        Workers["lerobot_v2/v3/vnext, groot, foundationpose, vllm, rl_sim"]
    end

    Clients --> GW
    GW --> Agent
    GW --> Core
    GW --> Voice
    GW --> URDF
    Agent --> Core
    Core --> Plugins
    P_Teleop --> RT
    P_Teleop --> Sensor
    P_Calib --> RT
    Core --> RT
    Core --> Sensor
    Core --> MLOps
    MLOps --> Workers
```

## 2. 本阶段新增与重点变更（自 `51d6787` 起）

### 2.1 腕部相机支架 CAD 参数化装配（v9）与 24 组合离线验证

- **源数据与网格**：`packages/rebot_urdf_studio/src/rebot_urdf_studio/mounts/` 纳入 4 款支架（V1 15°、宽款 30°、窄款 30°、壳 3.0 0°）的 STEP/3MF 源文件、米制 STL、碰撞凸包与 JSON 元数据。
- **独立配对与惯量计算**：新增 `packages/rebot_urdf_studio/src/rebot_urdf_studio/wrist.py`，支持相机与兼容支架独立选型、分件质量/总重覆写、平行轴定理组合惯量与质心计算以及夹爪开合间隙检查。
- **装配与预设更新**：编译器升级至 v9，工作站默认模型切换为 `6ef3290d0bf0`（V13.1 + Gemini 2 + V1 15°，估重 137.67 g），同步更新 `configs/profiles/` 全部 4 套档案并按装配哈希隔离标定状态。
- **自动化管线与交付物**：新增 `scripts/build_wrist_cad.py`、`verify_wrist_catalog.py`、`render_wrist_catalog.py`、`export_wrist_models.py`；产出 `apps/web/public/wrist/` 7 组渲染预览图、`docs/wrist_catalog.json`、`docs/wrist_mounts.md` 及离线模型包 `docs/B601-RS-wrist-models.zip`（24 MB，可通过 `scripts/export_wrist_models.py` 重建）。
- **前端可视化**：`UrdfHotSwapCard.tsx` 支持支架独立选择与分件称重输入，`DigitalTwinViewport.tsx` 支持光轴、光学坐标系与腕部质心叠加显示。

### 2.2 右侧 340 mm 工作空间边界与重力标定路径现场验收

- **验收契约与安全规划**：新增 `packages/rebot_contracts/src/rebot_contracts/gravity_commissioning.py`、`plugins/calibration/src/rebot_calib_plugins/gravity_safety.py` 与 `gravity_field_check.py`，实现离线停止预测、分段预检、现场分步确认及释放记录管理（装配/规划/就绪位/安全配置变更后自动失效）。
- **实时层防护**：`rebot_rt_daemon/src/rebot_rt_daemon/daemon.py` 新增运动滤波与静止检测、`start_right_wall_brake_probe` 制动探针、`commission_right_wall` 与标定期间禁止未预检自动归零（`_calibration_home_inhibit`）。
- **技能与 UI**：`skills/auto_gravity_friction_calib` 默认调整为 40 姿态双向遍历，真机执行须先通过当前装配的离线停止预测与现场验收；新增 `apps/web/src/components/RightWallAcceptance.tsx`，并集成至 `GuidedCalibrationCenter.tsx` 与 `MotorStudioView.tsx`。
- **回归测试与复盘夹具**：新增 `tests/test_gravity_stop_planning.py`、`tests/test_right_wall_commissioning.py` 与 `tests/fixtures/gravity_right_wall_incident.json`。

### 2.3 V14 手掌视觉追踪独立 Worker 与原生 Orbbec 60 FPS 采集

- **独立 Worker**：新增 `plugins/teleop/src/rebot_teleop_plugins/palm_worker.py`，通过 POSIX SHM 直连实时守护进程执行 100 Hz 伺服环，内置 HUD、低/中/高/全速四档切换与退出清理。
- **原生 Orbbec 驱动**：新增 `plugins/teleop/src/rebot_teleop_plugins/v14_core/native_orbbec_camera.py`，针对 Gemini 2 支持 Binned Sparse Default（彩色 1280×720 MJPG + 深度 640×400 Y14 请求 60 FPS）、手动曝光调节与退出模式恢复。
- **传感器守护进程增强**：更新 `rebot_sensor_daemon` 及其 Gemini 2 / Gemini 305 / SEN0705 驱动，强化稳定性指标与状态汇报；新增 `tests/test_palm_dedicated_worker.py` 并扩展 `test_task_scope_palm_twin.py`、`test_sensor_daemon.py` 与 `test_handeye_upgrade.py`。

### 2.4 交互式拖动示教录制与已命名路径回放

- **存储与全局快捷键**：新增 `packages/rebot_core/src/rebot_core/teach_path_store.py`（固定目录 `${REBOT_ASSETS_ROOT}/teach_paths/`、原子写入、`revision` 校验、重命名/删除）与 `teach_keyboard.py`（Linux `evdev` 监听，支持 `Space` / `G` / `Enter` 与 300 ms 跨源防抖）；`configs/hub.yaml` 新增 `teach:` 配置段。
- **核心流程升级**：`kinesthetic_teach.py` 支持 `HOLD_GRAVITY` 待命、`FREE_TEACH` 零刚度拖动、暂停时按 `G` 补录约 0.6 s 夹爪动作段、`Enter` 锁臂命名保存并同步 Canonical 数据；回放支持关节与自碰撞预检、事件保留重采样、余弦引线、影子预演及 `Space` / `Esc` 控制。
- **插件、技能与 Agent**：新增 `plugins/teleop/src/rebot_teleop_plugins/teach_controller.py`（注册 `teach.drag_session` / `teach.replay_path`），新增技能 `skills/kinesthetic_drag_teach` 与 `skills/teach_path_replay`，`rebot_agent` 新增 4 个工具与审批卡片，并新增 `check_graph_right_wall_block`。
- **前端与文档**：`SkillsLibraryView.tsx`、`ServerDrivenCard.tsx`、`App.tsx`、`protocol-sdk` 接入内嵌示教控制台、已录制路径卡片与一次性审批卡片；新增 `docs/TEACH_PATHS.md` 与 `tests/test_kinesthetic_teach_workflow.py`。

### 2.5 本阶段新增网关 API（25 条）

- **腕部装配**：`POST /api/urdf/wrist_preview`
- **重力标定路径预检与验收**：`GET /api/calib/gravity_plan/status`、`POST /api/calib/gravity_plan/{preview,step,cancel,acceptance}`
- **右侧边界与制动探针**：`POST /api/motors/right_wall/{preview,acceptance}`、`POST /api/motors/right_wall/brake_probe/{start,stop}`、`GET /api/motors/right_wall/brake_probe/status`
- **拖动示教与路径回放**：`POST /api/teach/session/{open,toggle,gripper,finish,save,discard}`、`GET /api/teach/paths`、`GET /api/teach/paths/{name}/preview`、`PATCH /api/teach/paths/{name}`、`DELETE /api/teach/paths/{name}`、`POST /api/teach/paths/replay`、`POST /api/teach/approvals/{card_id}/cancel`、`POST /api/teach/replay/{toggle_pause,stop}`

### 2.6 本阶段新增 Agent 工具（4 个）

- `start_drag_teach_session`
- `save_drag_teach_path`
- `list_teach_paths`
- `propose_teach_path_replay`

### 2.7 Phase 6：硬件装配工作台升级与智能 Agent 重构（v1.0 之后）

- **统一硬件兼容规则**：`rebot_contracts/grippers.py` 新增 `TACTILE_ONLY_SKILLS`（`auto_tactile_zero_calib`、`fragile_gentle_pick_place`、`pick_and_place_tactile`）与 `gripper_capabilities()`；硬/软爪关闭采集、移除 18 g 触觉质量并在前后端与 Agent 统一禁用 3 个触觉技能；历史预设保留旧 ID 并修正中文名称。
- **硬件工作台与自定义 CAD 升级**：24 组合库增加夹爪/相机/支架三维筛选与草稿差异条；新增复用弹窗 `HubActionDialog.tsx` 替换原生 `confirm`/`prompt`；`workbench.py` 扩展为 5 姿态 × 3 开度凸包干涉检查并输出 `conflict_details` 与中文 `changes_readable`；`CadMountPreview.tsx` 支持 3D 冲突连杆与附件标红高亮；`urdf_assembler.py` 将自定义 CAD 视觉/凸包 STL 字节内容纳入装配哈希；网关支持导入命名与 `PATCH /api/urdf/custom_meshes/{id}` 重命名。
- **ReBot Agent 混合双轨 ReAct 与 8 组工具**：`tool_registry.py` 正式注册 `query_hub_features`、`search_hub_knowledge`、`read_project_file`、`inspect_hardware_workbench`、`diagnose_runtime_anomalies`、`navigate_hub_panel`、`search_public_web`、`fetch_public_doc`、`inspect_dev_jobs`、`start_isolated_dev_job`、`inspect_dev_job_review`，按模式硬隔离（`help`/`diagnose`/`research` 零运动工具）；`assistant.py` 兼顾快路径与多步工具循环；`knowledge.py` 覆盖 `configs/` 并补齐符号加权、前缀过滤及结构化功能元数据；`research.py` 升级为 SearXNG/Tavily/Brave 优先 + arXiv/GitHub/DuckDuckGo 免密钥回退，SSRF 黑名单兼容 TUN Fake-IP。
- **隔离开发助手（DevJobs）**：`development.py` 新增 SQLite 持久化（`dev_jobs.sqlite`）、按目标文件 SHA-256 校验合入冲突（无关文件修改不误拦）、24 步多工具循环（`plan`/`list_files`/`search`/`read`/`edits`/`run_check`/`finish`）与 `mobile_typecheck`；`AgentWorkspace.tsx` 增加持久化开发任务抽屉、代码差异着色、记忆分类筛选、工具执行轨迹与一键保存诊断记忆。详细指南见 [`docs/AGENT_GUIDE.md`](AGENT_GUIDE.md)。

## 3. 仓库模块清单

### 核心包（`packages/`，10 个）

| 包名 | 职责 |
| --- | --- |
| `rebot_contracts` | 跨进程/跨语言契约、POSIX SHM 布局、工作空间约束、重力验收记录、Profile 与环境守卫 |
| `rebot_rt_daemon` | 独立 `.envs/rt` 实时守护进程（SocketCAN / MuJoCo 后端、MIT V15 控制核、CBF/右墙保护、制动探针、急停看门狗） |
| `rebot_sensor_daemon` | Orbbec Gemini 2 / Gemini 305、RealSense D435i / D405 与双指 SEN0705 RS485 采集守护进程 |
| `rebot_core` | 插件注册表、Hybrid TaskGraph、运行时桥接、拖动示教管理器/键盘监听/路径存储、Canonical 数据存储 |
| `rebot_urdf_studio` | v9 参数化 URDF/MJCF 装配编译、腕部支架库与惯量合成、Pinocchio/MuJoCo 一致性校验、档案同步 |
| `rebot_gateway` | FastAPI 网关（312 条路由）、STL 网格服务、视频渲染、局域网发现与鉴权中间件 |
| `rebot_agent` | ReAct 引擎、工具注册表、示教/回放审批卡片与右墙门控编排 |
| `rebot_voice` | 双源语音链路（Yahboom CI1302 离线串口 + 麦克风/ASR）与 `<50 ms` 急停直通 |
| `rebot_mlops` | Canonical 数据集管理与 LeRobot `v2.1 / v3.0 / vNext` 版本解耦导出 |
| `rebot_rl` | 基于 MuJoCo 的强化学习环境与 `PolicyPlugin` 注册 |

### 插件组（`plugins/`，5 个）

- `plugins/calibration`：重力与双向摩擦辨识、两阶段动力学辨识、右墙与路径现场验收、ArUco 手眼标定、触觉归零与分档
- `plugins/force_control`：GMO-OSC 柔顺控制与笛卡尔阻尼重力补偿/阻抗控制
- `plugins/grasp`：IK 求解器与视触觉闭环抓放
- `plugins/perception`：3D 目标检测与开放词表 VLM 深度反投影
- `plugins/teleop`：V15 双向数字孪生、V14 手掌视觉追踪（含独立 `palm_worker` 与原生 Orbbec 驱动）、点动与拖动示教控制器

### 具身技能（`skills/`，26 个）

| 类别 | 数量 | 技能名（风险等级） |
| --- | ---: | --- |
| 标定运维 | 6 | `auto_gravity_friction_calib` (L3), `auto_handeye_calibration` (L3), `auto_tactile_zero_calib` (L1), `calibrate_and_autotune` (L3), `gravity_comp_test` (L3), `preflight_safety_check` (L1) |
| 抓取搬运 | 6 | `dynamic_6d_cbf_pick_place` (L3), `compliant_precision_place` (L3), `fragile_gentle_pick_place` (L3), `open_vocab_pick_and_place` (L2), `pick_and_place_tactile` (L2), `tabletop_bin_sorting` (L2) |
| 力控作业 | 4 | `collision_safe_inspection_sweep` (L2), `compliant_wipe_surface` (L3), `safe_handover_to_human` (L2), `tcp_pivot_multi_pose` (L2) |
| 安全动作 | 3 | `gripper_cycle_check` (L2), `ready_observe_pose` (L2), `safe_home_parking` (L2) |
| 感知巡检 | 2 | `scene_scan_and_obstacle_map` (L1), `track_moving_target_6d` (L0) |
| 拖动示教 | 2 | `kinesthetic_drag_teach` (L2), `teach_path_replay` (L2) |
| 视觉遥操 | 2 | `digital_twin_teleop_v15` (L2), `palm_vision_tracking` (L2) |
| 力控柔顺 | 1 | `cartesian_impedance` (L2) |

### 隔离 Worker 与硬件档案

- **Workers（`workers/`，7 个）**：`lerobot_v2`、`lerobot_v3`、`lerobot_vnext`、`groot`、`foundationpose`、`vllm`、`rl_sim`
- **硬件档案（`configs/profiles/`，4 个）**：`b601_rs_workstation.yaml`（默认工作站）、`b601_rs_gemini2_rigid_tactile.yaml`、`b601_rs_gemini2_soft_tactile.yaml`、`b601_rs_gemini305_soft_tactile.yaml`
- **前端工程（`apps/`）**：`web`（17 个核心功能组件）、`desktop-tauri`、`mobile-capacitor` 及共享包 `protocol-sdk`、`ui-kit`、`graph-editor`
- **测试套件（`tests/`）**：72 个 `test_*.py` 测试模块及 `tests/fixtures/`

## 4. 资产与待办真机验收边界

### 资产与 Git 管理说明

- 已通过 `.gitignore` 排除：`.envs/`、`hub_log/`、`Log/`、`mobileclip2_b.ts`（符号链接至外部资产）、本地硬件与标定备份 `/backups/`、运行产物与缓存。
- `docs/B601-RS-wrist-models.zip`（约 24 MB）为 `scripts/export_wrist_models.py` 生成的 24 套相对路径离线模型包，`docs/wrist_mounts.md` 直接引用该文件；当前保留在仓库中以便离线查阅，后续推送远端前可按需迁移至 Git LFS 或 Release 附件。

### 仍待真机监督验收的事项

1. **实物称重与装配复核**：当前 Gemini 2 + V1 支架（137.67 g）及 V13.1 单指（50 g）仍为估算初值，需实测称重并核对线缆受力与安装精度。
2. **右侧 340 mm 边界与重力标定路径现场验收**：需在电机页完成 `minus_y_confirmed`、`envelope_confirmed`、`loaded_stop_verified` 及实测延迟/减速度录入，再于「引导标定中心」逐段完成现场验收后方可开放真机自动辨识。
3. **V13.1 触觉牛顿标定曲线**：当前双指 L1–L6 阈值为 ADC 计数，仍待标准力计六步向导标定与牛顿换算曲线。
4. **V14 60 FPS 实机连续采集验收**：需在独立占用环境使用 `scripts/verify_palm_camera.py` 验证绑定 Gemini 2 稳定采集满 60 秒且两路均达到 55 FPS。
5. **拖动示教与路径回放真机核验**：需在受监督条件下验证 `evdev` 热键、保位/零刚度切换、暂停补录夹爪段及真机净空核对与回放。

## 5. 常用验证命令

```bash
# 全量 Hub 测试
.envs/hub/bin/python -m pytest -q --tb=short

# 独立 RT 实时核心测试
.envs/rt/bin/pytest -v tests/test_rt_daemon_core.py tests/test_rt_fault_injection.py

# 静止模拟工况控制周期脚本
.envs/rt/bin/python scripts/verify_workcell_offline.py

# 腕部模型包离线重建（可选）
.envs/hub/bin/python scripts/verify_wrist_catalog.py
.envs/hub/bin/python scripts/export_wrist_models.py

# 前端类型检查与生产构建
(cd apps && npm run typecheck && npm run build)
```
