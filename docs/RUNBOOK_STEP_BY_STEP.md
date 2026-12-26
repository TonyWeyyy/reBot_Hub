# ReBot Hub 分步操作手册与后续路线图（Step-by-Step Runbook）

> [v2.1 候选版操作与验收](V21.md) 说明了当前右墙范围、动态抓放和柔顺任务的现场限制。下文旧版本记录供追溯。

[查看 340 mm 专项边界、V14 手掌追踪、V15 遥控与 V13.1 触觉验收手册](WORKCELL_SAFETY_V13.md)

> **适用项目**：ReBot Hub (`/home/tony/wey/rebot_developer/rebot_hub`) — Seeed Studio reBot Arm B601-RS 具身智能统一平台  
> **当前状态**：**v2.0（2026-12-23）已完成 10 大功能全面修复与离线/仿真回归验证**；真机 48V 操作前请仍按本手册安全检查清单逐项确认。  
> **配套参考文档**：
> - 总体架构规范：`rebot_hub_master_spec.md`（已锁定 D01–D18 全部架构决策）
> - Phase 0 实施与实测报告：`walkthrough.md`

---

## 0. 安全红线与全局快捷键（实机操作前必读）

1. **无抱闸安全原则**：B601-RS 6 轴 RobStride 电机无机械抱闸，**严禁在悬空状态下直接断电或禁用使能**。所有急停均默认切入 **`HOLD_GRAVITY`（高阻尼重力补偿保位锁存）**，不会导致机械臂自由落体砸桌面。
2. **默认 `LazyArm` 启动**：`rebot rt start` 启动后默认仅读取关节状态、不下发 48V 力矩，直到收到显式使能指令。
3. **全局键盘安全键位（L0 `evdev` 内核级监听，无窗口焦点依赖，响应 `<2 ms`）**：
   配置文件位于 [`configs/hub.yaml`](../configs/hub.yaml)，驱动位于 [`keyboard_safety.py`](../packages/rebot_rt_daemon/src/rebot_rt_daemon/keyboard_safety.py)：

   | 功能 | 默认快捷键 | 行为说明 |
   |---|---|---|
   | **全局急停锁存 (E-Stop Latch)** | **`Pause`** 或 **`F12`** | `<2 ms` 立即切入高阻尼 `HOLD_GRAVITY` 锁存态，阻断所有上层指令，需人工确认复位 |
   | **安全回零 (Safe-Home)** | **`RightCtrl + RightAlt + H`** | 按受限速度平滑回到 `home_joints_rad` 安全停靠位 |
   | **按住运行 (Deadman Hold，可选)** | **`RightCtrl`** | 默认关闭（`deadman_enabled_by_default: false`），开启后松手即自动暂停运动 |

4. **环境与仓库隔离铁律**：
   - 所有命令统一使用项目内独立 `uv` 环境 `.envs/rt`（零 AI 实时安全核）与 `.envs/hub`（感知/URDF/标定/CLI），**无需且不要 `conda activate` 或 `source /opt/ros/...`**。
   - `/home/tony/wey/rebot_developer/` 下的所有旧仓库仅通过 `/home/tony/wey/rebot_assets/` 只读软链引用，**严禁修改旧仓库源码**。

---

## 第一部分：Phase 0 实机验收与标定（当前立即可做，按序逐步执行）

建议先在桌面清空工作区后，从 **Step 0.1** 到 **Step 0.7** 依次勾选完成。

### Step 0.1 — 补齐串口用户组权限（一次性配置）
- [ ] **目标**：解决 `rebot doctor --check` 中唯一的 `WARN`（`group_dialout_serial`），使 RS-485 触觉传感器与串口设备免 `sudo` 访问。
- **执行命令**：
  ```bash
  sudo usermod -aG dialout tony
  ```
- **生效方式**：注销当前桌面会话并重新登录（或重启电脑），然后验证：
  ```bash
  cd /home/tony/wey/rebot_developer/rebot_hub
  groups | grep -E "input|dialout"
  .envs/hub/bin/rebot doctor --check
  ```
- **预期结果**：`Summary: OK=9 WARN=0 FAIL=0`（`input`、`dialout`、`can0`、Gemini 305 udev 规则、`.envs/rt` 零 AI 隔离全部 `OK`）。

---

### Step 0.2 — 离线 / MuJoCo 自动化回归验证（修改配置后随时可跑）
- [ ] **目标**：确认独立环境、SHM 零拷贝、URDF/MJCF 一致性、看门狗/急停故障注入、自动调参全部绿灯。
- **执行命令**：
  ```bash
  cd /home/tony/wey/rebot_developer/rebot_hub

  # 1. 重编并验证当前工作站和三套预设档案的 Pinocchio vs MuJoCo Parity（位置 1 mm，旋转 0.001 rad，重力矩 0.01 Nm）
  .envs/hub/bin/rebot urdf build --profile b601_rs_workstation
  .envs/hub/bin/rebot urdf build --profile b601_rs_gemini2_soft_tactile
  .envs/hub/bin/rebot urdf build --profile b601_rs_gemini305_soft_tactile
  .envs/hub/bin/rebot urdf build --profile b601_rs_gemini2_rigid_tactile

  # 2. 运行 L0 实时安全核测试（.envs/rt）
  .envs/rt/bin/pytest -v tests/test_rt_daemon_core.py tests/test_rt_fault_injection.py

  # 3. 运行契约、URDF、传感器、标定套件（.envs/hub）
  .envs/hub/bin/pytest -v tests/test_contracts_and_shm.py tests/test_urdf_studio.py tests/test_sensor_daemon.py tests/test_calibration_and_autotuner.py tests/test_hardware_assembly.py
  ```
- 两套测试应通过，四个档案均应显示 `Parity: passed=True`。

---

<a id="socketcan"></a>

### Step 0.3 — SocketCAN (`can0`) 与 7 轴电机只读探针（零力矩安全检查）
- [ ] **目标**：确认 CAN 总线为 1 Mbps、7 个电机（ID 1–6 臂关节 + ID 7 夹爪）在线且读数正常，**不下发任何运动或力矩指令**。
- **日常启动**。连接 USB-CAN，打开 ReBot Hub Studio 真机版，或运行 `.envs/hub/bin/rebot up --backend real`。Hub 先检查 `can0`，已正常工作在 1 Mbps 时直接复用。若接口处于 DOWN，实时服务先以失能状态等待，Hub 在后台配置并复核后接管。只启动仿真版、Mock 或附加已有会话不会触发配置。
- **首次授权**。首次需要更改接口时，Ubuntu 通过 `pkexec` 弹出管理员认证窗口。请确认是自己启动的 Hub，命令为系统 Python 以 `-IS` 运行项目的 `can_link.py --install`。安装器写入 root 所有的 `/usr/local/sbin/rebot-can0` 和经 `visudo` 检查的 `/etc/sudoers.d/rebot-can0-<UID>`。当前用户仅可免密调用此助手的固定初始化和修复模式，目标固定为 `can0`、1 Mbps。Hub 不接收密码。助手版本变化或权限被撤销后可能需要重新授权。
- **查看和重试**。左侧「电机与总线 → CAN 总线管理」显示接口状态、驱动、实际波特率、收发错误、实时服务接管状态、七轴通信及电机使能状态。未连接或取消授权时可在本机点击「一键初始化 / 重试」。仅接口就绪不能证明电机在线。失能期间只有最近 1.5 秒内完整收到 7 个位置回复才显示七轴反馈正常。初始化不会使能、归位或清除急停。
- **先开 Hub、后给机械臂供电**。接口就绪但反馈为 0/7 时，先确认现场供电和急停状态。失能轮询在后台只读位置寄存器，正常每秒两轮，无响应时最长每两秒重试一次。部分响应会列出缺失 ID，只有七轴在同一轮完整返回才能进入人工使能流程。供电恢复不会自动使能。无测量值显示“—”，收发帧数是接口累计值。
- **维护与恢复**。扫描、自检、标零期间，实时服务将总线临时交给带编号的操作。操作结束后检查接口和占用，再接回总线。维护程序异常退出后，如果设备未更换、总线空闲且没有安全锁定，实时服务会尝试接管。在其他程序占用、适配器更换或初始化中断时，先确认现场安全，排除原因后点击「一键初始化 / 重试」。实时服务响应超时时请刷新并确认操作结果，勿直接重复标零或写入。若明确提示实时进程已退出，确认现场安全后重启 Hub。
- **诊断字段**。电机页接口中的 `can_setup` 返回 `rt_connected`、`feedback_count`、`missing_ids`、`last_reply_ts`（Unix 秒）、`operation_id`、`recovery` 和 `usb_warning`。电机卡片中的未测遥测字段可为 `null`。USB 异常提示取自本机允许读取的近期驱动日志，缺少日志时无法据此判断 USB 硬件正常。
- **关闭自动初始化**。取消勾选「真机启动时自动初始化 CAN」后，下次启动仅检查并复用正常接口。偏好通过当前用户的 `~/.config/rebot_hub/can0_auto_disabled` 标记保存，不改变其他硬件档案。需要撤销系统授权时，在关闭自动初始化并退出 Hub 后由管理员移除本用户的 `/etc/sudoers.d/rebot-can0-<UID>`。若所有用户都已停用，再移除公共助手。
- **异常处理**。波特率不匹配需手动确认，系统检测到其他 CAN 接收者时会拒绝配置。BUS-OFF、控制器异常或驱动信息不完整时禁止自动复位。检查电源、接线和终端电阻，排除故障后再恢复。维护、使能、活动控制或安全锁定期间禁止初始化。
- **备用终端命令**。仅在机械臂已稳定支撑且电机失能、Hub 和其他 CAN 程序已退出、故障已排除时使用。正常接口无需执行后三条命令。
  ```bash
  ip -details link show can0
  sudo ip link set can0 down
  sudo ip link set can0 type can bitrate 1000000
  sudo ip link set can0 up
  ip -details link show can0
  ```
- **本机管理接口**。通过 `GET /api/motors/status` 的 `can_setup` 字段查看状态。本机同源界面使用 `POST /api/motors/can/bringup`，默认请求体为 `{}`，用户确认修复波特率后发送 `{"confirm_reconfigure":true}`。`POST /api/motors/can/auto` 接收 `{"enabled":true}` 或 `{"enabled":false}`。这两个写接口均不接受设备名、波特率或命令参数。
- **执行只读探针**（使用命令行探针前先退出 Hub，避免同时占用总线）
  ```bash
  cd /home/tony/wey/rebot_developer/rebot_hub
  .envs/hub/bin/rebot doctor --check --probe-mit
  ```
- **验收标准**：电机 ID `1..7` 全部响应状态帧；关节角在合理范围内、无故障码、温度正常。

---

### Step 0.4 — 腕部 RGB-D 相机与 SEN0705 触觉接入

`configs/hub.yaml` 指定默认档案 `b601_rs_workstation`。初始配置为 Gemini 2、V1 支架和自研触觉夹爪。工作站保存上一次应用的硬件组合。Gemini 2 与 V1 支架合计暂按 137.67 g，V13 两侧手指各暂按 50 g，单指包含触觉片、电路和紧固件，原厂银色滑块另计。换装后请按 [换装与校准指南](HARDWARE_ASSEMBLY.md) 核对参数。

- [ ] **目标**：验证 L1 传感器守护进程能采集真实 RGB + 米制 `depth_m (float32)` + 4×8×2 双指触觉阵列并写入 POSIX SHM。
- **步骤 1（先用 Mock 跑通链路）**：
  ```bash
  cd /home/tony/wey/rebot_developer/rebot_hub
  .envs/hub/bin/rebot sensor start --profile b601_rs_workstation --mock
  # 观察打印 active_cameras 后按 Ctrl+C 退出
  ```
- **步骤 2（接入真实相机与 CH343P / USB-TTL 触觉串口）**：
  ```bash
  # 确认 USB 相机与 CH343P (1a86:55d3) 触觉串口符号链接（/dev/tactile_left, /dev/tactile_right -> /dev/ttyACM*）
  lsusb | grep -iE "orbbec|realsense|8086:0b3a|8086:0b5b|1a86:55d3"
  ls -l /dev/tactile_* /dev/ttyACM* /dev/ttyUSB* 2>/dev/null || true
  .envs/hub/bin/rebot sensor tactile-probe --duration 1.5

  # 当前工作站，初始为 Gemini 2 + 自研触觉夹爪
  .envs/hub/bin/rebot sensor start --profile b601_rs_workstation

  # 如需使用出厂预设，按实际相机和夹爪选择
  # .envs/hub/bin/rebot sensor start --profile b601_rs_gemini2_soft_tactile
  # .envs/hub/bin/rebot sensor start --profile b601_rs_gemini305_soft_tactile
  # .envs/hub/bin/rebot sensor start --profile b601_rs_gemini2_rigid_tactile
  ```
- **验收标准**：`wrist_rgbd` 正常进入 `active_cameras`，Gemini 驱动自动读取硬件动态 `depth_scale`（如 `0.2 mm/unit`），无权限或丢帧报错；按 `Ctrl+C` 干净释放 SHM。

---

### Step 0.5 — L0 `LazyArm` 与全局键盘 E-Stop 实机演练
- [ ] **目标**：验证 `rebot rt start` 在实机上默认保持 `LazyArm` 不上力，且 **`Pause` / `F12`** 在任意窗口状态下均可瞬时锁存 `HOLD_GRAVITY`。
- **步骤 1（先在 MuJoCo 后端演练快捷键）**：
  ```bash
  cd /home/tony/wey/rebot_developer/rebot_hub
  .envs/rt/bin/python -m rebot_rt_daemon.daemon --profile configs/profiles/b601_rs_workstation.yaml --backend mujoco
  # 测试按 Pause 或 F12 观察 E-Stop 触发日志；测试 Ctrl+C 正常退出
  ```
- **步骤 2（实机 `LazyArm` 启动）**：
  > 确认机械臂已放稳在安全支撑位、周围 0.6 m 内无人员和障碍物。
  ```bash
  cd /home/tony/wey/rebot_developer/rebot_hub
  .envs/hub/bin/rebot rt start --profile b601_rs_workstation --backend real
  ```
- **验收标准**：
  1. 启动后电机不会突然跳动或上力（`LazyArm=ON`）；
  2. 切换鼠标焦点到其他窗口后按 `Pause` 或 `F12`，L0 仍能在 `<2 ms` 捕获并锁定 `HOLD_GRAVITY`。

---

### Step 0.6 — 硬件变更与 URDF/MJCF 自动适配工作流（更换相机/指尖/新 CAD 时使用）

1. 先放下工件，结束运行任务、遥操作、标定及录制。确保机械臂已稳定支撑并失能。机械拆装前按设备规程断电。
2. 进入 ReBot Hub 的 **URDF / MJCF 模块化硬件装配**，选择夹爪、相机型号和配套支架。检查触觉阵列和实测参数。点 **生成并应用 URDF / MJCF**。
3. 核对装配版本、三维显示和校验结果。当前工作站保存到 [b601_rs_workstation.yaml](../configs/profiles/b601_rs_workstation.yaml)。在模拟模式验证后，按界面提示补做标定。
4. 详见 [换装与校准指南](HARDWARE_ASSEMBLY.md)。仅需离线编译和校验时可运行 `.envs/hub/bin/rebot urdf build --profile b601_rs_workstation`。该命令写入模型文件与档案快照，运行中的网关通过界面应用变更。

---

### Step 0.7 — MIT `kp`/`kd` 四阶段安全自动调参 & 基础标定
- [ ] **目标**：根据当前末端负载与任务风格自动整定 6 关节 MIT `kp`/`kd_near`/`kd_far`，并生成带时间戳的版本化快照。
- **支持风格**：
  - `soft_teleop`：柔顺低刚度，适合遥操与人机交互；
  - `precision_grasp`：平衡刚度与阻尼，适合视觉/触觉精准抓取（推荐默认）；
  - `fast_servo`：高响应速度，适合视觉伺服跟随。
- **步骤 1（先在 MuJoCo 完整预演）**：
  ```bash
  cd /home/tony/wey/rebot_developer/rebot_hub
  .envs/hub/bin/rebot calib autotune \
    --profile b601_rs_workstation \
    --style precision_grasp \
    --backend mujoco
  ```
- **步骤 2（实机谨慎执行小幅激励整定）**：
  > 实机首次建议使用更保守的 `--step-deg 2.0`，且手放在 **`Pause` / `F12`** 上随时待命；若出现超调、震荡或跟踪发散，系统会自动中止并回滚到原增益。
  ```bash
  cd /home/tony/wey/rebot_developer/rebot_hub
  .envs/hub/bin/rebot calib autotune \
    --profile b601_rs_workstation \
    --style precision_grasp \
    --backend real \
    --step-deg 2.0
  ```
- **步骤 3（记录后续标定项）**：
  - [ ] **手眼标定（当前 `handeye_stale: true`）**：使用当前腕部相机对 ChArUco / AprilTag 标定板采集多视角位姿并调用 [`handeye_eih.py`](../plugins/calibration/src/rebot_calib_plugins/handeye_eih.py) 求解 `T_ee_cam`，写回 Profile。
  - [ ] **重力与摩擦辨识**：如有新增负载，运行 [`gravity_friction_sysid.py`](../plugins/calibration/src/rebot_calib_plugins/gravity_friction_sysid.py) 更新负载质心与摩擦力矩。
  - [ ] **触觉基线与阈值标定**：空载采集 SEN0705 零偏并运行 [`tactile_calib.py`](../plugins/calibration/src/rebot_calib_plugins/tactile_calib.py)。

---

## 第二部分：后续三阶段开发路线（Phase 1 → Phase 2 → Phase 3）

每当准备进入下一阶段，可在对话中使用 `/plan` 生成该阶段的逐文件详细实施方案，经你确认后再编码落地。

### Phase 1 — Route A 全栈标杆（引擎 + 核心插件 + Agent/MCP + Web & 桌面 App）— **已落地，立即可体验**

#### Step 1.A — 离线 / MuJoCo 零硬件一键体验全栈 Web Studio
- [ ] 启动全栈服务（MuJoCo 仿真臂 + Mock 相机/触觉 + 16 个插件 + Agent + FastAPI 网关 + 已编译前端）：
  ```bash
  cd /home/tony/wey/rebot_developer/rebot_hub
  .envs/hub/bin/rebot up --profile b601_rs_workstation --backend mujoco --mock-sensors --port 8080
  ```
- [ ] 浏览器访问 **http://127.0.0.1:8080**，依次体验：
  1. **五联实时监控**：查看 RGB Set-of-Mark、米制深度、双指 4×8 触觉热力图、3D 点云抓取叉与 6 轴遥测；
  2. **右侧 Agent 对话**：点击「抓杯放盘」→ 生成 `HybridTaskGraph` 与 `ApprovalCard` → 在「混合任务图」用 React Flow 编辑参数/开关 CBF-QP 或断点 → 审批在 MuJoCo 闭环执行；
  3. **3D 数字孪生**：点击「生成当前任务图影子预演」查看半透明青色 `REAL_DRY_RUN` 影子臂轨迹；
  4. **URDF 硬件装配 & 标定自动调参 & MCAP 黑盒回放**：一键编译 Parity、风格化 MIT `kp`/`kd` 整定、录制并拖动时间轴回放 3D 机械臂姿态。

#### Step 1.B — 实机启动 Web Studio（先 `REAL_DRY_RUN` 影子预演，再实机运动）
- [ ] 确认完成第一部分 Step 0.1 ~ 0.5 后，启动实机全栈服务（自动启用 `evdev` 键盘 `Pause`/`F12` 急停与 `LazyArm`）：
  ```bash
  cd /home/tony/wey/rebot_developer/rebot_hub
  .envs/hub/bin/rebot up --profile b601_rs_workstation --backend real --real-sensors --port 8080
  ```
- [ ] 接入真实大模型（二选一或同时配置实现 4090 D 显存热切换）：
  - **本机 Qwen3-VL-32B**：启动本机 vLLM 监听 `http://127.0.0.1:8000/v1`，Web Studio 自动优先使用 `local_vllm`；
  - **云端 Gemini / DashScope**：启动前设置 `export GEMINI_API_KEY=...` 或 `export DASHSCOPE_API_KEY=...`，本机显存不足或 vLLM 未启动时自动无缝切换。

#### Step 1.C — 原生本地桌面软件（独立软件窗口）与官方 MCP Server
- [ ] **直接启动原生独立桌面软件窗口（GTK3 + WebKit2GTK，无浏览器地址栏/标签页，关窗自动安全停机）**：
  ```bash
  .envs/hub/bin/rebot desktop --backend mujoco --port 8080
  # 实机模式：
  # .envs/hub/bin/rebot desktop --backend real --real-sensors --port 8080
  ```
- [ ] **（一次性）注册到 Ubuntu 系统应用菜单（之后可像普通软件一样直接点图标打开）**：
  ```bash
  bash scripts/install_desktop_shortcut.sh
  ```
- [ ] **（可选）原生打包 Tauri 2 独立 `.AppImage`/`.deb` 安装包（一次性安装 Rust 与 WebKit 头文件）**：
  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  sudo apt-get update && sudo apt-get install -y libwebkit2gtk-4.1-dev libgtk-3-dev librsvg2-dev libssl-dev
  cd /home/tony/wey/rebot_developer/rebot_hub/apps/desktop-tauri && npm run build
  ```
- [ ] **作为标准 MCP 2.x Server 暴露给外部 AI 客户端**：
  ```bash
  .envs/hub/bin/rebot mcp --backend mujoco --transport stdio
  ```

---

### Phase 2 — Android 手机 App（100% iOS 兼容）+ 双源统一语音链路 — **已落地，立即可体验**
- [x] **Step 2.1 — `apps/mobile-capacitor`（同源打包 Android APK，保持 100% iOS 兼容，并同步挂载在网关 `/mobile/`）**
  - 局域网扫码一键配对网关（真实可扫 SVG 二维码 `/api/pairing/qr` + `/api/pairing/verify` 校验）；
  - 实时相机流镜像（RGB / Depth / Pointcloud）+ 20 Hz 遥测同步；
  - 移动端专属安全交互：危险动作右滑确认滑块（`SwipeApproveSlider`）、手机震动告警、页面失联/锁屏 `>300 ms` 自动触发 L0 重力保位急停（`MobileSafetyWatchdog`）；
  - 臂旁作业伴侣模式：单手手眼标定采样、Canonical MCAP 录包起停与 RL 奖励/人工干预标注、以及受武装保护的 6D 相对位姿微调接口；
  - 打包 Android APK 辅助脚本：[`scripts/build_android_apk.sh`](../scripts/build_android_apk.sh)。
- [x] **Step 2.2 — `packages/rebot_voice`（双源语音与 `<50 ms` 安全直通词）**
  - 统一 `BaseVoiceAdapter` 兼容三源：电脑 USB UAC 麦阵（`arecord` + RMS VAD + 离线 ASR 槽位）、USB 串口离线硬件语音模块（`0xAA 0x55` 二进制帧与 `CMD:`/`TXT:` ASCII 协议）、手机/桌面麦克风流（`/api/voice/utterance` & `/ws/voice`）；
  - 本地 `<50 ms`（实测 `~0.2 ms`）关键词与硬件指令直通拦截（“停 / 急停 / 暂停 / 回零”绕过 LLM 直接触发 L0 安全核）；
  - 正常语音经 `ReBotAgentOrchestrator` 处理并通过非阻塞 `LocalTTSAnnouncer` 播报；CLI 速测命令：`.envs/hub/bin/rebot voice test --text "立刻急停"`。

---

### Phase 3 — 版本解耦 LeRobot 数采 + 强化学习 RL Studio + 隔离 `uv` Worker 全量接入 — **已落地，立即可体验**
- [x] **Step 3.1 — `packages/rebot_mlops`（版本免疫 LeRobot 数据采集与训练管线）**
  - 采集端统一落盘为 **`Canonical MCAP`**（同步记录多路相机、7 轴状态/指令、4×8×2 触觉阵列、HardwareProfile 快照）；
  - 可插拔 **`LeRobotVersionAdapter`**（`v2.1` / `v3.0` / `vNext` 各自映射到隔离 `.envs/workers/lerobot_*`，未来 LeRobot 升级只需新增 Adapter，无需重写采集代码）；
  - 支持触觉特征通道开关（`full_matrix` / `summary_vector` / `omit`）、DemoGen 轨迹增强（`1×/3×/5×`）、一键提交 BC 训练任务与训练曲线可视化；CLI：`.envs/hub/bin/rebot mlops export --version v3.0 --tactile-mode summary_vector --demogen 3`。
- [x] **Step 3.2 — `packages/rebot_rl`（强化学习训练、验证与部署模块）**
  - 同构 Sim/Real `ReBotRLEnv` 与内置 L0 `SafeActionWrapper`（步长速度钳位 + `r ≤ 0.42 m` 工作空间柱护栏 + 触觉过力回退）；
  - 安全残差动作空间（`residual_osc` / `delta_tcp` / `residual_over_bc` / `delta_q`）；
  - 三条训练路径支持：Sim2Real PPO/SAC、真机 HIL-SERL 在线（自动消费手机伴侣标注）、模仿学习 BC → RL 微调；
  - 上机前 `T0–T3` `Sim2RealGauntletGate` 多级扰动验收闸门，验收通过后一键注册为 Agent 与任务图可直接调用的 `policy.rl_*` 插件；CLI：`.envs/hub/bin/rebot rl train --engine sim2real_ppo_sac --gauntlet`。
- [x] **Step 3.3 — 完整 `VRAM Slot Manager`、全套遥操与重依赖隔离 Worker**
  - 4090 D (48 GB) 显存槽位自动调度：训练重负载前自动卸载本地 `local_vlm` (~24 GB) 并无缝热切云端 API，结束后自动恢复；
  - 接入全套 v15 5-Line 安全装甲遥操设备（`arm102_leader`、`joycon`、`xbox_gamepad`、`palm_vision_v15`、`mobile_6d_pose`：上电对齐 `≤ 8°`、J2/J3 `≤ 1.2 rad/s`、`250 ms` 看门狗、急停锁存）；
  - 声明并校验全部 7 个隔离 `.envs/workers/*` 沙箱清单（[`configs/workers.yaml`](../configs/workers.yaml) + `workers/*/pyproject.toml`）；CLI：`.envs/hub/bin/rebot worker list`。
  - 同步修复手机扫码配对误选 Clash/Mihomo 虚拟 TUN IP (`198.18.0.1`) 的问题：现自动过滤虚拟网卡与 `198.18.0.0/15`，优先绑定真实物理局域网网卡（如 `enp129s0 · 192.168.5.28`），并支持前端多网卡切换。

---

## 第三部分：常用命令速查与故障排查

### 常用命令速查

| 场景 | 命令 |
|---|---|
| 一键系统体检 | `.envs/hub/bin/rebot doctor --check` |
| 实机 CAN 7 轴只读探针 | `.envs/hub/bin/rebot doctor --check --probe-mit` |
| 重建软链资产中枢 | `.envs/hub/bin/rebot assets init` |
| 重编环境（零 Conda） | `bash scripts/setup_envs.sh` |
| 编译 URDF/MJCF + Parity 校验 | `.envs/hub/bin/rebot urdf build --profile b601_rs_workstation` |
| 启动 L0 实时核（MuJoCo / 实机） | `.envs/hub/bin/rebot rt start --profile b601_rs_workstation --backend mujoco`（实机换 `real`） |
| 启动 L1 传感器守护（Mock / 实机） | `.envs/hub/bin/rebot sensor start --profile b601_rs_workstation`（离线加 `--mock`） |
| 运行 MIT `kp`/`kd` 自动调参 | `.envs/hub/bin/rebot calib autotune --profile b601_rs_workstation --style precision_grasp --backend mujoco` |
| 启动全栈 Web Studio（MuJoCo / 实机） | `.envs/hub/bin/rebot up --backend mujoco --mock-sensors --port 8080`（实机换 `--backend real --real-sensors`） |
| 启动本地桌面 App | `.envs/hub/bin/rebot desktop --backend mujoco --port 8080` |
| 启动官方 MCP 2.x Server | `.envs/hub/bin/rebot mcp --backend mujoco --transport stdio` |
| 查看已注册插件 / 技能 | `.envs/hub/bin/rebot plugin list` · `.envs/hub/bin/rebot skill list` |
| CLI 运行混合任务图 | `.envs/hub/bin/rebot graph run pick_and_place_tactile --backend mujoco --mode SIM_RUN` |
| 清理异常残留 POSIX SHM（如有） | `rm -f /dev/shm/rebot_*` |

### 常见故障速查

| 现象 | 原因 | 解决方法 |
|---|---|---|
| 导入 `pinocchio` 时出现 Segmentation Fault | Shell 中混入了 `/opt/ros/*` 的 `PYTHONPATH` 或 `LD_LIBRARY_PATH` | 使用 `.envs/hub/bin/rebot` 或在入口先调用 `sanitize_ros_env()`，勿在当前终端 `source /opt/ros/...` |
| 无法打开 `/dev/tactile_left` / `/dev/ttyACM*`（CH343P 触觉） | 未安装 udev 规则、未加 `ID_MM_DEVICE_IGNORE` 被 ModemManager 占用，或权限不足 | 运行 `.envs/hub/bin/rebot sensor tactile-probe --udev` 安装 `/etc/udev/rules.d/99-rebot-tactile.rules` 并执行 `rebot doctor --check` |
| `can0` 连接失败 | USB 设备缺失、未授权或接口故障 | 查看[电机与总线 → CAN 总线管理](#socketcan)，排除故障后重试 |
| Gemini 305 深度值异常偏大/偏小 | 不同固件/档位深度单位变化（如 0.2 mm vs 1 mm） | `orbbec_gemini305.py` 已自动读取 `get_depth_scale()` 转米制 `float32`，核对相机是否使用 `orbbec_gemini305` 驱动 |
| `evdev` 键盘急停未捕获按键 | 用户不在 `input` 组或启动时加了 `--no-evdev` | 运行 `rebot doctor --check` 确认 `group_input_evdev=OK`，不要传 `--no-evdev` |

---

## 第四部分：总进度打卡表（Master Progress Tracker）

- [x] **Phase 0（代码实施与离线/MuJoCo 21/21 自动化验证）** — 已完成（2026-12-07）
- [x] **Phase 1（Route A 全栈标杆：`rebot_core` + 16 插件 + `rebot_agent`/MCP + `rebot_gateway` + Web Studio & Tauri 2 壳，27/27 测试 + 浏览器实测通过）** — 已完成（2026-12-08）
- [ ] **Phase 0 & 1 实机验收（Step 0.1 ~ 0.7 + Step 1.B 实机 Dry-Run）** — 待逐步实机打卡
- [x] **Phase 2（`rebot_voice` 双源语音 + `<50 ms` 急停直通 + `apps/mobile-capacitor` 手机伴侣 App + QR 扫码配对 + `300 ms` 失联看门狗）** — 已完成（2026-12-08）
- [x] **Phase 3（`rebot_mlops` 版本解耦 LeRobot 导出 + `rebot_rl` RL/Gauntlet 一键注册 `PolicyPlugin` + v15 全量遥操 + 7 隔离 Worker 清单 + `ML & RL 工坊` + 真实局域网 QR 修复，37/37 跨环境测试 + 浏览器实测通过）** — 已完成（2026-12-08）
- [x] **Phase 4（`WorldWatcher` 3 Hz 后台防污染感知 + `UrdfHotSwapCard` 末端热插拔 + `GuidedCalibrationCenter` + `ReBot-Mobile.apk v1.1.0` 原生安卓 App + 桌面 0.36 s 极速退场与对话栏修复）** — 已完成（2026-12-08）
- [x] **Stages A–D 真机生产级全面硬化与体验跃迁（`46/46` 跨环境测试 + 浏览器 E2E 零报错验收）** — 已完成（2026-12-08）
  - **Stage A（真机安全、标定落盘与隔离进程）**：`RealB601RSBackend.disable` 高位失能前 0.5 s 黏性阻尼防坠臂；`ReBotSensorDaemon` 真实 `T_tcp2base @ T_cam2tcp` 刚体手眼链与热重载；实机 `mock_sensors=False` 严禁幻觉物体/合成裁剪；`--backend real` 自动启用 `.envs/rt` 独立子进程隔离；标定与装配变更原子写回档案 YAML + 热重载 L0 Pinocchio 动力学；原生安卓 `MainActivity.java` 运行时权限与 WebView 麦克风/摄像头桥接 + 16 kHz PCM16 离线兜底录音。
  - **Stage B（零刚度拖拽示教与物理遥操硬件驱动）**：`KinestheticTeachManager` 实现 `FREE_TEACH` 零刚度重力拖拽示教、关键帧打点、同步录制关节+触觉+RGB 视频入库 Canonical Store 并支持 1:1 影子/闭环复现；`TeleopHardwareRunner` 接入 Xbox/Joy-Con `evdev` HID、ARM102 串口与掌心视觉硬件读取线程（全量经 v15 5-Line 安全装甲过滤）。
  - **Stage C（MP4 视频导出、Worker 装机、真实 MuJoCo RL 与开放词表 3D）**：`CanonicalEpisodeStore` 与 LeRobot `v2.1/v3.0/vNext` 适配器全量导出真实 `observation.images.wrist_rgbd` `.mp4` 视频；新增 `rebot worker init <name>` 一键装机；`ReBotRLEnv` 接入真实 `mujoco.mj_step` 与质量/摩擦实时 DR；新增 `perception.detect_open_vocab` VLM 开放词表 2D 框 + 米制深度反投影插件。
  - **Stage D（真实 CAD STL 3D 数字孪生、局域网 Token 锁与 `ReBot-Mobile.apk v1.2.0`）**：网关 `/api/urdf/meshes` + Three.js `STLLoader` 渲染真实 B601-RS 25 零件原厂 PBR CAD 模型与蓝晶 STL 影子臂；新增可选局域网 Bearer Token 鉴权中间件（`/api/robot/estop` 永久 100% 免鉴权零门槛）；新增 UDP `18080` / `/api/network/discover` 局域网自动发现与手机内置相机扫码直连（`QRScannerModal`），重新签发 **`ReBot-Mobile.apk v1.2.0`**（4.6 MB）。
- [x] **Phase 5（腕部支架 CAD 装配 v9、右墙与重力现场验收、V14 独立手掌 Worker、交互式拖动示教）** — 离线代码与文档已完成（2026-12-20～21），详见 [PROJECT_STATUS.md](PROJECT_STATUS.md)：
  - **腕部相机支架 CAD 参数化装配（v9）**：4 款支架 STEP/3MF/STL/凸包与 `wrist.py` 组合惯量计算，完成 24 套装配离线校验并更新默认模型至 `6ef3290d0bf0`（137.67 g），详见 [wrist_mounts.md](wrist_mounts.md) 与 [HARDWARE_ASSEMBLY.md](HARDWARE_ASSEMBLY.md)。
  - **右侧 340 mm 边界与重力标定路径现场验收**：新增 `gravity_commissioning.py`、`gravity_safety.py`、`gravity_field_check.py`、制动探针与 `RightWallAcceptance.tsx`，默认辨识调整为 40 姿态双向遍历，详见下方「重力标定路径现场验收」与 [WORKCELL_SAFETY_V13.md](WORKCELL_SAFETY_V13.md)。
  - **V14 手掌视觉追踪独立 Worker 与原生 Orbbec 60 FPS**：新增 `palm_worker.py`（SHM 直连 100 Hz 伺服）与 `native_orbbec_camera.py`（Gemini 2 Binned Sparse Default 60 FPS 与模式恢复）。
  - **交互式拖动示教与路径回放**：新增 `teach_path_store.py`、`teach_keyboard.py`、`teach_controller.py`、Skills `kinesthetic_drag_teach` / `teach_path_replay`、4 个 Agent 工具及技能库内嵌示教控制台，详见 [TEACH_PATHS.md](TEACH_PATHS.md)。
- [ ] **Phase 5 实机监督验收（实物称重、右墙实测验收、重力路径分步验收、V14 60 FPS 实测、拖动示教真机核验）** — 待现场执行
- [x] **Phase 6（硬件装配工作台全面升级与智能 Agent 重构）** — 离线开发、文档与沙箱验收已完成（2026-12-21），详见 [AGENT_GUIDE.md](AGENT_GUIDE.md) 与 [HARDWARE_ASSEMBLY.md](HARDWARE_ASSEMBLY.md)：
  - **硬件兼容统一与 CAD 增强**：`grippers.py` 单一真源（硬/软爪去触觉并统一禁用全部 3 个触觉技能 `auto_tactile_zero_calib`、`fragile_gentle_pick_place`、`pick_and_place_tactile`），24 组合库多维筛选与实时草稿差异条，个人档案管理与 `HubActionDialog` 中文差异弹窗；自定义 CAD 四步向导（5 姿态 × 3 开度凸包碰撞检测、3D 冲突标红高亮、中文命名与内容哈希）。
  - **ReBot Agent 混合双轨 ReAct 与 8 组工具**：正式注册 8 组新工具（按模式严格隔离只读白名单），升级 SQLite FTS5 知识库与分层记忆，补齐多引擎免密钥联网研究（arXiv / GitHub / DuckDuckGo + TUN Fake-IP 兼容 SSRF 防护），取消未经授权的自动云端降级。
  - **隔离开发助手（DevJobs）**：SQLite 持久化（重启可恢复审查）、按改动文件基准 SHA-256 冲突检测、24 步多工具 Bubblewrap 沙箱循环及代码差异着色审查界面。

## 重力标定路径现场验收

真机自动重力标定默认锁定。先在「标定中心 → 专项安全设置」完成当前装配的右侧边界验收，再进入「引导标定中心 → 辨识与重力补偿」。

1. 结束控制任务并确认电机失能。在所需预设下执行离线预检，下载路径报告，核对装配签名、停靠、精校和悬停路径。预检不会发送运动命令。
2. 由具备现场资质的人员按工作站规程确认现场安全，手动到达默认就绪位并使能。页面每次只执行操作员确认的一步，逐段检查路径、七轴反馈、停止余量和现有补偿参数的悬停表现。执行期间可中止，保护触发后必须重新离线预检。
3. 完成全部步骤后，由现场人员可靠托住机械臂，在电机页面确认阻尼失能。标定期间及结束后禁止未经预检的自动归零。失能后在页面逐项确认并提交记录。服务端核对步骤完成记录。不同姿态数量分别验收。装配、规划版本、就绪位、右侧边界实测值或安全配置变化后需重新验收。
4. 重新使能并启动已验收预设时，系统从实时起点重新预检完整路径。保护触发后本次任务终止并撤销该预设的验收开放记录。检查「最近保护触发详情」，由现场人员处理并在反馈连续稳定后手动复位。复位不会续跑原任务，重新开放需要再次验收。

离线停止预测使用保守的跟踪和速度波动预算。真实反馈超出预算时，实时保护仍可中止任务。受控路径检查使用当前补偿参数，自动辨识得到的新参数仍须单独通过悬停验证才会保存。现场验收记录不能替代设备急停、机械支撑和工作站操作规程。
