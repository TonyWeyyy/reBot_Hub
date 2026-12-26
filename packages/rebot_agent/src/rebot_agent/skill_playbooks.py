"""Structured Chinese interactive playbooks for all 26 built-in ReBot Hub skills."""

from __future__ import annotations

from typing import Any
from rebot_contracts.control_parameters import PALM_SPEEDS

SKILL_PLAYBOOKS: dict[str, dict[str, Any]] = {
    "dynamic_6d_cbf_pick_place": {
        "title":"动态目标 6D 预测避障抓放",
        "purpose":"跟踪移动物体，预测抓取位置并规划搬运与放置。",
        "when_to_use":"抓取桌面缓慢移动的目标。",
        "prerequisites":["有效手眼标定、RGB-D、双指触觉与抓取模型"],
        "steps":["锁定观察位","指定目标与容器","确认实测姿态和规划","在孪生中预演","现场验收通过后批准单次执行"],
        "safety_tips":"检查相机盲区和实际净空。目标丢失时重新预演。",
        "panel":"twin",
        "keywords":["动态抓放","预测避障抓放","动态抓取","拦截抓取","dynamic grasp"],
    },
    "auto_gravity_friction_calib": {
        "title": "自动重力与双向摩擦辨识",
        "purpose": "通过两阶段安全辨识（静态重力基底 + 动态 SDP 摩擦/惯量），消除手动拖拽下坠并提升轨迹跟踪精度。",
        "when_to_use": "更换夹爪/相机支架、重新装配腕部、或拖动重力补偿出现明显下坠/回弹时。",
        "prerequisites": ["48V 电机已使能且周围 0.6 m 净空", "先做 Stage-1 再做 Stage-2"],
        "steps": ["在标定向导确认安全条件", "运行 Stage-1 静态重力基底辨识", "通过后按提示执行 Stage-2 预检与半速试跑", "核对验收指标并持久化热生效"],
        "safety_tips": "急停或 M6 故障会立即使旧辨识释放失效；严禁在有障碍物时运行。",
        "panel": "calib",
        "keywords": ["重力标定", "摩擦辨识", "参数辨识", "动力学辨识", "阶段一", "阶段二"],
    },
    "auto_handeye_calibration": {
        "title": "自动多视角 ArUco 手眼标定 (EIH / ETH)",
        "purpose": "求解相机与末端 TCP（眼在手上）或底座（眼在手外）之间的精确 4×4 空间变换矩阵。",
        "when_to_use": "新装/移动腕部相机或外部前置/侧视相机后，或视觉抓取偏差 > 8 mm 时。",
        "prerequisites": ["打印平整的 4×4 ArUco 标定板（无反光）", "确保目标相机已绑定并在线", "真机自动采点前需确保重力标定有效"],
        "steps": ["眼在手外请固定外部相机，把标记板刚性固定到末端。USB 相机需先导入实测内参或打印棋盘格并完成内参标定。眼在手上请固定腕部相机，标记板放在桌面不动。", "核对 ArUco 字典和黑框实测边长，选择自动多视角，点击「开启自由拖动」。", "将同一标记移到画面中央，确保四角清晰。扶稳后点击「记录初始位置」，结束拖动。", "点击「3D 预演」，检查 8 个视角和返回路径。移开双手，确认净空后再批准。", "手动模式请逐帧改变高度和手腕倾角。查看位置与旋转误差，目标为 ≤8 mm、≤3°。"],
        "safety_tips": "若重投影误差大，先剔除离群样本再重算，勿强制覆盖优质共享库。",
        "panel": "monitor",
        "keywords": ["手眼标定", "aruco", "eih", "eth", "眼在手上", "眼在手外"],
    },
    "auto_tactile_zero_calib": {
        "title": "自动触觉空载归零标定",
        "purpose": "采集 SEN0705 双指 4×8 触觉阵列空载基线并消除零点漂移。",
        "when_to_use": "开机发现空载合力偏高、刚换指尖硅胶垫或触觉误报接触时。",
        "prerequisites": ["夹爪完全张开且指尖无任何接触/夹持物", "V13.1 触觉串口在线"],
        "steps": ["确认夹爪没有物品，两侧指尖悬空，移开双手。", "批准归零后等待张爪实际到位并连续停稳。采集期间勿触碰指尖。", "查看左右指核验和保存结果。若提示超时或离线，请检查两侧串口和空载状态，停稳后重试。"],
        "safety_tips": "仅适用于带双指触觉的 V13.1 夹爪；采集过程请勿触碰指尖。",
        "panel": "calib",
        "keywords": ["触觉归零", "触觉校准", "sen0705", "零点漂移"],
    },
    "calibrate_and_autotune": {
        "title": "体检与 MIT kp/kd 自动调参",
        "purpose": "一键做两件事：① 生成工作站中文健康体检清单（CAN0、环境、传感器、标定新鲜度）；② 在安全的 MuJoCo 闭环仿真里测试 MIT 电机增益 `kp/kd_near/kd_far`，输出 6 轴调参前后对比表（超调、阻尼比 ζ、稳态误差、R²）。",
        "when_to_use": "想确认工作站状态是否健康，或感觉关节抖动/偏软/过冲，想科学优化 MIT kp/kd 参数时。",
        "prerequisites": ["无需开启 48V 电机即可跑体检与 MuJoCo 仿真调参", "如需应用至实机，需人工核对对比表并手动确认"],
        "steps": ["点击「运行体检与仿真调参」（默认 backend=mujoco，不会自动改实机）", "查看中文体检红/黄异常项", "审阅 6 轴 kp/kd 调参前后对比表", "确认指标改善后再点击「确认应用至配置/实机」；如手感不佳可点「一键回滚」"],
        "safety_tips": "默认 `apply_immediately=false`，绝不会在未确认前改写实机增益。",
        "panel": "calib",
        "keywords": ["自动调参", "mit调参", "mit自动调参", "kp", "kd", "体检", "autotune", "doctor"],
    },
    "cartesian_impedance": {
        "title": "笛卡尔阻尼重力补偿与阻抗控制（QQ弹弹）",
        "purpose": "在末端执行器上构建虚拟弹簧-阻尼系统，支持手推柔顺偏置并自动弹回平衡点（或切换纯手拖悬停重力补偿）。",
        "when_to_use": "调试重力补偿手感、进行柔顺接触演示或需要手推交互时。",
        "prerequisites": ["重力补偿标定已通过且有效", "48V 电机已使能"],
        "steps": ["确认初始姿态安全后启动笛卡尔阻抗", "轻推末端感受虚拟弹性回位", "可随时点击「以当前位姿为平衡点」或切换阻尼重力补偿", "结束时点击「退出并锁紧保位」"],
        "safety_tips": "切勿剧烈撞击或超出工作空间边界；遇异常立即按 Space 或 F12。",
        "panel": "twin",
        "keywords": ["笛卡尔阻抗", "qq弹弹", "阻抗控制", "虚拟弹簧"],
    },
    "collision_safe_inspection_sweep": {
        "title": "智能视觉柔顺巡检",
        "purpose": "按框选区域或示教关节视点低速巡视，逐点到位拍照并记录检测结果。",
        "when_to_use": "检查桌面区域或重复巡检多个视点。",
        "prerequisites": ["真实视点与相机标定有效", "确认全臂净空与急停"],
        "steps": ["选择区域或完整示教视点", "预演并核对路线", "批准执行并查看逐点报告", "遇阻后排查现场，重新预演剩余视点再批准"],
        "safety_tips": "遇阻停止，不自动退让。",
        "panel": "twin",
        "keywords": ["防碰撞巡检", "柔顺巡检", "碰撞回弹", "多视点巡检", "inspection sweep"],
    },
    "compliant_precision_place": {
        "title": "智能接触感知轻放",
        "purpose": "持物状态下沿 Z 轴低刚度缓降（默认沿当前 TCP XY 垂直下落），通过 GMO 感知触桌瞬间自动停靠并柔和松爪，防止砸坏玻璃杯等易碎物。",
        "when_to_use": "需要把脆弱物品轻放到未知高度或略有起伏的桌面/托盘上时。",
        "prerequisites": ["机械臂已持稳物体且位于落点上方（或先示教固定落点）", "Dry-Run 可无物体预演轨迹"],
        "steps": ["可选点击「拖动设置落点」记录固定位置，否则默认沿当前 TCP XY 垂直下降", "先点「3D 孪生预演」确认下落路径", "点击「批准执行」，稳定承托并卸载后才允许松爪", "查看卡片回报的实测接触高度与峰值外力矩"],
        "safety_tips": "下落速度默认 0.035 m/s、刚度 80 N/m，避免硬冲击；不要将手放在末端正下方。",
        "panel": "twin",
        "keywords": ["柔顺轻放", "接触轻放", "防磕碰", "力控放置", "compliant place", "soft place"],
    },
    "compliant_wipe_surface": {
        "title": "智能区域恒力擦拭",
        "purpose": "无需六维力传感器，利用电机电流 + GMO 实现桌面恒定法向力光栅擦拭（平滑切入 → 往复擦拭 → 柔和抬离）。",
        "when_to_use": "想演示无力传感器恒力控制、清洁小块桌面或擦拭白板时。",
        "prerequisites": ["建议夹爪先夹持海绵/软布", "提前通过「拖动设置擦拭中心/桌面高度」标定真实桌面 Z"],
        "steps": ["点击「拖动设置擦拭中心」把布面轻贴桌面中心并记录高度", "设置擦拭范围（W×H）、法向压紧力（1–8 N，推荐 3.0–4.5 N）与往复次数", "先点「3D 孪生预演」检查光栅路径", "确认范围无杂物后点击「批准执行」"],
        "safety_tips": "法向力为估计值，须经外部测力验证。",
        "panel": "twin",
        "keywords": ["恒力擦拭", "桌面擦拭", "擦桌子", "擦拭", "wipe"],
    },
    "digital_twin_teleop_v15": {
        "title": "双向 3D 数字孪生控制（mujoco_teleop_v15）",
        "purpose": "在 3D 数字孪生视口中拖拽目标球或调整关节，先看蓝晶影子预演，再确认驱动真机低延迟跟随。",
        "when_to_use": "想在三维界面精确指挥末端位置/姿态，或在无手柄时做安全的远程操作。",
        "prerequisites": ["建议先完成重力补偿标定", "真机操控前需 48V 使能"],
        "steps": ["打开 3D 数字孪生并点击「双向孪生控制」", "拖拽 3D Gizmo 或调节姿态滑块观察蓝晶影子", "确认安全后切换并使能真机跟随", "结束后点击「退出数字孪生控制」"],
        "safety_tips": "始终遵循先影子预演、后真机跟随原则；按 F12 可随时急停。",
        "panel": "twin",
        "keywords": ["数字孪生", "双向孪生", "twin teleop", "v15"],
    },
    "fragile_gentle_pick_place": {
        "title": "易碎物极轻触觉抓放（L1/L2）",
        "purpose": "使用 L1/L2 低力阈值触觉闭环抓取鸡蛋、纸杯、玻璃杯等易碎物，防止捏扁或滑落。",
        "when_to_use": "抓取薄纸杯、空玻璃杯、草莓等脆弱物体。",
        "prerequisites": ["V13.1 双指触觉在线且已归零", "手眼标定与夹爪行程有效"],
        "steps": ["在视觉抓取卡片确认目标物体", "选择 L1_ultra_fragile 或 L2_fragile 力度档位", "先做 3D 孪生预演核对抓姿", "确认净空后执行抓放"],
        "safety_tips": "无触觉夹爪不支持本技能；若提示夹爪未标定请先完成开合行程设置。",
        "panel": "monitor",
        "keywords": ["易碎物", "极轻抓取", "l1", "l2", "fragile"],
    },
    "gravity_comp_test": {
        "title": "全自动重力补偿悬停自测",
        "purpose": "验证当前重力补偿参数在多个典型姿态下是否能稳定悬停不明显下坠。",
        "when_to_use": "刚完成 Stage-1 重力标定或微调了重力缩放系数后快速验收效果。",
        "prerequisites": ["检查实体墙面和全臂净空", "48V 电机已使能且周围净空"],
        "steps": ["点击启动悬停自测（或选择手动拖拽重力测试）", "观察各姿态 5 秒下坠角度/毫米误差", "根据提示保存系数或重新标定"],
        "safety_tips": "若测试下坠超限会自动中止并锁定；手动拖拽测试建议扶住机械臂。",
        "panel": "calib",
        "keywords": ["悬停自测", "重力补偿测试", "下坠测试", "gravity test"],
    },
    "gripper_cycle_check": {
        "title": "夹爪开合自检与触觉验证",
        "purpose": "执行一次慢速安全的夹爪闭合→张开循环，确认 J7 RS-00 电机行程与触觉读数正常。",
        "when_to_use": "每次上电或重新标定夹爪行程后的常规点检。",
        "prerequisites": ["夹爪内无易碎物或手指", "已完成夹爪开合行程设置"],
        "steps": ["确认夹爪周围净空", "批准执行开合自检", "检查闭合/张开到位角度与触觉基线"],
        "safety_tips": "如遇负数角度卡顿，请使用最新的夹爪标定向导微调并确认 V13.1 触觉未误触发。",
        "panel": "monitor",
        "keywords": ["夹爪自检", "开合自检", "夹爪验证", "gripper check"],
    },
    "kinesthetic_drag_teach": {
        "title": "交互式拖动示教录制",
        "purpose": "开启重力补偿自由拖动，手拉机械臂录制包含夹爪开合事件的平滑示教路径并命名保存。",
        "when_to_use": "快速示教复杂搬运/插拔动作，并作为积木复用进混合任务图。",
        "prerequisites": ["重力补偿已生效", "48V 电机已使能"],
        "steps": ["启动示教进入锁臂待命（HOLD_GRAVITY）", "按 Space 开始拖动录制（再按 Space 暂停锁死）", "按 G 键切换夹爪开合补录", "按 Enter 结束并输入名称保存至路径库"],
        "safety_tips": "暂停期间空闲时间自动跳过；回放前建议先用 3D 影子预演。",
        "panel": "skills",
        "keywords": ["拖动示教", "示教录制", "手拉示教", "drag teach"],
    },
    "open_vocab_pick_and_place": {
        "title": "开放词表任意物体抓放（VLM 3D）",
        "purpose": "通过 YOLOE / 开放词表检测任意中文/英文描述的目标物体并完成 6-DoF 抓取。",
        "when_to_use": "想抓取默认列表之外的任意桌面物品（如「绿色水瓶」「订书机」）。",
        "prerequisites": ["腕部相机在线且手眼标定有效", "已设定默认观测位姿"],
        "steps": ["在视觉抓取卡片输入目标类别或直接说物体名称", "调节置信度阈值并刷新识别", "先做 3D 预演确认抓姿", "批准执行抓取"],
        "safety_tips": "透明/反光物体深度噪点较多，请优先降低速度并留意碰桌风险。",
        "panel": "monitor",
        "keywords": ["开放词表", "任意物体", "open vocab", "yoloe"],
    },
    "palm_vision_tracking": {
        "title": "手掌视觉实时跟随（palm_follow_v14 + 3D孪生）",
        "purpose": "启动独立 60 fps 手掌识别专用窗口，机械臂实时平滑跟随手掌 3D 位置与捏合开合夹爪。",
        "when_to_use": "演示直观的人机手势遥操作或快速挥手引导机械臂。",
        "prerequisites": ["腕部/前置相机已就绪", "48V 电机已使能且周围留足空间"],
        "steps": ["点击启动打开独立手掌追踪窗口", "在独立窗口或 Hub 中按 Space 开始/暂停跟随", f"先选慢速 {PALM_SPEEDS['slow']:g}°/s，再捏合拇指和食指。中速 {PALM_SPEEDS['medium']:g}°/s，快速 {PALM_SPEEDS['fast']:g}°/s。丢手时暂停，重新入镜后核对开度", "按 Q/Esc 退出并悬停锁定"],
        "safety_tips": "请保持与镜头 0.35 m 左右安全距离，避免快速猛甩手臂。",
        "panel": "twin",
        "keywords": ["手掌追踪", "手掌跟随", "手势控制", "palm follow", "v14"],
    },
    "pick_and_place_tactile": {
        "title": "视触觉闭环抓放（含障碍物避让）",
        "purpose": "结合 RGB-D 目标检测、Pinocchio 6-DoF 抓姿规划与 SEN0705 触觉防滑闭环完成单物体稳妥抓放。",
        "when_to_use": "日常桌面单目标抓取与搬运。",
        "prerequisites": ["腕部相机、手眼标定与夹爪开合行程已就绪", "真机需检查实体墙面和全臂净空"],
        "steps": ["确认/拖动设定观测位姿并识别目标", "选择目标与可用算法。全局默认六档 L4，易碎品仍限力。「仅本任务力控」可指定 L1–L6 或无级，持物中不可切换", "先点「3D 孪生预演」检查避障轨迹", "确认无碰撞后执行抓取"],
        "safety_tips": "闭合被拦截时先查看五联监控的「最近触觉事件」。离线请检查供电和连接，未核验请做空载归零和左右指核验。若压力或力矩超限，先承托物体并停止任务。",
        "panel": "monitor",
        "keywords": ["视觉抓取", "视触觉抓放", "抓取物体", "pick and place"],
    },
    "preflight_safety_check": {
        "title": "上电开机前全链路安全自检",
        "purpose": "只读检查急停状态、M6 监督、CAN 总线、触觉、相机在线状态和标定新鲜度。",
        "when_to_use": "每天开机或更换硬件后、执行任何真机任务前。",
        "prerequisites": ["无特殊前置条件（纯只读/安全检查）"],
        "steps": ["点击批准执行或运行安全自检", "逐项核对通过/警告清单", "按提示修复未在线设备或过期标定"],
        "safety_tips": "本技能不会触发任何 48V 大幅运动。",
        "panel": "calib",
        "keywords": ["开机自检", "安全自检", "preflight", "上电检查"],
    },
    "ready_observe_pose": {
        "title": "一键观测准备位（抬臂开爪）",
        "purpose": "与「智能视觉抓取」共用同一份持久化默认观测位姿（`observation_pose_rad`）。支持手动拖动设定，一键张开夹爪并抬臂到俯视视野最佳位置，立刻刷新 3D 检测。",
        "when_to_use": "想自定义一个舒服的俯视拍照位置，或在每次任务前后快速归位重新扫描桌面。",
        "prerequisites": ["48V 电机已使能（用于拖动示教和移动）"],
        "steps": ["首次使用点击「开启自由拖动设定位姿」，手扶机械臂摆到清晰俯视桌面的角度", "点击「锁定并记录位姿（自动识别）」持久化保存", "以后点击「回到观测位姿」或「批准执行」即可一键复用"],
        "safety_tips": "记录前确保相机不被夹爪遮挡且四周留有抬臂净空。",
        "panel": "monitor",
        "keywords": ["观测准备位", "一键观测", "设置观测位", "抬臂开爪", "ready pose", "observe pose"],
    },
    "safe_handover_to_human": {
        "title": "人机柔顺递物（碰撞保护递送）",
        "purpose": "说「请把桌面上的 toy 拿过来递给我」。先抓取指定物体，再用腕部深度相机定位接物手掌。说「固定交接点」可改用示教点。",
        "when_to_use": "递送轻小、无尖角的物品。",
        "prerequisites": ["腕部相机已标定，触觉已核验，已用承托夹具完成验收。请先清空运动区域。"],
        "steps": ["先点击预演，核对目标和抓取路径。同名物体请点选编号，未找到请调整观测位后重试。", "确认净空并批准，抓取和抬升时保持双手远离。", "听到接物提示后，在腕部画面内伸出一只手，掌心向上、手指伸直，停在物体下方。", "等待机械臂停稳，向上轻托物体底部，不拉扯夹爪。持续承托、双指和深度均通过核验后才自动松爪。", "等夹爪张开并撤离后再移开手。"],
        "safety_tips": "手掌丢失或未确认承托时停止递送。检查夹持状态，清除遮挡后说「递给我」重新预演。不要强拉。",
        "panel": "twin",
        "keywords": ["人机递物", "递物", "递给我", "交给我", "handover", "pass me"],
    },
    "safe_home_parking": {
        "title": "防坠臂安全回零停泊",
        "purpose": "按防摔路径平滑回归 HOME 停泊姿态，可选结束后安全失能。",
        "when_to_use": "实验结束关机前或需要将机械臂收回到低重心安全姿态时。",
        "prerequisites": ["确认急停未锁存且回零路径净空"],
        "steps": ["确认桌面无高大障碍物阻挡", "批准执行安全回零", "到位后如需断电可安全失能 48V"],
        "safety_tips": "若处于急停锁定且抬起状态，请先人工托住机械臂再执行防摔阻尼失能。",
        "panel": "twin",
        "keywords": ["安全回零", "停泊", "归零", "home parking"],
    },
    "scene_scan_and_obstacle_map": {
        "title": "全景桌面扫描与 3D 避障建模",
        "purpose": "维护独立的 2–5 个全景观测视角（可手动拖动示教），逐点采集并在 `base_link` 下做 3D 空间去重融合，发布统一 `ObstacleField` 到 L0 100 Hz CBF-QP 并在 3D 数字孪生高亮显示。",
        "when_to_use": "桌面物体较多、单一视角存在遮挡盲区，需要建立准确 3D 避障场时。",
        "prerequisites": ["腕部相机在线且手眼标定有效", "已设定至少 2 个观测视角（默认提供左/中/右预设）"],
        "steps": ["在卡片检查预设视角，或点「拖动新增观测视角」自定义 2–5 个查看位置", "先点「3D 孪生预演」检查扫查顺序，再点「批准执行」", "完成后点「查看建模结果」，在「3D 数字孪生 → 场景建模 → 最近扫描」旋转缩放彩色点云。灰格表示未观测区域。切换「避障模型」可检查当前障碍物，桌面变化请重新扫描"],
        "safety_tips": "独立视角列表不会覆盖视觉抓取的单一默认观测位姿。",
        "panel": "twin",
        "keywords": ["全景扫描", "全景桌面扫描", "3d避障建模", "障碍物建模", "多视角扫描", "scene scan"],
    },
    "tabletop_bin_sorting": {
        "title": "桌面多物分类收纳（分拣入盘）",
        "purpose": "独立于基础单物视觉抓取的多物体分拣系统：支持视觉容器与拖动示教目标区、自然语言/结构化规则、逐轮重扫、动态避障、自适应力度（易碎物柔顺轻放）、失败重试/跳过及汇总报告。",
        "when_to_use": "桌面散落多个不同类别/颜色/易碎度物体，需要按规则批量收纳进不同托盘或区域时。",
        "prerequisites": ["腕部相机与手眼标定有效", "至少配置 1 个视觉容器或拖动示教分区"],
        "steps": ["在分拣控制台卡片确认/拖动新增目标分区", "选择规则模式（智能自动/按类别/按颜色/按易碎度/自定义）或直接输入自然语言规则", "点击「生成分拣计划」核对物品队列、目标区与力度档位", "点击「执行批量分拣」，实时追踪进度并在结束后查看汇总报告"],
        "safety_tips": "本技能已完全独立于基础视觉抓取卡片，请核对相机盲区与实体墙面净空。",
        "panel": "monitor",
        "keywords": ["分类收纳", "分拣入盘", "多物分拣", "整理桌面", "收拾桌面", "sorting", "tidy up"],
    },
    "tcp_pivot_multi_pose": {
        "title": "TCP 定点多姿态环绕（PolicyIK）",
        "purpose": "保持指尖/TCP 空间位置不动，仅绕定点平滑旋转 Pitch / Yaw / Roll 姿态，展示高精 6-DoF IK 跟踪性能。",
        "when_to_use": "多角度检测目标、测试手眼/动力学精度或演示机械臂灵活性。",
        "prerequisites": ["48V 电机已使能", "建议先在较小摆幅下测试"],
        "steps": ["在面板选择环绕模式（圆锥/俯仰/偏航）和 TCP 偏置", "确认摆幅与速度安全后启动", "可按 Space 暂停/继续或 Esc 停止回正"],
        "safety_tips": "注意法兰线缆与腕部相机绕转余量，避免过度滚转拉扯线束。",
        "panel": "twin",
        "keywords": ["tcp环绕", "定点环绕", "多姿态环绕", "tcp pivot"],
    },
    "teach_path_replay": {
        "title": "已命名示教路径回放",
        "purpose": "按可调倍速（0.5x–1.2x）回放已录制的示教路径，支持 3D 影子预演与单步暂停。",
        "when_to_use": "重复执行此前手动拖动示教保存下来的动作轨迹。",
        "prerequisites": ["已存在至少 1 条已命名示教路径", "确认桌面布置与录制时一致"],
        "steps": ["在技能库或 Agent 中选择路径名称与倍速", "强烈建议先点「3D 影子预演」", "确认无遮挡后批准真机回放（Space 暂停，Esc 中止）"],
        "safety_tips": "若桌面物体有变化请重新录制或先开启 CBF-QP 避障。",
        "panel": "skills",
        "keywords": ["路径回放", "示教回放", "回放路径", "replay path"],
    },
    "track_moving_target_6d": {
        "title": "动态目标 6D 位姿追踪（ESKF）",
        "purpose": "启动后台连续 6D ESKF 追踪会话（5–8 Hz），通过 3D 最近邻 + 类别稳定关联修复 ID 跳变，实时输出线速度向量、提前量预测点并叠加在 2D RGB 与 3D 数字孪生上。**纯只读感知，绝不动臂。**",
        "when_to_use": "观察移动物体轨迹、估算抓前提前量或验证相机 3D 检测稳定性时。",
        "prerequisites": ["腕部相机在线（仿真或实机均可运行，无需使能 48V 电机）"],
        "steps": ["在追踪卡片输入目标名称或点选目标，尽量只保留一个同类目标", "检查目标深度和观测位，选择追踪后端，点击「启动追踪」", "切换到「五联监控」或「3D 数字孪生」（勾选「6D 追踪」图层）查看速度箭头与预测落点", "虚线框表示短时预测。若持续搜索，请移开同类干扰物、检查深度及遮挡，重新锁定目标。结束后点击「停止追踪」"],
        "safety_tips": "本技能为 L0_READONLY 只读感知与规划，绝不会下发任何运动指令。",
        "panel": "monitor",
        "keywords": ["动态追踪", "6d追踪", "eskf", "目标追踪", "持续追踪", "track target"],
    },
}


def match_skill_playbook(message: str) -> tuple[str, dict[str, Any]] | None:
    """Match a user question about a skill (e.g. 'XXX怎么用？' / 'XXX是干嘛的') to its Chinese playbook."""
    low = (message or "").strip().lower()
    if not low:
        return None
    best: tuple[str, dict[str, Any]] | None = None
    best_score = 0
    for name, pb in SKILL_PLAYBOOKS.items():
        score = 0
        if name.lower() in low:
            score += 20
        title_low = str(pb.get("title", "")).lower()
        if title_low and title_low in low:
            score += 18
        for kw in pb.get("keywords") or []:
            kw_low = str(kw).lower()
            if kw_low and kw_low in low:
                score += max(3, len(kw_low))
        if score > best_score:
            best_score = score
            best = (name, pb)
    return best if best_score >= 3 else None


def format_playbook_markdown(skill_name: str, pb: dict[str, Any]) -> str:
    title = pb.get("title") or skill_name
    purpose = pb.get("purpose") or ""
    when = pb.get("when_to_use") or ""
    prereqs = "\n".join(f"- {p}" for p in (pb.get("prerequisites") or []))
    steps = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(pb.get("steps") or []))
    safety = pb.get("safety_tips") or ""
    parts = [f"### {title} (`{skill_name}`)"]
    if purpose:
        parts.append(f"**这是干嘛用的**：{purpose}")
    if when:
        parts.append(f"**适用场景**：{when}")
    if prereqs:
        parts.append(f"**前置检查**：\n{prereqs}")
    if steps:
        parts.append(f"**操作步骤**：\n{steps}")
    if safety:
        parts.append(f"**安全提示**：{safety}")
    parts.append(f"想直接打开交互向导，可以点击技能库对应卡片的 **「Agent 引导」**，或对我说 **「启动 {title}」**。")
    return "\n\n".join(parts)
