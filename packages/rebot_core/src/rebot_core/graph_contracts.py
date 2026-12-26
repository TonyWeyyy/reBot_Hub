"""Single source of truth for Hybrid Task Graph composability, Chinese labels, and parameter schemas."""

from __future__ import annotations

from typing import Any

from rebot_contracts.control_parameters import tier_options

FORCE_TIER_OPTIONS = tier_options()

# 10 verified closed-loop composable skills + exact block parameter schemas
SKILL_COMPOSABILITY: dict[str, dict[str, Any]] = {
    "ready_observe_pose": {
        "composable": True,
        "composability_reason": "",
        "block_params_schema": {
            "use_vision_obs_pose": {"label": "使用已保存观测位", "type": "boolean", "default": True},
            "max_speed_rad_s": {"label": "最大速度 (rad/s)", "type": "number", "default": 0.4, "min": 0.05, "max": 0.95, "step": 0.05},
        },
    },
    "safe_home_parking": {
        "composable": True,
        "composability_reason": "",
        "block_params_schema": {
            "disable_on_done": {"label": "到位后失能电机", "type": "boolean", "default": False},
        },
    },
    "gripper_cycle_check": {
        "composable": True,
        "composability_reason": "",
        "block_params_schema": {
            "err_tol_deg": {"label": "到位容差 (°)", "type": "number", "default": 12.0, "min": 2.0, "max": 30.0, "step": 1.0},
        },
    },
    "preflight_safety_check": {
        "composable": True,
        "composability_reason": "",
        "block_params_schema": {
            "margin_m": {"label": "CBF 安全裕度 (m)", "type": "number", "default": 0.045, "min": 0.015, "max": 0.15, "step": 0.005},
        },
    },
    "scene_scan_and_obstacle_map": {
        "composable": True,
        "composability_reason": "",
        "block_params_schema": {
            "return_to_observe": {"label": "扫完回观测位", "type": "boolean", "default": True},
            "box_ttl_s": {"label": "障碍物有效时长 (s)", "type": "number", "default": 35.0, "min": 5.0, "max": 300.0, "step": 5.0},
        },
    },
    "pick_and_place_tactile": {
        "composable": True,
        "composability_reason": "",
        "block_params_schema": {
            "target": {"label": "抓取目标", "type": "string", "default": "", "required_on_real": True, "placeholder": "如 cup / #1"},
            "destination": {"label": "放置容器/区域", "type": "string", "default": "tray", "placeholder": "如 tray / green_tray"},
            "force_tier": {"label": "力控档位", "type": "select", "default": "L4_standard", "options": FORCE_TIER_OPTIONS},
            "max_speed_rad_s": {"label": "最大速度 (rad/s)", "type": "number", "default": 0.35, "min": 0.05, "max": 0.9, "step": 0.05},
        },
    },
    "open_vocab_pick_and_place": {
        "composable": True,
        "composability_reason": "",
        "block_params_schema": {
            "query": {"label": "开放词表描述", "type": "string", "default": "tabletop target object", "placeholder": "如 green bottle"},
            "target": {"label": "目标标签", "type": "string", "default": "", "required_on_real": True, "placeholder": "如 bottle"},
            "destination": {"label": "放置容器/区域", "type": "string", "default": "green_tray", "placeholder": "如 green_tray"},
            "force_tier": {"label": "力控档位", "type": "select", "default": "L4_standard", "options": FORCE_TIER_OPTIONS},
            "max_speed_rad_s": {"label": "最大速度 (rad/s)", "type": "number", "default": 0.35, "min": 0.05, "max": 0.9, "step": 0.05},
        },
    },
    "fragile_gentle_pick_place": {
        "composable": True,
        "composability_reason": "",
        "block_params_schema": {
            "target": {"label": "易碎目标", "type": "string", "default": "", "required_on_real": True, "placeholder": "如 paper cup / #1"},
            "destination": {"label": "放置容器/区域", "type": "string", "default": "tray", "placeholder": "如 tray"},
            "force_tier": {"label": "力控档位", "type": "select", "default": "L2_fragile", "options": FORCE_TIER_OPTIONS},
            "compliant": {"label": "启用接触轻放 (需验收)", "type": "boolean", "default": False},
            "max_speed_rad_s": {"label": "最大速度 (rad/s)", "type": "number", "default": 0.25, "min": 0.05, "max": 0.6, "step": 0.05},
        },
    },
    "tabletop_bin_sorting": {
        "composable": True,
        "composability_reason": "",
        "block_params_schema": {
            "rule_mode": {
                "label": "分拣规则",
                "type": "select",
                "default": "auto_smart",
                "options": [
                    {"value": "auto_smart", "label": "智能综合"},
                    {"value": "by_category", "label": "按类别"},
                    {"value": "by_color", "label": "按颜色"},
                    {"value": "by_fragility", "label": "按易碎度"},
                ],
            },
            "instruction": {"label": "自然语言补充规则", "type": "string", "default": "", "placeholder": "如 红色放左边托盘"},
            "max_retries_per_item": {"label": "单件最大重试", "type": "number", "default": 1, "min": 0, "max": 3, "step": 1},
        },
    },
    "safe_handover_to_human": {
        "composable": True,
        "composability_reason": "",
        "block_params_schema": {
            "target": {"label": "递送目标", "type": "string", "default": "", "required_on_real": True, "placeholder": "如 cup / #1"},
            "handover_mode": {
                "label": "交接模式",
                "type": "select",
                "default": "palm",
                "options": [
                    {"value": "palm", "label": "视觉寻掌递送"},
                    {"value": "fixed", "label": "固定交接点"},
                ],
            },
            "wait_timeout_s": {"label": "接物超时 (s)", "type": "number", "default": 15.0, "min": 3.0, "max": 60.0, "step": 1.0},
        },
    },
    # 16 non-composable skills (remain runnable standalone via Agent/Skills Gallery)
    "palm_vision_tracking": {"composable": False, "composability_reason": "常驻视觉遥操会话，占用相机与控制权，仅限独立运行"},
    "digital_twin_teleop_v15": {"composable": False, "composability_reason": "常驻双向孪生交互会话，仅限独立运行"},
    "kinesthetic_drag_teach": {"composable": False, "composability_reason": "人工自由拖动录制会话，仅限在示教台独立运行"},
    "cartesian_impedance": {"composable": False, "composability_reason": "常驻柔顺阻抗控制模式，占用电机租约，仅限独立运行"},
    "track_moving_target_6d": {"composable": False, "composability_reason": "后台持续 6D ESKF 追踪会话，仅限独立运行"},
    "tcp_pivot_multi_pose": {"composable": False, "composability_reason": "持续环绕演示会话，仅限在孪生面板独立运行"},
    "auto_gravity_friction_calib": {"composable": False, "composability_reason": "独立重力/摩擦辨识向导（引擎限制禁止拼接多节点）"},
    "auto_handeye_calibration": {"composable": False, "composability_reason": "独立多视角手眼标定向导，需人工核验"},
    "auto_tactile_zero_calib": {"composable": False, "composability_reason": "独立触觉归零与左右指人工核验向导"},
    "calibrate_and_autotune": {"composable": False, "composability_reason": "独立 MIT 自动调参向导，需人工确认对比表"},
    "gravity_comp_test": {"composable": False, "composability_reason": "独立悬停自测流程，仅限在标定中心运行"},
    "teach_path_replay": {"composable": False, "composability_reason": "空路径模板；请直接从下方「已录制示教路径」添加具体路径积木"},
    "dynamic_6d_cbf_pick_place": {"composable": False, "composability_reason": "依赖动态追踪锁目标与现场验收，仅限独立运行"},
    "collision_safe_inspection_sweep": {"composable": False, "composability_reason": "需在专属卡片框选/示教巡检区并完成验收"},
    "compliant_wipe_surface": {"composable": False, "composability_reason": "需在专属卡片框选擦拭区域与桌面高度并完成验收"},
    "compliant_precision_place": {"composable": False, "composability_reason": "需在专属卡片指定轻放点位并完成测力验收"},
}

# 20 composable atomic plugins grouped across 6 Chinese categories
PLUGIN_CATALOG_META: dict[str, dict[str, Any]] = {
    # 感知检测
    "perception.detect_scene": {
        "composable": True,
        "category_cn": "感知检测",
        "label_cn": "场景目标检测",
        "ui_schema": {"params": {
            "cam_id": {"label": "相机 ID", "type": "string", "default": "wrist_rgbd"},
            "query": {"label": "目标过滤词", "type": "string", "default": "", "placeholder": "留空检测全部"},
            "use_depth_fusion": {"label": "多帧深度融合", "type": "boolean", "default": True},
        }},
    },
    "perception.detect_open_vocab": {
        "composable": True,
        "category_cn": "感知检测",
        "label_cn": "开放词表检测",
        "ui_schema": {"params": {
            "cam_id": {"label": "相机 ID", "type": "string", "default": "wrist_rgbd"},
            "query": {"label": "描述词", "type": "string", "default": "tabletop target object", "placeholder": "如 green cup"},
        }},
    },
    "perception.update_obstacles": {
        "composable": True,
        "category_cn": "感知检测",
        "label_cn": "更新 3D 避障场",
        "ui_schema": {"params": {
            "exclude_label": {"label": "排除目标标签", "type": "string", "default": "", "placeholder": "待抓取目标名"},
        }},
    },
    "perception.panoramic_scan_fuse": {
        "composable": True,
        "category_cn": "感知检测",
        "label_cn": "全景扫描融合",
        "ui_schema": {"params": {
            "cam_id": {"label": "相机 ID", "type": "string", "default": "wrist_rgbd"},
            "cluster_radius_m": {"label": "去重半径 (m)", "type": "number", "default": 0.065, "min": 0.02, "max": 0.2, "step": 0.005},
            "box_ttl_s": {"label": "障碍存活时长 (s)", "type": "number", "default": 35.0, "min": 5.0, "max": 300.0, "step": 5.0},
            "return_to_observe": {"label": "扫完回观测位", "type": "boolean", "default": True},
        }},
    },
    "perception.track_6d_eskf": {
        "composable": True,
        "category_cn": "感知检测",
        "label_cn": "单步 6D ESKF 滤波",
        "ui_schema": {"params": {
            "alpha": {"label": "位置增益 α", "type": "number", "default": 0.65, "min": 0.1, "max": 1.0, "step": 0.05},
            "beta": {"label": "速度增益 β", "type": "number", "default": 0.18, "min": 0.01, "max": 0.8, "step": 0.02},
            "lead_s": {"label": "预测提前量 (s)", "type": "number", "default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05},
        }},
    },
    # 抓取规划
    "grasp.plan_candidates": {
        "composable": True,
        "category_cn": "抓取规划",
        "label_cn": "规划 6D 抓姿候选",
        "ui_schema": {"params": {
            "target": {"label": "目标标签", "type": "string", "default": "", "required_on_real": True, "placeholder": "如 cup / #1"},
            "algorithm": {
                "label": "规划算法",
                "type": "select",
                "default": "obb",
                "options": [
                    {"value": "obb", "label": "OBB 几何规划"},
                    {"value": "graspnet", "label": "GraspNet"},
                    {"value": "anygrasp", "label": "AnyGrasp"},
                ],
            },
            "use_sidecup": {"label": "杯体侧抓优先", "type": "boolean", "default": True},
        }},
    },
    "sorting.plan_batch": {
        "composable": True,
        "category_cn": "抓取规划",
        "label_cn": "生成多物分拣计划",
        "ui_schema": {"params": {
            "cam_id": {"label": "相机 ID", "type": "string", "default": "wrist_rgbd"},
            "rule_mode": {
                "label": "分拣规则",
                "type": "select",
                "default": "auto_smart",
                "options": [
                    {"value": "auto_smart", "label": "智能综合"},
                    {"value": "by_category", "label": "按类别"},
                    {"value": "by_color", "label": "按颜色"},
                    {"value": "by_fragility", "label": "按易碎度"},
                ],
            },
            "instruction": {"label": "自然语言规则", "type": "string", "default": ""},
            "rescan": {"label": "规划前重扫", "type": "boolean", "default": True},
        }},
    },
    # 抓放与分拣
    "grasp.execute_pick": {
        "composable": True,
        "category_cn": "抓放与分拣",
        "label_cn": "执行触觉抓取",
        "ui_schema": {"params": {
            "target": {"label": "目标标签", "type": "string", "default": "", "required_on_real": True, "placeholder": "如 cup / #1"},
            "force_tier": {"label": "力控档位", "type": "select", "default": "L4_standard", "options": FORCE_TIER_OPTIONS},
            "max_speed_rad_s": {"label": "最大速度 (rad/s)", "type": "number", "default": 0.35, "min": 0.05, "max": 0.9, "step": 0.05},
            "return_to_observe": {"label": "抓完回观测位", "type": "boolean", "default": False},
        }},
    },
    "grasp.execute_place": {
        "composable": True,
        "category_cn": "抓放与分拣",
        "label_cn": "执行容器放置",
        "ui_schema": {"params": {
            "destination": {"label": "放置目标区", "type": "string", "default": "tray", "placeholder": "如 tray"},
            "rim_clearance_m": {"label": "杯沿抬高 (m)", "type": "number", "default": 0.1, "min": 0.02, "max": 0.25, "step": 0.01},
            "compliant": {"label": "接触轻放 (需验收)", "type": "boolean", "default": False},
        }},
    },
    "sorting.execute_batch": {
        "composable": True,
        "category_cn": "抓放与分拣",
        "label_cn": "批量执行分拣",
        "ui_schema": {"params": {
            "cam_id": {"label": "相机 ID", "type": "string", "default": "wrist_rgbd"},
            "rescan_each_cycle": {"label": "每件重扫桌面", "type": "boolean", "default": True},
            "max_retries_per_item": {"label": "单件最大重试", "type": "number", "default": 1, "min": 0, "max": 3, "step": 1},
        }},
    },
    "force.compliant_handover": {
        "composable": True,
        "category_cn": "抓放与分拣",
        "label_cn": "人机柔顺递物",
        "ui_schema": {"params": {
            "handover_mode": {
                "label": "交接模式",
                "type": "select",
                "default": "palm",
                "options": [
                    {"value": "palm", "label": "视觉寻掌"},
                    {"value": "fixed", "label": "固定交接点"},
                ],
            },
            "require_held": {"label": "要求已持物", "type": "boolean", "default": True},
            "wait_timeout_s": {"label": "等待超时 (s)", "type": "number", "default": 15.0, "min": 3.0, "max": 60.0, "step": 1.0},
            "retreat_after": {"label": "松爪后撤离", "type": "boolean", "default": True},
        }},
    },
    # 运动与夹爪
    "teleop.move_ready": {
        "composable": True,
        "category_cn": "运动与夹爪",
        "label_cn": "移至观测/就绪位",
        "ui_schema": {"params": {
            "use_vision_obs_pose": {"label": "使用保存观测位", "type": "boolean", "default": True},
            "max_speed_rad_s": {"label": "最大速度 (rad/s)", "type": "number", "default": 0.4, "min": 0.05, "max": 0.95, "step": 0.05},
            "settle_s": {"label": "到位停稳 (s)", "type": "number", "default": 0.3, "min": 0.0, "max": 3.0, "step": 0.1},
        }},
    },
    "teleop.safe_home": {
        "composable": True,
        "category_cn": "运动与夹爪",
        "label_cn": "安全回零停泊",
        "ui_schema": {"params": {
            "disable_on_done": {"label": "到位后失能电机", "type": "boolean", "default": False},
        }},
    },
    "teleop.gripper_set": {
        "composable": True,
        "category_cn": "运动与夹爪",
        "label_cn": "控制夹爪开合",
        "ui_schema": {"params": {
            "action": {
                "label": "动作",
                "type": "select",
                "default": "open",
                "options": [
                    {"value": "open", "label": "张开"},
                    {"value": "close", "label": "闭合"},
                    {"value": "angle", "label": "指定角度"},
                ],
            },
            "gripper_deg": {"label": "目标开度 (°)", "type": "number", "default": 310.0, "min": 0.0, "max": 320.0, "step": 5.0},
        }},
    },
    "teleop.delta_jog": {
        "composable": True,
        "category_cn": "运动与夹爪",
        "label_cn": "关节增量微调",
        "ui_schema": {"params": {
            "delta_q_rad": {"label": "6 轴增量 (rad)", "type": "json", "default": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
            "max_speed_rad_s": {"label": "最大速度 (rad/s)", "type": "number", "default": 0.3, "min": 0.05, "max": 0.5, "step": 0.05},
        }},
    },
    "teach.replay_path": {
        "composable": True,
        "category_cn": "运动与夹爪",
        "label_cn": "回放已录示教路径",
        "ui_schema": {"params": {
            "path_name": {"label": "示教路径", "type": "taught_path", "default": "", "required": True},
            "speed_scale": {"label": "回放倍速", "type": "number", "default": 1.0, "min": 0.25, "max": 1.5, "step": 0.05},
        }},
    },
    # 安全与自检
    "force.cbf_filter_toggle": {
        "composable": True,
        "category_cn": "安全与自检",
        "label_cn": "开关 CBF 避障护栏",
        "ui_schema": {"params": {
            "enabled": {"label": "启用避障", "type": "boolean", "default": True},
            "margin_m": {"label": "安全裕度 (m)", "type": "number", "default": 0.045, "min": 0.015, "max": 0.15, "step": 0.005},
            "alpha": {"label": "屏障增益 α", "type": "number", "default": 4.0, "min": 0.5, "max": 12.0, "step": 0.5},
        }},
    },
    "calibration.doctor": {
        "composable": True,
        "category_cn": "安全与自检",
        "label_cn": "只读系统体检",
        "ui_schema": {"params": {
            "probe_mit": {"label": "探测 MIT 参数", "type": "boolean", "default": False},
        }},
    },
    "calibration.gripper_tactile_self_check": {
        "composable": True,
        "category_cn": "安全与自检",
        "label_cn": "夹爪触觉自检",
        "ui_schema": {"params": {
            "err_tol_deg": {"label": "到位容差 (°)", "type": "number", "default": 12.0, "min": 2.0, "max": 30.0, "step": 1.0},
            "stage_timeout_s": {"label": "单阶段超时 (s)", "type": "number", "default": 2.2, "min": 0.5, "max": 10.0, "step": 0.2},
        }},
    },
    # 延时与工具
    "utility.wait": {
        "composable": True,
        "category_cn": "延时与工具",
        "label_cn": "等待延时",
        "ui_schema": {"params": {
            "seconds": {"label": "等待时长 (s)", "type": "number", "default": 1.0, "min": 0.0, "max": 60.0, "step": 0.1},
            "reason": {"label": "等待说明", "type": "string", "default": "", "placeholder": "如 等待物体停稳"},
        }},
    },
}

NON_COMPOSABLE_PLUGIN_REASONS: dict[str, str] = {
    "calibration.auto_gravity_friction": "独立重力/摩擦辨识向导，引擎禁止拼接多节点",
    "calibration.dynamic_sdp_sysid": "独立 Stage-2 动力学辨识向导，仅限标定中心运行",
    "calibration.gravity_comp_test": "独立重力悬停自测流程，仅限标定中心运行",
    "calibration.auto_handeye": "独立手眼标定向导，需人工核验",
    "calibration.tactile_zero": "独立触觉归零向导，需人工左右指核验",
    "calibration.mit_gain_autotuner": "独立 MIT 增益整定向导，需人工确认结果",
    "force.cartesian_impedance": "常驻柔顺阻抗控制模式，占用电机租约",
    "force.collision_reflex_move": "需专属卡片框选/示教巡检区并完成现场验收",
    "force.compliant_place": "需专属卡片指定轻放点位并完成测力验收",
    "force.constant_force_wipe": "需专属卡片框选擦拭区域并完成现场验收",
    "grasp.dynamic_6d_cbf": "依赖动态追踪锁目标与现场验收，仅限独立运行",
    "perception.eskf_session_control": "后台持续 6D 追踪会话控制接口",
    "teach.drag_session": "交互式拖动示教会话，请使用示教台",
    "teleop.device_arm": "多设备遥操武装底层接口",
    "teleop.device_step": "多设备遥操高频步进底层接口",
    "teleop.digital_twin_v15": "常驻双向数字孪生控制会话",
    "teleop.tcp_pivot_orbit": "持续 TCP 环绕演示会话",
    "visual_servo.palm_follow_v14": "常驻手掌视觉跟随会话",
}


def get_plugin_composability(plugin_id: str) -> dict[str, Any]:
    meta = PLUGIN_CATALOG_META.get(plugin_id)
    if meta is not None:
        return {
            "composable": True,
            "composability_reason": "",
            "category_cn": str(meta["category_cn"]),
            "label_cn": str(meta["label_cn"]),
            "ui_schema": dict(meta.get("ui_schema") or {}),
        }
    return {
        "composable": False,
        "composability_reason": NON_COMPOSABLE_PLUGIN_REASONS.get(
            plugin_id, "该插件为内部或独立会话工具，不支持拼入多节点任务图"
        ),
        "category_cn": "独立运行",
        "label_cn": plugin_id,
        "ui_schema": {},
    }


def get_skill_composability(skill_name: str, workflow: Any | None = None) -> dict[str, Any]:
    spec = SKILL_COMPOSABILITY.get(skill_name)
    if spec is not None:
        return {
            "composable": bool(spec["composable"]),
            "composability_reason": str(spec.get("composability_reason") or ""),
            "block_params_schema": dict(spec.get("block_params_schema") or {}),
        }
    # Dynamically evaluate custom user-saved skills
    nodes = list(getattr(workflow, "nodes", []) or []) if workflow is not None else []
    if not nodes:
        return {
            "composable": False,
            "composability_reason": "技能工作流为空",
            "block_params_schema": {},
        }
    for n in nodes:
        if getattr(n, "kind", "") in ("action", "pipeline_stage") and getattr(n, "plugin", ""):
            pinfo = get_plugin_composability(str(n.plugin))
            if not pinfo["composable"]:
                return {
                    "composable": False,
                    "composability_reason": f"包含不可串联插件 {n.plugin}：{pinfo['composability_reason']}",
                    "block_params_schema": {},
                }
    return {
        "composable": True,
        "composability_reason": "",
        "block_params_schema": {},
    }
