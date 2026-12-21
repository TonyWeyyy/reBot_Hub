"""Unified Embodied Tool Registry (9 L0 Read-Only Diagnostic Tools + 4 Safety-Gated Action Tools)."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

import yaml
from rebot_contracts import (
    ExecutionMode,
    HybridTaskGraphSpec,
    RiskTier,
    TaskNodeSpec,
    UICardSchema,
    get_assets_root,
    read_log_tail,
)
from rebot_core import PluginExecutionContext

if TYPE_CHECKING:
    from .orchestrator import ReBotAgentOrchestrator


_CHINESE_TO_YOLOE_CLASS: dict[str, str] = {
    "瓶": "bottle",
    "瓶子": "bottle",
    "水瓶": "bottle",
    "矿泉水瓶": "bottle",
    "饮料瓶": "bottle",
    "水杯": "cup",
    "杯": "cup",
    "杯子": "cup",
    "纸杯": "paper cup",
    "咖啡杯": "coffee cup",
    "玻璃杯": "glass",
    "马克杯": "mug",
    "盒": "box",
    "盒子": "box",
    "纸盒": "box",
    "箱子": "box",
    "方块": "cube",
    "木块": "cube",
    "积木": "cube",
    "易拉罐": "can",
    "可乐罐": "can",
    "罐子": "can",
    "碗": "bowl",
    "苹果": "apple",
    "橙子": "orange",
    "橘子": "orange",
    "香蕉": "banana",
    "零食": "snack",
    "手机": "phone",
    "笔": "pen",
    "鼠标": "mouse",
    "遥控器": "remote",
    "玩具": "toy",
    "工具": "tool",
    "充电宝": "power bank",
    "剪刀": "scissors",
    "钥匙": "key",
    "眼镜": "glasses",
    "物体": "object",
}


def _normalize_class_names_for_yoloe(items: Any) -> list[str]:
    if isinstance(items, str):
        raw_list = [s.strip() for s in items.replace("，", ",").replace("、", ",").split(",")]
    elif isinstance(items, (list, tuple, set)):
        raw_list = [str(s).strip() for s in items]
    else:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for raw in raw_list:
        if not raw:
            continue
        low = raw.lower()
        mapped = _CHINESE_TO_YOLOE_CLASS.get(raw) or _CHINESE_TO_YOLOE_CLASS.get(low) or low
        if mapped not in seen:
            seen.add(mapped)
            out.append(mapped)
    return out


def check_graph_right_wall_block(orchestrator: Any, graph: HybridTaskGraphSpec) -> tuple[bool, str]:
    """Return (blocked, reason) when real hardware lacks right-wall acceptance for a protected graph."""
    if getattr(orchestrator.bridge, "backend_name", "") != "real":
        return False, ""
    from rebot_contracts.workspace import MotionSafetyScope, graph_scope

    if graph_scope(n.plugin for n in graph.nodes) == MotionSafetyScope.NORMAL:
        return False, ""
    if graph.nodes and all(
        n.plugin == "calibration.dynamic_sdp_sysid" and n.params.get("phase", "preflight") == "preflight"
        for n in graph.nodes
    ):
        return False, ""
    sf = orchestrator.bridge.get_safety_status()
    if not getattr(sf, "right_wall_verified", False):
        return True, str(getattr(sf, "right_wall_reason", "") or "当前工作站没有右侧 340 mm 现场验收记录")
    return False, ""


@dataclass
class ToolExecutionResult:
    ok: bool
    data: dict[str, Any]
    summary: str
    card: UICardSchema | None = None
    proposed_graph: HybridTaskGraphSpec | None = None
    duration_ms: float = 0.0


@dataclass(frozen=True)
class EmbodiedToolSpec:
    name: str
    label: str
    description: str
    risk_tier: str  # "L0_READ_ONLY" | "L2_REAL_MOTION" | "L3_CONTACT_OR_CALIB"
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], ExecutionMode], ToolExecutionResult]


class EmbodiedToolRegistry:
    """Provides native OpenAI-compatible Function Calling tools backed by ReBot Hub runtime state."""

    def __init__(self, orchestrator: ReBotAgentOrchestrator) -> None:
        self.orchestrator = orchestrator
        self._specs: dict[str, EmbodiedToolSpec] = {}
        self._register_all()

    def _register(self, spec: EmbodiedToolSpec) -> None:
        self._specs[spec.name] = spec

    def label_for(self, name: str) -> str:
        sp = self._specs.get(name)
        return sp.label if sp else name

    def risk_tier_for(self, name: str) -> str:
        sp = self._specs.get(name)
        return sp.risk_tier if sp else "L0_READ_ONLY"

    def list_specs(self) -> list[EmbodiedToolSpec]:
        return list(self._specs.values())

    def openai_tools_schema(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": sp.name,
                    "description": f"[{sp.risk_tier}] {sp.description}",
                    "parameters": sp.parameters,
                },
            }
            for sp in self._specs.values()
        ]

    def execute(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        execution_mode: ExecutionMode = ExecutionMode.REAL_DRY_RUN,
    ) -> ToolExecutionResult:
        t0 = time.perf_counter()
        sp = self._specs.get(name)
        if sp is None:
            known = sorted(self._specs.keys())
            return ToolExecutionResult(
                ok=False,
                data={"error": f"Unknown tool '{name}'", "available_tools": known},
                summary=f"未知工具 {name}",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )
        try:
            res = sp.handler(dict(arguments or {}), execution_mode)
        except Exception as exc:
            res = ToolExecutionResult(
                ok=False,
                data={"error": str(exc)},
                summary=f"工具执行异常: {exc}",
            )
        res.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return res

    # ── Handlers ───────────────────────────────────────────────────────────

    def _inspect_robot_state(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        js = orch.bridge.read_joint_state() or orch.belief.joint_state
        tac = orch.bridge.read_tactile() or orch.belief.tactile
        sf = orch.bridge.get_safety_status()
        robot_cfg = orch.profile.primary_robot()
        q_deg = [round(float(x) * 57.2957795, 2) for x in js.q_act_rad[:6]]
        dq = [round(float(x), 4) for x in js.dq_act_rad_s[:6]]
        tau_act = [round(float(x), 3) for x in js.tau_act_nm[:6]]
        tau_ext = [round(float(x), 3) for x in js.tau_ext_gmo_nm[:6]]
        t_mos = [round(float(x), 1) for x in (js.t_mos_c or [])]
        data = {
            "robot_id": robot_cfg.robot_id,
            "backend": orch.bridge.backend_name,
            "can_channel": robot_cfg.can_channel,
            "active_mode": sf.active_mode.name,
            "motors_enabled": bool(sf.motors_enabled),
            "estop_latched": bool(sf.estop_latched),
            "m6_fault_latched": bool(sf.m6_fault_latched),
            "m6_reason": sf.m6_reason,
            "watchdog_tripped": bool(sf.watchdog_tripped),
            "q_act_deg": q_deg,
            "dq_act_rad_s": dq,
            "tau_act_nm": tau_act,
            "tau_ext_gmo_nm": tau_ext,
            "t_mos_c": t_mos,
            "max_mos_temp_c": round(float(max(t_mos)), 1) if t_mos else 0.0,
            "tcp_pos_m": [round(float(x), 4) for x in js.tcp_pos_m],
            "gripper_deg": round(float(js.gripper_deg), 2),
            "right_wall_verified": bool(sf.right_wall_verified),
            "right_wall_reason": str(sf.right_wall_reason or ""),
            "right_wall_signature": str(sf.right_wall_signature or ""),
            "right_wall_measurements": sf.right_wall_measurements,
            "gravity_stale": bool(sf.gravity_stale),
            "tactile": {
                "sensor_ok": bool(tac.sensor_ok),
                "total_force_adc": round(float(tac.total_force_adc), 2),
                "left_force_adc": round(float(tac.left_force_adc), 2),
                "right_force_adc": round(float(tac.right_force_adc), 2),
                "peak_cell_adc": round(float(tac.peak_cell_adc), 2),
            },
        }
        wall_note = (
            f", 右侧边界={'已验收' if sf.right_wall_verified else '待现场验收'}"
            if orch.bridge.backend_name == "real"
            else ""
        )
        return ToolExecutionResult(
            ok=True,
            data=data,
            summary=f"模式={sf.active_mode.name}, 使能={sf.motors_enabled}, 夹爪={js.gripper_deg:.1f}°, 最高MOS={data['max_mos_temp_c']}°C{wall_note}",
        )

    def _inspect_calibration_and_dynamics(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        robot = orch.profile.primary_robot()
        mit = robot.mit_v15
        cs = robot.calibration_status
        ee = robot.end_effector
        sf = orch.bridge.get_safety_status()

        dyn_path = get_assets_root() / "calibrations" / robot.robot_id / "dynamics_latest.yaml"
        dyn_latest: dict[str, Any] | None = None
        if dyn_path.is_file():
            try:
                loaded = yaml.safe_load(dyn_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    dyn_latest = loaded
            except Exception:
                dyn_latest = None

        handeye_summary: dict[str, Any] = {}
        try:
            from rebot_calib_plugins.handeye_eih import load_saved_handeye_summary

            raw_he = load_saved_handeye_summary()
            if isinstance(raw_he, dict):
                handeye_summary = raw_he
        except Exception:
            handeye_summary = {}

        scales = [round(float(x), 4) for x in mit.gravity_ff_scale]
        payload_kg = round(float(mit.gravity_payload_mass_kg), 4)
        com_m = [round(float(x), 4) for x in mit.gravity_payload_com_link6_m]
        home_deg = [round(float(x) * 57.2957795, 2) for x in robot.home_joints_rad]

        anomalies: list[str] = []
        if not mit.gravity_ff_enable:
            anomalies.append("mit_v15.gravity_ff_enable 当前为 False（重力前馈被关闭，必然下坠）。")
        low_axes = [f"J{i+1}={scales[i]:.2f}" for i in (1, 2, 3) if i < len(scales) and scales[i] < 0.90]
        if low_axes:
            anomalies.append(
                f"重力缩放系数 gravity_ff_scale 偏低（{', '.join(low_axes)}），例如 0.65~0.80 仅补偿 65%~80% 重力矩，会导致俯仰轴下坠。"
            )
        if payload_kg < 0.25 and ee.type == "parallel_gripper_tactile":
            anomalies.append(
                f"末端负载质量 gravity_payload_mass_kg={payload_kg:.3f} kg 偏轻（实际搭载软夹爪+双指触觉+腕部深度相机通常需 0.25~0.45 kg），腕部与大臂静态重力力矩估算不足。"
            )
        if cs.gravity_stale:
            anomalies.append("calibration_status.gravity_stale=True，重力与摩擦辨识已标记为过期，建议重跑动力学辨识。")
        if orch.bridge.backend_name == "real" and not sf.right_wall_verified:
            anomalies.append(
                f"右侧 340 mm 边界尚未完成现场验收（{sf.right_wall_reason or '缺少现场验收记录'}），"
                "真机重力/动力学标定与视觉抓取受 L0 门禁限制；请先在「电机与总线 → 右侧边界现场验收」录入实测并保存。"
            )
        if dyn_latest is None:
            anomalies.append(f"尚未生成持久化动力学辨识文件 ({dyn_path})。")
        elif isinstance(dyn_latest.get("gravity_scale"), list) and len(dyn_latest["gravity_scale"]) >= 4:
            lat_sc = [float(x) for x in dyn_latest["gravity_scale"][:6]]
            diff_axes = [
                f"J{i+1}(文件={lat_sc[i]:.3f} vs 当前={scales[i]:.3f})"
                for i in (1, 2, 3)
                if abs(lat_sc[i] - scales[i]) > 0.03
            ]
            if diff_axes:
                anomalies.append(
                    f"dynamics_latest.yaml 与当前生效 mit_v15.gravity_ff_scale 不一致（{', '.join(diff_axes)}），说明历史辨识结果尚未热应用到实机控制或 Profile。"
                )

        data = {
            "profile_id": orch.profile.profile_id,
            "robot_id": robot.robot_id,
            "urdf_variant": robot.urdf_variant,
            "mit_v15": {
                "gravity_ff_enable": bool(mit.gravity_ff_enable),
                "gravity_ff_scale": scales,
                "gravity_ff_max_nm": [round(float(x), 2) for x in mit.gravity_ff_max_nm],
                "gravity_payload_mass_kg": payload_kg,
                "gravity_payload_com_link6_m": com_m,
                "vel_ff_enable": bool(mit.vel_ff_enable),
                "vel_ff_scale": [round(float(x), 3) for x in mit.vel_ff_scale],
                "active_mit_preset": robot.active_mit_preset,
            },
            "home_joints_deg": home_deg,
            "gripper_range_deg": {
                "closed_deg": round(float(ee.closed_deg), 2),
                "open_deg": round(float(ee.open_deg), 2),
                "type": ee.type,
            },
            "calibration_status": cs.model_dump(mode="json"),
            "dynamics_latest_path": str(dyn_path),
            "dynamics_latest": dyn_latest,
            "handeye_summary": handeye_summary,
            "right_wall_verified": bool(sf.right_wall_verified),
            "right_wall_reason": str(sf.right_wall_reason or ""),
            "right_wall_signature": str(sf.right_wall_signature or ""),
            "anomalies": anomalies,
        }
        return ToolExecutionResult(
            ok=True,
            data=data,
            summary=f"gravity_ff_scale={scales}, payload={payload_kg}kg, 发现 {len(anomalies)} 项可疑原因",
        )

    def _inspect_cameras_and_scene(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        cams = orch._get_cameras_info(refresh_usb=True)
        wrist = orch._get_wrist_camera_info(refresh_usb=False)
        objs = [
            {
                "obj_id": o.obj_id,
                "label": o.label,
                "color_tag": o.color_tag,
                "confidence": round(float(o.confidence), 3),
                "position_base_m": [round(float(v), 3) for v in o.position_base_m],
                "fragility_hint": o.fragility_hint,
            }
            for o in orch.belief.detected_objects
        ]
        obs = orch.belief.obstacles
        data = {
            "wrist_camera": wrist.get("detected_model") or wrist.get("product_name"),
            "cameras": cams,
            "detected_objects": objs,
            "held_object": orch.belief.held_object,
            "obstacles": {
                "table_z_m": obs.table_z_m,
                "sphere_count": len(obs.spheres),
                "box_count": len(obs.boxes),
            },
        }
        return ToolExecutionResult(
            ok=True,
            data=data,
            summary=f"腕部相机={data['wrist_camera']}, 在线相机={sum(1 for c in cams if c.get('active'))}/{len(cams)}, 目标={len(objs)}个",
        )

    def _inspect_recent_logs(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        limit = max(1, min(50, int(args.get("limit") or 20)))
        subsystem_filter = str(args.get("subsystem") or "").strip().lower()
        level_filter = str(args.get("level") or "").strip().upper()
        log_root = getattr(self.orchestrator, "hub_log_dir", None)

        events_res = read_log_tail(filename="events.jsonl", lines=max(limit * 4, 80), session="latest", log_root=log_root)
        err_res = read_log_tail(filename="errors.log", lines=limit, session="latest", log_root=log_root)

        parsed_events: list[dict[str, Any]] = []
        for raw_ln in events_res.get("lines") or []:
            try:
                ev = json.loads(raw_ln)
            except Exception:
                continue
            if not isinstance(ev, dict):
                continue
            if subsystem_filter and subsystem_filter not in str(ev.get("subsystem", "")).lower():
                continue
            if level_filter and level_filter != str(ev.get("level", "")).upper():
                continue
            parsed_events.append(
                {
                    "iso": ev.get("iso", ""),
                    "level": ev.get("level", ""),
                    "subsystem": ev.get("subsystem", ""),
                    "event": ev.get("event", ""),
                    "summary": str(ev.get("summary", ""))[:260],
                }
            )
        recent_events = parsed_events[-limit:]
        recent_errors = [str(ln)[:260] for ln in (err_res.get("lines") or [])[-limit:] if str(ln).strip()]
        return ToolExecutionResult(
            ok=True,
            data={
                "session_id": events_res.get("session_id", ""),
                "events": recent_events,
                "errors": recent_errors,
            },
            summary=f"日志会话={events_res.get('session_id', '-')}, 事件={len(recent_events)}条, 错误={len(recent_errors)}条",
        )

    def _inspect_skills_and_plugins(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        query = str(args.get("query") or "").strip().lower()
        skills_out = []
        for s in self.orchestrator.skill_loader.list_skills():
            hay = f"{s.name} {s.title} {s.category} {s.description} {' '.join(s.triggers)}".lower()
            if query and query not in hay:
                continue
            skills_out.append(
                {
                    "name": s.name,
                    "title": s.title,
                    "category": s.category,
                    "description": s.description,
                    "risk_tier": s.risk_tier,
                    "triggers": s.triggers[:6],
                }
            )
        plugins_out = []
        for m in self.orchestrator.registry.list_manifests():
            hay = f"{m.id} {m.domain} {m.description}".lower()
            if query and query not in hay:
                continue
            plugins_out.append(
                {
                    "id": m.id,
                    "domain": m.domain,
                    "risk_tier": m.risk_tier.value,
                    "description": m.description,
                }
            )
        return ToolExecutionResult(
            ok=True,
            data={"skills": skills_out, "plugins": plugins_out},
            summary=f"匹配技能={len(skills_out)}项, 插件={len(plugins_out)}项",
        )

    def _run_hardware_diagnostics(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        kind = str(args.get("kind") or "doctor").strip().lower()
        motors = orch._ops.get("motors")
        ch = orch.profile.primary_robot().can_channel

        if kind == "motor_scan" and motors is not None:
            res = motors.scan_bus(channel=ch)
            return ToolExecutionResult(
                ok=bool(res.get("ok", True)),
                data=res,
                summary=f"总线 {ch} 扫描完成：检测到 {res.get('detected_count', 0)} 个电机 ({res.get('source', '')})",
            )
        if kind == "motor_self_check" and motors is not None:
            res = motors.self_check_arm(channel=ch)
            return ToolExecutionResult(
                ok=bool(res.get("passed", True)),
                data=res,
                summary=f"7轴电机自检：passed={res.get('passed')}, 在线={res.get('online_count', '?')}/7",
            )

        pctx = PluginExecutionContext(
            bridge=orch.bridge,
            belief=orch.belief,
            profile=orch.profile,
            vram=orch.vram,
            execution_mode=mode,
        )
        pres = orch.registry.execute_plugin("calibration.doctor", pctx, {})
        return ToolExecutionResult(
            ok=bool(pres.ok),
            data=pres.data if isinstance(pres.data, dict) else {"summary": pres.summary},
            summary=f"系统体检: {pres.summary}",
        )

    def _inspect_active_controllers(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        palm = orch._ops.get("palm_v14")
        twin = orch._ops.get("twin_v15")
        teach = orch._ops.get("teach")
        ww = orch._ops.get("world_watcher")
        rec = orch._ops.get("recorder")
        data = {
            "palm_v14": palm.status_dict() if (palm is not None and hasattr(palm, "status_dict")) else None,
            "twin_v15": twin.status_dict() if (twin is not None and hasattr(twin, "status_dict")) else None,
            "free_teach": teach.status_dict() if (teach is not None and hasattr(teach, "status_dict")) else None,
            "world_watcher": ww.status_dict() if (ww is not None and hasattr(ww, "status_dict")) else None,
            "recorder": {"active": bool(getattr(rec, "is_recording", False))} if rec is not None else None,
            "active_graph": orch.engine.snapshot(),
            "pending_graph_ids": list(orch.pending_graphs.keys()),
        }
        palm_act = bool((data["palm_v14"] or {}).get("active"))
        twin_act = bool((data["twin_v15"] or {}).get("active"))
        g_status = str((data["active_graph"] or {}).get("status") or "idle")
        return ToolExecutionResult(
            ok=True,
            data=data,
            summary=f"图={g_status}, 手掌追踪={'ON' if palm_act else 'OFF'}, 数字孪生={'ON' if twin_act else 'OFF'}",
        )

    def _inspect_teach_and_mlops(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        mlops = orch._ops.get("mlops")
        rl = orch._ops.get("rl")
        eps = []
        if mlops is not None and hasattr(mlops, "store"):
            for e in mlops.store.list_episodes()[:10]:
                eps.append(
                    {
                        "episode_id": e.episode_id,
                        "task": e.task,
                        "frame_count": e.frame_count,
                        "duration_s": getattr(e, "duration_s", 0.0),
                    }
                )
        ckpts = []
        if rl is not None and hasattr(rl, "list_checkpoints"):
            for c in rl.list_checkpoints()[:8]:
                ckpts.append(
                    {
                        "checkpoint_id": c.checkpoint_id,
                        "engine": str(getattr(c, "engine", "")),
                        "gauntlet_passed": bool(getattr(c, "gauntlet_passed", False)),
                    }
                )
        return ToolExecutionResult(
            ok=True,
            data={"episodes": eps, "rl_checkpoints": ckpts},
            summary=f"示教轨迹={len(eps)}条, RL检查点={len(ckpts)}个",
        )

    def _recall_memory(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        limit = max(1, min(20, int(args.get("limit") or 6)))
        mem = self.orchestrator.memory
        episodes = mem.list_episodes(limit=limit)
        tactile = mem.read_tactile_memory(limit=limit)
        return ToolExecutionResult(
            ok=True,
            data={"recent_episodes": episodes, "tactile_memory": tactile},
            summary=f"历史运行={len(episodes)}条, 触觉抓取记忆={len(tactile)}条",
        )

    def _open_calibration_wizard(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        wtype = str(args.get("wizard_type") or "gravity_friction").strip().lower()
        reason = str(args.get("reason") or "").strip()
        calib_ops = orch._ops.get("calib_ops")

        if wtype == "home":
            hst = calib_ops.get_home_calib_status() if calib_ops is not None else {
                "home_joints_deg": [round(x * 57.2958, 2) for x in orch.profile.primary_robot().home_joints_rad],
                "current_q_deg": [round(x * 57.2958, 2) for x in (orch.bridge.read_joint_state() or orch.belief.joint_state).q_act_rad[:6]],
                "free_teach_active": False,
            }
            card = UICardSchema(
                card_id=f"wizard_home_{uuid.uuid4().hex[:6]}",
                card_type="CalibrationWizardCard",
                title="HOME 位置设置向导",
                summary=reason or "按步骤拖动摆位 -> 保存当前 6 轴关节角为新 HOME -> 退出拖动并测试回位。",
                risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                fields=[
                    {"name": "当前已保存 HOME (°)", "value": str(hst.get("home_joints_deg", []))},
                    {"name": "当前实机角度 (°)", "value": str(hst.get("current_q_deg", []))},
                    {"name": "自由拖动", "value": "ON" if hst.get("free_teach_active") else "OFF"},
                ],
                actions=["home_enter_free_teach", "home_save_current", "home_exit_free_teach", "home_move_test"],
            )
            return ToolExecutionResult(ok=True, data=hst, summary="已生成 HOME 标定向导卡片", card=card)

        if wtype == "gripper":
            gst = calib_ops.get_gripper_calib_status() if calib_ops is not None else {
                "current_gripper_deg": round(float(orch.belief.joint_state.gripper_deg), 2),
                "closed_deg": round(float(orch.profile.primary_robot().end_effector.closed_deg), 2),
                "open_deg": round(float(orch.profile.primary_robot().end_effector.open_deg), 2),
                "total_force_adc": round(float(orch.belief.tactile.total_force_adc), 1),
            }
            card = UICardSchema(
                card_id=f"wizard_grip_{uuid.uuid4().hex[:6]}",
                card_type="CalibrationWizardCard",
                title="夹爪开合设置向导 (J7 RS-00)",
                summary=reason or "先确定闭合限位，再确定最大张开限位，保存后同步更新 L0 守护与捏合跟随比例。",
                risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                fields=[
                    {"name": "当前 J7 角度", "value": f"{gst['current_gripper_deg']}°"},
                    {"name": "当前配置 闭合/张开", "value": f"{gst['closed_deg']}° / {gst['open_deg']}°"},
                    {"name": "触觉合力", "value": f"{gst['total_force_adc']} ADC"},
                ],
                actions=[
                    "gripper_jog_close",
                    "gripper_jog_open",
                    "gripper_mark_closed",
                    "gripper_mark_open",
                    "gripper_save_range",
                    "gripper_test_close",
                    "gripper_test_open",
                ],
            )
            return ToolExecutionResult(ok=True, data=gst, summary="已生成夹爪开合标定向导卡片", card=card)

        if wtype == "hand_eye":
            from rebot_calib_plugins import get_shared_handeye_dir, load_shared_handeye

            stage_req = str(args.get("stage") or "auto").strip().lower()
            raw_cam = str(args.get("cam_id") or "").strip()
            raw_mode = str(args.get("mode") or "").strip().lower()
            if stage_req == "auto":
                if not raw_cam:
                    stage = "confirm_camera"
                elif raw_mode not in ("eye_in_hand", "eye_to_hand", "eih", "eth"):
                    stage = "confirm_mode"
                else:
                    stage = "calibrate"
            else:
                stage = stage_req

            cams_info = orch._get_cameras_info(refresh_usb=True)
            # Ensure standard EIH/ETH targets are represented cleanly
            cam_candidates = list(cams_info)
            known_ids = {str(c.get("cam_id") or "") for c in cam_candidates}
            if "wrist_rgbd" not in known_ids:
                cam_candidates.insert(0, {"cam_id": "wrist_rgbd", "detected_model": "腕部相机 (wrist_rgbd)", "role": "eye_in_hand", "active": False})
            if "front_rgb" not in known_ids:
                cam_candidates.append({"cam_id": "front_rgb", "detected_model": "前置相机 (front_rgb)", "role": "eye_to_hand", "active": False})

            if stage == "confirm_camera":
                if calib_ops is not None and hasattr(calib_ops, "update_handeye_session"):
                    calib_ops.update_handeye_session(active=True, stage="confirm_camera")
                fields = [
                    {
                        "name": f"相机 {c['cam_id']}",
                        "value": (
                            f"{c.get('detected_model') or c.get('product_name') or c['cam_id']} · "
                            f"{'建议眼在手上' if c.get('role') == 'eye_in_hand' else '建议眼在手外'}"
                            f"{' (已在线)' if c.get('active', True) else ' (待接入)'}"
                        ),
                    }
                    for c in cam_candidates[:4]
                ]
                actions = [f"handeye_confirm_cam:{c['cam_id']}" for c in cam_candidates[:4]] + ["cancel"]
                cam_bullets = "\n".join(
                    f"- **`{c['cam_id']}`**：{c.get('detected_model') or c.get('product_name') or c['cam_id']}"
                    f"（{'推荐：眼在手上' if c.get('role') == 'eye_in_hand' else '推荐：眼在手外'}）"
                    for c in cam_candidates[:4]
                )
                det_reply = (
                    "### 手眼标定 · 第 1 步：确认相机型号\n"
                    "当前检测到以下可选相机：\n"
                    f"{cam_bullets}\n\n"
                    "请点击下方按钮确认要标定的相机型号，或直接回复相机名称（例如「**确认腕部相机**」 / 「**Orbbec Gemini 2**」 / 「**前置相机**」）。"
                )
                card = UICardSchema(
                    card_id=f"wizard_he_cam_{uuid.uuid4().hex[:6]}",
                    card_type="CalibrationWizardCard",
                    title="手眼标定 · 第 1 步：确认相机型号",
                    summary="请先确认本次需要标定的摄像头型号，确认后将进一步选择「眼在手上 / 眼在手外」。",
                    risk_tier=RiskTier.L0_READONLY,
                    fields=fields,
                    actions=actions,
                )
                return ToolExecutionResult(
                    ok=True,
                    data={
                        "wizard_type": "hand_eye",
                        "stage": "confirm_camera",
                        "cameras": cam_candidates[:4],
                        "deterministic_reply": det_reply,
                    },
                    summary="已进入手眼标定第 1 步：等待确认相机型号",
                    card=card,
                )

            he_cam = raw_cam or "wrist_rgbd"
            he_info = next((c for c in cam_candidates if c.get("cam_id") == he_cam), None)
            he_model = str((he_info or {}).get("detected_model") or (he_info or {}).get("product_name") or he_cam)
            rec_mode = "eye_to_hand" if ((he_info or {}).get("role") == "eye_to_hand" or he_cam in ("front_rgb", "side_rgb")) else "eye_in_hand"

            if stage == "confirm_mode":
                if calib_ops is not None and hasattr(calib_ops, "update_handeye_session"):
                    calib_ops.update_handeye_session(active=True, stage="confirm_mode", cam_id=he_cam)
                det_reply = (
                    f"### 手眼标定 · 第 2 步：确认标定类型（`{he_cam}` · `{he_model}`）\n"
                    f"已确认相机为 **{he_model} (`{he_cam}`)**，请选择该相机的安装与标定方式：\n"
                    "- **眼在手上 (`eye_in_hand`)**：相机固定在机械臂腕部随臂移动，标定板放在桌面，求解 `T_cam2tcp`"
                    + (" *(推荐)*" if rec_mode == "eye_in_hand" else "")
                    + "\n"
                    "- **眼在手外 (`eye_to_hand`)**：相机固定在外部三脚架/桌面，标定板固定在机械臂末端，求解 `T_cam2base`"
                    + (" *(推荐)*" if rec_mode == "eye_to_hand" else "")
                    + "\n\n"
                    "请点击下方按钮或直接回复 **「眼在手上」** / **「眼在手外」**。"
                )
                card = UICardSchema(
                    card_id=f"wizard_he_mode_{uuid.uuid4().hex[:6]}",
                    card_type="CalibrationWizardCard",
                    title=f"手眼标定 · 第 2 步：确认标定类型 ({he_cam} · {he_model})",
                    summary="请确认本次属于「眼在手上 (EIH)」还是「眼在手外 (ETH)」，确认后将自动弹出右侧实时标注画面。",
                    risk_tier=RiskTier.L0_READONLY,
                    fields=[
                        {"name": "已选相机", "value": f"{he_cam} ({he_model})"},
                        {"name": "推荐类型", "value": "眼在手上 (eye_in_hand)" if rec_mode == "eye_in_hand" else "眼在手外 (eye_to_hand)"},
                    ],
                    actions=["handeye_confirm_mode:eye_in_hand", "handeye_confirm_mode:eye_to_hand", "cancel"],
                )
                return ToolExecutionResult(
                    ok=True,
                    data={
                        "wizard_type": "hand_eye",
                        "stage": "confirm_mode",
                        "cam_id": he_cam,
                        "camera_model": he_model,
                        "recommended_mode": rec_mode,
                        "deterministic_reply": det_reply,
                    },
                    summary=f"已进入手眼标定第 2 步：等待确认 {he_cam} 的 EIH/ETH 类型",
                    card=card,
                )

            he_mode: str = "eye_to_hand" if raw_mode in ("eye_to_hand", "eth") else "eye_in_hand"
            wf_mode = "auto" if str(args.get("workflow_mode") or "manual").lower() == "auto" else "manual"
            marker_mm = float(args.get("marker_size_mm") or 50.0)
            marker_size_m = max(0.015, min(0.30, marker_mm / 1000.0))

            if calib_ops is not None and hasattr(calib_ops, "update_handeye_session"):
                sess = calib_ops.update_handeye_session(
                    active=True,
                    stage="calibrate",
                    mode=he_mode,
                    cam_id=he_cam,
                    workflow_mode=wf_mode,
                    marker_size_m=marker_size_m,
                )
                cnt = int(sess.get("sample_count", 0))
                valid_cnt = int(sess.get("valid_count", 0))
                drag_on = bool(sess.get("drag_active", False))
            else:
                comp = calib_ops.companion.snapshot() if (calib_ops is not None and hasattr(calib_ops, "companion")) else {}
                cnt = (comp.get("calib_sample_counts_by_cam") or {}).get(he_cam, comp.get("calib_sample_count", 0))
                valid_cnt = (comp.get("aruco_detected_counts_by_cam") or {}).get(he_cam, 0)
                drag_on = False

            from rebot_contracts.camera_binding import bound_handeye

            shared_existing = load_shared_handeye(mode=he_mode, cam_id=he_cam)
            shared_dir = str(get_shared_handeye_dir())
            is_real_hw = getattr(orch.bridge, "backend_name", "") == "real"
            cam_cfg = next((c for c in orch.profile.cameras if c.cam_id == he_cam and c.role == he_mode), None)
            is_assembly_bound = bool(cam_cfg is not None and bound_handeye(orch.profile, cam_cfg) is not None)
            sf = orch.bridge.get_safety_status()
            grav_stale = bool(
                is_real_hw
                and (
                    bool(getattr(sf, "gravity_stale", False))
                    or bool(orch.profile.primary_robot().calibration_status.gravity_stale)
                )
            )
            if shared_existing and shared_existing.get("calibrated"):
                ex_rmse = float(shared_existing.get("residual_pos_rmse_m", 0.0)) * 1000.0
                ex_grade = str(shared_existing.get("grade") or "GOOD")
                ex_ts = str(shared_existing.get("timestamp_utc") or "")
                if not is_real_hw or is_assembly_bound:
                    shared_badge = f"已有可用 ({ex_grade} · {ex_rmse:.1f}mm · {ex_ts})"
                    reuse_notice = (
                        f"- **已有共享标定可复用**：`{he_mode}/{he_cam}` 当前已有有效标定（等级 `{ex_grade}`，RMSE `{ex_rmse:.2f} mm`，更新于 `{ex_ts}`），"
                        "若未拆装相机可直接复用，无需重复标定；如需重新标定请继续以下 3 步。\n"
                    )
                else:
                    shared_badge = f"旧记录未绑定当前装配 ({ex_grade} · {ex_rmse:.1f}mm)"
                    reuse_notice = (
                        f"- **旧共享标定未绑定当前装配**：检测到 `{he_mode}/{he_cam}` 历史标定（等级 `{ex_grade}`，RMSE `{ex_rmse:.2f} mm`，更新于 `{ex_ts}`），"
                        "但与当前装配/相机尚未绑定，真机手掌追踪与视觉抓取无法直接复用，请重新采集 ≥4 组样本并求解绑定。\n"
                    )
            else:
                shared_badge = "待标定（将自动写入共享库）"
                reuse_notice = ""
            gravity_notice = (
                "- **重力补偿待复核（V13 安全门禁）**：当前装配 `gravity_stale=True`，L0 暂禁真机自由拖动与自动多视角运动。"
                "请先完成受保护的重力验证，或先**失能电机、人工托举摆姿**后点击「采集样本」完成手动标定。\n"
                if grav_stale
                else ""
            )

            board_place_guide = (
                "若使用**自动多视角标定**，请先把 **ArUco 标定板放到机械臂正前方约 40 cm 左右的桌面**（平放且无反光）；"
                if he_mode == "eye_in_hand"
                else "请将 **ArUco 标定板固定在机械臂末端夹爪上**并朝向外部相机视野中心；"
            )
            det_reply = (
                f"### 摄像头手眼标定向导（`{he_cam}` · `{he_model}` · `{'眼在手外 (ETH)' if he_mode == 'eye_to_hand' else '眼在手上 (EIH)'}`）\n"
                f"{reuse_notice}"
                f"{gravity_notice}"
                f"- **右侧面板**：已自动弹出实时相机标注画面（`{shared_dir}`）。\n\n"
                "**操作步骤（3 步）**：\n"
                f"1. **放好标定板并确认绿框**：{board_place_guide}核对卡片内的标定板边长（默认 `50 mm` · `DICT_4X4_50`），在右侧实时画面中确认出现绿色 ArUco 框与 3D 坐标轴。\n"
                "2. **选择自动或手动采集**：\n"
                "   - **自动标定**：在卡片切换「自动多视角」，点击 **「一键自动多视角标定」**，机械臂将自动多角度扫拍 8 组视角；\n"
                "   - **手动拖拽**：切换「手动重力拖动」，点击 **「开启重力补偿自由拖动」**，用手摆 6–8 个不同角度并依次点击 **「采集当前样本」**（或按空格键 `Space`）。\n"
                "3. **解算评判与共享生效**：点击 **「求解并评判标定」**，系统会从位置/旋转误差、姿态跨度、离群点 6 个维度评级；「优秀 / 良好 / 合格」自动写入共享目录供所有项目复用。"
            )
            card_fields = [
                {"name": "相机 / 型号", "value": f"{he_cam} ({he_model})"},
                {"name": "模式", "value": he_mode},
                {"name": "标定方式", "value": wf_mode},
                {"name": "标定板参数", "value": f"DICT_4X4_50 · {marker_mm:.0f} mm"},
                {"name": "当前已采 / 有效样本", "value": f"{cnt} / {valid_cnt} (至少需 4 组，推荐 6~8 组)"},
                {"name": "自由拖动", "value": "ON · 纯重力补偿" if drag_on else "OFF"},
                {"name": "共享库状态", "value": shared_badge},
            ]
            if grav_stale:
                card_fields.append({"name": "重力门禁", "value": "待复核（暂禁拖动/自动运动）"})
            card = UICardSchema(
                card_id=f"wizard_he_{uuid.uuid4().hex[:6]}",
                card_type="CalibrationWizardCard",
                title=f"摄像头手眼标定分步向导 ({he_cam} · {he_model})",
                summary=reason or "支持自动多视角（正前方约 40cm 放板）与手动重力拖动两种方式；右侧已弹出实时标注画面，合格自动存入共享库。",
                risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                fields=card_fields,
                actions=[
                    "handeye_start_auto",
                    "handeye_enter_free_teach",
                    "handeye_capture_sample",
                    "handeye_solve",
                    "handeye_clear_samples",
                    "handeye_exit_free_teach",
                    "open_calibration",
                ],
            )
            return ToolExecutionResult(
                ok=True,
                data={
                    "wizard_type": "hand_eye",
                    "stage": "calibrate",
                    "cam_id": he_cam,
                    "mode": he_mode,
                    "workflow_mode": wf_mode,
                    "camera_model": he_model,
                    "shared_dir": shared_dir,
                    "deterministic_reply": det_reply,
                    "open_panel": "calib",
                },
                summary="已生成手眼标定向导卡片并激活右侧实时标注画面",
                card=card,
            )

        if wtype == "gravity_comp_test":
            if calib_ops is not None and hasattr(calib_ops, "get_gravity_comp_test_status"):
                gst = calib_ops.get_gravity_comp_test_status()
            else:
                rob = orch.profile.primary_robot()
                js = orch.bridge.read_joint_state() or orch.belief.joint_state
                sf = orch.bridge.get_safety_status()
                gst = {
                    "ok": True,
                    "active": sf.active_mode.name == "FREE_TEACH",
                    "free_teach_active": sf.active_mode.name == "FREE_TEACH",
                    "motors_enabled": bool(sf.motors_enabled),
                    "estop_latched": bool(sf.estop_latched or sf.m6_fault_latched),
                    "gravity_ff_scale": [round(float(x), 4) for x in rob.mit_v15.gravity_ff_scale[:6]],
                    "saved_gravity_ff_scale": [round(float(x), 4) for x in rob.mit_v15.gravity_ff_scale[:6]],
                    "has_unsaved_changes": False,
                    "gravity_stale": bool(rob.calibration_status.gravity_stale),
                    "current_q_deg": [round(float(x) * 57.2958, 2) for x in js.q_act_rad[:6]],
                    "max_dq_deg_s": 0.0,
                    "release_drift_deg": 0.0,
                    "release_worst_joint": "",
                    "release_state": "locked",
                }
            scale_j234 = [round(float(x), 3) for x in (gst.get("gravity_ff_scale") or [0.0] * 6)[1:4]]
            drift_val = (
                f"{gst.get('release_state', 'moving')} ({gst.get('release_drift_deg', 0.0)}°)"
                if gst.get("active")
                else "待开启"
            )
            card = UICardSchema(
                card_id=f"wizard_grav_{uuid.uuid4().hex[:6]}",
                card_type="CalibrationWizardCard",
                title="重力补偿手动拖拽测试向导",
                summary=(
                    reason
                    or "开启纯重力补偿零刚度悬停（不录示教数据），用手将机械臂移动至多个姿态后松手观察是否稳定不下坠；支持 J2/J3/J4 实时 ±0.02 微调保存与 Space 快捷锁紧。"
                ),
                risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                fields=[
                    {"name": "测试状态", "value": "开启中 · 零刚度重力补偿 (按 Space 锁定)" if gst.get("active") else "待机 · 高刚度保位 (按 Space 开启)"},
                    {"name": "当前补偿系数 (J2/J3/J4)", "value": str(scale_j234)},
                    {"name": "当前实机角度 (°)", "value": str(gst.get("current_q_deg", []))},
                    {"name": "松手漂移监测", "value": drift_val},
                ],
                actions=[
                    "grav_enter_comp",
                    "grav_exit_lock",
                    "grav_save_scale",
                    "grav_reset_scale",
                    "run_gravity_comp_test",
                    "safe_home_now",
                ],
            )
            guide_intro = (
                f"开启纯重力补偿零刚度状态（当前应用系数 J2/J3/J4 = `{scale_j234}`），"
                "不录制示教数据，允许你直接用手将 B601-RS 拖放到空间不同位置并松手验证是否稳定悬停、不下坠。"
            )
            is_real_grav_stale = bool(
                getattr(orch.bridge, "backend_name", "") == "real"
                and orch.profile.primary_robot().calibration_status.gravity_stale
            )
            guide_steps = [
                "1. **步骤 1（使能与净空）**：确认机械臂周围 **0.6 m** 无障碍，并已在左侧安全栏点击 **「使能」**（急停键 `Pause` / `F12` 就绪）。",
                "2. **步骤 2（开启重力补偿）**："
                + (
                    "⚠️ 当前 `gravity_stale=True`，请先完成一阶段「自动重力与摩擦辨识」及悬停验证后，再开启零刚度自由拖动测试。"
                    if is_real_grav_stale
                    else "单手轻扶大臂或末端，点击下方 **「开启重力补偿」**（或直接按 **空格键 `Space`**）。"
                ),
                "3. **步骤 3（多姿态手移与松手测试）**：用手将机械臂平稳移动至高/中/低及不同伸展位置，每处缓缓松手观察 2–3 秒，结合卡片内「松手漂移监测」确认稳稳悬停、无下坠或上飘。",
                "4. **步骤 4（可选实时微调并保存）**：若某个姿势明显偏沉（轻微下坠）或偏轻（微微上飘），可直接在卡片内点击对应轴 **J2 / J3 / J4 的 `+0.02` / `-0.02`** 实时生效感受，满意后点击 **「保存当前系数」** 写入配置。",
                "5. **步骤 5（锁紧与归位）**：测试完成后点击 **「锁定当前位置 (Space)」** 或再按一次 **`Space`**（也可说「退出重力补偿」）原地平滑切回高刚度保位；需要收臂时点击 **「安全归位」**。",
            ]
            return ToolExecutionResult(
                ok=True,
                data={
                    **gst,
                    "wizard_type": "gravity_comp_test",
                    "guide_intro": guide_intro,
                    "guide_steps": guide_steps,
                },
                summary="已生成重力补偿手动拖拽测试向导卡片",
                card=card,
            )

        # Graph-based automatic calibrations & verification tests
        skill_map = {
            "gravity_friction": ("auto_gravity_friction_calib", "自动重力补偿与双向摩擦辨识", RiskTier.L3_CONTACT_OR_CALIB),
            "gravity_comp_auto_hover": ("gravity_comp_test", "全自动重力补偿悬停防下坠自测", RiskTier.L3_CONTACT_OR_CALIB),
            "mit_autotune": ("calibrate_and_autotune", "工作站体检与 MIT kp/kd 自动整定", RiskTier.L3_CONTACT_OR_CALIB),
            "tactile_zero": ("auto_tactile_zero_calib", "SEN0705 双指触觉空载归零标定", RiskTier.L1_SIM_OR_FILTER),
        }
        skill_name, title, risk = skill_map.get(
            wtype, ("auto_gravity_friction_calib", "自动重力补偿与双向摩擦辨识", RiskTier.L3_CONTACT_OR_CALIB)
        )
        return self._propose_skill_execution(
            {"skill_name": skill_name, "reason": reason or title, "risk_override": risk.value},
            mode,
        )

    def _build_visual_grasp_card(self, sess: dict[str, Any]) -> UICardSchema:
        from rebot_core.vision_grasp_config import resolve_motion_speed_profile  # noqa: PLC0415

        cfg = sess.get("config") or {}
        alg = str(cfg.get("grasp_algorithm") or "obb")
        thresh = float(cfg.get("conf_threshold", 0.25))
        cls_list = list(cfg.get("classes") or [])
        amode = str(cfg.get("action_mode") or "pick_only")
        sp_prof = resolve_motion_speed_profile(cfg.get("motion_speed"))
        sel_tgt = str(cfg.get("selected_target") or "").strip()
        dst_val = str(cfg.get("destination") or "").strip()
        tac_mode = str(sess.get("tactile_mode") or "mock")
        tac_label = (
            "SEN0705 50Hz 触觉闭环"
            if tac_mode == "sen0705_closed_loop"
            else ("J7 限矩轻柔降级 (SEN0705 离线)" if tac_mode == "motor_torque_fallback" else "模拟仿真保护")
        )
        has_obs = bool(sess.get("has_observation_pose") or cfg.get("has_observation_pose"))
        drag_active = bool(sess.get("pose_drag_active", False))
        obs_deg = sess.get("observation_pose_deg") or cfg.get("observation_pose_deg")
        if has_obs and isinstance(obs_deg, list) and len(obs_deg) == 6:
            pose_text = "[" + ", ".join(f"{float(v):.1f}°" for v in obs_deg) + "]"
        else:
            pose_text = "未设定（需先自由拖动记录）"

        if drag_active:
            title = "智能视觉抓取控制台 · 自由拖动设定观测位姿"
            summary = (
                "已进入重力补偿自由拖动，右侧已同步展开「五联监控」。"
                "请手扶机械臂拖至桌面最佳观测视角，完成后点击「锁定并记录位姿（自动识别）」。"
            )
            pose_status = "自由拖动中 · 请摆好位姿后记录"
            actions = ["grasp_pose_record_detect", "grasp_pose_cancel_drag", "safe_home_now"]
        elif not has_obs:
            title = "智能视觉抓取控制台 · 首次请拖动设定观测位姿"
            summary = (
                "首次视觉抓取需由您亲手拖动机械臂设定观测位姿（不强制回默认 HOME）。"
                "点击「开启自由拖动设定位姿」摆好视角并记录后，系统将自动张爪识别并记忆为后续默认位姿。"
            )
            pose_status = "待设定（尚未记录观测位姿）"
            actions = ["grasp_pose_enter_drag", "grasp_pose_record_detect", "grasp_rehearse_twin", "safe_home_now"]
        else:
            title = "智能视觉抓取控制台 · 已记录默认观测位姿"
            summary = (
                f"已记忆默认观测位姿 {pose_text}。您可直接「沿用默认位姿并识别」或「重新拖动设定新位姿」；"
                "目标/放置标签、运动速度、阈值与抓取算法支持卡片、监控与对话双向实时同步。"
            )
            pose_status = "已记忆默认观测位姿 · 可沿用或重设"
            actions = [
                "grasp_use_default_pose_detect",
                "grasp_pose_enter_drag",
                "grasp_rehearse_twin",
                "grasp_execute_full",
                "grasp_execute_now",
                "grasp_move_observe_only",
                "safe_home_now",
            ]

        belief = getattr(self.orchestrator, "belief", None)
        reh = getattr(belief, "twin_rehearsal", None) if belief is not None else None
        extra_fields: list[dict[str, str]] = []
        if isinstance(reh, dict) and reh.get("rehearsal_id"):
            sc = reh.get("safety_check") or {}
            sc_txt = (
                f"体检通过 · IK {sc.get('ik_max_pos_err_mm', '-')}mm · {reh.get('total_duration_s', '-')}s"
                if sc.get("passed")
                else f"存在提示 · {', '.join(sc.get('warnings') or ['请检查轨迹'])}"
            )
            extra_fields.append({"name": "孪生预演状态", "value": sc_txt})

        return UICardSchema(
            card_id=f"wizard_grasp_{uuid.uuid4().hex[:6]}",
            card_type="VisualGraspCard",
            title=title,
            summary=summary,
            risk_tier=RiskTier.L2_REAL_MOTION,
            fields=[
                {"name": "观测位姿状态", "value": pose_status},
                {"name": "默认观测位姿", "value": pose_text},
                {"name": "抓取算法", "value": alg.upper() + (" + SideCup" if cfg.get("use_sidecup") else "")},
                {"name": "识别阈值", "value": f"{thresh:.2f} (YOLOE-26l-seg)"},
                {"name": "运动速度", "value": f"{sp_prof['label']} ({sp_prof['transit_rad_s']:.2f} rad/s)"},
                {"name": "抓取 / 放置", "value": f"{sel_tgt or '自动'} → {dst_val or 'tray'}" if amode == "pick_and_place" else f"{sel_tgt or '自动'}（仅抓取）"},
                {"name": "识别类别数", "value": f"{len(cls_list)} 类"},
                {"name": "任务模式", "value": "抓取并放置" if amode == "pick_and_place" else "仅抓取抬起"},
                {"name": "触觉保护", "value": tac_label},
                *extra_fields,
            ],
            actions=actions,
        )

    def _open_visual_grasp_wizard(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        vg_ops = orch._ops.get("vision_grasp_ops")
        patch: dict[str, Any] = {}
        if args.get("target"):
            patch["selected_target"] = str(args["target"]).strip()
        if args.get("algorithm"):
            alg = str(args["algorithm"]).strip().lower()
            if alg in ("obb", "graspnet", "anygrasp"):
                patch["grasp_algorithm"] = alg
        if args.get("use_sidecup") is not None:
            patch["use_sidecup"] = bool(args["use_sidecup"])
        if args.get("conf_threshold") is not None:
            patch["conf_threshold"] = float(args["conf_threshold"])
        if args.get("action_mode"):
            am = str(args["action_mode"]).strip().lower()
            if am in ("pick_only", "pick_and_place"):
                patch["action_mode"] = am
        if args.get("destination"):
            patch["destination"] = str(args["destination"]).strip()
        if args.get("motion_speed"):
            patch["motion_speed"] = str(args["motion_speed"]).strip().lower()

        pose_choice = str(args.get("pose_choice") or "").strip().lower()
        if not pose_choice:
            pose_choice = "use_default" if args.get("auto_home_detect") else "ask"

        sess: dict[str, Any]
        if vg_ops is not None and hasattr(vg_ops, "update_vision_grasp_config"):
            sess = vg_ops.update_vision_grasp_config(patch, trigger_redetect=False)
            if pose_choice == "teach_new":
                return self._manage_visual_grasp_pose({"action": "enter_drag", "target": args.get("target")}, mode)
            if pose_choice == "use_default":
                return self._manage_visual_grasp_pose({"action": "use_default_and_detect", "target": args.get("target")}, mode)
        else:
            from rebot_core import VisionGraspConfigStore  # noqa: PLC0415

            store = VisionGraspConfigStore()
            cfg = store.update(patch) if patch else store.snapshot()
            sess = {
                "active": True,
                "stage": "idle",
                "at_home": False,
                "at_observe_pose": False,
                "pose_drag_active": False,
                "has_observation_pose": bool(cfg.get("has_observation_pose")),
                "observation_pose_rad": cfg.get("observation_pose_rad"),
                "observation_pose_deg": cfg.get("observation_pose_deg"),
                "config": cfg,
                "capabilities": VisionGraspConfigStore.probe_capabilities(),
                "detector_backend": "yoloe" if not getattr(orch.bridge, "mock_sensors", True) else "mock",
                "tactile_mode": "mock" if getattr(orch.bridge, "mock_sensors", True) else "sen0705_closed_loop",
                "detections_count": len(orch.belief.detected_objects),
                "candidates_count": len(orch.belief.grasp_candidates),
                "top_score": float(orch.belief.grasp_candidates[0].score) if orch.belief.grasp_candidates else None,
            }

        cfg = sess.get("config") or {}
        alg = str(cfg.get("grasp_algorithm") or "obb")
        thresh = float(cfg.get("conf_threshold", 0.25))
        cls_list = list(cfg.get("classes") or [])
        tac_mode = str(sess.get("tactile_mode") or "mock")
        tac_label = (
            "SEN0705 50Hz 触觉闭环"
            if tac_mode == "sen0705_closed_loop"
            else ("J7 限矩轻柔降级 (SEN0705 离线)" if tac_mode == "motor_torque_fallback" else "模拟仿真保护")
        )
        has_obs = bool(sess.get("has_observation_pose") or cfg.get("has_observation_pose"))
        drag_active = bool(sess.get("pose_drag_active", False))
        obs_deg = sess.get("observation_pose_deg") or cfg.get("observation_pose_deg") or []
        pose_text = "[" + ", ".join(f"{float(v):.1f}°" for v in obs_deg) + "]" if (has_obs and len(obs_deg) == 6) else "未设定"

        card = self._build_visual_grasp_card(sess)
        if drag_active:
            det_reply = (
                "### 视觉抓取观测位姿自由拖动中（右侧「五联监控」实时预览）\n"
                "- **当前状态**：已处于重力补偿自由拖动，请手扶机械臂摆至能清晰看见桌面目标的视角。\n"
                "- **下一步**：摆好后点击卡片「**锁定并记录位姿（自动识别）**」，或直接对我说 *“拖好了”* / *“记录当前位姿”*；系统将锁紧位姿并永久记为默认观测位姿，随后自动识别规划。"
            )
        elif not has_obs:
            det_reply = (
                "### 智能视觉抓取工作台已就绪（请先拖动设定首次观测位姿）\n"
                f"- **当前配置**：算法 **`{alg.upper()}`** · 阈值 **`{thresh:.2f}`** · 类别 **`{len(cls_list)}`** 个 · 触觉 **`{tac_label}`**\n"
                "- **位姿引导**：当前尚未记录观测位姿（系统**不会**自动回 HOME）。请先点击下方卡片「**开启自由拖动设定位姿**」（或对我说 *“开始拖动”*），把机械臂手扶拖到理想俯视观测位置后点击「**锁定并记录位姿（自动识别）**」（或说 *“拖好了”*），系统会自动记住该位姿并立刻开始识别。\n"
                "- **交互调参**：可随时滑块调节 `threshold`、增删物体类别或切换 `OBB / GraspNet / AnyGrasp`。"
            )
        else:
            det_reply = (
                "### 智能视觉抓取工作台已就绪（请确认观测位姿）\n"
                f"- **已保存默认观测位姿**：`{pose_text}`\n"
                "- **请确认本次位姿**：您希望本次**沿用这个默认观测位姿（推荐）**，还是**重新自由拖动设定一个新位姿**？\n"
                "- **快捷操作**：直接点击下方卡片「**沿用默认位姿并识别**」或「**重新拖动新位姿**」，也可以对我说 *“沿用默认位姿”* / *“用默认位姿抓杯子”* / *“重新拖动设定位姿”*。\n"
                f"- **当前识别配置**：算法 **`{alg.upper()}`** · 阈值 **`{thresh:.2f}`** · 类别 **`{len(cls_list)}`** 个 · 触觉 **`{tac_label}`**"
            )
        return ToolExecutionResult(
            ok=True,
            data={
                "open_panel": "monitor",
                "vision_grasp_session": sess,
                "has_observation_pose": has_obs,
                "deterministic_reply": det_reply,
            },
            summary="已打开视觉抓取交互控制台并等待观测位姿确认",
            card=card,
        )

    def _manage_visual_grasp_pose(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        vg_ops = orch._ops.get("vision_grasp_ops")
        action = str(args.get("action") or "enter_drag").strip().lower()
        target = str(args.get("target") or "").strip()

        if vg_ops is not None and target and hasattr(vg_ops, "update_vision_grasp_config"):
            vg_ops.update_vision_grasp_config({"selected_target": target}, trigger_redetect=False)

        if vg_ops is None:
            from rebot_core import VisionGraspConfigStore  # noqa: PLC0415

            store = VisionGraspConfigStore()
            cfg = store.snapshot()
            sess = {
                "active": True,
                "stage": "idle",
                "has_observation_pose": bool(cfg.get("has_observation_pose")),
                "observation_pose_rad": cfg.get("observation_pose_rad"),
                "observation_pose_deg": cfg.get("observation_pose_deg"),
                "pose_drag_active": False,
                "config": cfg,
            }
            card = self._build_visual_grasp_card(sess)
            return ToolExecutionResult(
                ok=False,
                data={"open_panel": "monitor", "vision_grasp_session": sess},
                summary="Gateway 观测位姿控制器未挂载，无法执行真机拖动动作",
                card=card,
            )

        try:
            if action == "enter_drag":
                res = vg_ops.vision_grasp_enter_pose_drag()
                sess = res.get("vision_grasp_session") or vg_ops.get_vision_grasp_session()
                card = self._build_visual_grasp_card(sess)
                det_reply = (
                    "### 已开启重力补偿自由拖动 · 请拖动机械臂至观测位姿\n"
                    "- 请双手轻扶机械臂移动，并通过右侧「**五联监控**」确认桌面物体已在清晰视野内。\n"
                    "- 摆好位置后，点击卡片「**锁定并记录位姿（自动识别）**」或直接对我说 *“拖好了”* / *“记录这个位姿”*；系统会立即锁紧关节并记住为默认观测位姿。"
                )
                return ToolExecutionResult(
                    ok=True,
                    data={"open_panel": "monitor", "vision_grasp_session": sess, "deterministic_reply": det_reply},
                    summary="已开启重力补偿自由拖动，等待用户拖动并确认记录观测位姿",
                    card=card,
                )

            if action == "cancel_drag":
                res = vg_ops.vision_grasp_cancel_pose_drag()
                sess = res.get("vision_grasp_session") or vg_ops.get_vision_grasp_session()
                card = self._build_visual_grasp_card(sess)
                return ToolExecutionResult(
                    ok=True,
                    data={"open_panel": "monitor", "vision_grasp_session": sess, "deterministic_reply": str(res.get("summary") or "已取消拖动并锁紧当前位姿")},
                    summary=str(res.get("summary") or "已退出自由拖动并锁紧当前位姿"),
                    card=card,
                )

            if action == "record_and_detect":
                res = vg_ops.vision_grasp_record_pose_and_detect(execution_mode=mode, auto_detect=True)
                sess = res.get("vision_grasp_session") or vg_ops.get_vision_grasp_session()
                card = self._build_visual_grasp_card(sess)
                deg = res.get("observation_pose_deg") or sess.get("observation_pose_deg") or []
                deg_str = "[" + ", ".join(f"{float(v):.1f}°" for v in deg) + "]" if len(deg) == 6 else "-"
                objs = res.get("objects") or []
                cands = res.get("candidates") or []
                if res.get("ok"):
                    det_reply = (
                        "### 已锁紧并记住默认观测位姿，识别与规划完成\n"
                        f"- **已保存默认位姿**：`{deg_str}`（后续视觉抓取将询问是否默认沿用）\n"
                        f"- **本次结果**：识别到 **`{len(objs)}`** 个物体，产出 **`{len(cands)}`** 个抓姿候选；请在下方卡片或右侧五联监控确认目标后点击「**立即抓取选中目标**」。"
                    )
                else:
                    det_reply = (
                        f"已锁紧并记录默认观测位姿 `{deg_str}`，但识别/规划阶段出现提示：{res.get('error') or res.get('summary')}"
                    )
                return ToolExecutionResult(
                    ok=bool(res.get("ok", False)),
                    data={"open_panel": "monitor", "vision_grasp_session": sess, "deterministic_reply": det_reply},
                    summary=str(res.get("summary") or "已记录默认观测位姿并完成视觉识别"),
                    card=card,
                )

            if action in ("use_default_and_detect", "move_to_observe"):
                detect = action == "use_default_and_detect"
                res = vg_ops.vision_grasp_move_observe_and_detect(execution_mode=mode, detect=detect)
                sess = res.get("vision_grasp_session") or vg_ops.get_vision_grasp_session()
                card = self._build_visual_grasp_card(sess)
                if res.get("needs_pose_setup"):
                    det_reply = (
                        "### 尚未记录默认视觉观测位姿\n"
                        "系统检测到目前还没有已保存的观测位姿（为安全起见不会自动回 HOME）。"
                        "请先点击下方卡片「**开启自由拖动设定位姿**」或对我说 *“开始拖动”*，摆好位姿后记录即可。"
                    )
                    return ToolExecutionResult(
                        ok=False,
                        data={"open_panel": "monitor", "needs_pose_setup": True, "vision_grasp_session": sess, "deterministic_reply": det_reply},
                        summary=str(res.get("summary") or "尚未设定默认观测位姿"),
                        card=card,
                    )
                return ToolExecutionResult(
                    ok=bool(res.get("ok", False)),
                    data={"open_panel": "monitor", "vision_grasp_session": sess, "deterministic_reply": str(res.get("summary") or "")},
                    summary=str(res.get("summary") or "已移动至默认观测位姿"),
                    card=card,
                )

            if action == "execute_grasp":
                sess_now = vg_ops.get_vision_grasp_session()
                if not bool(sess_now.get("has_observation_pose")):
                    card = self._build_visual_grasp_card(sess_now)
                    det_reply = (
                        "### 尚未记录默认视觉观测位姿，无法直接开始抓取\n"
                        "请先点击下方卡片「**开启自由拖动设定位姿**」（或对我说 *“开始拖动”*），摆好观测位姿并记录后即可开始抓取。"
                    )
                    return ToolExecutionResult(
                        ok=False,
                        data={"open_panel": "monitor", "needs_pose_setup": True, "vision_grasp_session": sess_now, "deterministic_reply": det_reply},
                        summary="尚未设定默认观测位姿，无法执行抓取",
                        card=card,
                    )
                exec_req: dict[str, Any] = {}
                if target:
                    exec_req["target"] = target
                if args.get("destination"):
                    exec_req["destination"] = str(args["destination"]).strip()
                    exec_req["mode"] = "pick_and_place"
                if args.get("action_mode") in ("pick_only", "pick_and_place"):
                    exec_req["mode"] = str(args["action_mode"]).strip().lower()
                if args.get("motion_speed"):
                    exec_req["motion_speed"] = str(args["motion_speed"]).strip().lower()
                res = vg_ops.vision_grasp_execute(exec_req, execution_mode=mode)
                sess = res.get("vision_grasp_session") or vg_ops.get_vision_grasp_session()
                card = self._build_visual_grasp_card(sess)
                ok_exec = bool(res.get("ok", False))
                is_dry = bool(res.get("dry_run", mode == ExecutionMode.REAL_DRY_RUN))
                err_txt = str(res.get("error") or res.get("summary") or "抓取未完成")
                if ok_exec and is_dry:
                    det_reply = (
                        f"### 已完成 3D 影子预演 (Dry-Run，未驱动真机)\n"
                        f"- {res.get('summary')}\n"
                        "- 若要真实运行机械臂，请先开启左侧「使能」并确认顶部栏处于 **Auto** 真机模式。"
                    )
                elif ok_exec:
                    det_reply = f"### 视觉抓取执行完成\n- {res.get('summary') or '抓取成功并已稳妥返回观测位姿'}"
                else:
                    det_reply = f"### 视觉抓取未成功\n- **原因**：{err_txt}\n- 已在右侧「五联监控」与控制台同步当前状态。"
                return ToolExecutionResult(
                    ok=ok_exec,
                    data={
                        "open_panel": "monitor",
                        "vision_grasp_session": sess,
                        "execute_result": res,
                        "error": "" if ok_exec else str(res.get("error") or "execute_failed"),
                        "deterministic_reply": det_reply,
                    },
                    summary=str(res.get("summary") or err_txt),
                    card=card,
                )

            if action == "clear_pose":
                res = vg_ops.vision_grasp_clear_observation_pose()
                sess = res.get("vision_grasp_session") or vg_ops.get_vision_grasp_session()
                card = self._build_visual_grasp_card(sess)
                return ToolExecutionResult(
                    ok=True,
                    data={"open_panel": "monitor", "vision_grasp_session": sess, "deterministic_reply": "已清空记忆的默认观测位姿。下次视觉抓取前请重新拖动并记录观测位姿。"},
                    summary="已清空默认观测位姿",
                    card=card,
                )
        except (ValueError, RuntimeError) as exc:
            sess = vg_ops.get_vision_grasp_session() if hasattr(vg_ops, "get_vision_grasp_session") else {}
            return ToolExecutionResult(
                ok=False,
                data={"open_panel": "monitor", "vision_grasp_session": sess, "error": str(exc)},
                summary=str(exc),
                card=self._build_visual_grasp_card(sess) if sess else None,
            )

        return ToolExecutionResult(ok=False, data={}, summary=f"未知观测位姿操作 '{action}'")

    def _configure_visual_grasp(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        vg_ops = orch._ops.get("vision_grasp_ops")
        patch: dict[str, Any] = {}
        if args.get("conf_threshold") is not None:
            patch["conf_threshold"] = float(args["conf_threshold"])
        if args.get("iou_threshold") is not None:
            patch["iou_threshold"] = float(args["iou_threshold"])
        if args.get("classes") is not None:
            patch["classes"] = _normalize_class_names_for_yoloe(args["classes"])
        if args.get("add_classes") is not None:
            patch["add_classes"] = _normalize_class_names_for_yoloe(args["add_classes"])
        if args.get("remove_classes") is not None:
            patch["remove_classes"] = _normalize_class_names_for_yoloe(args["remove_classes"])
        if isinstance(args.get("rename_class"), dict):
            rn = args["rename_class"]
            old_n = _normalize_class_names_for_yoloe([rn.get("old") or rn.get("from") or ""])
            new_n = _normalize_class_names_for_yoloe([rn.get("new") or rn.get("to") or ""])
            if old_n and new_n:
                patch["rename_class"] = {"old": old_n[0], "new": new_n[0]}
        if args.get("reset_classes"):
            patch["reset_classes"] = True
        if args.get("grasp_algorithm"):
            alg = str(args["grasp_algorithm"]).strip().lower()
            if alg not in ("obb", "graspnet", "anygrasp"):
                return ToolExecutionResult(
                    ok=False,
                    data={"error": f"不支持的抓取算法 '{alg}'"},
                    summary=f"抓取算法仅支持 obb / graspnet / anygrasp（收到 {alg}）",
                )
            patch["grasp_algorithm"] = alg
        if args.get("use_sidecup") is not None:
            patch["use_sidecup"] = bool(args["use_sidecup"])
        if args.get("action_mode"):
            am = str(args["action_mode"]).strip().lower()
            if am in ("pick_only", "pick_and_place"):
                patch["action_mode"] = am
        if args.get("selected_target") is not None:
            patch["selected_target"] = str(args["selected_target"]).strip()
        if args.get("destination") is not None:
            patch["destination"] = str(args["destination"]).strip()
        if args.get("motion_speed") is not None:
            from rebot_core.vision_grasp_config import normalize_motion_speed  # noqa: PLC0415

            sp_norm = normalize_motion_speed(args.get("motion_speed"))
            if sp_norm is None:
                return ToolExecutionResult(
                    ok=False,
                    data={"error": f"不支持的速度档位 '{args.get('motion_speed')}'"},
                    summary="运动速度档位仅支持 slow / standard / fast / turbo（轻柔/标准/高效/敏捷）",
                )
            patch["motion_speed"] = sp_norm

        trigger_redetect = bool(args.get("trigger_redetect", True))
        if vg_ops is not None and hasattr(vg_ops, "update_vision_grasp_config"):
            sess = vg_ops.update_vision_grasp_config(patch, trigger_redetect=trigger_redetect)
        else:
            from rebot_core import VisionGraspConfigStore  # noqa: PLC0415

            store = VisionGraspConfigStore()
            cfg = store.update(patch)
            sess = {
                "active": True,
                "stage": "idle",
                "config": cfg,
                "detections_count": len(orch.belief.detected_objects),
                "candidates_count": len(orch.belief.grasp_candidates),
            }

        cfg = sess.get("config") or {}
        from rebot_core.vision_grasp_config import resolve_motion_speed_profile  # noqa: PLC0415

        sp_prof = resolve_motion_speed_profile(cfg.get("motion_speed"))
        return ToolExecutionResult(
            ok=True,
            data={"open_panel": "monitor", "vision_grasp_session": sess, "updated_patch": patch},
            summary=(
                f"已更新视觉抓取参数：algorithm={str(cfg.get('grasp_algorithm', 'obb')).upper()} · "
                f"speed={sp_prof['label']}({sp_prof['key']}) · "
                f"threshold={cfg.get('conf_threshold', 0.25)} · 类别({len(cfg.get('classes', []))})={cfg.get('classes', [])[:8]}"
            ),
        )

    def _rehearse_visual_grasp_in_twin(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        _ = mode
        orch = self.orchestrator
        vg_ops = orch._ops.get("vision_grasp_ops")
        if vg_ops is None or not hasattr(vg_ops, "vision_grasp_rehearse"):
            return ToolExecutionResult(
                ok=False,
                data={"open_panel": "twin", "error": "rehearsal_backend_unavailable"},
                summary="3D 孪生预演服务未挂载",
            )
        req: dict[str, Any] = {}
        for k in ("target", "destination", "algorithm", "motion_speed", "grasp_id", "use_sidecup", "redetect", "include_observe_move"):
            if args.get(k) is not None:
                req[k] = args[k]
        if args.get("action_mode") in ("pick_only", "pick_and_place"):
            req["mode"] = args["action_mode"]
        elif args.get("mode") in ("pick_only", "pick_and_place"):
            req["mode"] = args["mode"]
        elif req.get("destination"):
            req["mode"] = "pick_and_place"

        res = vg_ops.vision_grasp_rehearse(req)
        sess = res.get("vision_grasp_session") or vg_ops.get_vision_grasp_session()
        card = self._build_visual_grasp_card(sess)
        ok_reh = bool(res.get("ok", False))
        reh = res.get("rehearsal") or {}
        sc = reh.get("safety_check") or {}
        if ok_reh:
            warns = sc.get("warnings") or []
            warn_str = f"\n- **安全提示**：{'; '.join(warns)}" if warns else "\n- **安全体检**：全流程关节软限位、桌面与障碍物净空全部通过，可直接一键确认真机执行。"
            obs_clr = sc.get("min_obstacle_clearance_mm")
            obs_txt = f"{obs_clr} mm" if obs_clr is not None else "无近邻障碍"
            det_reply = (
                "### 3D 数字孪生全流程预演已就绪（未驱动真机）\n"
                f"- **预演任务**：`{reh.get('target_label', '-')}`"
                + (f" → `{reh.get('destination')}`" if reh.get("mode") == "pick_and_place" else "")
                + f" · 算法 **`{str(reh.get('algorithm', 'obb')).upper()}`** · 时长 **{reh.get('total_duration_s', '-')}s**\n"
                f"- **几何校验**：IK 最大残差 `{sc.get('ik_max_pos_err_mm', '-')} mm` · 最小关节余量 `{sc.get('min_joint_margin_deg', '-')}°` · 桌面净空 `{sc.get('min_table_clearance_mm', '-')} mm` · 障碍余量 `{obs_txt}`"
                f"{warn_str}\n"
                "- 右侧已切换至 **「3D 数字孪生」**，支持在画布中直接点击切换抓姿/目标，并在底部点击 **「确认真机执行」**。"
            )
        else:
            det_reply = f"### 3D 数字孪生预演规划未通过\n- **原因**：{res.get('summary') or res.get('error')}"
        return ToolExecutionResult(
            ok=ok_reh,
            data={
                "open_panel": "twin",
                "vision_grasp_session": sess,
                "rehearsal": reh if ok_reh else None,
                "twin_rehearsal_ready": ok_reh,
                "twin_rehearsal_summary": str(res.get("summary") or ""),
                "deterministic_reply": det_reply,
            },
            summary=str(res.get("summary") or "已完成 3D 孪生全流程预演"),
            card=card,
        )

    def _propose_skill_execution(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        skill_name = str(args.get("skill_name") or "").strip()
        if not skill_name:
            return ToolExecutionResult(ok=False, data={"error": "skill_name is required"}, summary="缺少 skill_name")
        skills = {s.name: s for s in orch.skill_loader.list_skills()}
        sk = skills.get(skill_name)
        if sk is None or not sk.has_workflow:
            return ToolExecutionResult(
                ok=False,
                data={"error": f"Unknown skill '{skill_name}'", "available_skills": sorted(skills.keys())},
                summary=f"未找到技能 {skill_name}",
            )
        eff_mode = mode
        req_mode = str(args.get("execution_mode") or "").strip()
        if req_mode in ExecutionMode._value2member_map_:
            eff_mode = ExecutionMode(req_mode)

        g = orch.skill_loader.load_workflow(skill_name).model_copy(deep=True)
        g.graph_id = f"{g.graph_id}_{uuid.uuid4().hex[:6]}"
        g.execution_mode = eff_mode

        overrides = args.get("param_overrides")
        if isinstance(overrides, dict):
            for node in g.nodes:
                if node.id in overrides and isinstance(overrides[node.id], dict):
                    node.params.update(overrides[node.id])
                elif all(not isinstance(v, dict) for v in overrides.values()):
                    node.params.update(overrides)

        wall_blocked, wall_reason = check_graph_right_wall_block(orch, g)
        if wall_blocked:
            eff_mode = ExecutionMode.REAL_DRY_RUN
            g.execution_mode = eff_mode

        orch._register_pending_graph(g)
        risk_str = str(args.get("risk_override") or sk.risk_tier or RiskTier.L2_REAL_MOTION.value)
        risk = RiskTier(risk_str) if risk_str in RiskTier._value2member_map_ else RiskTier.L2_REAL_MOTION
        reason = str(args.get("reason") or sk.description).strip()
        fields: list[dict[str, Any]] = [
            {"name": "graph_id", "value": g.graph_id},
            {"name": "skill", "value": skill_name},
            {"name": "mode", "value": eff_mode.value},
            {"name": "nodes", "value": [f"{n.id}:{n.plugin}" for n in g.nodes]},
        ]
        card_summary = f"{reason}（{len(g.nodes)} 节点 · 模式={eff_mode.value} · 已安全隔离在审批卡片中）"
        res_summary = f"已生成技能 {sk.title} ({len(g.nodes)}节点) 待审批卡片"
        res_data: dict[str, Any] = {"graph_id": g.graph_id, "skill": skill_name, "nodes": [n.plugin for n in g.nodes]}
        if wall_blocked:
            actions = ["open_wall_acceptance", "approve_run_sim", "cancel"]
            fields.append({"name": "右侧边界门禁", "value": f"待现场验收（{wall_reason}）· 仅可 3D 预演"})
            wall_msg = (
                f"\n⚠️ 右侧 340 mm 边界尚未完成现场验收（{wall_reason}），真机执行已锁定；"
                "可先点击「仅 3D 预演」进行 Dry-Run 预演，或前往「电机与总线 → 右侧边界现场验收」录入实测并保存后再执行真机。"
            )
            card_summary += wall_msg
            res_summary += f"（右侧边界待现场验收：{wall_reason}，已锁定为 3D Dry-Run 预演）"
            res_data["right_wall_blocked"] = True
            res_data["right_wall_reason"] = wall_reason
        else:
            actions = ["approve_run", "edit_in_graph", "cancel"]
            if (
                skill_name in {"palm_vision_tracking", "auto_gravity_friction_calib", "gravity_comp_test", "auto_handeye_calibration", "calibrate_and_autotune"}
                and getattr(orch.bridge, "backend_name", "") == "real"
                and eff_mode == ExecutionMode.REAL_DRY_RUN
            ):
                actions = ["approve_run_real", "approve_run_sim", "edit_in_graph", "cancel"]

        card = UICardSchema(
            card_id=f"approve_{g.graph_id}",
            card_type="ApprovalCard",
            title=f"方案待审批: {sk.title}",
            summary=card_summary,
            risk_tier=risk,
            fields=fields,
            actions=actions,
        )
        return ToolExecutionResult(
            ok=True,
            data=res_data,
            summary=res_summary,
            card=card,
            proposed_graph=g,
        )

    def _propose_custom_task_graph(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        registered = {m.id for m in orch.registry.list_manifests()}
        raw_nodes = args.get("nodes")
        if not isinstance(raw_nodes, list) or not raw_nodes:
            return ToolExecutionResult(
                ok=False,
                data={"error": "nodes must be a non-empty list", "valid_plugins": sorted(registered)},
                summary="任务图节点不能为空",
            )
        nodes: list[TaskNodeSpec] = []
        bad_plugins: list[str] = []
        for idx, rn in enumerate(raw_nodes):
            if not isinstance(rn, dict):
                continue
            plugin = str(rn.get("plugin") or "").strip()
            kind = str(rn.get("kind") or "action")
            if kind in ("action", "pipeline_stage") and plugin not in registered:
                bad_plugins.append(plugin)
            nodes.append(
                TaskNodeSpec(
                    id=str(rn.get("id") or f"node_{idx+1}"),
                    kind=kind,  # type: ignore[arg-type]
                    plugin=plugin,
                    params=dict(rn.get("params") or {}),
                    next=rn.get("next"),
                )
            )
        if bad_plugins:
            return ToolExecutionResult(
                ok=False,
                data={"error": f"Unknown plugins rejected: {bad_plugins}", "valid_plugins": sorted(registered)},
                summary=f"发现未注册插件 {bad_plugins}，已拒绝幻觉节点",
            )
        for i in range(len(nodes) - 1):
            if nodes[i].next is None:
                nodes[i].next = nodes[i + 1].id

        name = str(args.get("name") or "custom_agent_plan").strip()
        g = HybridTaskGraphSpec(
            graph_id=f"graph_{name}_{uuid.uuid4().hex[:6]}",
            execution_mode=mode,
            nodes=nodes,
        )
        wall_blocked, wall_reason = check_graph_right_wall_block(orch, g)
        if wall_blocked:
            g.execution_mode = ExecutionMode.REAL_DRY_RUN
        orch._register_pending_graph(g)
        reason = str(args.get("reason") or f"包含 {len(nodes)} 个已校验插件节点").strip()
        eff_mode_val = g.execution_mode.value
        fields = [
            {"name": "graph_id", "value": g.graph_id},
            {"name": "mode", "value": eff_mode_val},
            {"name": "nodes", "value": [f"{n.id}:{n.plugin}" for n in g.nodes]},
        ]
        card_summary = f"{reason}（模式={eff_mode_val}）"
        res_summary = f"已校验并生成自定义任务图 ({len(nodes)} 节点) 待审批卡片"
        res_data: dict[str, Any] = {"graph_id": g.graph_id, "nodes": [n.plugin for n in g.nodes]}
        actions = ["approve_run", "edit_in_graph", "cancel"]
        if wall_blocked:
            actions = ["open_wall_acceptance", "approve_run_sim", "cancel"]
            fields.append({"name": "右侧边界门禁", "value": f"待现场验收（{wall_reason}）· 仅可 3D 预演"})
            card_summary += (
                f"\n⚠️ 右侧 340 mm 边界尚未完成现场验收（{wall_reason}），真机执行已锁定；"
                "可先点击「仅 3D 预演」进行 Dry-Run 预演，或前往「电机与总线 → 右侧边界现场验收」录入实测并保存后再执行真机。"
            )
            res_summary += f"（右侧边界待现场验收：{wall_reason}，已锁定为 3D Dry-Run 预演）"
            res_data["right_wall_blocked"] = True
            res_data["right_wall_reason"] = wall_reason
        card = UICardSchema(
            card_id=f"approve_{g.graph_id}",
            card_type="ApprovalCard",
            title=f"自定义任务图待审批: {name}",
            summary=card_summary,
            risk_tier=RiskTier.L2_REAL_MOTION,
            fields=fields,
            actions=actions,
        )
        return ToolExecutionResult(
            ok=True,
            data=res_data,
            summary=res_summary,
            card=card,
            proposed_graph=g,
        )

    def _control_subsystem(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        action = str(args.get("action") or "").strip().lower()
        params = dict(args.get("params") or {})

        palm_svc = orch._ops.get("palm_v14")
        twin_svc = orch._ops.get("twin_v15")
        rec = orch._ops.get("recorder")
        ww = orch._ops.get("world_watcher")

        # Safe non-motion / stopping actions execute directly
        if action == "palm_v14_pause":
            if palm_svc is not None:
                palm_svc.set_following(False)
            return ToolExecutionResult(ok=True, data={"action": action}, summary="已暂停 v14 手掌实时跟随（保持画面监测）")
        if action == "palm_v14_resume":
            if palm_svc is not None:
                palm_svc.set_following(True)
            return ToolExecutionResult(ok=True, data={"action": action}, summary="已恢复 v14 手掌实时跟随")
        if action == "palm_v14_stop":
            if palm_svc is not None:
                palm_svc.stop()
            thw = orch._ops.get("teleop_hw")
            if thw is not None:
                thw.stop_stream()
            return ToolExecutionResult(ok=True, data={"action": action}, summary="已停止手掌视觉追踪")
        if action == "twin_v15_stop":
            if twin_svc is not None:
                twin_svc.close()
            return ToolExecutionResult(ok=True, data={"action": action}, summary="已退出双向 3D 数字孪生控制")
        if action == "teleop_stop":
            if palm_svc is not None:
                palm_svc.stop()
            if twin_svc is not None:
                twin_svc.close()
            thw = orch._ops.get("teleop_hw")
            if thw is not None:
                thw.stop_stream()
            return ToolExecutionResult(ok=True, data={"action": action}, summary="已停止所有遥操与追踪流")
        if action == "gravity_comp_exit":
            calib_ops = orch._ops.get("calib_ops")
            if calib_ops is not None and hasattr(calib_ops, "exit_gravity_comp_test"):
                gst = calib_ops.exit_gravity_comp_test()
                return ToolExecutionResult(ok=True, data=gst, summary="已退出重力补偿测试并原地锁紧为高刚度 HOLD_GRAVITY 保位")
            orch.bridge.set_free_teach(False)
            return ToolExecutionResult(ok=True, data={"action": action}, summary="已退出自由拖动并恢复高刚度保位")
        if action in ("mcap_start",):
            if rec is None:
                return ToolExecutionResult(ok=False, data={"error": "recorder unavailable"}, summary="录包服务未绑定")
            if rec.is_recording:
                return ToolExecutionResult(ok=True, data={"already_recording": True}, summary="MCAP 已在录制中")
            out_path = rec.start(tag=str(params.get("tag") or "agent"))
            return ToolExecutionResult(ok=True, data={"file": out_path.name}, summary=f"已开始录制黑盒 MCAP: {out_path.name}")
        if action == "mcap_stop":
            if rec is None or not rec.is_recording:
                return ToolExecutionResult(ok=True, data={"recording": False}, summary="当前未在录制 MCAP")
            info = rec.stop()
            return ToolExecutionResult(ok=True, data=info, summary=f"已停止并保存 MCAP: {info.get('file_id', '')}")
        if action in ("cbf_enable", "cbf_disable"):
            pctx = PluginExecutionContext(bridge=orch.bridge, belief=orch.belief, profile=orch.profile, vram=orch.vram, execution_mode=mode)
            pres = orch.registry.execute_plugin("force.cbf_filter_toggle", pctx, {"enabled": action == "cbf_enable"})
            return ToolExecutionResult(ok=bool(pres.ok), data=pres.data, summary=pres.summary)
        if action in ("world_watcher_on", "world_watcher_off"):
            if ww is not None:
                ww.set_enabled(action == "world_watcher_on")
            return ToolExecutionResult(ok=True, data={"enabled": action == "world_watcher_on"}, summary=f"WorldWatcher 已{'开启' if action == 'world_watcher_on' else '暂停'}")

        # Safety-gated motion / controller starts emit an ApprovalCard + Pending Graph!
        if action == "palm_v14_start":
            return self._propose_skill_execution(
                {"skill_name": "palm_vision_tracking", "reason": "启动手掌视觉跟随（先回 HOME 待命，按 Space 启动/暂停追踪）"},
                mode,
            )
        if action == "twin_v15_open":
            return self._propose_skill_execution(
                {"skill_name": "digital_twin_teleop_v15", "reason": "开启双向 3D 数字孪生控制台（默认 DISARMED 安全待命）"},
                mode,
            )
        if action == "tcp_pivot_open":
            return self._propose_custom_task_graph(
                {
                    "name": "tcp_pivot_open",
                    "nodes": [
                        {
                            "id": "open_tcp_pivot_twin",
                            "kind": "action",
                            "plugin": "teleop.digital_twin_v15",
                            "params": {"action": "open", "mode": "TCP_PIVOT", "max_speed_deg_s": 25.0},
                        }
                    ],
                    "reason": "开启 TCP 定点多姿态 3D 数字孪生控制台（默认 DISARMED 安全待命）",
                },
                mode,
            )
        if action == "tcp_pivot_orbit":
            return self._propose_skill_execution(
                {"skill_name": "tcp_pivot_multi_pose", "reason": "执行 TCP 定点多姿态环绕运动（PolicyIK）"},
                mode,
            )
        if action == "gripper_set":
            gparams = {k: v for k, v in params.items() if k in ("action", "gripper_deg")} or {"action": "open"}
            return self._propose_custom_task_graph(
                {"name": "gripper_set", "nodes": [{"id": "gripper_set", "kind": "action", "plugin": "teleop.gripper_set", "params": gparams}], "reason": "控制 J7 夹爪动作"},
                mode,
            )
        if action == "move_ready":
            return self._propose_custom_task_graph(
                {"name": "move_ready", "nodes": [{"id": "move_ready", "kind": "action", "plugin": "teleop.move_ready", "params": {}}], "reason": "平滑抬臂进入桌面准备观察位"},
                mode,
            )
        if action == "delta_jog":
            return self._propose_custom_task_graph(
                {"name": "delta_jog", "nodes": [{"id": "delta_jog", "kind": "action", "plugin": "teleop.delta_jog", "params": params}], "reason": "机械臂微调运动"},
                mode,
            )
        return ToolExecutionResult(
            ok=False,
            data={"error": f"Unsupported action '{action}'"},
            summary=f"暂不支持子系统动作 {action}",
        )

    def build_teach_session_card(self, teach_status: dict[str, Any]) -> UICardSchema:
        ev_label = "ON" if teach_status.get("evdev_active") else "界面热键"
        return UICardSchema(
            card_id=f"teach_session_{teach_status['session_id']}",
            card_type="TeachPathCard",
            title="机械臂拖动示教控制台",
            summary="已锁死待命（HOLD_GRAVITY）。按 Space 开始拖动，再按 Space 暂停锁死，按 G 开合夹爪，按 Enter 结束并命名保存。",
            risk_tier=RiskTier.L2_REAL_MOTION,
            fields=[
                {"name": "当前状态", "value": str(teach_status.get("state") or "armed")},
                {"name": "全局键盘", "value": ev_label},
                {"name": "存储目录", "value": str(teach_status.get("paths_dir") or "")},
                {"name": "快捷键", "value": "Space 拖动/锁死 · G 夹爪 · Enter 结束 · F12 急停"},
            ],
            actions=["teach_session_toggle", "teach_session_gripper", "teach_session_finish", "teach_session_discard"],
        )

    def build_teach_replay_card(self, plan: dict[str, Any], execution_mode: ExecutionMode) -> UICardSchema:
        meta = plan.get("path") or {}
        name = str(meta.get("name") or "")
        rw_txt = "通过" if plan.get("right_wall_ok", True) else f"拦截：{plan.get('right_wall_error', '')}"
        return UICardSchema(
            card_id=f"teach_replay_{uuid.uuid4().hex}",
            card_type="TeachPathCard",
            title=f"回放示教路径 · {name}",
            summary=(
                f"路径时长 {meta.get('duration_s', 0)}s · {meta.get('frame_count', 0)} 帧 · "
                f"夹爪动作 {meta.get('gripper_toggle_count', 0)} 次 · 起点偏差 {plan.get('start_delta_deg', 0)}°"
            ),
            risk_tier=RiskTier.L2_REAL_MOTION,
            fields=[
                {"name": "path_name", "value": name},
                {"name": "revision", "value": plan["revision"]},
                {"name": "时长", "value": f"{meta.get('duration_s', 0)} s"},
                {"name": "帧数", "value": f"{meta.get('frame_count', 0)} 帧"},
                {"name": "夹爪动作", "value": f"{meta.get('gripper_toggle_count', 0)} 次"},
                {"name": "起点偏差", "value": f"{plan.get('start_delta_deg', 0)}°"},
                {"name": "右侧边界", "value": rw_txt},
                {"name": "执行模式", "value": execution_mode.value},
                {"name": "速度倍率", "value": str(plan.get("speed_scale", 1.0))},
            ],
            actions=["teach_replay_dry", "teach_replay_run", "cancel"],
        )

    def _start_drag_teach_session(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        teach = orch._ops.get("teach")
        if teach is None:
            return ToolExecutionResult(ok=False, data={"error": "teach_unavailable"}, summary="拖动示教服务未绑定")
        try:
            st = teach.open_session()
        except (ValueError, RuntimeError) as exc:
            return ToolExecutionResult(ok=False, data={"error": str(exc)}, summary=f"无法开启拖动示教：{exc}")
        orch.clear_teach_approval()
        orch._pending_duplicate_teach_name = ""
        card = self.build_teach_session_card(st)
        return ToolExecutionResult(
            ok=True,
            data={"free_teach": st},
            card=card,
            summary="已开启交互式拖动示教（锁死待命 HOLD_GRAVITY）：按 Space 开始拖动，再按暂停锁死，按 G 开合夹爪，按 Enter 结束并命名保存。",
        )

    def _save_drag_teach_path(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        teach = orch._ops.get("teach")
        if teach is None:
            return ToolExecutionResult(ok=False, data={"error": "teach_unavailable"}, summary="拖动示教服务未绑定")
        raw_name = str(args.get("name") or "").strip()
        overwrite = bool(args.get("overwrite", False))
        desc = str(args.get("description") or "").strip()
        try:
            res = teach.save_named_path(raw_name, overwrite=overwrite, description=desc)
        except (ValueError, RuntimeError) as exc:
            return ToolExecutionResult(ok=False, data={"error": str(exc)}, summary=f"保存示教路径失败：{exc}")
        if not res.get("ok"):
            if res.get("error") == "name_exists":
                orch._pending_duplicate_teach_name = str(res.get("name") or raw_name)
                return ToolExecutionResult(
                    ok=False,
                    data=res,
                    summary=f"路径 '{res.get('name')}' 已存在，请告知用户确认「覆盖保存」或更换一个名称。",
                )
            return ToolExecutionResult(ok=False, data=res, summary=f"保存失败：{res.get('error')}")
        orch._pending_duplicate_teach_name = ""
        meta = res.get("path") or {}
        return ToolExecutionResult(
            ok=True,
            data=res,
            summary=f"已保存示教路径 `{meta.get('name')}` 至 `{res.get('file_path')}`（{meta.get('frame_count', 0)} 帧，{meta.get('duration_s', 0)}s）。",
        )

    def _list_teach_paths(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        teach = orch._ops.get("teach")
        if teach is None:
            return ToolExecutionResult(ok=False, data={"error": "teach_unavailable"}, summary="拖动示教服务未绑定")
        paths = teach.list_named_paths()
        paths_dir = str(teach.path_store.root_dir)
        return ToolExecutionResult(
            ok=True,
            data={"paths_dir": paths_dir, "paths": paths, "count": len(paths)},
            summary=f"固定目录 {paths_dir} 中共有 {len(paths)} 条已命名示教路径。",
        )

    def _propose_teach_path_replay(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        teach = orch._ops.get("teach")
        if teach is None:
            return ToolExecutionResult(ok=False, data={"error": "teach_unavailable"}, summary="拖动示教服务未绑定")
        query = str(args.get("path_name") or args.get("name") or "").strip()
        speed_scale = float(args.get("speed_scale") or 1.0)
        orch.clear_teach_approval()
        eff_mode = mode
        if orch.bridge.backend_name == "real" and eff_mode == ExecutionMode.SIM_RUN:
            eff_mode = ExecutionMode.REAL_DRY_RUN
        plan = teach.inspect_replay_plan(query, speed_scale=speed_scale)
        if not plan.get("ok"):
            err = plan.get("error")
            if plan.get("detail"):
                return ToolExecutionResult(ok=False, data=plan, summary=plan["detail"])
            cands = plan.get("candidates") or []
            if err == "ambiguous":
                names = [c["name"] if isinstance(c, dict) else str(c) for c in cands]
                return ToolExecutionResult(ok=False, data=plan, summary=f"匹配到多条示教路径：{', '.join(names)}，请明确指定名称。")
            return ToolExecutionResult(ok=False, data=plan, summary=f"未找到示教路径 '{query}'；现有路径：{cands}")
        if not plan["right_wall_ok"]:
            return ToolExecutionResult(ok=False, data=plan, summary=f"右侧边界预检未通过：{plan['right_wall_error']}")
        meta = plan["path"]
        card = self.build_teach_replay_card(plan, eff_mode)
        orch.register_teach_approval(card.card_id, plan, eff_mode)
        return ToolExecutionResult(
            ok=True,
            data=plan,
            card=card,
            summary=(
                f"已就绪示教路径 `{meta['name']}` 回放卡片（时长 {meta.get('duration_s', 0)}s，"
                f"起点偏差 {plan.get('start_delta_deg', 0)}°，右侧边界={'通过' if plan.get('right_wall_ok', True) else '拦截'}）。"
            ),
        )

    def _register_all(self) -> None:
        self._register(
            EmbodiedToolSpec(
                name="inspect_robot_state",
                label="读取机械臂实时状态",
                description="读取 6 轴关节角/角速度/实时力矩、GMO 外力估计、MOS 电机温度、TCP 位姿、J7 夹爪角度、双指触觉 ADC 与安全锁存状态。",
                risk_tier="L0_READ_ONLY",
                parameters={"type": "object", "properties": {}},
                handler=self._inspect_robot_state,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="inspect_calibration_and_dynamics",
                label="检查重力补偿与标定参数",
                description="检查 active profile 中的 mit_v15.gravity_ff_scale、gravity_payload_mass_kg、质心、HOME 位姿、夹爪行程、dynamics_latest.yaml 与标定新鲜度，并自动诊断下坠原因。",
                risk_tier="L0_READ_ONLY",
                parameters={"type": "object", "properties": {}},
                handler=self._inspect_calibration_and_dynamics,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="inspect_cameras_and_scene",
                label="检查相机与桌面场景",
                description="实时检测连接的 USB / Orbbec 相机真实型号、活动状态，以及 BeliefStore 中的桌面物体与障碍物信息。",
                risk_tier="L0_READ_ONLY",
                parameters={"type": "object", "properties": {}},
                handler=self._inspect_cameras_and_scene,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="inspect_recent_logs",
                label="检索 hub_log 运行日志",
                description="检索 hub_log/latest 下的结构化 events.jsonl 与 errors.log，定位近期报错、告警、超时或失败节点。",
                risk_tier="L0_READ_ONLY",
                parameters={
                    "type": "object",
                    "properties": {
                        "subsystem": {"type": "string", "description": "可选子系统过滤词，如 agent / llm_router / calibration / rt"},
                        "level": {"type": "string", "description": "可选日志级别: INFO / WARNING / ERROR"},
                        "limit": {"type": "integer", "description": "返回条数 (1~50，默认 20)"},
                    },
                },
                handler=self._inspect_recent_logs,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="inspect_skills_and_plugins",
                label="检索可用技能与插件",
                description="查询技能库 (SKILL.md + workflow.yaml) 与 PluginRegistry 已注册插件列表，生成任务图前务必先核对精确 plugin ID。",
                risk_tier="L0_READ_ONLY",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "可选关键词过滤（如 重力 / 抓取 / 追踪 / 标定）"}
                    },
                },
                handler=self._inspect_skills_and_plugins,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="run_hardware_diagnostics",
                label="执行硬件/电机只读诊断",
                description="执行系统硬件体检 (doctor)、CAN 总线电机扫描 (motor_scan) 或 7 轴电机自检 (motor_self_check)，纯只读不驱动运动。",
                risk_tier="L0_READ_ONLY",
                parameters={
                    "type": "object",
                    "properties": {
                        "kind": {
                            "type": "string",
                            "enum": ["doctor", "motor_scan", "motor_self_check"],
                            "description": "诊断类型",
                        }
                    },
                },
                handler=self._run_hardware_diagnostics,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="inspect_active_controllers",
                label="检查运行中控制器状态",
                description="检查 palm_follow_v14、mujoco_teleop_v15、自由拖动示教、WorldWatcher、MCAP 录制及任务图引擎实时状态。",
                risk_tier="L0_READ_ONLY",
                parameters={"type": "object", "properties": {}},
                handler=self._inspect_active_controllers,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="inspect_teach_and_mlops",
                label="查看示教轨迹与训练模型",
                description="查看已保存的拖动示教轨迹列表及 RL 策略检查点状态。",
                risk_tier="L0_READ_ONLY",
                parameters={"type": "object", "properties": {}},
                handler=self._inspect_teach_and_mlops,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="recall_memory",
                label="检索历史运行与触觉记忆",
                description="读取最近的任务图执行记录和双指触觉抓取力度记忆。",
                risk_tier="L0_READ_ONLY",
                parameters={
                    "type": "object",
                    "properties": {"limit": {"type": "integer", "description": "读取条数，默认 6"}},
                },
                handler=self._recall_memory,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="open_calibration_wizard",
                label="生成交互式标定/整定/测试卡片",
                description=(
                    "为用户弹出交互式向导或安全审批卡片：gravity_comp_test (手动拖拽重力补偿测试向导：开启后可用手自由移动多姿态松手验证不下坠，并实时 ±0.02 微调保存系数，默认首选)、"
                    "gravity_comp_auto_hover (5秒全自动定点悬停防下坠自测)、"
                    "gravity_friction (重新扫频辨识重力与摩擦系数)、"
                    "mit_autotune (MIT kp/kd整定)、home (HOME 位)、gripper (夹爪行程)、hand_eye (手眼标定)、tactile_zero (触觉归零)。"
                ),
                risk_tier="L3_CONTACT_OR_CALIB",
                parameters={
                    "type": "object",
                    "properties": {
                        "wizard_type": {
                            "type": "string",
                            "enum": ["gravity_friction", "gravity_comp_test", "gravity_comp_auto_hover", "mit_autotune", "home", "gripper", "hand_eye", "tactile_zero"],
                        },
                        "stage": {
                            "type": "string",
                            "description": "仅 hand_eye 可选: auto / confirm_camera / confirm_mode / calibrate。用户未同时指定相机和模式时留空或传 auto，先确认相机型号再确认眼在手上/手外。",
                        },
                        "mode": {"type": "string", "description": "仅 hand_eye 当用户明确指定时传入: eye_in_hand 或 eye_to_hand"},
                        "cam_id": {"type": "string", "description": "仅 hand_eye 当用户明确指定相机时传入: wrist_rgbd / front_rgb / side_rgb"},
                        "workflow_mode": {"type": "string", "description": "仅 hand_eye 可选: manual 或 auto"},
                        "marker_size_mm": {"type": "number", "description": "仅 hand_eye 可选: ArUco 标定板边长 (mm)，默认 50"},
                        "reason": {"type": "string", "description": "简短说明为什么建议此标定"},
                    },
                    "required": ["wizard_type"],
                },
                handler=self._open_calibration_wizard,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="propose_skill_execution",
                label="生成技能审批任务图",
                description="从技能库加载指定技能工作流，应用参数覆盖后生成带安全审批卡片的 HybridTaskGraph（需用户确认后执行）。",
                risk_tier="L2_REAL_MOTION",
                parameters={
                    "type": "object",
                    "properties": {
                        "skill_name": {"type": "string", "description": "精确技能名（如 auto_gravity_friction_calib, palm_vision_tracking, pick_and_place_tactile）"},
                        "param_overrides": {"type": "object", "description": "可选节点参数覆盖"},
                        "execution_mode": {"type": "string", "enum": ["SIM_RUN", "REAL_DRY_RUN", "REAL_STEP", "REAL_AUTO"]},
                        "reason": {"type": "string", "description": "执行目的说明"},
                    },
                    "required": ["skill_name"],
                },
                handler=self._propose_skill_execution,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="propose_custom_task_graph",
                label="编排自定义多步任务图（待审批）",
                description="使用 PluginRegistry 中真实存在的 plugin ID 编排多步机械臂任务图并生成审批卡片。",
                risk_tier="L2_REAL_MOTION",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "reason": {"type": "string"},
                        "nodes": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": {"type": "string"},
                                    "kind": {"type": "string", "enum": ["action", "pipeline_stage"]},
                                    "plugin": {"type": "string"},
                                    "params": {"type": "object"},
                                },
                                "required": ["id", "plugin"],
                            },
                        },
                    },
                    "required": ["name", "nodes"],
                },
                handler=self._propose_custom_task_graph,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="control_subsystem",
                label="控制子系统或生成运动审批",
                description="安全非运动动作（暂停/停止追踪、退出数字孪生、MCAP 录包、CBF 避障开关、世界监听开关）直接执行；涉及驱动机械臂或夹爪（palm_v14_start, twin_v15_open, gripper_set, move_ready, delta_jog）生成安全审批卡片。",
                risk_tier="L2_REAL_MOTION",
                parameters={
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": [
                                "palm_v14_start",
                                "palm_v14_pause",
                                "palm_v14_resume",
                                "palm_v14_stop",
                                "twin_v15_open",
                                "twin_v15_stop",
                                "tcp_pivot_open",
                                "tcp_pivot_orbit",
                                "teleop_stop",
                                "mcap_start",
                                "mcap_stop",
                                "cbf_enable",
                                "cbf_disable",
                                "world_watcher_on",
                                "world_watcher_off",
                                "gripper_set",
                                "move_ready",
                                "delta_jog",
                                "gravity_comp_exit",
                            ],
                        },
                        "params": {"type": "object"},
                    },
                    "required": ["action"],
                },
                handler=self._control_subsystem,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="open_visual_grasp_wizard",
                label="打开视觉抓取控制台卡片",
                description=(
                    "弹出智能视觉抓取交互卡片（VisualGraspCard）并自动展开右侧「五联监控」。"
                    "支持用户自由拖动设定与记忆默认观测位姿：首次未记录位姿时引导自由拖动并记录；"
                    "已有默认位姿时询问用户沿用默认位姿或重新拖动设定新位姿；当用户已明确指定沿用默认或重设位姿时传入 pose_choice。"
                ),
                risk_tier="L2_REAL_MOTION",
                parameters={
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "description": "可选目标物体名称或 SoM 编号（如 cup, bottle, #1）"},
                        "algorithm": {"type": "string", "enum": ["obb", "graspnet", "anygrasp"], "description": "抓取算法"},
                        "use_sidecup": {"type": "boolean", "description": "是否为直立杯/瓶启用 SideCup 斜侧抱抓"},
                        "conf_threshold": {"type": "number", "description": "视觉识别置信度阈值 (0.05~0.95)"},
                        "action_mode": {"type": "string", "enum": ["pick_only", "pick_and_place"]},
                        "destination": {"type": "string", "description": "仅 pick_and_place 时放置目标（如 box / tray）"},
                        "motion_speed": {"type": "string", "enum": ["slow", "standard", "fast", "turbo"], "description": "抓取运动速度档位：轻柔/标准/高效/敏捷"},
                        "pose_choice": {
                            "type": "string",
                            "enum": ["ask", "use_default", "teach_new"],
                            "description": "ask=仅打开控制台按状态询问用户(默认); use_default=明确沿用默认观测位姿并识别; teach_new=立即开启自由拖动设定新位姿",
                        },
                        "auto_home_detect": {"type": "boolean", "description": "兼容参数：等效于 pose_choice='use_default'"},
                    },
                },
                handler=self._open_visual_grasp_wizard,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="manage_visual_grasp_pose",
                label="管理视觉抓取观测位姿（拖动/锁定记录/沿用默认）",
                description=(
                    "控制视觉抓取的重力补偿自由拖动示教、默认观测位姿记忆与直接执行抓取："
                    "enter_drag 仅在未设定位姿或用户明确要求重设/拖动时开启自由拖动；"
                    "record_and_detect 退出拖动锁紧关节、保存为默认观测位姿并自动识别规划；"
                    "cancel_drag 退出拖动且不覆盖默认位姿；use_default_and_detect 移至已保存默认观测位姿并识别规划；"
                    "execute_grasp 在已有默认观测位姿时直接执行视觉抓取（当用户说“开始抓取 / 抓取<物体>”时调用此动作，绝不误用 enter_drag）；"
                    "move_to_observe 仅移至默认观测位姿；clear_pose 清空已记忆位姿。"
                ),
                risk_tier="L2_REAL_MOTION",
                parameters={
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": [
                                "enter_drag",
                                "record_and_detect",
                                "cancel_drag",
                                "use_default_and_detect",
                                "execute_grasp",
                                "move_to_observe",
                                "clear_pose",
                            ],
                        },
                        "target": {"type": "string", "description": "可选目标物体名称或 SoM 编号"},
                        "destination": {"type": "string", "description": "可选放置目标（如 box / tray）"},
                        "motion_speed": {"type": "string", "enum": ["slow", "standard", "fast", "turbo"], "description": "可选运动速度档位"},
                    },
                    "required": ["action"],
                },
                handler=self._manage_visual_grasp_pose,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="configure_visual_grasp",
                label="调整视觉抓取参数（阈值/类别/算法）",
                description=(
                    "实时修改并持久化保存视觉识别与抓取参数，同时同步到界面卡片与五联监控。"
                    "当用户用中文描述要添加/修改的检测物体类别时，请自动翻译为 YOLOE 友好的简洁英文小写词（如 水杯->cup, 充电宝->power bank, 可乐罐->can）。"
                ),
                risk_tier="L0_READ_ONLY",
                parameters={
                    "type": "object",
                    "properties": {
                        "conf_threshold": {"type": "number", "description": "检测置信度阈值 (0.05~0.95)"},
                        "iou_threshold": {"type": "number", "description": "NMS IoU 阈值 (0.10~0.95)"},
                        "classes": {"type": "array", "items": {"type": "string"}, "description": "完整替换 YOLOE 检测类别列表（英文小写）"},
                        "add_classes": {"type": "array", "items": {"type": "string"}, "description": "追加的物体类别（请转为英文小写）"},
                        "remove_classes": {"type": "array", "items": {"type": "string"}, "description": "要移除的物体类别"},
                        "rename_class": {"type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"}}},
                        "reset_classes": {"type": "boolean", "description": "恢复默认 18 个桌面物体类别"},
                        "grasp_algorithm": {"type": "string", "enum": ["obb", "graspnet", "anygrasp"]},
                        "use_sidecup": {"type": "boolean"},
                        "action_mode": {"type": "string", "enum": ["pick_only", "pick_and_place"]},
                        "selected_target": {"type": "string"},
                        "destination": {"type": "string"},
                        "motion_speed": {"type": "string", "enum": ["slow", "standard", "fast", "turbo"], "description": "运动速度档位 (slow=轻柔, standard=标准, fast=高效, turbo=敏捷)"},
                        "trigger_redetect": {"type": "boolean", "description": "是否立即刷新识别与抓姿（默认 true）"},
                    },
                },
                handler=self._configure_visual_grasp,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="rehearse_visual_grasp_in_twin",
                label="在 3D 数字孪生中预演视觉抓取全流程",
                description=(
                    "零真机风险地在 3D 数字孪生中生成完整的抓放影子臂轨迹（预抓→抓取→闭合→抬起→搬运→放置→回观测位），"
                    "并完成 IK 误差、关节限位余量、桌面与障碍物净空体检，同时弹出右侧「3D 数字孪生」进行可视化回放与点选切换抓姿。"
                ),
                risk_tier="L0_READ_ONLY",
                parameters={
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "description": "抓取目标名称或 SoM 编号"},
                        "destination": {"type": "string", "description": "放置目标名称（如 box / tray）"},
                        "mode": {"type": "string", "enum": ["pick_only", "pick_and_place"]},
                        "algorithm": {"type": "string", "enum": ["obb", "graspnet", "anygrasp"]},
                        "motion_speed": {"type": "string", "enum": ["slow", "standard", "fast", "turbo"]},
                        "grasp_id": {"type": "string", "description": "指定抓姿 ID"},
                        "redetect": {"type": "boolean", "description": "是否先重新识别桌面"},
                    },
                },
                handler=self._rehearse_visual_grasp_in_twin,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="start_drag_teach_session",
                label="开启交互式拖动示教会话",
                description="在 HOLD_GRAVITY 锁死待命状态下开启拖动示教会话并弹出 TeachPathCard（按 Space 开始拖动/暂停锁死，按 G 开合夹爪，按 Enter 结束并命名保存）。",
                risk_tier="L2_REAL_MOTION",
                parameters={"type": "object", "properties": {}},
                handler=self._start_drag_teach_session,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="save_drag_teach_path",
                label="命名保存刚结束的示教路径",
                description="将处于 naming 状态的拖动示教草稿以自定义名称保存到固定文件夹 teach_paths/ 中；重名时返回冲突提示。",
                risk_tier="L0_READ_ONLY",
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "用户指定的路径名称（支持中英文）"},
                        "overwrite": {"type": "boolean", "description": "若同名路径已存在是否覆盖，默认 false"},
                        "description": {"type": "string", "description": "可选路径备注"},
                    },
                    "required": ["name"],
                },
                handler=self._save_drag_teach_path,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="list_teach_paths",
                label="列出已命名示教路径",
                description="查看固定存储文件夹 teach_paths/ 中的所有已命名拖动示教路径及元信息。",
                risk_tier="L0_READ_ONLY",
                parameters={"type": "object", "properties": {}},
                handler=self._list_teach_paths,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="propose_teach_path_replay",
                label="预检并弹出示教路径回放卡片",
                description="按名称精确或模糊匹配已保存的示教路径，预检起点偏差与右侧 340mm 边界后生成 TeachPathCard 回放审批卡片（支持速度倍率、3D 影子预演与批准运行）。",
                risk_tier="L2_REAL_MOTION",
                parameters={
                    "type": "object",
                    "properties": {
                        "path_name": {"type": "string", "description": "示教路径名称或关键词"},
                        "speed_scale": {"type": "number", "description": "速度倍率（0.25~1.5，默认 1.0）"},
                        "execution_mode": {"type": "string", "enum": ["SIM_RUN", "REAL_DRY_RUN", "REAL_STEP", "REAL_AUTO"]},
                    },
                    "required": ["path_name"],
                },
                handler=self._propose_teach_path_replay,
            )
        )
