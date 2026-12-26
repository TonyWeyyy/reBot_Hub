"""Unified Embodied Tool Registry (9 L0 Read-Only Diagnostic Tools + 4 Safety-Gated Action Tools)."""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import yaml
from rebot_contracts import (
    ExecutionMode,
    HybridTaskGraphSpec,
    RiskTier,
    TaskNodeSpec,
    UICardSchema,
    get_assets_root,
    get_hub_root,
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
    """Legacy hook retained for skill expansion validation; right-wall gate is disabled."""
    check_graph = graph
    if hasattr(orchestrator, "engine") and hasattr(orchestrator.engine, "expand_graph"):
        try:
            check_graph, _ = orchestrator.engine.expand_graph(graph)
        except Exception as exc:
            return True, f"技能积木展开失败：{exc}"
    return False, ""


def handover_target(instruction, fallback=""):
    text = instruction.strip().lower()
    numbered = re.search(r"#\d+", text)
    if numbered:
        return numbered.group()
    match = re.search(r"(?:把|将|帮我拿|帮我取|给我拿)\s*(?:桌(?:面|子)?上(?:的)?)?\s*(.+?)\s*(?:拿过来|送过来|递给我|交给我|拿给我|$)", text)
    name = (match.group(1) if match else fallback).strip(" ，。,.")
    return {"玩具":"toy", "水杯":"cup", "杯子":"cup", "蓝杯":"blue_cup", "瓶子":"bottle", "方块":"block"}.get(name,name)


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
    category: str = "robot"
    allowed_modes: frozenset[str] = field(default_factory=lambda: frozenset({"operate"}))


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
            if "operate" in sp.allowed_modes
        ]

    def get_tools_schema_for_mode(
        self,
        mode: str,
        *,
        allow_web: bool = False,
        allow_local_code: bool = True,
    ) -> list[dict[str, Any]]:
        """Return strictly scoped OpenAI-compatible tools for the requested assistant mode."""
        out: list[dict[str, Any]] = []
        for sp in self._specs.values():
            if mode not in sp.allowed_modes:
                continue
            if mode in ("help", "diagnose", "research") and sp.risk_tier != "L0_READ_ONLY":
                continue
            if sp.category == "web_research" and not allow_web:
                continue
            if sp.name in ("search_hub_knowledge", "read_project_file") and not allow_local_code:
                continue
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": sp.name,
                        "description": f"[{sp.risk_tier}] {sp.description}",
                        "parameters": sp.parameters,
                    },
                }
            )
        return out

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
        if self.orchestrator.bridge.backend_name == "real" and name in {
            "control_subsystem", "open_gripper", "manage_visual_grasp_pose", "start_drag_teach_session",
            "save_drag_teach_path",
        }:
            return ToolExecutionResult(ok=False, data={"error": "local_confirmation_required"},
                                       summary="请在工作站提交并确认此操作")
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
        joint_frame = orch.bridge.read_joint_state()
        tactile_frame = orch.bridge.read_tactile()
        js = joint_frame or orch.belief.joint_state
        tac = tactile_frame or orch.belief.tactile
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
        now = time.monotonic_ns()
        real = orch.bridge.backend_name == "real"
        if real:
            age = (now - joint_frame.monotonic_ns) / 1e6 if joint_frame else None
            data["joint_age_ms"] = age
            if not sf.rt_connected or not sf.can_feedback_fresh or age is None or not 0 <= age <= 300:
                for key in ("q_act_deg", "dq_act_rad_s", "tau_act_nm", "tau_ext_gmo_nm", "t_mos_c",
                            "max_mos_temp_c", "tcp_pos_m", "gripper_deg"):
                    data[key] = None
            if not sf.rt_connected:
                for key in ("active_mode", "motors_enabled", "estop_latched", "watchdog_tripped", "m6_fault_latched"):
                    data[key] = None
            if (not tactile_frame or not tactile_frame.sensor_ok or
                    not 0 <= now - tactile_frame.monotonic_ns <= 300_000_000):
                data["tactile"] = {"sensor_ok": False, "total_force_adc": None,
                                   "left_force_adc": None, "right_force_adc": None, "peak_cell_adc": None}
        grip = "未知" if data["gripper_deg"] is None else f"{js.gripper_deg:.1f}°"
        temperature = "未知" if data["max_mos_temp_c"] is None else f"{data['max_mos_temp_c']}°C"
        enabled = "未知" if data["motors_enabled"] is None else str(data["motors_enabled"])
        return ToolExecutionResult(
            ok=True,
            data=data,
            summary=f"模式={data['active_mode'] or '未知'}, 使能={enabled}, 夹爪={grip}, 最高MOS={temperature}",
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
        from rebot_contracts.grippers import skill_available
        for s in self.orchestrator.skill_loader.list_skills():
            if not skill_available(self.orchestrator.profile,s.name):
                continue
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
                    "gripper_confirm_current",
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
                        "但与当前装配/相机尚未绑定，真机手掌追踪与视觉抓取无法直接复用，请重新采集 8 组不同姿态并求解绑定。\n"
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
                else "请保持外部相机固定，**把标记板刚性固定到机械臂末端**，使标记始终朝向相机。"
            )
            det_reply = (
                f"### 摄像头手眼标定向导（`{he_cam}` · `{he_model}` · `{'眼在手外 (ETH)' if he_mode == 'eye_to_hand' else '眼在手上 (EIH)'}`）\n"
                f"{reuse_notice}"
                f"{gravity_notice}"
                f"- **右侧面板**：已自动弹出实时相机标注画面（`{shared_dir}`）。\n\n"
                "**操作步骤（3 步）**：\n"
                f"1. **放好标定板并确认绿框**：{board_place_guide}核对卡片内的标定板边长（默认 `50 mm` · `DICT_4X4_50`），在右侧实时画面中确认出现绿色 ArUco 框与 3D 坐标轴。\n"
                "2. **选择自动或手动采集**：\n"
                "   - **自动标定**：外置 USB 相机先在标定中心使用棋盘格标定或导入内参。切换「自动多视角」→「开启自由拖动」→将同一标记移到画面中心→「记录初始位置」。松手后点击「3D 预演」，确认路径和净空，批准后自动采集 8 组并返回起点；\n"
                "   - **手动拖拽**：切换「手动重力拖动」，点击 **「开启重力补偿自由拖动」**，用手摆 6–8 个不同角度并依次点击 **「采集当前样本」**（或按空格键 `Space`）。\n"
                "3. **解算评判与共享生效**：点击 **「求解并评判标定」**，系统会从位置/旋转误差、姿态跨度、离群点 6 个维度评级；「优秀 / 良好 / 合格」自动写入共享目录供所有项目复用。"
            )
            card_fields = [
                {"name": "相机 / 型号", "value": f"{he_cam} ({he_model})"},
                {"name": "模式", "value": he_mode},
                {"name": "标定方式", "value": wf_mode},
                {"name": "标定板参数", "value": f"DICT_4X4_50 · {marker_mm:.0f} mm"},
                {"name": "当前已采 / 有效样本", "value": f"{cnt} / {valid_cnt} (建议 8 组不同高度和倾角)"},
                {"name": "自由拖动", "value": "ON · 纯重力补偿" if drag_on else "OFF"},
                {"name": "共享库状态", "value": shared_badge},
            ]
            if grav_stale:
                card_fields.append({"name": "重力门禁", "value": "待复核（暂禁拖动/自动运动）"})
            card = UICardSchema(
                card_id=f"wizard_he_{uuid.uuid4().hex[:6]}",
                card_type="CalibrationWizardCard",
                title=f"摄像头手眼标定分步向导 ({he_cam} · {he_model})",
                summary=reason or "眼在手外请固定相机和末端标记。自动模式请先拖动记录初始位置，再预演并批准。",
                risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                fields=card_fields,
                actions=[
                    "handeye_enter_free_teach",
                    "handeye_record_anchor",
                    "handeye_preview",
                    "handeye_start_auto",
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

        if wtype == "tactile_zero":
            card = UICardSchema(
                card_id=f"tactile_calib_{uuid.uuid4().hex[:6]}",
                card_type="TactileCalibCard",
                title="7 步渐进式触觉标定与左右指核验",
                summary="步骤 1-3 为核心必做（空载归零、左指尖、右指尖）；步骤 4-7 为带图文教程的进阶可选向导（增益配平 / 3锚点L1-L6 / N力曲线 / 2D滑移验证，可随时跳过）。已联动右侧「标定与调参」面板。",
                risk_tier=RiskTier.L1_SIM_OR_FILTER,
                fields=[{"name": "wizard_type", "value": "tactile_zero"}],
                actions=[],
            )
            return ToolExecutionResult(
                ok=True,
                data={
                    "wizard_type": "tactile_zero",
                    "open_panel": "calib",
                    "calib_focus": "tactile",
                    "deterministic_reply": (
                        "已打开 **SEN0705 7 步触觉标定与核验向导**，并自动切换至右侧 **「标定与调参」** 面板。\n"
                        "请确保夹爪空载无遮挡，按顺序完成：\n"
                        "1. **空载归零与噪声底检（必做）**\n"
                        "2. **轻按左指尖核验（必做）**\n"
                        "3. **轻按右指尖核验（必做）**\n"
                        "4–7. **左右增益配平 / 3 锚点 L1–L6 / ADC↔N 曲线 / 2D 滑移验证（可选交互向导）**"
                    ),
                },
                summary="已打开 SEN0705 7 步触觉标定与左右指核验向导",
                card=card,
            )

        # Graph-based automatic calibrations & verification tests
        skill_map = {
            "gravity_friction": ("auto_gravity_friction_calib", "自动重力补偿与双向摩擦辨识", RiskTier.L3_CONTACT_OR_CALIB),
            "gravity_comp_auto_hover": ("gravity_comp_test", "全自动重力补偿悬停防下坠自测", RiskTier.L3_CONTACT_OR_CALIB),
            "mit_autotune": ("calibrate_and_autotune", "工作站体检与 MIT kp/kd 自动整定", RiskTier.L3_CONTACT_OR_CALIB),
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
        from rebot_contracts.grippers import skill_available
        skills = {s.name: s for s in orch.skill_loader.list_skills() if skill_available(orch.profile,s.name)}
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
            actions = ["open_calibration", "approve_run_sim", "cancel"]
            fields.append({"name": "技能校验", "value": wall_reason})
            card_summary += f"\n⚠️ 技能校验未通过：{wall_reason}"
            res_summary += f"（技能校验未通过：{wall_reason}）"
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
            actions = ["open_calibration", "approve_run_sim", "cancel"]
            fields.append({"name": "技能校验", "value": wall_reason})
            card_summary += f"\n⚠️ 技能校验未通过：{wall_reason}"
            res_summary += f"（技能校验未通过：{wall_reason}）"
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
            return ToolExecutionResult(ok=False, data=plan, summary=f"回放路径预检未通过：{plan['right_wall_error']}")
        meta = plan["path"]
        card = self.build_teach_replay_card(plan, eff_mode)
        orch.register_teach_approval(card.card_id, plan, eff_mode)
        return ToolExecutionResult(
            ok=True,
            data=plan,
            card=card,
            summary=(
                f"已就绪示教路径 `{meta['name']}` 回放卡片（时长 {meta.get('duration_s', 0)}s，"
                f"起点偏差 {plan.get('start_delta_deg', 0)}°，路径预检={'通过' if plan.get('right_wall_ok', True) else '拦截'}）。"
            ),
        )

    def _hub_info(self, args, mode):
        from .knowledge import GUIDES,guide,topic
        query = str(args.get("query",""))
        result = {"hardware":self.orchestrator.assistant.hardware(),
                  "guide":topic(query) if query else [guide(r)["title"] for r in GUIDES]}
        return ToolExecutionResult(ok=True, data=result, summary="已核对当前装配和功能目录")

    def _register_all(self) -> None:
        self._register(EmbodiedToolSpec("inspect_hub","查询 Hub 功能和硬件",
            "查询界面入口、操作方法、夹爪能力、已应用装配和 CAD 附件","L0_READ_ONLY",
            {"type":"object","properties":{"query":{"type":"string"}}},self._hub_info))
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
                name="update_visual_grasp_params",
                label="更新视觉抓取常用参数",
                description="通过自然语言动态调整工作空间半径、抓/放 XYZ 补偿(m)、指尖下探深度偏置(m)、桌面净空间隙(m)、力度档位(auto/L1..L6)、下一次 AUTO 目标力（300–12500 ADC）、视觉先验、重力前馈与 CBF 避障开关。",
                risk_tier="L1_SIM_OR_FILTER",
                parameters={
                    "type": "object",
                    "properties": {
                        "workspace_max_radius_m": {"type": "number"},
                        "grasp_xyz_offset_m": {"type": "array", "items": {"type": "number"}},
                        "cup_grasp_xyz_offset_m": {"type": "array", "items": {"type": "number"}},
                        "cup_radial_bias_m": {"type": "number"},
                        "place_xyz_offset_m": {"type": "array", "items": {"type": "number"}},
                        "grasp_depth_bias_m": {"type": "number"},
                        "table_clearance_m": {"type": "number"},
                        "force_tier": {"type": "string"},
                        "stepless_target_force_adc": {"type":"number","minimum":300,"maximum":12500},
                        "vlm_prior_enabled": {"type":"boolean"},
                        "gravity_feedforward_enabled": {"type":"boolean"},
                        "cbf_enabled": {"type": "boolean"},
                        "reset_cup_params": {"type": "boolean"},
                    },
                },
                handler=lambda args, _m: ToolExecutionResult(
                    ok=True,
                    summary="已更新视觉抓取参数，手动目标力仅供下一次 AUTO 抓取使用。" if (self.vision_grasp_config is not None and self.vision_grasp_config.update({k: v for k, v in args.items() if v is not None})) else "视觉抓取参数已接收。",
                    data=self.vision_grasp_config.snapshot() if self.vision_grasp_config is not None else dict(args),
                ),
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="open_gripper",
                label="打开夹爪",
                description="立即将夹爪安全打开至标定最大开度。",
                risk_tier="L2_REAL_MOTION",
                parameters={"type": "object", "properties": {}},
                handler=lambda _a, _m: ToolExecutionResult(
                    ok=True,
                    summary=(
                        "已打开夹爪。"
                        if (
                            (hasattr(self.bridge, "set_gripper_direct") and (self.bridge.set_gripper_direct(self.profile.primary_robot().end_effector.open_deg) or True))
                            or (
                                self.bridge.stream_joint_trajectory(
                                    [list((self.bridge.read_joint_state() or self.belief.joint_state).q_act_rad)] * 2,
                                    gripper_deg=float(self.profile.primary_robot().end_effector.open_deg),
                                    holder="agent_open_gripper",
                                    dry_run=False,
                                )
                                or True
                            )
                        )
                        else "已发送开爪请求。"
                    ),
                ),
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
                description="按名称精确或模糊匹配已保存的示教路径，预检起点偏差、关节限位和自碰撞后生成 TeachPathCard 回放审批卡片（支持速度倍率、3D 影子预演与批准运行）。",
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
        # ── 8 New Assistant Tool Groups (strictly read-only outside develop/operate) ──
        _readonly_modes = frozenset({"help", "diagnose", "research", "operate"})
        _diag_read_modes = frozenset({"help", "diagnose", "research"})
        # Register new shared read-only log analysis & trace tools
        self._register(
            EmbodiedToolSpec(
                name="analyze_runtime_logs",
                label="智能分析运行日志",
                description="使用共享只读诊断引擎分析 hub_log 运行记录，回答标定失败、抓空、停止、控制超时、跨运行重复故障、6D 卡顿原因与参数修改前后对比。",
                risk_tier="L0_READ_ONLY",
                category="diagnostics",
                allowed_modes=_diag_read_modes,
                parameters={
                    "type": "object",
                    "properties": {"question": {"type": "string", "description": "要诊断的自然语言问题"}},
                    "required": ["question"],
                },
                handler=self._analyze_runtime_logs,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="trace_operation_logs",
                label="追踪单次操作全链路",
                description="按操作编号（如 OP-0001）、trace_id 或 run_id 串联检索 Gateway、审批、任务图、插件、RT 与故障现场。",
                risk_tier="L0_READ_ONLY",
                category="diagnostics",
                allowed_modes=_diag_read_modes,
                parameters={
                    "type": "object",
                    "properties": {
                        "trace_id": {"type": "string", "description": "op_id / trace_id / run_id"},
                        "session": {"type": "string", "description": "会话 ID 或 latest"},
                    },
                    "required": ["trace_id"],
                },
                handler=self._trace_operation_logs,
            )
        )
        for existing_ro in (
            "inspect_robot_state",
            "inspect_calibration_and_dynamics",
            "inspect_recent_logs",
            "inspect_skills_and_plugins",
        ):
            if existing_ro in self._specs:
                old = self._specs[existing_ro]
                if old.risk_tier == "L0_READ_ONLY":
                    self._specs[existing_ro] = EmbodiedToolSpec(
                        name=old.name,
                        label=old.label,
                        description=old.description,
                        risk_tier=old.risk_tier,
                        parameters=old.parameters,
                        handler=old.handler,
                        category="diagnostics",
                        allowed_modes=_readonly_modes,
                    )
        # Group 1: Hub feature catalog
        self._register(
            EmbodiedToolSpec(
                name="query_hub_features",
                label="查询 Hub 功能目录",
                description="检索 ReBot Hub 界面功能、入口、操作步骤、参数单位、硬件要求、限制及关联源码文件。",
                risk_tier="L0_READ_ONLY",
                category="features",
                allowed_modes=_diag_read_modes,
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "功能关键词或问题"},
                        "panel": {"type": "string", "description": "可选页面 ID（urdf/calib/monitor/twin/skills/graph/motors/mlrl/mcap）"},
                    },
                    "required": ["query"],
                },
                handler=self._query_hub_features,
            )
        )
        # Group 2: Project knowledge & safe file reader
        self._register(
            EmbodiedToolSpec(
                name="search_hub_knowledge",
                label="检索项目文档与源码",
                description="在本地 SQLite FTS5 知识库中检索文档、前后端源码、API 路由、配置、技能及测试。",
                risk_tier="L0_READ_ONLY",
                category="knowledge",
                allowed_modes=_diag_read_modes,
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "关键词、函数名、类名或路由名"},
                        "path_prefix": {"type": "string", "description": "可选路径前缀，如 apps/web/src、packages/、docs/"},
                        "limit": {"type": "integer", "description": "返回片段数（1~10，默认 5）"},
                    },
                    "required": ["query"],
                },
                handler=self._search_hub_knowledge,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="read_project_file",
                label="只读查看项目源码文件",
                description="安全只读读取仓库内指定文本文件的片段（最多 120 行），核实实际实现与文档是否一致。",
                risk_tier="L0_READ_ONLY",
                category="knowledge",
                allowed_modes=_diag_read_modes,
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "相对仓库根目录的路径，如 packages/rebot_contracts/src/rebot_contracts/grippers.py"},
                        "start_line": {"type": "integer", "description": "起始行号（1-based，默认 1）"},
                        "line_count": {"type": "integer", "description": "读取行数（默认 80，最大 120）"},
                    },
                    "required": ["path"],
                },
                handler=self._read_project_file,
            )
        )
        # Group 3: Hardware workbench inspection
        self._register(
            EmbodiedToolSpec(
                name="inspect_hardware_workbench",
                label="检查当前硬件装配与兼容能力",
                description="读取当前已生效的夹爪、相机、支架、触觉能力、自定义 CAD 附件、标定新鲜度，以及可选 24 组合与档案摘要。",
                risk_tier="L0_READ_ONLY",
                category="hardware",
                allowed_modes=_readonly_modes,
                parameters={
                    "type": "object",
                    "properties": {
                        "include_combinations": {"type": "boolean", "description": "是否返回 24 组合统计摘要"},
                        "include_profiles": {"type": "boolean", "description": "是否列出可用硬件档案"},
                    },
                },
                handler=self._inspect_hardware_workbench,
            )
        )
        # Group 4: Runtime anomaly diagnostics
        self._register(
            EmbodiedToolSpec(
                name="diagnose_runtime_anomalies",
                label="关联诊断运行异常",
                description="关联汇总当前安全锁存、装配哈希、过期标定项与近期 ERROR 日志，辅助定位重力补偿、传感器或通信故障。",
                risk_tier="L0_READ_ONLY",
                category="diagnostics",
                allowed_modes=frozenset({"help", "diagnose", "research"}),
                parameters={
                    "type": "object",
                    "properties": {
                        "focus": {"type": "string", "description": "可选诊断主题，如 gravity / tactile / can / camera"},
                    },
                },
                handler=self._diagnose_runtime_anomalies,
            )
        )
        # Group 5: UI navigation
        self._register(
            EmbodiedToolSpec(
                name="navigate_hub_panel",
                label="定位 Hub 功能页面",
                description="生成可点击的界面跳转目标（只读 UI 导航，绝不触发任何机械臂运动）。",
                risk_tier="L0_READ_ONLY",
                category="navigation",
                allowed_modes=_diag_read_modes,
                parameters={
                    "type": "object",
                    "properties": {
                        "panel": {"type": "string", "enum": ["monitor", "twin", "skills", "graph", "urdf", "motors", "calib", "mlrl", "mcap"]},
                        "topic": {"type": "string", "description": "可选功能标识"},
                        "title": {"type": "string", "description": "按钮显示标题"},
                    },
                    "required": ["panel"],
                },
                handler=self._navigate_hub_panel,
            )
        )
        # Group 6: Authorized web research (only exposed when allow_web=True)
        self._register(
            EmbodiedToolSpec(
                name="search_public_web",
                label="搜索公开技术资料",
                description="仅在本次任务已授权联网时可用：检索公开技术资料、arXiv 论文与 GitHub 开源项目。",
                risk_tier="L0_READ_ONLY",
                category="web_research",
                allowed_modes=_diag_read_modes,
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "检索关键词"},
                        "sources": {"type": "array", "items": {"type": "string"}, "description": "可选指定源：arxiv / github / web"},
                    },
                    "required": ["query"],
                },
                handler=self._search_public_web,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="fetch_public_doc",
                label="读取公开 HTTPS 文档",
                description="仅在本次任务已授权联网时可用：安全读取指定公开 HTTPS 页面摘要。",
                risk_tier="L0_READ_ONLY",
                category="web_research",
                allowed_modes=_diag_read_modes,
                parameters={
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "公开 HTTPS URL"},
                    },
                    "required": ["url"],
                },
                handler=self._fetch_public_doc,
            )
        )
        # Group 7: Isolated development workspace (start only in develop mode)
        self._register(
            EmbodiedToolSpec(
                name="inspect_dev_jobs",
                label="查询隔离开发任务列表",
                description="只读查询持久化隔离开发任务的状态、检查结果和代码变更摘要。",
                risk_tier="L0_READ_ONLY",
                category="dev_workspace",
                allowed_modes=frozenset({"help", "diagnose", "research", "develop"}),
                parameters={
                    "type": "object",
                    "properties": {
                        "job_id": {"type": "string", "description": "可选指定任务 ID"},
                    },
                },
                handler=self._inspect_dev_jobs,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="start_isolated_dev_job",
                label="创建隔离开发任务",
                description="在 Bubblewrap 隔离快照中启动开发任务（仅限 develop 模式，禁止直接改写宿主仓库）。",
                risk_tier="L0_READ_ONLY",
                category="dev_workspace",
                allowed_modes=frozenset({"develop"}),
                parameters={
                    "type": "object",
                    "properties": {
                        "goal": {"type": "string", "description": "开发目标说明"},
                    },
                    "required": ["goal"],
                },
                handler=self._start_isolated_dev_job,
            )
        )
        # Group 8: Read-only code review
        self._register(
            EmbodiedToolSpec(
                name="inspect_dev_job_review",
                label="审查隔离开发差异报告",
                description="只读获取指定隔离开发任务的 diff 摘要、风险文件、依赖变化和测试结果（不会执行合入）。",
                risk_tier="L0_READ_ONLY",
                category="code_review",
                allowed_modes=frozenset({"help", "diagnose", "research", "develop"}),
                parameters={
                    "type": "object",
                    "properties": {
                        "job_id": {"type": "string", "description": "隔离开发任务 ID"},
                    },
                    "required": ["job_id"],
                },
                handler=self._inspect_dev_job_review,
            )
        )
        # Group 9: Overhauled Skill Wizards & Dual-Layer Building-Block Composition
        self._register(
            EmbodiedToolSpec(
                name="open_sorting_console",
                label="打开多物分类收纳控制台",
                description="独立的桌面多物体分类收纳（SortingCard）控制台，与单物视觉抓取完全分离。支持视觉容器/拖动示教区、自然语言规则、计划预览和批量执行。",
                risk_tier="L2_REAL_MOTION",
                category="robot",
                parameters={
                    "type": "object",
                    "properties": {
                        "nl_rules": {"type": "string", "description": "可选自然语言分拣规则，如'红方块放左边，玻璃杯放右侧托盘'"},
                        "rule_mode": {"type": "string", "enum": ["auto_smart", "by_category", "by_color", "by_fragility", "custom"]},
                    },
                },
                handler=self._open_sorting_console,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="open_force_skill_wizard",
                label="打开力控柔顺技能向导",
                description="为防碰撞巡检(patrol)、恒力擦拭(wipe)、接触柔顺轻放(place)、人机柔顺递物(handover)生成交互式 ForceControlCard，支持拖动示教点位与实时 GMO 外力矩监控。",
                risk_tier="L3_CONTACT_OR_CALIB",
                category="robot",
                parameters={
                    "type": "object",
                    "properties": {
                        "skill_type": {"type": "string", "enum": ["patrol", "wipe", "place", "handover"]},
                        "target_object": {"type":"string"},
                        "instruction": {"type":"string"},
                        "handover_mode": {"enum":["fixed","palm"]},
                        "force_control_mode": {"enum":["tiered","stepless"]},
                        "force_tier": {"type":"string"},
                        "collision_torque_nm": {"type": "number"},
                        "normal_force_n": {"type": "number"},
                        "cycles": {"type": "integer"},
                    },
                    "required": ["skill_type"],
                },
                handler=self._open_force_skill_wizard,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="open_ready_observe_wizard",
                label="打开一键观测准备位向导",
                description="与视觉抓取共享持久化默认观测位姿(observation_pose_rad)，支持手动自由拖动设定与一键回位识别。",
                risk_tier="L2_REAL_MOTION",
                category="robot",
                parameters={"type": "object", "properties": {}},
                handler=self._open_ready_observe_wizard,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="open_panoramic_scan_wizard",
                label="打开全景桌面扫描与3D避障建模向导",
                description="管理独立的 2–5 个示教观测视角并生成 PanoramicScanCard，融合去重后发布至 L0 CBF-QP 与 3D 数字孪生。",
                risk_tier="L1_SIM_OR_FILTER",
                category="robot",
                parameters={"type": "object", "properties": {}},
                handler=self._open_panoramic_scan_wizard,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="open_eskf_tracking_console",
                label="打开动态目标 6D ESKF 追踪控制台",
                description="控制只读后台 6D ESKF 追踪会话（启动/停止/状态），输出 2D RGB 与 3D 孪生速度矢量和预测提前量，绝不动臂。",
                risk_tier="L0_READ_ONLY",
                category="robot",
                parameters={
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["status", "start", "stop"]},
                        "target_label": {"type": "string", "description": "可选过滤目标关键词，留空追踪全部物体"},
                        "alpha": {"type": "number"},
                        "beta": {"type": "number"},
                        "lead_s": {"type": "number"},
                    },
                },
                handler=self._open_eskf_tracking_console,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="open_doctor_autotune_wizard",
                label="打开体检与 MIT kp/kd 自动调参向导",
                description="运行只读中文体检清单并展示 MuJoCo 四阶段 MIT kp/kd 仿真调参前后 6 轴对比表（绝不擅自改写实机增益，需人工确认应用）。",
                risk_tier="L3_CONTACT_OR_CALIB",
                category="robot",
                parameters={
                    "type": "object",
                    "properties": {
                        "style": {"type": "string", "description": "如 precision_grasp / gentle_compliant / fast_responsive"},
                        "step_deg": {"type": "number"},
                    },
                },
                handler=self._open_doctor_autotune_wizard,
            )
        )
        self._register(
            EmbodiedToolSpec(
                name="compose_skill_graph",
                label="组合双层技能积木任务图",
                description="将多个技能作为 kind='skill' 宏观积木顺序拼装为混合任务图，自动展开预检安全边界并返回审批卡片与任务图编辑器入口。",
                risk_tier="L2_REAL_MOTION",
                category="robot",
                parameters={
                    "type": "object",
                    "properties": {
                        "blocks": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "skill_name": {"type": "string"},
                                    "label": {"type": "string"},
                                    "params": {"type": "object"},
                                },
                                "required": ["skill_name"],
                            },
                        },
                        "graph_title": {"type": "string"},
                        "execution_mode": {"type": "string"},
                    },
                    "required": ["blocks"],
                },
                handler=self._compose_skill_graph,
            )
        )

    # ── Handlers for 8 New Agent Tool Groups ────────────────────────────────

    def _query_hub_features(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        from .knowledge import GUIDES, guide
        q = str(args.get("query") or "").strip().lower()
        panel = str(args.get("panel") or "").strip().lower()
        scored = []
        for row in GUIDES:
            g = guide(row)
            if panel and g["panel"] != panel:
                continue
            hay = (row[2] + " " + g["title"] + " " + g["content"] + " " + g["source"]).lower()
            score = sum(2 for tok in q.split() if tok and tok in hay)
            if q and q in hay:
                score += 4
            if score > 0 or (panel and not q):
                scored.append((score, g))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        items = [g for _, g in scored[:5]]
        return ToolExecutionResult(
            ok=True,
            data={"features": items, "total_guides": len(GUIDES)},
            summary=f"命中 {len(items)} 项 Hub 功能说明",
        )

    def _search_hub_knowledge(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        q = str(args.get("query") or "").strip()
        prefix = str(args.get("path_prefix") or "").strip()
        limit = max(1, min(10, int(args.get("limit") or 5)))
        if not q:
            return ToolExecutionResult(ok=False, data={"error": "query 不能为空"}, summary="缺少检索关键词")
        hits = self.orchestrator.assistant.knowledge.search(q, limit=limit, path_prefix=prefix)
        return ToolExecutionResult(
            ok=True,
            data={"hits": hits, "count": len(hits)},
            summary=f"本地知识库命中 {len(hits)} 个片段",
        )

    def _read_project_file(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        rel = str(args.get("path") or "").strip().lstrip("./")
        start_line = max(1, int(args.get("start_line") or 1))
        line_count = max(1, min(120, int(args.get("line_count") or 80)))
        allowed_roots = ("apps", "packages", "plugins", "skills", "tests", "scripts", "docs", "configs", "README.md")
        blocked_tokens = (".env", "secret", "key", "token", "credential", ".pem", ".id_rsa")
        p = Path(rel)
        root = get_hub_root().resolve()
        if (
            not rel
            or p.is_absolute()
            or ".." in p.parts
            or p.parts[0] not in allowed_roots
            or any(seg.startswith(".") or seg in ("node_modules", "__pycache__", "dist", "build") for seg in p.parts)
            or any(tok in rel.lower() for tok in blocked_tokens)
        ):
            return ToolExecutionResult(
                ok=False,
                data={"error": f"路径不允许只读访问：{rel}", "hint": "仅支持仓库内非敏感文本文件（可先用 search_hub_knowledge 查路径）。"},
                summary="拒绝访问受限路径",
            )
        target = (root / p)
        if target.is_symlink() or not target.is_file() or not target.resolve().is_relative_to(root):
            return ToolExecutionResult(
                ok=False,
                data={"error": f"文件不存在：{rel}", "hint": "先调用 search_hub_knowledge 获取准确文件路径。"},
                summary="文件不存在",
            )
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        chunk = lines[start_line - 1 : start_line - 1 + line_count]
        numbered = "\n".join(f"{start_line + i}: {ln}" for i, ln in enumerate(chunk))
        return ToolExecutionResult(
            ok=True,
            data={"source": rel, "start_line": start_line, "total_lines": len(lines), "content": numbered[:5500]},
            summary=f"已读取 {rel}:{start_line}-{start_line + len(chunk) - 1}",
        )

    def _inspect_hardware_workbench(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        from rebot_contracts.grippers import GRIPPERS, gripper_capabilities
        from rebot_urdf_studio import wrist

        orch = self.orchestrator
        prof = orch.profile
        robot = prof.primary_robot()
        caps = gripper_capabilities(prof)
        data: dict[str, Any] = {
            "profile_id": prof.profile_id,
            "assembly_hash": robot.assets.compiled_hash,
            "gripper_capabilities": caps,
            "wrist": wrist.summary(prof.assembly),
            "camera_model": prof.assembly.camera_model,
            "wrist_mount": prof.assembly.wrist_mount,
            "payload_mass_kg": robot.mit_v15.gravity_payload_mass_kg,
            "payload_com_link6_m": list(robot.mit_v15.gravity_payload_com_link6_m),
            "custom_attachments": [
                {k: v for k, v in a.items() if k != "mesh_path"}
                for a in prof.assembly.custom_attachments
            ],
            "calibration_status": robot.calibration_status.model_dump(mode="json"),
        }
        if args.get("include_combinations"):
            pair_count = sum(len(spec.drivers) for spec in wrist.MOUNTS.values()) + 1
            data["combinations_summary"] = {
                "total": len(GRIPPERS) * pair_count,
                "grippers": [g.name for g in GRIPPERS.values()],
                "mounts": {k: {"name": m.name, "drivers": list(m.drivers)} for k, m in wrist.MOUNTS.items()},
                "supports_no_camera": True,
            }
        if args.get("include_profiles"):
            pdir = get_hub_root() / "configs" / "profiles"
            user_dir = get_assets_root() / "hardware_profiles"
            profs = []
            for path in list(sorted(pdir.glob("*.yaml"))) + (list(sorted(user_dir.glob("user_*.yaml"))) if user_dir.is_dir() else []):
                profs.append({"profile_id": path.stem, "kind": "user" if path.parent == user_dir else ("workstation" if path.stem == "b601_rs_workstation" else "preset")})
            data["profiles"] = profs
        return ToolExecutionResult(
            ok=True,
            data=data,
            summary=f"当前装配：{caps['name']} · 模型 {robot.assets.compiled_hash or '未生成'}",
        )

    def _analyze_runtime_logs(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        from rebot_contracts.diagnosis_engine import answer_diagnostic_question
        q = str(args.get("question") or "").strip()
        if not q:
            return ToolExecutionResult(ok=False, data={"error": "question 不能为空"}, summary="缺少诊断问题")
        log_root = getattr(self.orchestrator, "hub_log_dir", None)
        res = answer_diagnostic_question(q, log_root=log_root)
        return ToolExecutionResult(
            ok=bool(res.get("ok")),
            data=res,
            summary=f"日志诊断完成 ({res.get('intent', 'summary')})，证据 {len(res.get('evidence') or [])} 条",
        )

    def _trace_operation_logs(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        from rebot_contracts.diagnosis_engine import trace_operation
        tid = str(args.get("trace_id") or "").strip()
        session = str(args.get("session") or "latest").strip()
        if not tid:
            return ToolExecutionResult(ok=False, data={"error": "trace_id 不能为空"}, summary="缺少追踪编号")
        log_root = getattr(self.orchestrator, "hub_log_dir", None)
        try:
            res = trace_operation(tid, session=session, log_root=log_root)
        except FileNotFoundError as exc:
            return ToolExecutionResult(ok=False, data={"error": str(exc)}, summary=str(exc))
        return ToolExecutionResult(
            ok=True,
            data=res,
            summary=f"追踪 {tid}: 操作 {len(res['operations'])} 条 / 事件 {len(res['events'])} 条 / 故障现场 {len(res['incidents'])} 个",
        )

    def _diagnose_runtime_anomalies(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        from rebot_contracts.grippers import gripper_capabilities
        orch = self.orchestrator
        robot = orch.profile.primary_robot()
        sf = orch.bridge.get_safety_status()
        cal = robot.calibration_status.model_dump(mode="json")
        caps = gripper_capabilities(orch.profile)
        stale = [k.removesuffix("_stale") for k, v in cal.items() if k.endswith("_stale") and v and not (k == "tactile_stale" and not caps["tactile"])]
        log_root = getattr(self.orchestrator, "hub_log_dir", None)
        err_res = read_log_tail(filename="errors.log", lines=20, session="latest", log_root=log_root)
        err_lines = [str(ln)[:260] for ln in (err_res.get("lines") or []) if str(ln).strip()]
        session_id = str(err_res.get("session_id") or "")
        diag_summary: dict[str, Any] = {}
        try:
            from rebot_contracts.diagnosis_engine import analyze_session
            diag_summary = analyze_session(session="latest", log_root=log_root)
        except Exception:
            diag_summary = {}
        anomalies = []
        if sf.estop_latched:
            anomalies.append("急停已锁存（estop_latched=True）")
        if sf.m6_fault_latched:
            anomalies.append("M6 过流故障已锁存")
        if not caps["tactile"] and "tactile" in stale:
            anomalies.append("无触觉夹爪下仍存在旧触觉标定标志")
        if stale:
            anomalies.append("待重新核验标定项：" + ", ".join(stale))
        if err_lines:
            anomalies.append(f"近期存在 {len(err_lines)} 条警告/错误日志（会话 {session_id or '-'}）")
        top_faults = (diag_summary.get("fault_summary") or [])[:5]
        return ToolExecutionResult(
            ok=True,
            data={
                "focus": str(args.get("focus") or "general"),
                "session_id": session_id,
                "assembly_hash": robot.assets.compiled_hash,
                "gripper": caps["name"],
                "tactile_supported": caps["tactile"],
                "backend": orch.bridge.backend_name,
                "motors_enabled": bool(sf.motors_enabled),
                "stale_calibrations": stale,
                "anomalies": anomalies,
                "top_faults": top_faults,
                "incident_count": len(diag_summary.get("incidents") or []),
                "payload_mass_kg": robot.mit_v15.gravity_payload_mass_kg,
                "payload_com_m": list(robot.mit_v15.gravity_payload_com_link6_m),
                "gravity_ff_enable": bool(robot.mit_v15.gravity_ff_enable),
                "recent_errors": err_lines[-8:],
            },
            summary=f"发现 {len(anomalies)} 项需关注状态 / {len(err_lines)} 条近期告警错误 / {len(diag_summary.get('incidents') or [])} 个故障现场",
        )

    def _navigate_hub_panel(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        panel = str(args.get("panel") or "").strip()
        topic = str(args.get("topic") or "").strip()
        title = str(args.get("title") or panel).strip()
        return ToolExecutionResult(
            ok=True,
            data={"open_panel": panel, "topic": topic or panel, "title": title},
            summary=f"已定位页面：{title}",
        )

    def _search_public_web(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        from . import research
        q = str(args.get("query") or "").strip()
        sources = args.get("sources") if isinstance(args.get("sources"), list) else None
        if not q:
            return ToolExecutionResult(ok=False, data={"error": "query 不能为空"}, summary="缺少检索关键词")
        refs = research.search(q, sources=sources)
        return ToolExecutionResult(
            ok=True,
            data={"results": refs, "count": len(refs)},
            summary=f"外部技术检索返回 {len(refs)} 条来源",
        )

    def _fetch_public_doc(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        from . import research
        url = str(args.get("url") or "").strip()
        raw = research.fetch_public(url)
        text = research._strip_html(raw, limit=2500)
        return ToolExecutionResult(
            ok=True,
            data={"source": url, "content": text},
            summary=f"已读取公开文档 {url}",
        )

    def _inspect_dev_jobs(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        jobs_mgr = self.orchestrator.assistant.jobs
        job_id = str(args.get("job_id") or "").strip()
        if job_id:
            if job_id not in jobs_mgr.jobs:
                return ToolExecutionResult(ok=False, data={"error": "任务不存在"}, summary="任务不存在")
            return ToolExecutionResult(ok=True, data=jobs_mgr.status(job_id), summary=f"任务 {job_id} 状态已获取")
        items = jobs_mgr.list_jobs()[:10]
        return ToolExecutionResult(ok=True, data={"jobs": items, "count": len(items)}, summary=f"共 {len(items)} 条隔离开发任务")

    def _start_isolated_dev_job(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        goal = str(args.get("goal") or "").strip()
        if not goal:
            return ToolExecutionResult(ok=False, data={"error": "goal 不能为空"}, summary="缺少开发目标")
        key = self.orchestrator.assistant.jobs.start(goal)
        return ToolExecutionResult(ok=True, data={"job_id": key, "state": "running"}, summary=f"已启动隔离开发任务 {key}")

    def _inspect_dev_job_review(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        job_id = str(args.get("job_id") or "").strip()
        jobs_mgr = self.orchestrator.assistant.jobs
        if not job_id or job_id not in jobs_mgr.jobs:
            return ToolExecutionResult(ok=False, data={"error": "开发任务不存在"}, summary="开发任务不存在")
        st = jobs_mgr.status(job_id)
        return ToolExecutionResult(
            ok=True,
            data={
                "id": st["id"],
                "state": st["state"],
                "risk": st.get("risk", []),
                "dependencies": st.get("dependencies", []),
                "checks": st.get("checks", []),
                "diff_preview": str(st.get("diff") or "")[:4000],
            },
            summary=f"审查报告 {job_id} · 状态 {st['state']}",
        )

    # ── Handlers for Overhauled Skills & Building-Block Composition ─────────

    def _open_sorting_console(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        sc = orch._ops.get("sorting_config_store")
        skills_ops = orch._ops.get("skills_ops")
        nl_rules = str(args.get("nl_rules") or "").strip()
        rule_mode = str(args.get("rule_mode") or "").strip()
        parsed_rules: list[dict[str, Any]] = []
        if sc is not None:
            if rule_mode in ("auto_smart", "by_category", "by_color", "by_fragility", "custom"):
                sc.update_settings({"rule_mode": rule_mode})
            if nl_rules and hasattr(sc, "parse_nl_rules"):
                parsed_rules = sc.parse_nl_rules(nl_rules)
                if parsed_rules:
                    sc.set_rules(parsed_rules, rule_mode="custom")
            cfg = sc.snapshot()
        else:
            cfg = {"rule_mode": rule_mode or "auto_smart", "zones": [], "rules": []}

        wf = orch.skill_loader.load_workflow("tabletop_bin_sorting")
        graph = wf.model_copy(deep=True, update={"graph_id": f"sorting_{uuid.uuid4().hex[:6]}", "execution_mode": mode})
        wall_blocked, wall_reason = check_graph_right_wall_block(orch, graph)
        if wall_blocked:
            graph.execution_mode = ExecutionMode.REAL_DRY_RUN
        orch._register_pending_graph(graph)

        objs = orch.belief.detected_objects or []
        zones = cfg.get("zones") or []
        rules = cfg.get("rules") or []
        fields: list[dict[str, Any]] = [
            {"name": "graph_id", "value": graph.graph_id},
            {"name": "规则模式", "value": str(cfg.get("rule_mode", "auto_smart"))},
            {"name": "已配置分区", "value": f"{len(zones)} 个"},
            {"name": "当前规则数", "value": f"{len(rules)} 条"},
            {"name": "当前识别物体", "value": f"{len(objs)} 个"},
        ]
        if wall_blocked:
            fields.append({"name": "右侧边界门禁", "value": f"待验收（{wall_reason}）· 仅可 Dry-Run"})
        actions = [
            "sorting_plan",
            "sorting_execute",
            "sorting_enter_drag_zone",
            "sorting_record_zone",
            "edit_in_graph",
            "cancel",
        ]
        if skills_ops is not None and hasattr(skills_ops, "get_sorting_session_state"):
            sess_data = skills_ops.get_sorting_session_state()
        else:
            sess_data = {"config": cfg, "status": "idle"}

        rule_hint = f"\n已解析并写入 **{len(parsed_rules)}** 条自然语言分拣规则。" if parsed_rules else ""
        reply = (
            "### 桌面多物分类收纳控制台（独立项目）\n"
            f"- 当前规则模式：`{cfg.get('rule_mode', 'auto_smart')}` · 分区 **{len(zones)}** 个 · 规则 **{len(rules)}** 条 · 识别物体 **{len(objs)}** 个{rule_hint}\n"
            "1. 可直接使用视觉容器，或点 **「拖动示教分区」** 新增自定义投放区；\n"
            "2. 点 **「生成分拣计划」** 预览队列、目标区和自适应力度（易碎物自动启用柔顺轻放）；\n"
            "3. 核对无误后点 **「执行批量分拣」**，系统逐件重扫并避开障碍物。"
        )
        card = UICardSchema(
            card_id=f"sorting_{uuid.uuid4().hex[:6]}",
            card_type="SortingCard",
            title="桌面多物分类收纳（分拣入盘）",
            summary="独立多物体分拣台：支持视觉容器/示教区、自然语言规则、逐轮重扫、重试跳过与汇总报表。",
            risk_tier=RiskTier.L2_REAL_MOTION,
            fields=fields,
            actions=actions,
        )
        return ToolExecutionResult(
            ok=True,
            data={"open_panel": "monitor", "sorting_session": sess_data, "deterministic_reply": reply},
            summary="已打开独立多物分类收纳控制台",
            card=card,
            proposed_graph=graph,
        )

    def _open_force_skill_wizard(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        stype = str(args.get("skill_type") or "patrol").strip().lower()
        mapping = {
            "patrol": ("collision_safe_inspection_sweep", "patrol_waypoint", "智能视觉柔顺巡检"),
            "wipe": ("compliant_wipe_surface", "wipe_center", "智能区域恒力擦拭"),
            "place": ("compliant_precision_place", "place_spot", "智能接触感知轻放"),
            "handover": ("safe_handover_to_human", "handover_pose", "人机柔顺递物（碰撞保护递送）"),
        }
        if stype not in mapping:
            stype = "patrol"
        sk_name, teach_target, title = mapping[stype]
        wf = orch.skill_loader.load_workflow(sk_name)
        graph = wf.model_copy(deep=True, update={"graph_id": f"force_{stype}_{uuid.uuid4().hex[:6]}", "execution_mode": mode})
        palm = False
        if stype == "handover":
            instruction = str(args.get("instruction") or "")
            target = handover_target(instruction, str(args.get("target_object") or ""))
            held = orch.belief.held_object
            palm = args.get("handover_mode") != "fixed" and not any(k in instruction for k in ("固定点","固定交接点","固定递物点"))
            hand_mode = "palm" if palm else "fixed"
            chosen = orch.belief.get_object_by_id_or_label(target) if target.startswith("#") else None
            if held:
                graph.nodes = [n for n in graph.nodes if n.plugin == "force.compliant_handover"]
                target = target or held
            for n in graph.nodes:
                if n.plugin == "perception.detect_scene":
                    n.params.update(query=target, handover_mode=hand_mode)
                    if chosen:
                        n.params["selection"] = chosen.model_dump(mode="json")
                elif n.plugin == "perception.update_obstacles":
                    n.params["exclude_label"] = target
                elif n.plugin in ("grasp.plan_candidates", "grasp.execute_pick"):
                    n.params["target"] = target
                    if n.plugin == "grasp.execute_pick":
                        n.params.update({k:args[k] for k in ("force_control_mode","force_tier") if args.get(k)})
                elif n.plugin == "force.compliant_handover":
                    n.params.update(handover_mode=hand_mode, target=target)
        for n in graph.nodes:
            if n.plugin == "force.collision_reflex_move" and args.get("collision_torque_nm") is not None:
                n.params["collision_torque_nm"] = float(args["collision_torque_nm"])
            if n.plugin == "force.constant_force_wipe":
                if args.get("normal_force_n") is not None:
                    n.params["normal_force_n"] = float(args["normal_force_n"])
                if args.get("cycles") is not None:
                    n.params["cycles"] = int(args["cycles"])

        wall_blocked, wall_reason = check_graph_right_wall_block(orch, graph)
        if wall_blocked:
            graph.execution_mode = ExecutionMode.REAL_DRY_RUN
        orch._register_pending_graph(graph)

        ws = orch._ops.get("skill_config_store")
        ws_snap = ws.snapshot() if ws is not None else {}
        from .skill_playbooks import SKILL_PLAYBOOKS, format_playbook_markdown

        reply = format_playbook_markdown(sk_name, SKILL_PLAYBOOKS[sk_name])
        fields: list[dict[str, Any]] = [
            {"name": "graph_id", "value": graph.graph_id},
            {"name": "skill_type", "value": stype},
            {"name": "skill", "value": sk_name},
            {"name": "mode", "value": graph.execution_mode.value},
            {"name": "teach_target", "value": teach_target},
        ]
        if wall_blocked:
            fields.append({"name": "右侧边界门禁", "value": f"待验收（{wall_reason}）· 仅可 Dry-Run"})
            actions = [
                f"ws_teach_enter_drag:{teach_target}",
                f"ws_teach_record:{teach_target}",
                "ws_teach_cancel",
                "approve_run_sim",
                "edit_in_graph",
                "cancel",
            ]
        else:
            actions = [
                f"ws_teach_enter_drag:{teach_target}",
                f"ws_teach_record:{teach_target}",
                "ws_teach_cancel",
                "approve_run_sim",
                "approve_run",
                "edit_in_graph",
                "cancel",
            ]
        if stype == "handover":
            fields.extend([{"name":"handover_mode","value":hand_mode},{"name":"目标","value":target or "请先点选目标"}])
            if palm:
                actions = [a for a in actions if not a.startswith("ws_teach")]
            else:
                actions.insert(0, "handover_confirm_release")
                reply = "固定交接点模式。先示教递物位置并预演，批准后在交接点接稳物体，再轻拉或点击「已接住 · 松爪」。"
            reply = f"本次目标为 {target}。\n\n" + reply if target else "请先预演检测，再点选目标，或说「请把桌面上的 toy 拿过来递给我」。\n\n" + reply
        card = UICardSchema(
            card_id=f"force_{stype}_{uuid.uuid4().hex[:6]}",
            card_type="ForceControlCard",
            title=title,
            summary="先预演抓取。抬升后再亮出朝上的手掌，承托不足时保持夹持。" if palm else "支持手动拖动示教关键点位、实时 GMO ||τ_ext|| 监控与 3D 真实 IK 影子预演。",
            risk_tier=RiskTier.L2_REAL_MOTION if stype in ("patrol", "handover") else RiskTier.L3_CONTACT_OR_CALIB,
            fields=fields,
            actions=actions,
        )
        return ToolExecutionResult(
            ok=True,
            data={"open_panel": "twin", "skill_type": stype, "workspace_config": ws_snap, "deterministic_reply": reply},
            summary=f"已打开 {title} 向导卡片",
            card=card,
            proposed_graph=graph,
        )

    def _open_ready_observe_wizard(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        vg_ops = orch._ops.get("vision_grasp_ops")
        vg_sess = vg_ops.get_vision_grasp_session() if (vg_ops is not None and hasattr(vg_ops, "get_vision_grasp_session")) else {}
        has_pose = bool((vg_sess.get("config") or {}).get("observation_pose_rad"))
        wf = orch.skill_loader.load_workflow("ready_observe_pose")
        graph = wf.model_copy(deep=True, update={"graph_id": f"observe_{uuid.uuid4().hex[:6]}", "execution_mode": mode})
        wall_blocked, wall_reason = check_graph_right_wall_block(orch, graph)
        if wall_blocked:
            graph.execution_mode = ExecutionMode.REAL_DRY_RUN
        orch._register_pending_graph(graph)

        fields = [
            {"name": "graph_id", "value": graph.graph_id},
            {"name": "共享默认观测位姿", "value": "已记录" if has_pose else "尚未设置（请先拖动记录）"},
            {"name": "mode", "value": graph.execution_mode.value},
        ]
        if wall_blocked:
            fields.append({"name": "右侧边界门禁", "value": f"待验收（{wall_reason}）"})
        actions = [
            "grasp_pose_enter_drag",
            "grasp_pose_record_detect",
            "grasp_pose_cancel_drag",
            "grasp_move_observe_only",
            "approve_run_sim" if wall_blocked else "approve_run",
            "edit_in_graph",
            "cancel",
        ]
        from .skill_playbooks import SKILL_PLAYBOOKS, format_playbook_markdown

        reply = format_playbook_markdown("ready_observe_pose", SKILL_PLAYBOOKS["ready_observe_pose"])
        card = UICardSchema(
            card_id=f"obs_pose_{uuid.uuid4().hex[:6]}",
            card_type="ApprovalCard",
            title="一键观测准备位（与视觉抓取共享）",
            summary="手动拖动设定俯视拍照位姿后持久化保存，下次一键张爪抬臂并刷新 3D 检测。",
            risk_tier=RiskTier.L2_REAL_MOTION,
            fields=fields,
            actions=actions,
        )
        return ToolExecutionResult(
            ok=True,
            data={"open_panel": "monitor", "has_observation_pose": has_pose, "deterministic_reply": reply},
            summary="已打开一键观测准备位向导",
            card=card,
            proposed_graph=graph,
        )

    def _open_panoramic_scan_wizard(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        ws = orch._ops.get("skill_config_store")
        vps = ws.list_panoramic_viewpoints() if ws is not None else []
        wf = orch.skill_loader.load_workflow("scene_scan_and_obstacle_map")
        graph = wf.model_copy(deep=True, update={"graph_id": f"pano_{uuid.uuid4().hex[:6]}", "execution_mode": mode})
        wall_blocked, wall_reason = check_graph_right_wall_block(orch, graph)
        if wall_blocked:
            graph.execution_mode = ExecutionMode.REAL_DRY_RUN
        orch._register_pending_graph(graph)
        from .skill_playbooks import SKILL_PLAYBOOKS, format_playbook_markdown

        reply = format_playbook_markdown("scene_scan_and_obstacle_map", SKILL_PLAYBOOKS["scene_scan_and_obstacle_map"])
        fields: list[dict[str, Any]] = [
            {"name": "graph_id", "value": graph.graph_id},
            {"name": "已保存观测视角", "value": f"{len(vps)} 个"},
            {"name": "mode", "value": graph.execution_mode.value},
        ]
        if wall_blocked:
            fields.append({"name": "右侧边界门禁", "value": f"待验收（{wall_reason}）"})
        card = UICardSchema(
            card_id=f"pano_{uuid.uuid4().hex[:6]}",
            card_type="PanoramicScanCard",
            title="全景桌面扫描与 3D 避障建模",
            summary="独立 2–5 视角扫查并在 base_link 下做 3D 去重融合，发布至 L0 CBF-QP 与 3D 数字孪生。",
            risk_tier=RiskTier.L1_SIM_OR_FILTER,
            fields=fields,
            actions=[
                "ws_teach_enter_drag:panoramic_viewpoint",
                "ws_teach_record:panoramic_viewpoint",
                "ws_teach_cancel",
                "pano_reset_presets",
                "pano_view_model",
                "approve_run_sim",
                "approve_run",
                "edit_in_graph",
                "cancel",
            ],
        )
        return ToolExecutionResult(
            ok=True,
            data={"open_panel": "twin", "viewpoints": vps, "deterministic_reply": reply},
            summary="已打开全景桌面扫描与 3D 避障建模向导",
            card=card,
            proposed_graph=graph,
        )

    def _open_eskf_tracking_console(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        sess = orch._ops.get("eskf_session")
        action = str(args.get("action") or "status").strip().lower()
        t_mode = str(args.get("tracking_mode") or "model_free").strip().lower()
        if t_mode not in ("model_free", "foundationpose"):
            t_mode = "model_free"
        cfg_patch: dict[str, Any] = {"tracking_mode": t_mode}
        for k in ("target_label", "alpha", "beta", "lead_s"):
            if args.get(k) is not None:
                cfg_patch[k] = args[k]
        if sess is not None:
            ww = orch._ops.get("world_watcher")
            if ww is not None and hasattr(ww, "deactivate"):
                ww.deactivate(clear_belief=True)
            if action == "start":
                st = sess.start(cfg_patch)
            elif action == "stop":
                st = sess.stop()
            else:
                sess.configure(cfg_patch)
                st = sess.status_dict()
        else:
            st = {"running": False, "tracks": [], "hz": 30.0, "tracking_mode": t_mode, "config": cfg_patch}
        tracks = st.get("tracks") or []
        mode_zh = "有模型高精度 (FoundationPose)" if t_mode == "foundationpose" else "无模型极速 (YOLOE + PCA/ICP + ESKF)"
        if t_mode == "foundationpose":
            reply = (
                "已打开 **动态 6D 位姿追踪** 控制台，当前模式：**有模型高精度 6D 追踪 (FoundationPose)**。\n"
                "1. 拖动对准目标并锁定观测位\n"
                "2. 点击目标并「预览分割掩码」确认绿框只包住物体且尺寸 `< 30 cm`\n"
                "3. 选择合格网格或现场 3D 扫描建网\n"
                "4. 一键「启动 FoundationPose 6D 追踪」（自动拉起 `:5055` 并热加载网格，不静默降级）\n\n"
                "可在卡片顶部随时切换回「无模型极速 6D 追踪」。"
            )
        else:
            reply = (
                "已打开 **动态 6D 位姿追踪** 控制台，当前模式：**无模型极速 6D 追踪**（纯 YOLOE-seg + 深度 OBB/PCA-ICP + 12-DoF ESKF，无需 3D 扫描）。\n"
                "1. 确认相机视角对准目标（可拖动对准）\n"
                "2. 点击「刷新画面候选」一键点选目标或输入物体名称（可选 ArUco 标记）\n"
                "3. 点击「启动无模型 6D 追踪」（抗闪烁平滑预测）\n\n"
                "若需要 CAD/扫描网格级高精度追踪，请在卡片顶部切换到「有模型高精度 (FoundationPose)」。"
            )
        card = UICardSchema(
            card_id=f"eskf_{uuid.uuid4().hex[:6]}",
            card_type="EskfTrackCard",
            title="动态 6D 位姿追踪（双模式 · 只读）",
            summary="无模型极速追踪与 FoundationPose 有模型追踪严格分离，已联动右侧监控画面。",
            risk_tier=RiskTier.L0_READONLY,
            fields=[
                {"name": "tracking_mode", "value": t_mode},
                {"name": "当前模式", "value": mode_zh},
                {"name": "运行状态", "value": "追踪中" if st.get("running") else "待命"},
                {"name": "当前追踪目标数", "value": f"{len(tracks)} 个"},
            ],
            actions=["eskf_start", "eskf_stop", "cancel"],
        )
        return ToolExecutionResult(
            ok=True,
            data={"open_panel": "monitor", "eskf_tracking": st, "deterministic_reply": reply},
            summary=f"已打开 6D 追踪控制台（{mode_zh}）",
            card=card,
        )

    def _open_doctor_autotune_wizard(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        orch = self.orchestrator
        skills_ops = orch._ops.get("skills_ops")
        pctx = PluginExecutionContext(bridge=orch.bridge, belief=orch.belief, profile=orch.profile, vram=orch.vram, execution_mode=mode)
        doc_res = orch.registry.execute_plugin("calibration.doctor", pctx, {"probe_mit": False})
        doc_data = dict(doc_res.data or {})
        at_state = skills_ops.get_mit_autotune_state() if (skills_ops is not None and hasattr(skills_ops, "get_mit_autotune_state")) else {}
        if not at_state.get("doctor"):
            at_state = {**at_state, "doctor": doc_data}

        from .skill_playbooks import SKILL_PLAYBOOKS, format_playbook_markdown

        reply = format_playbook_markdown("calibrate_and_autotune", SKILL_PLAYBOOKS["calibrate_and_autotune"])
        if doc_data.get("summary_zh"):
            reply += f"\n\n**实时体检摘要**：{doc_data['summary_zh']}"
        card = UICardSchema(
            card_id=f"autotune_{uuid.uuid4().hex[:6]}",
            card_type="AutotuneReportCard",
            title="体检与 MIT kp/kd 自动调参（仿真安全隔离）",
            summary="先查看中文体检清单并跑 MuJoCo 闭环仿真调参；仅在你显式点击「确认应用」后才写入参数。",
            risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
            fields=[
                {"name": "体检结果", "value": "通过" if doc_res.ok else "存在告警"},
                {"name": "风格", "value": str(args.get("style") or "precision_grasp")},
                {"name": "调参状态", "value": "已应用" if at_state.get("applied") else ("待确认" if at_state.get("last_report") else "未运行")},
            ],
            actions=["mit_autotune_run_sim", "mit_autotune_apply", "mit_autotune_rollback", "cancel"],
        )
        return ToolExecutionResult(
            ok=True,
            data={"open_panel": "calib", "doctor": doc_data, "mit_autotune": at_state, "deterministic_reply": reply},
            summary=f"已打开体检与 MIT 调参向导（体检={'通过' if doc_res.ok else '有异常'}）",
            card=card,
        )

    def _compose_skill_graph(self, args: dict[str, Any], mode: ExecutionMode) -> ToolExecutionResult:
        from rebot_contracts.grippers import skill_available

        orch = self.orchestrator
        raw_blocks = list(args.get("blocks") or [])
        if not raw_blocks:
            return ToolExecutionResult(ok=False, data={"error": "blocks 不能为空"}, summary="缺少技能积木列表")
        nodes: list[TaskNodeSpec] = []
        valid_skills = {s.name: s for s in orch.skill_loader.list_skills()}
        for idx, b in enumerate(raw_blocks):
            sk_name = str(b.get("skill_name") or "").strip()
            if sk_name not in valid_skills:
                return ToolExecutionResult(ok=False, data={"error": f"未知技能积木: {sk_name}"}, summary=f"未知技能 {sk_name}")
            if not skill_available(orch.profile, sk_name):
                return ToolExecutionResult(ok=False, data={"error": f"当前硬件不支持技能积木: {sk_name}"}, summary=f"硬件不支持 {sk_name}")
            nid = f"blk_{idx + 1}_{sk_name[:18]}"
            nodes.append(
                TaskNodeSpec(
                    id=nid,
                    kind="skill",
                    skill_name=sk_name,
                    label=str(b.get("label") or valid_skills[sk_name].title),
                    plugin=sk_name,
                    params=dict(b.get("params") or {}),
                    position={"x": 40 + idx * 250, "y": 110},
                )
            )
        for i in range(len(nodes) - 1):
            nodes[i].next = nodes[i + 1].id

        raw_mode = str(args.get("execution_mode") or "").strip()
        eff_mode = ExecutionMode(raw_mode) if raw_mode in ExecutionMode._value2member_map_ else mode
        graph = HybridTaskGraphSpec(
            graph_id=f"composed_{uuid.uuid4().hex[:6]}",
            robot_id=orch.profile.primary_robot().robot_id,
            execution_mode=eff_mode,
            global_safety={"cbf_enabled": True, "tactile_guard": True},
            nodes=nodes,
        )
        validation = orch.engine.validate_graph(graph) if hasattr(orch.engine, "validate_graph") else {"ok": True, "errors": [], "warnings": []}
        wall_blocked, wall_reason = check_graph_right_wall_block(orch, graph)
        if wall_blocked:
            graph.execution_mode = ExecutionMode.REAL_DRY_RUN
        orch._register_pending_graph(graph)

        chain_text = " → ".join(f"**{n.label}**" for n in nodes)
        title = str(args.get("graph_title") or "组合技能积木任务图")
        reply = (
            f"已为你拼装双层技能积木任务图：**{title}**\n"
            f"- 流程：{chain_text}\n"
            f"- 展开后共 **{validation.get('expanded_node_count', len(nodes))}** 个底层节点 · 安全域 `{validation.get('safety_scope', '-')}` · 风险等级 `{validation.get('risk_tier', '-')}`\n"
            + (f"- ⚠️ {wall_reason}，已锁定为 Dry-Run 预演。\n" if wall_blocked else "")
            + "可点击 **「在任务图编辑」** 查看/展开每个积木或拖拽调整连线，确认后批准执行。"
        )
        card = UICardSchema(
            card_id=f"compose_{graph.graph_id}",
            card_type="ApprovalCard",
            title=f"积木组合就绪: {title}",
            summary=f"{len(nodes)} 个技能积木（展开 {validation.get('expanded_node_count', len(nodes))} 节点 · 模式={graph.execution_mode.value}）",
            risk_tier=RiskTier(validation["risk_tier"]) if validation.get("risk_tier") in RiskTier._value2member_map_ else RiskTier.L2_REAL_MOTION,
            fields=[
                {"name": "graph_id", "value": graph.graph_id},
                {"name": "积木数", "value": len(nodes)},
                {"name": "展开节点数", "value": validation.get("expanded_node_count", len(nodes))},
                {"name": "mode", "value": graph.execution_mode.value},
            ],
            actions=(["approve_run_sim", "edit_in_graph", "cancel"] if wall_blocked else ["approve_run", "approve_run_sim", "edit_in_graph", "cancel"]),
        )
        return ToolExecutionResult(
            ok=bool(validation.get("ok", True)),
            data={"open_panel": "graph", "validation": validation, "deterministic_reply": reply},
            summary=f"已组合 {len(nodes)} 个技能积木任务图",
            card=card,
            proposed_graph=graph,
        )
