"""ReBotAgentOrchestrator: Reflex (<20ms) -> Habit (Skill) -> LLM Planner + Server-Driven UI cards."""

from __future__ import annotations

import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from rebot_contracts import (
    ExecutionMode,
    HardwareProfile,
    HybridTaskGraphSpec,
    RiskTier,
    TaskNodeSpec,
    UICardSchema,
    log_hub_event,
)
from rebot_core import (
    BeliefStore,
    HubRuntimeBridge,
    HybridTaskGraphEngine,
    PluginExecutionContext,
    PluginRegistry,
    VramSlotManager,
)

from .llm_router import MultiBackendLLMRouter
from .memory_manager import EpisodicRecord, ThreeTierMemoryManager
from .react_engine import EmbodiedReActEngine
from .skill_loader import SkillLoader
from .tool_registry import EmbodiedToolRegistry

from rebot_contracts.intent import approves, emergency, non_action, normalized, RESET
from .scene_intent import resolve


REFLEX_ESTOP_TOKENS = ("急停", "紧急停止", "立刻停", "马上停", "停下", "stop now", "estop", "e-stop", "emergency stop")
REFLEX_HOME_TOKENS = ("安全归位", "安全回零", "机械臂回零", "机械臂归零", "回到零位", "回零", "safe home", "safe_home")
_REFLEX_HOME_EXCLUSIONS = ("触觉", "传感器", "零偏", "指垫", "标零", "tactile", "设置", "标定", "保存", "修改", "新")
REFLEX_CLEAR_ESTOP_TOKENS = ("解除急停", "复位急停", "clear estop", "reset estop")
REFLEX_PAUSE_TOKENS = ("暂停任务", "先暂停", "暂停执行", "pause task", "pause graph")
REFLEX_RESUME_TOKENS = ("继续执行", "恢复任务", "恢复运行", "继续任务", "resume task", "resume graph")
REFLEX_CANCEL_TOKENS = ("取消任务", "中止任务", "停止任务", "cancel graph", "cancel task")
_APPROVE_TOKENS = ("确认执行", "同意执行", "批准执行", "批准运行", "开始执行", "确认运行", "执行吧", "批准", "approve", "confirm run")
_REJECT_TOKENS = ("拒绝执行", "取消方案", "不执行了", "放弃方案", "reject plan", "discard plan")
_NON_ACTION_MARKERS = ("不要", "不能", "为什么", "怎么", "如何", "什么", "吗", "？", "?", "don't", "do not", "how ", "why ")
_NEG_BIE_RE = re.compile(r"(?<![识类分特区级])别(?![的致人])")


def _has_non_action_marker(low: str) -> bool:
    return non_action(low) or any(m in low for m in _NON_ACTION_MARKERS)
_PRESERVE_STATIC_SKILLS = {
    "tabletop_bin_sorting",
    "scene_scan_and_obstacle_map",
    "preflight_safety_check",
    "gripper_cycle_check",
    "ready_observe_pose",
    "safe_home_parking",
    "collision_safe_inspection_sweep",
    "palm_vision_tracking",
    "digital_twin_teleop_v15",
    "tcp_pivot_multi_pose",
}


def _extract_force_override(text: str) -> str | None:
    low = text.lower()
    if any(k in low for k in ("auto","无级","自动调力","自动感知")):
        return "auto"
    if "l4" in low:
        return "L4_standard"
    if any(k in low for k in ("l1", "ultra_fragile", "最轻", "极轻", "豆腐", "草莓")):
        return "L1_ultra_fragile"
    if any(k in low for k in ("l2", "fragile", "轻一点", "再轻", "易碎", "纸杯", "鸡蛋")):
        return "L2_fragile"
    if any(k in low for k in ("l3", "soft", "较轻", "海绵", "香蕉")):
        return "L3_soft"
    if any(k in low for k in ("l5", "heavy", "重一点", "陶瓷")):
        return "L5_heavy"
    if any(k in low for k in ("l6", "firm", "最紧", "夹紧", "大力")):
        return "L6_firm"
    return None


def _extract_target_and_dest(text: str, belief: BeliefStore) -> tuple[str, str]:
    target, dest, _, ambiguous = resolve(text, belief)
    return ("" if ambiguous else target), dest


# Routed to the dynamic 6D skill, never to static visual grasp intent parsing.
DYNAMIC_GRASP_KEYWORDS = ("动态抓取", "动态抓放", "动态拦截", "抓移动", "预测避障抓放", "动态目标抓取")


@dataclass
class AgentTurnResponse:
    turn_id: str
    tier: str  # reflex | habit | llm
    reply: str
    backend_used: str = "reflex"
    failover_reason: str = ""
    reflex_action: str = ""
    matched_skill: str = ""
    proposed_graph: HybridTaskGraphSpec | None = None
    approval_card: UICardSchema | None = None
    latency_ms: float = 0.0
    trace_steps: list[dict[str, Any]] = field(default_factory=list)
    thinking: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "tier": self.tier,
            "reply": self.reply,
            "backend_used": self.backend_used,
            "failover_reason": self.failover_reason,
            "reflex_action": self.reflex_action,
            "matched_skill": self.matched_skill,
            "proposed_graph": self.proposed_graph.model_dump(mode="json") if self.proposed_graph else None,
            "approval_card": self.approval_card.model_dump(mode="json") if self.approval_card else None,
            "latency_ms": round(self.latency_ms, 2),
            "trace_steps": self.trace_steps,
            "thinking": self.thinking,
            "extra": self.extra,
        }


class ReBotAgentOrchestrator:
    """Three-tier embodied orchestrator: Reflex (<20ms) -> Habit (Skills) -> LLM Planner."""

    def __init__(
        self,
        *,
        registry: PluginRegistry,
        bridge: HubRuntimeBridge,
        belief: BeliefStore,
        profile: HardwareProfile,
        engine: HybridTaskGraphEngine,
        vram: VramSlotManager,
        llm_router: MultiBackendLLMRouter | None = None,
        skill_loader: SkillLoader | None = None,
        memory: ThreeTierMemoryManager | None = None,
        on_estop: Callable[[], None] | None = None,
        hub_log_dir: Path | None = None,
    ) -> None:
        self.registry = registry
        self.bridge = bridge
        self.belief = belief
        self.profile = profile
        self.engine = engine
        self.vram = vram
        self.llm_router = llm_router or MultiBackendLLMRouter(vram=vram)
        self.skill_loader = skill_loader or SkillLoader()
        self.memory = memory or ThreeTierMemoryManager()
        self._on_estop = on_estop
        self.hub_log_dir = hub_log_dir
        self.pending_graphs: dict[str, HybridTaskGraphSpec] = {}
        self._approval_lock = threading.RLock()
        self._proposal_times = {}
        self._conversations = {}
        self.propose_motion = None
        self.propose_graph = None
        self.pending_teach_replay: dict[str, Any] | None = None
        self._last_pending_approval_kind: str = ""
        self._pending_duplicate_teach_name: str = ""
        self._ops: dict[str, Any] = {}
        from .assistant import Assistant
        self.assistant = Assistant(self)
        self.tool_registry = EmbodiedToolRegistry(self)
        self.react_engine = EmbodiedReActEngine(self, self.tool_registry)

    def bind_runtime_ops(
        self,
        *,
        recorder: Any = None,
        teach: Any = None,
        world_watcher: Any = None,
        motors: Any = None,
        mlops: Any = None,
        rl: Any = None,
        teleop_devices: Any = None,
        teleop_hw: Any = None,
        palm_v14: Any = None,
        twin_v15: Any = None,
        calib_ops: Any = None,
        vision_grasp_ops: Any = None,
        skill_config_store: Any = None,
        sorting_config_store: Any = None,
        eskf_session: Any = None,
        handover_release_event: Any = None,
        skills_ops: Any = None,
    ) -> None:
        """Bind full gateway runtime managers so Agent can control every ReBot Hub subsystem via voice/text."""
        for key, val in (
            ("recorder", recorder),
            ("teach", teach),
            ("world_watcher", world_watcher),
            ("motors", motors),
            ("mlops", mlops),
            ("rl", rl),
            ("teleop_devices", teleop_devices),
            ("teleop_hw", teleop_hw),
            ("palm_v14", palm_v14),
            ("twin_v15", twin_v15),
            ("calib_ops", calib_ops),
            ("vision_grasp_ops", vision_grasp_ops),
            ("skill_config_store", skill_config_store),
            ("sorting_config_store", sorting_config_store),
            ("eskf_session", eskf_session),
            ("handover_release_event", handover_release_event),
            ("skills_ops", skills_ops),
        ):
            if val is not None:
                self._ops[key] = val

    def clear_teach_approval(self, card_id: str | None = None) -> bool:
        with self._approval_lock:
            pending = self.pending_teach_replay
            if not pending or (card_id is not None and pending["card_id"] != card_id):
                return False
            self.pending_teach_replay = None
            self._last_pending_approval_kind = ""
            return True

    def register_teach_approval(self, card_id, plan, mode):
        with self._approval_lock:
            self.pending_teach_replay = {
                "card_id": card_id, "name": plan["path"]["name"],
                "speed_scale": plan["speed_scale"], "execution_mode": mode,
                "revision": plan["revision"], "epoch": self.bridge.get_safety_status().safety_fault_epoch,
                "generation": self._ops["teach"].generation,
            }
            self._last_pending_approval_kind = "teach_replay"

    def run_teach_approval(self, card_id, mode, *, speed_scale=None, name=None):
        with self._approval_lock:
            pending = self.pending_teach_replay
            if not pending or pending["card_id"] != card_id:
                return {"ok": False, "error": "approval_expired", "detail": "审批已失效，请重新选择示教路径"}
            self.clear_teach_approval(card_id)
        teach = self._ops["teach"]
        sf = self.bridge.get_safety_status()
        if (sf.estop_latched or sf.m6_fault_latched or sf.safety_fault_epoch != pending["epoch"]
                or teach.generation != pending["generation"] or mode != pending["execution_mode"]
                or (name is not None and name != pending["name"])):
            return {"ok": False, "error": "approval_changed", "detail": "控制状态或执行模式已改变，请重新预检"}
        return teach.replay_named_path(
            pending["name"], expected_revision=pending["revision"], execution_mode=mode,
            speed_scale=pending["speed_scale"] if speed_scale is None else speed_scale,
            background=self.bridge.backend_name != "mock" or name is not None,
        )

    def _register_pending_graph(self, graph: HybridTaskGraphSpec) -> None:
        with self._approval_lock:
            self._register_locked(graph)

    def _register_locked(self, graph):
        self.clear_teach_approval()
        self._proposal_times = {k: v for k, v in self._proposal_times.items() if k in self.pending_graphs}
        self._proposal_times[graph.graph_id] = time.monotonic()
        self.pending_graphs[graph.graph_id] = graph.model_copy(deep=True)
        self._last_pending_approval_kind = "graph"
        while len(self.pending_graphs) > 32:
            oldest_key = next(iter(self.pending_graphs))
            self.pending_graphs.pop(oldest_key, None)

    def _get_cameras_info(self, *, refresh_usb: bool = True) -> list[dict[str, Any]]:
        calib_ops = self._ops.get("calib_ops")
        if calib_ops is not None and hasattr(calib_ops, "get_cameras_runtime_summary"):
            try:
                return list(calib_ops.get_cameras_runtime_summary(refresh_usb=refresh_usb))
            except Exception:
                pass

        active_ids = set(self.bridge.active_camera_ids()) if hasattr(self.bridge, "active_camera_ids") else set()
        hw_map = self.bridge.get_camera_hardware_info() if hasattr(self.bridge, "get_camera_hardware_info") else {}
        is_mock_global = bool(getattr(self.bridge, "mock_sensors", False))

        detected: list[Any] = []
        resolve_orbbec_model = None
        try:
            from rebot_sensor_daemon import resolve_orbbec_model as _res_ob, scan_usb_cameras

            resolve_orbbec_model = _res_ob
            if refresh_usb and not is_mock_global:
                detected = scan_usb_cameras(probe_v4l2_caps=False)
        except Exception:
            detected = []

        by_serial = {c.serial: c for c in detected if getattr(c, "serial", "")}
        by_device = {c.device: c for c in detected if getattr(c, "device", "")}
        by_port = {c.usb_port: c for c in detected if getattr(c, "usb_port", "")}

        out: list[dict[str, Any]] = []
        for c in getattr(self.profile, "cameras", []):
            hw = hw_map.get(c.cam_id) or {}
            matched_usb = None
            if detected:
                if c.serial and c.serial in by_serial:
                    matched_usb = by_serial[c.serial]
                elif c.device and c.device in by_device:
                    matched_usb = by_device[c.device]
                elif c.usb_port and c.usb_port in by_port:
                    matched_usb = by_port[c.usb_port]
                elif c.mount_slot == "wrist" and c.driver.startswith("orbbec"):
                    matched_usb = next(
                        (d for d in detected if getattr(d, "has_depth", False) and getattr(d, "vendor_id", "") == "2bc5"),
                        None,
                    )

            is_mock = bool(is_mock_global or hw.get("is_mock") or c.driver == "mock")
            if "has_depth" in hw:
                has_depth = bool(hw["has_depth"])
            elif matched_usb is not None:
                has_depth = bool(getattr(matched_usb, "has_depth", False))
            else:
                has_depth = bool(
                    c.driver in ("orbbec_gemini305", "orbbec_gemini2", "orbbec_gemini336", "mock_rgbd", "realsense_d435i", "realsense_d405")
                    or (c.driver == "mock" and c.mount_slot == "wrist")
                )

            if is_mock:
                model_name = "模拟深度相机 (Mock RGB-D)" if has_depth else "模拟彩色相机 (Mock RGB)"
                resolved_driver = "mock"
            else:
                hw_model = str(hw.get("detected_model") or "").strip()
                usb_model = str(getattr(matched_usb, "product_name", "")).strip() if matched_usb else ""
                cfg_model = str(c.product_name or "").strip()
                if hw_model:
                    model_name = hw_model
                elif usb_model:
                    model_name = usb_model
                elif cfg_model.lower() in ("orbbec(r) gemini(tm)", "orbbec gemini", "gemini", "orbbec"):
                    model_name = "Orbbec RGB-D"
                elif cfg_model:
                    model_name = cfg_model
                elif c.driver.startswith("orbbec") and resolve_orbbec_model is not None:
                    model_name, _ = resolve_orbbec_model("2bc5", "", c.driver)
                else:
                    model_name = "USB UVC Camera"
                resolved_driver = (
                    str(hw.get("detected_driver") or "").strip()
                    or (getattr(matched_usb, "recommended_driver", "") if matched_usb else "")
                    or c.driver
                )

            out.append(
                {
                    "cam_id": c.cam_id,
                    "role": c.role,
                    "mount_slot": c.mount_slot,
                    "driver": resolved_driver,
                    "configured_driver": c.driver,
                    "product_name": model_name,
                    "detected_model": model_name,
                    "has_depth": has_depth,
                    "active": c.cam_id in active_ids,
                    "is_mock": is_mock,
                    "width": int(c.width),
                    "height": int(c.height),
                    "fps": int(c.fps),
                    "serial": str(hw.get("serial") or (getattr(matched_usb, "serial", "") if matched_usb else "") or c.serial),
                    "usb_port": str(hw.get("usb_port") or (getattr(matched_usb, "usb_port", "") if matched_usb else "") or c.usb_port),
                    "device": str(hw.get("device") or (getattr(matched_usb, "device", "") if matched_usb else "") or c.device),
                    "vendor_id": str(hw.get("vendor_id") or (getattr(matched_usb, "vendor_id", "") if matched_usb else "")),
                    "product_id": str(hw.get("product_id") or (getattr(matched_usb, "product_id", "") if matched_usb else "")),
                }
            )
        return out

    def _get_wrist_camera_info(self, *, refresh_usb: bool = True) -> dict[str, Any]:
        cams = self._get_cameras_info(refresh_usb=refresh_usb)
        cam = next(
            (c for c in cams if c.get("cam_id") == "wrist_rgbd" or c.get("mount_slot") == "wrist" or c.get("role") == "eye_in_hand"),
            None,
        )
        if cam is None and cams:
            cam = cams[0]
        if cam is not None:
            return cam
        is_mock = bool(getattr(self.bridge, "mock_sensors", False))
        fallback_name = "模拟深度相机 (Mock RGB-D)" if is_mock else "腕部深度相机"
        return {
            "cam_id": "wrist_rgbd",
            "role": "eye_in_hand",
            "mount_slot": "wrist",
            "driver": "mock" if is_mock else "orbbec",
            "product_name": fallback_name,
            "detected_model": fallback_name,
            "has_depth": True,
            "active": False,
            "is_mock": is_mock,
        }

    def _format_wrist_camera_name(self, *, refresh_usb: bool = True) -> str:
        info = self._get_wrist_camera_info(refresh_usb=refresh_usb)
        return str(info.get("detected_model") or info.get("product_name") or "腕部深度相机")

    def _format_cameras_summary_lines(self, *, refresh_usb: bool = True) -> list[str]:
        cams = self._get_cameras_info(refresh_usb=refresh_usb)
        if not cams:
            return ["- 当前配置中暂无已注册相机。"]
        slot_names = {"wrist": "腕部 · 眼在手上", "front": "前置 · 眼在手外", "side": "侧视 · 眼在手外", "overhead": "顶视 · 眼在手外"}
        lines: list[str] = []
        for c in cams:
            slot_cn = slot_names.get(str(c.get("mount_slot", "")), str(c.get("role", "")))
            model = str(c.get("detected_model") or c.get("product_name") or "未知型号")
            kind_txt = "RGB-D 深度" if c.get("has_depth") else "UVC 彩色"
            state_txt = "模拟源 (Mock)" if c.get("is_mock") else ("在线采集" if c.get("active") else "已配置未打开")
            port_txt = f" · USB `{c['usb_port']}`" if c.get("usb_port") else ""
            sn_txt = f" · SN:`{c['serial']}`" if c.get("serial") else ""
            lines.append(
                f"- **{c['cam_id']}**（{slot_cn}）：`{model}` · {kind_txt} · "
                f"{c.get('width', 0)}×{c.get('height', 0)}@{c.get('fps', 0)}fps · {state_txt}{port_txt}{sn_txt}"
            )
        return lines

    def _build_palm_project_guide(self, *, include_launch_hint: bool = False) -> str:
        wrist_cam = self._format_wrist_camera_name(refresh_usb=True)
        guide = (
            "### 机械臂手掌追踪项目（palm_follow_v14）\n"
            f"**项目简介**：基于当前识别到的腕部深度相机 **`{wrist_cam}`**，结合 MediaPipe 手掌关键点检测 + 4 层深度安全滤波 + 世界系卡尔曼滤波 + PBVS 视觉伺服，"
            "驱动 B601-RS 机械臂实时跟随手掌运动并支持手指捏合控制 J7 夹爪，同时在左侧 **「3D 数字孪生」** 同步展示机械臂状态。\n\n"
            "**使用步骤**：\n"
            "1. **准备与标定**：确认顶部 48V 电机已使能、周围 **0.6 m** 无障碍；首次或更换硬件可先对我说 **「我要设置home位置」**、**「我要设置夹爪开合」** 或 **「我要做摄像头手眼标定」**。\n"
            "2. **批准并回 HOME 待命**：批准启动后，机械臂会先平滑移动到 **HOME 位置** 保持待命（此时暂不跟随）。\n"
            f"3. **空格键启动 / 暂停追踪**：将手掌伸入 **`{wrist_cam}`** 视野内（建议 0.35 m），按键盘 **空格键 (`Space`)** 启动实时追踪；过程中随时再按 **空格键 (`Space`)** 暂停或恢复。\n"
            "4. **安全停止**：随时说 **「停止追踪」** 或点击停止退出；紧急情况按 **`Pause` / `F12`** 或说 **「立刻急停」**（L0 重力保持防坠臂）。"
        )
        if include_launch_hint:
            guide += "\n\n如需直接启动，请对我说 **「我想做机械臂追踪手掌」** 或点击下方 **「手掌追踪」**。"
        return guide

    def _check_reflex(self, message: str) -> tuple[str, str] | None:
        low = message.strip().lower()
        # E-Stop ALWAYS fires (fail-safe: never suppressed by phrasing)
        if emergency(message):
            st = self.bridge.trigger_estop(source="agent_reflex")
            self.clear_teach_approval()
            self.engine.cancel()
            if self._on_estop is not None:
                try:
                    self._on_estop()
                except Exception:
                    pass
            if getattr(st, "rt_connected", True) is False or getattr(st, "estop_latched", True) is False:
                return "estop_unconfirmed", "未收到实时控制器的急停锁存回执，请核对现场急停装置。"
            return "estop", f"已触发 L0 全局急停锁存（模式={st.active_mode.name}）。"
        # Non-estop physical reflexes must NOT trigger on questions or negations
        if _has_non_action_marker(low) or non_action(low):
            return None
        # Explicit Skills Library launches (`[skill:<name>]`) open interactive approval cards;
        # never let a skill slug (e.g. `safe_home_parking`) fire an unapproved physical reflex.
        if low.startswith("[skill:"):
            return None
        if normalized(low) in RESET:
            return "local_confirmation_required", "急停复位请在本机确认卡操作。"
        if self.bridge.backend_name == "real":
            if any(tok in low for tok in REFLEX_PAUSE_TOKENS):
                self.engine.pause()
                return "pause_graph", "已请求暂停，请核对任务状态。"
            if any(tok in low for tok in REFLEX_CANCEL_TOKENS):
                self.engine.cancel()
                return "cancel_graph", "已请求中止任务。"
            return None
        if re.sub(r"^(?:请|帮我|请帮我|现在|马上|立即)+", "", normalized(low)) in REFLEX_HOME_TOKENS:
            self.engine.cancel()
            try:
                st = self.bridge.safe_home(disable_on_done=False)
            except RuntimeError as exc:
                return "safe_home_failed", f"安全回零未启动：{exc}"
            if st.estop_latched:
                return "safe_home_failed", f"安全回零已触发保护急停：{st.estop_source}"
            return "safe_home", f"已触发 L0 安全回零（模式={st.active_mode.name}）。"
        if any(tok in low for tok in ("退出重力补偿", "关闭重力补偿", "停止重力补偿", "锁定重力补偿", "结束重力补偿")):
            calib_ops = self._ops.get("calib_ops")
            if calib_ops is not None and hasattr(calib_ops, "exit_gravity_comp_test"):
                try:
                    calib_ops.exit_gravity_comp_test()
                except Exception:
                    self.bridge.set_free_teach(False)
            else:
                self.bridge.set_free_teach(False)
            return "exit_gravity_comp", "已安全退出重力补偿测试并原地平滑锁紧在当前位置（HOLD_GRAVITY，不下坠）。"
        if any(tok in low for tok in REFLEX_PAUSE_TOKENS):
            self.engine.pause()
            return "pause_graph", "已暂停当前任务图执行（说「继续执行」可恢复，或说「取消任务」中止）。"
        if any(tok in low for tok in REFLEX_RESUME_TOKENS):
            self.engine.resume()
            return "resume_graph", "已恢复当前任务图执行。"
        if any(tok in low for tok in REFLEX_CANCEL_TOKENS):
            self.engine.cancel()
            return "cancel_graph", "已中止当前运行中的混合任务图。"
        return None

    def _camera_or_palm_info(self, low: str):
        is_neg_or_q = _has_non_action_marker(low)
        # ── 2. Read-only Telemetry / Camera / Palm Guide / Motor / Doctor / Episode / RL Queries ──
        if (
            any(
                k in low
                for k in (
                    "什么相机",
                    "相机型号",
                    "摄像头型号",
                    "识别相机",
                    "识别当前相机",
                    "识别我连接的相机",
                    "连接的相机",
                    "有哪些相机",
                    "什么摄像头",
                    "哪个相机",
                    "查看相机",
                    "查看摄像头",
                    "检测相机",
                    "camera model",
                    "which camera",
                    "what camera",
                    "connected camera",
                )
            )
            or (
                any(cam_w in low for cam_w in ("相机", "摄像头"))
                and any(q in low for q in ("什么型号", "什么品牌", "型号", "识别", "连接的"))
                and not any(ex in low for ex in ("手眼", "标定", "calibration"))
            )
        ):
            cams = self._get_cameras_info(refresh_usb=True)
            wrist_cam = self._format_wrist_camera_name(refresh_usb=False)
            lines = "\n".join(self._format_cameras_summary_lines(refresh_usb=False))
            reply = f"### 当前已识别相机硬件（主腕部相机：`{wrist_cam}`）\n{lines}"
            return (reply, "camera_model_query", {"cameras": cams, "wrist_camera": wrist_cam})

        # Read-only palm tracking project intro & steps (when user asks what it is / how to use it)
        _q_palm_explicit_hw = any(k in low for k in ("从动臂", "arm102", "主从", "joycon", "joy-con", "xbox", "手柄", "gamepad", "手机", "mobile"))
        _q_palm_intent = any(v in low for v in ("追踪", "跟踪", "跟随", "跟着", "track", "follow")) and any(
            n in low for n in ("手掌", "掌心", "手势", "手部", "我的手", "palm", "hand")
        )
        _q_palm_kw = any(
            k in low
            for k in (
                "手掌跟随",
                "手掌视觉追踪",
                "手掌追踪",
                "视觉追踪",
                "手势追踪",
                "手势跟随",
                "掌心跟随",
                "掌心追踪",
                "手部追踪",
                "手部跟随",
                "视觉伺服",
                "palm follow",
                "palm tracking",
                "palm vision",
                "hand tracking",
            )
        )
        _palm_exec_verbs = ("启动", "开始", "我想做", "帮我做", "运行", "执行", "打开", "开启", "停止", "暂停", "恢复", "继续", "退出", "关闭")
        _palm_info_markers = ("介绍", "简介", "说明", "步骤", "怎么用", "如何使用", "是什么", "guide", "tutorial", "how to")
        if (
            (_q_palm_intent or _q_palm_kw)
            and not _q_palm_explicit_hw
            and (is_neg_or_q or any(k in low for k in _palm_info_markers))
            and not any(v in low for v in _palm_exec_verbs)
        ):
            return (
                self._build_palm_project_guide(include_launch_hint=True),
                "palm_follow_v14_guide",
                {"wrist_camera": self._format_wrist_camera_name(refresh_usb=False)},
            )

        return None

    def _handle_operational_command(
        self,
        message: str,
        execution_mode: ExecutionMode,
        *,
        turn_id: str,
        t0: float,
    ) -> AgentTurnResponse | None:
        """Handle direct voice/text control over all ReBot Hub platform subsystems & hands-free approval."""
        text = message.strip()
        low = text.lower()
        is_neg_or_q = _has_non_action_marker(low)

        def _make_resp(
            reply: str,
            *,
            action: str,
            tier: str = "habit",
            backend: str = "agent_ops",
            extra: dict[str, Any] | None = None,
            proposed_graph: HybridTaskGraphSpec | None = None,
            approval_card: UICardSchema | None = None,
        ) -> AgentTurnResponse:
            resp = AgentTurnResponse(
                turn_id=turn_id,
                tier=tier,
                reply=reply,
                backend_used=backend,
                reflex_action=action,
                proposed_graph=proposed_graph,
                approval_card=approval_card,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                extra=extra or {},
            )
            self.memory.append_turn("assistant", reply, {"tier": tier, "action": action})
            return resp

        # ── 1. Capability Help Menu (read-only, allowed even with question markers) ──
        if any(k in low for k in ("你能做什么", "支持哪些指令", "支持哪些功能", "语音命令列表", "功能列表", "help commands")):
            reply = (
                "你可以直接通过**语音或文字**让我控制 ReBot Hub 的全部核心能力：\n"
                "- **安全与审批**：`立刻急停`、`解除急停`、`安全归位`、`暂停任务`、`继续执行`、`取消任务`、`确认执行`（免鼠标批准待执行任务图）\n"
                "- **电机与体检**：`使能电机`、`关闭电机`、`当前机械臂状态/温度/位姿`、`扫描电机/电机自检`、`系统体检`\n"
                "- **感知与追踪**：`观察桌面`、`扫描桌面并建模障碍物`、`追踪目标`、`开启/关闭世界监听`、`开启/关闭避障`\n"
                "- **抓取与力控**：`抓蓝色杯子放到托盘（轻一点）`、`整理桌面`、`执行恒力擦拭`、`柔顺轻放`、`递给我`\n"
                "- **手掌追踪与孪生**：`我想做机械臂追踪手掌`（先到 HOME 后按 **Space** 启动/暂停）、`开始追踪`、`暂停追踪`、`我想做数字孪生控制机械臂`\n"
                "- **夹爪与微调**：`闭合夹爪`、`张开夹爪`、`夹爪开到150度`、`抬臂准备`、`向上/下/左/右/前/后微调5度`、`1号关节转10度`\n"
                "- **标定与示教**：`我要设置home位置`、`我要设置夹爪开合`、`我要做摄像头手眼标定`、`自动重力与摩擦辨识`、`触觉归零`、`开始/停止拖动示教`\n"
                "- **录包与 AI 训练**：`开始录包`、`停止录包`、`导出 LeRobot 数据集`、`查看 RL 策略`、`启动 RL 训练`、`开启/停止遥操`"
            )
            return _make_resp(reply, action="help_capabilities", tier="reflex", backend="agent_help")

        info = self._camera_or_palm_info(low)
        if info:
            return _make_resp(info[0], action=info[1], extra=info[2])

        if any(k in low for k in ("系统体检", "硬件体检", "运行doctor", "运行 doctor", "环境诊断")):
            pctx = PluginExecutionContext(
                bridge=self.bridge,
                belief=self.belief,
                profile=self.profile,
                vram=self.vram,
                execution_mode=execution_mode,
            )
            pres = self.registry.execute_plugin("calibration.doctor", pctx, {})
            return _make_resp(f"已完成系统硬件体检：{pres.summary}", action="doctor", extra=pres.data)

        if any(k in low for k in ("当前状态", "关节角度", "机械臂状态", "机械臂位置", "tcp位姿", "tcp 位姿", "电机温度", "触觉读数", "夹爪角度")):
            js = self.bridge.read_joint_state() or self.belief.joint_state
            tac = self.bridge.read_tactile() or self.belief.tactile
            sf = self.bridge.get_safety_status()
            wrist_info = self._get_wrist_camera_info(refresh_usb=True)
            wrist_name = str(wrist_info.get("detected_model") or wrist_info.get("product_name") or "腕部深度相机")
            wrist_state = "模拟源" if wrist_info.get("is_mock") else ("在线" if wrist_info.get("active") else "未启动")
            q_deg = ", ".join(f"J{i+1}:{x * 57.2958:.1f}°" for i, x in enumerate(js.q_act_rad[:6]))
            max_t = max(js.t_mos_c) if js.t_mos_c else 0.0
            reply = (
                f"当前机械臂状态（后端=`{self.bridge.backend_name}`，模式=`{sf.active_mode.name}`，"
                f"使能=`{'ON' if sf.motors_enabled else 'OFF'}`，急停=`{'锁存' if sf.estop_latched else '正常'}`）：\n"
                f"- **关节角**：{q_deg}\n"
                f"- **TCP 坐标**：({js.tcp_pos_m[0]:.3f}, {js.tcp_pos_m[1]:.3f}, {js.tcp_pos_m[2]:.3f}) m · **夹爪**：{js.gripper_deg:.1f}° · **最高 MOS 温度**：{max_t:.1f} °C\n"
                f"- **腕部相机**：`{wrist_name}`（{wrist_state}）\n"
                f"- **双指触觉**：{'在线' if tac.sensor_ok else '离线'}（总力={tac.total_force_adc:.1f}，左={tac.left_force_adc:.1f}，右={tac.right_force_adc:.1f}，峰值={tac.peak_cell_adc:.1f}）"
            )
            return _make_resp(reply, action="robot_status_query")

        if any(k in low for k in ("扫描电机", "电机自检", "检查电机", "电机状态", "scan motor")):
            motors = self._ops.get("motors")
            if motors is not None:
                ch = self.profile.primary_robot().can_channel
                if any(k in low for k in ("自检", "检查")):
                    res = motors.self_check_arm(channel=ch)
                    reply = f"7 轴电机自检完成：passed={res.get('passed')}，在线={res.get('online_count', '?')}/7，摘要={res.get('summary', '')}"
                else:
                    res = motors.scan_bus(channel=ch)
                    reply = f"CAN 总线 ({ch}) 扫描完成：来源={res.get('source')}，检测到 {res.get('detected_count', 0)} 个电机。{res.get('hint', '')}"
                return _make_resp(reply, action="motor_diagnostics", extra=res)

        _teach_list_hit = any(k in low for k in ("查看示教", "示教列表", "有哪些示教", "示教记录")) or (
            "示教路径" in low and not any(v in low for v in ("运行", "执行", "回放", "重跑", "开始", "删除", "命名为", "保存为"))
        )
        if _teach_list_hit:
            teach = self._ops.get("teach")
            if teach is not None and hasattr(teach, "list_named_paths"):
                named = teach.list_named_paths()
                pdir = str(teach.path_store.root_dir)
                if named:
                    preview = "、".join(
                        f"`{p['name']}` ({p.get('frame_count', 0)}帧, {p.get('duration_s', 0)}s)"
                        for p in named[:8]
                    )
                    return _make_resp(
                        f"已保存 {len(named)} 条命名示教路径（目录：`{pdir}`）：{preview}。说「运行示教路径 <名称>」即可预览并回放。",
                        action="teach_list",
                        extra={"paths_dir": pdir, "paths": named},
                    )
            mlops = self._ops.get("mlops")
            if mlops is not None:
                eps = mlops.store.list_episodes()
                if not eps:
                    return _make_resp("当前暂无已保存的拖动示教路径，你可以说「开始拖动示教」来录制第一条。", action="teach_list")
                preview = "、".join(f"`{e.episode_id}` ({e.task}, {e.frame_count}帧)" for e in eps[:6])
                return _make_resp(f"已保存 {len(eps)} 条示教轨迹：{preview}。说「回放示教轨迹」即可回放最新一条。", action="teach_list")

        if any(k in low for k in ("查看rl", "查看 rl", "rl策略", "rl 策略", "训练模型", "检查点列表", "强化学习状态")):
            rl = self._ops.get("rl")
            if rl is not None:
                ckpts = rl.list_checkpoints()
                if not ckpts:
                    return _make_resp("当前暂无已训练的 RL 策略检查点。说「启动 RL 训练」即可在后台开始 Sim2Real PPO/SAC 训练。", action="rl_status")
                preview = "、".join(f"`{c.checkpoint_id}` ({c.engine}, pass={c.gauntlet_passed})" for c in ckpts[:5])
                return _make_resp(f"当前已有 {len(ckpts)} 个 RL 策略检查点：{preview}。", action="rl_status")

        # All mutating / actuation commands below must NOT trigger on questions or negations
        if is_neg_or_q:
            return None

        # ── 3. Hands-Free Verbal Approval / Rejection of Most Recent Pending Action ──
        pending = self.pending_teach_replay
        decision = low.strip(" 。！!.")
        if pending and decision in (*_REJECT_TOKENS, "取消回放", "取消示教回放", "取消"):
            self.clear_teach_approval(pending["card_id"])
            return _make_resp(f"已取消回放示教路径 `{pending['name']}`。", action="teach_replay_cancelled")
        if self.bridge.backend_name == "real":
            return _make_resp("真机动作请使用本机确认卡。", action="local_confirmation_required")
        if pending and decision in _APPROVE_TOKENS:
            mode = execution_mode
            if self.bridge.backend_name == "real" and mode == ExecutionMode.SIM_RUN:
                mode = ExecutionMode.REAL_DRY_RUN
            result = self.run_teach_approval(pending["card_id"], mode)
            if not result.get("ok"):
                return _make_resp(f"无法回放示教路径：{result.get('detail') or result.get('error')}",
                                  action="teach_replay_failed", extra=result)
            if result.get("dry_run"):
                msg = f"已生成 `{pending['name']}` 的 3D 影子预演，未发送运动指令。"
            elif result.get("started"):
                msg = f"已启动示教路径 `{pending['name']}`，Space 暂停或继续，Esc 中止。"
            else:
                msg = f"已完成示教路径 `{pending['name']}` 的回放。"
            return _make_resp(msg, action="teach_replay", extra=result)

        if self.pending_graphs and self._last_pending_approval_kind == "graph" and approves(low):
            latest_gid = list(self.pending_graphs.keys())[-1]
            pending_g = self.pending_graphs[latest_gid]
            if (
                self.bridge.backend_name == "real"
                and execution_mode in (ExecutionMode.REAL_AUTO, ExecutionMode.REAL_STEP)
                and not self.bridge.get_safety_status().motors_enabled
            ):
                return _make_resp(
                    f"待执行任务图 `{latest_gid}` 需要实机运动，但当前 48V 电机未使能。请先说「确认使能实机电机」（或在左侧安全栏开启电机），然后再说「确认执行」。",
                    action="approve_blocked_motors_disabled",
                    extra={"graph_id": latest_gid},
                )
            try:
                res = self.approve_and_run(latest_gid, execution_mode=execution_mode)
            except (ValueError, RuntimeError) as exc:
                return _make_resp(
                    f"待执行任务图 `{latest_gid}` 暂无法启动：{exc}",
                    action="approve_blocked",
                    extra={"graph_id": latest_gid, "open_panel": "calib" if "right_wall" in str(exc) else "graph"},
                )
            return _make_resp(
                f"已口头批准并启动任务图 `{pending_g.graph_id}`（{len(pending_g.nodes)} 节点，模式=`{execution_mode.value}`，run_id=`{res['run_id']}`）。运行中随时可说「暂停任务」或「立刻急停」。",
                action="approve_pending_graph",
                extra={"approved_run_id": res["run_id"], "graph_id": pending_g.graph_id},
            )

        if self.pending_graphs and normalized(low) in _REJECT_TOKENS:
            latest_gid = list(self.pending_graphs.keys())[-1]
            self.pending_graphs.pop(latest_gid, None)
            return _make_resp(f"已取消待审批任务图 `{latest_gid}`。", action="reject_pending_graph")

        # ── 4. Motor Enable / Disable (Drop-Proof Safety Guarded) ──
        if any(k in low for k in ("使能电机", "开启电机", "电机上电", "打开使能", "enable motor")):
            if self.bridge.backend_name == "real" and not any(c in low for c in ("确认", "确定", "confirm")):
                return _make_resp(
                    "⚠️ 当前处于 **实机 48V 模式**。请确认机械臂周围 0.6 m 内无人员与障碍物，然后说出 **「确认使能实机电机」** 完成上电使能。",
                    action="enable_motors_confirm_required",
                )
            try:
                st = self.bridge.enable_motors()
            except RuntimeError as exc:
                return _make_resp(f"电机使能失败：{exc}", action="enable_motors_failed")
            return _make_resp(
                f"电机已使能（后端=`{self.bridge.backend_name}`，模式=`{st.active_mode.name}`）。无抱闸安全守护与 `Pause`/`F12` 急停已激活。",
                action="enable_motors",
            )

        if any(k in low for k in ("失能电机", "关闭电机", "电机下电", "关闭使能", "disable motor")):
            self.engine.cancel()
            try:
                st = self.bridge.disable_motors(confirm_viscous_disable=False)
            except RuntimeError as exc:
                return _make_resp(
                    f"当前无法直接自动失能：{exc}",
                    action="disable_motors_confirm_required",
                )
            return _make_resp(
                f"已执行安全停靠并失能电机（当前模式=`{st.active_mode.name}`，使能=`{st.motors_enabled}`）。",
                action="disable_motors",
            )

        # ── 5. MCAP Blackbox Recording ──
        recorder = self._ops.get("recorder")
        if recorder is not None:
            if any(k in low for k in ("开始录包", "开始录制", "录制mcap", "录制 mcap", "start record")):
                if recorder.is_recording:
                    return _make_resp("黑盒 MCAP 录制已在运行中，说「停止录包」可保存退出。", action="mcap_already_recording")
                out_path = recorder.start(tag="voice_agent")
                return _make_resp(f"已开始同步录制黑盒 MCAP（文件：`{out_path.name}`），说「停止录包」即可停止保存。", action="mcap_record_start")
            if any(k in low for k in ("停止录包", "停止录制", "结束录包", "结束录制", "stop record")):
                if not recorder.is_recording:
                    return _make_resp("当前未在录制 MCAP。", action="mcap_not_recording")
                info = recorder.stop()
                return _make_resp(
                    f"已停止并保存黑盒 MCAP：`{info.get('file_id', '')}`（共 {info.get('message_count', 0)} 条消息，时长 {info.get('duration_s', 0):.1f}s）。",
                    action="mcap_record_stop",
                    extra=info,
                )

        # ── 6. Kinesthetic Free-Teach & Named-Path Replay ──
        teach = self._ops.get("teach")
        vg_ops_cur = self._ops.get("vision_grasp_ops")
        vg_sess_cur = (
            vg_ops_cur.get_vision_grasp_session()
            if vg_ops_cur is not None and hasattr(vg_ops_cur, "get_vision_grasp_session")
            else {}
        )
        teach_st_cur = teach.status_dict() if (teach is not None and hasattr(teach, "status_dict")) else {}
        teach_state_cur = str(teach_st_cur.get("state") or "idle")
        teach_active = bool(teach_st_cur.get("active", False)) or teach_state_cur in ("armed", "recording", "paused", "naming")
        vg_owns_drag = (
            bool(vg_sess_cur.get("pose_drag_active", False))
            or (bool(vg_sess_cur.get("active", False)) and not teach_active)
            or ("位姿" in low)
            or ("观测" in low)
        ) and not any(k in low for k in ("示教", "轨迹", "关键点", "teach", "lerobot"))
        if teach is not None and not vg_owns_drag:
            # 6a. Handle custom naming while session is in 'naming' state
            if teach_state_cur == "naming":
                if any(k in low for k in ("取消保存", "放弃示教", "不要了", "丢弃")):
                    res = teach.discard_session()
                    self._pending_duplicate_teach_name = ""
                    return _make_resp("已放弃本次示教草稿并回到空闲状态。", action="teach_discard", extra=res)
                if any(k in low for k in ("覆盖保存", "确认覆盖", "直接覆盖")) and self._pending_duplicate_teach_name:
                    dup_name = self._pending_duplicate_teach_name
                    res = teach.save_named_path(dup_name, overwrite=True)
                    self._pending_duplicate_teach_name = ""
                    if res.get("ok"):
                        meta = res.get("path") or {}
                        return _make_resp(
                            f"已覆盖保存示教路径 `{meta.get('name', dup_name)}` 至 `{res.get('file_path', '')}`。",
                            action="teach_save",
                            extra=res,
                        )
                    return _make_resp(f"覆盖保存失败：{res.get('error')}", action="teach_save_failed", extra=res)
                m_name = re.search(r"(?:命名为|保存为|存为|叫作?|路径名[为是]?|名字[叫为是]?)\s*[:：]?\s*[\"“'‘]?([^\"”'’。！!，,]+)", text.strip())
                if m_name:
                    raw_nm = m_name.group(1).strip()
                    try:
                        res = teach.save_named_path(raw_nm, overwrite=False)
                    except (ValueError, RuntimeError) as exc:
                        return _make_resp(f"路径名无效：{exc}", action="teach_save_failed")
                    if not res.get("ok") and res.get("error") == "name_exists":
                        self._pending_duplicate_teach_name = str(res.get("name") or raw_nm)
                        return _make_resp(
                            f"示教路径 `{self._pending_duplicate_teach_name}` 已存在。请说「覆盖保存」，或换一个名字（如「命名为 新名称」）。",
                            action="teach_save_conflict",
                            extra=res,
                        )
                    if res.get("ok"):
                        self._pending_duplicate_teach_name = ""
                        meta = res.get("path") or {}
                        return _make_resp(
                            f"已保存示教路径 `{meta.get('name', raw_nm)}`（{meta.get('frame_count', 0)} 帧，{meta.get('duration_s', 0)}s）至 `{res.get('file_path', '')}`。之后随时可说「运行示教路径 {meta.get('name', raw_nm)}」自动复现。",
                            action="teach_save",
                            extra=res,
                        )

            # 6b. Start interactive drag-teach session (locked 'armed' state + TeachPathCard)
            if not any(k in low for k in ("停止", "结束", "退出", "回放", "运行", "取消", "放弃")) and any(k in low for k in ("开始拖动示教", "开始拖动", "开始示教", "拖动示教", "示教一条路径", "我要示教", "零力拖动", "进入拖动", "start teach")):
                try:
                    st = teach.open_session()
                except (ValueError, RuntimeError) as exc:
                    return _make_resp(f"无法开启拖动示教：{exc}", action="teach_start_failed")
                self.clear_teach_approval()
                self._pending_duplicate_teach_name = ""
                card = self.tool_registry.build_teach_session_card(st)
                ev_hint = "全局键盘监听已开启（窗口失焦也可用）" if st.get("evdev_active") else "当前使用界面内快捷键（点击按钮或聚焦窗口即可）"
                return _make_resp(
                    f"已进入**拖动示教待命状态**（机械臂已锁死保位，`{ev_hint}`）：\n"
                    "- 按 **`Space`**：开始拖动 / 暂停锁死 / 继续拖动\n"
                    "- 按 **`G`**：切换夹爪张开/闭合（暂停时按会自动原地录制 0.6s 夹爪动作）\n"
                    f"- 按 **`Enter`**：结束示教并输入自定义路径名称保存（目录：`{st.get('paths_dir', '')}`）\n"
                    "- 按 **`F12` / `Pause`**：随时硬件级急停",
                    action="teach_start",
                    extra={"free_teach": st},
                    approval_card=card,
                )

            if any(k in low for k in ("记录关键点", "标记关键点", "打标关键点", "mark waypoint")):
                res = teach.mark_waypoint(label="voice_keyframe")
                return _make_resp(f"已记录示教关键点 #{res.get('waypoint_count', 1)}。", action="teach_waypoint", extra=res)

            if any(k in low for k in ("停止示教", "结束示教", "结束拖动示教", "保存示教", "停止拖动", "退出拖动", "stop teach")):
                if teach_state_cur in ("armed", "recording", "paused") and not bool(getattr(teach, "_legacy_mode", False)):
                    try:
                        res = teach.finish_session(source="agent")
                    except RuntimeError as exc:
                        return _make_resp(f"无法结束示教：{exc}", action="teach_stop_failed")
                    if not res.get("ok"):
                        return _make_resp(
                            f"示教已结束但未录到有效帧：{res.get('detail') or res.get('error')}",
                            action="teach_stop",
                            extra=res,
                        )
                    return _make_resp(
                        f"已结束示教并锁死机械臂（共 {res.get('frame_count', 0)} 帧，{res.get('duration_s', 0)}s）。请在卡片中输入名称保存，或直接说「命名为 <你的路径名>」。",
                        action="teach_stop",
                        extra=res,
                    )
                if not teach_st_cur.get("legacy_mode"):
                    return _make_resp("请保存或放弃当前草稿。" if teach_state_cur == "naming" else "没有正在录制的示教。",
                                      action="teach_stop")
                res = teach.stop_and_save()
                ep_info = res.get("episode") or {}
                ep_id = ep_info.get("episode_id") or res.get("episode_id", "")
                n_frames = ep_info.get("frame_count", res.get("frame_count", 0))
                return _make_resp(
                    f"已退出拖动示教并保存轨迹 `{ep_id}`（共 {n_frames} 帧）。说「回放示教轨迹」可复现，或说「导出 LeRobot 数据集」用于训练。",
                    action="teach_stop",
                    extra=res,
                )

            # 6c. Named path replay proposal (with exact/fuzzy matching + RightWall check + TeachPathCard)
            m_rep = re.search(
                r"(?:运行|执行|回放|重跑)\s*(?:示教)?(?:路径|轨迹)\s*[:：]?\s*[\"“'‘]?([^\"”'’。！!，,]+)",
                text.strip(),
            ) or re.search(
                r"把\s*[\"“'‘]?([^\"”'’。！!，,]+?)(?:的)?(?:示教)?(?:路径|轨迹)?\s*(?:再)?(?:自动)?(?:跑|运行|执行|回放)(?:一遍|一次)",
                text.strip(),
            ) or re.search(
                r"再跑一遍\s*[\"“'‘]?([^\"”'’。！!，,]+)",
                text.strip(),
            )
            if m_rep:
                cand_q = m_rep.group(1).strip()
                if cand_q and cand_q not in ("轨迹", "示教", "示教轨迹", "示教路径", "演示"):
                    tres = self.tool_registry._propose_teach_path_replay({"path_name": cand_q}, execution_mode)
                    if tres.ok and tres.card is not None:
                        return _make_resp(
                            f"{tres.summary}\n可点击卡片中的「3D 影子预演」或「批准并运行」，也可以直接说 **「确认执行」**。",
                            action="teach_replay_proposed",
                            extra=tres.data,
                            approval_card=tres.card,
                        )
                    return _make_resp(tres.summary, action="teach_replay_failed", extra=tres.data)

            if any(k in low for k in ("回放示教", "回放轨迹", "回放演示", "复现示教", "replay teach", "replay episode")):
                named_list = teach.list_named_paths() if hasattr(teach, "list_named_paths") else []
                if named_list:
                    latest_name = str(named_list[0]["name"])
                    tres = self.tool_registry._propose_teach_path_replay({"path_name": latest_name}, execution_mode)
                    if tres.ok and tres.card is not None:
                        return _make_resp(
                            f"{tres.summary}\n可点击「3D 影子预演」或「批准并运行」，也可直接说 **「确认执行」**。",
                            action="teach_replay_proposed",
                            extra=tres.data,
                            approval_card=tres.card,
                        )
                    return _make_resp(tres.summary, action="teach_replay_failed", extra=tres.data)
                replay_mode = (
                    ExecutionMode.REAL_DRY_RUN
                    if self.bridge.backend_name == "real"
                    else execution_mode
                )
                res = teach.replay_episode(execution_mode=replay_mode)
                if not res.get("ok"):
                    return _make_resp(f"无法回放示教轨迹：{res.get('detail') or res.get('error')}", action="teach_replay_failed", extra=res)
                return _make_resp(
                    f"已回放示教轨迹 `{res.get('episode_id', '')}`（模式=`{replay_mode.value}`，{res.get('waypoints_replayed', 0)} 路点）。",
                    action="teach_replay",
                    extra=res,
                )

        # ── 7. CBF-QP Obstacle Shield, World Watcher & Teleop Control ──
        if any(k in low for k in ("开启避障", "打开避障", "开启cbf", "开启 cbf", "打开cbf", "打开 cbf")):
            pctx = PluginExecutionContext(bridge=self.bridge, belief=self.belief, profile=self.profile, vram=self.vram, execution_mode=execution_mode)
            pres = self.registry.execute_plugin("force.cbf_filter_toggle", pctx, {"enabled": True})
            return _make_resp(f"已开启 L0 100 Hz CBF-QP 实时避障护栏：{pres.summary}", action="cbf_enable")
        if any(k in low for k in ("关闭避障", "关掉避障", "关闭cbf", "关闭 cbf")):
            pctx = PluginExecutionContext(bridge=self.bridge, belief=self.belief, profile=self.profile, vram=self.vram, execution_mode=execution_mode)
            pres = self.registry.execute_plugin("force.cbf_filter_toggle", pctx, {"enabled": False})
            return _make_resp(f"已关闭 CBF-QP 避障护栏：{pres.summary}", action="cbf_disable")

        ww = self._ops.get("world_watcher")
        if ww is not None:
            if any(k in low for k in ("开启世界监听", "打开世界监听", "开启自动感知", "恢复自动扫描")):
                ww.set_enabled(True)
                return _make_resp("已开启 WorldWatcher 自动场景感知与障碍物更新。", action="world_watcher_on")
            if any(k in low for k in ("关闭世界监听", "暂停世界监听", "关闭自动感知", "暂停自动扫描")):
                ww.set_enabled(False)
                return _make_resp("已暂停 WorldWatcher 自动场景扫描。", action="world_watcher_off")

        palm_svc = self._ops.get("palm_v14")
        twin_svc = self._ops.get("twin_v15")

        if any(
            k in low
            for k in (
                "停止数字孪生控制",
                "退出数字孪生控制",
                "关闭数字孪生控制",
                "停止数字孪生遥操",
                "关闭数字孪生",
                "退出数字孪生",
                "stop digital twin",
                "stop twin teleop",
            )
        ):
            if twin_svc is not None:
                twin_svc.close()
            return _make_resp("已退出 v15 双向 3D 数字孪生控制并释放遥操租约。", action="digital_twin_v15_stop")

        if any(k in low for k in ("暂停手掌追踪", "暂停手掌跟随", "暂停视觉追踪", "暂停追踪", "暂停跟随", "pause palm", "pause tracking")):
            if palm_svc is not None:
                palm_svc.set_following(False)
            return _make_resp("已暂停 v14 手掌实时跟随（继续保持手掌监测与 3D 孪生画面，说「恢复追踪」即可继续）。", action="palm_follow_v14_pause")

        if any(k in low for k in ("恢复手掌追踪", "恢复手掌跟随", "恢复视觉追踪", "恢复追踪", "继续跟随", "resume palm", "resume tracking")) or (
            palm_svc is not None
            and getattr(palm_svc, "is_active", False)
            and any(k in low for k in ("开始追踪", "开始跟随", "启动追踪", "启动跟随", "start tracking"))
        ):
            if palm_svc is not None:
                palm_svc.set_following(True)
            return _make_resp("已启动 / 恢复 v14 手掌实时视觉伺服跟随（按 Space 可随时暂停）。", action="palm_follow_v14_resume")

        if any(
            k in low
            for k in (
                "停止手掌追踪",
                "停止手掌跟随",
                "停止视觉追踪",
                "关闭手掌追踪",
                "退出手掌追踪",
                "关闭视觉追踪",
                "停止追踪",
                "关闭追踪",
                "退出追踪",
                "停止跟随",
                "结束追踪",
                "stop tracking",
                "stop palm",
            )
        ):
            if palm_svc is not None:
                palm_svc.stop()
            thw = self._ops.get("teleop_hw")
            if thw is not None:
                thw.stop_stream()
            return _make_resp("已停止 v14 手掌视觉追踪与 3D 孪生跟随控制流。", action="palm_follow_v14_stop")

        if any(
            k in low
            for k in (
                "停止遥操",
                "关闭遥操",
                "解除遥操",
                "退出遥操",
                "stop teleop",
            )
        ):
            if palm_svc is not None:
                palm_svc.stop()
            if twin_svc is not None:
                twin_svc.close()
            thw = self._ops.get("teleop_hw")
            tdev = self._ops.get("teleop_devices")
            if thw is not None:
                thw.stop_stream()
            if tdev is not None:
                if hasattr(tdev, "disarm_all"):
                    tdev.disarm_all()
                elif hasattr(tdev, "on_estop"):
                    tdev.on_estop()
            return _make_resp("已停止并解除所有遥操、数字孪生控制与视觉追踪控制流。", action="teleop_stop")

        # Intent A0: TCP Fixed-Point Multi-Pose Control / Orbit (`teleop.tcp_pivot_orbit` & `TCP_PIVOT`)
        if any(
            k in low
            for k in (
                "停止tcp定点",
                "停止定点",
                "停止环绕",
                "停止多姿态",
                "stop tcp pivot",
                "stop pivot",
            )
        ):
            if self.bridge.get_tcp_pivot_status().get("active"):
                self.bridge.stop_tcp_pivot(return_to_anchor=True)
            elif twin_svc is not None and hasattr(twin_svc, "stop_tcp_pivot"):
                twin_svc.stop_tcp_pivot(return_to_anchor=True)
            return _make_resp(
                "已触发 TCP 定点运动沿定点平滑回正至初始锚点姿态后停止（夹爪保持闭合）。",
                action="tcp_pivot_stop",
            )

        if any(
            k in low
            for k in (
                "暂停tcp定点",
                "暂停定点",
                "暂停环绕",
                "pause tcp pivot",
            )
        ):
            if self.bridge.get_tcp_pivot_status().get("active"):
                self.bridge.toggle_tcp_pivot_pause(False)
            elif twin_svc is not None and hasattr(twin_svc, "toggle_tcp_pivot_pause"):
                twin_svc.toggle_tcp_pivot_pause(False)
            return _make_resp(
                "已原地平滑暂停 TCP 定点运动（按 Space 或说「继续TCP定点」恢复，按 Esc 回正停止）。",
                action="tcp_pivot_pause",
            )

        if any(
            k in low
            for k in (
                "恢复tcp定点",
                "继续tcp定点",
                "继续定点",
                "继续环绕",
                "resume tcp pivot",
            )
        ):
            if self.bridge.get_tcp_pivot_status().get("active"):
                self.bridge.toggle_tcp_pivot_pause(True)
            elif twin_svc is not None and hasattr(twin_svc, "toggle_tcp_pivot_pause"):
                twin_svc.toggle_tcp_pivot_pause(True)
            return _make_resp(
                "已恢复 TCP 定点多姿态持续巡游（按 Space 暂停，按 Esc 回正停止）。",
                action="tcp_pivot_resume",
            )

        is_tcp_pivot_twin = any(
            k in low
            for k in (
                "打开tcp定点",
                "手动tcp定点",
                "数字孪生tcp定点",
                "tcp定点控制",
                "tcp pivot control",
            )
        )
        if is_tcp_pivot_twin:
            g = HybridTaskGraphSpec(
                graph_id=f"graph_tcp_pivot_twin_{uuid.uuid4().hex[:6]}",
                execution_mode=execution_mode,
                nodes=[
                    TaskNodeSpec(
                        id="open_tcp_pivot_twin",
                        kind="action",
                        plugin="teleop.digital_twin_v15",
                        params={"action": "open", "mode": "TCP_PIVOT", "max_speed_deg_s": 25.0, "udp_bridge": False},
                    )
                ],
            )
            self._register_pending_graph(g)
            card = UICardSchema(
                card_id=f"approve_{g.graph_id}",
                card_type="ApprovalCard",
                title="开启 TCP 定点多姿态数字孪生控制台 (TCP_PIVOT)",
                summary="将在左侧「3D 数字孪生」打开 TCP 定点多姿态调姿面板（锁定当前 TCP 锚点，支持 Roll/Pitch/Yaw 滑块、虚拟 TCP 偏置及自动环绕预览）。",
                risk_tier=RiskTier.L2_REAL_MOTION,
                fields=[
                    {"name": "graph_id", "value": g.graph_id},
                    {"name": "controller", "value": "mujoco_teleop_v15"},
                    {"name": "mode", "value": "TCP_PIVOT"},
                ],
                actions=["approve_run", "cancel"],
            )
            return _make_resp(
                "已准备 **TCP 定点多姿态 (TCP_PIVOT)** 3D 数字孪生控制方案，请点击「批准执行」或说「确认执行」打开控制台。",
                action="tcp_pivot_twin_proposed",
                proposed_graph=g,
                approval_card=card,
            )

        is_tcp_pivot_orbit = any(
            k in low
            for k in (
                "tcp定点",
                "定点环绕",
                "定点多姿态",
                "围绕tcp",
                "tcp pivot",
                "tcp orbit",
            )
        )
        if is_tcp_pivot_orbit:
            if "螺旋" in low:
                pat = "spiral_cone"
            elif "左右" in low or "开弓" in low or "扭转" in low:
                pat = "sway_twist"
            elif "四叶" in low or "星形" in low:
                pat = "clover_star"
            elif "漫游" in low or "随机" in low:
                pat = "hemisphere_wander"
            elif "8字" in low or "figure8" in low:
                pat = "figure8"
            elif "三轴" in low or "分轴" in low:
                pat = "axis_demo"
            elif "圆锥" in low and "自转" not in low:
                pat = "cone_sweep"
            elif "锥面" in low:
                pat = "cone_roll"
            else:
                pat = "multi_pose_medley"
            g = HybridTaskGraphSpec(
                graph_id=f"graph_tcp_pivot_{uuid.uuid4().hex[:6]}",
                execution_mode=execution_mode,
                nodes=[
                    TaskNodeSpec(
                        id="tcp_pivot_orbit",
                        kind="action",
                        plugin="teleop.tcp_pivot_orbit",
                        params={
                            "pattern": pat,
                            "pitch_amp_deg": 24.0,
                            "yaw_amp_deg": 24.0,
                            "roll_amp_deg": 50.0,
                            "tcp_offset_m": 0.0,
                            "cycles": 1,
                            "period_s": 8.0,
                            "max_speed_rad_s": 0.45,
                            "auto_scale_amplitude": True,
                            "continuous": True,
                            "close_gripper": True,
                        },
                    )
                ],
            )
            self._register_pending_graph(g)
            card = UICardSchema(
                card_id=f"approve_{g.graph_id}",
                card_type="ApprovalCard",
                title="启动 TCP 定点多姿态持续巡游 (PolicyIK)",
                summary=f"将自动闭合夹爪并在当前空间锚点启动 {pat} 持续循环运动（Pitch/Yaw ±24°，Roll ±50°，按 Space 暂停/继续，按 Esc 平滑回正停止，模式={execution_mode.value}）。",
                risk_tier=RiskTier.L2_REAL_MOTION,
                fields=[
                    {"name": "graph_id", "value": g.graph_id},
                    {"name": "plugin", "value": "teleop.tcp_pivot_orbit"},
                    {"name": "pattern", "value": pat},
                ],
                actions=["approve_run", "cancel"],
            )
            return _make_resp(
                f"已规划 **TCP 定点多姿态持续巡游（{pat}，夹爪自动保持闭合）** 方案，请点击「批准执行」启动。启动后可随时按 **Space** 原地暂停/继续，按 **Esc** 或停止按钮沿定点平滑回正停止。",
                action="tcp_pivot_orbit_proposed",
                proposed_graph=g,
                approval_card=card,
            )

        # Intent A: Digital Twin Bidirectional Control (`mujoco_teleop_v15`)
        is_twin_control = (
            any(
                k in low
                for k in (
                    "数字孪生控制",
                    "数字孪生遥操",
                    "孪生控制机械臂",
                    "孪生控制",
                    "3d控制机械臂",
                    "3d数字孪生控制",
                    "mujoco控制",
                    "mujoco遥操",
                    "mujoco teleop",
                    "digital twin control",
                    "digital twin teleop",
                    "v15遥操",
                )
            )
            or (
                any(a in low for a in ("数字孪生", "3d孪生", "mujoco", "digital twin"))
                and any(b in low for b in ("控制", "遥操", "驱动", "联动", "拖动", "teleop", "control"))
            )
        )
        if is_twin_control:
            twin_mode = "JOINT" if any(k in low for k in ("关节", "滑块", "joint")) else "IK_3D"
            g = HybridTaskGraphSpec(
                graph_id=f"graph_twin_v15_{uuid.uuid4().hex[:6]}",
                execution_mode=execution_mode,
                nodes=[
                    TaskNodeSpec(
                        id="open_twin_v15",
                        kind="action",
                        plugin="teleop.digital_twin_v15",
                        params={"action": "open", "mode": twin_mode, "max_speed_deg_s": 25.0, "udp_bridge": False},
                    )
                ],
            )
            self._register_pending_graph(g)
            card = UICardSchema(
                card_id=f"approve_{g.graph_id}",
                card_type="ApprovalCard",
                title="开启双向 3D 数字孪生控制 (mujoco_teleop_v15)",
                summary=f"将在左侧「3D 数字孪生」打开可拖拽 3D 坐标轴手柄与虚拟臂控制台（默认 {twin_mode} 模式，≤8° 对齐保护，限速 25°/s）。开启后先在 3D 虚影中安全调姿，确认无误后再同步到真机执行。",
                risk_tier=RiskTier.L2_REAL_MOTION,
                fields=[
                    {"name": "graph_id", "value": g.graph_id},
                    {"name": "controller", "value": "mujoco_teleop_v15"},
                    {"name": "mode", "value": twin_mode},
                ],
                actions=["approve_run", "cancel"],
            )
            return _make_resp(
                "已准备 **mujoco_teleop_v15** 双向 3D 数字孪生控制方案，请点击「批准执行」或说「确认执行」打开 3D 控制台（随时可说「停止数字孪生控制」退出）。",
                action="digital_twin_v15_proposed",
                proposed_graph=g,
                approval_card=card,
            )

        # Intent B: Palm Visual Servoing (`palm_follow_v14` + live 3D Digital Twin)
        is_explicit_hw_teleop = any(k in low for k in ("从动臂", "arm102", "主从", "joycon", "joy-con", "xbox", "手柄", "gamepad", "手机", "mobile"))
        is_palm_intent = any(v in low for v in ("追踪", "跟踪", "跟随", "跟着", "track", "follow")) and any(
            n in low for n in ("手掌", "掌心", "手势", "手部", "我的手", "palm", "hand")
        )
        is_palm_kw = any(
            k in low
            for k in (
                "手掌跟随",
                "手掌视觉追踪",
                "手掌追踪",
                "视觉追踪",
                "手势追踪",
                "手势跟随",
                "掌心跟随",
                "掌心追踪",
                "手部追踪",
                "手部跟随",
                "视觉伺服",
                "palm follow",
                "palm tracking",
                "palm vision",
                "hand tracking",
            )
        )
        if (is_palm_intent or is_palm_kw) and not is_explicit_hw_teleop:
            is_real_dry = getattr(self.bridge, "backend_name", "") == "real" and execution_mode == ExecutionMode.REAL_DRY_RUN
            wrist_cam = self._format_wrist_camera_name(refresh_usb=True)
            guide_text = self._build_palm_project_guide(include_launch_hint=False)
            g = HybridTaskGraphSpec(
                graph_id=f"graph_palm_v14_{uuid.uuid4().hex[:6]}",
                execution_mode=execution_mode,
                nodes=[
                    TaskNodeSpec(
                        id="start_palm_v14",
                        kind="action",
                        plugin="visual_servo.palm_follow_v14",
                        params={
                            "action": "start",
                            "cam_id": "wrist_rgbd",
                            "distance_m": 0.35,
                            "enable_gripper": True,
                            "move_to_home": True,
                        },
                    )
                ],
            )
            self._register_pending_graph(g)
            card_actions = ["approve_run_real", "approve_run_sim", "cancel"] if is_real_dry else ["approve_run", "cancel"]
            card_summary = (
                f"相机：{wrist_cam} · 调用 palm_follow_v14 四层视觉伺服（MediaPipe + 4层深度保护 + 世界系KF + PBVS + 捏合夹爪），并在左侧「3D 数字孪生」实时同步。启动后机械臂会先平滑移动至 HOME 位并保持待命，按下空格键 (Space) 后才启动机械臂追踪。\n⚠️ 当前顶部为 REAL_DRY_RUN：可选「启动真机跟随」（需 48V 电机已使能）或「3D 孪生预演」（只动 3D 模型不动真机）。"
                if is_real_dry
                else f"相机：{wrist_cam} · 启动 palm_follow_v14 四层视觉伺服 + 左侧「3D 数字孪生」（期望距离 0.35m，捏合控制夹爪，模式={execution_mode.value}）。启动后机械臂先平滑移动到 HOME 位待命，按空格键 (Space) 启动跟随，再按一次暂停。"
            )
            card = UICardSchema(
                card_id=f"approve_{g.graph_id}",
                card_type="ApprovalCard",
                title="手掌视觉实时跟随 (palm_follow_v14)",
                summary=card_summary,
                risk_tier=RiskTier.L2_REAL_MOTION,
                fields=[
                    {"name": "graph_id", "value": g.graph_id},
                    {"name": "controller", "value": "palm_follow_v14"},
                    {"name": "camera", "value": wrist_cam},
                    {"name": "mode", "value": execution_mode.value},
                ],
                actions=card_actions,
            )
            action_hint = (
                "请点击下方卡片 **「启动真机跟随」** 或 **「3D 孪生预演」** 启动（随时可说「停止追踪」或「立刻急停」）。"
                if is_real_dry
                else "请点击下方卡片 **「批准执行」** 或对我说 **「确认执行」** 启动（随时可说「停止追踪」或「立刻急停」）。"
            )
            return _make_resp(
                f"{guide_text}\n\n{action_hint}",
                action="palm_follow_v14_proposed",
                proposed_graph=g,
                approval_card=card,
                extra={"wrist_camera": wrist_cam},
            )

        # ── 7.5 Conversational Step-by-Step Calibration Wizards (HOME / Gripper / Hand-Eye) ──
        calib_ops = self._ops.get("calib_ops")
        if calib_ops is not None:
            # (a) HOME Pose Save / Test / Wizard
            if any(k in low for k in ("保存当前位置为home", "保存home", "保存 home", "确认保存home", "设为home", "保存为home")):
                try:
                    res = calib_ops.save_home_pose()
                    q_deg = res.get("home_joints_deg", [])
                    card = UICardSchema(
                        card_id=f"wizard_home_{uuid.uuid4().hex[:6]}",
                        card_type="CalibrationWizardCard",
                        title="HOME 位置已保存并热生效",
                        summary="新 HOME 姿态已同步至配置文件、手掌追踪及 3D 数字孪生。",
                        risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                        fields=[
                            {"name": "HOME 关节角 (°)", "value": ", ".join(f"J{i+1}:{v:.1f}°" for i, v in enumerate(q_deg))},
                            {"name": "已持久化 YAML", "value": bool(res.get("profile_persisted"))},
                        ],
                        actions=["home_move_test", "home_exit_free_teach"],
                    )
                    return _make_resp(
                        f"已将当前机械臂姿态保存为新的 **HOME 位置**：`{q_deg}` °（`persist={res.get('profile_persisted')}`）。\n"
                        "如果当前还在自由拖动，请点击下方 **「退出自由拖动」**，再点击 **「测试移动到 HOME」** 验证平滑回位。",
                        action="calib_home_saved",
                        approval_card=card,
                        extra=res,
                    )
                except ValueError as exc:
                    return _make_resp(f"保存 HOME 位置失败：{exc}", action="calib_home_error")

            if any(k in low for k in ("测试home", "移动到home", "回到新home", "测试移动到home")):
                try:
                    res = calib_ops.move_to_saved_home()
                    return _make_resp(
                        f"已执行平滑移动到已保存的新 HOME 位置：`{res.get('home_joints_deg', [])}` °。",
                        action="calib_home_moved",
                        extra=res,
                    )
                except ValueError as exc:
                    return _make_resp(f"移动到 HOME 失败：{exc}", action="calib_home_move_error")

            if any(
                k in low
                for k in (
                    "设置home",
                    "设置 home",
                    "修改home",
                    "修改 home",
                    "重新设置home",
                    "标定home",
                    "标定 home",
                    "新的home",
                    "新home",
                    "set home",
                    "calibrate home",
                )
            ):
                hst = calib_ops.get_home_calib_status()
                card = UICardSchema(
                    card_id=f"wizard_home_{uuid.uuid4().hex[:6]}",
                    card_type="CalibrationWizardCard",
                    title="HOME 位置设置向导",
                    summary="按步骤拖动摆位 -> 保存当前 6 轴关节角为新 HOME -> 退出拖动并测试回位。",
                    risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                    fields=[
                        {"name": "当前已保存 HOME (°)", "value": str(hst.get("home_joints_deg", []))},
                        {"name": "当前实机角度 (°)", "value": str(hst.get("current_q_deg", []))},
                        {"name": "自由拖动", "value": "ON" if hst.get("free_teach_active") else "OFF"},
                    ],
                    actions=["home_enter_free_teach", "home_save_current", "home_exit_free_teach", "home_move_test"],
                )
                reply = (
                    "### HOME 位置设置步骤\n"
                    f"- 当前已保存 HOME：`{hst.get('home_joints_deg', [])}` °\n"
                    f"- 当前机械臂实时位置：`{hst.get('current_q_deg', [])}` °\n\n"
                    "1. **步骤 1（摆姿态）**：确保 48V 电机已使能后，点击下方 **「进入自由拖动」**（或说「开始拖动示教」），在 95% 重力补偿下用手将机械臂摆到理想的待命观察位置。\n"
                    "2. **步骤 2（保存）**：扶稳确认姿态合适后，点击 **「保存当前为 HOME」**（或直接说「**保存当前位置为home**」）。\n"
                    "3. **步骤 3（收尾验证）**：点击 **「退出自由拖动」**，再点 **「测试移动到 HOME」** 验证平滑到达新位置。"
                )
                return _make_resp(reply, action="calib_home_wizard", approval_card=card, extra=hst)

            # (b) Gripper Range Calibration / Mark / Save / Wizard
            if any(k in low for k in ("记录夹爪闭合", "设为夹爪闭合", "标记夹爪闭合", "保存夹爪闭合")):
                try:
                    gst = calib_ops.mark_gripper_limit("closed")
                    card = UICardSchema(
                        card_id=f"wizard_grip_{uuid.uuid4().hex[:6]}",
                        card_type="CalibrationWizardCard",
                        title="夹爪开合设置向导（已记录闭合位）",
                        summary="继续微调或拖动夹爪至最大安全张开位，再记录张开位并保存。",
                        risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                        fields=[
                            {"name": "当前 J7 (°)", "value": f"{gst['current_gripper_deg']}°"},
                            {"name": "草稿 闭合/张开 (°)", "value": f"{gst.get('draft_closed_deg')}° / {gst.get('draft_open_deg')}°"},
                            {"name": "原配置 闭合/张开 (°)", "value": f"{gst['closed_deg']}° / {gst['open_deg']}°"},
                        ],
                        actions=["gripper_jog_close", "gripper_jog_open", "gripper_mark_closed", "gripper_mark_open", "gripper_save_range", "gripper_confirm_current"],
                    )
                    return _make_resp(
                        f"已记录 **夹爪闭合位草稿 = {gst.get('draft_closed_deg')}°**。请将夹爪张开到最大安全位置后，点击 **「记录张开位」**（或说「记录夹爪张开」）。",
                        action="calib_gripper_marked_closed",
                        approval_card=card,
                        extra=gst,
                    )
                except ValueError as exc:
                    return _make_resp(f"记录夹爪闭合位失败：{exc}", action="calib_gripper_error")

            if any(k in low for k in ("记录夹爪张开", "设为夹爪张开", "标记夹爪张开", "保存夹爪张开")):
                try:
                    gst = calib_ops.mark_gripper_limit("open")
                    card = UICardSchema(
                        card_id=f"wizard_grip_{uuid.uuid4().hex[:6]}",
                        card_type="CalibrationWizardCard",
                        title="夹爪开合设置向导（已记录张开位）",
                        summary="确认闭合与张开角度无误后，点击「保存夹爪开合」写入配置并热更新。",
                        risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                        fields=[
                            {"name": "当前 J7 (°)", "value": f"{gst['current_gripper_deg']}°"},
                            {"name": "草稿 闭合/张开 (°)", "value": f"{gst.get('draft_closed_deg')}° / {gst.get('draft_open_deg')}°"},
                            {"name": "原配置 闭合/张开 (°)", "value": f"{gst['closed_deg']}° / {gst['open_deg']}°"},
                        ],
                        actions=["gripper_save_range", "gripper_confirm_current", "gripper_test_close", "gripper_test_open"],
                    )
                    return _make_resp(
                        f"已记录 **夹爪张开位草稿 = {gst.get('draft_open_deg')}°**（当前草稿闭合={gst.get('draft_closed_deg')}°）。点击 **「保存夹爪开合」** 或说「保存夹爪设置」即可生效。",
                        action="calib_gripper_marked_open",
                        approval_card=card,
                        extra=gst,
                    )
                except ValueError as exc:
                    return _make_resp(f"记录夹爪张开位失败：{exc}", action="calib_gripper_error")

            if any(k in low for k in ("保存夹爪设置", "保存夹爪开合", "保存夹爪行程", "确认保存夹爪")):
                try:
                    res = calib_ops.save_gripper_range()
                    card = UICardSchema(
                        card_id=f"wizard_grip_{uuid.uuid4().hex[:6]}",
                        card_type="CalibrationWizardCard",
                        title="夹爪开合行程已保存并热生效",
                        summary="新行程已写入 YAML 并同步至 L0 实时守护与手掌捏合映射。",
                        risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                        fields=[
                            {"name": "已生效闭合角", "value": f"{res['closed_deg']}°"},
                            {"name": "已生效张开角", "value": f"{res['open_deg']}°"},
                            {"name": "已持久化 YAML", "value": bool(res.get("profile_persisted"))},
                        ],
                        actions=["gripper_test_close", "gripper_test_open"],
                    )
                    return _make_resp(
                        f"已保存新夹爪开合范围：**[{res['closed_deg']}°, {res['open_deg']}°]**，已热更新到 L0 守护与手掌追踪。可点击下方按钮测试闭合/张开。",
                        action="calib_gripper_saved",
                        approval_card=card,
                        extra=res,
                    )
                except ValueError as exc:
                    return _make_resp(f"保存夹爪范围失败：{exc}", action="calib_gripper_error")

            if any(
                k in low
                for k in (
                    "设置夹爪",
                    "夹爪设置",
                    "夹爪开合",
                    "标定夹爪",
                    "校准夹爪",
                    "夹爪行程",
                    "gripper calibration",
                    "set gripper",
                )
            ):
                gst = calib_ops.get_gripper_calib_status()
                card = UICardSchema(
                    card_id=f"wizard_grip_{uuid.uuid4().hex[:6]}",
                    card_type="CalibrationWizardCard",
                    title="夹爪开合设置向导 (J7 RS-00)",
                    summary="先确定闭合限位，再确定最大张开限位，保存后同步更新 L0 守护与捏合跟随比例。",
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
                reply = (
                    "### 夹爪开合设置步骤\n"
                    f"- 当前配置范围：**闭合 `{gst['closed_deg']}°` ~ 张开 `{gst['open_deg']}°`**，当前 J7=`{gst['current_gripper_deg']}°`\n\n"
                    "1. **步骤 1（定闭合位）**：点击下方 **「微调闭合 -10°」/「微调张开 +10°」**，让指尖刚好轻触闭合（观察触觉读数刚微微上升即止），点击 **「记录闭合位」**（或说「**记录夹爪闭合**」）。\n"
                    "2. **步骤 2（定张开位）**：继续点击 **「微调张开 +10°」** 至机械最大安全行程，点击 **「记录张开位」**（或说「**记录夹爪张开**」）。\n"
                    "3. **步骤 3（保存与测试）**：点击 **「保存夹爪开合」**（或说「**保存夹爪设置**」）立即写入并热生效，之后可点 **「测试闭合/张开」** 验证。"
                )
                return _make_resp(reply, action="calib_gripper_wizard", approval_card=card, extra=gst)

            # (c) Interactive Camera Hand-Eye Calibration Wizard
            he_mode: Literal["eye_in_hand", "eye_to_hand"] = (
                "eye_to_hand"
                if any(k in low for k in ("眼在手外", "eth", "外置", "前置", "侧视", "front", "side"))
                else "eye_in_hand"
            )
            he_cam = (
                "side_rgb"
                if (he_mode == "eye_to_hand" and any(k in low for k in ("侧视", "side")))
                else ("front_rgb" if he_mode == "eye_to_hand" else "wrist_rgbd")
            )

            if any(k in low for k in ("采集手眼样本", "采集标定样本", "拍一组手眼", "采手眼样本", "capture handeye")):
                res = calib_ops.capture_handeye_sample(cam_id=he_cam, mode=he_mode)
                comp = res.get("companion") or {}
                cnt = (comp.get("calib_sample_counts_by_cam") or {}).get(he_cam, comp.get("calib_sample_count", 0))
                valid_cnt = (comp.get("aruco_detected_counts_by_cam") or {}).get(he_cam, 0)
                det = bool(res.get("marker_detected"))
                samp = res.get("sample") or {}
                card = UICardSchema(
                    card_id=f"wizard_he_{uuid.uuid4().hex[:6]}",
                    card_type="CalibrationWizardCard",
                    title=f"手眼标定样本采集 ({he_cam})",
                    summary="至少采集 >=4 组不同非共面姿态的有效 ArUco 样本后即可一键求解。",
                    risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                    fields=[
                        {"name": "模式", "value": he_mode},
                        {"name": "本次检测到 ArUco", "value": "✅ 是" if det else "❌ 未检测到（请调整姿态确保标定板完整入镜）"},
                        {"name": "已采/有效样本数", "value": f"{cnt} / 有效 {valid_cnt} (需 >= 4)"},
                    ],
                    actions=["handeye_capture_sample", "handeye_solve", "handeye_clear_samples", "open_calibration"],
                )
                marker_msg = (
                    f"✅ 已检测到 ArUco 标定板（cam_xyz=`{samp.get('marker_cam_xyz')}`）"
                    if det
                    else "⚠️ 当前画面未检测到 4×4 50mm ArUco 标定板，请微调角度确保标定板清晰入镜后再采"
                )
                return _make_resp(
                    f"{marker_msg}。\n当前 `{he_cam}` 已采集 **{cnt}** 组（其中有效 ArUco **{valid_cnt}/4** 组）。继续换不同俯仰/高度姿态采集，或满 4 组后说「**求解手眼标定**」。",
                    action="calib_handeye_sampled",
                    approval_card=card,
                    extra=res,
                )

            if any(k in low for k in ("求解手眼标定", "计算手眼标定", "保存手眼标定", "solve handeye")):
                try:
                    res = calib_ops.solve_handeye_calib(mode=he_mode, cam_id=he_cam, auto_sample_if_insufficient=False)
                    ev_dict = res.get("evaluation") or {}
                    grade = str(res.get("grade") or "GOOD")
                    verdict = str(res.get("verdict_label") or "")
                    rot_deg = float(res.get("residual_rot_rmse_deg", 0.0))
                    save_msg = (
                        f"已写入共享标定库 `{res.get('shared_file_path') or res.get('shared_dir')}` 并热重载至视觉服务与 `palm_follow_v14`"
                        if res.get("saved_to_shared", True)
                        else "本次评判为不合格，已保护原有共享标定不被覆盖，请在右侧监控区剔除离群样本后重算"
                    )
                    return _make_resp(
                        f"### 手眼标定评判结果：**{grade}**（{verdict}）\n"
                        f"- 相机=`{res.get('cam_id')}` · 模式=`{res.get('mode')}` · 样本=`{res.get('samples_used')}` 组 · 来源=`{res.get('data_source')}`\n"
                        f"- 位置 RMSE = **{res.get('residual_pos_rmse_m', 0)*1000.0:.2f} mm** · 旋转 RMSE = **{rot_deg:.2f}°** · 视角跨度 = **{ev_dict.get('rot_span_deg', 0):.1f}°**\n"
                        f"- **共享状态**：{save_msg}",
                        action="calib_handeye_solved",
                        extra=res,
                    )
                except ValueError as exc:
                    return _make_resp(f"手眼标定求解暂未完成：{exc}", action="calib_handeye_solve_blocked")

            if any(k in low for k in ("清空手眼样本", "清除手眼样本", "重置手眼样本")):
                res = calib_ops.clear_handeye_samples(mode=he_mode, cam_id=he_cam)
                return _make_resp(f"已清空 `{he_cam}` 手眼标定样本（移除 {res.get('removed', 0)} 条），可重新从第 1 组开始采集。", action="calib_handeye_cleared", extra=res)

            if not any(k in low for k in ("自动", "auto")) and any(
                k in low
                for k in (
                    "摄像头手眼标定",
                    "相机手眼标定",
                    "手眼标定",
                    "标定摄像头",
                    "标定相机",
                    "hand-eye",
                    "handeye",
                )
            ):
                explicit_cam = ""
                if any(k in low for k in ("侧视", "side")):
                    explicit_cam = "side_rgb"
                elif any(k in low for k in ("前置", "front")):
                    explicit_cam = "front_rgb"
                elif any(k in low for k in ("腕部", "wrist", "gemini", "orbbec")):
                    explicit_cam = "wrist_rgbd"
                explicit_mode = ""
                if any(k in low for k in ("眼在手外", "eth", "外置")):
                    explicit_mode = "eye_to_hand"
                elif any(k in low for k in ("眼在手上", "eih")):
                    explicit_mode = "eye_in_hand"

                wiz_args: dict[str, Any] = {"wizard_type": "hand_eye"}
                if explicit_cam:
                    wiz_args["cam_id"] = explicit_cam
                if explicit_mode:
                    wiz_args["mode"] = explicit_mode
                if any(k in low for k in ("自动", "auto")):
                    wiz_args["workflow_mode"] = "auto"
                wiz_res = self.tool_registry.execute("open_calibration_wizard", wiz_args, execution_mode=execution_mode)
                wdata = wiz_res.data or {}
                wstage = str(wdata.get("stage") or "calibrate")
                action_name = (
                    "calib_handeye_confirm_camera"
                    if wstage == "confirm_camera"
                    else ("calib_handeye_confirm_mode" if wstage == "confirm_mode" else "calib_handeye_wizard")
                )
                return _make_resp(
                    str(wdata.get("deterministic_reply") or wiz_res.summary),
                    action=action_name,
                    approval_card=wiz_res.card,
                    extra=wdata,
                )

        # (d) Interactive Hand-Guided Gravity Compensation Test Wizard (offline / direct fallback)
        wants_calib_explicit_op = any(k in low for k in ("重新标定", "重标", "参数辨识", "摩擦辨识", "动力学辨识"))
        wants_auto_hover_op = any(k in low for k in ("全自动悬停", "自动悬停", "定点悬停", "5s悬停", "5秒悬停"))
        wants_grav_test_op = (
            any(k in low for k in ("重力补偿", "gravity"))
            and (
                any(k in low for k in ("测试", "检验", "检查", "验证", "自测", "测一下", "开启", "启动", "体验", "手动", "拖拽", "拖动", "下坠", "介绍", "步骤"))
                or not wants_calib_explicit_op
            )
            and not wants_calib_explicit_op
            and not wants_auto_hover_op
        )
        if wants_grav_test_op and not any(q in low for q in ("是什么参数", "当前系数", "诊断", "状态")):
            grav_res = self.tool_registry.execute("open_calibration_wizard", {"wizard_type": "gravity_comp_test"}, execution_mode=execution_mode)
            if grav_res.ok and grav_res.card is not None:
                gdata = grav_res.data or {}
                intro = str(gdata.get("guide_intro") or "")
                steps_lines = "\n".join(str(s) for s in (gdata.get("guide_steps") or []))
                reply = (
                    "### 重力补偿手动拖拽测试向导\n"
                    f"- **功能简介**：{intro}\n\n"
                    "**操作步骤**：\n"
                    f"{steps_lines}"
                )
                return _make_resp(reply, action="calib_gravity_comp_wizard", approval_card=grav_res.card, extra=gdata)

        # (e) Vision Grasp Configuration & Observation-Pose Interactive Console Wizard (offline / direct fallback)
        if not any(k in low for k in ("手掌", "palm", "hand tracking")):
            vg_ops = self._ops.get("vision_grasp_ops")
            vg_sess = (
                vg_ops.get_vision_grasp_session()
                if vg_ops is not None and hasattr(vg_ops, "get_vision_grasp_session")
                else {}
            )
            vg_active = bool(vg_sess.get("active", False))
            pose_drag_active = bool(vg_sess.get("pose_drag_active", False))
            has_obs = bool(vg_sess.get("has_observation_pose", False))

            m_thresh = re.search(r"(?:阈值|置信度|threshold|conf).{0,8}?([01](?:\.\d+)?)", low)
            wants_thresh = m_thresh is not None
            wants_alg = None
            if "anygrasp" in low:
                wants_alg = "anygrasp"
            elif "graspnet" in low:
                wants_alg = "graspnet"
            elif re.search(r"\bobb\b", low):
                wants_alg = "obb"
            wants_reset_cls = any(k in low for k in ("重置类别", "恢复默认类别", "重置物体类别", "reset classes"))
            m_add_cls = re.search(r"(?:添加|增加|新增)(?:检测|识别)?(?:物体)?(?:类别|标签|目标)?[:：\s]*([a-zA-Z0-9_\u4e00-\u9fa5 ,，、-]+)", message)
            m_del_cls = re.search(r"(?:删除|移除|去掉)(?:检测|识别)?(?:物体)?(?:类别|标签|目标)?[:：\s]*([a-zA-Z0-9_\u4e00-\u9fa5 ,，、-]+)", message)
            wants_speed: str | None = None
            if any(k in low for k in ("速度", "speed", "快慢", "档位")) or any(
                k in low for k in ("轻柔抓取", "慢速抓取", "标准抓取", "高效抓取", "快速抓取", "敏捷抓取", "极速抓取")
            ):
                if any(k in low for k in ("轻柔", "慢速", "温柔", "慢一", "slow")):
                    wants_speed = "slow"
                elif any(k in low for k in ("敏捷", "极速", "最快", "turbo")):
                    wants_speed = "turbo"
                elif any(k in low for k in ("高效", "快速", "快一", "加速", "fast")):
                    wants_speed = "fast"
                elif any(k in low for k in ("标准", "适中", "正常", "standard")):
                    wants_speed = "standard"
            if wants_thresh or wants_alg or wants_reset_cls or m_add_cls or m_del_cls or wants_speed:
                cfg_args: dict[str, Any] = {}
                if m_thresh:
                    cfg_args["conf_threshold"] = max(0.05, min(0.95, float(m_thresh.group(1))))
                if wants_alg:
                    cfg_args["grasp_algorithm"] = wants_alg
                if wants_speed:
                    cfg_args["motion_speed"] = wants_speed
                if wants_reset_cls:
                    cfg_args["reset_classes"] = True
                if m_add_cls:
                    cfg_args["add_classes"] = [s.strip() for s in re.split(r"[,，、\s]+", m_add_cls.group(1)) if s.strip()]
                if m_del_cls:
                    cfg_args["remove_classes"] = [s.strip() for s in re.split(r"[,，、\s]+", m_del_cls.group(1)) if s.strip()]
                cres = self.tool_registry.execute("configure_visual_grasp", cfg_args, execution_mode=execution_mode)
                return _make_resp(
                    f"{cres.summary}。右侧「五联监控」与视觉抓取卡片已实时同步。",
                    action="vision_grasp_configured",
                    extra=cres.data,
                )

            if any(k in low for k in ("清空观测位姿", "清除观测位姿", "清除默认位姿", "清除默认观测位姿")):
                pres = self.tool_registry.execute(
                    "manage_visual_grasp_pose", {"action": "clear_pose"}, execution_mode=execution_mode
                )
                pdata = pres.data or {}
                return _make_resp(
                    str(pdata.get("deterministic_reply") or pres.summary),
                    action="vision_grasp_pose",
                    approval_card=pres.card,
                    extra=pdata,
                )

            if pose_drag_active and any(k in low for k in ("取消拖动", "退出拖动", "锁定当前位姿")):
                pres = self.tool_registry.execute(
                    "manage_visual_grasp_pose", {"action": "cancel_drag"}, execution_mode=execution_mode
                )
                pdata = pres.data or {}
                return _make_resp(
                    str(pdata.get("deterministic_reply") or pres.summary),
                    action="vision_grasp_pose",
                    approval_card=pres.card,
                    extra=pdata,
                )

            if any(
                k in low
                for k in (
                    "记录这个位姿",
                    "记录当前位姿",
                    "锁定并记录",
                    "记录观测位姿",
                    "保存观测位姿",
                    "就这个位姿",
                    "保存当前观测位姿",
                )
            ) or (pose_drag_active and any(k in low for k in ("拖好了", "位姿好了", "摆好了", "可以了", "就位了", "确认位姿"))):
                pres = self.tool_registry.execute(
                    "manage_visual_grasp_pose", {"action": "record_and_detect"}, execution_mode=execution_mode
                )
                pdata = pres.data or {}
                return _make_resp(
                    str(pdata.get("deterministic_reply") or pres.summary),
                    action="vision_grasp_pose",
                    approval_card=pres.card,
                    extra=pdata,
                )

            if any(
                k in low
                for k in (
                    "重新拖动",
                    "重设位姿",
                    "重设观测位姿",
                    "重新设定位姿",
                    "设定新位姿",
                    "换个位姿",
                    "拖动观测位姿",
                    "自由拖动设定位姿",
                    "拖动设定观测位姿",
                    "重新设定观测位姿",
                )
            ) or (vg_active and any(k in low for k in ("开始拖动", "进入拖动", "重新设定"))):
                pres = self.tool_registry.execute(
                    "manage_visual_grasp_pose", {"action": "enter_drag"}, execution_mode=execution_mode
                )
                pdata = pres.data or {}
                return _make_resp(
                    str(pdata.get("deterministic_reply") or pres.summary),
                    action="vision_grasp_pose",
                    approval_card=pres.card,
                    extra=pdata,
                )

            if any(k in low for k in ("回到观测位姿", "回观测位姿", "回默认观测位姿")) and "识别" not in low and "抓" not in low:
                pres = self.tool_registry.execute(
                    "manage_visual_grasp_pose", {"action": "move_to_observe"}, execution_mode=execution_mode
                )
                pdata = pres.data or {}
                return _make_resp(
                    str(pdata.get("deterministic_reply") or pres.summary),
                    action="vision_grasp_pose",
                    approval_card=pres.card,
                    extra=pdata,
                )

            if any(
                k in low
                for k in (
                    "沿用默认位姿",
                    "用默认位姿",
                    "使用默认位姿",
                    "使用默认观测位姿",
                    "沿用上次位姿",
                    "沿用默认观测位姿",
                    "默认观测位姿识别",
                    "默认位姿识别",
                )
            ) or (vg_active and has_obs and any(k in low for k in ("沿用", "用默认", "默认就行", "直接用默认"))):
                m_tgt = re.search(r"抓(?:取)?([^\s，。,！!？?]+)", message)
                pose_args: dict[str, Any] = {"action": "use_default_and_detect"}
                if m_tgt:
                    raw_t = m_tgt.group(1).strip()
                    if raw_t and raw_t not in ("物体", "东西", "目标"):
                        pose_args["target"] = raw_t
                pres = self.tool_registry.execute("manage_visual_grasp_pose", pose_args, execution_mode=execution_mode)
                pdata = pres.data or {}
                return _make_resp(
                    str(pdata.get("deterministic_reply") or pres.summary),
                    action="vision_grasp_pose",
                    approval_card=pres.card,
                    extra=pdata,
                )

            parsed_rehearse = self._parse_visual_grasp_rehearse_intent(message)
            if parsed_rehearse is not None and not pose_drag_active:
                reh_tgt, reh_dst = parsed_rehearse
                reh_args: dict[str, Any] = {}
                if reh_tgt:
                    reh_args["target"] = reh_tgt
                if reh_dst:
                    reh_args["destination"] = reh_dst
                    reh_args["mode"] = "pick_and_place"
                if wants_alg:
                    reh_args["algorithm"] = wants_alg
                if wants_speed:
                    reh_args["motion_speed"] = wants_speed
                rres = self.tool_registry.execute("rehearse_visual_grasp_in_twin", reh_args, execution_mode=execution_mode)
                rdata = rres.data or {}
                return _make_resp(
                    str(rdata.get("deterministic_reply") or rres.summary),
                    action="visual_grasp_twin_rehearse",
                    approval_card=rres.card,
                    extra=rdata,
                )

            if any(k in low for k in ("视觉抓取", "启动视觉抓取", "打开视觉抓取", "视觉抓", "visual grasp")):
                wiz_args: dict[str, Any] = {"pose_choice": "ask"}
                if wants_alg:
                    wiz_args["algorithm"] = wants_alg
                if wants_speed:
                    wiz_args["motion_speed"] = wants_speed
                m_wiz_place = re.search(
                    r"(?:抓取|抓起|抓|把)\s*([#a-zA-Z0-9_\u4e00-\u9fa5 -]+?)\s*(?:放置到|放到|放进|放入|置入)\s*([#a-zA-Z0-9_\u4e00-\u9fa5 -]+)",
                    message,
                    flags=re.IGNORECASE,
                )
                if m_wiz_place:
                    wt = (m_wiz_place.group(1) or "").strip(" 。！!？?，,、的")
                    wd = re.sub(r"(?:里面|之中|里头|中|里|内|上)$", "", (m_wiz_place.group(2) or "").strip(" 。！!？?，,、的")).strip()
                    if wt:
                        wiz_args["target"] = wt
                    if wd:
                        wiz_args["destination"] = wd
                        wiz_args["action_mode"] = "pick_and_place"
                else:
                    m_wiz_tgt = re.search(r"(?:去)?抓取\s*([#a-zA-Z0-9_\u4e00-\u9fa5-]+)", message, flags=re.IGNORECASE)
                    if m_wiz_tgt:
                        wt = (m_wiz_tgt.group(1) or "").strip(" 。！!？?，,、的")
                        if wt and wt not in ("物体", "东西", "目标"):
                            wiz_args["target"] = wt
                vres = self.tool_registry.execute("open_visual_grasp_wizard", wiz_args, execution_mode=execution_mode)
                vdata = vres.data or {}
                return _make_resp(
                    str(vdata.get("deterministic_reply") or vres.summary),
                    action="vision_grasp_wizard",
                    approval_card=vres.card,
                    extra=vdata,
                )

            parsed_exec = self._parse_visual_grasp_execute_intent(message)
            # Offline simulation can propose the full approval workflow, using
            # its HOME observation step when no pose has been taught yet.
            propose_sim_workflow = (parsed_exec and parsed_exec[1] and not has_obs
                                    and execution_mode == ExecutionMode.SIM_RUN
                                    and self.bridge.backend_name != "real")
            if parsed_exec is not None and not pose_drag_active and not propose_sim_workflow:
                exec_tgt, exec_dst = parsed_exec
                pose_args = {"action": "execute_grasp"}
                if exec_tgt:
                    pose_args["target"] = exec_tgt
                if exec_dst:
                    pose_args["destination"] = exec_dst
                eres = self.tool_registry.execute("manage_visual_grasp_pose", pose_args, execution_mode=execution_mode)
                edata = eres.data or {}
                return _make_resp(
                    str(edata.get("deterministic_reply") or eres.summary),
                    action="vision_grasp_execute",
                    approval_card=eres.card,
                    extra=edata,
                )

        # Intent C: Other Hardware Teleop (ARM102 Leader, Xbox, JoyCon, Mobile 6D)
        if any(
            k in low
            for k in (
                "开启遥操",
                "手柄遥操",
                "从动臂遥操",
                "joycon遥操",
                "joycon 遥操",
                "arm teleop",
                "手机遥操",
                "移动遥操",
            )
        ) or is_explicit_hw_teleop:
            dev_id = "xbox_gamepad"
            if any(k in low for k in ("从动臂", "arm102", "主从")):
                dev_id = "arm102_leader"
            elif any(k in low for k in ("joycon", "joy-con")):
                dev_id = "joycon"
            elif any(k in low for k in ("xbox", "手柄", "gamepad")):
                dev_id = "xbox_gamepad"
            elif any(k in low for k in ("手机", "mobile")):
                dev_id = "mobile_6d_pose"
            node_params: dict[str, Any] = {"device_id": dev_id, "arm": True, "start_stream": True}
            g = HybridTaskGraphSpec(
                graph_id=f"graph_teleop_{uuid.uuid4().hex[:6]}",
                execution_mode=execution_mode,
                nodes=[TaskNodeSpec(id="arm_teleop", kind="action", plugin="teleop.device_arm", params=node_params)],
            )
            self._register_pending_graph(g)
            card = UICardSchema(
                card_id=f"approve_{g.graph_id}",
                card_type="ApprovalCard",
                title=f"武装遥操设备: {dev_id}",
                summary=f"准备激活 v15 5-Line 安全装甲遥操 `{dev_id}`（上电对齐 <=8°，600ms 看门狗）。",
                risk_tier=RiskTier.L2_REAL_MOTION,
                fields=[
                    {"name": "graph_id", "value": g.graph_id},
                    {"name": "device_id", "value": dev_id},
                    {"name": "mode", "value": execution_mode.value},
                ],
                actions=["approve_run", "cancel"],
            )
            return _make_resp(
                f"已生成遥操武装方案 `{dev_id}`，请说「确认执行」或点击审批卡片激活（随时可说「停止遥操」或「立刻急停」退出）。",
                action="teleop_arm_proposed",
                proposed_graph=g,
                approval_card=card,
            )

        # ── 8. MLOps LeRobot Dataset Export & RL Training ──
        mlops = self._ops.get("mlops")
        if mlops is not None and any(k in low for k in ("导出lerobot", "导出 lerobot", "导出数据集", "export lerobot")):
            from rebot_mlops import TactileExportMode

            ver = "v3.0"
            if "v2" in low or "2.1" in low:
                ver = "v2.1"
            elif "vnext" in low or "next" in low:
                ver = "vNext"
            rep = mlops.export_lerobot(
                version=ver,
                tactile_mode=TactileExportMode.SUMMARY_VECTOR,
                demogen_factor=1,
            )
            rep_dict = rep.model_dump(mode="json") if hasattr(rep, "model_dump") else (rep if isinstance(rep, dict) else {})
            ep_cnt = rep_dict.get("total_episodes", rep_dict.get("episode_count", getattr(rep, "total_episodes", 0)))
            out_dir = rep_dict.get("output_dir", rep_dict.get("export_dir", getattr(rep, "output_dir", "")))
            return _make_resp(
                f"已完成 LeRobot `{ver}` 数据集导出：{ep_cnt} 条轨迹 -> `{out_dir}`。",
                action="mlops_export",
                extra=rep_dict,
            )

        rl = self._ops.get("rl")
        if rl is not None and any(k in low for k in ("启动rl", "启动 rl", "开始rl训练", "开始强化学习", "强化学习训练", "训练rl")):
            engine_name = "hil_serl_real" if any(k in low for k in ("真机", "hil", "serl")) else "sim2real_ppo_sac"
            res = rl.start_training(engine=engine_name, run_gauntlet=True)
            return _make_resp(
                f"已提交强化学习训练任务（引擎=`{engine_name}`，自动附带 T0–T3 Gauntlet 验收，run=`{res.get('run_id', '')}`）。",
                action="rl_train_start",
                extra=res if isinstance(res, dict) else {},
            )

        return None

    def _customize_graph_for_instruction(
        self,
        graph: HybridTaskGraphSpec,
        instruction: str,
        execution_mode: ExecutionMode,
        *,
        skill_name: str = "",
    ) -> HybridTaskGraphSpec:
        g = graph.model_copy(deep=True)
        g.graph_id = f"{g.graph_id}_{uuid.uuid4().hex[:6]}"
        g.execution_mode = execution_mode
        low = instruction.lower()

        if any(k in low for k in ("开启cbf", "避障", "cbf")):
            g.global_safety["cbf_enabled"] = True

        # Multi-object sorting, scene scans, preflight checks & fixed sequences keep their own per-node targets
        if skill_name in _PRESERVE_STATIC_SKILLS:
            return g

        target, dest, choices, ambiguous = resolve(instruction, self.belief)
        if ambiguous:
            target = ""
        selected = f"#{choices[0].obj_id}" if len(choices) == 1 and not ambiguous else target
        force_override = _extract_force_override(instruction)
        open_vocab_query = re.sub(
            r"(请|帮我|帮忙|识别并抓取|找一下|开放词表|任意物体|放到托盘|放到左边|放到右边|抓取|抓起|拿起|轻一点)",
            "",
            instruction.strip(),
        ).strip() or target

        for node in g.nodes:
            if node.plugin == "perception.detect_scene":
                node.params["query"] = target
            elif node.plugin == "perception.detect_open_vocab":
                node.params["query"] = open_vocab_query
            elif node.plugin == "perception.update_obstacles":
                node.params["exclude_label"] = target
            elif node.plugin == "grasp.plan_candidates":
                node.params["target"] = selected if skill_name != "open_vocab_pick_and_place" else open_vocab_query
                if selected.startswith("#") and len(choices) == 1 and skill_name != "open_vocab_pick_and_place":
                    obj = choices[0]
                    node.params["expected_object"] = {"id": obj.obj_id, "label": obj.label, "color": obj.color_tag}
            elif node.plugin == "grasp.execute_pick":
                node.params["target"] = selected if skill_name != "open_vocab_pick_and_place" else open_vocab_query
                if force_override:
                    node.params["force_tier"] = force_override
                adc = re.search(r"(?<![.0-9-])([0-9]+(?:[.][0-9]+)?)\s*adc\b",low)
                if adc and 300 <= float(adc[1]) <= 12500:
                    node.params.update(force_tier="auto",stepless_target_force_adc=float(adc[1]))
                if "薄壁" in low or "容易变形" in low:
                    node.params["grasp_prior"]={"firmness":.12,"fragility":5,"source":"agent"}
            elif node.plugin == "grasp.execute_place":
                node.params["destination"] = dest
                if dest == "left_zone":
                    node.params["place_pos_m"] = [0.25, 0.16, 0.055]
                elif dest == "right_zone":
                    node.params["place_pos_m"] = [0.25, -0.16, 0.055]
            elif node.plugin == "calibration.mit_gain_autotuner":
                if "soft" in low or "柔" in low:
                    node.params["style"] = "soft_teleop"
                elif "fast" in low or "快" in low:
                    node.params["style"] = "fast_servo"
            elif node.plugin == "calibration.auto_handeye":
                if any(k in low for k in ("眼在手外", "eth", "外置", "三脚架", "侧视", "side", "前置", "front")):
                    node.params["mode"] = "eye_to_hand"
                    if any(k in low for k in ("侧视", "side")):
                        node.params["cam_id"] = "side_rgb"
                    else:
                        node.params["cam_id"] = "front_rgb"
                elif any(k in low for k in ("眼在手上", "eih", "腕部", "wrist")):
                    node.params["mode"] = "eye_in_hand"
                    node.params["cam_id"] = "wrist_rgbd"
                m_mm = re.search(r"(\d+(?:\.\d+)?)\s*(?:mm|毫米)", low)
                m_cm = re.search(r"(\d+(?:\.\d+)?)\s*(?:cm|厘米)", low)
                if m_mm:
                    val_m = float(m_mm.group(1)) / 1000.0
                    if 0.015 <= val_m <= 0.30:
                        node.params["marker_size_m"] = round(val_m, 4)
                elif m_cm:
                    val_m = float(m_cm.group(1)) / 100.0
                    if 0.015 <= val_m <= 0.30:
                        node.params["marker_size_m"] = round(val_m, 4)
        return g

    def _build_scene_qa_reply(self, instruction: str) -> str:
        # Refresh detection read-only if BeliefStore has no objects yet
        if not self.belief.detected_objects:
            ctx = PluginExecutionContext(
                bridge=self.bridge,
                belief=self.belief,
                profile=self.profile,
                vram=self.vram,
                execution_mode=ExecutionMode.SIM_RUN,
            )
            self.registry.execute_plugin("perception.detect_scene", ctx, {})
        objs = self.belief.detected_objects
        obj_desc = (
            "、".join(
                f"[#{o.obj_id}] {o.label} ({o.position_base_m[0]:.2f}, {o.position_base_m[1]:.2f}, {o.position_base_m[2]:.2f}m, {o.fragility_hint})"
                for o in objs
            )
            if objs
            else "暂无检测到桌面物体"
        )
        return f"当前场景观测：{obj_desc}。当前机械臂模式={self.belief.safety.active_mode.name}，夹爪={self.belief.joint_state.gripper_deg:.1f}°。"

    def _synthesize_graph_fallback(self, instruction: str, execution_mode: ExecutionMode) -> HybridTaskGraphSpec | None:
        low = instruction.lower()
        if _has_non_action_marker(low):
            # Questions like "桌面上现在有什么东西？" still return scene detection graph / QA cleanly
            if any(k in low for k in ("有什么", "看到", "识别", "检查场景", "what do you see", "detect", "观察")):
                return HybridTaskGraphSpec(
                    graph_id=f"graph_detect_{uuid.uuid4().hex[:6]}",
                    execution_mode=execution_mode,
                    nodes=[
                        TaskNodeSpec(id="detect", kind="action", plugin="perception.detect_scene", params={"cam_id": "wrist_rgbd"}),
                        TaskNodeSpec(id="track", kind="action", plugin="perception.track_6d_eskf", params={}),
                    ],
                )
            return None
        if any(k in low for k in ("有什么", "看到", "识别", "检查场景", "what do you see", "detect", "观察")):
            return HybridTaskGraphSpec(
                graph_id=f"graph_detect_{uuid.uuid4().hex[:6]}",
                execution_mode=execution_mode,
                nodes=[
                    TaskNodeSpec(id="detect", kind="action", plugin="perception.detect_scene", params={"cam_id": "wrist_rgbd"}),
                    TaskNodeSpec(id="track", kind="action", plugin="perception.track_6d_eskf", params={}),
                ],
            )
        # Gripper open / close / explicit angle
        m_grip_deg = re.search(r"(?:夹爪|手爪|gripper).{0,6}?(\d+(?:\.\d+)?)\s*(?:度|deg|°)", low)
        if m_grip_deg:
            deg = max(5.2, min(285.2, float(m_grip_deg.group(1))))
            return HybridTaskGraphSpec(
                graph_id=f"graph_grip_{uuid.uuid4().hex[:6]}",
                execution_mode=execution_mode,
                nodes=[TaskNodeSpec(id="set_gripper", kind="action", plugin="teleop.gripper_set", params={"gripper_deg": deg})],
            )
        if any(k in low for k in ("夹爪半开", "半开夹爪", "half open")):
            return HybridTaskGraphSpec(
                graph_id=f"graph_grip_{uuid.uuid4().hex[:6]}",
                execution_mode=execution_mode,
                nodes=[TaskNodeSpec(id="half_gripper", kind="action", plugin="teleop.gripper_set", params={"gripper_deg": 145.0})],
            )
        if any(k in low for k in ("张开夹爪", "松开夹爪", "打开夹爪", "张开", "松开", "open gripper", "release")):
            return HybridTaskGraphSpec(
                graph_id=f"graph_open_{uuid.uuid4().hex[:6]}",
                execution_mode=execution_mode,
                nodes=[
                    TaskNodeSpec(id="open_gripper", kind="action", plugin="teleop.gripper_set", params={"action": "open"})
                ],
            )
        if any(k in low for k in ("闭合夹爪", "关闭夹爪", "合上夹爪", "夹紧", "close gripper")):
            return HybridTaskGraphSpec(
                graph_id=f"graph_close_{uuid.uuid4().hex[:6]}",
                execution_mode=execution_mode,
                nodes=[
                    TaskNodeSpec(id="close_gripper", kind="action", plugin="teleop.gripper_set", params={"action": "close"})
                ],
            )
        # Single-joint explicit jog: e.g. "1号关节转10度" / "J2 反转 5度"
        m_j = re.search(r"(?:第?\s*([1-6])\s*号?关节|j([1-6]))", low)
        if m_j and any(k in low for k in ("转", "动", "微调", "加", "减", "度", "deg", "jog")):
            j_idx = int(m_j.group(1) or m_j.group(2)) - 1
            m_ang = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(?:度|deg|°)", low)
            deg_val = float(m_ang.group(1)) if m_ang else 5.0
            if any(k in low for k in ("反", "负", "减", "右", "下")) and deg_val > 0:
                deg_val = -deg_val
            rad_val = max(-0.26, min(0.26, deg_val * 3.141592653589793 / 180.0))
            dq = [0.0] * 6
            dq[j_idx] = round(rad_val, 4)
            return HybridTaskGraphSpec(
                graph_id=f"graph_jog_j{j_idx + 1}_{uuid.uuid4().hex[:6]}",
                execution_mode=execution_mode,
                nodes=[TaskNodeSpec(id=f"jog_j{j_idx + 1}", kind="action", plugin="teleop.delta_jog", params={"delta_q_rad": dq})],
            )
        # Directional jog: 向上/下/左/右/前/后 微调
        if any(k in low for k in ("向上", "往上", "向下", "往下", "向左", "往左", "向右", "往右", "向前", "往前", "向后", "往后")) and any(
            k in low for k in ("一点", "微调", "移动", "移", "转", "动", "度", "厘米", "cm", "机械臂")
        ):
            m_ang = re.search(r"(\d+(?:\.\d+)?)\s*(?:度|deg|°)", low)
            step = max(0.02, min(0.20, (float(m_ang.group(1)) * 3.141592653589793 / 180.0) if m_ang else 0.05))
            dq = [0.0] * 6
            if any(k in low for k in ("向上", "往上")):
                dq[1], dq[2] = -step, step
            elif any(k in low for k in ("向下", "往下")):
                dq[1], dq[2] = step, -step
            elif any(k in low for k in ("向左", "往左")):
                dq[0] = step
            elif any(k in low for k in ("向右", "往右")):
                dq[0] = -step
            elif any(k in low for k in ("向前", "往前")):
                dq[1], dq[2] = step, step * 0.5
            elif any(k in low for k in ("向后", "往后")):
                dq[1], dq[2] = -step, -step * 0.5
            return HybridTaskGraphSpec(
                graph_id=f"graph_jog_{uuid.uuid4().hex[:6]}",
                execution_mode=execution_mode,
                nodes=[TaskNodeSpec(id="delta_jog", kind="action", plugin="teleop.delta_jog", params={"delta_q_rad": [round(x, 4) for x in dq]})],
            )
        if any(k in low for k in ("准备位", "ready", "复位准备", "观察位", "抬臂", "抬起机械臂")):
            return HybridTaskGraphSpec(
                graph_id=f"graph_ready_{uuid.uuid4().hex[:6]}",
                execution_mode=execution_mode,
                nodes=[TaskNodeSpec(id="move_ready", kind="action", plugin="teleop.move_ready", params={})],
            )
        if any(k in low for k in ("柔顺放", "轻放", "compliant place")):
            return HybridTaskGraphSpec(
                graph_id=f"graph_cplace_{uuid.uuid4().hex[:6]}",
                execution_mode=execution_mode,
                nodes=[TaskNodeSpec(id="compliant_place", kind="action", plugin="force.compliant_place", params={})],
            )
        return None

    def _log_turn(self, message: str, execution_mode: ExecutionMode, resp: AgentTurnResponse) -> AgentTurnResponse:
        log_hub_event(
            "agent",
            "chat_turn",
            level="WARNING" if resp.failover_reason else "INFO",
            summary=f"tier={resp.tier} backend={resp.backend_used} action={resp.reflex_action or resp.matched_skill or '-'} latency={resp.latency_ms:.1f}ms msg={message[:80]!r}",
            data={
                "turn_id": resp.turn_id,
                "mode": execution_mode.value,
                "message": message[:300],
                "tier": resp.tier,
                "backend_used": resp.backend_used,
                "matched_skill": resp.matched_skill,
                "reflex_action": resp.reflex_action,
                "failover_reason": resp.failover_reason,
                "latency_ms": round(resp.latency_ms, 2),
                "graph_id": resp.proposed_graph.graph_id if resp.proposed_graph else None,
                "graph_nodes": [f"{n.id}:{n.plugin}" for n in resp.proposed_graph.nodes] if resp.proposed_graph else [],
                "reply": resp.reply[:300],
            },
        )
        return resp

    def _check_pending_graph_verbal_decision(
        self,
        message: str,
        execution_mode: ExecutionMode,
        *,
        turn_id: str,
        t0: float,
    ) -> AgentTurnResponse | None:
        low = message.strip().lower()
        if self.bridge.backend_name == "real" or not self.pending_graphs or self._last_pending_approval_kind != "graph" or _has_non_action_marker(low):
            return None
        if approves(low):
            latest_gid = list(self.pending_graphs.keys())[-1]
            pending_g = self.pending_graphs[latest_gid]
            if (
                self.bridge.backend_name == "real"
                and execution_mode in (ExecutionMode.REAL_AUTO, ExecutionMode.REAL_STEP)
                and not self.bridge.get_safety_status().motors_enabled
            ):
                return AgentTurnResponse(
                    turn_id=turn_id,
                    tier="reflex",
                    reply=f"待执行任务图 `{latest_gid}` 需要实机运动，但当前 48V 电机未使能。请先在左侧安全栏开启电机，然后再说「确认执行」。",
                    backend_used="reflex_l0",
                    reflex_action="approve_blocked_motors_disabled",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    extra={"graph_id": latest_gid},
                )
            res = self.approve_and_run(latest_gid, execution_mode=execution_mode)
            return AgentTurnResponse(
                turn_id=turn_id,
                tier="reflex",
                reply=f"已口头批准并启动任务图 `{pending_g.graph_id}`（{len(pending_g.nodes)} 节点，模式=`{execution_mode.value}`，run_id=`{res['run_id']}`）。运行中随时可说「暂停任务」或「立刻急停」。",
                backend_used="reflex_l0",
                reflex_action="approve_pending_graph",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                extra={"approved_run_id": res["run_id"], "graph_id": pending_g.graph_id},
            )
        if normalized(low) in _REJECT_TOKENS:
            latest_gid = list(self.pending_graphs.keys())[-1]
            self.pending_graphs.pop(latest_gid, None)
            return AgentTurnResponse(
                turn_id=turn_id,
                tier="reflex",
                reply=f"已取消待审批任务图 `{latest_gid}`。",
                backend_used="reflex_l0",
                reflex_action="reject_pending_graph",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        return None

    def _check_pending_handeye_confirmation(
        self,
        message: str,
        execution_mode: ExecutionMode,
        *,
        turn_id: str,
        t0: float,
    ) -> AgentTurnResponse | None:
        """Advance the 3-stage hand-eye confirmation flow (confirm_camera -> confirm_mode -> calibrate) deterministically."""
        calib_ops = self._ops.get("calib_ops")
        if calib_ops is None or not hasattr(calib_ops, "get_handeye_session"):
            return None
        sess = calib_ops.get_handeye_session()
        stage = str(sess.get("stage") or "idle")
        if stage not in ("confirm_camera", "confirm_mode"):
            return None

        low = message.strip().lower()
        if low.startswith("[skill:"):
            return None
        if any(k in low for k in ("取消", "算了", "退出标定", "cancel")):
            calib_ops.update_handeye_session(active=False, stage="idle")
            return AgentTurnResponse(
                turn_id=turn_id,
                tier="reflex",
                reply="已取消本次手眼标定确认。",
                backend_used="agent_ops",
                reflex_action="calib_handeye_cancelled",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        if stage == "confirm_camera":
            cams_info = self._get_cameras_info(refresh_usb=False)
            selected_cam = ""
            if any(k in low for k in ("侧视", "side_rgb", "side")):
                selected_cam = "side_rgb"
            elif any(k in low for k in ("前置", "front_rgb", "front")):
                selected_cam = "front_rgb"
            elif any(k in low for k in ("腕部", "wrist_rgbd", "wrist", "gemini", "orbbec", "深度")):
                selected_cam = "wrist_rgbd"
            else:
                for c in cams_info:
                    cid = str(c.get("cam_id") or "")
                    mdl = str(c.get("detected_model") or c.get("product_name") or "").lower()
                    if (cid and cid.lower() in low) or (mdl and mdl in low):
                        selected_cam = cid
                        break
            if not selected_cam and (
                any(tok in low for tok in (*_APPROVE_TOKENS, "第一", "第1", "选1"))
                or low.strip(" 。！!.") == "1"
            ):
                selected_cam = str((cams_info[0].get("cam_id") if cams_info else "") or "wrist_rgbd")
            if not selected_cam:
                return None

            # If user simultaneously named eye_in_hand / eye_to_hand in this turn, skip straight to calibrate
            mode_arg = ""
            if any(k in low for k in ("眼在手外", "eth", "外置")):
                mode_arg = "eye_to_hand"
            elif any(k in low for k in ("眼在手上", "eih")):
                mode_arg = "eye_in_hand"

            wiz_args: dict[str, Any] = {"wizard_type": "hand_eye", "cam_id": selected_cam}
            if mode_arg:
                wiz_args["mode"] = mode_arg
                wiz_args["stage"] = "calibrate"
            else:
                wiz_args["stage"] = "confirm_mode"
            res = self.tool_registry.execute("open_calibration_wizard", wiz_args, execution_mode=execution_mode)
            rdata = res.data or {}
            next_stage = str(rdata.get("stage") or "confirm_mode")
            return AgentTurnResponse(
                turn_id=turn_id,
                tier="reflex",
                reply=str(rdata.get("deterministic_reply") or res.summary),
                backend_used="agent_ops",
                reflex_action="calib_handeye_wizard" if next_stage == "calibrate" else "calib_handeye_confirm_mode",
                approval_card=res.card,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                extra=rdata,
            )

        # stage == "confirm_mode"
        selected_mode = ""
        if any(k in low for k in ("眼在手外", "eth", "外置", "三脚架")):
            selected_mode = "eye_to_hand"
        elif any(k in low for k in ("眼在手上", "eih", "腕上", "手上")):
            selected_mode = "eye_in_hand"
        elif any(tok in low for tok in (*_APPROVE_TOKENS, "推荐")):
            cur_cam = str(sess.get("cam_id") or "wrist_rgbd")
            selected_mode = "eye_to_hand" if cur_cam in ("front_rgb", "side_rgb") else "eye_in_hand"
        if not selected_mode:
            return None

        cur_cam = str(sess.get("cam_id") or ("front_rgb" if selected_mode == "eye_to_hand" else "wrist_rgbd"))
        res = self.tool_registry.execute(
            "open_calibration_wizard",
            {"wizard_type": "hand_eye", "stage": "calibrate", "cam_id": cur_cam, "mode": selected_mode},
            execution_mode=execution_mode,
        )
        rdata = res.data or {}
        return AgentTurnResponse(
            turn_id=turn_id,
            tier="reflex",
            reply=str(rdata.get("deterministic_reply") or res.summary),
            backend_used="agent_ops",
            reflex_action="calib_handeye_wizard",
            approval_card=res.card,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            extra=rdata,
        )

    @staticmethod
    def _extract_target_dest_from_grasp_phrase(raw: str) -> tuple[str, str] | None:
        m_place = re.search(
            r"(?:预演抓取|孪生预演|仿真预演|开始抓取|执行抓取|立即抓取|马上抓取|帮我抓(?:取|一下|起)?|抓一下|抓起|抓取|抓|把|将)\s*([#a-zA-Z0-9_\u4e00-\u9fa5 -]+?)\s*(?:放置到|放到|放进|放入|置入)\s*([#a-zA-Z0-9_\u4e00-\u9fa5 -]+)",
            raw,
            flags=re.IGNORECASE,
        )
        if m_place is not None:
            tgt = (m_place.group(1) or "").strip(" 。！!？?，,、的")
            dst = re.sub(r"(?:里面|之中|里头|中|里|内|上)$", "", (m_place.group(2) or "").strip(" 。！!？?，,、的")).strip()
            for prefix in ("这个", "那个", "桌面上的", "桌上的", "桌面的", "目标", "物体"):
                if tgt.lower().startswith(prefix):
                    tgt = tgt[len(prefix) :].strip()
            if tgt in ("物", "物体", "东西", "目标", "一下", "起", "取", "吧", "呀", "啊"):
                tgt = ""
            return (tgt, dst)
        m_act = re.search(
            r"(?:预演抓取|孪生预演|仿真预演|开始抓取|执行抓取|立即抓取|马上抓取|帮我抓(?:取|一下|起)?|抓一下|抓起|抓取|抓)\s*([#a-zA-Z0-9_\u4e00-\u9fa5-]*)",
            raw,
            flags=re.IGNORECASE,
        )
        if m_act is None:
            return None
        tgt = (m_act.group(1) or "").strip(" 。！!？?，,、的")
        for prefix in ("这个", "那个", "桌面上的", "桌上的", "桌面的", "目标", "物体"):
            if tgt.lower().startswith(prefix):
                tgt = tgt[len(prefix) :].strip()
        if tgt in ("物", "物体", "东西", "目标", "一下", "起", "取", "吧", "呀", "啊"):
            tgt = ""
        return (tgt, "")

    @classmethod
    def _parse_visual_grasp_rehearse_intent(cls, message: str) -> tuple[str, str] | None:
        raw = message.strip()
        low = raw.lower()
        if not low or _has_non_action_marker(low) or any(k in low for k in DYNAMIC_GRASP_KEYWORDS):
            return None
        has_twin_kw = any(k in low for k in ("孪生", "预演", "shadow preview", "rehearse", "数字孪生", "虚拟抓取", "仿真抓取"))
        has_grasp_kw = any(k in low for k in ("抓", "拿", "夹", "取", "放", "grasp", "pick"))
        if not (has_twin_kw and has_grasp_kw):
            return None
        extracted = cls._extract_target_dest_from_grasp_phrase(raw)
        return extracted if extracted is not None else ("", "")

    @classmethod
    def _parse_visual_grasp_execute_intent(cls, message: str) -> tuple[str, str] | None:
        """Parse visual grasp execution commands like '开始抓取', '抓取toy', or '抓取toy放置到box中'.

        Returns ``(target, destination)`` when matched, or ``None`` otherwise.
        """
        raw = message.strip()
        low = raw.lower()
        if not low or _has_non_action_marker(low) or any(k in low for k in DYNAMIC_GRASP_KEYWORDS):
            return None
        exclude_tokens = (
            "视觉抓取",
            "启动视觉抓取",
            "打开视觉抓取",
            "visual grasp",
            "孪生",
            "数字孪生",
            "预演",
            "rehearse",
            "拖动",
            "重设",
            "位姿",
            "取消",
            "标定",
            "手眼",
            "重力",
            "手掌",
            "palm",
            "遥操",
            "threshold",
            "阈值",
            "置信度",
            "类别",
            "标签",
            "算法",
            "速度",
            "obb",
            "graspnet",
            "anygrasp",
            "沿用默认",
            "用默认",
            "默认位姿",
            "失败",
            "为什么",
            "怎么",
        )
        if any(k in low for k in exclude_tokens):
            return None
        if re.fullmatch(r"(?:请|现在|立刻|马上|直接|帮我)?(?:开始|执行|立即|马上)?抓取?(?:吧|呀|啊)?[。！!]*", low) and "抓" in low:
            return ("", "")
        return cls._extract_target_dest_from_grasp_phrase(raw)

    @classmethod
    def _match_visual_grasp_execute_intent(cls, message: str) -> str | None:
        """Match explicit visual grasp execution commands like '开始抓取' or '抓取toy'.
        Returns target string (possibly '') when matched, or None when not a direct pick command.
        """
        parsed = cls._parse_visual_grasp_execute_intent(message)
        return parsed[0] if parsed is not None else None

    def _check_visual_grasp_rehearse_intent(
        self,
        message: str,
        execution_mode: ExecutionMode,
        *,
        turn_id: str,
        t0: float,
    ) -> AgentTurnResponse | None:
        """Deterministically run 3D Digital Twin pick/place rehearsal when user asks for twin/shadow preview."""
        vg_ops = self._ops.get("vision_grasp_ops")
        if vg_ops is None or not hasattr(vg_ops, "vision_grasp_rehearse"):
            return None
        parsed = self._parse_visual_grasp_rehearse_intent(message)
        if parsed is None:
            return None
        reh_tgt, reh_dst = parsed
        reh_args: dict[str, Any] = {}
        if reh_tgt:
            reh_args["target"] = reh_tgt
        if reh_dst:
            reh_args["destination"] = reh_dst
            reh_args["mode"] = "pick_and_place"
        low = message.lower()
        if "anygrasp" in low:
            reh_args["algorithm"] = "anygrasp"
        elif "graspnet" in low:
            reh_args["algorithm"] = "graspnet"
        elif "obb" in low:
            reh_args["algorithm"] = "obb"
        rres = self.tool_registry.execute("rehearse_visual_grasp_in_twin", reh_args, execution_mode=execution_mode)
        rdata = dict(rres.data or {})
        reply = str(rdata.get("deterministic_reply") or rres.summary)
        return AgentTurnResponse(
            turn_id=turn_id,
            tier="reflex",
            reply=reply,
            backend_used="agent_ops",
            reflex_action="visual_grasp_twin_rehearse",
            approval_card=rres.card,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            extra=rdata,
        )

    def _check_visual_grasp_execute_intent(
        self,
        message: str,
        execution_mode: ExecutionMode,
        *,
        turn_id: str,
        t0: float,
    ) -> AgentTurnResponse | None:
        """Deterministically execute visual grasp when user already saved an observation pose and says '开始抓取'/'抓取<obj>'."""
        vg_ops = self._ops.get("vision_grasp_ops")
        if vg_ops is None or not hasattr(vg_ops, "get_vision_grasp_session"):
            return None
        sess = vg_ops.get_vision_grasp_session()
        if not bool(sess.get("has_observation_pose", False)) or bool(sess.get("pose_drag_active", False)):
            return None
        parsed = self._parse_visual_grasp_execute_intent(message)
        if parsed is None:
            return None
        exec_tgt, exec_dst = parsed
        pose_args: dict[str, Any] = {"action": "execute_grasp"}
        if exec_tgt:
            pose_args["target"] = exec_tgt
        if exec_dst:
            pose_args["destination"] = exec_dst
        eres = self.tool_registry.execute("manage_visual_grasp_pose", pose_args, execution_mode=execution_mode)
        edata = dict(eres.data or {})
        reply = str(edata.get("deterministic_reply") or eres.summary)
        return AgentTurnResponse(
            turn_id=turn_id,
            tier="reflex",
            reply=reply,
            backend_used="agent_ops",
            reflex_action="vision_grasp_execute",
            approval_card=eres.card,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            extra=edata,
        )

    def handle_chat(
        self,
        message: str,
        *,
        execution_mode: ExecutionMode = ExecutionMode.REAL_DRY_RUN,
        image_jpeg: bytes | None = None,
        source: str = "web",
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> AgentTurnResponse:
        return self._route(message, execution_mode, image_jpeg, source, on_event, {})

    def _route(self, message, execution_mode, image_jpeg, source, on_event, options):
        from .assistant import detect
        t0 = time.perf_counter()
        turn_id = f"turn_{uuid.uuid4().hex[:8]}"
        # Stop requests bypass classification, indexing, and language model calls.
        low = normalized(message)
        def respond(action, reply, **extra):
            return AgentTurnResponse(turn_id=turn_id, tier="reflex", reply=reply,
                                     reflex_action=action, extra=extra)
        if emergency(message):
            action, reply = self._check_reflex(message)
            return respond(action, reply)
        if low in RESET or (self.bridge.backend_name == "real" and low in (
                *REFLEX_HOME_TOKENS, "归位", "go home", "回到原点", *REFLEX_RESUME_TOKENS, "继续", "resume",
                "使能电机", "确认使能实机电机", "开启电机", "enable motors", "失能电机", "关闭电机", "disable motors")):
            route = ("robot/clear_estop" if low in RESET else
                     "graph/resume" if low in (*REFLEX_RESUME_TOKENS, "继续", "resume") else
                     "robot/enable" if low in ("使能电机", "确认使能实机电机", "开启电机", "enable motors") else
                     "robot/disable" if low in ("失能电机", "关闭电机", "disable motors") else "robot/safe_home")
            proposal = self.propose_motion(route, source) if self.propose_motion and self.bridge.backend_name == "real" else None
            return respond("local_confirmation_required", "未执行动作，请在本机工作站确认。", proposal=proposal)
        if self.bridge.backend_name == "real" and low in _REJECT_TOKENS:
            return respond("select_proposal", "请在待审批卡上拒绝对应方案，运行中任务不会受影响。")
        if self.bridge.backend_name == "real" and approves(low):
            return respond("local_confirmation_required", "语音和文字仅可提案，请在本机确认对应任务。")
        # A gravity diagnostic wizard only describes the procedure. Opening it
        # must not be confused with approving a run.
        diagnostic = (execution_mode == ExecutionMode.REAL_DRY_RUN and
                      bool(re.fullmatch(r"(?:我想)?启动重力补偿测试一下是否还会下坠", low)))
        _has_decision_or_neg = any(
            tok in low
            for tok in (*_APPROVE_TOKENS, "不批准", "没批准", "未批准", "disapprove", "unapproved", "不要", "先别", "禁止", "don't", "do not", "never")
        )
        _is_help_or_diag_q = (not _has_decision_or_neg) and bool(
            re.search(
                r"为什么.*(?:失败|不行|报错|卡住|抓不到)|(?:失败|报错|异常).*原因|(?:怎么|如何)(?:用|使用|操作|设置|标定|开启|配置)|教程|步骤|帮助",
                low,
            )
        )
        if not diagnostic and not _is_help_or_diag_q and low not in _REJECT_TOKENS and (non_action(low) or (
                any(tok in low for tok in _APPROVE_TOKENS) and not approves(low))) and re.search(
                r"批准|执行|回零|归位|急停|使能|运动|启动|恢复|继续|抓取|回放|approve|confirm|home|resume|replay|enable|pick|拿起|放进|grab|夹紧|开爪|闭爪", low):
            return respond("non_action", "未执行任何动作。请使用明确的任务指令或打开对应的操作卡。")
        if re.search(r"抓|拿|放进|pick|grab|#", low) and not low.startswith("[skill:"):
            _, _, choices, ambiguous = resolve(low, self.belief)
            if ambiguous:
                from .scene_intent import candidate_cards
                labels = "、".join(f"#{o.obj_id} {o.label}" for o in choices)
                return respond("select_target", f"请核对当前画面并指定完整目标编号。{labels or '目标已不在画面中'}",
                               instruction=message, candidates=candidate_cards(choices, self.bridge))
        if not emergency(message):
            mode = detect(message, options)
            if mode == "help" and not options.get("remote") and not options.get("attachment") and not options.get("image"):
                info = self._camera_or_palm_info(message.lower())
                if info:
                    reply, action, extra = info
                    return self._log_turn(message, execution_mode, AgentTurnResponse(
                        turn_id=turn_id,tier="habit",reply=reply,reflex_action=action,
                        extra=extra,backend_used="live_profile",latency_ms=(time.perf_counter()-t0)*1000))
            if mode != "operate":
                if mode == "develop" and not options.get("local"):
                    return AgentTurnResponse(turn_id=turn_id,tier="llm",reply="仅本机工作站可以创建开发任务。")
                resp = self.assistant.answer(message, mode, options, on_event)
                return self._log_turn(message, execution_mode, resp)
        self.memory.append_turn("user", message)

        # ── Tier 0: Hard Safety Reflex (<20 ms, zero LLM latency) ─────────
        reflex = self._check_reflex(message)
        if reflex is not None:
            action, reply = reflex
            resp = AgentTurnResponse(
                turn_id=turn_id,
                tier="reflex",
                reply=reply,
                backend_used="reflex_l0",
                reflex_action=action,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            if on_event is not None:
                on_event({"type": "token", "delta": reply})
            self.memory.append_turn("assistant", reply, {"tier": "reflex", "action": action})
            return self._log_turn(message, execution_mode, resp)

        if self.bridge.backend_name == "real":
            def _emit_real(resp: AgentTurnResponse) -> AgentTurnResponse:
                if on_event is not None:
                    try:
                        if resp.proposed_graph is not None:
                            on_event({"type": "graph", "graph": resp.proposed_graph.model_dump(mode="json")})
                        if resp.approval_card is not None:
                            on_event({"type": "card", "card": resp.approval_card.model_dump(mode="json")})
                        if resp.reply:
                            on_event({"type": "token", "delta": resp.reply})
                    except Exception:
                        pass
                return self._log_turn(message, execution_mode, resp)

            # 1) Diagnostic / failure / status queries stay strictly read-only.
            if re.search(r"诊断|故障|状态|失败|报错|抓不到|卡住|diagnos|status|fail", low):
                return _emit_real(self._real_diagnostic_reply(turn_id))
            # 2) Short follow-up refinements stay in proposal flow.
            if low in ("换成左边那个", "换成右边那个", "再轻一点", "继续刚才的任务"):
                return _emit_real(self._real_proposal(message, execution_mode, turn_id, options, source, on_event))
            # 3) Read-only hand-eye wizard step confirmations.
            he_confirm_resp = self._check_pending_handeye_confirmation(
                message, execution_mode, turn_id=turn_id, t0=t0
            )
            if he_confirm_resp is not None:
                self.memory.append_turn("assistant", he_confirm_resp.reply, {"tier": he_confirm_resp.tier, "action": he_confirm_resp.reflex_action})
                return _emit_real(he_confirm_resp)
            # 4) Restore rich interactive wizards & side-panel routing (proposal-only; motors still require local 428 confirmation).
            # Block direct verbal sub-commands that previously called moving ops directly inside _try_deterministic_interactive_wizard.
            _direct_real_mutating_words = (
                "记录夹爪闭合", "设为夹爪闭合", "标记夹爪闭合", "保存夹爪闭合",
                "记录夹爪张开", "设为夹爪张开", "标记夹爪张开", "保存夹爪张开",
                "保存夹爪设置", "保存夹爪开合", "保存夹爪行程", "确认保存夹爪",
                "保存当前位置为home", "保存home", "保存 home", "确认保存home", "设为home", "保存为home",
                "测试home", "移动到home", "回到新home", "测试移动到home",
                "采集手眼样本", "采集标定样本", "拍一组手眼", "采手眼样本", "capture handeye",
                "求解手眼标定", "计算手眼标定", "保存手眼标定", "solve handeye",
                "清空手眼样本", "清除手眼样本", "重置手眼样本",
            )
            if not any(k in low for k in _direct_real_mutating_words):
                det_resp = self._try_deterministic_interactive_wizard(
                    message, execution_mode, turn_id=turn_id, t0=t0
                )
                if det_resp is not None:
                    self.memory.append_turn(
                        "assistant",
                        det_resp.reply,
                        {"tier": det_resp.tier, "action": det_resp.reflex_action, "skill": det_resp.matched_skill},
                    )
                    return _emit_real(det_resp)
            return _emit_real(self._real_proposal(message, execution_mode, turn_id, options, source, on_event))

        # Resolve the most recently presented teach approval before an older
        # pending graph can consume the same spoken confirmation.
        low = message.strip().lower()
        if (
            self.pending_teach_replay is not None
            and self._last_pending_approval_kind == "teach_replay"
            and not _has_non_action_marker(low)
            and low.strip(" 。！!.") in (*_APPROVE_TOKENS, *_REJECT_TOKENS, "取消回放", "取消示教回放", "取消")
        ):
            teach_resp = self._handle_operational_command(
                message, execution_mode, turn_id=turn_id, t0=t0
            )
            if teach_resp is not None:
                if on_event is not None:
                    on_event({"type": "token", "delta": teach_resp.reply})
                return self._log_turn(message, execution_mode, teach_resp)

        verbal_resp = self._check_pending_graph_verbal_decision(
            message, execution_mode, turn_id=turn_id, t0=t0
        )
        if verbal_resp is not None:
            if on_event is not None:
                on_event({"type": "token", "delta": verbal_resp.reply})
            self.memory.append_turn("assistant", verbal_resp.reply, {"tier": verbal_resp.tier, "action": verbal_resp.reflex_action})
            return self._log_turn(message, execution_mode, verbal_resp)

        he_confirm_resp = self._check_pending_handeye_confirmation(
            message, execution_mode, turn_id=turn_id, t0=t0
        )
        if he_confirm_resp is not None:
            if on_event is not None:
                if he_confirm_resp.approval_card is not None:
                    on_event({"type": "card", "card": he_confirm_resp.approval_card.model_dump(mode="json")})
                on_event({"type": "token", "delta": he_confirm_resp.reply})
            self.memory.append_turn("assistant", he_confirm_resp.reply, {"tier": he_confirm_resp.tier, "action": he_confirm_resp.reflex_action})
            return self._log_turn(message, execution_mode, he_confirm_resp)

        vg_reh_resp = self._check_visual_grasp_rehearse_intent(
            message, execution_mode, turn_id=turn_id, t0=t0
        )
        if vg_reh_resp is not None:
            if on_event is not None:
                if vg_reh_resp.approval_card is not None:
                    on_event({"type": "card", "card": vg_reh_resp.approval_card.model_dump(mode="json")})
                on_event({"type": "token", "delta": vg_reh_resp.reply})
            self.memory.append_turn("assistant", vg_reh_resp.reply, {"tier": vg_reh_resp.tier, "action": vg_reh_resp.reflex_action})
            return self._log_turn(message, execution_mode, vg_reh_resp)

        vg_exec_resp = self._check_visual_grasp_execute_intent(
            message, execution_mode, turn_id=turn_id, t0=t0
        )
        if vg_exec_resp is not None:
            if on_event is not None:
                if vg_exec_resp.approval_card is not None:
                    on_event({"type": "card", "card": vg_exec_resp.approval_card.model_dump(mode="json")})
                on_event({"type": "token", "delta": vg_exec_resp.reply})
            self.memory.append_turn("assistant", vg_exec_resp.reply, {"tier": vg_exec_resp.tier, "action": vg_exec_resp.reflex_action})
            return self._log_turn(message, execution_mode, vg_exec_resp)

        def _emit_turn_events(resp: AgentTurnResponse) -> AgentTurnResponse:
            if on_event is not None:
                try:
                    if resp.proposed_graph is not None:
                        on_event({"type": "graph", "graph": resp.proposed_graph.model_dump(mode="json")})
                    if resp.approval_card is not None:
                        on_event({"type": "card", "card": resp.approval_card.model_dump(mode="json")})
                    if resp.reply:
                        on_event({"type": "token", "delta": resp.reply})
                except Exception:
                    pass
            return self._log_turn(message, execution_mode, resp)

        # ── Deterministic Interactive Wizards & Skill-Library Bridge (bypasses LLM mistakes) ──
        det_resp = self._try_deterministic_interactive_wizard(
            message, execution_mode, turn_id=turn_id, t0=t0
        )
        if det_resp is not None:
            self.memory.append_turn(
                "assistant",
                det_resp.reply,
                {"tier": det_resp.tier, "action": det_resp.reflex_action, "skill": det_resp.matched_skill},
            )
            return _emit_turn_events(det_resp)

        # ── Live LLM Path: Genuine Autonomous Embodied ReAct Engine ──────
        if self.llm_router.has_live_llm():
            resp = self.react_engine.run(
                message,
                execution_mode=execution_mode,
                turn_id=turn_id,
                t0=t0,
                source=source,
                on_event=on_event,
            )
            self.memory.append_turn(
                "assistant",
                resp.reply,
                {
                    "tier": resp.tier,
                    "backend": resp.backend_used,
                    "react": True,
                    "trace_steps": len(resp.trace_steps),
                    "graph_id": resp.proposed_graph.graph_id if resp.proposed_graph else None,
                },
            )
            return self._log_turn(message, execution_mode, resp)

        # ── Offline Deterministic Fallback (when Ollama & Cloud APIs are offline) ─
        _emit_offline = _emit_turn_events

        op_resp = self._handle_operational_command(message, execution_mode, turn_id=turn_id, t0=t0)
        if op_resp is not None:
            return _emit_offline(op_resp)

        # ── Tier 1: Habit (fast Skill match) ──────────────────────────────
        low_off = message.strip().lower()
        wants_calib_explicit = any(k in low_off for k in ("重新标定", "重标", "参数辨识", "摩擦辨识", "动力学辨识"))
        wants_auto_hover = any(k in low_off for k in ("全自动悬停", "自动悬停", "定点悬停", "5s悬停", "5秒悬停"))
        wants_hover_test = (
            any(k in low_off for k in ("测试", "检验", "检查", "验证", "自测", "测一下", "悬停"))
            and any(k in low_off for k in ("重力", "下坠", "悬停", "gravity"))
            and not wants_calib_explicit
        )
        if wants_hover_test and not wants_auto_hover:
            grav_res = self.tool_registry.execute("open_calibration_wizard", {"wizard_type": "gravity_comp_test"}, execution_mode=execution_mode)
            if grav_res.ok and grav_res.card is not None:
                gdata = grav_res.data or {}
                intro = str(gdata.get("guide_intro") or "")
                steps_lines = "\n".join(str(s) for s in (gdata.get("guide_steps") or []))
                reply = (
                    "### 重力补偿手动拖拽测试向导\n"
                    f"- **功能简介**：{intro}\n\n"
                    "**操作步骤**：\n"
                    f"{steps_lines}"
                )
                resp = AgentTurnResponse(
                    turn_id=turn_id,
                    tier="habit",
                    reply=reply,
                    backend_used="agent_ops",
                    reflex_action="calib_gravity_comp_wizard",
                    approval_card=grav_res.card,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    extra=gdata,
                )
                self.memory.append_turn("assistant", reply, {"tier": "habit", "action": "calib_gravity_comp_wizard"})
                return _emit_offline(resp)

        matched = (
            next((s for s in self.skill_loader.list_skills() if s.name == "gravity_comp_test"), None)
            if (wants_hover_test and wants_auto_hover)
            else self.skill_loader.match_habit_skill(message)
        )
        from rebot_contracts.grippers import skill_available
        if matched and not skill_available(self.profile, matched.name):
            return _emit_offline(AgentTurnResponse(
                turn_id=turn_id, tier="habit", reply="当前夹爪不支持该触觉技能，需安装自研 V13.1 并完成双指核验。",
                backend_used="live_profile", reflex_action="unsupported_hardware"))
        if matched is not None and matched.has_workflow:
            from .tool_registry import check_graph_right_wall_block

            wf = self.skill_loader.load_workflow(matched.name)
            graph = self._customize_graph_for_instruction(wf, message, execution_mode, skill_name=matched.name)
            wall_blocked, wall_reason = check_graph_right_wall_block(self, graph)
            eff_mode = ExecutionMode.REAL_DRY_RUN if wall_blocked else execution_mode
            if wall_blocked:
                graph.execution_mode = eff_mode
            self._register_pending_graph(graph)
            is_real_dry = getattr(self.bridge, "backend_name", "") == "real" and eff_mode == ExecutionMode.REAL_DRY_RUN
            card_fields: list[dict[str, Any]] = [
                {"name": "graph_id", "value": graph.graph_id},
                {"name": "skill", "value": matched.name},
                {"name": "mode", "value": eff_mode.value},
                {"name": "nodes", "value": [f"{n.id}:{n.plugin}" for n in graph.nodes]},
            ]
            if wall_blocked:
                card_actions = ["open_calibration", "approve_run_sim", "cancel"]
                card_fields.append({"name": "技能校验", "value": wall_reason})
                card_summary = f"命中 Habit 技能 `{matched.name}`，但展开校验失败：{wall_reason}"
            else:
                card_actions = (
                    ["approve_run_real", "approve_run_sim", "edit_in_graph", "cancel"]
                    if (is_real_dry and matched.name in {"palm_vision_tracking", "auto_gravity_friction_calib", "gravity_comp_test", "auto_handeye_calibration", "calibrate_and_autotune"})
                    else ["approve_run", "edit_in_graph", "cancel"]
                )
                card_summary = f"命中 Habit 技能 `{matched.name}`（{len(graph.nodes)} 节点，模式={eff_mode.value}）。可先在任务图编辑参数/开关 CBF，或直接审批执行。"
            card = UICardSchema(
                card_id=f"approve_{graph.graph_id}",
                card_type="ApprovalCard",
                title=f"技能任务图就绪: {matched.title}",
                summary=card_summary,
                risk_tier=RiskTier(matched.risk_tier) if matched.risk_tier in RiskTier._value2member_map_ else RiskTier.L2_REAL_MOTION,
                fields=card_fields,
                actions=card_actions,
            )
            if wall_blocked:
                reply = (
                    f"已命中 `{matched.title}`，但当前真机尚未完成 **右侧 340 mm 边界现场验收**（{wall_reason}），"
                    "L0 门禁暂不允许真机执行。\n"
                    f"- 本卡片已锁定为 **3D Dry-Run 预演**（`{eff_mode.value}`），可安全点击 **「仅 3D 预演」**。\n"
                    "- 请点击 **「前往右侧边界现场验收」**（标定中心 → 专项安全设置）录入实测并保存后，再重新发起真机标定。"
                )
            elif matched.name == "auto_handeye_calibration":
                he_p = next((n.params for n in graph.nodes if n.plugin == "calibration.auto_handeye"), {})
                he_m = str(he_p.get("mode") or "eye_in_hand")
                he_cam_id = str(he_p.get("cam_id") or "wrist_rgbd")
                calib_ops_h = self._ops.get("calib_ops")
                if calib_ops_h is not None and hasattr(calib_ops_h, "update_handeye_session"):
                    calib_ops_h.update_handeye_session(
                        active=True, stage="calibrate", cam_id=he_cam_id, mode=he_m, workflow_mode="auto"
                    )
                board_hint = (
                    "请先将 **4×4 ArUco 标定板放到机械臂正前方约 40 cm 左右的桌面**（平放无反光），确认右侧画面可见标定板后再批准执行。"
                    if he_m == "eye_in_hand"
                    else "请先将 **4×4 ArUco 标定板刚性固定在末端夹爪上**并朝向外部相机，确认画面可见后再批准执行。"
                )
                reply = (
                    f"已通过 **Habit 技能库** 命中 `{matched.title}`，生成 {len(graph.nodes)} 节点自动手眼标定任务图 "
                    f"（相机 `{he_cam_id}` · 模式 `{he_m}` · `{eff_mode.value}`）。\n"
                    f"- **放置提示**：{board_hint}"
                )
            else:
                reply = (
                    f"已通过 **Habit 技能库** 命中 `{matched.title}`，生成 {len(graph.nodes)} 节点混合任务图 "
                    f"（当前模式 `{eff_mode.value}`）。请确认审批卡片开始执行，或在左侧「混合任务图」中调整参数/断点。"
                )
            resp = AgentTurnResponse(
                turn_id=turn_id,
                tier="habit",
                reply=reply,
                backend_used="habit_skill",
                matched_skill=matched.name,
                proposed_graph=graph,
                approval_card=card,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            self.memory.append_turn("assistant", reply, {"tier": "habit", "skill": matched.name, "graph_id": graph.graph_id})
            return _emit_offline(resp)

        # ── Tier 2: Multimodal LLM Planner with VRAM failover ─────────────
        registered_ids = {m.id for m in self.registry.list_manifests()}
        plugins_text = "\n".join(
            f"- {m.id} [{m.risk_tier.value}] inputs={m.inputs}: {m.description}"
            for m in self.registry.list_manifests()
        )
        skills_text = "\n".join(
            f"- {s.name}: {s.title} — {s.description}" for s in self.skill_loader.list_skills()
        )
        recent_turns = self.memory.get_working_turns(8)[:-1]  # exclude current user turn appended above
        history_text = "\n".join(f"{t['role']}: {str(t['content'])[:200]}" for t in recent_turns)
        sys_prompt = (
            "你是 ReBot Hub (B601-RS 具身智能机械臂平台) 的总控 Agent。"
            "结合场景观测、触觉记忆与可用插件回答用户问题；如需机械臂动作，请在回复中附带合法的 HybridTaskGraph JSON 代码块：\n"
            '```json\n{"graph_id":"plan_1","nodes":[{"id":"n1","kind":"action","plugin":"<必须来自可用插件列表>","params":{}}]}\n```\n'
            f"可用插件:\n{plugins_text}\n可用技能:\n{skills_text}"
        )
        cam_lines = "\n".join(self._format_cameras_summary_lines(refresh_usb=False))
        user_prompt = (
            (f"最近对话:\n{history_text}\n\n" if history_text else "")
            + f"当前已识别相机:\n{cam_lines}\n"
            + f"当前场景状态:\n{self.belief.scene_summary_text()}\n"
            + f"最近触觉记忆: {self.memory.read_tactile_memory(4)}\n"
            + f"用户指令: {message}"
        )
        fallback_graph = self._synthesize_graph_fallback(message, execution_mode)
        fallback_reply = (
            f"已基于当前场景解析指令并生成 {len(fallback_graph.nodes)} 节点任务图。"
            if fallback_graph is not None
            else self._build_scene_qa_reply(message)
        )
        llm_res = self.llm_router.generate(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            image_jpeg=image_jpeg,
            fallback_reply=fallback_reply,
        )

        proposed_graph = fallback_graph
        if llm_res.structured_json and "nodes" in llm_res.structured_json:
            try:
                cand_graph = HybridTaskGraphSpec.model_validate(llm_res.structured_json)
                # Reject hallucinated plugin IDs that do not exist in PluginRegistry
                bad_plugins = [
                    n.plugin
                    for n in cand_graph.nodes
                    if n.kind in ("action", "pipeline_stage") and n.plugin not in registered_ids
                ]
                if not bad_plugins:
                    cand_graph.graph_id = f"{cand_graph.graph_id}_{uuid.uuid4().hex[:6]}"
                    cand_graph.execution_mode = execution_mode
                    proposed_graph = cand_graph
                else:
                    log_hub_event(
                        "agent",
                        "llm_graph_rejected_unknown_plugins",
                        level="WARNING",
                        summary=f"Rejected LLM graph with unknown plugins: {bad_plugins}",
                        data={"bad_plugins": bad_plugins},
                    )
            except Exception as exc:
                log_hub_event(
                    "agent",
                    "llm_graph_validation_failed",
                    level="WARNING",
                    summary=f"Failed to validate LLM structured graph JSON: {exc}",
                )

        card: UICardSchema | None = None
        if proposed_graph is not None:
            from .tool_registry import check_graph_right_wall_block

            wall_blocked, wall_reason = check_graph_right_wall_block(self, proposed_graph)
            eff_mode = ExecutionMode.REAL_DRY_RUN if wall_blocked else execution_mode
            if wall_blocked:
                proposed_graph.execution_mode = eff_mode
            self._register_pending_graph(proposed_graph)
            llm_fields = [
                {"name": "graph_id", "value": proposed_graph.graph_id},
                {"name": "mode", "value": eff_mode.value},
                {"name": "nodes", "value": [f"{n.id}:{n.plugin}" for n in proposed_graph.nodes]},
            ]
            if wall_blocked:
                llm_actions = ["open_calibration", "approve_run_sim", "cancel"]
                llm_fields.append({"name": "技能校验", "value": wall_reason})
                llm_summary = f"后端={llm_res.backend_used} | 展开校验失败：{wall_reason}"
            else:
                llm_actions = ["approve_run", "edit_in_graph", "cancel"]
                llm_summary = f"后端={llm_res.backend_used} | {len(proposed_graph.nodes)} 节点 | 模式={eff_mode.value}"
            card = UICardSchema(
                card_id=f"approve_{proposed_graph.graph_id}",
                card_type="ApprovalCard",
                title=f"AI 规划任务图: {proposed_graph.graph_id}",
                summary=llm_summary,
                risk_tier=RiskTier.L2_REAL_MOTION,
                fields=llm_fields,
                actions=llm_actions,
            )

        reply_text = llm_res.text
        if llm_res.backend_used == "mock" and proposed_graph is None:
            reply_text += (
                "\n\n💡 当前离线未连接大模型后端，未识别为具体动作指令。"
                "可说「支持哪些指令」、打开左侧「技能库」，或直接说「手掌追踪」「抬臂准备」「抓蓝色杯子放托盘」；"
                "亦可在设置中配置本地 Ollama / LLM API Key。"
            )

        resp = AgentTurnResponse(
            turn_id=turn_id,
            tier="llm",
            reply=reply_text,
            backend_used=llm_res.backend_used,
            failover_reason=llm_res.failover_reason,
            proposed_graph=proposed_graph,
            approval_card=card,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        self.memory.append_turn(
            "assistant",
            reply_text,
            {"tier": "llm", "backend": llm_res.backend_used, "failover": llm_res.failover_reason},
        )
        return _emit_offline(resp)

    def _try_deterministic_interactive_wizard(
        self,
        message: str,
        execution_mode: ExecutionMode,
        *,
        turn_id: str,
        t0: float,
    ) -> AgentTurnResponse | None:
        """Route unambiguous interactive calibration wizards & `[skill:<name>]` launches deterministically.

        Runs BEFORE `react_engine` so a live LLM can never mistakenly replace a gripper range
        wizard with `teleop.gripper_set(open)`, skip the Hand-Eye live camera monitor, or fail
        to link a Skills Library item to an interactive Agent card.
        """
        raw = message.strip()
        low = raw.lower()
        if not raw or _has_non_action_marker(low):
            return None

        def _make(
            reply: str,
            *,
            action: str,
            tier: Literal["habit", "llm", "reflex"] = "habit",
            matched_skill: str | None = None,
            proposed_graph: HybridTaskGraphSpec | None = None,
            approval_card: UICardSchema | None = None,
            extra: dict[str, Any] | None = None,
        ) -> AgentTurnResponse:
            return AgentTurnResponse(
                turn_id=turn_id,
                tier=tier,
                reply=reply,
                backend_used="deterministic_wizard",
                reflex_action=action,
                matched_skill=matched_skill,
                proposed_graph=proposed_graph,
                approval_card=approval_card,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                extra=extra or {},
            )

        calib_ops = self._ops.get("calib_ops")

        # ── 1) Explicit Skill Library → Agent Interactive Bridge (`[skill:<name>]`) ──
        m_skill = re.match(r"^\s*\[skill:([a-zA-Z0-9_-]+)\]\s*(.*)$", raw, flags=re.IGNORECASE)
        if not m_skill:
            m_skill = re.match(r"^\s*(?:运行技能|启动技能|使用技能|调用技能)\s+([a-zA-Z0-9_-]+)\s*$", raw)
        if m_skill:
            skill_name = m_skill.group(1).strip().lower()
            extra_note = (m_skill.group(2) or "").strip() if m_skill.lastindex and m_skill.lastindex >= 2 else ""
            return self._launch_skill_via_agent(
                skill_name, extra_note, execution_mode, turn_id=turn_id, t0=t0
            )

        if any(k in low for k in DYNAMIC_GRASP_KEYWORDS):
            return self._launch_skill_via_agent("dynamic_6d_cbf_pick_place",raw,execution_mode,turn_id=turn_id,t0=t0)

        # ── 2) Gripper open/close range calibration wizard (never swallowed by gripper_set) ──
        if calib_ops is not None:
            is_simple_grip_op = low.strip(" 。！!.") in (
                "张开夹爪", "打开夹爪", "夹爪张开", "闭合夹爪", "关闭夹爪", "夹爪闭合", "夹爪自检", "测试夹爪", "开合测试",
            )
            if not is_simple_grip_op:
                if any(k in low for k in ("记录夹爪闭合", "设为夹爪闭合", "标记夹爪闭合", "保存夹爪闭合")):
                    try:
                        gst = calib_ops.mark_gripper_limit("closed")
                        card = UICardSchema(
                            card_id=f"wizard_grip_{uuid.uuid4().hex[:6]}",
                            card_type="CalibrationWizardCard",
                            title="夹爪开合设置向导（已记录闭合位）",
                            summary="继续微调或拖动夹爪至最大安全张开位，再记录张开位并保存。",
                            risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                            fields=[
                                {"name": "当前 J7 角度", "value": f"{gst['current_gripper_deg']}°"},
                                {"name": "草稿 闭合/张开", "value": f"{gst.get('draft_closed_deg')}° / {gst.get('draft_open_deg')}°"},
                                {"name": "当前配置 闭合/张开", "value": f"{gst['closed_deg']}° / {gst['open_deg']}°"},
                            ],
                            actions=["gripper_jog_close", "gripper_jog_open", "gripper_mark_closed", "gripper_mark_open", "gripper_save_range", "gripper_confirm_current"],
                        )
                        return _make(
                            f"已记录 **夹爪闭合位草稿 = {gst.get('draft_closed_deg')}°**。请将夹爪张开到最大安全位置后，点击 **「记录张开位」**（或说「记录夹爪张开」）。",
                            action="calib_gripper_marked_closed",
                            approval_card=card,
                            extra=gst,
                        )
                    except ValueError as exc:
                        return _make(f"记录夹爪闭合位失败：{exc}", action="calib_gripper_error")

                if any(k in low for k in ("记录夹爪张开", "设为夹爪张开", "标记夹爪张开", "保存夹爪张开")):
                    try:
                        gst = calib_ops.mark_gripper_limit("open")
                        card = UICardSchema(
                            card_id=f"wizard_grip_{uuid.uuid4().hex[:6]}",
                            card_type="CalibrationWizardCard",
                            title="夹爪开合设置向导（已记录张开位）",
                            summary="确认闭合与张开角度无误后，点击「保存夹爪开合」写入配置并清除 gripper_stale。",
                            risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                            fields=[
                                {"name": "当前 J7 角度", "value": f"{gst['current_gripper_deg']}°"},
                                {"name": "草稿 闭合/张开", "value": f"{gst.get('draft_closed_deg')}° / {gst.get('draft_open_deg')}°"},
                                {"name": "当前配置 闭合/张开", "value": f"{gst['closed_deg']}° / {gst['open_deg']}°"},
                            ],
                            actions=["gripper_save_range", "gripper_confirm_current", "gripper_test_close", "gripper_test_open"],
                        )
                        return _make(
                            f"已记录 **夹爪张开位草稿 = {gst.get('draft_open_deg')}°**（草稿闭合={gst.get('draft_closed_deg')}°）。点击 **「保存夹爪开合」** 即可写入并清除 `gripper_stale`。",
                            action="calib_gripper_marked_open",
                            approval_card=card,
                            extra=gst,
                        )
                    except ValueError as exc:
                        return _make(f"记录夹爪张开位失败：{exc}", action="calib_gripper_error")

                if any(k in low for k in ("保存夹爪设置", "保存夹爪开合", "保存夹爪行程", "确认保存夹爪")):
                    try:
                        res = calib_ops.save_gripper_range()
                        card = UICardSchema(
                            card_id=f"wizard_grip_{uuid.uuid4().hex[:6]}",
                            card_type="CalibrationWizardCard",
                            title="夹爪开合行程已保存并热生效",
                            summary="新行程已写入 YAML 并清除 gripper_stale，同步至 L0 实时守护与手掌捏合映射。",
                            risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                            fields=[
                                {"name": "已生效闭合角", "value": f"{res['closed_deg']}°"},
                                {"name": "已生效张开角", "value": f"{res['open_deg']}°"},
                                {"name": "已持久化 YAML", "value": bool(res.get("profile_persisted"))},
                            ],
                            actions=["gripper_test_close", "gripper_test_open"],
                        )
                        return _make(
                            f"已保存新夹爪开合范围：**[{res['closed_deg']}°, {res['open_deg']}°]**，已热更新并清除 `gripper_stale`。可点击下方按钮测试闭合/张开，或直接回到视觉抓取。",
                            action="calib_gripper_saved",
                            approval_card=card,
                            extra=res,
                        )
                    except ValueError as exc:
                        return _make(f"保存夹爪范围失败：{exc}", action="calib_gripper_error")

                if any(
                    k in low
                    for k in (
                        "设置夹爪",
                        "夹爪设置",
                        "夹爪开合",
                        "标定夹爪",
                        "校准夹爪",
                        "夹爪行程",
                        "gripper calibration",
                        "set gripper",
                    )
                ):
                    gst = calib_ops.get_gripper_calib_status()
                    d_c = gst.get("draft_closed_deg")
                    d_o = gst.get("draft_open_deg")
                    draft_str = (
                        f"闭合 {d_c if d_c is not None else '未标'}° / 张开 {d_o if d_o is not None else '未标'}°"
                    )
                    card = UICardSchema(
                        card_id=f"wizard_grip_{uuid.uuid4().hex[:6]}",
                        card_type="CalibrationWizardCard",
                        title="夹爪开合设置向导 (J7 RS-00)",
                        summary="拖动滑块或微调按钮定位闭合/张开限位；点击「保存夹爪开合」将写入当前配置或草稿并清除 gripper_stale。",
                        risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                        fields=[
                            {"name": "当前 J7 角度", "value": f"{gst['current_gripper_deg']}°"},
                            {"name": "当前配置 闭合/张开", "value": f"{gst['closed_deg']}° / {gst['open_deg']}°"},
                            {"name": "草稿 闭合/张开", "value": draft_str},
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
                    reply = (
                        "### 夹爪开合行程设置向导\n"
                        f"- 当前已保存范围：**闭合 `{gst['closed_deg']}°` ~ 张开 `{gst['open_deg']}°`**，实时 J7=`{gst['current_gripper_deg']}°`\n\n"
                        "1. **定位闭合位**：拖动下方角度滑块（或点击 `-10° / -2° / +2° / +10°`）让指尖刚好轻触闭合，点击 **「记录闭合位」**。\n"
                        "2. **定位张开位**：继续张开至最大安全行程，点击 **「记录张开位」**。\n"
                        "3. **保存生效**：点击 **「保存夹爪开合」**（若当前已保存角度核对无误，也可直接点击保存确认以清除 `gripper_stale`），随后可点 **「测试闭合 / 测试张开」** 验证。"
                    )
                    return _make(reply, action="calib_gripper_wizard", approval_card=card, extra=gst)

            # ── 3) HOME pose wizard ──
            if any(
                k in low
                for k in (
                    "保存当前位置为home", "保存home", "保存 home", "确认保存home", "设为home", "保存为home",
                    "测试home", "移动到home", "回到新home", "测试移动到home",
                    "设置home", "设置 home", "修改home", "修改 home", "重新设置home", "标定home", "标定 home",
                    "新的home", "新home", "set home", "calibrate home",
                )
            ):
                return self._handle_operational_command(message, execution_mode, turn_id=turn_id, t0=t0)

            # ── 4) Hand-Eye Calibration wizard (always activates live camera monitor!) ──
            if any(
                k in low
                for k in (
                    "采集手眼样本", "采集标定样本", "拍一组手眼", "采手眼样本", "capture handeye",
                    "求解手眼标定", "计算手眼标定", "保存手眼标定", "solve handeye",
                    "清空手眼样本", "清除手眼样本", "重置手眼样本",
                )
            ):
                return self._handle_operational_command(message, execution_mode, turn_id=turn_id, t0=t0)

            if any(k in low for k in ("自动", "auto")) and any(
                k in low for k in ("手眼", "hand-eye", "handeye")
            ):
                from .tool_registry import check_graph_right_wall_block

                matched = next((s for s in self.skill_loader.list_skills() if s.name == "auto_handeye_calibration"), None)
                if matched is not None and matched.has_workflow:
                    wf = self.skill_loader.load_workflow(matched.name)
                    graph = self._customize_graph_for_instruction(
                        wf, message, execution_mode, skill_name=matched.name
                    )
                    wall_blocked, wall_reason = check_graph_right_wall_block(self, graph)
                    eff_mode = ExecutionMode.REAL_DRY_RUN if wall_blocked else execution_mode
                    if wall_blocked:
                        graph.execution_mode = eff_mode
                    self._register_pending_graph(graph)

                    he_p = next((n.params for n in graph.nodes if n.plugin == "calibration.auto_handeye"), {})
                    he_m = str(he_p.get("mode") or "eye_in_hand")
                    he_cam_id = str(he_p.get("cam_id") or "wrist_rgbd")
                    if hasattr(calib_ops, "update_handeye_session"):
                        calib_ops.update_handeye_session(
                            active=True, stage="calibrate", cam_id=he_cam_id, mode=he_m, workflow_mode="auto"
                        )

                    is_real_dry = getattr(self.bridge, "backend_name", "") == "real" and eff_mode == ExecutionMode.REAL_DRY_RUN
                    card_fields: list[dict[str, Any]] = [
                        {"name": "graph_id", "value": graph.graph_id},
                        {"name": "skill", "value": matched.name},
                        {"name": "mode", "value": eff_mode.value},
                        {"name": "nodes", "value": [f"{n.id}:{n.plugin}" for n in graph.nodes]},
                    ]
                    if wall_blocked:
                        card_actions = ["open_calibration", "approve_run_sim", "cancel"]
                        card_fields.append({"name": "技能校验", "value": wall_reason})
                        card_summary = f"命中 Habit 技能 `{matched.name}`，但展开校验失败：{wall_reason}"
                        reply = f"技能 `{matched.title}` 校验失败：{wall_reason}"
                    else:
                        card_actions = (
                            ["approve_run_real", "approve_run_sim", "edit_in_graph", "cancel"]
                            if is_real_dry
                            else ["approve_run", "edit_in_graph", "cancel"]
                        )
                        card_summary = f"命中 Habit 技能 `{matched.name}`（{len(graph.nodes)} 节点，模式={eff_mode.value}）。可先在任务图编辑参数/开关 CBF，或直接审批执行。"
                        board_hint = (
                            "请先将 **4×4 ArUco 标定板放到机械臂正前方约 40 cm 左右的桌面**（平放无反光），确认右侧画面可见标定板后再批准执行。"
                            if he_m == "eye_in_hand"
                            else "请先将 **4×4 ArUco 标定板刚性固定在末端夹爪上**并朝向外部相机，确认画面可见后再批准执行。"
                        )
                        reply = (
                            f"已通过 **Habit 技能库** 命中 `{matched.title}`，生成 {len(graph.nodes)} 节点自动手眼标定任务图 "
                            f"（相机 `{he_cam_id}` · 模式 `{he_m}` · `{eff_mode.value}`）。\n"
                            f"- **放置提示**：{board_hint}"
                        )
                    card = UICardSchema(
                        card_id=f"approve_{graph.graph_id}",
                        card_type="ApprovalCard",
                        title=f"技能任务图就绪: {matched.title}",
                        summary=card_summary,
                        risk_tier=RiskTier(matched.risk_tier) if matched.risk_tier in RiskTier._value2member_map_ else RiskTier.L2_REAL_MOTION,
                        fields=card_fields,
                        actions=card_actions,
                    )
                    return AgentTurnResponse(
                        turn_id=turn_id,
                        tier="habit",
                        reply=reply,
                        backend_used="habit_skill",
                        matched_skill=matched.name,
                        proposed_graph=graph,
                        approval_card=card,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )

            if not any(k in low for k in ("自动", "auto")) and any(
                k in low
                for k in (
                    "摄像头手眼标定", "相机手眼标定", "手眼标定", "标定摄像头", "标定相机", "hand-eye", "handeye",
                )
            ):
                return self._handle_operational_command(message, execution_mode, turn_id=turn_id, t0=t0)

        # ── 5) Overhauled skills deterministic routing & multi-skill composition ──
        if any(k in low for k in ("先", "然后", "接着", "再")) and any(k in low for k in ("再", "然后", "接着", "最后")):
            from .skill_playbooks import SKILL_PLAYBOOKS
            hits: list[tuple[int, str]] = []
            for sk_name, pb in SKILL_PLAYBOOKS.items():
                best_pos = -1
                for kw in [sk_name, str(pb.get("title", "")), *(pb.get("keywords") or [])]:
                    kw_l = str(kw).strip().lower()
                    if len(kw_l) >= 2:
                        pos = low.find(kw_l)
                        if pos >= 0 and (best_pos < 0 or pos < best_pos):
                            best_pos = pos
                if best_pos >= 0:
                    hits.append((best_pos, sk_name))
            hits.sort(key=lambda pair: pair[0])
            uniq_skills: list[str] = []
            for _, sn in hits:
                if sn not in uniq_skills:
                    uniq_skills.append(sn)
            if len(uniq_skills) >= 2:
                comp = self.tool_registry.execute(
                    "compose_skill_graph",
                    {"blocks": [{"skill_name": sn} for sn in uniq_skills[:5]], "graph_title": raw[:28]},
                    execution_mode=execution_mode,
                )
                if comp.ok and comp.card is not None:
                    return _make(
                        str((comp.data or {}).get("deterministic_reply") or comp.summary),
                        action="compose_skill_graph",
                        proposed_graph=comp.proposed_graph,
                        approval_card=comp.card,
                        extra=comp.data or {},
                    )

        is_multi_sorting_rule = (
            low.count("放到") >= 2
            or (
                "放到" in low
                and any(k in low for k in ("分类", "分拣", "整理", "收拾", "所有", "全部", "分别", "批量", "左边", "右边", "左区", "右区"))
                and not any(k in low for k in ("抓取", "抓起", "拿起", "拿取"))
            )
        )
        if any(k in low for k in ("分类收纳", "分拣入盘", "多物分拣", "整理桌面", "收拾桌面")) or is_multi_sorting_rule:
            res = self.tool_registry.execute("open_sorting_console", {"nl_rules": raw}, execution_mode=execution_mode)
            if res.ok and res.card is not None:
                return _make(
                    str((res.data or {}).get("deterministic_reply") or res.summary),
                    action="skill_sorting_console",
                    matched_skill="tabletop_bin_sorting",
                    proposed_graph=res.proposed_graph,
                    approval_card=res.card,
                    extra=res.data or {},
                )

        if any(k in low for k in ("动态追踪", "6d追踪", "6d 位姿追踪", "6d位姿追踪", "动态6d", "动态 6d", "6d姿态追踪", "eskf追踪", "启动追踪", "无模型追踪", "foundationpose")):
            act = "start" if any(k in low for k in ("启动", "开启", "开始")) else ("stop" if "停止" in low else "status")
            t_mode = "foundationpose" if any(k in low for k in ("foundationpose", "有模型", "网格模型", "3d扫描", "3d 扫描")) else "model_free"
            res = self.tool_registry.execute(
                "open_eskf_tracking_console",
                {"action": act, "tracking_mode": t_mode},
                execution_mode=execution_mode,
            )
            if res.ok and res.card is not None:
                return _make(
                    str((res.data or {}).get("deterministic_reply") or res.summary),
                    action="skill_eskf_tracking",
                    matched_skill="track_moving_target_6d",
                    approval_card=res.card,
                    extra=res.data or {},
                )

        if any(
            k in low
            for k in (
                "触觉空载归零",
                "触觉归零",
                "触觉标定",
                "标定触觉",
                "校准触觉",
                "左右指核验",
                "sen0705标定",
                "sen0705 标定",
                "tactile zero",
                "tactile calib",
            )
        ):
            return self._launch_skill_via_agent(
                "auto_tactile_zero_calib", raw, execution_mode, turn_id=turn_id, t0=t0
            )

        if (
            any(k in low for k in ("视觉抓取", "启动视觉抓取", "打开视觉抓取", "智能视觉抓取", "visual grasp"))
            and not any(k in low for k in ("放到", "放进", "放入"))
        ):
            vres = self.tool_registry.execute(
                "open_visual_grasp_wizard", {"pose_choice": "ask"}, execution_mode=execution_mode
            )
            if vres.ok and vres.card is not None:
                vdata = vres.data or {}
                return _make(
                    str(vdata.get("deterministic_reply") or vres.summary),
                    action="vision_grasp_wizard",
                    matched_skill="pick_and_place_tactile",
                    approval_card=vres.card,
                    extra=vdata,
                )

        if any(k in low for k in ("全景桌面扫描", "全景扫描", "多视角扫描", "3d避障建模", "障碍物建模")):
            res = self.tool_registry.execute("open_panoramic_scan_wizard", {}, execution_mode=execution_mode)
            if res.ok and res.card is not None:
                return _make(
                    str((res.data or {}).get("deterministic_reply") or res.summary),
                    action="skill_panoramic_scan",
                    matched_skill="scene_scan_and_obstacle_map",
                    proposed_graph=res.proposed_graph,
                    approval_card=res.card,
                    extra=res.data or {},
                )

        if any(k in low for k in ("一键观测", "观测准备位", "设置观测位")):
            res = self.tool_registry.execute("open_ready_observe_wizard", {}, execution_mode=execution_mode)
            if res.ok and res.card is not None:
                return _make(
                    str((res.data or {}).get("deterministic_reply") or res.summary),
                    action="skill_ready_observe",
                    matched_skill="ready_observe_pose",
                    proposed_graph=res.proposed_graph,
                    approval_card=res.card,
                    extra=res.data or {},
                )

        if any(k in low for k in ("mit自动调参", "mit调参", "kp kd 自动调参", "kp/kd 自动调参", "体检与调参", "体检与 mit")):
            res = self.tool_registry.execute("open_doctor_autotune_wizard", {}, execution_mode=execution_mode)
            if res.ok and res.card is not None:
                return _make(
                    str((res.data or {}).get("deterministic_reply") or res.summary),
                    action="skill_doctor_autotune",
                    matched_skill="calibrate_and_autotune",
                    approval_card=res.card,
                    extra=res.data or {},
                )

        force_nl_map = (
            ("patrol", ("防碰撞巡检", "柔顺巡检", "防碰撞柔顺巡检", "碰撞回弹巡检")),
            ("wipe", ("恒力擦拭", "桌面恒力擦拭", "擦桌子", "擦桌面")),
            ("place", ("柔顺轻放", "接触柔顺轻放", "防磕碰轻放", "力控放置")),
            ("handover", ("人机递物", "柔顺递物", "人机柔顺递物", "递给我", "交给我")),
        )
        for stype, kws in force_nl_map:
            if any(k in low for k in kws):
                res = self.tool_registry.execute("open_force_skill_wizard", {"skill_type": stype, "instruction": raw}, execution_mode=execution_mode)
                if res.ok and res.card is not None:
                    return _make(
                        str((res.data or {}).get("deterministic_reply") or res.summary),
                        action=f"skill_force_{stype}",
                        matched_skill=str(res.proposed_graph.graph_id if res.proposed_graph else ""),
                        proposed_graph=res.proposed_graph,
                        approval_card=res.card,
                        extra=res.data or {},
                    )

        return None

    def _launch_skill_via_agent(
        self,
        skill_name: str,
        extra_note: str,
        execution_mode: ExecutionMode,
        *,
        turn_id: str,
        t0: float,
    ) -> AgentTurnResponse:
        """Deterministically bridge ANY skill from the Skills Library into interactive Agent cards."""
        from rebot_contracts.grippers import skill_available
        from .tool_registry import check_graph_right_wall_block

        def _resp(
            reply: str,
            *,
            action: str,
            proposed_graph: HybridTaskGraphSpec | None = None,
            approval_card: UICardSchema | None = None,
            extra: dict[str, Any] | None = None,
        ) -> AgentTurnResponse:
            return AgentTurnResponse(
                turn_id=turn_id,
                tier="habit",
                reply=reply,
                backend_used="skill_agent_bridge",
                reflex_action=action,
                matched_skill=skill_name,
                proposed_graph=proposed_graph,
                approval_card=approval_card,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                extra=extra or {},
            )

        if not skill_available(self.profile, skill_name):
            return _resp(
                f"当前夹爪不支持技能 `{skill_name}`（需安装自研 V13.1 并完成双指核验）。",
                action="unsupported_hardware",
            )

        # Wizard-first interactive skills
        wizard_map = {
            "auto_handeye_calibration": "hand_eye",
            "auto_gravity_friction_calib": "gravity_friction",
            "gravity_comp_test": "gravity_comp_test",
        }
        if skill_name in wizard_map:
            wargs: dict[str, Any] = {"wizard_type": wizard_map[skill_name]}
            if skill_name == "auto_handeye_calibration":
                wargs["workflow_mode"] = "auto"
                calib_ops = self._ops.get("calib_ops")
                if calib_ops is not None and hasattr(calib_ops, "update_handeye_session"):
                    calib_ops.update_handeye_session(active=True, workflow_mode="auto")
            wiz_res = self.tool_registry.execute("open_calibration_wizard", wargs, execution_mode=execution_mode)
            wdata = wiz_res.data or {}
            det_reply = str(wdata.get("deterministic_reply") or "")
            if not det_reply:
                intro = str(wdata.get("guide_intro") or wiz_res.summary or "")
                steps = "\n".join(str(s) for s in (wdata.get("guide_steps") or []))
                det_reply = f"### {wiz_res.card.title if wiz_res.card else skill_name}\n{intro}" + (f"\n\n{steps}" if steps else "")
            return _resp(
                det_reply,
                action=f"skill_wizard_{wizard_map[skill_name]}",
                proposed_graph=wiz_res.proposed_graph,
                approval_card=wiz_res.card,
                extra=wdata,
            )

        # Overhauled dedicated interactive consoles / wizards
        if skill_name == "calibrate_and_autotune":
            res = self.tool_registry.execute("open_doctor_autotune_wizard", {}, execution_mode=execution_mode)
            return _resp(
                str((res.data or {}).get("deterministic_reply") or res.summary),
                action="skill_doctor_autotune",
                approval_card=res.card,
                extra=res.data or {},
            )
        if skill_name == "tabletop_bin_sorting":
            res = self.tool_registry.execute(
                "open_sorting_console",
                {"nl_rules": extra_note} if extra_note else {},
                execution_mode=execution_mode,
            )
            return _resp(
                str((res.data or {}).get("deterministic_reply") or res.summary),
                action="skill_sorting_console",
                proposed_graph=res.proposed_graph,
                approval_card=res.card,
                extra=res.data or {},
            )
        force_skill_map = {
            "collision_safe_inspection_sweep": "patrol",
            "compliant_wipe_surface": "wipe",
            "compliant_precision_place": "place",
            "safe_handover_to_human": "handover",
        }
        if skill_name in force_skill_map:
            force_args: dict[str, Any] = {"skill_type": force_skill_map[skill_name]}
            if skill_name == "safe_handover_to_human" and extra_note:
                force_args["instruction"] = extra_note
                tgt_parsed, _ = _extract_target_and_dest(extra_note, self.belief)
                if tgt_parsed:
                    force_args["target_object"] = tgt_parsed
            res = self.tool_registry.execute(
                "open_force_skill_wizard",
                force_args,
                execution_mode=execution_mode,
            )
            return _resp(
                str((res.data or {}).get("deterministic_reply") or res.summary),
                action=f"skill_force_{force_skill_map[skill_name]}",
                proposed_graph=res.proposed_graph,
                approval_card=res.card,
                extra=res.data or {},
            )
        if skill_name == "ready_observe_pose":
            res = self.tool_registry.execute("open_ready_observe_wizard", {}, execution_mode=execution_mode)
            return _resp(
                str((res.data or {}).get("deterministic_reply") or res.summary),
                action="skill_ready_observe",
                proposed_graph=res.proposed_graph,
                approval_card=res.card,
                extra=res.data or {},
            )
        if skill_name == "scene_scan_and_obstacle_map":
            res = self.tool_registry.execute("open_panoramic_scan_wizard", {}, execution_mode=execution_mode)
            return _resp(
                str((res.data or {}).get("deterministic_reply") or res.summary),
                action="skill_panoramic_scan",
                proposed_graph=res.proposed_graph,
                approval_card=res.card,
                extra=res.data or {},
            )
        if skill_name == "dynamic_6d_cbf_pick_place":
            graph = self.skill_loader.load_workflow(skill_name).model_copy(deep=True,
                update={"graph_id": f"dynamic_{uuid.uuid4().hex[:8]}", "execution_mode":execution_mode})
            self._register_pending_graph(graph)
            card = UICardSchema(card_id=graph.graph_id,card_type="EskfTrackCard",
                title="动态目标 6D 预测避障抓放",summary="锁定目标和容器，检查动态路径后再批准单次执行。",
                risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                fields=[{"name":"graph_id","value":graph.graph_id},{"name":"dynamic","value":True},
                        {"name":"instruction","value":extra_note}],
                actions=["approve_run_sim","approve_run","edit_in_graph","cancel"])
            return _resp("先在画面中选择目标与容器，再检查拦截和搬运路径。现场验收前仅支持预演。",
                         action="skill_dynamic_grasp",approval_card=card,proposed_graph=graph,extra={"open_panel":"monitor"})
        if skill_name == "track_moving_target_6d":
            note_low = str(extra_note or "").lower()
            t_mode = (
                "foundationpose"
                if any(k in note_low for k in ("foundationpose", "有模型", "网格", "3d扫描", "3d 扫描"))
                else "model_free"
            )
            args_eskf: dict[str, Any] = {"action": "status", "tracking_mode": t_mode}
            if extra_note and not any(k in note_low for k in ("foundationpose", "有模型", "无模型")):
                args_eskf["target_label"] = extra_note
            res = self.tool_registry.execute(
                "open_eskf_tracking_console",
                args_eskf,
                execution_mode=execution_mode,
            )
            return _resp(
                str((res.data or {}).get("deterministic_reply") or res.summary),
                action="skill_eskf_tracking",
                approval_card=res.card,
                extra=res.data or {},
            )

        # Drag-teach interactive session (on real backend, open card without auto-entering FREE_TEACH)
        if skill_name == "kinesthetic_drag_teach":
            if getattr(self.bridge, "backend_name", "") == "real":
                card = UICardSchema(
                    card_id=f"teach_ready_{turn_id}",
                    card_type="TeachSessionCard",
                    title="交互式拖动示教会话",
                    summary="请在工作站本机确认开启重力补偿自由拖动示教（支持 Space 录点/暂停、G 切换夹爪、Enter 保存）。",
                    risk_tier=RiskTier.L2_REAL_MOTION,
                    fields=[{"name": "status", "value": "idle"}],
                    actions=["teach_session_open", "teach_session_finish"],
                )
                return _resp(
                    "已打开 **拖动示教控制台**。为确保真机安全，请在本机点击 **「开启自由拖动」** 并完成确认后再拖动机械臂。",
                    action="skill_drag_teach_card",
                    approval_card=card,
                    extra={"open_panel": "skills"},
                )
            res = self.tool_registry.execute("start_drag_teach_session", {}, execution_mode=execution_mode)
            if res.ok and res.card is not None:
                return _resp(
                    res.summary or "已开启交互式拖动示教会话，请使用下方卡片或 `Space / G / Enter` 操作。",
                    action="skill_drag_teach",
                    approval_card=res.card,
                    extra=res.data or {},
                )

        # Teach replay selector
        if skill_name == "teach_path_replay":
            res = self.tool_registry.execute("list_teach_paths", {}, execution_mode=execution_mode)
            if res.ok:
                paths = list((res.data or {}).get("paths") or [])
                if not paths:
                    return _resp(
                        "当前暂无已录制的示教路径。请先点击技能库中的 **「交互式拖动示教录制」** 或对我说「开始拖动示教」。",
                        action="skill_teach_replay_empty",
                        extra=res.data or {},
                    )
                first = paths[0]
                pname = str(first.get("name") or "")
                rep = self.tool_registry.execute("propose_teach_path_replay", {"path_name": pname}, execution_mode=execution_mode)
                names_md = "、".join(f"`{p.get('name')}`" for p in paths[:8])
                return _resp(
                    f"检测到 **{len(paths)}** 条已录制路径：{names_md}。\n已为 `{pname}` 生成回放审批卡片，你也可以直接对我说「回放 <路径名>」。",
                    action="skill_teach_replay_ready",
                    approval_card=rep.card,
                    extra=rep.data or {},
                )

        # Visual grasp interactive console (tabletop_bin_sorting is decoupled above!)
        if skill_name in {
            "pick_and_place_tactile",
            "open_vocab_pick_and_place",
            "fragile_gentle_pick_place",
        }:
            vg_args: dict[str, Any] = {"pose_choice": "ask"}
            if extra_note:
                vg_args["target"] = extra_note
            res = self.tool_registry.execute("open_visual_grasp_wizard", vg_args, execution_mode=execution_mode)
            if res.ok and res.card is not None:
                return _resp(
                    f"已打开智能视觉抓取交互控制台（技能 `{skill_name}`）。请在下方卡片确认检测目标与算法后执行，或先核对夹爪行程标定。",
                    action="skill_visual_grasp_wizard",
                    approval_card=res.card,
                    extra=res.data or {},
                )

        # Specialized interactive teleop skills (reuse existing rich cards)
        if skill_name == "palm_vision_tracking":
            op = self._handle_operational_command("我想做机械臂追踪手掌", execution_mode, turn_id=turn_id, t0=t0)
            if op is not None:
                op.matched_skill = skill_name
                return op
        if skill_name == "digital_twin_teleop_v15":
            op = self._handle_operational_command("我想做数字孪生控制机械臂", execution_mode, turn_id=turn_id, t0=t0)
            if op is not None:
                op.matched_skill = skill_name
                return op
        if skill_name == "gripper_cycle_check":
            card = UICardSchema(
                card_id=f"gripper_check_{turn_id}",
                card_type="GripperCheckCard",
                title="夹爪开合自检与触觉验证",
                summary="闭环执行 全开→半开→近闭合→复位全开，实测到位误差、时延、峰值力矩、卡滞检测及 SEN0705 噪声/空程误触发。",
                risk_tier=RiskTier.L2_REAL_MOTION,
                fields=[],
                actions=["gripper_check_run", "open_gripper"],
            )
            return _resp(
                "已打开 **夹爪与触觉闭环自检卡片**，点击「执行自检」即可采集各段误差、时延、力矩及 SEN0705 噪声诊断。",
                action="skill_gripper_check_card",
                approval_card=card,
            )
        if skill_name == "auto_tactile_zero_calib":
            wiz_res = self.tool_registry.execute(
                "open_calibration_wizard",
                {"wizard_type": "tactile_zero"},
                execution_mode=execution_mode,
            )
            wdata = dict(wiz_res.data or {})
            wdata.setdefault("open_panel", "calib")
            wdata.setdefault("calib_focus", "tactile")
            return _resp(
                "已打开 **7 步触觉标定向导** 并同步切换右侧 **「标定与调参」→ SEN0705 触觉归零与左右指核验** 面板。\n"
                "请先清空夹爪，再依次执行 **1. 空载归零** → **2. 轻按左指核验** → **3. 轻按右指核验**；步骤 4–7（增益配平 / 3 锚点 L1–L6 / ADC↔N 力曲线 / 2D 滑移验证）均为带图文指引的进阶交互向导，可选可跳过。",
                action="skill_tactile_calib_card",
                approval_card=wiz_res.card,
                extra=wdata,
            )
        if skill_name == "tcp_pivot_multi_pose":
            card = UICardSchema(
                card_id=f"tcp_pivot_{turn_id}",
                card_type="TcpPivotWizardCard",
                title="TCP 定点多姿态环绕向导",
                summary="请先开启自由拖动将夹爪移至目标中心点，锁定 TCP 锚点并预检可达性后原地开始环绕（默认软指尖偏置，不强制回 HOME）。",
                risk_tier=RiskTier.L2_REAL_MOTION,
                fields=[{"name": "tcp_offset_preset", "value": "soft_fingertip"}, {"name": "move_to_home", "value": False}],
                actions=["tcp_pivot_enter_drag", "tcp_pivot_lock_anchor", "tcp_pivot_start_here", "stop_tcp_pivot"],
            )
            return _resp(
                "已打开 **TCP 定点多姿态环绕向导**：\n1. 点击「开启自由拖动」，将机械臂轻扶至目标中心点；\n2. 点击「锁定 TCP 锚点并预检」（默认软指尖偏移）；\n3. 点击「原地开始环绕」。",
                action="skill_tcp_pivot_wizard",
                approval_card=card,
            )

        # General workflow skill → validated ApprovalCard
        matched = next((s for s in self.skill_loader.list_skills() if s.name == skill_name), None)
        if matched is None:
            return _resp(f"未在技能库中找到 `{skill_name}`。", action="skill_not_found")
        if not matched.has_workflow:
            return _resp(f"技能 `{matched.title}` 暂无可执行任务图。", action="skill_no_workflow")

        wf = self.skill_loader.load_workflow(matched.name)
        graph = self._customize_graph_for_instruction(
            wf, extra_note or matched.title, execution_mode, skill_name=matched.name
        )
        wall_blocked, wall_reason = check_graph_right_wall_block(self, graph)
        eff_mode = ExecutionMode.REAL_DRY_RUN if wall_blocked else execution_mode
        if wall_blocked:
            graph.execution_mode = eff_mode
        self._register_pending_graph(graph)

        fields: list[dict[str, Any]] = [
            {"name": "graph_id", "value": graph.graph_id},
            {"name": "skill", "value": matched.name},
            {"name": "mode", "value": eff_mode.value},
            {"name": "nodes", "value": [f"{n.id}:{n.plugin}" for n in graph.nodes]},
        ]
        if wall_blocked:
            actions = ["open_calibration", "approve_run_sim", "cancel"]
            fields.append({"name": "技能校验", "value": wall_reason})
            summary = f"技能 `{matched.title}` 校验失败：{wall_reason}"
        else:
            actions = ["approve_run", "edit_in_graph", "cancel"]
            summary = f"技能「{matched.title}」· {matched.description}（{len(graph.nodes)} 节点 · 模式={eff_mode.value}）"
        card = UICardSchema(
            card_id=f"approve_{graph.graph_id}",
            card_type="ApprovalCard",
            title=f"技能交互卡片: {matched.title}",
            summary=summary,
            risk_tier=RiskTier(matched.risk_tier) if matched.risk_tier in RiskTier._value2member_map_ else RiskTier.L2_REAL_MOTION,
            fields=fields,
            actions=actions,
        )
        from .skill_playbooks import SKILL_PLAYBOOKS, format_playbook_markdown

        pb = SKILL_PLAYBOOKS.get(matched.name)
        reply = (
            format_playbook_markdown(matched.name, pb)
            + f"\n\n已加载任务图（共 {len(graph.nodes)} 节点 · 模式 `{eff_mode.value}`），可点击下方 **「批准执行」** 或 **「在任务图编辑」**。"
            if pb
            else (
                f"已为你通过 Agent 加载技能 **{matched.title}**（`{matched.name}`，共 {len(graph.nodes)} 节点，模式 `{eff_mode.value}`）。\n"
                f"- **说明**：{matched.description}\n"
                "- 可直接点击下方 **「批准执行」** 启动，或点击 **「编辑任务图」** 查看/调整节点参数。"
            )
        )
        extra_meta = {"open_panel": pb["panel"]} if pb and pb.get("panel") else {}
        return _resp(reply, action="skill_approval_card", proposed_graph=graph, approval_card=card, extra=extra_meta)

    def _real_diagnostic_reply(self, turn_id: str) -> AgentTurnResponse:
        result = self.tool_registry.execute("inspect_robot_state", {})
        snap = self.engine.snapshot()
        failures = [f"{k} · {n['error'] or n['summary']}" for k, n in snap["nodes"].items()
                    if n["status"] == "failed"]
        from rebot_contracts.hub_logging import get_active_log_session_dir
        from rebot_contracts.diagnostics import run_diagnosis
        from collections import deque
        session = get_active_log_session_dir()
        lines = ()
        if session:
            try:
                with (session / "events.jsonl").open(encoding="utf-8", errors="replace") as f:
                    lines = deque(f, maxlen=1200)
            except OSError:
                pass
        advice, facts = run_diagnosis(snap, lines)
        if failures and not advice:
            advice.append("当前运行缺少足够的关联证据，暂时无法判定原因。")
        return AgentTurnResponse(turn_id, "habit", "\n".join([result.summary, *failures, *advice]),
                                 extra={"run_id": snap["run_id"], "state": result.data, "evidence": facts})

    def _real_proposal(self, message, mode, turn_id, options, source, on_event):
        """Keep language inputs on the read/plan side of the actuator boundary."""
        low = normalized(message)
        sid = options.get("session_id") or source
        if re.search(r"诊断|故障|状态|失败|diagnos|status|fail", low):
            return self._real_diagnostic_reply(turn_id)
        if low in ("换成左边那个", "换成右边那个", "再轻一点", "继续刚才的任务"):
            previous = self._conversations.get(sid)
            if options.get("remote") or not previous or time.monotonic() - previous[0] > 60 or previous[1] not in self.pending_graphs:
                return AgentTurnResponse(turn_id, "habit", "原提案已失效，请重新指定目标。")
            message = previous[2]
            if low == "再轻一点":
                message = re.sub(r"(?i)l[1-6]|[0-9.]+\s*adc", "", message) + " 最轻"
            elif "换成" in low:
                message = low[2] + "边" + re.sub(r"#\d+|左边|右边", "", message)
            self.reject_pending_graph(previous[1])
        explicit = re.match(r"^\[skill:([a-zA-Z0-9_-]+)\]", message)
        matched = self.skill_loader.match_habit_skill(message)
        name = explicit[1] if explicit else matched.name if matched else ""
        if not name and re.search(r"抓取|放进|拿起|pick|grab", message.lower()):
            name = "pick_and_place_tactile"
        if not name or name not in {s.name for s in self.skill_loader.list_skills() if s.has_workflow}:
            if self.llm_router.has_live_llm():
                return self.react_engine.run(message, execution_mode=ExecutionMode.REAL_DRY_RUN,
                    turn_id=turn_id, t0=time.perf_counter(), source=source, on_event=on_event)
            return AgentTurnResponse(turn_id, "habit", "请从技能库选择任务或补充目标和目的地。")
        from rebot_contracts.grippers import skill_available
        if not skill_available(self.profile, name):
            return AgentTurnResponse(turn_id, "habit", "当前装配不支持此技能。")
        graph = self._customize_graph_for_instruction(self.skill_loader.load_workflow(name), message, mode, skill_name=name)
        validation = self.engine.validate_graph(graph)
        if not validation["ok"]:
            return AgentTurnResponse(turn_id, "habit", "；".join(validation["errors"]))
        self._register_pending_graph(graph)
        if (self.propose_graph and (options.get("remote") or source.startswith("voice"))
                and mode in (ExecutionMode.REAL_AUTO, ExecutionMode.REAL_STEP)):
            self.propose_graph(graph.graph_id, mode.value)
        if not options.get("remote"):
            self._conversations[sid] = (time.monotonic(), graph.graph_id, message)
            if len(self._conversations) > 64:
                self._conversations.pop(next(iter(self._conversations)))
        from .skill_playbooks import SKILL_PLAYBOOKS
        pb = SKILL_PLAYBOOKS.get(name)
        extra_meta = {"open_panel": pb["panel"]} if pb and pb.get("panel") else {}
        card = UICardSchema(card_id=f"approve_{graph.graph_id}", card_type="ApprovalCard",
            title=f"待本机确认 · {name}", summary=f"{len(graph.nodes)} 个步骤 · {mode.value}",
            risk_tier=RiskTier(validation["risk_tier"]), fields=[
                {"name": "graph_id", "value": graph.graph_id}, {"name": "mode", "value": mode.value},
                {"name": "nodes", "value": [n.plugin for n in graph.nodes]}],
            actions=(["approve_run_real", "approve_run_sim", "cancel"] if name in
                     {"palm_vision_tracking", "digital_twin_teleop_v15"} else
                     ["approve_run_sim", "approve_run", "edit_in_graph", "cancel"]))
        return AgentTurnResponse(turn_id, "habit", "已生成任务提案。请核对目标、参数和预演结果，真机动作需本机确认。",
            proposed_graph=graph, approval_card=card, matched_skill=name, extra=extra_meta)

    def reject_pending_graph(self, graph_id):
        with self._approval_lock:
            self._proposal_times.pop(graph_id, None)
            return self.pending_graphs.pop(graph_id, None) is not None

    def approve_and_run(
        self,
        graph_id: str,
        *,
        execution_mode: ExecutionMode | None = None,
        force_tier: str | None = None,
        force_control_mode: str | None = None,
    ) -> dict[str, Any]:
        raw_graph = self.pending_graphs.get(graph_id)
        if raw_graph is None:
            log_hub_event("agent", "approve_missing_graph", level="WARNING", summary=f"Pending graph not found: {graph_id}")
            raise KeyError(f"Pending graph not found: {graph_id}")
        graph = raw_graph.model_copy(deep=True)
        if execution_mode is not None:
            graph.execution_mode = execution_mode
        from rebot_contracts.authorization import apply_grasp_force
        apply_grasp_force(graph, force_tier, force_control_mode)
        preview = graph.execution_mode in (ExecutionMode.REAL_DRY_RUN, ExecutionMode.SIM_RUN)
        bridge = getattr(self, "bridge", None)
        if getattr(bridge, "backend_name", None) == "real" and not preview:
            from rebot_contracts.authorization import motion_approval
            if not motion_approval.get():
                raise ValueError("真机任务需选定执行模式并在本机确认")
        # Preflight right-wall check BEFORE popping so a rejected approval never deletes the pending graph.
        if hasattr(self.engine, "check_wall_preflight"):
            self.engine.check_wall_preflight(graph, graph.execution_mode)
        if hasattr(self.engine, "validate_start"):
            self.engine.validate_start(graph)
        with self._approval_lock:
            if self.pending_graphs.get(graph_id) is not raw_graph:
                raise KeyError("提案已撤销或已被消费")
            if time.monotonic() - self._proposal_times.get(graph_id, time.monotonic()) > 300:
                self.reject_pending_graph(graph_id)
                raise ValueError("提案已过期，请重新规划")
            self.pending_graphs.pop(graph_id)
        try:
            run_id = self.engine.start_async(graph)
        except Exception:
            with self._approval_lock:
                self.pending_graphs.setdefault(graph_id, raw_graph)
            raise
        if preview and graph.execution_mode == ExecutionMode.REAL_DRY_RUN:
            # Keep a fresh proposal for the subsequent operator review. Calls
            # racing with this preview still hold the consumed object identity.
            with self._approval_lock:
                self.pending_graphs.setdefault(graph_id, raw_graph.model_copy(deep=True))
        log_hub_event(
            "agent",
            "graph_approved",
            level="INFO",
            summary=f"Approved & launched graph {graph.graph_id} (run_id={run_id}, mode={graph.execution_mode.value}, nodes={len(graph.nodes)})",
            data={"graph_id": graph.graph_id, "run_id": run_id, "mode": graph.execution_mode.value},
        )
        self.memory.record_episode(
            EpisodicRecord(
                run_id=run_id,
                instruction=f"Approved {graph_id}",
                graph_id=graph.graph_id,
                status="started",
                summary=f"Launched {len(graph.nodes)} nodes in {graph.execution_mode.value}",
            )
        )
        return {"ok": True, "run_id": run_id, "graph_state": self.engine.snapshot()}
