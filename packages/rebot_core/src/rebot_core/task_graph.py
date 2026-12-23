"""HybridTaskGraphEngine with 4-mode execution (SIM_RUN, REAL_DRY_RUN, REAL_STEP, REAL_AUTO)."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml
from rebot_contracts import (
    ExecutionMode,
    HardwareProfile,
    HybridTaskGraphSpec,
    RiskTier,
    TaskNodeSpec,
    UICardSchema,
    log_hub_event,
)

from .belief_store import BeliefStore
from .mcap_recorder import MCAPBlackboxRecorder
from .plugin_registry import PluginExecutionContext, PluginRegistry, PluginResult
from .runtime_bridge import HubRuntimeBridge
from .vram_manager import VramSlotManager


@dataclass
class NodeRunState:
    node_id: str
    status: str = "pending"  # pending | running | paused | succeeded | failed | skipped
    summary: str = ""
    error: str = ""
    output: dict[str, Any] = field(default_factory=dict)
    started_at: float = 0.0
    finished_at: float = 0.0


class HybridTaskGraphEngine:
    """Executes HybridTaskGraphSpec with breakpoints, live param edits, streaming filters, and 4 debug modes."""

    def __init__(
        self,
        registry: PluginRegistry,
        bridge: HubRuntimeBridge,
        belief: BeliefStore,
        profile: HardwareProfile,
        vram: VramSlotManager,
        *,
        mcap_recorder: MCAPBlackboxRecorder | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        persist_profile_fn: Callable[[], bool] | None = None,
        vision_config_store: Any = None,
        skill_loader: Any = None,
        skill_config_store: Any = None,
        sorting_config_store: Any = None,
        eskf_session: Any = None,
        handover_release_event: threading.Event | None = None,
    ) -> None:
        self.registry = registry
        self.bridge = bridge
        self.belief = belief
        self.profile = profile
        self.vram = vram
        self.mcap_recorder = mcap_recorder
        self._on_event = on_event
        self._persist_profile_fn = persist_profile_fn
        self.vision_config_store = vision_config_store
        self.skill_loader = skill_loader
        self.skill_config_store = skill_config_store
        self.sorting_config_store = sorting_config_store
        self.eskf_session = eskf_session
        self.handover_release_event = handover_release_event

        self._lock = threading.RLock()
        self.motion_lock = threading.RLock()
        self.real_motion_interlock: Callable[[], None] | None = None
        self._graph: HybridTaskGraphSpec | None = None
        self._authoring_graph: HybridTaskGraphSpec | None = None
        self._macro_meta: dict[str, dict[str, Any]] = {}
        self._run_id: str = ""
        self._status: str = "idle"  # idle | running | paused | succeeded | failed | cancelled
        self._node_states: dict[str, NodeRunState] = {}
        self._current_node_id: str | None = None
        self._pending_card: UICardSchema | None = None
        self._context_bag: dict[str, Any] = {}

        self._cancel_evt = threading.Event()
        self._gate_evt = threading.Event()
        self._gate_action: str = "resume"  # resume | step | cancel
        self._worker_thread: threading.Thread | None = None
        self._logs: list[dict[str, Any]] = []

    def _emit(self, event_type: str, extra: dict[str, Any] | None = None) -> None:
        snap = self.snapshot()
        ev = {
            "type": event_type,
            "run_id": self._run_id,
            "status": self._status,
            "current_node_id": self._current_node_id,
            "timestamp": time.time(),
            **(extra or {}),
        }
        self.belief.update_active_graph(snap)
        if self.mcap_recorder is not None:
            self.mcap_recorder.record_graph_event(ev)
        if self._on_event is not None:
            try:
                self._on_event({"event": ev, "graph_state": snap})
            except Exception:
                pass

    def _log(self, level: str, message: str) -> None:
        with self._lock:
            self._logs.append({"ts": time.time(), "level": level, "message": message})
            if len(self._logs) > 200:
                self._logs = self._logs[-200:]
            run_id = self._run_id
            node_id = self._current_node_id
        log_hub_event(
            "task_graph",
            "graph_log",
            level=level,
            summary=message,
            data={"run_id": run_id, "node_id": node_id},
        )
        try:
            self.belief.update_active_graph(self.snapshot())
        except Exception:
            pass

    def _compute_macro_states_unlocked(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for mid, meta in self._macro_meta.items():
            child_ids = list(meta.get("child_ids") or [])
            statuses = [self._node_states[cid].status if cid in self._node_states else "pending" for cid in child_ids]
            completed = sum(1 for s in statuses if s == "succeeded")
            if "failed" in statuses:
                agg = "failed"
            elif "paused" in statuses:
                agg = "paused"
            elif "running" in statuses:
                agg = "running"
            elif child_ids and completed == len(child_ids):
                agg = "succeeded"
            else:
                agg = "pending"
            out[mid] = {
                "skill_name": meta.get("skill_name", ""),
                "label": meta.get("label", mid),
                "status": agg,
                "completed_count": completed,
                "total_count": len(child_ids),
                "child_ids": child_ids,
            }
        return out

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            snap: dict[str, Any] = {
                "run_id": self._run_id,
                "status": self._status,
                "current_node_id": self._current_node_id,
                "graph": self._graph.model_dump(mode="json") if self._graph else None,
                "nodes": {
                    nid: {
                        "node_id": ns.node_id,
                        "status": ns.status,
                        "summary": ns.summary,
                        "error": ns.error,
                        "output": ns.output,
                    }
                    for nid, ns in self._node_states.items()
                },
                "pending_card": self._pending_card.model_dump(mode="json") if self._pending_card else None,
                "logs": list(self._logs[-30:]),
            }
            if self._macro_meta:
                snap["macro_states"] = self._compute_macro_states_unlocked()
                if self._authoring_graph is not None:
                    snap["authoring_graph"] = self._authoring_graph.model_dump(mode="json")
            return snap

    def expand_graph(
        self,
        graph: HybridTaskGraphSpec,
        *,
        _depth: int = 0,
        _seen: frozenset[str] = frozenset(),
    ) -> tuple[HybridTaskGraphSpec, dict[str, dict[str, Any]]]:
        """Recursively expand `kind='skill'` macro blocks into concrete plugin nodes.

        Fast-paths untouched when no node uses `kind='skill'` to preserve strict 1–2 node
        gravity calibration topology invariants.
        """
        if not any(n.kind == "skill" for n in graph.nodes):
            return graph, {}
        if _depth > 4:
            raise ValueError("技能积木嵌套层数超过上限 (max=4)")
        if self.skill_loader is None:
            raise ValueError("当前任务图引擎未挂载 skill_loader，无法展开技能积木")

        expanded_nodes: list[TaskNodeSpec] = []
        macro_meta: dict[str, dict[str, Any]] = {}
        entry_map: dict[str, str] = {}
        merged_safety = dict(graph.global_safety or {})

        for idx, node in enumerate(graph.nodes):
            if node.kind != "skill":
                expanded_nodes.append(node.model_copy(deep=True))
                entry_map[node.id] = node.id
                continue

            sk_name = (node.skill_name or node.plugin or "").strip()
            if not sk_name:
                raise ValueError(f"技能积木节点 '{node.id}' 缺少 skill_name")
            if sk_name in _seen:
                raise ValueError(f"检测到循环技能积木引用: {sk_name}")

            sub_wf = self.skill_loader.load_workflow(sk_name)
            sub_exp, _ = self.expand_graph(sub_wf, _depth=_depth + 1, _seen=_seen | {sk_name})
            if not sub_exp.nodes:
                raise ValueError(f"技能积木 '{sk_name}' 的工作流为空")

            # Merge safety conservatively: OR guards, MIN speed cap
            sub_gs = sub_exp.global_safety or {}
            if sub_gs.get("cbf_enabled"):
                merged_safety["cbf_enabled"] = True
            if sub_gs.get("tactile_guard"):
                merged_safety["tactile_guard"] = True
            if sub_gs.get("max_speed_rad_s") is not None:
                sub_cap = float(sub_gs["max_speed_rad_s"])
                if merged_safety.get("max_speed_rad_s") is not None:
                    merged_safety["max_speed_rad_s"] = min(float(merged_safety["max_speed_rad_s"]), sub_cap)
                else:
                    merged_safety["max_speed_rad_s"] = sub_cap

            child_id_map = {c.id: f"{node.id}__{c.id}" for c in sub_exp.nodes}
            macro_params = dict(node.params or {})
            scalar_overrides = {k: v for k, v in macro_params.items() if not (isinstance(v, dict) and k in child_id_map)}
            exit_next = node.on_success or node.next or (graph.nodes[idx + 1].id if idx + 1 < len(graph.nodes) else None)
            first_action_applied = False
            child_ids: list[str] = []

            for c_idx, child in enumerate(sub_exp.nodes):
                new_id = child_id_map[child.id]
                child_ids.append(new_id)
                c_params = dict(child.params or {})
                per_child = macro_params.get(child.id)
                if isinstance(per_child, dict):
                    c_params.update(per_child)
                elif scalar_overrides:
                    overlap = [k for k in scalar_overrides if k in c_params]
                    if overlap:
                        for k in overlap:
                            c_params[k] = scalar_overrides[k]
                    elif not first_action_applied and child.kind in ("action", "pipeline_stage"):
                        c_params.update(scalar_overrides)
                        first_action_applied = True

                c_next = child_id_map[child.next] if child.next in child_id_map else child.next
                c_succ = child_id_map[child.on_success] if child.on_success in child_id_map else child.on_success
                c_fail = child_id_map[child.on_failure] if child.on_failure in child_id_map else child.on_failure

                is_last = c_idx == len(sub_exp.nodes) - 1
                if c_next is None and c_succ is None and (child.kind != "condition" and is_last):
                    c_next = exit_next
                elif c_next is None and c_succ is None and child.kind != "condition" and c_idx + 1 < len(sub_exp.nodes):
                    c_next = child_id_map[sub_exp.nodes[c_idx + 1].id]
                if c_fail is None and node.on_failure:
                    c_fail = node.on_failure

                merged_stream = list(child.streaming_nodes or [])
                if node.streaming_nodes:
                    seen_p = {str(s.get("plugin", "")) for s in merged_stream}
                    for sn in node.streaming_nodes:
                        if str(sn.get("plugin", "")) not in seen_p:
                            merged_stream.append(dict(sn))

                expanded_nodes.append(
                    child.model_copy(
                        deep=True,
                        update={
                            "id": new_id,
                            "params": c_params,
                            "next": c_next,
                            "on_success": c_succ,
                            "on_failure": c_fail,
                            "breakpoint": bool(child.breakpoint or (node.breakpoint and c_idx == 0)),
                            "streaming_nodes": merged_stream,
                        },
                    )
                )

            entry_map[node.id] = child_ids[0]
            macro_meta[node.id] = {
                "skill_name": sk_name,
                "label": node.label or sk_name,
                "child_ids": child_ids,
            }

        # Rewire any edges pointing at a macro ID to that macro's first expanded child node
        rewired_nodes: list[TaskNodeSpec] = []
        for n in expanded_nodes:
            upd: dict[str, Any] = {}
            if n.next and n.next in entry_map and entry_map[n.next] != n.next:
                upd["next"] = entry_map[n.next]
            if n.on_success and n.on_success in entry_map and entry_map[n.on_success] != n.on_success:
                upd["on_success"] = entry_map[n.on_success]
            if n.on_failure and n.on_failure in entry_map and entry_map[n.on_failure] != n.on_failure:
                upd["on_failure"] = entry_map[n.on_failure]
            rewired_nodes.append(n.model_copy(update=upd) if upd else n)

        expanded_graph = graph.model_copy(
            deep=True,
            update={"nodes": rewired_nodes, "global_safety": merged_safety},
        )
        return expanded_graph, macro_meta

    def validate_graph(self, graph: HybridTaskGraphSpec) -> dict[str, Any]:
        """Validate authoring graph, expand skill macros, check plugins/edges/safety scope."""
        from rebot_contracts.workspace import graph_scope

        errors: list[str] = []
        warnings: list[str] = []
        if not graph.nodes:
            return {
                "ok": False,
                "errors": ["任务图不能为空，请至少添加一个积木或插件节点"],
                "warnings": [],
                "expanded_node_count": 0,
                "risk_tier": RiskTier.L0_READONLY.value,
                "safety_scope": "normal",
            }

        seen_ids: set[str] = set()
        for n in graph.nodes:
            if n.id in seen_ids:
                errors.append(f"存在重复节点 ID: {n.id}")
            seen_ids.add(n.id)

        for n in graph.nodes:
            for field_name in ("next", "on_success", "on_failure"):
                tgt = getattr(n, field_name, None)
                if tgt and tgt not in seen_ids:
                    errors.append(f"节点 '{n.id}' 的 {field_name} 指向不存在的节点 '{tgt}'")
            if n.kind == "condition" and not str((n.params or {}).get("key", "")).strip():
                warnings.append(f"条件节点 '{n.id}' 未设置判断字段 key")

        expanded = graph
        try:
            expanded, _ = self.expand_graph(graph)
        except Exception as exc:
            errors.append(str(exc))

        risk_rank = {
            RiskTier.L0_READONLY.value: 0,
            RiskTier.L1_SIM_OR_FILTER.value: 1,
            RiskTier.L2_REAL_MOTION.value: 2,
            RiskTier.L3_CONTACT_OR_CALIB.value: 3,
        }
        top_risk = RiskTier.L0_READONLY.value
        for en in expanded.nodes:
            if en.kind in ("action", "pipeline_stage"):
                plug = self.registry.get(en.plugin)
                if plug is None:
                    errors.append(f"未找到插件 '{en.plugin}'（节点 '{en.id}'）")
                else:
                    rv = plug.manifest.risk_tier.value
                    if risk_rank.get(rv, 0) > risk_rank.get(top_risk, 0):
                        top_risk = rv

        safety_scope = graph_scope(n.plugin for n in expanded.nodes if n.plugin).value
        try:
            self.check_wall_preflight(graph)
        except ValueError as exc:
            warnings.append(str(exc))

        return {
            "ok": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "expanded_node_count": len(expanded.nodes),
            "risk_tier": top_risk,
            "safety_scope": safety_scope,
        }

    def update_graph(self, graph: HybridTaskGraphSpec) -> dict[str, Any]:
        """Update editable graph definition (params, breakpoints, streaming filters, node topology)."""
        with self._lock:
            if (self._status in ("running", "paused") and getattr(self.bridge, "backend_name", None) == "real"
                    and any(n.plugin in ("calibration.auto_gravity_friction", "calibration.dynamic_sdp_sysid")
                            for g in (self._graph, graph) if g for n in g.nodes)):
                raise ValueError("标定运行期间不可修改任务图，请结束后重新预检")
            self._graph = graph.model_copy(deep=True)
            for node in self._graph.nodes:
                self._node_states.setdefault(node.id, NodeRunState(node_id=node.id))
        self._emit("graph_updated")
        return self.snapshot()

    def load_graph_from_yaml(self, path: str | Path) -> HybridTaskGraphSpec:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return HybridTaskGraphSpec.model_validate(raw)

    def check_wall_preflight(self, graph, execution_mode=None):
        """Reject before replacing a running graph or releasing any interactive control."""
        from rebot_contracts.workspace import MotionSafetyScope, graph_scope
        expanded, _ = self.expand_graph(graph)
        mode = execution_mode or expanded.execution_mode
        if (getattr(self.bridge, "backend_name", None) == "real" and mode not in
                (ExecutionMode.REAL_AUTO, ExecutionMode.REAL_STEP, ExecutionMode.REAL_DRY_RUN)
                and any(n.plugin == "calibration.auto_gravity_friction" for n in expanded.nodes)):
            raise ValueError("真机重力标定仅支持真机执行或 Dry-Run")
        if getattr(self.bridge, "backend_name", None) != "real" or mode not in (ExecutionMode.REAL_AUTO, ExecutionMode.REAL_STEP):
            return
        if graph_scope(n.plugin for n in expanded.nodes) == MotionSafetyScope.NORMAL:
            return
        if all(n.plugin == "calibration.dynamic_sdp_sysid" and
               n.params.get("phase", "preflight") == "preflight" for n in expanded.nodes):
            return
        status = self.bridge.get_safety_status()
        if not status.rt_connected:
            raise ValueError("实时服务离线，无法核对右侧边界验收")
        if not status.right_wall_verified:
            reason = status.right_wall_reason or "右侧 340 mm 边界待验收"
            message = f"right_wall: {reason}。请在「电机与总线 → 右侧边界现场验收」核对实测记录。可先使用 Dry-Run 预演"
            log_hub_event("task_graph", "wall_preflight_blocked", level="WARNING", summary=message,
                          data={"graph_id": graph.graph_id, "signature": status.right_wall_signature})
            raise ValueError(message)
        gravity_nodes = [n for n in expanded.nodes if n.plugin == "calibration.auto_gravity_friction"]
        if gravity_nodes:
            from rebot_contracts.gravity_commissioning import gravity_release
            nodes = expanded.nodes
            if (len(gravity_nodes) != 1 or len(nodes) not in (1, 2) or nodes[-1] is not gravity_nodes[0]
                    or any(n.kind != "action" or n.on_failure or n.on_success for n in nodes)
                    or (len(nodes) == 2 and (nodes[0].plugin != "teleop.move_ready"
                        or nodes[0].next not in (None, "", nodes[1].id)
                        or any(k in nodes[0].params for k in
                               ("q_target_rad", "use_vision_obs_pose", "gripper_deg", "close_gripper",
                                "gripper_action", "steps"))))
                    or nodes[-1].next):
                raise ValueError("真机重力标定仅支持单独标定或默认就绪位后标定的任务图")
            allowed, reason = gravity_release(self.profile.primary_robot(), status.right_wall_signature,
                                              gravity_nodes[0].params)
            if not allowed:
                raise ValueError(reason)

    def start_async(self, graph: HybridTaskGraphSpec, *, start_node_id: str | None = None) -> str:
        """Start graph execution on a background thread; returns run_id."""
        expanded, macro_meta = self.expand_graph(graph)
        if start_node_id and start_node_id in macro_meta:
            start_node_id = macro_meta[start_node_id]["child_ids"][0]
        self.check_wall_preflight(graph)
        if (getattr(self.bridge, "backend_name", None) == "real" and expanded.execution_mode in
                (ExecutionMode.REAL_AUTO, ExecutionMode.REAL_STEP) and start_node_id
                and any(n.plugin == "calibration.auto_gravity_friction" for n in expanded.nodes)
                and start_node_id != expanded.nodes[0].id):
            raise ValueError("真机重力标定必须从预检后的首节点开始")
        old_thread: threading.Thread | None = None
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                if (getattr(self.bridge, "backend_name", None) == "real"
                        and any(n.plugin in ("calibration.auto_gravity_friction", "calibration.dynamic_sdp_sysid")
                                for g in (self._graph, expanded) if g for n in g.nodes)):
                    raise ValueError("标定或回滚尚未结束，请等待任务完全停止")
                old_thread = self._worker_thread
                self._cancel_evt.set()
                self._gate_action = "cancel"
                self._gate_evt.set()
        # Release lock BEFORE joining the previous worker thread to prevent AB-BA lock deadlock
        if old_thread is not None:
            old_thread.join(timeout=2.5)

        with self.motion_lock, self._lock:
            if (getattr(self.bridge, "backend_name", None) == "real"
                    and expanded.execution_mode in (ExecutionMode.REAL_AUTO, ExecutionMode.REAL_STEP)):
                if self.real_motion_interlock is not None:
                    self.real_motion_interlock()
                if (self._status in ("running", "paused") and
                        any(n.plugin == "calibration.auto_gravity_friction"
                            for g in (self._graph, expanded) if g for n in g.nodes)):
                    raise ValueError("重力标定或其他任务尚未结束")
            # Starting another real calibration attempt invalidates a prior half-speed pass,
            # even when this graph is cancelled at the first breakpoint.
            if getattr(self.bridge, "backend_name", None) == "real":
                for node in expanded.nodes:
                    if node.plugin != "calibration.dynamic_sdp_sysid":
                        continue
                    phase = node.params.get("phase", "preflight")
                    if phase == "preflight" or expanded.execution_mode == ExecutionMode.REAL_DRY_RUN:
                        self.bridge.dynamic_preflight = None
                    elif phase == "half_speed_test" and getattr(self.bridge, "dynamic_preflight", None):
                        self.bridge.dynamic_preflight.update(passed=False, half_complete=False)
            self._authoring_graph = graph.model_copy(deep=True)
            self._macro_meta = macro_meta
            self._graph = expanded.model_copy(deep=True)
            self._run_id = f"run_{uuid.uuid4().hex[:10]}"
            self._status = "running"
            self._current_node_id = None
            self._pending_card = None
            self._context_bag = {}
            self._logs = []
            self._node_states = {n.id: NodeRunState(node_id=n.id) for n in self._graph.nodes}
            self._cancel_evt.clear()
            self._gate_evt.clear()
            self._gate_action = "resume"
            run_id = self._run_id

        macro_hint = f"，展开自 {len(macro_meta)} 个技能积木" if macro_meta else ""
        self._log(
            "info",
            f"启动任务图 {graph.graph_id}（模式={expanded.execution_mode.value}，共 {len(expanded.nodes)} 个节点{macro_hint}）",
        )
        self._emit("graph_started", {"graph_id": graph.graph_id, "mode": expanded.execution_mode.value})
        worker = threading.Thread(
            target=self._run_loop,
            args=(start_node_id,),
            daemon=True,
            name=f"rebot-graph-{run_id}",
        )
        with self._lock:
            self._worker_thread = worker
        worker.start()
        return run_id

    def run_sync(self, graph: HybridTaskGraphSpec, *, timeout_s: float = 60.0) -> dict[str, Any]:
        self.start_async(graph)
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=timeout_s)
        return self.snapshot()

    def pause(self) -> dict[str, Any]:
        with self._lock:
            if self._status == "running":
                self._status = "paused"
                self._gate_evt.clear()
        self._emit("graph_paused")
        return self.snapshot()

    def resume(self) -> dict[str, Any]:
        with self._lock:
            self._pending_card = None
            if self._status == "paused":
                self._status = "running"
            self._gate_action = "resume"
            self._gate_evt.set()
        self._emit("graph_resumed")
        return self.snapshot()

    def step(self) -> dict[str, Any]:
        with self._lock:
            self._pending_card = None
            if self._status == "paused":
                self._status = "running"
            self._gate_action = "step"
            self._gate_evt.set()
        self._emit("graph_stepped")
        return self.snapshot()

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            self._cancel_evt.set()
            self._gate_action = "cancel"
            self._gate_evt.set()
            self._pending_card = None
            if self._status in ("running", "paused"):
                self._status = "cancelled"
                if self._graph and any(n.plugin == "calibration.dynamic_sdp_sysid" for n in self._graph.nodes):
                    self.bridge.dynamic_preflight = None
        self._emit("graph_cancelled")
        return self.snapshot()

    def _wait_at_gate(self, node: TaskNodeSpec, reason: str, card: UICardSchema) -> bool:
        """Block execution thread until user clicks step/resume or cancel. Returns False if cancelled."""
        with self._lock:
            self._status = "paused"
            self._node_states[node.id].status = "paused"
            self._node_states[node.id].summary = reason
            self._pending_card = card
            self._gate_evt.clear()
        self._log("warn", f"等待确认 [{node.id}]: {reason}")
        self._emit("node_paused", {"node_id": node.id, "reason": reason})
        self._gate_evt.wait()
        with self._lock:
            self._pending_card = None
            if self._cancel_evt.is_set() or self._gate_action == "cancel":
                self._status = "cancelled"
                return False
            self._status = "running"
            return True

    def _lookup_context_path(self, ref: str, default: Any = None) -> Any:
        """Look up flat or dotted '$node_id.field.subfield' paths in `_context_bag`."""
        if ref in self._context_bag:
            return self._context_bag[ref]
        if "." not in ref:
            return default
        parts = ref.split(".")
        cur: Any = self._context_bag
        for part in parts:
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            elif isinstance(cur, (list, tuple)) and part.isdigit() and int(part) < len(cur):
                cur = cur[int(part)]
            else:
                return default
        return cur

    def _resolve_value(self, value: Any) -> Any:
        if isinstance(value, str) and value.startswith("$"):
            ref = value[1:].strip()
            return self._lookup_context_path(ref, value)
        if isinstance(value, dict):
            return {k: self._resolve_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._resolve_value(v) for v in value]
        return value

    def _resolve_params(self, raw_params: dict[str, Any]) -> dict[str, Any]:
        """Resolve '$key' and dotted '$node_id.field.sub' references recursively."""
        return {k: self._resolve_value(v) for k, v in raw_params.items()}

    def _invalidate_gravity_on_fault(self, expected_epoch=None):
        if (getattr(self.bridge, "backend_name", None) != "real" or not self._graph
                or self._graph.execution_mode not in (ExecutionMode.REAL_AUTO, ExecutionMode.REAL_STEP)):
            return
        nodes = [n for n in self._graph.nodes if n.plugin == "calibration.auto_gravity_friction"]
        if not nodes:
            return
        safety = self.bridge.get_safety_status()
        if (safety.estop_latched or safety.m6_fault_latched or
                (expected_epoch is not None and safety.safety_fault_epoch != expected_epoch)):
            from rebot_contracts.gravity_commissioning import invalidate_gravity_release
            invalidate_gravity_release(self.profile.primary_robot(), safety.right_wall_signature,
                                       None, safety.estop_source or safety.m6_reason or "safety_epoch_changed")

    def _run_loop(self, start_node_id: str | None) -> None:
        assert self._graph is not None
        gravity_epoch = None
        try:
            with self._lock:
                order = [n.id for n in self._graph.nodes]
            if not order:
                with self._lock:
                    self._status = "succeeded"
                self._emit("graph_finished")
                return

            cur_id: str | None = start_node_id or order[0]
            loop_counts: dict[str, int] = {}
            step_mode = self._graph.execution_mode == ExecutionMode.REAL_STEP
            prepared_gravity = None
            gravity_nodes = [n for n in self._graph.nodes if n.plugin == "calibration.auto_gravity_friction"]
            if (gravity_nodes and getattr(self.bridge, "backend_name", None) == "real"
                    and self._graph.execution_mode in (ExecutionMode.REAL_AUTO, ExecutionMode.REAL_STEP)):
                gravity_epoch = self.bridge.get_safety_status().safety_fault_epoch
                plugin = self.registry.get("calibration.auto_gravity_friction")
                if not plugin or not getattr(plugin, "prepare", None):
                    raise ValueError("重力标定预检不可用")
                pre_ctx = PluginExecutionContext(bridge=self.bridge, belief=self.belief, profile=self.profile,
                    vram=self.vram, execution_mode=self._graph.execution_mode, cancel_event=self._cancel_evt,
                    log_fn=self._log)
                self._log("info", "正在预检完整重力标定路径，尚未发送运动命令")
                gravity_params = dict(gravity_nodes[0].params)
                cap = self._graph.global_safety.get("max_speed_rad_s")
                if cap is not None:
                    gravity_params["max_speed_rad_s"] = min(float(gravity_params.get("max_speed_rad_s", .28)),
                                                           max(.05, min(1., float(cap))))
                ready_speed = (float(self._graph.nodes[0].params.get("max_speed_rad_s", .28))
                               if len(self._graph.nodes) == 2 else .28)
                prepared_gravity = plugin.prepare(pre_ctx, gravity_params,
                    move_ready=len(self._graph.nodes) == 2,
                    ready_speed=min(ready_speed, max(.05, min(1., float(cap)))) if cap is not None else ready_speed)
                if prepared_gravity["fault_epoch"] != gravity_epoch:
                    raise ValueError("预检期间保护状态已变化，请重新验收")

            while cur_id is not None and not self._cancel_evt.is_set():
                # Refresh node map and order in case operator edited topology/params live
                with self._lock:
                    order = [n.id for n in self._graph.nodes]
                    node_map = {n.id: n for n in self._graph.nodes}
                node = node_map.get(cur_id)
                if node is None:
                    break

                # Fail fast if L0 hardware E-Stop or M6 fault latched
                safety = self.belief.safety
                if safety.estop_latched or safety.m6_fault_latched:
                    self._invalidate_gravity_on_fault(gravity_epoch)
                    err_reason = f"L0 safety latched (estop={safety.estop_latched}, m6={safety.m6_fault_latched})"
                    with self._lock:
                        ns_f = self._node_states.setdefault(node.id, NodeRunState(node_id=node.id))
                        ns_f.status = "failed"
                        ns_f.error = err_reason
                        ns_f.summary = err_reason
                        self._status = "failed"
                    self._emit("graph_failed", {"node_id": node.id, "error": err_reason})
                    return

                with self._lock:
                    self._current_node_id = node.id
                    ns = self._node_states.setdefault(node.id, NodeRunState(node_id=node.id))
                    ns.started_at = time.time()

                # Check manual pause or REAL_STEP / breakpoint / human_gate
                need_gate = (
                    self._status == "paused"
                    or node.breakpoint
                    or node.kind == "human_gate"
                    or (step_mode and node.kind in ("action", "pipeline_stage"))
                )
                if need_gate:
                    card = UICardSchema(
                        card_id=f"gate_{self._run_id}_{node.id}",
                        card_type="ApprovalCard",
                        title=f"步骤确认: {node.id} ({node.plugin or node.kind})",
                        summary=f"模式={self._graph.execution_mode.value} | 参数={node.params}",
                        risk_tier=RiskTier.L2_REAL_MOTION if node.kind != "human_gate" else RiskTier.L3_CONTACT_OR_CALIB,
                        fields=[
                            {"name": "node_id", "value": node.id},
                            {"name": "plugin", "value": node.plugin},
                            {"name": "params", "value": node.params},
                        ],
                        actions=["approve_step", "resume_all", "cancel"],
                    )
                    ok_continue = self._wait_at_gate(
                        node,
                        f"等待单步确认: {node.id}（请点击上方「放行当前步」或「全部继续执行」）",
                        card,
                    )
                    if not ok_continue:
                        self._log("warn", f"操作员中止任务图（停在节点 {node.id}）")
                        break
                    if self._gate_action == "resume" and not node.breakpoint:
                        step_mode = False
                        self._log("info", f"已放行并切换为连续执行（从 {node.id} 开始）")
                    else:
                        self._log("info", f"已放行单步节点: {node.id}")

                with self._lock:
                    ns.status = "running"
                self._log("info", f"开始执行节点 {node.id} ({node.plugin or node.kind}) params={node.params}")
                self._emit("node_started", {"node_id": node.id, "plugin": node.plugin, "params": node.params})

                # Evaluate node by kind
                next_id: str | None = None
                if node.kind == "human_gate":
                    with self._lock:
                        ns.status = "succeeded"
                        ns.summary = "Operator approved gate"
                        ns.finished_at = time.time()
                    next_id = node.on_success or node.next
                elif node.kind == "condition":
                    expr_key = str(node.params.get("key", "")).strip()
                    op = str(node.params.get("op", "equals")).strip().lower()
                    actual = self._lookup_context_path(expr_key, None)
                    expected = node.params["value"] if "value" in node.params else node.params.get("equals", True)
                    if op == "not_equals":
                        cond_ok = actual != expected
                    elif op == "truthy":
                        cond_ok = bool(actual)
                    elif op == "contains":
                        cond_ok = (expected in actual) if isinstance(actual, (str, list, tuple, set, dict)) else False
                    elif op in ("gt", "lt", "gte", "lte"):
                        try:
                            a_f, e_f = float(actual), float(expected)
                            cond_ok = {"gt": a_f > e_f, "lt": a_f < e_f, "gte": a_f >= e_f, "lte": a_f <= e_f}[op]
                        except (TypeError, ValueError):
                            cond_ok = False
                    else:
                        cond_ok = actual == expected
                    with self._lock:
                        ns.status = "succeeded"
                        ns.summary = f"Condition {expr_key} ({op} {expected}) actual={actual} -> {cond_ok}"
                        ns.output = {"matched": cond_ok, "actual": actual}
                        ns.finished_at = time.time()
                    next_id = node.on_success if cond_ok else node.on_failure
                elif node.kind == "loop":
                    cnt = loop_counts.get(node.id, 0) + 1
                    loop_counts[node.id] = cnt
                    still_loop = cnt <= node.max_iter and not bool(self._context_bag.get("loop_done", False))
                    with self._lock:
                        ns.status = "succeeded"
                        ns.summary = f"Loop iteration {cnt}/{node.max_iter}"
                        ns.finished_at = time.time()
                    next_id = node.on_success if still_loop else (node.next or node.on_failure)
                elif node.kind == "agent_replan":
                    with self._lock:
                        ns.status = "succeeded"
                        ns.summary = "Agent replan checkpoint reached"
                        ns.finished_at = time.time()
                    next_id = node.on_success or node.next
                else:
                    # action / pipeline_stage -> execute plugin
                    params = self._resolve_params(node.params)
                    # Inject streaming filter toggles from node.streaming_nodes and global_safety (honoring enabled=False)
                    cbf_active = bool(self._graph.global_safety.get("cbf_enabled", False))
                    tactile_active = bool(self._graph.global_safety.get("tactile_guard", True))
                    for sn in node.streaming_nodes:
                        sn_enabled = bool(sn.get("enabled", True))
                        sn_plug = str(sn.get("plugin", ""))
                        if "cbf" in sn_plug:
                            cbf_active = sn_enabled
                        if "tactile" in sn_plug:
                            tactile_active = sn_enabled
                    params.setdefault("cbf_enabled", cbf_active)
                    params.setdefault("tactile_guard", tactile_active)
                    global_max_spd = self._graph.global_safety.get("max_speed_rad_s")
                    if global_max_spd is not None:
                        cap = max(0.05, min(1.0, float(global_max_spd)))
                        if node.plugin == "calibration.auto_gravity_friction" and getattr(self.bridge, "backend_name", None) == "real":
                            params.setdefault("max_speed_rad_s", .28)
                        if "max_speed_rad_s" in params:
                            params["max_speed_rad_s"] = min(float(params["max_speed_rad_s"]), cap)
                        else:
                            params["max_speed_rad_s"] = cap

                    ctx = PluginExecutionContext(
                        bridge=self.bridge,
                        belief=self.belief,
                        profile=self.profile,
                        vram=self.vram,
                        execution_mode=self._graph.execution_mode,
                        cancel_event=self._cancel_evt,
                        log_fn=self._log,
                        persist_profile_fn=self._persist_profile_fn,
                        vision_config_store=self.vision_config_store,
                        skill_config_store=self.skill_config_store,
                        sorting_config_store=self.sorting_config_store,
                        eskf_session=self.eskf_session,
                        handover_release_event=self.handover_release_event,
                        prepared_gravity_plan=prepared_gravity,
                        calibration_ready=(
                            len(self._graph.nodes) == 2 and node is self._graph.nodes[0]
                            and node.kind == self._graph.nodes[1].kind == "action"
                            and node.plugin == "teleop.move_ready"
                            and node.next in (None, "", self._graph.nodes[1].id)
                            and self._graph.nodes[1].plugin in ("calibration.auto_gravity_friction", "calibration.gravity_comp_test")
                            and not node.on_failure and not node.on_success
                        ),
                    )
                    from rebot_contracts.workspace import graph_scope, task_scope
                    token = task_scope.set(graph_scope(n.plugin for n in self._graph.nodes))
                    try:
                        res: PluginResult = self.registry.execute_plugin(node.plugin, ctx, params)
                    finally:
                        task_scope.reset(token)
                    with self._lock:
                        ns.finished_at = time.time()
                        ns.summary = res.summary
                        ns.output = dict(res.data)
                        if res.ok:
                            ns.status = "succeeded"
                            self._context_bag[node.id] = res.data
                            for k, v in res.data.items():
                                self._context_bag[k] = v
                        else:
                            ns.status = "failed"
                            ns.error = res.error or res.summary
                            self._pending_card = res.ui_card or UICardSchema(
                                card_id=f"err_{self._run_id}_{node.id}",
                                card_type="ErrorReplanCard",
                                title=f"节点执行失败: {node.id}",
                                summary=res.summary,
                                risk_tier=RiskTier.L2_REAL_MOTION,
                                fields=[{"name": "error", "value": ns.error}] + (
                                    [{"name": "safety", "value": res.data["safety"]},
                                     {"name": "visit", "value": res.data.get("visit")}]
                                    if "safety" in res.data else []),
                                actions=(["cancel"] if node.plugin in ("calibration.auto_gravity_friction", "calibration.dynamic_sdp_sysid")
                                         else ["replan", "retry", "cancel"]),
                            )
                    self._log(
                        "info" if res.ok else "error",
                        f"节点 {node.id} {'完成' if res.ok else '失败'}: {res.summary or ns.error}",
                    )
                    self._emit("node_finished", {"node_id": node.id, "ok": res.ok, "summary": res.summary})
                    if res.ok:
                        next_id = node.on_success or node.next
                    else:
                        if any(n.plugin == "calibration.dynamic_sdp_sysid" for n in self._graph.nodes):
                            self.bridge.dynamic_preflight = None
                        if gravity_nodes:
                            self._invalidate_gravity_on_fault(gravity_epoch)
                        if node.on_failure and res.error not in ("safety_aborted", "estop_or_m6_latched"):
                            next_id = node.on_failure
                        else:
                            with self._lock:
                                self._status = "failed"
                            self._log("error", f"任务图执行失败（节点 {node.id}）: {ns.error}")
                            self._emit("graph_failed", {"node_id": node.id, "error": ns.error})
                            return

                # Fallback sequential link when next/on_success omitted
                if next_id is None and node.next is None and node.on_success is None and node.kind != "condition":
                    if node.id in order:
                        idx = order.index(node.id)
                        next_id = order[idx + 1] if idx + 1 < len(order) else None
                cur_id = next_id

            with self._lock:
                if self._cancel_evt.is_set():
                    self._status = "cancelled"
                elif self._status not in ("failed", "cancelled"):
                    self._status = "succeeded"
                session = getattr(self.bridge, "dynamic_preflight", None)
                if session and any(n.plugin == "calibration.dynamic_sdp_sysid" for n in self._graph.nodes):
                    if self._status != "succeeded":
                        self.bridge.dynamic_preflight = None
                    elif session.pop("half_complete", False):
                        session["passed"] = True
                final_status = self._status
                self._current_node_id = None
            self._log(
                "info" if final_status == "succeeded" else "warn",
                f"任务图结束（状态={final_status}）",
            )
            self._emit("graph_finished")
        except Exception as exc:
            try:
                self._invalidate_gravity_on_fault(gravity_epoch)
            except Exception as invalidation_error:
                log_hub_event("task_graph", "gravity_invalidation_failed", level="ERROR",
                              summary=str(invalidation_error), exc=invalidation_error)
            with self._lock:
                if any(n.plugin == "calibration.dynamic_sdp_sysid" for n in self._graph.nodes):
                    self.bridge.dynamic_preflight = None
                self._status = "failed"
                if self._current_node_id and self._current_node_id in self._node_states:
                    self._node_states[self._current_node_id].status = "failed"
                    self._node_states[self._current_node_id].error = str(exc)
                cur_n = self._current_node_id
                self._current_node_id = None
            log_hub_event(
                "task_graph",
                "graph_exception",
                level="ERROR",
                summary=f"任务图异常中断 (node={cur_n}): {exc}",
                data={"run_id": self._run_id, "node_id": cur_n},
                exc=exc,
            )
            self._log("error", f"任务图异常中断: {exc}")
            self._emit("graph_failed", {"error": str(exc)})
