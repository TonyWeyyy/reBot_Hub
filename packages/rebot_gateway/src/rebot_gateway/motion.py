"""Local operator challenges. Requests never execute from the proposal queue itself."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import secrets
import threading
import time
from dataclasses import dataclass

from fastapi import HTTPException

# Explicit commands, including setup operations that can move an axis.
SINGLE = frozenset("""
tactile/config calibration/mit_autotune/tweak calib/dynamics/runtime calibration/dynamics/runtime
calibration/dynamics/promote_candidate calib/dynamics/promote_candidate
robot/enable robot/disable robot/clear_estop robot/safe_home robot/gripper robot/jog
graph/run graph/resume graph/step agent/approve lease/acquire
calib/gravity_plan/step motors/right_wall/brake_probe/start motors/manual motors/self_check
motors/zero motors/action motors/param/write motors/params/write_defaults motors/set_id
calib/autotune calib/tactile calib/gravity calib/handeye/auto_start calib/home/move
calib/gripper/jog calib/gravity_comp/tune calib/gravity_comp/reset
vision_grasp/pose/move_and_detect vision_grasp/home_and_detect vision_grasp/execute
skills/handover/confirm_release calibration/mit_autotune/verify_real calibration/gripper_check/run
calibration/mit_autotune/run calibration/mit_autotune/apply calibration/mit_autotune/rollback
sorting/execute mobile/teleop_6d teach/replay teach/paths/replay teach/replay/toggle_pause
twin/teleop/operator twin/teleop/home twin/teleop/command twin/teleop/pivot/toggle
twin/teleop/pivot/stop control/tcp_pivot/toggle control/tcp_pivot/stop
impedance/update impedance/recenter control/tcp_pivot/update control/tcp_pivot/recenter
""".split())
CONTINUOUS = {
    "teach/session/open": "teach", "teach/start": "teach", "teach/session/toggle": "teach",
    "teach/session/gripper": "teach", "teleop/stream/start": "teleop", "teleop/arm": "teleop",
    "palm_follow/start": "palm", "palm_follow/toggle": "palm",
    "palm_follow/options": "palm", "palm_follow/speed": "palm",
    "calib/gravity_comp/enter": "gravity", "calib/handeye/drag/enter": "gravity",
    "vision_grasp/pose/enter_drag": "gravity", "skills/workspace_teach/enter_drag": "gravity",
    "control/tcp_pivot/enter_drag": "gravity", "perception/eskf/enter_drag": "gravity",
    "impedance/start": "impedance", "impedance/update": "impedance", "impedance/recenter": "impedance",
    "control/tcp_pivot/start": "pivot", "control/tcp_pivot/update": "pivot",
    "control/tcp_pivot/recenter": "pivot", "control/tcp_pivot/toggle": "pivot",
    "twin/teleop/command": "twin", "calib/gravity_comp/tune": "gravity",
    "twin/teleop/arm": "twin", "twin/teleop/authorize": "twin",
}
PREVIEW = {"calib/handeye/auto_start", "robot/jog", "mobile/teleop_6d", "teach/replay", "teach/paths/replay",
           "agent/approve", "graph/run", "vision_grasp/execute", "sorting/execute"}
STOP = {"robot/estop", "graph/pause", "graph/cancel", "teach/replay/stop", "teleop/stream/stop",
        "palm_follow/stop", "impedance/stop", "teach/session/finish", "teach/stop"}


GRAPH_SCOPES = {
    "visual_servo.palm_follow_v14": "palm", "teach.drag_session": "teach",
    "teleop.digital_twin_v15": "twin", "teleop.tcp_pivot_orbit": "pivot",
    "force.cartesian_impedance": "impedance", "calibration.gravity_comp_test": "gravity",
}
END_SCOPE = {
    "calib/gravity_comp/exit": "gravity", "calib/handeye/drag/exit": "gravity",
    "vision_grasp/pose/cancel_drag": "gravity", "vision_grasp/pose/record_and_detect": "gravity",
    "skills/workspace_teach/cancel_drag": "gravity", "skills/workspace_teach/record": "gravity",
    "perception/eskf/lock_aim": "gravity", "control/tcp_pivot/lock_anchor": "gravity", "control/tcp_pivot/stop": "pivot",
    "teach/session/finish": "teach", "teach/stop": "teach", "impedance/stop": "impedance",
    "teleop/stream/stop": "teleop", "palm_follow/stop": "palm", "twin/teleop/close": "twin",
}


def end_scope(path, body):
    if path == "twin/teleop/operator" and body.get("action") in ("release", "leave"):
        return "twin"
    if path in ("twin/teleop/arm", "teleop/arm") and body.get("armed", body.get("arm")) is False:
        return "twin" if path.startswith("twin/") else "teleop"
    if path == "palm_follow/toggle" and body.get("following") is False:
        return "palm"
    return END_SCOPE.get(path)


def guarded(path):
    return path in SINGLE or path in CONTINUOUS or path.startswith("calibration/tactile_wizard/")


def group(path, body):
    if path == "twin/teleop/operator" and body.get("action") in ("start", "arm_live", "run"):
        return "twin"
    return CONTINUOUS.get(path, "")


def requires_card(path, body):
    if path == "tactile/config":
        # Switching force tier or tuning stepless ADC never moves the arm itself.
        return bool(body.get("handover"))
    if path in PREVIEW:
        mode = (body.get("graph") or {}).get("execution_mode") if path == "graph/run" else body.get("execution_mode")
        if mode == "REAL_DRY_RUN" or (path in ("robot/jog", "graph/run", "agent/approve") and mode == "SIM_RUN"):
            return False
    if path == "twin/teleop/operator":
        return body.get("action") not in ("sync", "home", "preview", "pulse", "leave", "release")
    if path == "palm_follow/start" and body.get("virtual_preview") is True:
        return False
    if path == "palm_follow/toggle" and body.get("following") is False:
        return False
    if path == "twin/teleop/arm" and body.get("armed") is False:
        return False
    if path == "teleop/arm" and body.get("arm") is False:
        return False
    if path.endswith("/stop") and body.get("return_to_anchor") is False:
        return False
    return True


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Proposal:
    approval_id: str
    session_id: str
    source: str
    path: str
    body: dict
    query: str
    version: str
    run_id: str
    deadline: float
    detail: dict

    def public(self):
        return dict(approval_id=self.approval_id, session_id=self.session_id, source=self.source,
                    path=self.path, body=self.body, query=self.query, task_version=self.version,
                    run_id=self.run_id, expires_in_s=max(0, int(self.deadline-time.monotonic())),
                    continuous=self.detail["scope"], detail=self.detail)


class MotionBroker:
    _STATION_FIELDS = (
        "profile_id",
        "assembly_hash",
        "rt_connected",
        "safety_fault_epoch",
        "estop_latched",
        "m6_fault_latched",
        "bus_released",
        "motors_enabled",
    )

    def __init__(self, ctx):
        self.ctx = ctx
        self.lock = threading.RLock()
        self.pending = {}
        self.owner = None
        self.generation = 0
        self.graph_owner = False
        self.releasing = False
        self._last_release_info = None

    def context(self, path, body, query):
        ctx = self.ctx
        status = ctx.bridge.get_safety_status()
        if not status.rt_connected:
            raise HTTPException(409, "实时服务未连接")
        if path in {"calib/handeye/drag/enter", "calib/handeye/auto_start"}:
            if not status.motors_enabled:
                raise HTTPException(400, "48V 实机电机尚未使能")
            if status.gravity_stale or ctx.profile.primary_robot().calibration_status.gravity_stale:
                raise HTTPException(400, "当前装配重力补偿待复核（gravity_stale=True）")
        graph = ctx.agent.pending_graphs.get(body.get("graph_id")) if path == "agent/approve" else None
        if path == "agent/approve" and graph is None:
            raise HTTPException(409, "原任务已撤销或已消费")
        snap = ctx.engine.snapshot()
        plan = graph.model_dump(mode="json") if graph else (body.get("graph") if path == "graph/run" else None)
        if path == "graph/run" and not plan:
            raise HTTPException(422, "缺少任务图")
        resuming = path in ("graph/resume", "graph/step")
        if resuming:
            if snap["status"] != "paused" or snap.get("cancel_requested"):
                raise HTTPException(409, "当前没有可恢复的任务")
            plan = snap["graph"]
        if plan and not resuming:
            from rebot_contracts import HybridTaskGraphSpec
            spec = HybridTaskGraphSpec.model_validate(plan)
            if path == "agent/approve" and body.get("execution_mode"):
                from rebot_contracts import ExecutionMode
                spec.execution_mode = ExecutionMode(body["execution_mode"])
            if path == "agent/approve":
                from rebot_contracts.authorization import apply_grasp_force
                apply_grasp_force(spec, body.get("force_tier"), body.get("force_control_mode"))
            ctx.engine.validate_start(spec, body.get("start_node_id"))
            plan = ctx.engine.expand_graph(spec)[0].model_dump(mode="json")
        scopes = {GRAPH_SCOPES[n["plugin"]] for n in (plan or {}).get("nodes", [])
                  if n.get("plugin") in GRAPH_SCOPES}
        if len(scopes) > 1:
            raise HTTPException(409, "请将不同连续控制拆分为独立会话")
        detail = dict(scope=next(iter(scopes), group(path, body)), profile=ctx.profile.profile_id, assembly=ctx.profile.primary_robot().assets.compiled_hash,
                      mode=ctx.bridge.backend_name, epoch=status.safety_fault_epoch,
                      controller=status.active_mode.value, reset_ready=status.reset_ready,
                      configuration=digest(ctx.profile.primary_robot().model_dump(mode="json")),
                      estop=status.estop_latched, m6=status.m6_fault_latched, enabled=status.motors_enabled,
                      bus=status.bus_released, lease=status.active_lease.lease_id,
                      run_id=snap["run_id"], state=snap["status"], node=snap["current_node_id"],
                      gate=(snap.get("pending_card") or {}).get("card_id"), plan=plan)
        if path.startswith("twin/"):
            twin = ctx.twin_v15.status_dict()
            detail["twin"] = {k: twin.get(k) for k in ("cmd_seq", "mode", "q_des_rad", "gripper_des_deg")}
        if path.startswith("teach/"):
            detail["teach_generation"] = ctx.teach.generation
            if path == "teach/replay/toggle_pause":
                detail["paused"] = ctx.teach.status_dict()["replay_paused"]
        if path == "vision_grasp/execute":
            detail["settings"] = ctx.vision_grasp_config.snapshot()
            grasp = ctx.belief.selected_grasp
            detail["grasp"] = (
                {
                    "grasp_id": grasp.grasp_id,
                    "planner_layer": grasp.planner_layer,
                    "pos_bucket": tuple(round(float(v) / 0.02) for v in grasp.grasp_pos_m),
                }
                if grasp
                else None
            )
        if path in ("vision_grasp/execute", "agent/approve", "graph/run", "graph/resume", "graph/step"):
            from rebot_contracts.control_parameters import parameters
            detail["force"] = parameters()["target_adc"]
            detail["targets"] = [
                (
                    obj.obj_id,
                    obj.label,
                    obj.color_tag,
                    tuple(round(float(v) / 0.02) for v in obj.position_base_m),
                )
                for obj in ctx.belief.detected_objects
            ]
        return digest([path, body, query, detail, self.generation]), detail

    def _expire(self):
        now = time.monotonic()
        expired = [p for p in self.pending.values() if p.deadline <= now]
        if expired:
            from rebot_contracts.hub_logging import log_hub_event
            for p in expired:
                log_hub_event(
                    "gateway.approval",
                    "approval_expired",
                    level="INFO",
                    summary=f"审批提案已过期: {p.path}",
                    reason_code="approval_expired",
                    data={"approval_id": p.approval_id, "path": p.path, "scope": p.detail.get("scope", "")},
                )
        self.pending = {k: p for k, p in self.pending.items() if p.deadline > now}

    def propose(self, path, source, body=None, query="", session_id=""):
        if not guarded(path):
            raise ValueError("未知动作")
        body = deepcopy(body or {})
        with self.lock:
            self._expire()
            version, detail = self.context(path, body, query)
            for item in self.pending.values():
                if item.version == version and item.session_id == session_id:
                    return item.public()
            if len(self.pending) >= 32:
                raise HTTPException(429, "待确认列表已满")
            item = Proposal(secrets.token_urlsafe(24), session_id, source, path, body, query,
                            version, detail["run_id"], time.monotonic()+45, detail)
            self.pending[item.approval_id] = item
        from rebot_contracts.hub_logging import log_hub_event
        log_hub_event(
            "gateway.approval",
            "approval_proposed",
            level="INFO",
            summary=f"创建本机确认提案: {path} (source={source}, scope={detail.get('scope') or '-'})",
            data={
                "approval_id": item.approval_id,
                "path": path,
                "source": source,
                "scope": detail.get("scope", ""),
                "local": bool(session_id),
                "expires_in_s": 45,
                "run_id": detail.get("run_id", ""),
            },
        )
        return item.public()

    def inbox(self):
        with self.lock:
            self._expire()
            return [p.public() for p in self.pending.values() if not p.session_id]

    def reject(self, key):
        with self.lock:
            proposal = self.pending.pop(key, None)
            if proposal and proposal.path == "agent/approve":
                self.reject_graph(proposal.body["graph_id"])
        if proposal:
            from rebot_contracts.hub_logging import log_hub_event
            log_hub_event(
                "gateway.approval",
                "approval_rejected",
                level="INFO",
                summary=f"操作员拒绝审批提案: {proposal.path}",
                reason_code="approval_rejected",
                data={"approval_id": key, "path": proposal.path, "scope": proposal.detail.get("scope", "")},
            )
        return proposal is not None

    def reject_graph(self, graph_id):
        with self.lock:
            self.pending = {k: p for k, p in self.pending.items()
                            if p.path != "agent/approve" or p.body.get("graph_id") != graph_id}
            rejected = self.ctx.agent.reject_pending_graph(graph_id)
        if rejected:
            card = self.ctx.companion.snapshot().get("mirrored_card") or {}
            if any(f.get("name") == "graph_id" and f.get("value") == graph_id for f in card.get("fields", [])):
                self.ctx.companion.clear_mirrored_card()
        return rejected

    def invalidate(self, reason: str = "state_changed"):
        with self.lock:
            dropped = len(self.pending)
            self.generation += 1
            self.pending.clear()
        if dropped > 0:
            from rebot_contracts.hub_logging import log_hub_event
            log_hub_event(
                "gateway.approval",
                "approval_invalidated",
                level="INFO",
                summary=f"清空 {dropped} 条待确认提案 (reason={reason})",
                reason_code=f"invalidated_{reason}",
                data={"dropped_count": dropped, "reason": reason, "generation": self.generation},
            )

    def consume(self, key, session, path, body, query):
        with self.lock:
            self._expire()
            item = self.pending.pop(key, None)
            if not item or not session or item.session_id not in ("", session):
                raise HTTPException(409, "确认无效、已使用或已过期")
            if self.context(path, body, query)[0] != item.version or time.monotonic() >= item.deadline:
                raise HTTPException(409, "任务、装配或保护状态已变化，请重新预检")
            if self.owner and self.owner[:2] == (session, "pivot") and path == "control/tcp_pivot/stop":
                return item
            if (self.graph_owner and path in ("graph/resume", "graph/step")
                    and self.heartbeat(session, item.detail["scope"])):
                # Initial REAL_STEP gates can occur inside the already-held
                # control session. Still require a fresh single-use ticket.
                self.invalidate("graph_step_resume")
                return item
            if self.owner or self.releasing:
                raise HTTPException(409, "请先结束当前连续控制")
            self.invalidate("approval_consumed")
            self.begin(session, item.detail["scope"])
            self.graph_owner = bool(item.detail.get("plan") and self.owner)
        from rebot_contracts.hub_logging import log_hub_event
        log_hub_event(
            "gateway.approval",
            "approval_consumed",
            level="INFO",
            summary=f"本机已批准执行: {path} (scope={item.detail.get('scope') or '-'})",
            data={"approval_id": key, "path": path, "scope": item.detail.get("scope", ""), "run_id": item.run_id},
        )
        return item

    def begin(self, session, kind):
        if kind:
            self.owner = (session, kind, time.monotonic()+0.65, self.station())
            self._last_release_info = None
            from rebot_contracts.hub_logging import log_hub_event
            log_hub_event(
                "gateway.motion",
                "control_session_started",
                level="INFO",
                summary=f"连续控制会话已建立: scope={kind}",
                data={"scope": kind, "session_prefix": str(session)[:8]},
            )

    def station(self):
        s = self.ctx.bridge.get_safety_status()
        return (self.ctx.profile.profile_id, self.ctx.profile.primary_robot().assets.compiled_hash,
                s.rt_connected, s.safety_fault_epoch, s.estop_latched, s.m6_fault_latched, s.bus_released, s.motors_enabled)

    def heartbeat_check(self, session, kind=None):
        """Return `(ok, reason_code, detail_dict)` distinguishing all control-session pulse failures."""
        if not session:
            return False, "missing_session_id", {"detail": "缺少控制会话编号 (X-ReBot-Session)"}
        now_m = time.monotonic()
        with self.lock:
            if not self.owner:
                rel = self._last_release_info
                if rel and (rel.get("session_id") == session or not rel.get("session_id")):
                    ago_ms = round((now_m - float(rel.get("ts_mono", now_m))) * 1000.0, 1)
                    if ago_ms <= 60_000.0:
                        r_reason = str(rel.get("reason") or "released")
                        return (
                            False,
                            "explicitly_released",
                            {
                                "detail": f"控制会话已释放（{r_reason}，距今 {ago_ms:.0f} ms）",
                                "release_reason": r_reason,
                                "released_scope": rel.get("scope", ""),
                                "released_ago_ms": ago_ms,
                            },
                        )
                return False, "no_active_session", {"detail": "当前无活跃连续控制会话"}
            sid, scope, deadline, station = self.owner
            if session != sid:
                return (
                    False,
                    "session_mismatch",
                    {"detail": f"控制权由其他会话持有（当前域={scope}）", "active_scope": scope},
                )
            if kind is not None and kind != scope:
                return (
                    False,
                    "scope_mismatch",
                    {"detail": f"控制域不匹配（请求={kind}，持有={scope}）", "requested_scope": kind, "active_scope": scope},
                )
            if now_m >= deadline:
                exp_ms = round((now_m - deadline) * 1000.0, 1)
                return (
                    False,
                    "session_expired",
                    {"detail": f"控制会话心跳超时（已过期 {exp_ms:.0f} ms，域={scope}）", "active_scope": scope, "expired_by_ms": exp_ms},
                )
            cur_station = self.station()
            if station != cur_station:
                changed = [
                    self._STATION_FIELDS[i]
                    for i in range(min(len(station), len(cur_station), len(self._STATION_FIELDS)))
                    if station[i] != cur_station[i]
                ]
                return (
                    False,
                    "station_state_changed",
                    {
                        "detail": f"安全或设备状态已变化（变更项：{', '.join(changed) or 'unknown'}）",
                        "active_scope": scope,
                        "changed_fields": changed,
                    },
                )
            if kind is None:
                self.owner = (sid, scope, now_m + 0.65, station)
            return True, "ok", {"active_scope": scope}

    def heartbeat(self, session, kind=None):
        ok, _reason, _info = self.heartbeat_check(session, kind=kind)
        return ok

    def stopped(self, path, body, sid):
        scope = end_scope(path, body)
        if not scope and path not in STOP:
            return
        with self.lock:
            self.invalidate("control_stopped")
            if path == "robot/estop" or (self.owner and self.owner[1] == scope
                    and (path != "twin/teleop/operator" or self.owner[0] == sid)):
                prev = self.owner
                self.owner = None
                self.graph_owner = False
                rel_reason = "estop" if path == "robot/estop" else f"scope_stopped:{path}"
                self._last_release_info = {
                    "session_id": prev[0] if prev else sid,
                    "scope": prev[1] if prev else scope,
                    "reason": rel_reason,
                    "ts_mono": time.monotonic(),
                }
                from rebot_contracts.hub_logging import log_hub_event
                log_hub_event(
                    "gateway.motion",
                    "control_session_released",
                    level="WARNING" if path == "robot/estop" else "INFO",
                    summary=f"连续控制会话结束: scope={self._last_release_info['scope']} ({rel_reason})",
                    reason_code="estop_release" if path == "robot/estop" else "scope_stopped",
                    data={"scope": self._last_release_info["scope"], "path": path, "release_reason": rel_reason},
                )

    def release(self, session=None, *, expired_only=False, reason: str = ""):
        with self.lock:
            if session:
                self.pending = {k: v for k, v in self.pending.items() if v.session_id != session}
            if not self.owner or (session is not None and self.owner[0] != session):
                return
            sid, kind, deadline, station = self.owner
            rel_reason = reason or ("expired" if expired_only else "explicit_release")
            if expired_only and time.monotonic() < deadline:
                try:
                    if station == self.station():
                        return
                    rel_reason = "station_state_changed"
                except Exception:
                    rel_reason = "station_check_error"
            graph = self.graph_owner
            self.graph_owner = False
            self.owner = None
            self.releasing = True
            self._last_release_info = {
                "session_id": sid,
                "scope": kind,
                "reason": rel_reason,
                "ts_mono": time.monotonic(),
            }
            self.invalidate(f"release_{rel_reason}")
        from rebot_contracts.hub_logging import log_hub_event
        log_hub_event(
            "gateway.motion",
            "control_session_released",
            level="WARNING" if rel_reason in ("expired", "station_state_changed", "station_check_error") else "INFO",
            summary=f"连续控制会话释放: scope={kind}, reason={rel_reason}",
            reason_code=f"session_{rel_reason}",
            data={"scope": kind, "release_reason": rel_reason, "had_graph": bool(graph), "session_prefix": str(sid)[:8]},
        )
        ctx = self.ctx
        try:
            if graph:
                ctx.engine.cancel()
            if kind == "teach":
                state = ctx.teach.status_dict()
                if state.get("legacy_mode"):
                    ctx.teach.stop_and_save()
                elif state.get("active") or state.get("state") in ("armed", "recording", "paused"):
                    ctx.teach.finish_session(source="operator_lost")
            elif kind == "palm":
                ctx.palm_v14.stop(wait_vision=False)
            elif kind == "teleop":
                ctx.teleop_hw.stop_stream()
                ctx.teleop_devices.on_estop()
            elif kind == "twin":
                ctx.twin_v15.on_estop()
            elif kind == "gravity":
                if not ctx.release_interactive_gravity_if_active("operator_lost"):
                    ctx.bridge.set_free_teach(False)
            elif kind == "impedance":
                ctx.stop_cartesian_impedance()
            elif kind == "pivot":
                ctx.stop_tcp_pivot(return_to_anchor=False)
        except Exception:
            ctx.bridge.trigger_estop(source="operator_release_failed")
        finally:
            with self.lock:
                self.releasing = False
