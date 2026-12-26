"""Continuous 3 Hz background WorldWatcher perception loop with automatic anti-pollution pause."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from rebot_contracts import ControlMode, ExecutionMode, HardwareProfile

from .belief_store import BeliefStore
from .plugin_registry import PluginExecutionContext, PluginRegistry
from .vision_grasp_config import VisionGraspConfigStore
from .vram_manager import VramSlotManager


_IDLE_MODES = {ControlMode.STANDBY_ZERO, ControlMode.HOLD_GRAVITY, ControlMode.DISCONNECTED}


class WorldWatcher:
    """Runs lightweight background scene detection at 3 Hz; auto-pauses during arm motion or object holding."""

    def __init__(
        self,
        *,
        registry: PluginRegistry,
        bridge: Any,
        belief: BeliefStore,
        profile: HardwareProfile,
        vram: VramSlotManager,
        cam_id: str = "wrist_rgbd",
        hz: float = 3.0,
        on_tick: Any = None,
        vision_config_store: VisionGraspConfigStore | None = None,
        should_yield_fn: Any = None,
    ) -> None:
        self.registry = registry
        self.bridge = bridge
        self.belief = belief
        self.profile = profile
        self.vram = vram
        self.cam_id = cam_id
        self.hz = max(0.5, min(10.0, float(hz)))
        self._on_tick = on_tick
        self.vision_config_store = vision_config_store
        self._should_yield_fn = should_yield_fn
        self.last_detector_backend: str = "mock"
        self.last_planner_layer: str = "obb"
        self.last_planner_diagnostic: str = ""

        self._lock = threading.RLock()
        self._scan_lock = threading.Lock()
        # Strict on-demand mode: never load/run YOLOE on Hub startup.
        self._enabled = False
        self._owner = ""
        self._stop_evt = threading.Event()
        self._wake_evt = threading.Event()
        self._pending_scan: dict[str, Any] | None = None
        self._thread: threading.Thread | None = None
        self._tick_count = 0
        self._paused_reason = "on_demand_idle"
        self._suspend_depth = 0
        self._suspend_reason = ""
        self._last_tick_ts = 0.0
        self._last_objects_count = 0
        self._last_grasps_count = 0
        self._last_manual_scan_ts = 0.0

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_evt.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True, name="rebot-world-watcher")
            self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        self._wake_evt.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=1.0)

    def request_scan_soon(
        self,
        *,
        run_selected_planner: bool = True,
        target_query: str = "",
    ) -> None:
        """Coalesce an asynchronous high-priority perception scan without blocking HTTP callers."""
        with self._lock:
            self._pending_scan = {
                "run_selected_planner": bool(run_selected_planner),
                "target_query": str(target_query or ""),
            }
        self._wake_evt.set()

    def _clear_belief_overlays(self) -> None:
        try:
            if hasattr(self.belief, "update_detections"):
                self.belief.update_detections([])
            elif hasattr(self.belief, "detected_objects"):
                self.belief.detected_objects = []
            if hasattr(self.belief, "update_grasps"):
                self.belief.update_grasps([])
            if hasattr(self.belief, "clear_twin_rehearsal"):
                self.belief.clear_twin_rehearsal()
            if hasattr(self.belief, "clear_shadow_trajectory"):
                self.belief.clear_shadow_trajectory()
        except Exception:
            pass
        if callable(self._on_tick):
            try:
                self._on_tick()
            except Exception:
                pass

    def clear_detections(self) -> dict[str, Any]:
        with self._lock:
            self._pending_scan = None
            self._last_objects_count = 0
            self._last_grasps_count = 0
            self._last_manual_scan_ts = 0.0
            self.last_planner_diagnostic = ""
        self._clear_belief_overlays()
        return self.status_dict()

    def pause(self, reason: str = "paused") -> None:
        with self._lock:
            self._suspend_depth += 1
            if reason:
                self._suspend_reason = str(reason)
            self._paused_reason = f"suspended:{self._suspend_reason}"

    def resume(self) -> None:
        with self._lock:
            self._suspend_depth = max(0, self._suspend_depth - 1)
            if self._suspend_depth == 0:
                self._suspend_reason = ""
                if str(self._paused_reason).startswith("suspended:"):
                    self._paused_reason = "on_demand_idle" if not self._enabled else ""

    def activate_for(
        self,
        owner: str,
        *,
        trigger_scan: bool = False,
        run_selected_planner: bool = True,
        target_query: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            self._enabled = True
            self._owner = str(owner or "active")
            self._paused_reason = ""
        if trigger_scan:
            self.request_scan_soon(
                run_selected_planner=run_selected_planner,
                target_query=target_query,
            )
        return self.status_dict()

    def deactivate(self, *, owner: str = "", clear_belief: bool = True) -> dict[str, Any]:
        with self._lock:
            if owner and self._owner and self._owner != owner:
                return self.status_dict()
            self._enabled = False
            self._owner = ""
            self._pending_scan = None
            self._paused_reason = "on_demand_idle"
            self._last_objects_count = 0
            self._last_grasps_count = 0
            self.last_planner_diagnostic = ""
        if clear_belief:
            self._clear_belief_overlays()
        return self.status_dict()

    def set_enabled(self, enabled: bool, *, clear_belief: bool = False) -> dict[str, Any]:
        with self._lock:
            self._enabled = bool(enabled)
            if not self._enabled:
                self._owner = ""
                self._pending_scan = None
                self._paused_reason = "manually_disabled"
                if clear_belief:
                    self._last_objects_count = 0
                    self._last_grasps_count = 0
            else:
                self._owner = self._owner or "manual"
                self._paused_reason = ""
        if not enabled and clear_belief:
            self._clear_belief_overlays()
        return self.status_dict()

    @contextmanager
    def suspend(self, reason: str = "grasp_busy") -> Iterator[None]:
        """Temporarily pause background WorldWatcher ticks while active grasp execution runs."""
        with self._lock:
            self._suspend_depth += 1
            if reason:
                self._suspend_reason = str(reason)
            self._paused_reason = f"suspended:{self._suspend_reason}"
        try:
            yield
        finally:
            with self._lock:
                self._suspend_depth = max(0, self._suspend_depth - 1)
                if self._suspend_depth == 0:
                    self._suspend_reason = ""
                    if str(self._paused_reason).startswith("suspended:"):
                        self._paused_reason = ""

    def _arm_idle_block_reason(self) -> str:
        st = self.bridge.read_joint_state() or self.belief.joint_state
        if st is not None:
            mode = ControlMode(int(st.active_mode))
            if mode not in _IDLE_MODES:
                return f"arm_moving:{mode.name}"
        return ""

    def scan_once(
        self,
        *,
        force: bool = False,
        run_selected_planner: bool = False,
        target_query: str = "",
    ) -> dict[str, Any]:
        """Run one perception/obstacle/grasp belief refresh unless blocked by arm motion or held object."""
        if not self._scan_lock.acquire(blocking=force):
            return self.status_dict()
        try:
            if not force:
                with self._lock:
                    suspended = self._suspend_depth > 0
                    susp_reason = self._suspend_reason or "busy"
                if suspended:
                    with self._lock:
                        self._paused_reason = f"suspended:{susp_reason}"
                    return self.status_dict()
                if not self._enabled:
                    with self._lock:
                        self._paused_reason = self._paused_reason or "on_demand_idle"
                    return self.status_dict()
                if callable(self._should_yield_fn) and self._should_yield_fn():
                    with self._lock:
                        self._paused_reason = "exclusive_feature_active"
                    return self.status_dict()
                arm_block = self._arm_idle_block_reason()
                if arm_block:
                    with self._lock:
                        self._paused_reason = arm_block
                    return self.status_dict()
                if self.belief.held_object:
                    with self._lock:
                        self._paused_reason = f"holding_object:{self.belief.held_object}"
                    return self.status_dict()
                graph_status = str(self.belief.active_graph.get("status", ""))
                if graph_status in ("running", "paused"):
                    with self._lock:
                        self._paused_reason = f"task_graph_{graph_status}"
                    return self.status_dict()

            if self.bridge.read_camera(self.cam_id) is None and not (force and getattr(self.bridge, "mock_sensors", True)):
                with self._lock:
                    self._paused_reason = "camera_warming_up"
                return self.status_dict()

            pctx = PluginExecutionContext(
                bridge=self.bridge,
                belief=self.belief,
                profile=self.profile,
                vram=self.vram,
                execution_mode=ExecutionMode.SIM_RUN,
                vision_config_store=self.vision_config_store,
            )
            cfg = self.vision_config_store.snapshot() if self.vision_config_store is not None else {}
            detect_params: dict[str, Any] = {"cam_id": self.cam_id}
            if cfg:
                detect_params["conf_threshold"] = cfg.get("conf_threshold", 0.25)
                detect_params["iou_threshold"] = cfg.get("iou_threshold", 0.45)
                detect_params["classes"] = cfg.get("classes")
            chosen_target = target_query.strip() or str(cfg.get("selected_target") or "").strip()
            if chosen_target:
                detect_params["query"] = chosen_target

            # Keep 3 Hz background ticks lightweight (OBB only); run deep GraspNet/AnyGrasp only when explicitly requested
            cfg_alg = str(cfg.get("grasp_algorithm") or "obb").lower()
            alg_for_tick = cfg_alg if run_selected_planner else "obb"
            use_sidecup = bool(cfg.get("use_sidecup", True)) if cfg else True

            try:
                det_res = self.registry.execute_plugin("perception.detect_scene", pctx, detect_params)
                if det_res and isinstance(det_res.data, dict):
                    self.last_detector_backend = str(det_res.data.get("detector_backend") or ("mock" if getattr(self.bridge, "mock_sensors", True) else "hsv_fallback"))
                objs = self.belief.detected_objects
                reachable = sorted(
                    (
                        o
                        for o in objs
                        if math.hypot(float(o.position_base_m[0]), float(o.position_base_m[1])) <= 0.55
                        and -0.05 <= float(o.position_base_m[2]) <= 0.55
                    ),
                    key=lambda o: math.hypot(float(o.position_base_m[0]), float(o.position_base_m[1])),
                )
                dest_excl = (
                    str(cfg.get("destination") or "").strip().lower()
                    if cfg and str(cfg.get("action_mode") or "") == "pick_and_place"
                    else ""
                )
                reachable_non_dest = [o for o in reachable if not dest_excl or o.label.strip().lower() != dest_excl]
                pool_default = reachable_non_dest or reachable
                primary_target = ""
                far_target_diag = ""
                if chosen_target:
                    matched_obj = self.belief.get_object_by_id_or_label(chosen_target)
                    if matched_obj is not None:
                        r_xy = math.hypot(float(matched_obj.position_base_m[0]), float(matched_obj.position_base_m[1]))
                        z_obj = float(matched_obj.position_base_m[2])
                        if not run_selected_planner and (r_xy > 0.60 or z_obj < -0.05 or z_obj > 0.55):
                            far_target_diag = f"目标 {matched_obj.label} 距离基座 {r_xy:.2f}m，超出机械臂工作半径 (0.58m)"
                        else:
                            primary_target = f"#{matched_obj.obj_id}"
                if not primary_target and not far_target_diag and chosen_target and pool_default:
                    primary_target = f"#{pool_default[0].obj_id}"

                if primary_target:
                    if not force:
                        arm_block = self._arm_idle_block_reason()
                        if arm_block:
                            with self._lock:
                                self._paused_reason = arm_block
                            return self.status_dict()
                    self.registry.execute_plugin("perception.update_obstacles", pctx, {"exclude_label": primary_target})
                    plan_res = self.registry.execute_plugin(
                        "grasp.plan_candidates",
                        pctx,
                        {
                            "target": primary_target,
                            "exclude_destination": dest_excl,
                            "algorithm": alg_for_tick,
                            "use_sidecup": use_sidecup,
                        },
                    )
                    if plan_res is not None:
                        self.last_planner_layer = str((plan_res.data or {}).get("algorithm_used") or alg_for_tick)
                        if not plan_res.ok:
                            self.belief.update_grasps([])
                            self.last_planner_diagnostic = str(plan_res.summary or plan_res.error or "")
                        else:
                            self.last_planner_diagnostic = ""
                else:
                    # Real camera with only far background detections (> 0.55-0.60 m): update obstacles without spamming IK errors
                    self.registry.execute_plugin("perception.update_obstacles", pctx, {"exclude_label": ""})
                    self.belief.update_grasps([])
                    self.last_planner_diagnostic = far_target_diag
                if not force:
                    arm_block = self._arm_idle_block_reason()
                    if arm_block:
                        with self._lock:
                            self._paused_reason = arm_block
                        return self.status_dict()
                if callable(self._on_tick):
                    self._on_tick()
                with self._lock:
                    self._paused_reason = "" if self._enabled else "on_demand_idle"
                    self._tick_count += 1
                    self._last_tick_ts = time.time()
                    if force:
                        self._last_manual_scan_ts = self._last_tick_ts
                    self._last_objects_count = len(objs)
                    self._last_grasps_count = len(self.belief.grasp_candidates)
            except Exception as exc:
                with self._lock:
                    self._paused_reason = f"error:{exc}"
            return self.status_dict()
        finally:
            self._scan_lock.release()

    def _loop(self) -> None:
        period = 1.0 / self.hz
        # Wait briefly for camera SHM frame on startup, then run continuously
        while not self._stop_evt.is_set():
            t0 = time.monotonic()
            with self._lock:
                pending = self._pending_scan
                self._pending_scan = None
            if pending is not None:
                self._wake_evt.clear()
                self.scan_once(
                    force=True,
                    run_selected_planner=bool(pending.get("run_selected_planner", True)),
                    target_query=str(pending.get("target_query") or ""),
                )
            else:
                self.scan_once(force=False)
            remain = period - (time.monotonic() - t0)
            if remain > 0 and not self._stop_evt.is_set():
                self._wake_evt.wait(timeout=remain)
                self._wake_evt.clear()

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self._enabled,
                "owner": self._owner,
                "running": bool(self._thread is not None and self._thread.is_alive()),
                "paused": bool(self._paused_reason),
                "paused_reason": self._paused_reason,
                "hz": self.hz,
                "cam_id": self.cam_id,
                "tick_count": self._tick_count,
                "last_tick_ts": self._last_tick_ts,
                "last_objects_count": self._last_objects_count,
                "last_grasps_count": self._last_grasps_count,
                "has_manual_detections": bool(self._last_manual_scan_ts > 0.0 and len(self.belief.detected_objects) > 0),
            }
