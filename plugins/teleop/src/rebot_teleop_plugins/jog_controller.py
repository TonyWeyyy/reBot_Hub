"""Safe incremental jog, ready-pose, safe-home, and gripper plugins routed through L0 safety."""

from __future__ import annotations

from typing import Any
import math
import time

import numpy as np
from rebot_contracts import (
    ControlMode,
    ExecutionMode,
    PluginArchetype,
    PluginManifest,
    PluginRuntimeSpec,
    RiskTier,
)
from rebot_core import (
    CallablePlugin,
    PluginExecutionContext,
    PluginRegistry,
    PluginResult,
    resolve_motion_speed_profile,
)


def _smooth_interp(q_start: np.ndarray, q_goal: np.ndarray, steps: int = 20) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(1, max(2, steps) + 1):
        u = i / max(2, steps)
        s = u * u * (3.0 - 2.0 * u)
        q = (1.0 - s) * q_start + s * q_goal
        out.append([round(float(v), 5) for v in q])
    return out


def _check_real_motors_enabled(ctx: PluginExecutionContext, action_label: str) -> PluginResult | None:
    if ctx.execution_mode == ExecutionMode.REAL_DRY_RUN:
        return None
    if getattr(ctx.bridge, "backend_name", "") != "real":
        return None
    try:
        sf = ctx.bridge.get_safety_status()
    except Exception as exc:
        return PluginResult(
            ok=False,
            summary=f"无法读取实时安全状态，拒绝执行「{action_label}」: {exc}",
            error="safety_status_unavailable",
        )
    if sf.estop_latched or sf.m6_fault_latched:
        return PluginResult(
            ok=False,
            summary=f"48V 安全急停/过流锁存中（E-Stop={sf.estop_latched}, M6={sf.m6_fault_latched}），请先在左侧安全栏解除锁存后再执行「{action_label}」",
            error="safety_latched",
        )
    if not sf.motors_enabled:
        return PluginResult(
            ok=False,
            summary=f"48V 实机电机未使能：请先点击左侧安全栏绿色「使能」按钮（待顶部状态变为 HOLD_GRAVITY），然后再执行「{action_label}」",
            error="motors_not_enabled",
        )
    return None


def teleop_delta_jog(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Safely jog arm joints by bounded delta_q_rad via L0 TELEOP_STREAM guard."""
    blocked = _check_real_motors_enabled(ctx, "增量微调")
    if blocked is not None:
        return blocked
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    q_cur = np.asarray(st.q_act_rad, dtype=np.float64)
    delta_q = np.asarray(params.get("delta_q_rad", [0.0] * 6), dtype=np.float64)
    if delta_q.shape != (6,) or not np.isfinite(delta_q).all():
        return PluginResult(ok=False, summary="delta_q_rad must have 6 finite values", error="invalid_delta_q")
    # Clamp single jog step strictly to <= 0.15 rad (~8.6 deg) for safety
    delta_q = np.clip(delta_q, -0.15, 0.15)
    q_goal = q_cur + delta_q
    waypoints = _smooth_interp(q_cur, q_goal, steps=int(params.get("steps", 12)))
    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
    gravity_stale_real = (
        ctx.bridge.backend_name == "real"
        and bool(ctx.profile.primary_robot().calibration_status.gravity_stale)
    )
    jog_speed = min(float(params.get("max_speed_rad_s", 0.35)), 0.25 if gravity_stale_real else 0.50)
    res = ctx.bridge.stream_joint_trajectory(
        waypoints,
        gripper_deg=float(params.get("gripper_deg", st.gripper_deg)),
        holder="teleop_jog",
        mode=ControlMode.TRAJ_TRACK,
        max_speed_rad_s=jog_speed,
        cbf_enabled=bool(params.get("cbf_enabled", False)),
        dt_s=0.015,
        dry_run=dry_run,
        check_gripper_arrival=not gravity_stale_real,
        cancel_event=ctx.cancel_event,
    )
    ok = bool(res.get("ok", False))
    err = str(res.get("error", ""))
    return PluginResult(
        ok=ok,
        summary=(
            f"Delta jog {'previewed (shadow)' if dry_run else 'executed'} ({len(waypoints)} steps)"
            if ok
            else f"增量微调失败: {err or 'trajectory_rejected'}"
        ),
        data={"q_goal_rad": q_goal.tolist(), **res},
        shadow_trajectory=waypoints,
        error=err,
    )


def teleop_move_ready(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Move smoothly to explicit target, saved vision observation pose, or profile ready pose."""
    blocked = _check_real_motors_enabled(ctx, "运动至就绪观察位")
    if blocked is not None:
        return blocked
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    q_cur = np.asarray(st.q_act_rad, dtype=np.float64)
    pose_source = "profile_home"
    if params.get("q_target_rad") is not None:
        raw_target = params["q_target_rad"]
        pose_source = "explicit_target"
    else:
        obs_q = None
        if bool(params.get("use_vision_obs_pose", False)) and ctx.vision_config_store is not None:
            try:
                cand = ctx.vision_config_store.snapshot().get("observation_pose_rad")
                if isinstance(cand, list) and len(cand) == 6:
                    obs_q = cand
            except Exception:
                obs_q = None
        if obs_q is not None:
            raw_target = obs_q
            pose_source = "vision_observation_pose"
        else:
            raw_target = ctx.profile.primary_robot().home_joints_rad
            pose_source = "profile_home"
    q_ready = np.asarray(raw_target, dtype=np.float64)
    if q_ready.shape != (6,) or not np.isfinite(q_ready).all():
        return PluginResult(ok=False, summary="目标关节角必须为 6 维有限数值", error="invalid_target_pose")
    if params.get("use_vision_obs_pose"):
        from rebot_grasp_plugins import ChainedPinocchioIK
        ik = ChainedPinocchioIK(ctx.profile)
        if np.any(q_ready < ik.dyn.q_min) or np.any(q_ready > ik.dyn.q_max):
            return PluginResult(ok=False, summary="观察位关节角超限", error="invalid_observation_pose")
        if getattr(ctx, "prepared_gravity_plan", None) is None and not ik.segment_clear(q_cur, q_ready):
            return PluginResult(ok=False, summary=f"观察位路径不可行: {ik.last_collision}", error="self_collision")
    waypoints = _smooth_interp(q_cur, q_ready, steps=int(params.get("steps", 20)))
    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
    speed_raw = params.get("max_speed_rad_s")
    if speed_raw is None:
        cfg_speed = params.get("motion_speed")
        if cfg_speed is None and ctx.vision_config_store is not None:
            try:
                cfg_speed = ctx.vision_config_store.snapshot().get("motion_speed")
            except Exception:
                cfg_speed = None
        speed_val = float(resolve_motion_speed_profile(cfg_speed)["move_ready_rad_s"])
    else:
        speed_val = float(speed_raw)
    ee = ctx.profile.primary_robot().end_effector
    if "gripper_deg" in params and params.get("gripper_deg") is not None:
        grip_deg = float(params["gripper_deg"])
    elif bool(params.get("close_gripper", False)) or str(params.get("gripper_action", "")).strip().lower() == "close":
        grip_deg = float(ee.closed_deg)
    else:
        grip_deg = float(ee.open_deg)
    holder = "vision_grasp_ready" if params.get("use_vision_obs_pose") else "teleop_ready"
    preparing = getattr(ctx, "calibration_ready", False) and ctx.bridge.backend_name == "real" and not dry_run
    ready_plan = (getattr(ctx, "prepared_gravity_plan", None) or {}) if preparing else {}
    ready_legs = list(ready_plan.get("ready_legs", [])) if preparing else []
    ready_checker = ready_plan.get("ready_checker") if preparing else None
    fault_epoch = ready_plan.get("fault_epoch") if preparing else None
    if preparing:
        # Only the built-in Home transition in a two-node calibration is part of
        # protected validation. Never promote an arbitrary jog or gripper command.
        from rebot_contracts.workspace import task_scope, MotionSafetyScope
        from rebot_grasp_plugins import ChainedPinocchioIK
        if (task_scope.get() != MotionSafetyScope.CALIBRATION or pose_source != "profile_home"
                or any(k in params for k in ("gripper_deg", "close_gripper", "gripper_action", "steps"))):
            return PluginResult(ok=False, summary="标定预备动作仅允许当前装配的默认就绪位", error="invalid_calibration_ready")
        holder = "auto_gravity_sysid"
        speed_val = min(speed_val, 0.30)
        grip_deg = float(st.gripper_deg)
        ik = ChainedPinocchioIK(ctx.profile)
        if not ready_legs or ready_checker is None:
            from rebot_calib_plugins.gravity_safety import plan_leg
            from rebot_calib_plugins.two_stage_sysid import MuJoCoSelfCollisionChecker
            robot = ctx.profile.primary_robot()
            if ready_checker is None:
                ready_checker = MuJoCoSelfCollisionChecker(
                    ik.dyn, robot.assets.mjcf, safety_cfg=robot.safety_shield, for_runtime=True
                )
            if not ready_legs:
                try:
                    ready_legs = plan_leg(
                        None,
                        ready_checker,
                        q_cur,
                        q_ready,
                        max(0.05, min(speed_val, 0.30)),
                        allow_start_at_limit=True,
                    )
                except ValueError as exc:
                    summary = f"标定就绪路径未通过安全检查（{exc}），请核对当前姿态与装配后重试"
                    return PluginResult(ok=False, summary=summary, error=f"unsafe_calibration_ready: {exc}")
            if fault_epoch is None:
                sf_now = ctx.bridge.get_safety_status()
                if sf_now.estop_latched or sf_now.m6_fault_latched:
                    return PluginResult(ok=False, summary="保护已锁定，禁止执行标定就绪运动", error="safety_latched")
                fault_epoch = sf_now.safety_fault_epoch
        prev = q_cur
        for leg in ready_legs or [{"q": q_ready}]:
            target = np.asarray(leg["q"], float)
            if not ik.segment_clear(prev, target):
                col = ik.last_collision
                summary = f"标定就绪路径未通过安全检查（{col}），请核对当前姿态与装配后重试"
                return PluginResult(ok=False, summary=summary, error=f"unsafe_calibration_ready: {col}")
            prev = target
    legs = ready_legs or [{"q": q_ready.tolist(), "speed": speed_val}]
    res = {}
    for leg in legs:
        current = ctx.bridge.read_joint_state() if (ready_legs or preparing) else None
        if (ready_legs or preparing) and current is None:
            return PluginResult(ok=False, summary="就绪运动缺少实时反馈", error="missing_joint_state")
        if preparing:
            from rebot_calib_plugins.gravity_safety import calibration_segment_safe
            if current is None or ready_checker is None or not calibration_segment_safe(ready_checker, current.q_act_rad, leg["q"]):
                return PluginResult(ok=False, summary="就绪运动实测路径未通过碰撞检查",
                                    error="unsafe_measured_path")
        leg_points = (_smooth_interp(np.asarray(current.q_act_rad, float), np.asarray(leg["q"], float))
                      if current is not None else waypoints)
        res = ctx.bridge.stream_joint_trajectory(
            leg_points,
            gripper_deg=grip_deg,
            holder=holder,
            require_arrival=preparing or bool(params.get("require_arrival") and ctx.bridge.backend_name=="real"),
            wait_for_arrival=True,
            arrival_tol_rad=0.035 if preparing else 0.05,
            check_gripper_arrival=not preparing,
            mode=ControlMode.TRAJ_TRACK,
            max_speed_rad_s=max(0.05, min(leg["speed"], 0.95)),
            cbf_enabled=bool(params.get("cbf_enabled", False)),
            dt_s=0.015,
            dry_run=dry_run,
            wait_in_mock=bool(params.get("wait_in_mock", False)),
            cancel_event=ctx.cancel_event,
            send_vel_ff=preparing,
            validate_stop_preview=bool(ready_legs),
            expected_safety_epoch=(fault_epoch if preparing else None),
        )
        if not res.get("ok", False):
            break
    ok = bool(res.get("ok", False))
    err = str(res.get("error", ""))
    settle_s = max(0.0, min(3.0, float(params.get("settle_s", 0.0) or 0.0)))
    if ok and not dry_run and settle_s > 0.0:
        deadline = time.monotonic() + settle_s
        while time.monotonic() < deadline:
            if ctx.cancel_event.is_set():
                break
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    return PluginResult(
        ok=ok,
        summary=(
            f"Move to ready pose ({pose_source}) {'previewed (shadow)' if dry_run else 'completed'}"
            if ok
            else f"就绪位运动失败: {err or 'trajectory_rejected'}"
        ),
        data={"q_ready_rad": q_ready.tolist(), "pose_source": pose_source, "settle_s": settle_s, **res},
        shadow_trajectory=waypoints,
        error=err,
    )


def teleop_safe_home(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Trigger L0 drop-proof Safe-Home zeroing trajectory."""
    if ctx.execution_mode == ExecutionMode.REAL_DRY_RUN:
        st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
        waypoints = _smooth_interp(np.asarray(st.q_act_rad, dtype=np.float64), np.zeros(6), steps=18)
        return PluginResult(
            ok=True,
            summary="Safe-Home previewed on 3D shadow arm (REAL_DRY_RUN)",
            data={"dry_run": True},
            shadow_trajectory=waypoints,
        )
    status = ctx.bridge.safe_home(disable_on_done=bool(params.get("disable_on_done", False)))
    if status.estop_latched or status.active_mode not in (ControlMode.SAFE_HOMING, ControlMode.STANDBY_ZERO):
        return PluginResult(
            ok=False,
            summary=f"安全归位未启动（mode={status.active_mode.name}, estop={status.estop_source}）",
            error=status.estop_source or "safe_home_failed",
            data={"safety": status.model_dump(mode="json")},
        )
    return PluginResult(
        ok=True,
        summary=f"L0 Safe-Home initiated (mode={status.active_mode.name})",
        data={"safety": status.model_dump(mode="json")},
    )


def teleop_gripper_set(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Open, close, or set parallel gripper angle (deg) safely."""
    blocked = _check_real_motors_enabled(ctx, "夹爪开合")
    if blocked is not None:
        return blocked
    ee = ctx.profile.primary_robot().end_effector
    action = str(params.get("action", "")).strip().lower()
    if params.get("empty_only") and action != "open":
        return PluginResult(ok=False,summary="空载标定仅允许张爪",error="tare_open_only")
    if params.get("empty_only") and ctx.execution_mode != ExecutionMode.REAL_DRY_RUN and not ctx.bridge.mock_sensors:
        guard = ctx.bridge.get_tactile_guard_status()
        frame = ctx.bridge.read_tactile()
        if (not guard.get("ok") or guard.get("session_id") or guard.get("v13_held") or ctx.belief.held_object
                or not frame or not frame.sensor_ok or not frame.pair_valid or not frame.sample_fresh
                or not 0 <= time.monotonic_ns()-frame.monotonic_ns <= 200_000_000
                or not 0 <= frame.total_force_adc < 40 or frame.slip_detected):
            return PluginResult(ok=False, summary="请先安全放下物体，确认双指在线且空载后再归零", error="tare_loaded")
    if action == "open":
        deg = ee.open_deg
    elif action == "close":
        deg = ee.closed_deg + 15.0
    else:
        raw_deg = params.get("gripper_deg", params.get("target_deg", ee.open_deg))
        deg = float(raw_deg)
    deg = max(ee.closed_deg, min(ee.open_deg, deg))
    if ctx.bridge.backend_name in ("mock", "mujoco"):
        deadline = time.monotonic() + 6.
        while ctx.bridge.get_safety_status().active_mode == ControlMode.SAFE_HOMING:
            if ctx.cancel_event.is_set() or time.monotonic() >= deadline:
                return PluginResult(ok=False, summary="归位尚未完成", error="home_busy")
            time.sleep(.02)
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
    if not dry_run and ctx.bridge.backend_name == "real" and (not st or not st.motors_enabled
            or not 0 <= time.monotonic_ns()-st.monotonic_ns <= 150_000_000):
        return PluginResult(ok=False, summary="缺少已使能的新鲜夹爪反馈", error="missing_joint_state")
    if not dry_run:
        try:
            ctx.bridge.gripper_force_release()
        except Exception:
            pass
    cur_deg = float(st.gripper_deg) if st is not None else deg
    if params.get("empty_only") and cur_deg > deg:
        if abs(cur_deg-deg) < 8:
            return PluginResult(ok=True,summary="夹爪已张开，等待停稳后归零")
        return PluginResult(ok=False,summary="开度已超出标定范围，请检查行程",error="gripper_range")
    is_closing = deg < cur_deg - 0.5
    tier = str(params.get("tactile_force_tier") or "L4_standard")
    is_fast_mock = ctx.bridge.backend_name == "mock"
    steps = 5 if is_fast_mock else max(5, int(math.ceil(abs(deg - cur_deg) / (360.0 * 0.02))))
    needs_release = False
    if action == "open" and not params.get("empty_only"):
        guard = {}
        if hasattr(ctx.bridge, "get_tactile_guard_status"):
            try:
                guard = ctx.bridge.get_tactile_guard_status() or {}
            except Exception:
                guard = {}
        needs_release = bool(
            ctx.belief.held_object
            or (
                isinstance(guard, dict)
                and (
                    guard.get("session_id")
                    or guard.get("v13_held")
                    or guard.get("release_pending")
                    or guard.get("close_inhibited")
                )
            )
        )
    res = ctx.bridge.stream_joint_trajectory(
        [list(st.q_act_rad)] * steps,
        gripper_deg=deg,
        holder="grasp_pick_open" if needs_release else "teleop_gripper",
        mode=ControlMode.TRAJ_TRACK,
        dt_s=0.015,
        dry_run=dry_run,
        cancel_event=ctx.cancel_event,
        tactile_guard_enabled=is_closing,
        tactile_force_tier=tier,
        wait_for_arrival=not dry_run,
        check_gripper_arrival=True,
        require_arrival=(action == "open" or bool(params.get("empty_only"))) and not is_fast_mock and not dry_run,
    )
    ok = bool(res.get("ok", False))
    err = str(res.get("error", ""))
    if ok and action == "open" and not dry_run:
        ctx.belief.set_held_object(None)
    summary = (
        f"Gripper target {deg:.1f} deg {'previewed' if dry_run else 'applied'}"
        if ok
        else f"夹爪控制失败: {err or 'trajectory_rejected'}"
    )
    return PluginResult(
        ok=ok,
        summary=summary,
        data={"gripper_deg": deg, **res},
        error=err,
    )


def utility_wait(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Interruptible wait node for Hybrid Task Graph sequencing."""
    try:
        seconds = max(0.0, min(60.0, float(params.get("seconds", 1.0))))
    except (TypeError, ValueError):
        return PluginResult(ok=False, summary="等待时长 seconds 必须是数字", error="invalid_seconds")
    reason = str(params.get("reason") or "").strip()
    if ctx.execution_mode == ExecutionMode.REAL_DRY_RUN or getattr(ctx.bridge, "backend_name", "") == "mock":
        return PluginResult(
            ok=True,
            summary=f"预演跳过等待 {seconds:.1f}s{f'（{reason}）' if reason else ''}",
            data={"waited_s": seconds, "dry_run": ctx.execution_mode == ExecutionMode.REAL_DRY_RUN},
        )
    t0 = time.monotonic()
    deadline = t0 + seconds
    while time.monotonic() < deadline:
        if ctx.cancel_event.is_set():
            waited = round(time.monotonic() - t0, 2)
            return PluginResult(
                ok=False,
                summary=f"等待已取消（已等待 {waited:.1f}s）",
                error="cancelled",
                data={"waited_s": waited},
            )
        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    waited = round(time.monotonic() - t0, 2)
    return PluginResult(
        ok=True,
        summary=f"已等待 {waited:.1f}s{f'（{reason}）' if reason else ''}",
        data={"waited_s": waited},
    )


def register_plugins(registry: PluginRegistry) -> list[str]:
    specs = [
        (
            PluginManifest(
                id="teleop.delta_jog",
                version="0.1.0",
                domain="teleop",
                archetype=PluginArchetype.CONTROL_MODE,
                description="Safely jog B601-RS arm joints by bounded delta_q_rad under L0 safety limits.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["delta_q_rad", "gripper_deg", "max_speed_rad_s", "steps", "cbf_enabled"],
                outputs=["q_goal_rad"],
                risk_tier=RiskTier.L2_REAL_MOTION,
                requires_lease=True,
            ),
            teleop_delta_jog,
        ),
        (
            PluginManifest(
                id="teleop.move_ready",
                version="0.1.0",
                domain="teleop",
                archetype=PluginArchetype.SYNC_TOOL,
                description="Smoothly move B601-RS to calibrated ready observation pose.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=[
                    "q_target_rad",
                    "use_vision_obs_pose",
                    "gripper_deg",
                    "close_gripper",
                    "gripper_action",
                    "max_speed_rad_s",
                    "steps",
                    "cbf_enabled",
                    "settle_s",
                    "wait_in_mock",
                ],
                outputs=["q_ready_rad"],
                risk_tier=RiskTier.L2_REAL_MOTION,
                requires_lease=True,
            ),
            teleop_move_ready,
        ),
        (
            PluginManifest(
                id="teleop.safe_home",
                version="0.1.0",
                domain="teleop",
                archetype=PluginArchetype.SYNC_TOOL,
                description="Execute L0 drop-proof Safe-Home zeroing trajectory.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["disable_on_done"],
                outputs=["safety"],
                risk_tier=RiskTier.L2_REAL_MOTION,
            ),
            teleop_safe_home,
        ),
        (
            PluginManifest(
                id="teleop.gripper_set",
                version="0.1.0",
                domain="teleop",
                archetype=PluginArchetype.SYNC_TOOL,
                description="Set parallel gripper open/close or target angle (deg).",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["action", "gripper_deg", "empty_only"],
                outputs=["gripper_deg"],
                risk_tier=RiskTier.L2_REAL_MOTION,
                requires_lease=True,
            ),
            teleop_gripper_set,
        ),
        (
            PluginManifest(
                id="utility.wait",
                version="0.1.0",
                domain="utility",
                archetype=PluginArchetype.SYNC_TOOL,
                description="Interruptible wait/delay node honoring cancel_event (instant skip in REAL_DRY_RUN).",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["seconds", "reason"],
                outputs=["waited_s"],
                risk_tier=RiskTier.L0_READONLY,
            ),
            utility_wait,
        ),
    ]
    ids: list[str] = []
    for manifest, fn in specs:
        registry.register(CallablePlugin(manifest, fn))
        ids.append(manifest.id)
    return ids
