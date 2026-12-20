"""GMO-OSC compliant manipulation skills & 100 Hz CBF-QP obstacle filter toggle plugins."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from rebot_contracts import (
    ControlMode,
    ExecutionMode,
    PluginArchetype,
    PluginManifest,
    PluginRuntimeSpec,
    RTCommandPacket,
    RiskTier,
)
from rebot_core import CallablePlugin, PluginExecutionContext, PluginRegistry, PluginResult


def _stream_osc_path(
    ctx: PluginExecutionContext,
    tcp_targets: list[tuple[float, float, float]],
    *,
    stiffness_xyz: tuple[float, float, float],
    force_ff_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    contact_stop_torque_nm: float | None = None,
    holder: str = "force_osc",
    dt_s: float = 0.02,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Stream operational-space impedance targets to L0 ControlMode.GMO_OSC."""
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    if dry_run:
        ctx.belief.set_shadow_trajectory(
            [list(st.q_act_rad) for _ in tcp_targets],
            [[float(p[0]), float(p[1]), float(p[2])] for p in tcp_targets],
        )
        return {"ok": True, "steps": len(tcp_targets), "contact_detected": False, "dry_run": True}

    lease = ctx.bridge.acquire_motion_lease(holder, ControlMode.GMO_OSC)
    contact_detected = False
    executed = 0
    aborted_reason = ""
    try:
        for pos in tcp_targets:
            if ctx.cancel_event.is_set():
                aborted_reason = "cancelled"
                break
            safety = ctx.belief.safety
            if safety.estop_latched or safety.m6_fault_latched:
                aborted_reason = f"safety_latched(estop={safety.estop_latched},m6={safety.m6_fault_latched})"
                break
            cur_st = ctx.bridge.read_joint_state() or st
            if contact_stop_torque_nm is not None:
                ext_norm = float(np.linalg.norm(cur_st.tau_ext_gmo_nm))
                if ext_norm >= contact_stop_torque_nm:
                    contact_detected = True
                    break
            cmd = RTCommandPacket(
                robot_id=ctx.bridge.robot_id,
                lease_id=lease.lease_id,
                mode=ControlMode.GMO_OSC,
                q_des_rad=list(cur_st.q_act_rad),
                tcp_pos_des_m=(float(pos[0]), float(pos[1]), float(pos[2])),
                osc_stiffness_xyz=stiffness_xyz,
                osc_force_des_n=force_ff_xyz,
                gripper_deg=float(cur_st.gripper_deg),
                max_speed_rad_s=0.40,
                armed=True,
            )
            ctx.bridge.send_rt_command(cmd)
            executed += 1
            time.sleep(dt_s)
        ok = not bool(aborted_reason)
        return {
            "ok": ok,
            "steps": executed,
            "contact_detected": contact_detected,
            "dry_run": False,
            **({"error": aborted_reason} if aborted_reason else {}),
        }
    finally:
        ctx.bridge.release_motion_lease(lease.lease_id)


def force_compliant_place(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Descend under compliant Z-axis GMO-OSC impedance until table contact is sensed, then open gripper & retreat."""
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    cur = np.asarray(st.tcp_pos_m, dtype=np.float64)
    target = np.asarray(params.get("place_pos_m", [max(0.20, cur[0]), cur[1], 0.04]), dtype=np.float64)
    stiff_z = float(params.get("stiffness_z", 85.0))
    contact_nm = float(params.get("contact_torque_nm", 2.8))
    steps = int(params.get("steps", 18))

    path: list[tuple[float, float, float]] = []
    for i in range(1, max(2, steps) + 1):
        u = i / max(2, steps)
        s = u * u * (3.0 - 2.0 * u)
        p = (1.0 - s) * cur + s * target
        path.append((round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)))

    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
    res = _stream_osc_path(
        ctx,
        path,
        stiffness_xyz=(180.0, 180.0, stiff_z),
        force_ff_xyz=(0.0, 0.0, -float(params.get("down_force_n", 1.5))),
        contact_stop_torque_nm=contact_nm,
        holder="force_compliant_place",
        dry_run=dry_run,
    )
    if not dry_run and res.get("ok"):
        # Open gripper gently and lift +6cm clear of placed object
        ee = ctx.profile.primary_robot().end_effector
        st_post = ctx.bridge.read_joint_state() or st
        ctx.bridge.stream_joint_trajectory(
            [list(st_post.q_act_rad)] * 4,
            gripper_deg=ee.open_deg,
            holder="force_compliant_release",
            mode=ControlMode.TRAJ_TRACK,
            max_speed_rad_s=0.30,
            dt_s=0.015,
            dry_run=False,
            cancel_event=ctx.cancel_event,
        )
        p_now = np.asarray(st_post.tcp_pos_m, dtype=np.float64)
        retreat_path = [
            (round(float(p_now[0]), 4), round(float(p_now[1]), 4), round(float(p_now[2] + 0.06 * (k / 6.0)), 4))
            for k in range(1, 7)
        ]
        _stream_osc_path(
            ctx,
            retreat_path,
            stiffness_xyz=(180.0, 180.0, 180.0),
            holder="force_compliant_retreat",
            dry_run=False,
        )
        ctx.belief.set_held_object(None)
    return PluginResult(
        ok=bool(res.get("ok", False)),
        summary=(
            f"Compliant OSC place {'previewed' if dry_run else 'completed'} "
            f"(stiff_z={stiff_z:.0f}, contact={res.get('contact_detected')})"
        ),
        data={"target_pos_m": target.tolist(), **res},
        shadow_tcp_path=[[p[0], p[1], p[2]] for p in path],
    )


def force_collision_reflex_move(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Track Cartesian goal with GMO collision reflex (retracts gently if impact detected)."""
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    start = np.asarray(st.tcp_pos_m, dtype=np.float64)
    goal = np.asarray(params.get("goal_pos_m", [0.25, 0.0, 0.22]), dtype=np.float64)
    collision_nm = float(params.get("collision_torque_nm", 3.5))
    steps = int(params.get("steps", 20))

    path: list[tuple[float, float, float]] = []
    for i in range(1, max(2, steps) + 1):
        u = i / max(2, steps)
        p = (1.0 - u) * start + u * goal
        path.append((round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)))

    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
    res = _stream_osc_path(
        ctx,
        path,
        stiffness_xyz=(160.0, 160.0, 160.0),
        contact_stop_torque_nm=collision_nm,
        holder="force_collision_reflex",
        dry_run=dry_run,
    )
    retracted = False
    if not dry_run and res.get("ok") and res.get("contact_detected"):
        st_hit = ctx.bridge.read_joint_state() or st
        p_hit = np.asarray(st_hit.tcp_pos_m, dtype=np.float64)
        back = start - goal
        bn = float(np.linalg.norm(back))
        back_dir = (back / bn) if bn > 1e-4 else np.array([0.0, 0.0, 1.0])
        p_safe = p_hit + 0.03 * back_dir + np.array([0.0, 0.0, 0.02])
        retract_path = [
            tuple(round(float(v), 4) for v in ((1.0 - k / 6.0) * p_hit + (k / 6.0) * p_safe))
            for k in range(1, 7)
        ]
        _stream_osc_path(
            ctx,
            retract_path,  # type: ignore[arg-type]
            stiffness_xyz=(120.0, 120.0, 120.0),
            holder="force_collision_retract",
            dry_run=False,
        )
        retracted = True
    return PluginResult(
        ok=bool(res.get("ok", False)),
        summary=f"Collision-reflex OSC move {'previewed' if dry_run else 'done'} (impact={res.get('contact_detected')}, retracted={retracted})",
        data={"goal_pos_m": goal.tolist(), "retracted": retracted, **res},
        shadow_tcp_path=[[p[0], p[1], p[2]] for p in path],
    )


def force_constant_force_wipe(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Execute raster sinusoidal wiping stroke on tabletop plane with smooth lead-in and normal force regulation."""
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    cur = np.asarray(st.tcp_pos_m, dtype=np.float64)
    center = np.asarray(params.get("center_m", [0.26, 0.0, 0.05]), dtype=np.float64)
    ax = float(params.get("half_extent_x_m", 0.04))
    ay = float(params.get("half_extent_y_m", 0.07))
    normal_force_n = float(np.clip(params.get("normal_force_n", 4.0), 1.0, 8.0))
    cycles = max(1, min(5, int(params.get("cycles", 2))))
    steps_per_cycle = int(params.get("steps_per_cycle", 16))

    wipe_pts: list[tuple[float, float, float]] = []
    total = cycles * steps_per_cycle
    for k in range(total):
        u = k / max(1, total - 1)
        x = center[0] + ax * math.sin(2.0 * math.pi * cycles * u)
        y = center[1] + ay * (2.0 * u - 1.0)
        z = center[2]
        wipe_pts.append((round(float(x), 4), round(float(y), 4), round(float(z), 4)))

    # Smooth lead-in from current TCP -> hover above start -> start point (never snap discontinuously!)
    start_pt = np.asarray(wipe_pts[0], dtype=np.float64)
    hover_pt = np.array([start_pt[0], start_pt[1], max(cur[2], start_pt[2] + 0.06)], dtype=np.float64)
    lead_in: list[tuple[float, float, float]] = []
    for k in range(1, 7):
        u = k / 6.0
        s = u * u * (3.0 - 2.0 * u)
        p = (1.0 - s) * cur + s * hover_pt
        lead_in.append((round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)))
    for k in range(1, 5):
        u = k / 4.0
        s = u * u * (3.0 - 2.0 * u)
        p = (1.0 - s) * hover_pt + s * start_pt
        lead_in.append((round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)))
    path = lead_in + wipe_pts

    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
    res = _stream_osc_path(
        ctx,
        path,
        stiffness_xyz=(200.0, 200.0, 40.0),
        force_ff_xyz=(0.0, 0.0, -normal_force_n),
        holder="force_wipe",
        dry_run=dry_run,
    )
    return PluginResult(
        ok=bool(res.get("ok", False)),
        summary=f"Constant-force wipe ({normal_force_n:.1f} N, {cycles} cycles) {'previewed' if dry_run else 'completed'}",
        data={"center_m": center.tolist(), "normal_force_n": normal_force_n, **res},
        shadow_tcp_path=[[p[0], p[1], p[2]] for p in path],
    )


def force_cbf_filter_toggle(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Configure L0 100 Hz CBF-QP obstacle avoidance safety filter parameters (works in-process & split RT RPC)."""
    enabled = bool(params.get("enabled", True))
    margin_m = float(np.clip(params.get("margin_m", 0.04), 0.015, 0.15))
    alpha = float(np.clip(params.get("alpha", 4.0), 0.5, 12.0))
    try:
        ctx.bridge.set_cbf_config(enabled=enabled, safety_margin_m=margin_m, alpha_gain=alpha)
    except Exception as exc:
        return PluginResult(ok=False, summary=f"CBF-QP config RPC failed: {exc}", error=str(exc))
    return PluginResult(
        ok=True,
        summary=f"CBF-QP obstacle filter {'ENABLED' if enabled else 'DISABLED'} (margin={margin_m:.3f}m, alpha={alpha:.1f})",
        data={"cbf_enabled": enabled, "margin_m": margin_m, "alpha": alpha},
    )


def force_cartesian_impedance(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Enter, configure, recenter, inspect, or exit 6-DoF Cartesian impedance / damped gravity compensation."""
    action = str(params.get("action", "start")).strip().lower()
    cfg_keys = (
        "submode",
        "preset",
        "k_pos_xyz",
        "k_rot_rpy",
        "d_pos_xyz",
        "d_rot_rpy",
        "use_damping_ratio",
        "damping_ratio",
        "null_kp",
        "null_kd",
        "joint_kd_scale",
        "coriolis_scale",
        "fric_assist_scale",
    )
    cfg = {k: params[k] for k in cfg_keys if k in params and params[k] is not None}
    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
    move_to_home = bool(params.get("move_to_home", True))

    if dry_run and action in ("start", "update", "recenter"):
        preview: dict[str, Any] = {"ok": True, "dry_run": True, "action": action, "config": cfg}
        if action == "start" and move_to_home:
            preview["home_joints_rad"] = ctx.bridge.home_joints_rad()
        return PluginResult(
            ok=True,
            summary=f"Cartesian impedance '{action}' previewed in dry-run mode (preset={cfg.get('preset', 'bouncy_qq')})",
            data=preview,
        )

    try:
        if action == "status":
            res = ctx.bridge.get_cartesian_impedance_status()
        elif action == "stop":
            res = ctx.bridge.set_cartesian_impedance(False)
        elif action == "recenter":
            res = ctx.bridge.recenter_cartesian_impedance()
        elif action == "update":
            res = ctx.bridge.update_cartesian_impedance(cfg, recenter=bool(params.get("recenter", False)))
        else:
            home_move = None
            if move_to_home:
                if ctx.bridge.get_safety_status().active_mode == ControlMode.CARTESIAN_IMPEDANCE:
                    ctx.bridge.set_cartesian_impedance(False)
                home_move = ctx.bridge.move_to_home_smooth(
                    holder="force_cartesian_impedance_home",
                    max_speed_rad_s=0.30,
                    cancel_event=ctx.cancel_event,
                )
                if not home_move.get("ok"):
                    return PluginResult(
                        ok=False,
                        summary=f"Move to HOME failed before Cartesian impedance: {home_move.get('error')}",
                        data={"home_move": home_move},
                        error=str(home_move.get("error") or "home_move_failed"),
                    )
            res = {**ctx.bridge.set_cartesian_impedance(True, config=cfg or None, holder="force_cartesian_impedance"), "home_move": home_move}
    except Exception as exc:
        return PluginResult(ok=False, summary=f"Cartesian impedance '{action}' failed: {exc}", error=str(exc))

    active = bool(res.get("active", False))
    submode = str((res.get("config") or {}).get("submode", cfg.get("submode", "impedance")))
    preset = str((res.get("config") or {}).get("preset", cfg.get("preset", "bouncy_qq")))
    return PluginResult(
        ok=bool(res.get("ok", True)),
        summary=f"Cartesian impedance {action} ({'ACTIVE' if active else 'IDLE'}, submode={submode}, preset={preset})",
        data=res,
    )


def register_plugins(registry: PluginRegistry) -> list[str]:
    specs = [
        (
            PluginManifest(
                id="force.compliant_place",
                version="0.1.0",
                domain="control",
                archetype=PluginArchetype.CONTROL_MODE,
                description="GMO-OSC compliant contact-sensing placement that stops gently upon tabletop contact.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["place_pos_m", "stiffness_z", "down_force_n", "contact_torque_nm"],
                outputs=["contact_detected", "steps"],
                risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                requires_lease=True,
            ),
            force_compliant_place,
        ),
        (
            PluginManifest(
                id="force.collision_reflex_move",
                version="0.1.0",
                domain="control",
                archetype=PluginArchetype.CONTROL_MODE,
                description="Operational-space motion with GMO collision detection and compliant retract reflex.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["goal_pos_m", "collision_torque_nm"],
                outputs=["contact_detected", "steps"],
                risk_tier=RiskTier.L2_REAL_MOTION,
                requires_lease=True,
            ),
            force_collision_reflex_move,
        ),
        (
            PluginManifest(
                id="force.constant_force_wipe",
                version="0.1.0",
                domain="control",
                archetype=PluginArchetype.CONTROL_MODE,
                description="Hybrid OSC sinusoidal raster surface wiping with regulated normal contact force.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["center_m", "half_extent_x_m", "half_extent_y_m", "normal_force_n", "cycles"],
                outputs=["steps"],
                risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                requires_lease=True,
            ),
            force_constant_force_wipe,
        ),
        (
            PluginManifest(
                id="force.cbf_filter_toggle",
                version="0.1.0",
                domain="control",
                archetype=PluginArchetype.MIDDLEWARE_FILTER,
                description="Enable/disable and tune L0 100 Hz CBF-QP obstacle avoidance velocity barrier filter.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["enabled", "margin_m", "alpha"],
                outputs=["cbf_enabled", "margin_m", "alpha"],
                risk_tier=RiskTier.L1_SIM_OR_FILTER,
            ),
            force_cbf_filter_toggle,
        ),
        (
            PluginManifest(
                id="force.cartesian_impedance",
                version="0.1.0",
                domain="control",
                archetype=PluginArchetype.CONTROL_MODE,
                description="6-DoF Cartesian impedance ('QQ弹弹') and damped gravity compensation hands-on compliance mode.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=[
                    "action",
                    "move_to_home",
                    "submode",
                    "preset",
                    "k_pos_xyz",
                    "k_rot_rpy",
                    "d_pos_xyz",
                    "d_rot_rpy",
                    "use_damping_ratio",
                    "damping_ratio",
                    "null_kp",
                    "null_kd",
                    "joint_kd_scale",
                    "coriolis_scale",
                    "fric_assist_scale",
                    "recenter",
                ],
                outputs=["active", "config", "telemetry"],
                risk_tier=RiskTier.L2_REAL_MOTION,
                requires_lease=True,
            ),
            force_cartesian_impedance,
        ),
    ]
    ids: list[str] = []
    for manifest, fn in specs:
        registry.register(CallablePlugin(manifest, fn))
        ids.append(manifest.id)
    return ids
