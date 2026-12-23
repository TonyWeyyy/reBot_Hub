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


def _resample_tcp_path(
    start_pos: np.ndarray,
    waypoints: list[tuple[float, float, float]],
    *,
    speed_m_s: float = 0.08,
    dt_s: float = 0.02,
    min_steps_per_seg: int = 12,
    max_total_steps: int = 420,
    fast_mock: bool = False,
) -> list[tuple[float, float, float]]:
    """Resample piecewise TCP waypoints into a smooth 50 Hz cubic-eased path."""
    if not waypoints:
        return []
    pts = [np.asarray(start_pos, dtype=np.float64)] + [np.asarray(w, dtype=np.float64) for w in waypoints]
    if fast_mock:
        out: list[tuple[float, float, float]] = []
        for w in waypoints:
            out.append((round(float(w[0]), 4), round(float(w[1]), 4), round(float(w[2]), 4)))
        return out[:max_total_steps]

    spd = max(0.02, min(0.25, float(speed_m_s)))
    out_pts: list[tuple[float, float, float]] = []
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        dist = float(np.linalg.norm(b - a))
        if dist < 1e-4:
            continue
        seg_steps = max(min_steps_per_seg, int(math.ceil((dist / spd) / max(dt_s, 1e-3))))
        for k in range(1, seg_steps + 1):
            u = k / float(seg_steps)
            s = u * u * (3.0 - 2.0 * u)
            p = (1.0 - s) * a + s * b
            out_pts.append((round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)))
            if len(out_pts) >= max_total_steps:
                return out_pts
    if not out_pts:
        w = waypoints[-1]
        return [(round(float(w[0]), 4), round(float(w[1]), 4), round(float(w[2]), 4))]
    return out_pts


def _build_shadow_joint_traj(
    ctx: PluginExecutionContext,
    q_seed: list[float],
    tcp_targets: list[tuple[float, float, float]],
) -> list[list[float]]:
    """Solve real Pinocchio IK knots along tcp_targets so 3D Digital Twin previews actual arm motion."""
    if not tcp_targets:
        return [list(q_seed)]
    try:
        from rebot_grasp_plugins import ChainedPinocchioIK

        ik = ChainedPinocchioIK(ctx.profile)
        st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
        hold_quat = tuple(st.tcp_quat_wxyz) if st.tcp_quat_wxyz else None
        # Subsample up to 14 knots for fast IK solving, then linearly interpolate in joint space
        n = len(tcp_targets)
        k_count = min(n, 14)
        idxs = sorted({int(round(i * (n - 1) / max(1, k_count - 1))) for i in range(k_count)})
        q_cur = np.asarray(q_seed, dtype=np.float64)
        q_knots: list[list[float]] = [q_cur.tolist()]
        for idx in idxs:
            pos = tcp_targets[idx]
            ok_ik, q_sol, _ = ik.solve(pos, hold_quat, q_seed=q_cur, pos_tol_m=0.025, rot_tol_rad=0.45)
            if ok_ik and q_sol is not None:
                q_cur = np.asarray(q_sol, dtype=np.float64)
            q_knots.append([round(float(v), 5) for v in q_cur])
        # Interpolate smoothly to ~40 shadow frames
        dense: list[list[float]] = []
        steps_seg = max(2, int(round(40 / max(1, len(q_knots) - 1))))
        for i in range(len(q_knots) - 1):
            a = np.asarray(q_knots[i], dtype=np.float64)
            b = np.asarray(q_knots[i + 1], dtype=np.float64)
            for s_i in range(1, steps_seg + 1):
                u = s_i / float(steps_seg)
                q_i = (1.0 - u) * a + u * b
                dense.append([round(float(v), 5) for v in q_i])
        return dense or [list(q_seed)]
    except Exception:
        return [list(q_seed) for _ in tcp_targets[:24]]


def _stream_osc_path(
    ctx: PluginExecutionContext,
    tcp_targets: list[tuple[float, float, float]],
    *,
    stiffness_xyz: tuple[float, float, float],
    force_ff_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    contact_stop_torque_nm: float | None = None,
    holder: str = "force_osc",
    dt_s: float = 0.02,
    settle_s: float = 0.30,
    dry_run: bool = False,
    label: str = "",
) -> dict[str, Any]:
    """Stream operational-space impedance targets to L0 ControlMode.GMO_OSC with telemetry & shadow IK."""
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    tcp_list = [[float(p[0]), float(p[1]), float(p[2])] for p in tcp_targets]
    if dry_run:
        shadow_q = _build_shadow_joint_traj(ctx, list(st.q_act_rad), tcp_targets)
        ctx.belief.set_shadow_trajectory(shadow_q, tcp_list)
        return {
            "ok": True,
            "steps": len(tcp_targets),
            "duration_s": round(len(tcp_targets) * dt_s, 2),
            "contact_detected": False,
            "peak_ext_torque_nm": 0.0,
            "contact_pos_m": None,
            "contact_torque_nm": 0.0,
            "dry_run": True,
            "shadow_q": shadow_q,
        }

    is_fast_mock = getattr(ctx.bridge, "backend_name", "") == "mock"
    t_start = time.monotonic()
    lease = ctx.bridge.acquire_motion_lease(holder, ControlMode.GMO_OSC)
    contact_detected = False
    contact_pos_m: list[float] | None = None
    contact_torque_nm = 0.0
    peak_ext = 0.0
    executed = 0
    aborted_reason = ""
    try:
        total = max(1, len(tcp_targets))
        for idx, pos in enumerate(tcp_targets, start=1):
            if ctx.cancel_event.is_set():
                aborted_reason = "cancelled"
                break
            safety = ctx.belief.safety
            if safety.estop_latched or safety.m6_fault_latched:
                aborted_reason = f"safety_latched(estop={safety.estop_latched},m6={safety.m6_fault_latched})"
                break
            cur_st = ctx.bridge.read_joint_state() or st
            ext_norm = float(np.linalg.norm(cur_st.tau_ext_gmo_nm))
            if ext_norm > peak_ext:
                peak_ext = ext_norm
            if contact_stop_torque_nm is not None and ext_norm >= contact_stop_torque_nm:
                contact_detected = True
                contact_pos_m = [round(float(v), 4) for v in cur_st.tcp_pos_m]
                contact_torque_nm = round(ext_norm, 3)
                ctx.log_fn(
                    "warn",
                    f"[{label or holder}] 感知外力 contact={ext_norm:.2f}Nm >= {contact_stop_torque_nm:.2f}Nm，"
                    f"停靠于 {[round(float(v), 3) for v in cur_st.tcp_pos_m]}",
                )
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
                cbf_enabled=bool(getattr(ctx.belief, "cbf_enabled", True)),
                tactile_guard_enabled=True,
                armed=True,
            )
            ctx.bridge.send_rt_command(cmd)
            executed += 1
            if not is_fast_mock and label and (idx == 1 or idx == total or idx % max(1, total // 3) == 0):
                ctx.log_fn(
                    "info",
                    f"[{label}] 进度 {idx}/{total} · 外力={ext_norm:.2f}Nm · 峰值={peak_ext:.2f}Nm",
                )
            time.sleep(0.002 if is_fast_mock else dt_s)

        # Hold final target briefly so the real/MuJoCo arm converges before releasing lease
        if not aborted_reason and not contact_detected and tcp_targets and not is_fast_mock and settle_s > 0.0:
            end_pos = tcp_targets[-1]
            hold_ticks = max(1, int(round(settle_s / max(dt_s, 1e-3))))
            for _ in range(hold_ticks):
                if ctx.cancel_event.is_set():
                    aborted_reason = "cancelled"
                    break
                cur_st = ctx.bridge.read_joint_state() or st
                ext_norm = float(np.linalg.norm(cur_st.tau_ext_gmo_nm))
                if ext_norm > peak_ext:
                    peak_ext = ext_norm
                if contact_stop_torque_nm is not None and ext_norm >= contact_stop_torque_nm:
                    contact_detected = True
                    contact_pos_m = [round(float(v), 4) for v in cur_st.tcp_pos_m]
                    contact_torque_nm = round(ext_norm, 3)
                    break
                ctx.bridge.send_rt_command(
                    RTCommandPacket(
                        robot_id=ctx.bridge.robot_id,
                        lease_id=lease.lease_id,
                        mode=ControlMode.GMO_OSC,
                        q_des_rad=list(cur_st.q_act_rad),
                        tcp_pos_des_m=(float(end_pos[0]), float(end_pos[1]), float(end_pos[2])),
                        osc_stiffness_xyz=stiffness_xyz,
                        osc_force_des_n=force_ff_xyz,
                        gripper_deg=float(cur_st.gripper_deg),
                        max_speed_rad_s=0.35,
                        armed=True,
                    )
                )
                time.sleep(dt_s)

        ok = not bool(aborted_reason)
        return {
            "ok": ok,
            "steps": executed,
            "duration_s": round(time.monotonic() - t_start, 2),
            "contact_detected": contact_detected,
            "contact_pos_m": contact_pos_m,
            "contact_torque_nm": contact_torque_nm,
            "peak_ext_torque_nm": round(peak_ext, 3),
            "dry_run": False,
            **({"error": aborted_reason} if aborted_reason else {}),
        }
    finally:
        ctx.bridge.release_motion_lease(lease.lease_id)


def force_compliant_place(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Descend under compliant Z-axis GMO-OSC impedance until table contact is sensed, then open gripper & retreat."""
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    cur = np.asarray(st.tcp_pos_m, dtype=np.float64)
    ws_cfg = ctx.skill_config_store.snapshot().get("place_spot", {}) if getattr(ctx, "skill_config_store", None) else {}
    use_current_xy = bool(params.get("use_current_xy", ws_cfg.get("use_current_xy", True))) and params.get("place_pos_m") is None
    if params.get("place_pos_m") is not None:
        target = np.asarray(params["place_pos_m"], dtype=np.float64)
    elif use_current_xy:
        target_z = float(params.get("target_z_m", ws_cfg.get("pos_m", [0.26, 0.0, 0.04])[2]))
        target = np.array([max(0.14, float(cur[0])), float(cur[1]), max(0.025, target_z)], dtype=np.float64)
    else:
        target = np.asarray(ws_cfg.get("pos_m", [0.26, 0.0, 0.04]), dtype=np.float64)

    stiff_z = float(params.get("stiffness_z", ws_cfg.get("stiffness_z", 80.0)))
    contact_nm = float(params.get("contact_torque_nm", ws_cfg.get("contact_torque_nm", 2.2)))
    down_force_n = float(params.get("down_force_n", ws_cfg.get("down_force_n", 1.4)))
    is_fast_mock = getattr(ctx.bridge, "backend_name", "") == "mock"
    path = _resample_tcp_path(
        cur,
        [(float(target[0]), float(target[1]), float(target[2]))],
        speed_m_s=float(params.get("speed_m_s", 0.035)),
        min_steps_per_seg=25,
        fast_mock=is_fast_mock,
    )

    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
    res = _stream_osc_path(
        ctx,
        path,
        stiffness_xyz=(180.0, 180.0, stiff_z),
        force_ff_xyz=(0.0, 0.0, -down_force_n),
        contact_stop_torque_nm=contact_nm,
        holder="force_compliant_place",
        settle_s=0.25,
        dry_run=dry_run,
        label="柔顺轻放",
    )
    if not dry_run and res.get("ok"):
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
        retreat_path = _resample_tcp_path(
            p_now,
            [(float(p_now[0]), float(p_now[1]), float(p_now[2] + 0.06))],
            speed_m_s=0.06,
            min_steps_per_seg=12,
            fast_mock=is_fast_mock,
        )
        _stream_osc_path(
            ctx,
            retreat_path,
            stiffness_xyz=(180.0, 180.0, 180.0),
            holder="force_compliant_retreat",
            settle_s=0.15,
            dry_run=False,
            label="轻放抬升",
        )
        ctx.belief.set_held_object(None)

    contact_z_txt = (
        f" · 触桌高度 Z={res['contact_pos_m'][2]*100:.1f}cm ({res['contact_torque_nm']:.2f}Nm)"
        if res.get("contact_detected") and res.get("contact_pos_m")
        else ""
    )
    return PluginResult(
        ok=bool(res.get("ok", False)),
        summary=(
            f"GMO-OSC 柔顺轻放{'影子预演完成' if dry_run else '执行完成'} "
            f"(Z刚度={stiff_z:.0f} N/m, 接触触发={res.get('contact_detected')}, 峰值外力={res.get('peak_ext_torque_nm', 0):.2f}Nm{contact_z_txt})"
        ),
        data={"target_pos_m": [round(float(v), 4) for v in target.tolist()], "use_current_xy": use_current_xy, **res},
        shadow_trajectory=res.get("shadow_q", []),
        shadow_tcp_path=[[p[0], p[1], p[2]] for p in path],
    )


def force_collision_reflex_move(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Track single or multi-waypoint Cartesian path with GMO collision reflex & retract."""
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    cur = np.asarray(st.tcp_pos_m, dtype=np.float64)
    ws_snap = ctx.skill_config_store.snapshot() if getattr(ctx, "skill_config_store", None) else {}
    collision_nm = float(params.get("collision_torque_nm", ws_snap.get("patrol_collision_torque_nm", 2.8)))
    is_fast_mock = getattr(ctx.bridge, "backend_name", "") == "mock"
    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN

    waypoints_raw = params.get("waypoints_m")
    if bool(params.get("use_saved_waypoints", False)) and ws_snap.get("patrol_waypoints"):
        targets = [tuple(float(v) for v in wp["pos_m"][:3]) for wp in ws_snap["patrol_waypoints"]]
    elif isinstance(waypoints_raw, list) and waypoints_raw:
        targets = [tuple(float(v) for v in wp[:3]) for wp in waypoints_raw]
    else:
        goal = params.get("goal_pos_m", [0.25, 0.0, 0.24])
        targets = [(float(goal[0]), float(goal[1]), float(goal[2]))]

    full_path: list[tuple[float, float, float]] = []
    all_shadow_q: list[list[float]] = []
    rebound_events: list[dict[str, Any]] = []
    peak_ext = 0.0
    visited = 0
    total_dur = 0.0
    cur_pos = cur.copy()
    last_ok = True
    last_err = ""

    for idx, tgt in enumerate(targets, start=1):
        seg = _resample_tcp_path(
            cur_pos,
            [tgt],
            speed_m_s=float(params.get("speed_m_s", 0.08)),
            min_steps_per_seg=22,
            fast_mock=is_fast_mock,
        )
        full_path.extend(seg)
        res = _stream_osc_path(
            ctx,
            seg,
            stiffness_xyz=(150.0, 150.0, 150.0),
            contact_stop_torque_nm=collision_nm,
            holder="force_collision_reflex",
            settle_s=0.30,
            dry_run=dry_run,
            label=f"柔顺巡检 {idx}/{len(targets)}",
        )
        total_dur += float(res.get("duration_s", 0.0))
        peak_ext = max(peak_ext, float(res.get("peak_ext_torque_nm", 0.0)))
        if res.get("shadow_q"):
            all_shadow_q.extend(res["shadow_q"])
        if not res.get("ok"):
            last_ok = False
            last_err = str(res.get("error") or "")
            break
        visited += 1
        if not dry_run and res.get("contact_detected"):
            st_hit = ctx.bridge.read_joint_state() or st
            p_hit = np.asarray(st_hit.tcp_pos_m, dtype=np.float64)
            back = cur_pos - np.asarray(tgt, dtype=np.float64)
            bn = float(np.linalg.norm(back))
            back_dir = (back / bn) if bn > 1e-4 else np.array([0.0, 0.0, 1.0])
            p_safe = p_hit + 0.045 * back_dir + np.array([0.0, 0.0, 0.025])
            retract_seg = _resample_tcp_path(
                p_hit,
                [(float(p_safe[0]), float(p_safe[1]), float(p_safe[2]))],
                speed_m_s=0.10,
                min_steps_per_seg=10,
                fast_mock=is_fast_mock,
            )
            _stream_osc_path(
                ctx,
                retract_seg,
                stiffness_xyz=(120.0, 120.0, 120.0),
                holder="force_collision_retract",
                settle_s=0.20,
                dry_run=False,
                label="碰撞回弹退让",
            )
            rebound_events.append(
                {
                    "waypoint_idx": idx,
                    "impact_pos_m": res.get("contact_pos_m") or [round(float(v), 4) for v in p_hit],
                    "impact_torque_nm": res.get("contact_torque_nm", peak_ext),
                    "retracted_to_m": [round(float(v), 4) for v in p_safe],
                }
            )
            cur_pos = p_safe
            break
        cur_pos = np.asarray(tgt, dtype=np.float64)

    retracted = len(rebound_events) > 0
    return PluginResult(
        ok=last_ok,
        summary=(
            f"防碰撞柔顺巡检{'影子预演完成' if dry_run else '执行完成'} "
            f"(视点 {visited}/{len(targets)}, 阈值={collision_nm:.1f}Nm, 峰值外力={peak_ext:.2f}Nm, "
            f"{'已触发碰撞回弹！' if retracted else '全程无碰撞'})"
        ),
        data={
            "goal_pos_m": list(targets[-1]),
            "waypoints_visited": visited,
            "waypoints_total": len(targets),
            "collision_torque_nm": collision_nm,
            "contact_detected": retracted,
            "retracted": retracted,
            "rebound_events": rebound_events,
            "peak_ext_torque_nm": round(peak_ext, 3),
            "duration_s": round(total_dur, 2),
            "dry_run": dry_run,
        },
        shadow_trajectory=all_shadow_q,
        shadow_tcp_path=[[p[0], p[1], p[2]] for p in full_path],
        error=last_err,
    )


def force_constant_force_wipe(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Execute smooth lead-in + sinusoidal raster wiping stroke with normal force regulation + lift-off."""
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    cur = np.asarray(st.tcp_pos_m, dtype=np.float64)
    wp_cfg = ctx.skill_config_store.snapshot().get("wipe_patch", {}) if getattr(ctx, "skill_config_store", None) else {}
    center = np.asarray(params.get("center_m", wp_cfg.get("center_m", [0.26, 0.0, 0.055])), dtype=np.float64)
    ax = float(np.clip(params.get("half_extent_x_m", wp_cfg.get("half_extent_x_m", 0.04)), 0.015, 0.09))
    ay = float(np.clip(params.get("half_extent_y_m", wp_cfg.get("half_extent_y_m", 0.07)), 0.02, 0.14))
    normal_force_n = float(np.clip(params.get("normal_force_n", wp_cfg.get("normal_force_n", 3.5)), 1.0, 8.0))
    cycles = max(1, min(5, int(params.get("cycles", wp_cfg.get("cycles", 2)))))
    is_fast_mock = getattr(ctx.bridge, "backend_name", "") == "mock"
    steps_per_cycle = 8 if is_fast_mock else int(params.get("steps_per_cycle", 75))

    wipe_pts: list[tuple[float, float, float]] = []
    total = cycles * steps_per_cycle
    for k in range(total):
        u = k / max(1, total - 1)
        x = center[0] + ax * math.sin(2.0 * math.pi * cycles * u)
        y = center[1] + ay * (2.0 * u - 1.0)
        z = center[2]
        wipe_pts.append((round(float(x), 4), round(float(y), 4), round(float(z), 4)))

    start_pt = np.asarray(wipe_pts[0], dtype=np.float64)
    end_pt = np.asarray(wipe_pts[-1], dtype=np.float64)
    hover_start = (float(start_pt[0]), float(start_pt[1]), float(max(cur[2], start_pt[2] + 0.06)))
    hover_end = (float(end_pt[0]), float(end_pt[1]), float(end_pt[2] + 0.06))
    lead_in = _resample_tcp_path(
        cur,
        [hover_start, (float(start_pt[0]), float(start_pt[1]), float(start_pt[2]))],
        speed_m_s=0.07,
        min_steps_per_seg=14,
        fast_mock=is_fast_mock,
    )
    lift_out = _resample_tcp_path(
        end_pt,
        [hover_end],
        speed_m_s=0.07,
        min_steps_per_seg=12,
        fast_mock=is_fast_mock,
    )
    path = lead_in + wipe_pts + lift_out

    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
    res = _stream_osc_path(
        ctx,
        path,
        stiffness_xyz=(200.0, 200.0, 42.0),
        force_ff_xyz=(0.0, 0.0, -normal_force_n),
        holder="force_wipe",
        settle_s=0.25,
        dry_run=dry_run,
        label="桌面恒力擦拭",
    )
    return PluginResult(
        ok=bool(res.get("ok", False)),
        summary=(
            f"GMO-OSC 桌面恒力擦拭{'影子预演完成' if dry_run else '执行完成'} "
            f"(法向力={normal_force_n:.1f}N, 往复={cycles}圈, 峰值外力={res.get('peak_ext_torque_nm', 0):.2f}Nm)"
        ),
        data={
            "center_m": [round(float(v), 4) for v in center.tolist()],
            "half_extent_x_m": ax,
            "half_extent_y_m": ay,
            "normal_force_n": normal_force_n,
            "cycles": cycles,
            "cycles_completed": cycles if res.get("ok") else 0,
            **res,
        },
        shadow_trajectory=res.get("shadow_q", []),
        shadow_tcp_path=[[p[0], p[1], p[2]] for p in path],
    )


def force_compliant_handover(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Safely present held object to human, wait for tug/tactile/manual confirm, release gently & retreat.

    CRITICAL SAFETY: On timeout without human confirmation or pull trigger, NEVER drop the object!
    """
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    cur = np.asarray(st.tcp_pos_m, dtype=np.float64)
    ho_cfg = ctx.skill_config_store.snapshot().get("handover_pose", {}) if getattr(ctx, "skill_config_store", None) else {}
    target_pos = np.asarray(params.get("handover_pos_m", ho_cfg.get("pos_m", [0.32, 0.0, 0.28])), dtype=np.float64)
    pull_torque_nm = float(params.get("pull_torque_nm", ho_cfg.get("pull_torque_nm", 1.5)))
    collision_nm = float(params.get("collision_torque_nm", ho_cfg.get("collision_torque_nm", 2.6)))
    wait_timeout_s = float(np.clip(params.get("wait_timeout_s", ho_cfg.get("wait_timeout_s", 15.0)), 0.1, 60.0))
    release_clear_s = float(np.clip(params.get("release_clear_s", 1.0), 0.0, 3.0))
    retreat_after = bool(params.get("retreat_after", True))
    is_fast_mock = getattr(ctx.bridge, "backend_name", "") == "mock"
    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN

    if bool(params.get("require_held", False)) and not dry_run and not ctx.belief.held_object:
        return PluginResult(
            ok=False,
            summary="当前夹爪未持有物体：请先抓取物体或选择「先抓再递」模式。",
            error="no_held_object",
        )

    path = _resample_tcp_path(
        cur,
        [(float(target_pos[0]), float(target_pos[1]), float(target_pos[2]))],
        speed_m_s=float(params.get("speed_m_s", 0.09)),
        min_steps_per_seg=20,
        fast_mock=is_fast_mock,
    )

    if dry_run:
        shadow_q = _build_shadow_joint_traj(ctx, list(st.q_act_rad), path)
        ctx.belief.set_shadow_trajectory(shadow_q, [[p[0], p[1], p[2]] for p in path])
        return PluginResult(
            ok=True,
            summary=(
                f"人机柔顺递物影子预演完成：伸至 {[round(float(v), 3) for v in target_pos]}m 后将进入柔顺等待，"
                f"检测人手轻拉 ≥{pull_torque_nm:.1f}Nm 或点击「已接住·松爪」后释放（超时 {wait_timeout_s:.0f}s 不松手防摔落）。"
            ),
            data={
                "dry_run": True,
                "handover_pos_m": [round(float(v), 4) for v in target_pos],
                "pull_torque_nm": pull_torque_nm,
                "wait_timeout_s": wait_timeout_s,
                "released": False,
                "holding_safe": True,
            },
            shadow_trajectory=shadow_q,
            shadow_tcp_path=[[p[0], p[1], p[2]] for p in path],
        )

    # Clear stale manual confirm flag before moving
    rel_evt = getattr(ctx, "handover_release_event", None)
    if rel_evt is not None:
        rel_evt.clear()

    # Step 1: Collision-protected approach to handover pose
    move_res = _stream_osc_path(
        ctx,
        path,
        stiffness_xyz=(150.0, 150.0, 150.0),
        contact_stop_torque_nm=collision_nm,
        holder="force_handover_approach",
        settle_s=0.25,
        dry_run=False,
        label="柔顺递物伸出",
    )
    if not move_res.get("ok"):
        return PluginResult(
            ok=False,
            summary=f"递物前伸中止（{move_res.get('error')}），夹爪仍安全夹持物体。",
            error=str(move_res.get("error") or "handover_move_failed"),
            data={"released": False, "holding_safe": True, **move_res},
        )
    if move_res.get("contact_detected"):
        return PluginResult(
            ok=False,
            summary=f"递物途中检测到碰撞（{move_res.get('contact_torque_nm', 0):.2f}Nm），已中止前伸且未松爪防摔落。",
            error="handover_collision_aborted",
            data={"released": False, "holding_safe": True, **move_res},
        )

    # Step 2: WAIT_HUMAN_PULL compliant hold (NEVER drop on timeout!)
    lease = ctx.bridge.acquire_motion_lease("force_handover_wait", ControlMode.GMO_OSC)
    hold_pos = (float(target_pos[0]), float(target_pos[1]), float(target_pos[2]))
    # Send a couple of settling hold ticks BEFORE baselining GMO/tactile so mode-switch transients never trigger a false drop.
    for _ in range(3 if is_fast_mock else 5):
        s_init = ctx.bridge.read_joint_state() or st
        ctx.bridge.send_rt_command(
            RTCommandPacket(
                robot_id=ctx.bridge.robot_id,
                lease_id=lease.lease_id,
                mode=ControlMode.GMO_OSC,
                q_des_rad=list(s_init.q_act_rad),
                tcp_pos_des_m=hold_pos,
                osc_stiffness_xyz=(110.0, 110.0, 110.0),
                osc_force_des_n=(0.0, 0.0, 0.0),
                gripper_deg=float(s_init.gripper_deg),
                max_speed_rad_s=0.30,
                armed=True,
                cbf_enabled=bool(params.get("cbf_enabled", True)),
                tactile_guard_enabled=bool(params.get("tactile_guard", True)),
            )
        )
        time.sleep(0.015 if is_fast_mock else 0.025)
    st0 = ctx.bridge.read_joint_state() or st
    tau0 = np.asarray(st0.tau_ext_gmo_nm, dtype=np.float64)
    tac0 = ctx.bridge.read_tactile() or ctx.belief.tactile
    tac_base = float(tac0.total_force_adc) if (tac0 is not None and getattr(tac0, "sensor_ok", False)) else 0.0
    ctx.log_fn(
        "info",
        f"[人机递物] 已就位等待接取（轻拉 ≥{pull_torque_nm:.1f}Nm / 触觉突变 / 点击「已接住·松爪」，超时 {wait_timeout_s:.0f}s 保持夹持）",
    )
    triggered = False
    trigger_source = "timeout_hold"
    peak_delta_nm = 0.0
    gmo_hits = 0
    tac_hits = 0
    dt_wait = 0.01 if is_fast_mock else 0.03
    eff_timeout = wait_timeout_s
    deadline = time.monotonic() + eff_timeout
    try:
        setattr(ctx.belief, "handover_waiting", True)
        while time.monotonic() < deadline:
            if ctx.cancel_event.is_set():
                return PluginResult(
                    ok=False,
                    summary="已取消递物等待，夹爪保持夹持物体不松开。",
                    error="cancelled",
                    data={"released": False, "holding_safe": True, "trigger_source": "cancelled"},
                )
            sf = ctx.belief.safety
            if sf.estop_latched or sf.m6_fault_latched:
                return PluginResult(
                    ok=False,
                    summary="安全急停/M6 保护已锁存，停止递物等待。",
                    error="safety_latched",
                    data={"released": False, "holding_safe": True},
                )
            if rel_evt is not None and rel_evt.is_set():
                triggered = True
                trigger_source = "manual_confirm"
                rel_evt.clear()
                break
            cur_st = ctx.bridge.read_joint_state() or st0
            dq_max = float(np.max(np.abs(np.asarray(cur_st.dq_act_rad_s, dtype=np.float64)))) if getattr(cur_st, "dq_act_rad_s", None) else 0.0
            tau_cur = np.asarray(cur_st.tau_ext_gmo_nm, dtype=np.float64)
            delta_nm = float(np.linalg.norm(tau_cur - tau0))
            if delta_nm > peak_delta_nm:
                peak_delta_nm = delta_nm
            # Ignore residual arm settling torque when arm is still moving fast; gently adapt baseline when torque decays downward.
            if dq_max > 0.15:
                gmo_hits = 0
                tau0 = 0.7 * tau0 + 0.3 * tau_cur
            elif float(np.linalg.norm(tau_cur)) < float(np.linalg.norm(tau0)):
                gmo_hits = 0
                tau0 = 0.6 * tau0 + 0.4 * tau_cur
            else:
                gmo_hits = gmo_hits + 1 if delta_nm >= pull_torque_nm else 0
            if gmo_hits >= 4:
                triggered = True
                trigger_source = "gmo_human_pull"
                break

            tac_now = ctx.bridge.read_tactile()
            if tac_now is not None and getattr(tac_now, "sensor_ok", False) and tac_base >= 120.0:
                df_tac = abs(float(tac_now.total_force_adc) - tac_base)
                tac_hits = tac_hits + 1 if df_tac >= max(80.0, 0.35 * tac_base) else 0
                if tac_hits >= 3:
                    triggered = True
                    trigger_source = "tactile_unload"
                    break

            ctx.bridge.send_rt_command(
                RTCommandPacket(
                    robot_id=ctx.bridge.robot_id,
                    lease_id=lease.lease_id,
                    mode=ControlMode.GMO_OSC,
                    q_des_rad=list(cur_st.q_act_rad),
                    tcp_pos_des_m=hold_pos,
                    osc_stiffness_xyz=(110.0, 110.0, 110.0),
                    osc_force_des_n=(0.0, 0.0, 0.0),
                    gripper_deg=float(cur_st.gripper_deg),
                    max_speed_rad_s=0.30,
                    cbf_enabled=True,
                    tactile_guard_enabled=True,
                    armed=True,
                )
            )
            time.sleep(dt_wait)
    finally:
        setattr(ctx.belief, "handover_waiting", False)
        ctx.bridge.release_motion_lease(lease.lease_id)

    if not triggered:
        ctx.log_fn("warn", f"[人机递物] 等待 {eff_timeout:.1f}s 未检测到接取信号，已保持夹持防摔落。")
        return PluginResult(
            ok=True,
            summary=f"等待 {eff_timeout:.1f}s 未检测到接取，已原地保持夹持不松爪（防摔落保护）。",
            data={
                "handover_pos_m": [round(float(v), 4) for v in target_pos],
                "released": False,
                "timed_out": True,
                "holding_safe": True,
                "trigger_source": "timeout_hold",
                "peak_pull_delta_nm": round(peak_delta_nm, 3),
            },
        )

    # Step 3: MUST release L0 gripper force-hold BEFORE opening jaws, then gentle open + retreat
    if hasattr(ctx.bridge, "gripper_force_release"):
        try:
            ctx.bridge.gripper_force_release()
        except Exception:
            pass
    ee = ctx.profile.primary_robot().end_effector
    st_rel = ctx.bridge.read_joint_state() or st0
    ctx.bridge.stream_joint_trajectory(
        [list(st_rel.q_act_rad)] * 4,
        gripper_deg=ee.open_deg,
        holder="force_handover_release",
        mode=ControlMode.TRAJ_TRACK,
        max_speed_rad_s=0.30,
        dt_s=0.015,
        dry_run=False,
        cancel_event=ctx.cancel_event,
    )
    ctx.belief.set_held_object(None)
    if not is_fast_mock and release_clear_s > 0.0:
        time.sleep(release_clear_s)
    if retreat_after:
        obs_q = ctx.profile.primary_robot().home_joints_rad
        if getattr(ctx, "vision_config_store", None) is not None:
            try:
                saved_obs = ctx.vision_config_store.snapshot().get("observation_pose_rad")
                if isinstance(saved_obs, list) and len(saved_obs) == 6:
                    obs_q = saved_obs
            except Exception:
                pass
        ctx.bridge.stream_joint_trajectory(
            [list(obs_q)],
            gripper_deg=ee.open_deg,
            holder="force_handover_retreat",
            mode=ControlMode.TRAJ_TRACK,
            max_speed_rad_s=0.35,
            dt_s=0.02,
            dry_run=False,
            cancel_event=ctx.cancel_event,
        )
    trig_label = {
        "manual_confirm": "手动确认已接住",
        "gmo_human_pull": f"GMO 人手轻拉触发 ({peak_delta_nm:.2f}Nm)",
        "tactile_unload": "SEN0705 触觉卸荷触发",
    }.get(trigger_source, trigger_source)
    return PluginResult(
        ok=True,
        summary=f"人机柔顺递物已完成（触发源：{trig_label}），已柔和松爪并{'退回准备位' if retreat_after else '停留在当前位'}。",
        data={
            "handover_pos_m": [round(float(v), 4) for v in target_pos],
            "released": True,
            "timed_out": False,
            "holding_safe": True,
            "trigger_source": trigger_source,
            "peak_pull_delta_nm": round(peak_delta_nm, 3),
        },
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
                version="0.2.0",
                domain="control",
                archetype=PluginArchetype.CONTROL_MODE,
                description="GMO-OSC compliant contact-sensing placement that stops gently upon tabletop contact, opens jaw, and retreats.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["use_current_xy", "place_pos_m", "target_z_m", "stiffness_z", "down_force_n", "contact_torque_nm", "speed_m_s"],
                outputs=["contact_detected", "contact_pos_m", "contact_torque_nm", "peak_ext_torque_nm", "steps"],
                risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                requires_lease=True,
            ),
            force_compliant_place,
        ),
        (
            PluginManifest(
                id="force.collision_reflex_move",
                version="0.2.0",
                domain="control",
                archetype=PluginArchetype.CONTROL_MODE,
                description="Operational-space single/multi-waypoint patrol with GMO collision detection and compliant retract reflex.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["goal_pos_m", "waypoints_m", "use_saved_waypoints", "collision_torque_nm", "speed_m_s"],
                outputs=["contact_detected", "retracted", "rebound_events", "peak_ext_torque_nm", "waypoints_visited"],
                risk_tier=RiskTier.L2_REAL_MOTION,
                requires_lease=True,
            ),
            force_collision_reflex_move,
        ),
        (
            PluginManifest(
                id="force.constant_force_wipe",
                version="0.2.0",
                domain="control",
                archetype=PluginArchetype.CONTROL_MODE,
                description="Hybrid OSC sinusoidal raster surface wiping with smooth lead-in, regulated normal contact force, and lift-off.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["center_m", "half_extent_x_m", "half_extent_y_m", "normal_force_n", "cycles"],
                outputs=["cycles_completed", "peak_ext_torque_nm", "duration_s", "steps"],
                risk_tier=RiskTier.L3_CONTACT_OR_CALIB,
                requires_lease=True,
            ),
            force_constant_force_wipe,
        ),
        (
            PluginManifest(
                id="force.compliant_handover",
                version="0.1.0",
                domain="control",
                archetype=PluginArchetype.CONTROL_MODE,
                description="Collision-protected handover to human: waits for GMO pull / tactile unload / manual confirm before releasing (never drops on timeout).",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["handover_pos_m", "pull_torque_nm", "collision_torque_nm", "wait_timeout_s", "retreat_after", "require_held"],
                outputs=["released", "timed_out", "holding_safe", "trigger_source", "peak_pull_delta_nm"],
                risk_tier=RiskTier.L2_REAL_MOTION,
                requires_lease=True,
            ),
            force_compliant_handover,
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
