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
    from .contact import run
    return run(ctx,"place",params)


def force_collision_reflex_move(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    from .contact import run
    return run(ctx,"patrol",params)


def force_constant_force_wipe(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    from .contact import run
    return run(ctx,"wipe",params)


def force_compliant_handover(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Safely present held object to human, wait for tug/tactile/manual confirm, release gently & retreat.

    CRITICAL SAFETY: On timeout without human confirmation or pull trigger, NEVER drop the object!
    """
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    mode = params.get("handover_mode", "fixed")
    if mode not in ("fixed","palm"):
        return PluginResult(ok=False, error="handover_mode", summary="请选择手掌或固定交接点")
    target = str(params.get("target") or "")
    if target and ctx.execution_mode != ExecutionMode.REAL_DRY_RUN:
        held = getattr(ctx.belief, "held_geometry", None)
        if not (held and target == f"#{held[0].obj_id}") and target.lower() not in str(ctx.belief.held_object or "").lower():
            return PluginResult(ok=False,error="held_mismatch",summary="当前夹持物与指定目标不符，停止递送")
    if mode == "palm":
        from .palm_handover import deliver
        return deliver(ctx,params)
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

    guarded_session = None
    if hasattr(ctx.bridge,"get_tactile_guard_status"):
        guard=ctx.bridge.get_tactile_guard_status()
        guarded_session=guard.get("session_id")
        if guarded_session and ((not guard.get("settled") and guard.get("phase")!="HANDOVER_WAIT") or not ctx.bridge.set_tactile_config(
                session_id=guarded_session,handover=True).get("ok")):
            return PluginResult(ok=False,error="unstable_grasp",summary="递物前未确认稳定夹持")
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
        f"[人机递物] 已就位等待接取（轻拉 ≥{pull_torque_nm:.1f}Nm / 触觉卸荷并伴随拉力 / 点击「已接住·松爪」，超时 {wait_timeout_s:.0f}s 保持夹持）",
    )
    triggered = False
    trigger_source = "timeout_hold"
    peak_delta_nm = 0.0
    gmo_hits = 0
    tac_hits = 0
    last_tac_seq = -1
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
            if guarded_session:
                current=ctx.bridge.get_tactile_guard_status()
                if current.get("session_id")!=guarded_session or current.get("phase")!="HANDOVER_WAIT":
                    return PluginResult(ok=False,summary="递物触觉状态异常，未执行释放",error="handover_guard_fault")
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
            if gmo_hits >= 4 and not guarded_session:
                triggered = True
                trigger_source = "gmo_human_pull"
                break

            tac_now = ctx.bridge.read_tactile()
            if (tac_now is not None and tac_now.sensor_ok and tac_base>=120
                    and tac_now.seq>last_tac_seq and 0<=time.monotonic_ns()-tac_now.monotonic_ns<150_000_000
                    and (not guarded_session or tac_now.v13_verified)):
                last_tac_seq=tac_now.seq
                df_tac = tac_base - float(tac_now.total_force_adc)
                tac_hits = tac_hits + 1 if df_tac >= max(80.0, 0.35 * tac_base) else 0
                if tac_hits >= 3 and gmo_hits >= 2 and tac_now.total_force_adc>=40:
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
        rel_hold = ctx.bridge.gripper_force_release()
        if isinstance(rel_hold, dict) and rel_hold.get("ok") is False:
            return PluginResult(
                ok=False,
                error="force_release_failed",
                summary=f"解除 L0 夹爪力控保持失败，停止释放以防异常：{rel_hold.get('error') or rel_hold.get('summary') or 'unknown'}",
            )
    ee = ctx.profile.primary_robot().end_effector
    st_rel = ctx.bridge.read_joint_state() or st0
    release_result=ctx.bridge.stream_joint_trajectory(
        [list(st_rel.q_act_rad)] * 4,
        gripper_deg=ee.open_deg,
        holder="force_handover_release",
        mode=ControlMode.TRAJ_TRACK,
        max_speed_rad_s=0.30,
        dt_s=0.015,
        dry_run=False,
        cancel_event=ctx.cancel_event,
        check_gripper_arrival=True,
        require_arrival=not is_fast_mock,
    )
    if not release_result.get("ok"):
        return PluginResult(ok=False,error="unconfirmed_release",summary="未确认松爪，停止撤离")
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
        if ctx.execution_mode != ExecutionMode.REAL_DRY_RUN:
            ctx.bridge.set_cbf_config(enabled=enabled, safety_margin_m=margin_m, alpha_gain=alpha)
    except Exception as exc:
        return PluginResult(ok=False, summary=f"CBF-QP config RPC failed: {exc}", error=str(exc))
    return PluginResult(
        ok=True,
        summary="预演完成，实时避障配置未改变" if ctx.execution_mode==ExecutionMode.REAL_DRY_RUN else f"CBF-QP obstacle filter {'ENABLED' if enabled else 'DISABLED'} (margin={margin_m:.3f}m, alpha={alpha:.1f})",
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
                description="Operational-space single/multi-waypoint patrol with GMO collision detection and stop on contact.",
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
                description="Hybrid OSC feedback-controlled raster surface wiping with smooth lead-in, regulated normal contact force, and lift-off.",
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
                inputs=["handover_mode", "target", "handover_pos_m", "pull_torque_nm", "collision_torque_nm", "wait_timeout_s", "retreat_after", "require_held"],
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
