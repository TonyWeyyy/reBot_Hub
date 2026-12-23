"""Tactile closed-loop pick & container-aware place plugins using L0 safety and L1-L6 ForcePolicyMapper."""

from __future__ import annotations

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
    log_hub_event,
    v13,
)
from rebot_core import (
    CallablePlugin,
    PluginExecutionContext,
    PluginRegistry,
    PluginResult,
    resolve_motion_speed_profile,
)

from .force_policy import ForcePolicyMapper, GraspMemoryEntry, GraspMemoryStore
from .grasp_planner import plan_grasp_candidates
from .ik_solver import ChainedPinocchioIK


def _resolve_observation_pose(ctx: PluginExecutionContext, params: dict[str, Any]) -> list[float] | None:
    cand = params.get("observation_pose_rad")
    if isinstance(cand, (list, tuple)) and len(cand) == 6:
        return [float(v) for v in cand]
    cfg_store = getattr(ctx, "vision_config_store", None)
    if cfg_store is not None and hasattr(cfg_store, "snapshot"):
        try:
            snap = cfg_store.snapshot()
            obs = snap.get("observation_pose_rad")
            if isinstance(obs, list) and len(obs) == 6:
                return [float(v) for v in obs]
        except Exception:
            pass
    return None


def _open_gripper_and_settle(
    ctx: PluginExecutionContext,
    q_hold: list[float],
    open_deg: float,
    *,
    is_mock_backend: bool,
    timeout_s: float = 1.2,
) -> None:
    try:
        ctx.bridge.gripper_force_release()
    except Exception:
        pass
    try:
        ctx.bridge.set_tactile_config(enabled=False)
    except Exception:
        pass
    opened = ctx.bridge.stream_joint_trajectory(
        [q_hold] * 4,
        gripper_deg=float(open_deg),
        holder="grasp_pick_open",
        mode=ControlMode.TRAJ_TRACK,
        max_speed_rad_s=0.30,
        cbf_enabled=False,
        dt_s=0.015,
        dry_run=False,
        cancel_event=ctx.cancel_event,
        wait_for_arrival=(not is_mock_backend),
        require_arrival=ctx.bridge.backend_name == "real",
        check_gripper_arrival=True,
    )
    if not opened.get("ok"):
        raise RuntimeError(f"夹爪打开失败 {opened.get('error')}")
    if getattr(ctx.bridge, "rt_daemon", None) is not None:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            if ctx.cancel_event.is_set():
                break
            js = ctx.bridge.read_joint_state()
            if js is not None and abs(float(js.gripper_deg) - float(open_deg)) <= 12.0:
                break
            time.sleep(0.02)


def _v13_tactile_ready(frame) -> bool:
    """A guarded close needs a current, valid dual-finger sample."""
    return bool(frame is not None and frame.sensor_ok
                and 0 <= time.monotonic_ns() - frame.monotonic_ns <= 200_000_000)


def _diagnose_tactile_frame(frame: Any, tier: str) -> dict[str, Any]:
    now_ns = time.monotonic_ns()
    if frame is None:
        return {
            "sensor_ok": False,
            "v13_verified": False,
            "age_ms": None,
            "left_adc": 0.0,
            "right_adc": 0.0,
            "total_adc": 0.0,
            "peak_adc": 0.0,
            "slip_detected": False,
            "tier": tier,
            "reason_code": "tactile_missing",
            "reason_cn": "未收到 SEN0705 触觉数据帧",
        }
    mono_ns = int(getattr(frame, "monotonic_ns", 0) or 0)
    age_ms = round((now_ns - mono_ns) / 1e6, 1) if mono_ns > 0 else None
    sensor_ok = bool(getattr(frame, "sensor_ok", False))
    verified = bool(getattr(frame, "v13_verified", False))
    left_adc = round(float(getattr(frame, "left_force_adc", 0.0) or 0.0), 1)
    right_adc = round(float(getattr(frame, "right_force_adc", 0.0) or 0.0), 1)
    total_adc = round(float(getattr(frame, "total_force_adc", 0.0) or 0.0), 1)
    peak_adc = round(float(getattr(frame, "peak_cell_adc", 0.0) or 0.0), 1)
    slip = bool(getattr(frame, "slip_detected", False))
    if not sensor_ok:
        code, cn = "tactile_offline", "SEN0705 触觉传感器离线或单指丢帧"
    elif not verified:
        code, cn = "tactile_unverified", "尚未完成 V13.1 空载归零与双指核验"
    elif age_ms is None or age_ms < 0 or age_ms > 200.0:
        code, cn = "tactile_stale", f"SEN0705 触觉数据过期（age={age_ms}ms > 200ms）"
    elif slip:
        code, cn = "tactile_slip", "检测到接触滑移或压力中心突变"
    else:
        code, cn = "ok", "ok"
    return {
        "sensor_ok": sensor_ok,
        "v13_verified": verified,
        "age_ms": age_ms,
        "left_adc": left_adc,
        "right_adc": right_adc,
        "total_adc": total_adc,
        "peak_adc": peak_adc,
        "slip_detected": slip,
        "tier": tier,
        "reason_code": code,
        "reason_cn": cn,
    }


def execute_tactile_pick(
    ctx: PluginExecutionContext,
    params: dict[str, Any],
) -> PluginResult:
    """Execute staged open -> pregrasp -> approach -> force/tactile close -> holding check -> test-lift -> retreat -> return."""
    req_target = str(params.get("target_label") or params.get("target") or "").strip()
    req_grasp_id = str(params.get("grasp_id") or "").strip()
    grasp = ctx.belief.selected_grasp
    if req_grasp_id and ctx.belief.grasp_candidates:
        matched_grasp = ctx.belief.select_grasp_by_id(req_grasp_id)
        if matched_grasp is not None:
            grasp = matched_grasp
    tgt_obj = ctx.belief.get_object_by_id_or_label(req_target) if req_target else None
    req_alg = str(params.get("algorithm") or "").strip().lower()
    use_sidecup_req = params.get("use_sidecup")
    if use_sidecup_req is None and getattr(ctx, "vision_config_store", None) is not None:
        try:
            use_sidecup_req = bool(ctx.vision_config_store.snapshot().get("use_sidecup", True))
        except Exception:
            use_sidecup_req = True

    need_replan = grasp is None
    if not need_replan and req_alg and grasp is not None:
        if grasp.planner_layer != req_alg and not (bool(use_sidecup_req) and grasp.planner_layer == "sidecup"):
            need_replan = True
    if need_replan:
        plan_res = plan_grasp_candidates(ctx, params)
        if not plan_res.ok or ctx.belief.selected_grasp is None:
            return plan_res
        grasp = ctx.belief.selected_grasp
        if req_target:
            tgt_obj = ctx.belief.get_object_by_id_or_label(req_target)
    assert grasp is not None

    if tgt_obj is not None:
        target_label = tgt_obj.label
    elif req_target and not req_target.startswith("#"):
        target_label = req_target
    elif bool(getattr(ctx.bridge, "mock_sensors", True)) or bool(params.get("allow_auto_select", False)):
        target_label = ctx.belief.detected_objects[0].label if ctx.belief.detected_objects else "object"
    else:
        return PluginResult(
            ok=False,
            summary="请先手动指定要抓取的目标物体标签（不自动填充默认值）",
            error="missing_target_label",
        )

    memory_store = GraspMemoryStore() if ctx.bridge.backend_name == "real" and not ctx.bridge.mock_sensors else None
    from rebot_contracts import v13
    is_v13_inst = v13.installed(ctx.profile)
    mapper = ForcePolicyMapper(v13=is_v13_inst)
    mem_match = memory_store.find_best_match(target_label) if memory_store else None
    explicit_tier = params.get("force_tier")
    fragility = int(params.get("fragility_score", 4 if "cup" in target_label.lower() else 3))
    # Default to AUTO stiffness probe on V13.1 unless operator/caller explicitly chose L1..L6
    default_req_tier = "auto" if (is_v13_inst and not explicit_tier and fragility < 5) else str(explicit_tier or grasp.recommended_force_tier)
    force_plan = mapper.synthesize(
        requested_tier=str(explicit_tier or default_req_tier),
        fragility_score=fragility,
        surface_friction=str(params.get("surface_friction", "normal")),
        explicit_user_override=bool(explicit_tier),
        memory_match=mem_match,
    )

    ik = ChainedPinocchioIK(ctx.profile)
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    test_lift_pos = (
        grasp.grasp_pos_m[0],
        grasp.grasp_pos_m[1],
        grasp.grasp_pos_m[2] + force_plan.test_lift_m,
    )
    knots: list[np.ndarray] = []
    err = float("inf")
    ok_ch = False
    for pos_tol, rot_tol in ((0.012, 0.15), (0.018, 0.22)):
        ok_ch, knots, err = ik.check_chain(
            [
                (grasp.pregrasp_pos_m, grasp.quat_wxyz),
                (grasp.grasp_pos_m, grasp.quat_wxyz),
                (test_lift_pos, grasp.quat_wxyz),
                (grasp.retreat_pos_m, grasp.quat_wxyz),
            ],
            q_seed=st.q_act_rad,
            pos_tol_m=pos_tol,
            rot_tol_rad=rot_tol,
        )
        if ok_ch:
            break
    if not ok_ch:
        return PluginResult(
            ok=False,
            summary=f"Pick IK chain failed (err={err:.3f}m)",
            error="ik_chain_failed",
        )

    q_to_pregrasp, tcp_to_pregrasp = ik.interpolate_chain([st.q_act_rad, knots[0]], steps_per_segment=12)
    q_approach, tcp_approach = ik.interpolate_chain([knots[0], knots[1]], steps_per_segment=10)
    q_test_lift, tcp_test_lift = ik.interpolate_chain([knots[1], knots[2]], steps_per_segment=6)
    q_retreat, tcp_retreat = ik.interpolate_chain([knots[2], knots[3]], steps_per_segment=8)
    full_q = q_to_pregrasp + q_approach + q_test_lift + q_retreat
    full_tcp = tcp_to_pregrasp + tcp_approach + tcp_test_lift + tcp_retreat

    ee = ctx.profile.primary_robot().end_effector
    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
    # Default CBF-QP OFF during pick execution unless explicitly enabled (planning verifies safety & L0 SafetyShield stays active)
    cbf_enabled = bool(params.get("cbf_enabled", False))
    tactile_guard = bool(params.get("tactile_guard", True))
    req_speed_tier = params.get("motion_speed")
    if req_speed_tier is None and getattr(ctx, "vision_config_store", None) is not None:
        try:
            req_speed_tier = ctx.vision_config_store.snapshot().get("motion_speed")
        except Exception:
            req_speed_tier = None
    speed_prof = resolve_motion_speed_profile(req_speed_tier)
    transit_speed = max(0.05, min(float(params.get("max_speed_rad_s", speed_prof["transit_rad_s"])), 0.95))
    approach_speed = max(0.05, min(float(params.get("approach_speed_rad_s", speed_prof["approach_rad_s"])), 0.60, transit_speed))
    retreat_speed = max(0.05, min(float(params.get("retreat_speed_rad_s", speed_prof["retreat_rad_s"])), 0.85, transit_speed))
    max_speed = transit_speed
    return_to_observe = bool(params.get("return_to_observe", True))
    obs_q = _resolve_observation_pose(ctx, params)
    if return_to_observe and obs_q is not None and not ik.segment_clear(knots[-1], obs_q):
        return PluginResult(ok=False, summary=f"Unsafe pick return: {ik.last_collision}", error="self_collision")

    if dry_run:
        ctx.belief.set_shadow_trajectory(full_q, full_tcp)
        return PluginResult(
            ok=True,
            summary=(
                f"DRY-RUN pick previewed for {target_label} ({grasp.planner_layer}, "
                f"tier={force_plan.tier.value}, speed={speed_prof['key']}@{transit_speed:.2f}rad/s, "
                f"F_target={force_plan.target_force_adc:.0f} ADC, test_lift={force_plan.enable_micro_test_lift})"
            ),
            data={
                "dry_run": True,
                "target_label": target_label,
                "algorithm_used": grasp.planner_layer,
                "force_tier": force_plan.tier.value,
                "motion_speed": speed_prof["key"],
                "transit_speed_rad_s": round(transit_speed, 3),
                "target_force_adc": force_plan.target_force_adc,
                "test_lift_enabled": force_plan.enable_micro_test_lift,
                "memory_applied": force_plan.memory_applied,
                "notes": force_plan.notes,
            },
            shadow_trajectory=full_q,
            shadow_tcp_path=full_tcp,
        )

    is_real_sensors = not bool(getattr(ctx.bridge, "mock_sensors", True))
    is_mock_backend = str(getattr(ctx.bridge, "backend_name", "mock")) == "mock"
    require_arrival = not is_mock_backend
    tac_initial = ctx.bridge.read_tactile() or ctx.belief.tactile
    tactile_online = bool(tac_initial is not None and getattr(tac_initial, "sensor_ok", True))
    is_v13 = ctx.profile.assembly.end_effector == "tactile_gripper_v13"
    pads_installed = ctx.profile.assembly.tactile_pads == "sen0705_tactile_pads"
    require_pair = ctx.bridge.backend_name == "real" and is_v13
    if require_pair and (not pads_installed or not tactile_guard or not v13.ready(tac_initial)):
        if not pads_installed:
            msg = "当前装配未安装 SEN0705 触觉垫，无法执行 V13.1 闭环抓取"
            diag = _diagnose_tactile_frame(tac_initial, force_plan.tier.value)
            diag["reason_code"] = "pads_missing"
            diag["reason_cn"] = msg
        elif not tactile_guard:
            msg = "V13.1 实机抓取必须启用触觉闭环保护 (tactile_guard=True)"
            diag = _diagnose_tactile_frame(tac_initial, force_plan.tier.value)
            diag["reason_code"] = "tactile_guard_disabled"
            diag["reason_cn"] = msg
        else:
            diag = _diagnose_tactile_frame(tac_initial, force_plan.tier.value)
            msg = f"自研触觉夹爪未就绪：{diag['reason_cn']}"
        return PluginResult(ok=False, summary=msg, error="tactile_unavailable", data={"tactile_diag": diag})
    use_closed_loop_tactile = bool(tactile_guard and tactile_online and v13.installed(ctx.profile))

    # Configure L0 tactile guard force tier cleanly via keyword args before physical grasp
    tier_cmd = "auto" if force_plan.auto_probe else force_plan.tier.value
    try:
        guard = ctx.bridge.set_tactile_config(enabled=use_closed_loop_tactile, force_tier=force_plan.tier.value)
        if require_pair and not (guard.get("ok") and guard.get("enabled")):
            return PluginResult(ok=False, summary="触觉保护未启用", error="tactile_guard_unavailable")
    except Exception as exc:
        if require_pair:
            return PluginResult(ok=False, summary=f"无法启动触觉保护 {exc}", error="tactile_guard_unavailable")

    # Phase 0: release any previous force hold & open gripper cleanly
    _open_gripper_and_settle(ctx, list(st.q_act_rad), float(ee.open_deg), is_mock_backend=is_mock_backend)

    # Pre-grasp runtime tare (matching rebot_tactile controller.py:646) without losing V13.1 pair verification
    if require_pair and is_real_sensors and hasattr(ctx.bridge, "tare_tactile"):
        try:
            tare_res = ctx.bridge.tare_tactile(preserve_verified=True)
            if tare_res.get("ok"):
                t_tare_dl = time.monotonic() + 0.25
                while time.monotonic() < t_tare_dl:
                    tf_t = ctx.bridge.read_tactile()
                    if tf_t is not None and v13.ready(tf_t) and float(tf_t.total_force_adc) < 40.0:
                        break
                    time.sleep(0.02)
        except Exception:
            pass

    # Phase 1a: move from current pose to pregrasp and settle cleanly before inserting
    r1a = ctx.bridge.stream_joint_trajectory(
        q_to_pregrasp,
        gripper_deg=ee.open_deg,
        holder="grasp_pick",
        mode=ControlMode.TRAJ_TRACK,
        max_speed_rad_s=max_speed,
        cbf_enabled=cbf_enabled,
        exempt_center_m=grasp.grasp_pos_m,
        dt_s=0.015,
        dry_run=False,
        cancel_event=ctx.cancel_event,
        arrival_tol_rad=0.04,
        require_arrival=require_arrival,
        check_gripper_arrival=True,
    )
    if not r1a.get("ok"):
        return PluginResult(
            ok=False,
            summary=f"预抓取位到达失败: {r1a.get('error')}",
            error=str(r1a.get("error") or "pregrasp_failed"),
        )

    # Phase 1b: straight tool-X insertion from settled pregrasp -> grasp
    r1b = ctx.bridge.stream_joint_trajectory(
        q_approach,
        gripper_deg=ee.open_deg,
        holder="grasp_pick",
        mode=ControlMode.TRAJ_TRACK,
        max_speed_rad_s=approach_speed,
        cbf_enabled=cbf_enabled,
        exempt_center_m=grasp.grasp_pos_m,
        dt_s=0.015,
        dry_run=False,
        cancel_event=ctx.cancel_event,
        arrival_tol_rad=0.04,
        require_arrival=require_arrival,
        check_gripper_arrival=False,
    )
    if not r1b.get("ok"):
        # Retreat safely back along straight line to pregrasp before returning error
        ctx.bridge.stream_joint_trajectory(
            list(reversed(q_approach)),
            gripper_deg=ee.open_deg,
            holder="grasp_pick_abort",
            mode=ControlMode.TRAJ_TRACK,
            max_speed_rad_s=0.30,
            cbf_enabled=False,
            dt_s=0.015,
            dry_run=False,
        )
        return PluginResult(
            ok=False,
            summary=f"抓取位进给未到位: {r1b.get('error')}",
            error=str(r1b.get("error") or "approach_failed"),
        )

    # Phase 2: closed-loop tactile squeeze OR L0 RSGripperForceController torque-closing + real holding verification
    _TORQUE_FALLBACK_LIMITS_NM = {
        "L1_ultra_fragile": 0.8,
        "L2_fragile": 1.2,
        "L3_soft": 2.0,
        "L4_standard": 3.0,
        "L5_heavy": 3.8,
        "L6_firm": 4.5,
    }
    tactile_fallback_used = not use_closed_loop_tactile
    fallback_torque_limit_nm = float(_TORQUE_FALLBACK_LIMITS_NM.get(force_plan.tier.value, 2.5))
    tactile_warning = (
        f"SEN0705 离线：已切换为 rebot_grasp RS 力矩闭合闭环 (F_limit={fallback_torque_limit_nm:.1f} Nm)"
        if (is_v13 and is_real_sensors and not tactile_online)
        else ""
    )

    overshoot_releases = 0
    grasped_ok = False
    close_reason = ""
    closed_target = float(ee.open_deg)
    using_l0_force = False

    if require_pair:
        # Unified 4-stage V13.1 closed-loop grasp (ported from rebot_tactile/controller.py):
        # APPROACH -> TOUCH_ALIGN (generous centering, no close-phase slip false abort) -> FORCE_REGULATE -> HOLDING.
        # L0 TactileGraspGuard executes touch-brake, auto stiffness probe, compliant J7 MIT & anti-crush relief.
        lease = ctx.bridge.acquire_motion_lease("grasp_pick_close", ControlMode.TRAJ_TRACK)
        stable, last = 0, -1
        empty_ticks = 0
        unready_ticks = 0
        overload_ticks = 0
        eccentric_used = False
        tactile_aborted = False
        abort_reason = ""
        last_frame = None
        touch_adc_cfg = 80.0
        tg_st: dict[str, Any] = {}
        try:
            for close_iter in range(500):
                frame = ctx.bridge.read_tactile()
                if frame is not None:
                    last_frame = frame
                if force_plan.auto_probe and hasattr(ctx.bridge, "get_tactile_guard_status") and close_iter % 2 == 0:
                    try:
                        res = ctx.bridge.get_tactile_guard_status()
                        if isinstance(res, dict):
                            tg_st = res
                    except Exception:
                        pass
                status = ctx.bridge.get_safety_status()
                if ctx.cancel_event.is_set():
                    tactile_aborted = True
                    abort_reason = "cancelled"
                    break
                if status.estop_latched or status.m6_fault_latched:
                    tactile_aborted = True
                    abort_reason = f"safety_latched:{status.estop_source or status.m6_reason}"
                    break
                if not v13.ready(frame):
                    unready_ticks += 1
                    if unready_ticks >= 10:
                        diag_u = _diagnose_tactile_frame(frame, force_plan.tier.value)
                        tactile_aborted = True
                        abort_reason = diag_u["reason_code"]
                        break
                else:
                    unready_ticks = 0
                    if (
                        frame.peak_cell_adc >= force_plan.max_peak_taxel_adc
                        or frame.total_force_adc >= force_plan.max_hold_force_adc
                    ):
                        overload_ticks += 1
                        overshoot_releases += 1
                        if overload_ticks >= 12:
                            tactile_aborted = True
                            abort_reason = (
                                "peak_overload"
                                if frame.peak_cell_adc >= force_plan.max_peak_taxel_adc
                                else "hold_overload"
                            )
                            break
                    else:
                        overload_ticks = 0
                        if frame.seq > last:
                            last = frame.seq
                            reached, reach_kind, ecc_warn = v13.single_finger_or_pair_ready(
                                frame,
                                force_plan.tier.value,
                                target_override=tg_st.get("auto_target_adc") if force_plan.auto_probe else None,
                                peak_override=tg_st.get("auto_peak_adc") if force_plan.auto_probe else None,
                                touch_adc=touch_adc_cfg,
                            )
                            if not reached and force_plan.auto_probe:
                                # Under AUTO mode L0 may settle softly on light toys once dual/single contact is firm
                                if tg_st.get("ok") and tg_st.get("phase") == "HOLDING" and float(frame.total_force_adc) >= 80.0:
                                    reached = True
                                    reach_kind = "auto_stiffness_hold"
                                    ecc_warn = bool(min(float(frame.left_force_adc), float(frame.right_force_adc)) < touch_adc_cfg)
                            if reached:
                                stable += 1
                                eccentric_used = eccentric_used or ecc_warn
                                if stable >= 3:
                                    grasped_ok = True
                                    if reach_kind == "auto_stiffness_hold":
                                        close_reason = "verified_auto_stiffness_hold"
                                    elif ecc_warn:
                                        close_reason = "verified_eccentric_contact"
                                    elif reach_kind == "target_force":
                                        close_reason = "verified_dual_contact"
                                    else:
                                        close_reason = "verified_peak_limited_dual_contact"
                                    break
                            else:
                                stable = 0
                js_now = ctx.bridge.read_joint_state()
                if (
                    js_now is not None
                    and frame is not None
                    and v13.ready(frame)
                    and float(js_now.gripper_deg) <= float(ee.closed_deg) + 2.0
                    and float(frame.total_force_adc) < 80.0
                ):
                    empty_ticks += 1
                    if empty_ticks >= 15:
                        close_reason = "reached_closed_without_contact"
                        break
                else:
                    empty_ticks = 0
                ctx.bridge.send_rt_command(RTCommandPacket(
                    robot_id=ctx.profile.primary_robot().robot_id, lease_id=lease.lease_id,
                    mode=ControlMode.TRAJ_TRACK, q_des_rad=knots[1].tolist(),
                    gripper_deg=float(ee.closed_deg), max_speed_rad_s=.25, armed=True,
                    tactile_guard_enabled=True, tactile_force_tier=tier_cmd))
                time.sleep(.02)
        finally:
            ctx.bridge.release_motion_lease(lease.lease_id)
        if tactile_aborted:
            diag_abort = _diagnose_tactile_frame(last_frame, force_plan.tier.value)
            diag_abort["abort_reason"] = abort_reason
            js_abort = ctx.bridge.read_joint_state()
            abort_deg = float(js_abort.gripper_deg) if js_abort is not None else float(ee.open_deg)
            log_hub_event(
                "grasp",
                "pick_tactile_aborted",
                level="WARNING",
                summary=(
                    f"V13 pick aborted ({abort_reason}): L={diag_abort['left_adc']} "
                    f"R={diag_abort['right_adc']} total={diag_abort['total_adc']} "
                    f"peak={diag_abort['peak_adc']} deg={abort_deg:.1f}"
                ),
                data={
                    "target_label": target_label,
                    "abort_reason": abort_reason,
                    "tactile_diag": diag_abort,
                    "gripper_deg": round(abort_deg, 2),
                    "overshoot_releases": overshoot_releases,
                    "force_tier": force_plan.tier.value,
                },
            )
            try:
                status_end = ctx.bridge.get_safety_status()
                if not ctx.cancel_event.is_set() and not status_end.estop_latched and not status_end.m6_fault_latched and status_end.motors_enabled:
                    ctx.bridge.set_tactile_config(enabled=False)
                    _open_gripper_and_settle(ctx, knots[1].tolist(), float(ee.open_deg), is_mock_backend=is_mock_backend)
                    ctx.bridge.stream_joint_trajectory(
                        list(reversed(q_approach)), gripper_deg=float(ee.open_deg), holder="grasp_pick_abort",
                        mode=ControlMode.TRAJ_TRACK, max_speed_rad_s=0.30, cbf_enabled=False, dt_s=0.015, dry_run=False,
                    )
            except Exception:
                pass
            _reason_labels = {
                "asymmetric_contact": "单侧指尖偏心受力未能在对中窗口建立双指接触",
                "peak_overload": f"单点峰值超限 (peak={diag_abort['peak_adc']:.0f}/{force_plan.max_peak_taxel_adc:.0f} ADC)",
                "hold_overload": f"总压力超限 (total={diag_abort['total_adc']:.0f}/{force_plan.max_hold_force_adc:.0f} ADC)",
                "tactile_slip": "检测到物体滑移或压力中心突变",
                "tactile_offline": "SEN0705 触觉传感器离线或单指丢帧",
                "tactile_unverified": "V13.1 双指核验状态失效",
                "tactile_stale": f"SEN0705 触觉数据过期 ({diag_abort['age_ms']}ms)",
                "cancelled": "任务已取消",
            }
            detail_cn = _reason_labels.get(abort_reason, abort_reason or diag_abort["reason_cn"])
            return PluginResult(
                ok=False,
                summary=(
                    f"触觉保护中止：{detail_cn}（L={diag_abort['left_adc']:.0f}, "
                    f"R={diag_abort['right_adc']:.0f}, peak={diag_abort['peak_adc']:.0f} ADC），已松爪退回预抓取位"
                ),
                error="tactile_aborted",
                data={
                    "abort_reason": abort_reason,
                    "tactile_diag": diag_abort,
                    "overshoot_releases": overshoot_releases,
                    "force_tier": force_plan.tier.value,
                    "gripper_deg": round(abort_deg, 2),
                },
            )
        feedback = ctx.bridge.read_joint_state()
        tac_confirm = ctx.bridge.read_tactile()
        if close_reason == "reached_closed_without_contact":
            closed_target = float(feedback.gripper_deg) if feedback is not None else float(ee.closed_deg)
            grasped_ok = False
        else:
            confirm_ok = bool(
                feedback
                and grasped_ok
                and v13.ready(tac_confirm)
                and float(getattr(tac_confirm, "total_force_adc", 0.0) or 0.0) >= 60.0
                and float(getattr(tac_confirm, "peak_cell_adc", 0.0) or 0.0) < force_plan.max_peak_taxel_adc
            )
            if not confirm_ok:
                diag_cf = _diagnose_tactile_frame(tac_confirm or last_frame, force_plan.tier.value)
                log_hub_event(
                    "grasp",
                    "pick_contact_unconfirmed",
                    level="WARNING",
                    summary=(
                        f"V13 dual contact unconfirmed: L={diag_cf['left_adc']} "
                        f"R={diag_cf['right_adc']} total={diag_cf['total_adc']} peak={diag_cf['peak_adc']}"
                    ),
                    data={"target_label": target_label, "close_reason": close_reason, "tactile_diag": diag_cf},
                )
                try:
                    status_end = ctx.bridge.get_safety_status()
                    if status_end.motors_enabled and not status_end.estop_latched and not status_end.m6_fault_latched and not ctx.cancel_event.is_set():
                        ctx.bridge.set_tactile_config(enabled=False)
                        _open_gripper_and_settle(ctx, knots[1].tolist(), float(ee.open_deg), is_mock_backend=is_mock_backend)
                        ctx.bridge.stream_joint_trajectory(
                            list(reversed(q_approach)), gripper_deg=float(ee.open_deg), holder="grasp_pick_abort",
                            mode=ControlMode.TRAJ_TRACK, max_speed_rad_s=0.30, cbf_enabled=False, dt_s=0.015, dry_run=False,
                        )
                except Exception:
                    pass
                return PluginResult(
                    ok=False,
                    summary=(
                        f"未建立稳定双指接触（L={diag_cf['left_adc']:.0f}, "
                        f"R={diag_cf['right_adc']:.0f}, total={diag_cf['total_adc']:.0f}, "
                        f"peak={diag_cf['peak_adc']:.0f} ADC），取消抬升"
                    ),
                    error="contact_unconfirmed",
                    data={"close_reason": close_reason, "tactile_diag": diag_cf, "force_tier": force_plan.tier.value},
                )
            closed_target = float(feedback.gripper_deg)
    elif use_closed_loop_tactile:
        min_close_deg = float(ee.closed_deg) + 4.0 if is_real_sensors else max(
            ee.closed_deg + 8.0,
            ee.closed_deg + (grasp.width_m / 0.095) * (ee.open_deg - ee.closed_deg) * 0.45,
        )
        lease = ctx.bridge.acquire_motion_lease("grasp_pick_close", ControlMode.TRAJ_TRACK)
        cur_grip = float(ee.open_deg)
        step_deg = 6.0 if not is_real_sensors else 3.0
        max_close_iters = 45 if not is_real_sensors else 95
        q_hold = knots[1].tolist()
        try:
            for _ in range(max_close_iters):
                if ctx.cancel_event.is_set():
                    return PluginResult(ok=False, summary="Close cancelled", error="cancelled")
                tac_now = ctx.bridge.read_tactile() or ctx.belief.tactile
                if require_pair and not _v13_tactile_ready(tac_now):
                    return PluginResult(ok=False, summary="触觉通信中断，已停止闭合", error="tactile_unavailable")
                if tac_now is None or not getattr(tac_now, "sensor_ok", True):
                    tactile_fallback_used = True
                    tactile_warning = tactile_warning or "抓取过程中触觉通信中断，已切换 J7 电机力矩闭环"
                    break
                if float(tac_now.peak_cell_adc) >= force_plan.max_peak_taxel_adc:
                    cur_grip = min(float(ee.open_deg), cur_grip + 4.0)
                    overshoot_releases += 1
                    ctx.bridge.send_rt_command(
                        RTCommandPacket(
                            robot_id=ctx.bridge.robot_id,
                            lease_id=lease.lease_id,
                            mode=ControlMode.TRAJ_TRACK,
                            q_des_rad=q_hold,
                            gripper_deg=cur_grip,
                            max_speed_rad_s=0.25,
                            tactile_guard_enabled=True,
                            tactile_force_tier=force_plan.tier.value,
                            armed=True,
                        )
                    )
                    grasped_ok = True
                    close_reason = "tactile_anti_crush_ok"
                    break
                if float(tac_now.total_force_adc) >= force_plan.target_force_adc:
                    grasped_ok = True
                    close_reason = "tactile_target_force"
                    break
                if cur_grip <= min_close_deg:
                    break
                cur_grip = max(min_close_deg, cur_grip - step_deg)
                ctx.bridge.send_rt_command(
                    RTCommandPacket(
                        robot_id=ctx.bridge.robot_id,
                        lease_id=lease.lease_id,
                        mode=ControlMode.TRAJ_TRACK,
                        q_des_rad=q_hold,
                        gripper_deg=cur_grip,
                        max_speed_rad_s=0.30,
                        tactile_guard_enabled=True,
                        tactile_force_tier=force_plan.tier.value,
                        armed=True,
                    )
                )
                time.sleep(0.02)
        finally:
            ctx.bridge.release_motion_lease(lease.lease_id)
        closed_target = cur_grip
        if not tactile_fallback_used:
            tac_after = ctx.bridge.read_tactile() or ctx.belief.tactile
            if require_pair and not _v13_tactile_ready(tac_after):
                return PluginResult(ok=False, summary="触觉通信中断，已取消抬升", error="tactile_unavailable")
            if is_real_sensors:
                grasped_ok = bool(
                    closed_target > float(ee.closed_deg) + 6.0
                    and tac_after is not None
                    and float(tac_after.total_force_adc) >= 35.0
                )
                close_reason = close_reason or ("tactile_ok" if grasped_ok else "empty_grasp_no_tactile_contact")
            else:
                grasped_ok = True
                close_reason = close_reason or "tactile_mock_ok"

    if tactile_fallback_used:
        start_res = ctx.bridge.gripper_force_close(force_tier=force_plan.tier.value, timeout_s=4.5)
        if not start_res.get("ok"):
            if start_res.get("error") == "no_rt_backend":
                grasped_ok = True
                close_reason = "no_rt_backend_stub"
            else:
                grasped_ok = False
                close_reason = str(start_res.get("error") or "gripper_force_close_failed")
        else:
            using_l0_force = True
            deadline = time.monotonic() + 5.0
            status_res: dict[str, Any] = {}
            while time.monotonic() < deadline:
                if ctx.cancel_event.is_set():
                    try:
                        ctx.bridge.gripper_force_release()
                    except Exception:
                        pass
                    return PluginResult(ok=False, summary="Close cancelled", error="cancelled")
                sf_now = ctx.bridge.get_safety_status()
                if sf_now.estop_latched or sf_now.m6_fault_latched:
                    try:
                        ctx.bridge.gripper_force_release()
                    except Exception:
                        pass
                    return PluginResult(ok=False, summary="Safety latched during close", error="estop_or_m6_latched")
                status_res = ctx.bridge.gripper_force_status()
                if status_res.get("done"):
                    break
                time.sleep(0.02)
            grasped_ok = bool(status_res.get("grasped") and status_res.get("is_holding"))
            close_reason = str(status_res.get("reason") or ("holding" if grasped_ok else "close_timeout"))
            js_post = ctx.bridge.read_joint_state()
            closed_target = float(js_post.gripper_deg) if js_post is not None else float(status_res.get("pos_deg", ee.open_deg))

    # Empty-grasp guard: release, lift vertically, and return safely to observation pose (never record false success)
    if not grasped_ok:
        log_hub_event(
            "grasp",
            "pick_empty_grasp",
            level="WARNING",
            summary=f"Empty grasp detected for {target_label}: {close_reason} (deg={closed_target:.1f})",
            data={"target_label": target_label, "reason": close_reason, "gripper_deg": round(closed_target, 2)},
        )
        _open_gripper_and_settle(ctx, knots[1].tolist(), float(ee.open_deg), is_mock_backend=is_mock_backend)
        ctx.bridge.stream_joint_trajectory(
            q_test_lift + q_retreat,
            gripper_deg=ee.open_deg,
            holder="grasp_pick_empty_retreat",
            mode=ControlMode.TRAJ_TRACK,
            max_speed_rad_s=max_speed,
            cbf_enabled=False,
            dt_s=0.015,
            dry_run=False,
        )
        returned_obs_empty = False
        if return_to_observe and obs_q is not None:
            q_back_err, _ = ik.interpolate_chain([knots[3], obs_q], steps_per_segment=12)
            r_err_ret = ctx.bridge.stream_joint_trajectory(
                q_back_err,
                gripper_deg=ee.open_deg,
                holder="grasp_pick_empty_return",
                mode=ControlMode.TRAJ_TRACK,
                max_speed_rad_s=max_speed,
                cbf_enabled=False,
                dt_s=0.015,
                dry_run=False,
                arrival_tol_rad=0.06,
                require_arrival=require_arrival,
                check_gripper_arrival=False,
            )
            returned_obs_empty = bool(r_err_ret.get("ok"))
        ctx.belief.set_held_object(None)
        return PluginResult(
            ok=False,
            summary=f"空抓检测：未能夹持到 {target_label}（{close_reason}），已松爪抬升并退回观测位姿",
            error="empty_grasp",
            data={
                "target_label": target_label,
                "algorithm_used": grasp.planner_layer,
                "close_reason": close_reason,
                "final_gripper_deg": round(closed_target, 2),
                "tactile_fallback_used": tactile_fallback_used,
                "tactile_warning": tactile_warning,
                "returned_to_observe": returned_obs_empty,
            },
        )

    # Phase 3a & 3b: 2cm tactile micro test-lift (enabled for V13.1 as well) + vertical retreat while maintaining grip
    hold_grip = closed_target
    slipped = False
    pre_lift_force = float(getattr(ctx.bridge.read_tactile(), "total_force_adc", 0.0) or 0.0) if require_pair else 0.0
    if not tactile_fallback_used and (force_plan.enable_micro_test_lift or require_pair):
        r3a = ctx.bridge.stream_joint_trajectory(
            q_test_lift,
            gripper_deg=closed_target,
            holder="grasp_pick",
            mode=ControlMode.TRAJ_TRACK,
            max_speed_rad_s=min(max_speed, 0.25),
            cbf_enabled=cbf_enabled,
            tactile_guard_enabled=bool(require_pair),
            tactile_force_tier=tier_cmd if require_pair else "",
            exempt_center_m=grasp.grasp_pos_m,
            dt_s=0.015,
            dry_run=False,
            cancel_event=ctx.cancel_event,
            arrival_tol_rad=0.04,
            require_arrival=require_arrival,
            check_gripper_arrival=False,
        )
        if not r3a.get("ok"):
            if using_l0_force:
                try:
                    ctx.bridge.gripper_force_release()
                except Exception:
                    pass
            try:
                ctx.bridge.set_tactile_config(enabled=False)
            except Exception:
                pass
            return PluginResult(ok=False, summary=f"Test-lift aborted: {r3a.get('error')}", error=str(r3a.get("error")))
        time.sleep(0.08 if not is_real_sensors else 0.20)
        tac = ctx.bridge.read_tactile() or ctx.belief.tactile
        post_lift_force = float(getattr(tac, "total_force_adc", 0.0) or 0.0) if tac is not None else 0.0
        force_drop_slip = bool(require_pair and pre_lift_force >= 120.0 and post_lift_force < 0.80 * pre_lift_force)
        slipped = bool(getattr(tac, "slip_detected", False)) or force_drop_slip
        if slipped and post_lift_force >= 40.0:
            # Bounded gentle re-tighten (-2.0 deg within hard peak/hold caps, matching rebot_tactile test_lift_and_adapt)
            hold_grip = max(ee.closed_deg + 2.0, closed_target - 2.0)
        else:
            hold_grip = max(ee.closed_deg + 5.0, closed_target - (6.0 if slipped else 0.0))
        retreat_seg = q_retreat
    else:
        retreat_seg = q_test_lift + q_retreat

    if require_pair:
        hold_grip = max(float(ee.closed_deg), min(hold_grip, float(ee.open_deg) - 5.0))
    r3b = ctx.bridge.stream_joint_trajectory(
        retreat_seg,
        gripper_deg=hold_grip,
        holder="grasp_pick",
        mode=ControlMode.TRAJ_TRACK,
        max_speed_rad_s=retreat_speed,
        cbf_enabled=cbf_enabled,
        tactile_guard_enabled=bool(require_pair),
        tactile_force_tier=tier_cmd if require_pair else "",
        exempt_center_m=grasp.grasp_pos_m,
        dt_s=0.015,
        dry_run=False,
        cancel_event=ctx.cancel_event,
        arrival_tol_rad=0.05,
        require_arrival=require_arrival,
        check_gripper_arrival=False,
    )
    if not r3b.get("ok"):
        if using_l0_force:
            try:
                ctx.bridge.gripper_force_release()
            except Exception:
                pass
        try:
            ctx.bridge.set_tactile_config(enabled=False)
        except Exception:
            pass
        return PluginResult(ok=False, summary=f"Retreat aborted: {r3b.get('error')}", error=str(r3b.get("error")))

    # Phase 4: smoothly return to saved observation pose while holding object (rebot_grasp pick_only parity)
    returned_to_observe = False
    if return_to_observe and obs_q is not None:
        q_ret_obs, _ = ik.interpolate_chain([knots[3], obs_q], steps_per_segment=12)
        r4 = ctx.bridge.stream_joint_trajectory(
            q_ret_obs,
            gripper_deg=hold_grip,
            holder="grasp_pick_return",
            mode=ControlMode.TRAJ_TRACK,
            max_speed_rad_s=max_speed,
            cbf_enabled=False,
            tactile_guard_enabled=bool(require_pair),
            tactile_force_tier=force_plan.tier.value if require_pair else "",
            dt_s=0.015,
            dry_run=False,
            cancel_event=ctx.cancel_event,
            arrival_tol_rad=0.05,
            require_arrival=require_arrival,
            check_gripper_arrival=False,
        )
        if not r4.get("ok"):
            if using_l0_force:
                try:
                    ctx.bridge.gripper_force_release()
                except Exception:
                    pass
            try:
                ctx.bridge.set_tactile_config(enabled=False)
            except Exception:
                pass
            return PluginResult(
                ok=False,
                summary=f"抓起后返回观测位姿失败: {r4.get('error')}",
                error=str(r4.get("error") or "return_observe_failed"),
            )
        returned_to_observe = True

    # Final post-transit holding verification (detect slip/drop during retreat or transit)
    if using_l0_force:
        st_hold = ctx.bridge.gripper_force_status()
        if not st_hold.get("is_holding") or st_hold.get("slipped"):
            try:
                ctx.bridge.gripper_force_release()
            except Exception:
                pass
            ctx.belief.set_held_object(None)
            log_hub_event(
                "grasp",
                "pick_object_slipped",
                level="WARNING",
                summary=f"Object slipped/dropped during retreat or transit: {target_label} ({st_hold.get('reason')})",
                data=st_hold,
            )
            return PluginResult(
                ok=False,
                summary=f"抓取抬升/回位途中物体滑脱（{st_hold.get('reason')}）",
                error="object_slipped",
                data={
                    "target_label": target_label,
                    "algorithm_used": grasp.planner_layer,
                    "hold_status": st_hold,
                },
            )
        hold_grip = float(st_hold.get("pos_deg", hold_grip))

    if require_pair:
        tac_post = ctx.bridge.read_tactile()
        post_ok = bool(
            tac_post is not None
            and v13.ready(tac_post)
            and float(tac_post.total_force_adc) >= 60.0
        )
        if tac_post is not None and not post_ok:
            time.sleep(0.03)
            tac_post = ctx.bridge.read_tactile() or tac_post
            post_ok = bool(v13.ready(tac_post) and float(tac_post.total_force_adc) >= 60.0)
        if tac_post is not None and not post_ok:
                diag_post = _diagnose_tactile_frame(tac_post, force_plan.tier.value)
                ctx.belief.set_held_object(None)
                log_hub_event(
                    "grasp",
                    "pick_object_slipped",
                    level="WARNING",
                    summary=f"V13 contact lost during retreat or return: {target_label} ({diag_post['reason_cn']})",
                    data={"target_label": target_label, "tactile_diag": diag_post},
                )
                return PluginResult(
                    ok=False,
                    summary=f"抬升/回位途中双指接触丢失或超限（L={diag_post['left_adc']:.0f}, R={diag_post['right_adc']:.0f}, peak={diag_post['peak_adc']:.0f} ADC）",
                    error="object_slipped",
                    data={
                        "target_label": target_label,
                        "algorithm_used": grasp.planner_layer,
                        "tactile_diag": diag_post,
                    },
                )

    tac_final = ctx.bridge.read_tactile() or ctx.belief.tactile
    ctx.belief.set_held_object(target_label)
    if memory_store:
        memory_store.record(
            GraspMemoryEntry(
                target_name=target_label,
                final_tier=force_plan.tier.value,
                final_force_adc=float((getattr(tac_final, "total_force_adc", 0.0) if tac_final is not None else 0.0) or force_plan.target_force_adc),
                slipped=slipped,
                overshoot_releases=overshoot_releases,
                success=True,
            )
        )
    log_hub_event(
        "grasp",
        "pick_succeeded",
        level="INFO",
        summary=f"Picked {target_label} ({grasp.planner_layer}, reason={close_reason}, deg={hold_grip:.1f}, obs={returned_to_observe})",
        data={
            "target_label": target_label,
            "algorithm_used": grasp.planner_layer,
            "close_reason": close_reason,
            "final_gripper_deg": round(hold_grip, 2),
            "returned_to_observe": returned_to_observe,
        },
    )
    return PluginResult(
        ok=True,
        summary=(
            f"Picked {target_label} using {grasp.planner_layer} ({force_plan.tier.value}, "
            f"mode={'motor_torque_fallback' if tactile_fallback_used else 'sen0705_closed_loop'}, "
            f"slip={slipped}, relief={overshoot_releases})"
        ),
        data={
            "target_label": target_label,
            "algorithm_used": grasp.planner_layer,
            "force_tier": force_plan.tier.value,
            "motion_speed": speed_prof["key"],
            "transit_speed_rad_s": round(transit_speed, 3),
            "tactile_fallback_used": tactile_fallback_used,
            "tactile_warning": tactile_warning,
            "fallback_torque_limit_nm": fallback_torque_limit_nm,
            "slipped": slipped,
            "overshoot_releases": overshoot_releases,
            "final_gripper_deg": round(hold_grip, 2),
            "returned_to_observe": returned_to_observe,
            "close_reason": close_reason,
            "steps": len(full_q),
        },
        shadow_trajectory=full_q,
        shadow_tcp_path=full_tcp,
    )


def execute_container_place(
    ctx: PluginExecutionContext,
    params: dict[str, Any],
) -> PluginResult:
    """Execute rim-clearance container-aware placement preserving wrist orientation and smooth release."""
    place_pos = params.get("place_pos_m")
    if place_pos is None:
        dest_query = str(params.get("destination", "tray")).strip()
        dest_obj = ctx.belief.get_object_by_id_or_label(dest_query)
        if dest_obj is not None:
            px, py, pz = dest_obj.position_base_m
            place_pos = (px, py, max(0.04, pz + 0.5 * dest_obj.size_3d_m[2] + 0.015))
        else:
            place_pos = (0.24, -0.15, 0.055)
    px, py, pz = [float(v) for v in place_pos]
    shield_cfg = ctx.profile.primary_robot().safety_shield
    min_place_z = max(0.03, float(shield_cfg.table_z_m) + float(shield_cfg.table_clearance_m) + 0.01)
    rim_clearance = float(params.get("rim_clearance_m", 0.10))

    pre_place = (px, py, min(0.45, max(min_place_z, pz) + rim_clearance))
    place = (px, py, max(min_place_z, pz))
    retreat = (px, py, min(0.45, max(min_place_z, pz) + rim_clearance))

    ik = ChainedPinocchioIK(ctx.profile)
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    hold_quat = tuple(st.tcp_quat_wxyz) if st.tcp_quat_wxyz else None
    ok_ch, knots, err = ik.check_chain(
        [(pre_place, hold_quat), (place, hold_quat), (retreat, hold_quat)],
        q_seed=st.q_act_rad,
        pos_tol_m=0.035,
    )
    if not ok_ch:
        # Fallback to relaxed position-only IK if strict held-orientation is unreachable at destination
        ok_ch, knots, err = ik.check_chain(
            [(pre_place, None), (place, None), (retreat, None)],
            q_seed=st.q_act_rad,
            pos_tol_m=0.035,
        )
    if not ok_ch:
        return PluginResult(ok=False, summary=f"Place IK failed (err={err:.3f}m, contact={ik.last_collision})", error="self_collision" if ik.last_collision else "place_ik_failed")

    obs_q = _resolve_observation_pose(ctx, params)
    if params.get("return_to_observe", True) and obs_q is not None and not ik.segment_clear(knots[-1], obs_q):
        return PluginResult(ok=False, summary=f"Unsafe place return: {ik.last_collision}", error="self_collision")
    q_desc, tcp_desc = ik.interpolate_chain([st.q_act_rad, knots[0], knots[1]], steps_per_segment=10)
    q_up, tcp_up = ik.interpolate_chain([knots[1], knots[2]], steps_per_segment=8)
    full_q = q_desc + q_up
    full_tcp = tcp_desc + tcp_up

    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
    req_speed_tier = params.get("motion_speed")
    if req_speed_tier is None and getattr(ctx, "vision_config_store", None) is not None:
        try:
            req_speed_tier = ctx.vision_config_store.snapshot().get("motion_speed")
        except Exception:
            req_speed_tier = None
    speed_prof = resolve_motion_speed_profile(req_speed_tier)
    max_speed = max(0.05, min(float(params.get("max_speed_rad_s", speed_prof["transit_rad_s"])), 0.95))
    retreat_speed = max(0.05, min(float(speed_prof["retreat_rad_s"]), max_speed, 0.85))
    if dry_run:
        ctx.belief.set_shadow_trajectory(full_q, full_tcp)
        return PluginResult(
            ok=True,
            summary=f"DRY-RUN place previewed at ({px:.3f}, {py:.3f}, {pz:.3f})m (speed={speed_prof['key']})",
            data={
                "dry_run": True,
                "place_pos_m": [px, py, pz],
                "motion_speed": speed_prof["key"],
                "transit_speed_rad_s": round(max_speed, 3),
            },
            shadow_trajectory=full_q,
            shadow_tcp_path=full_tcp,
        )

    ee = ctx.profile.primary_robot().end_effector
    cbf_enabled = bool(params.get("cbf_enabled", False))
    is_mock_backend = str(getattr(ctx.bridge, "backend_name", "mock")) == "mock"
    is_mock_sensors = bool(getattr(ctx.bridge, "mock_sensors", True))
    require_pair_place = bool(v13.installed(ctx.profile) and not is_mock_sensors)
    v13_holding_place = bool(require_pair_place and float(st.gripper_deg) < float(ee.open_deg) - 5.0)
    place_force_tier = str(params.get("force_tier") or "L4_standard")
    require_arrival = not is_mock_backend
    r1 = ctx.bridge.stream_joint_trajectory(
        q_desc,
        gripper_deg=float(st.gripper_deg),
        holder="grasp_place",
        mode=ControlMode.TRAJ_TRACK,
        max_speed_rad_s=max_speed,
        cbf_enabled=cbf_enabled,
        tactile_guard_enabled=v13_holding_place,
        tactile_force_tier=place_force_tier if v13_holding_place else "",
        exempt_center_m=place,
        dt_s=0.015,
        dry_run=False,
        cancel_event=ctx.cancel_event,
        arrival_tol_rad=0.05,
        require_arrival=require_arrival,
        check_gripper_arrival=False,
    )
    if not r1.get("ok"):
        try:
            ctx.bridge.gripper_force_release()
        except Exception:
            pass
        try:
            ctx.bridge.set_tactile_config(enabled=False)
        except Exception:
            pass
        return PluginResult(ok=False, summary=f"Place descent aborted: {r1.get('error')}", error=str(r1.get("error")))

    # Release force hold cleanly before opening and retracting vertically
    _open_gripper_and_settle(ctx, knots[1].tolist(), float(ee.open_deg), is_mock_backend=is_mock_backend)
    time.sleep(0.02 if is_mock_backend else 0.40)

    r2 = ctx.bridge.stream_joint_trajectory(
        q_up,
        gripper_deg=ee.open_deg,
        holder="grasp_place",
        mode=ControlMode.TRAJ_TRACK,
        max_speed_rad_s=retreat_speed,
        cbf_enabled=cbf_enabled,
        exempt_center_m=place,
        dt_s=0.015,
        dry_run=False,
        cancel_event=ctx.cancel_event,
        arrival_tol_rad=0.05,
        require_arrival=require_arrival,
        check_gripper_arrival=False,
    )
    if not r2.get("ok"):
        return PluginResult(ok=False, summary=f"Place retreat aborted: {r2.get('error')}", error=str(r2.get("error")))

    returned_to_observe = False
    if bool(params.get("return_to_observe", True)) and obs_q is not None:
        q_obs, _ = ik.interpolate_chain([knots[2], obs_q], steps_per_segment=12)
        r_obs = ctx.bridge.stream_joint_trajectory(
            q_obs,
            gripper_deg=ee.open_deg,
            holder="grasp_place_return",
            mode=ControlMode.TRAJ_TRACK,
            max_speed_rad_s=max_speed,
            cbf_enabled=False,
            dt_s=0.015,
            dry_run=False,
            cancel_event=ctx.cancel_event,
            arrival_tol_rad=0.05,
            require_arrival=require_arrival,
            check_gripper_arrival=False,
        )
        returned_to_observe = bool(r_obs.get("ok", False))

    ctx.belief.set_held_object(None)
    return PluginResult(
        ok=True,
        summary=f"Placed object at ({px:.3f}, {py:.3f}, {pz:.3f})m and released",
        data={
            "place_pos_m": [px, py, pz],
            "steps": len(full_q),
            "returned_to_observe": returned_to_observe,
            "motion_speed": speed_prof["key"],
            "transit_speed_rad_s": round(max_speed, 3),
        },
        shadow_trajectory=full_q,
        shadow_tcp_path=full_tcp,
    )


def register_plugins(registry: PluginRegistry) -> list[str]:
    specs = [
        (
            PluginManifest(
                id="grasp.plan_candidates",
                version="0.1.0",
                domain="planning",
                archetype=PluginArchetype.SYNC_TOOL,
                description="Plan 6-DoF IK-verified grasp candidates strictly using requested algorithm (obb | graspnet | anygrasp) + optional SideCup.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["target", "algorithm", "use_sidecup"],
                outputs=["selected_grasp", "candidates", "algorithm_used"],
                risk_tier=RiskTier.L1_SIM_OR_FILTER,
            ),
            plan_grasp_candidates,
        ),
        (
            PluginManifest(
                id="grasp.execute_pick",
                version="0.1.0",
                domain="control",
                archetype=PluginArchetype.SYNC_TOOL,
                description="Execute L1-L6 tactile-guarded pick with 2cm micro test-lift and GraspMemoryStore writeback.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                requires_calibration=["handeye"],
                inputs=["target", "target_label", "force_tier", "fragility_score", "surface_friction", "max_speed_rad_s", "cbf_enabled", "tactile_guard"],
                outputs=["target_label", "force_tier", "slipped"],
                risk_tier=RiskTier.L2_REAL_MOTION,
                requires_lease=True,
            ),
            execute_tactile_pick,
        ),
        (
            PluginManifest(
                id="grasp.execute_place",
                version="0.1.0",
                domain="control",
                archetype=PluginArchetype.SYNC_TOOL,
                description="Execute rim-clearance container-aware placement and smooth vertical retreat.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                requires_calibration=["handeye"],
                inputs=["destination", "place_pos_m", "rim_clearance_m", "cbf_enabled"],
                outputs=["place_pos_m"],
                risk_tier=RiskTier.L2_REAL_MOTION,
                requires_lease=True,
            ),
            execute_container_place,
        ),
    ]
    ids: list[str] = []
    for manifest, fn in specs:
        registry.register(CallablePlugin(manifest, fn))
        ids.append(manifest.id)
    from .sorting_engine import register_sorting_plugins

    ids.extend(register_sorting_plugins(registry))
    return ids
