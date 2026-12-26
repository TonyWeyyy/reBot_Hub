"""Full-cycle 3D Digital Twin grasp rehearsal planner & kinematic/clearance checker."""

from __future__ import annotations

import math
import time
import uuid
from typing import Any

import numpy as np
from rebot_contracts import GraspCandidate, ObstacleSphere
from rebot_core import PluginExecutionContext, resolve_motion_speed_profile

from .ik_solver import ChainedPinocchioIK


def _resolve_observation_pose_rad(ctx: PluginExecutionContext, params: dict[str, Any]) -> list[float] | None:
    cand = params.get("observation_pose_rad")
    if isinstance(cand, (list, tuple)) and len(cand) == 6:
        return [float(v) for v in cand]
    cfg_store = getattr(ctx, "vision_config_store", None)
    if cfg_store is not None and hasattr(cfg_store, "snapshot"):
        try:
            obs = cfg_store.snapshot().get("observation_pose_rad")
            if isinstance(obs, list) and len(obs) == 6:
                return [float(v) for v in obs]
        except Exception:
            pass
    robot = ctx.profile.primary_robot()
    if robot.home_joints_rad and len(robot.home_joints_rad) == 6:
        return [float(v) for v in robot.home_joints_rad]
    return None


def _append_segment_frames(
    frames: list[dict[str, Any]],
    q_list: list[list[float]],
    tcp_list: list[list[float]],
    *,
    stage: str,
    gripper_deg: float,
    holding: bool,
    speed_rad_s: float,
    t_cursor: list[float],
    prev_q: list[float] | None,
) -> list[float] | None:
    spd = max(0.08, float(speed_rad_s))
    last_q = prev_q
    for q_wp, p_wp in zip(q_list, tcp_list):
        if last_q is not None:
            dq_max = max(abs(float(a) - float(b)) for a, b in zip(q_wp, last_q))
            dt = max(0.03, dq_max / spd)
        else:
            dt = 0.04
        t_cursor[0] += dt
        frames.append(
            {
                "t_s": round(t_cursor[0], 3),
                "stage": stage,
                "q_rad": [round(float(x), 5) for x in q_wp],
                "gripper_deg": round(float(gripper_deg), 1),
                "tcp_pos_m": [round(float(x), 4) for x in p_wp],
                "holding": bool(holding),
            }
        )
        last_q = list(q_wp)
    return last_q


def build_twin_grasp_rehearsal(
    ctx: PluginExecutionContext,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Synthesize a full pick/place Digital Twin ghost-arm rehearsal trajectory without driving real hardware."""
    req = dict(params or {})
    grasp: GraspCandidate | None = None
    req_gid = str(req.get("grasp_id") or "").strip()
    if req_gid:
        grasp = ctx.belief.select_grasp_by_id(req_gid)
    if grasp is None:
        grasp = ctx.belief.selected_grasp
    if grasp is None:
        return {
            "ok": False,
            "error": "no_grasp_selected",
            "summary": "当前没有可用 6-DoF 抓姿候选，请先执行一次视觉识别与抓姿规划。",
        }

    cfg_snap: dict[str, Any] = {}
    if getattr(ctx, "vision_config_store", None) is not None:
        try:
            cfg_snap = ctx.vision_config_store.snapshot()
        except Exception:
            cfg_snap = {}

    req_target = str(req.get("target") or cfg_snap.get("selected_target") or "").strip()
    tgt_obj = ctx.belief.get_object_by_id_or_label(req_target) if req_target else None
    if tgt_obj is None and ctx.belief.detected_objects:
        gx, gy, gz = [float(v) for v in grasp.grasp_pos_m]
        nearest = min(
            ctx.belief.detected_objects,
            key=lambda o: (float(o.position_base_m[0]) - gx) ** 2 + (float(o.position_base_m[1]) - gy) ** 2 + (float(o.position_base_m[2]) - gz) ** 2,
        )
        tgt_obj = nearest
    target_label = tgt_obj.label if tgt_obj is not None else (req_target or "target")
    target_pos_m = (
        [float(v) for v in tgt_obj.position_base_m]
        if tgt_obj is not None
        else [float(v) for v in grasp.grasp_pos_m]
    )
    target_size_m = (
        [float(v) for v in tgt_obj.size_3d_m]
        if tgt_obj is not None
        else [0.055, 0.055, 0.075]
    )

    action_mode = str(req.get("mode") or req.get("action_mode") or cfg_snap.get("action_mode") or "pick_only").strip().lower()
    if action_mode not in ("pick_only", "pick_and_place"):
        action_mode = "pick_only"
    dest_query = str(req.get("destination") or cfg_snap.get("destination") or "tray").strip()
    speed_prof = resolve_motion_speed_profile(req.get("motion_speed") or cfg_snap.get("motion_speed"))
    transit_spd = max(0.10, min(float(speed_prof["transit_rad_s"]), 0.95))
    approach_spd = max(0.08, min(float(speed_prof["approach_rad_s"]), 0.60, transit_spd))
    retreat_spd = max(0.10, min(float(speed_prof["retreat_rad_s"]), 0.85, transit_spd))

    robot = ctx.profile.primary_robot()
    ee = robot.end_effector
    open_deg = float(ee.open_deg)
    closed_deg = float(ee.closed_deg)
    grip_span = max(1.0, open_deg - closed_deg)
    hold_deg = float(closed_deg + float(np.clip(float(grasp.width_m) / 0.085, 0.08, 0.90)) * grip_span)

    ik = ChainedPinocchioIK(ctx.profile)
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    q_start = np.asarray(st.q_act_rad[:6], dtype=np.float64)
    obs_q_list = _resolve_observation_pose_rad(ctx, req)

    include_observe = bool(req.get("include_observe_move", False))
    frames: list[dict[str, Any]] = []
    t_cursor = [0.0]
    p_start, _, _ = ik.dyn.fk_and_jacobian(q_start)
    q_cursor = q_start.copy()
    prev_q_frame: list[float] | None = None

    # Record initial frame
    frames.append(
        {
            "t_s": 0.0,
            "stage": "observe" if include_observe else "pregrasp",
            "q_rad": [round(float(x), 5) for x in q_start],
            "gripper_deg": round(open_deg, 1),
            "tcp_pos_m": [round(float(x), 4) for x in p_start],
            "holding": False,
        }
    )
    prev_q_frame = list(frames[-1]["q_rad"])

    if include_observe and obs_q_list is not None:
        obs_arr = np.asarray(obs_q_list, dtype=np.float64)
        if float(np.max(np.abs(obs_arr - q_start))) > 0.08:
            if not ik.segment_clear(q_start, obs_arr):
                return {"ok": False, "error": "observe_collision", "summary": f"观察位路径自碰撞 {ik.last_collision}"}
            q_obs, p_obs = ik.interpolate_chain([q_start, obs_arr], steps_per_segment=10)
            prev_q_frame = _append_segment_frames(
                frames,
                q_obs,
                p_obs,
                stage="observe",
                gripper_deg=open_deg,
                holding=False,
                speed_rad_s=transit_spd,
                t_cursor=t_cursor,
                prev_q=prev_q_frame,
            )
            q_cursor = obs_arr.copy()

    # Solve pick IK chain: pregrasp -> grasp -> lift (retreat)
    ok_pick = False
    pick_knots: list[np.ndarray] = []
    pick_err = float("inf")
    for pos_tol, rot_tol in ((0.012, 0.15), (0.018, 0.22), (0.025, 0.30)):
        ok_pick, pick_knots, pick_err = ik.check_chain(
            [
                (grasp.pregrasp_pos_m, grasp.quat_wxyz),
                (grasp.grasp_pos_m, grasp.quat_wxyz),
                (grasp.retreat_pos_m, grasp.quat_wxyz),
            ],
            q_seed=q_cursor,
            pos_tol_m=pos_tol,
            rot_tol_rad=rot_tol,
        )
        if ok_pick:
            break
    if not ok_pick or len(pick_knots) < 3:
        return {
            "ok": False,
            "error": "pick_ik_unreachable",
            "summary": f"数字孪生预演 IK 求解失败：抓姿 {grasp.grasp_id} 超出关节连续可达域（残差 {pick_err * 1000:.1f} mm）。",
        }

    q_pre, tcp_pre = ik.interpolate_chain([q_cursor, pick_knots[0]], steps_per_segment=12)
    q_grp, tcp_grp = ik.interpolate_chain([pick_knots[0], pick_knots[1]], steps_per_segment=9)
    q_lft, tcp_lft = ik.interpolate_chain([pick_knots[1], pick_knots[2]], steps_per_segment=8)

    prev_q_frame = _append_segment_frames(
        frames, q_pre, tcp_pre, stage="pregrasp", gripper_deg=open_deg, holding=False,
        speed_rad_s=transit_spd, t_cursor=t_cursor, prev_q=prev_q_frame,
    )
    prev_q_frame = _append_segment_frames(
        frames, q_grp, tcp_grp, stage="grasp", gripper_deg=open_deg, holding=False,
        speed_rad_s=approach_spd, t_cursor=t_cursor, prev_q=prev_q_frame,
    )

    # Close gripper on target
    p_grasp_fk, _, _ = ik.dyn.fk_and_jacobian(pick_knots[1])
    for step_i in range(1, 5):
        frac = step_i / 4.0
        g_now = open_deg + (hold_deg - open_deg) * frac
        t_cursor[0] += 0.12
        frames.append(
            {
                "t_s": round(t_cursor[0], 3),
                "stage": "close",
                "q_rad": [round(float(x), 5) for x in pick_knots[1]],
                "gripper_deg": round(float(g_now), 1),
                "tcp_pos_m": [round(float(x), 4) for x in p_grasp_fk],
                "holding": bool(step_i >= 3),
            }
        )
    prev_q_frame = list(frames[-1]["q_rad"])

    prev_q_frame = _append_segment_frames(
        frames, q_lft, tcp_lft, stage="lift", gripper_deg=hold_deg, holding=True,
        speed_rad_s=retreat_spd, t_cursor=t_cursor, prev_q=prev_q_frame,
    )

    tcp_path_pick = tcp_pre + tcp_grp + tcp_lft
    tcp_path_place: list[list[float]] = []
    place_pos_m: list[float] | None = None
    place_err = 0.0

    cfg_store = getattr(ctx, "vision_config_store", None)
    cfg_snap = cfg_store.snapshot() if cfg_store is not None and hasattr(cfg_store, "snapshot") else {}
    table_clearance_m = float(
        req.get("table_clearance_m", cfg_snap.get("table_clearance_m", robot.safety_shield.table_clearance_m))
    )
    table_clearance_mm = round(table_clearance_m * 1000.0, 1)

    if action_mode == "pick_and_place":
        place_pos_param = req.get("place_pos_m")
        if isinstance(place_pos_param, (list, tuple)) and len(place_pos_param) == 3:
            px, py, pz = [float(v) for v in place_pos_param]
        else:
            dest_obj = ctx.belief.get_object_by_id_or_label(dest_query)
            if dest_obj is not None:
                dx, dy, dz = dest_obj.position_base_m
                px, py, pz = float(dx), float(dy), max(0.04, float(dz) + 0.5 * float(dest_obj.size_3d_m[2]) + 0.015)
            else:
                px, py, pz = (0.24, -0.15, 0.055)
        raw_place_off = req.get("place_xyz_offset_m", cfg_snap.get("place_xyz_offset_m", [0.0, 0.0, 0.0]))
        if isinstance(raw_place_off, (list, tuple)) and len(raw_place_off) == 3:
            px += max(-0.08, min(0.08, float(raw_place_off[0])))
            py += max(-0.08, min(0.08, float(raw_place_off[1])))
            pz += max(-0.08, min(0.08, float(raw_place_off[2])))
        shield_cfg = robot.safety_shield
        min_place_z = max(0.02, float(shield_cfg.table_z_m) + table_clearance_m + 0.01)
        rim_clearance = float(req.get("rim_clearance_m", 0.10))
        place_z = max(min_place_z, pz)
        pre_place = (px, py, min(0.45, place_z + rim_clearance))
        place_pt = (px, py, place_z)
        retreat_place = (px, py, min(0.45, place_z + rim_clearance))
        place_pos_m = [round(px, 4), round(py, 4), round(place_z, 4)]

        ok_pl, pl_knots, place_err = ik.check_chain(
            [(pre_place, grasp.quat_wxyz), (place_pt, grasp.quat_wxyz), (retreat_place, grasp.quat_wxyz)],
            q_seed=pick_knots[2],
            pos_tol_m=0.035,
            rot_tol_rad=0.28,
        )
        if not ok_pl:
            ok_pl, pl_knots, place_err = ik.check_chain(
                [(pre_place, None), (place_pt, None), (retreat_place, None)],
                q_seed=pick_knots[2],
                pos_tol_m=0.035,
            )
        if not ok_pl or len(pl_knots) < 3:
            return {
                "ok": False,
                "error": "place_ik_unreachable",
                "summary": f"数字孪生预演放置 IK 失败：目标放置点 ({px:.2f}, {py:.2f}, {place_z:.2f}) 不可达（残差 {place_err * 1000:.1f} mm）。",
            }

        q_tr, tcp_tr = ik.interpolate_chain([pick_knots[2], pl_knots[0]], steps_per_segment=12)
        q_pl, tcp_pl = ik.interpolate_chain([pl_knots[0], pl_knots[1]], steps_per_segment=8)
        q_rp, tcp_rp = ik.interpolate_chain([pl_knots[1], pl_knots[2]], steps_per_segment=8)

        prev_q_frame = _append_segment_frames(
            frames, q_tr, tcp_tr, stage="transit", gripper_deg=hold_deg, holding=True,
            speed_rad_s=transit_spd, t_cursor=t_cursor, prev_q=prev_q_frame,
        )
        prev_q_frame = _append_segment_frames(
            frames, q_pl, tcp_pl, stage="place", gripper_deg=hold_deg, holding=True,
            speed_rad_s=approach_spd, t_cursor=t_cursor, prev_q=prev_q_frame,
        )

        p_place_fk, _, _ = ik.dyn.fk_and_jacobian(pl_knots[1])
        for step_i in range(1, 5):
            frac = step_i / 4.0
            g_now = hold_deg + (open_deg - hold_deg) * frac
            t_cursor[0] += 0.12
            frames.append(
                {
                    "t_s": round(t_cursor[0], 3),
                    "stage": "open",
                    "q_rad": [round(float(x), 5) for x in pl_knots[1]],
                    "gripper_deg": round(float(g_now), 1),
                    "tcp_pos_m": [round(float(x), 4) for x in p_place_fk],
                    "holding": bool(step_i < 2),
                }
            )
        prev_q_frame = list(frames[-1]["q_rad"])

        prev_q_frame = _append_segment_frames(
            frames, q_rp, tcp_rp, stage="retreat", gripper_deg=open_deg, holding=False,
            speed_rad_s=retreat_spd, t_cursor=t_cursor, prev_q=prev_q_frame,
        )
        tcp_path_place = tcp_tr + tcp_pl + tcp_rp

        if obs_q_list is not None:
            if not ik.segment_clear(pl_knots[2], obs_q_list):
                return {"ok": False, "error": "observe_collision", "summary": f"观察位路径自碰撞 {ik.last_collision}"}
            q_ret, tcp_ret = ik.interpolate_chain([pl_knots[2], np.asarray(obs_q_list, dtype=np.float64)], steps_per_segment=10)
            prev_q_frame = _append_segment_frames(
                frames, q_ret, tcp_ret, stage="return_observe", gripper_deg=open_deg, holding=False,
                speed_rad_s=transit_spd, t_cursor=t_cursor, prev_q=prev_q_frame,
            )
    else:
        if obs_q_list is not None:
            if not ik.segment_clear(pick_knots[2], obs_q_list):
                return {"ok": False, "error": "observe_collision", "summary": f"观察位路径自碰撞 {ik.last_collision}"}
            q_ret, tcp_ret = ik.interpolate_chain([pick_knots[2], np.asarray(obs_q_list, dtype=np.float64)], steps_per_segment=10)
            prev_q_frame = _append_segment_frames(
                frames, q_ret, tcp_ret, stage="return_observe", gripper_deg=hold_deg, holding=True,
                speed_rad_s=transit_spd, t_cursor=t_cursor, prev_q=prev_q_frame,
            )

    # Safety & clearance audit over every trajectory frame
    table_z_m = float(robot.safety_shield.table_z_m)
    min_joint_margin_rad = float("inf")
    worst_joint_idx = 0
    min_table_clearance_m = float("inf")
    min_obs_clearance_m = float("inf")

    # Exclude target & destination volumes from obstacle clearance warnings
    spheres: list[ObstacleSphere] = []
    for sp in ctx.belief.obstacles.spheres:
        sc = np.asarray(sp.center_m, dtype=np.float64)
        if float(np.linalg.norm(sc - np.asarray(target_pos_m, dtype=np.float64))) < 0.06:
            continue
        if place_pos_m is not None and float(np.linalg.norm(sc - np.asarray(place_pos_m, dtype=np.float64))) < 0.06:
            continue
        spheres.append(sp)

    for fr in frames:
        q_arr = np.asarray(fr["q_rad"], dtype=np.float64)
        p_arr = np.asarray(fr["tcp_pos_m"], dtype=np.float64)
        margins = np.minimum(q_arr - ik.q_min, ik.q_max - q_arr)
        j_idx = int(np.argmin(margins))
        j_m = float(margins[j_idx])
        if j_m < min_joint_margin_rad:
            min_joint_margin_rad = j_m
            worst_joint_idx = j_idx + 1
        tbl_clr = float(p_arr[2]) - table_z_m
        if tbl_clr < min_table_clearance_m:
            min_table_clearance_m = tbl_clr
        for sp in spheres:
            d_obs = float(np.linalg.norm(p_arr - np.asarray(sp.center_m, dtype=np.float64))) - float(sp.radius_m)
            if d_obs < min_obs_clearance_m:
                min_obs_clearance_m = d_obs

    ik_max_err_mm = round(max(pick_err, place_err) * 1000.0, 2)
    min_joint_margin_deg = round(math.degrees(min_joint_margin_rad), 1)
    min_table_clearance_mm = round(min_table_clearance_m * 1000.0, 1)
    min_obs_clearance_mm = round(min_obs_clearance_m * 1000.0, 1) if spheres and math.isfinite(min_obs_clearance_m) else None

    warnings: list[str] = []
    if min_joint_margin_deg < 3.0:
        warnings.append(f"J{worst_joint_idx} 距安全软限位仅 {min_joint_margin_deg:.1f}°")
    if min_table_clearance_mm < table_clearance_mm:
        warnings.append(f"TCP 距桌面最低余量 {min_table_clearance_mm:.1f} mm（低于安全底线 {table_clearance_mm:.0f} mm）")
    if min_obs_clearance_mm is not None and min_obs_clearance_mm < 15.0:
        warnings.append(f"轨迹距周边障碍物最近 {min_obs_clearance_mm:.1f} mm")
    if ik_max_err_mm > 15.0:
        warnings.append(f"末端 IK 残差偏大 ({ik_max_err_mm:.1f} mm)")

    passed = (ik_max_err_mm <= 35.0) and (min_joint_margin_deg >= 0.5) and (min_table_clearance_mm >= -5.0)

    rehearsal_plan: dict[str, Any] = {
        "rehearsal_id": f"reh_{uuid.uuid4().hex[:8]}",
        "created_at": time.time(),
        "algorithm": grasp.planner_layer,
        "grasp_id": grasp.grasp_id,
        "target_label": target_label,
        "destination": dest_query if action_mode == "pick_and_place" else "",
        "mode": action_mode,
        "motion_speed": str(speed_prof["key"]),
        "motion_speed_label": str(speed_prof["label"]),
        "total_duration_s": round(t_cursor[0], 2),
        "target_pos_m": [round(float(v), 4) for v in target_pos_m],
        "target_size_m": [round(float(v), 4) for v in target_size_m],
        "place_pos_m": place_pos_m,
        "pregrasp_pos_m": [round(float(v), 4) for v in grasp.pregrasp_pos_m],
        "grasp_pos_m": [round(float(v), 4) for v in grasp.grasp_pos_m],
        "quat_wxyz": [round(float(v), 5) for v in grasp.quat_wxyz],
        "width_m": round(float(grasp.width_m), 4),
        "tcp_path_pick": [[round(float(v), 4) for v in p] for p in tcp_path_pick],
        "tcp_path_place": [[round(float(v), 4) for v in p] for p in tcp_path_place],
        "frames": frames,
        "safety_check": {
            "passed": passed,
            "ik_max_pos_err_mm": ik_max_err_mm,
            "min_joint_margin_deg": min_joint_margin_deg,
            "worst_joint_idx": worst_joint_idx,
            "min_table_clearance_mm": min_table_clearance_mm,
            "min_obstacle_clearance_mm": min_obs_clearance_mm,
            "warnings": warnings,
        },
    }

    ctx.belief.set_twin_rehearsal(rehearsal_plan)
    ctx.belief.set_shadow_trajectory(
        [f["q_rad"] for f in frames],
        [f["tcp_pos_m"] for f in frames],
    )
    status_txt = "体检通过" if passed else "发现风险提示"
    summary = (
        f"3D 孪生预演已生成（{target_label}"
        + (f" → {dest_query}" if action_mode == "pick_and_place" else "")
        + f" · {grasp.planner_layer.upper()} · {len(frames)} 帧 / {t_cursor[0]:.1f}s · {status_txt}）"
    )
    return {"ok": True, "rehearsal": rehearsal_plan, "summary": summary}
