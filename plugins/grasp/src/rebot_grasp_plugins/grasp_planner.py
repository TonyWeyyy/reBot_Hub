"""3-layer fault-tolerant grasp planner: SideCup oblique hollow-cup -> AnyGrasp (optional) -> OBB geometric fallback."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from rebot_contracts import DetectedObject, GraspCandidate, log_hub_event
from rebot_core import PluginExecutionContext, PluginResult

from .deep_grasp_estimators import (
    AlgorithmUnavailableError,
    estimate_anygrasp_grasps,
    estimate_graspnet_grasps,
    estimate_obb_grasps,
    estimate_sidecup_grasps,
    symmetric_gripper_quat_wxyz,
)
from .ik_solver import ChainedPinocchioIK, joint_travel_cost, quat_wxyz_to_rot

UPRIGHT_CUP_KEYWORDS = ("cup", "mug", "paper_cup", "paper cup", "coffee cup", "coffee", "杯")
_LAST_EMPTY_LOG_TS: dict[str, float] = {}
_EMPTY_LOG_COOLDOWN_S = 15.0


def _is_cup_candidate_label(obj: DetectedObject) -> bool:
    lbl = obj.label.lower()
    return any(k in lbl for k in UPRIGHT_CUP_KEYWORDS)


def _obstacle_clearance_score(
    pos_m: tuple[float, float, float],
    ctx: PluginExecutionContext,
) -> float:
    p = np.asarray(pos_m, dtype=np.float64)
    min_clear = 0.25
    for sp in ctx.belief.obstacles.spheres:
        d = float(np.linalg.norm(p - np.asarray(sp.center_m))) - sp.radius_m
        min_clear = min(min_clear, d)
    return float(np.clip(min_clear / 0.15, 0.0, 1.0))


# Authoritative V13.1 SEN0705 fingertip pad geometry (along +TCP_X from gripper_end)
V13_PAD_MIN_X = 0.00006
V13_PAD_CENTER_X = 0.01156
V13_PAD_MAX_X = 0.02306
V13_TIP_X = 0.02406


def _select_target_object(
    ctx: PluginExecutionContext,
    target_query: str,
    exclude_destination: str,
) -> DetectedObject | None:
    if target_query:
        return ctx.belief.get_object_by_id_or_label(target_query)
    objs = list(ctx.belief.detected_objects)
    if not objs:
        return None
    if exclude_destination:
        non_dest = [o for o in objs if o.label.strip().lower() != exclude_destination]
        if non_dest:
            return non_dest[0]
    return objs[0]


def plan_grasp_candidates(
    ctx: PluginExecutionContext,
    params: dict[str, Any],
) -> PluginResult:
    """Plan IK-verified 6-DoF grasp candidates using strict selected algorithm (obb | graspnet | anygrasp) + optional SideCup."""
    cfg_store = getattr(ctx, "vision_config_store", None)
    cfg_snap = cfg_store.snapshot() if cfg_store is not None and hasattr(cfg_store, "snapshot") else {}

    target_query = str(params.get("target", "")).strip()
    is_mock_sensors = bool(getattr(ctx.bridge, "mock_sensors", True))
    if not target_query and not is_mock_sensors and not bool(params.get("allow_auto_select", False)):
        return PluginResult(
            ok=False,
            summary="请先手动输入或点选抓取目标标签（系统不会自动填选目标）",
            error="target_required",
        )
    exclude_dest = str(params.get("exclude_destination") or "").strip().lower()
    if not exclude_dest and cfg_snap.get("action_mode") == "pick_and_place":
        exclude_dest = str(cfg_snap.get("destination") or "").strip().lower()

    target_obj = _select_target_object(ctx, target_query, exclude_dest)
    if target_obj is None:
        if target_query and ctx.belief.detected_objects:
            seen_lbls = ", ".join(f"#{o.obj_id}:{o.label}" for o in ctx.belief.detected_objects[:8])
            summary_msg = f"未在当前画面找到目标 '{target_query}'（当前检测到: {seen_lbls}）"
        else:
            summary_msg = "No target object in BeliefStore; run perception.detect_scene first"
        return PluginResult(
            ok=False,
            summary=summary_msg,
            error="no_target_object",
        )

    explicit_alg = params.get("algorithm")
    has_explicit_or_cfg = (explicit_alg is not None) or bool(cfg_snap)
    requested_alg = str(explicit_alg or cfg_snap.get("grasp_algorithm") or "obb").strip().lower()
    if requested_alg not in ("obb", "graspnet", "anygrasp"):
        return PluginResult(
            ok=False,
            summary=f"Unsupported grasp algorithm '{requested_alg}'; must be obb, graspnet, or anygrasp",
            error="unsupported_grasp_algorithm",
        )

    # Default SideCup on unless explicitly disabled by params/config
    if "use_sidecup" in params and params["use_sidecup"] is not None:
        use_sidecup = bool(params["use_sidecup"])
    elif has_explicit_or_cfg:
        use_sidecup = bool(cfg_snap.get("use_sidecup", True))
    else:
        use_sidecup = True

    ik = ChainedPinocchioIK(ctx.profile)
    shield_cfg = ctx.profile.primary_robot().safety_shield
    table_clearance_m = float(params.get("table_clearance_m", cfg_snap.get("table_clearance_m", shield_cfg.table_clearance_m)))
    min_grasp_z = max(0.012, float(shield_cfg.table_z_m) + table_clearance_m)
    grasp_xyz_off = np.asarray(params.get("grasp_xyz_offset_m", cfg_snap.get("grasp_xyz_offset_m", [0.0, 0.0, 0.0])), dtype=np.float64).reshape(3)
    grasp_depth_bias_m = float(params.get("grasp_depth_bias_m", cfg_snap.get("grasp_depth_bias_m", 0.0)))

    cam_id = str(params.get("cam_id", "wrist_rgbd"))
    use_fusion = bool(params.get("use_depth_fusion", False))
    if use_fusion and hasattr(ctx.bridge, "read_camera_fused"):
        frame = ctx.bridge.read_camera_fused(cam_id, frames=int(params.get("depth_fusion_frames", 3)))
    else:
        frame = ctx.bridge.read_camera(cam_id)
    color_rgb = frame[0] if frame is not None else None
    depth_m = frame[1] if frame is not None else None
    meta = frame[2] if frame is not None else ctx.belief.camera_metas.get(cam_id)
    seg_mask = ctx.belief.get_detection_mask(target_obj.obj_id)
    from rebot_contracts import v13 as _v13
    has_v13 = bool(_v13.installed(ctx.profile))
    # Align object midpoint onto SEN0705 fingertip pad center (+11.56 mm from gripper_end)
    v13_pad_offset_m = V13_PAD_CENTER_X if has_v13 else 0.0

    raw_candidates: list[GraspCandidate] = []
    sidecup_diag: dict[str, Any] = {}
    obb_diag: dict[str, Any] = {}
    if use_sidecup and _is_cup_candidate_label(target_obj):
        raw_candidates.extend(
            estimate_sidecup_grasps(
                target_obj,
                depth_m=depth_m,
                seg_mask=seg_mask,
                meta=meta,
                min_grasp_z=min_grasp_z,
                obstacle_clear_fn=lambda p: _obstacle_clearance_score(p, ctx),
                allow_synthetic_fallback=is_mock_sensors,
                sensor_pad_offset_m=v13_pad_offset_m,
                radial_bias_m=0.0,
                diag_out=sidecup_diag,
            )
        )

    vis_out: dict[str, Any] = {}
    try:
        if requested_alg == "graspnet":
            alg_cands = estimate_graspnet_grasps(
                target_obj,
                depth_m=depth_m,
                seg_mask=seg_mask,
                meta=meta,
                min_grasp_z=min_grasp_z,
                color_rgb=color_rgb,
                vis_out=vis_out,
                v13_pad_offset_m=v13_pad_offset_m,
            )
        elif requested_alg == "anygrasp":
            alg_cands = estimate_anygrasp_grasps(
                target_obj,
                depth_m=depth_m,
                seg_mask=seg_mask,
                meta=meta,
                min_grasp_z=min_grasp_z,
                color_rgb=color_rgb,
                vis_out=vis_out,
                v13_pad_offset_m=v13_pad_offset_m,
            )
        else:
            alg_cands = estimate_obb_grasps(
                target_obj,
                depth_m=depth_m,
                seg_mask=seg_mask,
                meta=meta,
                min_grasp_z=min_grasp_z,
                obstacle_clear_fn=lambda p: _obstacle_clearance_score(p, ctx),
                allow_synthetic_fallback=is_mock_sensors,
                diag_out=obb_diag,
                v13_pad_offset_m=v13_pad_offset_m,
            )
    except AlgorithmUnavailableError as exc:
        if not raw_candidates:
            ctx.belief.update_grasps([])
            hint = "；若为 License 过期或无效，请在视觉抓取面板切换为 OBB 几何规划引擎" if requested_alg == "anygrasp" else ""
            return PluginResult(
                ok=False,
                summary=f"[{requested_alg}] 引擎不可用: {exc}{hint}",
                error=f"{requested_alg}_unavailable",
                data={
                    "target_label": target_obj.label,
                    "algorithm_requested": requested_alg,
                    "algorithm_used": requested_alg,
                    "use_sidecup": use_sidecup,
                    "raw_candidate_count": 0,
                    "ik_feasible_count": 0,
                    "diagnostic": str(exc),
                },
            )
        alg_cands = []

    raw_candidates.extend(alg_cands)
    # Apply user interactive XYZ compensation + depth bias + tip-aware table clearance
    if float(np.linalg.norm(grasp_xyz_off)) > 1e-6 or abs(grasp_depth_bias_m) > 1e-6 or has_v13:
        adjusted_cands: list[GraspCandidate] = []
        table_floor_tip = float(shield_cfg.table_z_m) + table_clearance_m
        for cand in raw_candidates:
            w, x, y, z = cand.quat_wxyz
            # TCP_X axis (first column of rotation matrix from quaternion)
            tcp_x = np.array(
                [
                    1.0 - 2.0 * (y * y + z * z),
                    2.0 * (x * y + z * w),
                    2.0 * (x * z - y * w),
                ],
                dtype=np.float64,
            )
            delta = grasp_xyz_off + tcp_x * grasp_depth_bias_m
            gp = np.asarray(cand.grasp_pos_m, dtype=np.float64) + delta
            # Tip-aware clearance: p_tcp.z + V13_TIP_X * tcp_x.z >= table_z + table_clearance_m
            tip_ext = V13_TIP_X if has_v13 else 0.0
            tip_z = float(gp[2] + tip_ext * tcp_x[2])
            if tip_z < table_floor_tip:
                lift = table_floor_tip - tip_z
                gp[2] += lift
                delta[2] += lift
            pp = np.asarray(cand.pregrasp_pos_m, dtype=np.float64) + delta
            rp = np.asarray(cand.retreat_pos_m, dtype=np.float64) + delta
            adjusted_cands.append(
                cand.model_copy(
                    update={
                        "pregrasp_pos_m": tuple(round(float(v), 4) for v in pp),
                        "grasp_pos_m": tuple(round(float(v), 4) for v in gp),
                        "retreat_pos_m": tuple(round(float(v), 4) for v in rp),
                    }
                )
            )
        raw_candidates = adjusted_cands
    raw_count = len(raw_candidates)
    if not raw_candidates:
        if vis_out:
            vis_out["selected_grasp_idx"] = -1
            ctx.belief.update_grasp_vis_snapshot(vis_out)
        ctx.belief.update_grasps([])
        reason_parts: list[str] = []
        if sidecup_diag.get("reason"):
            sc_detail = str(sidecup_diag["reason"])
            if "mid_width_m" in sidecup_diag:
                sc_detail += f"(width={sidecup_diag['mid_width_m']*1000:.0f}mm)"
            if "cup_height_m" in sidecup_diag:
                sc_detail += f"(height={sidecup_diag['cup_height_m']*1000:.0f}mm)"
            if "r_xy_m" in sidecup_diag:
                sc_detail += f"(r_xy={sidecup_diag['r_xy_m']:.3f}m)"
            reason_parts.append(f"sidecup:{sc_detail}")
        if obb_diag.get("reject_reasons"):
            reason_parts.append("obb:" + ",".join(str(r) for r in obb_diag["reject_reasons"]))
        detail_msg = "；".join(reason_parts) or f"{requested_alg} 在当前视角/深度点云下未产出候选"
        _now_mono = time.monotonic()
        _log_key = f"{target_obj.label}:{requested_alg}:{detail_msg[:80]}"
        if _now_mono - _LAST_EMPTY_LOG_TS.get(_log_key, -999.0) >= _EMPTY_LOG_COOLDOWN_S:
            _LAST_EMPTY_LOG_TS[_log_key] = _now_mono
            if len(_LAST_EMPTY_LOG_TS) > 64:
                _LAST_EMPTY_LOG_TS.clear()
            log_hub_event(
                "grasp",
                "grasp_plan_empty",
                level="WARNING",
                summary=f"[{requested_alg}] 未生成有效抓姿候选 ({target_obj.label}): {detail_msg}",
                data={
                    "target_label": target_obj.label,
                    "target_pos_base_m": list(target_obj.position_base_m),
                    "target_size_3d_m": list(target_obj.size_3d_m),
                    "algorithm_requested": requested_alg,
                    "sidecup_diag": sidecup_diag,
                    "obb_diag": obb_diag,
                },
            )
        return PluginResult(
            ok=False,
            summary=f"[{requested_alg}] 未生成有效抓姿候选 ({target_obj.label}): {detail_msg}",
            error="no_grasp_candidates",
            data={
                "target_label": target_obj.label,
                "algorithm_requested": requested_alg,
                "algorithm_used": requested_alg,
                "use_sidecup": use_sidecup,
                "raw_candidate_count": 0,
                "ik_feasible_count": 0,
                "sidecup_diag": sidecup_diag,
                "obb_diag": obb_diag,
                "diagnostic": f"目标={target_obj.label} pos={target_obj.position_base_m} -> {detail_msg}",
            },
        )

    raw_candidates.sort(key=lambda c: c.score, reverse=True)
    # Filter candidates through strict 3-waypoint 6-DoF Pinocchio IK reachability (checking symmetric 180-deg roll twin)
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    ik_feasible: list[tuple[float, GraspCandidate, list[np.ndarray], float]] = []
    for pos_tol, rot_tol in ((0.010, 0.12), (0.016, 0.18)):
        for cand in raw_candidates[:24]:
            alt_quat = symmetric_gripper_quat_wxyz(cand.quat_wxyz)
            best_knots: list[np.ndarray] | None = None
            best_err = float("inf")
            best_quat = cand.quat_wxyz
            best_travel = float("inf")
            for q_try in (cand.quat_wxyz, alt_quat):
                ok_ch, cand_knots, err_pos = ik.check_chain(
                    [(cand.pregrasp_pos_m, q_try), (cand.grasp_pos_m, q_try), (cand.retreat_pos_m, q_try)],
                    q_seed=st.q_act_rad,
                    pos_tol_m=pos_tol,
                    rot_tol_rad=rot_tol,
                )
                if ok_ch:
                    trv = joint_travel_cost(st.q_act_rad, cand_knots)
                    if best_knots is None or trv < best_travel:
                        best_knots = cand_knots
                        best_err = err_pos
                        best_quat = q_try
                        best_travel = trv
            if best_knots is not None:
                cand_use = cand if best_quat == cand.quat_wxyz else cand.model_copy(update={"quat_wxyz": best_quat})
                R_g = quat_wxyz_to_rot(cand_use.quat_wxyz)
                tilt_deg = float(np.degrees(np.arccos(np.clip(float(np.dot(R_g[:, 0], [0.0, 0.0, -1.0])), -1.0, 1.0))))
                composite = float(cand_use.score) - 0.05 * (tilt_deg / 90.0) - 0.02 * best_travel
                ik_feasible.append((composite, cand_use, best_knots, best_err))
        if ik_feasible:
            break

    if not ik_feasible:
        if vis_out:
            vis_out["selected_grasp_idx"] = -1
            ctx.belief.update_grasp_vis_snapshot(vis_out)
        ctx.belief.update_grasps([])
        return PluginResult(
            ok=False,
            summary=f"[{requested_alg}] 生成了 {raw_count} 个抓姿但均超出 B601-RS IK 可达范围 ({target_obj.label})",
            error="ik_unreachable",
            data={
                "target_label": target_obj.label,
                "algorithm_requested": requested_alg,
                "algorithm_used": requested_alg,
                "use_sidecup": use_sidecup,
                "raw_candidate_count": raw_count,
                "ik_feasible_count": 0,
                "diagnostic": f"目标 {target_obj.label} 位于 {target_obj.position_base_m}，{raw_count} 个 {requested_alg} 候选均未通过连续 3 点 IK 检查",
            },
        )

    ik_feasible.sort(key=lambda item: item[0], reverse=True)
    feasible_cands = [c for _, c, _, _ in ik_feasible]
    best_comp, best, knots, best_pos_err = ik_feasible[0]
    if vis_out:
        id_map = vis_out.get("cand_id_to_gg_idx") or {}
        vis_out["selected_grasp_idx"] = int(id_map.get(best.grasp_id, 0)) if best.planner_layer == vis_out.get("algorithm") else -1
        ctx.belief.update_grasp_vis_snapshot(vis_out)
    ctx.belief.update_grasps(
        feasible_cands,
        best,
        target_obj_id=target_obj.obj_id,
        target_label=target_obj.label,
    )
    q_traj, tcp_traj = ik.interpolate_chain([st.q_act_rad, *knots], steps_per_segment=10)
    log_hub_event(
        "grasp",
        "grasp_planned",
        level="INFO",
        summary=(
            f"Planned {target_obj.label} via {best.planner_layer}: "
            f"grasp={best.grasp_pos_m} pre={best.pregrasp_pos_m} ik_err={best_pos_err*1000:.1f}mm"
        ),
        data={
            "target_label": target_obj.label,
            "target_pos_base_m": list(target_obj.position_base_m),
            "algorithm_requested": requested_alg,
            "algorithm_used": best.planner_layer,
            "pregrasp_pos_m": list(best.pregrasp_pos_m),
            "grasp_pos_m": list(best.grasp_pos_m),
            "retreat_pos_m": list(best.retreat_pos_m),
            "quat_wxyz": list(best.quat_wxyz),
            "width_m": best.width_m,
            "ik_pos_err_mm": round(best_pos_err * 1000.0, 2),
            "composite_score": round(best_comp, 4),
        },
    )
    return PluginResult(
        ok=True,
        summary=(
            f"Planned {len(feasible_cands)}/{raw_count} grasps for {target_obj.label} via {requested_alg}; "
            f"selected {best.planner_layer} (score={best.score:.2f}, tier={best.recommended_force_tier})"
        ),
        data={
            "target_label": target_obj.label,
            "algorithm_requested": requested_alg,
            "algorithm_used": best.planner_layer,
            "use_sidecup": use_sidecup,
            "raw_candidate_count": raw_count,
            "ik_feasible_count": len(feasible_cands),
            "selected_grasp": best.model_dump(mode="json"),
            "candidates": [c.model_dump(mode="json") for c in feasible_cands],
        },
        shadow_trajectory=q_traj,
        shadow_tcp_path=tcp_traj,
    )
