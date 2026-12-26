"""Operator-paced, non-persisting verification of a gravity motion schedule."""
import threading
import time

import numpy as np

from rebot_contracts import ControlMode, ExecutionMode
from rebot_contracts.gravity_commissioning import MAX_SPEED
from rebot_contracts.workspace import (
    CALIBRATION_VELOCITY_NOISE, CALIBRATION_TRACKING_LEAD_S, CALIBRATION_TRACKING_OFFSET_RAD,
    RIGHT_WALL_ENABLED,
)
from rebot_core import PluginExecutionContext

from .plugin_entry import _measured_state, _run_gravity_comp_test_plugin, _smooth_interp
from .gravity_safety import calibration_segment_safe, plan_leg


def offline_plan_evidence(plan, wall, start):
    """Evaluate every planned calibration leg with the RT stopping predictor."""
    prev = np.asarray(start, float).reshape(6)
    min_clearance = float("inf")
    min_prediction = float("inf")
    max_velocity = 0.0
    evaluated = 0

    def check_leg(target, speed):
        nonlocal prev, min_clearance, min_prediction, max_velocity, evaluated
        target_arr = np.asarray(target, float).reshape(6)
        spd = float(speed)
        res = wall.preview_calibration_segment(prev, target_arr, spd)
        if not res.get("ok"):
            raise ValueError(f"离线预检未通过：{res.get('reason') or '停止余量不足'}")
        min_clearance = min(min_clearance, float(res["min_clearance_m"]))
        min_prediction = min(min_prediction, float(res["predicted_clearance_m"]))
        max_velocity = max(max_velocity, spd)
        evaluated += 1
        prev = target_arr

    for visit in plan["visits"]:
        for leg in visit.get("transit", []):
            check_leg(leg["q"], leg["speed"])
        check_leg(visit["target_q"], visit.get("target_speed", MAX_SPEED))
    for probe in plan.get("probes", []):
        for sign in (1, -1):
            for leg in probe["transit"][str(sign)]:
                check_leg(leg["q"], leg["speed"])
            over = np.asarray(probe["q_rad"], float).copy()
            over[1:5] += sign * .015
            check_leg(over, .04)
            check_leg(probe["q_rad"], .04)
    for legs in plan.get("validation_legs", []):
        for leg in legs:
            check_leg(leg["q"], leg["speed"])
    if not evaluated or not np.isfinite(max_velocity):
        raise ValueError("离线预检未产生有效轨迹评估")
    return {
        "mode": "preview_only",
        "step_count": 0,
        "spot_checked": 0,
        "hover_count": 0,
        "min_clearance_m": float(min_clearance) if np.isfinite(min_clearance) else 1.0,
        "min_prediction_m": float(min_prediction) if np.isfinite(min_prediction) else 1.0,
        "max_velocity_rad_s": float(max_velocity),
    }


def spot_check_steps(plan, wall=None, max_spots=3):
    """Select up to max_spots unique poses closest to the right wall for optional spot-checking."""
    unique = []
    seen_ids = set()
    for visit in plan.get("visits", []):
        q = np.asarray(visit["target_q"], float).reshape(6)
        pid = visit.get("pose_id")
        if pid is not None and pid in seen_ids:
            continue
        if pid is None and any(float(np.max(np.abs(q - old_q))) < 0.05 for old_q, _ in unique):
            continue
        if pid is not None:
            seen_ids.add(pid)
        unique.append((q, float(visit.get("target_speed", 0.20))))
    has_clearances = wall is not None and hasattr(wall, "clearances")
    scored = []
    for q, speed in unique:
        clr = float(wall.clearances(q).min()) if has_clearances else float("inf")
        scored.append((clr, q, speed))
    if has_clearances:
        scored.sort(key=lambda item: item[0])
    chosen = scored[:max(0, int(max_spots))]
    total = len(chosen)
    steps = []
    for i, (clr, q, speed) in enumerate(chosen, 1):
        entry = {
            "q": q.tolist(),
            "speed": min(speed, 0.20),
            "hover": False,
        }
        if has_clearances and np.isfinite(clr):
            clr_mm = clr * 1000.0
            entry["clearance_mm"] = round(clr_mm, 1)
            entry["label"] = f"边界抽检 {i}/{total} · 右墙净距 {clr_mm:.0f} mm"
        else:
            entry["label"] = f"边界抽检 {i}/{total}"
        steps.append(entry)
    return steps


def field_steps(plan):
    """Each entry requires a separate operator action. No candidate is applied."""
    steps = []

    def motion(q, speed, label):
        steps.append({"q": list(q), "speed": float(speed), "label": label, "hover": False})

    for i, visit in enumerate(plan["visits"], 1):
        for leg in visit["transit"]:
            motion(leg["q"], leg["speed"], f"停靠 {i} · 过渡")
        motion(visit["target_q"], visit["target_speed"], f"停靠 {i}")
    for i, probe in enumerate(plan["probes"], 1):
        for sign in (1, -1):
            for leg in probe["transit"][str(sign)]:
                motion(leg["q"], leg["speed"], f"精校 {i} · {sign:+d} 过渡")
            over = np.asarray(probe["q_rad"], float).copy()
            over[1:5] += sign * .015
            motion(over, .04, f"精校 {i} · {sign:+d} 越位")
            motion(probe["q_rad"], .04, f"精校 {i} · {sign:+d} 返回")
    for i, legs in enumerate(plan["validation_legs"], 1):
        for leg in legs[:-1]:
            motion(leg["q"], leg["speed"], f"悬停 {i} · 过渡")
        leg = legs[-1]
        steps.append({"q": list(leg["q"]), "speed": float(leg["speed"]),
                      "label": f"悬停 {i}", "hover": True})
    return steps


def run_field_step(bridge, profile, belief, vram, step, cancel, wall, checker, expected_safety_epoch=None):
    """Execute one acknowledged leg while recording fresh feedback and guard status."""
    epoch = (bridge.get_safety_status().safety_fault_epoch if expected_safety_epoch is None
             else expected_safety_epoch)
    ctx = PluginExecutionContext(bridge=bridge, profile=profile, belief=belief, vram=vram,
                                 execution_mode=ExecutionMode.REAL_STEP, cancel_event=cancel,
                                 prepared_gravity_plan={"fault_epoch": epoch})
    start = _measured_state(ctx)
    use_dynamic_legs = (
        not step.get("hover")
        and hasattr(checker, "q_lo")
        and hasattr(checker, "q_hi")
        and hasattr(wall, "preview_calibration_segment")
    )
    if use_dynamic_legs:
        saved_lo, saved_hi = np.asarray(checker.q_lo, float).copy(), np.asarray(checker.q_hi, float).copy()
        try:
            planned_legs = plan_leg(
                wall, checker, start.q_act_rad, step["q"], step["speed"],
                allow_via=True, allow_start_at_limit=True,
            )
        finally:
            checker.q_lo, checker.q_hi = saved_lo, saved_hi
    else:
        if not calibration_segment_safe(checker, start.q_act_rad, step["q"]):
            raise RuntimeError("实测起点的自碰撞路径检查未通过")
        planned_legs = [{"q": step["q"], "speed": step["speed"]}]
    done = threading.Event()
    samples = {"count": 0, "min_clearance_m": float("inf"), "min_prediction_m": float("inf"),
               "max_velocity_rad_s": 0., "error": ""}

    def observe():
        try:
            while not done.is_set():
                st = _measured_state(ctx)
                status = bridge.get_safety_status()
                if (status.safety_fault_epoch != epoch or status.estop_latched or status.m6_fault_latched or status.bus_released
                        or status.can_error or not status.can_feedback_fresh
                        or status.can_feedback_count != 7):
                    raise RuntimeError("保护触发或七轴反馈异常")
                q = np.asarray(st.q_act_rad, float)
                dq = np.asarray(st.dq_act_rad_s, float)
                if np.max(np.abs(dq)) > MAX_SPEED + CALIBRATION_VELOCITY_NOISE:
                    raise RuntimeError("关节速度超出标定预检范围")
                if not step["hover"] and np.max(np.abs(q - np.asarray(st.q_cmd_rad, float))) > (
                        MAX_SPEED * CALIBRATION_TRACKING_LEAD_S + CALIBRATION_TRACKING_OFFSET_RAD):
                    raise RuntimeError("跟踪偏差超出标定预检范围")
                _, _, predicted, _ = wall.predict(q, dq, np.asarray(st.q_cmd_rad, float), np.zeros(6), .005)
                clearance = float(wall.clearances(q).min())
                if not np.isfinite([clearance, predicted, *dq]).all() or (RIGHT_WALL_ENABLED and predicted <= wall.margin):
                    raise RuntimeError("停止预测余量不足")
                samples["count"] += 1
                samples["min_clearance_m"] = min(samples["min_clearance_m"], clearance)
                samples["min_prediction_m"] = min(samples["min_prediction_m"], predicted)
                samples["max_velocity_rad_s"] = max(samples["max_velocity_rad_s"], float(np.max(np.abs(dq))))
                done.wait(.05)
        except Exception as exc:
            samples["error"] = str(exc)
            cancel.set()
            try:
                bridge.trigger_estop("gravity_field_feedback")
            except Exception:
                pass

    monitor = threading.Thread(target=observe, name="gravity-field-feedback", daemon=True)
    monitor.start()
    try:
        start = _measured_state(ctx)
        if step["hover"]:
            result = _run_gravity_comp_test_plugin(ctx, {
                "test_poses_rad": [step["q"]],
                "_planned_legs": [[{"q": step["q"], "speed": step["speed"]}]],
                "_field_check": True,
            })
            ok, error = result.ok, result.error or result.summary
            if ok:
                samples["hover"] = {k: float(result.data[k]) for k in
                                    ("max_sag_deg", "tcp_drop_mm", "tcp_rise_mm")}
        else:
            ok, error = True, ""
            for leg in planned_legs:
                if cancel.is_set():
                    ok, error = False, "cancelled"
                    break
                cur = _measured_state(ctx)
                res = bridge.stream_joint_trajectory(
                    _smooth_interp(np.asarray(cur.q_act_rad, float), np.asarray(leg["q"], float), steps=18),
                    gripper_deg=float(cur.gripper_deg), holder="auto_gravity_sysid",
                    mode=ControlMode.TRAJ_TRACK, max_speed_rad_s=leg["speed"], cbf_enabled=False,
                    dt_s=.02, cancel_event=cancel, require_arrival=True, wait_for_arrival=True,
                    arrival_tol_rad=.035, check_gripper_arrival=False,
                    validate_stop_preview=True, expected_safety_epoch=epoch)
                ok, error = bool(res.get("ok")), str(res.get("error", ""))
                if not ok:
                    break
        end = _measured_state(ctx)
        reached = float(np.max(np.abs(np.asarray(end.q_act_rad) - step["q"]))) <= .04
    finally:
        done.set()
        monitor.join(timeout=2.)
    if not ok or not reached or cancel.is_set() or samples["error"] or not samples["count"]:
        raise RuntimeError(samples["error"] or error or "受控步骤未通过")
    return samples
