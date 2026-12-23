"""Offline planning shared by gravity calibration and commissioning."""
from __future__ import annotations

import numpy as np
import math

from rebot_contracts.workspace import RightWall
from .gravity_friction_sysid import HOVER_TEST_DEFAULT_POSES, select_trim_probe_poses, validate_hover_poses
from .two_stage_sysid import MuJoCoSelfCollisionChecker, build_static_safe_tour


START_LIMIT_TOL_RAD = 0.035
PLAN_PREDICTION_HEADROOM_M = 0.045


def calibration_segment_safe(checker, start, end):
    """Bound the joint-space distance between collision samples on long legs."""
    a, b = np.asarray(start, float).reshape(6), np.asarray(end, float).reshape(6)
    if not np.isfinite([a, b]).all():
        return False
    # The checker uses smoothstep, whose peak derivative is 1.5.
    steps = max(16, math.ceil(1.5 * float(np.max(np.abs(b - a))) / .025))
    return checker.segment_safe(a, b, steps=steps)


def plan_leg(wall, checker, start, end, speed, *, allow_via=True, allow_start_at_limit=False):
    """Return executable transit legs. Keep bidirectional approach legs direct."""
    a, b = np.asarray(start, float), np.asarray(end, float)
    center = np.clip(np.array([0., .58, .68, .15, 0., 0.]), checker.q_lo, checker.q_hi)
    if allow_start_at_limit:
        lo_hard = np.asarray(checker.dyn.q_min, float) - START_LIMIT_TOL_RAD
        hi_hard = np.asarray(checker.dyn.q_max, float) + START_LIMIT_TOL_RAD
        if np.any(a < lo_hard) or np.any(a > hi_hard):
            bad = np.where((a < lo_hard) | (a > hi_hard))[0]
            j = int(bad[0])
            raise ValueError(
                f"就绪起点超出关节硬限位: J{j + 1}={a[j]:.4f} rad "
                f"(硬限位 [{checker.dyn.q_min[j]:.4f}, {checker.dyn.q_max[j]:.4f}], "
                f"容差 ±{START_LIMIT_TOL_RAD:.3f} rad)"
            )
        # An initial home may lie near or slightly past zero-stop due to encoder
        # jitter. Permit only motion from that measured point into the normal range.
        lo_pad = np.maximum(lo_hard, a - 0.015)
        hi_pad = np.minimum(hi_hard, a + 0.015)
        checker.q_lo = np.minimum(checker.q_lo, np.minimum(a, lo_pad))
        checker.q_hi = np.maximum(checker.q_hi, np.maximum(a, hi_pad))

    def check(x, y, cap, min_pred=None):
        if not calibration_segment_safe(checker, x, y):
            return False
        if (
            allow_via
            and not allow_start_at_limit
            and getattr(checker, "safety_cfg", None) is not None
            and hasattr(checker, "dyn")
        ):
            from .two_stage_sysid import _clear_of_singularity, _segment_clear_of_singularity
            if _clear_of_singularity(checker, x, factor=1.15) and _clear_of_singularity(checker, y, factor=1.15):
                if not _segment_clear_of_singularity(checker, x, y, steps=10, factor=1.15):
                    return False
        res = wall.preview_calibration_segment(x, y, cap)
        if not res.get("ok"):
            return False
        if min_pred is not None and "predicted_clearance_m" in res:
            return float(res["predicted_clearance_m"]) >= min_pred
        return True

    caps = sorted({float(speed), *(min(float(speed), v) for v in (.20, .14, .10, .07, .05))}, reverse=True)
    wall_margin = getattr(wall, "margin", None)
    if isinstance(wall_margin, (int, float)) and math.isfinite(float(wall_margin)):
        thresholds = (float(wall_margin) + PLAN_PREDICTION_HEADROOM_M, float(wall_margin) + 0.015, None)
    else:
        thresholds = (None,)
    for min_pred in thresholds:
        for cap in caps:
            if check(a, b, cap, min_pred):
                return [{"q": b.tolist(), "speed": cap}]
            if allow_via and check(a, center, cap, min_pred) and check(center, b, cap, min_pred):
                return [{"q": center.tolist(), "speed": cap}, {"q": b.tolist(), "speed": cap}]
    raise ValueError("right_wall_stop: 无法找到满足停止余量的标定过渡路径")


def prepare_gravity_motion(dyn, robot, wall, start, *, num_poses=40, bidirectional=True, speed=.28):
    """Build one complete schedule before any motor command is sent."""
    checker = MuJoCoSelfCollisionChecker(dyn, robot.assets.mjcf, safety_cfg=robot.safety_shield)
    checker.wall.margin = wall.margin
    last_error = ""
    for seed in (77, 78, 79):
        try:
            # Restrict candidate poses before D-optimal selection, preserving rank checks.
            keyframes, diag = build_static_safe_tour(
                dyn, wall_margin_m=min(wall.margin + .11, .175), mjcf_path=robot.assets.mjcf,
                num_poses=num_poses, safety_cfg=robot.safety_shield,
                bidirectional=bidirectional, seed=seed,
            )
            visits = [dict(v) for v in diag["visits"]]
            unique = [np.asarray(v["target_q"], float) for v in visits if v["direction"] == 1]
            probes = select_trim_probe_poses(dyn, unique, safety_cfg=robot.safety_shield, num_probes=6, wall=wall)
            prev = np.asarray(start, float)
            for v in visits:
                transit = []
                for key in ("via_q", "pre_q"):
                    if v.get(key) is not None:
                        legs = plan_leg(wall, checker, prev, v[key], speed)
                        transit.extend(legs)
                        prev = np.asarray(v[key], float)
                legs = plan_leg(wall, checker, prev, v["target_q"], speed, allow_via=False)
                v["transit"] = transit
                v["target_speed"] = legs[-1]["speed"]
                prev = np.asarray(v["target_q"], float)
            for probe in probes:
                probe["transit"] = {}
                for sign, key in ((1, "pre_q_plus"), (-1, "pre_q_minus")):
                    legs = plan_leg(wall, checker, prev, probe[key], min(.26, speed))
                    over = np.asarray(probe["q_rad"], float).copy()
                    over[1:5] += sign * .015
                    # The RT probe travels to the overshoot, then captures near the target.
                    plan_leg(wall, checker, probe[key], over, .04, allow_via=False)
                    probe["transit"][str(sign)] = legs
                    prev = over
            used = unique + [np.asarray(p["q_rad"], float) for p in probes]
            validation, validation_legs = [], []
            for _, base in HOVER_TEST_DEFAULT_POSES:
                for sign in (1, -1):
                    q = np.asarray(base, float) + sign * np.array([0., .045, -.03, .035, 0., 0.])
                    if any(np.linalg.norm(q[1:5] - old[1:5]) < .035 for old in used):
                        continue
                    try:
                        _, target = validate_hover_poses(dyn, [("验证", q)], safety_cfg=robot.safety_shield)[0]
                        if not np.allclose(q, target):
                            continue
                        legs = plan_leg(wall, checker, prev, target, min(.30, speed))
                    except (ValueError, IndexError):
                        continue
                    validation.append(target.tolist())
                    validation_legs.append(legs)
                    prev = target
                    used.append(target)
                    break
                if len(validation) == 3:
                    break
            if len(validation) != 3:
                raise ValueError("独立悬停验证路径不足")
            return dict(keyframes=keyframes, diag=diag, visits=visits, probes=probes,
                        validation=validation, validation_legs=validation_legs)
        except ValueError as exc:
            last_error = str(exc)
    raise ValueError(f"标定预检失败，未启动运动：{last_error}")


def schedule_preview(start, plan):
    """Flatten the exact planned commands for shadow visualization."""
    points = []
    prev = np.asarray(start, float)
    def append_leg(q):
        nonlocal prev
        q = np.asarray(q, float)
        for t in np.linspace(0., 1., 15)[1:]:
            points.append((prev + (q - prev) * (t*t*(3.-2.*t))).tolist())
        prev = q
    for visit in plan["visits"]:
        for leg in visit["transit"]:
            append_leg(leg["q"])
        append_leg(visit["target_q"])
    for probe in plan["probes"]:
        for sign in (1, -1):
            for leg in probe["transit"][str(sign)]:
                append_leg(leg["q"])
            q = np.asarray(probe["q_rad"], float).copy()
            q[1:5] += sign * .015
            append_leg(q)
            append_leg(probe["q_rad"])
    for legs in plan["validation_legs"]:
        for leg in legs:
            append_leg(leg["q"])
    return points
