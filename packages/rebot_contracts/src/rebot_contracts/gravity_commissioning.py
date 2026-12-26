"""Persistent operator sign-off for a particular gravity planner and assembly."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
from pathlib import Path

import math

from .env_guard import get_assets_root

PLANNER_VERSION = "gravity-stop-preview-v2"
POSE_COUNTS = (20, 40, 80)
MAX_SPEED = .28
_record_lock = threading.RLock()
GRAVITY_RUNTIME_FIELDS = (
    "gravity_ff_scale", "gravity_ff_bias_nm", "gravity_payload_delta_inertial",
    "gravity_static_delta", "gravity_static_delta_hash", "gravity_model_mode",
    "gravity_static_base_cols", "gravity_static_base_params",
    "gravity_static_base_offset_nm", "gravity_static_base_hash",
)


def gravity_options(params):
    preset = str(params.get("preset") or "standard")
    count = int(params.get("num_poses", {"quick": 20, "standard": 40, "thorough": 80}.get(preset, 40)))
    speed = float(params.get("max_speed_rad_s", MAX_SPEED))
    if (count not in POSE_COUNTS or not math.isfinite(speed) or not (0.05 <= speed <= 0.40)
            or not params.get("bidirectional", True) or not params.get("use_low_kp_collect", True)
            or not params.get("enable_trim_probe", True)):
        raise ValueError("真机自动重力标定仅支持 20/40/80 姿态双向低刚度预设，速度须在 0.05~0.40 rad/s 之间")
    return count, speed


def record_path(robot):
    return get_assets_root() / "calibrations" / robot.robot_id / "gravity_planner_acceptance.json"


def read_record(robot):
    try:
        data = json.loads(record_path(robot).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def planner_config_digest(robot):
    cfg = [PLANNER_VERSION, list(robot.home_joints_rad), robot.safety_shield.model_dump(mode="json")]
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, allow_nan=False).encode()).hexdigest()


def accepted_wall_margin(robot, signature):
    """Right-wall restriction is removed; no wall margin is enforced."""
    return 0.0


def gravity_release(robot, signature, params):
    try:
        gravity_options(params)
    except (ValueError, TypeError, OverflowError) as exc:
        return False, str(exc)
    return True, ""


def report_digest(plan):
    contents = {k: plan[k] for k in ("visits", "probes", "validation", "validation_legs")}
    return hashlib.sha256(json.dumps(contents, sort_keys=True, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()


def valid_field_evidence(evidence, margin):
    from .workspace import CALIBRATION_VELOCITY_NOISE
    if not isinstance(evidence, dict) or type(evidence.get("step_count")) is not int:
        return False
    hover_count = evidence.get("hover_count", 0)
    if type(hover_count) is not int or hover_count < 0:
        return False
    try:
        base_ok = (evidence["step_count"] >= 0 and all(math.isfinite(float(evidence[k])) for k in
                ("min_clearance_m", "min_prediction_m", "max_velocity_rad_s"))
                and evidence["min_prediction_m"] > margin and evidence["min_clearance_m"] > margin
                and 0 <= evidence["max_velocity_rad_s"] <= MAX_SPEED + CALIBRATION_VELOCITY_NOISE)
        if not base_ok:
            return False
        if hover_count > 0:
            return (all(math.isfinite(float(evidence[k])) for k in
                    ("max_hover_sag_deg", "max_hover_drop_mm", "max_hover_rise_mm"))
                    and 0 <= evidence["max_hover_sag_deg"] <= 2.5
                    and 0 <= evidence["max_hover_drop_mm"] <= 15
                    and 0 <= evidence["max_hover_rise_mm"] <= 15)
        return True
    except (KeyError, TypeError, ValueError):
        return False


def save_gravity_release(robot, signature, count, digest, *, field_verified, field_evidence=None):
    margin = accepted_wall_margin(robot, signature)
    if (count not in POSE_COUNTS or field_verified is not True or len(digest) != 64
            or margin is None or not valid_field_evidence(field_evidence, margin)):
        raise ValueError("缺少有效的离线报告或现场确认")
    path = record_path(robot)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _record_lock:
        records = read_record(robot)
        records[str(count)] = {"signature": signature, "planner_version": PLANNER_VERSION,
                               "planner_config_digest": planner_config_digest(robot),
                               "report_digest": digest, "field_verified": True, "field_evidence": field_evidence}
        _write_records(path, records)


def invalidate_gravity_release(robot, signature, count, reason):
    """No-op: gravity planner commissioning gate has been removed."""
    return None


def _write_records(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        staged = Path(f.name)
        try:
            json.dump(records, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
