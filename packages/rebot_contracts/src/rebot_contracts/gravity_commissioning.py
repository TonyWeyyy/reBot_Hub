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
    if (count not in POSE_COUNTS or not math.isfinite(speed) or speed != MAX_SPEED
            or not params.get("bidirectional", True) or not params.get("use_low_kp_collect", True)
            or not params.get("enable_trim_probe", True)):
        raise ValueError("真机自动重力标定仅支持已验收预设，规划基准速度须为 0.28 rad/s")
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
    from .workspace import RightWall
    try:
        record = json.loads(RightWall.acceptance_path(robot).read_text(encoding="utf-8"))
        wall_values = [record.get(k) for k in ("signature", "margin_m", "latency_s", "min_decel_rad_s2")]
    except (OSError, ValueError, AttributeError):
        wall_values = []
    cfg = [PLANNER_VERSION, list(robot.home_joints_rad), robot.safety_shield.model_dump(mode="json"), wall_values]
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, allow_nan=False).encode()).hexdigest()


def accepted_wall_margin(robot, signature):
    """Return the current signed wall margin, or None for an invalid record."""
    from .workspace import MARGIN, RIGHT_LIMIT, RightWall
    try:
        rec = json.loads(RightWall.acceptance_path(robot).read_text(encoding="utf-8"))
        values = [rec[k] for k in ("margin_m", "latency_s", "min_decel_rad_s2")]
        if (not signature or rec.get("signature") != signature
                or not all(rec.get(k) is True for k in
                           ("minus_y_confirmed", "envelope_confirmed", "loaded_stop_verified"))
                or not all(type(v) in (int, float) and math.isfinite(v) for v in values)):
            return None
        margin, delay, decel = values
        return float(margin) if MARGIN <= margin < RIGHT_LIMIT and .025 <= delay <= .5 and 0 < decel <= 4 else None
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def gravity_release(robot, signature, params):
    try:
        count, _ = gravity_options(params)
    except (ValueError, TypeError, OverflowError) as exc:
        return False, str(exc)
    margin = accepted_wall_margin(robot, signature)
    rec = read_record(robot).get(str(count), {})
    if (not isinstance(rec, dict) or rec.get("signature") != signature
            or rec.get("planner_version") != PLANNER_VERSION
            or rec.get("planner_config_digest") != planner_config_digest(robot)
            or rec.get("field_verified") is not True or not rec.get("report_digest")
            or margin is None or not valid_field_evidence(rec.get("field_evidence"), margin)):
        return False, f"{count} 姿态标定规划尚未完成当前装配的离线预检与放行确认"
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
    """Require fresh field acceptance for one preset or all presets when count is None."""
    path = record_path(robot)
    with _record_lock:
        records = read_record(robot)
        changed = False
        for key in (map(str, POSE_COUNTS) if count is None else (str(count),)):
            record = records.get(key)
            if isinstance(record, dict) and record.get("signature") == signature and record.get("field_verified"):
                record.update(field_verified=False, invalidated_ns=time.time_ns(), invalidation_reason=str(reason))
                changed = True
        if changed:
            _write_records(path, records)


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
