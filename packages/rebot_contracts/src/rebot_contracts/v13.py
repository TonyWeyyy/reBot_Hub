"""V13.1 + dual SEN0705 only. Measured values are ADC sums, never newtons."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

from .types import ForceTier

_DEFAULT_REPORT_PATH = Path(__file__).with_name("v13_20261218.json")
_raw = _DEFAULT_REPORT_PATH.read_bytes()
DIGEST = hashlib.sha256(_raw).hexdigest()
if DIGEST != "963648c61f963a5d7604a67efe5e28142abbf1f0db5e9878c316452418aa4d56":
    raise ValueError("V13 默认标定报告校验失败")
REPORT = json.loads(_raw)
GAINS = tuple(REPORT["gain_balance"][f"{side}_gain"] for side in ("left", "right"))
SERIALS = ("5CE5028172", "5CE5027223")
ACTIVE_CALIB_PATH = str(_DEFAULT_REPORT_PATH)
LEVELS: dict = {}


def _apply_report(report_dict: dict, source_path: str) -> None:
    global REPORT, GAINS, SERIALS, ACTIVE_CALIB_PATH
    REPORT = report_dict
    gb = report_dict.get("gain_balance") or {}
    GAINS = (float(gb.get("left_gain", 1.0)), float(gb.get("right_gain", 1.0)))
    if isinstance(report_dict.get("serials"), (list, tuple)) and len(report_dict["serials"]) == 2:
        SERIALS = (str(report_dict["serials"][0]), str(report_dict["serials"][1]))
    rec = report_dict.get("recommended_six_levels") or {}
    LEVELS.clear()
    for i, tier in enumerate(ForceTier):
        row = rec.get(tier.value[3:]) or {}
        raw = (float(row.get("target_force", 600.0)), float(row.get("max_peak_taxel", 300.0)), float(row.get("max_hold_force", 1200.0)))
        effective = tuple(min(x, cap) for x, cap in zip(raw, (8000., 1300., 12800.)))
        LEVELS[tier.value] = dict(
            raw=raw,
            effective=effective,
            limited=raw != effective,
            touch=float(row.get("touch", (55, 75, 100, 150, 180, 220)[i])),
            kp=float(row.get("kp", (.60, .70, .85, 1., 1., 1.)[i])),
            torque=float(row.get("torque", (2.2, 3., 4.2, 5.5, 6.8, 8.)[i])),
        )
    ACTIVE_CALIB_PATH = str(source_path)


def reload_calibration(robot_id: str = "b601_rs_primary") -> str:
    """Dynamically load latest user tactile_v13_calib.json or fall back to bundled v13_20261218.json."""
    try:
        from .workspace import get_assets_root

        custom_path = Path(get_assets_root()) / "calibrations" / str(robot_id) / "tactile_v13_calib.json"
        if custom_path.is_file():
            data = json.loads(custom_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "recommended_six_levels" in data:
                _apply_report(data, str(custom_path))
                return str(custom_path)
    except Exception:
        pass
    _apply_report(json.loads(_raw), str(_DEFAULT_REPORT_PATH))
    return str(_DEFAULT_REPORT_PATH)


_apply_report(REPORT, str(_DEFAULT_REPORT_PATH))
reload_calibration()


def installed(profile):
    a = profile.assembly
    return a.end_effector == "tactile_gripper_v13" and a.tactile_pads == "sen0705_tactile_pads"


def ready(frame):
    return bool(frame and frame.sensor_ok and frame.v13_verified
                and 0 <= time.monotonic_ns() - frame.monotonic_ns <= 200_000_000
                and all(math.isfinite(v) and v >= 0 for v in (
                    frame.total_force_adc, frame.left_force_adc, frame.right_force_adc, frame.peak_cell_adc)))


def safe_contact(frame, tier):
    level = LEVELS[tier]
    _, peak, hold = level["effective"]
    return (ready(frame) and not frame.slip_detected and frame.peak_cell_adc < peak
            and frame.total_force_adc < hold and min(frame.left_force_adc, frame.right_force_adc) >= level["touch"])


def asymmetric_centering_cap(tier: str) -> float:
    level = LEVELS[tier]
    target, peak, _ = level["effective"]
    return max(float(level["touch"]) * 2.0, min(0.85 * float(target), 0.90 * float(peak)))


def centering_force_cap(target: float, peak_cap: float, touch_adc: float = 80.0) -> float:
    return max(float(touch_adc) * 2.0, min(0.85 * float(target), 0.90 * float(peak_cap)))


def single_finger_or_pair_ready(
    frame,
    tier: str,
    *,
    target_override: float | None = None,
    peak_override: float | None = None,
    touch_adc: float = 80.0,
) -> tuple[bool, str, bool]:
    """Check whether V13.1 contact reached hold target (dual-finger preferred, eccentric fallback safe).

    Returns ``(reached, reason, eccentric_warning)``. Always enforces ``ready(frame)``,
    ``peak < peak_cap``, and ``total < hold_cap``.
    """
    if not ready(frame):
        return (False, "", False)
    level = LEVELS[tier]
    def_target, def_peak, hold = level["effective"]
    eff_target = min(float(target_override), float(def_target)) if target_override is not None else float(def_target)
    eff_peak = min(float(peak_override), float(def_peak)) if peak_override is not None else float(def_peak)
    eff_hold = min(float(hold), 12800.0)
    if frame.peak_cell_adc >= eff_peak or frame.total_force_adc >= eff_hold:
        return (False, "pressure_limit", False)
    f_l = float(frame.left_force_adc)
    f_r = float(frame.right_force_adc)
    f_min = min(f_l, f_r)
    f_max = max(f_l, f_r)
    total = float(frame.total_force_adc)
    peak = float(frame.peak_cell_adc)
    t_thr = float(touch_adc)
    if f_min >= t_thr:
        if total >= 0.85 * eff_target:
            return (True, "target_force", False)
        if peak >= 0.80 * eff_peak and total >= max(2.0 * t_thr, 0.22 * eff_target):
            return (True, "peak_limited", False)
        return (False, "", False)
    if f_max >= t_thr:
        if total >= 0.90 * eff_target:
            return (True, "eccentric_target_force", True)
        if peak >= 0.80 * eff_peak and total >= max(1.5 * t_thr, 0.22 * eff_target):
            return (True, "eccentric_peak_limited", True)
    return (False, "", False)


def target_reached(frame, tier: str) -> tuple[bool, str]:
    if not safe_contact(frame, tier):
        return (False, "")
    level = LEVELS[tier]
    target, peak, _ = level["effective"]
    if frame.total_force_adc >= 0.85 * target:
        return (True, "target_force")
    if frame.peak_cell_adc >= 0.80 * peak and frame.total_force_adc >= max(
        2.5 * float(level["touch"]), 0.25 * float(target)
    ):
        return (True, "peak_limited")
    return (False, "")


class SlipMonitor:
    """Compare 2-D pressure centres to the initial stable load, once per pair."""
    def __init__(self):
        self.reference = None
        self.count = 0

    def reset(self) -> None:
        self.reference = None
        self.count = 0

    def lock_reference(self, frame) -> None:
        if frame is not None and frame.sensor_ok and float(frame.total_force_adc) >= 40.0:
            self.reference = frame
            self.count = 0
        else:
            self.reference = None
            self.count = 0

    def update(self, f):
        if not f.sensor_ok or f.total_force_adc < 150:
            lost = self.reference is not None
            self.reference = None
            self.count = 0
            return lost
        engaged_second = (
            self.reference is not None
            and (
                (self.reference.left_force_adc <= 0 and f.left_force_adc > 0)
                or (self.reference.right_force_adc <= 0 and f.right_force_adc > 0)
            )
        )
        if self.reference is None or engaged_second or f.total_force_adc > 1.10*self.reference.total_force_adc:
            self.reference = f
            self.count = 0
            return False
        ref = self.reference
        if f.left_force_adc == 0 and f.right_force_adc == 0:
            pairs = ((f.cop_left_rc, ref.cop_left_rc), (f.cop_right_rc, ref.cop_right_rc))
        else:
            pairs = []
            if f.left_force_adc > 0 and ref.left_force_adc > 0:
                pairs.append((f.cop_left_rc, ref.cop_left_rc))
            if f.right_force_adc > 0 and ref.right_force_adc > 0:
                pairs.append((f.cop_right_rc, ref.cop_right_rc))
        shifted = any(abs(a[1]-b[1]) >= .38 or abs(a[0]-b[0]) >= .45 for a, b in pairs)
        self.count = self.count+1 if shifted or f.total_force_adc <= .8*ref.total_force_adc else 0
        return self.count >= 2
