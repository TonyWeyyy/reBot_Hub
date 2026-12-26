"""V13.1 + dual SEN0705 only. Measured values are ADC sums, never newtons."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

from .types import ForceTier
from .stepless import ForceCalibrationCurve

LEGACY_CAPS = (8000.0, 1300.0, 12800.0)
HARD_CAPS = (12500.0, 1850.0, 18500.0)
HARD_MAX_TORQUE_NM = 6.0
TORQUE_LIMITS = (0.8, 1.2, 2.0, 3.5, 4.5, 5.5)
ALIASES = dict(zip(("l1_ultra_soft", "l2_soft", "l3_gentle", "l4_standard", "l5_firm", "l6_max"), ForceTier))


def normalize_tier(name):
    key = str(getattr(name, "value", name)).strip().lower()
    if key == "auto":
        return key
    for t in ForceTier:
        if key in (t.value.lower(), t.value[:2].lower()) or ALIASES.get(key) == t:
            return t.value
    raise ValueError("unknown tactile force tier")


def resolve_force(params, prefs=None):
    """Return the wire tier for this operation without modifying persisted choices."""
    prefs = prefs or {}
    mode = params.get("force_control_mode")
    tier = params.get("force_tier")
    if mode not in (None, "tiered", "stepless"):
        raise ValueError("未知力控模式")
    if tier:
        tier = normalize_tier(tier)
        if mode and (tier == "auto") != (mode == "stepless"):
            raise ValueError("档位与力控模式不匹配")
        return tier
    if mode == "stepless":
        return "auto"
    if mode == "tiered":
        return normalize_tier(prefs.get("last_force_tier") or "L4_standard")
    return normalize_tier(prefs.get("force_tier") or "L4_standard")


def version(report):
    return hashlib.sha256(json.dumps(report, sort_keys=True, allow_nan=False).encode()).hexdigest()


def newtons_to_adc(value):
    return CURVE.newtons_to_adc(value) if CURVE else None


def adc_to_newtons(value):
    return CURVE.adc_to_newtons(value) if CURVE else None


_DEFAULT_REPORT_PATH = Path(__file__).with_name("v13_20261218.json")
_raw = _DEFAULT_REPORT_PATH.read_bytes()
DIGEST = hashlib.sha256(_raw).hexdigest()
if DIGEST != "9504d5d330cb95183aadd0a599af4fb76992a71a2f1cea6eeefd0fbca5375c54":
    raise ValueError("V13 默认标定报告校验失败")
REPORT = json.loads(_raw)
GAINS = tuple(REPORT["gain_balance"][f"{side}_gain"] for side in ("left", "right"))
DEFAULT_SERIALS = SERIALS = ("5CE5028172", "5CE5027223")
ACTIVE_CALIB_PATH = str(_DEFAULT_REPORT_PATH)
LEVELS: dict = {}
SLIP_THRESHOLDS: dict[str, float] = {
    "cop_shift": 0.38,
    "cop_width_shift": 0.45,
    "force_drop_ratio": 0.20,
}


def _apply_report(report_dict: dict, source_path: str) -> None:
    global REPORT, GAINS, SERIALS, ACTIVE_CALIB_PATH, VERSION, CURVE, TAG
    digest = version(report_dict)
    curve = (
        ForceCalibrationCurve.model_validate(report_dict["force_calibration"])
        if "force_calibration" in report_dict
        else None
    )
    levels = {}
    gb = report_dict.get("gain_balance") or {}
    gains = (float(gb.get("left_gain", 1.0)), float(gb.get("right_gain", 1.0)))
    if not all(math.isfinite(x) and 0.35 <= x <= 2.5 for x in gains):
        raise ValueError("invalid tactile gains")
    slip_raw = report_dict.get("slip_thresholds") or {}
    slip_thr = {
        "cop_shift": float(min(1.2, max(0.15, float(slip_raw.get("cop_shift", 0.38))))),
        "cop_width_shift": float(min(1.2, max(0.15, float(slip_raw.get("cop_width_shift", 0.45))))),
        "force_drop_ratio": float(min(0.50, max(0.10, float(slip_raw.get("force_drop_ratio", 0.20))))),
    }
    serials = DEFAULT_SERIALS
    if isinstance(report_dict.get("serials"), (list, tuple)) and len(report_dict["serials"]) == 2:
        serials = tuple(str(x).strip() for x in report_dict["serials"])
        if not all(serials) or serials[0] == serials[1]:
            raise ValueError("invalid V13 serials")
    elif "serials" in report_dict:
        raise ValueError("incomplete V13 serials")
    rec = report_dict.get("recommended_six_levels") or {}
    if set(rec) != {tier.value[3:] for tier in ForceTier}:
        raise ValueError("incomplete V13 report")
    for i, tier in enumerate(ForceTier):
        row = rec.get(tier.value[3:]) or {}
        raw = (
            float(row.get("target_force", 600.0)),
            float(row.get("max_peak_taxel", 300.0)),
            float(row.get("max_hold_force", 1200.0)),
        )
        raw = tuple(min(x, hcap) for x, hcap in zip(raw, HARD_CAPS))
        effective = tuple(min(x, cap) for x, cap in zip(raw, LEGACY_CAPS))
        levels[tier.value] = dict(
            raw=raw,
            effective=effective,
            limited=raw != effective,
            touch=float(row.get("touch", (48, 75, 100, 150, 180, 220)[i])),
            kp=float(row.get("kp", (0.60, 0.70, 0.85, 1.0, 1.0, 1.0)[i])),
            torque=min(float(row.get("torque", TORQUE_LIMITS[i])), TORQUE_LIMITS[i]),
        )
        item = levels[tier.value]
        if (
            not all(math.isfinite(x) and x > 0 for x in (*raw, item["kp"], item["touch"], item["torque"]))
            or raw[2] <= raw[0]
            or item["kp"] > 1.2
        ):
            raise ValueError("invalid V13 tier")
    REPORT, GAINS, SERIALS, VERSION, CURVE, TAG = (
        report_dict,
        gains,
        serials,
        digest,
        curve,
        int(digest[:4], 16) or 1,
    )
    LEVELS.update(levels)
    SLIP_THRESHOLDS.update(slip_thr)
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


TRANSIENT_ERRORS = frozenset(("tactile_missing","left_missing","right_missing","both_missing","pair_skew"))

FAULT_LABELS = {
    "release_pending": "上次张爪未到位，请确认持物状态",
    "contact": "检测到接触", "held": "正在持物或夹持会话未释放",
    "inhibited": "收紧已受保护", "position_lag": "开度跟随受限",
    "speed_limit": "已限速", "sensor_invalid": "反馈无效",
    "unexpected_contact":"恢复期间发现接触，请张爪后重新确认空载",
    "v13_contact_lost":"夹持接触丢失", "v13_slip":"检测到滑移", "v13_peak_limit":"单点压力超限",
    "v13_hold_limit":"双指合力超限",
    "tactile_missing": "触觉共享内存读帧超时", "sensor_offline": "双指传感器离线，请检查供电和串口",
    "left_missing": "左指通信丢帧", "right_missing": "右指通信丢帧", "both_missing": "双指通信丢帧",
    "pair_incomplete": "双指数据不完整", "pair_skew": "双指采样不同步",
    "tactile_stale": "触觉帧过期", "tactile_unverified": "请完成空载归零和左右指核验",
    "sensor_version_mismatch": "触觉标定版本不一致，请重新加载标定",
    "invalid_taxel": "压力阵列格式或数值异常", "sensor_restart": "传感器帧序回退",
    "pressure_limit": "超过压力限制", "contact_lost": "夹持接触丢失", "torque_limit": "夹爪力矩超限",
}


def frame_error(frame, *, exact_tag=False):
    if frame is None:
        return "tactile_missing"
    if getattr(frame, "sensor_error", ""):
        return frame.sensor_error
    if not frame.pair_valid:
        return "pair_incomplete"
    if not frame.sensor_ok:
        return "sensor_offline"
    if not frame.sample_fresh or not 0 <= time.monotonic_ns() - frame.monotonic_ns <= 200_000_000:
        return "tactile_stale"
    if not frame.v13_verified:
        return "tactile_unverified"
    if frame.calibration_tag != TAG and (exact_tag or frame.calibration_tag != 0):
        return "sensor_version_mismatch"
    if (not all(math.isfinite(x) and x >= 0 for x in
                (frame.total_force_adc, frame.left_force_adc, frame.right_force_adc, frame.peak_cell_adc))
        or any(len(pad) != 4 or any(len(row) != 8 or not all(math.isfinite(x) and x >= 0 for x in row)
                                    for row in pad) for pad in (frame.left_4x8, frame.right_4x8))
        or not all(math.isfinite(x) for x in (*frame.cop_left_rc, *frame.cop_right_rc))):
        return "invalid_taxel"
    return ""


def free_air(frame, spec):
    """For validated samples only. A slip or even light contact disables fast travel."""
    return (not frame.slip_detected and frame.peak_cell_adc < spec["touch"] * .60
            and max(frame.left_force_adc, frame.right_force_adc) < spec["touch"] * .75)


def ready(frame):
    return not frame_error(frame)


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
        self.reset()

    def reset(self) -> None:
        self.reference = None
        self.count = 0
        self._slip = False
        self._empty_since = self._empty_count = 0
        self._latest = None

    def observe_pair(self, frame, changed):
        """Preserve a release edge across identical polls, never indefinitely on an empty pad.

        Called by the sensor producer once per serial transaction. RT hold/inhibit
        latches are independent of this event and still require explicit release.
        """
        if not (frame.sensor_ok and frame.pair_valid and frame.sample_fresh and not frame.sensor_error):
            self._empty_count = 0
            return False
        sample = (frame.seq, frame.monotonic_ns)
        if self._latest and not all(a > b for a, b in zip(sample, self._latest)):
            return self._slip
        if self._latest and sample[1] - self._latest[1] >= 80_000_000:
            self._empty_count = 0
        self._latest = sample
        if changed:
            self._slip = self.update(frame)
        if (self._slip and self.reference is None and frame.total_force_adc < 35.0
                and max(frame.peak_cell_adc, frame.left_force_adc, frame.right_force_adc) < 25.0):
            if not self._empty_count:
                self._empty_since = sample[1]
            self._empty_count += 1
            if self._empty_count >= 15 and sample[1] - self._empty_since >= 250_000_000:
                self._slip = False
        else:
            self._empty_count = 0
        return self._slip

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
        thr_l = float(SLIP_THRESHOLDS.get("cop_shift", 0.38))
        thr_w = float(SLIP_THRESHOLDS.get("cop_width_shift", 0.45))
        thr_drop = float(SLIP_THRESHOLDS.get("force_drop_ratio", 0.20))
        shifted = any(abs(a[1]-b[1]) >= thr_l or abs(a[0]-b[0]) >= thr_w for a, b in pairs)
        self.count = self.count+1 if shifted or f.total_force_adc <= (1.0 - thr_drop)*ref.total_force_adc else 0
        return self.count >= 2
