"""V13.1 + dual SEN0705 only. Measured values are ADC sums, never newtons."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

from .types import ForceTier

_raw = Path(__file__).with_name("v13_20261218.json").read_bytes()
DIGEST = hashlib.sha256(_raw).hexdigest()
if DIGEST != "963648c61f963a5d7604a67efe5e28142abbf1f0db5e9878c316452418aa4d56":
    raise ValueError("V13 标定报告校验失败")
REPORT = json.loads(_raw)
GAINS = tuple(REPORT["gain_balance"][f"{side}_gain"] for side in ("left", "right"))
SERIALS = ("5CE5028172", "5CE5027223")
LEVELS = {}
for i, tier in enumerate(ForceTier):
    row = REPORT["recommended_six_levels"][tier.value[3:]]
    raw = (row["target_force"], row["max_peak_taxel"], row["max_hold_force"])
    effective = tuple(min(x, cap) for x, cap in zip(raw, (8000., 1300., 12800.)))
    LEVELS[tier.value] = dict(raw=raw, effective=effective, limited=raw != effective,
                              touch=(55,75,100,150,180,220)[i],
                              kp=(.60,.70,.85,1.,1.,1.)[i],
                              torque=(2.2,3.,4.2,5.5,6.8,8.)[i])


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


class SlipMonitor:
    """Compare 2-D pressure centres to the initial stable load, once per pair."""
    def __init__(self):
        self.reference = None
        self.count = 0

    def update(self, f):
        if not f.sensor_ok or f.total_force_adc < 150:
            lost = self.reference is not None
            self.reference = None
            self.count = 0
            return lost
        if self.reference is None or f.total_force_adc > 1.10*self.reference.total_force_adc:
            self.reference = f
            self.count = 0
            return False
        ref = self.reference
        shifted = any(abs(a[1]-b[1]) >= .38 or abs(a[0]-b[0]) >= .45
                      for a,b in ((f.cop_left_rc, ref.cop_left_rc), (f.cop_right_rc, ref.cop_right_rc)))
        self.count = self.count+1 if shifted or f.total_force_adc <= .8*ref.total_force_adc else 0
        return self.count >= 2
