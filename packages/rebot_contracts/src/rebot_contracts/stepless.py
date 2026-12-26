"""Shared, bounded inputs for the V13.1 controller. All forces are paired ADC sums unless marked N."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import deque

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class ForceCalibrationCurve(Contract):
    # Paired, gain-corrected ADC and sum of both normal forces, never per-finger loads.
    points: tuple[tuple[float, float], ...] = Field(min_length=2, max_length=128)

    @model_validator(mode="after")
    def monotone(self):
        if min(self.points[0]) < 0 or any(
            a >= c or b >= d for (a, b), (c, d) in zip(self.points, self.points[1:])
        ):
            raise ValueError("ADC and newtons must increase strictly")
        return self

    def _convert(self, value, index):
        x = [p[index] for p in self.points]
        if not x[0] <= value <= x[-1]:
            return None  # no extrapolation
        i = min(bisect_right(x, value), len(x) - 1)
        a, b = self.points[i - 1][1 - index], self.points[i][1 - index]
        return a + (b - a) * (value - x[i - 1]) / (x[i] - x[i - 1])

    def adc_to_newtons(self, adc):
        return self._convert(adc, 0)

    def newtons_to_adc(self, newtons):
        return self._convert(newtons, 1)


class GraspPrior(Contract):
    firmness: float = Field(0.35, ge=0, le=1)
    fragility: int = Field(3, ge=1, le=5)
    friction_mu: float = Field(0.35, ge=0.1, le=1)
    buckling_history: bool = False
    source: str = Field("rules", max_length=64)


class AutoGraspConfig(Contract):
    probe_step_mm: float = Field(0.12, ge=0.04, le=0.2)
    probe_max_force: float = Field(1200, ge=200, le=1200)
    probe_max_peak_taxel: float = Field(480, ge=100, le=480)
    dwell_s: float = Field(0.08, ge=0.04, le=0.2)
    servo_kp: float = Field(0.24, ge=0, le=0.4)
    servo_ki: float = Field(0.08, ge=0, le=0.15)
    max_tighten_mm: float = Field(1.5, ge=0, le=2)
    max_rise_adc_s: float = Field(1800, ge=50, le=2500)


class ObjectProbeResult(Contract):
    stiffness_adc_per_mm: float = 0
    firmness: float = 0
    buckling_detected: bool = False
    samples: int = 0


class PrecursorSlipConfig(Contract):
    creep_tracking_alpha: float = Field(0.02, ge=0, le=0.1)
    spatial_quiet: float = 0.35
    deadzone: float = 0.55


class PrecursorSlipEvent(Contract):
    slip_intensity: float = 0
    xcorr_shift: float = 0
    vibration_energy: float = 0
    edge_shift: float = 0
    force_drop: float = 0
    spatial_score: float = 0
    confirmed: bool = False


class ArmPayloadEstimate(Contract):
    valid: bool = False
    estimated_weight_n: float = 0
    confidence: float = 0
    residual_nm: float = 0
    reason: str = "unavailable"


def _compute_1d_xcorr_shift(a, b):
    """Zero-padded normalized correlation with quadratic interpolation at the peak."""
    norm = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    if norm < 1e-8:
        return 0.0
    values = [
        sum(a[i] * b[i + k] for i in range(max(0, -k), min(len(a), len(b) - k))) / norm for k in range(-3, 4)
    ]
    i = max(range(7), key=values.__getitem__)
    if i in (0, 6):
        return float(i - 3)
    l, m, r = values[i - 1 : i + 2]
    return i - 3 + 0.5 * (r - l) / max(1e-9, 2 * m - l - r)


def extract_finger_features(matrix):
    cols = tuple(map(sum, zip(*matrix)))
    total = max(1.0, sum(cols))
    active = sum(v > 0 for row in matrix for v in row)
    return dict(
        columns=cols,
        active_taxels=active,
        pressure_concentration=max(map(max, matrix)) / total,
        mean_active_pressure=sum(cols) / max(active, 1),
        trailing_edge_ratio=sum(cols[-2:]) / total,
    )


class PrecursorSlipDetector:
    def __init__(self, config=PrecursorSlipConfig()):
        self.config = config
        self.samples = deque(maxlen=8)
        self.reference = None
        self.hits = 0
        self.event = PrecursorSlipEvent()

    def lock_reference(self, frame):
        self.reference = frame
        self.force = frame.total_force_adc
        self.samples.clear()
        self.hits = 0
        self.last_ns = frame.monotonic_ns
        self.event = PrecursorSlipEvent()

    def update(self, frame):
        ref = self.reference
        if ref is None:
            self.lock_reference(frame)
            return self.event
        if frame.monotonic_ns <= self.last_ns:
            return self.event
        self.last_ns = frame.monotonic_ns
        if not frame.raw_changed:
            return self.event
        if self.samples and self.last_ns - self.samples[-1][0] > 100_000_000:
            self.samples.clear()
        self.samples.append((self.last_ns, frame.total_force_adc))
        vib = 0.0
        if len(self.samples) >= 5:
            t = [(ns - self.last_ns) * 1e-9 for ns, _ in self.samples]
            y = [v for _, v in self.samples]
            t0, y0 = sum(t) / len(t), sum(y) / len(y)
            slope = sum((x - t0) * (v - y0) for x, v in zip(t, y)) / max(1e-9, sum((x - t0) ** 2 for x in t))
            vib = math.sqrt(sum((v - y0 - slope * (x - t0)) ** 2 for x, v in zip(t, y)) / len(y)) / max(
                y0, 40.0
            )
        cop = xc = edge = 0.0
        for side in ("left", "right"):
            a, b = [extract_finger_features(getattr(f, side + "_4x8")) for f in (ref, frame)]
            xc = max(xc, abs(_compute_1d_xcorr_shift(a["columns"], b["columns"])))
            edge = max(edge, abs(a["trailing_edge_ratio"] - b["trailing_edge_ratio"]))
            cop = max(
                cop, math.dist(getattr(ref, "cop_" + side + "_rc"), getattr(frame, "cop_" + side + "_rc"))
            )
        space = min(1.0, max(cop / 0.65, xc / 0.7, edge / 0.3))
        drop = max(0.0, 1 - frame.total_force_adc / max(1.0, self.force))
        quiet = space < self.config.spatial_quiet and drop < 0.30 and vib < 0.04
        if quiet:
            self.force += self.config.creep_tracking_alpha * (frame.total_force_adc - self.force)
        score = 0.0 if quiet else min(1.0, max(space, drop * 2, vib * 8))
        self.hits = self.hits + 1 if score >= self.config.deadzone else 0
        self.event = PrecursorSlipEvent(
            slip_intensity=score,
            xcorr_shift=xc,
            vibration_energy=vib,
            edge_shift=edge,
            force_drop=drop,
            spatial_score=space,
            confirmed=self.hits >= 2,
        )
        return self.event
