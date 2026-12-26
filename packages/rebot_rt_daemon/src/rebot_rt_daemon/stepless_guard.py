"""State for one guarded pick, shared across its transport leases. No I/O in tick."""

import math
import time
from collections import deque

from rebot_contracts import (
    ArmPayloadEstimate,
    AutoGraspConfig,
    GraspPrior,
    ObjectProbeResult,
    PrecursorSlipDetector,
    v13,
)
from .gravity_payload import L0GravityPayloadEstimator


def slope(samples):
    if len(samples) < 2:
        return 0.0
    x0 = sum(x for x, _ in samples) / len(samples)
    return sum((x - x0) * y for x, y in samples) / max(1e-6, sum((x - x0) ** 2 for x, _ in samples))


class SteplessSession:
    def __init__(
        self,
        session_id,
        tier,
        closed,
        opened,
        *,
        prior=None,
        config=None,
        enhanced=False,
        dynamic=False,
        manual=None,
        gravity=False,
    ):
        self.id, self.version = session_id, v13.VERSION
        self.cfg = AutoGraspConfig.model_validate(config or {})
        self.prior = GraspPrior.model_validate(prior or {})
        self.closed, self.opened = closed, opened
        self.mm_per_deg = 85 / max(10, opened - closed)
        self.dynamic = dynamic
        self.gravity = gravity and not dynamic
        self.estimator = L0GravityPayloadEstimator()
        self.payload = ArmPayloadEstimate()
        self.slip = PrecursorSlipDetector()
        self.probe = ObjectProbeResult()
        self.phase = "APPROACH"
        self.samples = []
        self.trace = deque(maxlen=120)
        self.last_seq = -1
        self.last_changed_ns = 0
        self.last_changed_deg = None
        self.last_ns = self.touch_ns = self.dwell_ns = 0
        self.settled = self.recoveries = self.reliefs = self.blocked = 0
        self.integral = self.used_mm = self.ff = self.tangent = 0.0
        self.last_recovery = 0
        self.pending_adjustment = False
        self.goal = None
        self.reason = ""
        self._low_contact_ticks = 0
        self.eccentric = False
        self.eccentric_hold = False
        self.dual_contact_established = False
        self.peak_limited = False
        self.torque_limited = False
        self.touch_deg = None
        self.start = None
        if tier not in v13.LEVELS:
            raise ValueError("an explicit safety ceiling is required")
        self.tier = min(
            tier,
            "L4_standard" if dynamic else "L6_firm",
            {4: "L2_fragile", 5: "L1_ultra_fragile"}.get(self.prior.fragility, "L6_firm"),
        )
        row = v13.LEVELS[self.tier]
        self.limits = (
            tuple(min(x, y) for x, y in zip(row["raw"], v13.HARD_CAPS)) if enhanced else row["effective"]
        )
        self.torque_cap = min(row["torque"], v13.HARD_MAX_TORQUE_NM)
        self.target_cap = self.limits[0]
        self.peak = min(self.limits[1], self.cfg.probe_max_peak_taxel)
        self.hold = min(self.limits[2], self.cfg.probe_max_force)
        self.target = self.base = min(300.0, self.target_cap)
        self.kp = 0.58
        self.torque = min(1.5, self.torque_cap)
        self.gap_start = None
        self.recovery_seq = None
        self.manual = None
        self.set_manual(manual)

    def set_manual(self, value):
        if value is not None and not 300 <= float(value) <= 12500:
            raise ValueError("manual target must be 300..12500 ADC")
        if self.phase in ("FAULT_HOLD", "HANDOVER_WAIT", "RELEASE"):
            raise ValueError("force change inhibited")
        self.manual = float(value) if value is not None else None
        if self.phase == "HOLDING":
            self.settled = 0
            self.pending_adjustment = True
        self.integral = 0.0

    @property
    def desired(self):
        return min(self.target_cap, max(self.manual or self.base, self.ff))

    def fault(self, reason):
        if self.phase != "FAULT_HOLD":
            self.reason = reason
        self.phase = "FAULT_HOLD"
        self.integral = self.settled = 0

    def handover(self):
        if self.phase != "HOLDING" or self.settled < 3:
            raise ValueError("unsettled handover")
        self.phase = "HANDOVER_WAIT"
        self.integral = self.ff = 0.0

    def apply_gravity_feedforward(self, payload):
        self.payload = payload
        if not (self.gravity and payload.valid and self.phase == "HOLDING" and v13.CURVE):
            return False
        force = payload.estimated_weight_n * 1.3 / min(0.5, self.prior.friction_mu)
        adc = v13.newtons_to_adc(force)
        if adc is None or adc > self.target_cap:
            self.fault("insufficient_safe_force")
            return False
        self.ff = adc
        if adc > self.target:
            self.settled = 0
        return True

    def _finish_probe(self, buckle, *, peak_hit=False):
        k = max(0.0, slope(self.samples))
        if len(self.samples) < 3 and (self.samples[-1][1] >= 0.8 * self.hold or peak_hit):
            k = max(k, 800.0)
        firmness = min(1.0, math.log1p(k / 100) / math.log(21))
        firmness = 0.65 * firmness + 0.35 * self.prior.firmness
        if buckle or self.prior.buckling_history:
            firmness = min(0.22, firmness)
        self.probe = ObjectProbeResult(
            stiffness_adc_per_mm=k, firmness=firmness, buckling_detected=buckle, samples=len(self.samples)
        )

        def blend(lo, hi):
            return lo * (hi / lo) ** firmness

        self.hold = min(self.limits[2], blend(650, 18500))
        self.peak = min(self.limits[1], blend(340, 1760))
        self.torque = min(self.torque_cap, blend(0.8, 5.5))
        self.kp = min(v13.LEVELS[self.tier]["kp"], blend(0.58, 1))
        self.target_cap = min(self.limits[0], 0.82 * self.hold)
        self.base = min(self.target_cap, blend(300, 2800))
        if buckle or self.prior.buckling_history:
            l1_target, l1_peak, l1_hold = v13.LEVELS["L1_ultra_fragile"]["effective"]
            self.target_cap = self.base = min(self.base, float(l1_target))
            self.peak = min(self.peak, float(l1_peak))
            self.hold = min(self.hold, float(l1_hold))
            self.torque = min(self.torque, float(v13.LEVELS["L1_ultra_fragile"]["torque"]))
        self.target = self.base
        self.phase = "FORCE_REGULATE"

    def tick(self, f, cmd, actual, torque, *, enable=True):
        if self.phase == "FAULT_HOLD":
            return max(actual, cmd)
        if not math.isfinite(actual) or not math.isfinite(cmd):
            self.fault("invalid_position")
            return cmd if math.isfinite(cmd) else actual
        if not math.isfinite(torque) or abs(torque) >= v13.HARD_MAX_TORQUE_NM:
            self.fault("torque_limit")
            return max(actual, cmd)
        reason = v13.frame_error(f)
        if self.version != v13.VERSION:
            reason = "sensor_version_mismatch"
        # Hard motor ceiling faults immediately; soft session torque ceiling with real
        # tactile contact during closing settles safely into HOLDING (matches rebot_tactile).
        if abs(torque) >= self.torque:
            if (
                not reason
                and self.phase in ("APPROACH", "TOUCH_ALIGN", "PROBING", "FORCE_REGULATE")
                and (max(f.left_force_adc, f.right_force_adc) >= 60.0 or f.total_force_adc >= 60.0)
            ):
                self.torque_limited = True
                self.phase = "HOLDING"
                self.settled = 3
                self.dual_contact_established = (min(f.left_force_adc, f.right_force_adc) >= 40.0 and not (min(f.left_force_adc, f.right_force_adc) < 0.25 * max(f.left_force_adc, f.right_force_adc)))
                self.eccentric_hold = not self.dual_contact_established
                self.slip.lock_reference(f)
                self.last_ns, self.last_seq = f.monotonic_ns, f.seq
                self.reason = ""
                return actual
            self.fault("torque_limit")
            return max(actual, cmd)
        # Preserve strict 80ms gap limit during APPROACH while tolerating brief (<120ms)
        # transient serial skew/drop during established contact without dropping grip torque.
        gap_limit_ns = 80_000_000 if self.phase == "APPROACH" else 120_000_000
        transient = reason in v13.TRANSIENT_ERRORS
        if reason:
            if transient and self.phase in ("APPROACH", "TOUCH_ALIGN", "PROBING", "FORCE_REGULATE", "HOLDING"):
                self.gap_start = self.gap_start or time.monotonic_ns()
                self.recovery_seq = None
                if time.monotonic_ns() - self.gap_start < gap_limit_ns:
                    self.reason = reason
                    return cmd if self.phase != "APPROACH" else max(actual, cmd)
            self.fault(reason)
            return max(actual, cmd)
        if self.gap_start is not None:
            if time.monotonic_ns() - self.gap_start >= gap_limit_ns:
                self.fault("tactile_stale")
                return max(actual, cmd)
            if f.peak_cell_adc >= self.peak or f.total_force_adc >= self.hold:
                self.fault("pressure_limit")
                return max(actual, cmd)
            if self.phase == "APPROACH" and (f.slip_detected or max(f.left_force_adc, f.right_force_adc) >= 60):
                self.fault("unexpected_contact")
                return max(actual, cmd)
            if f.seq <= self.last_seq or f.monotonic_ns <= self.last_ns:
                return max(actual, cmd)
            if self.recovery_seq is None:
                self.recovery_seq = (f.seq, f.monotonic_ns)
                return max(actual, cmd)
            if f.seq <= self.recovery_seq[0] or f.monotonic_ns <= self.recovery_seq[1]:
                return max(actual, cmd)
            self.gap_start = self.recovery_seq = None
            self.last_ns = 0
            self.reason = ""
        if f.seq < self.last_seq or f.monotonic_ns < self.last_ns:
            self.fault("sensor_restart")
            return max(actual, cmd)
        if f.seq == self.last_seq or f.monotonic_ns == self.last_ns:
            return cmd
        force, peak = f.total_force_adc, f.peak_cell_adc
        ns = f.monotonic_ns
        dt = min(0.04, (ns - self.last_ns) * 1e-9) if self.last_ns else 0.02
        # Check pressure at every poll, limit motion/settling to the hardware scan rate.
        if (peak >= self.peak or force >= self.hold) and self.phase == "PROBING":
            if peak < self.limits[1] and force < self.limits[2]:
                if not self.samples:
                    self.samples.append((0.0, force))
                self._finish_probe(False, peak_hit=(peak >= self.peak))
        if peak >= self.peak or force >= self.hold:
            self.integral = self.settled = 0
            self.reason = "pressure_limit"
            if dt < 0.019:
                return max(actual, cmd)
            self.last_ns, self.last_seq = ns, f.seq
            self.reliefs += 1
            if self.reliefs > 4 or self.phase == "HANDOVER_WAIT":
                self.fault("pressure_limit")
                return max(actual, cmd)
            relief_pos = max(cmd, actual) + 0.12 / self.mm_per_deg
            if self.touch_deg is not None:
                relief_pos = min(relief_pos, self.touch_deg + 1.0)
            return min(self.opened, relief_pos)
        if f.raw_changed:
            self.last_changed_ns = ns
            self.last_changed_deg = actual
        if dt < 0.019:
            return cmd
        changed = self.last_changed_ns > self.last_ns
        self.last_ns, self.last_seq = ns, f.seq
        self.reason = ""
        self.trace.append((ns, self.phase, force, peak, actual, self.target))
        if self.phase == "HANDOVER_WAIT":
            return cmd
        low, high = sorted((f.left_force_adc, f.right_force_adc))
        self.eccentric = low < 0.25 * high

        def close(mm):
            return max(self.closed, cmd - mm / self.mm_per_deg) if enable else cmd

        if self.phase == "APPROACH":
            if high < 60 and peak < 60:
                return close(min(1.0, dt * 50))
            self.phase = "TOUCH_ALIGN"
            self.touch_ns = ns
            self.touch_deg = float(actual)
            self.last_changed_deg = actual
            return actual
        if self.phase in ("TOUCH_ALIGN", "PROBING", "FORCE_REGULATE"):
            if ns - self.touch_ns > 3_500_000_000:
                self.fault("regulation_timeout")
                return max(actual, cmd)
            if (
                self.last_changed_deg is not None
                and (self.last_changed_deg - actual) * self.mm_per_deg >= 3.5
            ):
                self.fault("unresponsive_tactile")
                return max(actual, cmd)
        if self.phase == "TOUCH_ALIGN":
            if low < 60:
                cent_limit = min(0.85 * self.hold, max(450.0, 0.85 * self.peak))
                if (
                    high >= cent_limit
                    or peak >= 0.85 * self.peak
                    or ns - self.touch_ns > 1_200_000_000
                ):
                    if high >= 100.0 or peak >= 80.0:
                        self.eccentric_hold = True
                        self.phase = "PROBING"
                        self.start = actual
                        return actual
                    self.fault("asymmetric_contact")
                    return max(actual, cmd)
                return close(0.12)
            self.eccentric_hold = False
            self.phase = "PROBING"
            self.start = actual
        if self.eccentric_hold:
            if low >= 60:
                self.eccentric_hold = False
                self._low_contact_ticks = 0
                if self.phase == "HOLDING":
                    self.dual_contact_established = (not self.eccentric)
            elif high < 35 and force < 35:
                self.fault("contact_lost")
                return max(actual, cmd)
        else:
            if self.phase in ("PROBING", "FORCE_REGULATE"):
                if low < 40 and high >= 80:
                    self.eccentric_hold = True
                    self._low_contact_ticks = 0
                elif high < 35 and force < 35:
                    self.fault("contact_lost")
                    return max(actual, cmd)
            elif self.phase == "HOLDING":
                if low <= 0.0 or force < 35.0:
                    self.fault("contact_lost")
                    return max(actual, cmd)
                if self.dual_contact_established and self.eccentric:
                    if low < 20.0:
                        self._low_contact_ticks += 1
                        if self._low_contact_ticks >= 3:
                            self.fault("contact_lost")
                            return max(actual, cmd)
                    else:
                        self._low_contact_ticks = 0
                elif low < 40:
                    if low < 20.0:
                        self._low_contact_ticks += 1
                        if self._low_contact_ticks >= 3:
                            self.fault("contact_lost")
                            return max(actual, cmd)
                    else:
                        self._low_contact_ticks = 0
                else:
                    self._low_contact_ticks = 0
            elif low < 40 or (self.dual_contact_established and self.eccentric and self.phase == "HOLDING"):
                self.fault("contact_lost")
                return max(actual, cmd)
        if self.phase == "PROBING":
            dx = (self.start - actual) * self.mm_per_deg
            if not self.dwell_ns and (not self.samples or dx - self.samples[-1][0] >= 0.025):
                self.samples.append((dx, force))
            tangent = slope(self.samples[-3:])
            buckle = (
                len(self.samples) >= 4
                and dx >= 0.7
                and self.tangent >= 260
                and tangent < 0.6 * self.tangent
                and force >= 200
            )
            self.tangent = max(self.tangent, tangent)
            if buckle:
                self._finish_probe(True)
                return min(self.opened, max(actual, cmd) + 0.12 / self.mm_per_deg)
            if not self.dwell_ns and (
                dx >= 1.2
                or len(self.samples) >= 8
                or force >= 0.78 * self.hold
                or peak >= 0.78 * self.peak
                or ns - self.touch_ns > (180_000_000 if self.dynamic else 400_000_000)
            ):
                self.dwell_ns = ns
            if not self.dwell_ns:
                return close(self.cfg.probe_step_mm)
            if ns - self.dwell_ns < (0.04 if self.dynamic else self.cfg.dwell_s) * 1e9:
                return cmd
            self._finish_probe(False)
            if force >= self.hold or peak >= self.peak:
                return min(self.opened, max(actual, cmd) + 0.12 / self.mm_per_deg)
            return cmd
        holding = self.phase == "HOLDING"
        # A changed poll may arrive on the 100 Hz half-cycle. Do not lose it.
        event = (
            self.slip.update(
                f
                if f.raw_changed or self.last_changed_ns <= self.slip.last_ns
                else f.model_copy(update={"raw_changed": True})
            )
            if holding
            else None
        )
        self.target += max(-dt * 900, min(dt * self.cfg.max_rise_adc_s, self.desired - self.target))
        if not holding:
            if force > 1.25 * self.target and self.target >= self.desired:
                self.settled = 0
                self.reliefs += 1
                if self.reliefs > 4:
                    self.fault("relief_budget")
                    return max(actual, cmd)
                relief_pos = cmd + 0.05 / self.mm_per_deg
                if self.touch_deg is not None:
                    relief_pos = min(relief_pos, self.touch_deg + 1.0)
                return min(self.opened, relief_pos)
            if self.eccentric and not self.eccentric_hold:
                if high >= 100.0:
                    self.eccentric_hold = True
                else:
                    self.fault("asymmetric_contact")
                    return max(actual, cmd)
            if (force >= 0.85 * self.target and abs(self.target - self.desired) < 1) or (
                peak >= 0.85 * self.peak and force >= max(80.0, 0.20 * self.target)
            ):
                if peak >= 0.85 * self.peak and force < 0.85 * self.target:
                    self.peak_limited = True
                self.settled += 1
                if self.settled >= 3:
                    self.phase = "HOLDING"
                    self.dual_contact_established = (low >= 40.0 and not self.eccentric)
                    self.slip.lock_reference(f)
                    return min(cmd, actual)
                return min(cmd, actual) if self.settled == 1 else cmd
            self.settled = 0
            if peak >= 0.85 * self.peak:
                self.peak_limited = True
                self.settled = 1
                return min(cmd, actual)
            return close(0.06 if force > 0.6 * self.target else 0.12) if force < 0.85 * self.target else cmd

        if not enable:
            self.integral = 0
            if event.confirmed:
                self.fault("slip_outside_motion")
            elif abs(self.target - self.desired) < 1 and force >= 0.85 * self.target:
                # The pick and transport leases can be separated by a quiet interval.
                # Observe settling during that gap without issuing a closing step.
                self.settled = min(3, self.settled + 1)
            return cmd
        if event.confirmed and not changed:
            # A repeated sensor scan cannot clear a confirmed slip or re-integrate it.
            self.settled = 0
            return cmd
        slipping = event.confirmed
        if slipping:
            self.settled = 0
            error = event.slip_intensity - 0.55
            if self.target < self.target_cap and self.used_mm < self.cfg.max_tighten_mm:
                self.integral = min(1.0, self.integral + error * dt)
            self.target = min(
                self.target_cap,
                self.target
                + dt
                * min(
                    self.cfg.max_rise_adc_s,
                    self.base * (self.cfg.servo_kp * error + self.cfg.servo_ki * self.integral) * 10,
                ),
            )
        else:
            self.integral *= math.exp(-dt * 8)
        needs_force = (self.ff > 0 or self.pending_adjustment) and force < 0.85 * self.target
        if (
            self.pending_adjustment
            and not slipping
            and force > 1.2 * self.target
            and abs(self.target - self.desired) < 1
        ):
            if self.reliefs >= 4:
                self.fault("relief_budget")
                return cmd
            self.reliefs += 1
            self.settled = 0
            return min(self.opened, cmd + 0.05 / self.mm_per_deg)
        if slipping or needs_force:
            self.settled = 0
            step = min(0.10, self.cfg.max_tighten_mm - self.used_mm)
            if (
                step <= 1e-6
                or peak >= 0.85 * self.peak
                or force >= min(0.9 * self.hold, self.target_cap)
                or self.probe.buckling_detected
            ):
                self.blocked += 1
                if self.blocked >= 3:
                    self.fault("recovery_exhausted")
                return cmd
            if ns - self.last_recovery < 60_000_000:
                return cmd
            self.used_mm += step
            self.last_recovery = ns
            self.recoveries += 1
            self.slip.lock_reference(f)
            return close(step)
        self.blocked = 0
        if abs(self.target - self.desired) < 1:
            self.settled = min(3, self.settled + 1)
            if self.settled == 3 and self.pending_adjustment:
                self.pending_adjustment = False
                self.slip.lock_reference(f)
            if self.settled == 3 and self.ff:
                self.ff = 0.0
                self.base = max(self.target, self.base)
                self.slip.lock_reference(f)
        return cmd

    def status(self):
        return dict(
            session_id=self.id,
            calibration_version=self.version,
            phase=self.phase,
            auto_mode=True,
            auto_stiffness_done=bool(self.probe.samples),
            auto_target_adc=self.target,
            target_force_adc=self.target,
            manual_target_force_adc=self.manual,
            auto_peak_adc=self.peak,
            max_target_adc=self.target_cap,
            max_hold_force_adc=self.hold,
            max_torque_nm=self.torque,
            kp_scale=self.kp,
            probe=self.probe.model_dump(),
            slip=self.slip.event.model_dump(),
            payload=self.payload.model_dump(),
            relief_steps=self.reliefs,
            integral=self.integral,
            recoveries=self.recoveries,
            used_mm=self.used_mm,
            active_tier=self.tier,
            settled=self.settled >= 3 and self.phase == "HOLDING",
            mode="stepless",
            max_peak_taxel_adc=self.peak,
            eccentric_warning=self.eccentric or self.eccentric_hold,
            peak_limited=self.peak_limited,
            torque_limited=self.torque_limited,
            object_dropped=self.reason == "contact_lost",
            last_block_reason=self.reason
            or ("manual_limited" if self.manual and self.manual > self.target_cap else ""),
            sample_ns=self.last_ns,
            sample_seq=self.last_seq,
        )
