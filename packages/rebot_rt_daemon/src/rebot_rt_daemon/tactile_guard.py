"""50 Hz SEN0705 dual-finger 4x8 tactile grasp guard (L1-L6 tiers, anti-crush, slip escalate)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

from rebot_contracts import TactileFrame


@dataclass(frozen=True)
class ForceTierSpec:
    tier_id: str
    target_total_adc: float
    single_cell_crush_cap_adc: float
    kp_scale: float
    max_gripper_torque_nm: float


FORCE_TIER_ORDER = (
    "L1_ultra_fragile",
    "L2_fragile",
    "L3_soft",
    "L4_standard",
    "L5_heavy",
    "L6_firm",
)

FORCE_TIER_SPECS: dict[str, ForceTierSpec] = {
    "L1_ultra_fragile": ForceTierSpec("L1_ultra_fragile", 180.0, 110.0, 0.60, 2.5),
    "L2_fragile": ForceTierSpec("L2_fragile", 260.0, 140.0, 0.70, 3.5),
    "L3_soft": ForceTierSpec("L3_soft", 770.0, 330.0, 0.85, 5.0),
    "L4_standard": ForceTierSpec("L4_standard", 1550.0, 520.0, 1.00, 7.0),
    "L5_heavy": ForceTierSpec("L5_heavy", 3800.0, 880.0, 1.10, 9.5),
    "L6_firm": ForceTierSpec("L6_firm", 7500.0, 1200.0, 1.20, 11.5),
}


@dataclass
class TactileGuardDecision:
    gripper_deg_cmd: float
    active_tier: str
    settled: bool
    crush_clamped: bool
    slip_escalated: bool
    reason: str


class TactileGraspGuard:
    """50 Hz tactile closed-loop gripper controller with bidirectional anti-crush & slip escalation."""

    def __init__(
        self,
        initial_tier: str = "L4_standard",
        closed_deg: float = 5.2,
        open_deg: float = 285.2,
        step_close_deg: float = 2.0,
        step_relief_deg: float = 1.5,
    ) -> None:
        if initial_tier not in FORCE_TIER_SPECS:
            raise ValueError(f"Unknown force tier: {initial_tier}")
        self.v13_enabled = self.require_verified = False
        self.session = None
        self.last_seq = -1
        self.last_frame_ns = 0
        self.active_tier = initial_tier
        self.closed_deg = float(closed_deg)
        self.open_deg = float(open_deg)
        self.step_close_deg = float(step_close_deg)
        self.step_relief_deg = float(step_relief_deg)
        self._prev_total_force = 0.0
        self._prev_cop_left = (1.5, 3.5)
        self._prev_cop_right = (1.5, 3.5)
        self._settled_ticks = 0
        self._asym_ticks = 0
        self._last_block_reason = ""
        self._last_escalate_mono = 0.0
        # V13.1 4-stage controller state (ported from rebot_tactile/controller.py)
        from rebot_contracts.v13 import SlipMonitor
        self.phase: str = "APPROACH"  # APPROACH | TOUCH_ALIGN | FORCE_REGULATE | HOLDING
        self._hold_slip_monitor = SlipMonitor()
        self._asym_travel_deg: float = 0.0
        self._eccentric_warning: bool = False
        self._object_dropped: bool = False
        self._auto_mode: bool = False
        self._auto_stiffness_done: bool = False
        self._auto_samples: list[tuple[float, float]] = []
        self._auto_target_adc: float | None = None
        self._auto_peak_adc: float | None = None
        self._hold_escalations: int = 0
        self._relief_steps: int = 0
        self._touch_brake_emitted: bool = False
        self._touch_deg: float | None = None
        self._peak_limited: bool = False
        self._torque_limited: bool = False
        self._last_tighten_mono: float = 0.0
        self._hold_ref_force: float = 0.0

    def reset_v13_contact_state(self) -> None:
        self.session = None
        self._settled_ticks = 0
        self._asym_ticks = 0
        self._last_block_reason = ""
        self.phase = "APPROACH"
        self._hold_slip_monitor.reset()
        self._asym_travel_deg = 0.0
        self._eccentric_warning = False
        self._object_dropped = False
        self._auto_stiffness_done = False
        self._auto_samples.clear()
        self._auto_target_adc = None
        self._auto_peak_adc = None
        self._hold_escalations = 0
        self._relief_steps = 0
        self._touch_brake_emitted = False
        self._touch_deg = None
        self._peak_limited = False
        self._torque_limited = False
        self._last_tighten_mono = 0.0
        self._hold_ref_force = 0.0

    def set_auto_mode(self, enabled: bool) -> None:
        flag = bool(enabled)
        if self._auto_mode != flag:
            self._auto_mode = flag
            self._auto_stiffness_done = False
            self._auto_samples.clear()
            self._auto_target_adc = None
            self._auto_peak_adc = None

    def set_tier(self, tier_id: str) -> None:
        if tier_id not in FORCE_TIER_SPECS:
            raise ValueError(f"Unknown force tier: {tier_id}")
        if self.active_tier == tier_id:
            return
        self.active_tier = tier_id
        self._settled_ticks = 0
        self._asym_ticks = 0

    def _estimate_auto_targets(self, tier_target: float, tier_peak: float) -> tuple[float, float]:
        if not self._auto_mode:
            return float(tier_target), float(tier_peak)
        if self._auto_target_adc is not None and self._auto_peak_adc is not None:
            return min(self._auto_target_adc, float(tier_target)), min(self._auto_peak_adc, float(tier_peak))
        if len(self._auto_samples) >= 3:
            g0, f0 = self._auto_samples[0]
            g1, f1 = self._auto_samples[-1]
            d_deg = abs(g0 - g1)
            d_f = f1 - f0
            if d_deg >= 3.0 and d_f >= 60.0:
                d_mm = max(0.3, d_deg * (85.0 / 273.7))
                k = max(0.0, d_f / d_mm)
                if k < 80.0:
                    tgt = min(900.0, max(350.0, 350.0 + 6.5 * k))
                    pk = min(float(tier_peak), 650.0)
                elif k < 350.0:
                    tgt = min(2200.0, max(900.0, 900.0 + 4.8 * (k - 80.0)))
                    pk = min(float(tier_peak), 1000.0)
                else:
                    tgt = min(4500.0, max(2200.0, 2200.0 + 3.0 * (k - 350.0)))
                    pk = min(float(tier_peak), 1300.0)
                self._auto_target_adc = tgt
                self._auto_peak_adc = pk
                self._auto_stiffness_done = True
                return min(tgt, float(tier_target)), min(pk, float(tier_peak))
        # Conservative soft-medium default while probing stiffness (never over-crushes soft toys)
        return min(float(tier_target), 1550.0), min(float(tier_peak), 1050.0)

    def _escalate_tier(self) -> bool:
        idx = FORCE_TIER_ORDER.index(self.active_tier)
        if idx + 1 < len(FORCE_TIER_ORDER):
            self.active_tier = FORCE_TIER_ORDER[idx + 1]
            return True
        return False

    def step(
        self,
        tactile: TactileFrame,
        current_gripper_deg: float,
        *,
        holding_in_air: bool = False,
        allow_slip_escalate: bool = True,
        allow_centering: bool = False,
        auto_probe: bool = False,
    ) -> TactileGuardDecision:
        # 0. Fail-safe: NEVER close blindly if SEN0705 tactile sensor is offline / stale / non-finite
        if (
            not tactile.sensor_ok
            or not math.isfinite(float(tactile.total_force_adc))
            or not math.isfinite(float(tactile.peak_cell_adc))
            or not math.isfinite(float(tactile.left_force_adc))
            or not math.isfinite(float(tactile.right_force_adc))
        ):
            self.last_seq = -1
            self._settled_ticks = 0
            return TactileGuardDecision(
                current_gripper_deg,
                self.active_tier,
                False,
                False,
                False,
                "sensor_offline_hold",
            )
        if tactile.monotonic_ns > 0 and (time.monotonic_ns() - int(tactile.monotonic_ns)) > 200_000_000:
            self._settled_ticks = 0
            return TactileGuardDecision(
                current_gripper_deg,
                self.active_tier,
                False,
                False,
                False,
                "sensor_stale_hold",
            )

        if self.v13_enabled:
            from rebot_contracts.v13 import LEVELS, centering_force_cap, ready, single_finger_or_pair_ready, target_reached
            if self.require_verified and not ready(tactile):
                self.last_seq = -1
                if not holding_in_air:
                    self._settled_ticks = 0
                    self._asym_ticks = 0
                self._last_block_reason = "unverified"
                return TactileGuardDecision(current_gripper_deg, self.active_tier, False, False, False, "unverified")
            if tactile.seq < self.last_seq and tactile.monotonic_ns > self.last_frame_ns:
                self._settled_ticks = 0
                self._asym_ticks = 0
                self.phase = "APPROACH"
                self._hold_slip_monitor.reset()
                self._touch_brake_emitted = False
                self._asym_travel_deg = 0.0
                self.last_seq = tactile.seq
                self.last_frame_ns = tactile.monotonic_ns
                self._last_block_reason = "reconnect"
                return TactileGuardDecision(current_gripper_deg, self.active_tier, False, False, False, "reconnect")
            if tactile.seq <= self.last_seq or tactile.monotonic_ns <= self.last_frame_ns:
                return TactileGuardDecision(current_gripper_deg, self.active_tier, self._settled_ticks >= 3,
                                            False, False, "duplicate")
            self.last_seq = tactile.seq
            self.last_frame_ns = tactile.monotonic_ns
            level = LEVELS[self.active_tier]
            tier_target, tier_peak_cap, hold_cap = level["effective"]
            if auto_probe:
                self.set_auto_mode(True)
            eff_target, eff_peak_cap = self._estimate_auto_targets(tier_target, tier_peak_cap)
            force = float(tactile.total_force_adc)
            peak = float(tactile.peak_cell_adc)
            f_left = float(tactile.left_force_adc)
            f_right = float(tactile.right_force_adc)
            f_min = min(f_left, f_right)
            f_max = max(f_left, f_right)

            # Strict legacy path (allow_centering=False) preserves all V13.1 contract tests verbatim
            if not allow_centering:
                touch = float(level["touch"])
                overloaded = force >= hold_cap or peak >= tier_peak_cap
                contact = f_min >= touch
                if overloaded:
                    self._settled_ticks = 0
                    self._asym_ticks = 0
                    self._last_block_reason = "pressure_limit"
                    return TactileGuardDecision(current_gripper_deg, self.active_tier, False, True, False, "pressure_limit")
                if tactile.slip_detected:
                    self._settled_ticks = 0
                    self._asym_ticks = 0
                    self._last_block_reason = "slip_detected"
                    return TactileGuardDecision(current_gripper_deg, self.active_tier, False, False, False, "slip_detected")
                if not contact and force >= 0.85 * tier_target:
                    self._settled_ticks = 0
                    self._last_block_reason = "asymmetric_contact"
                    return TactileGuardDecision(current_gripper_deg, self.active_tier, False, False, False, "asymmetric_contact")
                if f_min <= 0.0 and f_max >= touch:
                    self._settled_ticks = 0
                    self._asym_ticks = 0
                    self._last_block_reason = "asymmetric_contact"
                    return TactileGuardDecision(current_gripper_deg, self.active_tier, False, False, False, "asymmetric_contact")
                self._asym_ticks = 0
                reached, reach_kind = target_reached(tactile, self.active_tier)
                if reached:
                    self._settled_ticks += 1
                    self._last_block_reason = ""
                    return TactileGuardDecision(
                        current_gripper_deg,
                        self.active_tier,
                        self._settled_ticks >= 3,
                        False,
                        False,
                        "holding_target_force" if reach_kind == "target_force" else "holding_peak_limited",
                    )
                self._settled_ticks = 0
                self._last_block_reason = ""
                if contact:
                    prox = max(force / max(0.85 * tier_target, 1.0), peak / max(0.80 * tier_peak_cap, 1.0))
                    step_deg = 0.5 if prox >= 0.55 else min(1.0, 0.5 * self.step_close_deg)
                elif f_max >= 0.5 * touch:
                    step_deg = min(1.0, 0.5 * self.step_close_deg)
                else:
                    step_deg = self.step_close_deg
                return TactileGuardDecision(
                    max(self.closed_deg, current_gripper_deg - step_deg),
                    self.active_tier,
                    False,
                    False,
                    False,
                    "closing_to_target",
                )

            # ── 4-Stage Closed-Loop V13.1 Controller (ported from rebot_tactile/controller.py) ──
            level_touch = float(level["touch"])
            touch_adc = min(80.0, level_touch)
            peak_touch_adc = min(65.0, level_touch)
            any_contact = f_max >= touch_adc or peak >= peak_touch_adc
            both_contact = f_min >= touch_adc

            # Bounded bidirectional anti-crush micro-relief ONLY on genuine overshoot,
            # capped at touch_deg + 1.0 deg so relief can never ratchet off the object.
            genuine_overshoot = (
                peak >= 1.12 * eff_peak_cap
                or force >= max(1.25 * eff_target, 1.05 * hold_cap)
                or peak >= eff_peak_cap
                or force >= hold_cap
            )
            if genuine_overshoot:
                self._last_block_reason = "pressure_limit"
                if self._relief_steps >= 5:
                    return TactileGuardDecision(current_gripper_deg, self.active_tier, self.phase == "HOLDING", True, False, "pressure_limit")
                self._relief_steps += 1
                relief_deg = min(self.open_deg, current_gripper_deg + 0.4)
                if self._touch_deg is not None:
                    relief_deg = min(relief_deg, self._touch_deg + 1.0)
                return TactileGuardDecision(relief_deg, self.active_tier, self.phase == "HOLDING", True, False, "anti_crush_relief")

            # Stage 4: HOLDING — only place where slip detection runs (with bounded micro-tightening)
            if holding_in_air or self.phase == "HOLDING":
                if self.phase != "HOLDING":
                    self.phase = "HOLDING"
                    self._hold_slip_monitor.lock_reference(tactile)
                    self._hold_ref_force = force
                elif force > self._hold_ref_force:
                    self._hold_ref_force = force
                if force < 35.0:
                    self._object_dropped = True
                    self._last_block_reason = "object_dropped"
                    return TactileGuardDecision(current_gripper_deg, self.active_tier, False, False, False, "object_dropped")
                self._object_dropped = False
                slip_now = self._hold_slip_monitor.update(tactile)
                force_sag = self._hold_ref_force >= 120.0 and force < 0.72 * self._hold_ref_force
                if (slip_now or force_sag) and allow_slip_escalate and self._hold_escalations < 4:
                    now_m = time.monotonic()
                    if (now_m - self._last_tighten_mono) >= 0.12 and peak < 0.85 * eff_peak_cap and force < 0.85 * hold_cap:
                        self._hold_escalations += 1
                        self._last_tighten_mono = now_m
                        step_t = 1.5 if slip_now else 1.0
                        nxt = max(self.closed_deg, current_gripper_deg - step_t)
                        self._hold_slip_monitor.lock_reference(tactile)
                        return TactileGuardDecision(nxt, self.active_tier, True, False, True, "slip_tighten")
                self._last_block_reason = ""
                return TactileGuardDecision(current_gripper_deg, self.active_tier, True, False, False, "holding_target_force")

            # Stage 1: APPROACH — fast free-air closing with instant first-touch brake
            if self.phase == "APPROACH":
                if any_contact:
                    self.phase = "FORCE_REGULATE" if both_contact else "TOUCH_ALIGN"
                    self._asym_ticks = 0 if both_contact else 1
                    self._asym_travel_deg = 0.0
                    self._touch_deg = float(current_gripper_deg)
                    self._auto_samples.append((float(current_gripper_deg), force))
                    self._touch_brake_emitted = True
                    self._last_block_reason = ""
                    return TactileGuardDecision(current_gripper_deg, self.active_tier, False, False, False, "touch_brake")
                self._settled_ticks = 0
                self._last_block_reason = ""
                return TactileGuardDecision(
                    max(self.closed_deg, current_gripper_deg - 3.5),
                    self.active_tier,
                    False,
                    False,
                    False,
                    "closing_to_target",
                )

            # Record stiffness probe samples during gentle TOUCH_ALIGN / early FORCE_REGULATE
            if self._auto_mode and not self._auto_stiffness_done and any_contact and len(self._auto_samples) < 8:
                if not self._auto_samples or abs(self._auto_samples[-1][0] - current_gripper_deg) >= 0.7:
                    self._auto_samples.append((float(current_gripper_deg), force))
                    eff_target, eff_peak_cap = self._estimate_auto_targets(tier_target, tier_peak_cap)

            # Stage 2: TOUCH_ALIGN — generous single-finger centering & eccentric fallback (NEVER false-aborts slip)
            if self.phase == "TOUCH_ALIGN":
                if both_contact:
                    self.phase = "FORCE_REGULATE"
                    self._asym_ticks = 0
                else:
                    self._asym_ticks += 1
                    cent_cap = centering_force_cap(eff_target, eff_peak_cap, touch_adc)
                    reached_ecc, reach_kind_ecc, _ = single_finger_or_pair_ready(
                        tactile,
                        self.active_tier,
                        target_override=eff_target,
                        peak_override=eff_peak_cap,
                        touch_adc=touch_adc,
                    )
                    if (
                        reached_ecc
                        or force >= 1.25 * eff_target
                        or peak >= 1.15 * eff_peak_cap
                        or f_max >= cent_cap
                        or self._asym_travel_deg >= 22.0
                    ):
                        if f_max >= max(100.0, touch_adc) or peak >= 0.70 * eff_peak_cap:
                            self._eccentric_warning = True
                            self.phase = "FORCE_REGULATE"
                            self._last_block_reason = ""
                            return TactileGuardDecision(
                                current_gripper_deg,
                                self.active_tier,
                                False,
                                False,
                                False,
                                "eccentric_to_regulate",
                            )
                    step_c = 0.75
                    self._asym_travel_deg += step_c
                    self._settled_ticks = 0
                    self._last_block_reason = ""
                    return TactileGuardDecision(
                        max(self.closed_deg, current_gripper_deg - step_c),
                        self.active_tier,
                        False,
                        False,
                        False,
                        "centering_contact",
                    )

            # Stage 3: FORCE_REGULATE — proportional micro-step closing until target/peak reached -> HOLDING
            reached, reach_kind, ecc_warn = single_finger_or_pair_ready(
                tactile,
                self.active_tier,
                target_override=eff_target,
                peak_override=eff_peak_cap,
                touch_adc=touch_adc,
            )
            if reached or (self._eccentric_warning and f_max >= 100.0 and self._asym_travel_deg >= 22.0):
                self._eccentric_warning = self._eccentric_warning or ecc_warn
                if reach_kind in ("peak_limited", "eccentric_peak_limited"):
                    self._peak_limited = True
                self._settled_ticks += 1
                self._last_block_reason = ""
                if self._settled_ticks >= 3:
                    self.phase = "HOLDING"
                    self._hold_slip_monitor.lock_reference(tactile)
                    self._hold_ref_force = force
                reason_out = (
                    "holding_eccentric_contact"
                    if self._eccentric_warning
                    else ("holding_target_force" if reach_kind == "target_force" else "holding_peak_limited")
                )
                return TactileGuardDecision(
                    current_gripper_deg,
                    self.active_tier,
                    self._settled_ticks >= 3,
                    False,
                    False,
                    reason_out,
                )
            self._settled_ticks = 0
            self._last_block_reason = ""
            prox = max(force / max(0.85 * eff_target, 1.0), peak / max(0.80 * eff_peak_cap, 1.0))
            if prox >= 0.70:
                step_deg = 0.45
            elif prox >= 0.40:
                step_deg = 0.75
            else:
                step_deg = 1.15
            return TactileGuardDecision(
                max(self.closed_deg, current_gripper_deg - step_deg),
                self.active_tier,
                False,
                False,
                False,
                "regulating_force",
            )
        spec = FORCE_TIER_SPECS[self.active_tier]
        force = tactile.total_force_adc
        peak = tactile.peak_cell_adc

        # 1. Bidirectional anti-crush: immediately relieve if any single cell exceeds cap
        if peak > spec.single_cell_crush_cap_adc:
            nxt = min(self.open_deg, current_gripper_deg + self.step_relief_deg)
            self._prev_total_force = force
            self._prev_cop_left = tactile.cop_left_rc
            self._prev_cop_right = tactile.cop_right_rc
            return TactileGuardDecision(nxt, self.active_tier, False, True, False, "anti_crush_relief")

        # 2. Slip detection during lift / transit (explicit sensor slip, >25% force drop, or left/right CoP shift)
        cop_shift_l = abs(tactile.cop_left_rc[0] - self._prev_cop_left[0]) + abs(
            tactile.cop_left_rc[1] - self._prev_cop_left[1]
        )
        cop_shift_r = abs(tactile.cop_right_rc[0] - self._prev_cop_right[0]) + abs(
            tactile.cop_right_rc[1] - self._prev_cop_right[1]
        )
        cop_shift = max(cop_shift_l, cop_shift_r)
        sudden_drop = holding_in_air and self._prev_total_force > 100.0 and (force < 0.75 * self._prev_total_force)
        slip = bool(tactile.slip_detected or sudden_drop or (holding_in_air and cop_shift > 0.8))
        self._prev_total_force = force
        self._prev_cop_left = tactile.cop_left_rc
        self._prev_cop_right = tactile.cop_right_rc

        if slip and allow_slip_escalate:
            now_m = time.monotonic()
            escalated = False
            if now_m - self._last_escalate_mono >= 0.25:
                escalated = self._escalate_tier()
                if escalated:
                    self._last_escalate_mono = now_m
            nxt = max(self.closed_deg, current_gripper_deg - self.step_close_deg)
            return TactileGuardDecision(
                nxt,
                self.active_tier,
                False,
                False,
                escalated,
                "slip_escalated" if escalated else "slip_max_tier_tighten",
            )

        # 3. Approach target force band
        if force < 0.85 * spec.target_total_adc:
            self._settled_ticks = 0
            nxt = max(self.closed_deg, current_gripper_deg - self.step_close_deg)
            return TactileGuardDecision(nxt, self.active_tier, False, False, False, "closing_to_target")

        if force > 1.20 * spec.target_total_adc:
            nxt = min(self.open_deg, current_gripper_deg + 0.5 * self.step_relief_deg)
            return TactileGuardDecision(nxt, self.active_tier, True, False, False, "over_target_trim")

        self._settled_ticks += 1
        return TactileGuardDecision(
            current_gripper_deg,
            self.active_tier,
            self._settled_ticks >= 3,
            False,
            False,
            "holding_target_force",
        )
