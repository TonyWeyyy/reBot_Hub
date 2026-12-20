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
        self._last_escalate_mono = 0.0

    def set_tier(self, tier_id: str) -> None:
        if tier_id not in FORCE_TIER_SPECS:
            raise ValueError(f"Unknown force tier: {tier_id}")
        if self.active_tier == tier_id:
            return
        self.active_tier = tier_id
        self._settled_ticks = 0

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
            from rebot_contracts.v13 import LEVELS, ready
            if self.require_verified and not ready(tactile):
                self.last_seq = -1
                self._settled_ticks = 0
                return TactileGuardDecision(current_gripper_deg, self.active_tier, False, False, False, "unverified")
            if tactile.seq < self.last_seq and tactile.monotonic_ns > self.last_frame_ns:
                self._settled_ticks = 0
                self.last_seq = tactile.seq
                self.last_frame_ns = tactile.monotonic_ns
                return TactileGuardDecision(current_gripper_deg, self.active_tier, False, False, False, "reconnect")
            if tactile.seq <= self.last_seq or tactile.monotonic_ns <= self.last_frame_ns:
                return TactileGuardDecision(current_gripper_deg, self.active_tier, self._settled_ticks >= 3,
                                            False, False, "duplicate")
            self.last_seq = tactile.seq
            self.last_frame_ns = tactile.monotonic_ns
            level = LEVELS[self.active_tier]
            target, peak_cap, hold = level["effective"]
            force = tactile.total_force_adc
            overloaded = force >= hold or tactile.peak_cell_adc >= peak_cap
            contact = min(tactile.left_force_adc, tactile.right_force_adc) >= level["touch"]
            asymmetric = (min(tactile.left_force_adc, tactile.right_force_adc) <= 0 and
                          max(tactile.left_force_adc, tactile.right_force_adc) >= level["touch"])
            if overloaded or asymmetric or tactile.slip_detected or (not contact and force >= target*.85):
                self._settled_ticks = 0
                return TactileGuardDecision(current_gripper_deg, self.active_tier, False, overloaded, False,
                                            "pressure_limit" if overloaded else "unstable_contact")
            if force >= .85 * target and contact:
                self._settled_ticks += 1
                return TactileGuardDecision(current_gripper_deg, self.active_tier, self._settled_ticks >= 3,
                                            False, False, "holding_target_force")
            self._settled_ticks = 0
            return TactileGuardDecision(max(self.closed_deg, current_gripper_deg - self.step_close_deg),
                                        self.active_tier, False, False, False, "closing_to_target")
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
