"""RS-00 J7 gripper force-control closed-loop controller (ported from rebot_grasp GraspDriver)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RSGripperTierParams:
    close_torque_nm: float
    hold_torque_nm: float
    post_contact_close_rad: float


_DEFAULT_TIER_PARAMS: dict[str, RSGripperTierParams] = {
    "L1_ultra_fragile": RSGripperTierParams(0.65, 0.35, 0.06),
    "L2_fragile": RSGripperTierParams(0.85, 0.45, 0.10),
    "L3_soft": RSGripperTierParams(1.15, 0.60, 0.15),
    "L4_standard": RSGripperTierParams(1.50, 0.80, 0.20),
    "L5_heavy": RSGripperTierParams(1.80, 1.05, 0.22),
    "L6_firm": RSGripperTierParams(2.10, 1.25, 0.25),
}


class RSGripperForceController:
    """Real-time MIT torque-closing + post-contact tightening + holding controller for J7 gripper.

    Mirrors ``rebot_grasp/drivers/robot/grasp_driver.py``:
      1. CLOSING: pure velocity-damped closing torque (kp=0, kd=kd_close, tau=close_sign*close_torque)
         while monitoring startup displacement, motor torque threshold, velocity stall, and closed hard-stop.
      2. TIGHTENING: compliant MIT position+torque target slightly past contact pos (+post_contact_close_rad)
         with kp=5.0, kd=1.0, tau=hold_torque.
      3. HOLDING: maintains target grasp squeeze with continuous hard-stop slip detection.
    """

    STATE_IDLE = "idle"
    STATE_CLOSING = "closing"
    STATE_TIGHTENING = "tightening"
    STATE_HOLDING = "holding"

    def __init__(
        self,
        *,
        closed_deg: float = 0.22,
        open_deg: float = 287.65,
        kp_move: float = 5.0,
        kd_move: float = 1.0,
        kd_close: float = 0.5,
        stall_vel_rad_s: float = 0.20,
        contact_torque_ratio: float = 0.35,
        startup_dist_rad: float = 0.25,
        post_contact_arrive_tol_rad: float = 0.03,
        post_contact_timeout_s: float = 0.30,
        hard_stop_margin_rad: float = 0.06,
        tau_max_nm: float = 2.4,
    ) -> None:
        self._closed_deg = float(closed_deg)
        self._open_deg = float(open_deg)
        self._kp_move = float(kp_move)
        self._kd_move = float(kd_move)
        self._kd_close = float(kd_close)
        self._stall_vel = float(stall_vel_rad_s)
        self._contact_torque_ratio = float(contact_torque_ratio)
        self._startup_dist = float(startup_dist_rad)
        self._post_contact_arrive_tol = float(post_contact_arrive_tol_rad)
        self._post_contact_timeout_s = float(post_contact_timeout_s)
        self._hard_stop_margin = float(hard_stop_margin_rad)
        self._tau_max = float(tau_max_nm)

        self._update_range_radians()
        self.state: str = self.STATE_IDLE
        self.force_tier: str = "L4_standard"
        self.done: bool = False
        self.grasped: bool = False
        self.slipped: bool = False
        self.reason: str = "idle"

        self._start_pos_rad: float = self._open_rad
        self._contact_pos_rad: float = self._open_rad
        self._target_pos_rad: float = self._open_rad
        self._close_torque_signed: float = self._close_sign * 1.50
        self._hold_torque_signed: float = self._close_sign * 0.80
        self._post_contact_rad: float = 0.20
        self._close_deadline: float = 0.0
        self._tighten_deadline: float = 0.0
        self._last_torque_nm: float = 0.0

    def _update_range_radians(self) -> None:
        self._closed_rad = math.radians(self._closed_deg)
        self._open_rad = math.radians(self._open_deg)
        self._open_sign = 1.0 if self._open_rad >= self._closed_rad else -1.0
        self._close_sign = -self._open_sign
        self._lo_rad = min(self._closed_rad, self._open_rad)
        self._hi_rad = max(self._closed_rad, self._open_rad)

    def set_range(self, closed_deg: float, open_deg: float) -> None:
        self._closed_deg = float(closed_deg)
        self._open_deg = float(open_deg)
        self._update_range_radians()

    @property
    def is_active(self) -> bool:
        return self.state != self.STATE_IDLE

    def is_holding(self, pos_rad: float) -> bool:
        if self.state != self.STATE_HOLDING:
            return False
        dist_from_closed = self._open_sign * (float(pos_rad) - self._closed_rad)
        return dist_from_closed > self._hard_stop_margin

    def start_close(
        self,
        start_pos_rad: float,
        *,
        now_mono: float,
        force_tier: str = "L4_standard",
        timeout_s: float = 4.5,
        close_torque_nm: float | None = None,
        hold_torque_nm: float | None = None,
        post_contact_close_rad: float | None = None,
    ) -> dict[str, Any]:
        tier_key = str(force_tier or "L4_standard")
        tp = _DEFAULT_TIER_PARAMS.get(tier_key, _DEFAULT_TIER_PARAMS["L4_standard"])
        c_tau = max(0.1, min(self._tau_max, abs(float(close_torque_nm)))) if close_torque_nm is not None else tp.close_torque_nm
        h_tau = max(0.1, min(self._tau_max, abs(float(hold_torque_nm)))) if hold_torque_nm is not None else tp.hold_torque_nm
        pc_rad = (
            max(0.0, min(0.30, float(post_contact_close_rad)))
            if post_contact_close_rad is not None
            else tp.post_contact_close_rad
        )

        self.force_tier = tier_key
        self._close_torque_signed = self._close_sign * min(self._tau_max, c_tau)
        self._hold_torque_signed = self._close_sign * min(self._tau_max, h_tau)
        self._post_contact_rad = pc_rad
        self._start_pos_rad = float(start_pos_rad)
        self._contact_pos_rad = float(start_pos_rad)
        self._target_pos_rad = float(start_pos_rad)
        self._close_deadline = float(now_mono) + max(0.5, float(timeout_s))
        self._tighten_deadline = 0.0
        self.done = False
        self.grasped = False
        self.slipped = False
        self.reason = "closing"
        self.state = self.STATE_CLOSING
        return self.status_dict(start_pos_rad, 0.0)

    def release(self) -> None:
        self.state = self.STATE_IDLE
        self.done = False
        self.grasped = False
        self.slipped = False
        self.reason = "idle"

    def _clamp_pos(self, pos_rad: float) -> float:
        return max(self._lo_rad, min(self._hi_rad, float(pos_rad)))

    def _begin_tightening(self, contact_pos_rad: float, now_mono: float, reason: str) -> None:
        self._contact_pos_rad = float(contact_pos_rad)
        target = self._clamp_pos(contact_pos_rad + self._close_sign * self._post_contact_rad)
        # Keep tightening target inside closing side beyond hard stop when possible
        hard_limit = self._closed_rad + self._open_sign * (0.5 * self._hard_stop_margin)
        if self._close_sign < 0.0:
            target = max(target, hard_limit)
        else:
            target = min(target, hard_limit)
        self._target_pos_rad = self._clamp_pos(target)
        if self._post_contact_rad <= 0.0 or abs(self._target_pos_rad - contact_pos_rad) <= 1e-6:
            self.state = self.STATE_HOLDING
            self.grasped = True
            self.done = True
            self.reason = f"holding:{reason}"
        else:
            self.state = self.STATE_TIGHTENING
            self._tighten_deadline = float(now_mono) + self._post_contact_timeout_s
            self.reason = f"tightening:{reason}"

    def tick(
        self,
        pos_rad: float,
        vel_rad_s: float,
        torq_nm: float,
        now_mono: float,
    ) -> tuple[float, float, float, float, float] | None:
        """Advance state machine by one RT tick; returns MIT 5-tuple or None if idle."""
        pos = float(pos_rad)
        vel = float(vel_rad_s)
        torq = float(torq_nm)
        self._last_torque_nm = torq

        if self.state == self.STATE_IDLE:
            return None

        if self.state == self.STATE_CLOSING:
            self._contact_pos_rad = pos
            moved = abs(pos - self._start_pos_rad) >= self._startup_dist
            # Allow contact detection at any distance if finger starts already close to object
            near_closed_hard_stop = (self._open_sign * (pos - self._closed_rad)) <= self._hard_stop_margin
            torque_loaded = abs(torq) >= self._contact_torque_ratio * abs(self._close_torque_signed)
            stopped = abs(vel) < self._stall_vel

            if near_closed_hard_stop and (moved or abs(pos - self._start_pos_rad) >= 0.05):
                self.state = self.STATE_IDLE
                self.grasped = False
                self.done = True
                self.reason = "empty_grasp_hard_stop"
                return None

            if moved and torque_loaded:
                self._begin_tightening(pos, now_mono, "torque_contact")
                return (self._target_pos_rad, 0.0, self._kp_move, self._kd_move, self._hold_torque_signed)

            if moved and stopped:
                self._begin_tightening(pos, now_mono, "stall_contact")
                return (self._target_pos_rad, 0.0, self._kp_move, self._kd_move, self._hold_torque_signed)

            if now_mono >= self._close_deadline:
                if (not near_closed_hard_stop) and moved and (torque_loaded or stopped):
                    self._begin_tightening(pos, now_mono, "deadline_contact")
                    return (self._target_pos_rad, 0.0, self._kp_move, self._kd_move, self._hold_torque_signed)
                self.state = self.STATE_IDLE
                self.grasped = False
                self.done = True
                self.reason = "close_timeout_empty"
                return None

            return (0.0, 0.0, 0.0, self._kd_close, self._close_torque_signed)

        if self.state == self.STATE_TIGHTENING:
            self._contact_pos_rad = pos
            near_closed_hard_stop = (self._open_sign * (pos - self._closed_rad)) <= (0.65 * self._hard_stop_margin)
            if near_closed_hard_stop:
                self.state = self.STATE_IDLE
                self.grasped = False
                self.done = True
                self.reason = "empty_grasp_collapsed"
                return None
            if abs(pos - self._target_pos_rad) <= self._post_contact_arrive_tol or now_mono >= self._tighten_deadline:
                self.state = self.STATE_HOLDING
                self.grasped = True
                self.done = True
                self.reason = "holding"
            return (self._target_pos_rad, 0.0, self._kp_move, self._kd_move, self._hold_torque_signed)

        if self.state == self.STATE_HOLDING:
            if not self.is_holding(pos):
                self.slipped = True
                self.grasped = False
                self.reason = "slipped_to_hard_stop"
            return (self._target_pos_rad, 0.0, self._kp_move, self._kd_move, self._hold_torque_signed)

        return None

    def status_dict(self, cur_pos_rad: float, cur_torq_nm: float) -> dict[str, Any]:
        return {
            "ok": True,
            "active": self.is_active,
            "state": self.state,
            "force_tier": self.force_tier,
            "done": self.done,
            "grasped": self.grasped,
            "is_holding": self.is_holding(cur_pos_rad),
            "slipped": self.slipped,
            "pos_deg": round(math.degrees(float(cur_pos_rad)), 2),
            "contact_deg": round(math.degrees(self._contact_pos_rad), 2),
            "target_deg": round(math.degrees(self._target_pos_rad), 2),
            "torque_nm": round(float(cur_torq_nm), 3),
            "reason": self.reason,
        }
