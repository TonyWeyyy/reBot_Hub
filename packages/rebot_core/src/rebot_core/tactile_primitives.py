"""Reusable L1 tactile grasp, hold-verification, and release primitives.

Shared across visual grasping, sorting, dynamic 6D pick-and-place, handover,
and compliant placement so every skill delegates closing, anti-crush,
eccentric-contact tolerance, and slip recovery to the single L0 tactile
controller without duplicating contradictory checks in L1.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

from rebot_contracts import ControlMode, RTCommandPacket, v13


@dataclass
class TactileCloseOutcome:
    ok: bool
    grasped: bool
    closed_target_deg: float
    session_id: str | None = None
    close_reason: str = ""
    eccentric_used: bool = False
    peak_limited: bool = False
    torque_limited: bool = False
    tactile_aborted: bool = False
    abort_reason: str = ""
    guard_status: dict[str, Any] = field(default_factory=dict)
    last_frame: Any = None


def _is_frame_holding_live(frame: Any) -> bool:
    """Confirm sensor is live, non-zero contact exists, and under hard physical caps."""
    if not v13.ready(frame):
        return False
    f_l = float(getattr(frame, "left_force_adc", 0.0) or 0.0)
    f_r = float(getattr(frame, "right_force_adc", 0.0) or 0.0)
    total = float(getattr(frame, "total_force_adc", 0.0) or 0.0)
    peak = float(getattr(frame, "peak_cell_adc", 0.0) or 0.0)
    has_contact = total >= 40.0 or max(f_l, f_r) >= 40.0
    under_hard_caps = peak < float(v13.HARD_CAPS[1]) and total < float(v13.HARD_CAPS[2])
    return bool(has_contact and under_hard_caps)


def tactile_close_and_hold(
    ctx: Any,
    *,
    q_hold: list[float],
    tier_cmd: str,
    force_plan: Any,
    closed_deg: float,
    open_deg: float,
    prior: Any = None,
    gravity: bool = False,
    auto_overrides: dict[str, Any] | None = None,
    manual_target_force_adc: float | None = None,
    holder: str = "grasp_pick_close",
    max_iters: int = 500,
    poll_dt_s: float = 0.02,
    diagnose_fn: Any = None,
) -> TactileCloseOutcome:
    """Execute unified L0 tactile close (6-tier or stepless auto) and wait for HOLDING."""
    bridge = ctx.bridge
    robot_id = ctx.profile.primary_robot().robot_id
    lease = bridge.acquire_motion_lease(holder, ControlMode.TRAJ_TRACK)
    sid: str | None = None
    tg_st: dict[str, Any] = {}
    last_frame: Any = None
    empty_ticks = 0
    unready_ticks = 0
    grasped_ok = False
    tactile_aborted = False
    abort_reason = ""
    close_reason = ""
    eccentric_used = False
    peak_limited = False
    torque_limited = False

    def _send_hb(grip_target_deg: float, *, guard_enabled: bool = True) -> None:
        bridge.send_rt_command(
            RTCommandPacket(
                robot_id=robot_id,
                lease_id=lease.lease_id,
                mode=ControlMode.TRAJ_TRACK,
                q_des_rad=q_hold,
                gripper_deg=float(grip_target_deg),
                max_speed_rad_s=0.25,
                armed=True,
                tactile_guard_enabled=bool(guard_enabled),
                tactile_force_tier=tier_cmd,
            )
        )

    try:
        js_init = bridge.read_joint_state() if hasattr(bridge, "read_joint_state") else None
        init_grip = float(js_init.gripper_deg) if js_init is not None else float(open_deg)
        _send_hb(init_grip, guard_enabled=False)
        if prior is not None:
            begin = bridge.set_tactile_config(
                enabled=True,
                begin=True,
                lease_id=lease.lease_id,
                ceiling_tier=force_plan.tier.value,
                calibration_version=v13.VERSION,
                grasp_prior=prior.model_dump() if hasattr(prior, "model_dump") else prior,
                auto_config=auto_overrides,
                manual_target_force_adc=manual_target_force_adc,
                gravity_feedforward_enabled=gravity,
            )
            if not begin.get("ok"):
                return TactileCloseOutcome(
                    ok=False,
                    grasped=False,
                    closed_target_deg=float(open_deg),
                    tactile_aborted=True,
                    abort_reason=str(begin.get("error") or "grasp_session"),
                    guard_status=begin,
                )
            sid = begin.get("session_id")
            if not sid:
                return TactileCloseOutcome(
                    ok=False,
                    grasped=False,
                    closed_target_deg=float(open_deg),
                    tactile_aborted=True,
                    abort_reason="session_missing",
                    guard_status=begin,
                )
            _send_hb(float(closed_deg), guard_enabled=True)

        for _ in range(int(max_iters)):
            iter_t0 = time.monotonic()
            cancel_evt = getattr(ctx, "cancel_event", None)
            if cancel_evt is not None and cancel_evt.is_set():
                tactile_aborted = True
                abort_reason = "cancelled"
                break
            _send_hb(float(closed_deg), guard_enabled=True)

            frame = bridge.read_tactile()
            if frame is not None:
                last_frame = frame
            if hasattr(bridge, "get_tactile_guard_status"):
                try:
                    res = bridge.get_tactile_guard_status()
                    if isinstance(res, dict):
                        tg_st = res
                except Exception:
                    tg_st = {}
                lost_session = bool(sid and tg_st.get("session_id") != sid)
                if lost_session or tg_st.get("phase") == "FAULT_HOLD" or tg_st.get("close_inhibited"):
                    tactile_aborted = True
                    abort_reason = (
                        "session_lost"
                        if lost_session
                        else str(tg_st.get("last_block_reason") or "guard_fault")
                    )
                    break

            status = bridge.get_safety_status()
            if cancel_evt is not None and cancel_evt.is_set():
                tactile_aborted = True
                abort_reason = "cancelled"
                break
            if status.estop_latched or status.m6_fault_latched:
                tactile_aborted = True
                abort_reason = f"safety_latched:{status.estop_source or status.m6_reason}"
                break

            if not v13.ready(frame):
                unready_ticks += 1
                if unready_ticks >= 12:
                    tactile_aborted = True
                    if diagnose_fn is not None:
                        abort_reason = str(diagnose_fn(frame, force_plan.tier.value).get("reason_code") or "tactile_offline")
                    else:
                        abort_reason = v13.frame_error(frame) or "tactile_offline"
                    break
            else:
                unready_ticks = 0
                if (
                    tg_st.get("ok")
                    and tg_st.get("phase") == "HOLDING"
                    and tg_st.get("settled")
                    and not tg_st.get("object_dropped")
                    and tg_st.get("v13_held")
                    and frame.seq >= int(tg_st.get("sample_seq", 0) or 0)
                ):
                    eccentric_used = bool(tg_st.get("eccentric_warning"))
                    peak_limited = bool(tg_st.get("peak_limited"))
                    torque_limited = bool(tg_st.get("torque_limited"))
                    grasped_ok = True
                    close_reason = (
                        "verified_torque_limited_hold"
                        if torque_limited
                        else "verified_peak_limited_dual_contact"
                        if peak_limited and not eccentric_used
                        else "verified_auto_stiffness_hold"
                        if prior is not None
                        else "verified_eccentric_contact"
                        if eccentric_used
                        else "verified_dual_contact"
                    )
                    break

            js_now = bridge.read_joint_state()
            if (
                js_now is not None
                and frame is not None
                and v13.ready(frame)
                and float(js_now.gripper_deg) <= float(closed_deg) + 2.0
                and float(frame.total_force_adc) < 80.0
            ):
                empty_ticks += 1
                if empty_ticks >= 15:
                    close_reason = "reached_closed_without_contact"
                    break
            else:
                empty_ticks = 0

            rem = float(poll_dt_s) - (time.monotonic() - iter_t0)
            if rem > 0.0:
                time.sleep(rem)
    finally:
        bridge.release_motion_lease(lease.lease_id)
        if sid and not grasped_ok:
            try:
                bridge.set_tactile_config(session_id=sid, cancel=True)
            except Exception:
                pass

    if tactile_aborted:
        return TactileCloseOutcome(
            ok=False,
            grasped=False,
            closed_target_deg=float(open_deg),
            session_id=sid,
            tactile_aborted=True,
            abort_reason=abort_reason,
            guard_status=tg_st,
            last_frame=last_frame,
        )

    feedback = bridge.read_joint_state()
    if close_reason == "reached_closed_without_contact":
        return TactileCloseOutcome(
            ok=True,
            grasped=False,
            closed_target_deg=float(feedback.gripper_deg) if feedback is not None else float(closed_deg),
            session_id=sid,
            close_reason=close_reason,
            guard_status=tg_st,
            last_frame=last_frame,
        )

    # Trust L0's unified HOLDING settlement. Only verify sensor liveness, non-zero contact,
    # and hard physical ceilings (never bounce open on benign 2-6% tier peak overshoot!).
    tac_confirm = bridge.read_tactile() or last_frame
    if not (feedback is not None and grasped_ok and _is_frame_holding_live(tac_confirm)):
        return TactileCloseOutcome(
            ok=False,
            grasped=False,
            closed_target_deg=float(open_deg),
            session_id=sid,
            close_reason=close_reason or "contact_unconfirmed",
            abort_reason="contact_unconfirmed",
            guard_status=tg_st,
            last_frame=tac_confirm,
        )

    fb_deg = float(feedback.gripper_deg)
    l0_cmd_deg = tg_st.get("gripper_cmd_deg")
    if isinstance(l0_cmd_deg, (int, float)) and math.isfinite(float(l0_cmd_deg)):
        closed_target = min(fb_deg, float(l0_cmd_deg))
    else:
        closed_target = fb_deg

    return TactileCloseOutcome(
        ok=True,
        grasped=True,
        closed_target_deg=float(closed_target),
        session_id=sid,
        close_reason=close_reason,
        eccentric_used=eccentric_used,
        peak_limited=peak_limited,
        torque_limited=torque_limited,
        guard_status=tg_st,
        last_frame=tac_confirm,
    )


def tactile_verify_hold(
    ctx: Any,
    *,
    session_id: str | None = None,
    require_pair: bool = True,
) -> tuple[bool, Any, dict[str, Any]]:
    """Verify object is still held cleanly after lift or transport."""
    bridge = ctx.bridge
    tac = bridge.read_tactile()
    tg_st: dict[str, Any] = {}
    if hasattr(bridge, "get_tactile_guard_status"):
        try:
            res = bridge.get_tactile_guard_status()
            if isinstance(res, dict):
                tg_st = res
        except Exception:
            tg_st = {}
    if not require_pair:
        return True, tac, tg_st

    def _ok_frame(f: Any) -> bool:
        if not v13.ready(f):
            return False
        total = float(getattr(f, "total_force_adc", 0.0) or 0.0)
        f_max = max(
            float(getattr(f, "left_force_adc", 0.0) or 0.0),
            float(getattr(f, "right_force_adc", 0.0) or 0.0),
        )
        return bool(total >= 40.0 or (bool(tg_st.get("eccentric_warning")) and f_max >= 40.0))

    if not _ok_frame(tac):
        time.sleep(0.03)
        tac = bridge.read_tactile() or tac
    frame_ok = _ok_frame(tac)
    if session_id:
        session_ok = tg_st.get("session_id") == session_id and bool(tg_st.get("settled")) and not bool(tg_st.get("object_dropped"))
        return bool(frame_ok and session_ok), tac, tg_st
    return bool(frame_ok and not bool(tg_st.get("object_dropped"))), tac, tg_st


def tactile_release_and_open(
    ctx: Any,
    q_hold: list[float],
    open_deg: float,
    *,
    session_id: str | None = None,
    is_mock_backend: bool = False,
    timeout_s: float = 1.2,
    verify_mock: bool = False,
) -> None:
    """Cleanly cancel/release any active L0 tactile hold and open gripper to open_deg."""
    bridge = ctx.bridge
    try:
        bridge.gripper_force_release()
    except Exception:
        pass
    try:
        if session_id:
            bridge.set_tactile_config(session_id=session_id, cancel=True)
        else:
            bridge.set_tactile_config(enabled=False)
    except Exception:
        pass
    opened = bridge.stream_joint_trajectory(
        [q_hold] * 4,
        gripper_deg=float(open_deg),
        holder="grasp_pick_open",
        mode=ControlMode.TRAJ_TRACK,
        max_speed_rad_s=0.30,
        cbf_enabled=False,
        dt_s=0.015,
        dry_run=False,
        cancel_event=getattr(ctx, "cancel_event", None),
        wait_in_mock=verify_mock,
        wait_for_arrival=not is_mock_backend or verify_mock,
        require_arrival=getattr(bridge, "backend_name", "mock") == "real" or verify_mock,
        check_gripper_arrival=True,
    )
    cancel_evt = getattr(ctx, "cancel_event", None)
    if cancel_evt is not None and cancel_evt.is_set():
        raise RuntimeError("已取消张爪")
    if not opened.get("ok"):
        raise RuntimeError(f"夹爪打开失败 {opened.get('error')}")
    if getattr(bridge, "rt_daemon", None) is not None:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            if cancel_evt is not None and cancel_evt.is_set():
                break
            js = bridge.read_joint_state()
            if js is not None and abs(float(js.gripper_deg) - float(open_deg)) <= 4.0:
                break
            time.sleep(0.02)
