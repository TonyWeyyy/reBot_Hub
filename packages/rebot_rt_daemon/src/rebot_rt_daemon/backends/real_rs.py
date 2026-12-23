"""Real B601-RS SocketCAN motorbridge backend with LazyArm, safe bus release, and fault hygiene."""

from __future__ import annotations

from dataclasses import replace
import threading
import time
from typing import Any

import numpy as np

from rebot_contracts import HARD_RS00_KD_RANGE, HARD_RS06_KD_RANGE, RobotConfig

from rebot_contracts.can_link import MESSAGES, inspect_link

from .base import ArmBackend, BackendFeedback

try:
    from motorbridge import Controller, Mode
except ImportError:  # pragma: no cover
    Controller = None  # type: ignore[assignment]
    Mode = None  # type: ignore[assignment]

RUN_MODE_PARAM = 0x7005
MECH_POS_PARAM = 0x7019
PASSIVE_DEADLINE_S = .050
# Generic MotorBridge reads can retry several host IDs (~460 ms even with
# timeout_ms=50). Allow for the native poll quantum inside our 50 ms budget.
PASSIVE_SDK_TIMEOUT_MS = 38


def _close_motorbridge_handles(ctrl: Any, motors: list[Any], *, send_shutdown: bool = False) -> None:
    """Release native C motorbridge handles without leaking SocketCAN FDs or sending unwanted disable_all."""
    if send_shutdown and ctrl is not None:
        try:
            ctrl.shutdown()
        except Exception:
            pass
    for m in motors:
        try:
            if hasattr(m, "close"):
                m.close()
        except Exception:
            pass
    if ctrl is not None:
        if not send_shutdown:
            try:
                if hasattr(ctrl, "close_bus"):
                    ctrl.close_bus()
            except Exception:
                pass
        try:
            if hasattr(ctrl, "close"):
                ctrl.close()
        except Exception:
            pass


class RealB601RSBackend(ArmBackend):
    """Single-bus SocketCAN owner for RobStride RS06 x3 + RS00 x4 (6-DoF + J7 gripper).

    Enforces LazyArm: connect() only opens CAN and registers motors without enabling torque.
    Explicit enable() ensures MIT mode, reads live 0x7019 positions BEFORE energizing,
    enables motors with rollback on partial failure, and holds q_act immediately.
    """

    def __init__(self, robot_cfg: RobotConfig) -> None:
        self.cfg = robot_cfg
        self.right_wall = None
        self._watch = None
        self._io_lock = threading.Lock()
        self._ctrl = None
        self._motors: list = []
        self._enabled = False
        self._last_q = np.zeros(6, dtype=np.float64)
        self._last_dq = np.zeros(6, dtype=np.float64)
        self._last_tau = np.zeros(6, dtype=np.float64)
        self._last_t_mos = np.full(7, 25.0, dtype=np.float64)
        self._last_gripper_deg = self.cfg.end_effector.open_deg
        self._last_gripper_vel = 0.0
        self._last_gripper_tau = 0.0
        self._last_status_codes = [0] * 7
        self._trusted_positions = None
        self._trusted_time = 0.
        self._trusted_times_by_id: dict[int, float] = {}
        self._jump_ids: set[int] = set()
        self._j7_jump_count: int = 0
        self.can_ifindex: int | None = None
        self._last_complete_poll = 0.0
        self._poll_stop = threading.Event()
        self._poll_generation = 0
        self._feedback_ids: tuple[int, ...] = ()
        self._feedback_mono = 0.
        self._last_reply_time: float | None = None
        self._last_reply_mono: float | None = None
        self._passive = self._snapshot(False, {})

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def bus_connected(self) -> bool:
        return self._ctrl is not None and bool(self._motors)

    def _kd_cap_for_joint(self, idx: int) -> float:
        return float(HARD_RS06_KD_RANGE[1]) if idx < 3 else float(HARD_RS00_KD_RANGE[1])

    @property
    def feedback_ids(self) -> tuple[int, ...]:
        if not self.bus_connected or time.monotonic() - self._feedback_mono >= (.020 if self.enabled else 1.5):
            return ()
        return self._feedback_ids

    @property
    def can_feedback_fresh(self) -> bool:
        return len(self.feedback_ids) == 7 and bool(self._last_complete_poll)

    @property
    def feedback_sample_time(self) -> float:
        """Monotonic time of the oldest axis in the latest complete sample."""
        if not self.can_feedback_fresh:
            return 0.
        if not self.enabled:
            return self._last_complete_poll
        if self._watch is None:
            return 0.
        return min(self._watch._mono_rx.values(), default=0.)

    @property
    def last_reply_time(self) -> float | None:
        return self._last_reply_time

    @property
    def last_reply_mono(self) -> float | None:
        return self._last_reply_mono

    def _effective_stale_cap_s(self) -> float:
        base = float(self.cfg.mit_v15.feedback_max_age_s)
        if self.right_wall is not None and getattr(self.right_wall, "accepted", False):
            delay = float(getattr(self.right_wall, "delay", 0.0) or 0.0)
            if delay > 0.0:
                base = min(base, delay * 0.70)
        return float(min(0.040, max(0.020, base)))

    def _snapshot(self, valid, faults, extra=None):
        payload = {"hardware_faults": faults, "status_codes": list(self._last_status_codes)}
        if extra:
            payload.update(extra)
        return BackendFeedback(
            q_act=self._last_q.copy(), dq_act=self._last_dq.copy(), tau_act=self._last_tau.copy(),
            t_mos_c=self._last_t_mos.copy(), gripper_deg=float(self._last_gripper_deg),
            gripper_vel_rad_s=float(self._last_gripper_vel), gripper_torque_nm=float(self._last_gripper_tau),
            can_ok=valid, extra=payload,
        )

    def _invalidate(self):
        self._poll_generation += 1
        self._feedback_ids = ()
        self._last_complete_poll = 0.
        self._trusted_times_by_id.clear()
        self._passive = self._snapshot(False, {})

    def _passive_loop(self, stop: threading.Event) -> None:
        # This is the only passive reader. Never take the RT state lock or hold
        # the device lock over more than one bounded SDK call.
        delay = .5
        while not stop.is_set():
            if self._enabled:
                stop.wait(.1)
                delay = .5
                continue
            start = time.monotonic()
            generation = self._poll_generation
            values = {}
            last_reply = None
            for i in range(len(self.cfg.motors)):
                with self._io_lock:
                    if stop.is_set() or self._enabled or generation != self._poll_generation:
                        break
                    try:
                        deadline = time.monotonic() + PASSIVE_DEADLINE_S
                        value = float(self._motors[i].robstride_get_param_f32_host_id(
                            MECH_POS_PARAM, self.cfg.host_id, PASSIVE_SDK_TIMEOUT_MS))
                        if time.monotonic() <= deadline and np.isfinite(value):
                            values[i] = value
                            last_reply = time.time()
                    except Exception:
                        pass
                # Give waiting release/enable calls priority between axes.
                if stop.wait(.001):
                    return
            with self._io_lock:
                if stop.is_set() or self._enabled or generation != self._poll_generation:
                    continue
                complete = len(values) == 7
                # Never publish a half-new pose to FK or the digital twin.
                if complete:
                    self._last_q[:] = [values[i] for i in range(6)]
                    self._last_gripper_deg = float(np.rad2deg(values[6]))
                    self._last_dq.fill(0.)
                    self._last_tau.fill(0.)
                    self._last_gripper_tau = self._last_gripper_vel = 0.
                self._passive = self._snapshot(complete, {})
                self._feedback_ids = tuple(self.cfg.motors[i].motor_id for i in values)
                self._feedback_mono = time.monotonic()
                self._last_complete_poll = self._feedback_mono if complete else 0.
                if last_reply:
                    self._last_reply_time = last_reply
            delay = .5 if values else min(2., delay * 2)
            stop.wait(max(.001, start + delay - time.monotonic()))

    def verify_link(self) -> int | None:
        if self.cfg.can_channel != "can0":
            return None
        link = inspect_link()
        if link["code"] != "ready":
            raise RuntimeError(MESSAGES[link["code"]])
        if self.bus_connected and self.can_ifindex != link["ifindex"]:
            raise RuntimeError("CAN 适配器已更换，请在电机页重新初始化")
        return link["ifindex"]

    def connect(self) -> None:
        if Controller is None:
            raise RuntimeError("motorbridge is not installed in this environment")
        with self._io_lock:
            if self._ctrl is not None:
                return
            index = self.verify_link()
            ctrl = Controller(self.cfg.can_channel)
            motors: list = []
            try:
                for m in self.cfg.motors:
                    motors.append(ctrl.add_robstride_motor(m.motor_id, self.cfg.host_id, m.model))
            except Exception:
                _close_motorbridge_handles(ctrl, motors, send_shutdown=False)
                raise
            self.can_ifindex = index
            self._ctrl = ctrl
            self._motors = motors
            self._invalidate()
            self._last_reply_time = None
            self._poll_stop = threading.Event()
            threading.Thread(target=self._passive_loop, args=(self._poll_stop,),
                             name="rebot-can-passive", daemon=True).start()

    def release_bus(self) -> None:
        """Cleanly release SocketCAN handle while motors are disabled so MotorStudio/AutoTuner can own can0."""
        with self._io_lock:
            if self._enabled:
                raise RuntimeError("Cannot release CAN bus while 48V motors are enabled; safe-home and disable first")
            self._poll_stop.set()
            self._invalidate()
            ctrl = self._ctrl
            motors = list(self._motors)
            self._motors.clear()
            self._ctrl = None
            self.can_ifindex = None
        _close_motorbridge_handles(ctrl, motors, send_shutdown=False)

    def reacquire_bus(self) -> None:
        """Re-open SocketCAN handle after external diagnostics/calibration finishes."""
        self.connect()

    def clear_faults(self) -> None:
        with self._io_lock:
            for i, m in enumerate(self._motors):
                try:
                    if hasattr(m, "clear_error"):
                        m.clear_error()
                    if i < len(self._last_status_codes):
                        self._last_status_codes[i] = 0
                except Exception:
                    pass

    def enable(self) -> None:
        from .feedback_watch import FeedbackWatch
        if self.right_wall is None:
            raise RuntimeError("请通过 RT 服务使能电机")
        if not (self.cfg.mit_v15.feedback_cache and self.cfg.mit_v15.feedback_trusted):
            raise RuntimeError("需要完整实时反馈")
        if self._ctrl is None:
            self.connect()
        with self._io_lock:
            if not self._motors:
                raise RuntimeError("No RobStride motors registered on CAN bus")
            if not self.can_feedback_fresh:
                raise RuntimeError("没有完整的七轴反馈，请检查供电、急停及 CAN 连接")
            passive = self._passive
            self._invalidate()
            enabled_so_far: list = []
            try:
                # 1. Put all motors safely into MIT mode BEFORE energizing torque
                for m in self._motors:
                    try:
                        m.disable()
                    except Exception:
                        pass
                for m in self._motors:
                    m.ensure_mode(Mode.MIT, 1000)
                time.sleep(0.03)
                for idx, m in enumerate(self._motors):
                    if hasattr(m, "robstride_get_param_i8"):
                        try:
                            rm = int(m.robstride_get_param_i8(RUN_MODE_PARAM))
                            if rm != 0:
                                raise RuntimeError(f"Motor index {idx} failed MIT mode verify (run_mode={rm})")
                        except RuntimeError:
                            raise
                        except Exception:
                            pass

                # 2. Read live 0x7019 positions BEFORE enabling so first MIT frame holds q_act
                for i in range(min(6, len(self._motors))):
                    q_pos = float(self._motors[i].robstride_get_param_f32_host_id(MECH_POS_PARAM, self.cfg.host_id, 50))
                    if not np.isfinite(q_pos):
                        raise RuntimeError(f"Non-finite 0x7019 position on joint {i + 1}")
                    self._last_q[i] = q_pos
                if len(self._motors) >= 7:
                    g_pos = float(np.rad2deg(self._motors[6].robstride_get_param_f32_host_id(MECH_POS_PARAM, self.cfg.host_id, 50)))
                    if np.isfinite(g_pos):
                        self._last_gripper_deg = g_pos

                if len(self._motors) != 7 or not np.isfinite(g_pos):
                    raise RuntimeError("缺少完整的七轴位置反馈")
                measured = np.r_[self._last_q, np.deg2rad(self._last_gripper_deg)]
                if self._jump_ids:
                    reference = np.r_[passive.q_act, np.deg2rad(passive.gripper_deg)]
                    if not passive.can_ok or not np.all(np.abs(measured - reference) <= .005):
                        raise RuntimeError("跳变后七轴位置复读不一致，已中止使能，请核实现场姿态")
                self._trusted_positions = measured
                self._trusted_time = time.monotonic()
                self._trusted_times_by_id.clear()
                self._jump_ids.clear()
                self._watch = FeedbackWatch(self.cfg)
                # 3. Enable motors sequentially with guaranteed rollback on partial failure
                for m in self._motors:
                    m.enable()
                    enabled_so_far.append(m)
                time.sleep(0.02)

                # Ignore replies queued before the initial holds. Only fresh
                # type-2 frames from all seven IDs can complete the handshake.
                self._watch.not_before = time.time()
                self._watch._mono_not_before = time.monotonic()
                # 4. Immediately transmit zero-velocity hold MIT at measured q_act (zero snap)
                for i in range(min(6, len(self._motors))):
                    kd_hold = 12.0 if i < 3 else 4.0
                    self._motors[i].send_mit(float(self._last_q[i]), 0.0, 0.0, kd_hold, 0.0)
                    st = self._motors[i].get_state()
                    if st is not None:
                        self._last_q[i] = float(getattr(st, "pos", self._last_q[i]))
                        self._last_dq[i] = float(getattr(st, "vel", 0.0))
                        self._last_tau[i] = float(getattr(st, "torq", 0.0))
                        self._last_t_mos[i] = float(getattr(st, "t_mos", self._last_t_mos[i]))
                if len(self._motors) >= 7:
                    m7 = self.cfg.motors[6]
                    self._motors[6].send_mit(
                        float(np.deg2rad(self._last_gripper_deg)),
                        0.0,
                        float(m7.kp),
                        min(float(m7.kd), self._kd_cap_for_joint(6)),
                        0.0,
                    )
                deadline = time.monotonic() + .020
                while not self._watch.recent():
                    if time.monotonic() >= deadline:
                        fresh = set(self._watch.fresh_ids())
                        missing = [m.motor_id for m in self.cfg.motors if m.motor_id not in fresh]
                        raise RuntimeError(f"使能握手未收到七轴 20 ms 内有效反馈（缺 ID {missing}），已中止使能")
                    time.sleep(.00025)
                self._enabled = True
            except Exception:
                self._stop_watch()
                # Roll back every partially energized motor immediately
                for m in reversed(enabled_so_far):
                    try:
                        m.disable()
                    except Exception:
                        pass
                self._enabled = False
                raise

    def disable(self, *, force: bool = False) -> None:
        with self._io_lock:
            # Drop-proof guard: if elevated and not emergency forced, apply firm per-motor viscous braking
            # while holding kd within RS-06 (<=14) and RS-00 (<=4.5) protocol limits (never fade kd to 1.5!)
            uncertain = bool(self._jump_ids) or not self.can_feedback_fresh
            if self._enabled and self._motors and not force and (uncertain or np.max(np.abs(self._last_q)) > .12):
                try:
                    steps = 25
                    for k in range(steps):
                        alpha = 1.0 - (k / float(steps))
                        for i in range(min(6, len(self._motors))):
                            kd_brake = (14.0 if i < 3 else 4.5) * max(0.75, alpha)
                            kd_brake = min(kd_brake, self._kd_cap_for_joint(i))
                            kp_fade = 0. if uncertain else (18.0 if i < 3 else 8.0) * alpha
                            try:
                                target = 0. if uncertain else float(self._last_q[i])
                                self._motors[i].send_mit(target, 0.0, kp_fade, kd_brake, 0.0)
                                st = self._motors[i].get_state()
                                if st is not None:
                                    self._last_q[i] = float(getattr(st, "pos", self._last_q[i]))
                            except Exception:
                                pass
                        time.sleep(0.02)
                except Exception:
                    pass
            for m in self._motors:
                try:
                    m.disable()
                except Exception:
                    pass
            self._enabled = False
            self._invalidate()
            self._stop_watch()

    def _stop_watch(self):
        if self._watch is not None:
            self._watch.sock.close()
            self._watch = None

    def _validate_sample(self, sample, now, ages, drive_status):
        """Never publish a mixed seven-axis snapshot as an actuator reference."""
        ids = [m.motor_id for m in self.cfg.motors]
        extra = sample.extra
        extra["feedback_age_ms"] = [round(1000 * ages[mid], 3)
                                    if mid in ages and np.isfinite(ages[mid]) else None for mid in ids]
        extra["drive_status"] = [drive_status.get(mid) for mid in ids]
        faults = extra["motor_faults"]
        for mid in ids:
            if drive_status.get(mid) != 0x80:
                faults[f"joint{mid}"] = drive_status.get(mid, -1)
        pos = np.r_[sample.q_act, np.deg2rad(sample.gripper_deg)]
        valid = bool(sample.can_ok and not faults and np.isfinite(pos).all()
                     and np.isfinite(sample.dq_act).all() and np.isfinite(sample.gripper_vel_rad_s))
        if any(mid not in ages or not 0 <= ages[mid] <= .020 for mid in ids):
            valid = False
        if ages and max(ages.values()) - min(ages.values()) > .015:
            extra["incoherent_feedback"] = True
            valid = False
        anchor = self._trusted_positions
        j7_id = ids[6] if len(ids) >= 7 else 7
        arm_jumps: list[int] = []
        j7_jumped = False
        if anchor is not None:
            # Per-motor CAN frame interval prevents inter-axis age skew from tripping false speed jumps.
            rates = np.array([5., 4., 4., 6., 6., 5., 24.])
            bounds = np.zeros(len(ids), dtype=np.float64)
            for i, mid in enumerate(ids):
                sample_t_i = now - max(0.0, float(ages[mid])) if (mid in ages and np.isfinite(ages[mid])) else now
                prev_t_i = self._trusted_times_by_id.get(mid, self._trusted_time)
                dt_i = min(.035, max(.005, sample_t_i - prev_t_i))
                bounds[i] = .015 + dt_i * rates[i]
            jumps = np.flatnonzero((np.abs(pos - anchor) > bounds) | ~np.isfinite(pos))
            for idx in jumps:
                mid = ids[idx]
                if idx == 6 or mid == j7_id:
                    j7_jumped = True
                else:
                    arm_jumps.append(mid)
            self._jump_ids.update(arm_jumps)
        if j7_jumped:
            # v2.0 safety: J7 gripper anomaly MUST be isolated locally (clamp J7 rate only),
            # never escalating to full-arm ESTOP_LATCHED (kp=0 drop risk on J1-J6) and never freezing J7 forever.
            self._j7_jump_count += 1
            extra["gripper_jump_isolated"] = True
            extra["gripper_jump_count"] = self._j7_jump_count
            if anchor is not None:
                raw_j7 = float(pos[6])
                if np.isfinite(raw_j7) and np.isfinite(bounds[6]):
                    clamped_j7 = float(anchor[6]) + math.copysign(float(bounds[6]), raw_j7 - float(anchor[6]))
                else:
                    clamped_j7 = float(anchor[6])
                sample = replace(sample, gripper_deg=float(np.rad2deg(clamped_j7)), gripper_vel_rad_s=0.)
                pos[6] = clamped_j7
        if self._jump_ids:
            extra["jump_ids"] = sorted(self._jump_ids)
            valid = False
        if valid:
            self._trusted_positions = pos
            self._trusted_time = now
            for mid in ids:
                if mid in ages and np.isfinite(ages[mid]):
                    self._trusted_times_by_id[mid] = now - max(0.0, float(ages[mid]))
            return sample
        self._last_complete_poll = 0.
        extra["raw_positions_rad"] = [float(x) if np.isfinite(x) else None for x in pos]
        extra["hardware_faults"]["untrusted_feedback"] = 1
        if anchor is None:
            return replace(sample, can_ok=False)
        return replace(sample, can_ok=False, q_act=anchor[:6].copy(),
                       gripper_deg=float(np.rad2deg(anchor[6])), dq_act=np.zeros(6),
                       gripper_vel_rad_s=0.)

    def read_feedback(self) -> BackendFeedback:
        if not self._enabled:
            # Atomic replacement, readers receive their own arrays.
            sample = self._passive
            return replace(sample, q_act=sample.q_act.copy(), dq_act=sample.dq_act.copy(),
                           tau_act=sample.tau_act.copy(), t_mos_c=sample.t_mos_c.copy(),
                           can_ok=sample.can_ok and self.can_feedback_fresh)
        with self._io_lock:
            now = time.monotonic()
            hw_faults: dict[str, int] = {}
            motor_faults: dict[str, int] = {}
            extra_diag: dict[str, object] = {}
            if self._motors and self._enabled and self.cfg.mit_v15.feedback_cache and self.cfg.mit_v15.feedback_trusted:
                if self._watch is None or not self._watch.recent():
                    hw_faults["stale_feedback"] = 1
                    self._last_complete_poll = 0.
                else:
                    self._last_complete_poll = now
                for i in range(min(6, len(self._motors))):
                    st = self._motors[i].get_state()
                    if st is None:
                        hw_faults[f"joint{i+1}"] = -1
                        motor_faults[f"joint{i+1}"] = -1
                    else:
                        self._last_q[i] = float(getattr(st, "pos", self._last_q[i]))
                        self._last_dq[i] = float(getattr(st, "vel", self._last_dq[i]))
                        self._last_tau[i] = float(getattr(st, "torq", self._last_tau[i]))
                        self._last_t_mos[i] = float(getattr(st, "t_mos", self._last_t_mos[i]))
                        code = int(getattr(st, "status_code", 0) or 0)
                        self._last_status_codes[i] = code
                        if code >= 8:
                            hw_faults[f"joint{i + 1}"] = code
                            motor_faults[f"joint{i + 1}"] = code
                if len(self._motors) >= 7:
                    st7 = self._motors[6].get_state()
                    if st7 is None:
                        hw_faults["joint7"] = -1
                        motor_faults["joint7"] = -1
                    if st7 is not None:
                        self._last_gripper_deg = float(np.rad2deg(getattr(st7, "pos", np.deg2rad(self._last_gripper_deg))))
                        self._last_gripper_vel = float(getattr(st7, "vel", self._last_gripper_vel))
                        self._last_gripper_tau = float(getattr(st7, "torq", self._last_gripper_tau))
                        self._last_t_mos[6] = float(getattr(st7, "t_mos", self._last_t_mos[6]))
                        code7 = int(getattr(st7, "status_code", 0) or 0)
                        self._last_status_codes[6] = code7
                        if code7 >= 8:
                            hw_faults["joint7"] = code7
                            motor_faults["joint7"] = code7
                fresh = self._watch.fresh_ids() if self._watch else ()
                stale_cap_s = self._effective_stale_cap_s()
                statuses = getattr(self._watch, "drive_status", None) if self._watch else None
                status_map = statuses if isinstance(statuses, dict) else {}
                all_ids = [motor.motor_id for motor in self.cfg.motors]
                if self._watch:
                    raw_ages = self._watch.ages_s() if hasattr(self._watch, "ages_s") else {}
                    ages = raw_ages if isinstance(raw_ages, dict) else {}
                    # Bounded micro-drain (<=1.5 ms) when all 7 motors are healthy (0x80)
                    # to avoid transient inter-axis spread right after send_mit().
                    all_healthy = (
                        not motor_faults
                        and len(all_ids) == 7
                        and all(status_map.get(mid) == 0x80 for mid in all_ids)
                    )
                    if all_healthy and (
                        any(mid not in ages or not (0.0 <= float(ages[mid]) <= 0.015) for mid in all_ids)
                        or (ages and (max(ages.values()) - min(ages.values())) > 0.012)
                    ):
                        drain_deadline = time.monotonic() + 0.0020
                        for _ in range(8):
                            if time.monotonic() >= drain_deadline:
                                break
                            time.sleep(0.00025)
                            self._watch.recent()
                            raw_ages = self._watch.ages_s() if hasattr(self._watch, "ages_s") else {}
                            ages = raw_ages if isinstance(raw_ages, dict) else {}
                            statuses = getattr(self._watch, "drive_status", None)
                            status_map = statuses if isinstance(statuses, dict) else {}
                            if (
                                len(ages) == 7
                                and all(0.0 <= float(ages.get(mid, float("inf"))) <= 0.015 for mid in all_ids)
                                and (max(ages.values()) - min(ages.values())) <= 0.012
                            ):
                                break
                        now = time.monotonic()
                        fresh = self._watch.fresh_ids()
                        # Re-read motor state caches so positions match drained timestamps.
                        for i in range(min(6, len(self._motors))):
                            st_d = self._motors[i].get_state()
                            if st_d is not None:
                                self._last_q[i] = float(getattr(st_d, "pos", self._last_q[i]))
                                self._last_dq[i] = float(getattr(st_d, "vel", self._last_dq[i]))
                                self._last_tau[i] = float(getattr(st_d, "torq", self._last_tau[i]))
                                self._last_t_mos[i] = float(getattr(st_d, "t_mos", self._last_t_mos[i]))
                                code_d = int(getattr(st_d, "status_code", 0) or 0)
                                self._last_status_codes[i] = code_d
                                if code_d >= 8:
                                    hw_faults[f"joint{i + 1}"] = code_d
                                    motor_faults[f"joint{i + 1}"] = code_d
                        if len(self._motors) >= 7:
                            st7_d = self._motors[6].get_state()
                            if st7_d is not None:
                                self._last_gripper_deg = float(np.rad2deg(getattr(st7_d, "pos", np.deg2rad(self._last_gripper_deg))))
                                self._last_gripper_vel = float(getattr(st7_d, "vel", self._last_gripper_vel))
                                self._last_gripper_tau = float(getattr(st7_d, "torq", self._last_gripper_tau))
                                self._last_t_mos[6] = float(getattr(st7_d, "t_mos", self._last_t_mos[6]))
                                code7_d = int(getattr(st7_d, "status_code", 0) or 0)
                                self._last_status_codes[6] = code7_d
                                if code7_d >= 8:
                                    hw_faults["joint7"] = code7_d
                                    motor_faults["joint7"] = code7_d
                        if all(status_map.get(mid) == 0x80 for mid in all_ids) and len(fresh) == 7:
                            hw_faults.pop("stale_feedback", None)
                    try:
                        fresh_budget = self._watch.fresh_ids(max_age_s=stale_cap_s)
                    except TypeError:
                        fresh_budget = fresh
                else:
                    fresh_budget = ()
                    ages = {}
                missing_ids_20ms = [mid for mid in all_ids if mid not in fresh]
                missing_ids_budget = [mid for mid in all_ids if mid not in fresh_budget]
                max_age_s = max((float(ages.get(mid, float("inf"))) for mid in all_ids), default=float("inf")) if ages else float("inf")
                max_age_ms = round(max_age_s * 1000.0, 2) if np.isfinite(max_age_s) else None
                self._feedback_ids = tuple(
                    motor.motor_id for i, motor in enumerate(self.cfg.motors, 1)
                    if motor.motor_id in fresh and f"joint{i}" not in hw_faults)
                self._feedback_mono = now
                if self._feedback_ids:
                    self._last_reply_time = max(self._watch.rx[mid] for mid in self._feedback_ids)
                    self._last_reply_mono = now
                if len(self._feedback_ids) != 7:
                    hw_faults["stale_feedback"] = 1
                if hw_faults:
                    self._last_complete_poll = 0.
                extra_diag = {
                    "motor_faults": motor_faults,
                    "missing_ids_20ms": missing_ids_20ms,
                    "missing_ids_budget": missing_ids_budget,
                    "max_feedback_age_ms": max_age_ms,
                    "stale_cap_ms": round(stale_cap_s * 1000.0, 1),
                }
                sample = self._snapshot(not hw_faults, hw_faults, extra=extra_diag)
                return self._validate_sample(sample, now, ages, status_map)
            # An enabled backend without the type-2 monitor has no trustworthy
            # real-time snapshot. Never publish a partially refreshed SDK cache.
            sample = self._snapshot(False, {"unverified_feedback": 1}, extra={"motor_faults": {}})
            return self._validate_sample(sample, now, {}, {})

    def send_mit(
        self,
        q_des: np.ndarray,
        dq_des: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        tau_ff: np.ndarray,
        gripper_deg: float,
        gripper_mit: tuple[float, float, float, float, float] | None = None,
    ) -> bool:
        if not self._enabled or not self._motors:
            return True
        all_ok = True
        with self._io_lock:
            for i in range(min(6, len(self._motors))):
                try:
                    kd_safe = min(max(0.0, float(kd[i])), self._kd_cap_for_joint(i))
                    self._motors[i].send_mit(
                        float(q_des[i]),
                        float(dq_des[i]),
                        float(kp[i]),
                        kd_safe,
                        float(tau_ff[i]),
                    )
                    if self.cfg.mit_v15.feedback_cache:
                        st = self._motors[i].get_state()
                        if st is not None:
                            self._last_q[i] = float(getattr(st, "pos", self._last_q[i]))
                            self._last_dq[i] = float(getattr(st, "vel", self._last_dq[i]))
                            self._last_tau[i] = float(getattr(st, "torq", self._last_tau[i]))
                            self._last_t_mos[i] = float(getattr(st, "t_mos", self._last_t_mos[i]))
                            code = int(getattr(st, "status_code", 0) or 0)
                            self._last_status_codes[i] = code
                            if code >= 8:
                                all_ok = False
                except Exception:
                    all_ok = False
            if len(self._motors) >= 7:
                try:
                    m7 = self.cfg.motors[6]
                    if gripper_mit is not None:
                        g_pos, g_vel, g_kp, g_kd, g_tau = gripper_mit
                        self._motors[6].send_mit(
                            float(g_pos),
                            float(g_vel),
                            float(np.clip(g_kp, 0.0, float(m7.kp))),
                            min(max(0.0, float(g_kd)), self._kd_cap_for_joint(6)),
                            float(np.clip(g_tau, -2.5, 2.5)),
                        )
                    else:
                        self._motors[6].send_mit(
                            float(np.deg2rad(gripper_deg)),
                            0.0,
                            float(m7.kp),
                            min(float(m7.kd), self._kd_cap_for_joint(6)),
                            0.0,
                        )
                    if self.cfg.mit_v15.feedback_cache:
                        st7 = self._motors[6].get_state()
                        if st7 is not None:
                            self._last_gripper_deg = float(
                                np.rad2deg(getattr(st7, "pos", np.deg2rad(self._last_gripper_deg)))
                            )
                            self._last_gripper_vel = float(getattr(st7, "vel", self._last_gripper_vel))
                            self._last_gripper_tau = float(getattr(st7, "torq", self._last_gripper_tau))
                            self._last_t_mos[6] = float(getattr(st7, "t_mos", self._last_t_mos[6]))
                except Exception:
                    all_ok = False
        return all_ok

    def close(self) -> None:
        was_enabled = self._enabled
        if was_enabled:
            self.disable()
        with self._io_lock:
            self._poll_stop.set()
            self._invalidate()
            ctrl = self._ctrl
            motors = list(self._motors)
            self._motors.clear()
            self._ctrl = None
            self.can_ifindex = None
        _close_motorbridge_handles(ctrl, motors, send_shutdown=was_enabled)
