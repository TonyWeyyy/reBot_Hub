"""V15 local operator session. All state is accessed under the twin service lock."""
from __future__ import annotations

import copy
import math
import secrets
import threading
import time

import numpy as np

from rebot_contracts import ControlMode, RTCommandPacket, v13


class SupersededCheck(ValueError):
    """A newer request invalidated a pending collision check."""


class TwinHold:
    # Leave comfortable scheduling/transport headroom while keeping tight deadman safety.
    TIMEOUT = .35
    ZERO_DRIFT_TOL = .015

    def __init__(self, service):
        self.s = service
        self.token = ""
        self.ended_token = ""
        self.revision = 0
        self.pulse_age_ms = self.measured_deg = None
        self.stall_since = None
        self._grip_gap = self._grip_sample = None
        self.seq = -1
        self.pulse_seq = -1
        self.last_input = self.deadline = 0.
        self.live = self.run_to_target = self.editing = False
        self.path = []
        self.checked = False
        self.checker = None
        self.anchor = None
        self.sent = None
        self.grip = None
        self.last_tick = 0.
        self.vel = np.zeros(6, dtype=float)
        self._initial_sent_mono = 0.
        self._checker_lock = threading.Lock()
        self._last_sf = None
        self._last_sf_mono = 0.

    @property
    def real(self):
        return self.s.bridge.backend_name == "real"

    def feedback(self, st, *, execute=False):
        if st is None or not 0 <= time.monotonic_ns() - st.monotonic_ns <= 100_000_000:
            raise ValueError("缺少新鲜关节反馈")
        q = np.asarray(st.q_act_rad, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all() or not math.isfinite(st.gripper_deg):
            raise ValueError("关节反馈无效")
        self.measured_deg = float(st.gripper_deg)
        if st.estop_latched or st.m6_fault_latched:
            raise ValueError("安全故障已锁存")
        if self.real:
            now_m = time.monotonic()
            # Avoid 50Hz blocking Unix-socket RPC inside tick(); use short-TTL cached SafetyStatus.
            if execute and self._last_sf is not None and (now_m - self._last_sf_mono) < 0.12 and self.s._lease_id:
                sf = self._last_sf
            else:
                sf = self.s.bridge.get_safety_status()
                self._last_sf = sf
                self._last_sf_mono = now_m
            if sf.estop_latched or sf.m6_fault_latched or sf.bus_released or sf.can_error or not sf.can_feedback_fresh:
                raise ValueError("请检查 CAN、七轴反馈和安全状态")
            if execute and sf.gravity_stale:
                raise ValueError("当前装配重力参数待验证")
            if execute and self.s._lease_id and (sf.watchdog_tripped or
                    sf.active_lease.lease_id != self.s._lease_id or sf.active_mode != ControlMode.TELEOP_STREAM):
                raise ValueError("实时控制权已失效，请重新同步")
            if execute and not (st.motors_enabled and sf.motors_enabled):
                raise ValueError("请先手动使能")
        return q

    def halt(self, reason, *, forget=False):
        s = self.s
        self.revision += 1
        self.stall_since = None
        self._grip_gap = self._grip_sample = None
        s._armed = False
        self.deadline = 0.
        self.run_to_target = False
        self.live = False
        s._arm_reason = reason
        s._pivot_auto_running = False
        s._pivot_state = "IDLE"
        s._release_lease()
        self.checked = False
        self.anchor = None
        self.path = []
        self.vel[:] = 0.
        self._initial_sent_mono = 0.
        self._last_sf = None
        self._last_sf_mono = 0.
        if forget:
            self.ended_token = self.token
            self.token = ""
            self.seq = -1
            self.pulse_seq = -1

    def _load_checker(self):
        if self.checker is None:
            from rebot_grasp_plugins.ik_solver import ChainedPinocchioIK
            self.checker = ChainedPinocchioIK(self.s.profile)

    def check_path(self, start, target, *, preview=False, concurrent=False, candidate=None):
        # Use the same attachment-aware MuJoCo contact check as grasp planning,
        # without its task-specific lateral plane.
        s = candidate or self.s
        self._load_checker()
        cfg = s.profile.primary_robot().safety_shield
        if s._dyn is None or not np.isfinite([start, target]).all():
            raise ValueError("运动学模型或目标无效")
        # Tolerate small zero-stop encoder negative/positive drift (<= 0.015 rad) at the resting start pose.
        eff_min = np.minimum(s._q_min, np.maximum(s._q_min - self.ZERO_DRIFT_TOL, np.minimum(start, s._q_min) - 1e-4))
        eff_max = np.maximum(s._q_max, np.minimum(s._q_max + self.ZERO_DRIFT_TOL, np.maximum(start, s._q_max) + 1e-4))
        if np.any(target < eff_min) or np.any(target > eff_max):
            raise ValueError("关节目标超限")
        if s._mode == "IK_3D" and not 0 <= s._ik_residual_mm <= 10:
            raise ValueError("IK 位置残差超过 10 mm")
        if s._mode == "TCP_PIVOT" and not (0 <= s._pivot_pos_err_mm <= 10 and 0 <= s._pivot_rot_err_deg <= 5):
            raise ValueError("定点姿态超差")
        lock = getattr(self.s, "_lock", None) if concurrent else None
        revision = self.revision
        if lock:
            lock.release()
        try:
            with self._checker_lock:
                check_fn = getattr(self.checker, "path_collision_free", None) or self.checker.self_collision_free
                if not check_fn(start, target):
                    raise ValueError("自碰撞 " + self.checker.last_collision)
        finally:
            if lock:
                lock.acquire()
        if revision != self.revision or (lock and not self.s._active):
            raise SupersededCheck("预检已被更新的操作取代")
        if lock:
            current = self.feedback(self.s.bridge.read_joint_state(), execute=self.s._armed)
            if np.max(np.abs(current-start)) > .015:
                raise ValueError("预检期间起点已变化，请重新检查路径")
        n = max(1, math.ceil(np.max(np.abs(target-start)) / .02))
        points = []
        for pose in np.linspace(start, target, n+1):
            xyz = s._fk(pose)[0]
            if (not np.isfinite(xyz).all() or np.any(xyz < cfg.workspace_min_m)
                    or np.any(xyz > cfg.workspace_max_m)
                    or np.linalg.norm(xyz[:2]) > min(.42, cfg.workspace_max_radius_m)
                    or xyz[2] < max(.05, cfg.table_z_m + cfg.table_clearance_m)):
                raise ValueError("路径超出遥控工作空间")
            if preview:
                points.append(xyz.tolist())
        if preview:
            self.path = points
            self.anchor = start.copy()
            self.checked = True
            s._last_error = ""

    def request(self, action, token, seq, sent_ms, live, payload):
        s = self.s
        now = time.monotonic()
        if not s._active:
            raise ValueError("请先打开数字孪生")
        if self.token and not s._armed and now - self.last_input > 60:
            self.halt("SESSION_EXPIRED", forget=True)
        if action == "sync" and not self.token:
            self.seq = -1
            self.pulse_seq = -1
        elif not self.token or not secrets.compare_digest(self.token, token):
            raise ValueError("请同步真机，控制权仅限一个窗口")
        age = time.time() - sent_ms / 1000.
        if action == "pulse":
            if not s._armed:
                raise ValueError("当前未执行")
            if seq <= self.pulse_seq:
                self.halt("DUPLICATE_PULSE", forget=True)
                raise ValueError("已忽略重复或乱序心跳")
            self.pulse_seq = seq
            self.pulse_age_ms = round(age*1000, 1)
            if not -.05 <= age <= .30:
                raise ValueError("心跳已过期，请重新操作")
            if now >= self.deadline:
                self.halt("WATCHDOG_TIMEOUT", forget=True)
                raise ValueError("按住操作已超时，请重新同步")
            self.last_input = now
            self.deadline = now + self.TIMEOUT - max(age, 0.)
            return {}
        if seq <= self.seq:
            raise ValueError("已忽略重复或乱序命令")
        self.seq = seq
        self.revision += 1
        if action in ("release", "leave"):
            self.halt("HOLD", forget=action == "leave")
            return {}
        if not -.025 <= age <= .25:
            raise ValueError("命令过期，请重新操作")
        if s._armed and now >= self.deadline:
            self.halt("WATCHDOG_TIMEOUT", forget=True)
            raise ValueError("按住操作已超时，请重新同步")
        self.last_input = now
        st = s.bridge.read_joint_state()
        q = self.feedback(st, execute=action in ("start", "run", "arm_live"))
        if action == "sync":
            self.halt("SYNCED")
            self._load_checker()
            st = s.bridge.read_joint_state()
            q = self.feedback(st)
            self.ended_token = ""
            self.token = secrets.token_hex(24)
            if s._mode == "MONITOR":
                s._mode = "IK_3D"
            s._q_des_rad = q.copy()
            s._gripper_des_deg = float(st.gripper_deg)
            pos, rot, _ = s._fk(q)
            s._ik_target_xyz = pos.tolist()
            s._R_ik_ref = rot.copy()
            s._ik_residual_mm = s._pivot_pos_err_mm = s._pivot_rot_err_deg = 0.
            s._capture_pivot_anchor(q)
            s._last_error = ""
            self.anchor = q
            s._cmd_seq += 1
            return {"session": self.token}
        if action == "arm_live":
            if s._lease_id:
                raise ValueError("控制权尚未释放")
            if s._armed:
                return {"armed": True, "live": True}
            if s._mode == "MONITOR":
                s._mode = "IK_3D"
            self._load_checker()
            # Auto-align target to current feedback pose so ARM live never jumps
            s._q_des_rad = q.copy()
            s._gripper_des_deg = float(st.gripper_deg)
            pos, rot, _ = s._fk(q)
            s._ik_target_xyz = pos.tolist()
            s._R_ik_ref = rot.copy()
            s._capture_pivot_anchor(q)
            self.anchor = q.copy()
            self.checked = True
            self.live = True
            self.run_to_target = False
            self.sent = q.copy()
            self.vel[:] = 0.
            self._initial_sent_mono = 0.
            self.grip = float(st.gripper_deg)
            self.deadline = time.monotonic() + self.TIMEOUT
            self.last_tick = time.monotonic()
            s._armed = True
            s._arm_reason = "LIVE"
            s._last_error = ""
            return {"armed": True, "live": True}
        if action in ("start", "run"):
            want_run = action == "run"
            if s._lease_id:
                raise ValueError("控制权尚未释放")
            if s._armed or s._mode == "MONITOR":
                raise ValueError("当前模式无法开始")
            if self.anchor is None or np.max(np.abs(q-self.anchor)) > math.radians(8):
                raise ValueError("起点已变化，请重新同步或预演")
            if not want_run and live and (np.max(np.abs(q-s._q_des_rad)) > .01 or abs(st.gripper_deg-s._gripper_des_deg) > .5):
                raise ValueError("实时跟随请先重新同步")
            if (want_run or not live) and not self.checked:
                raise ValueError("请先预演")
            # Run MuJoCo path collision check BEFORE starting the deadman timer so slow checks cannot consume TIMEOUT.
            self.check_path(q, s._q_des_rad, preview=True, concurrent=True)
            if hasattr(s, "_lock"):
                st = s.bridge.read_joint_state()
                q = self.feedback(st, execute=True)
            now_after = time.monotonic()
            self.live = (not want_run) and live
            self.run_to_target = want_run
            self.sent = q.copy()
            self.vel[:] = 0.
            self._initial_sent_mono = 0.
            self.grip = float(st.gripper_deg)
            self.deadline = now_after + self.TIMEOUT
            self.last_tick = now_after
            s._armed = True
            s._arm_reason = "LIVE" if self.live else ("RUNNING" if want_run else "EXECUTING")
            return {}
        if s._armed and (not self.live or action == "home"):
            raise ValueError("执行期间请先松开")
        if action == "home":
            payload = {"mode": "JOINT", "q_des_rad": s._home_q.tolist(), "gripper_deg": st.gripper_deg}
        if payload.get("udp_bridge") or payload.get("pivot_auto_running") or payload.get("pivot_action"):
            raise ValueError("真机仅允许人工持续控制")
        for field, size in (("q_des_rad",6), ("ik_target_xyz",3), ("pivot_rpy_deg",3)):
            if field in payload and (len(payload[field]) != size or not np.isfinite(payload[field]).all()):
                raise ValueError("目标维度或数值无效")
        if not all(math.isfinite(v) for v in payload.values() if isinstance(v, float)):
            raise ValueError("输入必须为有限数值")
        if "pivot_rpy_deg" in payload and np.any(np.abs(payload["pivot_rpy_deg"]) > [120., 50., 50.]):
            raise ValueError("旋转目标超出范围")
        if "ik_target_xyz" in payload:
            x, y, z = payload["ik_target_xyz"]
            if x < 0.08 or y < s.profile.primary_robot().safety_shield.workspace_min_m[1] or math.hypot(x, y) > .42 or not .05 <= z <= .62:
                raise ValueError("IK 目标超出安全工作范围 (x≥0.08, r≤0.42, z∈[0.05,0.62])")
        if s._armed and payload.get("mode") == "MONITOR":
            raise ValueError("请先停止联动")
        # Compute the edit on a detached draft. Only publish after validating the
        # entire path. No preview state is exposed while the service lock is free.
        draft = copy.copy(s)
        fields = [k for k in vars(s) if (k.startswith(("_ik_", "_pivot_")) and k != "_pivot_solver")
                  or k in ("_mode", "_q_des_rad", "_gripper_des_deg", "_max_speed_deg_s",
                           "_align_err_deg", "_R_ik_ref", "_cmd_seq", "_last_ui_hb_mono")]
        for k in fields:
            setattr(draft, k, copy.deepcopy(getattr(s, k)))
        self.editing = True
        try:
            draft.update_command(**payload)
        finally:
            self.editing = False
        self.check_path(q, draft._q_des_rad, preview=True, concurrent=True, candidate=draft)
        for k in fields:
            setattr(s, k, getattr(draft, k))
        s._last_error = ""
        return {}

    def _pause_close(self, now, initial):
        """Mirror RT's short free-air recovery without dropping the operator lease."""
        frame = self.s.bridge.read_tactile()
        reason = v13.frame_error(frame)
        start, first, cause = self._grip_gap or (now, None, reason)
        if not v13.installed(self.s.profile):
            reason = "sensor_version_mismatch"
        elif self._grip_gap and now - start >= .080:
            reason = cause
        elif frame is not None and frame.slip_detected:
            reason = "v13_slip"
        elif reason:
            if not initial and reason in v13.TRANSIENT_ERRORS:
                self._grip_gap = (start, None, reason)
                return True
        else:
            sample = (frame.seq, frame.monotonic_ns)
            last = first or self._grip_sample
            if last and any(a < b for a, b in zip(sample, last)):
                reason = "sensor_restart"
            elif self._grip_gap and not v13.free_air(frame, v13.LEVELS["L4_standard"]):
                reason = "unexpected_contact"
            elif self._grip_gap and last and not all(a > b for a, b in zip(sample, last)):
                return True
            elif self._grip_gap and first is None:
                self._grip_gap = (start, sample, cause)
                return True
            else:
                self._grip_gap = None
                self._grip_sample = sample
                return False
        raise ValueError("触觉无效，禁止收紧 · " + v13.FAULT_LABELS.get(reason, reason))

    def tick(self, st):
        s = self.s
        if not s._armed:
            return
        if time.monotonic() >= self.deadline:
            raise ValueError("WATCHDOG_TIMEOUT")
        q = self.feedback(st, execute=True)
        if np.max(np.abs(self.sent - q)) > math.radians(8):
            raise ValueError("虚实跟随偏差超过 8°")
        now = time.monotonic()
        dt = min(.02, max(0., now-self.last_tick))
        self.last_tick = now
        initial = not s._lease_id
        delta = s._q_des_rad - self.sent
        # Per-joint signed velocity vector slewed below RT acceleration limit (prevents >8 deg flip lag).
        accel = 2.0
        v_cap = math.radians(s._max_speed_deg_s)
        v_brake = np.sqrt(2.0 * accel * np.abs(delta))
        dq_des = np.sign(delta) * np.minimum(v_cap, np.minimum(v_brake, np.abs(delta) / max(dt, 1e-4)))
        max_dv = accel * dt
        self.vel = self.vel + np.clip(dq_des - self.vel, -max_dv, max_dv)
        self.vel = np.clip(self.vel, -v_cap, v_cap)
        step_vec = self.vel * dt
        # Clamp per-axis overshoot to target without sign reversal.
        target = np.where(np.abs(step_vec) >= np.abs(delta), s._q_des_rad, self.sent + step_vec)
        # v2.0 fix Bug #2: Do NOT run a 30-75 ms full MuJoCo collision sweep under _lock every 20 ms tick!
        # Full path collision pre-check already ran during preview/start. Here we enforce joint limits.
        if self.checker is not None:
            dyn = getattr(self.checker, "dyn", None)
            q_min = getattr(dyn, "q_min", None)
            q_max = getattr(dyn, "q_max", None)
            if q_min is not None and q_max is not None:
                target = np.clip(target, np.minimum(q_min, q), np.maximum(q_max, q))
        self.grip += float(np.clip(s._gripper_des_deg - self.grip, -60 * dt, 60 * dt))
        closing = (
            s.profile.assembly.end_effector == "tactile_gripper_v13"
            and min(self.grip, s._gripper_des_deg) < st.gripper_deg - 0.01
        )
        if not closing and s._gripper_des_deg > self.measured_deg + .8:
            self._grip_gap = None
        elif self.real and (closing or self._grip_gap) and self._pause_close(now, initial):
            self.grip = self.measured_deg
            self.stall_since = None
        if initial:
            self.sent = q.copy()
            self.vel[:] = 0.
            self.grip = float(st.gripper_deg)
            lease = s.bridge.acquire_motion_lease("digital_twin_v15", ControlMode.TELEOP_STREAM,
                                                  auto_enable_in_sim=not self.real)
            s._lease_id = lease.lease_id
            # v2.0 fix Bug #1: Invalidate cached SafetyStatus immediately after acquiring lease
            # so Tick #2 never reads stale lease_id="" inside the 0.12s cache TTL!
            self._last_sf = None
            self._last_sf_mono = 0.0
        if time.monotonic() >= self.deadline:
            raise ValueError("WATCHDOG_TIMEOUT")
        s.bridge.send_rt_command(RTCommandPacket(
            robot_id=s.bridge.robot_id, lease_id=s._lease_id, mode=ControlMode.TELEOP_STREAM,
            q_des_rad=(q if initial else target).tolist(), gripper_deg=float(st.gripper_deg) if initial else self.grip,
            max_speed_rad_s=v_cap, armed=not initial, deadman_pressed=True,
            tactile_guard_enabled=closing and not initial, tactile_force_tier="L4_standard"))
        self.sent = q.copy() if initial else target
        if initial:
            self._initial_sent_mono = time.monotonic()
        else:
            self._initial_sent_mono = 0.
            err_deg = abs(self.measured_deg - s._gripper_des_deg)
            final_step = self.run_to_target and abs(self.grip-s._gripper_des_deg) <= .8
            if (err_deg > .8 if final_step else abs(self.grip - self.measured_deg) > 4.):
                if self.stall_since is None or abs(self.measured_deg-self.stall_since[1]) > .5:
                    self.stall_since = (now, self.measured_deg)
                elif now-self.stall_since[0] > .6:
                    raise ValueError(f"夹爪未到位，实测 {self.measured_deg:.1f}°，请检查接触与保护状态")
            else:
                self.stall_since = None
            if (
                self.run_to_target
                and self._grip_gap is None
                and err_deg <= .8
                and np.max(np.abs(self.sent - s._q_des_rad)) <= 0.003
                and abs(self.grip - s._gripper_des_deg) <= 0.8
                and np.max(np.abs(q - s._q_des_rad)) <= 0.025
            ):
                self.halt("REACHED", forget=False)
