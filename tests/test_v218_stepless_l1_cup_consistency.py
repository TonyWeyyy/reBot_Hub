"""Regression tests for v2.18:
1. Stepless force control contact/probe reliability & heartbeat ordering.
2. Deadlock prevention: empty-jaw auto-clear on cancel & safe_home, loaded-jaw safety hold,
   and teleop.gripper_set(open) routing via grasp_pick_open when L0 lock/session is active.
3. L1_ultra_fragile ~22% softening (250/270/480 ADC, touch=48 ADC) & 4-stage touch brake.
4. Consistent cup grasp pose: MAD/central-strip denoising against flying pixels,
   canonical 28.6 deg (0.50 rad) pitch priority across table positions, and radial-local XYZ offset.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from types import SimpleNamespace as NS
from uuid import uuid4

import numpy as np
import pytest

from rebot_contracts import (
    CameraFrameMeta,
    ControlMode,
    DetectedObject,
    ExecutionMode,
    ShmCommandChannel,
    ShmTactileChannel,
    TactileFrame,
    get_hub_root,
    load_profile,
    v13,
)
from rebot_core import BeliefStore, PluginExecutionContext
from rebot_core.tactile_primitives import tactile_close_and_hold
from rebot_core.vision_grasp_config import VisionGraspConfigStore
from rebot_calib_plugins.tactile_calib import interpolate_six_level_targets
from rebot_grasp_plugins.deep_grasp_estimators import estimate_sidecup_grasps
from rebot_grasp_plugins.grasp_planner import plan_grasp_candidates
from rebot_rt_daemon.daemon import ReBotRTDaemon
from rebot_rt_daemon.stepless_guard import SteplessSession
from rebot_rt_daemon.tactile_guard import TactileGraspGuard
from rebot_teleop_plugins.jog_controller import teleop_gripper_set

PROFILE = get_hub_root() / "configs/profiles/b601_rs_workstation.yaml"


def _frame(seq: int, left: float, right: float, *, peak: float | None = None, ts_ns: int | None = None) -> TactileFrame:
    total = float(left + right)
    pk = float(peak if peak is not None else max(left, right) * 0.5)
    return TactileFrame(
        seq=seq,
        monotonic_ns=ts_ns if ts_ns is not None else time.monotonic_ns(),
        sensor_ok=True,
        pair_valid=True,
        sample_fresh=True,
        v13_verified=True,
        calibration_tag=v13.TAG,
        raw_changed=True,
        left_force_adc=float(left),
        right_force_adc=float(right),
        total_force_adc=total,
        peak_cell_adc=pk,
    )


def _quat_pitch_yaw(q: tuple[float, float, float, float]) -> tuple[float, float]:
    w, x, y, z = q
    ax = 1.0 - 2.0 * (y * y + z * z)
    ay = 2.0 * (x * y + z * w)
    az = 2.0 * (x * z - y * w)
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -az))))
    yaw = math.degrees(math.atan2(ay, ax))
    return pitch, yaw


def _make_mock_rt(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    rt = ReBotRTDaemon(
        load_profile(PROFILE),
        backend_override="mock",
        enable_keyboard_evdev=False,
        socket_path=tmp_path / "rt.sock",
        shm_prefix="v218_" + uuid4().hex[:8],
    )
    rt.backend.connect()
    rt.shm_cmd = ShmCommandChannel(rt.robot_id, create=True, prefix="cmd_" + uuid4().hex[:8])
    rt.shm_tactile = ShmTactileChannel(rt.robot_id, create=True, prefix="tac_" + uuid4().hex[:8])
    rt.backend.q = np.array(rt.robot_cfg.home_joints_rad, dtype=float)
    rt.backend.gripper_deg = rt._gripper_cmd_deg = 120.0
    rt.enable_motors()
    rt.tactile_guard.require_verified = True
    return rt


def _teardown_rt(rt: ReBotRTDaemon) -> None:
    try:
        rt.backend.disable(force=True)
    finally:
        for ch in (rt.shm_cmd, rt.shm_tactile):
            if ch is not None:
                ch.close()
                ch.unlink()
        rt.shm_cmd = rt.shm_tactile = None
        rt.stop()


# ── 1. Stepless force control contact & probe reliability ────────────────────


def test_stepless_single_finger_dip_and_probe_peak_promote(monkeypatch):
    ns = [10_000_000_000]
    monkeypatch.setattr(time, "monotonic_ns", lambda: ns[0])

    # Single-finger dip during PROBING/FORCE_REGULATE (real log: L=196, R=30.4) promotes to eccentric_hold
    s = SteplessSession("dip", "L4_standard", 0.0, 285.0, manual=600.0)
    pos = 180.0
    for i, (fl, fr) in enumerate([(0, 0), (120, 120), (120, 120), (196, 30.4), (210, 35)]):
        ns[0] += 30_000_000
        pos = s.tick(_frame(i + 1, fl, fr, peak=max(fl, fr) * 0.6, ts_ns=ns[0]), pos, pos, 0.2)
        assert s.phase != "FAULT_HOLD", f"Unexpected fault {s.reason} at step {i}"
    assert s.eccentric_hold is True

    # PROBING hitting initial probe cap (below session.limits) promotes via _finish_probe instead of relief/fault
    s2 = SteplessSession("probe_pk", "L4_standard", 0.0, 285.0, manual=1500.0)
    pos2 = 180.0
    ns[0] += 30_000_000
    pos2 = s2.tick(_frame(10, 120, 120, peak=90, ts_ns=ns[0]), pos2, pos2, 0.2)
    ns[0] += 30_000_000
    pos2 = s2.tick(_frame(11, 130, 130, peak=95, ts_ns=ns[0]), pos2, pos2, 0.2)
    assert s2.phase == "PROBING"
    ns[0] += 30_000_000
    pos2 = s2.tick(_frame(12, 300, 300, peak=520, ts_ns=ns[0]), pos2, pos2, 0.2)
    assert s2.phase in ("FORCE_REGULATE", "HOLDING"), f"phase={s2.phase}, reason={s2.reason}"
    assert s2.reliefs == 0


def test_tactile_close_and_hold_sends_heartbeat_before_begin():
    events: list[str] = []

    class _Bridge:
        def acquire_motion_lease(self, holder, mode):
            events.append("lease")
            return NS(lease_id="L1", holder=holder, mode=mode)

        def release_motion_lease(self, lease_id):
            events.append("release")

        def read_joint_state(self):
            return NS(gripper_deg=260.0, q_act_rad=[0.0] * 6)

        def send_rt_command(self, pkt):
            events.append(f"hb:{pkt.tactile_guard_enabled}")

        def set_tactile_config(self, **kw):
            if kw.get("begin"):
                events.append("begin")
                return {"ok": True, "session_id": "sid1"}
            return {"ok": True}

        def read_tactile(self):
            return _frame(5, 200, 200, peak=120)

        def get_safety_status(self):
            return NS(estop_latched=False, m6_fault_latched=False, estop_source="", m6_reason="")

        def get_tactile_guard_status(self):
            return {
                "ok": True,
                "session_id": "sid1",
                "phase": "HOLDING",
                "settled": True,
                "object_dropped": False,
                "v13_held": True,
                "sample_seq": 5,
            }

    ctx = NS(bridge=_Bridge(), profile=NS(primary_robot=lambda: NS(robot_id="b601_rs_primary")), cancel_event=None)
    out = tactile_close_and_hold(
        ctx,
        q_hold=[0.0] * 6,
        tier_cmd="auto",
        force_plan=NS(tier=NS(value="L4_standard")),
        closed_deg=0.0,
        open_deg=285.0,
        prior=NS(model_dump=lambda: {"firmness": 0.4, "fragility": 3, "friction_mu": 0.4}),
        poll_dt_s=0.001,
    )
    assert out.ok and out.grasped
    begin_idx = events.index("begin")
    assert events[begin_idx - 1] == "hb:False"
    assert events[begin_idx + 1] == "hb:True"


# ── 2. Deadlock & safe_home gripper unlock ───────────────────────────────────


def test_cancel_and_safe_home_unlock_when_empty_but_preserve_when_loaded(tmp_path: Path, monkeypatch):
    rt = _make_mock_rt(tmp_path, monkeypatch)
    try:
        lease = rt.acquire_lease("grasp_pick_close", ControlMode.TRAJ_TRACK)
        rt.shm_tactile.write(_frame(1, 0, 0, peak=0))
        begin = rt.set_tactile_config(
            begin=True, lease_id=lease.lease_id, calibration_version=v13.VERSION
        )
        sid = begin["session_id"]
        # Simulate session that reached HOLDING (_v13_held set) then faulted
        rt._v13_held = "L4_standard"
        rt.tactile_guard.session.phase = "FAULT_HOLD"
        rt.tactile_guard.session.reason = "contact_lost"
        rt.release_lease(lease.lease_id)

        # Case A: Loaded jaw (>=40 ADC) -> cancel & safe_home MUST preserve hold
        rt.shm_tactile.write(_frame(2, 200, 180, peak=120))
        rt.set_tactile_config(session_id=sid, cancel=True)
        assert rt._v13_held == "L4_standard"
        assert rt.tactile_guard.session is not None
        rt._start_safe_home(disable_on_done=False)
        assert rt._home_grip_reason == "held"
        assert rt._home_gripper_blocked is True
        rt._mode = ControlMode.HOLD_GRAVITY
        rt._home_status = "idle"

        # Case B: Verified empty jaw (<40 ADC) -> cancel & safe_home unlock cleanly!
        rt.shm_tactile.write(_frame(3, 0, 0, peak=0))
        rt.set_tactile_config(session_id=sid, cancel=True)
        assert rt._v13_held == ""
        assert rt._release_pending == ""
        assert rt.tactile_guard.session is None

        # Even if _v13_held was stale while faulted and jaw is empty, safe_home unlocks J7
        rt._v13_held = "L4_standard"
        rt._start_safe_home(disable_on_done=False)
        assert rt._home_grip_reason == ""
        assert rt._home_gripper_blocked is False
        assert rt._v13_held == ""
    finally:
        _teardown_rt(rt)


def test_teleop_gripper_open_uses_release_holder_when_l0_locked():
    seen_holders: list[str] = []

    def _stream(*args, **kwargs):
        seen_holders.append(str(kwargs.get("holder")))
        return {"ok": True, "arrived": True}

    now_ns = time.monotonic_ns()
    st = NS(q_act_rad=[0.0] * 6, gripper_deg=130.0, motors_enabled=True, monotonic_ns=now_ns)
    belief = BeliefStore()
    belief.set_held_object(None)
    ctx = NS(
        profile=NS(primary_robot=lambda: NS(end_effector=NS(closed_deg=0.0, open_deg=310.0))),
        belief=belief,
        cancel_event=NS(is_set=lambda: False),
        execution_mode=ExecutionMode.REAL_AUTO,
        bridge=NS(
            backend_name="real",
            get_safety_status=lambda: NS(
                active_mode=ControlMode.HOLD_GRAVITY,
                estop_latched=False,
                m6_fault_latched=False,
                motors_enabled=True,
                can_feedback_fresh=True,
            ),
            read_joint_state=lambda: st,
            gripper_force_release=lambda: None,
            get_tactile_guard_status=lambda: {"ok": True, "session_id": "stale_sid", "v13_held": "L4_standard"},
            stream_joint_trajectory=_stream,
        ),
    )
    res = teleop_gripper_set(ctx, {"action": "open"})
    assert res.ok
    assert seen_holders == ["grasp_pick_open"]


# ── 3. L1 ~22% softening & 4-stage touch brake ───────────────────────────────


def test_l1_softened_values_and_touch_brake():
    l1 = v13.LEVELS["L1_ultra_fragile"]
    assert l1["effective"] == (250.0, 270.0, 480.0)
    assert l1["touch"] == 48.0

    levels = interpolate_six_level_targets(
        510.0, 4710.0, 10160.0, fragile_peak=520.0, standard_peak=1460.0, firm_peak=1760.0
    )
    assert levels["ultra_fragile"] == {
        "target_force": 250.0,
        "max_peak_taxel": 270.0,
        "max_hold_force": 480.0,
    }

    guard = TactileGraspGuard(initial_tier="L1_ultra_fragile", closed_deg=0.0, open_deg=310.0)
    guard.v13_enabled = True
    guard.require_verified = True
    now_ns = time.monotonic_ns()
    dec = guard.step(_frame(1, 50.0, 0.0, peak=42.0, ts_ns=now_ns), 220.0, allow_centering=True)
    assert dec.reason == "touch_brake"


# ── 4. Consistent cup grasp pose & radial-local XYZ compensation ─────────────


def _synthetic_cup_rgbd(cx_b: float, cy_b: float, *, add_flying_outliers: bool = False):
    h, w = 240, 320
    fx = fy = 320.0
    px_c, py_c = w / 2.0, h / 2.0
    # Oblique wrist camera at (cx_b - 0.22, cy_b, 0.26) looking down-forward at the cup center
    cam_pos = np.array([cx_b - 0.22, cy_b, 0.26], dtype=np.float64)
    target = np.array([cx_b, cy_b, 0.055], dtype=np.float64)
    z_cam = target - cam_pos
    z_cam /= np.linalg.norm(z_cam)
    x_cam = np.cross(np.array([0.0, 0.0, 1.0]), z_cam)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    T_cb = np.eye(4, dtype=np.float64)
    T_cb[:3, 0] = x_cam
    T_cb[:3, 1] = y_cam
    T_cb[:3, 2] = z_cam
    T_cb[:3, 3] = cam_pos
    T_bc = np.linalg.inv(T_cb)

    depth = np.full((h, w), 0.60, dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.uint8)
    radius = 0.036
    # Generate dense front cylinder wall visible to the oblique wrist camera (z in [0.005, 0.105])
    for z_val in np.linspace(0.005, 0.105, 80):
        for ang in np.linspace(math.pi * 0.55, math.pi * 1.45, 120):
            xb = cx_b + radius * math.cos(ang)
            yb = cy_b + radius * math.sin(ang)
            pc = T_bc[:3, :3] @ np.array([xb, yb, z_val]) + T_bc[:3, 3]
            if pc[2] <= 0.05:
                continue
            u = int(round(pc[0] * fx / pc[2] + px_c))
            v = int(round(pc[1] * fy / pc[2] + py_c))
            if 0 <= u < w and 0 <= v < h:
                if float(pc[2]) < depth[v, u]:
                    depth[v, u] = float(pc[2])
                mask[v, u] = 255
    ys, xs = np.where(mask > 0)

    if add_flying_outliers:
        # Inject foreground flying pixels ~45mm closer to the robot along -X_base (edge noise)
        r_ang = math.atan2(cy_b, cx_b)
        for dz in np.linspace(0.03, 0.07, 6):
            for lat in (-0.025, 0.025):
                xb = cx_b - 0.080 * math.cos(r_ang) - lat * math.sin(r_ang)
                yb = cy_b - 0.080 * math.sin(r_ang) + lat * math.cos(r_ang)
                pc = T_bc[:3, :3] @ np.array([xb, yb, dz]) + T_bc[:3, 3]
                u = int(round(pc[0] * fx / pc[2] + px_c))
                v = int(round(pc[1] * fy / pc[2] + py_c))
                if 0 <= u < w and 0 <= v < h:
                    depth[v, u] = float(pc[2])
                    mask[v, u] = 255

    meta = CameraFrameMeta(
        cam_id="wrist_rgbd",
        width=w,
        height=h,
        fx=fx,
        fy=fy,
        cx=px_c,
        cy=py_c,
        depth_valid_min_m=0.05,
        depth_valid_max_m=1.2,
        t_cam2base_flat16=T_cb.reshape(-1).tolist(),
    )
    obj = DetectedObject(
        obj_id=1,
        label="cup",
        confidence=0.95,
        position_base_m=(cx_b, cy_b, 0.055),
        size_3d_m=(0.072, 0.072, 0.10),
        bbox_xyxy=(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())),
    )
    return obj, depth, mask, meta


def test_sidecup_denoise_and_canonical_pitch_consistency(tmp_path: Path):
    obj_clean, depth_clean, mask_clean, meta = _synthetic_cup_rgbd(0.42, 0.0, add_flying_outliers=False)
    obj_noisy, depth_noisy, mask_noisy, _ = _synthetic_cup_rgbd(0.42, 0.0, add_flying_outliers=True)
    c_clean = estimate_sidecup_grasps(obj_clean, depth_m=depth_clean, seg_mask=mask_clean, meta=meta)
    c_noisy = estimate_sidecup_grasps(obj_noisy, depth_m=depth_noisy, seg_mask=mask_noisy, meta=meta)
    assert c_clean and c_noisy
    assert abs(c_clean[0].grasp_pos_m[0] - c_noisy[0].grasp_pos_m[0]) <= 0.008
    p0, _ = _quat_pitch_yaw(c_clean[0].quat_wxyz)
    assert abs(p0 - math.degrees(0.50)) < 1.0

    # Check consistency across table positions (synthetic mode) + radial-local XYZ compensation
    profile = load_profile(PROFILE)
    store = VisionGraspConfigStore(config_path=tmp_path / "vg_v218.json")
    store.update({
        "cup_grasp_xyz_offset_m": [0.0, 0.0, 0.0],
        "cup_radial_bias_m": -0.010,
        "use_sidecup": True,
        "grasp_algorithm": "obb",
    })
    belief = BeliefStore()
    st = NS(q_act_rad=[0.0, 0.5, 0.8, -0.5, 0.0, 0.0], gripper_deg=270.0)
    bridge = NS(mock_sensors=True, backend_name="mock", read_camera=lambda _: None, read_joint_state=lambda: st)
    ctx = PluginExecutionContext(
        bridge=bridge,
        belief=belief,
        profile=profile,
        vram=None,
        execution_mode=ExecutionMode.SIM_RUN,
        vision_config_store=store,
    )
    for pos in [(0.38, 0.0, 0.07), (0.44, 0.12, 0.07), (0.44, -0.12, 0.07)]:
        cup = DetectedObject(
            obj_id=1,
            label="cup",
            confidence=0.95,
            position_base_m=pos,
            size_3d_m=(0.07, 0.07, 0.10),
            bbox_xyxy=(100.0, 100.0, 180.0, 220.0),
        )
        belief.update_detections([cup])
        res = plan_grasp_candidates(ctx, {"target": "cup", "algorithm": "obb", "use_sidecup": True})
        assert res.ok, res.summary
        assert res.data["algorithm_used"] == "sidecup"
        pitch_deg, _ = _quat_pitch_yaw(tuple(res.data["selected_grasp"]["quat_wxyz"]))
        assert abs(pitch_deg - math.degrees(0.50)) < 1.0, f"pos={pos} pitch={pitch_deg}"

    # Verify cup XYZ compensation is applied in radial-local frame when cup is off-center (+20.6 deg)
    off_pos = (0.40, 0.15, 0.07)
    cup_off = DetectedObject(
        obj_id=2,
        label="cup",
        confidence=0.95,
        position_base_m=off_pos,
        size_3d_m=(0.07, 0.07, 0.10),
        bbox_xyxy=(100.0, 100.0, 180.0, 220.0),
    )
    belief.update_detections([cup_off])
    store.update({"cup_grasp_xyz_offset_m": [0.0, 0.0, 0.0]})
    p_zero = plan_grasp_candidates(ctx, {"target": "cup", "algorithm": "obb", "use_sidecup": True})
    store.update({"cup_grasp_xyz_offset_m": [-0.020, 0.0, 0.015]})
    p_off = plan_grasp_candidates(ctx, {"target": "cup", "algorithm": "obb", "use_sidecup": True})
    g0 = np.asarray(p_zero.data["selected_grasp"]["grasp_pos_m"], dtype=float)
    g1 = np.asarray(p_off.data["selected_grasp"]["grasp_pos_m"], dtype=float)
    delta = g1 - g0
    r_xy = math.hypot(off_pos[0], off_pos[1])
    u_rad = np.array([off_pos[0] / r_xy, off_pos[1] / r_xy])
    u_lat = np.array([-u_rad[1], u_rad[0]])
    assert abs(float(np.dot(delta[:2], u_rad)) - (-0.020)) < 0.0015
    assert abs(float(np.dot(delta[:2], u_lat))) < 0.0015
    assert abs(float(delta[2]) - 0.015) < 0.0015
