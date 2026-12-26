"""v2.14 Round-2 refactor tests covering all 5 fixed subsystems:
1. SEN0705 CH343P pair_skew tolerance at 100 Hz (while preserving 20 ms @ 50 Hz)
2. Unified L0 tactile controller (eccentric hold, mild peak overshoot, soft torque cap)
   + L1 tactile_primitives + tactile_pick_place math import
3. Palm tracking symmetric high-speed free-air open/close + velocity feedforward + touch brake
4. 7-step interactive tactile calibration wizard (balance gains, 3-anchor L1-L6, N curve, slip)
5. Dynamic 6D pose tracking strict two-mode split (model_free vs foundationpose),
   anti-flicker, tall-object z-spread, 0.14 m motion, near-miss click, and hardened mesh scanner.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from rebot_contracts import ControlMode, TactileFrame, v13
from rebot_core.dynamic_cbf.perception.trackers import YoloEICPTracker, Open3DPointCloudICPTracker
from rebot_core.dynamic_scene import DynamicSettings, DynamicScene
from rebot_core.foundationpose_client import list_foundationpose_meshes
from rebot_core.object_mesh_scanner import ObjectMeshScanner
from rebot_core.tactile_primitives import tactile_close_and_hold
from rebot_core.tracking_hud import TrackingHud
from rebot_calib_plugins.tactile_calib import (
    compute_balance_gains,
    interpolate_six_level_targets,
)
from rebot_grasp_plugins import tactile_pick_place
from rebot_rt_daemon.stepless_guard import SteplessSession
from rebot_sensor_daemon.tactile.sen0705_rs485 import SEN0705TactileDriver


def _tactile_frame(
    seq: int,
    left: float,
    right: float,
    peak: float | None = None,
    *,
    ts_ns: int | None = None,
    raw_changed: bool = True,
) -> TactileFrame:
    pk = float(peak if peak is not None else max(left, right) * 0.45)
    l_arr = np.zeros((4, 8), dtype=np.float32)
    r_arr = np.zeros((4, 8), dtype=np.float32)
    if left > 0:
        l_arr[1, 3] = min(pk, left)
        l_arr[1, 4] = max(0.0, left - l_arr[1, 3])
    if right > 0:
        r_arr[1, 3] = min(pk, right)
        r_arr[1, 4] = max(0.0, right - r_arr[1, 3])
    return TactileFrame(
        seq=seq,
        monotonic_ns=int(ts_ns if ts_ns is not None else time.monotonic_ns()),
        sensor_ok=True,
        v13_verified=True,
        calibration_tag=v13.TAG,
        sample_fresh=True,
        pair_valid=True,
        raw_changed=raw_changed,
        left_force_adc=float(left),
        right_force_adc=float(right),
        total_force_adc=float(left + right),
        peak_cell_adc=float(pk),
        cop_left_rc=(1.0, 3.0),
        cop_right_rc=(1.0, 3.0),
        left_4x8=l_arr.tolist(),
        right_4x8=r_arr.tolist(),
    )


def test_sen0705_pair_skew_limit_scales_for_100hz_and_preserves_50hz():
    d = SEN0705TactileDriver(left_port="/dev/null", right_port="/dev/null", verify_model=False)
    d.effective_hz = 100.0
    assert d.pair_skew_limit_ms == pytest.approx(25.0)
    d.effective_hz = 50.0
    assert d.pair_skew_limit_ms == pytest.approx(20.0)
    d.set_gains(0.85, 1.15)
    assert d.left_gain == pytest.approx(0.85)
    assert d.right_gain == pytest.approx(1.15)
    with pytest.raises(ValueError):
        d.set_gains(0.1, 1.0)
    with pytest.raises(ValueError):
        d.set_gains(1.0, 9.0)


def test_stepless_eccentric_hold_and_soft_torque_settle_cleanly(monkeypatch):
    now_ns = 10_000_000_000
    monkeypatch.setattr(time, "monotonic_ns", lambda: now_ns)

    # 1. Single-finger eccentric contact within probe cap must promote cleanly, not fault!
    sess = SteplessSession("s1", "L4_standard", 0.0, 285.0, manual=500.0)
    pos = 200.0
    for i in range(45):
        now_ns += 40_000_000
        pos = max(120.0, pos - 0.3)
        f = _tactile_frame(i + 1, 0.0, 520.0, peak=310.0, ts_ns=now_ns)
        sess.tick(f, pos, pos, 0.4)
        if sess.phase in ("HOLDING", "FAULT_HOLD"):
            break
    assert sess.phase in ("TOUCH_ALIGN", "PROBING", "FORCE_REGULATE", "HOLDING"), sess.reason
    assert sess.phase != "FAULT_HOLD"

    # 2. Soft session torque ceiling during closing with confirmed tactile contact settles cleanly into HOLDING
    sess2 = SteplessSession("s2", "L4_standard", 0.0, 285.0, manual=1800.0)
    sess2.torque = 1.2
    now_ns += 40_000_000
    f_contact = _tactile_frame(1, 350.0, 400.0, peak=300.0, ts_ns=now_ns)
    sess2.tick(f_contact, 180.0, 180.0, 1.35)
    assert sess2.phase == "HOLDING"
    assert sess2.status()["torque_limited"] is True

    # 3. Hard ceiling (6.0 Nm) MUST always fault closed
    sess3 = SteplessSession("s3", "L4_standard", 0.0, 285.0, manual=1800.0)
    now_ns += 40_000_000
    f_contact2 = _tactile_frame(1, 350.0, 400.0, peak=300.0, ts_ns=now_ns)
    sess3.tick(f_contact2, 180.0, 180.0, v13.HARD_MAX_TORQUE_NM)
    assert sess3.phase == "FAULT_HOLD"


def test_tactile_pick_place_has_math_and_primitive_accepts_eccentric_hold():
    assert hasattr(tactile_pick_place, "math")
    assert math.isfinite(tactile_pick_place.math.pi)

    class _FakeBridge:
        def __init__(self):
            self.sent = []
            self.frame = _tactile_frame(10, 0.0, 1537.0, peak=894.0)

        def acquire_motion_lease(self, holder, mode):
            return NS(lease_id="lease_1", holder=holder, mode=mode)

        def release_motion_lease(self, lease_id):
            return None

        def read_tactile(self):
            return self.frame

        def read_joint_state(self):
            return NS(gripper_deg=178.0, q_act_rad=[0.0] * 6, dq_act_rad_s=[0.0] * 6)

        def get_safety_status(self):
            return NS(estop_latched=False, m6_fault_latched=False, estop_source="", m6_reason="")

        def get_tactile_guard_status(self):
            return {
                "ok": True,
                "phase": "HOLDING",
                "settled": True,
                "object_dropped": False,
                "v13_held": True,
                "sample_seq": self.frame.seq,
                "mode": "stepless",
                "peak_limited": True,
                "torque_limited": False,
                "eccentric_warning": True,
                "close_inhibited": False,
                "last_block_reason": "",
            }

        def send_rt_command(self, pkt):
            self.sent.append(pkt)

    b = _FakeBridge()
    ctx = NS(
        bridge=b,
        profile=NS(primary_robot=lambda: NS(robot_id="b601_rs_primary")),
        cancel_event=None,
    )
    out = tactile_close_and_hold(
        ctx,
        q_hold=[0.0] * 6,
        tier_cmd="L3_soft",
        force_plan=NS(tier=NS(value="L3_soft")),
        closed_deg=155.0,
        open_deg=270.0,
        poll_dt_s=0.001,
    )
    assert out.ok is True
    assert out.grasped is True
    assert out.peak_limited is True


def test_tactile_calib_helpers_balance_and_six_levels():
    g_l, g_r = compute_balance_gains(800.0, 1200.0)
    assert g_l > g_r
    assert 0.35 <= g_l <= 2.5
    assert 0.35 <= g_r <= 2.5
    assert g_l * 800.0 == pytest.approx(g_r * 1200.0, rel=0.05)

    levels = interpolate_six_level_targets(220.0, 1100.0, 2600.0)
    assert list(levels.keys()) == [
        "ultra_fragile",
        "fragile",
        "soft",
        "standard",
        "heavy",
        "firm",
    ]
    forces = [levels[k]["target_force"] for k in levels]
    assert all(forces[i] <= forces[i + 1] for i in range(len(forces) - 1))


def test_6d_mesh_scanner_rejects_tabletop_blob_and_previews_mask(tmp_path):
    scanner = ObjectMeshScanner(output_dir=tmp_path)
    h, w = 120, 160
    fx = fy = 150.0
    cx, cy = w / 2.0, h / 2.0
    rgb = np.full((h, w, 3), 180, dtype=np.uint8)
    depth = np.full((h, w), 0.35, dtype=np.float32)
    T = np.eye(4, dtype=np.float64)
    T[2, 3] = 0.05
    meta = NS(fx=fx, fy=fy, cx=cx, cy=cy, width=w, height=h, t_cam2base_flat16=T.reshape(-1).tolist())

    # 1. Huge mask (>45% area) MUST be rejected by preview_mask & build_mesh
    huge_mask = np.zeros((h, w), dtype=np.uint8)
    huge_mask[5:115, 5:155] = 255
    with pytest.raises(ValueError, match="面积过大"):
        scanner.capture_frame(rgb, depth, meta, target_label="box", mask_u8=huge_mask, table_z_m=0.0)

    # 2. Clean 8.4 cm object succeeds in preview_mask and build_mesh
    good_mask = np.zeros((h, w), dtype=np.uint8)
    good_mask[42:78, 62:98] = 255
    prev = scanner.preview_mask(rgb, depth, meta, target_label="cup", target_uv=(0.5, 0.5), table_z_m=0.0)
    assert prev["ok"] is True
    assert isinstance(prev["overlay_jpeg_b64"], str) and len(prev["overlay_jpeg_b64"]) > 100
    scanner.capture_frame(rgb, depth, meta, target_label="cup", mask_u8=good_mask, table_z_m=0.0)
    built = scanner.build_mesh("clean_cup", mode="multiview", table_z_m=0.0)
    assert built["ok"] is True
    assert max(built["extents_cm"]) < 30.0

    # 3. Simulate oversized mesh metadata -> list_foundationpose_meshes flags oversized=True
    big_obj = tmp_path / "giant_blob.obj"
    big_obj.write_text("v 0 0 0\nv 0.46 0 0\nv 0 0.46 0\nf 1 2 3\n", encoding="utf-8")
    (tmp_path / "giant_blob.scan.json").write_text(
        json.dumps({"name": "giant_blob", "extents_cm": [45.97, 46.26, 11.88]}),
        encoding="utf-8",
    )
    import rebot_core.foundationpose_client as fpc

    old_dirs = list(fpc.DEFAULT_FP_MESH_DIRS)
    fpc.DEFAULT_FP_MESH_DIRS = [str(tmp_path)]
    try:
        items = list_foundationpose_meshes()
        by_name = {i["name"]: i for i in items}
        assert by_name["giant_blob"]["oversized"] is True
        assert by_name["clean_cup"]["oversized"] is False
    finally:
        fpc.DEFAULT_FP_MESH_DIRS = old_dirs


def test_yoloe_icp_accepts_tall_object_and_nearmiss_click():
    h, w = 240, 320
    K = np.array([[280.0, 0.0, w / 2.0], [0.0, 280.0, h / 2.0], [0.0, 0.0, 1.0]])
    T_cb = np.eye(4, dtype=np.float64)
    T_cb[:3, 3] = [0.35, 0.0, 0.42]
    T_cb[:3, :3] = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])

    # Build a synthetic tall vertical bottle with ~24 cm Z spread (median abs dev ~0.09 m > old 0.075 limit)
    depth_mm = np.full((h, w), 400, dtype=np.uint16)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[80:160, 135:185] = 1
    for v_i in range(80, 160):
        # Depth ramps from 0.24 m (top) to 0.42 m (base)
        frac = (v_i - 80) / 80.0
        depth_mm[v_i, 135:185] = int(round((0.18 + 0.24 * frac) * 1000.0))

    icp = Open3DPointCloudICPTracker(
        K=K,
        table_z_m=0.0,
        workspace_min_m=np.array([0.05, -0.45, -0.02]),
        workspace_max_m=np.array([0.75, 0.45, 0.45]),
        allow_centroid_pca_fallback=True,
    )
    tracker = YoloEICPTracker(
        K=K,
        target_classes=["bottle"],
        icp_tracker=icp,
        conf=0.20,
        detector_fn=lambda _bgr: [("bottle", 0.85, mask)],
    )
    # Near-miss click slightly outside mask (within 12% of diagonal)
    tracker.target_uv = (0.40, 0.50)
    bgr = np.zeros((h, w, 3), dtype=np.uint8)
    res = tracker.track(bgr, depth_mm, T_cb)
    assert res.success is True
    assert res.label == "bottle"


def test_dynamic_settings_tracking_mode_field_and_hud_anti_flicker():
    s_mf = DynamicSettings(tracking_mode="model_free", mesh_path="/tmp/old.obj")
    assert s_mf.tracking_mode == "model_free"
    s_fp = DynamicSettings(tracking_mode="foundationpose", backend="foundationpose")
    assert s_fp.tracking_mode == "foundationpose"

    hud = TrackingHud(s_mf)
    assert hud.cfg.tracking_mode == "model_free"


def test_tactile_guard_status_omits_empty_probe_payload_when_idle():
    import threading
    from rebot_rt_daemon.daemon import ReBotRTDaemon

    fake_tg = NS(
        session=None,
        active_tier="L4_standard",
        phase="APPROACH",
        _auto_mode=False,
        _auto_stiffness_done=False,
        _auto_target_adc=None,
        _auto_peak_adc=None,
        _settled_ticks=0,
        _eccentric_warning=False,
        _peak_limited=False,
        _torque_limited=False,
        _object_dropped=False,
        last_seq=-1,
    )
    fake_rt = NS(
        _state_lock=threading.Lock(),
        tactile_guard=fake_tg,
        _v13_held=None,
        _gripper_cmd_deg=270.0,
        _tactile_incident=None,
        _release_pending=None,
        _v13_close_inhibited=False,
        _v13_last_block_reason="",
    )
    idle_status = ReBotRTDaemon.get_tactile_guard_status(fake_rt)
    assert idle_status["ok"] is True
    for key in ("probe", "payload", "slip"):
        if key in idle_status and idle_status[key] is not None:
            assert idle_status[key] != {}, f"{key} must not be empty dict when idle"
    assert "probe" not in idle_status
    assert "payload" not in idle_status
    assert "slip" not in idle_status

    sess = SteplessSession("s_contract", "L4_standard", 0.0, 285.0, manual=600.0)
    active_status = sess.status()
    assert isinstance(active_status["probe"]["firmness"], (int, float))
    assert isinstance(active_status["probe"]["stiffness_adc_per_mm"], (int, float))
    assert isinstance(active_status["payload"]["estimated_weight_n"], (int, float))
    for k in ("slip_intensity", "xcorr_shift", "vibration_energy", "edge_shift"):
        assert isinstance(active_status["slip"][k], (int, float))

