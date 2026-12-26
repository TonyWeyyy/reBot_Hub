"""Regression tests for Track A (V13.1 4-stage tactile + AUTO + pad depth + exempt reach)
and Track B (Y(q_avg) CPQR rank-10 static_base_v2 + per_pose alignment + Stage-2 CAN jitter + hover hysteresis)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rebot_calib_plugins.gravity_friction_sysid import fit_gravity_and_friction
from rebot_calib_plugins.plugin_entry import _build_pinocchio_model
from rebot_contracts import ControlMode, DetectedObject, TactileFrame, get_hub_root, load_profile, v13
from rebot_grasp_plugins.deep_grasp_estimators import _passes_base_safety
from rebot_grasp_plugins.force_policy import ForcePolicyMapper
from rebot_rt_daemon.daemon import ReBotRTDaemon
from rebot_rt_daemon.safety_shield import ControlCommand, SafetyShield
from rebot_rt_daemon.tactile_guard import TactileGraspGuard


def _profile():
    return load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")


# ── Track A Tests ─────────────────────────────────────────────────────────────


def test_v13_four_stage_auto_stiffness_and_close_phase_slip_immunity() -> None:
    guard = TactileGraspGuard()
    guard.v13_enabled = guard.require_verified = True
    guard.set_auto_mode(True)
    guard.set_tier("L4_standard")

    # 1. Free-air APPROACH closes at 3.5 deg/tick and ignores stray close-phase slip flag
    f0 = TactileFrame(seq=1, sensor_ok=True, v13_verified=True, slip_detected=True, monotonic_ns=time.monotonic_ns())
    d0 = guard.step(f0, 200.0, allow_centering=True, auto_probe=True)
    assert d0.reason == "closing_to_target" and d0.gripper_deg_cmd == pytest.approx(196.5)

    # 2. First light touch (L=0, R=228.9, slip=True) emits instant touch_brake (NO abort!)
    f1 = TactileFrame(seq=2, sensor_ok=True, v13_verified=True, left_force_adc=0.0, right_force_adc=228.9, total_force_adc=228.9, peak_cell_adc=140.0, slip_detected=True, monotonic_ns=time.monotonic_ns())
    d1 = guard.step(f1, 196.5, allow_centering=True, auto_probe=True)
    assert d1.reason == "touch_brake" and d1.gripper_deg_cmd == pytest.approx(196.5)
    assert guard.phase == "TOUCH_ALIGN"

    # 3. Generous single-finger centering continues well past 20 ticks (> 25 deg travel)
    cur_g = 196.5
    for k in range(30):
        fk = TactileFrame(
            seq=3 + k,
            sensor_ok=True,
            v13_verified=True,
            left_force_adc=0.0,
            right_force_adc=240.0 + 3.0 * k,
            total_force_adc=240.0 + 3.0 * k,
            peak_cell_adc=160.0,
            slip_detected=(k % 3 == 0),
            monotonic_ns=time.monotonic_ns(),
        )
        dk = guard.step(fk, cur_g, allow_centering=True, auto_probe=True)
        assert dk.reason in ("centering_contact", "eccentric_to_regulate", "regulating_force")
        cur_g = dk.gripper_deg_cmd
    assert cur_g < 196.5 - 20.0

    # 4. Dual soft contact triggers AUTO stiffness target (far below L4 4710 ADC) and enters HOLDING
    guard.reset_v13_contact_state()
    guard.set_auto_mode(True)
    guard.set_tier("L4_standard")
    g = 150.0
    guard.step(TactileFrame(seq=100, sensor_ok=True, v13_verified=True, left_force_adc=100.0, right_force_adc=100.0, total_force_adc=200.0, peak_cell_adc=90.0, monotonic_ns=time.monotonic_ns()), g, allow_centering=True, auto_probe=True)
    # Soft toy: Δdeg = 6 deg (~1.86 mm), ΔF = 110 ADC -> k ~ 59 ADC/mm -> target ~ 735 ADC
    guard.step(TactileFrame(seq=101, sensor_ok=True, v13_verified=True, left_force_adc=120.0, right_force_adc=120.0, total_force_adc=240.0, peak_cell_adc=100.0, monotonic_ns=time.monotonic_ns()), g - 3.0, allow_centering=True, auto_probe=True)
    guard.step(TactileFrame(seq=102, sensor_ok=True, v13_verified=True, left_force_adc=155.0, right_force_adc=155.0, total_force_adc=310.0, peak_cell_adc=130.0, monotonic_ns=time.monotonic_ns()), g - 6.0, allow_centering=True, auto_probe=True)
    assert guard._auto_stiffness_done is True
    assert guard._auto_target_adc is not None and 350.0 <= guard._auto_target_adc <= 950.0

    # 5. Once HOLDING, real force drop triggers bounded slip_tighten (not abort)
    for idx in range(4):
        d_h = guard.step(
            TactileFrame(seq=110 + idx, sensor_ok=True, v13_verified=True, left_force_adc=450.0, right_force_adc=450.0, total_force_adc=900.0, peak_cell_adc=280.0, cop_left_rc=(1.5, 1.5), cop_right_rc=(1.5, 1.5), monotonic_ns=time.monotonic_ns()),
            g - 6.0,
            allow_centering=True,
            auto_probe=True,
        )
    assert guard.phase == "HOLDING" and d_h.settled is True
    first = guard.step(TactileFrame(seq=120, sensor_ok=True, v13_verified=True, left_force_adc=300.0, right_force_adc=300.0, total_force_adc=600.0, peak_cell_adc=200.0, cop_left_rc=(1.5, 1.5), cop_right_rc=(1.5, 1.5), monotonic_ns=time.monotonic_ns()), g - 6.0, allow_centering=True, holding_in_air=True)
    d_slip = guard.step(TactileFrame(seq=121, sensor_ok=True, v13_verified=True, left_force_adc=300.0, right_force_adc=300.0, total_force_adc=600.0, peak_cell_adc=200.0, cop_left_rc=(1.5, 1.5), cop_right_rc=(1.5, 1.5), monotonic_ns=time.monotonic_ns()), g - 6.0, allow_centering=True, holding_in_air=True)
    assert first.slip_escalated and first.reason == "slip_tighten", first
    assert first.gripper_deg_cmd == pytest.approx(g - 7.0)
    assert not d_slip.slip_escalated and d_slip.reason != "slip_tighten", d_slip


def test_force_policy_auto_respects_fragility_ceilings() -> None:
    mapper = ForcePolicyMapper(v13=True)
    p_std = mapper.synthesize(requested_tier="auto", fragility_score=3)
    assert p_std.auto_probe is True and p_std.enable_micro_test_lift is True and p_std.tier.value == "L4_standard"
    p_frag = mapper.synthesize(requested_tier="auto", fragility_score=4)
    assert p_frag.auto_probe is True and p_frag.tier.value == "L2_fragile"
    p_ultra = mapper.synthesize(requested_tier="auto", fragility_score=5)
    assert p_ultra.auto_probe is True and p_ultra.tier.value == "L1_ultra_fragile"


def test_exempt_zone_reach_and_base_safety_prefilter() -> None:
    prof = _profile()
    rob = prof.primary_robot()
    R_down = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    assert _passes_base_safety((0.55, 0.06, 0.14), (0.605, 0.06, 0.05), R_down, 0.05, min_grasp_z=0.02, retreat=(0.605, 0.06, 0.15))
    assert not _passes_base_safety((0.60, 0.0, 0.14), (0.66, 0.0, 0.05), R_down, 0.05, min_grasp_z=0.02, retreat=(0.66, 0.0, 0.15))

    shield = SafetyShield(rob.safety_shield, np.array([-2.8, 0.0, 0.0, -1.57, -1.57, -3.14]), np.array([2.8, 3.14, 3.14, 1.57, 1.57, 3.14]))
    tcp_beyond_hard = np.array([0.635, 0.05, 0.06])
    # Without exempt center, normal 0.58 + 0.05 = 0.63 m hard wall still triggers!
    assert shield.check_hard_workspace_breach(tcp_beyond_hard, None) is True
    # Inside IK-verified grasp exempt cylinder, 0.635 m is permitted cleanly
    assert shield.check_hard_workspace_breach(tcp_beyond_hard, (0.635, 0.05, 0.05)) is False
    # Soft-wall effective radius stays 0.58 m outside exempt cylinder, relaxes to r_ex+0.02 inside
    assert shield._effective_max_radius(np.array([0.60, 0.0, 0.06]), None) == pytest.approx(0.58)
    assert shield._effective_max_radius(np.array([0.60, 0.0, 0.06]), (0.605, 0.0, 0.05)) == pytest.approx(0.625)


def test_sensor_daemon_base_frame_handeye_comp_and_preserve_verified_tare() -> None:
    from rebot_sensor_daemon.daemon import ReBotSensorDaemon

    prof = _profile()
    sd = ReBotSensorDaemon(prof, force_mock=True)
    sd._verified_pair = True
    sd._pair_stage = "done"
    sd._tactile_opened = False  # mock exit will raise cleanly, we check verified flag preserved
    with pytest.raises(RuntimeError):
        sd._tare_done = threading.Event()
        sd._tare_requested.clear()
        # Simulate sensor thread fulfilling tare request immediately
        def _fulfill():
            sd._tare_requested.wait(1.0)
            sd._tare_error = "ok_mock_err"
            sd._tare_done_id = sd._tare_req_id
            sd._tare_done.set()
        threading.Thread(target=_fulfill, daemon=True).start()
        sd.request_tare(preserve_verified=True)
    assert sd._verified_pair is True and sd._pair_stage == "done"

    # Base-frame hand-eye compensation test
    cam = prof.cameras[0]
    T_c2t = np.eye(4)
    sd._t_cam2tcp_cache[cam.cam_id] = T_c2t
    sd._t_comp_cache[cam.cam_id] = np.array([0.01, -0.02, 0.03])
    # Rotate TCP 90 deg about Z: TCP-frame comp would become [0.02, 0.01, 0.03], BASE-frame stays [0.01, -0.02, 0.03]
    fake_st = SimpleNamespace(monotonic_ns=time.monotonic_ns(),tcp_pos_m=(0.3, 0.1, 0.2), tcp_quat_wxyz=(np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)))
    sd._shm_state_reader = SimpleNamespace(read=lambda: fake_st)
    T_out = np.asarray(sd._read_live_t_cam2base(cam), dtype=float).reshape(4, 4)
    np.testing.assert_allclose(T_out[:3, 3], [0.31, 0.08, 0.23], atol=1e-6)


# ── Track B Tests ─────────────────────────────────────────────────────────────


def test_fit_gravity_y_at_q_avg_restores_exact_rank_10_static_base_v2() -> None:
    prof = _profile()
    rob = prof.primary_robot()
    dyn = _build_pinocchio_model(rob)
    rng = np.random.default_rng(123)
    pi_nom = dyn.arm6_nominal_inertial_params()
    pi_true = pi_nom.copy()
    pi_true[10] *= 1.15  # perturbed link2 mass
    pi_true[20] *= 0.90  # perturbed link3 mass
    true_off = np.array([0.0, 0.05, -0.04, 0.02, -0.01, 0.0])

    # Simulate 24 bidirectional poses with ±0.05 rad sag between q+ and q- (real low-Kp behavior!)
    q_rows, dq_rows, tau_rows, tg_rows, Y6_rows, Y_rows, pids, signs = [], [], [], [], [], [], [], []
    for pid in range(24):
        q0 = np.array([
            rng.uniform(-0.4, 0.4),
            rng.uniform(0.35, 1.5),
            rng.uniform(0.35, 1.55),
            rng.uniform(-1.1, 0.8),
            rng.uniform(-1.0, 1.0),
            rng.uniform(-0.8, 0.8),
        ])
        for sgn in (1, -1):
            for _ in range(4):
                qs = q0 + sgn * 0.05 * np.array([0.0, 1.0, -0.8, 0.6, -0.5, 0.0]) + rng.normal(0.0, 0.002, 6)
                Y6 = dyn.arm6_static_gravity_regressor(qs)
                pi_s = np.concatenate([pi_true[10 * b : 10 * b + 4] for b in range(6)])
                tau_s = Y6 @ pi_s + true_off + sgn * np.array([0.0, 0.20, 0.25, 0.10, 0.08, 0.0]) + rng.normal(0.0, 0.01, 6)
                q_rows.append(qs)
                dq_rows.append(np.zeros(6))
                tau_rows.append(tau_s)
                tg_rows.append(dyn.gravity(qs))
                Y6_rows.append(Y6)
                Y_rows.append(dyn.static_gravity_regressor(qs))
                pids.append(pid)
                signs.append(sgn)

    fit = fit_gravity_and_friction(
        np.asarray(tg_rows),
        np.asarray(tau_rows),
        np.asarray(dq_rows),
        pose_ids=np.asarray(pids),
        approach_signs=np.asarray(signs),
        q_meas=np.asarray(q_rows),
        static_regressors=np.asarray(Y_rows),
        arm6_static_regressors=np.asarray(Y6_rows),
        static_delta_hash=rob.assets.compiled_hash,
        write_snapshot=False,
        arm6_static_regressor_fn=dyn.arm6_static_gravity_regressor,
        static_regressor_fn=dyn.static_gravity_regressor,
        gravity_fn=dyn.gravity,
    )
    assert fit.static_base_rank == 10, f"Expected exact CPQR rank 10, got {fit.static_base_rank}"
    assert fit.static_base_accepted is True
    assert fit.model_type == "static_base_v2"
    assert fit.cv_rmse_base_nm is not None and fit.cv_rmse_base_nm < 0.06


def test_dynamic_sdp_single_tick_transient_can_hold_vs_double_tick_estop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    prof = _profile()
    rt = ReBotRTDaemon(
        prof,
        backend_override="mock",
        socket_path=tmp_path / "dyn_jitter.sock",
        enable_keyboard_evdev=False,
    )
    rt.backend.connect()
    try:
        rt.enable_motors()
        rt.acquire_lease("dynamic_sdp_sysid", ControlMode.TRAJ_TRACK)
        # Stub _observe_wall to simulate single-tick vs double-tick transient CAN freeze with safe right wall
        rt._wall_status = (0.20, "link4", 0.16, "")
        def _fake_observe_1(*_a, **_k):
            rt._can_stale_ticks = 1
            rt._transient_can_freeze = True
            return ""
        rt._observe_wall = _fake_observe_1  # type: ignore[method-assign]
        rt._control_step(0.005)
        assert not rt._estop_latched
        assert rt._dynamic_transient_hold_count == 1

        # Second consecutive tick (stale_ticks >= 2) MUST immediately E-STOP!
        def _fake_observe_2(*_a, **_k):
            rt._can_stale_ticks = 2
            rt._transient_can_freeze = True
            return ""
        rt._observe_wall = _fake_observe_2  # type: ignore[method-assign]
        rt._control_step(0.005)
        assert rt._estop_latched is True and "dynamic_feedback_gap" in rt._estop_source
    finally:
        rt.backend.disable(force=True)
        rt.stop()


@pytest.mark.parametrize("stepless", [False, True])
def test_split_process_auto_mode_sync_and_pick_state_reset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stepless: bool) -> None:
    from rebot_contracts import ExecutionMode, GraspCandidate, JointState, LeaseInfo, RTCommandPacket, SafetyStatus
    from rebot_core import BeliefStore, PluginExecutionContext, VramSlotManager
    from rebot_grasp_plugins.tactile_pick_place import execute_tactile_pick

    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    prof = _profile()
    rcfg = prof.primary_robot()

    # (a) Split-process execute_tactile_pick with bridge.rt_daemon = None settles soft toy at 760 ADC via AUTO RPC
    seq = {"n": 0}
    rpc_polls = {"n": 0}

    class _SplitFakeBridge:
        backend_name = "real"
        mock_sensors = False
        rt_daemon = None  # split-process mode: NO embedded rt_daemon reference!

        def read_joint_state(self) -> JointState:
            return JointState(
                robot_id=rcfg.robot_id,
                q_act_rad=[0.0, 0.8, 1.0, -0.7, 0.0, 0.0],
                gripper_deg=140.0,
            )

        def read_tactile(self) -> TactileFrame:
            seq["n"] += 1
            return TactileFrame(
                robot_id=rcfg.robot_id,
                seq=seq["n"],
                sensor_ok=True,
                v13_verified=True,
                left_force_adc=380.0,
                right_force_adc=380.0,
                total_force_adc=760.0,
                peak_cell_adc=260.0,
                cop_left_rc=(1.5, 1.5),
                cop_right_rc=(1.5, 1.5),
                monotonic_ns=time.monotonic_ns(),
            )

        def get_safety_status(self) -> SafetyStatus:
            return SafetyStatus(robot_id=rcfg.robot_id, motors_enabled=True)

        closing = False

        def get_tactile_guard_status(self) -> dict:
            if not self.closing:
                return {"ok": True, "session_id": None, "v13_held": ""}
            rpc_polls["n"] += 1
            return {
                "ok": True,
                "phase": "HOLDING",
                "auto_mode": stepless,
                "auto_stiffness_done": stepless,
                "session_id":"split" if stepless else None,
                "auto_target_adc": 950.0,
                "auto_peak_adc": 600.0,
                "settled": True,
                "eccentric_warning": False,
                "object_dropped": False,
                "active_tier": "L4_standard",
                "v13_held": "L4_standard",
                "last_block_reason": "",
            }

        def acquire_motion_lease(self, holder: str, mode: ControlMode) -> LeaseInfo:
            self.closing = holder == "grasp_pick_close"
            return LeaseInfo(lease_id="l_auto", holder=holder, robot_id=rcfg.robot_id, mode=mode)

        def release_motion_lease(self, _lid: str) -> SafetyStatus:
            return SafetyStatus(robot_id=rcfg.robot_id, motors_enabled=True)

        def send_rt_command(self, _cmd: RTCommandPacket) -> None:
            pass

        def set_tactile_config(self, **_kw) -> dict:
            return {"ok": True, "enabled": bool(_kw.get("enabled", False)), "session_id":"split"}

        def gripper_force_release(self) -> dict:
            return {"ok": True}

        def stream_joint_trajectory(self, _wps, **_kw) -> dict:
            return {"ok": True, "arrived": True}

    belief = BeliefStore(rcfg.robot_id)
    toy = DetectedObject(
        obj_id=1,
        label="toy",
        confidence=0.95,
        position_base_m=(0.44, 0.017, 0.041),
        size_3d_m=(0.06, 0.06, 0.08),
        fragility_hint="L4_standard",
    )
    belief.update_detections([toy])
    g_cand = GraspCandidate(
        grasp_id="g_auto_split",
        pregrasp_pos_m=(0.4044, 0.0182, 0.1120),
        grasp_pos_m=(0.4409, 0.0167, 0.0409),
        retreat_pos_m=(0.4409, 0.0167, 0.1409),
        quat_wxyz=(0.62773, 0.57837, 0.37523, -0.36146),
        width_m=0.05,
        score=0.92,
        recommended_force_tier="L4_standard",
        planner_layer="obb",
    )
    belief.update_grasps([g_cand], g_cand, target_obj_id=1, target_label="toy")
    pctx = PluginExecutionContext(
        bridge=_SplitFakeBridge(),
        belief=belief,
        profile=prof,
        vram=VramSlotManager(probe_gpu=False),
        execution_mode=ExecutionMode.REAL_AUTO,
    )
    params = {"target":"toy","grasp_id":"g_auto_split"}
    if stepless:
        params["force_control_mode"] = "stepless"
    r_pick = execute_tactile_pick(pctx, params)
    assert r_pick.ok is True, r_pick.summary
    assert rpc_polls["n"] >= 1
    assert r_pick.data["close_reason"] == ("verified_auto_stiffness_hold" if stepless else "verified_dual_contact")

    # (b) ReBotRTDaemon RPC get_tactile_guard_status, acquire_lease("grasp_pick_close") reset, and explicit tier clears auto_mode
    rt = ReBotRTDaemon(
        prof,
        backend_override="mock",
        socket_path=tmp_path / "rt_auto_sync.sock",
        enable_keyboard_evdev=False,
    )
    rt.backend.connect()
    try:
        rt.tactile_guard.v13_enabled = True
        rt.tactile_guard.set_auto_mode(True)
        rt.tactile_guard._auto_stiffness_done = True
        rt.tactile_guard._auto_target_adc = 820.0
        rt.tactile_guard._auto_peak_adc = 610.0
        rt.tactile_guard.phase = "HOLDING"
        rt.tactile_guard._settled_ticks = 4
        rt._v13_held = "L4_standard"
        rt._v13_close_inhibited = True
        rt._v13_last_block_reason = "old_block"
        rt._v13_contact_lost_ticks = 5
        rt._v13_relief_steps = 2

        st_rpc = rt._handle_rpc({"op": "get_tactile_guard_status"})
        assert st_rpc["ok"] is True
        assert st_rpc["phase"] == "HOLDING"
        assert st_rpc["auto_mode"] is True
        assert st_rpc["auto_target_adc"] == pytest.approx(820.0)
        assert st_rpc["settled"] is True
        assert st_rpc["v13_held"] == "L4_standard"

        rt.enable_motors()
        lease = rt.acquire_lease("grasp_pick_close", ControlMode.TRAJ_TRACK)
        assert rt._v13_held == ""
        assert rt._v13_close_inhibited is False
        assert rt._v13_last_block_reason == ""
        assert rt._v13_contact_lost_ticks == 0
        assert rt._v13_relief_steps == 0
        assert rt.tactile_guard.phase == "APPROACH"
        assert rt.tactile_guard._auto_stiffness_done is False
        assert rt.tactile_guard._auto_target_adc is None

        # Supply explicit tier L2_fragile via SHM command and step once -> must clear _auto_mode
        cmd_pkt = RTCommandPacket(
            robot_id=rcfg.robot_id,
            lease_id=lease.lease_id,
            mode=ControlMode.TRAJ_TRACK,
            q_des_rad=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            gripper_deg=float(rcfg.end_effector.closed_deg),
            max_speed_rad_s=0.2,
            armed=True,
            tactile_guard_enabled=True,
            tactile_force_tier="L2_fragile",
            monotonic_ns=time.monotonic_ns(),
        )
        rt.shm_cmd = SimpleNamespace(read=lambda: cmd_pkt)  # type: ignore[assignment]
        rt._gripper_cmd_deg = float(rcfg.end_effector.open_deg)
        rt._tactile_guard_active = True
        rt._control_step(0.005)
        assert rt.tactile_guard._auto_mode is False
        assert rt.tactile_guard.active_tier == "L2_fragile"
    finally:
        rt.backend.disable(force=True)
        rt.stop()
