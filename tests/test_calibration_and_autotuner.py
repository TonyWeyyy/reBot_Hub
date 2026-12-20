"""Tests for calibration plugins, MIT kp/kd auto-tuner (MuJoCo closed-loop + rollback), and doctor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rebot_calib_plugins import (
    MITGainAutoTuner,
    analyze_step_response,
    calibrate_tactile_thresholds,
    fit_gravity_and_friction,
    run_doctor,
    simulate_duhamel_step,
    solve_handeye_rigid,
    synthesize_mit_gains,
)
from rebot_contracts import (
    HARD_RS00_KD_RANGE,
    HARD_RS00_KP_RANGE,
    HARD_RS06_KD_RANGE,
    HARD_RS06_KP_RANGE,
    get_hub_root,
    load_profile,
)
from rebot_rt_daemon.backends import MockArmBackend, MuJoCoArmBackend
from rebot_urdf_studio import build_and_sync_profile


def test_duhamel_step_fit_recovers_true_second_order_parameters() -> None:
    t = np.arange(0.0, 0.70, 0.005)
    u = np.clip((t - 0.12) / 0.025, 0.0, 1.0)
    y = simulate_duhamel_step(t, u, delay_s=0.010, wn_rad_s=22.0, zeta=0.72, gain=1.0)
    amp = np.deg2rad(2.5)
    res = analyze_step_response(t, u * amp, y * amp, None, kp_used=120.0, joint_idx=1)
    assert res.ok is True
    assert res.r2 > 0.99
    assert abs(res.delay_ms - 10.0) < 1.5
    assert abs(res.wn_rad_s - 22.0) < 1.5
    assert abs(res.zeta - 0.72) < 0.06


def test_mit_autotuner_mujoco_closed_loop_and_oscillation_rollback(tmp_path: Path) -> None:
    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    build_res = build_and_sync_profile(prof, output_base_dir=tmp_path / "compiled", snapshot_dir=tmp_path / "snaps")

    # 1. Closed-loop MuJoCo auto-tuning for precision_grasp
    mj_backend = MuJoCoArmBackend(build_res.mjcf_path, q_init=prof.primary_robot().home_joints_rad, substeps=2)
    tuner = MITGainAutoTuner(prof, mj_backend, dt_s=0.004)
    rep = tuner.run(style="precision_grasp", step_deg=2.5, snapshot_dir=tmp_path / "snaps")
    assert rep.accepted is True, f"Expected accepted autotune, got rollback: {rep.rollback_reason}"
    assert rep.rolled_back is False
    assert rep.snapshot_path is not None and rep.snapshot_path.exists()
    # Check all synthesized gains stay strictly inside RS06/RS00 hardware envelopes
    for i in range(3):
        assert HARD_RS06_KP_RANGE[0] <= rep.kp_after[i] <= HARD_RS06_KP_RANGE[1]
        assert HARD_RS06_KD_RANGE[0] <= rep.kd_near_after[i] <= HARD_RS06_KD_RANGE[1]
        assert rep.kd_far_after[i] >= rep.kd_near_after[i]
    for i in range(3, 6):
        assert HARD_RS00_KP_RANGE[0] <= rep.kp_after[i] <= HARD_RS00_KP_RANGE[1]
        assert HARD_RS00_KD_RANGE[0] <= rep.kd_near_after[i] <= HARD_RS00_KD_RANGE[1]

    # 2. Deliberate underdamped oscillation candidate -> MUST auto-rollback to stable baseline!
    prof2 = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    mock_b = MockArmBackend(q_init=prof2.primary_robot().home_joints_rad, damping_diag=[0.01] * 6)
    tuner2 = MITGainAutoTuner(prof2, mock_b, dt_s=0.005)
    bad_cand = ([260.0, 260.0, 260.0, 80.0, 80.0, 80.0], [0.2, 0.2, 0.2, 0.1, 0.1, 0.1], [0.2] * 6)
    rep_bad = tuner2.run(
        style="precision_grasp",
        step_deg=2.5,
        snapshot_dir=tmp_path / "snaps",
        candidate_override=bad_cand,
    )
    assert rep_bad.accepted is False
    assert rep_bad.rolled_back is True
    assert rep_bad.kp_after == rep_bad.kp_before


def test_gravity_handeye_tactile_calibrations_and_doctor(tmp_path: Path) -> None:
    # Gravity + friction SysID recovery
    rng = np.random.default_rng(7)
    tg = rng.uniform(-8.0, 8.0, size=(80, 6))
    dq = rng.uniform(-0.6, 0.6, size=(80, 6))
    true_s = np.array([0.0, 1.08, 0.98, 0.95, 1.0, 1.0])
    true_b = np.array([0.02, -0.15, 0.10, -0.02, 0.01, 0.0])
    true_fc = np.array([0.12, 0.20, 0.18, 0.05, 0.04, 0.03])
    true_fv = np.array([0.08, 0.15, 0.12, 0.04, 0.03, 0.02])
    tm = tg * true_s + true_b + true_fc * np.tanh(dq / 0.03) + true_fv * dq
    dyn_res = fit_gravity_and_friction(tg, tm, dq, save_dir=tmp_path / "dyn")
    assert dyn_res.residual_rmse_nm < 1e-3
    assert dyn_res.gravity_scale[1] == pytest.approx(1.08, abs=1e-2)
    assert dyn_res.snapshot_path is not None and dyn_res.snapshot_path.exists()

    # Hand-eye rigid solver recovery
    pts_cam = rng.uniform(-0.2, 0.2, size=(12, 3))
    theta = 0.4
    R_true = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    t_true = np.array([0.06, -0.01, 0.08])
    pts_tcp = (R_true @ pts_cam.T).T + t_true
    he = solve_handeye_rigid(pts_cam, pts_tcp, save_dir=tmp_path / "he")
    assert he.calibrated is True and he.residual_pos_rmse_m < 1e-6
    assert np.allclose(he.t_cam2tcp_4x4[:3, 3], t_true, atol=1e-5)

    # Tactile baseline & L1-L6 thresholds
    idle_l = rng.normal(5.0, 0.8, size=(20, 4, 8))
    idle_r = rng.normal(4.0, 0.8, size=(20, 4, 8))
    tac_res = calibrate_tactile_thresholds(idle_l, idle_r, save_dir=tmp_path / "tac")
    assert tac_res.snapshot_path.exists()
    assert "L1_ultra_fragile" in tac_res.tier_table and "L6_firm" in tac_res.tier_table

    # Doctor read-only check passes with zero FAIL items
    doc = run_doctor(probe_mit=False)
    assert not doc.has_failures, f"Doctor failures: {[i for i in doc.items if i.status == 'FAIL']}"
