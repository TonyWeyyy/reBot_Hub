"""v2.0 regression tests for Item 8 (MIT autotune nominal sync) & Item 9 (v13 reload, gripper check, raw noise)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rebot_calib_plugins.gripper_check import run_gripper_tactile_self_check
from rebot_calib_plugins.tactile_calib import calibrate_tactile_thresholds
from rebot_contracts import ExecutionMode, v13
from rebot_core import BeliefStore, PluginExecutionContext


def test_v13_reload_calibration_fallback_and_custom(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    p_default = v13.reload_calibration("nonexistent_robot")
    assert p_default.endswith("v13_20261218.json")

    calib_dir = tmp_path / "calibrations" / "test_bot"
    calib_dir.mkdir(parents=True)
    custom = json.loads(json.dumps(v13.REPORT))
    custom["gain_balance"] = {"left_gain": 1.05, "right_gain": 0.95}
    (calib_dir / "tactile_v13_calib.json").write_text(json.dumps(custom), encoding="utf-8")
    p_custom = v13.reload_calibration("test_bot")
    assert p_custom.endswith("tactile_v13_calib.json")
    assert v13.GAINS == (1.05, 0.95)
    # Restore default bundled calibration
    v13.reload_calibration("nonexistent_robot")


def test_tactile_calib_uses_raw_baseline_for_noise(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    samples_l = rng.normal(10.0, 2.5, size=(15, 4, 8))
    samples_r = rng.normal(8.0, 1.8, size=(15, 4, 8))
    raw_l = np.full((4, 8), 55.0)
    raw_r = np.full((4, 8), 45.0)
    res = calibrate_tactile_thresholds(
        samples_l,
        samples_r,
        robot_id="test_bot",
        save_dir=tmp_path,
        raw_baseline_left_4x8=raw_l,
        raw_baseline_right_4x8=raw_r,
    )
    assert res.noise_floor_adc > 0.5
    assert np.allclose(res.baseline_left_4x8, 55.0)
    assert np.allclose(res.baseline_right_4x8, 45.0)


def test_gripper_self_check_dry_run() -> None:
    ee = SimpleNamespace(open_deg=285.2, closed_deg=5.2, tactile_sensor=True)
    prof = SimpleNamespace(primary_robot=lambda: SimpleNamespace(end_effector=ee))
    bridge = SimpleNamespace(
        backend_name="mock",
        mock_sensors=True,
        read_tactile=lambda: SimpleNamespace(sensor_ok=True, left_force_adc=2.0, right_force_adc=2.0),
        read_joint_state=lambda: SimpleNamespace(q_act_rad=[0.0] * 6, gripper_deg=285.2, gripper_torque_nm=0.0),
    )
    ctx = PluginExecutionContext(bridge=bridge, belief=BeliefStore(), profile=prof, vram=SimpleNamespace(), execution_mode=ExecutionMode.REAL_DRY_RUN)
    res = run_gripper_tactile_self_check(ctx, {})
    assert res.ok is True
    assert len(res.data["stages"]) == 4
