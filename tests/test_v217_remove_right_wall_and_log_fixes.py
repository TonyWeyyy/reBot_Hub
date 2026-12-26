"""Regression tests for v2.17: Right-Wall removal and 2026-12-25 17:25 log fixes."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rebot_contracts import ControlMode, ExecutionMode, get_hub_root, load_profile
from rebot_contracts.workspace import (
    RIGHT_WALL_ENABLED,
    RightWall,
    assembly_gravity_signature,
    gravity_digest,
)
from rebot_gateway import ReBotGatewayContext
from rebot_rt_daemon.backends import RealB601RSBackend
from rebot_rt_daemon.daemon import ReBotRTDaemon


def _make_fake_real_backend(robot):
    backend = Mock(spec=RealB601RSBackend)
    backend.enabled = True
    backend.bus_connected = True
    backend.can_feedback_fresh = True
    backend.feedback_sample_time = time.monotonic()
    backend.feedback_ids = tuple(range(1, 8))
    backend.can_ifindex = 42
    backend.last_reply_time = time.time()
    backend._rt_owned = True
    backend.read_feedback.return_value = SimpleNamespace(
        q_act=np.zeros(6, dtype=np.float64),
        dq_act=np.zeros(6, dtype=np.float64),
        tau_act=np.zeros(6, dtype=np.float64),
        t_mos_c=np.full(7, 30.0, dtype=np.float64),
        gripper_deg=200.0,
        gripper_vel_rad_s=0.0,
        gripper_torque_nm=0.0,
        can_ok=True,
        extra={},
    )
    return backend


def test_right_wall_disabled_and_signature_ignores_gripper_range():
    assert RIGHT_WALL_ENABLED is False
    profile = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    robot = profile.primary_robot()

    # Workstation profile holds calibrated open_deg (~310 deg) and verified gravity fit
    assert 309.0 <= robot.end_effector.open_deg <= 320.0
    assert robot.calibration_status.gravity_stale is False
    sig_base = assembly_gravity_signature(robot)
    assert robot.calibration_status.gravity_verified_digest == gravity_digest(sig_base, robot.mit_v15)

    # Changing gripper stroke must NOT alter gravity signature
    r_grip = robot.model_copy(deep=True)
    r_grip.end_effector.open_deg = 273.83
    r_grip.end_effector.closed_deg = 5.0
    assert assembly_gravity_signature(r_grip) == sig_base

    # Changing genuine arm dynamics/assembly params MUST alter gravity signature
    r_mass = robot.model_copy(deep=True)
    r_mass.mit_v15.gravity_payload_mass_kg += 0.10
    assert assembly_gravity_signature(r_mass) != sig_base

    r_off = robot.model_copy(deep=True)
    r_off.joint_offset_rad[0] += 0.01
    assert assembly_gravity_signature(r_off) != sig_base

    # RightWall no longer blocks paths or requires acceptance JSON
    wall = RightWall.from_robot(robot)
    assert wall.signature == sig_base
    assert wall.accepted is True
    assert wall.check_acceptance(robot) is True
    far_right = np.array([-1.2, 1.8, 1.5, -1.0, 1.2, 0.0])
    assert wall.segment_safe(np.zeros(6), far_right) is True
    wall.require_path(np.zeros(6), [far_right])
    prev = wall.preview_calibration_segment(np.zeros(6), far_right, 0.28)
    assert prev["ok"] is True


def test_save_gripper_range_works_enabled_and_preserves_gravity_valid(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    ctx = ReBotGatewayContext(
        get_hub_root() / "configs/profiles/b601_rs_workstation.yaml",
        backend="mock",
        socket_path=tmp_path / "gw.sock",
        recordings_dir=tmp_path / "rec",
        datasets_root=tmp_path / "ds",
        rl_checkpoints_root=tmp_path / "rl",
        generated_plugins_dir=tmp_path / "gen",
    )
    try:
        robot = ctx.profile.primary_robot()
        fake = _make_fake_real_backend(robot)
        rt = ReBotRTDaemon(
            ctx.profile,
            backend_override="mock",
            backend_instance=fake,
            socket_path=tmp_path / "rt.sock",
            enable_keyboard_evdev=False,
        )
        try:
            ctx.bridge.backend_name = "real"
            ctx.bridge._rpc_client = SimpleNamespace(call=rt._handle_rpc)
            # Prevent mutating the real repo YAML file during test
            monkeypatch.setattr(ctx, "persist_profile", lambda: True)

            assert robot.calibration_status.gravity_stale is False
            res = ctx.save_gripper_range(closed_deg=0.0, open_deg=312.5)
            assert res["ok"] is True
            assert res["open_deg"] == pytest.approx(312.5, abs=1e-2)
            assert res["right_wall_verified"] is True
            assert res["right_wall_reason"] == ""
            assert robot.calibration_status.gravity_stale is False
            assert rt.robot_cfg.calibration_status.gravity_stale is False
            assert rt.ee_adapter.open_deg == pytest.approx(312.5, abs=1e-2)
            assert rt.get_safety_status().right_wall_verified is True
        finally:
            rt.stop()
    finally:
        ctx.stop()


def test_calib_gripper_jog_allowed_when_gravity_stale_but_grasp_blocked(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    profile = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    robot = profile.primary_robot()
    robot.calibration_status.gravity_stale = True
    fake = _make_fake_real_backend(robot)
    rt = ReBotRTDaemon(
        profile,
        backend_override="mock",
        backend_instance=fake,
        socket_path=tmp_path / "rt.sock",
        enable_keyboard_evdev=False,
    )
    try:
        # Grasp must still be protected when gravity_stale=True
        with pytest.raises(RuntimeError, match="重力补偿待复核"):
            rt.acquire_lease("grasp_pick", ControlMode.TRAJ_TRACK)

        # Gripper calibration jog moves only J7 and MUST be allowed even when gravity_stale=True
        lease = rt.acquire_lease("calib_gripper_jog", ControlMode.TRAJ_TRACK)
        assert lease.holder == "calib_gripper_jog"
        rt.release_lease(lease.lease_id)
    finally:
        rt.stop()


def test_real_backend_still_refuses_direct_enable_outside_rt():
    profile = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    backend = RealB601RSBackend(profile.primary_robot())
    backend.connect = Mock(side_effect=AssertionError("must not touch CAN"))
    with pytest.raises(RuntimeError, match="RT 服务"):
        backend.enable()
    backend.connect.assert_not_called()


@pytest.mark.parametrize(
    "drift_deg,dz_m,expect_pass",
    [
        (1.54, 0.0168, True),   # 2026-12-25 17:47:58 warm-motor gentle upward float
        (1.54, -0.0168, False), # downward drop > 15 mm MUST fail
        (1.54, 0.0220, False),  # upward float > 20 mm MUST fail
    ],
)
def test_hover_validation_allows_gentle_warm_motor_upward_float(drift_deg: float, dz_m: float, expect_pass: bool):
    import math
    import threading
    from rebot_calib_plugins.plugin_entry import _run_gravity_comp_test_plugin
    from rebot_contracts import JointState

    profile = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    q_pose = [0.0, 0.58, 0.68, 0.15, 0.0, 0.0]
    in_ft = {"active": False}
    base_state = JointState(
        robot_id=profile.primary_robot().robot_id,
        q_act_rad=q_pose,
        dq_act_rad_s=[0.0] * 6,
        tcp_pos_m=(0.25, 0.0, 0.30),
        motors_enabled=True,
        active_mode=ControlMode.HOLD_GRAVITY,
        monotonic_ns=time.monotonic_ns(),
    )

    def _read():
        now_ns = time.monotonic_ns()
        if in_ft["active"]:
            q_d = list(q_pose)
            q_d[3] += math.radians(drift_deg)
            return base_state.model_copy(
                update={
                    "q_act_rad": q_d,
                    "tcp_pos_m": (0.25, 0.0, 0.30 + dz_m),
                    "active_mode": ControlMode.FREE_TEACH,
                    "monotonic_ns": now_ns,
                }
            )
        return base_state.model_copy(update={"monotonic_ns": now_ns})

    def _set_ft(active: bool, **_kwargs):
        in_ft["active"] = bool(active)

    bridge = SimpleNamespace(
        backend_name="mock",
        read_joint_state=_read,
        set_free_teach=_set_ft,
        stream_joint_trajectory=lambda *a, **k: {"ok": True},
        get_safety_status=lambda: SimpleNamespace(estop_latched=False, m6_fault_latched=False, active_mode=ControlMode.FREE_TEACH, safety_fault_epoch=1),
        trigger_estop=Mock(),
    )
    ctx = SimpleNamespace(
        profile=profile,
        bridge=bridge,
        belief=SimpleNamespace(joint_state=base_state),
        execution_mode=ExecutionMode.SIM_RUN,
        cancel_event=threading.Event(),
        log_fn=lambda *a, **k: None,
    )
    res = _run_gravity_comp_test_plugin(ctx, {"test_pose_rad": q_pose, "hover_duration_s": 0.35})
    assert res.ok is expect_pass, res.summary
