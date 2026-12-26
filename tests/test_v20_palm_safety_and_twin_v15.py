"""v2.0 regression tests for Item 7 (palm safety) & Item 10 (TwinHold Bug #1 & #2)."""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import numpy as np
from rebot_contracts import ControlMode, LeaseInfo, RTCommandPacket, SafetyStatus
from rebot_contracts.shm import ShmCommandChannel
from rebot_teleop_plugins.palm_follow_v14 import PinchGripperMapper
from rebot_teleop_plugins.twin_hold import TwinHold


def test_shm_cmd_roundtrip_gripper_max_rate_deg_s() -> None:
    name = f"v20_cmd_{time.monotonic_ns() % 1000000}"
    with ShmCommandChannel(robot_id=name, create=True) as ch:
        pkt = RTCommandPacket(
            robot_id=name,
            mode=ControlMode.VISUAL_SERVO,
            gripper_deg=150.0,
            gripper_max_rate_deg_s=90.0,
            max_speed_rad_s=0.4,
            armed=True,
        )
        ch.write(pkt)
        out = ch.read()
        assert out is not None
        assert math.isclose(out.gripper_max_rate_deg_s, 90.0, abs_tol=1e-4)


def test_pinch_mapper_unfreeze_resets_ts_and_no_external_jump() -> None:
    mapper = PinchGripperMapper(closed_deg=0.0, open_deg=280.0)
    assert mapper.move_speed_threshold == 1.20
    mapper.seed(140.0)
    # Normal palm-following arm motion (0.80 rad/s) stays live (no false freeze)
    assert mapper.update(None, 0.5, 0.80, pinch_ratio=0.95) is not None
    assert mapper.frozen_by_motion is False
    # Rapid arm swing (>1.20 rad/s) freezes mapper
    assert mapper.update(None, 1.0, 1.50, pinch_ratio=0.95) is None
    assert mapper.frozen_by_motion is True
    # Unfreeze 5 seconds later must NOT jump across the full 5s interval
    g = mapper.update(None, 6.0, 0.05, pinch_ratio=0.95)
    assert mapper.frozen_by_motion is False
    if g is not None:
        assert abs(g - 140.0) <= 25.0


def test_twin_hold_invalidates_last_sf_after_lease_acquire_deepcopy() -> None:
    """Regression test for Item 10 Bug #1 using deep-copied SafetyStatus snapshots."""
    sf_holder = {"sf": SafetyStatus(motors_enabled=True, can_feedback_fresh=True, active_mode=ControlMode.HOLD_GRAVITY)}
    sent_pkts: list[RTCommandPacket] = []

    class FakeBridge:
        robot_id = "sim_test"
        backend_name = "real"
        mock_sensors = False

        def get_safety_status(self) -> SafetyStatus:
            return sf_holder["sf"].model_copy(deep=True)

        def acquire_motion_lease(self, holder: str, mode: ControlMode, auto_enable_in_sim: bool = False):
            sf_holder["sf"] = SafetyStatus(
                motors_enabled=True,
                can_feedback_fresh=True,
                active_mode=mode,
                active_lease=LeaseInfo(lease_id="lease_v20"),
            )
            return SimpleNamespace(lease_id="lease_v20")

        def send_rt_command(self, pkt: RTCommandPacket) -> None:
            sent_pkts.append(pkt)

        def release_motion_lease(self, lid: str) -> None:
            pass

    q0 = np.array([0.0, 0.35, 0.37, 0.0, 0.0, 0.0], dtype=np.float64)
    from rebot_contracts import JointState
    st = JointState(robot_id="sim_test", q_act_rad=q0.tolist(), gripper_deg=200.0, motors_enabled=True, active_mode=ControlMode.HOLD_GRAVITY)
    s = SimpleNamespace(
        bridge=FakeBridge(),
        profile=SimpleNamespace(assembly=SimpleNamespace(end_effector="rigid_gripper_official")),
        _armed=True,
        _lease_id=None,
        _q_des_rad=q0 + np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0]),
        _gripper_des_deg=200.0,
        _max_speed_deg_s=25.0,
        _arm_reason="RUNNING",
        _last_error="",
        _mode="IK_3D",
        _fk=lambda q: (np.array([0.25, 0.0, 0.25]), np.eye(3), np.eye(6)),
        _capture_pivot_anchor=lambda q: None,
    )
    hold = TwinHold(s)
    hold.checker = None
    hold.run_to_target = True
    hold.sent = q0.copy()
    hold.vel = np.zeros(6)
    hold.grip = 200.0
    hold.deadline = time.monotonic() + 2.0
    hold.last_tick = time.monotonic() - 0.02

    # Tick #1 acquires lease & MUST clear _last_sf
    hold.tick(st)
    assert hold._last_sf is None
    assert s._lease_id == "lease_v20"
    # Tick #2 MUST see fresh lease_id="lease_v20" and send armed=True
    hold.last_tick = time.monotonic() - 0.02
    hold.tick(st)
    assert any(p.armed for p in sent_pkts)
