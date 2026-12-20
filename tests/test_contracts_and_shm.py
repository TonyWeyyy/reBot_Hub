"""Tests for rebot_contracts: schemas, invariants, ROS sanitizer, and POSIX SHM concurrency."""

from __future__ import annotations

import os
import threading
import time
import uuid

import numpy as np
import pytest

from rebot_contracts import (
    CameraFrameMeta,
    ControlMode,
    JointState,
    MITv15Config,
    ObstacleField,
    ObstacleSphere,
    RTCommandPacket,
    SafetyShieldConfig,
    ShmCameraRingBuffer,
    ShmCommandChannel,
    ShmStateChannel,
    ShmTactileChannel,
    ShmWorldChannel,
    TactileFrame,
    get_hub_root,
    load_profile,
    load_yaml_expanded,
    sanitize_ros_env,
)


def test_sanitize_ros_env_strips_opt_ros(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONPATH", "/opt/ros/humble/lib/python3.10/site-packages:/tmp/my_pkg")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/local/lib:/opt/ros/humble/lib")
    removed = sanitize_ros_env()
    assert "/opt/ros" not in os.environ["PYTHONPATH"]
    assert "/tmp/my_pkg" in os.environ["PYTHONPATH"]
    assert "/opt/ros" not in os.environ["LD_LIBRARY_PATH"]
    assert len(removed["PYTHONPATH"]) == 1


def test_profile_loaders_and_invariants() -> None:
    hub = get_hub_root()
    p305 = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    p2 = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini2_rigid_tactile.yaml")
    assert p305.primary_robot().robot_id == "b601_rs_primary"
    assert p305.primary_robot().lazy_enable is True
    assert p305.cameras[0].driver == "orbbec_gemini305"
    assert p2.cameras[0].driver == "orbbec_gemini2"

    # Violating IK > shield margin invariant must fail validation
    with pytest.raises(ValueError, match="ik_limit_margin_rad"):
        SafetyShieldConfig(ik_limit_margin_rad=0.020, shield_joint_margin_rad=0.020)

    # Violating J1 gravity scale = 0 must fail validation
    with pytest.raises(ValueError, match="Joint 1"):
        MITv15Config(gravity_ff_scale=[0.2, 0.5, 0.5, 0.5, 0.0, 0.0])


def test_soft_gripper_camera_profiles_match_wrist_mounts() -> None:
    configs = get_hub_root() / "configs"
    default_id = load_yaml_expanded(configs / "hub.yaml")["hub"]["default_profile"]
    default = load_profile(configs / "profiles" / f"{default_id}.yaml")
    assert default.profile_id == default_id
    for profile_id, mount, driver in (
        ("b601_rs_gemini2_soft_tactile", "gemini2_v1_mount", "orbbec_gemini2"),
        ("b601_rs_gemini305_soft_tactile", "gemini305_case_v3", "orbbec_gemini305"),
    ):
        profile = load_profile(configs / "profiles" / f"{profile_id}.yaml")
        assert profile.profile_id == profile_id
        assert profile.assembly.end_effector == "soft_gripper_tpu"
        assert profile.assembly.wrist_mount == mount
        wrist = [cam for cam in profile.cameras if cam.mount_slot == "wrist"]
        assert len(wrist) == 1 and wrist[0].driver == driver


def test_shm_state_tactile_cmd_world_concurrent_tear_free() -> None:
    tag = uuid.uuid4().hex[:8]
    with (
        ShmStateChannel(tag, create=True) as st_w,
        ShmStateChannel(tag, create=False) as st_r,
        ShmTactileChannel(tag, create=True) as tac_w,
        ShmTactileChannel(tag, create=False) as tac_r,
        ShmCommandChannel(tag, create=True) as cmd_w,
        ShmCommandChannel(tag, create=False) as cmd_r,
        ShmWorldChannel(f"rebot_world_{tag}", create=True) as w_w,
        ShmWorldChannel(f"rebot_world_{tag}", create=False) as w_r,
    ):
        stop = threading.Event()
        errors: list[str] = []

        def _writer() -> None:
            for i in range(1, 250):
                val = float(i) * 0.01
                st_w.write(
                    JointState(
                        robot_id=tag,
                        q_act_rad=[val] * 6,
                        q_cmd_rad=[val + 0.001] * 6,
                        tau_cmd_nm=[val + 0.5] * 6,
                        tau_ff_nm=[val + 0.25] * 6,
                        active_mode=ControlMode.HOLD_GRAVITY,
                        motors_enabled=True,
                        seq=i,
                    )
                )
                time.sleep(0.0005)
            stop.set()

        t = threading.Thread(target=_writer)
        t.start()
        reads = 0
        while not stop.is_set():
            snap = st_r.read()
            if snap is not None:
                reads += 1
                # Tear-free check: all 6 joints must be identical in each consistent snapshot
                if (
                    max(snap.q_act_rad) - min(snap.q_act_rad) > 1e-9
                    or max(snap.tau_cmd_nm) - min(snap.tau_cmd_nm) > 1e-9
                    or abs(snap.tau_cmd_nm[0] - (snap.q_act_rad[0] + 0.5)) > 1e-9
                    or abs(snap.tau_ff_nm[0] - (snap.q_act_rad[0] + 0.25)) > 1e-9
                ):
                    errors.append(f"Torn state frame: q={snap.q_act_rad}, tau_cmd={snap.tau_cmd_nm}")
        t.join()
        assert reads > 10
        assert not errors

        # Tactile round-trip
        tf = TactileFrame(robot_id=tag, total_force_adc=420.5, peak_cell_adc=95.0, slip_detected=True, seq=7)
        tac_w.write(tf)
        got_tf = tac_r.read()
        assert got_tf is not None
        assert abs(got_tf.total_force_adc - 420.5) < 1e-2
        assert got_tf.slip_detected is True

        # Command round-trip
        cp = RTCommandPacket(
            robot_id=tag,
            lease_id="lease_abc",
            mode=ControlMode.TRAJ_TRACK,
            q_des_rad=[0.1, 0.2, 0.3, 0.0, 0.0, 0.0],
            cbf_enabled=True,
            exempt_grasp_center_m=(0.25, 0.0, 0.05),
            heartbeat_seq=42,
        )
        cmd_w.write(cp)
        got_cp = cmd_r.read()
        assert got_cp is not None
        assert got_cp.lease_id == "lease_abc"
        assert got_cp.cbf_enabled is True
        assert got_cp.exempt_grasp_center_m == pytest.approx((0.25, 0.0, 0.05))

        # World obstacles round-trip
        obs = ObstacleField(spheres=[ObstacleSphere(center_m=(0.3, 0.1, 0.2), radius_m=0.05)], seq=3)
        w_w.write_obstacles(obs)
        got_obs = w_r.read_obstacles()
        assert got_obs is not None
        assert len(got_obs.spheres) == 1
        assert got_obs.spheres[0].radius_m == pytest.approx(0.05)


def test_shm_camera_ring_buffer_metric_depth() -> None:
    cam_id = f"cam_{uuid.uuid4().hex[:8]}"
    h, w = 64, 96
    with (
        ShmCameraRingBuffer(cam_id, width=w, height=h, slots=4, create=True) as writer,
        ShmCameraRingBuffer(cam_id, width=w, height=h, slots=4, create=False) as reader,
    ):
        for seq in range(1, 7):
            rgb = np.full((h, w, 3), seq * 10, dtype=np.uint8)
            depth_m = np.full((h, w), 0.35 + seq * 0.01, dtype=np.float32)
            meta = CameraFrameMeta(cam_id=cam_id, width=w, height=h, seq=seq)
            writer.write(rgb, depth_m, meta)
        out = reader.read_latest()
        assert out is not None
        got_rgb, got_depth, got_meta = out
        assert got_meta.seq == 6
        assert got_rgb[0, 0, 0] == 60
        assert got_depth is not None and got_depth.dtype == np.float32
        assert float(got_depth[10, 10]) == pytest.approx(0.41, abs=1e-5)
