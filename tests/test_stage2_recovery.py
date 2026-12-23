"""Reproduce both 2026-12-21 events without opening any device or live IPC."""
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from rebot_contracts import ControlMode, get_hub_root, load_profile
from rebot_rt_daemon import ReBotRTDaemon
from rebot_rt_daemon.backends.base import BackendFeedback
from rebot_rt_daemon.backends.real_rs import RealB601RSBackend
from rebot_rt_daemon.dynamic_tracking import DynamicTracker, TrackingAbort
from rebot_rt_daemon.safety_shield import ControlCommand


def incident(label):
    path = Path(__file__).parent / "fixtures" / f"stage2_{label}_20261221.json.gz"
    with gzip.open(path) as stream:
        data = json.load(stream)
    assert len(data["samples"]) == 300
    return data


@pytest.fixture
def rt(tmp_path, monkeypatch):
    profile = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    daemon = ReBotRTDaemon(profile, backend_override="mock", enable_keyboard_evdev=False,
                           socket_path=tmp_path / "mock.sock")
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    return daemon


def test_zero_velocity_packet_reproduces_legacy_snap_and_new_follower_refuses(rt):
    data = incident("wall")
    samples = data["samples"]
    packet = data["last_packet"]
    goal = np.array(packet["q"])
    assert not any(packet["dq"])
    for i in range(254, 260):
        q = np.array(samples[i - 1]["target"])
        observed = np.array(samples[i]["target"])
        dt = np.max(np.abs(observed - q)) / packet["cap"]
        tcp, _, jac = rt.dyn.fk_and_jacobian(q)
        catch_up = (goal - q) / dt
        twist = jac @ catch_up
        cmd = ControlCommand(twist[:3], twist[3:], catch_up, tcp, jac)
        result = rt.shield.filter(cmd, q, dt, max_joint_speed_cap=packet["cap"])
        np.testing.assert_allclose(result.q_cmd_next, observed, atol=1e-12, rtol=0)
        with pytest.raises(TrackingAbort, match="reference_lag"):
            DynamicTracker().step(rt.dyn, rt.shield, rt.robot_cfg.mit_v15,
                                  q, goal, np.array(packet["dq"]), dt, 0., .5)
    assert samples[259]["wall"][2] < .04


def test_zero_secant_and_stale_packet(rt):
    tracker = DynamicTracker()
    q = np.array(rt.robot_cfg.home_joints_rad[:6])
    goal = q + .02
    for tick in range(4):
        before = tracker.velocity
        q, ff = tracker.step(rt.dyn, rt.shield, rt.robot_cfg.mit_v15, q, goal, np.zeros(6),
                             .005, tick * .005, .5)
        assert np.max(np.abs(tracker.velocity - before)) <= .005 * 1.75 + 1e-9
        assert np.max(np.abs(ff)) <= .5
    with pytest.raises(TrackingAbort, match="reference_invalid"):
        tracker.step(rt.dyn, rt.shield, rt.robot_cfg.mit_v15, q, goal, np.zeros(6), .005, .06, .5)


def test_staggered_dropout_cannot_rebase_even_if_all_seven_report_online(rt):
    samples = incident("feedback")["samples"]
    backend = RealB601RSBackend(rt.robot_cfg)  # Never connect.
    ids = [m.motor_id for m in rt.robot_cfg.motors]
    def validate(row, ages, status=128):
        fb = BackendFeedback(np.array(row["actual"]), np.array(row["velocity"]), np.zeros(6),
                             np.full(7, 25.), extra={"hardware_faults": {}, "motor_faults": {}})
        return backend._validate_sample(fb, row["mono_ns"] * 1e-9, ages, dict.fromkeys(ids, status))

    fresh = dict.fromkeys(ids, .005)
    initial = validate(samples[0], fresh)
    assert initial.can_ok
    assert not validate(samples[0], {}).can_ok
    assert not validate(samples[0], {**fresh, ids[-1]: .021}).can_ok
    assert not validate(samples[0], {**fresh, ids[-1]: .019, ids[0]: .001}).can_ok
    assert not validate(samples[0], fresh, 0).can_ok
    for row in samples[1:]:
        fb = validate(row, fresh)
        assert fb.q_act[3] == pytest.approx(initial.q_act[3], abs=.01)
    assert ids[3] in fb.extra["jump_ids"]
    assert not fb.can_ok and abs(fb.extra["raw_positions_rad"][3]) < .01
    assert not validate(samples[0], fresh).can_ok


def test_homing_timeout_never_counts_as_arrival_or_disables(rt):
    rt.backend.connect()
    rt.backend.q[:] = rt.robot_cfg.home_joints_rad[:6]
    rt.enable_motors()
    rt.request_safe_home(disable_on_done=True)
    rt._home_start_t -= rt._home_duration_s + 3.
    rt._control_step(.005)
    status = rt.get_safety_status()
    assert status.home_status == "failed" and status.estop_source == "homing_timeout"
    assert rt.backend.enabled
    with pytest.raises(RuntimeError, match="锁存"):
        rt.request_safe_home()
    rt._dynamic.velocity[:] = .3
    rt.clear_estop()
    np.testing.assert_allclose(rt._q_cmd, rt.backend.q)
    assert rt._mode == ControlMode.HOLD_GRAVITY and not rt._lease.lease_id
    assert not rt._dynamic.velocity.any()


@pytest.mark.parametrize("scale", [.5, 1.])
def test_commissioned_stage2_replay_and_mujoco(tmp_path, monkeypatch, scale):
    """Run the production excitation and real-time loop in virtual time, no IPC."""
    from types import SimpleNamespace
    import time
    import rebot_rt_daemon.daemon as daemon
    from rebot_calib_plugins.dynamic_preview import excitation_quality, replay
    from rebot_calib_plugins.two_stage_sysid import generate_fourier_excitation_trajectories
    from rebot_contracts import RTCommandPacket

    profile = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    robot = profile.primary_robot()
    for split in (["train"] if scale == .5 else ["train", "val"]):
        sim = ReBotRTDaemon(profile, backend_override="mujoco", enable_keyboard_evdev=False,
                            socket_path=tmp_path / "sim.sock")
        wall = sim.right_wall
        # Commissioning values from the incident. No reads from the live CAN interface.
        wall.margin, wall.delay, wall.decel = .040, .050, 2.8
        if split == "train":
            bundle = generate_fourier_excitation_trajectories(
                sim.dyn, wall_margin_m=wall.margin, wall_delay_s=wall.delay, wall_decel_rad_s2=wall.decel,
                mjcf_path=robot.assets.mjcf, safety_cfg=robot.safety_shield, q_home=np.array(robot.home_joints_rad[:6]),
                sample_dt=.02, max_vel=scale, max_acc=3.5 * scale, seg_period_s=6., commissioning=True,
            )
            assert bundle["preflight_report"]["ok"]
            if scale == 1.:
                quality = excitation_quality(sim.dyn, bundle["train"], 2.5, 80, .05)
                assert quality["sufficient"] and not quality["issues"]
        points = bundle[split]["q"]
        for jitter in (False, True):
            result = replay(sim.dyn, robot, wall, points, scale, jitter=jitter)
            assert result["max_speed"] <= scale + 1e-8
            assert result["max_acc"] <= 3.5 * scale + 1e-8
            assert result["max_lag_rad"] < .02
            assert result["min_stop_m"] > wall.margin + .035
        sim.backend.connect()
        try:
            sim.enable_motors()
            for _ in range(140):
                sim._control_step(.005)
            lease = sim.acquire_lease("dynamic_sdp_sysid", ControlMode.TRAJ_TRACK)
            ns = time.monotonic_ns()
            with monkeypatch.context() as patch:
                patch.setattr(daemon, "time", SimpleNamespace(
                    monotonic=lambda: ns * 1e-9, monotonic_ns=lambda: ns,
                    time_ns=time.time_ns, time=time.time))
                sim.shm_cmd = SimpleNamespace(read=lambda: packet)
                for i, q in enumerate(points):
                    packet = RTCommandPacket(
                        lease_id=lease.lease_id, mode=ControlMode.TRAJ_TRACK, q_des_rad=q.tolist(),
                        dq_des_rad_s=((q - points[max(i-1, 0)]) / .02).tolist(), max_speed_rad_s=scale,
                        heartbeat_seq=i+1, monotonic_ns=ns, armed=True)
                    for _ in range(4):
                        sim._control_step(.005)
                        ns += 5_000_000
                        assert not sim._estop_latched and not sim.supervisor.latched, (i, sim._estop_source)
                        assert sim._wall_status[2] > wall.margin + .035
                        assert np.max(np.abs(sim._q_cmd - q)) < .02
        finally:
            sim.backend.close()
