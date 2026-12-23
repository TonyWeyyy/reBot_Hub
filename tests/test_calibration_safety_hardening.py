"""Offline regression tests for 2026-12-21 calibration & CAN safety hardening."""

from __future__ import annotations

import json
import struct
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock
import uuid

import numpy as np
import pytest

from rebot_contracts import ControlMode, JointState, SafetyStatus, ShmStateChannel, load_profile
from rebot_contracts.workspace import MotionSafetyScope, RightWall
from rebot_core.runtime_bridge import HubRuntimeBridge
from rebot_rt_daemon.backends import feedback_watch
from rebot_rt_daemon.backends.base import BackendFeedback
from rebot_rt_daemon.backends.real_rs import RealB601RSBackend
from rebot_rt_daemon.daemon import ReBotRTDaemon


def _default_profile():
    return load_profile("configs/profiles/b601_rs_workstation.yaml")


def test_shm_state_seqlock_recovers_short_writer_preemption_and_fails_closed():
    tag = f"hardening_{uuid.uuid4().hex[:8]}"
    with ShmStateChannel(tag, create=True) as writer, ShmStateChannel(tag, create=False) as reader:
        sample = JointState(
            robot_id=tag,
            q_act_rad=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            motors_enabled=True,
            seq=42,
            monotonic_ns=time.monotonic_ns(),
        )
        writer.write(sample)

        # Simulate a ~600 us writer preemption holding the seqlock odd.
        buf = writer._shm.buf
        ver = struct.unpack_from("<Q", buf, 0)[0]
        struct.pack_into("<Q", buf, 0, ver + 1)

        def _finish_soon() -> None:
            time.sleep(0.0006)
            struct.pack_into("<Q", buf, 0, ver + 2)

        t = threading.Thread(target=_finish_soon, daemon=True)
        t.start()
        recovered = reader.read(max_retries=64, max_wait_s=0.005)
        t.join(timeout=1.0)
        assert recovered is not None
        assert recovered.seq == 42
        assert recovered.q_act_rad == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])

        # Simulate a stuck odd seqlock (> max_wait_s): must fail closed and return None.
        struct.pack_into("<Q", buf, 0, ver + 3)
        t0 = time.monotonic()
        stuck = reader.read(max_retries=64, max_wait_s=0.005)
        elapsed = time.monotonic() - t0
        assert stuck is None
        assert elapsed < 0.05


def test_calibration_read_joint_state_retry_and_feedback_attribution():
    from rebot_calib_plugins.plugin_entry import _read_joint_state_retry

    sample = JointState(
        robot_id="b601_rs_primary",
        q_act_rad=[0.0, 0.5, 0.6, 0.0, 0.0, 0.0],
        motors_enabled=True,
        seq=7,
        monotonic_ns=time.monotonic_ns(),
    )
    bridge = SimpleNamespace(read_joint_state=Mock(side_effect=[None, None, sample]))
    got = _read_joint_state_retry(bridge, attempts=3, sleep_s=0.0)
    assert got is sample
    assert bridge.read_joint_state.call_count == 3

    always_none = SimpleNamespace(read_joint_state=Mock(return_value=None))
    assert _read_joint_state_retry(always_none, attempts=3, sleep_s=0.0) is None
    assert always_none.read_joint_state.call_count == 3


def test_calibration_settle_distinguishes_shm_none_from_real_estop(monkeypatch):
    from rebot_calib_plugins import plugin_entry

    profile = _default_profile()
    robot = profile.primary_robot()
    q0 = list(robot.home_joints_rad[:6])
    now_ns = time.monotonic_ns()

    def _make_ctx(*, estop: bool, estop_source: str, return_none: bool):
        st_valid = JointState(
            robot_id=robot.robot_id,
            q_act_rad=q0,
            dq_act_rad_s=[0.0] * 6,
            tau_act_nm=[0.0] * 6,
            gripper_deg=20.0,
            motors_enabled=True,
            estop_latched=False,
            m6_fault_latched=False,
            monotonic_ns=now_ns,
        )
        sf = SafetyStatus(
            robot_id=robot.robot_id,
            motors_enabled=True,
            estop_latched=estop,
            estop_source=estop_source,
            safety_fault_epoch=1,
        )
        main_thread = threading.current_thread()
        state = {"in_settle": False, "post_stream_main_reads": 0}

        def _read_js():
            if state["in_settle"] and threading.current_thread() is main_thread:
                state["post_stream_main_reads"] += 1
                if state["post_stream_main_reads"] >= 2:
                    if return_none:
                        return None
                    if estop:
                        return st_valid.model_copy(update={"estop_latched": True})
            return st_valid

        def _stream(*a, **k):
            state["in_settle"] = True
            return {"ok": True, "arrived": True, "steps": 2}

        def _get_sf():
            if state["post_stream_main_reads"] >= 2:
                return sf
            return SafetyStatus(robot_id=robot.robot_id, motors_enabled=True, safety_fault_epoch=1)

        bridge = SimpleNamespace(
            backend_name="real",
            robot_id=robot.robot_id,
            read_joint_state=_read_js,
            get_safety_status=_get_sf,
            get_calibration_runtime=lambda: {
                "ok": True,
                "gravity": {},
                "kp": [50.0] * 6,
                "kd_near": [4.0] * 6,
                "kd_far": [4.0] * 6,
                "gravity_stale": False,
            },
            stream_joint_trajectory=_stream,
            set_mit_gains=lambda *a, **k: {"ok": True},
        )
        return SimpleNamespace(
            profile=profile,
            bridge=bridge,
            belief=SimpleNamespace(joint_state=st_valid),
            cancel_event=threading.Event(),
            execution_mode=SimpleNamespace(value="REAL_AUTO"),
            prepared_gravity_plan={
                "fault_epoch": 1,
                "count": 40,
                "speed": 0.28,
                "signature": "sig",
                "plan": {
                    "keyframes": [],
                    "diag": {"rank": 10},
                    "visits": [{"pose_id": 0, "direction": 1, "target_q": q0, "transit": [], "target_speed": 0.2}],
                    "probes": [],
                    "validation": [q0],
                    "validation_legs": [[]],
                },
            },
            gravity_visit_index=0,
            gravity_runtime_snapshot={
                "kp": [50.0] * 6,
                "kd_near": [4.0] * 6,
                "kd_far": [4.0] * 6,
            },
            log_fn=lambda *a, **k: None,
        )

    monkeypatch.setattr(plugin_entry, "_build_pinocchio_model", lambda r: SimpleNamespace(
        gravity=lambda q: np.zeros(6),
        q_min=np.full(6, -3.14),
        q_max=np.full(6, 3.14),
    ))
    monkeypatch.setattr(
        plugin_entry.RightWall,
        "from_robot",
        classmethod(lambda cls, r: SimpleNamespace(
            margin=0.04,
            signature="sig",
            check_acceptance=lambda _r: True,
        )),
    )
    monkeypatch.setattr(plugin_entry, "MuJoCoSelfCollisionChecker", lambda *a, **k: SimpleNamespace(wall=SimpleNamespace(margin=0.04)))
    monkeypatch.setattr(plugin_entry, "calibration_segment_safe", lambda *a, **k: True)
    monkeypatch.setattr(plugin_entry, "time", SimpleNamespace(
        monotonic=time.monotonic,
        monotonic_ns=lambda: now_ns,
        sleep=lambda _s: None,
    ))

    # Case 1: SHM returns None after retries, RT is NOT estopped -> feedback_unavailable
    ctx_none = _make_ctx(estop=False, estop_source="", return_none=True)
    res_none = plugin_entry._collect_gravity(ctx_none, {"num_poses": 40, "max_speed_rad_s": 0.28})
    assert not res_none.ok
    assert res_none.error == "feedback_unavailable"
    assert "未触发急停" in res_none.summary

    # Case 2: real E-Stop latched -> safety_aborted with exact estop_source
    ctx_es = _make_ctx(estop=True, estop_source="CAN 反馈异常或过期", return_none=False)
    res_es = plugin_entry._collect_gravity(ctx_es, {"num_poses": 40, "max_speed_rad_s": 0.28})
    assert not res_es.ok
    assert res_es.error == "safety_aborted"
    assert "CAN 反馈异常或过期" in res_es.summary


def test_stream_joint_trajectory_progress_aware_singularity_and_stall_abort(monkeypatch):
    from rebot_contracts import LeaseInfo
    from rebot_core.belief_store import BeliefStore

    profile = _default_profile()
    bridge = HubRuntimeBridge(profile, BeliefStore(profile.primary_robot().robot_id), backend="real", embedded=False)
    bridge.acquire_motion_lease = lambda holder, mode, expected_safety_epoch=None: SimpleNamespace(lease_id="L1", holder=holder, mode=mode)
    bridge.release_motion_lease = lambda lid: None
    bridge.send_rt_command = lambda cmd: None
    bridge.get_safety_status = lambda: SafetyStatus(
        robot_id=bridge.robot_id,
        motors_enabled=True,
        safety_fault_epoch=1,
        right_wall_verified=True,
        active_lease=LeaseInfo(lease_id="L1", robot_id=bridge.robot_id),
    )
    bridge._right_wall = SimpleNamespace(require_path=lambda *a, **k: None)

    fake_clock = {"t": 100.0}
    monkeypatch.setattr(
        "rebot_core.runtime_bridge.time",
        SimpleNamespace(
            monotonic=lambda: fake_clock["t"],
            monotonic_ns=lambda: int(fake_clock["t"] * 1e9),
            sleep=lambda s: fake_clock.__setitem__("t", fake_clock["t"] + float(s)),
        ),
    )

    # Case 1: Slow steady convergence (like Visit 39 singularity damping: 0.562 rad @ ~0.045 rad/s -> ~12.5s)
    def _read_converging():
        elapsed = max(0.0, fake_clock["t"] - 100.0)
        rem = max(0.0, 0.562 - elapsed * 0.045)
        return JointState(
            robot_id=bridge.robot_id,
            q_act_rad=[rem, 0.0, 0.0, 0.0, 0.0, 0.0],
            motors_enabled=True,
            monotonic_ns=int(fake_clock["t"] * 1e9),
        )

    bridge.read_joint_state = _read_converging
    res_ok = bridge.stream_joint_trajectory(
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        holder="auto_gravity_sysid",
        mode=ControlMode.TRAJ_TRACK,
        max_speed_rad_s=0.14,
        dt_s=0.1,
        require_arrival=True,
        wait_for_arrival=True,
        arrival_tol_rad=0.05,
        check_gripper_arrival=False,
    )
    assert res_ok["ok"] is True
    assert res_ok["arrived"] is True
    assert (fake_clock["t"] - 100.0) > 6.0  # exceeded old fixed 6.0s cap and arrived cleanly

    # Case 2: Stalled arm (error stays at 0.562 rad forever) -> fails once base_wait_s + stall timeout expires
    fake_clock["t"] = 200.0
    bridge.read_joint_state = lambda: JointState(
        robot_id=bridge.robot_id,
        q_act_rad=[0.562, 0.0, 0.0, 0.0, 0.0, 0.0],
        motors_enabled=True,
        monotonic_ns=int(fake_clock["t"] * 1e9),
    )
    res_stall = bridge.stream_joint_trajectory(
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        holder="auto_gravity_sysid",
        mode=ControlMode.TRAJ_TRACK,
        max_speed_rad_s=0.14,
        dt_s=0.1,
        require_arrival=True,
        wait_for_arrival=True,
        arrival_tol_rad=0.05,
        check_gripper_arrival=False,
    )
    assert res_stall["ok"] is False
    assert str(res_stall["error"]).startswith("trajectory_not_arrived")
    assert (fake_clock["t"] - 200.0) < 12.0


def test_feedback_watch_ages_and_default_20ms(monkeypatch):
    watch = feedback_watch.FeedbackWatch.__new__(feedback_watch.FeedbackWatch)
    watch.rx = dict.fromkeys(range(1, 8), 100.0)
    watch.not_before = 99.95
    monkeypatch.setattr(feedback_watch, "time", SimpleNamespace(time=lambda: 100.025, monotonic=lambda: 10.025))
    assert watch.fresh_ids() == ()
    assert len(watch.fresh_ids(max_age_s=0.035)) == 7
    ages = watch.ages_s()
    assert all(ages[mid] == pytest.approx(0.025) for mid in range(1, 8))


def test_rt_can_transient_jitter_freeze_vs_budget_and_motor_fault_estop(tmp_path):
    profile = _default_profile()
    robot = profile.primary_robot()
    daemon = ReBotRTDaemon(profile, backend_override="mock", socket_path=tmp_path / "rt.sock", enable_keyboard_evdev=False)

    # Swap backend to a RealB601RSBackend shell (no CAN hardware touched)
    real_be = RealB601RSBackend.__new__(RealB601RSBackend)
    real_be.cfg = robot
    real_be._enabled = True
    real_be._ctrl = None
    real_be._motors = []
    real_be._feedback_ids = ()
    real_be._feedback_mono = 0.0
    real_be._last_complete_poll = 0.0
    real_be._watch = None
    real_be.right_wall = SimpleNamespace(accepted=True, delay=0.050, margin=0.040, signature="sig")
    q_hold = np.array([1.303, 0.270, 0.680, 1.072, 1.220, -0.064], dtype=np.float64)
    sent_calls: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    real_be.send_mit = lambda q, dq, kp, kd, tau, g, gripper_mit=None: (
        sent_calls.append((q.copy(), dq.copy(), kp.copy(), kd.copy())) or True
    )
    daemon.backend = real_be
    daemon._motion_scope = MotionSafetyScope.NORMAL
    daemon._mode = ControlMode.HOLD_GRAVITY
    daemon._q_cmd = q_hold + 0.05

    def _fb(*, can_ok: bool, age_ms: float | None, motor_faults: dict | None = None, missing_budget: list | None = None):
        mf = dict(motor_faults or {})
        mb = list(missing_budget or [])
        hw = dict(mf)
        if not can_ok and not hw:
            hw["stale_feedback"] = 1
        return BackendFeedback(
            q_act=q_hold.copy(),
            dq_act=np.zeros(6),
            tau_act=np.zeros(6),
            t_mos_c=np.full(7, 30.0),
            gripper_deg=20.0,
            can_ok=can_ok,
            extra={
                "hardware_faults": hw,
                "motor_faults": mf,
                "missing_ids_20ms": [1, 2] if not can_ok else [],
                "missing_ids_budget": mb,
                "max_feedback_age_ms": age_ms,
                "stale_cap_ms": 35.0,
                "status_codes": [0] * 7,
            },
        )

    assert real_be._effective_stale_cap_s() == pytest.approx(0.035)

    # Tick 1 & 2: pure stale 25.2 ms <= 35.0 ms -> NO E-Stop, freeze hold at q_act with dq=0 and damped kd
    real_be.read_feedback = lambda: _fb(can_ok=False, age_ms=25.2)
    assert daemon._observe_wall(real_be.read_feedback(), q_hold + 0.05, np.full(6, 0.2), 0.0162) == ""
    assert daemon._transient_can_freeze is True
    assert not daemon._estop_latched
    assert daemon._observe_wall(real_be.read_feedback(), q_hold + 0.05, np.full(6, 0.2), 0.0090) == ""
    assert daemon._transient_can_freeze is True
    assert not daemon._estop_latched

    # Fresh frame recovers cleanly and resets counter
    assert daemon._observe_wall(_fb(can_ok=True, age_ms=4.0), q_hold, np.zeros(6), 0.005) == ""
    assert daemon._can_stale_ticks == 0
    assert daemon._transient_can_freeze is False

    # 3rd consecutive stale tick -> immediate E-Stop with rich details
    assert daemon._observe_wall(_fb(can_ok=False, age_ms=25.0), q_hold, np.zeros(6), 0.005) == ""
    assert daemon._observe_wall(_fb(can_ok=False, age_ms=26.0), q_hold, np.zeros(6), 0.005) == ""
    assert daemon._observe_wall(_fb(can_ok=False, age_ms=27.0), q_hold, np.zeros(6), 0.005) == "CAN 反馈异常或过期"
    assert daemon._wall_fault_details["missing_ids_20ms"] == [1, 2]
    assert daemon._wall_fault_details["max_feedback_age_ms"] == 27.0
    assert daemon._wall_fault_details["stale_ticks"] == 3

    # Reset counter and test over-budget age (36.0 ms > 35.0 ms) -> instant 1-tick E-Stop
    daemon._can_stale_ticks = 0
    assert daemon._observe_wall(_fb(can_ok=False, age_ms=36.0, missing_budget=[1]), q_hold, np.zeros(6), 0.005) == "CAN 反馈异常或过期"
    assert daemon._wall_fault_details["stale_ticks"] == 1

    # Reset counter and test motor hardware fault (status_code=8) -> instant 1-tick E-Stop even at low age
    daemon._can_stale_ticks = 0
    assert daemon._observe_wall(
        _fb(can_ok=False, age_ms=3.0, motor_faults={"joint3": 8}), q_hold, np.zeros(6), 0.005
    ) == "CAN 反馈异常或过期"
    assert daemon._wall_fault_details["motor_faults"] == {"joint3": 8}

    # Verify _control_step freezes motion on transient stale without E-Stop
    daemon._can_stale_ticks = 0
    daemon._estop_latched = False
    daemon._q_cmd = q_hold + 0.04
    real_be.read_feedback = lambda: _fb(can_ok=False, age_ms=25.2)
    sent_calls.clear()
    daemon._control_step(0.016)
    assert not daemon._estop_latched
    assert len(sent_calls) == 1
    q_sent, dq_sent, _kp_sent, kd_sent = sent_calls[0]
    np.testing.assert_allclose(q_sent, q_hold)
    np.testing.assert_allclose(dq_sent, np.zeros(6))
    assert float(kd_sent[0]) >= 18.0


def test_safe_home_409_includes_estop_source_and_recovery_guidance():
    from fastapi.testclient import TestClient
    from rebot_gateway.app import ReBotGatewayContext, create_gateway_app

    profile = _default_profile()
    ctx = ReBotGatewayContext("configs/profiles/b601_rs_workstation.yaml", backend="mock", mock_sensors=True)
    ctx.start()
    try:
        app = create_gateway_app(ctx, manage_lifecycle=False)
        estop_status = SafetyStatus(
            robot_id=ctx.bridge.robot_id,
            motors_enabled=True,
            estop_latched=True,
            estop_source="CAN 反馈异常或过期",
            right_guard_details={"missing_ids_20ms": [3, 5], "max_feedback_age_ms": 25.2},
        )
        ctx.bridge.safe_home = lambda disable_on_done=False: estop_status
        client = TestClient(app)
        resp = client.post("/api/robot/safe_home")
        assert resp.status_code == 409
        detail = resp.json()["detail"]
        assert "CAN 反馈异常或过期" in detail
        assert "[3, 5]" in detail
        assert "25.2ms" in detail
        assert "复位急停" in detail
    finally:
        ctx.stop()


def test_stream_joint_trajectory_post_lease_recheck_only_first_leg_and_immutable_snapshot(monkeypatch):
    from rebot_contracts import LeaseInfo
    from rebot_contracts.workspace import RightWall
    from rebot_core.belief_store import BeliefStore

    profile = _default_profile()
    bridge = HubRuntimeBridge(profile, BeliefStore(profile.primary_robot().robot_id), backend="real", embedded=False)
    lease_acquired = {"done": False}
    recheck_calls: list[tuple[str, int]] = []
    sent_q: list[list[float]] = []

    waypoints = [[0.0001 * i, 0.0, 0.0, 0.0, 0.0, 0.0] for i in range(1500)]
    orig_first = list(waypoints[0])
    orig_last = list(waypoints[-1])

    def _acquire(holder, mode, expected_safety_epoch=None):
        lease_acquired["done"] = True
        # Mutate caller's outer list AND inner row to verify snapshot immutability
        waypoints[0][0] = 9.9
        waypoints[-1][0] = -9.9
        return SimpleNamespace(lease_id="L_SNAP", holder=holder, mode=mode)

    bridge.acquire_motion_lease = _acquire
    bridge.release_motion_lease = lambda lid: None
    bridge.send_rt_command = lambda cmd: sent_q.append(list(cmd.q_des_rad))
    bridge.get_safety_status = lambda: SafetyStatus(
        robot_id=bridge.robot_id,
        motors_enabled=True,
        safety_fault_epoch=1,
        right_wall_verified=True,
        active_lease=LeaseInfo(lease_id="L_SNAP", robot_id=bridge.robot_id),
    )
    bridge._wall_key = RightWall.config_key(profile.primary_robot())
    bridge._right_wall = SimpleNamespace(
        check_acceptance=lambda robot: True,
        require_path=lambda start, pts: recheck_calls.append(("post" if lease_acquired["done"] else "pre", len(pts))),
    )
    bridge.read_joint_state = lambda: JointState(
        robot_id=bridge.robot_id,
        q_act_rad=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        motors_enabled=True,
        active_mode=ControlMode.TRAJ_TRACK,
        monotonic_ns=time.monotonic_ns(),
    )
    monkeypatch.setattr(
        "rebot_core.runtime_bridge.time",
        SimpleNamespace(
            monotonic=time.monotonic,
            monotonic_ns=time.monotonic_ns,
            sleep=lambda s: None,
        ),
    )

    res = bridge.stream_joint_trajectory(
        waypoints,
        holder="dynamic_sdp_sysid",
        mode=ControlMode.TRAJ_TRACK,
        max_speed_rad_s=0.5,
        dt_s=0.02,
        wait_for_arrival=False,
    )
    assert res["ok"] is True
    assert recheck_calls == [("pre", 1500), ("post", 1)]
    assert sent_q
    np.testing.assert_allclose(sent_q[0], orig_first, atol=1e-6)
    np.testing.assert_allclose(sent_q[-1], orig_last, atol=1e-6)


def test_stream_joint_trajectory_aborts_immediately_on_watchdog_tripped(monkeypatch):
    from rebot_contracts import LeaseInfo
    from rebot_core.belief_store import BeliefStore

    profile = _default_profile()
    bridge = HubRuntimeBridge(profile, BeliefStore(profile.primary_robot().robot_id), backend="real", embedded=False)
    sent_count = {"n": 0}

    bridge.acquire_motion_lease = lambda holder, mode, expected_safety_epoch=None: SimpleNamespace(
        lease_id="L_WD", holder=holder, mode=mode
    )
    bridge.release_motion_lease = lambda lid: None

    def _send(cmd):
        sent_count["n"] += 1

    bridge.send_rt_command = _send
    bridge.get_safety_status = lambda: (
        SafetyStatus(
            robot_id=bridge.robot_id,
            motors_enabled=True,
            safety_fault_epoch=1,
            right_wall_verified=True,
            active_lease=LeaseInfo(lease_id="L_WD", robot_id=bridge.robot_id),
        )
        if sent_count["n"] < 2
        else SafetyStatus(
            robot_id=bridge.robot_id,
            motors_enabled=True,
            safety_fault_epoch=1,
            right_wall_verified=True,
            watchdog_tripped=True,
            active_lease=LeaseInfo(lease_id="", robot_id=bridge.robot_id),
        )
    )
    bridge._right_wall = SimpleNamespace(
        check_acceptance=lambda robot: True,
        require_path=lambda *a, **k: None,
    )
    bridge.read_joint_state = lambda: JointState(
        robot_id=bridge.robot_id,
        q_act_rad=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        motors_enabled=True,
        active_mode=ControlMode.TRAJ_TRACK if sent_count["n"] < 2 else ControlMode.HOLD_GRAVITY,
        monotonic_ns=time.monotonic_ns(),
    )
    monkeypatch.setattr(
        "rebot_core.runtime_bridge.time",
        SimpleNamespace(
            monotonic=time.monotonic,
            monotonic_ns=time.monotonic_ns,
            sleep=lambda s: None,
        ),
    )

    waypoints = [[0.001 * i, 0.0, 0.0, 0.0, 0.0, 0.0] for i in range(200)]
    res = bridge.stream_joint_trajectory(
        waypoints,
        holder="dynamic_sdp_sysid",
        mode=ControlMode.TRAJ_TRACK,
        max_speed_rad_s=0.5,
        dt_s=0.02,
        wait_for_arrival=False,
    )
    assert res["ok"] is False
    assert res["error"] == "watchdog_tripped"
    assert res["steps"] < 10


def test_rt_daemon_logs_watchdog_tripped_event(monkeypatch):
    from rebot_rt_daemon import daemon as daemon_mod
    from rebot_rt_daemon.daemon import ReBotRTDaemon

    profile = _default_profile()
    rt = ReBotRTDaemon(profile, backend_override="mock", enable_keyboard_evdev=False)
    rt.enable_motors()
    lease = rt.acquire_lease("dynamic_sdp_sysid", ControlMode.TRAJ_TRACK)
    assert lease.lease_id

    logged: list[tuple[str, str, dict]] = []

    def _capture(subsystem, event, *, level="INFO", summary="", data=None, exc=None):
        logged.append((subsystem, event, dict(data or {})))

    monkeypatch.setattr(daemon_mod, "log_hub_event", _capture)
    rt._last_cmd_rx_mono = time.monotonic() - (rt.watchdog_timeout_s + 0.15)
    rt._control_step(0.005)

    st = rt.get_safety_status()
    assert st.watchdog_tripped is True
    assert st.active_mode == ControlMode.HOLD_GRAVITY
    wd_events = [e for e in logged if e[0] == "rt_daemon" and e[1] == "watchdog_tripped"]
    assert len(wd_events) == 1
    payload = wd_events[0][2]
    assert payload["holder"] == "dynamic_sdp_sysid"
    assert payload["prev_mode"] == "TRAJ_TRACK"
    assert payload["age_ms"] > payload["timeout_ms"]


def test_stage2_fourier_trajectories_respect_right_wall_dynamic_stop_and_half_speed_cap():
    from rebot_calib_plugins.plugin_entry import _build_pinocchio_model, generate_fourier_excitation_trajectories
    from rebot_contracts.workspace import RightWall

    profile = _default_profile()
    robot = profile.primary_robot()
    dyn = _build_pinocchio_model(robot)
    wall = RightWall.from_robot(robot)
    wall.margin = 0.04
    wall.delay = 0.05
    wall.decel = 2.8

    for max_vel, max_acc in ((0.5, 1.75), (1.0, 3.5)):
        bundle = generate_fourier_excitation_trajectories(
            dyn,
            wall_margin_m=wall.margin,
            wall_delay_s=wall.delay,
            wall_decel_rad_s2=wall.decel,
            mjcf_path=robot.assets.mjcf,
            safety_cfg=robot.safety_shield,
            q_home=np.asarray(robot.home_joints_rad[:6], dtype=np.float64),
            n_train_segments=6,
            n_val_segments=2,
            sample_dt=0.02,
            max_vel=max_vel,
            max_acc=max_acc,
            amp_scale=0.85,
            seg_period_s=6.0,
        )
        rep = bundle["preflight_report"]
        assert rep["ok"] is True, rep
        assert rep["stop_margin_violations"] == 0, rep
        for split in ("train", "val"):
            q = np.asarray(bundle[split]["q"], dtype=np.float64)
            qd = np.asarray(bundle[split]["qd"], dtype=np.float64)
            if max_vel == 0.5:
                assert float(np.max(np.abs(qd))) <= 0.505, (split, float(np.max(np.abs(qd))))
            min_pred = min(
                wall.predict(q[i], qd[i], q[i + 1], qd[i + 1], 0.005)[2]
                for i in range(len(q) - 1)
            )
            assert min_pred > 0.04 + 0.020, (max_vel, split, min_pred)
