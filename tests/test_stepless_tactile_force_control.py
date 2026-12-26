"""No physical ports, motors or external inference endpoints."""

from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time
from types import SimpleNamespace as NS
from uuid import uuid4

import numpy as np
import pytest

from rebot_contracts import (
    ControlMode,
    ForceCalibrationCurve,
    PrecursorSlipDetector,
    RTCommandPacket,
    TactileFrame,
    get_hub_root,
    load_profile,
    v13,
)
from rebot_contracts.shm import ShmCommandChannel, ShmTactileChannel, _TACTILE_PAYLOAD_SIZE
from rebot_contracts.stepless import _compute_1d_xcorr_shift
from rebot_core.vision_grasp_config import VisionGraspConfigStore
from rebot_core.vlm_service import VLMService
from rebot_grasp_plugins.force_policy import GraspMemoryEntry, GraspMemoryStore, ForcePolicyMapper
from rebot_rt_daemon.daemon import ReBotRTDaemon
from rebot_rt_daemon.gravity_payload import estimate_weight_from_torque_delta, L0GravityPayloadEstimator
from rebot_rt_daemon.stepless_guard import SteplessSession
from rebot_sensor_daemon.tactile.sen0705_rs485 import SEN0705TactileDriver


PROFILE = get_hub_root() / "configs/profiles/b601_rs_workstation.yaml"


def frame(seq, force=400, **kwargs):
    return TactileFrame(
        **dict(
            dict(
                seq=seq,
                v13_verified=True,
                total_force_adc=force,
                left_force_adc=force / 2,
                right_force_adc=force / 2,
                peak_cell_adc=force / 6,
                calibration_tag=v13.TAG,
            ),
            **kwargs,
        )
    )


@pytest.fixture
def clock(monkeypatch):
    ns = [2_000_000_000]
    monkeypatch.setattr(time, "monotonic_ns", lambda: ns[0])

    def read(force, **kw):
        ns[0] += 20_000_000
        return frame(ns[0] // 20_000_000, force, **kw)

    return read


def session(**kw):
    return SteplessSession("pick", "L4_standard", 0, 273.7, **kw)


def hold(s, clock):
    pos = 100.0
    for i in range(24):
        f = clock(200 + i * 9 if i < 9 else 530, raw_changed=i <= 9)
        pos = s.tick(f, pos, pos, 0.0)
        if s.phase == "HOLDING":
            break
    assert s.status()["settled"]
    return pos


def test_local_tactile_reader_preserves_writer_registration(monkeypatch):
    from multiprocessing import resource_tracker

    prefix = "local_writer_" + uuid4().hex
    original = resource_tracker.unregister
    removed = []

    def unregister(name, kind):
        if prefix in name:
            removed.append(name)
        return original(name, kind)

    monkeypatch.setattr(resource_tracker, "unregister", unregister)
    with ShmTactileChannel(create=True, prefix=prefix) as writer:
        with ShmTactileChannel(create=False, prefix=prefix) as reader:
            writer.write(frame(7))
            assert reader.read().seq == 7
        assert not removed
    assert len(removed) == 1


def test_shm_abi_and_pair_flags():
    assert _TACTILE_PAYLOAD_SIZE == 324
    ch = ShmTactileChannel(create=True, prefix="test_auto_" + uuid4().hex)
    try:
        ch.write(frame(1, raw_changed=False, pair_skew_ms=1.4))
        r = ch.read()
        assert not r.raw_changed and v13.ready(r) and r.pair_skew_ms == 1.4
        for field in ("sample_fresh", "pair_valid"):
            ch.write(frame(2, **{field: False}))
            r = ch.read()
            assert not r.sensor_ok and not getattr(r, field)
    finally:
        ch.close()
        ch.unlink()


def test_parallel_ports_pause_and_deduplicate(monkeypatch):
    d = SEN0705TactileDriver()
    d._ser_left = d._ser_right = NS(close=lambda: None, is_open=True)
    d._workers = ThreadPoolExecutor(2)
    barrier = threading.Barrier(2, timeout=1)

    def read(side):
        barrier.wait()
        return np.zeros((4, 8)), 1_000_000

    monkeypatch.setattr(d, "_read_port", read)
    try:
        d.read_raw_arrays()
        assert d.last_raw_changed
        d.read_raw_arrays()
        assert not d.last_raw_changed
        d.tare(samples=2)
        d.read_raw_arrays()
        assert d.last_raw_changed
        monkeypatch.setattr(
            d, "_read_port", lambda side: (np.ones((4, 8)), 0 if side == "left" else 30_000_000)
        )
        assert d._read_pair_raw() == (None, None)
    finally:
        d.close()
    assert d._workers is None


def test_slip_energy_spatial_and_dedup(clock):
    a = [0, 0, 1, 3, 1, 0, 0, 0]
    assert _compute_1d_xcorr_shift(a, [0.2 * x for x in a]) == pytest.approx(0, abs=0.01)
    assert _compute_1d_xcorr_shift(a, [0] + a[:-1]) == pytest.approx(1, abs=0.01)
    detector = PrecursorSlipDetector()
    detector.lock_reference(clock(800))
    for i in range(12):
        event = detector.update(clock(800 - 10 * i))
    assert not event.confirmed and event.vibration_energy < 1e-6
    for i in range(8):
        event = detector.update(clock(800 + (-1) ** i * 120))
        count = list(detector.samples)
        detector.update(clock(800, raw_changed=False))
        assert list(detector.samples) == count
    assert event.vibration_energy > 0.1 and event.confirmed


def test_probe_buckling_beats_override(clock):
    s = session(manual=12000)
    pos = 100.0
    for i, force in enumerate([140, 180, 370, 560, 750, 755, 757]):
        actual = 100.0 - i * 0.72
        pos = s.tick(clock(force), actual, actual, 0.0)
        if s.probe.buckling_detected:
            break
    assert s.probe.buckling_detected and pos > actual
    assert s.probe.firmness <= 0.22 and s.desired <= 320
    assert s.status()["last_block_reason"] == "manual_limited"


@pytest.mark.parametrize("fault", ["torque", "stale", "restart", "invalid", "lost", "nan"])
def test_fail_closed(clock, fault):
    s = session()
    pos = hold(s, clock)
    f = clock(700)
    if fault == "stale":
        f.monotonic_ns -= 300_000_000
    if fault == "restart":
        f.seq = 0
    if fault == "invalid":
        f.pair_valid = False
    if fault == "lost":
        f.left_force_adc = 0.0
    if fault == "nan":
        f.right_4x8[3][0] = float("nan")
    assert s.tick(f, pos, pos, 6.0 if fault == "torque" else 0.0) >= pos
    assert s.phase == "FAULT_HOLD" and not s.status()["settled"]
    assert s.tick(clock(600), pos, pos, 0.0) >= pos


def test_frozen_values_in_motion_and_stationary_hold(clock):
    s = session()
    pos = 100.0
    for i in range(50):
        pos = s.tick(clock(190, raw_changed=i == 0), pos, pos, 0.0)
        if s.phase == "FAULT_HOLD":
            break
    assert s.reason == "unresponsive_tactile"
    s = session()
    pos = hold(s, clock)
    for _ in range(200):
        assert s.tick(clock(530, raw_changed=False), pos, pos, 0.0) == pos
    assert s.status()["settled"] and s.recoveries == 0


def test_idle_lease_gap_observes_settling_without_tightening(clock):
    s = session()
    pos = hold(s,clock)
    s.settled = 0
    for _ in range(3):
        assert s.tick(clock(530,raw_changed=False),pos,pos,0.,enable=False)==pos
    assert s.status()["settled"] and s.recoveries==0


def test_handover_never_regrips(clock):
    s = session()
    pos = hold(s, clock)
    s.handover()
    for force in [650, 400, 300, 140, 0]:
        assert s.tick(clock(force), pos, pos, 0.0) == pos
    assert not s.integral and not s.recoveries
    with pytest.raises(ValueError):
        s.set_manual(3000)


def test_recovery_budget_and_creep(clock):
    s = session(config={"max_tighten_mm": 0.1})
    pos = hold(s, clock)
    for force in [520, 510, 490, 475, 460]:
        assert s.tick(clock(force), pos, pos, 0.0) == pos
    for i in range(18):
        f = clock(250 + i, cop_left_rc=(1.0, min(7.0, i * 0.65)))
        pos = s.tick(f, pos, pos, 0.0)
    assert s.used_mm <= 0.1 and s.recoveries == 1 and s.phase == "FAULT_HOLD"
    assert not s.integral


def test_curve_and_weight(clock, monkeypatch):
    with pytest.raises(ValueError):
        ForceCalibrationCurve(points=[[0, 0], [10, 1], [10, 2]])
    curve = ForceCalibrationCurve(points=[[0, 0], [400, 1], [900, 2]])
    assert curve.adc_to_newtons(650) == 1.5
    assert curve.newtons_to_adc(1.5) == 650 and curve.newtons_to_adc(3) is None
    j = np.array([0, 0.3, 0.1, 0, 0, 0])
    for bad in (-1, 0, 0.1, 25.01):
        assert not estimate_weight_from_torque_delta(j * bad, j).valid
    assert not estimate_weight_from_torque_delta(j, np.zeros(6)).valid
    assert not estimate_weight_from_torque_delta(j + [0, 0, 0, 1, 0, 0], j).valid
    good = estimate_weight_from_torque_delta(j * 3, j)
    assert good.valid and good.estimated_weight_n == pytest.approx(3)
    s = session(gravity=True)
    hold(s, clock)
    monkeypatch.setattr(v13, "CURVE", None)
    assert not s.apply_gravity_feedforward(good) and s.ff == 0
    monkeypatch.setattr(v13, "CURVE", curve)
    assert not s.apply_gravity_feedforward(good) and s.phase == "FAULT_HOLD"


def test_estimator_rejects_moving_baseline():
    est = L0GravityPayloadEstimator()
    est.push(NS(can_ok=True, q_act=np.zeros(6), dq_act=np.ones(6), tau_act=np.zeros(6)), time.monotonic())
    assert not est.window and not est.capture(None, None, True).valid


def test_prior_history_and_deadline(tmp_path, monkeypatch):
    path = tmp_path / "memory.json"
    path.write_text('[{"target_name":"cup","object_key":"cup"}]')
    store = GraspMemoryStore(path)
    assert store.find_best_match("cup").success
    old = store.record(
        GraspMemoryEntry(
            target_name="cup",
            success=False,
            buckling_detected=True,
            calibration_version=v13.VERSION,
            size_3d_m=[0.1] * 3,
        )
    )
    mapper = ForcePolicyMapper(v13=True)
    assert mapper.build_grasp_prior("cup", [0.1] * 3, enabled=False, memory=old).fragility == 5
    assert not mapper.build_grasp_prior("cup", [0.3] * 3, enabled=False, memory=old).buckling_history
    svc = VLMService()
    monkeypatch.delenv("REBOT_GRASP_CLOUD", raising=False)
    monkeypatch.setattr(svc, "health_local", lambda *a: time.sleep(0.2) or {})
    start = time.monotonic()
    assert svc.assess_physical_grasp("纸杯", timeout_s=0.02).fragility >= 4
    assert time.monotonic() - start < 0.15


@pytest.mark.parametrize("end", ["torque", "handover", "dynamic", "persistent_pressure"])
def test_runtime_session_lifecycle(tmp_path, monkeypatch, end):
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    rt = ReBotRTDaemon(
        load_profile(PROFILE),
        backend_override="mock",
        enable_keyboard_evdev=False,
        socket_path=tmp_path / "rt.sock",
        shm_prefix="test" + uuid4().hex,
    )
    rt.backend.connect()
    rt.shm_cmd = ShmCommandChannel(rt.robot_id, create=True, prefix="cmd" + uuid4().hex)
    rt.shm_tactile = ShmTactileChannel(rt.robot_id, create=True, prefix="tac" + uuid4().hex)
    try:
        rt.backend.q = np.array(rt.robot_cfg.home_joints_rad)
        rt.backend.gripper_deg = rt._gripper_cmd_deg = 100.0
        rt.enable_motors()
        rt.tactile_guard.require_verified = True
        dynamic = end == "dynamic"
        mode = ControlMode.VISUAL_SERVO if dynamic else ControlMode.TRAJ_TRACK
        lease = rt.acquire_lease("grasp_dynamic" if dynamic else "grasp_pick_close", mode)
        rt.shm_tactile.write(frame(1, 0))
        opts = dict(begin=True, lease_id=lease.lease_id, calibration_version=v13.VERSION)
        assert not rt.set_tactile_config(**dict(opts, lease_id="bad"))["ok"]
        if dynamic:
            assert rt.set_tactile_config(**opts)["error"] == "dynamic_auto_disabled"
            rt.robot_cfg.tactile_dynamic_auto = True
        begin = rt._handle_rpc(dict(op="set_tactile_config", options=opts))
        sid = begin["session_id"]
        assert not rt.set_tactile_config(session_id="old", manual_target_force_adc=500)["ok"]
        if end != "torque":

            def send(seq, opening=False):
                force = 200 + seq * 10 if seq < 10 else (550 if end == "persistent_pressure" else 405)
                rt.shm_tactile.write(frame(seq, force))
                rt.shm_cmd.write(
                    RTCommandPacket(
                        robot_id=rt.robot_id,
                        lease_id=lease.lease_id,
                        mode=mode,
                        q_des_rad=rt.backend.q.tolist(),
                        gripper_deg=rt.ee_adapter.open_deg if opening else 100.0,
                        armed=True,
                        tactile_guard_enabled=not opening,
                        tactile_force_tier="auto",
                        heartbeat_seq=seq,
                    )
                )
                rt._control_step(0.005)

            for seq in range(2, 42):
                send(seq)
                status = rt.get_tactile_guard_status()
                if status["settled"] or status["phase"] == "FAULT_HOLD":
                    break
                time.sleep(0.021)
            status = rt.get_tactile_guard_status()
            if end == "persistent_pressure":
                assert status["phase"] == "FAULT_HOLD" and status["last_block_reason"] == "relief_budget"
                assert not status["v13_held"]
                return
            assert status["settled"], str(status)
            if not dynamic:
                rt.release_lease(lease.lease_id)
                lease = rt.acquire_lease("grasp_pick_return", mode)
                send(43)
                assert rt.get_tactile_guard_status()["session_id"] == sid
                rt.release_lease(lease.lease_id)
                assert rt.set_tactile_config(session_id=sid, handover=True)["phase"] == "HANDOVER_WAIT"
                lease = rt.acquire_lease("force_handover_release", mode)
            send(44, opening=True)
            assert rt.get_tactile_guard_status()["session_id"] is None
            rt.release_lease(lease.lease_id)
            return
        for seq in [1, 2]:
            rt.shm_cmd.write(
                RTCommandPacket(
                    robot_id=rt.robot_id,
                    lease_id=lease.lease_id,
                    mode=ControlMode.TRAJ_TRACK,
                    q_des_rad=rt.backend.q.tolist(),
                    gripper_deg=0,
                    armed=True,
                    tactile_guard_enabled=True,
                    tactile_force_tier="auto",
                    heartbeat_seq=seq,
                )
            )
            rt.backend.gripper_torque_nm = 0 if seq == 1 else 6.0
            rt._control_step(0.005)
            if seq == 1:
                assert rt._gripper_cmd_deg < 100
        assert rt.get_tactile_guard_status()["phase"] == "FAULT_HOLD"
        rt.release_lease(lease.lease_id)
        rt.set_tactile_config(session_id=sid, cancel=True)
        assert not rt.get_tactile_guard_status()["session_id"]
        # A delayed/stale AUTO command must never silently become a legacy close.
        rt.backend.gripper_torque_nm = 0
        lease = rt.acquire_lease("grasp_pick_close", ControlMode.TRAJ_TRACK)
        before = rt._gripper_cmd_deg
        rt.shm_cmd.write(
            RTCommandPacket(
                robot_id=rt.robot_id,
                lease_id=lease.lease_id,
                mode=ControlMode.TRAJ_TRACK,
                q_des_rad=rt.backend.q.tolist(),
                gripper_deg=0,
                armed=True,
                tactile_guard_enabled=True,
                tactile_force_tier="auto",
                heartbeat_seq=3,
            )
        )
        rt._control_step(0.005)
        assert rt._gripper_cmd_deg >= before and rt._v13_last_block_reason == "missing_grasp_session"
        rt.release_lease(lease.lease_id)
    finally:
        rt.backend.disable(force=True)
        for ch in (rt.shm_cmd, rt.shm_tactile):
            ch.close()
            ch.unlink()
        rt.shm_cmd = rt.shm_tactile = None
        rt.stop()


def test_config_and_old_aliases(tmp_path):
    store = VisionGraspConfigStore(tmp_path / "prefs.json")
    assert store.update({"force_tier": "L3_gentle"})["force_tier"] == "L3_soft"
    assert (
        store.update({"force_tier": "auto", "stepless_target_force_adc": 450})["stepless_target_force_adc"]
        == 450
    )
    assert VisionGraspConfigStore(store.config_path).snapshot()["stepless_target_force_adc"] is None
    assert store.consume_stepless_target() == 450
    assert store.consume_stepless_target() is None


def test_gateway_offline_and_reject_stale_session(tmp_path, monkeypatch):
    from rebot_gateway import ReBotGatewayContext, create_gateway_app
    from fastapi.testclient import TestClient

    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    ctx = ReBotGatewayContext(
        PROFILE,
        backend="mock",
        embedded=True,
        mock_sensors=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        datasets_root=tmp_path / "ds",
        rl_checkpoints_root=tmp_path / "rl",
        generated_plugins_dir=tmp_path / "plugins",
        shm_prefix="test" + uuid4().hex[:8],
        socket_path=tmp_path / "rt.sock",
        persist_profile_changes=False,
    )
    ctx.vision_grasp_config = VisionGraspConfigStore(tmp_path / "cfg.json")
    ctx.start()
    try:
        with TestClient(create_gateway_app(ctx)) as api:
            wizard = "/api/calibration/tactile_wizard/"
            assert api.post(wizard + "start", json={}).is_success
            assert api.post(wizard + "skip", json={"step": 4}).status_code == 409
            assert api.post(wizard + "save", json={}).status_code == 409
            url = "/api/tactile/config"
            assert (
                api.post(url, json={"force_tier": "L2_soft"}).json()["config"]["force_tier"] == "L2_fragile"
            )
            assert api.post(url, json={"force_tier": "auto", "stepless_target_force_adc": 501}).is_success
            assert (
                api.post(url, json={"stepless_target_force_adc": None}).json()["config"][
                    "stepless_target_force_adc"
                ]
                is None
            )
            assert (
                api.post(url, json={"session_id": "old", "stepless_target_force_adc": 400}).status_code == 409
            )
            assert api.post(url, json={"force_tier": "L7"}).status_code == 422
            assert api.post(url, json={"gravity_feedforward_enabled": True}).status_code == 409
            assert api.post(url, json={"stepless_target_force_adc": 12501}).status_code == 422
            assert api.get("/api/tactile/memory").json() == {"items": []}
            assert api.get("/api/state").json()["tactile_guard"]["config"]["force_tier"] == "auto"
            with api.websocket_connect("/ws/telemetry") as ws:
                packet = ws.receive_json()
                assert "tactile_guard" in packet.get("state", packet)
    finally:
        ctx.stop()


def test_calibration_rollback_and_version(tmp_path, monkeypatch):
    import yaml
    from rebot_calib_plugins.tactile_calib import activate_force_curve

    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    profile = load_profile(PROFILE)
    rid = profile.primary_robot().robot_id
    folder = tmp_path / "calibrations" / rid
    folder.mkdir(parents=True)
    latest = folder / "tactile_l1_l6_latest.yaml"
    latest.write_text(yaml.safe_dump(dict(serials=list(v13.SERIALS), gains=list(v13.GAINS))))
    orig = latest.read_bytes()
    sd = NS(_calibration_lock=threading.Lock(), _verified_pair=True, _pair_epoch=2)
    version = v13.VERSION
    bridge = NS(
        mock_sensors=False,
        sensor_daemon=sd,
        read_tactile=lambda: frame(1, 0),
        get_safety_status=lambda: NS(motors_enabled=False),
        get_tactile_guard_status=lambda: dict(calibration_version=version),
        reload_tactile_calibration=lambda ver: dict(calibration_version=version),
    )
    ctx = NS(bridge=bridge, profile=profile)
    curve = {"points": [[0, 0], [500, 1], [1200, 2]]}
    with pytest.raises(RuntimeError):
        activate_force_curve(ctx, curve)
    assert latest.read_bytes() == orig and v13.VERSION == version and sd._verified_pair
    assert not (folder / "tactile_v13_calib.json").exists()
    bridge.reload_tactile_calibration = lambda ver: dict(calibration_version=ver)
    prev, path = v13.REPORT, v13.ACTIVE_CALIB_PATH
    try:
        activate_force_curve(ctx, curve)
        assert (
            v13.VERSION != version
            and yaml.safe_load(latest.read_text())["calibration_version"] == v13.VERSION
        )
        assert v13.adc_to_newtons(500) == 1
    finally:
        v13._apply_report(prev, path)


def test_local_and_cloud_prior(monkeypatch):
    import io

    calls = []

    def respond(req, timeout):
        calls.append(req.full_url)
        if "localhost" in req.full_url:
            raise OSError("offline")
        msg = json.dumps(dict(firmness=0.98, fragility=1, friction_mu=0.6))
        return io.BytesIO(json.dumps(dict(choices=[dict(message=dict(content=msg))])).encode())

    svc = VLMService("http://localhost:8000/v1")
    monkeypatch.setattr(svc, "health_local", lambda *args: dict(models=["local"]))
    monkeypatch.setenv("REBOT_GRASP_CLOUD", "1")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test_placeholder")
    monkeypatch.setattr("rebot_core.vlm_service.urllib.request.urlopen", respond)
    prior = svc.assess_physical_grasp("纸杯")
    assert prior.source == "dashscope" and prior.fragility >= 4 and len(calls) == 2
    assert session(prior=prior.model_dump()).tier == "L2_fragile"


def test_dynamic_gate_and_manual_limits(clock):
    s = SteplessSession("id", "L6_firm", 0, 273.7, dynamic=True, enhanced=True, gravity=True)
    assert s.tier == "L4_standard" and not s.gravity
    hold(s, clock)
    s.set_manual(12500)
    assert s.desired <= s.target_cap and s.status()["last_block_reason"] == "manual_limited"
    s.set_manual(None)
    assert s.desired == s.base
    with pytest.raises(ValueError):
        s.set_manual(float("nan"))


def test_gravity_static_windows_do_not_call_actuator_filter(monkeypatch):
    now = [5.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    j = np.eye(6)
    dyn = NS(
        eval_calibrated_static_gravity=lambda q, c: q * 10, fk_and_jacobian=lambda q: (q[:3], np.eye(3), j)
    )
    est = L0GravityPayloadEstimator()
    for i in (0, 1):
        q = np.array([0, 0, 0.02 * i, 0, 0, 0])
        now[0] += 1.0
        for k in range(16):
            est.push(
                NS(can_ok=True, q_act=q, dq_act=np.zeros(6), tau_act=q * 10 + j[2] * 2 * i),
                now[0] - 0.005 * (15 - k),
            )
        result = est.capture(dyn, None, baseline=i == 0)
    assert result.valid and result.estimated_weight_n == pytest.approx(2.0)
