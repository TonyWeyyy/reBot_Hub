"""Offline regression tests for the 2026-12-22 Stage-2 dynamic SDP permanent fixes."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pinocchio as pin
import pytest
import yaml

from rebot_calib_plugins.dynamic_preview import excitation_quality, replay as replay_dynamic
from rebot_calib_plugins.plugin_entry import _build_pinocchio_model
from rebot_calib_plugins.two_stage_sysid import (
    export_param_id_npz,
    generate_fourier_excitation_trajectories,
    run_two_stage_dynamic_identification,
)
from rebot_contracts import (
    ControlMode,
    JointState,
    ShmCommandChannel,
    ShmStateChannel,
    get_hub_root,
    load_profile,
    resolve_asset_path,
)
from rebot_contracts import shm as shm_mod
from rebot_contracts.workspace import RightWall
from rebot_core import dynamic_streamer
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_rt_daemon.dynamic_tracking import MAX_REFERENCE_GAP
from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel


def _make_mock_ctx(tmp_path: Path, *, persist: bool = True) -> ReBotGatewayContext:
    src = get_hub_root() / "configs" / "profiles" / "b601_rs_workstation.yaml"
    prof_path = tmp_path / "workstation_test.yaml"
    prof_path.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        prof_path,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        datasets_root=tmp_path / "datasets",
        rl_checkpoints_root=tmp_path / "rl",
        generated_plugins_dir=tmp_path / "gen_plugins",
        shm_prefix=f"t_s2h_{tag}",
        socket_path=tmp_path / f"rt_s2h_{tag}.sock",
        persist_profile_changes=persist,
    )
    ctx.llm_router.keys_file = tmp_path / "llm_keys.json"
    return ctx


def test_dynamic_streamer_shm_layout_parity() -> None:
    assert dynamic_streamer._SEQLOCK_FMT == shm_mod._SEQLOCK_FMT
    assert dynamic_streamer._SEQLOCK_SIZE == shm_mod._SEQLOCK_SIZE
    assert dynamic_streamer._STATE_PAYLOAD_FMT == shm_mod._STATE_PAYLOAD_FMT
    assert dynamic_streamer._STATE_TOTAL_SIZE == shm_mod._STATE_TOTAL_SIZE
    assert dynamic_streamer._CMD_PAYLOAD_FMT == shm_mod._CMD_PAYLOAD_FMT
    assert dynamic_streamer._CMD_TOTAL_SIZE == shm_mod._CMD_TOTAL_SIZE


def test_isolated_dynamic_streamer_under_parent_gc_stress_and_cancel(tmp_path: Path) -> None:
    tag = uuid.uuid4().hex[:8]
    prefix = f"t_str_{tag}"
    robot_id = "b601_rs_primary"
    shm_state = ShmStateChannel(robot_id, create=True, prefix=f"{prefix}_state")
    shm_cmd = ShmCommandChannel(robot_id, create=True, prefix=f"{prefix}_cmd")
    streamer_script = str(Path(dynamic_streamer.__file__).resolve())

    # Run the mock 200 Hz RT SHM consumer in its own lightweight subprocess (mirroring real
    # split-process .envs/rt) so parent GC stress hammers ONLY the Hub process!
    mock_rt_code = f"""
import json, select, struct, sys, time
from multiprocessing import resource_tracker, shared_memory

prefix = {prefix!r}
robot_id = {robot_id!r}
s_shm = shared_memory.SharedMemory(name=f"{{prefix}}_state_{{robot_id}}", create=False)
c_shm = shared_memory.SharedMemory(name=f"{{prefix}}_cmd_{{robot_id}}", create=False)
for _s in (s_shm, c_shm):
    try:
        resource_tracker.unregister(_s._name, "shared_memory")
    except Exception:
        pass
s_buf, c_buf = s_shm.buf, c_shm.buf
hdr = struct.Struct("<QqQ")
u64 = struct.Struct("<Q")
st_p = struct.Struct("<59d4iq")
cm_p = struct.Struct("<31d7i32s24s")
q_cur = [0.0]*6
seq = 0
last_hb = -1
unique_hbs = 0
hb_ts_ms = []
max_age_ms = 0.0
stdin_fd = sys.stdin.fileno()
mode_traj = {int(ControlMode.TRAJ_TRACK)}

while True:
    r, _, _ = select.select([stdin_fd], [], [], 0.0)
    if r:
        break
    v1 = u64.unpack_from(c_buf, 0)[0]
    now_ns = time.monotonic_ns()
    if v1 and not (v1 & 1):
        _, ts_ns, _ = hdr.unpack_from(c_buf, 0)
        raw = bytes(c_buf[24:356])
        v2 = u64.unpack_from(c_buf, 0)[0]
        if v1 == v2:
            vals = cm_p.unpack(raw)
            lid = vals[38].rstrip(b"\\x00").decode("utf-8", "ignore")
            # Zero-exclusion measurement: track age on every tick until lease clears.
            if lid == "L_STR_TEST":
                hb = vals[36]
                if hb != last_hb:
                    last_hb = hb
                    unique_hbs += 1
                    hb_ts_ms.append(ts_ns * 1e-6)
                age_ms = (now_ns - ts_ns) * 1e-6
                if age_ms > max_age_ms:
                    max_age_ms = age_ms
                q_cur = list(vals[0:6])
    seq += 1
    payload = st_p.pack(
        *q_cur, *q_cur, 0.0,0.0,0.0,0.0,0.0,0.0, 0.1,0.2,0.3,0.0,0.0,0.0,
        0.0,0.0,0.0,0.0,0.0,0.0, 25.0,25.0,25.0,25.0,25.0,25.0,25.0,
        0.0,0.0,0.0, 1.0,0.0,0.0,0.0, 0.0,0.0,1.0,
        0.0,0.0,0.0,0.0,0.0,0.0, 0.0,0.0,0.0,0.0,0.0,0.0,
        mode_traj, 1, 0, 0, 12345
    )
    sv = u64.unpack_from(s_buf, 0)[0]
    if sv & 1:
        sv += 1
    u64.pack_into(s_buf, 0, sv + 1)
    hdr.pack_into(s_buf, 0, sv + 1, now_ns, seq)
    s_buf[24:520] = payload
    u64.pack_into(s_buf, 0, sv + 2)
    time.sleep(0.005)

max_hb_gap_ms = max((hb_ts_ms[i] - hb_ts_ms[i - 1] for i in range(1, len(hb_ts_ms))), default=0.0)
sys.stdout.write(json.dumps({{"max_age_seen_ms": round(max_age_ms, 3), "max_hb_gap_ms": round(max_hb_gap_ms, 3), "unique_hb_count": unique_hbs}}) + "\\n")
sys.stdout.flush()
c_shm.close()
s_shm.close()
"""
    rt_proc = subprocess.Popen(
        [sys.executable, "-c", mock_rt_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        # Wait for first fresh state frame written by mock RT subprocess
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and shm_state.read() is None:
            time.sleep(0.01)
        assert shm_state.read() is not None

        # 60 waypoints @ 20 ms = 1.2 s smooth motion well below 0.5 rad/s
        u = np.linspace(0.0, 1.0, 60)[:, None]
        wps = np.zeros((60, 6), dtype=np.float64)
        wps[:, 0] = (0.12 * (10 * u**3 - 15 * u**4 + 6 * u**5)).reshape(-1)
        wp_path = tmp_path / "wps.npy"
        rec_path = tmp_path / "rec.npz"
        np.save(wp_path, wps, allow_pickle=False)

        proc = subprocess.Popen(
            [sys.executable, streamer_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps({
            "robot_id": robot_id,
            "shm_prefix": prefix,
            "waypoints_path": str(wp_path),
            "gripper_deg": 285.2,
            "mode": int(ControlMode.TRAJ_TRACK),
            "max_speed_rad_s": 0.5,
            "dt_s": 0.02,
            "send_vel_ff": True,
            "wait_for_arrival": True,
            "arrival_tol_rad": 0.04,
            "require_arrival": True,
            "check_gripper_arrival": False,
            "is_real": True,
            "record_path": str(rec_path),
            "hold_until_released": True,
        }) + "\n")
        proc.stdin.flush()
        ready = json.loads(proc.stdout.readline())
        assert ready.get("ready") is True

        proc.stdin.write(json.dumps({
            "lease_id": "L_STR_TEST",
            "start_hb_seq": 100,
            "expected_safety_epoch": 12345,
        }) + "\n")
        proc.stdin.flush()

        # Deliberately hammer the parent Hub process with GC + allocations during 50 Hz streaming
        # AND wait for the two-phase "holding" handshake before simulating a 120 ms slow lease release.
        import select as _sel
        holding_msg = None
        while proc.poll() is None:
            _ = [bytearray(200_000) for _ in range(8)]
            gc.collect()
            r_ready, _, _ = _sel.select([proc.stdout], [], [], 0.015)
            if r_ready:
                line = proc.stdout.readline().strip()
                if line:
                    parsed = json.loads(line)
                    if parsed.get("holding"):
                        holding_msg = parsed
                        break

        assert holding_msg is not None and holding_msg.get("holding") is True
        # Simulate a slow 120 ms RPC lease release while subprocess MUST keep 50 Hz hold packets fresh!
        time.sleep(0.12)
        from rebot_contracts import RTCommandPacket
        shm_cmd.write(RTCommandPacket(
            robot_id=robot_id,
            lease_id="",
            mode=ControlMode.TRAJ_TRACK,
            heartbeat_seq=int(holding_msg["last_hb_seq"]) + 100,
            monotonic_ns=time.monotonic_ns(),
        ))
        proc.stdin.write("R\n")
        proc.stdin.flush()

        rest_lines = [ln for ln in proc.stdout.read().strip().splitlines() if ln]
        out = json.loads(rest_lines[-1])
        assert out["ok"] is True, out
        assert out["steps"] == 60
        assert out["arrived"] is True
        assert out["send_gap_max_ms"] < 30.0, out
        assert out["recorded_samples"] >= 30
        assert rec_path.exists()
        with np.load(rec_path) as data:
            assert data["q"].shape[1] == 6
            assert len(data["time"]) == out["recorded_samples"]

        # Verify instant fail-safe exit on parent EOF during streaming
        # Start from where proc1 finished (0.12 rad) so dynamic_start_mismatch passes.
        wp2_path = tmp_path / "wps2.npy"
        np.save(wp2_path, np.ascontiguousarray(wps[::-1]), allow_pickle=False)
        proc2 = subprocess.Popen(
            [sys.executable, streamer_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert proc2.stdin is not None and proc2.stdout is not None
        proc2.stdin.write(json.dumps({
            "robot_id": robot_id,
            "shm_prefix": prefix,
            "waypoints_path": str(wp2_path),
            "gripper_deg": 285.2,
            "mode": int(ControlMode.TRAJ_TRACK),
            "max_speed_rad_s": 0.5,
            "dt_s": 0.02,
            "send_vel_ff": True,
            "wait_for_arrival": True,
            "is_real": True,
            "record_path": "",
        }) + "\n")
        proc2.stdin.flush()
        assert json.loads(proc2.stdout.readline()).get("ready") is True
        proc2.stdin.write(json.dumps({
            "lease_id": "L_STR_TEST_2",
            "start_hb_seq": 500,
            "expected_safety_epoch": 12345,
        }) + "\n")
        proc2.stdin.flush()
        time.sleep(0.08)
        t_close = time.monotonic()
        proc2.stdin.close()
        res2 = json.loads(proc2.stdout.read().strip().splitlines()[-1])
        assert proc2.wait(timeout=1.0) == 0
        assert time.monotonic() - t_close < 0.5
        assert res2["ok"] is False and res2["error"] == "cancelled"

        assert rt_proc.stdin is not None and rt_proc.stdout is not None
        rt_proc.stdin.write("stop\n")
        rt_proc.stdin.flush()
        rt_stats = json.loads(rt_proc.stdout.readline())
        assert rt_proc.wait(timeout=2.0) == 0
        assert rt_stats["unique_hb_count"] >= 58, rt_stats
        assert rt_stats["max_hb_gap_ms"] < 30.0, rt_stats
        assert rt_stats["max_age_seen_ms"] < 45.0, rt_stats
    finally:
        if rt_proc.poll() is None:
            rt_proc.terminate()
            rt_proc.wait(timeout=2.0)
        shm_cmd.close()
        shm_cmd.unlink()
        shm_state.close()
        shm_state.unlink()


def test_right_wall_cache_fast_and_j2_headroom_selection(tmp_path: Path) -> None:
    ctx = _make_mock_ctx(tmp_path, persist=False)
    ctx.start()
    try:
        # Warm cache
        st1 = ctx.get_dynamics_status()
        assert st1["ok"] is True
        t0 = time.perf_counter()
        st2 = ctx.get_dynamics_status()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert st2["ok"] is True
        assert elapsed_ms < 50.0, f"cached get_dynamics_status took {elapsed_ms:.1f} ms"
    finally:
        ctx.stop()

    # Check multi-seed 1.0x excitation headroom on workstation profile
    prof = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    robot = prof.primary_robot()
    wall = RightWall.from_robot(robot)
    wall.margin, wall.delay, wall.decel = 0.04, 0.05, 2.8
    dyn = _build_pinocchio_model(robot)
    chosen = None
    for seed in (42, 43, 44, 45, 46):
        cand = generate_fourier_excitation_trajectories(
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
            max_vel=1.0,
            max_acc=3.5,
            amp_scale=0.85,
            seg_period_s=6.0,
            commissioning=True,
            seed=seed,
        )
        q_info = excitation_quality(dyn, cand["train"], 2.5, 80, 0.05)
        assert "min_qdd_rad_s2" in q_info
        if q_info["sufficient"] and not q_info["issues"] and q_info["min_qdd_rad_s2"] >= 1.05 and q_info["cond_norm"] <= 680.0:
            replay_dynamic(dyn, robot, wall, cand["train"]["q"], 1.0, jitter=True)
            replay_dynamic(dyn, robot, wall, cand["val"]["q"], 1.0, jitter=True)
            chosen = (seed, q_info)
            break
    assert chosen is not None, "Expected at least one seed with min_qdd >= 1.05 and cond <= 680"


def test_calibrated_legacy_gravity_lock_and_stage2_export(tmp_path: Path) -> None:
    prof = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    robot = prof.primary_robot()
    dyn = _build_pinocchio_model(robot)
    q_test = np.array([0.0, 0.58, 0.68, 0.35, 0.0, 0.0], dtype=np.float64)

    # Workstation profile carries legacy base_delta_v1 (gravity_static_delta + scale/bias)
    g_cal = dyn.eval_calibrated_static_gravity(q_test, robot.mit_v15)
    assert g_cal is not None
    assert g_cal[0] == 0.0
    assert float(np.max(np.abs(g_cal - dyn.gravity(q_test)))) > 0.01

    # Nominal uncalibrated legacy profile MUST still return None
    nom_cfg = robot.mit_v15.model_copy(deep=True)
    nom_cfg.gravity_model_mode = "legacy"
    nom_cfg.gravity_static_delta = []
    nom_cfg.gravity_static_delta_hash = ""
    nom_cfg.gravity_payload_delta_inertial = [0.0] * 4
    nom_cfg.gravity_ff_bias_nm = [0.0] * 6
    nom_cfg.gravity_ff_scale = [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    assert dyn.eval_calibrated_static_gravity(q_test, nom_cfg) is None

    # Verify two-stage dynamic SDP + export works cleanly with eval_fn gravity lock
    bundle = generate_fourier_excitation_trajectories(
        dyn,
        mjcf_path=resolve_asset_path(robot.assets.mjcf),
        safety_cfg=robot.safety_shield,
        q_home=np.asarray(robot.home_joints_rad[:6], dtype=np.float64),
        n_train_segments=3,
        n_val_segments=1,
        sample_dt=0.02,
        max_vel=1.0,
        max_acc=3.2,
        seg_period_s=4.0,
    )
    arm6 = dyn.arm6_model_copy()
    d6 = arm6.createData()

    def _sim(tr):
        t = np.asarray(tr["time"], dtype=np.float64)
        q = np.asarray(tr["q"], dtype=np.float64)
        qd = np.asarray(tr["qd"], dtype=np.float64)
        qdd = np.asarray(tr["qdd"], dtype=np.float64)
        tau = np.zeros_like(q)
        for k in range(len(t)):
            g_dyn = pin.computeGeneralizedGravity(arm6, d6, q[k])
            gc_k = dyn.eval_calibrated_static_gravity(q[k], robot.mit_v15)
            tau[k] = pin.rnea(arm6, d6, q[k], qd[k], qdd[k]) - g_dyn + gc_k + 0.05 * qd[k] + 0.2 * np.tanh(qd[k] / 0.05)
        return {"time": t, "q": q, "dq": qd, "tau": tau}

    sg_ctx = {"mode": "legacy_calibrated", "eval_fn": lambda qr: dyn.eval_calibrated_static_gravity(qr, robot.mit_v15)}
    res = run_two_stage_dynamic_identification(
        arm6, _sim(bundle["train"]), _sim(bundle["val"]), sg_ctx, filter_cutoff_hz=2.5, trim_edges=25
    )
    assert res["two_stage"] is True
    assert res["spd_info"]["all_spd"] is True
    assert float(res["val_metrics"]["overall"]["r2"]) > 0.99
    exp = export_param_id_npz(
        tmp_path / "exp_cal",
        robot_id=robot.robot_id,
        compiled_hash=str(robot.assets.compiled_hash or ""),
        urdf_path=str(robot.assets.urdf),
        static_result=sg_ctx,
        dynamic_result=res,
    )
    assert "static_npz_path" not in exp
    assert Path(exp["dynamic_npz_path"]).exists()


def test_stage2_candidate_promote_api_and_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    ctx = _make_mock_ctx(tmp_path, persist=True)
    robot = ctx.profile.primary_robot()
    robot.calibration_status.gravity_stale = False
    robot.mit_v15.dynamics_identified_enable = False
    robot.mit_v15.dynamics_pi_phys = []
    robot.mit_v15.traj_dyn_ff_enable = False
    dyn = _build_pinocchio_model(robot)
    pi_valid = dyn.arm6_nominal_inertial_params().tolist()
    asset_hash = str(robot.assets.compiled_hash or "")

    cand_dir = tmp_path / "calibrations" / f"{robot.robot_id}_candidate"
    cand_dir.mkdir(parents=True, exist_ok=True)
    cand_path = cand_dir / "dynamics_sdp_latest.yaml"
    payload = {
        "robot_id": robot.robot_id,
        "timestamp_utc": "20261222T090000Z",
        "accepted": True,
        "two_stage": True,
        "gravity_lock_mode": "legacy_calibrated",
        "compiled_hash": asset_hash,
        "coulomb_v0": 0.05,
        "data_sufficiency": {"cond_norm": 420.5, "rank": 48, "n_params": 48},
        "spd_info": {"all_spd": True, "n_spd": 60, "n_poses": 60},
        "val_metrics": {"overall": {"rmse_nm": 0.1234, "r2": 0.9456}},
        "fc_nm": [0.2, 0.15, 0.18, 0.08, 0.07, 0.06],
        "fv_nms_rad": [0.05, 0.04, 0.05, 0.02, 0.02, 0.015],
        "pi_phys": pi_valid,
    }
    cand_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    app = create_gateway_app(ctx, manage_lifecycle=False)
    ctx.start()
    try:
        origin = "http://127.0.0.1:8080"
        with TestClient(app, base_url=origin, client=("127.0.0.1", 32000), headers={"origin": origin}) as http:
            st = http.get("/api/calibration/dynamics/status").json()
            assert st["candidate"]["ready"] is True
            assert st["candidate"]["already_applied"] is False
            assert st["recommended_step"] == 4

            # Promote succeeds, activates pi_phys, keeps gravity_stale=False and traj_dyn_ff=False
            r_ok = http.post("/api/calibration/dynamics/promote_candidate", json={"enable_traj_dyn_ff": False, "persist": True})
            assert r_ok.status_code == 200, r_ok.text
            j_ok = r_ok.json()
            assert j_ok["applied_to_rt"] is True
            assert j_ok["profile_persisted"] is True
            assert j_ok["pi_phys_active"] is True
            assert j_ok["traj_dyn_ff_enable"] is False
            assert j_ok["gravity_stale"] is False
            assert j_ok["candidate"]["already_applied"] is True
            assert (tmp_path / "calibrations" / robot.robot_id / "dynamics_sdp_latest.yaml").exists()

            # Reject mismatched compiled_hash
            bad_hash = dict(payload, compiled_hash="deadbeef0000")
            cand_path.write_text(yaml.safe_dump(bad_hash, sort_keys=False), encoding="utf-8")
            r_bad_hash = http.post("/api/calibration/dynamics/promote_candidate", json={})
            assert r_bad_hash.status_code == 400

            # Reject non-SPD pi_phys
            bad_pi = list(pi_valid)
            bad_pi[0] = -1.0  # negative mass fails 4x4 pseudo-inertia SPD
            bad_spd = dict(payload, pi_phys=bad_pi)
            cand_path.write_text(yaml.safe_dump(bad_spd, sort_keys=False), encoding="utf-8")
            r_bad_spd = http.post("/api/calibration/dynamics/promote_candidate", json={})
            assert r_bad_spd.status_code == 400
    finally:
        ctx.stop()


def test_failed_half_speed_preserves_phase_metadata(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from rebot_calib_plugins.plugin_entry import _run_dynamic_sdp_sysid_plugin
    from rebot_contracts import ExecutionMode

    ctx = _make_mock_ctx(tmp_path, persist=False)
    plugin_ctx = SimpleNamespace(
        profile=ctx.profile,
        belief=ctx.belief,
        bridge=ctx.bridge,
        execution_mode=ExecutionMode.REAL_AUTO,
        cancel_event=threading.Event(),
        log_fn=lambda *a, **k: None,
        persist_profile=lambda: False,
    )
    # Invalid speed_scale on half_speed_test must still report phase='half_speed_test'
    res = _run_dynamic_sdp_sysid_plugin(plugin_ctx, {"phase": "half_speed_test", "speed_scale": 1.0})
    assert res.ok is False
    assert res.data.get("phase") == "half_speed_test"


def test_bridge_isolated_streamer_teardown_zero_gap_large_recording(tmp_path: Path) -> None:
    """End-to-end HubRuntimeBridge._stream_dynamic_isolated zero-gap teardown & cancel test."""
    from types import SimpleNamespace
    from rebot_contracts import LeaseInfo, SafetyStatus
    from rebot_core.belief_store import BeliefStore
    from rebot_core.runtime_bridge import HubRuntimeBridge

    tag = uuid.uuid4().hex[:8]
    prefix = f"t_brg_{tag}"
    robot_id = "b601_rs_primary"
    shm_state = ShmStateChannel(robot_id, create=True, prefix=f"{prefix}_state")
    shm_cmd = ShmCommandChannel(robot_id, create=True, prefix=f"{prefix}_cmd")
    control_shm = ShmCommandChannel(f"{robot_id}_ctl", create=True, prefix=f"{prefix}_ctl")

    prof = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    prof_q_home = np.asarray(prof.primary_robot().home_joints_rad[:6], dtype=np.float64)
    q_init_list = prof_q_home.tolist()

    # Mock 200 Hz RT SHM consumer subprocess that tracks max reference age across 100%
    # of active lease ticks (including the full 100 ms slow release_lease handoff!).
    mock_rt_code = f"""
import json, select, struct, sys, time
from multiprocessing import resource_tracker, shared_memory

prefix = {prefix!r}
robot_id = {robot_id!r}
s_shm = shared_memory.SharedMemory(name=f"{{prefix}}_state_{{robot_id}}", create=False)
c_shm = shared_memory.SharedMemory(name=f"{{prefix}}_cmd_{{robot_id}}", create=False)
ctl_shm = shared_memory.SharedMemory(name=f"{{prefix}}_ctl_{{robot_id}}_ctl", create=False)
for _s in (s_shm, c_shm, ctl_shm):
    try:
        resource_tracker.unregister(_s._name, "shared_memory")
    except Exception:
        pass
s_buf, c_buf, ctl_buf = s_shm.buf, c_shm.buf, ctl_shm.buf
hdr = struct.Struct("<QqQ")
u64 = struct.Struct("<Q")
st_p = struct.Struct("<59d4iq")
cm_p = struct.Struct("<31d7i32s24s")
q_cur = {q_init_list!r}
seq = 0
max_age_ms = 0.0
active_ticks = 0
mode_traj = {int(ControlMode.TRAJ_TRACK)}
mode_hold = {int(ControlMode.HOLD_GRAVITY)}
stdin_fd = sys.stdin.fileno()

while True:
    r, _, _ = select.select([stdin_fd], [], [], 0.0)
    if r:
        break
    # Control channel encodes (armed=active_mode, lease_id=active_lease_id)
    cv1 = u64.unpack_from(ctl_buf, 0)[0]
    active_mode = mode_hold
    active_lid = ""
    if cv1 and not (cv1 & 1):
        craw = bytes(ctl_buf[24:356])
        cv2 = u64.unpack_from(ctl_buf, 0)[0]
        if cv1 == cv2:
            cvals = cm_p.unpack(craw)
            active_mode = cvals[31]
            active_lid = cvals[38].rstrip(b"\\x00").decode("utf-8", "ignore")

    v1 = u64.unpack_from(c_buf, 0)[0]
    now_ns = time.monotonic_ns()
    if v1 and not (v1 & 1):
        _, ts_ns, _ = hdr.unpack_from(c_buf, 0)
        raw = bytes(c_buf[24:356])
        v2 = u64.unpack_from(c_buf, 0)[0]
        if v1 == v2:
            vals = cm_p.unpack(raw)
            lid = vals[38].rstrip(b"\\x00").decode("utf-8", "ignore")
            if active_mode == mode_traj and active_lid and lid == active_lid:
                q_cur = list(vals[0:6])
                age_ms = (now_ns - ts_ns) * 1e-6
                active_ticks += 1
                if age_ms > max_age_ms:
                    max_age_ms = age_ms
    seq += 1
    payload = st_p.pack(
        *q_cur, *q_cur, 0.0,0.0,0.0,0.0,0.0,0.0, 0.1,0.2,0.3,0.0,0.0,0.0,
        0.0,0.0,0.0,0.0,0.0,0.0, 25.0,25.0,25.0,25.0,25.0,25.0,25.0,
        0.0,0.0,0.0, 1.0,0.0,0.0,0.0, 0.0,0.0,1.0,
        0.0,0.0,0.0,0.0,0.0,0.0, 0.0,0.0,0.0,0.0,0.0,0.0,
        active_mode, 1, 0, 0, 777
    )
    sv = u64.unpack_from(s_buf, 0)[0]
    if sv & 1:
        sv += 1
    u64.pack_into(s_buf, 0, sv + 1)
    hdr.pack_into(s_buf, 0, sv + 1, now_ns, seq)
    s_buf[24:520] = payload
    u64.pack_into(s_buf, 0, sv + 2)
    time.sleep(0.005)

sys.stdout.write(json.dumps({{"max_age_seen_ms": round(max_age_ms, 3), "active_ticks": active_ticks}}) + "\\n")
sys.stdout.flush()
ctl_shm.close()
c_shm.close()
s_shm.close()
"""
    from rebot_contracts import RTCommandPacket

    def _set_ctl(mode: ControlMode, lease_id: str) -> None:
        control_shm.write(RTCommandPacket(
            robot_id=f"{robot_id}_ctl",
            lease_id=lease_id,
            mode=mode,
            heartbeat_seq=1,
            monotonic_ns=time.monotonic_ns(),
        ))

    rt_proc = subprocess.Popen(
        [sys.executable, "-c", mock_rt_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        _set_ctl(ControlMode.HOLD_GRAVITY, "")
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and shm_state.read() is None:
            time.sleep(0.01)
        assert shm_state.read() is not None

        prof = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
        bridge = HubRuntimeBridge(prof, BeliefStore(), backend="mujoco", mock_sensors=True, embedded=True, shm_prefix=prefix)
        bridge.rt_daemon = None
        bridge._shm_state = shm_state
        bridge._shm_cmd = shm_cmd

        lease_state = {"id": "", "released": 0}

        def _fake_acquire(holder, mode, *, auto_enable_in_sim=True, expected_safety_epoch=None):
            lid = f"L_{uuid.uuid4().hex[:8]}"
            lease_state["id"] = lid
            _set_ctl(mode, lid)
            return LeaseInfo(lease_id=lid, holder=holder, robot_id=robot_id, mode=mode)

        def _fake_release(lease_id=None):
            if lease_state["id"] and (lease_id is None or lease_id == lease_state["id"]):
                # Deliberately delay 100 ms before switching L0 to HOLD_GRAVITY!
                time.sleep(0.10)
                lease_state["id"] = ""
                lease_state["released"] += 1
                _set_ctl(ControlMode.HOLD_GRAVITY, "")
            return SafetyStatus(robot_id=robot_id, rt_connected=True, motors_enabled=True,
                                active_mode=ControlMode.HOLD_GRAVITY, safety_fault_epoch=777)

        bridge.acquire_motion_lease = _fake_acquire  # type: ignore[method-assign]
        bridge.release_motion_lease = _fake_release  # type: ignore[method-assign]
        bridge.get_safety_status = lambda: SafetyStatus(  # type: ignore[method-assign]
            robot_id=robot_id, rt_connected=True, motors_enabled=True,
            active_mode=ControlMode.TRAJ_TRACK if lease_state["id"] else ControlMode.HOLD_GRAVITY,
            safety_fault_epoch=777,
        )

        # Stream a 1.0 s trajectory starting from q_home (so RightWall check passes natively!)
        # and verify zero-gap hold during the 100 ms slow release_lease handoff.
        u = np.linspace(0.0, 1.0, 50)[:, None]
        wps = np.tile(prof_q_home, (50, 1))
        wps[:, 0] += (0.08 * (10 * u**3 - 15 * u**4 + 6 * u**5)).reshape(-1)
        rec_out: dict = {}
        res = bridge.stream_joint_trajectory(
            wps.tolist(),
            gripper_deg=285.2,
            holder="dynamic_sdp_sysid",
            mode=ControlMode.TRAJ_TRACK,
            max_speed_rad_s=0.5,
            dt_s=0.02,
            wait_for_arrival=True,
            require_arrival=True,
            arrival_tol_rad=0.04,
            check_gripper_arrival=False,
            send_vel_ff=True,
            expected_safety_epoch=777,
            record_out=rec_out,
        )
        assert res["ok"] is True, res
        assert res["arrived"] is True, res
        assert lease_state["id"] == ""
        assert lease_state["released"] == 1
        assert rec_out.get("source") == "isolated_shm_streamer"
        assert len(rec_out.get("time", [])) >= 20

        # Also test mid-stream cancel_event.set()
        cancel_ev = threading.Event()

        def _trigger_cancel() -> None:
            time.sleep(0.15)
            cancel_ev.set()

        cth = threading.Thread(target=_trigger_cancel, daemon=True)
        cth.start()
        res_c = bridge.stream_joint_trajectory(
            wps[::-1].tolist(),
            gripper_deg=285.2,
            holder="dynamic_sdp_sysid",
            mode=ControlMode.TRAJ_TRACK,
            max_speed_rad_s=0.5,
            dt_s=0.02,
            wait_for_arrival=True,
            require_arrival=True,
            check_gripper_arrival=False,
            cancel_event=cancel_ev,
            expected_safety_epoch=777,
            record_out={},
        )
        cth.join(timeout=1.0)
        assert res_c["ok"] is False and res_c["error"] == "cancelled", res_c
        assert lease_state["id"] == ""
        assert lease_state["released"] == 2

        assert rt_proc.stdin is not None and rt_proc.stdout is not None
        rt_proc.stdin.write("stop\n")
        rt_proc.stdin.flush()
        rt_stats = json.loads(rt_proc.stdout.readline())
        assert rt_proc.wait(timeout=2.0) == 0
        assert rt_stats["active_ticks"] >= 100, rt_stats
        assert rt_stats["max_age_seen_ms"] < 45.0, rt_stats
    finally:
        if rt_proc.poll() is None:
            rt_proc.terminate()
            rt_proc.wait(timeout=2.0)
        control_shm.close()
        control_shm.unlink()
        shm_cmd.close()
        shm_cmd.unlink()
        shm_state.close()
        shm_state.unlink()


def test_stage2_preflight_same_seed_and_error_card_actions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify preflight uses the same seed for 0.5x & 1.0x and skips replay on rejected low-headroom seeds."""
    from types import SimpleNamespace
    import rebot_calib_plugins.plugin_entry as pe
    from rebot_contracts import ExecutionMode, HybridTaskGraphSpec, SafetyStatus, TaskNodeSpec

    prof = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    robot = prof.primary_robot()
    replay_calls: list[tuple[float, int]] = []
    fake_q = np.zeros((10, 6), dtype=np.float64)

    def _fake_gen(dyn, **kw):
        seed = int(kw["seed"])
        scale = float(kw["max_vel"])
        return {
            "train": {"q": fake_q, "time": np.linspace(0, 1, 10), "qd": fake_q, "qdd": fake_q, "duration_s": 1.0},
            "val": {"q": fake_q, "time": np.linspace(0, 1, 10), "qd": fake_q, "qdd": fake_q, "duration_s": 1.0},
            "preflight_report": {
                "ok": True,
                "train_duration_s": 1.0,
                "val_duration_s": 1.0,
                "max_vel_rad_s": scale,
                "max_acc_rad_s2": 1.0,
                "min_margin_rad": 0.1,
                "self_collision_violations": 0,
                "_seed": seed,
            },
        }

    def _fake_qual(dyn, train, cutoff, trim, v0):
        # First two seeds (42, 43) have tight headroom; seed 44 passes headroom.
        calls = len([c for c in replay_calls])
        _fake_qual.n += 1  # type: ignore[attr-defined]
        if _fake_qual.n <= 2:  # type: ignore[attr-defined]
            return {"sufficient": True, "issues": [], "grade": "FAIR", "min_qdd_rad_s2": 0.85, "cond_norm": 450.0}
        return {"sufficient": True, "issues": [], "grade": "GOOD", "min_qdd_rad_s2": 1.30, "cond_norm": 580.0}

    _fake_qual.n = 0  # type: ignore[attr-defined]

    def _fake_replay(dyn, rob, wall, pts, cap, *, jitter=False):
        replay_calls.append((float(cap), int(jitter)))
        return {"min_stop_m": 0.12}

    monkeypatch.setattr(pe, "generate_fourier_excitation_trajectories", _fake_gen)
    monkeypatch.setattr(pe, "excitation_quality", _fake_qual)
    monkeypatch.setattr(pe, "replay_dynamic", _fake_replay)
    monkeypatch.setattr(pe, "tracking_config", lambda r: {"version": 1})

    fake_sf = SafetyStatus(robot_id=robot.robot_id, rt_connected=True, motors_enabled=True, safety_fault_epoch=1)
    fake_bridge = SimpleNamespace(
        backend_name="real",
        dynamic_preflight=None,
        read_joint_state=lambda: JointState(robot_id=robot.robot_id, motors_enabled=True, q_act_rad=[0.0] * 6),
        get_safety_status=lambda: fake_sf,
        get_calibration_runtime=lambda: {"ok": True, "dynamic_tracking": {"version": 1}},
    )
    fake_wall = SimpleNamespace(
        accepted=True,
        acceptance_reason="",
        signature="sig_test",
        margin=0.04,
        delay=0.05,
        decel=2.8,
        check_acceptance=lambda r: True,
        require_path=lambda q0, path: None,
    )
    monkeypatch.setattr(pe.RightWall, "from_robot", staticmethod(lambda r: fake_wall))

    pctx = SimpleNamespace(
        profile=prof,
        belief=SimpleNamespace(joint_state=JointState(robot_id=robot.robot_id)),
        bridge=fake_bridge,
        execution_mode=ExecutionMode.REAL_DRY_RUN,
        cancel_event=threading.Event(),
        log_fn=lambda *a, **k: None,
        persist_profile=lambda: False,
    )
    res = pe._run_dynamic_sdp_sysid_plugin(pctx, {"phase": "preflight"})
    assert res.ok is True
    assert res.data["preflight_report"]["selected_seed"] == 44
    assert res.data["preflight_report"]["half_speed"]["selected_seed"] == 44
    # Only 4 replays for full (seed 44) + 4 replays for half (seed 44) = 8 total (skipped 42 & 43!)
    assert len(replay_calls) == 8

    # Verify TaskGraphEngine ErrorReplanCard for calibration.dynamic_sdp_sysid only offers ["cancel"]
    ctx = _make_mock_ctx(tmp_path, persist=False)
    ctx.start()
    try:
        graph = HybridTaskGraphSpec(
            graph_id="test_dyn_err_card",
            robot_id=ctx.profile.primary_robot().robot_id,
            execution_mode=ExecutionMode.REAL_AUTO,
            nodes=[
                TaskNodeSpec(
                    id="dynamic_sdp_sysid",
                    kind="action",
                    plugin="calibration.dynamic_sdp_sysid",
                    params={"phase": "half_speed_test", "speed_scale": 1.0},
                )
            ],
        )
        snap = ctx.engine.run_sync(graph, timeout_s=10.0)
        assert snap["status"] == "failed"
        pc = snap.get("pending_card")
        assert pc is not None and pc.get("card_type") == "ErrorReplanCard", snap
        assert pc["actions"] == ["cancel"], pc
    finally:
        ctx.stop()
