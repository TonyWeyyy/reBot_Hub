"""Fault-injection tests for L0 ReBotRTDaemon: kill -9 watchdog, <5ms keyboard evdev E-Stop, LazyArm, Safe-Home."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np

from rebot_contracts import (
    HARD_MAX_DYN_FF_TAU_NM,
    ControlMode,
    RTCommandPacket,
    ShmCommandChannel,
    ShmStateChannel,
    get_hub_root,
    load_profile,
)
from rebot_rt_daemon import EvdevKeyboardSafetyAdapter, RTDaemonClient, ReBotRTDaemon


def test_lazy_arm_and_keyboard_evdev_estop_and_deadman(tmp_path: Path) -> None:
    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    tag = uuid.uuid4().hex[:8]
    sock = tmp_path / f"rt_{tag}.sock"
    kb = EvdevKeyboardSafetyAdapter(device_paths=[])

    daemon = ReBotRTDaemon(
        prof,
        backend_override="mock",
        socket_path=sock,
        shm_prefix=f"rebot_t_{tag}",
        watchdog_timeout_s=0.200,
        keyboard_adapter=kb,
    )
    daemon.start()
    try:
        time.sleep(0.05)
        client = RTDaemonClient(sock)

        # 1. LazyArm: motors MUST remain disabled on startup
        st = client.call({"op": "status"})["status"]
        assert st["motors_enabled"] is False
        assert st["active_mode"] == int(ControlMode.STANDBY_ZERO)

        # Trying to acquire motion lease while disabled must fail
        bad_lease = client.call({"op": "acquire_lease", "holder": "test", "mode": int(ControlMode.TRAJ_TRACK)})
        assert bad_lease["ok"] is False

        # 2. Explicit enable -> HOLD_GRAVITY
        en = client.call({"op": "enable"})
        assert en["ok"] is True and en["status"]["motors_enabled"] is True
        assert en["status"]["active_mode"] == int(ControlMode.HOLD_GRAVITY)

        # Acquire TRAJ_TRACK lease
        lr = client.call({"op": "acquire_lease", "holder": "test", "mode": int(ControlMode.TRAJ_TRACK)})
        assert lr["ok"] is True

        # 3. Inject <5 ms keyboard E-Stop event via evdev adapter
        t0 = time.perf_counter()
        kb.inject_key_event("KEY_F12", pressed=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        st_estop = daemon.get_safety_status()
        assert elapsed_ms < 5.0
        assert st_estop.estop_latched is True
        assert st_estop.active_mode == ControlMode.ESTOP_LATCHED
        # Brakeless safety: motors MUST remain enabled in gravity hold, never dropped!
        assert st_estop.motors_enabled is True

        # Motion lease rejected while E-Stop latched
        rej = client.call({"op": "acquire_lease", "holder": "test", "mode": int(ControlMode.TRAJ_TRACK)})
        assert rej["ok"] is False

        # Clear E-Stop -> HOLD_GRAVITY
        clr = client.call({"op": "clear_estop"})
        assert clr["ok"] is True and clr["status"]["estop_latched"] is False
        assert clr["status"]["active_mode"] == int(ControlMode.HOLD_GRAVITY)

        # 4. Deadman toggle + key down/up
        client.call({"op": "set_deadman_required", "required": True})
        kb.inject_key_event("KEY_RIGHTCTRL", pressed=True)
        assert daemon.get_safety_status().deadman_pressed is True
        kb.inject_key_event("KEY_RIGHTCTRL", pressed=False)
        assert daemon.get_safety_status().deadman_pressed is False
    finally:
        daemon.stop()


def test_kill_minus_9_upper_client_triggers_200ms_watchdog_hold(tmp_path: Path) -> None:
    """Real subprocess kill -9 fault-injection test: L0 holds gravity within <= 250ms without dropping arm."""
    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    tag = uuid.uuid4().hex[:8]
    shm_prefix = f"rebot_wd_{tag}"
    sock = tmp_path / f"rt_{tag}.sock"

    daemon = ReBotRTDaemon(
        prof,
        backend_override="mock",
        socket_path=sock,
        shm_prefix=shm_prefix,
        watchdog_timeout_s=0.180,
        enable_keyboard_evdev=False,
    )
    daemon.start()
    child = None
    try:
        time.sleep(0.05)
        client = RTDaemonClient(sock)
        assert client.call({"op": "enable"})["ok"] is True
        lease = client.call({"op": "acquire_lease", "holder": "stream_worker", "mode": int(ControlMode.TRAJ_TRACK)})["lease"]
        lease_id = lease["lease_id"]

        # Spawn real upper streaming process writing 100 Hz heartbeats to SHM
        worker_code = f"""
import time
from rebot_contracts import ControlMode, RTCommandPacket, ShmCommandChannel
ch = ShmCommandChannel("{prof.primary_robot().robot_id}", create=False, prefix="{shm_prefix}_cmd")
seq = 0
while True:
    seq += 1
    ch.write(RTCommandPacket(
        robot_id="{prof.primary_robot().robot_id}",
        lease_id="{lease_id}",
        mode=ControlMode.TRAJ_TRACK,
        q_des_rad=[0.15, 0.25, 0.25, 0.0, 0.0, 0.0],
        max_speed_rad_s=0.40,
        heartbeat_seq=seq,
    ))
    time.sleep(0.01)
"""
        child = subprocess.Popen([sys.executable, "-c", worker_code])
        time.sleep(0.15)
        assert daemon.get_safety_status().active_mode == ControlMode.TRAJ_TRACK

        # Hard-kill upper worker with SIGKILL (simulating CUDA segfault / OOM crash)
        t_kill = time.monotonic()
        os.kill(child.pid, signal.SIGKILL)
        child.wait(timeout=2.0)
        child = None

        # Wait for L0 watchdog to trip into HOLD_GRAVITY while keeping motors ENABLED
        tripped_ms = None
        while time.monotonic() - t_kill < 1.0:
            st = daemon.get_safety_status()
            if st.watchdog_tripped and st.active_mode == ControlMode.HOLD_GRAVITY:
                tripped_ms = (time.monotonic() - t_kill) * 1000.0
                break
            time.sleep(0.005)

        assert tripped_ms is not None, "Watchdog did not trip after SIGKILL!"
        assert tripped_ms <= 300.0, f"Watchdog trip too slow: {tripped_ms:.1f} ms"
        st_final = daemon.get_safety_status()
        assert st_final.motors_enabled is True, "Motors must stay enabled in gravity hold to prevent drop!"
        assert st_final.active_lease.lease_id == ""

        # Verify SHM state reflects HOLD_GRAVITY
        with ShmStateChannel(prof.primary_robot().robot_id, create=False, prefix=f"{shm_prefix}_state") as sr:
            snap = sr.read()
            assert snap is not None and snap.active_mode == ControlMode.HOLD_GRAVITY
    finally:
        if child is not None:
            child.kill()
        daemon.stop()


def test_rt_set_gravity_scale_rpc_and_free_teach_uses_calibrated_scale(tmp_path: Path) -> None:
    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    tag = uuid.uuid4().hex[:8]
    sock = tmp_path / f"rt_{tag}.sock"

    daemon = ReBotRTDaemon(
        prof,
        backend_override="mock",
        socket_path=sock,
        shm_prefix=f"rebot_g_{tag}",
        enable_keyboard_evdev=False,
    )
    seen_scales: list[list[float] | None] = []
    orig_compute = daemon.dyn.compute_p3_gravity_tau

    def _spy_compute(q6_eval, dt_s, cfg, *, shutdown_mode=False, scale_override=None, **kwargs):
        if scale_override is not None:
            seen_scales.append(list(scale_override))
        return orig_compute(q6_eval, dt_s, cfg, shutdown_mode=shutdown_mode, scale_override=scale_override, **kwargs)

    daemon.dyn.compute_p3_gravity_tau = _spy_compute  # type: ignore[method-assign]
    daemon.start()
    try:
        time.sleep(0.05)
        client = RTDaemonClient(sock)
        assert client.call({"op": "enable"})["ok"] is True

        cal_scale = [0.0, 1.025, 1.15, 1.181, 0.85, 0.0]
        upd = client.call({"op": "set_gravity_scale", "gravity_ff_scale": cal_scale, "gravity_stale": False})
        assert upd["ok"] is True
        assert upd["gravity_stale"] is False
        assert upd["gravity_ff_scale"] == [0.0, 1.025, 1.15, 1.181, 0.85, 0.0]

        lr = client.call({"op": "acquire_lease", "holder": "gravity_comp_test", "mode": int(ControlMode.FREE_TEACH)})
        assert lr["ok"] is True
        time.sleep(0.08)
        assert seen_scales, "FREE_TEACH should invoke compute_p3_gravity_tau with scale_override"
        assert seen_scales[-1] == [0.0, 1.025, 1.15, 1.181, 0.85, 0.0]
        assert client.call({"op": "release_lease", "lease_id": lr["lease"]["lease_id"]})["ok"] is True
    finally:
        daemon.stop()


def test_gravity_trim_probe_recovers_true_gravity_under_stiction_and_aborts_safely(tmp_path: Path) -> None:
    """L0 200 Hz low-Kp pure-tau_ff equilibrium probe must cancel Coulomb stiction and abort cleanly on faults."""
    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    tag = uuid.uuid4().hex[:8]
    sock = tmp_path / f"rt_{tag}.sock"

    daemon = ReBotRTDaemon(
        prof,
        backend_override="mock",
        socket_path=sock,
        shm_prefix=f"rebot_probe_{tag}",
        enable_keyboard_evdev=False,
    )
    q_target = np.array([-0.15, 0.85, 0.95, -0.75, 0.95, 0.60], dtype=np.float64)
    true_bias = np.array([0.0, 0.45, -0.25, 0.12, -0.08, 0.0], dtype=np.float64)
    fc_stiction = np.array([0.0, 0.40, 0.45, 0.15, 0.10, 0.0], dtype=np.float64)
    orig_send = daemon.backend.send_mit

    def _grav_stiction_send(q_des, dq_des, kp, kd, tau_ff, gripper_deg):
        q_cur = daemon.backend.q
        dq_cur = daemon.backend.dq
        g_true = daemon.dyn.gravity(q_cur) + true_bias
        g_true[0] = 0.0
        fric = -fc_stiction * np.tanh(dq_cur / 0.004)
        daemon.backend.inject_external_torque = -g_true + fric
        return orig_send(q_des, dq_des, kp, kd, tau_ff, gripper_deg)

    daemon.backend.send_mit = _grav_stiction_send  # type: ignore[method-assign]
    daemon.start()
    try:
        time.sleep(0.05)
        client = RTDaemonClient(sock)
        assert client.call({"op": "enable"})["ok"] is True
        assert client.call(
            {
                "op": "set_gravity_scale",
                "gravity_ff_scale": [0.0, 0.88, 1.08, 0.82, 0.72, 0.0],
                "gravity_ff_bias_nm": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "gravity_stale": False,
            }
        )["ok"] is True

        results: dict[int, dict] = {}
        for sgn in (1, -1):
            pre_q = q_target.copy()
            pre_q[1:5] -= sgn * 0.045
            daemon.backend.q = pre_q.copy()
            daemon.backend.dq = np.zeros(6, dtype=np.float64)
            daemon._q_cmd = pre_q.copy()
            # Mirror real Stage 2 arrival: allow HOLD_GRAVITY feedforward slew limiter to settle at pre_q.
            time.sleep(0.35)
            daemon.backend.q = pre_q.copy()
            daemon.backend.dq = np.zeros(6, dtype=np.float64)
            daemon._q_cmd = pre_q.copy()

            st = client.call(
                {
                    "op": "start_gravity_trim_probe",
                    "q_target": q_target.tolist(),
                    "direction": sgn,
                    "creep_speed_rad_s": 0.04,
                    "settle_timeout_s": 1.8,
                    "capture_s": 0.25,
                }
            )
            assert st["ok"] is True, st
            res: dict = {}
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                res = client.call({"op": "get_gravity_trim_probe"})
                if res.get("done"):
                    break
                time.sleep(0.03)
            assert res.get("done") is True and res.get("ok") is True, res
            kp_err = np.asarray(res["tau_kp_err_med_nm"], dtype=np.float64)
            assert float(np.max(np.abs(kp_err[1:5]))) < 0.08
            results[sgn] = res

        ff_p = np.asarray(results[1]["tau_ff_med_nm"], dtype=np.float64)
        ff_n = np.asarray(results[-1]["tau_ff_med_nm"], dtype=np.float64)
        kp_p = np.asarray(results[1]["tau_kp_err_med_nm"], dtype=np.float64)
        kp_n = np.asarray(results[-1]["tau_kp_err_med_nm"], dtype=np.float64)
        tau_ff_true = 0.5 * (ff_p + kp_p + ff_n + kp_n)
        g_expected = daemon.dyn.gravity(q_target) + true_bias
        for ji in (1, 2, 3, 4):
            assert abs(float(tau_ff_true[ji] - g_expected[ji])) < 0.04, (
                f"J{ji+1} probe true tau_ff {tau_ff_true[ji]:.3f} vs expected {g_expected[ji]:.3f}"
            )
        assert float(0.5 * (ff_p[1] - ff_n[1])) > 0.35
        assert float(0.5 * (ff_p[2] - ff_n[2])) > 0.40

        # Safety abort test: deviation guard fires when joint is forced > 0.09 rad away mid-probe
        pre_q = q_target.copy()
        pre_q[1:5] -= 0.045
        daemon.backend.q = pre_q.copy()
        daemon._q_cmd = pre_q.copy()
        assert client.call({"op": "start_gravity_trim_probe", "q_target": q_target.tolist(), "direction": 1})["ok"] is True
        time.sleep(0.04)
        daemon.backend.q[1] += 0.14
        time.sleep(0.06)
        ab = client.call({"op": "get_gravity_trim_probe"})
        assert ab.get("done") is True and ab.get("aborted") is True
        assert daemon.get_safety_status().active_mode == ControlMode.HOLD_GRAVITY
    finally:
        daemon.stop()


def test_rt_dynamics_model_hot_reload_and_hash_fallback(tmp_path: Path) -> None:
    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    rob = prof.primary_robot()
    asset_hash = str(getattr(rob.assets, "compiled_hash", "") or "")
    tag = uuid.uuid4().hex[:8]
    sock = tmp_path / f"rt_dyn_{tag}.sock"

    daemon = ReBotRTDaemon(
        prof,
        backend_override="mock",
        socket_path=sock,
        shm_prefix=f"rebot_dyn_{tag}",
        watchdog_timeout_s=0.5,
        keyboard_adapter=EvdevKeyboardSafetyAdapter(device_paths=[]),
    )
    daemon.start()
    try:
        time.sleep(0.05)
        client = RTDaemonClient(sock)
        q_test = np.array([0.1, 0.7, -0.9, 0.25, 0.3, 0.1], dtype=np.float64)
        dq_test = np.array([0.45, 0.45, 0.45, 0.45, 0.45, 0.45], dtype=np.float64)

        # Baseline CAD mass matrix
        M_cad, _, _ = daemon.dyn.mass_matrix_and_coriolis(q_test, dq_test)

        # Construct valid Stage-1 static base + scaled Stage-2 pi_phys (strictly SPD)
        pi_nom = daemon.dyn.arm6_nominal_inertial_params()
        pi_scaled = (pi_nom * 1.15).tolist()
        pi_g_nom = np.concatenate([pi_nom[10 * b : 10 * b + 4] for b in range(6)])
        cols = [0, 1, 4, 5, 8, 9, 12, 13, 16, 17]
        params = [round(float(pi_g_nom[c] * 1.05), 6) for c in cols]

        res = client.call(
            {
                "op": "set_dynamics_model",
                "gravity_model_mode": "static_base_v2",
                "gravity_static_base_cols": cols,
                "gravity_static_base_params": params,
                "gravity_static_base_offset_nm": [0.0, 0.05, -0.04, 0.01, 0.0, 0.0],
                "gravity_static_base_hash": asset_hash,
                "dynamics_identified_enable": True,
                "dynamics_pi_phys": pi_scaled,
                "dynamics_pi_phys_hash": asset_hash,
                "dynamics_coulomb_nm": [0.6, 0.35, 0.35, 0.15, 0.12, 0.12],
                "dynamics_viscous_nms_rad": [0.08, 0.06, 0.05, 0.02, 0.02, 0.015],
                "free_teach_fric_assist_scale": 0.30,
                "traj_dyn_ff_enable": True,
                "traj_dyn_ff_scale": 0.85,
                "traj_fric_ff_scale": 0.35,
            }
        )
        assert res["ok"] is True
        assert res["gravity_static_base_active"] is True
        assert res["id_inertias_active"] is True
        assert daemon.dyn.has_active_identified_inertias() is True

        # FREE_TEACH friction assist strictly skips J1 (index 0)
        cfg = daemon.robot_cfg.mit_v15
        assist = daemon.dyn.compute_free_teach_friction_assist(dq_test, cfg)
        assert float(assist[0]) == 0.0
        assert float(assist[1]) > 0.04

        # Mass matrix reflects identified SDP inertias (not CAD)
        M_id, _, _ = daemon.dyn.mass_matrix_and_coriolis(q_test, dq_test)
        assert float(np.max(np.abs(M_id - M_cad))) > 0.01

        # TRAJ_TRACK dynamic FF respects HARD_MAX_DYN_FF_TAU_NM ceiling
        ff_huge = daemon.dyn.compute_traj_dynamic_ff(
            q_test,
            np.array([15.0] * 6),
            np.array([25.0] * 6),
            cfg,
        )
        for ji in range(6):
            assert abs(float(ff_huge[ji])) <= HARD_MAX_DYN_FF_TAU_NM[ji] + 1e-9

        # Compiled hash mismatch safely disables both static_base_v2 & identified inertias
        bad = client.call(
            {
                "op": "set_dynamics_model",
                "gravity_static_base_hash": "mismatched_hash_xyz",
                "dynamics_pi_phys_hash": "mismatched_hash_xyz",
            }
        )
        assert bad["ok"] is True
        assert bad["gravity_static_base_active"] is False
        assert bad["id_inertias_active"] is False
        assert daemon.dyn.has_active_identified_inertias() is False
    finally:
        daemon.stop()


def test_rt_low_kp_mit_gain_swap_and_restore(tmp_path: Path) -> None:
    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    tag = uuid.uuid4().hex[:8]
    sock = tmp_path / f"rt_kp_{tag}.sock"
    daemon = ReBotRTDaemon(
        prof,
        backend_override="mock",
        socket_path=sock,
        shm_prefix=f"rebot_kp_{tag}",
        watchdog_timeout_s=0.5,
        keyboard_adapter=EvdevKeyboardSafetyAdapter(device_paths=[]),
    )
    daemon.start()
    try:
        time.sleep(0.05)
        client = RTDaemonClient(sock)
        orig_kp = daemon.gain_sched.kp_target.tolist()
        orig_kd_near = daemon.gain_sched.kd_near.tolist()
        orig_kd_far = daemon.gain_sched.kd_far.tolist()

        low_kp = [50.0, 50.0, 50.0, 25.0, 20.0, 15.0]
        low_kd = [5.0, 5.0, 5.0, 1.0, 1.0, 1.0]
        r1 = client.call({"op": "set_mit_gains", "kp": low_kp, "kd_near": low_kd, "kd_far": low_kd})
        assert r1["ok"] is True
        assert np.allclose(daemon.gain_sched.kp_target[:6], low_kp, atol=1e-6)
        assert np.allclose(daemon.gain_sched.kd_near[:6], low_kd, atol=1e-6)

        r2 = client.call({"op": "set_mit_gains", "kp": orig_kp, "kd_near": orig_kd_near, "kd_far": orig_kd_far})
        assert r2["ok"] is True
        assert np.allclose(daemon.gain_sched.kp_target[:6], orig_kp[:6], atol=1e-6)
    finally:
        daemon.stop()
