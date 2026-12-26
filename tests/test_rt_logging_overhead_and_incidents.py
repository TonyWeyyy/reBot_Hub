"""RT daemon async logging overhead benchmark (200 Hz) and incident capture verification.

Run in `.envs/rt/bin/python` (strictly zero-AI environment).
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import numpy as np

from rebot_contracts import (
    ENV_LOG_ROOT,
    ENV_SESSION_DIR,
    ControlMode,
    flush_hub_logging,
    get_hub_root,
    init_hub_logging,
    load_profile,
    log_context,
    shutdown_hub_logging,
)
from rebot_contracts.diagnosis_engine import list_incidents, load_incident_detail
from rebot_rt_daemon.daemon import ReBotRTDaemon


def _measure_step_p99_ms(daemon: ReBotRTDaemon, n_ticks: int = 300) -> float:
    # Warm up
    for _ in range(25):
        daemon._control_step(0.005)
    dts = []
    for _ in range(n_ticks):
        t0 = time.perf_counter()
        daemon._control_step(0.005)
        dts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.percentile(np.asarray(dts, dtype=np.float64), 99))


def test_rt_200hz_logging_overhead_and_incident_capture(tmp_path: Path, monkeypatch) -> None:
    prof_path = get_hub_root() / "configs" / "profiles" / "b601_rs_workstation.yaml"
    prof = load_profile(prof_path)
    tag = uuid.uuid4().hex[:8]

    # Baseline without file logging active
    monkeypatch.delenv(ENV_SESSION_DIR, raising=False)
    shutdown_hub_logging()
    d_base = ReBotRTDaemon(
        prof,
        backend_override="mock",
        socket_path=tmp_path / f"rt_base_{tag}.sock",
        shm_prefix=f"rt_b_{tag}",
        enable_keyboard_evdev=False,
    )
    try:
        p99_base = _measure_step_p99_ms(d_base, 250)
    finally:
        d_base.stop()

    # With async v2 rt_daemon logging + 6s ring buffer active
    log_root = tmp_path / "hub_log"
    monkeypatch.setenv(ENV_LOG_ROOT, str(log_root))
    sdir = init_hub_logging(
        component="rt_daemon",
        backend="mock",
        profile=str(prof_path),
        log_root=log_root,
        attach_uvicorn=False,
        force_new_session=True,
    )
    d_log = ReBotRTDaemon(
        prof,
        backend_override="mock",
        socket_path=tmp_path / f"rt_log_{tag}.sock",
        shm_prefix=f"rt_l_{tag}",
        enable_keyboard_evdev=False,
    )
    try:
        assert d_log._history.maxlen >= 1200
        p99_log = _measure_step_p99_ms(d_log, 250)
        # Allow <= 5% overhead or <= 0.35ms absolute jitter floor for sub-ms mocked steps
        assert p99_log <= max(p99_base * 1.05, p99_base + 0.35), (
            f"RT step P99 regressed too much: base={p99_base:.3f}ms, logged={p99_log:.3f}ms"
        )
        assert not d_log._watchdog_tripped

        # Inject RPC context + acquire lease + trigger estop -> verify cross-process incident capture
        with log_context(trace_id="tr_rt_99", op_id="OP-0099", run_id="run_rt_1"):
            d_log.enable_motors()
            res = d_log._handle_rpc({
                "op": "acquire_lease",
                "holder": "test_rt_incident",
                "mode": int(ControlMode.TRAJ_TRACK),
                "_diag_ctx": {"trace_id": "tr_rt_99", "op_id": "OP-0099", "run_id": "run_rt_1"},
            })
            assert res["ok"] is True
            for _ in range(15):
                d_log._control_step(0.005)
            d_log.trigger_estop(source="unit_test_fault")
        # Early shutdown flushes pending incident marked incomplete
    finally:
        d_log.stop()
        flush_hub_logging(timeout_s=2.0)

    incs = list_incidents(session=sdir.name, log_root=log_root)
    assert len(incs) >= 1
    estop_inc = next((i for i in incs if i["primary_reason"] == "estop_latched"), incs[0])
    assert estop_inc["diag_ctx"].get("trace_id") == "tr_rt_99"
    assert estop_inc["incomplete"] is True
    det = load_incident_detail(estop_inc["incident_id"], session=sdir.name, log_root=log_root)
    assert det["ok"] is True
    assert len(det["rt_series"]) > 0
    shutdown_hub_logging()
