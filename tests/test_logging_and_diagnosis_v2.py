"""Comprehensive v2 tests for ReBot Hub runtime logging, incidents, diagnosis, CLI, Agent, and APIs.

Strictly isolated under `tmp_path` (never mutates repository `hub_log/`).
"""

from __future__ import annotations

import gzip
import json
import multiprocessing
import os
import time
import uuid
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from rebot_contracts import (
    ENV_BACKUP_COUNT,
    ENV_KEEP_SESSIONS,
    ENV_LOG_ROOT,
    ENV_MAX_FILE_BYTES,
    ENV_SESSION_DIR,
    IncidentManager,
    MANAGED_MARKER,
    allocate_op_id,
    flush_hub_logging,
    get_hub_root,
    get_logging_writer_stats,
    init_hub_logging,
    list_log_sessions,
    log_context,
    log_hub_event,
    log_operation,
    mark_session_clean_shutdown,
    new_trace_id,
    sanitize_text,
    set_async_logging_mode,
    shutdown_hub_logging,
    update_session_meta,
)
from rebot_contracts.diagnosis_engine import (
    analyze_session,
    answer_diagnostic_question,
    export_sanitized_bundle,
    list_incidents,
    load_incident_detail,
    query_events,
    query_operations,
    trace_operation,
    write_session_reports,
)
from rebot_gateway import ReBotGatewayContext, create_gateway_app


def _mp_worker(session_dir: str, worker_id: int, count: int) -> None:
    os.environ[ENV_SESSION_DIR] = session_dir
    init_hub_logging(component=f"mp_{worker_id}", backend="mock", attach_uvicorn=False)
    for i in range(count):
        log_hub_event(
            f"mp.{worker_id}",
            "concurrent_tick",
            level="INFO" if i % 5 else "WARNING",
            summary=f"worker={worker_id} seq={i}",
            data={"worker": worker_id, "seq": i},
        )
        update_session_meta({"mp_seen": {f"w{worker_id}": i}})
    shutdown_hub_logging()


def test_async_nonblocking_queue_multiprocess_rotation_and_redaction(tmp_path: Path, monkeypatch) -> None:
    log_root = tmp_path / "hub_log"
    monkeypatch.delenv(ENV_SESSION_DIR, raising=False)
    monkeypatch.setenv(ENV_LOG_ROOT, str(log_root))
    monkeypatch.setenv(ENV_MAX_FILE_BYTES, "8192")
    monkeypatch.setenv(ENV_BACKUP_COUNT, "3")
    try:
        sdir = init_hub_logging(
            component="v2_core",
            backend="mock",
            profile="b601_rs_workstation",
            log_root=log_root,
            attach_uvicorn=False,
            force_new_session=True,
        )
        assert (sdir / MANAGED_MARKER).is_file()
        meta = json.loads((sdir / "session_meta.json").read_text(encoding="utf-8"))
        assert meta["managed"] is True
        assert meta["clean_shutdown"] is False
        assert meta["schema_version"] == 2
        assert "git" in meta

        # Redaction rules (text, Bearer, sk-, SSH paths, query tokens)
        redacted = sanitize_text("Authorization: Bearer abcdef1234567890 sk-1234567890abcdef token=mysecret123 /home/tony/.ssh/id_rsa")
        assert "abcdef1234567890" not in redacted
        assert "sk-1234567890abcdef" not in redacted
        assert "mysecret123" not in redacted
        assert "/home/tony/.ssh/id_rsa" not in redacted

        # Pure async enqueue burst with priority events
        set_async_logging_mode(True)
        for i in range(60):
            log_hub_event("burst", "normal_msg", level="INFO", summary=f"payload-{i}-" + ("x" * 180))
        log_hub_event("burst", "critical_msg", level="CRITICAL", summary="must keep critical", reason_code="crit_test")
        set_async_logging_mode(None)
        assert flush_hub_logging(timeout_s=3.0)

        # Confirm rotation occurred on events.jsonl
        rotated = list(sdir.glob("events.jsonl.*"))
        assert len(rotated) >= 1, "expected JSONL size rotation backup files"

        # Confirm multi-process concurrent writes produce zero corrupted JSON lines
        procs = [
            multiprocessing.Process(target=_mp_worker, args=(str(sdir), wid, 20))
            for wid in range(3)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=15)
            assert p.exitcode == 0

        res_ev = query_events(session=sdir.name, log_root=log_root, limit=500)
        assert res_ev["corrupted_lines"] == 0
        meta_after = json.loads((sdir / "session_meta.json").read_text(encoding="utf-8"))
        assert set((meta_after.get("mp_seen") or {}).keys()) == {"w0", "w1", "w2"}
        assert get_logging_writer_stats()["write_errors"] == 0

        mark_session_clean_shutdown("test_done", session_dir=sdir)
        assert (sdir / "session_summary.json").is_file()
        assert (sdir / "diagnosis.md").is_file()
    finally:
        set_async_logging_mode(None)
        shutdown_hub_logging()


def test_managed_retention_protects_manual_archives_and_backfills_unclean(tmp_path: Path, monkeypatch) -> None:
    log_root = tmp_path / "hub_log"
    log_root.mkdir(parents=True)
    # Create manual unmanaged directories mirroring real repo
    for manual in ("can_recovery", "offline_340", "pre_workspace_guard"):
        d = log_root / manual
        d.mkdir()
        (d / "events.jsonl").write_text('{"event":"manual_archive","level":"INFO","summary":"keep me"}\n', encoding="utf-8")

    monkeypatch.delenv(ENV_SESSION_DIR, raising=False)
    monkeypatch.setenv(ENV_LOG_ROOT, str(log_root))
    monkeypatch.setenv(ENV_KEEP_SESSIONS, "2")
    try:
        # Session 1: simulate unclean exit (dead PID, clean_shutdown=False)
        s1 = init_hub_logging(component="a_old1", backend="mock", log_root=log_root, attach_uvicorn=False, force_new_session=True)
        update_session_meta({"processes": [{"component": "a_old1", "pid": 99999999}]}, session_dir=s1)
        shutdown_hub_logging()

        s2 = init_hub_logging(component="b_old2", backend="mock", log_root=log_root, attach_uvicorn=False, force_new_session=True)
        mark_session_clean_shutdown("ok", session_dir=s2)
        shutdown_hub_logging()

        # Creating s3 triggers pruning (keep=2 managed) AND unclean backfill check
        s3 = init_hub_logging(component="c_new3", backend="mock", log_root=log_root, attach_uvicorn=False, force_new_session=True)
        mark_session_clean_shutdown("ok", session_dir=s3)

        # Manual unmanaged directories must NEVER be deleted
        for manual in ("can_recovery", "offline_340", "pre_workspace_guard"):
            assert (log_root / manual).is_dir(), f"manual archive {manual} was pruned!"
        # Managed count kept at 2 (s2 and s3), s1 pruned
        assert s3.is_dir() and s2.is_dir() and not s1.exists()

        # Verify unclean detection & backfill on a fresh 2-session check
        monkeypatch.setenv(ENV_KEEP_SESSIONS, "10")
        s_crash = init_hub_logging(component="crash_me", backend="mock", log_root=log_root, attach_uvicorn=False, force_new_session=True)
        log_hub_event("rt_daemon", "estop_latched", level="WARNING", summary="before crash", reason_code="estop_latched")
        update_session_meta({"processes": [{"component": "crash_me", "pid": 99999998}]}, session_dir=s_crash)
        shutdown_hub_logging()
        time.sleep(0.05)
        init_hub_logging(component="after_crash", backend="mock", log_root=log_root, attach_uvicorn=False, force_new_session=True)
        # Wait briefly for daemon backfill thread
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not (s_crash / "diagnosis.md").is_file():
            time.sleep(0.05)
        cmeta = json.loads((s_crash / "session_meta.json").read_text(encoding="utf-8"))
        assert cmeta.get("unclean_shutdown") is True
        assert (s_crash / "diagnosis.md").is_file()
    finally:
        shutdown_hub_logging()


def test_incident_coalescing_incomplete_marking_and_mcap_marker(tmp_path: Path, monkeypatch) -> None:
    log_root = tmp_path / "hub_log"
    monkeypatch.delenv(ENV_SESSION_DIR, raising=False)
    monkeypatch.setenv(ENV_LOG_ROOT, str(log_root))
    markers: list[dict] = []
    try:
        sdir = init_hub_logging(component="inc_test", backend="mock", log_root=log_root, attach_uvicorn=False, force_new_session=True)
        now_ns = time.monotonic_ns()
        pre = [
            {
                "stream": "tactile",
                "monotonic_ns": now_ns - int(i * 1e8),
                "left_adc": 120.0 + i,
                "right_adc": 118.0 + i,
                "peak_adc": 210.0,
                "age_ms": 5.2,
                "pair_skew_ms": 1.1,
                "valid": True,
            }
            for i in range(15)
        ]
        mgr = IncidentManager(pre_s=5.0, post_s=3.0, coalesce_s=3.0, marker_callback=markers.append)
        with log_context(trace_id="tr_abc123", op_id="OP-0042", run_id="run_xyz"):
            id1 = mgr.trigger_incident("v13_contact_lost", "rt_daemon", "contact lost", severity="WARNING", pre_samples=pre)
            id2 = mgr.trigger_incident("pick_object_slipped", "grasp", "object slipped", severity="ERROR")
        assert id1 == id2, "nearby faults within 3s must coalesce"
        assert len(markers) == 2
        assert mgr.flush_pending(exit_reason="test_early_exit") is True

        incs = list_incidents(session=sdir.name, log_root=log_root)
        assert len(incs) == 1
        assert incs[0]["coalesced_count"] == 2
        assert incs[0]["incomplete"] is True
        assert incs[0]["missing_range_note"]

        det = load_incident_detail(id1, session=sdir.name, log_root=log_root)
        assert det["ok"] is True
        assert len(det["tactile_series"]) == 15
        assert det["corrupted_lines"] == 0

        # Trace end-to-end correlation
        tr = trace_operation("OP-0042", session=sdir.name, log_root=log_root)
        assert len(tr["incidents"]) == 1
        assert len(tr["events"]) >= 2

        # Verify gzip integrity
        gz_path = sdir / "incidents" / id1 / "timeline.jsonl.gz"
        assert gz_path.is_file()
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            lines = [json.loads(x) for x in fh if x.strip()]
        assert len(lines) == 15
    finally:
        shutdown_hub_logging()


def test_corrupted_jsonl_recovery_and_historical_real_log_compat(tmp_path: Path) -> None:
    log_root = tmp_path / "hub_log"
    sdir = log_root / "20261226_corrupt_test"
    sdir.mkdir(parents=True)
    (sdir / "events.jsonl").write_text(
        '{"ts":1,"iso":"2026-12-26T10:00:00","level":"INFO","subsystem":"gw","event":"ok","summary":"fine"}\n'
        '{BROKEN JSON LINE\n'
        '["not_a_dict"]\n'
        '{"ts":2,"iso":"2026-12-26T10:00:01","level":"WARNING","subsystem":"gateway.http","event":"http_4xx","data":{"status":428,"path":"/api/robot/enable"}}\n',
        encoding="utf-8",
    )
    a = analyze_session(session=sdir.name, log_root=log_root)
    assert a["overview"]["corrupted_lines"]["events"] == 2
    assert a["overview"]["normal_428_filtered"] == 1
    assert a["stats"]["warning_count"] == 0
    assert a["is_legacy"] is True

    # Read-only check against actual repository real-robot session (if present)
    real_sdir = get_hub_root() / "hub_log" / "20261226_133053_desktop_real"
    if real_sdir.is_dir():
        ra = analyze_session(session=real_sdir.name, log_root=real_sdir.parent)
        assert ra["is_legacy"] is True
        assert ra["overview"]["normal_428_filtered"] >= 20
        assert ra["overview"]["pulse_fail_count"] >= 1
        assert any(s["path"] == "/api/tracking/eskf/candidates" and s["elapsed_ms"] > 2000 for s in ra["performance"]["slow_requests"])
        assert any(art["kind"] == "tcp_pivot_csv" for art in ra["artifacts"])
        # Must NOT fabricate health.jsonl CPU peak
        assert ra["performance"]["cpu_peak_pct"] is None


def test_gateway_428_info_pulse_taxonomy_dedup_apis_auth_and_export(tmp_path: Path, monkeypatch) -> None:
    log_root = tmp_path / "hub_log"
    monkeypatch.delenv(ENV_SESSION_DIR, raising=False)
    monkeypatch.setenv(ENV_LOG_ROOT, str(log_root))
    sdir = init_hub_logging(component="gw_v2_test", backend="mock", profile="b601_rs_workstation", log_root=log_root, attach_uvicorn=False, force_new_session=True)
    tag = uuid.uuid4().hex[:8]
    prof_path = get_hub_root() / "configs" / "profiles" / "b601_rs_workstation.yaml"
    monkeypatch.setattr("rebot_core.vision_grasp_config.default_vision_grasp_config_path", lambda: tmp_path / "vision.json")
    gw_ctx = ReBotGatewayContext(
        prof_path,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        port=8080,
        recordings_dir=tmp_path / "mcap",
        datasets_root=tmp_path / "datasets",
        rl_checkpoints_root=tmp_path / "rl",
        shm_prefix=f"t_v2log_{tag}",
        socket_path=tmp_path / f"rt_v2log_{tag}.sock",
    )
    gw_ctx.voice.tts.enabled = False
    gw_ctx.llm_router.active_backend = "mock"
    gw_ctx.start()
    try:
        client = TestClient(create_gateway_app(gw_ctx), client=("127.0.0.1", 50000))
        # Pulse failure taxonomy without active session (must NEVER log "None")
        r_p = client.post(
            "/api/motion/session/pulse",
            headers={
                "host": "127.0.0.1:8080",
                "origin": "http://127.0.0.1:8080",
                "x-rebot-client": "desktop",
                "x-rebot-session": "sess-1",
            },
        )
        assert r_p.status_code == 200
        pj = r_p.json()
        assert pj["ok"] is False
        assert pj["reason_code"] == "no_active_session"

        # Client error dedup (5 identical errors collapse)
        for _ in range(5):
            rc = client.post("/api/logs/client", json={"level": "ERROR", "source": "ui", "message": "boom_same", "error_type": "TypeError"})
            assert rc.status_code == 200
        ev_c = query_events(session=sdir.name, log_root=log_root, q="boom_same")
        assert ev_c["total"] == 3  # 1st, 2nd, 5th emitted; 3rd & 4th deduplicated

        # Trigger a secret-bearing op & verify localhost-only enforcement
        log_operation("POST /api/test_secret", status="failed", reason_code="sim_fail", params={"api_key": "sk-secret-999999999999"})
        assert client.get("/api/logs/summary", headers={"x-rebot-simulate-remote": "1"}).status_code == 403
        assert client.get("/api/logs/export", headers={"x-rebot-simulate-remote": "1"}).status_code == 403
        assert client.get("/api/logs/summary").status_code == 200
        assert client.get("/api/logs/diagnosis").status_code == 200
        assert client.get("/api/logs/operations").status_code == 200
        assert client.get("/api/logs/incidents").status_code == 200
        assert client.get("/api/logs/events").status_code == 200

        # Diagnostic bundle export (sanitized, without & with MCAP)
        r_exp = client.get("/api/logs/export", params={"session": sdir.name, "include_mcap": "false"})
        assert r_exp.status_code == 200
        zip_path = tmp_path / "out.zip"
        zip_path.write_bytes(r_exp.content)
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            assert "bundle_manifest.json" in names
            assert any(n.endswith("diagnosis.md") for n in names)
            joined = "".join(zf.read(n).decode("utf-8", errors="ignore") for n in names if n.endswith((".json", ".jsonl", ".md", ".log")))
            assert "sk-secret-999999999999" not in joined

        # Agent diagnose tool works (bug fixed!) & offline 7 NL queries route to diagnose
        from rebot_agent.assistant import detect
        seven_qs = [
            "刚才触觉标定为什么失败？",
            "上一次抓取为什么没抓住？",
            "刚才机械臂为什么突然停止？",
            "今天出现过几次控制超时？",
            "最近几次运行有没有重复出现的问题？",
            "这次 6D 跟踪卡顿是模型慢还是相机慢？",
            "帮我对比修改参数前后的运行情况。",
        ]
        for q in seven_qs:
            assert detect(q, {}) == "diagnose", f"detect() missed diagnose for: {q}"
            ans = answer_diagnostic_question(q, log_root=log_root)
            assert ans["ok"] is True and ans["answer"]

        diag_tool_res = gw_ctx.agent.tool_registry.execute("diagnose_runtime_anomalies", {"focus": "logs"})
        assert diag_tool_res.ok is True
        an_tool_res = gw_ctx.agent.tool_registry.execute("analyze_runtime_logs", {"question": "刚才触觉标定为什么失败？"})
        assert an_tool_res.ok is True
        tr_tool_res = gw_ctx.agent.tool_registry.execute("trace_operation_logs", {"trace_id": "OP-0001"})
        assert tr_tool_res.ok is True

        # CLI new subcommands
        import sys
        sys.path.insert(0, str(get_hub_root() / "scripts"))
        import rebot_cli
        runner = CliRunner()
        for cmd in (
            ["logs", "summary", "--session", sdir.name],
            ["logs", "diagnose", "--session", sdir.name, "--refresh"],
            ["logs", "operations", "--session", sdir.name],
            ["logs", "incidents", "--session", sdir.name],
            ["logs", "trace", "--id", "OP-0001", "--session", sdir.name],
            ["logs", "export", "--session", sdir.name, "--output", str(tmp_path / "cli_bundle.zip")],
        ):
            r_cli = runner.invoke(rebot_cli.app, cmd)
            assert r_cli.exit_code == 0, f"CLI {cmd} failed: {r_cli.output}"
        assert (tmp_path / "cli_bundle.zip").is_file()
    finally:
        gw_ctx.stop()
        shutdown_hub_logging()


def test_tactile_calib_structured_error_preserves_previous(tmp_path: Path, monkeypatch) -> None:
    log_root = tmp_path / "hub_log"
    monkeypatch.delenv(ENV_SESSION_DIR, raising=False)
    monkeypatch.setenv(ENV_LOG_ROOT, str(log_root))
    try:
        init_hub_logging(component="tac_calib_test", backend="real", log_root=log_root, attach_uvicorn=False, force_new_session=True)
        from rebot_calib_plugins.tactile_calib import TactileCalibError, run_tactile_check
        import numpy as np

        now_ns = time.monotonic_ns()
        robot = SimpleNamespace(
            robot_id="b601_rs_primary",
            end_effector=SimpleNamespace(tactile_sensor=True, open_deg=310.0),
            calibration_status=SimpleNamespace(tactile_stale=False),
        )
        sd = SimpleNamespace(
            _calibration_lock=__import__("threading").Lock(),
            _pair_epoch=1,
            _pair_stage="left",
            robot_cfg=robot,
            tare_status={},
        )
        seq_box = {"seq": 10}
        def _fake_read_tactile():
            seq_box["seq"] += 1
            return SimpleNamespace(
                seq=seq_box["seq"],
                monotonic_ns=time.monotonic_ns(),
                sensor_ok=True,
                pair_valid=True,
                sample_fresh=True,
                slip_detected=False,
                left_force_adc=55.0,  # < 80 threshold!
                right_force_adc=5.0,
                total_force_adc=60.0,
                peak_cell_adc=30.0,
                pair_skew_ms=1.5,
                cop_left_rc=(1.0, 2.0),
                cop_right_rc=(1.0, 2.0),
                left_4x8=np.zeros((4, 8)),
                right_4x8=np.zeros((4, 8)),
            )
        bridge = SimpleNamespace(
            sensor_daemon=sd,
            mock_sensors=False,
            read_tactile=_fake_read_tactile,
            get_tactile_guard_status=lambda: {"session_id": None, "v13_held": False},
            get_safety_status=lambda: SimpleNamespace(motors_enabled=False, estop_latched=False, m6_fault_latched=False),
        )
        ctx = SimpleNamespace(
            bridge=bridge,
            profile=SimpleNamespace(primary_robot=lambda: robot, assembly=SimpleNamespace(end_effector="tactile_gripper_v13")),
            cancel_event=None,
        )
        monkeypatch.setattr("rebot_contracts.v13.installed", lambda _p: True)
        with pytest.raises(TactileCalibError) as exc_info:
            run_tactile_check(ctx, step="left")
        err = exc_info.value
        assert err.reason_code == "left_pressure_insufficient"
        assert err.diag["left_adc"] == 55.0
        assert err.diag["thresholds"]["target_min_adc"] == 80.0
        assert err.diag["calibration_updated"] is False
        assert err.diag["preserved_previous_calibration"] is True
        incs = list_incidents(session="latest", log_root=log_root)
        assert any(i["primary_reason"] == "left_pressure_insufficient" for i in incs)
    finally:
        shutdown_hub_logging()
