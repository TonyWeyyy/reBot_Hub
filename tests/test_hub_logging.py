"""Tests for hub_log/ structured runtime logging, secret redaction, CLI tailing, and Gateway log API."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from fastapi.testclient import TestClient
from rebot_contracts import (
    ENV_SESSION_DIR,
    get_hub_root,
    init_hub_logging,
    list_log_sessions,
    log_hub_event,
    read_log_tail,
    shutdown_hub_logging,
)
from rebot_gateway import ReBotGatewayContext, create_gateway_app


def test_hub_logging_session_files_redaction_and_tail(tmp_path: Path, monkeypatch) -> None:
    log_root = tmp_path / "hub_log"
    monkeypatch.delenv(ENV_SESSION_DIR, raising=False)
    monkeypatch.setenv("REBOT_HUB_LOG_DIR", str(log_root))

    try:
        session_dir = init_hub_logging(
            component="test_run",
            backend="mock",
            profile="b601_rs_gemini305_soft_tactile",
            extra_meta={"api_key": "sk-super-secret-value", "port": 8080},
            log_root=log_root,
            attach_uvicorn=False,
            force_new_session=True,
        )
        assert session_dir.is_dir()
        assert (log_root / "latest").resolve() == session_dir.resolve()
        assert (session_dir / "session_meta.json").is_file()
        assert (session_dir / "hub.log").is_file()
        assert (session_dir / "errors.log").is_file()
        assert (session_dir / "events.jsonl").is_file()

        meta_txt = (session_dir / "session_meta.json").read_text(encoding="utf-8")
        assert "sk-super-secret-value" not in meta_txt
        assert "***REDACTED***" in meta_txt

        log_hub_event(
            "agent",
            "chat_turn",
            level="INFO",
            summary="Normal info event",
            data={"token": "bearer-secret-123", "msg": "抓取杯子"},
        )
        try:
            raise ValueError("simulated plan_grasp failure")
        except ValueError as exc:
            log_hub_event(
                "plugin",
                "plugin_exception",
                level="ERROR",
                summary="plan_grasp raised ValueError",
                data={"plugin": "grasp.plan_candidates"},
                exc=exc,
            )

        hub_txt = (session_dir / "hub.log").read_text(encoding="utf-8")
        err_txt = (session_dir / "errors.log").read_text(encoding="utf-8")
        ev_lines = [
            json.loads(ln)
            for ln in (session_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

        assert "Normal info event" in hub_txt
        assert "plan_grasp raised ValueError" in hub_txt
        assert "bearer-secret-123" not in hub_txt
        assert "***REDACTED***" in hub_txt

        # errors.log only receives WARNING/ERROR/CRITICAL + stack traces
        assert "Normal info event" not in err_txt
        assert "plan_grasp raised ValueError" in err_txt
        assert "simulated plan_grasp failure" in err_txt

        assert any(e["event"] == "plugin_exception" and "traceback" in e for e in ev_lines)

        sessions = list_log_sessions(limit=5, log_root=log_root)
        assert len(sessions) == 1
        assert sessions[0]["session_id"] == session_dir.name
        assert sessions[0]["error_lines"] >= 1

        tail = read_log_tail(filename="errors.log", lines=20, session="latest", log_root=log_root)
        assert tail["ok"] is True
        assert any("plan_grasp raised ValueError" in ln for ln in tail["lines"])
    finally:
        shutdown_hub_logging()


def test_gateway_runtime_writes_structured_logs_and_exposes_log_api(tmp_path: Path, monkeypatch) -> None:
    log_root = tmp_path / "hub_log"
    monkeypatch.delenv(ENV_SESSION_DIR, raising=False)
    monkeypatch.setenv("REBOT_HUB_LOG_DIR", str(log_root))

    session_dir = init_hub_logging(
        component="gateway_test",
        backend="mock",
        profile="b601_rs_gemini305_soft_tactile",
        log_root=log_root,
        attach_uvicorn=False,
        force_new_session=True,
    )
    tag = uuid.uuid4().hex[:8]
    prof_path = get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"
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
        shm_prefix=f"t_log_{tag}",
        socket_path=tmp_path / f"rt_log_{tag}.sock",
    )
    gw_ctx.voice.tts.enabled = False
    # Exercise the deterministic habit/approval route even if Ollama is running.
    gw_ctx.llm_router.active_backend = "mock"
    gw_ctx.start()
    try:
        time.sleep(0.1)
        client = TestClient(create_gateway_app(gw_ctx))

        r_chat = client.post("/api/agent/chat", json={"message": "抓取蓝色杯子放到托盘", "execution_mode": "SIM_RUN"})
        assert r_chat.status_code == 200
        gid = r_chat.json()["proposed_graph"]["graph_id"]
        assert client.post("/api/agent/approve", json={"graph_id": gid, "execution_mode": "SIM_RUN"}).status_code == 200
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and gw_ctx.engine.snapshot()["status"] == "running":
            time.sleep(0.05)

        # Client error forwarding endpoint
        r_cl = client.post("/api/logs/client", json={"level": "ERROR", "source": "ui_test", "message": "synthetic frontend error"})
        assert r_cl.status_code == 200

        r_sess = client.get("/api/logs/sessions")
        assert r_sess.status_code == 200 and len(r_sess.json()["sessions"]) == 1

        r_tail = client.get("/api/logs/tail", params={"file": "events.jsonl", "lines": 200})
        assert r_tail.status_code == 200
        events = [json.loads(ln) for ln in r_tail.json()["lines"] if ln.strip()]
        ev_names = {(e["subsystem"], e["event"]) for e in events}
        assert ("gateway", "context_started") in ev_names
        assert ("agent", "chat_turn") in ev_names
        assert ("agent", "graph_approved") in ev_names
        assert ("task_graph", "graph_log") in ev_names
        assert ("web_client", "client_log") in ev_names
        assert "synthetic frontend error" in (session_dir / "errors.log").read_text(encoding="utf-8")
    finally:
        gw_ctx.stop()
        shutdown_hub_logging()
