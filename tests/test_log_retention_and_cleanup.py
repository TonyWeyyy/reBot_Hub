"""Tests for scheduled log retention, active-session shard overwrite, manual cleanup, APIs, and CLI.

Strictly isolated under `tmp_path` (never mutates repository `hub_log/`).
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from rebot_contracts import (
    DEFAULT_RETENTION_POLICY,
    ENV_KEEP_SESSIONS,
    ENV_LOG_ROOT,
    ENV_MAX_TOTAL_BYTES,
    ENV_SESSION_DIR,
    MANAGED_MARKER,
    PINNED_MARKER,
    delete_log_sessions,
    evaluate_cleanup_plan,
    get_hub_root,
    get_log_storage_stats,
    init_hub_logging,
    list_log_sessions,
    load_retention_policy,
    mark_session_clean_shutdown,
    run_log_cleanup,
    save_retention_policy,
    set_session_pinned,
    shutdown_hub_logging,
)
from rebot_gateway import ReBotGatewayContext, create_gateway_app


def _make_session_dir(
    root: Path,
    name: str,
    *,
    managed: bool = False,
    age_days: float = 0.0,
    payload_bytes: int = 1024,
    pinned: bool = False,
    clean_shutdown: bool = True,
    pid: int = 99999999,
) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    ref_ts = time.time() - age_days * 86400.0
    if managed:
        (d / MANAGED_MARKER).write_text("managed_by=rebot_hub\n", encoding="utf-8")
        meta = {
            "schema_version": 2,
            "session_id": name,
            "managed": True,
            "clean_shutdown": clean_shutdown,
            "created_ts": ref_ts,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ref_ts)),
            "processes": [{"component": "test", "pid": pid}],
        }
        if clean_shutdown:
            meta["ended_at"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ref_ts))
        if pinned:
            meta["pinned"] = True
        (d / "session_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if pinned:
        (d / PINNED_MARKER).write_text("pinned=1\n", encoding="utf-8")
    (d / "events.jsonl").write_bytes(b"x" * payload_bytes)
    (d / "errors.log").write_text("", encoding="utf-8")
    os.utime(d, (ref_ts, ref_ts))
    return d


def test_retention_policy_persistence_and_triple_cap_eviction(tmp_path: Path, monkeypatch) -> None:
    log_root = tmp_path / "hub_log"
    log_root.mkdir(parents=True)
    monkeypatch.delenv(ENV_SESSION_DIR, raising=False)
    monkeypatch.setenv(ENV_LOG_ROOT, str(log_root))

    # Reading policy must NEVER auto-create .retention_policy.json
    pol0 = load_retention_policy(log_root=log_root)
    assert pol0["enabled"] is True
    assert pol0["max_age_days"] == DEFAULT_RETENTION_POLICY["max_age_days"]
    assert not (log_root / ".retention_policy.json").exists()

    # Save & reload & reset persistence
    saved = save_retention_policy({"max_age_days": 7, "keep_sessions": 10, "max_total_mb": 512, "check_interval_minutes": 15}, log_root=log_root)
    assert saved["max_age_days"] == 7
    assert (log_root / ".retention_policy.json").is_file()
    assert load_retention_policy(log_root=log_root)["keep_sessions"] == 10
    reset_pol = save_retention_policy(reset=True, log_root=log_root)
    assert reset_pol["max_age_days"] == 14

    # Build mixed sessions: manual archives, pinned old, alive old, legacy old, managed old, newer sessions
    for manual in ("can_recovery", "offline_340", "pre_workspace_guard"):
        _make_session_dir(log_root, manual, managed=False, age_days=100, payload_bytes=4096)

    s_pinned = _make_session_dir(log_root, "20260101_000001_pinned", managed=True, age_days=90, pinned=True, payload_bytes=2048)
    s_alive = _make_session_dir(log_root, "20260101_000002_alive", managed=True, age_days=90, clean_shutdown=False, pid=os.getpid(), payload_bytes=2048)
    s_old_managed = _make_session_dir(log_root, "20260101_000003_old_m", managed=True, age_days=30, payload_bytes=2048)
    s_old_legacy = _make_session_dir(log_root, "20260101_000004_old_l", managed=False, age_days=30, payload_bytes=2048)
    s_mid = _make_session_dir(log_root, "20261220_100000_mid", managed=True, age_days=3, payload_bytes=8192)
    s_new = _make_session_dir(log_root, "20261226_120000_new", managed=True, age_days=0.1, payload_bytes=8192)
    (log_root / "latest").symlink_to(s_new.name)

    # First check include_legacy_timestamped=False leaves s_old_legacy untouched
    plan_no_leg = evaluate_cleanup_plan(
        policy={"max_age_days": 14, "keep_sessions": 0, "max_total_mb": 0, "include_legacy_timestamped": False},
        log_root=log_root,
    )
    ids_no_leg = {x["session_id"] for x in plan_no_leg["sessions_to_delete"]}
    assert s_old_managed.name in ids_no_leg
    assert s_old_legacy.name not in ids_no_leg
    assert s_pinned.name not in ids_no_leg
    assert s_alive.name not in ids_no_leg
    assert "can_recovery" not in ids_no_leg

    # Age-based cleanup WITH legacy enabled
    res_age = run_log_cleanup(
        policy={"max_age_days": 14, "keep_sessions": 0, "max_total_mb": 0, "include_legacy_timestamped": True},
        dry_run=False,
        trigger="test_age",
        log_root=log_root,
    )
    assert set(res_age["removed_sessions"]) == {s_old_managed.name, s_old_legacy.name}
    assert not s_old_managed.exists() and not s_old_legacy.exists()
    assert s_pinned.is_dir() and s_alive.is_dir() and s_mid.is_dir() and s_new.is_dir()
    for manual in ("can_recovery", "offline_340", "pre_workspace_guard"):
        assert (log_root / manual).is_dir()

    # Byte-cap eviction drops s_mid while keeping s_new (latest) and protected dirs
    res_bytes = run_log_cleanup(
        policy={"max_age_days": 0, "keep_sessions": 0, "include_legacy_timestamped": True},
        max_total_bytes_override=12 * 1024,
        dry_run=False,
        trigger="test_bytes",
        log_root=log_root,
    )
    assert s_mid.name in res_bytes["removed_sessions"]
    assert s_new.is_dir() and s_pinned.is_dir() and s_alive.is_dir()

    # Verify list_log_sessions places run sessions before manual archives
    listed = list_log_sessions(limit=20, log_root=log_root)
    assert listed[0]["session_id"] == s_new.name
    assert listed[-1]["kind"] == "manual_archive"

    # Count-based eviction via env var when no policy file overrides keep_sessions
    (log_root / ".retention_policy.json").unlink()
    monkeypatch.setenv(ENV_KEEP_SESSIONS, "2")
    monkeypatch.setenv(ENV_MAX_TOTAL_BYTES, "0")
    _make_session_dir(log_root, "20261224_100000_c1", managed=True, age_days=2, payload_bytes=1024)
    _make_session_dir(log_root, "20261225_100000_c2", managed=True, age_days=1, payload_bytes=1024)
    res_cnt = run_log_cleanup(
        policy={"max_age_days": 0, "include_legacy_timestamped": False},
        dry_run=False,
        trigger="test_count",
        log_root=log_root,
    )
    assert "20261224_100000_c1" in res_cnt["removed_sessions"] or "20261225_100000_c2" in res_cnt["removed_sessions"]


def test_active_session_shard_cap_and_optional_safety_events_cleanup(tmp_path: Path, monkeypatch) -> None:
    log_root = tmp_path / "hub_log"
    assets_root = tmp_path / "assets"
    se_dir = assets_root / "safety_events" / "MockBackend"
    rec_dir = assets_root / "recordings"
    se_dir.mkdir(parents=True)
    rec_dir.mkdir(parents=True)
    monkeypatch.delenv(ENV_SESSION_DIR, raising=False)
    monkeypatch.setenv(ENV_LOG_ROOT, str(log_root))

    # Create old & new safety_events and an old .mcap recording (must NEVER be deleted)
    old_se = se_dir / "old_event.csv"
    new_se = se_dir / "new_event.csv"
    old_mcap = rec_dir / "important.mcap"
    old_se.write_bytes(b"a" * 2048)
    new_se.write_bytes(b"b" * 2048)
    old_mcap.write_bytes(b"m" * 4096)
    old_ts = time.time() - 40 * 86400.0
    os.utime(old_se, (old_ts, old_ts))
    os.utime(old_mcap, (old_ts, old_ts))

    try:
        active = init_hub_logging(component="shard_cap", backend="mock", log_root=log_root, attach_uvicorn=False, force_new_session=True)
        # Create rotated shards inside active session
        (active / "health.jsonl.2").write_bytes(b"h" * 60_000)
        (active / "health.jsonl.1").write_bytes(b"h" * 60_000)
        (active / "events.jsonl.1").write_bytes(b"e" * 60_000)
        (active / "errors.log.1").write_bytes(b"E" * 30_000)
        inc_file = active / "incidents" / "INC-001" / "summary.json"
        inc_file.parent.mkdir(parents=True, exist_ok=True)
        inc_file.write_text('{"incident_id":"INC-001"}', encoding="utf-8")

        # Default clean_safety_events=False must preserve old_se
        res1 = run_log_cleanup(
            policy={"max_age_days": 14, "keep_sessions": 0, "clean_safety_events": False, "active_session_cap_ratio": 0.5},
            max_total_bytes_override=180_000,
            dry_run=False,
            trigger="test_shard",
            log_root=log_root,
            assets_root=assets_root,
        )
        # Cap is 90_000; health.jsonl.* recycled first, errors.log.1 and incidents preserved
        assert f"{active.name}/health.jsonl.2" in res1["removed_shards"]
        assert f"{active.name}/health.jsonl.1" in res1["removed_shards"]
        assert (active / "errors.log").is_file()
        assert (active / "errors.log.1").is_file()
        assert (active / "events.jsonl").is_file()
        assert (active / "hub.log").is_file()
        assert inc_file.is_file()
        assert old_se.is_file()

        # Opt-in clean_safety_events=True deletes old_se ONLY, keeps new_se and old_mcap
        res2 = run_log_cleanup(
            policy={"max_age_days": 14, "keep_sessions": 0, "clean_safety_events": True},
            dry_run=False,
            trigger="test_se",
            log_root=log_root,
            assets_root=assets_root,
        )
        assert not old_se.exists()
        assert new_se.is_file()
        assert old_mcap.is_file()
        assert any("old_event.csv" in x for x in res2["removed_safety_files"])
    finally:
        shutdown_hub_logging()


def test_manual_single_batch_and_clear_all_closed_deletion(tmp_path: Path, monkeypatch) -> None:
    log_root = tmp_path / "hub_log"
    log_root.mkdir(parents=True)
    monkeypatch.delenv(ENV_SESSION_DIR, raising=False)
    monkeypatch.setenv(ENV_LOG_ROOT, str(log_root))

    manual = _make_session_dir(log_root, "can_recovery", managed=False, age_days=50, payload_bytes=1024)
    s1 = _make_session_dir(log_root, "20261220_010000_s1", managed=True, age_days=6, payload_bytes=2048)
    s2 = _make_session_dir(log_root, "20261221_010000_s2", managed=True, age_days=5, payload_bytes=2048)
    s3 = _make_session_dir(log_root, "20261222_010000_s3", managed=False, age_days=4, payload_bytes=2048)
    s_pin = _make_session_dir(log_root, "20261223_010000_pin", managed=True, age_days=3, payload_bytes=2048)
    (log_root / "latest").symlink_to(s3.name)

    set_session_pinned(s_pin.name, True, log_root=log_root)

    # Single delete refuses manual & pinned
    r_refuse = delete_log_sessions([manual.name, s_pin.name], log_root=log_root)
    assert r_refuse["deleted"] == []
    assert len(r_refuse["skipped"]) == 2

    # Deleting closed `latest` repoints symlink to another surviving session
    r_single = delete_log_sessions([s3.name], log_root=log_root)
    assert r_single["deleted"] == [s3.name]
    assert (log_root / "latest").is_symlink()
    assert (log_root / "latest").resolve() == s_pin.resolve()

    # Clear all closed deletes s1 & s2 while keeping pinned & manual archive
    r_all = delete_log_sessions(delete_all_closed=True, log_root=log_root)
    assert set(r_all["deleted"]) == {s1.name, s2.name}
    assert manual.is_dir() and s_pin.is_dir()

    stats = get_log_storage_stats(log_root=log_root)
    assert stats["manual_archive_count"] == 1
    assert stats["pinned_count"] == 1
    assert stats["deletable_count"] == 0


def test_gateway_periodic_scheduler_and_retention_apis_with_auth_guards(tmp_path: Path, monkeypatch) -> None:
    log_root = tmp_path / "hub_log"
    monkeypatch.delenv(ENV_SESSION_DIR, raising=False)
    monkeypatch.setenv(ENV_LOG_ROOT, str(log_root))

    manual = _make_session_dir(log_root, "offline_340", managed=False, age_days=100, payload_bytes=1024)
    expired = _make_session_dir(log_root, "20260101_000010_exp", managed=True, age_days=40, payload_bytes=2048)
    s_del = _make_session_dir(log_root, "20261224_000010_del", managed=True, age_days=2, payload_bytes=2048)

    save_retention_policy({"enabled": True, "max_age_days": 14, "keep_sessions": 30, "max_total_mb": 2048}, log_root=log_root)
    active_dir = init_hub_logging(component="gw_ret", backend="mock", log_root=log_root, attach_uvicorn=False, force_new_session=True)
    # Re-create expired session AFTER init startup sweep so we can prove the LIVE periodic scheduler deletes it
    expired2 = _make_session_dir(log_root, "20260101_000020_exp2", managed=True, age_days=40, payload_bytes=2048)
    assert not expired.exists()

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
        shm_prefix=f"t_ret_{tag}",
        socket_path=tmp_path / f"rt_ret_{tag}.sock",
    )
    gw_ctx.voice.tts.enabled = False
    gw_ctx.llm_router.active_backend = "mock"
    gw_ctx._retention_check_interval_override_s = 0.2
    gw_ctx.start()
    try:
        # Wait for live periodic background sweep to remove expired2
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and expired2.exists():
            time.sleep(0.05)
        assert not expired2.exists(), "periodic background scheduler did not clean expired session"
        assert manual.is_dir() and active_dir.is_dir()

        client = TestClient(create_gateway_app(gw_ctx), client=("127.0.0.1", 50000))
        hdr = {"host": "127.0.0.1:8080", "origin": "http://127.0.0.1:8080"}

        # Remote simulation must be blocked (403)
        assert client.get("/api/logs/retention", headers={"x-rebot-simulate-remote": "1"}).status_code == 403
        assert client.post("/api/logs/retention", json={"max_age_days": 7}, headers={"x-rebot-simulate-remote": "1"}).status_code == 403
        assert client.delete(f"/api/logs/sessions/{s_del.name}", headers={"host": "127.0.0.1:8080"}).status_code == 403

        # Local GET & POST policy
        r_get = client.get("/api/logs/retention")
        assert r_get.status_code == 200
        assert r_get.json()["storage"]["last_sweep"]["trigger"] == "scheduled"

        r_post = client.post("/api/logs/retention", json={"max_age_days": 7, "check_interval_minutes": 15}, headers=hdr)
        assert r_post.status_code == 200
        assert r_post.json()["policy"]["max_age_days"] == 7

        # Pin / unpin & 409 conflict checks
        assert client.post(f"/api/logs/sessions/{s_del.name}/pin", json={"pinned": True}, headers=hdr).status_code == 200
        assert client.delete(f"/api/logs/sessions/{s_del.name}", headers=hdr).status_code == 409
        assert client.delete(f"/api/logs/sessions/{active_dir.name}", headers=hdr).status_code == 409
        assert client.delete(f"/api/logs/sessions/{manual.name}", headers=hdr).status_code == 409
        assert client.post(f"/api/logs/sessions/{manual.name}/pin", json={"pinned": True}, headers=hdr).status_code == 409

        # Unpin then delete
        assert client.post(f"/api/logs/sessions/{s_del.name}/pin", json={"pinned": False}, headers=hdr).status_code == 200
        r_dry = client.post("/api/logs/cleanup", json={"dry_run": True, "max_age_days": 1}, headers=hdr)
        assert r_dry.status_code == 200
        assert any(x["session_id"] == s_del.name for x in r_dry.json()["result"]["sessions_to_delete"])
        r_clean = client.post("/api/logs/cleanup", json={"dry_run": False, "max_age_days": 1}, headers=hdr)
        assert r_clean.status_code == 200
        assert s_del.name in r_clean.json()["result"]["removed_sessions"]

        # Batch endpoint skips protected manual archive
        r_batch = client.post("/api/logs/sessions/delete_batch", json={"session_ids": [manual.name]}, headers=hdr)
        assert r_batch.status_code == 200
        assert r_batch.json()["deleted"] == [] and len(r_batch.json()["skipped"]) == 1
    finally:
        gw_ctx.stop()
        mark_session_clean_shutdown("test_done", session_dir=active_dir)
        shutdown_hub_logging()


def test_cli_logs_policy_and_clean(tmp_path: Path, monkeypatch) -> None:
    import rebot_cli

    log_root = tmp_path / "hub_log"
    log_root.mkdir(parents=True)
    monkeypatch.delenv(ENV_SESSION_DIR, raising=False)
    monkeypatch.setenv(ENV_LOG_ROOT, str(log_root))

    manual = _make_session_dir(log_root, "can_recovery", managed=False, age_days=100, payload_bytes=1024)
    old_s = _make_session_dir(log_root, "20260101_000001_cli_old", managed=True, age_days=30, payload_bytes=2048)
    new_s = _make_session_dir(log_root, "20261226_000001_cli_new", managed=True, age_days=0.2, payload_bytes=2048)
    (log_root / "latest").symlink_to(new_s.name)

    runner = CliRunner()
    r1 = runner.invoke(rebot_cli.app, ["logs", "policy", "--days", "7", "--keep", "10", "--max-mb", "512", "--interval-min", "15", "--json"])
    assert r1.exit_code == 0, r1.output
    pol = json.loads(r1.stdout)["policy"]
    assert pol["max_age_days"] == 7 and pol["keep_sessions"] == 10 and pol["max_total_mb"] == 512 and pol["check_interval_minutes"] == 15

    r_dry = runner.invoke(rebot_cli.app, ["logs", "clean", "--dry-run", "--json"])
    assert r_dry.exit_code == 0, r_dry.output
    dry_doc = json.loads(r_dry.stdout)
    assert any(x["session_id"] == old_s.name for x in dry_doc["sessions_to_delete"])
    assert old_s.is_dir()

    # Pin protects old_s from CLI policy clean
    assert runner.invoke(rebot_cli.app, ["logs", "clean", "--pin", old_s.name, "--json"]).exit_code == 0
    r_run_pin = runner.invoke(rebot_cli.app, ["logs", "clean", "--yes", "--json"])
    assert r_run_pin.exit_code == 0
    assert old_s.is_dir()

    # Unpin then clean via policy
    assert runner.invoke(rebot_cli.app, ["logs", "clean", "--unpin", old_s.name, "--json"]).exit_code == 0
    r_run = runner.invoke(rebot_cli.app, ["logs", "clean", "--yes", "--json"])
    assert r_run.exit_code == 0
    assert old_s.name in json.loads(r_run.stdout)["removed_sessions"]
    assert not old_s.exists()
    assert new_s.is_dir() and manual.is_dir()

    # Clear all closed via CLI
    r_all = runner.invoke(rebot_cli.app, ["logs", "clean", "--all-closed", "--yes", "--json"])
    assert r_all.exit_code == 0
    assert new_s.name in json.loads(r_all.stdout)["deleted"]
    assert manual.is_dir()
