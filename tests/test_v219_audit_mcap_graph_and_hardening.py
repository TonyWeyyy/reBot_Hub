"""Regression tests for v2.19:
1. MCAP delete / batch delete / download / active-recording protection / path traversal guard.
2. Idle force-tier target ADC sync in gateway snapshot & daemon `set_tactile_config`.
3. Composable plugin (38 total, 20 composable, `utility.wait`) & skill (10 composable / 16 non-composable) curation.
4. HybridTaskGraph `validate_graph` (reject non-composable multi-node, allow 1-node standalone & 2-node gravity pair,
   missing required params, non-loop cycle, physical-state warnings), `condition` bool coercion & `$` strip,
   `agent_replan` pause gate, and `fragile_gentle_pick_place` dry-run.
5. P0/P1 hardening: autotune real-blocked & mock-no-persist, WS LAN auth 4401, `/api/security/auth` local-only,
   `TcpPivotController` `close_gripper=False`, `sorting_config`/`skill_workspace_config` Y=-0.38 & English NL rule,
   `sorting_engine` 3D matching & rule tier, `mit_gain_autotuner` negative step sign, `lerobot_adapters` gripper norm.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from fastapi.testclient import TestClient

from rebot_agent import SkillLoader
from rebot_contracts import (
    DetectedObject,
    ExecutionMode,
    HybridTaskGraphSpec,
    TaskNodeSpec,
    get_hub_root,
    load_profile,
    v13,
)
from rebot_core import (
    BeliefStore,
    HubRuntimeBridge,
    HybridTaskGraphEngine,
    MCAPBlackboxReplayer,
    PluginExecutionContext,
    PluginRegistry,
    VramSlotManager,
)
from rebot_core.graph_contracts import (
    PLUGIN_CATALOG_META,
    SKILL_COMPOSABILITY,
    get_plugin_composability,
    get_skill_composability,
)
from rebot_core.skill_workspace_config import SkillWorkspaceConfigStore
from rebot_core.sorting_config import SortingConfigStore
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_grasp_plugins.sorting_engine import sorting_plan_batch
from rebot_mlops.canonical_store import CanonicalEpisodeFrame, CanonicalEpisodeMeta, CanonicalEpisodeStore
from rebot_mlops.lerobot_adapters import LeRobotV21Adapter, LeRobotV30Adapter, TactileExportMode
from rebot_rt_daemon.tcp_pivot import TcpPivotController

WORKSTATION_PROFILE = get_hub_root() / "configs/profiles/b601_rs_workstation.yaml"
MOCK_PROFILE = get_hub_root() / "configs/profiles/b601_rs_gemini305_soft_tactile.yaml"


def _make_mock_ctx(tmp_path: Path):
    prof = load_profile(MOCK_PROFILE)
    prof.primary_robot().calibration_status.handeye_stale = False
    prof.primary_robot().calibration_status.gravity_stale = False
    belief = BeliefStore()
    vram = VramSlotManager(probe_gpu=False)
    bridge = HubRuntimeBridge(prof, belief, backend="mock", mock_sensors=True, shm_prefix=f"t_v219_{uuid.uuid4().hex[:6]}")
    reg = PluginRegistry()
    reg.discover_builtin_plugins()
    return prof, belief, vram, bridge, reg


# ── 1. MCAP delete / batch delete / traversal / active protection ─────────────

def test_mcap_delete_batch_and_active_protection(tmp_path: Path) -> None:
    rep = MCAPBlackboxReplayer(recordings_dir=tmp_path)
    p1 = tmp_path / "rec_a.mcap"
    p2 = tmp_path / "rec_b.mcap"
    p3 = tmp_path / "rec_active.mcap"
    for p in (p1, p2, p3):
        p.write_bytes(b"MCAP_DUMMY_DATA")

    # Path traversal and non-.mcap must fail cleanly
    with pytest.raises(FileNotFoundError):
        rep.delete_recording("../etc/passwd")
    (tmp_path / "notes.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        rep.delete_recording("notes.txt")

    # Active recording cannot be deleted
    with pytest.raises(PermissionError):
        rep.delete_recording("rec_active.mcap", active_path=p3)
    assert p3.exists()

    # Single delete succeeds
    res_one = rep.delete_recording("rec_a.mcap")
    assert res_one["ok"]
    assert not p1.exists()

    # Batch delete deletes rec_b and skips rec_active
    res_batch = rep.delete_recordings(["rec_b.mcap", "rec_active.mcap", "missing.mcap"], active_path=p3)
    assert not p2.exists()
    assert p3.exists()
    assert "rec_b.mcap" in res_batch["deleted"]
    assert "rec_active.mcap" in res_batch["skipped_active"]
    assert "missing.mcap" in res_batch["not_found"]

    # Deleting after releasing active_path succeeds
    assert rep.delete_recording("rec_active.mcap")["ok"]
    assert not p3.exists()


# ── 2. Plugin & Skill Composability Curation + API Endpoints ──────────────────

def test_composability_catalog_counts_and_utility_wait(tmp_path: Path) -> None:
    prof, belief, vram, bridge, reg = _make_mock_ctx(tmp_path)
    try:
        assert len(reg.list_manifests()) == 38
        composable_plugins = [m.id for m in reg.list_manifests() if get_plugin_composability(m.id)["composable"]]
        assert len(composable_plugins) == 20
        assert set(composable_plugins) == set(PLUGIN_CATALOG_META.keys())
        assert "utility.wait" in {m.id for m in reg.list_manifests()}

        # utility.wait completes instantaneously in REAL_DRY_RUN
        ctx = PluginExecutionContext(bridge=bridge, belief=belief, profile=prof, vram=vram, execution_mode=ExecutionMode.REAL_DRY_RUN)
        wres = reg.execute_plugin("utility.wait", ctx, {"seconds": 1.0})
        assert wres.ok

        # Check all 26 builtin skills
        sreg = SkillLoader()
        skills = sreg.list_skills()
        composable_skills = [
            s.name for s in skills
            if get_skill_composability(s.name, workflow=(sreg.load_workflow(s.name) if s.has_workflow else None))["composable"]
        ]
        non_composable = [
            s.name for s in skills
            if not get_skill_composability(s.name, workflow=(sreg.load_workflow(s.name) if s.has_workflow else None))["composable"]
        ]
        assert len(composable_skills) == 10
        assert len(non_composable) == 16
        assert set(composable_skills) == {k for k, v in SKILL_COMPOSABILITY.items() if v.get("composable")}

        # Verify fragile_gentle_pick_place refactored away from force.compliant_place
        frag_wf = sreg.load_workflow("fragile_gentle_pick_place")
        node_refs = [n.plugin for n in frag_wf.nodes if n.plugin]
        assert "force.compliant_place" not in node_refs
        assert "grasp.execute_place" in node_refs

        eng = HybridTaskGraphEngine(reg, bridge, belief, prof, vram)
        frag_wf.execution_mode = ExecutionMode.REAL_DRY_RUN
        frag_run = eng.run_sync(frag_wf)
        assert frag_run["status"] == "succeeded"
    finally:
        bridge.stop()


# ── 3. Task Graph Validation, Condition Coercion, Agent Replan Gate ───────────

def test_task_graph_validation_and_runtime_semantics(tmp_path: Path) -> None:
    prof, belief, vram, bridge, reg = _make_mock_ctx(tmp_path)
    try:
        eng = HybridTaskGraphEngine(reg, bridge, belief, prof, vram, skill_loader=SkillLoader())

        # Single-node non-composable standalone skill is allowed
        g_single = HybridTaskGraphSpec(
            graph_id="g_single",
            title="single",
            nodes=[TaskNodeSpec(id="n1", kind="skill", skill_name="auto_tactile_zero_calib")],
        )
        v_single = eng.validate_graph(g_single)
        assert v_single["ok"], v_single

        # 2-node move_ready -> gravity calibration pair is allowed
        g_grav = HybridTaskGraphSpec(
            graph_id="g_grav",
            title="grav",
            nodes=[
                TaskNodeSpec(id="n1", kind="action", plugin="teleop.move_ready", next="n2"),
                TaskNodeSpec(id="n2", kind="action", plugin="calibration.auto_gravity_friction"),
            ],
        )
        assert eng.validate_graph(g_grav)["ok"]

        # Multi-node non-composable skill/plugin is rejected
        g_bad_comp = HybridTaskGraphSpec(
            graph_id="g_bad_comp",
            title="bad",
            nodes=[
                TaskNodeSpec(id="n1", kind="skill", skill_name="auto_tactile_zero_calib", next="n2"),
                TaskNodeSpec(id="n2", kind="action", plugin="utility.wait"),
            ],
        )
        v_bad = eng.validate_graph(g_bad_comp)
        assert not v_bad["ok"]
        assert any("不支持拼入多节点任务图" in e for e in v_bad["errors"])

        # Missing required param & non-loop cycle rejected
        g_cycle = HybridTaskGraphSpec(
            graph_id="g_cycle",
            title="cycle",
            nodes=[
                TaskNodeSpec(id="a", kind="action", plugin="utility.wait", next="b"),
                TaskNodeSpec(id="b", kind="action", plugin="teach.replay_path", next="a"),
            ],
        )
        v_cyc = eng.validate_graph(g_cycle)
        assert not v_cyc["ok"]
        assert any("path_name" in e for e in v_cyc["errors"])
        assert any("循环边" in w for w in v_cyc["warnings"])

        # Physical-state warning when plan_candidates lacks perception or safe_home runs while holding
        g_warn = HybridTaskGraphSpec(
            graph_id="g_warn",
            title="warn",
            nodes=[
                TaskNodeSpec(id="pc", kind="action", plugin="grasp.plan_candidates", next="p"),
                TaskNodeSpec(id="p", kind="action", plugin="grasp.execute_pick", next="h"),
                TaskNodeSpec(id="h", kind="action", plugin="teleop.safe_home"),
            ],
        )
        v_warn = eng.validate_graph(g_warn)
        assert any("感知" in w or "持有物体" in w for w in v_warn["warnings"])

        # Condition node strips leading '$' and coerces bool strings ("true"/"false")
        g_cond = HybridTaskGraphSpec(
            graph_id="g_cond",
            title="cond",
            nodes=[
                TaskNodeSpec(id="start", kind="action", plugin="utility.wait", params={"seconds": 0.01}, next="chk"),
                TaskNodeSpec(
                    id="chk",
                    kind="condition",
                    params={"key": "$start.ok", "op": "==", "value": "true"},
                    on_success="yes_branch",
                    on_failure="no_branch",
                ),
                TaskNodeSpec(id="yes_branch", kind="action", plugin="utility.wait", params={"seconds": 0.01}),
                TaskNodeSpec(id="no_branch", kind="action", plugin="utility.wait", params={"seconds": 0.01}),
            ],
        )
        g_cond.execution_mode = ExecutionMode.REAL_DRY_RUN
        run_c = eng.run_sync(g_cond)
        assert run_c["status"] == "succeeded"
        assert run_c["nodes"]["yes_branch"]["status"] == "succeeded"
        assert run_c["nodes"]["no_branch"]["status"] == "pending"

        # agent_replan pauses at gate and resumes on approve
        g_replan = HybridTaskGraphSpec(
            graph_id="g_replan",
            title="replan",
            execution_mode=ExecutionMode.REAL_DRY_RUN,
            nodes=[
                TaskNodeSpec(id="rp", kind="agent_replan", params={"reason": "人工复核"}, next="done"),
                TaskNodeSpec(id="done", kind="action", plugin="utility.wait", params={"seconds": 0.01}),
            ],
        )

        def _approve_soon() -> None:
            for _ in range(80):
                snap = eng.snapshot()
                if snap.get("status") == "paused" and snap.get("pending_card"):
                    eng.resume()
                    return
                time.sleep(0.02)

        t = threading.Thread(target=_approve_soon, daemon=True)
        t.start()
        run_rp = eng.run_sync(g_replan, timeout_s=5.0)
        t.join(timeout=2.0)
        assert run_rp["status"] == "succeeded"
        assert run_rp["nodes"]["done"]["status"] == "succeeded"
    finally:
        bridge.stop()


# ── 4. Gateway API Security, Autotune Guard, MCAP Endpoints & Idle ADC Sync ───

def test_gateway_security_mcap_and_idle_tactile_sync(tmp_path: Path) -> None:
    ctx = ReBotGatewayContext(
        WORKSTATION_PROFILE,
        backend="mock",
        mock_sensors=True,
        recordings_dir=tmp_path / "rec",
        datasets_root=tmp_path / "ds",
        rl_checkpoints_root=tmp_path / "rl",
        shm_prefix=f"t_gw_{uuid.uuid4().hex[:6]}",
        persist_profile_changes=False,
    )
    app = create_gateway_app(ctx)
    ctx.start()
    try:
        with TestClient(
            app,
            base_url=f"http://127.0.0.1:{ctx.port}",
            client=("127.0.0.1", 50000),
            headers={"origin": f"http://127.0.0.1:{ctx.port}"},
        ) as client:
            # /api/plugins & /api/skills carry composability metadata
            p_resp = client.get("/api/plugins").json()
            assert len(p_resp["plugins"]) == 38
            assert sum(1 for p in p_resp["plugins"] if p.get("composable")) == 20

            s_resp = client.get("/api/skills").json()
            assert sum(1 for s in s_resp["skills"] if s.get("composable")) == 10
            assert sum(1 for s in s_resp["skills"] if not s.get("composable")) == 16

            # /api/calib/autotune blocks backend=real and never mutates profile on mock
            orig_kp = [m.kp for m in ctx.profile.primary_robot().motors]
            at_mock = client.post("/api/calib/autotune", json={"backend": "mock", "apply_to_profile": True})
            assert at_mock.status_code == 200
            assert [m.kp for m in ctx.profile.primary_robot().motors] == orig_kp

            at_real = client.post("/api/calib/autotune", json={"backend": "real"})
            assert at_real.status_code == 400

            # Idle tactile force tier syncs target_force_adc accurately
            r_l1 = client.post("/api/tactile/config", json={"force_tier": "L1_ultra_fragile"})
            assert r_l1.status_code == 200
            snap_l1 = client.get("/api/state").json()
            assert snap_l1["tactile_guard"]["active_tier"] == "L1_ultra_fragile"
            assert snap_l1["tactile_guard"]["target_force_adc"] == float(v13.LEVELS["L1_ultra_fragile"]["effective"][0])

            r_auto = client.post("/api/tactile/config", json={"force_tier": "auto"})
            assert r_auto.status_code == 200
            snap_auto = client.get("/api/state").json()
            assert snap_auto["tactile_guard"]["auto_mode"] is True
            assert snap_auto["tactile_guard"]["target_force_adc"] is None

            # Gripper range exposed in /api/state
            assert "gripper_range" in snap_auto
            assert "closed_deg" in snap_auto["gripper_range"]
            assert "open_deg" in snap_auto["gripper_range"]

            # MCAP REST download & delete_batch
            mcap_dir = ctx.recorder.output_dir
            f_test = mcap_dir / "v219_api_test.mcap"
            f_test.write_bytes(b"API_MCAP_BYTES")
            dl = client.get("/api/mcap/v219_api_test.mcap/download")
            assert dl.status_code == 200
            assert dl.content == b"API_MCAP_BYTES"
            db = client.post("/api/mcap/delete_batch", json={"file_ids": ["v219_api_test.mcap"]})
            assert db.status_code == 200
            assert "v219_api_test.mcap" in db.json()["deleted"]
            assert not f_test.exists()

            # Non-loopback client blocked from /api/security/auth
            from starlette.testclient import TestClient as StarletteTC
            with StarletteTC(app, client=("192.168.1.99", 50000)) as remote_client:
                sec_r = remote_client.post("/api/security/auth", json={"auth_enforced": True})
                assert sec_r.status_code == 403

            # Non-loopback WS rejected with 4401 when auth_enforced=True and no token supplied
            ctx.auth_enforced = True
            with StarletteTC(app, client=("192.168.1.99", 50000)) as remote_client:
                with pytest.raises(Exception):
                    with remote_client.websocket_connect("/ws/twin_pose"):
                        pass
    finally:
        ctx.stop()


# ── 5. P0/P1 Unit Hardening Checks ───────────────────────────────────────────

def test_tcp_pivot_preserves_anchor_gripper_when_not_closing() -> None:
    from rebot_contracts import resolve_asset_path
    from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

    prof = load_profile(WORKSTATION_PROFILE)
    robot = prof.primary_robot()
    dyn = PinocchioDynamicsModel(
        resolve_asset_path(robot.assets.urdf),
        tcp_frame=robot.assets.tcp_frame or "gripper_end",
        joint_offset_rad=robot.joint_offset_rad,
    )
    ctrl = TcpPivotController(dyn)
    q0 = np.asarray(robot.home_joints_rad, dtype=np.float64)
    ctrl.set_anchor(q0, fb_gripper_deg=173.5)
    ctrl.configure({"close_gripper": False, "gripper_deg": None})
    assert ctrl._anchor_gripper_deg == pytest.approx(173.5, abs=0.1)


def test_sorting_and_workspace_y_bounds_and_english_nl_rule(tmp_path: Path) -> None:
    sc = SortingConfigStore(tmp_path / "sorting.json")
    sc.upsert_zone({"zone_id": "right_tray", "name": "right tray", "pos_m": [0.24, -0.36, 0.055], "kind": "vision_container"})
    zones = sc.snapshot()["zones"]
    rz = next(z for z in zones if z["zone_id"] == "right_tray")
    assert rz["pos_m"][1] == pytest.approx(-0.36, abs=1e-4)

    rules = sc.parse_nl_rules("put red cup into right tray")
    assert rules
    assert rules[0]["match_type"] == "label"
    assert rules[0]["match_value"] == "cup"
    assert rules[0]["target_zone_id"] == "right_tray"

    # sorting_plan_batch honors rule tier (L2_fragile for cup) & clamps slot_pos inside workspace bounds
    prof, belief, vram, bridge, reg = _make_mock_ctx(tmp_path)
    try:
        sc.upsert_zone({"zone_id": "edge_zone", "name": "edge", "pos_m": [0.48, -0.38, 0.055], "kind": "taught_zone"})
        sc.set_rules([{"match_type": "label", "match_value": "cup", "target_zone_id": "edge_zone", "force_tier": "L2_fragile", "priority": 99}], rule_mode="custom")
        belief.update_detections([
            DetectedObject(obj_id=1, label="cup", confidence=0.95, position_base_m=[0.25, 0.0, 0.05], bbox_size_m=[0.07, 0.07, 0.09]),
            DetectedObject(obj_id=2, label="cup", confidence=0.95, position_base_m=[0.30, 0.08, 0.05], bbox_size_m=[0.07, 0.07, 0.09]),
        ])
        pctx = PluginExecutionContext(
            bridge=bridge, belief=belief, profile=prof, vram=vram,
            execution_mode=ExecutionMode.REAL_DRY_RUN, sorting_config_store=sc,
        )
        res = sorting_plan_batch(pctx, {"rule_mode": "custom", "use_vlm": False})
        assert res.ok
        items = res.data["plan_items"]
        assert items and items[0]["force_tier"] == "L2_fragile"
        for it in items:
            sx, sy, sz = it["target_pos_m"]
            assert 0.10 <= sx <= 0.48
            assert -0.38 <= sy <= 0.42
            assert 0.03 <= sz <= 0.28
    finally:
        bridge.stop()

    wc = SkillWorkspaceConfigStore(tmp_path / "skill_ws.json")
    saved_vp = wc.update_panoramic_viewpoints([
        {"id": f"vp_{i}", "name": f"v{i}", "q_rad": [0.05 * i, 0.35, 0.37, 0.0, 0.0, 0.0]}
        for i in range(7)
    ])
    assert len(saved_vp["panoramic_viewpoints"]) == 7


def test_mit_gain_autotuner_negative_step_sign() -> None:
    from rebot_calib_plugins.mit_gain_autotuner import MITGainAutoTuner

    calls: list[float] = []

    class _FakeBackend:
        def send_mit(self, q, dq, kp, kd, tau_ff, grip):
            calls.append(float(q[0]))

        def read_feedback(self):
            return NS(q_act=np.zeros(6), dq_act=np.zeros(6), tau_act=np.zeros(6), t_mos_c=np.full(6, 30.0))

    prof = load_profile(WORKSTATION_PROFILE)
    tuner = MITGainAutoTuner(prof, _FakeBackend())
    tuner._run_single_joint_step(0, np.zeros(6), np.full(6, 10.0), np.full(6, 1.0), -5.0, pre_s=0.01, hold_s=0.02, ramp_s=0.01)
    assert min(calls) < -0.05


def test_lerobot_adapters_profile_gripper_normalization(tmp_path: Path) -> None:
    store = CanonicalEpisodeStore(tmp_path / "canonical")
    frames = [
        CanonicalEpisodeFrame(t_rel_s=0.0, q_act_rad=[0.0]*6, q_cmd_rad=[0.0]*6, tcp_pos_m=[0.2, 0.0, 0.2], gripper_deg=155.0),
        CanonicalEpisodeFrame(t_rel_s=0.1, q_act_rad=[0.0]*6, q_cmd_rad=[0.0]*6, tcp_pos_m=[0.2, 0.0, 0.2], gripper_deg=310.0),
    ]
    meta = CanonicalEpisodeMeta(
        episode_id="ep_test_01",
        task="pick_cup",
        fps=10.0,
        frame_count=2,
        duration_s=0.1,
        outcome="success",
        created_ts=time.time(),
    )
    store.save_episode(meta, frames)

    out_v21 = tmp_path / "v21"
    LeRobotV21Adapter().export(store, ["ep_test_01"], out_v21, tactile_mode=TactileExportMode.OMIT, gripper_closed_deg=0.0, gripper_open_deg=310.0)
    rows_v21 = [json.loads(line) for line in (out_v21 / "data/chunk-000/episode_000000.jsonl").read_text().splitlines() if line.strip()]
    assert rows_v21[0]["observation.state"][6] == pytest.approx(0.5, abs=1e-4)
    assert rows_v21[1]["observation.state"][6] == pytest.approx(1.0, abs=1e-4)

    out_v30 = tmp_path / "v30"
    LeRobotV30Adapter().export(store, ["ep_test_01"], out_v30, tactile_mode=TactileExportMode.SUMMARY_VECTOR, gripper_closed_deg=0.0, gripper_open_deg=310.0)
    info_v30 = json.loads((out_v30 / "meta/info.json").read_text())
    assert info_v30["features"]["observation.state"]["shape"] == [7]
    assert info_v30["features"]["observation.tactile"]["shape"] == [5]
