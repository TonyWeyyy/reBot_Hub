"""Tests for Visual Grasp x 3D Digital Twin integration: rehearsal planner, point cloud API, candidate select, and Agent routing."""

from __future__ import annotations

import base64
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from rebot_contracts import (
    DetectedObject,
    ExecutionMode,
    GraspCandidate,
    get_hub_root,
    load_profile,
)
from rebot_core import (
    BeliefStore,
    HubRuntimeBridge,
    PluginExecutionContext,
    VramSlotManager,
)
from rebot_core.vision_grasp_config import VisionGraspConfigStore
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_grasp_plugins import build_twin_grasp_rehearsal
from rebot_grasp_plugins.grasp_planner import plan_grasp_candidates


def _profile_path() -> Path:
    return get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


def _make_gateway_ctx(tmp_path: Path, monkeypatch: Any, tag_prefix: str) -> ReBotGatewayContext:
    cfg_file = tmp_path / f"{tag_prefix}_vg.json"
    monkeypatch.setattr("rebot_core.vision_grasp_config.default_vision_grasp_config_path", lambda: cfg_file)
    tag = f"{tag_prefix}_{uuid.uuid4().hex[:6]}"
    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=tag,
        socket_path=tmp_path / f"{tag}.sock",
    )
    ctx.vision_grasp_config = VisionGraspConfigStore(cfg_file)
    ctx.llm_router.keys_file = tmp_path / "llm_keys.json"
    return ctx


def _make_runtime(
    tmp_path: Path,
    tag_prefix: str,
    *,
    vision_config_store: VisionGraspConfigStore | None = None,
) -> tuple[HubRuntimeBridge, PluginExecutionContext]:
    prof = load_profile(_profile_path())
    prof.primary_robot().calibration_status.handeye_stale = False
    tag = f"{tag_prefix}_{uuid.uuid4().hex[:6]}"
    belief = BeliefStore()
    vram = VramSlotManager(probe_gpu=False)
    bridge = HubRuntimeBridge(
        prof,
        belief,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        shm_prefix=tag,
        socket_path=tmp_path / f"rt_{tag}.sock",
    )
    bridge.start()
    time.sleep(0.15)
    ctx = PluginExecutionContext(
        bridge=bridge,
        belief=belief,
        profile=prof,
        vram=vram,
        execution_mode=ExecutionMode.SIM_RUN,
        vision_config_store=vision_config_store,
    )
    return bridge, ctx


def _seed_objects_and_plan(ctx: PluginExecutionContext) -> list[GraspCandidate]:
    cup = DetectedObject(
        obj_id=1,
        label="cup",
        confidence=0.93,
        color_tag="blue",
        position_base_m=(0.28, 0.05, 0.06),
        size_3d_m=(0.065, 0.065, 0.095),
        fragility_hint="L3_soft",
    )
    box = DetectedObject(
        obj_id=2,
        label="box",
        confidence=0.91,
        color_tag="yellow",
        position_base_m=(0.25, -0.14, 0.05),
        size_3d_m=(0.11, 0.11, 0.07),
        fragility_hint="L4_standard",
    )
    ctx.belief.update_detections([cup, box])
    res = plan_grasp_candidates(ctx, {"target": "cup", "algorithm": "obb", "exclude_destination": "box"})
    assert res.ok
    return list(ctx.belief.grasp_candidates)


def test_build_twin_grasp_rehearsal_pick_and_place(tmp_path: Path) -> None:
    cfg = VisionGraspConfigStore(tmp_path / "vg.json")
    cfg.update({"selected_target": "cup", "destination": "box", "action_mode": "pick_and_place", "motion_speed": "fast"})
    bridge, ctx = _make_runtime(tmp_path, "reh_unit", vision_config_store=cfg)
    try:
        cands = _seed_objects_and_plan(ctx)
        assert len(cands) >= 1

        q_before = list(bridge.read_joint_state().q_act_rad)
        out = build_twin_grasp_rehearsal(ctx, {"mode": "pick_and_place", "target": "cup", "destination": "box"})
        assert out["ok"] is True
        reh = out["rehearsal"]
        assert reh["mode"] == "pick_and_place"
        assert reh["target_label"] == "cup"
        assert reh["destination"] == "box"
        assert reh["total_duration_s"] > 0.5
        assert len(reh["tcp_path_pick"]) >= 10
        assert len(reh["tcp_path_place"]) >= 10
        stages = {f["stage"] for f in reh["frames"]}
        assert {"pregrasp", "grasp", "close", "lift", "transit", "place", "open", "retreat"}.issubset(stages)
        assert any(f["holding"] is True for f in reh["frames"])
        assert reh["frames"][0]["holding"] is False
        assert reh["frames"][-1]["holding"] is False
        sc = reh["safety_check"]
        assert isinstance(sc["passed"], bool)
        assert sc["ik_max_pos_err_mm"] < 30.0
        # Ensure rehearsal never moves robot joints
        q_after = list(bridge.read_joint_state().q_act_rad)
        assert np.allclose(q_before, q_after, atol=1e-4)
        assert ctx.belief.twin_rehearsal is not None
        assert len(ctx.belief.shadow_trajectory) == len(reh["frames"])
    finally:
        bridge.stop()


def test_gateway_rehearse_select_pointcloud_and_execute(tmp_path: Path, monkeypatch: Any) -> None:
    ctx = _make_gateway_ctx(tmp_path, monkeypatch, "gw_twin")
    ctx.start()
    ctx.world_watcher.stop()
    try:
        app = create_gateway_app(ctx)
        client = TestClient(app)
        pctx = PluginExecutionContext(
            bridge=ctx.bridge,
            belief=ctx.belief,
            profile=ctx.profile,
            vram=ctx.vram,
            execution_mode=ExecutionMode.SIM_RUN,
            vision_config_store=ctx.vision_grasp_config,
        )
        cands = _seed_objects_and_plan(pctx)
        assert len(cands) >= 1
        # Add a distinct second candidate so select_grasp swaps away from index 0
        alt_cand = cands[0].model_copy(update={"grasp_id": "g_manual_alt_2", "score": 0.77})
        ctx.belief.update_grasps([cands[0], alt_cand], cands[0])

        # 1. Rehearse endpoint
        r_reh = client.post(
            "/api/vision_grasp/rehearse",
            json={"target": "cup", "destination": "box", "mode": "pick_and_place", "motion_speed": "standard"},
        )
        assert r_reh.status_code == 200
        d_reh = r_reh.json()
        assert d_reh["ok"] is True
        assert d_reh["rehearsal"]["grasp_id"] == cands[0].grasp_id

        # 2. Select alternate 3D candidate grasp -> updates selected_grasp & rebuilds rehearsal
        r_sel = client.post(
            "/api/vision_grasp/select_grasp",
            json={"grasp_id": "g_manual_alt_2", "rebuild_rehearsal": True},
        )
        assert r_sel.status_code == 200
        d_sel = r_sel.json()
        assert d_sel["ok"] is True
        assert d_sel["selected_grasp"]["grasp_id"] == "g_manual_alt_2"
        assert d_sel["rehearsal"]["grasp_id"] == "g_manual_alt_2"

        # 3. GET /api/twin/pointcloud base64 Float32 + Uint8 decode
        r_pc = client.get("/api/twin/pointcloud?max_points=2500")
        assert r_pc.status_code == 200
        d_pc = r_pc.json()
        assert d_pc["ok"] is True
        assert 1 <= d_pc["count"] <= 2500
        pts = np.frombuffer(base64.b64decode(d_pc["positions_b64"]), dtype="<f4").reshape(-1, 3)
        cols = np.frombuffer(base64.b64decode(d_pc["colors_b64"]), dtype=np.uint8).reshape(-1, 3)
        assert len(pts) == d_pc["count"]
        assert len(cols) == d_pc["count"]
        assert np.all(np.isfinite(pts))

        # 4. Save virtual Twin pose as default observation pose without free teach
        virt_q = [0.05, 0.72, 1.05, -0.95, 0.0, 0.0]
        r_pose = client.post(
            "/api/vision_grasp/pose/record_and_detect",
            json={"q_rad": virt_q, "auto_detect": False},
        )
        assert r_pose.status_code == 200
        d_pose = r_pose.json()
        assert d_pose["ok"] is True
        assert np.allclose(d_pose["observation_pose_rad"], virt_q, atol=1e-4)

        # 5. Execute exact rehearsed grasp_id with skip_replan=True
        r_exec = client.post(
            "/api/vision_grasp/execute",
            json={
                "target": "cup",
                "destination": "box",
                "mode": "pick_and_place",
                "grasp_id": "g_manual_alt_2",
                "skip_replan": True,
                "move_to_observe_first": False,
                "execution_mode": "SIM_RUN",
            },
        )
        assert r_exec.status_code == 200
        d_exec = r_exec.json()
        assert d_exec["ok"] is True
        # Rehearsal clears cleanly after real execution completes
        assert ctx.belief.twin_rehearsal is None

        # 6. Clear rehearsal endpoint works idempotently
        r_clr = client.post("/api/vision_grasp/clear_rehearsal", json={})
        assert r_clr.status_code == 200
        assert r_clr.json()["ok"] is True
    finally:
        ctx.stop()


def test_agent_twin_rehearse_intent_routing(tmp_path: Path, monkeypatch: Any) -> None:
    ctx = _make_gateway_ctx(tmp_path, monkeypatch, "agent_twin")
    ctx.start()
    ctx.world_watcher.stop()
    try:
        pctx = PluginExecutionContext(
            bridge=ctx.bridge,
            belief=ctx.belief,
            profile=ctx.profile,
            vram=ctx.vram,
            execution_mode=ExecutionMode.SIM_RUN,
            vision_config_store=ctx.vision_grasp_config,
        )
        _seed_objects_and_plan(pctx)

        resp = ctx.agent.handle_chat(
            "在数字孪生里预演抓取 cup 放到 box",
            execution_mode=ExecutionMode.REAL_DRY_RUN,
        )
        assert resp.reflex_action == "visual_grasp_twin_rehearse"
        assert resp.extra.get("open_panel") == "twin"
        assert resp.approval_card is not None
        assert "grasp_rehearse_twin" in resp.approval_card.actions
        assert ctx.belief.twin_rehearsal is not None
        assert ctx.belief.twin_rehearsal["target_label"] == "cup"
        assert ctx.belief.twin_rehearsal["destination"] == "box"
    finally:
        ctx.stop()
