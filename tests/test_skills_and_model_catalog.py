"""Verification for the expanded robotics library and 25-model 2026 multi-provider LLM catalog."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

from rebot_agent import MODEL_CATALOG, MultiBackendLLMRouter, SkillLoader
from rebot_contracts import get_hub_root
from rebot_core import PluginRegistry
from rebot_gateway import ReBotGatewayContext, create_gateway_app


def test_all_skills_valid_and_backed_by_registered_plugins() -> None:
    loader = SkillLoader()
    registry = PluginRegistry()
    registry.discover_builtin_plugins()
    known_plugins = {m.id for m in registry.list_manifests()}

    skills = loader.list_skills()
    assert len(skills) >= 23

    categories = {s.category for s in skills}
    assert {"抓取搬运", "力控作业", "感知巡检", "安全动作", "标定运维"}.issubset(categories)

    for sk in skills:
        assert sk.has_workflow, f"Skill {sk.name} missing workflow.yaml"
        wf = loader.load_workflow(sk.name)
        ids = {n.id for n in wf.nodes}
        assert ids and "" not in ids and len(ids) == len(wf.nodes), sk.name
        if sk.name == "cartesian_impedance":
            start, = wf.nodes
            assert start.plugin == "force.cartesian_impedance"
            assert start.params["action"] == "start" and start.params["move_to_home"] is True
        if sk.name == "pick_and_place_tactile":
            plugins = [n.plugin for n in wf.nodes]
            assert plugins.index("grasp.execute_pick") < plugins.index("grasp.execute_place")
        for node in wf.nodes:
            assert all(x is None or x in ids for x in (node.next, node.on_success, node.on_failure)), sk.name
            if node.kind not in ("action", "pipeline_stage"):
                continue
            assert node.plugin in known_plugins, f"Skill {sk.name} references unknown plugin '{node.plugin}'"

    # Verify clean Habit-tier trigger routing without regressions or collisions
    assert loader.match_habit_skill("抓取蓝色杯子放到托盘，轻一点").name == "pick_and_place_tactile"
    assert loader.match_habit_skill("帮我轻柔抓取这个易碎鸡蛋").name == "fragile_gentle_pick_place"
    assert loader.match_habit_skill("整理桌面分类收纳一下").name == "tabletop_bin_sorting"
    assert loader.match_habit_skill("把杯子递给我").name == "safe_handover_to_human"
    assert loader.match_habit_skill("执行桌面恒力擦拭").name == "compliant_wipe_surface"
    assert loader.match_habit_skill("开机自检安全检查").name == "preflight_safety_check"
    assert loader.match_habit_skill("测试夹爪开合自检").name == "gripper_cycle_check"
    assert loader.match_habit_skill("帮我自动调参 kp kd").name == "calibrate_and_autotune"


def test_2026_model_catalog_zero_deprecated_gemini_and_key_persistence(tmp_path: Path) -> None:
    keys_file = tmp_path / "llm_keys.json"
    router = MultiBackendLLMRouter(keys_file=keys_file)

    assert len(MODEL_CATALOG) >= 24
    model_ids = {m.model_id for m in MODEL_CATALOG}

    # Zero deprecated legacy gemini-2.5 models in catalog
    assert not any(mid.startswith("gemini-2.5") for mid in model_ids)
    # Latest 2026 Gemini 4 / 3.8 + DeepSeek + Kimi + Qwen3 + GLM + Doubao + OpenAI + Claude present
    for expected in (
        "gemini-4-hydrogen",
        "gemini-4-argon",
        "gemini-4-neon",
        "gemini-4-carbon",
        "gemini-3.8-flash",
        "deepseek-flash",
        "deepseek-v4-pro",
        "k3.1-pro",
        "k3.1-pro-highspeed",
        "qwen3-vl-235b-a22b-instruct",
        "glm-5.4",
        "doubao-seed-2-1-pro-260915",
        "gpt-6.2-sol",
        "claude-sonnet-5-5",
    ):
        assert expected in model_ids, f"Missing expected 2026 model_id: {expected}"

    # Backward-compatible aliases still resolve cleanly
    assert router.set_backend("gemini") == "gemini_4_hydrogen"
    assert router.set_backend("deepseek") == "deepseek_flash"
    assert router.set_backend("kimi") == "kimi_k31_pro"
    assert router.set_backend("dashscope") == "qwen3_vl_235b"
    assert router.set_backend("claude") == "claude_sonnet_55"

    # Key persistence & reload (0600 file, never returns raw key in list_providers)
    res = router.configure_provider("deepseek", api_key="sk-test-deepseek-123456789")
    assert res["ok"] and res["configured"]
    assert keys_file.is_file()
    router2 = MultiBackendLLMRouter(keys_file=keys_file)
    assert router2.status_dict()["has_deepseek_key"] is True
    ds_prov = next(p for p in router2.list_providers() if p["provider_id"] == "deepseek")
    assert ds_prov["configured"] is True
    assert "123456789" not in ds_prov["key_preview"]


def test_gateway_models_and_skills_endpoints(tmp_path: Path) -> None:
    hub_root = get_hub_root()
    prof_copy = tmp_path / "profile.yaml"
    shutil.copy2(hub_root / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml", prof_copy)
    uid = uuid.uuid4().hex[:8]
    ctx = ReBotGatewayContext(
        prof_copy,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        port=18195,
        recordings_dir=tmp_path / "mcap",
        datasets_root=tmp_path / "datasets",
        rl_checkpoints_root=tmp_path / "rl",
        shm_prefix=f"rebot_mc_{uid}",
        socket_path=tmp_path / f"rt_{uid}.sock",
        split_rt_process=False,
    )
    ctx.llm_router.keys_file = tmp_path / "llm_keys.json"
    ctx.start()
    try:
        client = TestClient(create_gateway_app(ctx))
        r_sk = client.get("/api/skills")
        assert r_sk.status_code == 200
        skills = r_sk.json()["skills"]
        assert len(skills) >= 15
        assert all("category" in s and s["workflow"] for s in skills)

        r_m = client.get("/api/agent/models")
        assert r_m.status_code == 200
        data = r_m.json()
        assert len(data["models"]) >= 24
        assert any(m["id"] == "gemini_4_hydrogen" for m in data["models"])
        assert any(m["id"] == "deepseek_v4_pro" for m in data["models"])
        assert any(m["id"] == "kimi_k31_pro" for m in data["models"])

        r_sw = client.post("/api/agent/backend", json={"backend": "kimi_k31_pro"})
        assert r_sw.status_code == 200
        assert r_sw.json()["llm"]["active_backend"] == "kimi_k31_pro"
        assert r_sw.json()["llm"]["active_label"] == "Kimi K3.1 Pro"

        r_cfg = client.post(
            "/api/agent/models/config",
            json={"provider_id": "kimi", "api_key": "sk-kimi-demo-987654321"},
        )
        assert r_cfg.status_code == 200
        assert r_cfg.json()["configured"] is True
        assert r_cfg.json()["llm"]["has_kimi_key"] is True

        # Connectivity test endpoint works cleanly for offline mock & unconfigured provider
        r_test_mock = client.post("/api/agent/models/test", json={"backend": "mock"})
        assert r_test_mock.status_code == 200 and r_test_mock.json()["ok"] is True
        r_test_nokey = client.post("/api/agent/models/test", json={"backend": "claude_sonnet_55"})
        assert r_test_nokey.status_code == 200 and r_test_nokey.json()["ok"] is False
        assert "ANTHROPIC_API_KEY" in r_test_nokey.json()["error"]
        assert all(m.get("pricing_tier") for m in data["models"])
    finally:
        ctx.stop()
