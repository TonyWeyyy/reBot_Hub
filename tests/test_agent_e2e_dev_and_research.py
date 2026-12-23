"""Tests for upgraded ReBot Hub workbench, 8 Agent tool groups, research SSRF/fallbacks, and DevJobs."""
from __future__ import annotations

import json
import shutil
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from rebot_agent.assistant import Assistant
from rebot_agent.development import DevJobs, _file_sha, checked_path, run_check
from rebot_agent.knowledge import Knowledge
from rebot_agent.llm_router import LLMToolTurnResult, MultiBackendLLMRouter, ToolCallRequest
from rebot_agent import research
from rebot_contracts import ExecutionMode, get_hub_root, load_profile
from rebot_contracts.grippers import TACTILE_ONLY_SKILLS, gripper_capabilities, skill_available
from rebot_gateway import workbench
from rebot_urdf_studio import assemble_urdf, build_and_sync_profile

ROOT = get_hub_root()


def _wait_job_done(jobs: DevJobs, job_id: str, timeout: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = jobs.status(job_id)
        if st["state"] != "running":
            return st
        time.sleep(0.2)
    raise AssertionError(f"Job {job_id} timed out")


def test_gripper_capabilities_and_3_tactile_skills_disabled():
    rigid = load_profile(workbench.by_id("b601_rs_gemini2_rigid_tactile"))
    soft = load_profile(workbench.by_id("b601_rs_gemini2_soft_tactile"))
    v13 = load_profile(workbench.by_id("b601_rs_workstation"))
    v13.assembly.end_effector = "tactile_gripper_v13"

    for prof in (rigid, soft):
        caps = gripper_capabilities(prof)
        assert caps["tactile"] is False
        assert set(caps["disabled_skills"]) == TACTILE_ONLY_SKILLS
        for sk in TACTILE_ONLY_SKILLS:
            assert skill_available(prof, sk) is False
        assert skill_available(prof, "open_vocab_pick_and_place") is True
        assert skill_available(prof, "tabletop_bin_sorting") is True

    v13_caps = gripper_capabilities(v13)
    assert v13_caps["tactile"] is True
    assert v13_caps["disabled_skills"] == []
    for sk in TACTILE_ONLY_SKILLS:
        assert skill_available(v13, sk) is True


def test_cad_content_hash_and_5_pose_preview(tmp_path):
    import trimesh

    stl_path = tmp_path / "part_visual.stl"
    hull_path = tmp_path / "part_collision_hull.stl"
    box1 = trimesh.creation.box(extents=[0.04, 0.04, 0.04])
    box1.export(stl_path)
    box1.convex_hull.export(hull_path)

    p1 = load_profile(workbench.by_id("b601_rs_gemini2_rigid_tactile"))
    p1.assembly.custom_attachments = [{
        "id": "cad_test_hash",
        "name": "测试方块",
        "parent_link": "link6",
        "mount_xyz_m": [0.0, 0.0, 0.25],
        "mount_rpy_rad": [0.0, 0.0, 0.0],
        "mass_kg": 0.05,
        "mesh_path": str(stl_path),
        "normalized_m": True,
    }]
    m1 = assemble_urdf(p1.assembly, output_base_dir=tmp_path / "out1")

    # Replace file content with slightly different geometry, same path & metadata.
    box2 = trimesh.creation.box(extents=[0.04, 0.04, 0.045])
    box2.export(stl_path)
    box2.convex_hull.export(hull_path)
    m2 = assemble_urdf(p1.assembly, output_base_dir=tmp_path / "out2")
    assert m1.assembly_hash != m2.assembly_hash

    # Verify preview produces structured conflict_details & Chinese changes_readable.
    base = load_profile(workbench.by_id("b601_rs_gemini2_rigid_tactile"))
    cand = base.model_copy(deep=True)
    cand.assembly.end_effector = "soft_gripper_tpu"
    cand.assembly.custom_attachments = [{
        "id": "cad_collide",
        "name": "干涉测试块",
        "parent_link": "link6",
        "mount_xyz_m": [0.0, 0.0, 0.0],
        "mount_rpy_rad": [0.0, 0.0, 0.0],
        "mass_kg": 0.05,
        "mesh_path": str(stl_path),
        "normalized_m": True,
    }]
    rep = workbench.preview(base, cand)
    assert rep["ok"] is False
    assert len(rep["conflict_details"]) >= 1
    first = rep["conflict_details"][0]
    assert first["attachment_id"] == "cad_collide"
    assert first["pose"] in {"零位", "HOME", "屈肘", "俯腕", "侧伸"}
    assert "penetration_mm" in first
    assert any(item["label"] == "末端夹爪" for item in rep["changes_readable"])
    assert "tactile" not in rep["recommended_calibrations"]


def test_agent_tool_groups_and_strict_mode_isolation():
    from rebot_agent.orchestrator import ReBotAgentOrchestrator
    from rebot_agent.tool_registry import EmbodiedToolRegistry

    prof = load_profile(workbench.by_id("b601_rs_gemini2_rigid_tactile"))

    class _DummyBridge:
        backend_name = "mock"

        def get_safety_status(self):
            return SimpleNamespace(
                active_mode=SimpleNamespace(name="IDLE"),
                motors_enabled=False,
                estop_latched=False,
                m6_fault_latched=False,
                right_wall_verified=False,
            )

        def read_joint_state(self):
            return None

        def read_tactile(self):
            return None

    orch = SimpleNamespace(
        profile=prof,
        bridge=_DummyBridge(),
        belief=SimpleNamespace(scene_summary_text=lambda: "mock scene"),
        skill_loader=SimpleNamespace(list_skills=lambda: []),
        registry=SimpleNamespace(list_manifests=lambda: []),
        assistant=SimpleNamespace(knowledge=Knowledge(), jobs=SimpleNamespace(jobs={}, list_jobs=lambda: [])),
    )
    reg = EmbodiedToolRegistry(orch)

    # All 8 new tool groups must be registered.
    all_names = {sp.name for sp in reg.list_specs()}
    for expected in (
        "query_hub_features",
        "search_hub_knowledge",
        "read_project_file",
        "inspect_hardware_workbench",
        "diagnose_runtime_anomalies",
        "navigate_hub_panel",
        "search_public_web",
        "fetch_public_doc",
        "inspect_dev_jobs",
        "start_isolated_dev_job",
        "inspect_dev_job_review",
    ):
        assert expected in all_names

    for mode in ("help", "diagnose", "research"):
        offline_tools = {t["function"]["name"] for t in reg.get_tools_schema_for_mode(mode, allow_web=False)}
        assert "search_public_web" not in offline_tools
        assert "fetch_public_doc" not in offline_tools
        assert "start_isolated_dev_job" not in offline_tools
        for name in offline_tools:
            assert reg.risk_tier_for(name) == "L0_READ_ONLY"
        online_tools = {t["function"]["name"] for t in reg.get_tools_schema_for_mode(mode, allow_web=True)}
        assert "search_public_web" in online_tools
        assert "fetch_public_doc" in online_tools

    dev_tools = {t["function"]["name"] for t in reg.get_tools_schema_for_mode("develop")}
    assert "start_isolated_dev_job" in dev_tools
    assert "inspect_dev_job_review" in dev_tools

    # Verify read_project_file blocks sensitive paths & traversal.
    bad = reg.execute("read_project_file", {"path": "../secret.txt"})
    assert bad.ok is False
    bad_key = reg.execute("read_project_file", {"path": "configs/keys.json"})
    assert bad_key.ok is False
    good = reg.execute("read_project_file", {"path": "packages/rebot_contracts/src/rebot_contracts/grippers.py", "line_count": 20})
    assert good.ok is True
    assert "GRIPPERS" in good.data["content"]

    hw = reg.execute("inspect_hardware_workbench", {"include_combinations": True, "include_profiles": True})
    assert hw.ok is True
    assert hw.data["combinations_summary"]["total"] == 24
    assert hw.data["gripper_capabilities"]["tactile"] is False


def test_assistant_dual_track_react_tool_loop(tmp_path):
    from rebot_agent.tool_registry import EmbodiedToolRegistry

    prof = load_profile(workbench.by_id("b601_rs_gemini2_rigid_tactile"))
    router = MultiBackendLLMRouter(primary_backend="ollama", keys_file=tmp_path / "keys.json")
    router.has_live_llm = lambda: True  # type: ignore[method-assign]

    calls = []

    def fake_llm(messages, tools, on_token=None, on_thought=None):
        calls.append(len(tools))
        if len(calls) == 1:
            return LLMToolTurnResult(
                content="",
                tool_calls=[
                    ToolCallRequest(id="tc1", name="read_project_file", arguments={"path": "nonexistent/foo.py"}),
                    ToolCallRequest(id="tc2", name="inspect_hardware_workbench", arguments={"include_combinations": True}),
                ],
                backend_used="ollama",
            )
        return LLMToolTurnResult(
            content="已核查：当前为硬爪（无触觉），组合库共 24 种。未找到 nonexistent/foo.py。",
            backend_used="ollama",
        )

    router._test_tool_llm = fake_llm
    orch = SimpleNamespace(
        profile=prof,
        llm_router=router,
        bridge=SimpleNamespace(
            backend_name="mock",
            get_safety_status=lambda: SimpleNamespace(
                active_mode=SimpleNamespace(name="IDLE"),
                motors_enabled=False,
                estop_latched=False,
                m6_fault_latched=False,
                right_wall_verified=False,
            ),
            read_joint_state=lambda: None,
            read_tactile=lambda: None,
        ),
        belief=SimpleNamespace(scene_summary_text=lambda: "empty"),
        skill_loader=SimpleNamespace(list_skills=lambda: []),
        registry=SimpleNamespace(list_manifests=lambda: []),
    )
    orch.assistant = Assistant(orch)
    orch.assistant.knowledge = Knowledge(root=ROOT, storage=tmp_path / "kb")
    orch.tool_registry = EmbodiedToolRegistry(orch)

    events = []
    resp = orch.assistant.answer("这个模块有没有实现碰撞检测？顺便确认当前硬件组合总数", "diagnose", {"session_id": "t1"}, events.append)
    assert "24 种" in resp.reply
    assert len(resp.extra["tool_calls"]) == 2
    assert resp.extra["tool_calls"][0]["ok"] is False
    assert resp.extra["tool_calls"][1]["ok"] is True
    assert resp.extra["suggested_note"]["category"] == "故障"
    assert any(e["type"] == "tool_call" for e in events)
    assert any(e["type"] == "tool_result" for e in events)


def test_research_ssrf_and_fake_ip(monkeypatch):
    # Direct private/loopback/link-local/bare fake-ip must be blocked.
    for blocked in (
        "https://127.0.0.1/",
        "https://[::1]/",
        "https://10.0.0.1/",
        "https://192.168.1.1/",
        "https://172.16.0.5/",
        "https://169.254.169.254/latest/meta-data/",
        "https://198.18.0.1/",
        "https://printer.local/",
        "https://localhost/",
        "http://example.com/",
    ):
        with pytest.raises(ValueError):
            research._validate_public_url(blocked)

    # A public domain resolving to TUN Fake-IP (198.18.x.x) MUST be allowed.
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, type=0: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.18.0.20", 443))],
    )
    host, ip = research._validate_public_url("https://arxiv.org/abs/2401.00001")
    assert host == "arxiv.org"
    assert ip == "198.18.0.20"

    # Zero-key fallback uses arXiv/GitHub/DDG gracefully.
    monkeypatch.setattr(research, "_load_config", lambda: {"search_url": "", "tavily_api_key": "", "brave_api_key": ""})
    monkeypatch.setattr(research, "_search_duckduckgo", lambda q, max_results=3: (_ for _ in ()).throw(ValueError("rate limited")))
    monkeypatch.setattr(research, "_search_arxiv", lambda q, max_results=3: [{"source": "https://arxiv.org/abs/1", "title": "[arXiv] Demo", "content": "ok", "provider": "arxiv"}])
    monkeypatch.setattr(research, "_search_github", lambda q, max_results=3: [{"source": "https://github.com/a/b", "title": "[GitHub] a/b", "content": "ok", "provider": "github"}])
    res = research.search("robot grasp algorithm 开源")
    assert {r["provider"] for r in res} == {"arxiv", "github"}


def test_devjobs_persistence_and_per_file_conflict(tmp_path):
    repo = tmp_path / "repo"
    (repo / "packages").mkdir(parents=True)
    (repo / "packages/target.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "packages/unrelated.py").write_text("y = 1\n", encoding="utf-8")

    storage = tmp_path / "store"
    jobs = DevJobs(None, storage=storage)
    jobs.root = repo

    target_sha = _file_sha("x = 1\n")
    jobs.jobs["j1"] = {
        "id": "j1",
        "goal": "edit target",
        "state": "review",
        "created": time.time(),
        "updated": time.time(),
        "plan": ["read", "edit"],
        "events": ["ready"],
        "checks": [{"check": "python", "ok": True, "output": ""}],
        "diff": "-x = 1\n+x = 2\n",
        "risk": [],
        "dependencies": [],
        "changes": {"packages/target.py": "x = 2\n"},
        "base_hashes": {"packages/target.py": target_sha},
        "revision": "rev1",
        "summary": "updated x",
        "cancel": threading.Event(),
    }
    jobs._persist(jobs.jobs["j1"])

    # Simulate a running job interrupted by restart.
    jobs.jobs["j_run"] = {
        "id": "j_run", "goal": "crashed", "state": "running", "created": time.time(), "updated": time.time(),
        "plan": [], "events": [], "checks": [], "diff": "", "risk": [], "dependencies": [],
        "changes": {}, "base_hashes": {}, "revision": "", "summary": "", "cancel": threading.Event(),
    }
    jobs._persist(jobs.jobs["j_run"])

    # Restart manager from SQLite.
    reloaded = DevJobs(None, storage=storage)
    reloaded.root = repo
    assert reloaded.status("j_run")["state"] == "failed"
    assert reloaded.status("j1")["state"] == "review"

    # Unrelated file edited on host MUST NOT block merging target.py.
    (repo / "packages/unrelated.py").write_text("y = 999\n", encoding="utf-8")
    reloaded.decide("j1", "apply", "rev1")
    assert (repo / "packages/target.py").read_text(encoding="utf-8") == "x = 2\n"
    assert (repo / "packages/unrelated.py").read_text(encoding="utf-8") == "y = 999\n"

    # Target file conflict MUST block merging and keep diff intact.
    reloaded.jobs["j2"] = {
        **reloaded.jobs["j1"],
        "id": "j2",
        "state": "review",
        "base_hashes": {"packages/target.py": target_sha},
        "revision": "rev2",
        "cancel": threading.Event(),
    }
    reloaded._persist(reloaded.jobs["j2"])
    with pytest.raises(ValueError, match="target.py"):
        reloaded.decide("j2", "apply", "rev2")
    assert reloaded.status("j2")["state"] == "review"
    assert reloaded.status("j2")["diff"]


def _seq_router(steps: list[str]):
    state = {"i": 0}
    def _call(**kw):
        idx = min(state["i"], len(steps) - 1)
        state["i"] += 1
        return LLMToolTurnResult(content=steps[idx], backend_used="mock")
    return SimpleNamespace(chat_with_tools_stream=_call)


@pytest.mark.skipif(not shutil.which("bwrap") or not (ROOT / "apps/node_modules").is_dir(), reason="bwrap deps missing")
def test_devjobs_e2e_three_task_types_in_bwrap(tmp_path):
    """Run all 3 Phase 4 task types end-to-end in isolated Bubblewrap sandbox."""
    # Task 1: New skill + pytest test (using minimal isolated repo copy).
    repo1 = tmp_path / "repo_skill"
    (repo1 / "skills").mkdir(parents=True)
    (repo1 / "tests").mkdir()
    (repo1 / "packages/rebot_contracts/src").mkdir(parents=True)
    shutil.copytree(ROOT / "packages/rebot_contracts/src/rebot_contracts", repo1 / "packages/rebot_contracts/src/rebot_contracts")

    steps_1 = [
        json.dumps({"plan": ["创建技能 SKILL.md 与 workflow.yaml", "编写 pytest 校验", "完成检查"]}),
        json.dumps({"edits": [
            {
                "path": "skills/demo_wave/SKILL.md",
                "new": "---\nname: demo_wave\ntitle: 示例挥手\ncategory: 安全动作\ndescription: 示例技能\ntriggers: [\"示例挥手\"]\nrisk_tier: L1_SIM_OR_FILTER\n---\n\n# 示例挥手\n",
            },
            {
                "path": "skills/demo_wave/workflow.yaml",
                "new": "graph_id: demo_wave\nnodes:\n  - id: step1\n    kind: action\n    plugin: teleop.move_ready\n",
            },
            {
                "path": "tests/test_demo_wave.py",
                "new": "from pathlib import Path\ndef test_skill_exists():\n    assert Path('skills/demo_wave/SKILL.md').is_file()\n",
            },
        ], "checks": ["skills", "tests/test_demo_wave.py"]}),
    ]
    router1 = _seq_router(steps_1)
    jobs1 = DevJobs(router1, storage=tmp_path / "s1")
    jobs1.root = repo1
    (repo1 / ".envs").mkdir()
    (repo1 / ".envs/hub").symlink_to(ROOT / ".envs/hub")
    (repo1 / "apps").mkdir()
    (repo1 / "apps/node_modules").symlink_to(ROOT / "apps/node_modules")

    jid1 = jobs1.start("新增 demo_wave 技能与测试")
    st1 = _wait_job_done(jobs1, jid1)
    assert st1["state"] == "review", st1
    assert all(c["ok"] for c in st1["checks"]), st1["checks"]
    jobs1.decide(jid1, "apply", st1["revision"])
    assert (repo1 / "skills/demo_wave/SKILL.md").is_file()

    # Task 2: New frontend component verified by typecheck + web Vite build.
    repo2 = tmp_path / "repo_web"
    shutil.copytree(ROOT / "apps/packages", repo2 / "apps/packages")
    shutil.copytree(ROOT / "apps/web", repo2 / "apps/web", ignore=shutil.ignore_patterns("dist", "node_modules"))
    (repo2 / ".envs").mkdir()
    (repo2 / ".envs/hub").symlink_to(ROOT / ".envs/hub")
    (repo2 / "apps/node_modules").symlink_to(ROOT / "apps/node_modules")

    steps_2 = [
        json.dumps({"plan": ["新增 DemoBadge.tsx", "执行 typecheck 与 web 构建"]}),
        json.dumps({"edits": [
            {"path": "apps/web/src/components/DemoBadge.tsx", "new": "export function DemoBadge() { return <span>Demo</span>; }\n"},
        ], "checks": ["typecheck", "web"]}),
    ]
    jobs2 = DevJobs(_seq_router(steps_2), storage=tmp_path / "s2")
    jobs2.root = repo2
    jid2 = jobs2.start("新增前端组件 DemoBadge")
    st2 = _wait_job_done(jobs2, jid2)
    assert st2["state"] == "review", st2
    assert all(c["ok"] for c in st2["checks"]), st2["checks"]

    # Task 3: Cross-layer Python + TypeScript fix with regression test.
    (repo2 / "packages").mkdir()
    (repo2 / "packages/helper.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo2 / "tests").mkdir()
    steps_3 = [
        json.dumps({"plan": ["修复 helper.py 加法 bug", "补回归测试与前端常量"]}),
        json.dumps({"edits": [
            {"path": "packages/helper.py", "old": "return a - b", "new": "return a + b"},
            {"path": "apps/web/src/components/HelperConst.ts", "new": "export const HELPER_FIXED = true;\n"},
            {"path": "tests/test_helper_fix.py", "new": "import sys\nsys.path.insert(0, 'packages')\nfrom helper import add\ndef test_add():\n    assert add(2, 3) == 5\n"},
        ], "checks": ["python", "typecheck", "tests/test_helper_fix.py"]}),
    ]
    jobs3 = DevJobs(_seq_router(steps_3), storage=tmp_path / "s3")
    jobs3.root = repo2
    jid3 = jobs3.start("修复跨前后端问题并回归测试")
    st3 = _wait_job_done(jobs3, jid3)
    assert st3["state"] == "review", st3
    assert all(c["ok"] for c in st3["checks"]), st3["checks"]
