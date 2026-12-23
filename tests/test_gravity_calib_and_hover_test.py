"""Unit & integration tests for regularized gravity SysID, RT hot-reload, hover test, ReAct dedupe, and graph memory."""

from __future__ import annotations

import json
import math
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from rebot_agent import (
    EmbodiedReActEngine,
    LLMToolTurnResult,
    ToolCallRequest,
)
from rebot_calib_plugins.gravity_friction_sysid import (
    HOVER_TEST_DEFAULT_POSES,
    build_gravity_excitation_keyframes,
    compute_applied_gravity_bias,
    compute_applied_gravity_scale,
    compute_applied_payload_delta,
    compute_applied_static_delta,
    fit_gravity_and_friction,
    select_trim_probe_poses,
)
from rebot_contracts import (
    HARD_MAX_GRAVITY_BIAS_NM,
    HARD_MAX_PAYLOAD_DELTA_INERTIAL,
    HARD_MAX_STATIC_DELTA_TAU_NM,
    ControlMode,
    ExecutionMode,
    HybridTaskGraphSpec,
    TaskNodeSpec,
    get_assets_root,
    get_hub_root,
    resolve_asset_path,
)
from rebot_gateway import ReBotGatewayContext


def _copy_test_profile(tmp_path: Path) -> Path:
    src = get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"
    dst = tmp_path / "test_profile.yaml"
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return dst


def _make_mock_ctx(tmp_path: Path, *, persist_profile_changes: bool = False) -> ReBotGatewayContext:
    prof_path = _copy_test_profile(tmp_path)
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
        shm_prefix=f"t_grav_{tag}",
        socket_path=tmp_path / f"rt_grav_{tag}.sock",
        persist_profile_changes=persist_profile_changes,
    )
    ctx.llm_router.keys_file = tmp_path / "llm_keys.json"
    return ctx


def test_fit_gravity_regularization_protects_weak_wrist_axes(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 120
    t = np.linspace(0.0, 2.0 * np.pi, n)
    # J2..J4 strong excitation; J5 & J6 have near-zero gravity moments (<0.02 Nm)
    tg = np.column_stack(
        [
            np.zeros(n),
            3.2 * np.sin(t) + 1.4,
            2.1 * np.cos(t) + 0.8,
            0.55 * np.sin(2.0 * t) + 0.25,
            rng.normal(0.0, 0.008, size=n),
            rng.normal(0.0, 0.004, size=n),
        ]
    )
    dq = np.column_stack([0.28 * np.cos(t + j * 0.3) for j in range(6)])
    true_s = np.array([0.0, 1.03, 1.15, 1.18, 0.85, 0.0])
    tm = tg * true_s + 0.10 * np.tanh(dq / 0.03) + 0.06 * dq + rng.normal(0.0, 0.015, size=(n, 6))

    fit = fit_gravity_and_friction(
        tg,
        tm,
        dq,
        save_dir=tmp_path / "dyn",
        prev_gravity_scale=[0.0, 0.65, 0.80, 0.80, 0.85, 0.0],
    )
    assert fit.gravity_scale[0] == 0.0
    assert fit.gravity_scale[1] == pytest.approx(1.03, abs=0.05)
    assert fit.gravity_scale[2] == pytest.approx(1.15, abs=0.05)
    assert fit.gravity_scale[3] == pytest.approx(1.18, abs=0.05)
    # Weak excitation J5 preserves conservative previous value rather than collapsing to 0.5
    assert fit.gravity_scale[4] == pytest.approx(0.85, abs=1e-4)
    assert fit.gravity_scale[5] == 0.0

    applied = compute_applied_gravity_scale(fit, [0.0, 0.65, 0.80, 0.80, 0.0, 0.0])
    assert applied[0] == 0.0 and applied[5] == 0.0
    assert applied[2] == pytest.approx(fit.gravity_scale[2], abs=1e-4)


def test_auto_gravity_friction_hot_reloads_rt_and_persists_profile(tmp_path: Path) -> None:
    ctx = _make_mock_ctx(tmp_path, persist_profile_changes=True)
    prof_path = ctx.profile_path
    ctx.start()
    try:
        # 1. Dry-run MUST NOT mutate RT or profile
        init_s1 = float(ctx.profile.primary_robot().mit_v15.gravity_ff_scale[1])
        r_dry = ctx.agent.approve_and_run
        g_dry = ctx.skill_loader.load_workflow("auto_gravity_friction_calib")
        g_dry.execution_mode = ExecutionMode.REAL_DRY_RUN
        ctx._register_pending_graph = getattr(ctx.agent, "_register_pending_graph")
        ctx.agent._register_pending_graph(g_dry)
        r_dry(g_dry.graph_id, execution_mode=ExecutionMode.REAL_DRY_RUN)
        deadline = time.monotonic() + 8.0
        while ctx.engine.snapshot()["status"] == "running" and time.monotonic() < deadline:
            time.sleep(0.05)
        snap_dry = ctx.engine.snapshot()
        assert snap_dry["status"] == "succeeded"
        assert snap_dry["nodes"]["auto_gravity_sysid"]["output"].get("dry_run") is True
        assert ctx.profile.primary_robot().mit_v15.gravity_ff_scale[1] == pytest.approx(init_s1, abs=1e-4)

        # 2. Real/Sim run hot-reloads RT daemon + persists YAML without touching home/gripper
        orig_home = list(ctx.profile.primary_robot().home_joints_rad)
        orig_grip = (
            ctx.profile.primary_robot().end_effector.closed_deg,
            ctx.profile.primary_robot().end_effector.open_deg,
        )
        g_sim = ctx.skill_loader.load_workflow("auto_gravity_friction_calib")
        g_sim.execution_mode = ExecutionMode.SIM_RUN
        ctx.engine.run_sync(g_sim, timeout_s=15.0)
        snap_sim = ctx.engine.snapshot()
        assert snap_sim["status"] == "succeeded"
        out = snap_sim["nodes"]["auto_gravity_sysid"]["output"]
        assert out["applied_to_rt"] is True
        assert out["profile_persisted"] is True
        assert out["fit_quality_ok"] is True

        # Profile in memory, RT daemon, and persisted YAML all match!
        rt_scales = list(ctx.bridge.rt_daemon.robot_cfg.mit_v15.gravity_ff_scale)
        assert rt_scales == pytest.approx(out["gravity_scale_after"], abs=1e-4)
        assert ctx.bridge.rt_daemon.robot_cfg.calibration_status.gravity_stale is False

        persisted_raw = yaml.safe_load(prof_path.read_text(encoding="utf-8"))
        rob_yaml = persisted_raw["robots"][0]
        assert rob_yaml["mit_v15"]["gravity_ff_scale"] == pytest.approx(out["gravity_scale_after"], abs=1e-4)
        assert rob_yaml["calibration_status"]["gravity_stale"] is False
        assert rob_yaml["home_joints_rad"] == pytest.approx(orig_home, abs=1e-5)
        assert (rob_yaml["end_effector"]["closed_deg"], rob_yaml["end_effector"]["open_deg"]) == orig_grip

        # Episodic memory recorded completion
        eps = ctx.memory.list_episodes(limit=5)
        assert any(e["graph_id"] == g_sim.graph_id and e["status"] == "succeeded" for e in eps)
    finally:
        ctx.stop()


def test_gravity_comp_test_pass_and_anti_drop_early_abort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = _make_mock_ctx(tmp_path, persist_profile_changes=False)
    ctx.start()
    try:
        # 1. Dry-run preview
        g_dry = ctx.skill_loader.load_workflow("gravity_comp_test")
        g_dry.execution_mode = ExecutionMode.REAL_DRY_RUN
        ctx.engine.run_sync(g_dry, timeout_s=10.0)
        s_dry = ctx.engine.snapshot()
        assert s_dry["status"] == "succeeded"
        assert s_dry["nodes"]["gravity_comp_test"]["output"]["dry_run"] is True

        # 2. Healthy hover pass (set unit gravity_ff_scale to match simulated Pinocchio gravity -> near-zero drift)
        ctx.bridge.set_gravity_scale(
            [0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            gravity_ff_bias_nm=[0.0] * 6,
            gravity_payload_delta_inertial=[0.0] * 4,
            gravity_static_delta=[],
            gravity_stale=False,
        )
        ctx.profile.primary_robot().mit_v15.gravity_ff_scale = [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
        ctx.profile.primary_robot().mit_v15.gravity_ff_bias_nm = [0.0] * 6
        ctx.profile.primary_robot().mit_v15.gravity_payload_delta_inertial = [0.0] * 4
        ctx.profile.primary_robot().mit_v15.gravity_static_delta = []
        g_pass = HybridTaskGraphSpec(
            graph_id="test_hover_pass",
            execution_mode=ExecutionMode.SIM_RUN,
            nodes=[
                TaskNodeSpec(
                    id="hover",
                    kind="action",
                    plugin="calibration.gravity_comp_test",
                    params={"hover_duration_s": 0.4, "pass_sag_deg": 2.5, "abort_sag_deg": 8.0},
                )
            ],
        )
        ctx.engine.run_sync(g_pass, timeout_s=10.0)
        s_pass = ctx.engine.snapshot()
        assert s_pass["status"] == "succeeded"
        out_pass = s_pass["nodes"]["hover"]["output"]
        assert out_pass["passed"] is True
        assert out_pass["early_aborted"] is False
        assert out_pass["max_sag_deg"] <= 2.5
        assert ctx.bridge.get_safety_status().active_mode == ControlMode.HOLD_GRAVITY

        # 3. Simulated sudden sag beyond abort_sag_deg -> MUST early abort AND restore HOLD_GRAVITY
        orig_read = ctx.bridge.read_joint_state
        free_teach_calls: list[bool] = []
        orig_ft = ctx.bridge.set_free_teach

        def _spy_ft(active: bool, *, holder: str = "kinesthetic_teach"):
            free_teach_calls.append(bool(active))
            return orig_ft(active, holder=holder)

        call_counter = {"n": 0}

        def _sagging_read():
            st = orig_read()
            if st is not None and free_teach_calls and free_teach_calls[-1] is True:
                call_counter["n"] += 1
                if call_counter["n"] >= 3:
                    q_sag = list(st.q_act_rad)
                    q_sag[1] = float(q_sag[1]) + math.radians(10.5)
                    st = st.model_copy(update={"q_act_rad": q_sag})
            return st

        monkeypatch.setattr(ctx.bridge, "set_free_teach", _spy_ft)
        monkeypatch.setattr(ctx.bridge, "read_joint_state", _sagging_read)

        g_sag = HybridTaskGraphSpec(
            graph_id="test_hover_sag_abort",
            execution_mode=ExecutionMode.SIM_RUN,
            nodes=[
                TaskNodeSpec(
                    id="hover",
                    kind="action",
                    plugin="calibration.gravity_comp_test",
                    params={"hover_duration_s": 2.0, "pass_sag_deg": 2.5, "abort_sag_deg": 8.0},
                )
            ],
        )
        ctx.engine.run_sync(g_sag, timeout_s=10.0)
        s_sag = ctx.engine.snapshot()
        assert s_sag["status"] == "failed"
        out_sag = s_sag["nodes"]["hover"]["output"]
        assert out_sag["passed"] is False
        assert out_sag["early_aborted"] is True
        assert out_sag["worst_joint"] == "J2"
        assert free_teach_calls == [True, False]
        assert ctx.bridge.get_safety_status().active_mode == ControlMode.HOLD_GRAVITY
    finally:
        ctx.stop()


def test_collinear_one_sided_gravity_sysid_prevents_bias_tradeoff(tmp_path: Path) -> None:
    """One-sided pitch sweep where tau_g has high mean/RMS collinearity must not inflate scale via negative bias."""
    rng = np.random.default_rng(123)
    n = 400
    t = np.linspace(0.0, 4.0 * np.pi, n)
    # Realistic one-sided B601-RS J2/J3 positive gravity torque (mean/rms > 0.9)
    tg = np.column_stack(
        [
            np.zeros(n),
            2.6 + 0.9 * np.sin(t),
            1.4 + 0.45 * np.cos(t),
            0.35 + 0.20 * np.sin(1.5 * t),
            np.zeros(n),
            np.zeros(n),
        ]
    )
    dq = np.column_stack([0.22 * np.cos(t + j * 0.4) for j in range(6)])
    true_s = np.array([0.0, 0.94, 0.96, 0.92, 0.85, 0.0])
    tm = tg * true_s + 0.14 * np.tanh(dq / 0.03) + 0.05 * dq + rng.normal(0.0, 0.02, size=(n, 6))

    fit = fit_gravity_and_friction(
        tg,
        tm,
        dq,
        save_dir=tmp_path / "dyn_col",
        prev_gravity_scale=[0.0, 0.65, 0.80, 0.80, 0.85, 0.0],
    )
    applied = compute_applied_gravity_scale(fit, [0.0, 0.65, 0.80, 0.80, 0.85, 0.0])
    assert fit.effective_gravity_scale is not None
    assert applied[1] == pytest.approx(0.94, abs=0.03)
    assert applied[2] == pytest.approx(0.96, abs=0.03)
    assert applied[3] == pytest.approx(0.92, abs=0.04)
    assert abs(fit.torque_bias_nm[2]) <= 0.35


def test_interactive_gravity_comp_gateway_lifecycle_and_api(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from rebot_gateway import create_gateway_app

    ctx = _make_mock_ctx(tmp_path, persist_profile_changes=True)
    ctx.start()
    try:
        app = create_gateway_app(ctx)
        client = TestClient(app)
        with client:
            r_enter = client.post("/api/calib/gravity_comp/enter")
            assert r_enter.status_code == 200
            d_enter = r_enter.json()
            assert d_enter["active"] is True
            assert d_enter["free_teach_active"] is True
            assert ctx.bridge.get_safety_status().active_mode == ControlMode.FREE_TEACH
            # Pure gravity-comp mode MUST NOT start kinesthetic MLOps episode recording
            assert ctx.teach.status_dict()["active"] is False

            r_state = client.get("/api/state")
            assert r_state.status_code == 200
            assert r_state.json()["gravity_comp_test"]["active"] is True

            # Tune J3 +0.02 -> hot-reloads RT daemon & marks has_unsaved_changes
            orig_j3 = float(d_enter["gravity_ff_scale"][2])
            r_tune = client.post("/api/calib/gravity_comp/tune", json={"joint_index": 2, "delta": 0.02})
            assert r_tune.status_code == 200
            d_tune = r_tune.json()
            assert d_tune["applied_to_rt"] is True
            assert d_tune["has_unsaved_changes"] is True
            expected_j3 = round(min(1.35, orig_j3 + 0.02), 4)
            assert d_tune["gravity_ff_scale"][2] == pytest.approx(expected_j3, abs=1e-4)
            assert ctx.bridge.rt_daemon.robot_cfg.mit_v15.gravity_ff_scale[2] == pytest.approx(expected_j3, abs=1e-4)

            # Reset restores original scale
            r_reset = client.post("/api/calib/gravity_comp/reset")
            assert r_reset.status_code == 200
            assert r_reset.json()["has_unsaved_changes"] is False
            assert r_reset.json()["gravity_ff_scale"][2] == pytest.approx(orig_j3, abs=1e-4)

            # Tune & Save persists to tmp_path YAML without changing home/gripper
            r_tune2 = client.post("/api/calib/gravity_comp/tune", json={"joint_index": 2, "delta": -0.02})
            assert r_tune2.status_code == 200
            saved_target = round(max(0.55, orig_j3 - 0.02), 4)
            r_save = client.post("/api/calib/gravity_comp/save")
            assert r_save.status_code == 200
            d_save = r_save.json()
            assert d_save["profile_persisted"] is True
            assert d_save["has_unsaved_changes"] is False
            assert d_save["gravity_ff_scale"][2] == pytest.approx(saved_target, abs=1e-4)
            persisted_raw = yaml.safe_load(ctx.profile_path.read_text(encoding="utf-8"))
            assert persisted_raw["robots"][0]["mit_v15"]["gravity_ff_scale"][2] == pytest.approx(saved_target, abs=1e-4)

            # Exit returns cleanly to HOLD_GRAVITY
            r_exit = client.post("/api/calib/gravity_comp/exit")
            assert r_exit.status_code == 200
            d_exit = r_exit.json()
            assert d_exit["active"] is False
            assert d_exit["free_teach_active"] is False
            assert ctx.bridge.get_safety_status().active_mode == ControlMode.HOLD_GRAVITY
    finally:
        ctx.stop()


def test_react_dedupe_and_hover_test_intent_separation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = _make_mock_ctx(tmp_path)
    ctx.start()
    try:
        # 1. Offline routing returns interactive hand-guided gravity wizard by default,
        #    keeps explicit auto-hover as secondary workflow, and never misfires recalibration
        ctx.llm_router.set_backend("mock")
        resp_test = ctx.agent.handle_chat(
            "我想启动重力补偿测试一下是否还会下坠。",
            execution_mode=ExecutionMode.REAL_DRY_RUN,
        )
        assert resp_test.approval_card is not None
        assert resp_test.approval_card.card_type == "CalibrationWizardCard"
        assert resp_test.approval_card.card_id.startswith("wizard_grav_")
        assert "grav_enter_comp" in resp_test.approval_card.actions
        assert "步骤 1" in resp_test.reply and "功能简介" in resp_test.reply

        resp_auto = ctx.agent.handle_chat(
            "请运行5秒全自动悬停自测检查重力补偿。",
            execution_mode=ExecutionMode.REAL_DRY_RUN,
        )
        assert resp_auto.matched_skill == "gravity_comp_test"
        assert resp_auto.proposed_graph is not None
        assert any(n.plugin == "calibration.gravity_comp_test" for n in resp_auto.proposed_graph.nodes)

        # Offline exit command locks safely
        ctx.enter_gravity_comp_test()
        assert ctx.bridge.get_safety_status().active_mode == ControlMode.FREE_TEACH
        resp_exit = ctx.agent.handle_chat("退出重力补偿", execution_mode=ExecutionMode.REAL_DRY_RUN)
        assert resp_exit.reflex_action == "exit_gravity_comp"
        assert ctx.bridge.get_safety_status().active_mode == ControlMode.HOLD_GRAVITY

        # 2. Live ReAct engine drops intermediate tool-step text and deduplicates identical paragraphs
        monkeypatch.setattr(ctx.llm_router, "has_live_llm", lambda: True)
        call_n = {"i": 0}

        def _fake_chat_stream(*, messages, tools=None, on_token=None, on_thought=None, **kwargs):
            call_n["i"] += 1
            if call_n["i"] == 1:
                dup_text = "请确认以下向导卡片。\n\n请确认以下向导卡片。"
                if on_token:
                    on_token(dup_text)
                return LLMToolTurnResult(
                    content=dup_text,
                    tool_calls=[
                        ToolCallRequest(
                            id="tc_1",
                            name="open_calibration_wizard",
                            arguments={"wizard_type": "gravity_comp_test", "reason": "手动拖拽悬停测试"},
                            raw_arguments='{"wizard_type":"gravity_comp_test"}',
                        )
                    ],
                    backend_used="ollama::qwen3:14b",
                )
            final_dup = "已为你生成重力补偿手动拖拽测试向导。\n\n已为你生成重力补偿手动拖拽测试向导。"
            if on_token:
                on_token(final_dup)
            return LLMToolTurnResult(
                content=final_dup,
                tool_calls=[],
                backend_used="ollama::qwen3:14b",
            )

        monkeypatch.setattr(ctx.llm_router, "chat_with_tools_stream", _fake_chat_stream)
        events: list[dict[str, Any]] = []
        resp_live = ctx.agent.handle_chat(
            "我想启动重力补偿测试一下是否还会下坠。",
            execution_mode=ExecutionMode.REAL_DRY_RUN,
            on_event=events.append,
        )
        assert any(ev.get("type") == "token_reset" for ev in events)
        assert resp_live.reply.count("已为你生成重力补偿手动拖拽测试向导。") == 1
        assert "请确认以下向导卡片。" not in resp_live.reply
        assert resp_live.approval_card is not None
        assert resp_live.approval_card.card_id.startswith("wizard_grav_")

        # 3. Once a card is attached, subsequent step receives tools=[] AND ghost-card claim triggers self-correction
        passed_tools_per_call: list[int] = []
        seq = {"n": 0}

        def _fake_ghost_and_stop(*, messages, tools=None, on_token=None, on_thought=None, **kwargs):
            seq["n"] += 1
            passed_tools_per_call.append(len(tools or []))
            if seq["n"] == 1:
                ghost = "已生成 **重力补偿手动拖拽测试向导** 审批卡片，请按步骤操作。"
                if on_token:
                    on_token(ghost)
                return LLMToolTurnResult(content=ghost, tool_calls=[], backend_used="ollama::qwen3:14b")
            if seq["n"] == 2:
                return LLMToolTurnResult(
                    content="",
                    tool_calls=[
                        ToolCallRequest(
                            id="tc_fix",
                            name="open_calibration_wizard",
                            arguments={"wizard_type": "gravity_comp_test", "reason": "手动测试"},
                            raw_arguments='{"wizard_type":"gravity_comp_test"}',
                        )
                    ],
                    backend_used="ollama::qwen3:14b",
                )
            final_msg = "已生成重力补偿手动拖拽测试向导卡片，请点击「开启重力补偿」或按 Space 开始。"
            if on_token:
                on_token(final_msg)
            return LLMToolTurnResult(content=final_msg, tool_calls=[], backend_used="ollama::qwen3:14b")

        monkeypatch.setattr(ctx.llm_router, "chat_with_tools_stream", _fake_ghost_and_stop)
        ev_ghost: list[dict[str, Any]] = []
        resp_ghost = ctx.agent.handle_chat(
            "帮我测一下重力补偿还会不会下坠",
            execution_mode=ExecutionMode.REAL_DRY_RUN,
            on_event=ev_ghost.append,
        )
        expected_operate_tools = len(ctx.agent.tool_registry.openai_tools_schema())
        assert passed_tools_per_call == [expected_operate_tools, expected_operate_tools, 0]
        assert any(ev.get("type") == "token_reset" for ev in ev_ghost)
        assert resp_ghost.approval_card is not None
        assert resp_ghost.approval_card.card_id.startswith("wizard_grav_")
    finally:
        ctx.stop()


def test_p3_gravity_bias_clamped_and_fades_near_zero(tmp_path: Path) -> None:
    from rebot_contracts import load_profile
    from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

    prof = load_profile(_copy_test_profile(tmp_path))
    rob = prof.primary_robot()
    rob.mit_v15.gravity_ff_scale = [0.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    rob.mit_v15.gravity_ff_bias_nm = [0.0, 0.4, -0.3, 0.2, 0.0, 0.0]
    rob.mit_v15.gravity_static_delta = []
    rob.mit_v15.gravity_model_mode = "legacy"

    dyn = PinocchioDynamicsModel(
        resolve_asset_path(str(rob.assets.urdf)),
        tcp_frame=rob.assets.tcp_frame,
        joint_offset_rad=list(rob.joint_offset_rad),
        extra_payload_mass_kg=float(rob.mit_v15.gravity_payload_mass_kg),
        extra_payload_com_link6_m=list(rob.mit_v15.gravity_payload_com_link6_m),
    )
    q_hover = np.array([0.0, 0.58, 0.68, 0.18, 0.0, 0.0], dtype=np.float64)
    g_hover = dyn.gravity(q_hover)

    # Ramp up smoothly with a large dt_s so ramp=1.0 and slew allows full steady-state torque
    tau_hover = dyn.compute_p3_gravity_tau(
        q_hover,
        2.0,
        rob.mit_v15,
        bias_override=[0.5, 0.4, -0.3, -0.2, 0.0, 0.0],
    )
    assert tau_hover[0] == 0.0
    assert tau_hover[1] == pytest.approx(g_hover[1] + 0.4, abs=1e-4)
    assert tau_hover[2] == pytest.approx(g_hover[2] - 0.3, abs=1e-4)
    assert tau_hover[3] == pytest.approx(g_hover[3] - 0.2, abs=1e-4)

    # Oversized bias must be clamped to HARD_MAX_GRAVITY_BIAS_NM (and total tau capped by gravity_ff_max_nm)
    tau_clamped = dyn.compute_p3_gravity_tau(
        q_hover,
        2.0,
        rob.mit_v15,
        bias_override=[0.5, 5.0, -5.0, 5.0, 0.0, 0.0],
    )
    assert tau_clamped[1] == pytest.approx(g_hover[1] + HARD_MAX_GRAVITY_BIAS_NM[1], abs=1e-4)
    assert tau_clamped[2] == pytest.approx(g_hover[2] - HARD_MAX_GRAVITY_BIAS_NM[2], abs=1e-4)
    assert tau_clamped[3] == pytest.approx(min(rob.mit_v15.gravity_ff_max_nm[3], g_hover[3] + HARD_MAX_GRAVITY_BIAS_NM[3]), abs=1e-4)

    # Near stowed zero (j23_norm <= 0.04) and shutdown_mode, both scale*g and bias fade to 0.0 Nm
    q_stowed = np.array([0.0, 0.02, 0.02, 0.0, 0.0, 0.0], dtype=np.float64)
    tau_stowed = dyn.compute_p3_gravity_tau(
        q_stowed,
        2.0,
        rob.mit_v15,
        shutdown_mode=True,
        bias_override=[0.0, 0.4, -0.3, 0.2, 0.0, 0.0],
    )
    assert np.allclose(tau_stowed, np.zeros(6), atol=1e-6)


def test_sysid_accel_transient_rejection_and_bounded_bias(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    n = 360
    t = np.linspace(0.0, 4.0 * np.pi, n)
    # J2 two-sided with +0.40 Nm real residual bias; J3 one-sided positive with true scale 0.95
    tg = np.column_stack(
        [
            np.zeros(n),
            2.6 * np.sin(t) + 0.1,
            7.4 + 1.5 * np.cos(t),
            2.4 + 0.4 * np.sin(1.5 * t),
            np.zeros(n),
            np.zeros(n),
        ]
    )
    dq = np.column_stack([0.20 * np.cos(t + j * 0.3) for j in range(6)])
    ddq = np.zeros_like(dq)
    true_s = np.array([0.0, 1.00, 0.95, 0.96, 0.85, 0.0])
    true_b = np.array([0.0, 0.40, 0.00, 0.00, 0.00, 0.0])
    tm = tg * true_s + true_b + 0.12 * np.tanh(dq / 0.03) + 0.05 * dq + rng.normal(0.0, 0.015, size=(n, 6))

    # Inject 45 high-acceleration inertial transient spikes that would otherwise corrupt J3 scale/bias
    spike_idx = np.arange(10, n, 8)
    ddq[spike_idx, :] = 1.8
    tm[spike_idx, 2] += 3.2
    tm[spike_idx, 1] -= 2.5

    fit = fit_gravity_and_friction(
        tg,
        tm,
        dq,
        ddq_meas=ddq,
        save_dir=tmp_path / "dyn_transient",
        prev_gravity_scale=[0.0, 0.90, 0.94, 0.87, 0.0, 0.0],
    )
    applied_scale = compute_applied_gravity_scale(fit, [0.0, 0.90, 0.94, 0.87, 0.0, 0.0])
    applied_bias = compute_applied_gravity_bias(fit)

    assert fit.filtered_samples_per_joint is not None
    assert fit.filtered_samples_per_joint[2] == n - len(spike_idx)
    assert applied_scale[2] == pytest.approx(0.95, abs=0.03)
    assert applied_scale[1] == pytest.approx(1.00, abs=0.04)
    assert applied_bias[0] == 0.0 and applied_bias[4] == 0.0 and applied_bias[5] == 0.0
    assert applied_bias[1] == pytest.approx(0.40, abs=0.05)


def test_graph_run_and_approve_auto_release_interactive_gravity_lease(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from rebot_gateway import create_gateway_app

    ctx = _make_mock_ctx(tmp_path, persist_profile_changes=False)
    ctx.start()
    try:
        app = create_gateway_app(ctx)
        client = TestClient(app)
        with client:
            # 1. Enter interactive gravity comp -> holds 'gravity_comp_interactive' lease
            r_enter = client.post("/api/calib/gravity_comp/enter")
            assert r_enter.status_code == 200
            assert ctx.bridge.get_safety_status().active_lease.holder == "gravity_comp_interactive"

            # 2. Directly POST /api/graph/run for hover self-test WITHOUT exiting first -> must auto-release & succeed
            g_hover = ctx.skill_loader.load_workflow("gravity_comp_test")
            ctx.bridge.set_gravity_scale([0., 1., 1., 1., 1., 0.], gravity_ff_bias_nm=[0.]*6,
                                         gravity_payload_delta_inertial=[0.]*4, gravity_stale=False)
            g_hover.execution_mode = ExecutionMode.SIM_RUN
            g_hover.nodes[1].params["hover_duration_s"] = 0.35
            r_run = client.post("/api/graph/run", json={"graph": g_hover.model_dump(mode="json")})
            assert r_run.status_code == 200

            deadline = time.monotonic() + 10.0
            while ctx.engine.snapshot()["status"] == "running" and time.monotonic() < deadline:
                time.sleep(0.05)
            snap = ctx.engine.snapshot()
            assert snap["status"] == "succeeded", f"Expected graph to succeed after auto-release, got {snap}"
            assert ctx.get_gravity_comp_test_status()["active"] is False

            # 3. Also test /api/agent/approve path while gravity_comp_interactive is active
            r_enter2 = client.post("/api/calib/gravity_comp/enter")
            assert r_enter2.status_code == 200
            g_app = ctx.skill_loader.load_workflow("gravity_comp_test")
            g_app.graph_id = "skill_gravity_comp_approve_auto_release"
            g_app.execution_mode = ExecutionMode.SIM_RUN
            g_app.nodes[1].params["hover_duration_s"] = 0.35
            ctx.agent._register_pending_graph(g_app)
            r_app = client.post(
                "/api/agent/approve",
                json={"graph_id": g_app.graph_id, "execution_mode": "SIM_RUN"},
            )
            assert r_app.status_code == 200
            deadline2 = time.monotonic() + 10.0
            while ctx.engine.snapshot()["status"] == "running" and time.monotonic() < deadline2:
                time.sleep(0.05)
            assert ctx.engine.snapshot()["status"] == "succeeded"

            # 4. Non-gravity FREE_TEACH holder (e.g. kinesthetic_teach) must NOT be silently preempted -> HTTP 409
            ctx.bridge.set_free_teach(True, holder="kinesthetic_teach")
            r_conflict = client.post("/api/graph/run", json={"graph": g_hover.model_dump(mode="json")})
            assert r_conflict.status_code == 409
            assert "kinesthetic_teach" in r_conflict.json()["detail"]
            ctx.bridge.set_free_teach(False)
    finally:
        ctx.stop()


def test_free_teach_runaway_guard_locks_to_hold_gravity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rebot_contracts import HARD_RS06_KD_RANGE
    from rebot_rt_daemon.backends.base import BackendFeedback

    monkeypatch.setenv("HOME", str(tmp_path))
    ctx = _make_mock_ctx(tmp_path, persist_profile_changes=False)
    ctx.start()
    try:
        rt = ctx.bridge.rt_daemon
        assert rt is not None
        ctx.bridge.set_free_teach(True, holder="gravity_comp_interactive")
        assert rt.get_safety_status().active_mode == ControlMode.FREE_TEACH

        orig_read = rt.backend.read_feedback
        orig_send = rt.backend.send_mit
        seen_kd: list[np.ndarray] = []

        def _spy_send(q_des, dq_des, kp, kd, tau_ff, gripper_deg, **kwargs):
            seen_kd.append(np.asarray(kd, dtype=np.float64).copy())
            return orig_send(q_des, dq_des, kp, kd, tau_ff, gripper_deg, **kwargs)

        monkeypatch.setattr(rt.backend, "send_mit", _spy_send)

        dq_inject = np.zeros(6, dtype=np.float64)

        def _injected_fb() -> BackendFeedback:
            fb = orig_read()
            fb.dq_act = dq_inject.copy()
            return fb

        monkeypatch.setattr(rt.backend, "read_feedback", _injected_fb)

        # 1. Gentle drag (0.80 rad/s = 46 deg/s) keeps baseline light damping (kd[1] == 2.2)
        dq_inject[:] = [0.0, 0.80, 0.0, 0.0, 0.0, 0.0]
        seen_kd.clear()
        for _ in range(5):
            rt._control_step(0.02)
        assert rt.get_safety_status().active_mode == ControlMode.FREE_TEACH
        assert seen_kd and math.isclose(float(seen_kd[-1][1]), 2.2, abs_tol=1e-6)

        # 2. Brisk human drag (~95 deg/s = 1.65 rad/s on J2 for 1.0s) must NOT lock to HOLD_GRAVITY
        #    and must engage progressive viscous speed governor smoothly within hardware kd cap
        dq_inject[:] = [0.0, 1.65, 0.0, 0.0, 0.0, 0.0]
        seen_kd.clear()
        for _ in range(50):
            rt._control_step(0.02)
        sf_brisk = rt.get_safety_status()
        assert sf_brisk.active_mode == ControlMode.FREE_TEACH
        assert sf_brisk.active_lease.holder == "gravity_comp_interactive"
        assert sf_brisk.free_teach_guard_reason == ""
        assert seen_kd
        assert 4.0 < float(seen_kd[-1][1]) <= HARD_RS06_KD_RANGE[1]

        # 3. True pitch runaway (~163 deg/s = 2.85 rad/s on J3 >= 0.20s) locks safely to HOLD_GRAVITY
        dq_inject[:] = [0.0, 0.0, 2.85, 0.0, 0.0, 0.0]
        for _ in range(15):
            rt._control_step(0.02)
            if rt.get_safety_status().active_mode == ControlMode.HOLD_GRAVITY:
                break

        sf = rt.get_safety_status()
        assert sf.active_mode == ControlMode.HOLD_GRAVITY
        assert sf.active_lease.holder == ""
        assert "free_teach_runaway_J3" in rt._ft_last_guard_reason
        assert "free_teach_runaway_J3" in sf.free_teach_guard_reason
    finally:
        ctx.stop()


def test_free_teach_fast_runaway_and_gateway_reconciliation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rebot_rt_daemon.backends.base import BackendFeedback

    monkeypatch.setenv("HOME", str(tmp_path))
    ctx = _make_mock_ctx(tmp_path, persist_profile_changes=False)
    ctx.start()
    try:
        rt = ctx.bridge.rt_daemon
        assert rt is not None

        # A. Vision grasp pose drag -> true fast J1 runaway (~195 deg/s) -> session reconciles & explains -> clean recovery
        enter_res = ctx.vision_grasp_enter_pose_drag()
        assert enter_res["vision_grasp_session"]["pose_drag_active"] is True
        assert ctx.bridge.get_safety_status().active_mode == ControlMode.FREE_TEACH

        orig_read = rt.backend.read_feedback
        dq_inject = np.array([0.0, 3.40, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

        def _fast_runaway_fb() -> BackendFeedback:
            fb = orig_read()
            fb.dq_act = dq_inject.copy()
            return fb

        monkeypatch.setattr(rt.backend, "read_feedback", _fast_runaway_fb)
        for _ in range(10):
            rt._control_step(0.02)
            if rt.get_safety_status().active_mode == ControlMode.HOLD_GRAVITY:
                break

        sf = rt.get_safety_status()
        assert sf.active_mode == ControlMode.HOLD_GRAVITY
        assert "free_teach_runaway_J2" in sf.free_teach_guard_reason

        vg_sess = ctx.get_vision_grasp_session()
        assert vg_sess["pose_drag_active"] is False
        assert vg_sess["stage"] == "idle"
        assert "free_teach_runaway_J2" in vg_sess["guard_reason"]
        assert "防飞车保护" in vg_sess["last_error"]

        # Recover back into pose drag clears previous guard reason
        dq_inject[:] = 0.0
        re_res = ctx.vision_grasp_enter_pose_drag()
        assert re_res["vision_grasp_session"]["pose_drag_active"] is True
        assert re_res["vision_grasp_session"]["guard_reason"] == ""
        assert ctx.bridge.get_safety_status().active_mode == ControlMode.FREE_TEACH
        ctx.vision_grasp_cancel_pose_drag()

        # B. Hand-eye drag runaway reconciles drag_active & surfaces guard_reason
        he_drag = ctx.enter_handeye_drag()
        assert he_drag["drag_active"] is True
        dq_inject[:] = [0.0, -2.90, 0.0, 0.0, 0.0, 0.0]
        for _ in range(15):
            rt._control_step(0.02)
            if rt.get_safety_status().active_mode == ControlMode.HOLD_GRAVITY:
                break
        he_after = ctx.get_handeye_session()
        assert he_after["drag_active"] is False
        assert "free_teach_runaway_J2" in he_after["guard_reason"]
        assert "防飞车保护" in he_after["guard_message"]
    finally:
        ctx.stop()


def test_hover_test_upward_rise_diagnosis_and_mock_asset_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_latest = get_assets_root() / "calibrations" / "b601_rs_primary" / "dynamics_latest.yaml"
    real_before = real_latest.read_bytes() if real_latest.exists() else None

    ctx = _make_mock_ctx(tmp_path, persist_profile_changes=False)
    ctx.start()
    try:
        # 1. Mock auto_gravity_friction must NOT touch real b601_rs_primary/dynamics_latest.yaml
        g_cal = ctx.skill_loader.load_workflow("auto_gravity_friction_calib")
        g_cal.execution_mode = ExecutionMode.SIM_RUN
        ctx.engine.run_sync(g_cal, timeout_s=15.0)
        assert ctx.engine.snapshot()["status"] == "succeeded"
        if real_before is not None:
            assert real_latest.read_bytes() == real_before

        # 2. Upward drift in hover test reports positive tcp_rise_mm and upward diagnosis
        orig_read = ctx.bridge.read_joint_state
        call_n = {"i": 0}
        in_ft = {"active": False}
        orig_ft = ctx.bridge.set_free_teach

        def _spy_ft(active: bool, *, holder: str = "kinesthetic_teach"):
            in_ft["active"] = bool(active)
            return orig_ft(active, holder=holder)

        def _rising_read():
            st = orig_read()
            if st is not None and in_ft["active"]:
                call_n["i"] += 1
                if call_n["i"] >= 3:
                    q_up = list(st.q_act_rad)
                    q_up[2] = float(q_up[2]) + math.radians(10.0)
                    tcp_up = (st.tcp_pos_m[0], st.tcp_pos_m[1], float(st.tcp_pos_m[2]) + 0.025)
                    st = st.model_copy(update={"q_act_rad": q_up, "tcp_pos_m": tcp_up})
            return st

        monkeypatch.setattr(ctx.bridge, "set_free_teach", _spy_ft)
        monkeypatch.setattr(ctx.bridge, "read_joint_state", _rising_read)

        g_up = HybridTaskGraphSpec(
            graph_id="test_hover_rise_abort",
            execution_mode=ExecutionMode.SIM_RUN,
            nodes=[
                TaskNodeSpec(
                    id="hover",
                    kind="action",
                    plugin="calibration.gravity_comp_test",
                    params={"hover_duration_s": 2.0, "pass_sag_deg": 2.5, "abort_sag_deg": 8.0},
                )
            ],
        )
        ctx.engine.run_sync(g_up, timeout_s=10.0)
        snap_up = ctx.engine.snapshot()
        assert snap_up["status"] == "failed"
        out_up = snap_up["nodes"]["hover"]["output"]
        assert out_up["passed"] is False
        assert out_up["early_aborted"] is True
        assert out_up["tcp_rise_mm"] == pytest.approx(25.0, abs=1.0)
        assert out_up["peak_tcp_dz_mm"] == pytest.approx(25.0, abs=1.0)
        assert "上飘" in snap_up["nodes"]["hover"]["summary"]
    finally:
        ctx.stop()


def test_payload_gravity_regressor_exactness_and_p3_clamping(tmp_path: Path) -> None:
    import pinocchio as pin
    from rebot_contracts import load_profile
    from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

    prof = load_profile(_copy_test_profile(tmp_path))
    rob = prof.primary_robot()
    rob.mit_v15.gravity_ff_scale = [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    rob.mit_v15.gravity_ff_bias_nm = [0.0] * 6
    rob.mit_v15.gravity_static_delta = []
    rob.mit_v15.gravity_model_mode = "legacy"

    urdf_path = resolve_asset_path(str(rob.assets.urdf))
    dyn = PinocchioDynamicsModel(
        urdf_path,
        tcp_frame=rob.assets.tcp_frame,
        joint_offset_rad=list(rob.joint_offset_rad),
        extra_payload_mass_kg=float(rob.mit_v15.gravity_payload_mass_kg),
        extra_payload_com_link6_m=list(rob.mit_v15.gravity_payload_com_link6_m),
    )

    m_pert = pin.buildModelFromUrdf(str(urdf_path))
    m_pert.gravity.linear = np.array([0.0, 0.0, -9.81], dtype=np.float64)
    dm = 0.14
    com = np.array([0.035, -0.025, 0.070], dtype=np.float64)
    m_pert.appendBodyToJoint(
        m_pert.getJointId("joint6"),
        pin.Inertia(dm, com, np.zeros((3, 3), dtype=np.float64)),
        pin.SE3.Identity(),
    )
    d_pert = m_pert.createData()
    pdelta_true = np.array([dm, dm * com[0], dm * com[1], dm * com[2]], dtype=np.float64)

    for q in (
        np.array([0.00, 0.58, 0.68, 0.35, 0.00, 0.00]),
        np.array([-0.25, 0.90, 0.85, -0.65, 0.85, -0.70]),
        np.array([0.30, 0.45, 1.40, -0.45, -0.90, 0.50]),
    ):
        g_base = dyn.gravity(q)
        g_pert = pin.computeGeneralizedGravity(m_pert, d_pert, dyn._to_q_full(q))[dyn._idx_v]
        expected_delta = g_pert - g_base
        expected_delta[0] = 0.0
        got_delta = dyn.payload_gravity_regressor(q) @ pdelta_true
        assert np.allclose(got_delta, expected_delta, atol=1e-12)

    q_hover = np.array([0.10, 0.42, 1.38, -0.50, 0.45, 0.20], dtype=np.float64)
    tau_exact = dyn.compute_p3_gravity_tau(
        q_hover,
        2.0,
        rob.mit_v15,
        payload_delta_override=pdelta_true,
    )
    expected_total = (
        dyn.gravity(q_hover) * np.asarray(rob.mit_v15.gravity_ff_scale, dtype=np.float64)
        + dyn.payload_gravity_regressor(q_hover) @ pdelta_true
    )
    expected_total[0] = 0.0
    assert np.allclose(tau_exact, expected_total, atol=1e-4)

    # Oversized payload delta must be clipped strictly to HARD_MAX_PAYLOAD_DELTA_INERTIAL
    oversized = [5.0, -5.0, 5.0, -5.0]
    clipped = np.array(
        [
            HARD_MAX_PAYLOAD_DELTA_INERTIAL[0],
            -HARD_MAX_PAYLOAD_DELTA_INERTIAL[1],
            HARD_MAX_PAYLOAD_DELTA_INERTIAL[2],
            -HARD_MAX_PAYLOAD_DELTA_INERTIAL[3],
        ],
        dtype=np.float64,
    )
    tau_clipped = dyn.compute_p3_gravity_tau(q_hover, 2.0, rob.mit_v15, payload_delta_override=oversized)
    expected_clipped = (
        dyn.gravity(q_hover) * np.asarray(rob.mit_v15.gravity_ff_scale, dtype=np.float64)
        + dyn.payload_gravity_regressor(q_hover) @ clipped
    )
    expected_clipped = np.clip(expected_clipped, -np.asarray(rob.mit_v15.gravity_ff_max_nm), np.asarray(rob.mit_v15.gravity_ff_max_nm))
    expected_clipped[0] = 0.0
    assert np.allclose(tau_clipped, expected_clipped, atol=1e-4)

    # Cradle fade near stowed zero still suppresses payload delta cleanly to zero
    tau_stowed = dyn.compute_p3_gravity_tau(
        np.array([0.0, 0.01, 0.01, 0.0, 0.0, 0.0]),
        2.0,
        rob.mit_v15,
        shutdown_mode=True,
        payload_delta_override=pdelta_true,
    )
    assert np.allclose(tau_stowed, np.zeros(6), atol=1e-6)


@pytest.mark.parametrize(("preset", "min_j5_span"), [
    ("b601_rs_gemini305_soft_tactile", 1.80),
    ("b601_rs_gemini2_soft_tactile", 1.97),
    ("b601_rs_gemini2_rigid_tactile", 1.94),
])
def test_26_pose_fk_safety_and_excitation_span(preset: str, min_j5_span: float) -> None:
    from rebot_calib_plugins.gravity_friction_sysid import _check_segment_fk, _pose_fk_metrics
    from rebot_contracts import load_profile
    from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

    prof = load_profile(get_hub_root() / "configs/profiles" / f"{preset}.yaml")
    rob = prof.primary_robot()
    dyn = PinocchioDynamicsModel(
        resolve_asset_path(str(rob.assets.urdf)),
        tcp_frame=rob.assets.tcp_frame,
        joint_offset_rad=list(rob.joint_offset_rad),
        extra_payload_mass_kg=float(rob.mit_v15.gravity_payload_mass_kg),
        extra_payload_com_link6_m=list(rob.mit_v15.gravity_payload_com_link6_m),
    )

    keyframes, diag = build_gravity_excitation_keyframes(dyn, num_poses=26, safety_cfg=rob.safety_shield)
    from rebot_contracts.workspace import RightWall
    travel = [v[k] for v in diag["visits"] for k in ("pre_q","target_q","post_q") if v.get(k)]
    RightWall.from_robot(rob).require_path(rob.home_joints_rad, [*travel, rob.home_joints_rad])
    assert len(keyframes) >= 26
    assert diag["fk_segment_checks_passed"] is True
    assert diag["min_manipulability"] >= 0.0018
    assert diag["min_link_z_m"] >= 0.125
    assert diag["max_reach_r_m"] <= 0.398
    assert diag["payload_regressor_cond"] < 12.0
    assert diag["base_regressor_cond"] < 25.0

    for idx, q in enumerate(keyframes):
        ok, min_lz, r, tcp = _pose_fk_metrics(dyn, q, safety_cfg=rob.safety_shield)
        assert ok, f"Keyframe {idx} failed FK clearance: q={q}, tcp={tcp}, min_lz={min_lz}, r={r}"
        if idx > 0:
            assert not np.allclose(keyframes[idx - 1], q, atol=1e-4), f"Consecutive duplicate keyframe at {idx}"
            assert _check_segment_fk(dyn, keyframes[idx - 1], q, safety_cfg=rob.safety_shield)

    spans = diag["per_joint_tau_g_span_nm"]
    assert spans[1] >= 12.0
    assert spans[2] >= 3.5
    assert spans[3] >= 2.0
    # Factory jaws exclude the fictitious 18 g pads. V1 spans are now 1.975/1.940 Nm.
    # The 78 g Case v3 assembly has a lower wrist moment than the 138 g V1 assembly.
    # Recompute a feasible span from two independently FK-checked wrist poses.
    reference = [np.array(q) for q in (
        [0.0, 1.34, 1.05, -1.22, 1.15, 0.30],
        [0.0, 1.36, 1.07, -1.03, -1.10, -0.83],
    )]
    for q in reference:
        assert _pose_fk_metrics(dyn, q, safety_cfg=rob.safety_shield)[0]
    reference_span = abs(dyn.gravity(reference[0])[4] - dyn.gravity(reference[1])[4])
    assert spans[4] >= min_j5_span
    assert spans[4] >= reference_span - 0.001  # Report is rounded to 0.001 Nm.
    g_kf = np.asarray([dyn.gravity(q) for q in keyframes], dtype=np.float64)
    assert float(np.max(g_kf[:, 1])) >= 4.5
    visit_qs = [np.asarray(v["target_q"], dtype=np.float64) for v in diag["visits"]]
    for lbl, hq in HOVER_TEST_DEFAULT_POSES:
        assert any(np.allclose(vq, np.asarray(hq), atol=1e-2) for vq in visit_qs), f"Missing hover pose {lbl}"


def test_two_stage_sysid_recovers_payload_delta_j5_and_coulomb(tmp_path: Path) -> None:
    from rebot_contracts import load_profile
    from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

    prof = load_profile(_copy_test_profile(tmp_path))
    rob = prof.primary_robot()
    dyn = PinocchioDynamicsModel(
        resolve_asset_path(str(rob.assets.urdf)),
        tcp_frame=rob.assets.tcp_frame,
        joint_offset_rad=list(rob.joint_offset_rad),
        extra_payload_mass_kg=float(rob.mit_v15.gravity_payload_mass_kg),
        extra_payload_com_link6_m=list(rob.mit_v15.gravity_payload_com_link6_m),
    )
    keyframes, _ = build_gravity_excitation_keyframes(dyn, num_poses=26, safety_cfg=rob.safety_shield)

    rng = np.random.default_rng(7)
    q_rows, dq_rows, pid_rows = [], [], []
    prev_k = keyframes[0]
    for idx, kf in enumerate(keyframes):
        for m_i in range(1, 12):
            u = m_i / 11.0
            s = u * u * (3.0 - 2.0 * u)
            ds = (6.0 * u * (1.0 - u)) / 2.2
            q_rows.append((1.0 - s) * prev_k + s * kf)
            dq_rows.append(ds * (kf - prev_k))
            pid_rows.append(-1)
        for _ in range(10):
            q_rows.append(kf.copy())
            dq_rows.append(np.zeros(6, dtype=np.float64))
            pid_rows.append(idx)
        prev_k = kf

    q_arr = np.asarray(q_rows, dtype=np.float64)
    dq_arr = np.asarray(dq_rows, dtype=np.float64)
    pid_arr = np.asarray(pid_rows, dtype=np.int64)
    tg = np.asarray([dyn.gravity(q) for q in q_arr], dtype=np.float64)
    phi = np.asarray([dyn.payload_gravity_regressor(q) for q in q_arr], dtype=np.float64)

    # Case A: Ground truth has unmodeled payload delta [0.12 kg, 0.0048, -0.0036, 0.0084 kg*m]
    true_s = np.array([0.0, 1.00, 0.98, 0.96, 0.92, 0.0], dtype=np.float64)
    true_p = np.array([0.12, 0.0048, -0.0036, 0.0084], dtype=np.float64)
    tm_a = (
        tg * true_s
        + np.einsum("nij,j->ni", phi, true_p)
        + 0.18 * np.tanh(dq_arr / 0.03)
        + 0.06 * dq_arr
        + rng.normal(0.0, 0.012, size=tg.shape)
    )
    fit_a = fit_gravity_and_friction(
        tg,
        tm_a,
        dq_arr,
        save_dir=tmp_path / "dyn_payload",
        prev_gravity_scale=[0.0, 0.90, 0.94, 0.87, 0.85, 0.0],
        payload_regressors=phi,
        pose_ids=pid_arr,
    )
    assert fit_a.payload_delta_accepted is True
    assert fit_a.cv_rmse_before_payload_nm is not None
    assert fit_a.cv_rmse_after_payload_nm is not None
    assert fit_a.cv_rmse_after_payload_nm < fit_a.cv_rmse_before_payload_nm - 0.008

    applied_p = compute_applied_payload_delta(fit_a)
    assert applied_p[0] > 0.03
    assert applied_p[1] == pytest.approx(0.0048, abs=0.003)
    assert applied_p[2] == pytest.approx(-0.0036, abs=0.003)
    assert applied_p[3] == pytest.approx(0.0084, abs=0.0035)
    applied_s = compute_applied_gravity_scale(fit_a, [0.0, 0.90, 0.94, 0.87, 0.85, 0.0])
    assert applied_s[4] == pytest.approx(0.92, abs=0.05)
    assert fit_a.coulomb_nm[1] == pytest.approx(0.18, abs=0.05)
    assert fit_a.viscous_nms_rad[1] == pytest.approx(0.06, abs=0.05)

    # Case B: Pure scale + bias (no payload delta) -> CV gate must reject payload delta cleanly
    true_s_b = np.array([0.0, 1.02, 0.95, 0.88, 0.90, 0.0], dtype=np.float64)
    true_b_b = np.array([0.0, 0.25, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    tm_b = (
        tg * true_s_b
        + true_b_b
        + 0.16 * np.tanh(dq_arr / 0.03)
        + 0.05 * dq_arr
        + rng.normal(0.0, 0.012, size=tg.shape)
    )
    fit_b = fit_gravity_and_friction(
        tg,
        tm_b,
        dq_arr,
        save_dir=tmp_path / "dyn_nopayload",
        prev_gravity_scale=[0.0, 0.90, 0.94, 0.87, 0.85, 0.0],
        payload_regressors=phi,
        pose_ids=pid_arr,
    )
    assert fit_b.payload_delta_accepted is False
    assert compute_applied_payload_delta(fit_b) == [0.0, 0.0, 0.0, 0.0]
    applied_s_b = compute_applied_gravity_scale(fit_b, [0.0, 0.90, 0.94, 0.87, 0.85, 0.0])
    assert applied_s_b[1:5] == pytest.approx([1.02, 0.95, 0.88, 0.90], abs=0.04)


def test_multi_pose_hover_test_4_poses_and_immediate_abort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = _make_mock_ctx(tmp_path, persist_profile_changes=False)
    ctx.start()
    try:
        ctx.bridge.set_gravity_scale(
            [0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            gravity_ff_bias_nm=[0.0] * 6,
            gravity_payload_delta_inertial=[0.0] * 4,
            gravity_static_delta=[],
            gravity_stale=False,
        )
        ctx.profile.primary_robot().mit_v15.gravity_ff_scale = [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
        ctx.profile.primary_robot().mit_v15.gravity_ff_bias_nm = [0.0] * 6
        ctx.profile.primary_robot().mit_v15.gravity_payload_delta_inertial = [0.0] * 4
        ctx.profile.primary_robot().mit_v15.gravity_static_delta = []

        g_pass = HybridTaskGraphSpec(
            graph_id="test_4pose_hover_pass",
            execution_mode=ExecutionMode.SIM_RUN,
            nodes=[
                TaskNodeSpec(
                    id="hover",
                    kind="action",
                    plugin="calibration.gravity_comp_test",
                    params={"hover_duration_s": 0.35, "pass_sag_deg": 2.5, "abort_sag_deg": 8.0},
                )
            ],
        )
        ctx.engine.run_sync(g_pass, timeout_s=12.0)
        snap = ctx.engine.snapshot()
        assert snap["status"] == "succeeded"
        out = snap["nodes"]["hover"]["output"]
        assert out["passed"] is True
        assert out["poses_planned"] == 4
        assert out["poses_tested"] == 4
        assert out["poses_passed"] == 4
        assert len(out["pose_results"]) == 4
        assert [pr["label"] for pr in out["pose_results"]] == [
            "居中标准位",
            "前伸低展位",
            "高举收折位",
            "腕部侧倾位",
        ]
        assert all(isinstance(pr.get("hold_vs_ff_err_nm"), list) and len(pr["hold_vs_ff_err_nm"]) == 6 for pr in out["pose_results"])
        assert all("predicted_drift" in pr for pr in out["pose_results"])

        # Pose-1 early abort must halt immediately and never proceed to poses 2..4
        orig_read = ctx.bridge.read_joint_state
        orig_ft = ctx.bridge.set_free_teach
        in_ft = {"active": False}

        def _spy_ft(active: bool, *, holder: str = "kinesthetic_teach"):
            in_ft["active"] = bool(active)
            return orig_ft(active, holder=holder)

        cnt = {"n": 0}

        def _abort_read():
            st = orig_read()
            if st is not None and in_ft["active"]:
                cnt["n"] += 1
                if cnt["n"] >= 3:
                    q_bad = list(st.q_act_rad)
                    q_bad[1] = float(q_bad[1]) + math.radians(10.0)
                    st = st.model_copy(update={"q_act_rad": q_bad})
            return st

        monkeypatch.setattr(ctx.bridge, "set_free_teach", _spy_ft)
        monkeypatch.setattr(ctx.bridge, "read_joint_state", _abort_read)

        g_abort = HybridTaskGraphSpec(
            graph_id="test_4pose_hover_abort_p1",
            execution_mode=ExecutionMode.SIM_RUN,
            nodes=[
                TaskNodeSpec(
                    id="hover",
                    kind="action",
                    plugin="calibration.gravity_comp_test",
                    params={"hover_duration_s": 1.0, "pass_sag_deg": 2.5, "abort_sag_deg": 8.0},
                )
            ],
        )
        ctx.engine.run_sync(g_abort, timeout_s=10.0)
        snap_ab = ctx.engine.snapshot()
        assert snap_ab["status"] == "failed"
        out_ab = snap_ab["nodes"]["hover"]["output"]
        assert out_ab["early_aborted"] is True
        assert out_ab["poses_tested"] == 1
        assert out_ab["poses_passed"] == 0
        assert ctx.bridge.get_safety_status().active_mode == ControlMode.HOLD_GRAVITY
    finally:
        ctx.stop()


def test_static_gravity_regressor_exactness_clamping_and_hash_guard(tmp_path: Path) -> None:
    from rebot_contracts import load_profile
    from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

    prof = load_profile(_copy_test_profile(tmp_path))
    rob = prof.primary_robot()
    rob.mit_v15.gravity_ff_scale = [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    rob.mit_v15.gravity_ff_bias_nm = [0.0] * 6

    urdf_path = resolve_asset_path(str(rob.assets.urdf))
    asset_hash = str(rob.assets.compiled_hash or "hash_ok")
    dyn = PinocchioDynamicsModel(
        urdf_path,
        tcp_frame=rob.assets.tcp_frame,
        joint_offset_rad=list(rob.joint_offset_rad),
        extra_payload_mass_kg=float(rob.mit_v15.gravity_payload_mass_kg),
        extra_payload_com_link6_m=list(rob.mit_v15.gravity_payload_com_link6_m),
        asset_hash=asset_hash,
    )

    pi_nom = dyn.nominal_static_params()
    assert pi_nom.size == dyn.n_static_params
    for q in (
        np.array([0.00, 0.58, 0.68, 0.35, 0.00, 0.00]),
        np.array([0.00, 0.84, 0.54, -0.42, 0.00, 0.00]),
        np.array([-0.15, 0.85, 0.95, -0.75, 0.95, 0.60]),
    ):
        g = dyn.gravity(q)
        g_reg = dyn.static_gravity_regressor(q) @ pi_nom
        assert np.allclose(g_reg, g, atol=1e-12)

    q_ext = np.array([0.00, 0.84, 0.54, -0.42, 0.00, 0.00], dtype=np.float64)
    g_ext = dyn.gravity(q_ext)
    # Valid small delta within HARD_MAX_STATIC_DELTA_TAU_NM
    delta_small = np.zeros(dyn.n_static_params, dtype=np.float64)
    delta_small[4:8] = 0.05 * pi_nom[4:8]
    dyn.reset_gravity_ramp()
    tau_with_delta = dyn.compute_p3_gravity_tau(
        q_ext,
        2.0,
        rob.mit_v15,
        static_delta_override=delta_small,
        static_delta_hash_override=asset_hash,
    )
    expected_small = (g_ext + dyn.static_delta_tau(q_ext, delta_small)) * np.asarray(rob.mit_v15.gravity_ff_scale, dtype=np.float64)
    expected_small[0] = 0.0
    assert np.allclose(tau_with_delta, expected_small, atol=1e-4)

    # Non-unit motor Kt scale must multiply (g_raw + static_delta_tau) uniformly
    scale_nonunit = [0.0, 1.0, 0.94, 1.02, 0.98, 0.0]
    dyn.reset_gravity_ramp()
    tau_scaled_delta = dyn.compute_p3_gravity_tau(
        q_ext,
        2.0,
        rob.mit_v15,
        scale_override=scale_nonunit,
        static_delta_override=delta_small,
        static_delta_hash_override=asset_hash,
    )
    expected_scaled = (g_ext + dyn.static_delta_tau(q_ext, delta_small)) * np.asarray(scale_nonunit, dtype=np.float64)
    expected_scaled[0] = 0.0
    assert np.allclose(tau_scaled_delta, expected_scaled, atol=1e-4)

    # Oversized delta contribution must clip to HARD_MAX_STATIC_DELTA_TAU_NM
    delta_big = np.zeros(dyn.n_static_params, dtype=np.float64)
    delta_big[4:8] = 0.80 * pi_nom[4:8]
    tau_sd_clipped = dyn.static_delta_tau(q_ext, delta_big)
    assert np.all(np.abs(tau_sd_clipped) <= np.asarray(HARD_MAX_STATIC_DELTA_TAU_NM) + 1e-9)

    # Hash mismatch ignores stale delta completely
    dyn.reset_gravity_ramp()
    tau_mismatch = dyn.compute_p3_gravity_tau(
        q_ext,
        2.0,
        rob.mit_v15,
        static_delta_override=delta_small,
        static_delta_hash_override="stale_wrong_hash",
    )
    expected_nom = g_ext * np.asarray(rob.mit_v15.gravity_ff_scale, dtype=np.float64)
    expected_nom[0] = 0.0
    assert np.allclose(tau_mismatch, expected_nom, atol=1e-4)

    # Cradle fade near stowed zero still zeroes torque
    dyn.reset_gravity_ramp()
    tau_zero = dyn.compute_p3_gravity_tau(
        np.array([0.0, 0.01, 0.01, 0.0, 0.0, 0.0]),
        2.0,
        rob.mit_v15,
        shutdown_mode=True,
        static_delta_override=delta_small,
        static_delta_hash_override=asset_hash,
    )
    assert np.allclose(tau_zero, np.zeros(6), atol=1e-6)


def test_16_pose_bidirectional_singularity_free_tour(tmp_path: Path) -> None:
    from rebot_calib_plugins.gravity_friction_sysid import _check_segment_fk, _pose_fk_metrics, _pose_manip
    from rebot_contracts import load_profile
    from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

    prof = load_profile(_copy_test_profile(tmp_path))
    rob = prof.primary_robot()
    dyn = PinocchioDynamicsModel(
        resolve_asset_path(str(rob.assets.urdf)),
        tcp_frame=rob.assets.tcp_frame,
        joint_offset_rad=list(rob.joint_offset_rad),
        asset_hash=str(rob.assets.compiled_hash or ""),
    )
    keyframes, diag = build_gravity_excitation_keyframes(
        dyn, num_poses=16, safety_cfg=rob.safety_shield, bidirectional=True
    )
    assert diag["pose_count"] == 16
    assert diag["visit_count"] == 32
    assert diag["min_manipulability"] >= 0.0018
    assert diag["base_regressor_cond"] < 25.0
    assert diag["fk_segment_checks_passed"] is True
    assert diag["per_joint_tau_g_span_nm"][1] >= 12.0

    visits = diag["visits"]
    by_pid: dict[int, set[int]] = {}
    target_qs: list[np.ndarray] = []
    for v in visits:
        pid = int(v["pose_id"])
        by_pid.setdefault(pid, set()).add(int(v["direction"]))
        tq = np.asarray(v["target_q"], dtype=np.float64)
        target_qs.append(tq)
        ok, _, _, _ = _pose_fk_metrics(dyn, tq, safety_cfg=rob.safety_shield)
        assert ok and _pose_manip(dyn, tq) >= 0.0018
        if v["pre_q"] is not None:
            pq = np.asarray(v["pre_q"], dtype=np.float64)
            ok_p, _, _, _ = _pose_fk_metrics(dyn, pq, safety_cfg=rob.safety_shield)
            assert ok_p and _pose_manip(dyn, pq) >= 0.0014
            assert _check_segment_fk(dyn, pq, tq, safety_cfg=rob.safety_shield, min_manip=0.0)
    assert all(dirs == {-1, 1} for dirs in by_pid.values())
    for lbl, hq in HOVER_TEST_DEFAULT_POSES:
        assert any(np.allclose(tq, np.asarray(hq), atol=1e-2) for tq in target_qs), f"16-pose tour missed hover pose {lbl}"
    g_targets = np.asarray([dyn.gravity(tq) for tq in target_qs], dtype=np.float64)
    assert float(np.max(g_targets[:, 1])) >= 4.5
    for i in range(1, len(keyframes)):
        assert not np.allclose(keyframes[i - 1], keyframes[i], atol=1e-4)


def test_three_stage_base_delta_recovers_proximal_distal_mismatch_and_cancels_stiction(tmp_path: Path) -> None:
    from rebot_contracts import load_profile
    from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

    prof = load_profile(_copy_test_profile(tmp_path))
    rob = prof.primary_robot()
    asset_hash = str(rob.assets.compiled_hash or "")
    dyn = PinocchioDynamicsModel(
        resolve_asset_path(str(rob.assets.urdf)),
        tcp_frame=rob.assets.tcp_frame,
        joint_offset_rad=list(rob.joint_offset_rad),
        asset_hash=asset_hash,
    )
    _, diag = build_gravity_excitation_keyframes(dyn, num_poses=16, safety_cfg=rob.safety_shield, bidirectional=True)
    visits = diag["visits"]

    pi_nom = dyn.nominal_static_params()
    pi_true = pi_nom.copy()
    pi_true[4:8] *= 1.15
    pi_true[8:12] *= 1.08
    pi_true[20:24] *= 0.78
    q_off = np.array([0.0, np.deg2rad(3.0), np.deg2rad(-2.0), np.deg2rad(1.5), 0.0, 0.0])

    rng = np.random.default_rng(101)
    q_rows, dq_rows, pid_rows, sign_rows, tm_rows = [], [], [], [], []
    prev_k = np.asarray(visits[0]["target_q"], dtype=np.float64)
    for v in visits:
        kf = np.asarray(v["target_q"], dtype=np.float64)
        sgn = int(v["direction"])
        pid = int(v["pose_id"])
        for m_i in range(1, 10):
            u = m_i / 9.0
            s = u * u * (3.0 - 2.0 * u)
            ds = (6.0 * u * (1.0 - u)) / 2.0
            q_m = (1.0 - s) * prev_k + s * kf
            dq_m = ds * (kf - prev_k)
            g_true = dyn.static_gravity_regressor(q_m + q_off) @ pi_true
            tm_rows.append(g_true + 0.16 * np.tanh(dq_m / 0.03) + 0.05 * dq_m)
            q_rows.append(q_m)
            dq_rows.append(dq_m)
            pid_rows.append(-1)
            sign_rows.append(0)
        for _ in range(6):
            g_true_s = dyn.static_gravity_regressor(kf + q_off) @ pi_true
            # Strong +/-0.30 Nm stiction bias aligned with approach direction (cancelled by bidirectional avg!)
            tm_rows.append(g_true_s + sgn * 0.30 + rng.normal(0.0, 0.008, size=6))
            q_rows.append(kf.copy())
            dq_rows.append(np.zeros(6, dtype=np.float64))
            pid_rows.append(pid)
            sign_rows.append(sgn)
        prev_k = kf

    q_arr = np.asarray(q_rows, dtype=np.float64)
    dq_arr = np.asarray(dq_rows, dtype=np.float64)
    tm_arr = np.asarray(tm_rows, dtype=np.float64)
    pid_arr = np.asarray(pid_rows, dtype=np.int64)
    sign_arr = np.asarray(sign_rows, dtype=np.int64)
    tg_arr = np.asarray([dyn.gravity(row) for row in q_arr], dtype=np.float64)
    phi_arr = np.asarray([dyn.payload_gravity_regressor(row) for row in q_arr], dtype=np.float64)
    Y_arr = np.asarray([dyn.static_gravity_regressor(row) for row in q_arr], dtype=np.float64)
    hover_reg = [
        (lbl, dyn.gravity(np.asarray(hq)), dyn.static_gravity_regressor(np.asarray(hq)))
        for lbl, hq in HOVER_TEST_DEFAULT_POSES
    ]

    fit = fit_gravity_and_friction(
        tg_arr,
        tm_arr,
        dq_arr,
        save_dir=tmp_path / "dyn_base",
        prev_gravity_scale=[0.0, 0.90, 0.94, 0.87, 0.85, 0.0],
        payload_regressors=phi_arr,
        pose_ids=pid_arr,
        static_regressors=Y_arr,
        approach_signs=sign_arr,
        q_meas=q_arr,
        static_delta_hash=asset_hash,
        nominal_static_params=pi_nom,
        hover_eval_regressors=hover_reg,
    )
    assert fit.base_delta_accepted is True
    assert fit.model_type == "base_delta_v1"
    assert fit.cv_rmse_legacy_nm is not None and fit.cv_rmse_base_nm is not None
    assert fit.cv_rmse_base_nm <= 0.90 * fit.cv_rmse_legacy_nm
    assert fit.per_pose_diagnostics is not None and len(fit.per_pose_diagnostics) == 16
    assert fit.static_friction_est_nm is not None and fit.static_friction_est_nm[1] == pytest.approx(0.30, abs=0.05)

    sd_vec, sd_hash = compute_applied_static_delta(fit)
    assert sd_hash == asset_hash and len(sd_vec) == dyn.n_static_params
    bias_app = np.asarray(compute_applied_gravity_bias(fit), dtype=np.float64)
    scale_app = np.asarray(compute_applied_gravity_scale(fit), dtype=np.float64)

    # All 4 representative hover poses must match true gravity within < 0.08 Nm on J2..J5!
    sd_arr = np.asarray(sd_vec, dtype=np.float64)
    for lbl, hq_list in HOVER_TEST_DEFAULT_POSES:
        hq = np.asarray(hq_list, dtype=np.float64)
        g_true_h = dyn.static_gravity_regressor(hq + q_off) @ pi_true
        g_pred_h = (dyn.gravity(hq) + dyn.static_delta_tau(hq, sd_arr)) * scale_app + bias_app
        max_err = float(np.max(np.abs(g_pred_h[1:5] - g_true_h[1:5])))
        assert max_err < 0.08, f"Hover pose {lbl} error {max_err:.4f} Nm >= 0.08 Nm"

    # Case B: Pure per-axis scale+bias should cleanly reject base delta and fall back to legacy_scale
    true_s_leg = np.array([0.0, 0.96, 0.92, 0.88, 0.90, 0.0])
    tm_leg = tg_arr * true_s_leg + 0.16 * np.tanh(dq_arr / 0.03) + 0.05 * dq_arr + rng.normal(0.0, 0.008, size=tg_arr.shape)
    fit_leg = fit_gravity_and_friction(
        tg_arr,
        tm_leg,
        dq_arr,
        save_dir=tmp_path / "dyn_leg",
        prev_gravity_scale=[0.0, 0.90, 0.94, 0.87, 0.85, 0.0],
        payload_regressors=phi_arr,
        pose_ids=pid_arr,
        static_regressors=Y_arr,
        approach_signs=sign_arr,
        q_meas=q_arr,
        static_delta_hash=asset_hash,
        nominal_static_params=pi_nom,
        hover_eval_regressors=hover_reg,
    )
    assert fit_leg.base_delta_accepted is False
    assert fit_leg.model_type == "legacy_scale"
    assert compute_applied_static_delta(fit_leg) == ([], "")


def test_real_b601_conditions_tau_cmd_irls_recovers_all_4_hover_poses(tmp_path: Path) -> None:
    """Reproduce RobStride tau_act!=tau_cmd, J3 Kt mismatch + repeatable cogging ripple, and missing +g2 prior."""
    from rebot_contracts import load_profile
    from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

    prof = load_profile(_copy_test_profile(tmp_path))
    rob = prof.primary_robot()
    asset_hash = str(rob.assets.compiled_hash or "")
    dyn = PinocchioDynamicsModel(
        resolve_asset_path(str(rob.assets.urdf)),
        tcp_frame=rob.assets.tcp_frame,
        joint_offset_rad=list(rob.joint_offset_rad),
        asset_hash=asset_hash,
    )
    _, diag = build_gravity_excitation_keyframes(dyn, num_poses=16, safety_cfg=rob.safety_shield, bidirectional=True)
    visits = diag["visits"]

    pi_nom = dyn.nominal_static_params()
    pi_true = pi_nom.copy()
    pi_true[4:8] *= 1.10
    pi_true[8:12] *= 1.07
    pi_true[20:24] *= 0.84
    q_off = np.array([0.0, np.deg2rad(2.2), np.deg2rad(-1.6), np.deg2rad(1.2), 0.0, 0.0])
    kt_true = np.array([1.0, 1.0, 0.92, 1.01, 0.99, 1.0], dtype=np.float64)

    def _true_cmd_torque(q6: np.ndarray) -> np.ndarray:
        tau = (dyn.static_gravity_regressor(q6 + q_off) @ pi_true) * kt_true
        # Non-rigid-body repeatable J3 motor ripple (~ +/-0.35 Nm) matching hardware signature
        tau[2] += 0.35 * math.sin(31.0 * float(q6[2]))
        tau[0] = 0.0
        return tau

    rng = np.random.default_rng(202612)
    q_rows, dq_rows, pid_rows, sign_rows, cmd_rows, act_rows = [], [], [], [], [], []
    act_gain = np.array([1.084, 1.061, 1.013, 0.996, 0.975, 0.945], dtype=np.float64)
    act_off = np.array([-0.050, -0.102, 0.082, -0.019, -0.021, -0.020], dtype=np.float64)

    for v in visits:
        kf = np.asarray(v["target_q"], dtype=np.float64)
        sgn = int(v["direction"])
        pid = int(v["pose_id"])
        for _ in range(8):
            tau_cmd_s = _true_cmd_torque(kf) + sgn * 0.25 + rng.normal(0.0, 0.008, size=6)
            tau_act_s = tau_cmd_s * act_gain + act_off + rng.normal(0.0, 0.012, size=6)
            cmd_rows.append(tau_cmd_s)
            act_rows.append(tau_act_s)
            q_rows.append(kf.copy())
            dq_rows.append(np.zeros(6, dtype=np.float64))
            pid_rows.append(pid)
            sign_rows.append(sgn)

    q_arr = np.asarray(q_rows, dtype=np.float64)
    dq_arr = np.asarray(dq_rows, dtype=np.float64)
    t_cmd_arr = np.asarray(cmd_rows, dtype=np.float64)
    t_act_arr = np.asarray(act_rows, dtype=np.float64)
    pid_arr = np.asarray(pid_rows, dtype=np.int64)
    sign_arr = np.asarray(sign_rows, dtype=np.int64)
    tg_arr = np.asarray([dyn.gravity(row) for row in q_arr], dtype=np.float64)
    phi_arr = np.asarray([dyn.payload_gravity_regressor(row) for row in q_arr], dtype=np.float64)
    Y_arr = np.asarray([dyn.static_gravity_regressor(row) for row in q_arr], dtype=np.float64)
    hover_reg = [
        (lbl, dyn.gravity(np.asarray(hq)), dyn.static_gravity_regressor(np.asarray(hq)))
        for lbl, hq in HOVER_TEST_DEFAULT_POSES
    ]

    fit = fit_gravity_and_friction(
        tg_arr,
        t_cmd_arr,
        dq_arr,
        save_dir=tmp_path / "dyn_real_sim",
        prev_gravity_scale=[0.0, 1.0, 0.95, 0.98, 0.85, 0.0],
        payload_regressors=phi_arr,
        pose_ids=pid_arr,
        static_regressors=Y_arr,
        approach_signs=sign_arr,
        q_meas=q_arr,
        static_delta_hash=asset_hash,
        nominal_static_params=pi_nom,
        hover_eval_regressors=hover_reg,
        tau_act_meas=t_act_arr,
        torque_source="tau_cmd_nm",
    )
    assert fit.cv_method == "loo"
    assert fit.torque_source == "tau_cmd_nm"
    assert fit.base_delta_accepted is True
    assert fit.model_type == "base_delta_v1"
    assert fit.tau_act_vs_cmd is not None and len(fit.tau_act_vs_cmd) == 6
    assert fit.tau_act_vs_cmd[1]["gain"] == pytest.approx(1.061, abs=0.015)
    assert fit.tau_act_vs_cmd[1]["offset_nm"] == pytest.approx(-0.102, abs=0.025)

    applied_scale = np.asarray(compute_applied_gravity_scale(fit), dtype=np.float64)
    assert applied_scale[2] == pytest.approx(0.92, abs=0.05)
    sd_vec, sd_hash = compute_applied_static_delta(fit)
    assert sd_hash == asset_hash
    sd_arr = np.asarray(sd_vec, dtype=np.float64)
    bias_arr = np.asarray(compute_applied_gravity_bias(fit), dtype=np.float64)

    for lbl, hq_list in HOVER_TEST_DEFAULT_POSES:
        hq = np.asarray(hq_list, dtype=np.float64)
        tau_true_h = _true_cmd_torque(hq)
        tau_pred_h = (dyn.gravity(hq) + dyn.static_delta_tau(hq, sd_arr)) * applied_scale + bias_arr
        for ji, jname in ((1, "J2"), (3, "J4"), (4, "J5")):
            err = abs(float(tau_pred_h[ji] - tau_true_h[ji]))
            assert err < 0.08, f"{lbl} {jname} error {err:.4f} Nm >= 0.08 Nm"


def test_hover_abort_direction_uses_aborted_pose_not_global_rise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pose 2 rising +18mm without aborting must NOT cause Pose 3's -17mm drop abort to report 防上飘."""
    ctx = _make_mock_ctx(tmp_path, persist_profile_changes=False)
    ctx.start()
    try:
        ctx.bridge.set_gravity_scale(
            [0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            gravity_ff_bias_nm=[0.0] * 6,
            gravity_payload_delta_inertial=[0.0] * 4,
            gravity_static_delta=[],
            gravity_stale=False,
        )
        ctx.profile.primary_robot().mit_v15.gravity_ff_scale = [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
        ctx.profile.primary_robot().mit_v15.gravity_ff_bias_nm = [0.0] * 6
        ctx.profile.primary_robot().mit_v15.gravity_payload_delta_inertial = [0.0] * 4
        ctx.profile.primary_robot().mit_v15.gravity_static_delta = []

        orig_read = ctx.bridge.read_joint_state
        orig_ft = ctx.bridge.set_free_teach
        ft_calls = {"pose_num": 0, "active": False, "reads": 0}

        def _spy_ft(active: bool, *, holder: str = "kinesthetic_teach"):
            if active:
                ft_calls["pose_num"] += 1
                ft_calls["reads"] = 0
            ft_calls["active"] = bool(active)
            return orig_ft(active, holder=holder)

        def _pose2_rise_pose3_drop():
            st = orig_read()
            if st is not None and ft_calls["active"]:
                ft_calls["reads"] += 1
                if ft_calls["pose_num"] == 2 and ft_calls["reads"] >= 2:
                    # Pose 2 stays inside the test pass band before the injected drop
                    q_mod = list(st.q_act_rad)
                    q_mod[1] = float(q_mod[1]) - math.radians(1.0)
                    tcp_mod = (st.tcp_pos_m[0], st.tcp_pos_m[1], float(st.tcp_pos_m[2]) + 0.018)
                    st = st.model_copy(update={"q_act_rad": q_mod, "tcp_pos_m": tcp_mod})
                elif ft_calls["pose_num"] == 3 and ft_calls["reads"] >= 2:
                    # Pose 3 drops -17mm and hits > 8deg joint sag abort
                    q_mod = list(st.q_act_rad)
                    q_mod[1] = float(q_mod[1]) + math.radians(8.5)
                    tcp_mod = (st.tcp_pos_m[0], st.tcp_pos_m[1], float(st.tcp_pos_m[2]) - 0.017)
                    st = st.model_copy(update={"q_act_rad": q_mod, "tcp_pos_m": tcp_mod})
            return st

        monkeypatch.setattr(ctx.bridge, "set_free_teach", _spy_ft)
        monkeypatch.setattr(ctx.bridge, "read_joint_state", _pose2_rise_pose3_drop)

        g_test = HybridTaskGraphSpec(
            graph_id="test_hover_pose3_drop_after_pose2_rise",
            execution_mode=ExecutionMode.SIM_RUN,
            nodes=[
                TaskNodeSpec(
                    id="hover",
                    kind="action",
                    plugin="calibration.gravity_comp_test",
                    params={"hover_duration_s": 0.20, "pass_sag_deg": 4.0, "pass_drop_mm": 22, "abort_sag_deg": 8.0},
                )
            ],
        )
        ctx.engine.run_sync(g_test, timeout_s=12.0)
        snap = ctx.engine.snapshot()
        assert snap["status"] == "failed"
        node_out = snap["nodes"]["hover"]["output"]
        node_sum = snap["nodes"]["hover"]["summary"]
        assert node_out["early_aborted"] is True
        assert node_out["poses_tested"] == 3
        assert node_out["abort_direction"] == "downward"
        assert "防摔" in node_sum
        assert "防上飘" not in node_sum
    finally:
        ctx.stop()


def test_compute_applied_scale_never_mixes_unbiased_scale_with_bias(tmp_path: Path) -> None:
    """When |torque_bias_nm| > 0.45 Nm, compute_applied_gravity_scale MUST stay paired with fit.gravity_scale."""
    rng = np.random.default_rng(314)
    tg = np.zeros((32, 6), dtype=np.float64)
    tg[:, 1] = np.linspace(-7.0, 5.5, 32)
    tg[:, 2] = np.linspace(2.5, 8.5, 32)
    tg[:, 3] = np.linspace(-0.2, 2.5, 32)
    tg[:, 4] = np.linspace(-1.0, 1.0, 32)
    tm = tg * np.array([0.0, 0.97, 0.92, 0.89, 0.70, 0.0]) + np.array([0.0, 0.55, -0.06, 0.02, 0.07, 0.0])
    tm += rng.normal(0.0, 0.005, size=tm.shape)
    pid = np.repeat(np.arange(16), 2)
    sgn = np.tile([1, -1], 16)

    fit = fit_gravity_and_friction(
        tg,
        tm,
        np.zeros_like(tg),
        pose_ids=pid,
        approach_signs=sgn,
        write_snapshot=False,
    )
    assert abs(fit.torque_bias_nm[1]) > 0.45
    assert abs(fit.gravity_scale[1] - fit.effective_gravity_scale[1]) > 0.02
    app_scale = compute_applied_gravity_scale(fit)
    app_bias = compute_applied_gravity_bias(fit)
    assert app_scale[1] == pytest.approx(fit.gravity_scale[1], abs=1e-4)
    assert app_scale[1] != pytest.approx(fit.effective_gravity_scale[1], abs=0.01)
    assert app_bias[1] == pytest.approx(0.55, abs=0.03)


def test_select_trim_probe_poses_and_two_stage_fusion_hover_accuracy(tmp_path: Path) -> None:
    """Stage 1 (tau_act) + Stage 2 (6-pose tau_ff probe) must align channels and recover <0.06 Nm on all 4 hover poses."""
    from rebot_contracts import load_profile
    from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

    prof = load_profile(_copy_test_profile(tmp_path))
    rob = prof.primary_robot()
    asset_hash = str(rob.assets.compiled_hash or "")
    dyn = PinocchioDynamicsModel(
        resolve_asset_path(str(rob.assets.urdf)),
        tcp_frame=rob.assets.tcp_frame,
        joint_offset_rad=list(rob.joint_offset_rad),
        asset_hash=asset_hash,
    )
    _, diag = build_gravity_excitation_keyframes(dyn, num_poses=16, safety_cfg=rob.safety_shield, bidirectional=True)
    unique_kf = [np.asarray(v["target_q"], dtype=np.float64) for v in diag["visits"] if int(v["direction"]) == 1]
    assert all(v.get("post_q") is not None for v in diag["visits"][:12])

    probe_plan = select_trim_probe_poses(dyn, unique_kf, safety_cfg=rob.safety_shield, num_probes=6)
    assert len(probe_plan) == 6
    for lbl, _ in HOVER_TEST_DEFAULT_POSES:
        assert any(p["label"] == lbl for p in probe_plan)

    pi_nom = dyn.nominal_static_params()
    pi_true = pi_nom.copy()
    pi_true[4:8] *= 1.08
    pi_true[20:24] *= 0.84
    q_off = np.array([0.0, np.deg2rad(4.2), np.deg2rad(-1.5), 0.0, 0.0, 0.0])

    def _true_ff(q6: np.ndarray) -> np.ndarray:
        out = dyn.static_gravity_regressor(q6 + q_off) @ pi_true + np.array([0.0, 0.12, -0.05, 0.02, 0.04, 0.0])
        out[0] = 0.0
        return out

    def _true_act(q6: np.ndarray) -> np.ndarray:
        return _true_ff(q6) * np.array([1.0, 1.06, 1.03, 1.00, 0.98, 1.0]) + np.array([0.0, -0.18, 0.04, -0.03, -0.02, 0.0])

    rng = np.random.default_rng(777)
    s1_q, s1_dq, s1_tm, s1_tc, s1_pid, s1_sgn = [], [], [], [], [], []
    for v in diag["visits"]:
        tq = np.asarray(v["target_q"], dtype=np.float64)
        sgn = int(v["direction"])
        pid = int(v["pose_id"])
        for _ in range(4):
            s1_q.append(tq)
            s1_dq.append(np.zeros(6))
            s1_tm.append(_true_act(tq) + sgn * 0.25 + rng.normal(0.0, 0.03, 6))
            s1_tc.append(_true_ff(tq) + sgn * 0.25 + rng.normal(0.0, 0.08, 6))
            s1_pid.append(pid)
            s1_sgn.append(sgn)

    s1_q_arr = np.asarray(s1_q)
    s1_pid_arr = np.asarray(s1_pid)
    probe_poses = []
    for pr in probe_plan:
        qp = np.asarray(pr["q_rad"], dtype=np.float64)
        ff_t = _true_ff(qp)
        act_t = _true_act(qp)
        probe_poses.append(
            {
                "label": pr["label"],
                "q_rad": qp.tolist(),
                "g_model_nm": dyn.gravity(qp).tolist(),
                "static_regressor": dyn.static_gravity_regressor(qp).tolist(),
                "payload_regressor": dyn.payload_gravity_regressor(qp).tolist(),
                "tau_ff_plus_nm": (ff_t + 0.30).tolist(),
                "tau_ff_minus_nm": (ff_t - 0.30).tolist(),
                "tau_ff_true_nm": ff_t.tolist(),
                "fc_est_nm": [0.30] * 6,
                "kp_err_nm": [0.004] * 6,
                "tau_act_med_nm": act_t.tolist(),
            }
        )

    jg_list = []
    eps = 1e-4
    for q_k in unique_kf:
        Jg = np.zeros((6, 6), dtype=np.float64)
        for j in range(6):
            qp, qm = q_k.copy(), q_k.copy()
            qp[j] += eps
            qm[j] -= eps
            Jg[:, j] = (dyn.gravity(qp) - dyn.gravity(qm)) / (2.0 * eps)
        jg_list.append(Jg)

    fit = fit_gravity_and_friction(
        np.asarray([dyn.gravity(r) for r in s1_q_arr]),
        np.asarray(s1_tm),
        np.asarray(s1_dq),
        save_dir=tmp_path / "dyn_2s",
        payload_regressors=np.asarray([dyn.payload_gravity_regressor(r) for r in s1_q_arr]),
        pose_ids=s1_pid_arr,
        static_regressors=np.asarray([dyn.static_gravity_regressor(r) for r in s1_q_arr]),
        approach_signs=np.asarray(s1_sgn),
        q_meas=s1_q_arr,
        static_delta_hash=asset_hash,
        nominal_static_params=pi_nom,
        hover_eval_regressors=[(l, dyn.gravity(np.asarray(h)), dyn.static_gravity_regressor(np.asarray(h))) for l, h in HOVER_TEST_DEFAULT_POSES],
        tau_cmd_meas=np.asarray(s1_tc),
        torque_source="two_stage_tau_ff_probe",
        trim_probe_poses=probe_poses,
        gravity_jacobians=np.asarray(jg_list),
    )
    assert fit.trim_probe_count == 6
    assert fit.trim_probe_rmse_nm is not None and fit.trim_probe_rmse_nm < 0.05
    assert fit.channel_align is not None and abs(fit.channel_align[1]["gain"] - (1.0 / 1.06)) < 0.04
    assert fit.zero_offset_diag_deg is not None
    assert max(abs(fit.zero_offset_diag_deg[1]), abs(fit.zero_offset_diag_deg[2])) >= 2.5

    app_s = np.asarray(compute_applied_gravity_scale(fit), dtype=np.float64)
    app_b = np.asarray(compute_applied_gravity_bias(fit), dtype=np.float64)
    sd_vec, _ = compute_applied_static_delta(fit)
    sd_arr = np.asarray(sd_vec, dtype=np.float64) if sd_vec else None
    for lbl, hq_list in HOVER_TEST_DEFAULT_POSES:
        hq = np.asarray(hq_list, dtype=np.float64)
        ts = dyn.static_delta_tau(hq, sd_arr) if sd_arr is not None else np.zeros(6)
        pred_h = (dyn.gravity(hq) + ts) * app_s + app_b
        err = float(np.max(np.abs(pred_h[1:5] - _true_ff(hq)[1:5])))
        assert err < 0.06, f"Hover {lbl} error {err:.4f} >= 0.06 Nm"
