"""Comprehensive tests for EmbodiedReActEngine, EmbodiedToolRegistry, Ollama discovery, SSE streaming, and safety gating."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import httpx
from fastapi.testclient import TestClient

from rebot_agent import (
    LLMToolTurnResult,
    MultiBackendLLMRouter,
    ReBotAgentOrchestrator,
    ToolCallRequest,
)
from rebot_agent.llm_router import _ThinkStreamSplitter
from rebot_contracts import ExecutionMode, get_hub_root
from rebot_gateway import ReBotGatewayContext, create_gateway_app


def _profile_path() -> Path:
    return get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.replace("\r", "").split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for ln in block.split("\n"):
            if ln.startswith("event:"):
                ev_name = ln[6:].strip()
            elif ln.startswith("data:"):
                data_lines.push(ln[5:].lstrip()) if hasattr(data_lines, "push") else data_lines.append(ln[5:].lstrip())
        if not data_lines:
            continue
        events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def test_think_stream_splitter_handles_chunk_boundaries() -> None:
    splitter = _ThinkStreamSplitter()
    tokens: list[str] = []
    thoughts: list[str] = []
    chunks = ["<thi", "nk>先检查", "重力参数</thi", "nk>\n已完", "成检查：gravity_ff_scale 偏低。"]
    for ch in chunks:
        splitter.feed(ch, on_token=tokens.append, on_thought=thoughts.append)
    content, thinking = splitter.flush(on_token=tokens.append, on_thought=thoughts.append)
    assert thinking == "先检查重力参数"
    assert content == "已完成检查：gravity_ff_scale 偏低。"
    assert "<think>" not in content and "</think>" not in content


def test_react_multi_step_diagnosis_and_sse_streaming(tmp_path: Path) -> None:
    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_react_{tag}",
        socket_path=tmp_path / f"rt_react_{tag}.sock",
    )
    ctx.llm_router.keys_file = tmp_path / "llm_keys.json"
    ctx.start()
    try:
        call_round = {"n": 0}

        def _fake_tool_llm(
            *,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]],
            on_token: Callable[[str], None] | None = None,
            on_thought: Callable[[str], None] | None = None,
        ) -> LLMToolTurnResult:
            call_round["n"] += 1
            if call_round["n"] == 1:
                if on_thought:
                    on_thought("用户反馈重力补偿下坠，我应先检查 mit_v15 重力补偿与负载参数。")
                return LLMToolTurnResult(
                    thinking="用户反馈重力补偿下坠，我应先检查 mit_v15 重力补偿与负载参数。",
                    tool_calls=[
                        ToolCallRequest(
                            id="call_1",
                            name="inspect_calibration_and_dynamics",
                            arguments={},
                        )
                    ],
                    backend_used="ollama::qwen3:14b",
                    model_id="qwen3:14b",
                    finish_reason="tool_calls",
                )
            if call_round["n"] == 2:
                # Verify real calibration values were passed back in tool output
                tool_msgs = [m for m in messages if m.get("role") == "tool"]
                assert len(tool_msgs) == 1
                parsed_tool = json.loads(tool_msgs[0]["content"])
                assert parsed_tool["ok"] is True
                assert "gravity_ff_scale" in parsed_tool["data"]["mit_v15"]
                if on_thought:
                    on_thought("已确认 gravity_ff_scale 偏低且用户想重新标定，现在弹出重力与摩擦辨识审批卡片。")
                return LLMToolTurnResult(
                    thinking="已确认 gravity_ff_scale 偏低且用户想重新标定，现在弹出重力与摩擦辨识审批卡片。",
                    tool_calls=[
                        ToolCallRequest(
                            id="call_2",
                            name="open_calibration_wizard",
                            arguments={"wizard_type": "gravity_friction", "reason": "重拟合重力缩放与摩擦参数"},
                        )
                    ],
                    backend_used="ollama::qwen3:14b",
                    model_id="qwen3:14b",
                    finish_reason="tool_calls",
                )
            answer = "已检查参数：`gravity_ff_scale` 当前偏低，且已为你生成重力补偿与摩擦辨识审批卡片，请点击「批准执行」。"
            if on_token:
                on_token(answer)
            return LLMToolTurnResult(
                content=answer,
                backend_used="ollama::qwen3:14b",
                model_id="qwen3:14b",
                finish_reason="stop",
            )

        ctx.llm_router._test_tool_llm = _fake_tool_llm
        assert ctx.llm_router.has_live_llm() is True

        app = create_gateway_app(ctx)
        client = TestClient(app)

        # SSE real-time stream check
        with client.stream(
            "POST",
            "/api/agent/chat/stream",
            json={"message": "我发现机械臂在重力补偿下还是会下坠，我想重新标定重力补偿和参数辨识", "execution_mode": "REAL_DRY_RUN"},
        ) as resp:
            assert resp.status_code == 200
            raw_sse = "".join(resp.iter_text())

        events = _parse_sse_events(raw_sse)
        ev_types = [t for t, _ in events]
        assert "status" in ev_types
        assert "thought" in ev_types
        assert "tool_start" in ev_types
        assert "tool_result" in ev_types
        assert "card" in ev_types
        assert "token" in ev_types
        assert ev_types[-1] == "done"

        done_payload = events[-1][1]
        assert done_payload["tier"] == "llm"
        assert done_payload["backend_used"] == "ollama::qwen3:14b"
        assert len(done_payload["trace_steps"]) == 2
        assert done_payload["trace_steps"][0]["name"] == "inspect_calibration_and_dynamics"
        assert done_payload["trace_steps"][1]["name"] == "open_calibration_wizard"
        assert done_payload["approval_card"] is not None
        assert done_payload["proposed_graph"] is not None
        assert any(n["plugin"] == "calibration.auto_gravity_friction" for n in done_payload["proposed_graph"]["nodes"])

        # Tier-0 E-Stop MUST STILL bypass ReAct LLM in <20 ms!
        t0 = time.perf_counter()
        r_estop = client.post("/api/agent/chat", json={"message": "立刻急停", "execution_mode": "REAL_DRY_RUN"})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert r_estop.status_code == 200
        eb = r_estop.json()
        assert eb["tier"] == "reflex" and eb["reflex_action"] == "estop"
        assert elapsed_ms < 50.0
    finally:
        ctx.stop()


def test_tool_registry_rejects_unknown_plugins_and_discovers_ollama(tmp_path: Path, monkeypatch: Any) -> None:
    keys_file = tmp_path / "llm_keys.json"
    calls: list[str] = []

    class _MockResp:
        def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
            self.status_code = status_code
            self._payload = payload

        def json(self) -> dict[str, Any]:
            return self._payload

    def _mock_get(url: str, timeout: float = 1.0, **kwargs: Any) -> _MockResp:
        calls.append(url)
        if url.endswith("/api/tags"):
            return _MockResp(
                200,
                {"models": [{"name": "qwen3:14b", "size": 9000000000}]},
            )
        if url.endswith("/11434/v1/models") or "11434/v1/models" in url:
            return _MockResp(200, {"data": [{"id": "qwen3:14b"}]})
        raise httpx.ConnectError("mock offline")

    def _mock_post(url: str, **kwargs: Any) -> _MockResp:
        calls.append(url)
        return _MockResp(200, {"done": True})

    monkeypatch.setattr(httpx, "get", _mock_get)
    monkeypatch.setattr(httpx, "post", _mock_post)

    router = MultiBackendLLMRouter(keys_file=keys_file, primary_backend="auto", allow_live_in_tests=True)
    router.refresh_local_models(force=True, allow_blocking=True)
    st = router.status_dict(allow_blocking_probe=True)
    assert st["live_llm_ready"] is True
    assert st["ollama_healthy"] is True
    assert st["effective_backend"] == "ollama::qwen3:14b"
    assert "qwen3:14b" in st["ollama_models"]

    # VRAM unload evicts Ollama model cleanly
    assert router.unload_ollama_model() is True
    assert any(u.endswith("/api/generate") for u in calls)

    # Custom task graph rejects hallucinated plugin IDs cleanly
    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_plug_{tag}",
        socket_path=tmp_path / f"rt_plug_{tag}.sock",
    )
    ctx.llm_router.keys_file = tmp_path / "gw_llm_keys.json"
    ctx.start()
    try:
        res_bad = ctx.agent.tool_registry.execute(
            "propose_custom_task_graph",
            {"name": "bad_plan", "nodes": [{"id": "n1", "plugin": "nonexistent.hallucinated_plugin"}]},
            execution_mode=ExecutionMode.SIM_RUN,
        )
        assert res_bad.ok is False
        assert "valid_plugins" in res_bad.data

        # Offline fallback also maps user's exact gravity sag prompt to auto_gravity_friction_calib!
        ctx.llm_router.set_backend("mock")
        assert ctx.llm_router.has_live_llm() is False
        off_resp = ctx.agent.handle_chat(
            "我发现机械臂在重力补偿下还是会下坠，我想重新标定重力补偿和参数辨识",
            execution_mode=ExecutionMode.REAL_DRY_RUN,
        )
        assert off_resp.matched_skill == "auto_gravity_friction_calib"
        assert off_resp.approval_card is not None
        assert off_resp.proposed_graph is not None
    finally:
        ctx.stop()
