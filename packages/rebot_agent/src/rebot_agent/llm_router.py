"""Multi-backend LLM/VLM router with 2026 multi-provider model catalog & RTX 4090 D VRAM hot failover."""

from __future__ import annotations

import base64
import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx
from rebot_contracts import log_hub_event
from rebot_core import VramSlotManager


@dataclass
class LLMResult:
    text: str
    backend_used: str
    failover_reason: str = ""
    structured_json: dict[str, Any] | None = None


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""


@dataclass
class LLMToolTurnResult:
    content: str = ""
    thinking: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    backend_used: str = ""
    model_id: str = ""
    finish_reason: str = "stop"
    failover_reason: str = ""
    error: str = ""


@dataclass(frozen=True)
class ModelSpec:
    id: str
    provider: str
    provider_id: str
    label: str
    model_id: str
    protocol: str  # "google_genai" | "openai_compat" | "anthropic" | "mock"
    base_url: str = ""
    env_vars: tuple[str, ...] = ()
    supports_vision: bool = True
    context_window: str = "128K"
    tier_tag: str = ""
    pricing_tier: str = "按量付费"  # "离线免费" | "本地免费" | "含免费额度" | "低价付费" | "按量付费"
    console_url: str = ""
    how_to_use: str = ""
    description: str = ""


# 2026 Current Official Model Catalog across 10 providers (zero deprecated gemini-2.5 / legacy IDs)
MODEL_CATALOG: tuple[ModelSpec, ...] = (
    # ── Local Workstation (RTX 4090 D 48GB) ───────────────────────────────
    ModelSpec(
        id="local_vllm",
        provider="本地 vLLM",
        provider_id="local_vllm",
        label="Qwen3-VL-32B (Local vLLM)",
        model_id="Qwen/Qwen3-VL-32B-Instruct-AWQ",
        protocol="openai_compat",
        base_url="http://127.0.0.1:8000/v1",
        supports_vision=True,
        context_window="32K",
        tier_tag="本地 4090 D",
        description="本地 RTX 4090 D 48GB vLLM 视觉语言主模型（训练时释放显存，云端按次授权）",
    ),
    ModelSpec(
        id="ollama",
        provider="本地 Ollama",
        provider_id="ollama",
        label="Ollama Local (11434)",
        model_id="qwen3:14b",
        protocol="openai_compat",
        base_url="http://127.0.0.1:11434/v1",
        supports_vision=False,
        context_window="64K",
        tier_tag="本地 RTX 4090 D",
        description="本地 RTX 4090 D 48GB Ollama 本地大模型推理与原生 Tool Calling 服务",
    ),
    # ── Google Gemini (Official 2026 Gemini 4 & 3.8 Interactions API) ────
    ModelSpec(
        id="gemini_4_hydrogen",
        provider="Google Gemini",
        provider_id="gemini",
        label="Gemini 4 Hydrogen",
        model_id="gemini-4-hydrogen",
        protocol="google_genai",
        env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        supports_vision=True,
        context_window="1M",
        tier_tag="推荐多模态",
        description="Google Gemini 4 均衡高速多模态与具身 Agent 主力模型（1M 上下文）",
    ),
    ModelSpec(
        id="gemini_4_argon",
        provider="Google Gemini",
        provider_id="gemini",
        label="Gemini 4 Argon",
        model_id="gemini-4-argon",
        protocol="google_genai",
        env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        supports_vision=True,
        context_window="1M",
        tier_tag="前沿高效推理",
        description="Gemini 4 高效前沿推理模型，适合复杂任务图规划与交互式开发",
    ),
    ModelSpec(
        id="gemini_4_neon",
        provider="Google Gemini",
        provider_id="gemini",
        label="Gemini 4 Neon",
        model_id="gemini-4-neon",
        protocol="google_genai",
        env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        supports_vision=True,
        context_window="1M",
        tier_tag="前沿疾速",
        description="Gemini 4 前沿智能与极速端到端任务完成模型",
    ),
    ModelSpec(
        id="gemini_4_carbon",
        provider="Google Gemini",
        provider_id="gemini",
        label="Gemini 4 Carbon",
        model_id="gemini-4-carbon",
        protocol="google_genai",
        env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        supports_vision=True,
        context_window="1M",
        tier_tag="旗舰深度推理",
        description="Gemini 4 最强旗舰推理模型，适用于长程多步编排与复杂安全审计",
    ),
    ModelSpec(
        id="gemini_38_flash",
        provider="Google Gemini",
        provider_id="gemini",
        label="Gemini 3.8 Flash",
        model_id="gemini-3.8-flash",
        protocol="google_genai",
        env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        supports_vision=True,
        context_window="1M",
        tier_tag="高速 Agent",
        description="Gemini 3.8 高速低延迟 Agent 与工具调用专用 Flash 模型",
    ),
    ModelSpec(
        id="gemini_35_flash_lite",
        provider="Google Gemini",
        provider_id="gemini",
        label="Gemini 3.5 Flash-Lite",
        model_id="gemini-3.5-flash-lite",
        protocol="google_genai",
        env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        supports_vision=True,
        context_window="1M",
        tier_tag="极速低成本",
        description="高频高吞吐、超低延迟轻量多模态模型",
    ),
    # ── DeepSeek (深度求索) ───────────────────────────────────────────────
    ModelSpec(
        id="deepseek_flash",
        provider="DeepSeek",
        provider_id="deepseek",
        label="DeepSeek Flash",
        model_id="deepseek-flash",
        protocol="openai_compat",
        base_url="https://api.deepseek.com/v1",
        env_vars=("DEEPSEEK_API_KEY",),
        supports_vision=True,
        context_window="128K",
        tier_tag="原生视觉 · 高性价比",
        description="DeepSeek 最新高速原生视觉多模态模型，中文具身指令理解出色",
    ),
    ModelSpec(
        id="deepseek_chat",
        provider="DeepSeek",
        provider_id="deepseek",
        label="DeepSeek V3 Chat",
        model_id="deepseek-chat",
        protocol="openai_compat",
        base_url="https://api.deepseek.com/v1",
        env_vars=("DEEPSEEK_API_KEY",),
        supports_vision=False,
        context_window="128K",
        tier_tag="官方 Tool Calling",
        description="DeepSeek 官方对话与原生 Function Calling 模型（deepseek-chat）",
    ),
    ModelSpec(
        id="deepseek_reasoner",
        provider="DeepSeek",
        provider_id="deepseek",
        label="DeepSeek Reasoner (R1)",
        model_id="deepseek-reasoner",
        protocol="openai_compat",
        base_url="https://api.deepseek.com/v1",
        env_vars=("DEEPSEEK_API_KEY",),
        supports_vision=False,
        context_window="128K",
        tier_tag="深度思考",
        description="DeepSeek 官方深度推理模型（deepseek-reasoner）",
    ),
    ModelSpec(
        id="deepseek_v4_pro",
        provider="DeepSeek",
        provider_id="deepseek",
        label="DeepSeek V4 Pro",
        model_id="deepseek-v4-pro",
        protocol="openai_compat",
        base_url="https://api.deepseek.com/v1",
        env_vars=("DEEPSEEK_API_KEY",),
        supports_vision=True,
        context_window="256K",
        tier_tag="深度推理旗舰",
        description="DeepSeek V4 旗舰级深度逻辑推理与复杂多步任务图规划模型",
    ),
    # ── Kimi / Moonshot AI (月之暗面) ─────────────────────────────────────
    ModelSpec(
        id="kimi_k31_pro",
        provider="Kimi (Moonshot)",
        provider_id="kimi",
        label="Kimi K3.1 Pro",
        model_id="k3.1-pro",
        protocol="openai_compat",
        base_url="https://api.moonshot.cn/v1",
        env_vars=("MOONSHOT_API_KEY", "KIMI_API_KEY"),
        supports_vision=True,
        context_window="1M",
        tier_tag="1M 思考旗舰",
        description="Moonshot Kimi K3.1 Pro 1M 长上下文旗舰多模态推理模型",
    ),
    ModelSpec(
        id="kimi_k31_highspeed",
        provider="Kimi (Moonshot)",
        provider_id="kimi",
        label="Kimi K3.1 Pro Highspeed",
        model_id="k3.1-pro-highspeed",
        protocol="openai_compat",
        base_url="https://api.moonshot.cn/v1",
        env_vars=("MOONSHOT_API_KEY", "KIMI_API_KEY"),
        supports_vision=True,
        context_window="1M",
        tier_tag="极速版",
        description="Kimi K3.1 Pro 低延迟极速输出版本，适合语音交互快速规划",
    ),
    # ── Alibaba Cloud DashScope (通义千问) ────────────────────────────────
    ModelSpec(
        id="qwen3_vl_235b",
        provider="通义千问 (DashScope)",
        provider_id="dashscope",
        label="Qwen3-VL-235B Vision",
        model_id="qwen3-vl-235b-a22b-instruct",
        protocol="openai_compat",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        env_vars=("DASHSCOPE_API_KEY",),
        supports_vision=True,
        context_window="256K",
        tier_tag="旗舰 VLM",
        description="阿里云通义千问旗舰视觉语言大模型，擅长桌面目标 2D/3D 空间定位",
    ),
    ModelSpec(
        id="qwen38_max",
        provider="通义千问 (DashScope)",
        provider_id="dashscope",
        label="Qwen 3.8 Max",
        model_id="qwen3.8-max",
        protocol="openai_compat",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        env_vars=("DASHSCOPE_API_KEY",),
        supports_vision=True,
        context_window="256K",
        tier_tag="综合旗舰",
        description="通义千问 Qwen 3.8 Max 综合推理与多模态旗舰模型",
    ),
    ModelSpec(
        id="qwen38_flash",
        provider="通义千问 (DashScope)",
        provider_id="dashscope",
        label="Qwen 3.8 Flash",
        model_id="qwen3.8-flash",
        protocol="openai_compat",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        env_vars=("DASHSCOPE_API_KEY",),
        supports_vision=True,
        context_window="256K",
        tier_tag="高速经济",
        description="通义千问 Qwen 3.8 Flash 高速低成本响应模型",
    ),
    # ── Zhipu AI (智谱清言 GLM) ───────────────────────────────────────────
    ModelSpec(
        id="glm_54",
        provider="智谱清言 (GLM)",
        provider_id="zhipu",
        label="GLM-5.4 Vision",
        model_id="glm-5.4",
        protocol="openai_compat",
        base_url="https://open.bigmodel.cn/api/paas/v4",
        env_vars=("ZHIPU_API_KEY", "BIGMODEL_API_KEY"),
        supports_vision=True,
        context_window="256K",
        tier_tag="原生视觉旗舰",
        description="智谱清言 GLM-5.4 原生视觉与工具编排旗舰模型",
    ),
    ModelSpec(
        id="glm_53_flash",
        provider="智谱清言 (GLM)",
        provider_id="zhipu",
        label="GLM-5.3 Flash",
        model_id="glm-5.3-flash",
        protocol="openai_compat",
        base_url="https://open.bigmodel.cn/api/paas/v4",
        env_vars=("ZHIPU_API_KEY", "BIGMODEL_API_KEY"),
        supports_vision=True,
        context_window="128K",
        tier_tag="高速视觉",
        description="智谱 GLM-5.3 Flash 低延迟多模态视觉理解模型",
    ),
    # ── ByteDance Volcano Ark (豆包 Doubao) ───────────────────────────────
    ModelSpec(
        id="doubao_seed_21_pro",
        provider="豆包 (火山方舟)",
        provider_id="doubao",
        label="Doubao Seed 2.1 Pro",
        model_id="doubao-seed-2-1-pro-260915",
        protocol="openai_compat",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        env_vars=("ARK_API_KEY", "DOUBAO_API_KEY"),
        supports_vision=True,
        context_window="256K",
        tier_tag="多模态旗舰",
        description="字节火山方舟豆包 Seed 2.1 Pro 多模态视觉与推理旗舰",
    ),
    ModelSpec(
        id="doubao_seed_21_lite",
        provider="豆包 (火山方舟)",
        provider_id="doubao",
        label="Doubao Seed 2.1 Lite",
        model_id="doubao-seed-2-1-lite-260915",
        protocol="openai_compat",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        env_vars=("ARK_API_KEY", "DOUBAO_API_KEY"),
        supports_vision=True,
        context_window="128K",
        tier_tag="轻量高速",
        description="豆包 Seed 2.1 Lite 轻量低延迟指令编排模型",
    ),
    # ── OpenAI (GPT-6 Series) ─────────────────────────────────────────────
    ModelSpec(
        id="gpt_62_sol",
        provider="OpenAI",
        provider_id="openai",
        label="GPT-6.2 Sol",
        model_id="gpt-6.2-sol",
        protocol="openai_compat",
        base_url="https://api.openai.com/v1",
        env_vars=("OPENAI_API_KEY",),
        supports_vision=True,
        context_window="400K",
        tier_tag="Agent 默认",
        description="OpenAI GPT-6.2 Sol 通用编码与具身工具规划主力模型",
    ),
    ModelSpec(
        id="gpt_61_terra",
        provider="OpenAI",
        provider_id="openai",
        label="GPT-6.1 Terra",
        model_id="gpt-6.1-terra",
        protocol="openai_compat",
        base_url="https://api.openai.com/v1",
        env_vars=("OPENAI_API_KEY",),
        supports_vision=True,
        context_window="256K",
        tier_tag="高速视觉",
        description="OpenAI GPT-6.1 Terra 高速视觉推理与交互模型",
    ),
    # ── Anthropic Claude (5.5 Series) ─────────────────────────────────────
    ModelSpec(
        id="claude_sonnet_55",
        provider="Anthropic Claude",
        provider_id="claude",
        label="Claude Sonnet 5.5",
        model_id="claude-sonnet-5-5",
        protocol="anthropic",
        base_url="https://api.anthropic.com/v1/messages",
        env_vars=("ANTHROPIC_API_KEY",),
        supports_vision=True,
        context_window="500K",
        tier_tag="均衡智能",
        description="Anthropic Claude Sonnet 5.5 速度与精确工具调用均衡模型",
    ),
    ModelSpec(
        id="claude_opus_55",
        provider="Anthropic Claude",
        provider_id="claude",
        label="Claude Opus 5.5",
        model_id="claude-opus-5-5",
        protocol="anthropic",
        base_url="https://api.anthropic.com/v1/messages",
        env_vars=("ANTHROPIC_API_KEY",),
        supports_vision=True,
        context_window="500K",
        tier_tag="长程旗舰",
        description="Anthropic Claude Opus 5.5 长程多步规划与复杂推理旗舰",
    ),
    # ── Custom OpenAI-Compatible Endpoint & Offline Deterministic ─────────
    ModelSpec(
        id="custom_openai",
        provider="自定义接口",
        provider_id="custom_openai",
        label="自定义 OpenAI 兼容模型",
        model_id="custom-model",
        protocol="openai_compat",
        base_url="http://127.0.0.1:8088/v1",
        env_vars=("CUSTOM_LLM_API_KEY",),
        supports_vision=True,
        context_window="Custom",
        tier_tag="自定义 URL",
        description="任意 OpenAI 协议兼容中转站 / OpenRouter / 硅基流动 / 自建模型",
    ),
    ModelSpec(
        id="mock",
        provider="离线兜底",
        provider_id="mock",
        label="Offline Deterministic",
        model_id="deterministic-planner",
        protocol="mock",
        supports_vision=False,
        context_window="Local",
        tier_tag="零延迟无网",
        description="纯本地离线确定性任务编排器（无网 / 无 Key 时零报错兜底）",
    ),
)

_PROVIDER_META: dict[str, tuple[str, str, str]] = {
    "local_vllm": (
        "本地免费",
        "https://docs.vllm.ai",
        "在 4090 D 48GB 上启动 vLLM（端口 8000）即可零费用本地视觉推理，无需 API Key",
    ),
    "ollama": (
        "本地免费",
        "https://ollama.com",
        "本地 RTX 4090 D 48GB Ollama（端口 11434，推荐 qwen3:14b / qwen3-vl:8b），零费用离线原生 Tool Calling",
    ),
    "gemini": (
        "含免费额度",
        "https://aistudio.google.com/apikey",
        "在 Google AI Studio 免费申请 GEMINI_API_KEY（带免费限频额度，多模态强推荐）",
    ),
    "deepseek": (
        "低价付费",
        "https://platform.deepseek.com/api_keys",
        "在 DeepSeek 开放平台充值几元即可长期使用（原生视觉+中文极强，极高性价比）",
    ),
    "kimi": (
        "按量付费",
        "https://platform.moonshot.cn/console/api-keys",
        "在 Moonshot 开放平台获取 MOONSHOT_API_KEY（支持 1M 长上下文与多模态思考）",
    ),
    "dashscope": (
        "含免费额度",
        "https://bailian.console.aliyun.com/",
        "在阿里云百炼平台开通 DashScope（新用户通常赠免费百万 Token 额度）",
    ),
    "zhipu": (
        "含免费额度",
        "https://open.bigmodel.cn/usercenter/apikeys",
        "在智谱开放平台申请 ZHIPU_API_KEY（Flash 系列含免费调用额度）",
    ),
    "doubao": (
        "含免费额度",
        "https://console.volcengine.com/ark",
        "在火山方舟控制台创建推理接入点与 ARK_API_KEY（新客赠免费额度）",
    ),
    "openai": (
        "按量付费",
        "https://platform.openai.com/api-keys",
        "需绑定外币卡并在 OpenAI 平台充值后填写 OPENAI_API_KEY",
    ),
    "claude": (
        "按量付费",
        "https://console.anthropic.com/settings/keys",
        "需在 Anthropic Console 充值后填写 ANTHROPIC_API_KEY",
    ),
    "custom_openai": (
        "按量付费",
        "",
        "填写任意 OpenAI 兼容聚合站（如硅基流动、OpenRouter、本地中转）的 Base URL、Model ID 与 Key",
    ),
    "mock": (
        "离线免费",
        "",
        "内置零延迟确定性编排器，免 Key 免联网，所有 15 套技能、急停与常用抓放指令直接可用",
    ),
}


MODEL_BY_ID: dict[str, ModelSpec] = {m.id: m for m in MODEL_CATALOG}

# Backward-compatible short provider aliases
BACKEND_ALIASES: dict[str, str] = {
    "auto": "auto",
    "gemini": "gemini_4_hydrogen",
    "gemini-2.5-flash": "gemini_4_hydrogen",
    "gemini-2.5-pro": "gemini_4_argon",
    "dashscope": "qwen3_vl_235b",
    "qwen": "qwen3_vl_235b",
    "deepseek": "deepseek_flash",
    "kimi": "kimi_k31_pro",
    "moonshot": "kimi_k31_pro",
    "zhipu": "glm_54",
    "glm": "glm_54",
    "doubao": "doubao_seed_21_pro",
    "ark": "doubao_seed_21_pro",
    "openai": "gpt_62_sol",
    "claude": "claude_sonnet_55",
    "anthropic": "claude_sonnet_55",
}


class _ThinkStreamSplitter:
    """Splits inline `<think>...</think>` blocks from OpenAI-compat SSE delta content across chunk boundaries."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False
        self.thinking_parts: list[str] = []
        self.content_parts: list[str] = []

    def feed(
        self,
        chunk: str,
        on_token: Callable[[str], None] | None = None,
        on_thought: Callable[[str], None] | None = None,
    ) -> None:
        if not chunk:
            return
        self._buf += chunk
        while self._buf:
            if self._in_think:
                idx = self._buf.find(self._CLOSE)
                if idx >= 0:
                    thought = self._buf[:idx]
                    if thought:
                        self.thinking_parts.append(thought)
                        if on_thought:
                            on_thought(thought)
                    self._buf = self._buf[idx + len(self._CLOSE) :].lstrip("\r\n")
                    self._in_think = False
                    continue
                keep = len(self._CLOSE) - 1
                if len(self._buf) > keep:
                    thought = self._buf[:-keep]
                    self.thinking_parts.append(thought)
                    if on_thought:
                        on_thought(thought)
                    self._buf = self._buf[-keep:]
                break
            else:
                idx = self._buf.find(self._OPEN)
                if idx >= 0:
                    text = self._buf[:idx]
                    if text:
                        self.content_parts.append(text)
                        if on_token:
                            on_token(text)
                    self._buf = self._buf[idx + len(self._OPEN) :]
                    self._in_think = True
                    continue
                keep = len(self._OPEN) - 1
                if len(self._buf) > keep:
                    text = self._buf[:-keep]
                    self.content_parts.append(text)
                    if on_token:
                        on_token(text)
                    self._buf = self._buf[-keep:]
                break

    def flush(
        self,
        on_token: Callable[[str], None] | None = None,
        on_thought: Callable[[str], None] | None = None,
    ) -> tuple[str, str]:
        if self._buf:
            if self._in_think:
                self.thinking_parts.append(self._buf)
                if on_thought:
                    on_thought(self._buf)
            else:
                self.content_parts.append(self._buf)
                if on_token:
                    on_token(self._buf)
            self._buf = ""
        return "".join(self.content_parts).strip(), "".join(self.thinking_parts).strip()


def _format_ollama_label(model_name: str) -> str:
    clean = model_name.strip()
    if ":" in clean:
        base, tag = clean.split(":", 1)
    else:
        base, tag = clean, ""
    pretty = base.replace("-", " ").replace("_", " ").title()
    return f"{pretty} {tag.upper() if tag else ''} (Ollama)".replace("  ", " ").strip()


def _load_hub_agent_defaults() -> dict[str, Any]:
    try:
        from rebot_contracts import get_hub_root
        import yaml

        cfg_path = get_hub_root() / "configs" / "hub.yaml"
        if cfg_path.is_file():
            raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            ag = raw.get("agent")
            if isinstance(ag, dict):
                return ag
    except Exception:
        pass
    return {}


class MultiBackendLLMRouter:
    """Routes multimodal prompts & native tool-calling ReAct loops across local Ollama/vLLM & cloud models."""

    def __init__(
        self,
        *,
        vram: VramSlotManager | None = None,
        primary_backend: str = "auto",
        local_base_url: str | None = None,
        local_model: str | None = None,
        ollama_base_url: str | None = None,
        ollama_model: str | None = None,
        cloud_failover: str = "gemini_4_hydrogen",
        gemini_model: str = "gemini-4-hydrogen",
        dashscope_model: str = "qwen3-vl-235b-a22b-instruct",
        keys_file: Path | None = None,
        allow_live_in_tests: bool = False,
    ) -> None:
        hub_ag = _load_hub_agent_defaults()
        self.vram = vram
        if keys_file is not None:
            self.keys_file = Path(keys_file)
            self._persist_keys = True
        elif "PYTEST_CURRENT_TEST" in os.environ:
            self.keys_file = Path("/tmp") / f"rebot_pytest_llm_keys_{os.getpid()}.json"
            self._persist_keys = False
        else:
            self.keys_file = Path.home() / ".config" / "rebot_hub" / "llm_keys.json"
            self._persist_keys = True
        self._provider_overrides: dict[str, dict[str, str]] = {}
        self._health_cache: dict[str, tuple[float, bool]] = {}
        self._health_inflight: set[str] = set()
        self._dynamic_models: dict[str, ModelSpec] = {}
        self._ollama_models_raw: list[dict[str, Any]] = []
        self._discovery_ts: float = 0.0
        self._explicit_discovery_done: bool = False
        self._discovery_lock = threading.RLock()
        self._allow_live_in_tests = bool(
            allow_live_in_tests or os.environ.get("REBOT_TEST_ALLOW_LIVE_LLM", "").strip() in ("1", "true", "yes")
        )
        self._test_tool_llm: Callable[..., LLMToolTurnResult] | None = None
        self._load_saved_overrides()

        saved_backend = self._provider_overrides.get("_meta", {}).get("active_backend", "")
        cfg_primary = str(hub_ag.get("primary_backend") or primary_backend)
        if primary_backend == "auto" and saved_backend:
            try:
                self.primary_backend = self.resolve_backend_id(saved_backend)
            except Exception:
                self.primary_backend = "auto"
        elif primary_backend == "auto":
            try:
                self.primary_backend = self.resolve_backend_id(cfg_primary)
            except Exception:
                self.primary_backend = "auto"
        else:
            self.primary_backend = self.resolve_backend_id(primary_backend)
        self.active_backend = self.primary_backend

        self.local_base_url = (
            local_base_url
            or os.environ.get("REBOT_VLLM_URL")
            or str(hub_ag.get("local_base_url") or "")
            or "http://127.0.0.1:8000/v1"
        ).rstrip("/")
        self.local_model = (
            local_model
            or os.environ.get("REBOT_VLLM_MODEL")
            or str(hub_ag.get("local_model") or "")
            or "Qwen/Qwen3-VL-32B-Instruct-AWQ"
        )
        self.ollama_base_url = (
            ollama_base_url
            or os.environ.get("OLLAMA_BASE_URL")
            or str(hub_ag.get("ollama_base_url") or "")
            or "http://127.0.0.1:11434"
        ).rstrip("/")
        self.ollama_model = (
            ollama_model
            or os.environ.get("OLLAMA_MODEL")
            or str(hub_ag.get("ollama_model") or "")
            or "qwen3:14b"
        )
        self.cloud_failover = self.resolve_backend_id(str(hub_ag.get("cloud_failover") or cloud_failover))
        self.gemini_model = str(hub_ag.get("gemini_model") or gemini_model)
        self.dashscope_model = str(hub_ag.get("dashscope_model") or dashscope_model)

        if self.vram is not None:
            self.vram.register_evict_callback(self._on_vram_evict)
            self.vram.register_restore_callback(self._on_vram_restore)

    def _implicit_live_probe_allowed(self) -> bool:
        return self._allow_live_in_tests or ("PYTEST_CURRENT_TEST" not in os.environ)

    def _ollama_root_url(self) -> str:
        ov = self._provider_overrides.get("ollama", {}).get("base_url", "").strip()
        raw = (ov or self.ollama_base_url or "http://127.0.0.1:11434").rstrip("/")
        return raw[:-3] if raw.endswith("/v1") else raw

    def _ollama_v1_url(self) -> str:
        return f"{self._ollama_root_url()}/v1"

    def _get_spec(self, backend_id: str) -> ModelSpec | None:
        return MODEL_BY_ID.get(backend_id) or self._dynamic_models.get(backend_id)

    @staticmethod
    def resolve_backend_id(backend: str) -> str:
        key = backend.strip()
        if not key or key.lower() == "auto":
            return "auto"
        if key in MODEL_BY_ID or key.startswith(("ollama::", "vllm::")):
            return key
        low = key.lower()
        if low in BACKEND_ALIASES:
            return BACKEND_ALIASES[low]
        for spec in MODEL_CATALOG:
            if spec.model_id.lower() == low:
                return spec.id
        raise ValueError(f"Unsupported backend '{backend}'; choose from {sorted(MODEL_BY_ID.keys())}")

    def _load_saved_overrides(self) -> None:
        if not self.keys_file.is_file():
            return
        try:
            raw = json.loads(self.keys_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._provider_overrides = {
                    str(k): {str(sk): str(sv) for sk, sv in v.items() if isinstance(sv, str)}
                    for k, v in raw.items()
                    if isinstance(v, dict)
                }
        except Exception:
            self._provider_overrides = {}

    def _save_overrides(self) -> None:
        if not getattr(self, "_persist_keys", True) and str(self.keys_file) == str(
            Path.home() / ".config" / "rebot_hub" / "llm_keys.json"
        ):
            return
        self.keys_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.keys_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._provider_overrides, indent=2, ensure_ascii=False), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        tmp.replace(self.keys_file)

    def configure_provider(
        self,
        provider_id: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model_id: str | None = None,
        clear_key: bool = False,
    ) -> dict[str, Any]:
        """Persist API key / custom base_url / model_id for a provider cleanly (0o600 outside git repo)."""
        pid = provider_id.strip().lower()
        valid_pids = {m.provider_id for m in MODEL_CATALOG}
        if pid not in valid_pids:
            raise ValueError(f"Unknown provider_id '{provider_id}'; expected one of {sorted(valid_pids)}")

        entry = dict(self._provider_overrides.get(pid, {}))
        if clear_key:
            entry.pop("api_key", None)
        elif api_key is not None and api_key.strip():
            entry["api_key"] = api_key.strip()
        if base_url is not None:
            if base_url.strip():
                entry["base_url"] = base_url.strip().rstrip("/")
            else:
                entry.pop("base_url", None)
        if model_id is not None:
            if model_id.strip():
                entry["model_id"] = model_id.strip()
            else:
                entry.pop("model_id", None)
        self._provider_overrides[pid] = entry
        self._save_overrides()

        if pid == "local_vllm":
            if entry.get("base_url"):
                self.local_base_url = entry["base_url"]
            if entry.get("model_id"):
                self.local_model = entry["model_id"]
            self._health_cache.pop(self.local_base_url, None)
        elif pid == "ollama":
            if entry.get("base_url"):
                self.ollama_base_url = entry["base_url"]
            if entry.get("model_id"):
                self.ollama_model = entry["model_id"]
            self._discovery_ts = 0.0
            self._health_cache.pop(self._ollama_v1_url(), None)
        if pid in ("ollama", "local_vllm"):
            return {"ok": True, "provider_id": pid, "configured": True}
        return {"ok": True, "provider_id": pid, "configured": bool(self._get_api_key_for_provider(pid))}

    def _get_api_key_for_provider(self, provider_id: str, env_vars: tuple[str, ...] = ()) -> str:
        ov = self._provider_overrides.get(provider_id, {})
        if ov.get("api_key"):
            return ov["api_key"]
        if not self._implicit_live_probe_allowed():
            return ""
        for ev in env_vars:
            val = os.environ.get(ev, "").strip()
            if val:
                return val
        if not env_vars:
            for spec in MODEL_CATALOG:
                if spec.provider_id == provider_id:
                    for ev in spec.env_vars:
                        val = os.environ.get(ev, "").strip()
                        if val:
                            return val
                    break
        return ""

    def _get_effective_base_url(self, spec: ModelSpec) -> str:
        if spec.id.startswith(("ollama::", "vllm::")) and spec.base_url:
            return spec.base_url.rstrip("/")
        ov = self._provider_overrides.get(spec.provider_id, {})
        if ov.get("base_url"):
            return ov["base_url"]
        if spec.id == "local_vllm":
            return self.local_base_url
        if spec.id == "ollama":
            return self._ollama_v1_url()
        if spec.id == "custom_openai":
            return (os.environ.get("CUSTOM_LLM_BASE_URL") or spec.base_url).rstrip("/")
        return spec.base_url

    def _get_effective_model_id(self, spec: ModelSpec) -> str:
        if spec.id.startswith(("ollama::", "vllm::")):
            return spec.model_id
        ov = self._provider_overrides.get(spec.provider_id, {})
        if ov.get("model_id"):
            return ov["model_id"]
        if spec.id == "local_vllm":
            return self.local_model
        if spec.id == "ollama":
            return self.ollama_model or spec.model_id
        if spec.id == "custom_openai":
            return os.environ.get("CUSTOM_LLM_MODEL") or spec.model_id
        return spec.model_id

    def _on_vram_evict(self, victim: str, requester: str) -> None:
        if victim == "local_vlm":
            try:
                self.unload_ollama_model()
            except Exception:
                pass
            if self.active_backend == "local_vllm" or self.active_backend.startswith("ollama"):
                self.active_backend = self.cloud_failover

    def _on_vram_restore(self) -> None:
        if self.primary_backend in ("local_vllm", "auto") or self.primary_backend.startswith("ollama"):
            self.active_backend = self.primary_backend

    def set_backend(self, backend: str) -> str:
        resolved = self.resolve_backend_id(backend)
        self.active_backend = resolved
        self.primary_backend = resolved
        meta = dict(self._provider_overrides.get("_meta", {}))
        meta["active_backend"] = resolved
        self._provider_overrides["_meta"] = meta
        try:
            self._save_overrides()
        except Exception:
            pass
        return resolved

    def _probe_local_sync(self) -> None:
        now = time.monotonic()
        dyn: dict[str, ModelSpec] = {}
        ollama_raw: list[dict[str, Any]] = []
        ollama_root = self._ollama_root_url()
        ollama_v1 = self._ollama_v1_url()
        try:
            r = httpx.get(f"{ollama_root}/api/tags", timeout=0.8)
            if r.status_code == 200:
                self._health_cache[ollama_v1] = (now, True)
                models = r.json().get("models") or []
                for item in models:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("name") or item.get("model") or "").strip()
                    if not name:
                        continue
                    ollama_raw.append(item)
                    low = name.lower()
                    spec_id = f"ollama::{name}"
                    size_gb = round(float(item.get("size") or 0) / 1e9, 1)
                    dyn[spec_id] = ModelSpec(
                        id=spec_id,
                        provider="本地 Ollama",
                        provider_id="ollama",
                        label=_format_ollama_label(name),
                        model_id=name,
                        protocol="openai_compat",
                        base_url=ollama_v1,
                        supports_vision=any(v in low for v in ("vl", "vision", "llava", "minicpm-v")),
                        context_window="64K",
                        tier_tag="RTX 4090 D · 本地",
                        pricing_tier="本地免费",
                        description=f"本地 Ollama 已安装模型 `{name}` ({size_gb} GB) · 原生 Tool Calling",
                    )
            else:
                self._health_cache[ollama_v1] = (now, False)
        except Exception:
            self._health_cache[ollama_v1] = (now, False)

        try:
            rv = httpx.get(f"{self.local_base_url.rstrip('/')}/models", timeout=0.5)
            vllm_ok = rv.status_code == 200
            self._health_cache[self.local_base_url] = (now, vllm_ok)
            if vllm_ok:
                for item in (rv.json().get("data") or []):
                    if not isinstance(item, dict):
                        continue
                    mid = str(item.get("id") or "").strip()
                    if not mid or mid == self.local_model:
                        continue
                    vspec_id = f"vllm::{mid}"
                    dyn[vspec_id] = ModelSpec(
                        id=vspec_id,
                        provider="本地 vLLM",
                        provider_id="local_vllm",
                        label=f"{mid.split('/')[-1]} (vLLM)",
                        model_id=mid,
                        protocol="openai_compat",
                        base_url=self.local_base_url,
                        supports_vision="vl" in mid.lower() or "vision" in mid.lower(),
                        context_window="32K",
                        tier_tag="本地 4090 D",
                        pricing_tier="本地免费",
                        description=f"本地 vLLM 已加载模型 `{mid}`",
                    )
        except Exception:
            self._health_cache[self.local_base_url] = (now, False)

        with self._discovery_lock:
            self._dynamic_models = dyn
            self._ollama_models_raw = ollama_raw
            self._discovery_ts = time.monotonic()

    def refresh_local_models(self, *, force: bool = False, allow_blocking: bool = True, ttl_s: float = 5.0) -> list[dict[str, Any]]:
        if force:
            self._explicit_discovery_done = True
        elif not self._implicit_live_probe_allowed() and not self._explicit_discovery_done:
            return []

        now = time.monotonic()
        if not force and self._discovery_ts > 0.0 and (now - self._discovery_ts) < ttl_s:
            return [asdict(s) for s in self._dynamic_models.values()]

        if not allow_blocking:
            key = "__discovery__"
            if key not in self._health_inflight:
                self._health_inflight.add(key)

                def _bg() -> None:
                    try:
                        self._probe_local_sync()
                    finally:
                        self._health_inflight.discard(key)

                threading.Thread(target=_bg, daemon=True, name="rebot-ollama-probe").start()
            return [asdict(s) for s in self._dynamic_models.values()]

        self._probe_local_sync()
        return [asdict(s) for s in self._dynamic_models.values()]

    def unload_ollama_model(self, model_name: str | None = None) -> bool:
        """Unload active Ollama model from GPU VRAM immediately (`keep_alive: 0`)."""
        target = model_name
        if not target and self.active_backend.startswith("ollama::"):
            target = self.active_backend.split("::", 1)[1]
        if not target:
            target = self.ollama_model
        if not target:
            return False
        try:
            r = httpx.post(
                f"{self._ollama_root_url()}/api/generate",
                json={"model": target, "keep_alive": 0, "prompt": ""},
                timeout=3.0,
            )
            return r.status_code == 200
        except Exception:
            return False

    def _probe_models_bg(self, base_url: str) -> None:
        try:
            r = httpx.get(f"{base_url.rstrip('/')}/models", timeout=0.35)
            ok = r.status_code == 200
        except Exception:
            ok = False
        self._health_cache[base_url] = (time.monotonic(), ok)
        self._health_inflight.discard(base_url)

    def _http_models_healthy(self, base_url: str, *, ttl_s: float = 5.0, allow_blocking: bool = True) -> bool:
        if not self._implicit_live_probe_allowed() and not self._explicit_discovery_done and ttl_s > 0.0:
            cached = self._health_cache.get(base_url)
            return cached[1] if cached is not None else False
        now = time.monotonic()
        cached = self._health_cache.get(base_url)
        if cached is not None and (now - cached[0]) < ttl_s:
            return cached[1]
        if not allow_blocking:
            if base_url not in self._health_inflight:
                self._health_inflight.add(base_url)
                threading.Thread(target=self._probe_models_bg, args=(base_url,), daemon=True, name="rebot-llm-probe").start()
            return cached[1] if cached is not None else False
        try:
            r = httpx.get(f"{base_url.rstrip('/')}/models", timeout=0.45)
            ok = r.status_code == 200
        except Exception:
            ok = False
        self._health_cache[base_url] = (now, ok)
        return ok

    def _local_vllm_healthy(self, *, allow_blocking: bool = True) -> bool:
        return self._http_models_healthy(self.local_base_url, allow_blocking=allow_blocking)

    def _ollama_healthy(self, *, allow_blocking: bool = True) -> bool:
        return self._http_models_healthy(self._ollama_v1_url(), allow_blocking=allow_blocking)

    def _ordered_ollama_candidate_ids(self) -> list[str]:
        dyn_ollama = [k for k in self._dynamic_models if k.startswith("ollama::")]
        preferred_order: list[str] = []
        exact = f"ollama::{self.ollama_model}"
        if exact in dyn_ollama:
            preferred_order.append(exact)
        for k in dyn_ollama:
            if "qwen3:14b" in k and k not in preferred_order:
                preferred_order.append(k)
        for k in dyn_ollama:
            if any(x in k.lower() for x in ("qwen3", "qwen2.5", "llama3", "mistral")) and k not in preferred_order:
                preferred_order.append(k)
        for k in dyn_ollama:
            if k not in preferred_order:
                preferred_order.append(k)
        return preferred_order

    def _build_candidate_chain(self, *, allow_blocking: bool = True, cloud: bool = False) -> list[str]:
        if self.active_backend == "mock":
            return ["mock"]

        self.refresh_local_models(force=False, allow_blocking=allow_blocking)
        ollama_ids = self._ordered_ollama_candidate_ids()
        vram_evicted = bool(self.vram is not None and self.vram.cloud_failover_active)

        cloud_chain = [
            self.cloud_failover,
            "gemini_4_hydrogen",
            "deepseek_chat",
            "deepseek_flash",
            "kimi_k31_pro",
            "qwen3_vl_235b",
            "glm_54",
            "doubao_seed_21_pro",
            "gpt_62_sol",
            "claude_sonnet_55",
            "custom_openai",
        ]

        order: list[str] = []
        if self.active_backend == "auto":
            if not vram_evicted:
                order.extend(ollama_ids)
                order.append("ollama")
                order.append("local_vllm")
            order.extend(cloud_chain)
        elif self.active_backend == "ollama":
            if not vram_evicted:
                order.extend(ollama_ids)
                order.append("ollama")
                order.append("local_vllm")
            order.extend(cloud_chain)
        elif self.active_backend == "local_vllm":
            if not vram_evicted:
                order.append("local_vllm")
                order.extend(ollama_ids)
                order.append("ollama")
            order.extend(cloud_chain)
        else:
            order.append(self.active_backend)
            if not vram_evicted:
                order.extend(ollama_ids)
                order.append("local_vllm")
            order.extend(cloud_chain)

        order.append("mock")
        deduped: list[str] = []
        for bid in order:
            spec = self._get_spec(bid)
            if not spec:
                continue
            if spec.protocol != "mock":
                from urllib.parse import urlsplit
                host = urlsplit(self._get_effective_base_url(spec)).hostname
                local = spec.provider_id in ("ollama", "local_vllm") and host in ("127.0.0.1","localhost","::1")
                if local == cloud:
                    continue
            if bid and bid not in deduped:
                deduped.append(bid)
        return deduped

    def _is_spec_ready(self, spec: ModelSpec, *, allow_blocking: bool = True) -> bool:
        if spec.protocol == "mock":
            return True
        if spec.id.startswith("ollama::") or spec.id == "ollama":
            if not (self._implicit_live_probe_allowed() or self._explicit_discovery_done):
                return False
            if not self._ollama_healthy(allow_blocking=allow_blocking):
                return False
            if spec.id == "ollama" and self._dynamic_models:
                # Prefer explicit ollama::<model> specs when discovered, otherwise verify target exists
                target = self._get_effective_model_id(spec)
                return any(m.model_id == target for m in self._dynamic_models.values())
            return True
        if spec.id == "local_vllm" or spec.id.startswith("vllm::"):
            if not (self._implicit_live_probe_allowed() or self._explicit_discovery_done):
                return False
            return self._local_vllm_healthy(allow_blocking=allow_blocking)
        if spec.id == "custom_openai":
            ov = self._provider_overrides.get("custom_openai", {})
            return bool(ov.get("api_key") or ov.get("base_url"))
        return bool(self._get_api_key_for_provider(spec.provider_id, spec.env_vars))

    def _resolve_effective_spec(self, *, allow_blocking_probe: bool = True) -> ModelSpec:
        for bid in self._build_candidate_chain(allow_blocking=allow_blocking_probe):
            spec = self._get_spec(bid)
            if spec is not None and self._is_spec_ready(spec, allow_blocking=allow_blocking_probe):
                return spec
        return MODEL_BY_ID["mock"]

    def has_live_llm(self, *, allow_blocking_probe: bool = True) -> bool:
        if self._test_tool_llm is not None:
            return True
        if self.active_backend == "mock":
            return False
        spec = self._resolve_effective_spec(allow_blocking_probe=allow_blocking_probe)
        return spec.protocol != "mock"

    def _call_openai_compat(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        image_jpeg: bytes | None = None,
        supports_vision: bool = True,
    ) -> str:
        from openai import OpenAI

        client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY", timeout=25.0)
        if image_jpeg and supports_vision:
            b64 = base64.b64encode(image_jpeg).decode("ascii")
            user_content: Any = [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ]
        else:
            user_content = user_prompt

        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            max_tokens=1024,
        )
        return str(resp.choices[0].message.content or "").strip()

    def _call_gemini(
        self,
        *,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        image_jpeg: bytes | None = None,
    ) -> str:
        """Invoke Google Gemini 4 / 3.8 via current official google-genai Interactions API with bounded timeout."""
        from google import genai
        from google.genai import types as genai_types

        client = genai.Client(api_key=api_key, http_options=genai_types.HttpOptions(timeout=25_000))
        inputs: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        if image_jpeg:
            inputs.append(
                {
                    "type": "image",
                    "data": base64.b64encode(image_jpeg).decode("utf-8"),
                    "mime_type": "image/jpeg",
                }
            )
        interaction = client.interactions.create(
            model=model,
            system_instruction=system_prompt,
            input=inputs,
            store=False,
        )
        out_text = getattr(interaction, "output_text", None)
        if out_text:
            return str(out_text).strip()
        outputs = getattr(interaction, "outputs", None) or []
        texts = [str(getattr(item, "text", "")) for item in outputs if getattr(item, "text", None)]
        return "\n".join(texts).strip()

    def _call_anthropic(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        image_jpeg: bytes | None = None,
    ) -> str:
        content: list[dict[str, Any]] = []
        if image_jpeg:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64.b64encode(image_jpeg).decode("ascii"),
                    },
                }
            )
        content.append({"type": "text", "text": user_prompt})
        resp = httpx.post(
            base_url or "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": model,
                "max_tokens": 1024,
                "system": system_prompt,
                "messages": [{"role": "user", "content": content}],
            },
            timeout=25.0,
        )
        resp.raise_for_status()
        data = resp.json()
        blocks = data.get("content") or []
        texts = [str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
        return "\n".join(texts).strip()

    def _extract_json(self, text: str) -> dict[str, Any] | None:
        raw = text.strip()
        if "```json" in raw:
            raw = raw.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in raw:
            raw = raw.split("```", 1)[1].split("```", 1)[0].strip()
        try:
            obj = json.loads(raw)
            return obj if isinstance(obj, dict) else None
        except Exception:
            pass
        # Fallback: extract first balanced JSON object from mixed prose+JSON LLM replies
        dec = json.JSONDecoder()
        for idx, ch in enumerate(raw):
            if ch == "{":
                try:
                    obj, _ = dec.raw_decode(raw[idx:])
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    continue
        return None

    @staticmethod
    def _parse_tool_args(raw_args: str) -> dict[str, Any]:
        txt = (raw_args or "").strip()
        if not txt:
            return {}
        try:
            obj = json.loads(txt)
            return obj if isinstance(obj, dict) else {"value": obj}
        except Exception:
            dec = json.JSONDecoder()
            idx = txt.find("{")
            if idx >= 0:
                try:
                    obj, _ = dec.raw_decode(txt[idx:])
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    pass
        return {"raw": txt}

    def _call_openai_tools_stream(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_token: Callable[[str], None] | None = None,
        on_thought: Callable[[str], None] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        timeout_s: float = 90.0,
    ) -> LLMToolTurnResult:
        splitter = _ThinkStreamSplitter()
        reasoning_buf: list[str] = []
        tc_acc: dict[int, dict[str, str]] = {}
        finish_reason = "stop"
        headers = {"Content-Type": "application/json"}
        if api_key and api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if messages and str(messages[0].get("content","")).startswith("You are the ReBot Hub engineer"):
            payload["response_format"] = {"type":"json_object"}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        url = f"{base_url.rstrip('/')}/chat/completions"
        with httpx.Client(timeout=httpx.Timeout(timeout_s, connect=10.0), trust_env=False) as client:
            with client.stream("POST", url, headers=headers, json=payload) as resp:
                resp.raise_for_status()
                for raw_line in resp.iter_lines():
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except Exception:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    c0 = choices[0] or {}
                    if c0.get("finish_reason"):
                        finish_reason = str(c0["finish_reason"])
                    delta = c0.get("delta") or {}

                    rc = delta.get("reasoning_content") or delta.get("reasoning")
                    if isinstance(rc, str) and rc:
                        reasoning_buf.append(rc)
                        if on_thought:
                            on_thought(rc)

                    content_delta = delta.get("content")
                    if isinstance(content_delta, str) and content_delta:
                        splitter.feed(content_delta, on_token=on_token, on_thought=on_thought)

                    for tc in delta.get("tool_calls") or []:
                        if not isinstance(tc, dict):
                            continue
                        idx = int(tc.get("index", 0))
                        entry = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if tc.get("id"):
                            entry["id"] = str(tc["id"])
                        fn = tc.get("function") or {}
                        if isinstance(fn, dict):
                            if fn.get("name"):
                                entry["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                entry["arguments"] += str(fn["arguments"])

        content, split_thinking = splitter.flush(on_token=on_token, on_thought=on_thought)
        combined_thinking = "".join(reasoning_buf).strip()
        if split_thinking:
            combined_thinking = f"{combined_thinking}\n{split_thinking}".strip() if combined_thinking else split_thinking

        tool_calls: list[ToolCallRequest] = []
        for idx in sorted(tc_acc.keys()):
            item = tc_acc[idx]
            name = item["name"].strip()
            if not name:
                continue
            tool_calls.append(
                ToolCallRequest(
                    id=item["id"] or f"call_{idx}_{int(time.time() * 1000)}",
                    name=name,
                    arguments=self._parse_tool_args(item["arguments"]),
                    raw_arguments=item["arguments"],
                )
            )
        if tool_calls and finish_reason == "stop":
            finish_reason = "tool_calls"

        return LLMToolTurnResult(
            content=content,
            thinking=combined_thinking,
            tool_calls=tool_calls,
            model_id=model,
            finish_reason=finish_reason,
        )

    def _call_anthropic_tools(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_token: Callable[[str], None] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        timeout_s: float = 60.0,
    ) -> LLMToolTurnResult:
        sys_parts: list[str] = []
        anth_msgs: list[dict[str, Any]] = []
        for m in messages:
            role = m.get("role")
            if role == "system":
                sys_parts.append(str(m.get("content") or ""))
            elif role == "assistant":
                blocks: list[dict[str, Any]] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": str(m["content"])})
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.get("id") or "tool_1",
                            "name": fn.get("name", ""),
                            "input": self._parse_tool_args(str(fn.get("arguments") or "{}")),
                        }
                    )
                if blocks:
                    anth_msgs.append({"role": "assistant", "content": blocks})
            elif role == "tool":
                anth_msgs.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": m.get("tool_call_id") or "tool_1",
                                "content": str(m.get("content") or ""),
                            }
                        ],
                    }
                )
            else:
                anth_msgs.append({"role": "user", "content": str(m.get("content") or "")})

        anth_tools = [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "input_schema": t["function"].get("parameters", {"type": "object", "properties": {}}),
            }
            for t in tools
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        ]
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": "\n\n".join(sys_parts),
            "messages": anth_msgs,
        }
        if anth_tools:
            body["tools"] = anth_tools
        resp = httpx.post(
            base_url or "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json=body,
            timeout=timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        text_parts: list[str] = []
        tcalls: list[ToolCallRequest] = []
        for idx, b in enumerate(data.get("content") or []):
            if not isinstance(b, dict):
                continue
            if b.get("type") == "text":
                t = str(b.get("text") or "")
                text_parts.append(t)
                if on_token and t:
                    on_token(t)
            elif b.get("type") == "tool_use":
                inp = b.get("input") if isinstance(b.get("input"), dict) else {}
                tcalls.append(
                    ToolCallRequest(
                        id=str(b.get("id") or f"call_{idx}"),
                        name=str(b.get("name") or ""),
                        arguments=inp,
                        raw_arguments=json.dumps(inp, ensure_ascii=False),
                    )
                )
        return LLMToolTurnResult(
            content="\n".join(text_parts).strip(),
            tool_calls=tcalls,
            model_id=model,
            finish_reason="tool_calls" if tcalls else "stop",
        )

    def _call_gemini_tools(
        self,
        *,
        api_key: str,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_token: Callable[[str], None] | None = None,
        timeout_s: float = 60.0,
    ) -> LLMToolTurnResult:
        from google import genai
        from google.genai import types as genai_types

        client = genai.Client(api_key=api_key, http_options=genai_types.HttpOptions(timeout=int(timeout_s * 1000)))
        sys_parts: list[str] = []
        convo_lines: list[str] = []
        for m in messages:
            r = m.get("role")
            if r == "system":
                sys_parts.append(str(m.get("content") or ""))
            elif r == "tool":
                convo_lines.append(f"[ToolResult {m.get('name', '')}]: {m.get('content', '')}")
            else:
                convo_lines.append(f"[{r}]: {m.get('content', '')}")
                if m.get("tool_calls"):
                    convo_lines.append(f"[AssistantToolCalls]: {json.dumps(m['tool_calls'], ensure_ascii=False)}")

        g_tools = [
            {
                "type": "function",
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "parameters": t["function"].get("parameters", {"type": "object", "properties": {}}),
            }
            for t in tools
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        ]
        interaction = client.interactions.create(
            model=model,
            system_instruction="\n\n".join(sys_parts),
            input="\n\n".join(convo_lines),
            tools=g_tools or None,
            store=False,
        )
        tcalls: list[ToolCallRequest] = []
        text_parts: list[str] = []
        for idx, item in enumerate(getattr(interaction, "outputs", None) or []):
            itype = getattr(item, "type", "")
            if itype == "function_call":
                args = getattr(item, "arguments", None)
                if isinstance(args, str):
                    args_dict = self._parse_tool_args(args)
                elif isinstance(args, dict):
                    args_dict = args
                else:
                    args_dict = {}
                tcalls.append(
                    ToolCallRequest(
                        id=str(getattr(item, "id", "") or f"gcall_{idx}"),
                        name=str(getattr(item, "name", "") or ""),
                        arguments=args_dict,
                        raw_arguments=json.dumps(args_dict, ensure_ascii=False),
                    )
                )
            elif getattr(item, "text", None):
                txt = str(item.text)
                text_parts.append(txt)
        out_text = (getattr(interaction, "output_text", None) or "\n".join(text_parts)).strip()
        if out_text and on_token and not tcalls:
            on_token(out_text)
        return LLMToolTurnResult(
            content=out_text,
            tool_calls=tcalls,
            model_id=model,
            finish_reason="tool_calls" if tcalls else "stop",
        )

    def chat_with_tools_stream(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_token: Callable[[str], None] | None = None,
        on_thought: Callable[[str], None] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        timeout_s: float = 90.0,
        cloud: bool = False,
        vision: bool = False,
        structured: bool = False,
    ) -> LLMToolTurnResult:
        """Execute one ReAct turn with streaming tokens/thoughts and native tool calling."""
        if self._test_tool_llm is not None:
            return self._test_tool_llm(
                messages=messages,
                tools=tools,
                on_token=on_token,
                on_thought=on_thought,
            )

        failover_reasons: list[str] = []
        for bid in self._build_candidate_chain(allow_blocking=True, cloud=cloud):
            spec = self._get_spec(bid)
            if vision and spec and not spec.supports_vision:
                continue
            if spec is None or spec.protocol == "mock":
                continue

            base_url = self._get_effective_base_url(spec)
            model_id = self._get_effective_model_id(spec)

            if spec.id.startswith("ollama::") or spec.id in ("ollama", "local_vllm") or spec.id.startswith("vllm::"):
                if not self._is_spec_ready(spec, allow_blocking=True):
                    failover_reasons.append(f"{spec.id} offline")
                    continue
                try:
                    if spec.provider_id == "ollama" and not vision:
                        # Ollama native /api/chat expects tool_calls[].function.arguments as a dict (not JSON string)
                        # and does not expect OpenAI's tool_call_id field on role="tool" messages.
                        ollama_messages: list[dict[str, Any]] = []
                        for m in messages:
                            mm = dict(m)
                            if mm.get("role") == "assistant" and isinstance(mm.get("tool_calls"), list):
                                norm_tcs = []
                                for tc in mm["tool_calls"]:
                                    tc_copy = dict(tc)
                                    fn = dict(tc_copy.get("function") or {})
                                    raw_a = fn.get("arguments")
                                    if isinstance(raw_a, str):
                                        try:
                                            fn["arguments"] = json.loads(raw_a)
                                        except json.JSONDecodeError:
                                            fn["arguments"] = {}
                                    elif raw_a is None:
                                        fn["arguments"] = {}
                                    tc_copy["function"] = fn
                                    tc_copy.pop("id", None)
                                    norm_tcs.append(tc_copy)
                                mm["tool_calls"] = norm_tcs
                            elif mm.get("role") == "tool":
                                mm.pop("tool_call_id", None)
                            ollama_messages.append(mm)
                        if not tools:
                            body = {"model": model_id, "messages": ollama_messages, "stream": False, "think": False,
                                    "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 16384}}
                            if structured:
                                body["format"] = "json"
                            if on_token and not structured:
                                body["stream"] = True
                                pieces = []
                                with httpx.stream("POST", self._ollama_root_url() + "/api/chat", json=body,
                                                  trust_env=False, timeout=timeout_s) as response:
                                    response.raise_for_status()
                                    for line in response.iter_lines():
                                        if not line:
                                            continue
                                        chunk = json.loads(line)
                                        if chunk.get("error"):
                                            raise RuntimeError(chunk["error"])
                                        piece = chunk.get("message", {}).get("content", "")
                                        if piece:
                                            pieces.append(piece)
                                            on_token(piece)
                                        if chunk.get("done"):
                                            break
                                return LLMToolTurnResult(content="".join(pieces), backend_used=spec.id, model_id=model_id)
                            reply = httpx.post(self._ollama_root_url() + "/api/chat", json=body,
                                               trust_env=False, timeout=timeout_s)
                            reply.raise_for_status()
                            return LLMToolTurnResult(content=reply.json()["message"]["content"],
                                                     backend_used=spec.id, model_id=model_id)
                        # Native tool-calling via Ollama /api/chat avoids /v1 think-token bloat on qwen3.
                        body = {"model": model_id, "messages": ollama_messages, "tools": tools, "stream": False, "think": False,
                                "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 16384}}
                        reply = httpx.post(self._ollama_root_url() + "/api/chat", json=body,
                                           trust_env=False, timeout=timeout_s)
                        reply.raise_for_status()
                        msg = reply.json().get("message", {}) or {}
                        tcs: list[ToolCallRequest] = []
                        for idx, tc in enumerate(msg.get("tool_calls") or []):
                            fn = tc.get("function") or {}
                            raw_args = fn.get("arguments") or {}
                            if isinstance(raw_args, str):
                                try:
                                    raw_args = json.loads(raw_args)
                                except json.JSONDecodeError:
                                    raw_args = {}
                            if fn.get("name"):
                                tcs.append(ToolCallRequest(
                                    id=str(tc.get("id") or f"ollama_call_{idx}"),
                                    name=str(fn["name"]),
                                    arguments=raw_args if isinstance(raw_args, dict) else {},
                                ))
                        content = str(msg.get("content") or "")
                        if content and on_token and not tcs:
                            on_token(content)
                        return LLMToolTurnResult(content=content, tool_calls=tcs, backend_used=spec.id, model_id=model_id)
                    res = self._call_openai_tools_stream(
                        base_url=base_url,
                        api_key="EMPTY",
                        model=model_id,
                        messages=messages,
                        tools=tools,
                        on_token=on_token,
                        on_thought=on_thought,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout_s=timeout_s,
                    )
                    res.backend_used = spec.id
                    res.failover_reason = "; ".join(failover_reasons)
                    return res
                except Exception as exc:
                    failover_reasons.append(f"{spec.id} error: {exc}")
                    log_hub_event(
                        "llm_router",
                        "local_tool_llm_error",
                        level="WARNING",
                        summary=f"Local tool LLM {spec.id} ({model_id}) failed: {exc}",
                        data={"backend": spec.id, "base_url": base_url, "model_id": model_id},
                    )
                continue

            api_key = self._get_api_key_for_provider(spec.provider_id, spec.env_vars)
            if not api_key and spec.id != "custom_openai":
                continue
            if spec.id == "custom_openai" and not (
                api_key
                or self._provider_overrides.get("custom_openai", {}).get("base_url")
                or (self._implicit_live_probe_allowed() and os.environ.get("CUSTOM_LLM_BASE_URL"))
            ):
                continue

            try:
                if spec.protocol == "google_genai":
                    res = self._call_gemini_tools(
                        api_key=api_key,
                        model=model_id,
                        messages=messages,
                        tools=tools,
                        on_token=on_token,
                        timeout_s=timeout_s,
                    )
                elif spec.protocol == "anthropic":
                    res = self._call_anthropic_tools(
                        api_key=api_key,
                        base_url=base_url,
                        model=model_id,
                        messages=messages,
                        tools=tools,
                        on_token=on_token,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout_s=timeout_s,
                    )
                else:
                    res = self._call_openai_tools_stream(
                        base_url=base_url,
                        api_key=api_key or "EMPTY",
                        model=model_id,
                        messages=messages,
                        tools=tools,
                        on_token=on_token,
                        on_thought=on_thought,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout_s=timeout_s,
                    )
                res.backend_used = spec.id
                res.failover_reason = "; ".join(failover_reasons)
                return res
            except Exception as exc:
                failover_reasons.append(f"{spec.id} error: {exc}")
                log_hub_event(
                    "llm_router",
                    "cloud_tool_llm_error",
                    level="WARNING",
                    summary=f"Cloud tool LLM {spec.id} ({model_id}) failed: {exc}",
                    data={"backend": spec.id, "model_id": model_id},
                )

        return LLMToolTurnResult(
            content="",
            backend_used="mock",
            finish_reason="error",
            failover_reason="; ".join(failover_reasons) or "No live LLM backend reachable",
            error="; ".join(failover_reasons) or "No live LLM backend reachable",
        )

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        image_jpeg: bytes | None = None,
        fallback_reply: str = "",
    ) -> LLMResult:
        """Invoke active backend with local-only fallbacks."""
        failover_reasons: list[str] = []
        order = self._build_candidate_chain(allow_blocking=True)
        if self.vram is not None and self.vram.cloud_failover_active:
            failover_reasons.append(self.vram.failover_reason or "VRAM slot evicted local_vlm")

        for bid in order:
            spec = self._get_spec(bid)
            if spec is None:
                continue
            if spec.protocol == "mock":
                if failover_reasons:
                    log_hub_event(
                        "llm_router",
                        "fallback_to_mock",
                        level="WARNING",
                        summary=f"LLM fell back to mock (requested={self.active_backend}): {'; '.join(failover_reasons)[:300]}",
                        data={"requested": self.active_backend, "reasons": failover_reasons},
                    )
                return LLMResult(
                    text=fallback_reply or "已使用离线确定性编排器生成执行方案。",
                    backend_used="mock",
                    failover_reason="; ".join(failover_reasons),
                    structured_json=None,
                )

            base_url = self._get_effective_base_url(spec)
            model_id = self._get_effective_model_id(spec)

            if spec.id.startswith("ollama::") or spec.id in ("local_vllm", "ollama") or spec.id.startswith("vllm::"):
                if not self._is_spec_ready(spec, allow_blocking=True):
                    failover_reasons.append(f"{spec.id} unreachable at {base_url}")
                    continue
                try:
                    txt = self._call_openai_compat(
                        base_url=base_url,
                        api_key="EMPTY",
                        model=model_id,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        image_jpeg=image_jpeg,
                        supports_vision=spec.supports_vision,
                    )
                    return LLMResult(
                        text=txt,
                        backend_used=spec.id,
                        failover_reason="; ".join(failover_reasons),
                        structured_json=self._extract_json(txt),
                    )
                except Exception as exc:
                    failover_reasons.append(f"{spec.id} error: {exc}")
                    log_hub_event(
                        "llm_router",
                        "local_llm_error",
                        level="WARNING",
                        summary=f"Local LLM {spec.id} ({base_url}) failed: {exc}",
                        data={"backend": spec.id, "base_url": base_url, "model_id": model_id},
                    )
                continue

            api_key = self._get_api_key_for_provider(spec.provider_id, spec.env_vars)
            if not api_key and spec.id != "custom_openai":
                ev_hint = "/".join(spec.env_vars) if spec.env_vars else spec.provider_id.upper()
                failover_reasons.append(f"{ev_hint} not set")
                continue
            if spec.id == "custom_openai" and not (
                api_key
                or self._provider_overrides.get("custom_openai", {}).get("base_url")
                or (self._implicit_live_probe_allowed() and os.environ.get("CUSTOM_LLM_BASE_URL"))
            ):
                failover_reasons.append("custom_openai not configured")
                continue

            try:
                if spec.protocol == "google_genai":
                    txt = self._call_gemini(
                        api_key=api_key,
                        model=model_id,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        image_jpeg=image_jpeg,
                    )
                elif spec.protocol == "anthropic":
                    txt = self._call_anthropic(
                        api_key=api_key,
                        base_url=base_url,
                        model=model_id,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        image_jpeg=image_jpeg,
                    )
                else:
                    txt = self._call_openai_compat(
                        base_url=base_url,
                        api_key=api_key,
                        model=model_id,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        image_jpeg=image_jpeg,
                        supports_vision=spec.supports_vision,
                    )
                return LLMResult(
                    text=txt,
                    backend_used=spec.id,
                    failover_reason="; ".join(failover_reasons),
                    structured_json=self._extract_json(txt),
                )
            except Exception as exc:
                failover_reasons.append(f"{spec.id} error: {exc}")
                log_hub_event(
                    "llm_router",
                    "cloud_llm_error",
                    level="WARNING",
                    summary=f"LLM backend {spec.id} ({model_id}) failed: {exc}",
                    data={"backend": spec.id, "protocol": spec.protocol, "model_id": model_id},
                )

        return LLMResult(
            text=fallback_reply or "已回退离线模式。",
            backend_used="mock",
            failover_reason="; ".join(failover_reasons),
        )

    def test_backend(self, backend: str) -> dict[str, Any]:
        """Run a fast live connectivity probe against a specific model backend."""
        resolved = self.resolve_backend_id(backend)
        if resolved == "auto":
            eff = self._resolve_effective_spec(allow_blocking_probe=True)
            resolved = eff.id
        spec = self._get_spec(resolved)
        if spec is None:
            raise ValueError(f"Unknown backend '{backend}'")
        t0 = time.perf_counter()
        if spec.protocol == "mock":
            return {
                "ok": True,
                "backend": spec.id,
                "label": spec.label,
                "model_id": spec.model_id,
                "latency_ms": 0.2,
                "reply_preview": "离线确定性编排器与 20 套技能已就绪（零费用免网可用）",
                "error": "",
            }

        base_url = self._get_effective_base_url(spec)
        model_id = self._get_effective_model_id(spec)
        if spec.id.startswith(("ollama::", "vllm::")) or spec.id in ("local_vllm", "ollama"):
            self.refresh_local_models(force=True, allow_blocking=True)
            ok = self._http_models_healthy(base_url, ttl_s=0.0)
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "ok": ok,
                "backend": spec.id,
                "label": spec.label,
                "model_id": model_id,
                "latency_ms": ms,
                "reply_preview": f"本地模型服务在线 ({base_url} · {model_id})" if ok else "",
                "error": "" if ok else f"未检测到本地服务运行在 {base_url}，请先启动 {spec.provider}",
            }

        api_key = self._get_api_key_for_provider(spec.provider_id, spec.env_vars)
        if not api_key:
            ev = "/".join(spec.env_vars) or spec.provider_id.upper()
            return {
                "ok": False,
                "backend": spec.id,
                "label": spec.label,
                "model_id": model_id,
                "latency_ms": 0.0,
                "reply_preview": "",
                "error": f"未配置 {ev}，请先在下方填写 API Key 后保存",
            }

        try:
            if spec.protocol == "google_genai":
                reply = self._call_gemini(
                    api_key=api_key,
                    model=model_id,
                    system_prompt="Reply with OK only.",
                    user_prompt="ping",
                )
            elif spec.protocol == "anthropic":
                reply = self._call_anthropic(
                    api_key=api_key,
                    base_url=base_url,
                    model=model_id,
                    system_prompt="Reply with OK only.",
                    user_prompt="ping",
                )
            else:
                reply = self._call_openai_compat(
                    base_url=base_url,
                    api_key=api_key,
                    model=model_id,
                    system_prompt="Reply with OK only.",
                    user_prompt="ping",
                    supports_vision=False,
                )
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "ok": True,
                "backend": spec.id,
                "label": spec.label,
                "model_id": model_id,
                "latency_ms": ms,
                "reply_preview": reply[:80] or "OK",
                "error": "",
            }
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "ok": False,
                "backend": spec.id,
                "label": spec.label,
                "model_id": model_id,
                "latency_ms": ms,
                "reply_preview": "",
                "error": str(exc)[:220],
            }

    def list_models(self, *, allow_blocking_probe: bool = True) -> list[dict[str, Any]]:
        """Return full model catalog (static + discovered Ollama/vLLM models) with live status."""
        self.refresh_local_models(force=False, allow_blocking=allow_blocking_probe)
        local_ok = self._local_vllm_healthy(allow_blocking=allow_blocking_probe)
        ollama_ok = self._ollama_healthy(allow_blocking=allow_blocking_probe)
        eff_spec = self._resolve_effective_spec(allow_blocking_probe=allow_blocking_probe)

        combined: list[ModelSpec] = []
        # Put dynamically discovered local Ollama models right up front for easy selection
        dyn_list = list(self._dynamic_models.values())
        combined.extend(dyn_list)
        for spec in MODEL_CATALOG:
            if spec.id == "ollama" and any(s.id.startswith("ollama::") for s in dyn_list):
                # Keep base `ollama` entry if explicitly active, otherwise replace placeholder clutter with real discovered models
                if self.active_backend == "ollama":
                    combined.append(spec)
                continue
            combined.append(spec)

        out: list[dict[str, Any]] = []
        for spec in combined:
            if spec.id == "local_vllm" or spec.id.startswith("vllm::"):
                configured = local_ok and (self._implicit_live_probe_allowed() or self._explicit_discovery_done)
            elif spec.id == "ollama" or spec.id.startswith("ollama::"):
                configured = ollama_ok and (self._implicit_live_probe_allowed() or self._explicit_discovery_done)
            elif spec.protocol == "mock":
                configured = True
            else:
                configured = bool(self._get_api_key_for_provider(spec.provider_id, spec.env_vars))
            ptier, curl, howto = _PROVIDER_META.get(spec.provider_id, (spec.pricing_tier, spec.console_url, spec.how_to_use))
            d = asdict(spec)
            d["env_vars"] = list(spec.env_vars)
            d["base_url"] = self._get_effective_base_url(spec)
            d["model_id"] = self._get_effective_model_id(spec)
            d["pricing_tier"] = ptier
            d["console_url"] = curl
            d["how_to_use"] = howto
            d["configured"] = configured
            d["active"] = spec.id == eff_spec.id
            out.append(d)
        return out

    def list_providers(self, *, allow_blocking_probe: bool = True) -> list[dict[str, Any]]:
        """Return unique cloud/local providers with key configuration & pricing guide."""
        self.refresh_local_models(force=False, allow_blocking=allow_blocking_probe)
        seen: dict[str, dict[str, Any]] = {}
        all_specs = list(self._dynamic_models.values()) + list(MODEL_CATALOG)
        for spec in all_specs:
            pid = spec.provider_id
            if pid in seen:
                if not any(m["id"] == spec.id for m in seen[pid]["models"]):
                    seen[pid]["models"].append(
                        {"id": spec.id, "label": spec.label, "model_id": self._get_effective_model_id(spec)}
                    )
                continue
            key = self._get_api_key_for_provider(pid, spec.env_vars)
            ov = self._provider_overrides.get(pid, {})
            ptier, curl, howto = _PROVIDER_META.get(pid, ("按量付费", "", ""))
            if pid == "mock":
                is_conf = True
            elif pid == "local_vllm":
                is_conf = (self._implicit_live_probe_allowed() or self._explicit_discovery_done) and self._local_vllm_healthy(
                    allow_blocking=allow_blocking_probe
                )
            elif pid == "ollama":
                is_conf = (self._implicit_live_probe_allowed() or self._explicit_discovery_done) and self._ollama_healthy(
                    allow_blocking=allow_blocking_probe
                )
            else:
                is_conf = bool(key)
            seen[pid] = {
                "provider_id": pid,
                "provider": spec.provider,
                "protocol": spec.protocol,
                "env_vars": list(spec.env_vars),
                "base_url": self._get_effective_base_url(spec),
                "custom_model_id": ov.get("model_id", ""),
                "pricing_tier": ptier,
                "console_url": curl,
                "how_to_use": howto,
                "configured": is_conf,
                "key_preview": f"{key[:4]}***{key[-3:]}" if len(key) >= 10 else ("***" if key else ""),
                "models": [{"id": spec.id, "label": spec.label, "model_id": self._get_effective_model_id(spec)}],
            }
        return list(seen.values())

    def status_dict(self, *, allow_blocking_probe: bool = True) -> dict[str, Any]:
        eff_spec = self._resolve_effective_spec(allow_blocking_probe=allow_blocking_probe)
        requested_spec = self._get_spec(self.active_backend)
        display_spec = requested_spec if requested_spec is not None else eff_spec
        configured_providers = [
            p["provider_id"]
            for p in self.list_providers(allow_blocking_probe=allow_blocking_probe)
            if p["configured"] and p["provider_id"] != "mock"
        ]
        live_ready = eff_spec.protocol != "mock"
        ollama_ok = (self._implicit_live_probe_allowed() or self._explicit_discovery_done) and self._ollama_healthy(
            allow_blocking=allow_blocking_probe
        )
        vllm_ok = (self._implicit_live_probe_allowed() or self._explicit_discovery_done) and self._local_vllm_healthy(
            allow_blocking=allow_blocking_probe
        )
        ollama_names = [s.model_id for s in self._dynamic_models.values() if s.id.startswith("ollama::")]
        return {
            "primary_backend": self.primary_backend,
            "active_backend": eff_spec.id if self.active_backend == "auto" else self.active_backend,
            "active_label": eff_spec.label if self.active_backend == "auto" else display_spec.label,
            "active_provider": eff_spec.provider if self.active_backend == "auto" else display_spec.provider,
            "active_model_id": self._get_effective_model_id(eff_spec if self.active_backend == "auto" else display_spec),
            "effective_backend": eff_spec.id,
            "effective_label": eff_spec.label,
            "effective_model_id": self._get_effective_model_id(eff_spec),
            "live_llm_ready": live_ready,
            "ollama_healthy": ollama_ok,
            "ollama_models": ollama_names,
            "local_vllm_healthy": vllm_ok,
            "has_gemini_key": bool(self._get_api_key_for_provider("gemini", ("GEMINI_API_KEY", "GOOGLE_API_KEY"))),
            "has_deepseek_key": bool(self._get_api_key_for_provider("deepseek", ("DEEPSEEK_API_KEY",))),
            "has_kimi_key": bool(self._get_api_key_for_provider("kimi", ("MOONSHOT_API_KEY", "KIMI_API_KEY"))),
            "has_dashscope_key": bool(self._get_api_key_for_provider("dashscope", ("DASHSCOPE_API_KEY",))),
            "has_zhipu_key": bool(self._get_api_key_for_provider("zhipu", ("ZHIPU_API_KEY", "BIGMODEL_API_KEY"))),
            "has_doubao_key": bool(self._get_api_key_for_provider("doubao", ("ARK_API_KEY", "DOUBAO_API_KEY"))),
            "has_openai_key": bool(self._get_api_key_for_provider("openai", ("OPENAI_API_KEY",))),
            "has_claude_key": bool(self._get_api_key_for_provider("claude", ("ANTHROPIC_API_KEY",))),
            "configured_providers": configured_providers,
            "model_count": len(MODEL_CATALOG) + len(self._dynamic_models),
            "vram_failover_active": bool(self.vram.cloud_failover_active) if self.vram else False,
        }
