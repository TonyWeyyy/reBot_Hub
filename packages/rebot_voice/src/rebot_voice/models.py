"""Typed data models for the D11 ReBot unified dual-source voice pipeline."""

from __future__ import annotations

import time
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class VoiceSource(str, Enum):
    USB_UAC_MIC = "usb_uac_mic"
    USB_SERIAL_MODULE = "usb_serial_module"
    MOBILE_MIC = "mobile_mic"
    DESKTOP_WEB_MIC = "desktop_web_mic"


class VoiceSafetyAction(str, Enum):
    NONE = "none"
    ESTOP = "estop"
    SAFE_HOME = "safe_home"
    PAUSE = "pause"
    RESUME = "resume"
    DISABLE = "disable"


class VoiceUtterance(BaseModel):
    """Normalized voice input event arriving from any voice adapter."""

    source: VoiceSource
    text: str = ""
    hardware_cmd_id: int | None = None
    confidence: float = 1.0
    sample_rate_hz: int = 16000
    duration_ms: float = 0.0
    monotonic_ns: int = Field(default_factory=time.monotonic_ns)
    metadata: dict[str, Any] = Field(default_factory=dict)


class VoiceProcessResult(BaseModel):
    """Result of routing one voice utterance through <50 ms safety reflex or Agent."""

    ok: bool = True
    source: VoiceSource
    transcript: str
    intercepted_safety: bool = False
    safety_action: VoiceSafetyAction = VoiceSafetyAction.NONE
    bypassed_llm: bool = False
    latency_ms: float = 0.0
    reply: str = ""
    tts_spoken: str = ""
    agent_turn: dict[str, Any] | None = None
    ts: float = Field(default_factory=time.time)


class VoiceAdapterInfo(BaseModel):
    name: str
    source: VoiceSource
    available: bool = False
    active: bool = False
    detail: str = ""


class VoiceStatusSnapshot(BaseModel):
    enabled: bool = True
    tts_enabled: bool = True
    tts_backend: str = "silent"
    asr_backend: str = "deterministic_fallback"
    safety_budget_ms: float = 50.0
    last_safety_latency_ms: float | None = None
    total_utterances: int = 0
    total_safety_intercepts: int = 0
    yahboom_awake: bool = False
    yahboom_awake_remaining_s: float = 0.0
    yahboom_last_label: str = ""
    yahboom_last_hex: str = ""
    adapters: list[VoiceAdapterInfo] = Field(default_factory=list)
    recent_events: list[VoiceProcessResult] = Field(default_factory=list)
