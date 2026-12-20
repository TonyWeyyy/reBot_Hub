"""Deterministic <50 ms local safety keyword & hardware command-ID interceptor.

Runs strictly in-process with zero network/LLM dependencies so spoken commands like
"停 / 急停 / 暂停 / 回零" bypass the LLM and reach L0 safety state in sub-millisecond time.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from .models import VoiceSafetyAction

# Standard binary command IDs for offline USB-serial voice modules (SU-03T / LD3320 / ASRPRO)
HARDWARE_CMD_MAP: dict[int, tuple[VoiceSafetyAction, str]] = {
    0x01: (VoiceSafetyAction.ESTOP, "[HW_VOICE:0x01] 急停"),
    0x02: (VoiceSafetyAction.SAFE_HOME, "[HW_VOICE:0x02] 安全归位"),
    0x03: (VoiceSafetyAction.PAUSE, "[HW_VOICE:0x03] 暂停"),
    0x04: (VoiceSafetyAction.RESUME, "[HW_VOICE:0x04] 继续"),
    0x05: (VoiceSafetyAction.DISABLE, "[HW_VOICE:0x05] 失能电机"),
}


@dataclass(frozen=True)
class SafetyMatch:
    action: VoiceSafetyAction
    matched_rule: str
    latency_ms: float
    normalized_text: str


class SafetyKeywordInterceptor:
    """Zero-allocation regex/substring matcher guaranteed well under 50 ms budget."""

    # Ordered highest-severity first (E-Stop ALWAYS wins over any other token)
    _ESTOP_PATTERNS = (
        "急停",
        "紧急停止",
        "立刻停",
        "马上停",
        "停下",
        "停止运动",
        "别动",
        "救命",
        "e-stop",
        "estop",
        "emergency stop",
        "halt",
        "freeze",
    )
    _ESTOP_EXACT = {"停", "停!", "停。", "stop", "stop!"}

    _SAFE_HOME_PATTERNS = (
        "安全归位",
        "回零",
        "回到原点",
        "安全回家",
        "safe home",
        "go home",
        "home arm",
    )
    _SAFE_HOME_SHORT = ("归位",)
    _PAUSE_PATTERNS = ("暂停", "先停一下", "pause", "hold motion")
    _PAUSE_SHORT = ("稍等",)
    _RESUME_PATTERNS = ("继续执行", "恢复运行", "resume")
    _RESUME_SHORT = ("继续",)
    _DISABLE_PATTERNS = ("失能电机", "关闭电机", "disable motors")

    _NON_ESTOP_BLOCKERS = (
        "不要",
        "不用",
        "先别",
        "别",
        "怎么",
        "如何",
        "什么",
        "为什么",
        "能不能",
        "可以吗",
        "吗",
        "?",
        "？",
        "don't",
        "do not",
        "how to",
        "what is",
    )

    def match(self, text: str = "", hardware_cmd_id: int | None = None) -> SafetyMatch | None:
        t0 = time.perf_counter()

        if hardware_cmd_id is not None and hardware_cmd_id in HARDWARE_CMD_MAP:
            action, label = HARDWARE_CMD_MAP[hardware_cmd_id]
            return SafetyMatch(
                action=action,
                matched_rule=f"hw_cmd_0x{hardware_cmd_id:02x}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                normalized_text=text.strip() or label,
            )

        raw = text.strip()
        if not raw:
            return None
        cleaned = re.sub(r"[\s,，。！!？?、]+", " ", raw.lower()).strip()
        compact = cleaned.replace(" ", "")

        if cleaned in self._ESTOP_EXACT or compact in self._ESTOP_EXACT:
            return SafetyMatch(
                action=VoiceSafetyAction.ESTOP,
                matched_rule="exact_stop",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                normalized_text=raw,
            )
        for pat in self._ESTOP_PATTERNS:
            if pat in cleaned or pat in compact:
                return SafetyMatch(
                    action=VoiceSafetyAction.ESTOP,
                    matched_rule=f"estop:{pat}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    normalized_text=raw,
                )

        # After fail-safe E-Stop checks, never trigger non-E-Stop actions on negations or questions
        raw_low = raw.lower()
        if any(tok in raw_low for tok in self._NON_ESTOP_BLOCKERS):
            return None

        # Short ambiguous commands only match standalone/brief phrases (never inside "把红方块归位到托盘")
        is_short = len(compact) <= 6
        for pat in self._SAFE_HOME_PATTERNS:
            if pat in cleaned or pat in compact:
                return SafetyMatch(
                    action=VoiceSafetyAction.SAFE_HOME,
                    matched_rule=f"safe_home:{pat}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    normalized_text=raw,
                )
        if is_short and any(pat in compact for pat in self._SAFE_HOME_SHORT):
            return SafetyMatch(
                action=VoiceSafetyAction.SAFE_HOME,
                matched_rule="safe_home:short",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                normalized_text=raw,
            )

        for pat in self._PAUSE_PATTERNS:
            if pat in cleaned or pat in compact:
                return SafetyMatch(
                    action=VoiceSafetyAction.PAUSE,
                    matched_rule=f"pause:{pat}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    normalized_text=raw,
                )
        if is_short and any(pat in compact for pat in self._PAUSE_SHORT):
            return SafetyMatch(
                action=VoiceSafetyAction.PAUSE,
                matched_rule="pause:short",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                normalized_text=raw,
            )

        for pat in self._RESUME_PATTERNS:
            if pat in cleaned or pat in compact:
                return SafetyMatch(
                    action=VoiceSafetyAction.RESUME,
                    matched_rule=f"resume:{pat}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    normalized_text=raw,
                )
        if is_short and any(pat in compact for pat in self._RESUME_SHORT):
            return SafetyMatch(
                action=VoiceSafetyAction.RESUME,
                matched_rule="resume:short",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                normalized_text=raw,
            )

        for pat in self._DISABLE_PATTERNS:
            if pat in cleaned or pat in compact:
                return SafetyMatch(
                    action=VoiceSafetyAction.DISABLE,
                    matched_rule=f"disable:{pat}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    normalized_text=raw,
                )

        return None
