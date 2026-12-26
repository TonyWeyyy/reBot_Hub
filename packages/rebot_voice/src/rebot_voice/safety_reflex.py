"""Deterministic <50 ms local safety keyword & hardware command-ID interceptor.

Runs strictly in-process with zero network/LLM dependencies so spoken commands like
"停 / 急停 / 暂停 / 回零" bypass the LLM and reach L0 safety state in sub-millisecond time.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from rebot_contracts.intent import emergency, non_action, RESET, normalized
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

    def match(self, text: str = "", hardware_cmd_id: int | None = None) -> SafetyMatch | None:
        t0 = time.perf_counter()

        if hardware_cmd_id == 1 or emergency(text):
            return SafetyMatch(VoiceSafetyAction.ESTOP, "emergency", (time.perf_counter()-t0)*1000, text.strip() or "急停")
        if non_action(text) or normalized(text) in RESET:
            return None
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
        phrase = re.sub(r"^(?:请|帮我|请帮我|现在|马上|立即|please )+", "", normalized(raw))
        for action, phrases in (
            (VoiceSafetyAction.SAFE_HOME, self._SAFE_HOME_PATTERNS + self._SAFE_HOME_SHORT + ("安全回零", "机械臂回零")),
            (VoiceSafetyAction.PAUSE, self._PAUSE_PATTERNS + self._PAUSE_SHORT + ("暂停一下", "暂停任务")),
            (VoiceSafetyAction.RESUME, self._RESUME_PATTERNS + self._RESUME_SHORT + ("继续任务", "恢复任务")),
            (VoiceSafetyAction.DISABLE, self._DISABLE_PATTERNS),
        ):
            if phrase in phrases:
                return SafetyMatch(action, f"{action.value}:{phrase}", (time.perf_counter()-t0)*1000, raw)
        return None
