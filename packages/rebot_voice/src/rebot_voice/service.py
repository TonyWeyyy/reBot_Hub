"""Unified ReBotVoiceService: ties all voice adapters -> <50ms L0 safety bypass -> Agent -> TTS."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Callable

from rebot_contracts import ExecutionMode, log_hub_event
from rebot_core import HubRuntimeBridge, HybridTaskGraphEngine, PluginExecutionContext

from .adapters import (
    MobileMicStreamAdapter,
    OfflineASRTranscriber,
    UsbSerialVoiceAdapter,
    UsbUacMicAdapter,
)
from .models import (
    VoiceProcessResult,
    VoiceSafetyAction,
    VoiceSource,
    VoiceStatusSnapshot,
    VoiceUtterance,
)
from .safety_reflex import SafetyKeywordInterceptor
from .tts import LocalTTSAnnouncer
from .yahboom_ci1302 import YahboomCI1302Adapter


class ReBotVoiceService:
    """Orchestrates Yahboom CI1302 + desktop USB mic + mobile mic voice pipeline with <50 ms L0 safety reflex."""

    def __init__(
        self,
        *,
        bridge: HubRuntimeBridge,
        engine: HybridTaskGraphEngine,
        agent: Any,
        registry: Any = None,
        belief: Any = None,
        profile: Any = None,
        vram: Any = None,
        usb_serial_port: str = "",
        usb_serial_baudrate: int = 115200,
        uac_device: str = "default",
        asr_backend: str = "auto",
        tts_enabled: bool = True,
        tts_backend: str = "silent",
        auto_capture_uac: bool = False,
        safety_budget_ms: float = 50.0,
        on_event: Callable[[VoiceProcessResult], None] | None = None,
        on_estop: Callable[[], None] | None = None,
    ) -> None:
        self.bridge = bridge
        self.engine = engine
        self.agent = agent
        self.registry = registry
        self.belief = belief
        self.profile = profile
        self.vram = vram
        self.enabled = True
        self.safety_budget_ms = float(safety_budget_ms)
        self._on_event = on_event
        self._on_estop = on_estop
        self._lock = threading.RLock()
        self._history: deque[VoiceProcessResult] = deque(maxlen=30)
        self._total_utterances = 0
        self._total_safety_intercepts = 0
        self._last_safety_latency_ms: float | None = None

        self.interceptor = SafetyKeywordInterceptor()
        self.transcriber = OfflineASRTranscriber(preferred=asr_backend)
        self.tts = LocalTTSAnnouncer(enabled=tts_enabled, backend=tts_backend)

        self.yahboom_adapter = YahboomCI1302Adapter(
            self._handle_async_utterance,
            port=usb_serial_port,
            baudrate=usb_serial_baudrate,
        )
        self.uac_adapter = UsbUacMicAdapter(
            self._handle_async_utterance,
            self.transcriber,
            device=uac_device,
            auto_capture=auto_capture_uac,
        )
        self.serial_adapter = UsbSerialVoiceAdapter(
            self._handle_async_utterance,
            port=usb_serial_port,
            baudrate=usb_serial_baudrate,
        )
        self.mobile_adapter = MobileMicStreamAdapter(
            self._handle_async_utterance,
            self.transcriber,
        )

    def start(self) -> None:
        self.tts.start()
        self.mobile_adapter.start()
        # Prefer native Yahboom CI1302 driver (auto-detects /dev/myspeech or 1a86:7522 @ 115200)
        yb_ok = self.yahboom_adapter.start()
        if not yb_ok:
            self.serial_adapter.start()
        self.uac_adapter.start()
        log_hub_event(
            "voice",
            "started",
            level="INFO",
            summary=f"VoiceService started (yahboom={yb_ok}, asr={self.transcriber.backend_name}, tts={self.tts.backend_name})",
            data={
                "yahboom_active": yb_ok,
                "yahboom_detail": self.yahboom_adapter.status().detail,
                "asr_backend": self.transcriber.backend_name,
                "tts_backend": self.tts.backend_name,
            },
        )

    def stop(self) -> None:
        self.uac_adapter.stop()
        self.yahboom_adapter.stop()
        self.serial_adapter.stop()
        self.mobile_adapter.stop()
        self.tts.stop()
        self.transcriber.unload()

    def _handle_async_utterance(self, utt: VoiceUtterance) -> None:
        default_mode = (
            ExecutionMode.REAL_DRY_RUN
            if getattr(self.bridge, "backend_name", "") == "real"
            else ExecutionMode.SIM_RUN
        )
        self.process_utterance(utt, execution_mode=default_mode)

    def process_text_or_audio(
        self,
        *,
        text: str = "",
        audio_b64: str | None = None,
        sample_rate_hz: int = 16000,
        source: VoiceSource = VoiceSource.MOBILE_MIC,
        execution_mode: ExecutionMode = ExecutionMode.SIM_RUN,
    ) -> VoiceProcessResult:
        utt = self.mobile_adapter.submit(
            text=text,
            audio_b64=audio_b64,
            sample_rate_hz=sample_rate_hz,
            source=source,
        )
        return self.process_utterance(utt, execution_mode=execution_mode)

    def process_serial_bytes(
        self,
        payload: bytes,
        *,
        execution_mode: ExecutionMode = ExecutionMode.SIM_RUN,
    ) -> VoiceProcessResult:
        # 1. Try native 5-byte Yahboom CI1302+STC8H protocol (AA 55 00 <ID> FB / AA FF 00 <ID> FB)
        yb_utts = self.yahboom_adapter.feed_bytes(payload)
        if yb_utts:
            return self.process_utterance(yb_utts[-1], execution_mode=execution_mode)

        # 2. Fallback to generic 4-byte XOR or ASCII CMD:/TXT: serial protocol
        from .adapters import parse_serial_voice_payload

        utt = parse_serial_voice_payload(payload)
        if utt is None:
            return VoiceProcessResult(
                ok=False,
                source=VoiceSource.USB_SERIAL_MODULE,
                transcript="",
                reply="无法解析串口语音帧（支持 Yahboom 5字节 AA 55 00 <ID> FB 及 ASCII CMD:/TXT:）",
            )
        return self.process_utterance(utt, execution_mode=execution_mode)

    def send_yahboom_broadcast(self, broadcast_id_or_name: int | str) -> dict[str, Any]:
        """Trigger Yahboom CI1302 onboard speaker passive broadcast (`AA 55 FF <ID> FB`)."""
        return self.yahboom_adapter.send_broadcast(broadcast_id_or_name)

    def process_utterance(
        self,
        utt: VoiceUtterance,
        *,
        execution_mode: ExecutionMode = ExecutionMode.SIM_RUN,
    ) -> VoiceProcessResult:
        t0 = time.perf_counter()

        # 1. Tier-0 <50 ms Safety Direct Bypass (ALWAYS active, even if voice chat disabled!)
        safety_hit = self.interceptor.match(utt.text, utt.hardware_cmd_id)
        if safety_hit and safety_hit.action not in (VoiceSafetyAction.ESTOP, VoiceSafetyAction.PAUSE):
            if not self.enabled or execution_mode == ExecutionMode.REAL_DRY_RUN:
                return VoiceProcessResult(ok=False, source=utt.source, transcript=utt.text,
                    bypassed_llm=True, reply="静音或预演中，未执行语音动作。")
            if self.bridge.backend_name == "real":
                utt = utt.model_copy(update={"text": {
                    VoiceSafetyAction.SAFE_HOME: "安全归位", VoiceSafetyAction.RESUME: "继续执行",
                    VoiceSafetyAction.DISABLE: "失能电机"}[safety_hit.action]})
                safety_hit = None
        if safety_hit is not None:
            try:
                reply, spoken = self._execute_safety_action(safety_hit.action, utt.source)
                ok = True
            except Exception as exc:
                ok, reply, spoken = False, f"控制请求失败：{exc}", "控制请求失败，请核对设备状态。"
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            res = VoiceProcessResult(
                ok=ok,
                source=utt.source,
                transcript=safety_hit.normalized_text,
                intercepted_safety=True,
                safety_action=safety_hit.action,
                bypassed_llm=True,
                latency_ms=latency_ms,
                reply=reply,
                tts_spoken=self.tts.speak(spoken),
            )
            self._record(res, is_safety=True)
            log_hub_event(
                "voice",
                "safety_reflex",
                level="WARNING",
                summary=f"Voice safety intercept ({utt.source.value}): '{res.transcript}' -> {safety_hit.action.value} ({latency_ms}ms)",
                data={"source": utt.source.value, "action": safety_hit.action.value, "latency_ms": latency_ms},
            )
            return res

        if not self.enabled:
            res = VoiceProcessResult(
                ok=False,
                source=utt.source,
                transcript=utt.text,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                reply="语音指令通道当前已静音（安全急停直通词仍然生效）。",
            )
            self._record(res, is_safety=False)
            return res

        transcript = utt.text.strip()
        if not transcript:
            is_audio_clip = utt.duration_ms > 0.0
            return VoiceProcessResult(
                ok=is_audio_clip,
                source=utt.source,
                transcript="",
                bypassed_llm=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                reply=(
                    f"已录音 {utt.duration_ms / 1000.0:.1f}s，但未识别到有效语音（请靠近麦克风说话后重试）。"
                    if is_audio_clip
                    else "未检测到有效语音内容。"
                ),
            )

        # Do not forward raw "[PCM16 ...]" energy placeholder strings into Agent/LLM when no local ASR weight is installed
        if transcript.startswith("[PCM16 "):
            res = VoiceProcessResult(
                ok=True,
                source=utt.source,
                transcript=transcript,
                intercepted_safety=False,
                safety_action=VoiceSafetyAction.NONE,
                bypassed_llm=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                reply="已收到音频流，但当前环境未安装离线 ASR 模型 (faster-whisper / vosk)；请在手机端开启语音识别文本上传或安装 faster-whisper。",
            )
            self._record(res, is_safety=False)
            return res

        # 1.5 Direct deterministic hardware plugin mapping (e.g. Yahboom CI1302 0x2B 夹紧 / 0x2C 松开 / 0x27..2A 点动)
        direct_plugin = utt.metadata.get("plugin")
        if direct_plugin and (self.bridge.backend_name == "real" or execution_mode == ExecutionMode.REAL_DRY_RUN):
            return VoiceProcessResult(ok=False, source=utt.source, transcript=transcript,
                bypassed_llm=True, reply="直控未执行，请通过工作站提案。")
        if direct_plugin and self.registry is not None and self.belief is not None and self.profile is not None:
            sf_now = getattr(self.belief, "safety", None)
            if sf_now is not None and (sf_now.estop_latched or sf_now.m6_fault_latched or sf_now.bus_released):
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                res = VoiceProcessResult(
                    ok=False,
                    source=utt.source,
                    transcript=transcript,
                    bypassed_llm=True,
                    latency_ms=latency_ms,
                    reply="安全急停、M6 保护或总线已释放，已拒绝执行 Yahboom 离线直控指令。",
                )
                self._record(res, is_safety=False)
                return res
            pctx = PluginExecutionContext(
                bridge=self.bridge,
                belief=self.belief,
                profile=self.profile,
                vram=self.vram,
                execution_mode=execution_mode,
            )
            pres = self.registry.execute_plugin(str(direct_plugin), pctx, dict(utt.metadata.get("params") or {}))
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            label = str(utt.metadata.get("label") or transcript)
            reply = f"【Yahboom 离线语音直控】{label} -> {pres.summary}"
            res = VoiceProcessResult(
                ok=bool(pres.ok),
                source=utt.source,
                transcript=transcript,
                intercepted_safety=False,
                safety_action=VoiceSafetyAction.NONE,
                bypassed_llm=True,
                latency_ms=latency_ms,
                reply=reply,
                tts_spoken=self.tts.speak(f"已执行{label}" if pres.ok else f"{label}执行失败"),
            )
            self._record(res, is_safety=False)
            return res

        # 2. Normal utterance -> route to ReBotAgentOrchestrator (Reflex -> Habit -> LLM)
        if hasattr(self.agent, "handle_chat"):
            turn = self.agent.handle_chat(transcript, execution_mode=execution_mode, source=f"voice:{utt.source.value}")
        else:
            turn = self.agent.handle_message(transcript, execution_mode=execution_mode)
        turn_dict = turn.to_dict() if hasattr(turn, "to_dict") else turn.model_dump(mode="json")
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        short_tts = str(turn.reply).replace("**", "").replace("`", "")[:90]
        res = VoiceProcessResult(
            ok=True,
            source=utt.source,
            transcript=transcript,
            intercepted_safety=False,
            safety_action=VoiceSafetyAction.NONE,
            bypassed_llm=(turn.tier != "llm"),
            latency_ms=latency_ms,
            reply=str(turn.reply),
            tts_spoken=self.tts.speak(short_tts),
            agent_turn=turn_dict,
        )
        self._record(res, is_safety=False)
        log_hub_event(
            "voice",
            "utterance_processed",
            level="INFO" if res.ok else "WARNING",
            summary=f"Voice ({utt.source.value}) '{transcript[:60]}' -> ok={res.ok} ({latency_ms}ms)",
            data={
                "source": utt.source.value,
                "transcript": transcript[:200],
                "latency_ms": latency_ms,
                "reply": res.reply[:200],
            },
        )
        return res

    def _execute_safety_action(self, action: VoiceSafetyAction, source: VoiceSource) -> tuple[str, str]:
        src_tag = f"voice:{source.value}"
        if action == VoiceSafetyAction.ESTOP:
            status = self.bridge.trigger_estop(source=src_tag)
            self.engine.cancel()
            if self._on_estop is not None:
                try:
                    self._on_estop()
                except Exception:
                    pass
            if getattr(status, "rt_connected", True) is False or getattr(status, "estop_latched", True) is False:
                raise RuntimeError("未收到实时控制器的急停锁存回执，请核对现场急停装置")
            return (
                "已收到语音急停锁存回执，请核对现场设备状态。",
                "已触发语音急停。",
            )
        if action == VoiceSafetyAction.SAFE_HOME:
            self.engine.cancel()
            status = self.bridge.safe_home()
            if getattr(status, "estop_latched", False):
                raise RuntimeError("归位触发保护")
            return ("【语音直通归位】已指令机械臂按安全限速平滑返回停靠位。", "正在安全归位。")
        if action == VoiceSafetyAction.PAUSE:
            self.engine.pause()
            return ("【语音直通暂停】已请求暂停，请核对任务状态。", "已请求暂停。")
        if action == VoiceSafetyAction.RESUME:
            self.engine.resume()
            return ("【语音直通恢复】已继续当前任务图执行。", "任务继续执行。")
        if action == VoiceSafetyAction.DISABLE:
            self.engine.cancel()
            self.bridge.disable_motors()
            return ("【语音直通失能】已安全停靠并关闭 48V 电机使能。", "电机已失能。")
        return ("", "")

    def _record(self, res: VoiceProcessResult, *, is_safety: bool) -> None:
        with self._lock:
            self._total_utterances += 1
            if is_safety:
                self._total_safety_intercepts += 1
                self._last_safety_latency_ms = res.latency_ms
            self._history.appendleft(res)
        if self._on_event is not None:
            try:
                self._on_event(res)
            except Exception:
                pass

    def status(self) -> VoiceStatusSnapshot:
        with self._lock:
            yb_wake = self.yahboom_adapter.wake_state()
            return VoiceStatusSnapshot(
                enabled=self.enabled,
                tts_enabled=self.tts.enabled,
                tts_backend=self.tts.backend_name,
                asr_backend=self.transcriber.backend_name,
                safety_budget_ms=self.safety_budget_ms,
                last_safety_latency_ms=self._last_safety_latency_ms,
                total_utterances=self._total_utterances,
                total_safety_intercepts=self._total_safety_intercepts,
                yahboom_awake=bool(yb_wake["awake"]),
                yahboom_awake_remaining_s=float(yb_wake["remaining_s"]),
                yahboom_last_label=str(yb_wake["last_label"]),
                yahboom_last_hex=str(yb_wake["last_hex"]),
                adapters=[
                    self.yahboom_adapter.status(),
                    self.mobile_adapter.status(),
                    self.uac_adapter.status(),
                ],
                recent_events=list(self._history)[:10],
            )
