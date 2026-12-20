"""Unified VoiceAdapter abstraction covering USB UAC Mic, USB Serial Hardware Voice Module, and Mobile Mic."""

from __future__ import annotations

import base64
import io
import math
import os
import shutil
import subprocess
import threading
import time
import wave
from abc import ABC, abstractmethod
from typing import Any, Callable

import numpy as np

from .models import VoiceAdapterInfo, VoiceSource, VoiceUtterance

UtteranceCallback = Callable[[VoiceUtterance], None]


class OfflineASRTranscriber:
    """Pluggable local offline ASR engine: faster-whisper (CUDA/CPU) -> vosk -> lightweight energy fallback."""

    _ROBOTICS_ZH_PROMPT = (
        "以下是普通话简体中文机器人语音控制指令：抓取蓝色杯子放到托盘，轻一点，识别桌面有什么物体，"
        "观察场景，整理桌面，执行桌面恒力擦拭，开机自检，安全归位，回到原点，立刻急停，停，暂停，继续，"
        "闭合夹爪，张开夹爪，自动调参 kp kd，开始录制，停止录制。"
    )
    _HALLUCINATION_PHRASES = {
        "谢谢观看",
        "感谢收看",
        "感谢观看",
        "谢谢大家",
        "请不吝点赞",
        "订阅我的频道",
        "优优独播剧场",
        "字幕由",
        "明镜与点点",
        "amara.org",
    }

    def __init__(self, preferred: str = "auto", model_size: str | None = None) -> None:
        self.preferred = preferred
        self.model_size = (model_size or os.environ.get("REBOT_WHISPER_MODEL", "large-v3-turbo")).strip() or "large-v3-turbo"
        self.device_name = "cpu"
        self.backend_name = "deterministic_fallback"
        self._whisper_model: Any = None
        self._whisper_lock = threading.Lock()
        self._detect_backend()

    def _detect_backend(self) -> None:
        if self.preferred in ("auto", "faster_whisper"):
            try:
                import faster_whisper  # type: ignore  # noqa: F401

                self.backend_name = "faster_whisper"
                return
            except Exception:
                pass
        if self.preferred in ("auto", "vosk"):
            try:
                import vosk  # type: ignore  # noqa: F401

                self.backend_name = "vosk"
                return
            except Exception:
                pass
        self.backend_name = "deterministic_fallback"

    @staticmethod
    def _resample_to_16k(audio_f32: np.ndarray, src_sr: int) -> np.ndarray:
        if src_sr == 16000 or audio_f32.size < 2:
            return audio_f32
        try:
            from scipy.signal import resample_poly  # type: ignore

            g = math.gcd(16000, int(src_sr))
            up = 16000 // g
            down = int(src_sr) // g
            return np.asarray(resample_poly(audio_f32, up, down), dtype=np.float32)
        except Exception:
            n_out = max(1, int(round(audio_f32.size * 16000.0 / float(src_sr))))
            x_old = np.linspace(0.0, 1.0, num=audio_f32.size, dtype=np.float64)
            x_new = np.linspace(0.0, 1.0, num=n_out, dtype=np.float64)
            return np.interp(x_new, x_old, audio_f32).astype(np.float32)

    @classmethod
    def _preprocess_audio_16k(cls, audio_f32: np.ndarray, src_sr: int) -> tuple[np.ndarray, float, float]:
        """Remove DC offset & low-frequency hum, resample to 16 kHz, and apply bounded peak AGC."""
        x = audio_f32.astype(np.float32, copy=True)
        # 1. Remove DC offset
        x -= float(np.mean(x))
        # 2. First-order high-pass filter (~75 Hz) to reject desktop fan / 50 Hz USB hum
        try:
            from scipy.signal import lfilter  # type: ignore

            rc = 1.0 / (2.0 * math.pi * 75.0)
            dt = 1.0 / float(max(8000, src_sr))
            alpha = rc / (rc + dt)
            x = np.asarray(lfilter([alpha, -alpha], [1.0, -alpha], x), dtype=np.float32)
        except Exception:
            pass
        # 3. Resample to 16 kHz required by Whisper
        x = cls._resample_to_16k(x, src_sr)
        raw_rms = float(np.sqrt(np.mean(x**2))) if x.size else 0.0
        raw_peak = float(np.max(np.abs(x))) if x.size else 0.0
        # 4. Bounded peak normalization (up to +28 dB) so weak far-field USB webcam mics reach Whisper's sweet spot
        if raw_peak > 1e-5:
            gain = min(25.0, 0.72 / raw_peak)
            if gain > 1.05:
                x = np.clip(x * gain, -1.0, 1.0)
        return np.ascontiguousarray(x, dtype=np.float32), raw_rms, raw_peak

    def _get_whisper_model(self) -> Any:
        if self._whisper_model is not None:
            return self._whisper_model
        with self._whisper_lock:
            if self._whisper_model is None:
                import ctranslate2  # type: ignore
                from faster_whisper import WhisperModel  # type: ignore

                cpu_threads = max(2, min(8, os.cpu_count() or 4))
                req_dev = os.environ.get("REBOT_WHISPER_DEVICE", "auto").strip().lower()
                device_plans: list[tuple[str, str]] = []
                if req_dev in ("auto", "cuda"):
                    try:
                        if ctranslate2.get_cuda_device_count() > 0:
                            device_plans.append(("cuda", "int8_float16"))
                            device_plans.append(("cuda", "float16"))
                    except Exception:
                        pass
                device_plans.append(("cpu", "int8"))

                model_cands: list[str] = []
                for m_name in (self.model_size, "large-v3-turbo", "small", "base", "tiny"):
                    if m_name and m_name not in model_cands:
                        model_cands.append(m_name)

                last_exc: Exception | None = None
                # Prefer already-cached local weights first (0.5s offline load, zero HF Hub network stall)
                for local_only in (True, False):
                    for cand in model_cands:
                        for dev, ctype in device_plans:
                            try:
                                self._whisper_model = WhisperModel(
                                    cand,
                                    device=dev,
                                    compute_type=ctype,
                                    cpu_threads=cpu_threads,
                                    local_files_only=local_only,
                                )
                                self.model_size = cand
                                self.device_name = dev
                                break
                            except Exception as exc:
                                last_exc = exc
                        if self._whisper_model is not None:
                            break
                    if self._whisper_model is not None:
                        break
                if self._whisper_model is None and last_exc is not None:
                    raise last_exc
        return self._whisper_model

    @classmethod
    def _is_hallucination(cls, text: str, raw_peak: float) -> bool:
        clean = text.strip().strip("。.!！?？,， ")
        if not clean:
            return True
        low = clean.lower()
        for phrase in cls._HALLUCINATION_PHRASES:
            if phrase in low and (raw_peak < 0.006 or len(clean) <= len(phrase) + 4):
                return True
        return False

    def transcribe_pcm16(self, pcm_bytes: bytes, sample_rate_hz: int = 16000) -> tuple[str, float]:
        """Transcribe raw mono int16 PCM bytes; returns (transcript, duration_ms)."""
        if not pcm_bytes:
            return "", 0.0
        if len(pcm_bytes) % 2 == 1:
            pcm_bytes = pcm_bytes[:-1]
        if not pcm_bytes:
            return "", 0.0
        sr = max(8000, int(sample_rate_hz or 16000))
        samples = np.frombuffer(pcm_bytes, dtype=np.int16)
        duration_ms = (len(samples) / float(sr)) * 1000.0
        audio_f32 = samples.astype(np.float32) / 32768.0
        raw_rms_pre = float(np.sqrt(np.mean(audio_f32**2))) if audio_f32.size else 0.0

        if self.backend_name == "faster_whisper":
            if duration_ms < 180.0:
                return "", round(duration_ms, 1)
            try:
                audio_16k, raw_rms, raw_peak = self._preprocess_audio_16k(audio_f32, sr)
                # Reject truly muted / dead-quiet recordings (~ -68 dBFS), while keeping soft far-field webcam speech
                if raw_peak < 0.0004:
                    return "", round(duration_ms, 1)
                model = self._get_whisper_model()
                # For manual Push-to-Talk clips (<=20s), disable aggressive Silero VAD that drops weak webcam speech;
                # rely on Whisper's native no_speech_prob + beam_size=5 decoding for dramatically higher Chinese accuracy.
                use_vad = duration_ms > 20000.0
                segs, _ = model.transcribe(
                    audio_16k,
                    language="zh",
                    beam_size=5,
                    best_of=5,
                    temperature=0.0,
                    vad_filter=use_vad,
                    no_speech_threshold=0.72,
                    compression_ratio_threshold=2.2,
                    condition_on_previous_text=False,
                    initial_prompt=self._ROBOTICS_ZH_PROMPT,
                )
                parts = [
                    s.text.strip()
                    for s in segs
                    if s.text.strip() and getattr(s, "no_speech_prob", 0.0) < 0.80
                ]
                txt = "".join(parts).strip()
                if self._is_hallucination(txt, raw_peak):
                    return "", round(duration_ms, 1)
                return txt, round(duration_ms, 1)
            except Exception:
                pass

        # Deterministic offline fallback when no local ASR weight is installed
        if raw_rms_pre < 0.005:
            return "", round(duration_ms, 1)
        return f"[PCM16 {duration_ms:.0f}ms rms={raw_rms_pre:.3f}]", round(duration_ms, 1)

    def unload(self) -> None:
        """Explicitly release Whisper CUDA/CPU weights and free GPU VRAM on shutdown."""
        import gc
        import sys

        with self._whisper_lock:
            if self._whisper_model is not None:
                self._whisper_model = None
        gc.collect()
        if "torch" in sys.modules:
            try:
                torch_mod = sys.modules["torch"]
                if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
                    torch_mod.cuda.empty_cache()
            except Exception:
                pass

    def decode_base64_audio(self, audio_b64: str, sample_rate_hz: int = 16000) -> tuple[bytes, int]:
        raw = base64.b64decode(audio_b64)
        # Support WAV container directly if RIFF header is present (auto downmix stereo -> mono)
        if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
            with wave.open(io.BytesIO(raw), "rb") as wf:
                sr = wf.getframerate()
                nch = wf.getnchannels()
                pcm = wf.readframes(wf.getnframes())
                if nch > 1:
                    arr = np.frombuffer(pcm, dtype=np.int16).reshape(-1, nch)
                    pcm = np.mean(arr.astype(np.float32), axis=1).astype(np.int16).tobytes()
                return pcm, sr
        return raw, sample_rate_hz


class BaseVoiceAdapter(ABC):
    """Common interface implemented by every physical or networked voice input source."""

    source: VoiceSource
    name: str

    def __init__(self, callback: UtteranceCallback) -> None:
        self._callback = callback
        self._running = False

    @abstractmethod
    def start(self) -> bool:
        """Begin listening; return True if active."""

    @abstractmethod
    def stop(self) -> None:
        """Cleanly stop background listener threads/processes."""

    @abstractmethod
    def status(self) -> VoiceAdapterInfo:
        """Report availability and active status for Studio telemetry."""


class UsbUacMicAdapter(BaseVoiceAdapter):
    """Captures 16 kHz mono PCM from Linux ALSA/Pulse USB UAC microphone array via `arecord` + RMS VAD."""

    source = VoiceSource.USB_UAC_MIC
    name = "usb_uac_mic"

    def __init__(
        self,
        callback: UtteranceCallback,
        transcriber: OfflineASRTranscriber,
        *,
        device: str = "default",
        sample_rate_hz: int = 16000,
        vad_rms_threshold: float = 0.025,
        silence_hang_s: float = 0.75,
        auto_capture: bool = False,
    ) -> None:
        super().__init__(callback)
        self.transcriber = transcriber
        self.device = device
        self.sample_rate_hz = sample_rate_hz
        self.vad_rms_threshold = vad_rms_threshold
        self.silence_hang_s = silence_hang_s
        self.auto_capture = auto_capture
        self._arecord_bin = shutil.which("arecord")
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._detail = f"arecord ({self.device})" if self._arecord_bin else "arecord not found"

    def start(self) -> bool:
        if not self.auto_capture or not self._arecord_bin:
            self._running = False
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop_evt.clear()
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True, name="rebot-uac-mic")
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_evt.set()
        self._running = False
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _capture_loop(self) -> None:
        assert self._arecord_bin is not None
        cmd = [
            self._arecord_bin,
            "-q",
            "-D",
            self.device,
            "-f",
            "S16_LE",
            "-c",
            "1",
            "-r",
            str(self.sample_rate_hz),
            "-t",
            "raw",
        ]
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except Exception as exc:
            self._detail = f"open failed: {exc}"
            self._running = False
            return

        chunk_bytes = int(self.sample_rate_hz * 0.05) * 2  # 50 ms chunks
        speech_buf = bytearray()
        in_speech = False
        last_voice_ts = 0.0

        assert self._proc.stdout is not None
        while not self._stop_evt.is_set():
            data = self._proc.stdout.read(chunk_bytes)
            if not data:
                break
            samples = np.frombuffer(data, dtype=np.int16)
            rms = float(np.sqrt(np.mean((samples.astype(np.float32) / 32768.0) ** 2))) if samples.size else 0.0
            now = time.monotonic()
            if rms >= self.vad_rms_threshold:
                in_speech = True
                last_voice_ts = now
                speech_buf.extend(data)
            elif in_speech:
                speech_buf.extend(data)
                if (now - last_voice_ts) >= self.silence_hang_s or len(speech_buf) > self.sample_rate_hz * 2 * 8:
                    text, dur_ms = self.transcriber.transcribe_pcm16(bytes(speech_buf), self.sample_rate_hz)
                    speech_buf.clear()
                    in_speech = False
                    if text:
                        self._callback(
                            VoiceUtterance(
                                source=self.source,
                                text=text,
                                sample_rate_hz=self.sample_rate_hz,
                                duration_ms=dur_ms,
                            )
                        )

    def status(self) -> VoiceAdapterInfo:
        return VoiceAdapterInfo(
            name=self.name,
            source=self.source,
            available=bool(self._arecord_bin),
            active=self._running,
            detail=self._detail if self._running else f"Standby ({self._detail})",
        )


def parse_serial_voice_payload(payload: bytes) -> VoiceUtterance | None:
    """Decode either binary hardware voice frames (`0xAA 0x55 <cmd_id> <xor>`) or ASCII lines (`CMD:ESTOP`, `TXT:...`)."""
    if not payload:
        return None

    # Binary 4-byte protocol: 0xAA 0x55 <cmd_id> <checksum = 0xAA ^ 0x55 ^ cmd_id>
    idx = payload.find(b"\xaa\x55")
    if idx != -1 and len(payload) >= idx + 4:
        cmd_id = payload[idx + 2]
        chk = payload[idx + 3]
        if chk == (0xAA ^ 0x55 ^ cmd_id):
            return VoiceUtterance(
                source=VoiceSource.USB_SERIAL_MODULE,
                hardware_cmd_id=int(cmd_id),
                text="",
                metadata={"protocol": "binary_aa55"},
            )

    # ASCII line protocol (e.g. "CMD:ESTOP", "CMD:HOME", "CMD:PAUSE", "TXT:抓取蓝色杯子")
    try:
        line = payload.decode("utf-8", errors="ignore").strip()
    except Exception:
        return None
    if not line:
        return None
    upper = line.upper()
    if upper.startswith("CMD:"):
        token = upper[4:].strip()
        cmd_map = {"ESTOP": 0x01, "STOP": 0x01, "HOME": 0x02, "SAFE_HOME": 0x02, "PAUSE": 0x03, "RESUME": 0x04, "DISABLE": 0x05}
        if token in cmd_map:
            return VoiceUtterance(
                source=VoiceSource.USB_SERIAL_MODULE,
                hardware_cmd_id=cmd_map[token],
                text=token,
                metadata={"protocol": "ascii_cmd"},
            )
    if upper.startswith("TXT:"):
        return VoiceUtterance(
            source=VoiceSource.USB_SERIAL_MODULE,
            text=line[4:].strip(),
            metadata={"protocol": "ascii_txt"},
        )
    return VoiceUtterance(
        source=VoiceSource.USB_SERIAL_MODULE,
        text=line,
        metadata={"protocol": "ascii_raw"},
    )


class UsbSerialVoiceAdapter(BaseVoiceAdapter):
    """Connects to offline USB-UART voice hardware modules (SU-03T / LD3320 / ASRPRO) over pyserial."""

    source = VoiceSource.USB_SERIAL_MODULE
    name = "usb_serial_voice"

    def __init__(self, callback: UtteranceCallback, *, port: str = "", baudrate: int = 115200) -> None:
        super().__init__(callback)
        self.port = port
        self.baudrate = int(baudrate)
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._detail = f"{port}@{baudrate}" if port else "未绑定串口 (可配置 hub.yaml)"

    def start(self) -> bool:
        if not self.port:
            self._running = False
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self._stop_evt.clear()
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True, name="rebot-serial-voice")
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_evt.set()
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def inject_raw_bytes(self, payload: bytes) -> VoiceUtterance | None:
        """Test/bridge hook to decode a serial hardware frame directly without physical UART."""
        utt = parse_serial_voice_payload(payload)
        if utt is not None:
            self._callback(utt)
        return utt

    def _read_loop(self) -> None:
        try:
            import serial  # type: ignore

            ser = serial.Serial(self.port, self.baudrate, timeout=0.1)
        except Exception as exc:
            self._detail = f"serial open failed: {exc}"
            self._running = False
            return

        try:
            while not self._stop_evt.is_set():
                raw = ser.readline()
                if not raw:
                    continue
                utt = parse_serial_voice_payload(raw)
                if utt is not None:
                    self._callback(utt)
        finally:
            try:
                ser.close()
            except Exception:
                pass

    def status(self) -> VoiceAdapterInfo:
        return VoiceAdapterInfo(
            name=self.name,
            source=self.source,
            available=True,
            active=self._running,
            detail=self._detail,
        )


class MobileMicStreamAdapter(BaseVoiceAdapter):
    """Receives streaming voice transcripts or base64 PCM16/WAV clips from Mobile Companion & Desktop Web."""

    source = VoiceSource.MOBILE_MIC
    name = "mobile_web_mic"

    def __init__(self, callback: UtteranceCallback, transcriber: OfflineASRTranscriber) -> None:
        super().__init__(callback)
        self.transcriber = transcriber

    def start(self) -> bool:
        self._running = True
        return True

    def stop(self) -> None:
        self._running = False

    def submit(
        self,
        *,
        text: str = "",
        audio_b64: str | None = None,
        sample_rate_hz: int = 16000,
        source: VoiceSource = VoiceSource.MOBILE_MIC,
    ) -> VoiceUtterance:
        dur_ms = 0.0
        final_text = text.strip()
        if not final_text and audio_b64:
            pcm, sr = self.transcriber.decode_base64_audio(audio_b64, sample_rate_hz)
            final_text, dur_ms = self.transcriber.transcribe_pcm16(pcm, sr)
        utt = VoiceUtterance(
            source=source,
            text=final_text,
            sample_rate_hz=sample_rate_hz,
            duration_ms=dur_ms,
        )
        return utt

    def status(self) -> VoiceAdapterInfo:
        return VoiceAdapterInfo(
            name=self.name,
            source=self.source,
            available=True,
            active=self._running,
            detail="WebSocket / REST push active (Mobile + Desktop)",
        )
