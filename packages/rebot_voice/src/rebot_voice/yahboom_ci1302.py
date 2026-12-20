"""Native driver for Yahboom AI Voice Interaction Integrated Module (YB-MAE01-V1.0 · CI1302 + STC8H).

Hardware specification (https://www.yahboom.com/study/Voice-ASR-TTS):
- Chipset: Chipintelli CI1302 (offline DNN ASR + onboard speaker TTS) + STC8H UART/I2C bridge.
- USB-UART bridge: VID 1a86, PID 7522, 115200 8N1 (udev symlink `/dev/myspeech`).
- Slide switch: right position (STC8 normal UART/I2C mode), NOT left position `1` (CI1302 flash mode).
- 5-byte binary frame (no checksum):
    ASR command (Module -> PC):   AA 55 00 <ID> FB  (also tolerates AA FF 00 <ID> FB)
    Status / Wake (Module -> PC): AA 55 <01..0A> <DATA> FB
    Passive TTS (PC -> Module):   AA 55 FF <ID> FB  (e.g. 0x67 = "初始化完成")
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from rebot_contracts import get_hub_root

from .adapters import BaseVoiceAdapter, UtteranceCallback
from .models import VoiceAdapterInfo, VoiceSafetyAction, VoiceSource, VoiceUtterance

YAHBOOM_USB_VID = 0x1A86
YAHBOOM_USB_PID = 0x7522
YAHBOOM_BAUDRATE = 115200
YAHBOOM_END_BYTE = 0xFB


@dataclass(frozen=True)
class YahboomFrame:
    header: tuple[int, int]
    func: int
    data_id: int
    raw: bytes

    @property
    def is_asr_command(self) -> bool:
        return self.func == 0x00

    @property
    def is_status(self) -> bool:
        return 0x01 <= self.func <= 0x0A

    @property
    def hex_str(self) -> str:
        return " ".join(f"{b:02X}" for b in self.raw)


def encode_yahboom_broadcast_frame(broadcast_id: int, *, header2: int = 0x55) -> bytes:
    """Build the 5-byte passive TTS broadcast frame: `AA 55 FF <ID> FB`."""
    return bytes([0xAA, header2 & 0xFF, 0xFF, int(broadcast_id) & 0xFF, YAHBOOM_END_BYTE])


def encode_yahboom_command_frame(cmd_id: int, *, header2: int = 0x55) -> bytes:
    """Build a 5-byte ASR command frame (`AA 55 00 <ID> FB`) for unit testing & loopback."""
    return bytes([0xAA, header2 & 0xFF, 0x00, int(cmd_id) & 0xFF, YAHBOOM_END_BYTE])


class YahboomFrameParser:
    """Stateful 5-byte UART stream parser tolerating chunked reads, noise bytes, and AA 55 / AA FF headers."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, data: bytes) -> list[YahboomFrame]:
        if not data:
            return []
        self._buf.extend(data)
        frames: list[YahboomFrame] = []

        while len(self._buf) >= 5:
            # Synchronize to 0xAA header byte
            idx = self._buf.find(b"\xaa")
            if idx == -1:
                self._buf.clear()
                break
            if idx > 0:
                del self._buf[:idx]
            if len(self._buf) < 5:
                break

            b0, b1, b2, b3, b4 = self._buf[0], self._buf[1], self._buf[2], self._buf[3], self._buf[4]
            if b0 == 0xAA and b1 in (0x55, 0xFF) and b4 == YAHBOOM_END_BYTE:
                raw = bytes(self._buf[:5])
                del self._buf[:5]
                frames.append(YahboomFrame(header=(b0, b1), func=b2, data_id=b3, raw=raw))
            else:
                # False 0xAA inside noise; advance 1 byte and resync
                del self._buf[:1]

        # Bound buffer against unbounded garbage
        if len(self._buf) > 256:
            del self._buf[:-4]
        return frames


def load_yahboom_voice_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or (get_hub_root() / "configs" / "voice_yahboom.yaml")
    if cfg_path.is_file():
        return yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return {}


def detect_yahboom_serial_port(preferred_symlink: str = "/dev/myspeech") -> str | None:
    """Auto-discover plugged-in Yahboom CI1302 USB-UART module (`/dev/myspeech` or VID 1a86:7522)."""
    if preferred_symlink and Path(preferred_symlink).exists():
        return preferred_symlink
    try:
        from serial.tools import list_ports  # type: ignore

        for p in list_ports.comports():
            if p.vid == YAHBOOM_USB_VID and p.pid == YAHBOOM_USB_PID:
                return str(p.device)
    except Exception:
        pass
    return None


class YahboomCI1302Adapter(BaseVoiceAdapter):
    """Bidirectional UART driver for Yahboom YB-MAE01-V1.0 (CI1302 + STC8H): offline ASR + onboard speaker TTS."""

    source = VoiceSource.USB_SERIAL_MODULE
    name = "yahboom_ci1302"

    def __init__(
        self,
        callback: UtteranceCallback,
        *,
        port: str = "",
        baudrate: int = YAHBOOM_BAUDRATE,
        config_path: Path | None = None,
    ) -> None:
        super().__init__(callback)
        self.cfg = load_yahboom_voice_config(config_path)
        hw = self.cfg.get("hardware", {})
        self.preferred_symlink = str(hw.get("preferred_symlink", "/dev/myspeech"))
        self.wake_timeout_s = float(hw.get("wake_timeout_s", 20.0))
        self.baudrate = int(baudrate or hw.get("baudrate", YAHBOOM_BAUDRATE))
        self.configured_port = port.strip()
        self.active_port: str | None = None

        raw_cmd_map = self.cfg.get("command_map", {}) or {}
        self.command_map: dict[int, dict[str, Any]] = {int(k): dict(v) for k, v in raw_cmd_map.items()}
        raw_status = self.cfg.get("status_frames", {}) or {}
        self.status_map: dict[int, str] = {int(k): str(v) for k, v in raw_status.items()}
        self.broadcast_map: dict[str, dict[str, Any]] = dict(self.cfg.get("broadcast_map", {}) or {})

        self._parser = YahboomFrameParser()
        self._ser: Any = None
        self._ser_lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._awake: bool = False
        self._last_wake_ts: float = 0.0
        self._last_cmd_hex: str = ""
        self._last_cmd_label: str = ""
        self._rx_bytes_total: int = 0
        self._last_raw_rx_hex: str = ""
        self._detail: str = "未检测到 Yahboom CI1302 (1a86:7522 / /dev/myspeech)"

    def resolve_port(self) -> str | None:
        if self.configured_port and Path(self.configured_port).exists():
            return self.configured_port
        return detect_yahboom_serial_port(self.preferred_symlink)

    def start(self) -> bool:
        port = self.resolve_port()
        if not port:
            self._running = False
            self.active_port = None
            self._detail = "待接入 (插入 Type-C 且开关拨右端 STC8 档即自动识别 1a86:7522)"
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        self.active_port = port
        self._stop_evt.clear()
        self._running = True
        self._detail = f"{port} @ {self.baudrate} 8N1 (CI1302+STC8H)"
        self._thread = threading.Thread(target=self._read_loop, daemon=True, name="rebot-yahboom-ci1302")
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_evt.set()
        self._running = False
        with self._ser_lock:
            if self._ser is not None:
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def frame_to_utterance(self, frame: YahboomFrame) -> VoiceUtterance | None:
        """Convert a parsed 5-byte Yahboom CI1302 frame into a normalized VoiceUtterance."""
        self._last_cmd_hex = frame.hex_str
        if frame.is_status:
            label = self.status_map.get(frame.func, f"status_0x{frame.func:02X}")
            self._last_cmd_label = label
            if frame.func == 0x03:
                self._awake = True
                self._last_wake_ts = time.time()
            elif frame.func == 0x02:
                self._awake = False
            return None

        if not frame.is_asr_command:
            return None

        # Any recognized ASR command confirms the module is currently awake and refreshes the 20s window
        self._awake = True
        self._last_wake_ts = time.time()

        entry = self.command_map.get(frame.data_id)
        if entry is None:
            self._last_cmd_label = f"CMD_0x{frame.data_id:02X}"
            return VoiceUtterance(
                source=self.source,
                text=f"语音指令 0x{frame.data_id:02X}",
                metadata={"protocol": "yahboom_ci1302", "cmd_id": frame.data_id, "raw_hex": frame.hex_str},
            )

        label = str(entry.get("label", f"0x{frame.data_id:02X}"))
        self._last_cmd_label = label
        safety_str = str(entry.get("safety_action", "")).strip().lower()
        hw_cmd_id: int | None = None
        safety_to_hw = {
            VoiceSafetyAction.ESTOP.value: 0x01,
            VoiceSafetyAction.SAFE_HOME.value: 0x02,
            VoiceSafetyAction.PAUSE.value: 0x03,
            VoiceSafetyAction.RESUME.value: 0x04,
            VoiceSafetyAction.DISABLE.value: 0x05,
        }
        if safety_str in safety_to_hw:
            hw_cmd_id = safety_to_hw[safety_str]

        return VoiceUtterance(
            source=self.source,
            text=str(entry.get("agent_text") or label),
            hardware_cmd_id=hw_cmd_id,
            metadata={
                "protocol": "yahboom_ci1302",
                "cmd_id": frame.data_id,
                "label": label,
                "raw_hex": frame.hex_str,
                "plugin": entry.get("plugin"),
                "params": entry.get("params", {}),
            },
        )

    def feed_bytes(self, payload: bytes) -> list[VoiceUtterance]:
        """Feed raw serial bytes (live or test injection), dispatch callbacks, and return parsed utterances."""
        frames = self._parser.feed(payload)
        utterances: list[VoiceUtterance] = []
        for fr in frames:
            utt = self.frame_to_utterance(fr)
            if utt is not None:
                utterances.append(utt)
        return utterances

    def send_broadcast(self, broadcast_id_or_name: int | str) -> dict[str, Any]:
        """Trigger onboard Yahboom speaker passive broadcast (`AA 55 FF <ID> FB`)."""
        text_label = ""
        if isinstance(broadcast_id_or_name, str):
            key = broadcast_id_or_name.strip()
            if key in self.broadcast_map:
                bid = int(self.broadcast_map[key]["id"])
                text_label = str(self.broadcast_map[key].get("text", key))
            else:
                bid = int(key, 0)
                text_label = f"0x{bid:02X}"
        else:
            bid = int(broadcast_id_or_name)
            for info in self.broadcast_map.values():
                if int(info["id"]) == bid:
                    text_label = str(info.get("text", ""))
                    break

        frame = encode_yahboom_broadcast_frame(bid)
        sent_hw = False
        with self._ser_lock:
            if self._ser is not None and getattr(self._ser, "is_open", False):
                try:
                    self._ser.write(frame)
                    self._ser.flush()
                    sent_hw = True
                except Exception:
                    sent_hw = False

        return {
            "ok": True,
            "broadcast_id": bid,
            "broadcast_hex": f"0x{bid:02X}",
            "text": text_label,
            "frame_hex": " ".join(f"{b:02X}" for b in frame),
            "sent_to_hardware": sent_hw,
            "port": self.active_port or "",
        }

    def _read_loop(self) -> None:
        while not self._stop_evt.is_set():
            port = self.resolve_port()
            if not port:
                self._running = False
                self.active_port = None
                self._detail = "待接入 (插入 Type-C 且开关拨右端 STC8 档即自动识别 1a86:7522)"
                self._stop_evt.wait(timeout=3.0)
                continue

            self.active_port = port
            try:
                import serial  # type: ignore

                ser = serial.Serial(port, self.baudrate, timeout=0.05)
            except PermissionError:
                self._detail = (
                    f"串口无权限 ({port})：请运行 bash scripts/install_yahboom_voice_udev.sh "
                    f"或将当前用户加入 dialout 组（3s 后重试）"
                )
                self._running = False
                self._stop_evt.wait(timeout=3.0)
                continue
            except Exception as exc:
                self._detail = f"串口打开失败 ({port}): {exc}，3s 后重试"
                self._running = False
                self._stop_evt.wait(timeout=3.0)
                continue

            self._running = True
            self._detail = f"{port} @ {self.baudrate} 8N1 (CI1302+STC8H)"
            with self._ser_lock:
                self._ser = ser

            # Announce "初始化完成" (0x67) on onboard speaker once connected
            try:
                ser.write(encode_yahboom_broadcast_frame(0x67))
                ser.flush()
            except Exception:
                pass

            try:
                while not self._stop_evt.is_set():
                    chunk = ser.read(32)
                    if not chunk:
                        continue
                    self._rx_bytes_total += len(chunk)
                    self._last_raw_rx_hex = " ".join(f"{b:02X}" for b in chunk[-12:])
                    for utt in self.feed_bytes(chunk):
                        self._callback(utt)
            except Exception as exc:
                self._detail = f"串口读取中断 ({port}): {exc}，尝试重连..."
            finally:
                self._running = False
                with self._ser_lock:
                    try:
                        ser.close()
                    except Exception:
                        pass
                    self._ser = None
            if not self._stop_evt.is_set():
                self._stop_evt.wait(timeout=2.0)

    def wake_state(self) -> dict[str, Any]:
        remaining = 0.0
        awake = False
        if self._awake and self._last_wake_ts > 0.0:
            elapsed = time.time() - self._last_wake_ts
            if elapsed < self.wake_timeout_s:
                awake = True
                remaining = round(max(0.0, self.wake_timeout_s - elapsed), 1)
            else:
                self._awake = False
        return {
            "awake": awake,
            "remaining_s": remaining,
            "last_label": self._last_cmd_label,
            "last_hex": self._last_cmd_hex,
        }

    def status(self) -> VoiceAdapterInfo:
        port = self.active_port or self.resolve_port()
        extra = f" | 最近: {self._last_cmd_label} ({self._last_cmd_hex})" if self._last_cmd_hex else ""
        if not extra and self._rx_bytes_total > 0:
            extra = f" | RX={self._rx_bytes_total}B ({self._last_raw_rx_hex})"
        if self._running and port:
            detail = f"{port} @ {self.baudrate} 8N1 (CI1302+STC8H)"
        elif port and not (os.access(port, os.R_OK) and os.access(port, os.W_OK)):
            detail = (
                f"串口无权限 ({port})：请运行 bash scripts/install_yahboom_voice_udev.sh "
                f"（或 sudo usermod -aG dialout $USER 后重新登录）"
            )
        else:
            detail = self._detail
        return VoiceAdapterInfo(
            name=self.name,
            source=self.source,
            available=bool(port),
            active=self._running,
            detail=detail + extra,
        )
