"""ReBot Hub D11 unified dual-source voice package."""

from .adapters import (
    BaseVoiceAdapter,
    MobileMicStreamAdapter,
    OfflineASRTranscriber,
    UsbSerialVoiceAdapter,
    UsbUacMicAdapter,
    parse_serial_voice_payload,
)
from .models import (
    VoiceAdapterInfo,
    VoiceProcessResult,
    VoiceSafetyAction,
    VoiceSource,
    VoiceStatusSnapshot,
    VoiceUtterance,
)
from .safety_reflex import HARDWARE_CMD_MAP, SafetyKeywordInterceptor, SafetyMatch
from .service import ReBotVoiceService
from .tts import LocalTTSAnnouncer
from .yahboom_ci1302 import (
    YAHBOOM_BAUDRATE,
    YAHBOOM_USB_PID,
    YAHBOOM_USB_VID,
    YahboomCI1302Adapter,
    YahboomFrame,
    YahboomFrameParser,
    detect_yahboom_serial_port,
    encode_yahboom_broadcast_frame,
    encode_yahboom_command_frame,
    load_yahboom_voice_config,
)

__all__ = [
    "BaseVoiceAdapter",
    "HARDWARE_CMD_MAP",
    "LocalTTSAnnouncer",
    "MobileMicStreamAdapter",
    "OfflineASRTranscriber",
    "ReBotVoiceService",
    "SafetyKeywordInterceptor",
    "SafetyMatch",
    "UsbSerialVoiceAdapter",
    "UsbUacMicAdapter",
    "VoiceAdapterInfo",
    "VoiceProcessResult",
    "VoiceSafetyAction",
    "VoiceSource",
    "VoiceStatusSnapshot",
    "VoiceUtterance",
    "YAHBOOM_BAUDRATE",
    "YAHBOOM_USB_PID",
    "YAHBOOM_USB_VID",
    "YahboomCI1302Adapter",
    "YahboomFrame",
    "YahboomFrameParser",
    "detect_yahboom_serial_port",
    "encode_yahboom_broadcast_frame",
    "encode_yahboom_command_frame",
    "load_yahboom_voice_config",
    "parse_serial_voice_payload",
]
