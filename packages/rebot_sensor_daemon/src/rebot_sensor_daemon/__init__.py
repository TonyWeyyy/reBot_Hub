"""L1 zero-copy multi-camera and dual-finger SEN0705 tactile sensor SHM daemon."""

from .camera_discovery import DetectedUsbCamera, recommend_slot_assignments, resolve_orbbec_model, scan_usb_cameras
from .cameras import (
    BaseCameraDriver,
    CapturedFrame,
    Gemini2CameraDriver,
    Gemini305CameraDriver,
    MockCameraDriver,
    UVCCameraDriver,
    convert_raw_depth_to_meters,
    create_camera_driver,
)
from .daemon import ReBotSensorDaemon
from .tactile import (
    KNOWN_USB_TTL_ADAPTERS,
    BaseTactileDriver,
    MockTactileDriver,
    SEN0705TactileDriver,
    compute_tactile_features,
    discover_sen0705_ports,
    generate_tactile_udev_rules,
    identify_tactile_adapter,
    inspect_tactile_serial_ports,
)

__all__ = [
    "BaseCameraDriver",
    "BaseTactileDriver",
    "CapturedFrame",
    "DetectedUsbCamera",
    "Gemini2CameraDriver",
    "Gemini305CameraDriver",
    "KNOWN_USB_TTL_ADAPTERS",
    "MockCameraDriver",
    "MockTactileDriver",
    "ReBotSensorDaemon",
    "SEN0705TactileDriver",
    "UVCCameraDriver",
    "compute_tactile_features",
    "convert_raw_depth_to_meters",
    "create_camera_driver",
    "discover_sen0705_ports",
    "generate_tactile_udev_rules",
    "identify_tactile_adapter",
    "inspect_tactile_serial_ports",
    "recommend_slot_assignments",
    "resolve_orbbec_model",
    "scan_usb_cameras",
]
