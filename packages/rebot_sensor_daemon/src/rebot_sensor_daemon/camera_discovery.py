"""Automatic Linux USB / V4L2 / Depth camera hardware discovery & role recommendation."""

from __future__ import annotations

import fcntl
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Linux V4L2 VIDIOC_QUERYCAP ioctl constants (struct v4l2_capability = 104 bytes)
_VIDIOC_QUERYCAP = 0x80685600
_V4L2_CAP_VIDEO_CAPTURE = 0x00000001
_V4L2_CAP_DEVICE_CAPS = 0x80000000

_ORBBEC_VENDOR = "2bc5"
_REALSENSE_VENDOR = "8086"

# Authoritative Orbbec USB PID -> (canonical model name, recommended driver) from 99-obsensor-libusb.rules
_ORBBEC_PID_TO_MODEL: dict[str, tuple[str, str]] = {
    # Gemini 2 family
    "0670": ("Orbbec Gemini 2", "orbbec_gemini2"),
    "0671": ("Orbbec Gemini 2 XL", "orbbec_gemini2"),
    "0673": ("Orbbec Gemini 2 L", "orbbec_gemini2"),
    "0674": ("Orbbec Gemini 2 I", "orbbec_gemini2"),
    "0675": ("Orbbec Gemini 2 VL", "orbbec_gemini2"),
    "0808": ("Orbbec Gemini 215", "orbbec_gemini2"),
    "0809": ("Orbbec Gemini 210", "orbbec_gemini2"),
    "0660": ("Orbbec Astra 2", "orbbec_gemini2"),
    "0669": ("Orbbec Femto Mega", "orbbec_gemini2"),
    "066b": ("Orbbec Femto Bolt", "orbbec_gemini2"),
    # Gemini 305 family
    "0840": ("Orbbec Gemini 305", "orbbec_gemini305"),
    "0841": ("Orbbec Gemini 305", "orbbec_gemini305"),
    "0842": ("Orbbec Gemini 305g", "orbbec_gemini305"),
    "0843": ("Orbbec Gemini 301g", "orbbec_gemini305"),
    "0845": ("Orbbec Gemini 309g", "orbbec_gemini305"),
    # Gemini 33x / 34x family
    "0800": ("Orbbec Gemini 335", "orbbec_gemini336"),
    "0801": ("Orbbec Gemini 330", "orbbec_gemini336"),
    "0802": ("Orbbec Gemini dm330", "orbbec_gemini336"),
    "0803": ("Orbbec Gemini 336", "orbbec_gemini336"),
    "0804": ("Orbbec Gemini 335L", "orbbec_gemini336"),
    "0805": ("Orbbec Gemini 330L", "orbbec_gemini336"),
    "0806": ("Orbbec Gemini dm330L", "orbbec_gemini336"),
    "0807": ("Orbbec Gemini 336L", "orbbec_gemini336"),
    "080b": ("Orbbec Gemini 335Lg", "orbbec_gemini336"),
    "080d": ("Orbbec Gemini 336Lg", "orbbec_gemini336"),
    "080e": ("Orbbec Gemini 335Le", "orbbec_gemini336"),
    "0810": ("Orbbec Gemini 336Le", "orbbec_gemini336"),
    "0812": ("Orbbec Gemini 345", "orbbec_gemini336"),
    "0813": ("Orbbec Gemini 345Lg", "orbbec_gemini336"),
    "0818": ("Orbbec Gemini 338", "orbbec_gemini336"),
    "081a": ("Orbbec Gemini 338Lg", "orbbec_gemini336"),
    "081b": ("Orbbec Gemini 338Le", "orbbec_gemini336"),
    "081c": ("Orbbec Gemini 338L", "orbbec_gemini336"),
    "081d": ("Orbbec Gemini 331L", "orbbec_gemini336"),
}

_GENERIC_ORBBEC_NAMES = {
    "orbbec(r) gemini(tm)",
    "orbbec gemini",
    "gemini",
    "orbbec",
}


@dataclass
class DetectedUsbCamera:
    hardware_id: str
    device: str
    video_nodes: list[str] = field(default_factory=list)
    product_name: str = ""
    manufacturer: str = ""
    vendor_id: str = ""
    product_id: str = ""
    serial: str = ""
    usb_port: str = ""
    kind: str = "uvc"  # rgbd | uvc
    has_depth: bool = False
    recommended_driver: str = "uvc"
    display_label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "hardware_id": self.hardware_id,
            "device": self.device,
            "video_nodes": list(self.video_nodes),
            "product_name": self.product_name,
            "manufacturer": self.manufacturer,
            "vendor_id": self.vendor_id,
            "product_id": self.product_id,
            "serial": self.serial,
            "usb_port": self.usb_port,
            "kind": self.kind,
            "has_depth": self.has_depth,
            "recommended_driver": self.recommended_driver,
            "display_label": self.display_label,
        }


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return ""


def _is_v4l2_video_capture(dev_path: str) -> bool | None:
    """Return True if V4L2 device supports VIDEO_CAPTURE, False if metadata-only, None if unreadable."""
    if not os.path.exists(dev_path):
        return None
    fd = -1
    try:
        fd = os.open(dev_path, os.O_RDONLY | os.O_NONBLOCK)
        buf = bytearray(104)
        fcntl.ioctl(fd, _VIDIOC_QUERYCAP, buf, True)
        # struct v4l2_capability: driver[16], card[32], bus_info[32], version(u32), capabilities(u32), device_caps(u32), reserved[3]
        capabilities, device_caps = struct.unpack_from("<II", buf, 84)
        effective = device_caps if (capabilities & _V4L2_CAP_DEVICE_CAPS) else capabilities
        return bool(effective & _V4L2_CAP_VIDEO_CAPTURE)
    except OSError:
        return None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def _find_usb_parent(device_dir: Path) -> Path | None:
    cur = device_dir
    for _ in range(5):
        if (cur / "idVendor").is_file() and (cur / "idProduct").is_file():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def resolve_orbbec_model(vendor_id: str, product_id: str, raw_product_name: str = "") -> tuple[str, str]:
    """Resolve canonical Orbbec camera model name and recommended driver from USB PID / product name."""
    vid = (vendor_id or "").strip().lower()
    pid = (product_id or "").strip().lower()
    raw = (raw_product_name or "").strip()
    cleaned = re.sub(r"\((?:R|TM|C)\)", "", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if pid in _ORBBEC_PID_TO_MODEL:
        return _ORBBEC_PID_TO_MODEL[pid]

    low = cleaned.lower()
    if "305" in low or "301" in low or "309" in low:
        return (cleaned if cleaned and low not in _GENERIC_ORBBEC_NAMES else "Orbbec Gemini 305", "orbbec_gemini305")
    if any(tok in low for tok in ("336", "335", "330", "331", "338", "345")):
        return (cleaned if cleaned and low not in _GENERIC_ORBBEC_NAMES else "Orbbec Gemini 33x", "orbbec_gemini336")
    if "gemini 2" in low or "gemini2" in low or "215" in low or "210" in low or "astra 2" in low or "femto" in low:
        return (cleaned if cleaned and low not in _GENERIC_ORBBEC_NAMES else "Orbbec Gemini 2", "orbbec_gemini2")
    if vid == _ORBBEC_VENDOR or "orbbec" in low or "gemini" in low:
        fallback_name = cleaned if cleaned and raw.lower() not in _GENERIC_ORBBEC_NAMES and low not in _GENERIC_ORBBEC_NAMES else "Orbbec RGB-D"
        return (fallback_name, "orbbec_gemini2")
    return (cleaned or raw, "uvc")


def _classify_camera(vendor_id: str, product_id: str, product_name: str) -> tuple[str, bool, str]:
    vid = vendor_id.lower()
    pid = product_id.lower()
    pname = product_name.lower()
    if vid == _ORBBEC_VENDOR or "orbbec" in pname or "gemini" in pname:
        _, rec_driver = resolve_orbbec_model(vid, pid, product_name)
        return ("rgbd", True, rec_driver)
    if vid == _REALSENSE_VENDOR:
        if "d435i" in pname or pid == "0b3a":
            return ("rgbd", True, "realsense_d435i")
        if "d405" in pname or pid == "0b5b":
            return ("rgbd", True, "realsense_d405")
    return ("uvc", False, "uvc")


def _short_serial(serial: str) -> str:
    s = serial.strip()
    if len(s) <= 12:
        return s
    return f"{s[:8]}…{s[-4:]}"


def _video_sort_key(path: Path) -> tuple[int, str]:
    m = re.match(r"video(\d+)$", path.name)
    return (int(m.group(1)) if m else 9999, path.name)


def scan_usb_cameras(
    *,
    sysfs_root: str | Path = "/sys/class/video4linux",
    probe_v4l2_caps: bool = True,
) -> list[DetectedUsbCamera]:
    """Scan connected physical USB/V4L2 cameras, collapsing multi-stream & skipping metadata nodes."""
    root = Path(sysfs_root)
    if not root.is_dir():
        return []

    grouped: dict[str, DetectedUsbCamera] = {}
    ordered_keys: list[str] = []

    for entry in sorted(root.glob("video*"), key=_video_sort_key):
        dev_name = entry.name
        dev_path = f"/dev/{dev_name}"

        # Skip V4L2 metadata companion nodes (index=1 on Linux uvcvideo)
        idx_raw = _read_text(entry / "index")
        if idx_raw.isdigit() and int(idx_raw) != 0:
            continue

        if probe_v4l2_caps and str(root) == "/sys/class/video4linux":
            is_cap = _is_v4l2_video_capture(dev_path)
            if is_cap is False:
                continue

        v4l_name = _read_text(entry / "name")
        dev_link = entry / "device"
        resolved_dev = dev_link.resolve() if dev_link.exists() else None
        usb_parent = _find_usb_parent(resolved_dev) if resolved_dev is not None else None

        vendor_id = _read_text(usb_parent / "idVendor").lower() if usb_parent else ""
        product_id = _read_text(usb_parent / "idProduct").lower() if usb_parent else ""
        product_name = _read_text(usb_parent / "product") if usb_parent else ""
        manufacturer = _read_text(usb_parent / "manufacturer") if usb_parent else ""
        serial = _read_text(usb_parent / "serial") if usb_parent else ""
        usb_port = usb_parent.name if usb_parent else ""

        if not product_name:
            product_name = v4l_name.split(":")[0].strip() if v4l_name else dev_name

        kind, has_depth, rec_driver = _classify_camera(vendor_id, product_id, product_name)
        if vendor_id == _ORBBEC_VENDOR or "orbbec" in product_name.lower() or "gemini" in product_name.lower():
            product_name, rec_driver = resolve_orbbec_model(vendor_id, product_id, product_name)

        # Group multi-stream physical USB cameras by physical USB port first (e.g. Orbbec video0/2/4 on 4-2),
        # so twin UVC cameras with identical or empty factory serials on different ports never collapse together.
        if usb_parent is not None:
            group_key = f"usb:{vendor_id}:{product_id}:{usb_port or serial}"
        else:
            group_key = f"v4l2:{dev_path}"

        if group_key in grouped:
            if dev_path not in grouped[group_key].video_nodes:
                grouped[group_key].video_nodes.append(dev_path)
            continue

        tag = "RGB-D" if has_depth else "UVC"
        parts = [dev_path]
        if usb_port:
            parts.append(f"USB {usb_port}")
        if serial:
            parts.append(f"SN:{_short_serial(serial)}")
        elif vendor_id and product_id:
            parts.append(f"{vendor_id}:{product_id}")
        display_label = f"{product_name} [{tag} · {' · '.join(parts)}]"

        cam = DetectedUsbCamera(
            hardware_id=group_key,
            device=dev_path,
            video_nodes=[dev_path],
            product_name=product_name,
            manufacturer=manufacturer,
            vendor_id=vendor_id,
            product_id=product_id,
            serial=serial,
            usb_port=usb_port,
            kind=kind,
            has_depth=has_depth,
            recommended_driver=rec_driver,
            display_label=display_label,
        )
        grouped[group_key] = cam
        ordered_keys.append(group_key)

    return [grouped[k] for k in ordered_keys]


def recommend_slot_assignments(detected: list[DetectedUsbCamera]) -> dict[str, str]:
    """Recommend wrist / front / side hardware_id bindings (RGB-D prioritized for wrist)."""
    assignments: dict[str, str] = {"wrist": "mock", "front": "none", "side": "none"}
    if not detected:
        return assignments

    remaining = list(detected)
    # 1. Wrist slot prefers RGB-D camera (e.g. Orbbec Gemini 305 / RealSense)
    rgbd_first = next((c for c in remaining if c.has_depth), None)
    wrist_cam = rgbd_first or remaining[0]
    assignments["wrist"] = wrist_cam.hardware_id
    remaining = [c for c in remaining if c.hardware_id != wrist_cam.hardware_id]

    if remaining:
        assignments["front"] = remaining[0].hardware_id
        remaining = remaining[1:]
    if remaining:
        assignments["side"] = remaining[0].hardware_id
    return assignments
