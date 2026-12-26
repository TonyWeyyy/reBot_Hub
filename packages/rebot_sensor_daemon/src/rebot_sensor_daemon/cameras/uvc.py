"""External UVC RGB camera driver (overhead / side / front view with reboot-proof USB resolution)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rebot_contracts import CameraConfig
from rebot_contracts.camera_binding import camera_intrinsics

from ..camera_discovery import scan_usb_cameras
from .base import BaseCameraDriver, CapturedFrame


def resolve_uvc_device_path(cfg: CameraConfig) -> str:
    """Resolve current Linux V4L2 node for a UVC camera resilient to reboot `/dev/video*` drift.

    Resolution priority:
    1. Exact USB serial match among non-RGBD cameras (`scan_usb_cameras()`).
    2. Exact physical USB port match (`cfg.usb_port`) among non-RGBD cameras.
    3. Persistent udev symlink (`/dev/cam_<mount_slot>`, e.g. `/dev/cam_front`, `/dev/cam_side`).
    4. Explicit `cfg.device` (refusing to hijack an Orbbec RGB-D video node).
    """
    detected = scan_usb_cameras()
    rgbd_nodes: set[str] = set()
    uvc_cams = []
    for c in detected:
        if c.has_depth:
            rgbd_nodes.add(c.device)
            rgbd_nodes.update(c.video_nodes)
        else:
            uvc_cams.append(c)

    want_serial = (cfg.serial or "").strip()
    want_port = (cfg.usb_port or "").strip()
    want_dev = (cfg.device or "").strip()

    # 1. Exact (serial, usb_port) match prevents twin UVC cameras with duplicate serials from colliding
    if want_serial and want_port:
        for c in uvc_cams:
            if c.serial.strip() == want_serial and c.usb_port.strip() == want_port:
                return c.device

    # 2. Explicit non-RGBD device node selected in current session matching serial (or no serial configured)
    if want_dev:
        for c in uvc_cams:
            if (c.device == want_dev or want_dev in c.video_nodes) and (not want_serial or c.serial.strip() == want_serial):
                return c.device

    # 3. Exact serial match among UVC cameras (handles reboot /dev/video* drift)
    if want_serial:
        for c in uvc_cams:
            if c.serial and c.serial.strip() == want_serial:
                return c.device

        if uvc_cams:
            raise RuntimeError(f"未找到序列号为 {want_serial} 的 USB 相机，请核对相机绑定")

    # 4. Exact physical USB port match
    if want_port:
        for c in uvc_cams:
            if c.usb_port and c.usb_port.strip() == want_port:
                return c.device

    slot = (cfg.mount_slot or "").strip().lower()
    if slot in ("front", "side", "overhead"):
        sym = Path(f"/dev/cam_{slot}")
        if sym.exists():
            resolved = str(sym.resolve())
            if resolved not in rgbd_nodes:
                return str(sym)

    src = (cfg.device or "").strip()
    if not src:
        raise RuntimeError(
            f"UVC camera '{cfg.cam_id}' has no explicit device path and no matching USB camera; refusing to open /dev/video0"
        )
    real_src = str(Path(src).resolve()) if os.path.exists(src) else src
    if real_src in rgbd_nodes or src in rgbd_nodes:
        raise RuntimeError(
            f"UVC camera '{cfg.cam_id}' points to {src}, which currently belongs to an RGB-D depth camera; "
            f"refusing to hijack RGB-D node"
        )
    return src


class UVCCameraDriver(BaseCameraDriver):
    def __init__(self, cfg: CameraConfig) -> None:
        self.cfg = cfg
        self._intrinsic_check = 0.
        self._cap = None
        self.resolved_device: str = ""
        self._hw_info: dict[str, Any] = {}

    def hardware_info(self) -> dict[str, Any]:
        return dict(self._hw_info)

    def _populate_hardware_info(self, src: str) -> None:
        real_src = str(Path(src).resolve()) if os.path.exists(src) else src
        matched = None
        try:
            detected = scan_usb_cameras(probe_v4l2_caps=False)
            want_serial = (self.cfg.serial or "").strip()
            want_port = (self.cfg.usb_port or "").strip()
            matched = next(
                (c for c in detected if c.device == real_src or real_src in c.video_nodes or c.device == src),
                None,
            )
            if matched is None and want_serial and want_port:
                matched = next(
                    (c for c in detected if not c.has_depth and c.serial.strip() == want_serial and c.usb_port.strip() == want_port),
                    None,
                )
            if matched is None and want_serial:
                matched = next((c for c in detected if not c.has_depth and c.serial.strip() == want_serial), None)
            if matched is None and want_port:
                matched = next((c for c in detected if not c.has_depth and c.usb_port.strip() == want_port), None)
        except Exception:
            matched = None
        model = (matched.product_name if matched and matched.product_name else self.cfg.product_name) or "USB UVC Camera"
        self._hw_info = {
            "detected_model": model,
            "detected_driver": matched.recommended_driver if matched else "uvc",
            "vendor_id": matched.vendor_id if matched else "",
            "product_id": matched.product_id if matched else "",
            "serial": (matched.serial if matched and matched.serial else self.cfg.serial),
            "usb_port": (matched.usb_port if matched and matched.usb_port else self.cfg.usb_port),
            "device": matched.device if matched else real_src,
            "has_depth": False,
            "is_mock": False,
        }

    def open(self) -> None:
        src = resolve_uvc_device_path(self.cfg)
        self.resolved_device = src
        self._cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = cv2.VideoCapture(src)
        if not self._cap.isOpened():
            self._cap = None
            raise RuntimeError(f"Failed to open UVC camera '{self.cfg.cam_id}': {src}")
        for prop_name, val in (("CAP_PROP_OPEN_TIMEOUT_MSEC", 1500), ("CAP_PROP_READ_TIMEOUT_MSEC", 1500)):
            prop_id = getattr(cv2, prop_name, None)
            if prop_id is not None:
                try:
                    self._cap.set(prop_id, val)
                except Exception:
                    pass
        # Set MJPG fourcc before resolution/fps to avoid USB2/USB3 uncompressed bandwidth starvation
        try:
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        except Exception:
            pass
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.cfg.fps)
        try:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        self._populate_hardware_info(src)
        if self.cfg.serial and self._hw_info.get("serial") != self.cfg.serial:
            self._cap.release()
            self._cap = None
            raise RuntimeError("相机序列号与绑定不符，请重新选择相机")

    def read_frame(self) -> CapturedFrame | None:
        if self._cap is None:
            return None
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != (self.cfg.height, self.cfg.width):
            raise RuntimeError(
                f"相机输出 {rgb.shape[1]}×{rgb.shape[0]}，与配置 {self.cfg.width}×{self.cfg.height} 不符。请先选择实际分辨率。"
            )
        if time.monotonic() >= self._intrinsic_check:
            self._intrinsic_check = time.monotonic() + 1.
            self._intrinsics = camera_intrinsics(self.cfg)
        K = self._intrinsics["camera_matrix"] if self._intrinsics else None
        return CapturedFrame(
            rgb=np.ascontiguousarray(rgb, dtype=np.uint8),
            depth_m=None,
            fx=K[0][0] if K else float(self.cfg.width) * 0.8,
            fy=K[1][1] if K else float(self.cfg.width) * 0.8,
            cx=K[0][2] if K else float(self.cfg.width) * 0.5,
            cy=K[1][2] if K else float(self.cfg.height) * 0.5,
            monotonic_ns=time.monotonic_ns(),
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
