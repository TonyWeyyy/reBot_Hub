"""First-class Orbbec Gemini 305 RGB-D driver (60 fps, HW D2C, dynamic depth_scale -> meters).

Distilled from ``rebot_CV_control/rebot_B601_rs_palm_follow_grasp/gemini305_camera.py``.
Supports 848x480@60fps / 1280x800@60fps, MJPG/RGB/BGR/YUYV/UYVY decoding, dynamic
``depth_frame.get_depth_scale()`` conversion to metric float32 ``depth_m``, low-latency
``latest_only`` queue draining, and 0.07~1.20 m close-range validity masking.
"""

from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np

from rebot_contracts import CameraConfig

from ..camera_discovery import resolve_orbbec_model, scan_usb_cameras
from .base import BaseCameraDriver, CaptureClock, CapturedFrame, convert_raw_depth_to_meters

try:
    from pyorbbecsdk import (
        AlignFilter,
        Config,
        Context,
        OBAlignMode,
        OBError,
        OBFormat,
        OBSensorType,
        OBStreamType,
        Pipeline,
    )
except ImportError:  # pragma: no cover
    AlignFilter = Config = Context = OBAlignMode = OBError = OBFormat = OBSensorType = OBStreamType = Pipeline = None


def _pick_best_color_profile(color_profiles, width: int, height: int, fps: int):
    for fmt in (OBFormat.MJPG, OBFormat.RGB, getattr(OBFormat, "YUYV", None)):
        if fmt is None:
            continue
        try:
            return color_profiles.get_video_stream_profile(width, height, fmt, fps)
        except OBError:
            continue
    all_p = [
        color_profiles.get_stream_profile_by_index(i).as_video_stream_profile()
        for i in range(color_profiles.get_count())
    ]
    req_aspect = float(width) / max(1.0, float(height))
    fmt_rank = {
        OBFormat.MJPG: 0,
        OBFormat.RGB: 1,
        getattr(OBFormat, "YUYV", None): 2,
    }

    def _score(p) -> tuple[int, float, int, int, int]:
        pw, ph, pfps = int(p.get_width()), int(p.get_height()), int(p.get_fps())
        aspect_diff = abs((float(pw) / max(1.0, float(ph))) - req_aspect)
        # Strongly avoid aspect-ratio distortion (e.g. stretching 4:3 into 16:9)
        aspect_bucket = 0 if aspect_diff < 0.08 else 1
        # Prefer highest fps <= requested fps (e.g. 30 fps when 60 fps is unsupported)
        fps_pen = (fps - pfps) if pfps <= fps else (pfps - fps + 100)
        # Prefer not severely upscaling from tiny streams
        size_pen = abs(pw - width) + abs(ph - height) + (400 if pw < width else 0)
        return (aspect_bucket, round(aspect_diff, 3), fps_pen, size_pen, fmt_rank.get(p.get_format(), 9))

    return min(all_p, key=_score)


def _decode_color_to_rgb(color_frame) -> np.ndarray | None:
    fmt = color_frame.get_format()
    raw = np.asanyarray(color_frame.get_data())
    h, w = color_frame.get_height(), color_frame.get_width()
    if fmt == OBFormat.MJPG:
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else None
    if fmt == OBFormat.RGB:
        return raw.reshape(h, w, 3).copy()
    if getattr(OBFormat, "BGR", None) is not None and fmt == OBFormat.BGR:
        return cv2.cvtColor(raw.reshape(h, w, 3), cv2.COLOR_BGR2RGB)
    if getattr(OBFormat, "YUYV", None) is not None and fmt == OBFormat.YUYV:
        return cv2.cvtColor(raw.reshape(h, w, 2), cv2.COLOR_YUV2RGB_YUYV)
    if getattr(OBFormat, "UYVY", None) is not None and fmt == OBFormat.UYVY:
        return cv2.cvtColor(raw.reshape(h, w, 2), cv2.COLOR_YUV2RGB_UYVY)
    return raw.reshape(h, w, 3).copy()


def _decode_color_to_rgb_resized(color_frame, target_w: int, target_h: int) -> tuple[np.ndarray | None, int, int]:
    """Decode color frame, resizing BGR before BGR->RGB conversion for MJPG streams."""
    fmt = color_frame.get_format()
    if fmt == OBFormat.MJPG:
        raw = np.asanyarray(color_frame.get_data())
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            return None, 0, 0
        src_h, src_w = bgr.shape[:2]
        if (src_h, src_w) != (target_h, target_w):
            bgr = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), src_w, src_h
    rgb = _decode_color_to_rgb(color_frame)
    if rgb is None:
        return None, 0, 0
    src_h, src_w = rgb.shape[:2]
    if (src_h, src_w) != (target_h, target_w):
        rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return rgb, src_w, src_h


class Gemini305CameraDriver(BaseCameraDriver):
    """Native Orbbec Gemini 305 driver outputting metric float32 depth_m."""

    def __init__(self, cfg: CameraConfig, align_to_color: bool = True, latest_only: bool = True) -> None:
        self.cfg = cfg
        self.align_to_color = bool(align_to_color)
        self.latest_only = bool(latest_only)
        self._pipeline = None
        self._align_filter = None
        self._src_color_w: int = int(cfg.width)
        self._src_color_h: int = int(cfg.height)
        self.fx = float(cfg.width) * 0.72
        self.fy = float(cfg.width) * 0.72
        self.cx = float(cfg.width) * 0.5
        self.cy = float(cfg.height) * 0.5
        self.depth_scale_m = 0.001
        self.palm_fast = False
        self.clock = CaptureClock()
        self._last_color_id = self._last_depth_id = None
        self.depth_new = False
        self._hw_info: dict[str, Any] = {}

    def hardware_info(self) -> dict[str, Any]:
        return dict(self._hw_info)

    def _populate_hardware_info(self) -> None:
        raw_name = ""
        vid_hex = ""
        pid_hex = ""
        serial = (self.cfg.serial or "").strip()
        usb_port = (self.cfg.usb_port or "").strip()
        device_path = (self.cfg.device or "").strip()
        try:
            if self._pipeline is not None:
                ob_dev = self._pipeline.get_device()
                if ob_dev is not None:
                    dev_info = ob_dev.get_device_info()
                    if dev_info is not None:
                        raw_name = str(dev_info.get_name() or "").strip()
                        vid_val = int(dev_info.get_vid())
                        pid_val = int(dev_info.get_pid())
                        if vid_val > 0:
                            vid_hex = f"{vid_val:04x}"
                        if pid_val > 0:
                            pid_hex = f"{pid_val:04x}"
                        ser = str(dev_info.get_serial_number() or "").strip()
                        if ser:
                            serial = ser
        except Exception:
            pass

        matched_usb = None
        if not pid_hex or not raw_name or not usb_port or not device_path:
            try:
                detected = scan_usb_cameras(probe_v4l2_caps=False)
                if serial:
                    matched_usb = next((c for c in detected if c.serial == serial), None)
                if matched_usb is None and usb_port:
                    matched_usb = next((c for c in detected if c.usb_port == usb_port), None)
                if matched_usb is None:
                    matched_usb = next((c for c in detected if c.vendor_id == "2bc5" and c.has_depth), None)
                if matched_usb is not None:
                    vid_hex = vid_hex or matched_usb.vendor_id
                    pid_hex = pid_hex or matched_usb.product_id
                    serial = serial or matched_usb.serial
                    usb_port = usb_port or matched_usb.usb_port
                    device_path = device_path or matched_usb.device
                    if not raw_name:
                        raw_name = matched_usb.product_name
            except Exception:
                pass

        model_name, rec_driver = resolve_orbbec_model(vid_hex or "2bc5", pid_hex, raw_name)
        if not pid_hex and raw_name and raw_name.lower() not in {"orbbec(r) gemini(tm)", "orbbec gemini", "gemini", "orbbec"}:
            model_name = raw_name
        self._hw_info = {
            "detected_model": model_name,
            "detected_driver": rec_driver,
            "vendor_id": vid_hex or "2bc5",
            "product_id": pid_hex,
            "serial": serial,
            "usb_port": usb_port,
            "device": device_path,
            "has_depth": True,
            "is_mock": False,
        }

    def open(self) -> None:
        if Pipeline is None:
            raise RuntimeError("pyorbbecsdk2 is not installed in this environment")
        self._align_filter = None
        dev = None
        if self.cfg.serial and Context is not None:
            try:
                ob_ctx = Context()
                dev_list = ob_ctx.query_devices()
                dev = dev_list.get_device_by_serial_number(self.cfg.serial)
            except Exception as exc:
                raise RuntimeError(f"Configured Orbbec serial unavailable: {self.cfg.serial}") from exc
            if dev is None:
                raise RuntimeError(f"Configured Orbbec serial unavailable: {self.cfg.serial}")
        self._pipeline = Pipeline(dev) if dev is not None else Pipeline()
        self.clock = CaptureClock()
        self._last_color_id = self._last_depth_id = None
        ob_cfg = Config()
        c_list = self._pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        c_prof = (c_list.get_video_stream_profile(1280, 720, OBFormat.MJPG, 60)
                  if self.palm_fast else _pick_best_color_profile(c_list, self.cfg.width, self.cfg.height, self.cfg.fps))
        self._src_color_w = int(c_prof.get_width())
        self._src_color_h = int(c_prof.get_height())
        ob_cfg.enable_stream(c_prof)

        d_prof = None
        hw_aligned = False
        if self.align_to_color:
            try:
                d2c = self._pipeline.get_d2c_depth_profile_list(c_prof, OBAlignMode.HW_MODE)
                d_list = [d2c.get_stream_profile_by_index(i) for i in range(d2c.get_count())]
                if self.palm_fast:
                    d_list = [p for p in d_list if (p.get_width(), p.get_height(), p.get_fps(),
                                                   p.get_format()) == (640, 400, 60, OBFormat.Y14)]
                if d_list:
                    same_fps = [p for p in d_list if p.get_fps() == c_prof.get_fps()]
                    pool = same_fps if same_fps else d_list
                    d_prof = min(
                        pool,
                        key=lambda p: abs(p.get_width() - c_prof.get_width()) + abs(p.get_height() - c_prof.get_height()),
                    )
                    ob_cfg.set_align_mode(OBAlignMode.HW_MODE)
                    hw_aligned = True
            except Exception:
                d_prof = None
        if d_prof is None:
            d_all = self._pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
            d_prof = (d_all.get_video_stream_profile(640, 400, OBFormat.Y14, 60)
                      if self.palm_fast else d_all.get_default_video_stream_profile())
            if self.align_to_color and not hw_aligned and AlignFilter is not None and OBStreamType is not None:
                try:
                    self._align_filter = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
                except Exception:
                    self._align_filter = None
        if self.palm_fast and not (hw_aligned or self._align_filter is not None):
            raise RuntimeError("高速模式缺少深度对齐")
        if self.align_to_color and not (hw_aligned or self._align_filter is not None):
            import logging
            logging.getLogger(__name__).warning(
                "Orbbec %s fell back to unaligned depth (alignment=none); 3D back-projection may be inaccurate",
                self.cfg.cam_id,
            )
        ob_cfg.enable_stream(d_prof)
        if self.align_to_color:
            try:
                self._pipeline.enable_frame_sync()
            except Exception:
                pass
        self._pipeline.start(ob_cfg)
        self._populate_hardware_info()
        self._hw_info.update(color_profile=[c_prof.get_width(), c_prof.get_height(), c_prof.get_fps()],
                             depth_profile=[d_prof.get_width(), d_prof.get_height(), d_prof.get_fps()],
                             alignment="hardware" if hw_aligned else "software" if self._align_filter else "none",
                             palm_fast=self.palm_fast)
        if (self._hw_info["detected_driver"] != self.cfg.driver
                or (self.cfg.serial and self._hw_info["serial"] != self.cfg.serial)):
            self.close()
            raise RuntimeError("Orbbec identity differs from the selected camera and mount")

        try:
            intr = self._pipeline.get_camera_param().rgb_intrinsic
            intr_w = int(getattr(intr, "width", 0) or self._src_color_w or self.cfg.width)
            intr_h = int(getattr(intr, "height", 0) or self._src_color_h or self.cfg.height)
            sx = float(self.cfg.width) / max(1.0, float(intr_w))
            sy = float(self.cfg.height) / max(1.0, float(intr_h))
            self.fx = float(intr.fx) * sx
            self.fy = float(intr.fy) * sy
            self.cx = float(intr.cx) * sx
            self.cy = float(intr.cy) * sy
            if not np.isfinite([self.fx, self.fy, self.cx, self.cy]).all() or min(self.fx, self.fy) <= 0:
                raise RuntimeError("无效相机内参")
        except Exception:
            if self.palm_fast or getattr(self, "_restoring", False):
                raise

    def read_frame(self) -> CapturedFrame | None:
        if self._pipeline is None:
            return None
        frames = self._pipeline.wait_for_frames(100)
        if frames is None:
            return None
        if self.latest_only:
            for _ in range(3):
                nxt = self._pipeline.wait_for_frames(0)
                if nxt is None:
                    break
                if nxt.get_color_frame() is not None and (not self.palm_fast or nxt.get_depth_frame() is not None):
                    frames = nxt
        arrival_ns = time.monotonic_ns()
        if self._align_filter is not None:
            try:
                aligned = self._align_filter.process(frames)
                if aligned is None:
                    return None
                frames = aligned.as_frame_set()
            except Exception:
                return None
        c_frame = frames.get_color_frame()
        d_frame = frames.get_depth_frame()
        if c_frame is None:
            return None
        color_id = (c_frame.get_index(), c_frame.get_timestamp())
        if color_id == self._last_color_id:
            return None
        cap_ns = self.clock.sample(color_id[1], arrival_ns)
        self._last_color_id = color_id
        self.depth_new = False
        if d_frame is not None:
            depth_id = (d_frame.get_index(), d_frame.get_timestamp())
            self.depth_new = depth_id != self._last_depth_id
            self._last_depth_id = depth_id
            if self.palm_fast and not self.depth_new:
                d_frame = None
        rgb, src_w, src_h = _decode_color_to_rgb_resized(c_frame, self.cfg.width, self.cfg.height)
        if rgb is None:
            return None
        if (src_h, src_w) != (self.cfg.height, self.cfg.width):
            if src_w != self._src_color_w or src_h != self._src_color_h:
                # Keep intrinsics scaled accurately if driver dynamically changed stream geometry
                sx = float(self._src_color_w) / max(1.0, float(src_w))
                sy = float(self._src_color_h) / max(1.0, float(src_h))
                self.fx *= sx
                self.fy *= sy
                self.cx *= sx
                self.cy *= sy
                self._src_color_w, self._src_color_h = src_w, src_h

        depth_m: np.ndarray | None = None
        if d_frame is not None:
            try:
                scale_mm = float(d_frame.get_depth_scale())
                if scale_mm > 0.0:
                    self.depth_scale_m = scale_mm * 1e-3
            except Exception:
                pass
            raw_d = np.frombuffer(d_frame.get_data(), dtype=np.uint16).reshape(
                d_frame.get_height(), d_frame.get_width()
            )
            scale = float(self.depth_scale_m)
            if scale > 0.0:
                raw_min = max(1, int(math.ceil(float(self.cfg.depth_valid_range_m[0]) / scale)))
                raw_max = int(math.floor(float(self.cfg.depth_valid_range_m[1]) / scale))
                masked = np.where((raw_d >= raw_min) & (raw_d <= raw_max), raw_d, np.uint16(0))
                if masked.shape != (self.cfg.height, self.cfg.width):
                    masked = cv2.resize(masked, (self.cfg.width, self.cfg.height), interpolation=cv2.INTER_NEAREST)
                depth_m = masked.astype(np.float32) * np.float32(scale)
            else:
                if raw_d.shape != (self.cfg.height, self.cfg.width):
                    raw_d = cv2.resize(raw_d, (self.cfg.width, self.cfg.height), interpolation=cv2.INTER_NEAREST)
                depth_m = convert_raw_depth_to_meters(
                    raw_d,
                    self.depth_scale_m,
                    valid_min_m=self.cfg.depth_valid_range_m[0],
                    valid_max_m=self.cfg.depth_valid_range_m[1],
                )
        return CapturedFrame(
            rgb=np.ascontiguousarray(rgb, dtype=np.uint8),
            depth_m=depth_m,
            fx=self.fx,
            fy=self.fy,
            cx=self.cx,
            cy=self.cy,
            monotonic_ns=cap_ns,
            depth_scale_m_per_unit=self.depth_scale_m,
        )

    def close(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass
            self._pipeline = None
