"""Native zero-resize, zero-full-frame-conversion Orbbec camera driver for dedicated palm tracking.

Strictly matches the original standalone project's acquisition fidelity:
  - Orbbec Gemini 2: switches depth work mode to ``Binned Sparse Default`` for 60 fps
    (restoring the previous mode on exit), native ``1280x720@60 MJPG`` color +
    ``640x400@60`` HW D2C depth, depth valid range ``[0.15, 1.50] m``.
  - Orbbec Gemini 305: native ``848x480@60 MJPG`` color + matching-fps HW D2C depth,
    depth valid range ``[0.07, 1.20] m``.
  - Zero software resize, zero BGR->RGB->BGR round-trips, zero full-frame float32 depth
    conversion (returns raw ``uint16`` depth array so callers sample only the palm patch).
  - Exact brightness-verified manual exposure loop (``100/10/1 us/unit`` fallback to AE).
"""

from __future__ import annotations

import logging
import time
from typing import Any

import cv2
import numpy as np

try:
    from pyorbbecsdk import (
        Config,
        Context,
        OBAlignMode,
        OBError,
        OBFormat,
        OBPermissionType,
        OBPropertyID,
        OBSensorType,
        Pipeline,
    )
except ImportError:  # pragma: no cover
    Config = Context = OBAlignMode = OBError = OBFormat = OBPermissionType = OBPropertyID = OBSensorType = Pipeline = None

_logger = logging.getLogger(__name__)


def _decode_color_bgr(color_frame: Any) -> np.ndarray | None:
    """Decode an Orbbec ColorFrame directly to uint8 BGR with zero software resize."""
    fmt = color_frame.get_format()
    raw = np.asanyarray(color_frame.get_data())
    h, w = int(color_frame.get_height()), int(color_frame.get_width())

    if fmt == OBFormat.MJPG:
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if fmt == OBFormat.RGB:
        return cv2.cvtColor(raw.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
    bgr_fmt = getattr(OBFormat, "BGR", None)
    if bgr_fmt is not None and fmt == bgr_fmt:
        return raw.reshape(h, w, 3).copy()
    yuyv_fmt = getattr(OBFormat, "YUYV", None)
    if yuyv_fmt is not None and fmt == yuyv_fmt:
        return cv2.cvtColor(raw.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUYV)
    uyvy_fmt = getattr(OBFormat, "UYVY", None)
    if uyvy_fmt is not None and fmt == uyvy_fmt:
        return cv2.cvtColor(raw.reshape(h, w, 2), cv2.COLOR_YUV2BGR_UYVY)
    return cv2.cvtColor(raw.reshape(h, w, 3), cv2.COLOR_RGB2BGR)


def _iter_profiles(profile_list: Any) -> list[Any]:
    count = int(profile_list.get_count())
    out = []
    for i in range(count):
        p = profile_list.get_stream_profile_by_index(i)
        out.append(p.as_video_stream_profile() if hasattr(p, "as_video_stream_profile") else p)
    return out


def _pick_color_profile(color_profiles: Any, width: int, height: int, fps: int, *, is_gemini2: bool) -> Any:
    """Pick native color stream profile (60fps MJPG prioritized, never software-resized)."""
    req_w, req_h = (1280, 720) if is_gemini2 and fps > 30 else (int(width), int(height))
    for fmt in (OBFormat.MJPG, OBFormat.RGB, getattr(OBFormat, "YUYV", None)):
        if fmt is None:
            continue
        try:
            return color_profiles.get_video_stream_profile(req_w, req_h, fmt, int(fps))
        except Exception:
            continue

    supported_fmts = {OBFormat.MJPG, OBFormat.RGB}
    for extra in ("BGR", "YUYV", "UYVY"):
        val = getattr(OBFormat, extra, None)
        if val is not None:
            supported_fmts.add(val)

    all_profiles = _iter_profiles(color_profiles)
    exact_fps = [p for p in all_profiles if int(p.get_fps()) == int(fps) and p.get_format() in supported_fmts]
    if exact_fps:
        def _rank(p: Any) -> tuple[int, int, int]:
            fmt_prio = 0 if p.get_format() == OBFormat.MJPG else (1 if p.get_format() == OBFormat.RGB else 2)
            too_small = 1 if int(p.get_width()) < 480 else 0
            area = int(p.get_width()) * int(p.get_height())
            return (too_small, fmt_prio, area)
        return min(exact_fps, key=_rank)

    usable = [p for p in all_profiles if p.get_format() in supported_fmts]
    if usable:
        max_fps = max(int(p.get_fps()) for p in usable)
        best_fps = [p for p in usable if int(p.get_fps()) == max_fps]
        return min(
            best_fps,
            key=lambda p: (0 if p.get_format() == OBFormat.MJPG else 1, int(p.get_width()) * int(p.get_height())),
        )
    return color_profiles.get_default_video_stream_profile()


def _pick_depth_profile(
    pipeline: Any,
    color_profile: Any,
    target_w: int,
    target_h: int,
    target_fps: int,
    *,
    align_to_color: bool,
    is_gemini2: bool,
) -> tuple[Any, bool]:
    """Select HW D2C compatible depth profile, returning ``(depth_profile, hw_aligned)``."""
    if align_to_color:
        try:
            d2c_profiles = pipeline.get_d2c_depth_profile_list(color_profile, OBAlignMode.HW_MODE)
            d2c_list = _iter_profiles(d2c_profiles)
            if d2c_list:
                same_fps = [p for p in d2c_list if int(p.get_fps()) == int(target_fps)]
                pool = same_fps if same_fps else d2c_list
                if is_gemini2 and int(target_fps) > 30:
                    y14_fmt = getattr(OBFormat, "Y14", None)
                    pref = [
                        p for p in pool
                        if int(p.get_width()) == 640 and int(p.get_height()) == 400
                        and (y14_fmt is None or p.get_format() == y14_fmt)
                    ]
                    if pref:
                        return pref[0], True
                best = max(
                    pool,
                    key=lambda p: (
                        int(p.get_fps()),
                        -abs(int(p.get_width()) - int(target_w)) - abs(int(p.get_height()) - int(target_h)),
                    ),
                )
                return best, True
        except Exception:
            pass

    depth_profiles = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    for fmt in (getattr(OBFormat, "Y16", None), getattr(OBFormat, "Y14", None)):
        if fmt is None:
            continue
        try:
            return depth_profiles.get_video_stream_profile(int(target_w), int(target_h), fmt, int(target_fps)), False
        except Exception:
            continue
    all_d = _iter_profiles(depth_profiles)
    usable = [p for p in all_d if p.get_format() in (getattr(OBFormat, "Y16", None), getattr(OBFormat, "Y14", None))]
    if usable:
        same_fps = [p for p in usable if int(p.get_fps()) == int(target_fps)]
        pool = same_fps if same_fps else usable
        return max(pool, key=lambda p: (int(p.get_fps()), -abs(int(p.get_width()) - int(target_w)))), False
    return depth_profiles.get_default_video_stream_profile(), False


def _mode_name(mode: Any) -> str:
    if hasattr(mode, "name") and isinstance(mode.name, str):
        return mode.name
    if hasattr(mode, "get_name") and callable(mode.get_name):
        return str(mode.get_name())
    return str(mode)


def _is_prop_supported(device: Any, prop_id: Any) -> bool:
    checker = getattr(device, "is_property_supported", None)
    if not callable(checker):
        return True
    rw_perm = getattr(OBPermissionType, "PERMISSION_READ_WRITE", None)
    try:
        if rw_perm is not None:
            return bool(checker(prop_id, rw_perm))
        return bool(checker(prop_id))
    except TypeError:
        try:
            return bool(checker(prop_id))
        except Exception:
            return False
    except Exception:
        return False


class NativeOrbbecPalmCamera:
    """Direct Orbbec SDK v2 capture matching original palm_follow_v14 performance and image fidelity."""

    def __init__(
        self,
        *,
        driver_hint: str = "orbbec_gemini2",
        serial: str = "",
        width: int = 848,
        height: int = 480,
        fps: int = 60,
        align_to_color: bool = True,
        color_exposure_ms: float = 6.0,
        force_zero_distortion: bool = True,
        open_retries: int = 4,
        open_retry_delay_s: float = 0.25,
    ) -> None:
        if Pipeline is None:
            raise RuntimeError("pyorbbecsdk2 is not installed in this environment")

        self.driver_hint = str(driver_hint or "orbbec_gemini2").strip().lower()
        self.serial = str(serial or "").strip()
        self.force_zero_distortion = bool(force_zero_distortion)
        self.align_to_color = bool(align_to_color)
        self.pipeline: Any = None
        self._restore_depth_mode: tuple[Any, Any] | None = None
        self._restore_props: list[tuple[Any, str, Any]] = []
        self._exposure_device: Any = None
        self.exposure_mode: str = "auto"
        self.is_gemini2: bool = "gemini2" in self.driver_hint
        self.depth_min_m: float = 0.15 if self.is_gemini2 else 0.07
        self.depth_max_m: float = 1.50 if self.is_gemini2 else 1.20
        self.depth_scale: float | None = None
        self.dropped_frames: int = 0
        self.hw_aligned: bool = False
        self._last_color_id: tuple[Any, Any] | None = None
        self._last_depth_id: tuple[Any, Any] | None = None
        self.depth_new: bool = False

        last_exc: Exception | None = None
        attempts = max(1, int(open_retries))
        for attempt in range(attempts):
            try:
                self._open_once(width=int(width), height=int(height), fps=int(fps), color_exposure_ms=float(color_exposure_ms))
                return
            except Exception as exc:
                last_exc = exc
                self.stop()
                if attempt + 1 < attempts:
                    time.sleep(max(0.0, float(open_retry_delay_s)))
        assert last_exc is not None
        raise last_exc

    def _open_once(self, *, width: int, height: int, fps: int, color_exposure_ms: float) -> None:
        dev = None
        if self.serial and Context is not None:
            ob_ctx = Context()
            dev_list = ob_ctx.query_devices()
            dev = dev_list.get_device_by_serial_number(self.serial)
            if dev is None:
                raise RuntimeError(f"Orbbec device serial not found: {self.serial}")

        self.pipeline = Pipeline(dev) if dev is not None else Pipeline()
        config = Config()

        device = None
        dev_name = ""
        try:
            device = self.pipeline.get_device()
            info = device.get_device_info()
            if info is not None and hasattr(info, "get_name"):
                dev_name = str(info.get_name() or "")
        except Exception:
            device = dev

        name_l = dev_name.lower()
        if "gemini 305" in name_l or "gemini305" in name_l:
            self.is_gemini2 = False
        elif "gemini 2" in name_l or "gemini2" in name_l:
            self.is_gemini2 = True
        self.depth_min_m = 0.15 if self.is_gemini2 else 0.07
        self.depth_max_m = 1.50 if self.is_gemini2 else 1.20

        # Gemini 2 requires switching to "Binned Sparse Default" BEFORE profile enumeration for 60 fps.
        if self.is_gemini2 and fps > 30 and device is not None:
            try:
                prev_mode = device.get_depth_work_mode()
                mode_list = device.get_depth_work_mode_list()
                bs_mode = None
                for i in range(int(mode_list.get_count())):
                    m = mode_list.get_depth_work_mode_by_index(i)
                    m_name = _mode_name(m)
                    if "Binned" in m_name and "Sparse" in m_name:
                        bs_mode = m
                        break
                if bs_mode is not None:
                    self._restore_depth_mode = (device, prev_mode)
                    if _mode_name(prev_mode) != _mode_name(bs_mode):
                        device.set_depth_work_mode(bs_mode)
                        cur_name = _mode_name(device.get_depth_work_mode())
                        if "Binned" not in cur_name or "Sparse" not in cur_name:
                            raise RuntimeError(f"Failed to enter Binned Sparse Default (got {cur_name})")
                else:
                    _logger.warning("Gemini 2 did not report Binned Sparse Default; falling back to device default fps")
            except Exception:
                # Re-raise only if mode switch explicitly failed after saving restore target
                if self._restore_depth_mode is not None:
                    raise

        color_profiles = self.pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        color_profile = _pick_color_profile(color_profiles, width, height, fps, is_gemini2=self.is_gemini2)
        config.enable_stream(color_profile)
        self.width = int(color_profile.get_width())
        self.height = int(color_profile.get_height())
        self.fps = int(color_profile.get_fps())

        depth_profile, hw_aligned = _pick_depth_profile(
            self.pipeline,
            color_profile,
            self.width,
            self.height,
            self.fps,
            align_to_color=self.align_to_color,
            is_gemini2=self.is_gemini2,
        )
        config.enable_stream(depth_profile)
        self.depth_width = int(depth_profile.get_width())
        self.depth_height = int(depth_profile.get_height())
        self.depth_fps = int(depth_profile.get_fps())
        self.hw_aligned = bool(hw_aligned)

        if self.align_to_color:
            try:
                config.set_align_mode(OBAlignMode.HW_MODE)
                self.hw_aligned = True
            except Exception:
                try:
                    config.set_align_mode(OBAlignMode.SW_MODE)
                    self.hw_aligned = False
                except Exception:
                    pass
            try:
                self.pipeline.enable_frame_sync()
            except Exception:
                pass

        self.pipeline.start(config)

        camera_param = self.pipeline.get_camera_param()
        intr = camera_param.rgb_intrinsic
        self.fx = float(intr.fx)
        self.fy = float(intr.fy)
        self.cx = float(intr.cx)
        self.cy = float(intr.cy)
        self.camera_matrix = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        if self.force_zero_distortion:
            self.dist_coeffs = np.zeros(5, dtype=np.float32)
        else:
            d = camera_param.rgb_distortion
            self.dist_coeffs = np.array([d.k1, d.k2, d.p1, d.p2, d.k3], dtype=np.float32)

        self.camera_resolution = f"{self.width}x{self.height}@{self.fps}"

        # Warm up auto-exposure / white balance / HW D2C frame sync
        for _ in range(20):
            self.pipeline.wait_for_frames(100)

        if color_exposure_ms > 0.0:
            self._apply_manual_exposure(color_exposure_ms)

    def _apply_manual_exposure(self, color_exposure_ms: float) -> None:
        if OBPropertyID is None or self.pipeline is None:
            self.exposure_mode = "auto"
            return
        try:
            device = self.pipeline.get_device()
        except Exception:
            self.exposure_mode = "auto"
            return

        self._restore_props = []
        self._exposure_device = device

        prio_id = getattr(OBPropertyID, "OB_PROP_COLOR_AUTO_EXPOSURE_PRIORITY_INT", None)
        if prio_id is not None and _is_prop_supported(device, prio_id):
            try:
                old_prio = int(device.get_int_property(prio_id))
                if old_prio != 0:
                    device.set_int_property(prio_id, 0)
                    self._restore_props.append((prio_id, "int", old_prio))
            except Exception:
                pass

        ae_id = getattr(OBPropertyID, "OB_PROP_COLOR_AUTO_EXPOSURE_BOOL", None)
        exp_id = getattr(OBPropertyID, "OB_PROP_COLOR_EXPOSURE_INT", None)
        if ae_id is None or exp_id is None or not _is_prop_supported(device, ae_id) or not _is_prop_supported(device, exp_id):
            self.exposure_mode = "auto_unsupported"
            return

        try:
            old_ae = bool(device.get_bool_property(ae_id))
            old_exp = int(device.get_int_property(exp_id))
            self._restore_props.append((exp_id, "int", old_exp))
            self._restore_props.append((ae_id, "bool", old_ae))

            def _grab_brightness(discard: int = 6, take: int = 2) -> float:
                vals: list[float] = []
                for i in range(discard + take):
                    c, _, _, _ = self.get_frames(latest_only=True)
                    if c is not None and i >= discard:
                        vals.append(float(c.mean()))
                return float(max(vals)) if vals else 0.0

            auto_brightness = _grab_brightness(discard=6, take=2)
            if auto_brightness < 10.0:
                auto_brightness = 80.0

            device.set_bool_property(ae_id, False)
            threshold = max(25.0, 0.25 * auto_brightness)
            for us_per_unit in (100, 10, 1):
                units = max(1, int(round(color_exposure_ms * 1000.0 / us_per_unit)))
                device.set_int_property(exp_id, units)
                bri = _grab_brightness(discard=5, take=2)
                if bri >= threshold:
                    self.exposure_mode = f"manual_{color_exposure_ms:.1f}ms({units}u)"
                    return

            # All three register scales produced too dark an image -> restore AE
            device.set_bool_property(ae_id, True)
            self.exposure_mode = "auto_fallback"
        except Exception as exc:
            _logger.warning("Manual exposure calibration failed (%s); keeping AE", exc)
            try:
                device.set_bool_property(ae_id, True)
            except Exception:
                pass
            self.exposure_mode = "auto_error"

    def get_frames(self, latest_only: bool = True) -> tuple[np.ndarray | None, np.ndarray | None, float | None, float]:
        """Return ``(color_bgr, depth_raw_uint16, depth_scale_m_per_unit, cap_mono_s)``."""
        if self.pipeline is None:
            return None, None, None, time.monotonic()

        frames = self.pipeline.wait_for_frames(100)
        if frames is None:
            return None, None, None, time.monotonic()

        if latest_only:
            while True:
                nxt = self.pipeline.wait_for_frames(0)
                if nxt is None:
                    break
                if nxt.get_color_frame() is not None and nxt.get_depth_frame() is not None:
                    frames = nxt
                    self.dropped_frames += 1

        cap_mono_s = time.monotonic()
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if color_frame is None or depth_frame is None:
            return None, None, None, cap_mono_s

        try:
            c_id = (color_frame.get_index(), color_frame.get_timestamp())
            if c_id == self._last_color_id:
                return None, None, None, cap_mono_s
            self._last_color_id = c_id
        except Exception:
            pass

        try:
            d_id = (depth_frame.get_index(), depth_frame.get_timestamp())
            self.depth_new = d_id != self._last_depth_id
            self._last_depth_id = d_id
        except Exception:
            self.depth_new = True

        color_bgr = _decode_color_bgr(color_frame)
        if color_bgr is None:
            return None, None, None, cap_mono_s

        dh, dw = int(depth_frame.get_height()), int(depth_frame.get_width())
        depth_raw = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape(dh, dw)

        if self.depth_scale is None:
            scale_mm = float(depth_frame.get_depth_scale())
            if scale_mm > 0.0:
                self.depth_scale = scale_mm / 1000.0
            else:
                self.depth_scale = 0.001

        return color_bgr, depth_raw, self.depth_scale, cap_mono_s

    def stop(self) -> None:
        """Restore exposure properties, stop pipeline, and restore previous Gemini 2 depth work mode."""
        if self._exposure_device is not None and self._restore_props:
            for prop_id, kind, old_val in self._restore_props:
                try:
                    if kind == "bool":
                        self._exposure_device.set_bool_property(prop_id, bool(old_val))
                    else:
                        self._exposure_device.set_int_property(prop_id, int(old_val))
                except Exception:
                    pass
        self._restore_props = []
        self._exposure_device = None

        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                pass
            self.pipeline = None

        if self._restore_depth_mode is not None:
            device, prev_mode = self._restore_depth_mode
            self._restore_depth_mode = None
            try:
                device.set_depth_work_mode(prev_mode)
            except Exception:
                pass
