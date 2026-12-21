"""Orbbec Gemini 2 / Gemini 336 driver sharing the unified metric depth_m contract."""

from __future__ import annotations

import time

from rebot_contracts import CameraConfig

from .orbbec_gemini305 import Gemini305CameraDriver


class Gemini2CameraDriver(Gemini305CameraDriver):
    """Orbbec Gemini 2 / 336 RGB-D driver (uses pyorbbecsdk2 HW D2C & metric depth_m)."""

    def __init__(self, cfg: CameraConfig, align_to_color: bool = True, latest_only: bool = True) -> None:
        super().__init__(cfg, align_to_color=align_to_color, latest_only=latest_only)
        self._restore_mode = None
        self._restoring = False
        self._restore_exposure: list[tuple[object, str, object]] = []
        self._exposure_device = None
        self._exposure_checked = False
        self._exposure_check_samples: list[float] = []
        self.fallback_reason = ""

    def open(self):
        super().open()
        # The SDK may flush depth packets with pre-switch timestamps on restart.
        self._settle_until = time.monotonic() + .10
        self._settle_pairs = 0

    def _apply_palm_exposure(self, device) -> None:
        """Disable auto-exposure FPS drop and cap max exposure <= 12 ms for 60 fps palm mode."""
        self._restore_exposure = []
        self._exposure_device = None
        self._exposure_checked = False
        self._exposure_check_samples = []
        if device is None or not callable(getattr(device, "is_property_supported", None)):
            return
        try:
            from pyorbbecsdk import OBPropertyID, OBPermissionType
        except Exception:
            return
        rw_perm = getattr(OBPermissionType, "PERMISSION_READ_WRITE", None)

        def _supported(prop_id) -> bool:
            try:
                if rw_perm is not None:
                    return bool(device.is_property_supported(prop_id, rw_perm))
                return bool(device.is_property_supported(prop_id))
            except TypeError:
                try:
                    return bool(device.is_property_supported(prop_id))
                except Exception:
                    return False
            except Exception:
                return False

        prio_id = getattr(OBPropertyID, "OB_PROP_COLOR_AUTO_EXPOSURE_PRIORITY_INT", None)
        if prio_id is not None and _supported(prio_id):
            try:
                old_prio = int(device.get_int_property(prio_id))
                if old_prio != 0:
                    device.set_int_property(prio_id, 0)
                    self._restore_exposure.append((prio_id, "int", old_prio))
            except Exception:
                pass

        ae_id = getattr(OBPropertyID, "OB_PROP_COLOR_AUTO_EXPOSURE_BOOL", None)
        if ae_id is not None and _supported(ae_id):
            try:
                old_ae = bool(device.get_bool_property(ae_id))
                if not old_ae:
                    device.set_bool_property(ae_id, True)
                    self._restore_exposure.append((ae_id, "bool", old_ae))
            except Exception:
                pass

        max_exp_id = getattr(OBPropertyID, "OB_PROP_COLOR_AE_MAX_EXPOSURE_INT", None)
        max_exp_applied = False
        exp_meta: dict[str, object] = {"mode": "default"}
        if max_exp_id is not None and _supported(max_exp_id):
            try:
                old_max = int(device.get_int_property(max_exp_id))
                rng = device.get_int_property_range(max_exp_id)
                rng_min = int(rng.min)
                rng_max = int(rng.max)
                cap = 12000 if rng_max >= 10000 else (120 if rng_max >= 500 else rng_max)
                cap = max(rng_min, min(rng_max, cap))
                max_exp_applied = True
                if old_max > cap:
                    device.set_int_property(max_exp_id, cap)
                    self._restore_exposure.append((max_exp_id, "int_max_exp", old_max))
                exp_meta = {"mode": "ae_max_cap", "cap": cap, "prev": old_max}
            except Exception:
                pass

        if not max_exp_applied:
            exp_id = getattr(OBPropertyID, "OB_PROP_COLOR_EXPOSURE_INT", None)
            if ae_id is not None and exp_id is not None and _supported(ae_id) and _supported(exp_id):
                try:
                    old_ae = bool(device.get_bool_property(ae_id))
                    old_exp = int(device.get_int_property(exp_id))
                    rng = device.get_int_property_range(exp_id)
                    rng_min = int(rng.min)
                    rng_max = int(rng.max)
                    target_exp = 8000 if rng_max >= 10000 else (80 if rng_max >= 500 else 8)
                    target_exp = max(rng_min, min(rng_max, target_exp))
                    device.set_bool_property(ae_id, False)
                    device.set_int_property(exp_id, target_exp)
                    self._restore_exposure.append((exp_id, "int_manual_exp", old_exp))
                    self._restore_exposure.append((ae_id, "bool_manual_fallback", old_ae))
                    exp_meta = {"mode": "manual_fallback", "target": target_exp, "prev": old_exp}
                except Exception:
                    pass

        self._hw_info["palm_exposure"] = exp_meta
        if self._restore_exposure:
            self._exposure_device = device

    def _restore_palm_exposure(self, *, only_max_exp: bool = False) -> None:
        device = self._exposure_device
        if not self._restore_exposure or device is None:
            if not only_max_exp:
                self._restore_exposure = []
                self._exposure_device = None
            return
        remaining: list[tuple[object, str, object]] = []
        for prop_id, kind, old_val in self._restore_exposure:
            if only_max_exp and kind not in ("int_max_exp", "int_manual_exp", "bool_manual_fallback"):
                remaining.append((prop_id, kind, old_val))
                continue
            try:
                if kind in ("bool", "bool_manual_fallback"):
                    device.set_bool_property(prop_id, bool(old_val))
                else:
                    device.set_int_property(prop_id, int(old_val))
            except Exception:
                pass
        self._restore_exposure = remaining
        if not remaining:
            self._exposure_device = None

    def read_frame(self):
        previous = self._last_color_id, self._last_depth_id
        frame = super().read_frame()
        if self._settle_pairs >= 3:
            if self.palm_fast and not self._exposure_checked and frame is not None:
                self._exposure_check_samples.append(float(frame.rgb[::8, ::8].mean()))
                if len(self._exposure_check_samples) >= 5:
                    avg_bri = sum(self._exposure_check_samples) / len(self._exposure_check_samples)
                    if avg_bri < 25.0:
                        self._restore_palm_exposure(only_max_exp=True)
                    self._exposure_checked = True
            return frame
        if frame is None or not self.depth_new or frame.depth_m is None:
            self._settle_pairs = 0
            return None
        current = self._last_color_id, self._last_depth_id
        advancing = all(old and new and new[1] > old[1] for old, new in zip(previous, current))
        self._settle_pairs = self._settle_pairs + 1 if advancing else 0
        if self._settle_pairs < 3 or time.monotonic() < self._settle_until:
            self._settle_pairs = min(2, self._settle_pairs)
            return None
        return frame

    def _stop_and_restore(self):
        try:
            self._restore_palm_exposure()
            super().close()
            if self._restore_mode:
                device, previous = self._restore_mode
                device.set_depth_work_mode(previous)
                if device.get_depth_work_mode().name != previous.name:
                    raise RuntimeError("深度工作模式未恢复")
                self._restore_mode = None
        finally:
            self.palm_fast = False

    def set_palm_mode(self, active):
        """Called only by the capture thread. Never change other cameras or the saved profile."""
        if active and not self.palm_fast:
            try:
                if self.cfg.driver != "orbbec_gemini2":
                    raise RuntimeError("此型号保持原相机配置")
                if not self.cfg.serial or self.hardware_info().get("serial") != self.cfg.serial:
                    raise RuntimeError("未绑定相机序列号")
                if self._pipeline is None:
                    self.open()
                if self._pipeline is None:
                    raise RuntimeError("相机管道未就绪")
                device = self._pipeline.get_device()
                previous = device.get_depth_work_mode()
                modes = device.get_depth_work_mode_list()
                target = next((m for m in (modes.get_depth_work_mode_by_index(i)
                              for i in range(modes.get_count())) if m.name == "Binned Sparse Default"), None)
                if target is None:
                    raise RuntimeError("设备未提供 Binned Sparse Default")
                super().close()
                self._restore_mode = (device, previous)
                if previous.name != target.name:
                    device.set_depth_work_mode(target)
                if device.get_depth_work_mode().name != target.name:
                    raise RuntimeError("高速工作模式切换失败")
                self.palm_fast = True
                self.open()
                try:
                    live_dev = self._pipeline.get_device() if self._pipeline is not None else device
                except Exception:
                    live_dev = device
                self._apply_palm_exposure(live_dev)
                self.fallback_reason = ""
                return
            except Exception as exc:
                self.fallback_reason = str(exc)
                if self._restore_mode is None and self._pipeline is not None:
                    return
        if self._restore_mode or self.palm_fast or self._pipeline is None or self._restoring:
            self._restoring = True
            try:
                self._stop_and_restore()
                self.open()
            finally:
                self._restoring = False
        if not active:
            self.fallback_reason = ""

    def close(self):
        self._stop_and_restore()
