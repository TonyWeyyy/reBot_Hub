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
        self.fallback_reason = ""

    def open(self):
        super().open()
        # The SDK may flush depth packets with pre-switch timestamps on restart.
        self._settle_until = time.monotonic() + .10
        self._settle_pairs = 0

    def read_frame(self):
        previous = self._last_color_id, self._last_depth_id
        frame = super().read_frame()
        if self._settle_pairs >= 3:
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
