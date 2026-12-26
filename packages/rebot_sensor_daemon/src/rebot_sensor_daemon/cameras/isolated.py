"""Bound native SDK calls without letting a stuck USB open hold the gateway."""
import multiprocessing as mp
import time

import numpy as np

from . import create_camera_driver
from .base import BaseCameraDriver, CapturedFrame


def _planes(cfg, buf):
    shape = (cfg.height, cfg.width)
    count = cfg.width * cfg.height
    depth = np.frombuffer(buf, np.float32, count=count).reshape(shape)
    rgb = np.frombuffer(buf, np.uint8, offset=count*4).reshape(*shape, 3)
    return rgb, depth


def _capture(cfg, pipe, buf):
    driver = create_camera_driver(cfg)
    rgb, depth = _planes(cfg, buf)
    try:
        driver.open()
        pipe.send((True, driver.hardware_info()))
        while True:
            op = pipe.recv()
            if op == "close":
                break
            if op == "read":
                f = driver.read_frame()
                data = None
                if f is not None:
                    rgb[:] = f.rgb
                    if f.depth_m is not None:
                        depth[:] = f.depth_m
                    data = (f.depth_m is not None, f.fx, f.fy, f.cx, f.cy, f.monotonic_ns,
                            f.depth_scale_m_per_unit, getattr(driver, "depth_new", True))
                pipe.send((True, data))
            else:
                driver.set_palm_mode(op)
                pipe.send((True, (driver.hardware_info(), driver.palm_fast, driver.fallback_reason)))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        pipe.send((False, str(exc)))
    finally:
        driver.close()
        pipe.close()


class IsolatedCamera(BaseCameraDriver):
    """Single outstanding read. Copy both planes before requesting the next exposure."""
    def __init__(self, cfg, stopped):
        self.cfg, self.stopped = cfg, stopped
        self.proc = self.pipe = None
        self.palm_fast = self.palm_session_active = False
        self.fallback_reason = ""
        self._hw = {}
        if cfg.driver in ("orbbec_gemini2", "orbbec_gemini336"):
            self.set_palm_mode = self._switch

    def _response(self, seconds):
        until = time.monotonic() + seconds
        while not self.stopped() and time.monotonic() < until:
            if self.pipe.poll(.05):
                ok, data = self.pipe.recv()
                if not ok:
                    raise RuntimeError(data)
                return data
        raise TimeoutError(f"{self.cfg.cam_id} 相机操作取消或超时（{seconds}s）")

    def open(self):
        self.close()
        ctx = mp.get_context("spawn")
        buf = ctx.RawArray("B", self.cfg.width * self.cfg.height * 7)
        self.rgb, self.depth = _planes(self.cfg, buf)
        self.pipe, child = ctx.Pipe()
        self.proc = ctx.Process(target=_capture, args=(self.cfg, child, buf), daemon=True)
        try:
            self.proc.start()
            child.close()
            self._hw = self._response(6 if self.cfg.driver == "uvc" else 20)
        except Exception:
            self.close()
            raise

    def hardware_info(self):
        return self._hw

    def _switch(self, active):
        try:
            self.pipe.send(bool(active))
            self._hw, self.palm_fast, self.fallback_reason = self._response(10)
        except Exception:
            self.close()
            raise

    def read_frame(self):
        if self.pipe is None:
            return None
        try:
            self.pipe.send("read")
            result = self._response(1)
        except Exception:
            self.close()
            raise
        if result:
            depth, fx, fy, cx, cy, ts, scale, self.depth_new = result
            return CapturedFrame(self.rgb.copy(), self.depth.copy() if depth else None,
                                 fx, fy, cx, cy, ts, scale)
        return None

    def close(self):
        if self.pipe is not None:
            try:
                self.pipe.send("close")
            except OSError:
                pass
            self.pipe.close()
            self.pipe = None
        if self.proc is not None and self.proc.pid is not None:
            self.proc.join(.35)
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(.25)
            if self.proc.is_alive():
                self.proc.kill()
                self.proc.join(.25)
            if self.proc.is_alive():
                raise RuntimeError("相机进程仍在释放设备，禁止重复打开")
            self.proc.close()
        self.proc = None
        self.palm_fast = self.palm_session_active = False
