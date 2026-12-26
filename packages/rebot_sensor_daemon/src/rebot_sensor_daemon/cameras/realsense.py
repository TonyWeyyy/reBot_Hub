"""Serial-bound RealSense RGB-D with aligned metric depth. SDK is optional for simulation."""
import time

import numpy as np

from .base import BaseCameraDriver, CaptureClock, CapturedFrame, convert_raw_depth_to_meters


class RealSenseCameraDriver(BaseCameraDriver):
    def __init__(self, cfg):
        self.cfg = cfg
        self.pipeline = None
        self.info = {}

    def hardware_info(self):
        return self.info.copy()

    def open(self):
        import pyrealsense2 as rs

        self.close()
        model = self.cfg.driver.split("_")[-1]
        devices = []
        for dev in rs.context().query_devices():
            name = dev.get_info(rs.camera_info.name)
            serial = dev.get_info(rs.camera_info.serial_number)
            if name.lower().split()[-1] == model and (not self.cfg.serial or self.cfg.serial == serial):
                devices.append((serial, name))
        if len(devices) != 1:
            raise RuntimeError(f"{model}: expected one matching device, found {len(devices)}")
        serial, name = devices[0]
        cfg = rs.config()
        cfg.enable_device(serial)
        for stream, fmt in ((rs.stream.depth, rs.format.z16), (rs.stream.color, rs.format.rgb8)):
            cfg.enable_stream(stream, self.cfg.width, self.cfg.height, fmt, self.cfg.fps)
        self.align = rs.align(rs.stream.color)
        pipe = rs.pipeline()
        pipe.start(cfg)
        self.clock = CaptureClock()
        self.pipeline = pipe
        self.info = dict(serial=serial, detected_model=name, detected_driver=self.cfg.driver,
                         is_mock=False, has_depth=True)

    def read_frame(self):
        if self.pipeline is None:
            raise RuntimeError("RealSense camera closed")
        raw_frames = self.pipeline.wait_for_frames(500)
        arrival_ns = time.monotonic_ns()
        frames = self.align.process(raw_frames)
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        if not color or not depth:
            return None
        cap_ns = self.clock.sample(getattr(color, "get_timestamp", lambda: None)(), arrival_ns)
        intr = color.profile.as_video_stream_profile().get_intrinsics()
        scale = float(depth.get_units())
        raw = np.asanyarray(depth.get_data())
        rgb = np.asanyarray(color.get_data()).copy()
        if raw.shape != (self.cfg.height, self.cfg.width) or rgb.shape != (*raw.shape, 3) or not scale > 0:
            raise RuntimeError("Invalid RealSense color/depth alignment or units")
        meters = convert_raw_depth_to_meters(raw, scale, *self.cfg.depth_valid_range_m)
        return CapturedFrame(rgb, meters, intr.fx, intr.fy, intr.ppx, intr.ppy, cap_ns, scale)

    def close(self):
        if self.pipeline is not None:
            pipe, self.pipeline = self.pipeline, None
            pipe.stop()
