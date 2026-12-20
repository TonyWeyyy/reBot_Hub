"""Camera-only acceptance check. Never opens CAN or stores images."""
import time

import numpy as np

from rebot_contracts import get_hub_root, load_profile
from rebot_sensor_daemon.cameras.orbbec_gemini2 import Gemini2CameraDriver


def sample(driver):
    until = time.monotonic() + 4
    while time.monotonic() < until:
        frame = driver.read_frame()
        if frame is None or frame.depth_m is None or not driver.depth_new:
            continue
        cfg = driver.cfg
        if frame.depth_m.shape != (cfg.height, cfg.width) or frame.rgb.shape != (cfg.height, cfg.width, 3):
            raise RuntimeError("Unexpected frame shape")
        if not np.any(frame.depth_m > 0):
            continue
        return (frame.fx, frame.fy, frame.cx, frame.cy)
    raise RuntimeError("No fresh aligned RGB-D frame with usable depth")


def describe(driver):
    info = driver.hardware_info()
    mode = driver._pipeline.get_device().get_depth_work_mode().name
    return mode, info["color_profile"], info["depth_profile"], info["alignment"], sample(driver)


def main():
    profile = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    cfg = next(c for c in profile.cameras if c.cam_id == "wrist_rgbd")
    if cfg.driver != "orbbec_gemini2" or not cfg.serial:
        raise RuntimeError("Requires a bound Gemini 2")
    driver = Gemini2CameraDriver(cfg)
    try:
        driver.open()
        before = describe(driver)
        print("original", before, flush=True)
        try:
            driver.set_palm_mode(True)
            if not driver.palm_fast:
                raise RuntimeError(driver.fallback_reason)
            print("palm", describe(driver), flush=True)
            start = time.monotonic()
            color = depth = usable = 0
            while True:
                frame = driver.read_frame()
                now = time.monotonic()
                if now - start >= 60:
                    break
                if frame is not None:
                    color += 1
                    if frame.depth_m is not None and driver.depth_new:
                        depth += 1
                        usable += int(np.any(frame.depth_m > 0))
            print("60 s color / depth / depth with usable pixels (FPS)",
                  np.round(np.array([color, depth, usable]) / 60, 3), flush=True)
            if min(color, depth, usable) < 3300:
                raise RuntimeError("Below 55 fps")
        finally:
            driver.set_palm_mode(False)
            after = describe(driver)
            print("restored", after, flush=True)
            if after[:4] != before[:4] or not np.allclose(after[4], before[4]):
                raise RuntimeError("Previous profile or intrinsics not restored")
    finally:
        driver.close()


if __name__ == "__main__":
    main()
