"""CPU-only timing probe with a synthetic marker. No hardware, sockets, leases or live SHM."""

from __future__ import annotations

import argparse
import json
import time
import cv2
import numpy as np

from rebot_contracts import CameraFrameMeta, JointState, get_hub_root, load_profile
from rebot_core.dynamic_scene import DynamicScene, DynamicSettings


def stats(samples):
    return {
        "count": len(samples),
        "throughput_hz": round(1000 / np.mean(samples), 1),
        "p50_ms": round(float(np.median(samples)), 2),
        "p95_ms": round(float(np.percentile(samples, 95)), 2),
        "max_ms": round(max(samples), 2),
    }


def run(frames=120):
    if frames < 1:
        raise ValueError("frames must be positive")
    profile = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    robot = profile.primary_robot()
    meta = CameraFrameMeta(t_cam2base_flat16=[1, 0, 0, 0.3, 0, -1, 0, 0, 0, 0, -1, 0.45, 0, 0, 0, 1])
    image = np.full((480, 848, 3), 255, np.uint8)
    image[165:315, 349:499] = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(0), 0, 150)[
        :, :, None
    ]
    depth = np.full(image.shape[:2], 0.40, np.float32)
    state = JointState(q_act_rad=robot.home_joints_rad)
    scene = DynamicScene(profile, DynamicSettings(backend="aruco"), meta, "", dynamic=False)
    q = np.asarray(state.q_act_rad) + robot.joint_offset_rad
    target = scene.kin.get_ee_pose(q)
    target[0, 3] += 0.005
    latencies = []
    solve_times = []
    try:
        for i in range(frames + 5):
            meta.seq = i + 1
            meta.monotonic_ns = time.monotonic_ns()
            state.monotonic_ns = meta.monotonic_ns
            start = time.perf_counter()
            tracks, _, _ = scene.update((image, depth, meta), state, None, 0)
            elapsed = (time.perf_counter() - start) * 1000
            if not tracks or not scene.last["measured"]:
                raise RuntimeError("marker not measured")
            if i >= 5:
                latencies.append(elapsed)
            for _ in range(4):
                start = time.perf_counter()
                out = scene.shield.compute_safe_velocity(
                    q, target, dq_prev=np.zeros(6), dt_step=0.01, max_vel_rad_s=0.18
                )
                elapsed = (time.perf_counter() - start) * 1000
                if not out.solver_ok or not np.isfinite(out.dq_safe).all():
                    raise RuntimeError("invalid QP solution")
                if i >= 5:
                    solve_times.append(elapsed)
        return {
            "assembly": robot.assets.compiled_hash,
            "synthetic_aruco_depth_hud": stats(latencies),
            "cbf_qp_only": stats(solve_times),
            "scope": "Sequential CPU calls only. No camera I/O, neural models, RT streaming or hardware.",
        }
    finally:
        scene.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=120)
    print(json.dumps(run(parser.parse_args().frames), indent=2))
