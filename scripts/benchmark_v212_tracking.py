"""Offline 6D display replay. Does not start the gateway, cameras, CAN or RT."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import cv2
import numpy as np

from rebot_contracts import CameraFrameMeta, JointState, get_hub_root, load_profile
from rebot_core.dynamic_scene import DynamicScene, DynamicSettings
from rebot_core.tracking_hud import TrackingHud


def synthetic(profile):
    """One minute at 30 fps. Move a 100 mm marker across an aligned depth plane."""
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(0), 0, 150)
    depth = np.full((480, 848), .40, np.float32)
    for n in range(1800):
        image = np.full((480, 848, 3), 255, np.uint8)
        x = 349 + round(60 * np.sin(n * np.pi / 120))
        image[165:315, x:x+150] = marker[..., None]
        meta = CameraFrameMeta(seq=n+1, monotonic_ns=10_000_000_000 + round(n * 1e9/30),
                               t_cam2base_flat16=[1,0,0,.30, 0,-1,0,0, 0,0,-1,.45, 0,0,0,1])
        st = JointState(q_act_rad=profile.primary_robot().home_joints_rad, monotonic_ns=meta.monotonic_ns)
        yield (image, depth, meta), st


def synthetic_shapes(profile):
    """Move a convex patch. Only segmentation is synthetic, registration uses Open3D."""
    yy, xx = np.mgrid[-50:50, -50:50]
    patch = .39 + .02 * (xx**2 + yy**2) / 5000
    for n in range(1800):
        left = 370 + round(40 * np.sin(n / 45))
        rgb = np.full((480, 848, 3), 245, np.uint8)
        depth = np.full((480, 848), .45, np.float32)
        rgb[190:290, left:left+100] = [170, 15, 70]
        depth[190:290, left:left+100] = patch
        meta = CameraFrameMeta(seq=n+1, monotonic_ns=10_000_000_000 + round(n*1000/30)*1_000_000,
                               t_cam2base_flat16=[1,0,0,.30, 0,-1,0,0, 0,0,-1,.45, 0,0,0,1])
        yield (rgb, depth, meta), JointState(q_act_rad=profile.primary_robot().home_joints_rad,
                                             monotonic_ns=meta.monotonic_ns)


def recorded(folder):
    """Read one timestamped frame per file, without loading the whole session into RAM."""
    previous = -1
    for n, path in enumerate(sorted(folder.glob("*.npz"))):
        with np.load(path, allow_pickle=False) as f:
            rgb, depth = f["rgb"], f["depth_m"]
            ns = int(f["monotonic_ns"])
            if ns <= previous or rgb.dtype != np.uint8 or rgb.shape != (*depth.shape, 3):
                raise ValueError(f"Invalid RGB-D dimensions, format or timestamp in {path}")
            previous = ns
            k = f["K"].reshape(3,3)
            meta = CameraFrameMeta(seq=n+1, monotonic_ns=ns, width=rgb.shape[1], height=rgb.shape[0],
                                   fx=k[0,0], fy=k[1,1], cx=k[0,2], cy=k[1,2],
                                   t_cam2base_flat16=f["T_cam2base"].reshape(16).tolist())
            st = JointState(monotonic_ns=int(f["joint_ns"]), q_act_rad=f["q_rad"].reshape(6).tolist(),
                            dq_act_rad_s=f["dq_rad_s"].reshape(6).tolist())
            if not np.isfinite([st.q_act_rad,st.dq_act_rad_s]).all():
                raise ValueError(f"Invalid joint feedback in {path}")
            yield (rgb, depth.astype(np.float32), meta), st


def run(folder=None, backend="aruco", target=""):
    cv2.setNumThreads(1)
    profile = load_profile(get_hub_root()/"configs/profiles/b601_rs_workstation.yaml")
    shapes = backend == "synthetic_icp"
    if shapes and (folder or target):
        raise ValueError("synthetic_icp is an offline fixture only. Use yoloe_icp for recorded inputs.")
    settings = DynamicSettings(backend="yoloe_icp" if shapes else backend, target="toy" if shapes else target, display_mode="simple", layers=["pose","masks","path"])
    hud = TrackingHud(settings)
    scene = sample = None
    states = Counter()
    gaps = hits = attempts = visible = max_loss_ms = 0
    max_jump = 0.
    elapsed = []
    try:
        frames = recorded(folder) if folder else (synthetic_shapes(profile) if shapes else synthetic(profile))
        for i, (frm, st) in enumerate(frames):
            t0 = time.perf_counter()
            meta = frm[2]
            if scene is None:
                scene = DynamicScene(profile, settings, meta, "", dynamic=False)
                if shapes:
                    # Use the tracker's injectable mask provider only for this local fixture.
                    def masks(bgr):
                        if 60 <= i % 120 < 64:
                            return []
                        return [("toy", .8, (bgr[:, :, 1] == 15).astype(np.uint8) * 255)]
                    scene.perception.tracker._detector_fn = masks
                begin = meta.monotonic_ns
            gap = abs(st.monotonic_ns-meta.monotonic_ns) > 100_000_000 if folder else (i%37 == 36 if shapes else i%12 == 11)
            gaps += int(gap)
            # The synthetic sequence skips an extra detector call every two seconds.
            if not gap and (folder or shapes or i == 0 or (i%4 == 0 and i%60 != 0)):
                _, _, sample = scene.update(frm, st, None, 0., defer_hud=True)
                attempts += 1
                hits += int(sample["measured"])
            out = hud.render(frm, None if gap else sample, None, 0., error="反馈缺帧" if gap else "")
            elapsed.append((time.perf_counter()-t0)*1000)
            states[out["tracking_state"]] += 1
            visible += int(out["target_box"] is not None and out["display_target"] is not None)
            max_loss_ms = max(max_loss_ms, out["loss_ms"])
            max_jump = max(max_jump, out["pose_jump_mm"])
        if not elapsed:
            raise ValueError("No replay frames")
        return dict(source="recorded" if folder else "synthetic", backend=backend, frames=len(elapsed),
                    span_s=round((meta.monotonic_ns-begin)*1e-9,3), states=dict(states),
                    feedback_gaps=gaps, accepted=hits, attempts=attempts, relocks=out["relock_count"],
                    visible_pct=round(100*visible/len(elapsed),2), locked_pct=out["locked_pct"],
                    max_loss_ms=max_loss_ms, max_jump_mm=max_jump, processing_p95_ms=round(float(np.percentile(elapsed,95)),2))
    finally:
        if scene is not None:
            scene.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Directory of chronologically named RGB-D .npz frames")
    parser.add_argument("--backend", choices=("aruco","icp","yoloe_icp","synthetic_icp"), default="aruco")
    parser.add_argument("--target", default="")
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.backend, args.target), indent=2))
