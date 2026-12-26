"""Time-aligned display only. Never writes to the tracker, belief or control scene."""

from __future__ import annotations

import cv2
import numpy as np

from .dynamic_scene import frame_geometry, heatmaps
from .dynamic_cbf.visualization import render_preview_frame
from .dynamic_cbf.perception.se3_ekf import so3_exp, so3_log
from .se3_eskf import quat_to_rpy_deg, rotmat_to_quat


def project(K, T, p):
    ray = K @ (T[:3, :3].T @ (p - T[:3, 3]))
    if not np.isfinite(ray).all() or ray[2] < 0.02:
        return None
    return ray[:2] / ray[2]


def flow_delta(src, dst, box):
    """Local translation, rejected on inconsistent flow or failed round trip."""
    if src.shape != dst.shape:
        return None
    x, y, r, b = map(int, box)
    x, y = max(x - 3, 0), max(y - 3, 0)
    patch = src[y : b + 4, x : r + 4]
    if patch.size < 36:
        return None
    pts = cv2.goodFeaturesToTrack(patch, 40, 0.012, 5)
    if pts is None or len(pts) < 3:
        return None
    pts += np.array([x, y], np.float32)
    nxt, ok, err = cv2.calcOpticalFlowPyrLK(src, dst, pts, None, maxLevel=2)
    rev, back, _ = cv2.calcOpticalFlowPyrLK(dst, src, nxt, None, maxLevel=2)
    keep = (ok & back).astype(bool) & (err < 20) & (np.linalg.norm(pts - rev, axis=2) < 1.5)
    diffs = (nxt - pts)[keep]
    if len(diffs) < max(3, len(pts) * 0.45):
        return None
    shift = np.median(diffs, axis=0)
    if (
        np.mean(np.linalg.norm(diffs - shift, axis=1) < 3) < 0.7
        or np.linalg.norm(shift) > min(src.shape) * 0.35
    ):
        return None
    return shift


def moved(box, delta):
    return tuple(map(int, np.rint(np.asarray(box) + np.tile(delta, 2))))


def draw_box(img, box, pred):
    x, y, r, b = box
    if not pred:
        cv2.rectangle(img, (x, y), (r, b), (55, 225, 60), 2)
        return
    for a, c in [((x, y), (r, y)), ((x, b), (r, b)), ((x, y), (x, b)), ((r, y), (r, b))]:
        length = max(1, max(c[0] - a[0], c[1] - a[1]))

        def pt(t):
            return tuple(map(int, np.array(a) + (np.subtract(c, a) * min(t / length, 1))))

        for i in range(0, length, 14):
            cv2.line(img, pt(i), pt(i + 8), (0, 220, 255), 2)


class TrackingHud:
    def __init__(self, settings):
        self.cfg = settings
        self.anchor = self.region = self.candidates = None
        self.size = None
        self.track = None
        self.last_ts = None
        self.orientation = None
        self.position = self.rect = None
        self.consecutive_box_frames = self.frames = self.relocks = 0
        self.previous_state = "searching"
        self.jump_mm = 0.
        self.locked_frames = self.total_frames = 0
        self.loss_start = None
        self.trace = []

    def _smooth_position(self, pose, velocity, now):
        p = pose[:3, 3].copy()
        if self.position is not None:
            last, ts = self.position
            dt = now-ts
            if 0 < dt < .3:
                prior = last + velocity*dt
                self.jump_mm = float(np.linalg.norm(p-prior)*1000)
                # Smooth the residual, not the motion. Never feed this back into planning.
                p = prior + (1-np.exp(-dt/.045)) * (p-prior)
        self.position = p, now
        pose[:3, 3] = p

    def _stable_rect(self, box, center, now, observation_ts=None):
        if center is None:
            return box
        if self.rect is not None:
            old, c, ts, measured = self.rect
            dt = now-ts
            if 0 < dt <= .3:
                projected = old + np.tile(center-c, 2)
                if box is None and now-measured <= .3:
                    return tuple(np.rint(projected).astype(int))
                if box is not None:
                    # Keep the image-plane offset stable through sparse segmentation.
                    box = projected + (1-np.exp(-dt/.03)) * np.clip(box-projected, -32, 32)
        if box is not None:
            self.rect = np.array(box), center.copy(), now, observation_ts if observation_ts is not None else now
            return tuple(np.rint(box).astype(int))
        return None

    def _display_rotation(self, rotation, ts):
        """Limit isolated axis flips in the drawing, leaving the ESKF untouched."""
        if self.orientation is not None:
            previous, last_ts = self.orientation
            dt = ts - last_ts
            if 0 < dt <= 0.3:
                # PCA axes of a box are sign ambiguous in pairs.
                if self.cfg.backend not in ("aruco", "foundationpose"):
                    options = [rotation * signs for signs in ((1,1,1), (1,-1,-1), (-1,1,-1), (-1,-1,1))]
                    rotation = max(options, key=lambda R: np.trace(previous.T @ R))
                delta = so3_log(previous.T @ rotation)
                length = float(np.linalg.norm(delta))
                # Use the shortest SO(3) arc. A single 180-degree PCA flip
                # should never instantaneously invert the rendered axes.
                gain = min(1 - np.exp(-dt / 0.025), 5.0 * dt / max(1e-9, length))
                rotation = previous @ so3_exp(gain * delta)
        self.orientation = (rotation.copy(), ts)
        return rotation

    def render(self, frm, sample, tactile, fps, *, error="", blocked="", metrics=None):
        rgb, depth, meta = frm
        now = meta.monotonic_ns * 1e-9
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = img.shape[:2]
        reason = blocked or error
        try:
            K, T = frame_geometry(meta)
        except ValueError as exc:
            blocked = reason = str(exc)
        if sample and str(sample["res"].failure_reason or "").startswith(("同类目标", "未确认原目标")):
            blocked = reason = sample["res"].failure_reason
        if blocked:
            sample = None
            self.anchor = self.region = self.candidates = None
            self.size = self.orientation = self.rect = self.position = None
            self.trace.clear()
        s = sample if sample and sample["ts"] <= now else None
        if s and s["track"] != self.track:
            self.trace.clear()
            self.track = s["track"]
            self.anchor = self.region = self.candidates = self.size = self.orientation = self.rect = self.position = None
        if s and s["res"].all_detections:
            self.candidates = s
        if s and s["measured"] and s is not self.anchor:
            self.anchor = s
            self.last_ts = s["ts"]
            self.trace.append((s["ts"], s["ekf"].get_state().p.copy()))
            self.trace = self.trace[-30:]
            dims = s["extents"]
            if dims is None and s["res"].object_points_base is not None:
                pts = np.asarray(s["res"].object_points_base)
                if len(pts) >= 30:
                    pose = s["ekf"].get_state().T
                    dims = np.diff(
                        np.percentile((pts - pose[:3, 3]) @ pose[:3, :3], [2, 98], axis=0), axis=0
                    )[0]
            if (
                dims is not None
                and np.shape(dims) == (3,)
                and np.all((np.asarray(dims) > 0.001) & (np.asarray(dims) < 2))
            ):
                new_size = np.asarray(dims)
                self.size = new_size if self.size is None else 0.8 * self.size + 0.2 * new_size
        if s and (s["measured"] or self.anchor is None) and (s["mask"] is not None or s["res"].aruco_corners is not None):
            self.region = s
        a = self.anchor

        # Integer camera time keeps inclusive 100/300/800 ms boundaries stable.
        def elapsed(source):
            return (meta.monotonic_ns - round(source["ts"] * 1e9)) / 1e9

        age = elapsed(a) if a else np.inf
        from rebot_contracts.control_parameters import PREDICTION_DISPLAY_S
        grace_s = PREDICTION_DISPLAY_S
        fresh = s and 0 <= elapsed(s) <= grace_s
        state = "lost" if self.last_ts is not None else "searching"
        layers = set(self.cfg.layers)
        simple = self.cfg.display_mode == "simple"
        opts = {}
        shift = center = box = None
        speed = telemetry = None
        if 0 <= age <= 0.8:
            ekf = a["ekf"]
            pose, v, _, cov = ekf.predict_pose(age)
            pose = pose.copy()
            if age <= grace_s:
                self._smooth_position(pose, v, now)
            center = project(K, T, pose[:3, 3])
            if center is not None and 0 <= center[0] < w and 0 <= center[1] < h and np.trace(cov) < 0.04:
                state = "reacquiring"
                if age <= grace_s:
                    state = "locked" if age <= 0.1 and s is a and not error else "predicting"
                    pose[:3, :3] = self._display_rotation(pose[:3, :3], now)
                    speed = np.linalg.norm(v)
                    lead = ekf.predict_pose(age + self.cfg.lead_s)[0][:3, 3]
                    telemetry = dict(
                        track_id=a["track"],
                        label=a["label"],
                        confidence=a["conf"],
                        coasting=state != "locked",
                        rpy_deg=np.asarray(quat_to_rpy_deg(rotmat_to_quat(pose[:3, :3]))).tolist(),
                        position_m=pose[:3, 3].tolist(),
                        linear_vel_m_s=v.tolist(),
                        speed_m_s=float(speed),
                        lead_position_m=lead.tolist(),
                    )
                    initial = project(a["K"], a["T"], ekf.get_state().p)
                    if initial is not None:
                        shift = center - initial
                    if "pose" in layers:
                        opts.update(T_tgt_base=pose, obb_extents_m=self.size)
                        if not simple:
                            opts["p_pred_base"] = lead
                elif "pose" in layers:
                    cv2.drawMarker(img, tuple(map(int, center)), (0, 220, 255), cv2.MARKER_CROSS, 16, 2)
            else:
                reason = reason or "位姿预测不可信或已离开画面"
        if fresh and not reason:
            reason = str(s["res"].failure_reason or "")
        if state != "locked" and not reason:
            reason = {
                "searching": (
                    "有二维候选，等待有效深度和可用位姿"
                    if fresh and s["res"].all_detections
                    else "正在搜索目标"
                    if s
                    else "正在加载追踪器"
                ),
                "lost": "目标已丢失",
                "predicting": "等待下一次有效测量",
                "reacquiring": "正在重新搜索",
            }[state]
        gray = None

        def delta_for(src, rect):
            nonlocal gray
            if src["ts"] == now and src["seq"] == meta.seq:
                return np.zeros(2)
            if gray is None:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            try:
                return flow_delta(src["gray"], gray, rect)
            except cv2.error:
                return None

        reg = self.region
        if (
            "masks" in layers
            and reg
            and 0 <= elapsed(reg) <= grace_s
            and (state in ("locked", "predicting") or not a or reg["ts"] > a["ts"])
        ):
            mask = reg["mask"]
            corners = reg["res"].aruco_corners
            shape = mask if mask is not None else np.asarray(corners, np.float32).reshape(-1, 2)
            x, y, bw, bh = cv2.boundingRect(shape)
            rect = (x, y, x + bw, y + bh)
            flow = delta_for(reg, rect)
            expected = shift if reg is a else None
            if (
                flow is not None
                and expected is not None
                and np.linalg.norm(flow - expected) > max(12, 0.35 * max(bw, bh))
            ):
                flow = None
            delta = flow if flow is not None else expected
            if delta is not None and bw * bh > 0:
                box = moved(rect, delta)
                if flow is not None:
                    if mask is not None:
                        opts["mask_u8"] = cv2.warpAffine(
                            mask, np.column_stack((np.eye(2), flow)), (w, h), flags=cv2.INTER_NEAREST
                        )
                    if corners is not None:
                        opts["aruco_corners"] = corners + flow
        candidates = []
        src = self.candidates
        if (
            "masks" in layers
            and (not simple or state in ("searching", "lost"))
            and src
            and 0 <= elapsed(src) <= grace_s
        ):
            for label, conf, rect in src["res"].all_detections[:12]:
                delta = delta_for(src, rect)
                if delta is not None:
                    candidates.append((label, conf, moved(rect, delta)))
            opts["all_detections"] = candidates
        if fresh:
            res = s["res"]
            if "masks" in layers:
                if res.container_bbox is not None and not simple:
                    delta = delta_for(s, res.container_bbox)
                    if delta is not None:
                        opts.update(
                            container_bbox=moved(res.container_bbox, delta),
                            container_label=res.container_label,
                            container_conf=res.container_conf,
                        )
                        if res.container_mask_u8 is not None:
                            opts["container_mask_u8"] = cv2.warpAffine(
                                res.container_mask_u8,
                                np.column_stack((np.eye(2), delta)),
                                (w, h),
                                flags=cv2.INTER_NEAREST,
                            )
            if "obstacles" in layers:
                opts.update(obs_points_base=s["obstacles"], obstacle_boxes=s["boxes"])
            if "path" in layers and s["dynamic"]:
                place, plan = s["place"], s["plan"]
                opts.update(
                    T_place_base=place.T_place if place else None,
                    p_place_base=place.T_place[:3, 3] if place else None,
                )
                if state == "locked":
                    opts.update(T_grasp_base=s["grasp"], path_waypoints_base=s["path"])
                    if plan:
                        opts.update(
                            grasp_width_m=plan.width_m, grasp_depth_m=plan.depth_m, grasp_score=plan.score
                        )
        if not blocked:
            depth_on = "depth" in layers and depth is not None and depth.shape == (h, w)
            mm = np.clip(np.nan_to_num(depth) * 1000, 0, 65535).astype(np.uint16) if depth_on else None
            try:
                img = render_preview_frame(
                    img,
                    mm,
                    K,
                    T,
                    state=(s["phase"] if fresh and s["phase"] else state.upper()),
                    tracker_type=s["source"] if s else self.cfg.backend,
                    tracker_hits=s["hits"] if s else 0,
                    vision_frames=s["count"] if s else 0,
                    label=s["label"] if fresh else self.cfg.target,
                    conf=s["conf"] if state == "locked" else 0.0,
                    fps=fps,
                    show_depth_pip=depth_on,
                    depth_min_m=meta.depth_valid_min_m,
                    depth_max_m=meta.depth_valid_max_m,
                    bottom_finger_v_frac=0.0,
                    out_size=(w, h),
                    ee_z_m=s["ee_z"] if fresh else 0,
                    min_clr_m=s["clearance"] if fresh else float("inf"),
                    dq_max=s["dq"] if fresh else 0,
                    anygrasp_status=s["grasp_status"] if fresh else "",
                    **opts,
                )
                if "tactile" in layers:
                    heatmaps(img, tactile)
            except Exception as exc:
                reason = f"HUD 图层异常 {exc}"
        active = state in ("locked","predicting")
        self.total_frames += 1
        self.locked_frames += int(state == "locked")
        self.loss_start = None if state == "locked" else (self.loss_start if self.loss_start is not None else now)
        if active and "path" in layers and not a["dynamic"]:
            # Reproject the last second of real measurements at the current camera pose.
            points = [project(K, T, p) for ts, p in self.trace if now-ts <= 1.]
            for p0, p1 in zip(points, points[1:]):
                if all(p is not None and 0 <= p[0] < w and 0 <= p[1] < h for p in (p0, p1)):
                    cv2.line(img, tuple(np.rint(p0).astype(int)), tuple(np.rint(p1).astype(int)),
                             (210, 190, 30), 2, cv2.LINE_AA)
        if "masks" in layers and active:
            box = self._stable_rect(box, center, now, reg["ts"] if reg else None)
        if self.last_ts is not None:
            self.frames += 1
            self.consecutive_box_frames += int(active and (box is not None or
                ("obb_extents_m" in opts and self.size is not None and not reason.startswith("HUD"))))
        if self.previous_state in ("lost","reacquiring") and active:
            self.relocks += 1
        self.previous_state = state
        if box:
            if state in ("locked", "predicting"):
                draw_box(img, box, state != "locked")
            else:
                cv2.rectangle(img, box[:2], box[2:], (215, 175, 75), 1)
        registering = str(error or "").startswith("正在执行 FoundationPose 首帧全局配准")
        title = (
            "CHECK CAMERA / POSE"
            if blocked
            else "REGISTERING"
            if registering
            else "LOADING"
            if not s and not error
            else state.upper()
        )
        if speed is not None:
            title += f"  {speed * 1000:.0f} mm/s"
        if metrics and self.cfg.display_mode == "debug":
            title += f"  NN {metrics.get('inference_ms', 0):.1f}  HUD {metrics.get('render_ms', 0):.1f} ms  drop {metrics.get('frame_drops', 0)}"
        cv2.rectangle(img, (6, h - 34), (min(w, 18 + len(title) * 11), h - 5), (22, 24, 28), -1)
        cv2.putText(
            img,
            title,
            (12, h - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.53,
            (65, 230, 80) if state == "locked" else ((255, 210, 60) if registering else (0, 220, 255)),
            2,
        )
        return dict(
            rendered_bgr=img,
            ts_mono=now,
            seq=meta.seq,
            cam_id=meta.cam_id,
            tracking_state=state,
            locked_pct=round(100*self.locked_frames/self.total_frames, 2),
            loss_ms=round((now-self.loss_start)*1000) if self.loss_start is not None else 0,
            display_target=telemetry,
            target_box=box,
            box_visibility_pct=round(100*self.consecutive_box_frames/max(1,self.frames),2),
            pose_jump_mm=round(self.jump_mm,2), relock_count=self.relocks,
            candidate_count=len(s["res"].all_detections or []) if fresh else 0,
            candidates=[
                {
                    "label": str(lbl),
                    "confidence": round(float(cf), 3),
                    "bbox_xyxy": [int(v) for v in rect],
                }
                for lbl, cf, rect in ((s["res"].all_detections or [])[:12] if fresh else [])
            ],
            loss_reason=reason,
            last_measured_ts=self.last_ts,
        )
