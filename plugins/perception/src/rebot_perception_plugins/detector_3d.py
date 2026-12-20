"""RGB-D metric 3D detection, 6D SE(3) ESKF tracking, and CBF ObstacleField plugins."""

from __future__ import annotations

import math
import time
from typing import Any

import cv2
import numpy as np
from rebot_contracts import (
    DetectedObject,
    ObjectTrack6D,
    ObstacleBox,
    ObstacleField,
    ObstacleSphere,
    PluginArchetype,
    PluginManifest,
    PluginRuntimeSpec,
    RiskTier,
)
from rebot_core import CallablePlugin, PluginExecutionContext, PluginRegistry, PluginResult


def _classify_color_and_fragility(rgb_patch: np.ndarray, size_m: tuple[float, float, float]) -> tuple[str, str, str]:
    """Heuristic color, semantic label, and fragility hint for zero-GPU/offline tabletop scenes."""
    mean_rgb = rgb_patch.reshape(-1, 3).mean(axis=0)
    r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
    if b > r + 25 and b > g + 15:
        color = "blue"
        label = "blue_cup" if size_m[2] > 0.06 else "blue_block"
        frag = "L2_fragile" if "cup" in label else "L4_standard"
    elif r > g + 35 and r > b + 35:
        color = "red"
        label = "red_cup" if size_m[2] > 0.06 else "red_block"
        frag = "L2_fragile" if "cup" in label else "L4_standard"
    elif g > r + 20 and g > b + 20:
        color = "green"
        label = "green_sponge" if size_m[2] < 0.05 else "green_bottle"
        frag = "L3_soft" if "sponge" in label else "L4_standard"
    elif r > 170 and g > 150 and b < 110:
        color = "yellow"
        label = "yellow_banana"
        frag = "L3_soft"
    else:
        color = "neutral"
        label = "paper_cup" if size_m[2] > 0.06 else "table_object"
        frag = "L2_fragile" if "cup" in label else "L4_standard"
    return color, label, frag


def _dominant_color_name(rgb_patch: np.ndarray) -> str:
    if rgb_patch.size == 0:
        return "neutral"
    mean_rgb = rgb_patch.reshape(-1, 3).mean(axis=0)
    r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
    if b > r + 25 and b > g + 15:
        return "blue"
    if r > g + 35 and r > b + 35:
        return "red"
    if g > r + 20 and g > b + 20:
        return "green"
    if r > 170 and g > 150 and b < 110:
        return "yellow"
    return "neutral"


def detect_scene_objects(
    ctx: PluginExecutionContext,
    params: dict[str, Any],
) -> PluginResult:
    """Detect tabletop objects in base_link from L1 SHM metric RGB-D (YOLOE-26l-seg on real, fast deterministic HSV/mock on sim)."""
    cam_id = str(params.get("cam_id", "wrist_rgbd"))
    target_query = str(params.get("query", "")).strip()
    is_mock_sensors = bool(getattr(ctx.bridge, "mock_sensors", True))

    cfg_store = getattr(ctx, "vision_config_store", None)
    cfg_snap = cfg_store.snapshot() if cfg_store is not None and hasattr(cfg_store, "snapshot") else {}

    raw_conf = params.get("conf_threshold", cfg_snap.get("conf_threshold", 0.25))
    conf_threshold = float(max(0.05, min(0.95, float(raw_conf))))
    raw_iou = params.get("iou_threshold", cfg_snap.get("iou_threshold", 0.45))
    iou_threshold = float(max(0.10, min(0.95, float(raw_iou))))

    raw_classes = params.get("classes", cfg_snap.get("classes"))
    if isinstance(raw_classes, str):
        classes = [c.strip().lower() for c in raw_classes.split(",") if c.strip()]
    elif isinstance(raw_classes, (list, tuple)):
        classes = [str(c).strip().lower() for c in raw_classes if str(c).strip()]
    else:
        classes = []

    settle_s = max(0.0, min(2.0, float(params.get("settle_s", 0.0) or 0.0)))
    if settle_s > 0.0 and not is_mock_sensors:
        time.sleep(settle_s)

    if bool(params.get("use_depth_fusion", False)) and hasattr(ctx.bridge, "read_camera_fused"):
        frame = ctx.bridge.read_camera_fused(cam_id, frames=int(params.get("depth_fusion_frames", 3)))
    else:
        frame = ctx.bridge.read_camera(cam_id)
    objects: list[DetectedObject] = []
    masks_map: dict[int, np.ndarray] = {}
    detector_backend = "mock" if is_mock_sensors else "hsv_fallback"
    fallback_reason = ""

    if frame is not None:
        rgb, depth_m, meta = frame
        ctx.belief.update_camera_meta(meta)
        h, w = rgb.shape[:2]
        T_cam2base = np.asarray(meta.t_cam2base_flat16, dtype=np.float64).reshape(4, 4)

        # 1) Real-hardware primary path: YOLOE-26l-seg open-vocabulary instance segmentation
        use_yoloe = (not is_mock_sensors and str(params.get("detector", "auto")).lower() != "hsv") or (
            str(params.get("detector", "")).lower() == "yoloe"
        )
        yoloe_ok = False
        if use_yoloe:
            try:
                from .yoloe_detector import get_yoloe_detector  # noqa: PLC0415

                det = get_yoloe_detector()
                cls_query = classes or [
                    "bottle", "cup", "box", "cube", "mug", "can", "bowl", "apple",
                    "orange", "banana", "snack", "phone", "pen", "mouse", "remote",
                    "toy", "tool", "object",
                ]
                yoloe_preds = det.predict(
                    rgb,
                    cls_query,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                    input_is_rgb=True,
                )
                detector_backend = "yoloe"
                yoloe_ok = True
                obj_idx = 0
                for pred in yoloe_preds[:12]:
                    seg_mask = np.asarray(pred["mask"], dtype=bool)
                    x1, y1, x2, y2 = [int(round(v)) for v in pred["bbox_xyxy"]]
                    bw = max(1, x2 - x1)
                    bh = max(1, y2 - y1)
                    z_cam: float | None = None
                    if depth_m is not None:
                        eroded = cv2.erode(seg_mask.astype(np.uint8) * 255, np.ones((3, 3), np.uint8), iterations=1) > 0
                        sample_mask = eroded if int(np.count_nonzero(eroded)) >= 12 else seg_mask
                        d_valid = depth_m[
                            sample_mask
                            & np.isfinite(depth_m)
                            & (depth_m > meta.depth_valid_min_m)
                            & (depth_m < meta.depth_valid_max_m)
                        ]
                        if d_valid.size == 0:
                            d_valid = depth_m[
                                seg_mask
                                & np.isfinite(depth_m)
                                & (depth_m > meta.depth_valid_min_m)
                                & (depth_m < meta.depth_valid_max_m)
                            ]
                        if d_valid.size >= 5:
                            z_cam = float(np.median(d_valid))
                    if z_cam is None:
                        if not is_mock_sensors:
                            continue
                        z_cam = 0.36

                    ys_m, xs_m = np.nonzero(seg_mask)
                    cx_px = float(np.median(xs_m)) if xs_m.size > 0 else (x1 + 0.5 * bw)
                    cy_px = float(np.median(ys_m)) if ys_m.size > 0 else (y1 + 0.5 * bh)
                    x_cam = (cx_px - meta.cx) * z_cam / max(meta.fx, 1.0)
                    y_cam = (cy_px - meta.cy) * z_cam / max(meta.fy, 1.0)
                    p_base = (T_cam2base @ np.array([x_cam, y_cam, z_cam, 1.0], dtype=np.float64))[:3]
                    px, py, pz = float(p_base[0]), float(p_base[1]), float(p_base[2])
                    size_x = float(np.clip(bw * z_cam / max(meta.fx, 1.0), 0.028, 0.16))
                    size_y = float(np.clip(bh * z_cam / max(meta.fy, 1.0), 0.028, 0.16))
                    size_z = float(np.clip(0.5 * (size_x + size_y) * 1.10, 0.028, 0.14))
                    patch = rgb[y1:y2, x1:x2]
                    obj_idx += 1
                    masks_map[obj_idx] = seg_mask
                    objects.append(
                        DetectedObject(
                            obj_id=obj_idx,
                            label=str(pred["label"]),
                            color_tag=_dominant_color_name(patch),
                            confidence=round(float(pred["confidence"]), 3),
                            bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                            position_base_m=(round(px, 4), round(py, 4), round(pz, 4)),
                            size_3d_m=(round(size_x, 4), round(size_y, 4), round(size_z, 4)),
                            fragility_hint=str(pred["fragility"]),
                            freshness_s=0.0,
                        )
                    )
            except Exception as exc:
                fallback_reason = str(exc)
                detector_backend = "hsv_fallback" if not is_mock_sensors else "mock"
                yoloe_ok = False

        # 2) HSV contour tabletop segmentation (mock sensors OR fallback if YOLOE weights/CUDA unavailable)
        if not yoloe_ok:
            if depth_m is not None:
                valid = np.isfinite(depth_m) & (depth_m >= meta.depth_valid_min_m) & (depth_m <= meta.depth_valid_max_m)
            else:
                valid = np.ones((h, w), dtype=bool)

            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            fg_mask = ((hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 45) & valid).astype(np.uint8) * 255
            kernel = np.ones((5, 5), np.uint8)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            obj_idx = 0
            for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
                area = cv2.contourArea(cnt)
                if area < 450:
                    continue
                conf_est = round(min(0.96, 0.68 + area / (w * h * 0.6)), 3)
                if conf_est < conf_threshold:
                    continue
                x, y, bw, bh = cv2.boundingRect(cnt)
                patch = rgb[y : y + bh, x : x + bw]
                full_cnt_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(full_cnt_mask, [cnt], -1, 255, thickness=-1)
                z_cam = None
                if depth_m is not None:
                    cnt_mask = full_cnt_mask[y : y + bh, x : x + bw]
                    eroded = cv2.erode(cnt_mask, np.ones((3, 3), np.uint8), iterations=1)
                    sample_mask = eroded > 0 if np.count_nonzero(eroded) >= 15 else (cnt_mask > 0)
                    d_patch = depth_m[y : y + bh, x : x + bw]
                    d_valid = d_patch[
                        sample_mask
                        & np.isfinite(d_patch)
                        & (d_patch > meta.depth_valid_min_m)
                        & (d_patch < meta.depth_valid_max_m)
                    ]
                    if d_valid.size >= 10:
                        z_cam = float(np.median(d_valid))

                if z_cam is None:
                    if not is_mock_sensors:
                        continue
                    z_cam = 0.36

                cx_px = x + 0.5 * bw
                cy_px = y + 0.5 * bh
                x_cam = (cx_px - meta.cx) * z_cam / max(meta.fx, 1.0)
                y_cam = (cy_px - meta.cy) * z_cam / max(meta.fy, 1.0)
                p_base = (T_cam2base @ np.array([x_cam, y_cam, z_cam, 1.0], dtype=np.float64))[:3]

                if is_mock_sensors:
                    px = float(np.clip(p_base[0], 0.16, 0.36))
                    py = float(np.clip(p_base[1], -0.22, 0.22))
                    pz = float(np.clip(abs(p_base[2]) if abs(p_base[2]) < 0.25 else 0.05, 0.025, 0.18))
                else:
                    px, py, pz = float(p_base[0]), float(p_base[1]), float(p_base[2])

                size_x = float(np.clip(bw * z_cam / max(meta.fx, 1.0), 0.035, 0.12))
                size_y = float(np.clip(bh * z_cam / max(meta.fy, 1.0), 0.035, 0.12))
                size_z = float(np.clip(0.5 * (size_x + size_y) * 1.15, 0.035, 0.11))

                color, label, frag = _classify_color_and_fragility(patch, (size_x, size_y, size_z))
                obj_idx += 1
                masks_map[obj_idx] = full_cnt_mask > 0
                objects.append(
                    DetectedObject(
                        obj_id=obj_idx,
                        label=label,
                        color_tag=color,
                        confidence=conf_est,
                        bbox_xyxy=(float(x), float(y), float(x + bw), float(y + bh)),
                        position_base_m=(round(px, 4), round(py, 4), round(pz, 4)),
                        size_3d_m=(round(size_x, 4), round(size_y, 4), round(size_z, 4)),
                        fragility_hint=frag,
                        freshness_s=0.0,
                    )
                )

    # Provide deterministic tabletop objects ONLY when running mock_sensors (never hallucinate on real hardware!)
    if not objects and is_mock_sensors:
        mock_candidates = [
            DetectedObject(
                obj_id=1,
                label="blue_cup",
                color_tag="blue",
                confidence=0.93,
                bbox_xyxy=(210.0, 145.0, 325.0, 305.0),
                position_base_m=(0.25, 0.06, 0.055),
                size_3d_m=(0.072, 0.072, 0.092),
                fragility_hint="L2_fragile",
            ),
            DetectedObject(
                obj_id=2,
                label="red_block",
                color_tag="red",
                confidence=0.91,
                bbox_xyxy=(470.0, 195.0, 565.0, 290.0),
                position_base_m=(0.27, -0.07, 0.035),
                size_3d_m=(0.048, 0.048, 0.048),
                fragility_hint="L4_standard",
            ),
            DetectedObject(
                obj_id=3,
                label="green_tray",
                color_tag="green",
                confidence=0.89,
                bbox_xyxy=(600.0, 260.0, 775.0, 410.0),
                position_base_m=(0.24, -0.16, 0.025),
                size_3d_m=(0.12, 0.10, 0.025),
                fragility_hint="L4_standard",
            ),
        ]
        objects = [o for o in mock_candidates if float(o.confidence) >= conf_threshold]
        detector_backend = "mock"

    ctx.belief.update_detections(objects)
    ctx.belief.update_detection_masks(masks_map)
    matched = ctx.belief.get_object_by_id_or_label(target_query) if target_query else (objects[0] if objects else None)
    return PluginResult(
        ok=True,
        summary=(
            f"Detected {len(objects)} tabletop objects from {cam_id} ({detector_backend}, conf>={conf_threshold:.2f}); "
            f"primary={matched.label if matched else 'none'}"
        ),
        data={
            "cam_id": cam_id,
            "count": len(objects),
            "detector_backend": detector_backend,
            "conf_threshold": conf_threshold,
            "iou_threshold": iou_threshold,
            "classes": classes,
            "fallback_reason": fallback_reason,
            "objects": [o.model_dump(mode="json") for o in objects],
            "target_object": matched.model_dump(mode="json") if matched else None,
        },
    )


def update_obstacle_field(
    ctx: PluginExecutionContext,
    params: dict[str, Any],
) -> PluginResult:
    """Build ObstacleField from non-target BeliefStore objects + explicit obstacles and publish to L0 SHM."""
    exclude_label = str(params.get("exclude_label", "")).strip().lower()
    ttl_s = float(params.get("box_ttl_s", 25.0))
    now_ns = time.monotonic_ns()
    expires_ns = now_ns + int(ttl_s * 1e9)

    spheres: list[ObstacleSphere] = []
    boxes: list[ObstacleBox] = []

    for obj in ctx.belief.detected_objects:
        if exclude_label and (exclude_label in obj.label.lower() or exclude_label == f"#{obj.obj_id}"):
            continue
        r = max(0.035, 0.5 * max(obj.size_3d_m[:2]) + 0.015)
        spheres.append(
            ObstacleSphere(
                center_m=obj.position_base_m,
                radius_m=round(r, 4),
                is_dynamic=False,
                label=f"obj_{obj.obj_id}_{obj.label}",
            )
        )
        boxes.append(
            ObstacleBox(
                center_m=obj.position_base_m,
                half_extents_m=(
                    round(0.5 * obj.size_3d_m[0] + 0.01, 4),
                    round(0.5 * obj.size_3d_m[1] + 0.01, 4),
                    round(0.5 * obj.size_3d_m[2] + 0.01, 4),
                ),
                expires_monotonic_ns=expires_ns,
                label=obj.label,
            )
        )

    for extra in params.get("extra_spheres", []):
        spheres.append(
            ObstacleSphere(
                center_m=tuple(float(v) for v in extra["center_m"]),
                radius_m=float(extra.get("radius_m", 0.06)),
                is_dynamic=bool(extra.get("is_dynamic", True)),
                label=str(extra.get("label", "dynamic_obstacle")),
            )
        )

    field = ObstacleField(
        frame_id="base_link",
        spheres=spheres,
        boxes=boxes,
        table_z_m=float(ctx.profile.primary_robot().safety_shield.table_z_m),
        seq=ctx.belief.obstacles.seq + 1,
        monotonic_ns=now_ns,
    )
    ctx.bridge.write_obstacles(field)
    return PluginResult(
        ok=True,
        summary=f"Published ObstacleField ({len(spheres)} spheres, {len(boxes)} boxes) to L0 ShmWorldChannel",
        data={"sphere_count": len(spheres), "box_count": len(boxes), "obstacle_field": field.model_dump(mode="json")},
    )


def track_6d_eskf(
    ctx: PluginExecutionContext,
    params: dict[str, Any],
) -> PluginResult:
    """Smooth 6D pose tracks via lightweight constant-velocity SE(3) alpha-beta filter."""
    alpha = float(params.get("alpha", 0.65))
    beta = float(params.get("beta", 0.15))
    prev_map = {t.obj_id: t for t in ctx.belief.tracks_6d}
    now_ns = time.monotonic_ns()
    tracks: list[ObjectTrack6D] = []

    for obj in ctx.belief.detected_objects:
        pos = np.asarray(obj.position_base_m, dtype=np.float64)
        prev = prev_map.get(obj.obj_id)
        if prev is None:
            tracks.append(
                ObjectTrack6D(
                    obj_id=obj.obj_id,
                    label=obj.label,
                    position_m=obj.position_base_m,
                    confidence=obj.confidence,
                    monotonic_ns=now_ns,
                )
            )
        else:
            dt = max(0.02, min(1.0, (now_ns - prev.monotonic_ns) * 1e-9))
            prev_p = np.asarray(prev.position_m, dtype=np.float64)
            prev_v = np.asarray(prev.linear_vel_m_s, dtype=np.float64)
            pred_p = prev_p + prev_v * dt
            resid = pos - pred_p
            new_p = pred_p + alpha * resid
            new_v = prev_v + (beta / dt) * resid
            speed = float(np.linalg.norm(new_v))
            if speed > 1.0:
                new_v *= 1.0 / speed
            tracks.append(
                ObjectTrack6D(
                    obj_id=obj.obj_id,
                    label=obj.label,
                    position_m=(round(float(new_p[0]), 4), round(float(new_p[1]), 4), round(float(new_p[2]), 4)),
                    linear_vel_m_s=(round(float(new_v[0]), 4), round(float(new_v[1]), 4), round(float(new_v[2]), 4)),
                    confidence=round(min(1.0, 0.5 * prev.confidence + 0.5 * obj.confidence), 3),
                    monotonic_ns=now_ns,
                )
            )

    ctx.belief.update_tracks(tracks)
    return PluginResult(
        ok=True,
        summary=f"Updated {len(tracks)} 6D SE(3) object tracks",
        data={"tracks": [t.model_dump(mode="json") for t in tracks]},
    )


def register_plugins(registry: PluginRegistry) -> list[str]:
    """Register all perception plugins into the central PluginRegistry."""
    specs = [
        (
            PluginManifest(
                id="perception.detect_scene",
                version="0.2.0",
                domain="perception",
                archetype=PluginArchetype.SYNC_TOOL,
                description="Detect tabletop objects in base_link from Gemini 305/2 RGB-D SHM using YOLOE-26l-seg or HSV fallback with Set-of-Mark IDs.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["cam_id", "query", "conf_threshold", "iou_threshold", "classes", "settle_s", "use_depth_fusion", "depth_fusion_frames"],
                outputs=["objects", "target_object", "detector_backend"],
                risk_tier=RiskTier.L0_READONLY,
            ),
            detect_scene_objects,
        ),
        (
            PluginManifest(
                id="perception.update_obstacles",
                version="0.1.0",
                domain="perception",
                archetype=PluginArchetype.STREAMING_NODE,
                description="Build 3D ObstacleField (spheres + TTL boxes) and publish to L0 ShmWorldChannel for CBF-QP.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["exclude_label", "extra_spheres"],
                outputs=["obstacle_field"],
                risk_tier=RiskTier.L1_SIM_OR_FILTER,
            ),
            update_obstacle_field,
        ),
        (
            PluginManifest(
                id="perception.track_6d_eskf",
                version="0.1.0",
                domain="perception",
                archetype=PluginArchetype.STREAMING_NODE,
                description="Track 6D object poses and velocities with constant-velocity SE(3) filtering.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["alpha", "beta"],
                outputs=["tracks"],
                risk_tier=RiskTier.L0_READONLY,
            ),
            track_6d_eskf,
        ),
    ]
    ids: list[str] = []
    for manifest, fn in specs:
        registry.register(CallablePlugin(manifest, fn))
        ids.append(manifest.id)
    return ids
