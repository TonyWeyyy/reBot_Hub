"""RGB-D metric 3D detection, 6D SE(3) ESKF tracking, and CBF ObstacleField plugins."""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from typing import Any

import cv2
import numpy as np
from rebot_contracts import (
    DetectedObject,
    ExecutionMode,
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

    handover = params.get("handover_mode")
    selection = params.get("selection") or {}
    if handover:
        label = selection.get("label") if target_query.startswith("#") else target_query
        if label and label not in classes:
            classes = [*classes, str(label)] if classes else ["bottle","cup","box","toy","tool","object"]
            if label not in classes:
                classes.append(str(label))
    settle_s = max(0.0, min(2.0, float(params.get("settle_s", 0.0) or 0.0)))
    if settle_s > 0.0 and not is_mock_sensors:
        time.sleep(settle_s)

    if isinstance(params.get("_capture"),tuple):
        frame = params["_capture"]
    elif bool(params.get("use_depth_fusion", False)) and hasattr(ctx.bridge, "read_camera_fused"):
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
    if handover:
        q = target_query.lower()
        if q.startswith("#"):
            matches = [o for o in objects if o.label == selection.get("label") and
                       np.linalg.norm(np.subtract(o.position_base_m, selection["position_base_m"])) < 0.022]
            if len(matches) == 1 and q != f"#{matches[0].obj_id}":
                matches = []
        else:
            matches = [o for o in objects if q and (q in o.label.lower() or q in o.color_tag.lower())]
        if len(matches) != 1 or ctx.belief.get_object_by_id_or_label(q) != matches[0]:
            return PluginResult(ok=False, error="handover_select_target",
                summary="请在递物卡中点选唯一目标，若编号变化请重新确认。未找到时调整视角重试。",
                data={"objects":[o.model_dump(mode="json") for o in objects]})
        if ctx.belief.held_object:
            return PluginResult(ok=False,error="already_holding",summary="夹爪已有物体，请重新发起递物，禁止重复抓取")
        if handover == "palm" and ctx.bridge.backend_name == "real" and ctx.execution_mode != ExecutionMode.REAL_DRY_RUN:
            from rebot_core.field_release import field_ready
            if not field_ready(ctx.profile,"palm_handover"):
                return PluginResult(ok=False,error="fixture_required",summary="尚未完成模拟手掌及承托夹具验收，仅可预演，未启动抓取")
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

    if isinstance(params.get("_geometry"), tuple):
        boxes.extend(params["_geometry"][0])
        spheres.extend(params["_geometry"][1])
    field = ObstacleField(
        frame_id="base_link",
        spheres=spheres,
        boxes=boxes,
        table_z_m=float(ctx.profile.primary_robot().safety_shield.table_z_m),
        seq=ctx.belief.obstacles.seq + 1,
        monotonic_ns=now_ns,
    )
    if ctx.execution_mode != ExecutionMode.REAL_DRY_RUN:
        ctx.bridge.write_obstacles(field)
    return PluginResult(
        ok=True,
        summary=f"Published ObstacleField ({len(spheres)} spheres, {len(boxes)} boxes) to L0 ShmWorldChannel",
        data={"sphere_count": len(spheres), "box_count": len(boxes), "obstacle_field": field.model_dump(mode="json")},
    )


def _fuse_multiview_objects(raw_groups: list[list[DetectedObject]], *, cluster_radius_m: float = 0.065) -> list[DetectedObject]:
    """Cluster & deduplicate multi-viewpoint 3D detections in base_link using confidence-weighted fusion."""
    clusters: list[list[DetectedObject]] = []
    for group in raw_groups:
        assigned = set()
        for obj in group:
            p = np.asarray(obj.position_base_m, dtype=np.float64)
            best_ci = -1
            best_d = float("inf")
            for ci, cl in enumerate(clusters):
                if ci in assigned or any(x.label.lower() != obj.label.lower() for x in cl):
                    continue
                c_pos = np.mean([np.asarray(x.position_base_m, dtype=np.float64) for x in cl], axis=0)
                d = float(np.linalg.norm(p - c_pos))
                if d > cluster_radius_m:
                    continue
                if d < best_d:
                    best_d = d
                    best_ci = ci
            if best_ci >= 0:
                clusters[best_ci].append(obj)
            else:
                best_ci = len(clusters)
                clusters.append([obj])
            assigned.add(best_ci)

    fused: list[DetectedObject] = []
    for idx, cl in enumerate(clusters, start=1):
        ws = np.array([max(0.1, float(x.confidence)) for x in cl], dtype=np.float64)
        ws /= ws.sum()
        pos = np.sum([w * np.asarray(x.position_base_m, dtype=np.float64) for w, x in zip(ws, cl)], axis=0)
        sx = max(float(x.size_3d_m[0]) for x in cl)
        sy = max(float(x.size_3d_m[1]) for x in cl)
        sz = max(float(x.size_3d_m[2]) for x in cl)
        best_obj = max(cl, key=lambda x: float(x.confidence))
        fused.append(
            DetectedObject(
                obj_id=idx,
                label=best_obj.label,
                color_tag=best_obj.color_tag,
                confidence=round(min(1.0, float(best_obj.confidence) + 0.03 * (len(cl) - 1)), 3),
                bbox_xyxy=best_obj.bbox_xyxy,
                position_base_m=(round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4)),
                size_3d_m=(round(sx, 4), round(sy, 4), round(sz, 4)),
                fragility_hint=best_obj.fragility_hint,
                freshness_s=0.0,
            )
        )
    return fused


def panoramic_scan_and_fuse(
    ctx: PluginExecutionContext,
    params: dict[str, Any],
) -> PluginResult:
    """Visit multiple taught/preset viewpoints, fuse 3D detections in base_link & publish L0 ObstacleField."""
    from rebot_core import SkillWorkspaceConfigStore

    cam_id = str(params.get("cam_id", "wrist_rgbd"))
    settle_s = float(np.clip(params.get("settle_s", 0.35), 0.0, 2.0))
    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
    if isinstance(params.get("viewpoints"), list) and params["viewpoints"]:
        viewpoints = [v for v in params["viewpoints"] if isinstance(v, dict) and isinstance(v.get("q_rad"), list) and len(v["q_rad"]) == 6]
    elif getattr(ctx, "skill_config_store", None) is not None:
        viewpoints = ctx.skill_config_store.list_panoramic_viewpoints(enabled_only=True)
    else:
        viewpoints = SkillWorkspaceConfigStore().list_panoramic_viewpoints(enabled_only=True)

    if not viewpoints:
        return PluginResult(ok=False, summary="全景扫描视点为空，请先通过自由拖动添加至少 1 个视点或恢复默认预设。", error="no_viewpoints")

    st0 = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    shadow_q: list[list[float]] = []
    if dry_run:
        prev = np.asarray(st0.q_act_rad, dtype=np.float64)
        for vp in viewpoints:
            q_vp = np.asarray(vp["q_rad"], dtype=np.float64)
            for k in range(1, 13):
                u = k / 12.0
                s = u * u * (3.0 - 2.0 * u)
                shadow_q.append([round(float(v), 5) for v in ((1.0 - s) * prev + s * q_vp)])
            prev = q_vp
        ctx.belief.set_shadow_trajectory(shadow_q, [])
        return PluginResult(ok=True,summary=f"仅预演 {len(viewpoints)} 个视点的路径，未采集点云或更新避障场。",
            data=dict(dry_run=True,viewpoint_count=len(viewpoints),viewpoint_reports=[],fused_count=0,
                      sphere_count=0,box_count=0),shadow_trajectory=shadow_q)

    from rebot_teleop_plugins.jog_controller import teleop_move_ready

    from .scene_map import SceneMap
    from rebot_grasp_plugins import ChainedPinocchioIK
    from rebot_contracts.camera_binding import bound_handeye
    robot = ctx.profile.primary_robot()
    if ctx.belief.held_object:
        return PluginResult(ok=False, summary="请先放下夹持物再扫描", error="holding")
    if ctx.bridge.backend_name == "real" and (ctx.bridge.mock_sensors or len(viewpoints)<2):
        return PluginResult(ok=False,summary="真机建模需要真实腕部 RGB-D 和至少两个视点",error="scan_preflight")
    if not ctx.bridge.mock_sensors:
        cam = next((c for c in ctx.profile.cameras if c.cam_id == cam_id and c.role=="eye_in_hand"),None)
        if not cam or robot.calibration_status.handeye_stale or not bound_handeye(ctx.profile,cam):
            return PluginResult(ok=False,summary="请先完成腕部相机手眼标定",error="unbound_camera")
        ik = ChainedPinocchioIK(ctx.profile)
        last = st0.q_act_rad
        for vp in viewpoints:
            if not ik.segment_clear(last, vp["q_rad"]):
                return PluginResult(ok=False,summary="视点间路径碰撞，请重新示教",error="unsafe_path")
            last = vp["q_rad"]
    scene = SceneMap(robot, ctx.bridge.mock_sensors)
    raw_groups: list[list[DetectedObject]] = []
    vp_reports: list[dict[str, Any]] = []
    ww = getattr(ctx, "world_watcher", None)
    ww_was_paused = False
    ww_cm: Any = nullcontext()
    if ww is not None and hasattr(ww, "suspend"):
        ww_cm = ww.suspend("panoramic_scan_fuse")
    elif ww is not None and hasattr(ww, "pause"):
        try:
            ww.pause("panoramic_scan_fuse")
            ww_was_paused = True
        except Exception:
            pass
    try:
        with ww_cm:
            for idx, vp in enumerate(viewpoints, start=1):
                if ctx.cancel_event.is_set():
                    return PluginResult(ok=False, summary="全景桌面扫描已被中止。", error="cancelled")
                vp_name = str(vp.get("name") or f"视点{idx}")
                ctx.log_fn("info", f"[全景扫描] 正在前往 {idx}/{len(viewpoints)}：{vp_name}")
                mv = teleop_move_ready(
                    ctx,
                    {
                        "q_target_rad": list(vp["q_rad"]),
                        "cbf_enabled": True, "gripper_deg": st0.gripper_deg, "require_arrival": True,
                        "max_speed_rad_s": float(params.get("max_speed_rad_s", 0.35)),
                        "settle_s": settle_s,
                    },
                )
                if not mv.ok:
                    return PluginResult(
                        ok=False,
                        summary=f"全景扫描前往「{vp_name}」失败：{mv.summary}",
                        error=mv.error or "viewpoint_move_failed",
                        data={"viewpoint_reports": vp_reports},
                    )
                frame = ctx.bridge.read_camera_fused(cam_id, frames=3, max_age_s=.2, require_all=True)
                state = ctx.bridge.read_joint_state()
                if not ctx.bridge.mock_sensors and (not state or np.max(np.abs(np.subtract(state.q_act_rad,vp["q_rad"])))>.05):
                    return PluginResult(ok=False,summary=f"视点 {idx} 未到位，未更新地图",error="arrival_failed")
                scene.add(frame,state)
                det = detect_scene_objects(ctx, {"cam_id": cam_id, "_capture": frame})
                if not det.ok:
                    return det
                found = list(ctx.belief.detected_objects)
                raw_groups.append(found)
                vp_reports.append({"name": vp_name, "detected": len(found)})
                ctx.log_fn("info", f"[全景扫描] {vp_name} 检出 {len(found)} 个物体")
            if ctx.cancel_event.is_set():
                return PluginResult(ok=False, summary="已取消扫描", error="cancelled")
            scene.fuse()
            fused = _fuse_multiview_objects(raw_groups, cluster_radius_m=float(params.get("cluster_radius_m", .065)))
            ctx.belief.update_detections(fused)
            trk = track_6d_eskf(ctx, {"alpha":.65,"beta":.15})
            ttl = float(params.get("box_ttl_s",35.))
            boxes,spheres = scene.geometry(fused,time.monotonic_ns()+int(ttl*1e9))
            obs = update_obstacle_field(ctx, {"box_ttl_s":ttl, "_geometry":(boxes,spheres)})
            if bool(params.get("return_to_observe", True)):
                ret = teleop_move_ready(ctx, {"use_vision_obs_pose": True, "max_speed_rad_s":.35,
                    "cbf_enabled":True,"gripper_deg":st0.gripper_deg,"require_arrival":True})
                if not ret.ok:
                    return ret
            if ctx.cancel_event.is_set():
                return PluginResult(ok=False, summary="已取消扫描", error="cancelled")
            scene.archive(obs.data["obstacle_field"], fused)
    except (ValueError, OSError, RuntimeError) as exc:
        return PluginResult(ok=False, summary=str(exc),error="scan_failed",data={"viewpoint_reports":vp_reports})
    finally:
        if ww_was_paused and hasattr(ww, "resume"):
            ww.resume()

    raw_total = sum(len(g) for g in raw_groups)
    return PluginResult(
        ok=True,
        summary=(
            f"已保存 {min(24000,len(scene.xyz))} 个彩色点，点击「查看建模结果」或打开 3D 数字孪生 → 场景建模 → 最近扫描。全景桌面扫描完成：{len(viewpoints)} 视角共检出 {raw_total} 次 → 融合去重 {len(fused)} 个物体，"
            f"已发布 {obs.data.get('sphere_count', 0)} 个 3D 避障球体 / {obs.data.get('box_count', 0)} 个盒体至 L0 CBF-QP。"
        ),
        data={
            "viewpoint_count": len(viewpoints),
            "raw_detection_total": raw_total,
            "fused_count": len(fused),
            "viewpoint_reports": vp_reports,
            "objects": [o.model_dump(mode="json") for o in fused],
            "tracks_count": len(trk.data.get("tracks", [])),
            "sphere_count": obs.data.get("sphere_count", 0),
            "box_count": obs.data.get("box_count", 0),
        },
    )


def track_6d_eskf(
    ctx: PluginExecutionContext,
    params: dict[str, Any],
) -> PluginResult:
    """Smooth 6D pose tracks via persistent 3D-associated constant-velocity SE(3) ESKF filter."""
    from rebot_core import EskfCoreTracker

    alpha = float(params.get("alpha", 0.65))
    beta = float(params.get("beta", 0.18))
    lead_s = float(params.get("lead_s", 0.25))
    tracker = getattr(ctx.belief, "_eskf_core_tracker", None)
    if tracker is None:
        tracker = EskfCoreTracker()
        setattr(ctx.belief, "_eskf_core_tracker", tracker)

    model_tracks, rich_tracks = tracker.update(
        list(ctx.belief.detected_objects),
        alpha=alpha,
        beta=beta,
        lead_s=lead_s,
    )
    ctx.belief.update_tracks(model_tracks)
    return PluginResult(
        ok=True,
        summary=f"已更新 {len(model_tracks)} 个 6D ESKF 持续追踪目标（3D 邻近匹配 + 速度预测）",
        data={
            "tracks": [t.model_dump(mode="json") for t in model_tracks],
            "rich_tracks": rich_tracks,
        },
    )


def eskf_session_control(
    ctx: PluginExecutionContext,
    params: dict[str, Any],
) -> PluginResult:
    """Start, stop, configure, or step a continuous 6D ESKF tracking session (read-only, never moves arm)."""
    action = str(params.get("action") or "start").strip().lower()
    session = getattr(ctx, "eskf_session", None)
    cfg_patch = {
        k: params[k]
        for k in ("cam_id", "target_query", "alpha", "beta", "lead_s", "hz", "preplan_grasp")
        if k in params and params[k] is not None
    }
    if session is not None:
        if action == "stop":
            st = session.stop()
            return PluginResult(ok=True, summary="已停止动态目标 6D ESKF 持续追踪会话。", data=st)
        if action == "config":
            st = session.configure(cfg_patch)
            return PluginResult(ok=True, summary="已更新 6D ESKF 追踪参数。", data=st)
        if action == "status":
            st = session.status_dict()
            return PluginResult(ok=True, summary=f"ESKF 状态：{'运行中' if st.get('active') else '已停止'}，追踪 {len(st.get('tracks', []))} 个目标", data=st)
        st = session.start(cfg_patch)
        # Perform one immediate synchronous tick so callers get instant feedback
        st = session.step_once()
        return PluginResult(
            ok=True,
            summary=f"已开启 6D ESKF 实时追踪会话（目标={st.get('target_query') or '自动锁定'}, 当前追踪 {len(st.get('tracks', []))} 个目标）",
            data=st,
        )

    # Standalone fallback when invoked without gateway session (multi-frame burst)
    burst = max(1, min(10, int(params.get("burst_frames", 3))))
    cam_id = str(params.get("cam_id", "wrist_rgbd"))
    query = str(params.get("target_query") or params.get("query") or "").strip()
    last_trk: PluginResult | None = None
    for i in range(burst):
        det_p: dict[str, Any] = {"cam_id": cam_id}
        if query:
            det_p["query"] = query
        detect_scene_objects(ctx, det_p)
        last_trk = track_6d_eskf(ctx, params)
        if i + 1 < burst:
            time.sleep(0.05)
    assert last_trk is not None
    return last_trk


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
                inputs=["cam_id", "query", "handover_mode", "selection", "conf_threshold", "iou_threshold", "classes", "settle_s", "use_depth_fusion", "depth_fusion_frames"],
                outputs=["objects", "target_object", "detector_backend"],
                risk_tier=RiskTier.L0_READONLY,
            ),
            detect_scene_objects,
        ),
        (
            PluginManifest(
                id="perception.panoramic_scan_fuse",
                version="0.1.0",
                domain="perception",
                archetype=PluginArchetype.SYNC_TOOL,
                description="Sweep multiple taught/preset viewpoints, fuse & deduplicate 3D detections in base_link, and publish unified CBF-QP ObstacleField.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["cam_id", "viewpoints", "settle_s", "cluster_radius_m", "box_ttl_s", "return_to_observe", "max_speed_rad_s"],
                outputs=["fused_count", "viewpoint_reports", "sphere_count", "box_count", "objects"],
                risk_tier=RiskTier.L2_REAL_MOTION,
                requires_lease=True,
            ),
            panoramic_scan_and_fuse,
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
                version="0.2.0",
                domain="perception",
                archetype=PluginArchetype.STREAMING_NODE,
                description="Track 6D object poses and velocities with 3D-associated constant-velocity SE(3) ESKF filtering.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["alpha", "beta", "lead_s"],
                outputs=["tracks", "rich_tracks"],
                risk_tier=RiskTier.L0_READONLY,
            ),
            track_6d_eskf,
        ),
        (
            PluginManifest(
                id="perception.eskf_session_control",
                version="0.1.0",
                domain="perception",
                archetype=PluginArchetype.STREAMING_NODE,
                description="Start, stop, configure, or step a continuous 6D ESKF tracking session with live velocity & lead-pose prediction.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["action", "cam_id", "target_query", "alpha", "beta", "lead_s", "hz", "preplan_grasp", "burst_frames"],
                outputs=["active", "tracks", "locked_track"],
                risk_tier=RiskTier.L0_READONLY,
            ),
            eskf_session_control,
        ),
    ]
    ids: list[str] = []
    for manifest, fn in specs:
        registry.register(CallablePlugin(manifest, fn))
        ids.append(manifest.id)
    return ids
