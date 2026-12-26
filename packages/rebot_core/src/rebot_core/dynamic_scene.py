"""One owner for wrist perception. No device access or motion leases here."""

from __future__ import annotations

import time
import copy
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from rebot_contracts import ObjectTrack6D, v13
from rebot_contracts.env_guard import get_assets_root, resolve_asset_path
from .se3_eskf import rotmat_to_quat, quat_to_rpy_deg


class DynamicSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    tracking_mode: Literal["model_free", "foundationpose"] = "model_free"
    target: str = Field("", max_length=100)
    container: str = Field("", max_length=100)
    display_mode: Literal["simple", "full", "debug"] = "full"
    backend: Literal["auto", "aruco", "icp", "pca_icp", "yoloe_icp", "foundationpose"] = "auto"
    mesh_path: str = ""
    attach_mode: Literal["xy_only", "xy_yaw", "se3"] = "xy_yaw"
    placement: Literal["container", "fixed", "taught", "soft"] = "container"
    place_xyz: tuple[float, float, float] | None = None
    lead_s: float = Field(0.20, ge=0, le=0.6)
    speed: float = Field(0.18, ge=0.05, le=0.35)
    margin: float = Field(0.045, ge=0.042, le=0.10)
    force_tier: Literal["inherit", "auto", "L1_ultra_fragile", "L2_fragile", "L3_soft", "L4_standard"] = "L4_standard"
    detection_conf: float = Field(0.25, ge=0.15, le=0.90)
    max_tilt_deg: float = Field(30, ge=0, le=45)
    pregrasp_m: float = Field(0.08, ge=0.05, le=0.14)
    marker_id: int = Field(0, ge=0, le=49)
    marker_size_m: float = Field(0.10, ge=0.01, le=0.30)
    layers: list[Literal["depth", "obstacles", "pose", "masks", "path", "tactile"]] = Field(
        default_factory=lambda: ["depth", "obstacles", "pose", "masks", "path", "tactile"]
    )
    target_uv: tuple[float, float] | None = None
    container_uv: tuple[float, float] | None = None

    @field_validator("target_uv", "container_uv")
    @classmethod
    def image_point(cls, value):
        if value is not None and any(not 0 <= x <= 1 for x in value):
            raise ValueError("选点不在相机画面内")
        return value


def frame_geometry(meta):
    K = np.array([[meta.fx, 0, meta.cx], [0, meta.fy, meta.cy], [0, 0, 1]], float)
    T = np.asarray(meta.t_cam2base_flat16, float).reshape(4, 4)
    if (
        not np.isfinite(K).all()
        or min(meta.fx, meta.fy) <= 0
        or not np.isfinite(T).all()
        or not np.allclose(T[3], [0, 0, 0, 1])
        or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=0.001)
        or np.linalg.det(T[:3, :3]) < 0.999
        or np.allclose(T, np.eye(4))
    ):
        raise ValueError("无有效相机外参，仅显示原始图像")
    return K, T


def scene_config(robot, settings, fp_url, *, v13_pads=False, readonly_tracking=False):
    from .dynamic_cbf.config import load_config
    from .dynamic_cbf.avoidance import ArmKinematics

    cfg = load_config()
    a = get_assets_root() / "models/vision"
    cfg.tracker["yoloe_icp"].update(model_path=str(a / "yoloe-26l-seg.pt"), text_encoder_dir=str(a))
    cfg.tracker["aruco"].update(marker_id=settings.marker_id, marker_length_m=settings.marker_size_m)
    cfg.tracker["foundationpose"].update(
        endpoint_url=fp_url, mesh_name=Path(settings.mesh_path).stem or "target_box"
    )
    if settings.mesh_path and settings.tracking_mode == "foundationpose":
        cfg.tracker["icp"]["cad_mesh_path"] = settings.mesh_path
    cfg.anygrasp.sdk_root = str(a / "anygrasp_sdk")
    cfg.anygrasp.rebot_grasp_root = str(a)
    cfg.robot.urdf_path = str(resolve_asset_path(robot.assets.urdf))
    cfg.robot.ee_frame = robot.assets.tcp_frame
    cfg.robot.max_joint_vel_rad_s = settings.speed
    cfg.robot.ready_q = np.asarray(robot.home_joints_rad) + robot.joint_offset_rad
    cfg.robot.gripper_open_rad = np.deg2rad(robot.end_effector.open_deg)
    cfg.robot.gripper_angle_open_rad = cfg.robot.gripper_open_rad
    cfg.robot.gripper_close_rad = np.deg2rad(robot.end_effector.closed_deg)
    if v13_pads:
        # SEN0705 contact centre is 11.56 mm forward of the gripper_end frame.
        cfg.anygrasp.insertion_depth_m -= 0.01156
    cfg.place.enabled = True
    cfg.anygrasp.max_tilt_deg = settings.max_tilt_deg
    cfg.anygrasp.pregrasp_offset_m = settings.pregrasp_m
    cfg.intercept.min_lead_time_s = min(settings.lead_s, cfg.intercept.min_lead_time_s)
    cfg.intercept.max_lead_time_s = settings.lead_s
    sh = robot.safety_shield
    lo = np.array(sh.workspace_min_m, dtype=float)
    hi = np.array(sh.workspace_max_m, dtype=float)
    if readonly_tracking:
        # Expand lateral margin and relax tabletop floor for read-only 6D tracking preview.
        lo[0] -= 0.18
        lo[1] -= 0.18
        hi[0] += 0.18
        hi[1] += 0.18
        lo[2] = min(lo[2], sh.table_z_m - 0.015)
    else:
        lo[2] = max(lo[2], sh.table_z_m + sh.table_clearance_m)
    cfg.intercept.target_workspace_min_m = lo.copy()
    cfg.intercept.target_workspace_max_m = hi.copy()
    # Keep the tabletop planner's vertical approach clearance, with the Hub's
    # actual lateral workspace throughout grasp, placement and A*.
    for workspace in (cfg.place, cfg.path_planner):
        floor = workspace.workspace_min_m[2]
        workspace.workspace_min_m = lo.copy()
        workspace.workspace_min_m[2] = max(lo[2], floor)
        workspace.workspace_max_m = hi.copy()
    cfg.anygrasp.base_workspace_min_m = lo.copy()
    cfg.anygrasp.base_workspace_max_m = hi.copy()
    cfg.cbf_qp.obstacle_safety_margin_m = settings.margin
    cfg.obstacle_field.table_z_m = sh.table_z_m
    # Points beyond the TCP workspace may still collide with a rail, camera or elbow.
    cfg.obstacle_field.workspace_min_m = np.minimum(cfg.obstacle_field.workspace_min_m, lo - 0.15)
    cfg.obstacle_field.workspace_max_m = np.maximum(cfg.obstacle_field.workspace_max_m, hi + 0.15)
    kin = ArmKinematics(cfg.robot.urdf_path, cfg.robot.ee_frame, control_points=cfg.cbf_qp.control_points)
    cfg.robot.q_lower, cfg.robot.q_upper = kin.q_lower.copy(), kin.q_upper.copy()
    return cfg, kin


def heatmaps(image, frame):
    if not frame or not frame.sensor_ok or not 0 <= time.monotonic_ns() - frame.monotonic_ns < 200_000_000:
        return
    for i, pad in enumerate([frame.left_4x8, frame.right_4x8]):
        values = np.asarray(pad, float)
        heat = cv2.applyColorMap(
            np.clip(values * 255 / max(256, values.max()), 0, 255).astype("uint8"), cv2.COLORMAP_TURBO
        )
        x = image.shape[1] - 174 + i * 84
        if x >= 0 and image.shape[0] >= 116:
            image[76:116, x : x + 80] = cv2.resize(heat, (80, 40), interpolation=cv2.INTER_NEAREST)


class DynamicScene:
    """Run on the perception thread. Retain only one timestamped result."""

    def __init__(self, profile, settings, meta, fp_url, dynamic=False):
        from .dynamic_cbf.perception import PerceptionModule, CameraCalibration
        from .dynamic_cbf.avoidance import ObstacleAvoidanceModule
        from .dynamic_cbf.planning import VoxelPathPlanner
        from .dynamic_cbf.grasping import GraspingModule
        from .dynamic_cbf.placement import PlacementModule

        self.robot = profile.primary_robot()
        self.settings, self.dynamic = settings, dynamic
        self.cfg, self.kin = scene_config(
            self.robot, settings, fp_url, v13_pads=v13.installed(profile), readonly_tracking=(not dynamic)
        )
        K, _ = frame_geometry(meta)
        self.K = K
        calib = CameraCalibration(K, np.zeros((1, 5)), (meta.width, meta.height), np.eye(4))
        # Strict two-mode split:
        # - model_free: pure YOLOE-seg + depth OBB/PCA-ICP (or ArUco), NEVER queries FoundationPose.
        # - foundationpose: pure FoundationPose, NO silent fallback to ICP.
        if settings.tracking_mode == "foundationpose":
            self.kind = "foundationpose"
        else:
            self.kind = "aruco" if settings.backend == "aruco" else "yoloe_icp"
            # Ensure model_free never carries a stale CAD mesh path into ICP
            self.cfg.tracker["icp"].pop("cad_mesh_path", None)
        names = {
            "玩具": "toy",
            "盒子": "box",
            "收纳盒": "bin",
            "瓶子": "bottle",
            "杯子": "cup",
            "积木": "block",
            "碗": "bowl",
            "托盘": "tray",
        }
        target = names.get(settings.target.strip(), settings.target.strip()).lower()
        container = names.get(settings.container.strip(), settings.container.strip()).lower()
        boxes = None
        if dynamic and settings.placement == "container":
            boxes = [container] if container else ["box", "bin", "bowl", "tray"]
            if target and target in boxes:
                raise ValueError("请区分抓取物与容器类别")
        targets = (
            [target]
            if target
            else [
                label
                for label in (
                    "toy",
                    "block",
                    "bottle",
                    "cup",
                    "mug",
                    "can",
                    "box",
                    "ball",
                    "apple",
                    "orange",
                    "banana",
                    "mouse",
                    "remote",
                    "phone",
                    "tool",
                    "object",
                )
                if label not in (boxes or [])
            ]
        )

        def detect(bgr):
            from rebot_perception_plugins.yoloe_detector import get_yoloe_detector

            objects = get_yoloe_detector().predict(
                bgr,
                targets + (boxes or []),
                min(0.18, settings.detection_conf)
                if self.perception.ekf.initialized and not self.dynamic
                else settings.detection_conf,
                input_is_rgb=False,
            )
            return [(o["label"], o["confidence"], o["mask"].astype(np.uint8) * 255) for o in objects]

        self.cfg.tracker["yoloe_icp"]["detector_fn"] = detect
        # Strict mode isolation: FoundationPose NEVER silently falls back to ICP.
        self.cfg.tracker["foundationpose"]["fallback_to_icp"] = False
        self.perception = PerceptionModule.from_config(
            self.cfg,
            calib,
            self.kind,
            target_classes=targets,
            container_classes=boxes,
            use_async_worker=False,
        )
        detector = getattr(self.perception.tracker, "mask_detector", None) or self.perception.tracker
        detector.acquire_conf = settings.detection_conf
        detector.target_uv = settings.target_uv
        detector.container_uv = settings.container_uv
        self.shield = ObstacleAvoidanceModule.from_config(self.cfg, self.kin)
        self.paths = VoxelPathPlanner.from_config(self.cfg, self.kin)
        self.grasp = GraspingModule.from_config(
            self.cfg, self.kin, tracker_type=self.kind, enabled=dynamic, attach_mode=settings.attach_mode
        )
        self.place = PlacementModule.from_config(
            self.cfg,
            self.kin,
            container_classes=boxes,
            place_xyz=settings.place_xyz if settings.placement != "container" else None,
        )
        self.payload_size = None
        self.last = None
        self.track_id = 1
        self._frame_time = -float("inf")
        self._verification = None
        self._verified_frames = 0
        self.plan_path = None
        self.last_seen = None
        self.frames = 0
        self.last_container = None
        self.phase = ""
        if dynamic:
            if settings.placement != "container" and settings.place_xyz:
                self.place.verify_fixed_plan()
            self.grasp.start()

    def force_reregister(self):
        fn = getattr(self.perception.tracker, "force_reregister", None)
        if callable(fn):
            fn()
        self.last = self.plan_path = self.last_container = None
        self._verification = None
        self.grasp.reset()
        self.place.reset_cycle()
        self.paths.reset()
        self.perception.ekf.reset()
        self.last_seen = None
        self.track_id += 1

    def close(self):
        self.grasp.stop()
        self.perception.stop()
        close = getattr(self.perception.tracker, "close", None)
        if close:
            close()
        self.paths.stop()

    def update(self, frm, st, tactile, fps, *, defer_hud=False):

        rgb, depth, meta = frm
        K, T = frame_geometry(meta)
        if not np.allclose(K, self.K):
            raise ValueError("相机内参变化，请重启追踪")
        if (
            depth is None
            or rgb.shape[:2] != depth.shape
            or np.count_nonzero(np.isfinite(depth) & (depth > 0)) < 100
        ):
            raise ValueError("RGB-D 深度无效")
        now = meta.monotonic_ns * 1e-9
        if not np.isfinite(now) or now <= self._frame_time:
            raise ValueError("相机时间戳乱序或重复")
        self._frame_time = now
        q = np.array(st.q_act_rad) + self.robot.joint_offset_rad
        ee = self.kin.get_ee_pose(q)
        dq = max(map(abs, st.dq_act_rad_s))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        mm = np.clip(np.nan_to_num(depth) * 1000, 0, 65535).astype(np.uint16)
        s, pm = self.settings, self.perception
        if (
            self.payload_size is None
            and self.last_seen is not None
            and now - self.last_seen > (0.5 if self.dynamic else (1.5 if self.kind == "foundationpose" else 0.8))
        ):
            # A new ESKF must not silently acquire a different same-class object.
            previous = (pm.last_det_label, pm.ekf.get_state().p.copy())
            self.last = None
            self._verification = previous
            self._verified_frames = 0
            pm.reset()
            semantic = getattr(pm.tracker, "mask_detector", None) or pm.tracker
            if previous[0] and hasattr(semantic, "_reacquire"):
                semantic._reacquire = previous
            self.grasp.reset()
            self.place.reset_cycle()
            self.last_seen = None
            self.last_container = None
            self.plan_path = None
            self.track_id += 1
        inference_start = time.perf_counter()
        pm.predict_ekf(now)
        res = pm.update_frame(bgr, mm, T, ee[2, 3], now, arm_dq_max=dq)
        tracker_ms = 1000*(time.perf_counter()-inference_start)
        self.frames += 1
        semantic = getattr(pm.tracker, "mask_detector", None) or pm.tracker
        if not res.success and getattr(semantic, "_reacquire", None) is not None and res.all_detections:
            res.failure_reason = "未确认原目标，请重新点选后更新追踪"
        measured = bool(res.success and pm.ekf.initialized and pm.ekf.last_update_time == now)
        # A prediction is display-only. Drop the entire grasp generation at
        # the first rejected innovation, before the next inference can run.
        if not measured and self._verification is None and pm.ekf.get_state().consecutive_rejects > 0:
            previous = (pm.last_det_label, pm.ekf.get_state().p.copy())
            self.force_reregister()
            self._verification = previous
            self._verified_frames = 0
            semantic._reacquire = previous
            res.failure_reason = "未确认原目标，异常测量，旧规划已失效"
        if self._verification is not None:
            label, anchor = self._verification
            if measured and (not label or (res.label or pm.last_det_label) == label) and (
                    np.linalg.norm(pm.ekf.get_state().p - anchor) <= 0.06):
                self._verified_frames += 1
            else:
                self._verified_frames = 0
                pm.ekf.reset()
                semantic._reacquire = self._verification
            if self._verified_frames < 3:
                measured = False
                res.failure_reason = "未确认原目标，请重新点选或等待连续三帧核验"
            else:
                self._verification = None
        if measured:
            self.last_seen = now
            detector = getattr(pm.tracker, "mask_detector", None) or pm.tracker
            detector.target_uv = None
            detector._reacquire = None
        ambiguous = str(res.failure_reason or "").startswith(("同类目标", "未确认原目标"))
        valid = not ambiguous and self.last_seen is not None and 0 <= now - self.last_seen <= (0.25 if self.dynamic else 0.50)
        state = pm.ekf.get_state() if valid else None
        pred = pm.ekf.predict_pose(s.lead_s)[0] if valid else None
        pos = state.p if valid else None
        payload = self.payload_size
        held = payload is not None
        # Standalone viewing can omit the obstacle overlay. Dynamic tasks always
        # build fresh collision data, irrespective of the user's display settings.
        obs = points = None
        if self.dynamic or "obstacles" in s.layers:
            sphere = (ee[:3, 3], float(np.linalg.norm(payload) * 0.5 + 0.01)) if held else None
            memory = self.paths.get_static_memory_points(timestamp_s=now)
            obs = self.shield.update_from_depth(
                mm,
                K,
                T,
                q,
                now,
                color_bgr=bgr,
                T_ee=ee,
                target_pos_base=pos if measured else None,
                target_radius_m=res.object_radius_m,
                target_top_z_m=res.object_top_z_m,
                check_rgb_motion=True,
                is_holding=held,
                remembered_static_points_base=memory,
                payload_control_sphere=sphere,
            )
            field = obs.obs_query
            points = field.obstacle_points_base
            self.paths.update_obstacles(
                points,
                field.obstacle_velocities_base,
                now,
                p_ee=ee[:3, 3],
                cam_pos_base=T[:3, 3],
                is_holding=held,
                held_object_size_m=payload,
                allow_persist=not held,
                min_persist_hits=3,
                carve_depth_info=(mm, K, T, self.cfg.camera.depth_min_m),
            )
        plan = place = grasp_pose = pre = None
        if self.dynamic and (measured or held) and not obs.near_lens_occluded:
            place = self.place.update_from_detection(
                res, mm, K, T, ee[2, 3], target_pos_base=pos, corridor_clear=obs.corridor_clear, arm_dq_max=dq
            )
            if s.placement == "container":
                if res.container_mask_u8 is not None and place and res.container_conf >= 0.32:
                    self.last_container = now
                    detector = getattr(pm.tracker, "mask_detector", None) or pm.tracker
                    detector.container_uv = None
                if self.last_container is None or now - self.last_container > 0.25:
                    place = None
        if self.dynamic and measured and not held and not obs.near_lens_occluded:
            self.grasp.record_corridor_frame(T, mm, corridor_clear=obs.corridor_clear)
            plan = self.grasp.maybe_plan(
                mm,
                K,
                T,
                q,
                pm.ekf,
                now,
                mask_u8=res.mask_u8,
                dyn_target_top_z_m=res.object_top_z_m,
                obstacle_points_base=points,
                corridor_clear=obs.corridor_clear,
                ee_z_m=ee[2, 3],
            )
            if plan:
                grasp_pose, pre = plan.compute_dynamic_poses(
                    pred,
                    self.cfg.intercept.target_workspace_min_m,
                    self.cfg.intercept.target_workspace_max_m,
                    self.cfg.obstacle_field.table_z_m + 0.015,
                    obj_vel_base=state.v,
                )
        # Publish as one generation. Control reads a private EKF state and never
        # waits for the next frame's neural inference or modifies perception FK.
        self.last = dict(
            seq=meta.seq,
            ts=now,
            q=q,
            measured=measured,
            obs=obs,
            points=points,
            place=place,
            ekf=copy.deepcopy(pm.ekf) if self.dynamic else None,
            payload=held,
            grasp=grasp_pose,
            pre=pre,
            plan=plan,
            track=self.track_id,
            pred=pred,
            target_pos=pos,
            target_top_z_m=res.object_top_z_m,
            extents=pm.last_obb_extents_m,
            source=res.source,
        )
        # Detached visual data only. Control consumes self.last and never the display cache.
        sample = dict(
            seq=meta.seq,
            ts=now,
            measured=measured,
            track=self.track_id,
            source=res.source or self.kind,
            kind=self.kind,
            phase=self.phase,
            count=self.frames,
            hits=pm.tracker_hits,
            tracker_ms=round(tracker_ms, 2),
            pose_backend_ms=round(res.latency_ms, 2),
            label=res.label or pm.last_det_label or self.kind,
            conf=float(res.confidence),
            res=res,
            mask=res.mask_u8,
            ekf=copy.deepcopy(pm.ekf) if measured else None,
            extents=copy.deepcopy(pm.last_obb_extents_m),
            gray=cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
            K=K,
            T=T,
            ee_z=ee[2, 3],
            dq=dq,
            clearance=obs.min_clearance_m if obs else float("inf"),
            obstacles=points,
            boxes=list(self.paths.obstacle_boxes) if obs else [],
            place=place,
            grasp=grasp_pose,
            plan=plan,
            path=self.plan_path,
            grasp_status=self.grasp.status_text,
            dynamic=self.dynamic,
            was_register=bool(getattr(res, "was_register", False)),
            fp_registered=bool(getattr(pm.tracker, "_registered", False)),
        )
        tracks, rich = [], []
        if valid:
            quat = rotmat_to_quat(state.R)
            tr = ObjectTrack6D(
                obj_id=self.track_id,
                label=res.label or pm.last_det_label or self.kind,
                position_m=state.p,
                quat_wxyz=quat,
                linear_vel_m_s=state.v,
                angular_vel_rad_s=state.omega_world,
                confidence=res.confidence if measured else 0,
                monotonic_ns=meta.monotonic_ns,
            )
            tracks.append(tr)
            rich.append(
                dict(
                    **tr.model_dump(),
                    track_id=self.track_id,
                    position_base_m=state.p.tolist(),
                    speed_m_s=float(np.linalg.norm(state.v)),
                    rpy_deg=np.asarray(quat_to_rpy_deg(quat)).tolist(),
                    lead_position_m=pred[:3, 3].tolist(),
                    pose_source=res.source or self.kind,
                    coasting=not measured,
                )
            )
        if defer_hud:
            return tracks, rich, sample
        from .tracking_hud import TrackingHud

        if not hasattr(self, "_manual_hud"):
            self._manual_hud = TrackingHud(s)
        return tracks, rich, self._manual_hud.render(frm, sample, tactile, fps)
