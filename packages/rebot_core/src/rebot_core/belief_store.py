"""Thread-safe hot scene BeliefStore shared by plugins, task graphs, Agent, and Web Studio."""

from __future__ import annotations

import math
import threading
import time
from typing import Any

from rebot_contracts import (
    CameraFrameMeta,
    DetectedObject,
    GraspCandidate,
    JointState,
    ObjectTrack6D,
    ObstacleField,
    SafetyStatus,
    TactileFrame,
)


class BeliefStore:
    """Authoritative hot scene state combining proprioception, vision, tactile, and planned shadow trajectories."""

    def __init__(self, robot_id: str = "b601_rs_primary") -> None:
        self.robot_id = robot_id
        self._lock = threading.RLock()
        self.joint_state = JointState(robot_id=robot_id)
        self.tactile = TactileFrame(robot_id=robot_id)
        self.safety = SafetyStatus(robot_id=robot_id)
        self.detected_objects: list[DetectedObject] = []
        self.tracks_6d: list[ObjectTrack6D] = []
        self.obstacles = ObstacleField()
        self.grasp_candidates: list[GraspCandidate] = []
        self.selected_grasp: GraspCandidate | None = None
        self.grasp_target_id: int | None = None
        self.grasp_target_label: str = ""
        self.held_object: str | None = None
        self.held_geometry = None
        self.shadow_trajectory: list[list[float]] = []
        self.shadow_tcp_path: list[list[float]] = []
        self.twin_rehearsal: dict[str, Any] | None = None
        self.camera_metas: dict[str, CameraFrameMeta] = {}
        self.active_graph: dict[str, Any] = {}
        self.vram_status: dict[str, Any] = {}
        self._detection_masks: dict[int, Any] = {}
        self._grasp_vis_snapshot: dict[str, Any] | None = None
        self.last_updated_ns: int = time.monotonic_ns()

    def update_joint_state(self, state: JointState) -> None:
        with self._lock:
            self.joint_state = state
            self.last_updated_ns = time.monotonic_ns()

    def update_tactile(self, frame: TactileFrame) -> None:
        with self._lock:
            self.tactile = frame
            self.last_updated_ns = time.monotonic_ns()

    def update_safety(self, status: SafetyStatus) -> None:
        with self._lock:
            self.safety = status
            self.last_updated_ns = time.monotonic_ns()

    def update_detections(self, objects: list[DetectedObject]) -> None:
        with self._lock:
            if self.grasp_target_id is not None:
                # A numeric detection ID can be reused by the next frame.
                # Invalidate cached poses and rehearsal together on identity
                # loss or physical drift (>2 cm position / >2.5 cm size), while
                # tolerating normal sub-centimeter real RGB-D jitter.
                def _same_physical_target(a: DetectedObject, b: DetectedObject) -> bool:
                    if a.label != b.label or a.color_tag != b.color_tag:
                        return False
                    pos_d = math.dist(a.position_base_m, b.position_base_m)
                    size_d = max(abs(x - y) for x, y in zip(a.size_3d_m, b.size_3d_m))
                    return pos_d <= 0.020 and size_d <= 0.025

                before = self.get_object_by_id_or_label(self.grasp_target_id)
                after = [o for o in objects if o.obj_id == self.grasp_target_id]
                if before is None or len(after) != 1 or not _same_physical_target(before, after[0]):
                    self.update_grasps([])
                    self.clear_twin_rehearsal()
                    self.clear_shadow_trajectory()
            self.detected_objects = list(objects)
            valid_ids = {int(o.obj_id) for o in self.detected_objects}
            for k in list(self._detection_masks.keys()):
                if k not in valid_ids:
                    self._detection_masks.pop(k, None)
            self.last_updated_ns = time.monotonic_ns()

    def update_detection_masks(self, masks: dict[int, Any]) -> None:
        with self._lock:
            self._detection_masks = {int(k): v for k, v in masks.items() if v is not None}

    def get_detection_mask(self, som_id: int) -> Any | None:
        with self._lock:
            return self._detection_masks.get(int(som_id))

    def get_all_detection_masks(self) -> dict[int, Any]:
        with self._lock:
            return dict(self._detection_masks)

    def clear_detection_masks(self) -> None:
        with self._lock:
            self._detection_masks.clear()

    def update_grasp_vis_snapshot(self, snapshot: dict[str, Any] | None) -> None:
        with self._lock:
            self._grasp_vis_snapshot = dict(snapshot) if snapshot is not None else None
            self.last_updated_ns = time.monotonic_ns()

    def get_grasp_vis_snapshot(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._grasp_vis_snapshot) if self._grasp_vis_snapshot is not None else None

    def update_tracks(self, tracks: list[ObjectTrack6D]) -> None:
        with self._lock:
            self.tracks_6d = list(tracks)
            self.last_updated_ns = time.monotonic_ns()

    def update_obstacles(self, field: ObstacleField) -> None:
        with self._lock:
            self.obstacles = field
            self.last_updated_ns = time.monotonic_ns()

    def update_grasps(
        self,
        candidates: list[GraspCandidate],
        selected: GraspCandidate | None = None,
        *,
        target_obj_id: int | None = None,
        target_label: str = "",
    ) -> None:
        with self._lock:
            self.grasp_candidates = list(candidates)
            self.selected_grasp = selected or (candidates[0] if candidates else None)
            self.grasp_target_id = int(target_obj_id) if candidates and target_obj_id is not None else None
            self.grasp_target_label = str(target_label) if candidates and target_label else ""
            self.last_updated_ns = time.monotonic_ns()

    def set_held_object(self, label: str | None) -> None:
        with self._lock:
            self.held_object = label
            self.held_geometry = None
            self.last_updated_ns = time.monotonic_ns()

    def set_shadow_trajectory(
        self,
        q_waypoints: list[list[float]],
        tcp_waypoints: list[list[float]] | None = None,
    ) -> None:
        with self._lock:
            self.shadow_trajectory = [[float(x) for x in q] for q in q_waypoints]
            self.shadow_tcp_path = (
                [[float(x) for x in p] for p in tcp_waypoints] if tcp_waypoints is not None else []
            )
            self.last_updated_ns = time.monotonic_ns()

    def clear_shadow_trajectory(self) -> None:
        with self._lock:
            self.shadow_trajectory = []
            self.shadow_tcp_path = []

    def set_twin_rehearsal(self, plan: dict[str, Any] | None) -> None:
        with self._lock:
            self.twin_rehearsal = dict(plan) if plan is not None else None
            self.last_updated_ns = time.monotonic_ns()

    def clear_twin_rehearsal(self) -> None:
        with self._lock:
            self.twin_rehearsal = None
            self.last_updated_ns = time.monotonic_ns()

    def select_grasp_by_id(self, grasp_id: str) -> GraspCandidate | None:
        gid = str(grasp_id or "").strip()
        if not gid:
            return None
        with self._lock:
            match = next((g for g in self.grasp_candidates if g.grasp_id == gid), None)
            if match is None:
                return None
            self.selected_grasp = match
            if self._grasp_vis_snapshot is not None:
                id_map = self._grasp_vis_snapshot.get("cand_id_to_gg_idx") or {}
                if gid in id_map and match.planner_layer == self._grasp_vis_snapshot.get("algorithm"):
                    self._grasp_vis_snapshot["selected_grasp_idx"] = int(id_map[gid])
            self.last_updated_ns = time.monotonic_ns()
            return match

    def update_camera_meta(self, meta: CameraFrameMeta) -> None:
        with self._lock:
            self.camera_metas[meta.cam_id] = meta

    def update_active_graph(self, graph_state: dict[str, Any]) -> None:
        with self._lock:
            self.active_graph = dict(graph_state)
            self.last_updated_ns = time.monotonic_ns()

    def update_vram_status(self, status: dict[str, Any]) -> None:
        with self._lock:
            self.vram_status = dict(status)

    def get_object_by_id_or_label(self, query: str | int) -> DetectedObject | None:
        with self._lock:
            if isinstance(query, int):
                for obj in self.detected_objects:
                    if obj.obj_id == query:
                        return obj
                return None
            q = str(query).strip().lower()
            if not q:
                return self.detected_objects[0] if self.detected_objects else None
            if q.startswith("#") and q[1:].isdigit():
                return self.get_object_by_id_or_label(int(q[1:]))
            if q.isdigit():
                return self.get_object_by_id_or_label(int(q))
            for obj in self.detected_objects:
                if q == obj.label.lower() or q in obj.label.lower() or q in obj.color_tag.lower():
                    return obj
            return None

    def snapshot_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "robot_id": self.robot_id,
                "joint_state": self.joint_state.model_dump(mode="json"),
                "tactile": self.tactile.model_dump(mode="json"),
                "safety": self.safety.model_dump(mode="json"),
                "detected_objects": [o.model_dump(mode="json") for o in self.detected_objects],
                "tracks_6d": [t.model_dump(mode="json") for t in self.tracks_6d],
                "obstacles": self.obstacles.model_dump(mode="json"),
                "grasp_candidates": [g.model_dump(mode="json") for g in self.grasp_candidates[:20]],
                "selected_grasp": self.selected_grasp.model_dump(mode="json") if self.selected_grasp else None,
                "held_object": self.held_object,
                "shadow_trajectory": self.shadow_trajectory,
                "shadow_tcp_path": self.shadow_tcp_path,
                "twin_rehearsal": self.twin_rehearsal,
                "camera_metas": {k: v.model_dump(mode="json") for k, v in self.camera_metas.items()},
                "active_graph": self.active_graph,
                "vram_status": self.vram_status,
                "last_updated_ns": self.last_updated_ns,
            }

    def scene_summary_text(self) -> str:
        with self._lock:
            lines = [
                f"Robot: {self.robot_id} | mode={self.safety.active_mode.name} | enabled={self.safety.motors_enabled} | estop={self.safety.estop_latched}",
                f"TCP (m): ({self.joint_state.tcp_pos_m[0]:.3f}, {self.joint_state.tcp_pos_m[1]:.3f}, {self.joint_state.tcp_pos_m[2]:.3f}) | gripper={self.joint_state.gripper_deg:.1f}deg | held={self.held_object or 'none'}",
                f"Tactile: total={self.tactile.total_force_adc:.0f} peak={self.tactile.peak_cell_adc:.0f} slip={self.tactile.slip_detected} tier={self.tactile.force_tier}",
            ]
            if self.detected_objects:
                lines.append("Detected objects:")
                for o in self.detected_objects:
                    lines.append(
                        f"  [#{o.obj_id}] {o.label} (color={o.color_tag}, conf={o.confidence:.2f}, "
                        f"pos=({o.position_base_m[0]:.3f},{o.position_base_m[1]:.3f},{o.position_base_m[2]:.3f})m, "
                        f"size=({o.size_3d_m[0]*100:.1f}x{o.size_3d_m[1]*100:.1f}x{o.size_3d_m[2]*100:.1f})cm, "
                        f"hint={o.fragility_hint})"
                    )
            else:
                lines.append("Detected objects: none currently cached.")
            if self.obstacles.spheres or self.obstacles.boxes:
                lines.append(
                    f"Obstacles: {len(self.obstacles.spheres)} spheres, {len(self.obstacles.boxes)} boxes"
                )
            return "\n".join(lines)
