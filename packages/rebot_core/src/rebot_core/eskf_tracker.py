"""Persistent 3D-associated constant-velocity SE(3) ESKF tracker & live background session."""

from __future__ import annotations

import copy
import math
import threading
import time
from typing import Any

import numpy as np
from rebot_contracts import ControlMode, DetectedObject, ExecutionMode, ObjectTrack6D


class EskfCoreTracker:
    """Multi-object constant-velocity 3D/6D alpha-beta ESKF with 3D nearest-neighbor association."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._next_track_id = 1
        self._tracks: dict[int, dict[str, Any]] = {}

    def reset(self) -> None:
        with self._lock:
            self._tracks.clear()
            self._next_track_id = 1

    def update(
        self,
        objects: list[DetectedObject],
        *,
        now_ns: int | None = None,
        alpha: float = 0.65,
        beta: float = 0.18,
        lead_s: float = 0.25,
        max_assoc_dist_m: float = 0.14,
        coast_ttl_s: float = 1.0,
    ) -> tuple[list[ObjectTrack6D], list[dict[str, Any]]]:
        t_ns = int(now_ns if now_ns is not None else time.monotonic_ns())
        a = float(np.clip(alpha, 0.10, 0.98))
        b = float(np.clip(beta, 0.0, 0.80))
        lead = float(np.clip(lead_s, 0.0, 1.0))

        with self._lock:
            # 1. Predict all existing tracks forward to t_ns
            preds: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
            for tid, tr in self._tracks.items():
                dt = max(0.005, min(1.0, (t_ns - int(tr["last_ns"])) * 1e-9))
                p_pred = tr["pos"] + tr["vel"] * dt
                v_pred = tr["vel"] * math.exp(-dt / 1.5)  # gentle velocity damping
                preds[tid] = (p_pred, v_pred, dt)

            # 2. Compute pairwise 3D + label cost matrix and greedy minimum-cost match
            pairs: list[tuple[float, int, int]] = []
            for oi, obj in enumerate(objects):
                op = np.asarray(obj.position_base_m, dtype=np.float64)
                lbl_o = obj.label.strip().lower()
                for tid, tr in self._tracks.items():
                    p_pred, _, _ = preds[tid]
                    dist = float(np.linalg.norm(op - p_pred))
                    if dist > max_assoc_dist_m:
                        continue
                    lbl_t = str(tr["label"]).strip().lower()
                    bonus = 0.0 if (lbl_o == lbl_t or lbl_o in lbl_t or lbl_t in lbl_o) else 0.045
                    if dist + bonus <= max_assoc_dist_m + 0.02:
                        pairs.append((dist + bonus, oi, tid))
            pairs.sort(key=lambda x: x[0])

            matched_obj: set[int] = set()
            matched_trk: set[int] = set()
            for _, oi, tid in pairs:
                if oi in matched_obj or tid in matched_trk:
                    continue
                matched_obj.add(oi)
                matched_trk.add(tid)
                obj = objects[oi]
                op = np.asarray(obj.position_base_m, dtype=np.float64)
                p_pred, v_pred, dt = preds[tid]
                resid = op - p_pred
                p_new = p_pred + a * resid
                v_new = v_pred + (b / max(dt, 0.02)) * resid
                spd = float(np.linalg.norm(v_new))
                if spd > 1.0:
                    v_new *= 1.0 / spd
                tr = self._tracks[tid]
                tr["pos"] = p_new
                tr["vel"] = v_new
                tr["label"] = obj.label
                tr["color_tag"] = obj.color_tag
                tr["bbox_xyxy"] = tuple(float(v) for v in obj.bbox_xyxy)
                tr["conf"] = round(min(1.0, 0.55 * float(tr["conf"]) + 0.45 * float(obj.confidence)), 3)
                tr["last_ns"] = t_ns
                tr["last_seen_ns"] = t_ns
                tr["hits"] = int(tr["hits"]) + 1
                tr["coasting"] = False
                tr["obj_id"] = int(obj.obj_id)

            # 3. Create new tracks for unmatched detections
            for oi, obj in enumerate(objects):
                if oi in matched_obj:
                    continue
                tid = self._next_track_id
                self._next_track_id += 1
                self._tracks[tid] = {
                    "track_id": tid,
                    "obj_id": int(obj.obj_id),
                    "label": obj.label,
                    "color_tag": obj.color_tag,
                    "bbox_xyxy": tuple(float(v) for v in obj.bbox_xyxy),
                    "pos": np.asarray(obj.position_base_m, dtype=np.float64),
                    "vel": np.zeros(3, dtype=np.float64),
                    "conf": round(float(obj.confidence), 3),
                    "last_ns": t_ns,
                    "last_seen_ns": t_ns,
                    "hits": 1,
                    "coasting": False,
                }

            # 4. Coast unmatched existing tracks briefly before expiring
            expired: list[int] = []
            for tid, tr in self._tracks.items():
                if tid in matched_trk:
                    continue
                if tr["last_seen_ns"] == t_ns:
                    continue
                miss_s = (t_ns - int(tr["last_seen_ns"])) * 1e-9
                if miss_s > coast_ttl_s:
                    expired.append(tid)
                else:
                    p_pred, v_pred, _ = preds[tid]
                    tr["pos"] = p_pred
                    tr["vel"] = v_pred
                    tr["last_ns"] = t_ns
                    tr["coasting"] = True
                    tr["conf"] = round(max(0.15, float(tr["conf"]) * 0.92), 3)
            for tid in expired:
                self._tracks.pop(tid, None)

            # 5. Serialize outputs
            model_tracks: list[ObjectTrack6D] = []
            rich_tracks: list[dict[str, Any]] = []
            for tid, tr in sorted(self._tracks.items()):
                p = tr["pos"]
                v = tr["vel"]
                p_lead = p + v * lead
                speed = float(np.linalg.norm(v))
                model_tracks.append(
                    ObjectTrack6D(
                        obj_id=tid,
                        label=str(tr["label"]),
                        position_m=(round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)),
                        linear_vel_m_s=(round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)),
                        confidence=float(tr["conf"]),
                        monotonic_ns=t_ns,
                    )
                )
                rich_tracks.append(
                    {
                        "track_id": tid,
                        "obj_id": int(tr["obj_id"]),
                        "label": str(tr["label"]),
                        "color_tag": str(tr["color_tag"]),
                        "position_m": [round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)],
                        "linear_vel_m_s": [round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)],
                        "predicted_pos_m": [round(float(p_lead[0]), 4), round(float(p_lead[1]), 4), round(float(p_lead[2]), 4)],
                        "speed_m_s": round(speed, 4),
                        "bbox_xyxy": [round(float(x), 1) for x in tr["bbox_xyxy"]],
                        "confidence": float(tr["conf"]),
                        "hits": int(tr["hits"]),
                        "coasting": bool(tr["coasting"]),
                    }
                )
            return model_tracks, rich_tracks


class EskfTrackerSession:
    """Continuous background 6D ESKF tracking session (read-only planning, never moves arm)."""

    def __init__(
        self,
        *,
        registry: Any,
        bridge: Any,
        belief: Any,
        profile: Any,
        vram: Any,
        vision_config_store: Any = None,
        should_yield_fn: Any = None,
    ) -> None:
        self.registry = registry
        self.bridge = bridge
        self.belief = belief
        self.profile = profile
        self.vram = vram
        self.vision_config_store = vision_config_store
        self._should_yield_fn = should_yield_fn
        self.tracker = EskfCoreTracker()

        self._lock = threading.RLock()
        self._active = False
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._cam_id = "wrist_rgbd"
        self._target_query = ""
        self._alpha = 0.65
        self._beta = 0.18
        self._lead_s = 0.25
        self._hz = 6.0
        self._preplan_grasp = True
        self._tick_count = 0
        self._last_error = ""
        self._rich_tracks: list[dict[str, Any]] = []
        self._locked_track_id: int | None = None

    def configure(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "cam_id" in patch and patch["cam_id"]:
                self._cam_id = str(patch["cam_id"])
            if "target_query" in patch and patch["target_query"] is not None:
                self._target_query = str(patch["target_query"]).strip()
            if "alpha" in patch and patch["alpha"] is not None:
                self._alpha = float(np.clip(float(patch["alpha"]), 0.10, 0.98))
            if "beta" in patch and patch["beta"] is not None:
                self._beta = float(np.clip(float(patch["beta"]), 0.0, 0.80))
            if "lead_s" in patch and patch["lead_s"] is not None:
                self._lead_s = float(np.clip(float(patch["lead_s"]), 0.0, 1.0))
            if "hz" in patch and patch["hz"] is not None:
                self._hz = float(np.clip(float(patch["hz"]), 1.0, 12.0))
            if "preplan_grasp" in patch and patch["preplan_grasp"] is not None:
                self._preplan_grasp = bool(patch["preplan_grasp"])
        return self.status_dict()

    def start(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        if config:
            self.configure(config)
        with self._lock:
            if self._active and self._thread is not None and self._thread.is_alive():
                return self.status_dict()
            self._active = True
            self._last_error = ""
            self._stop_evt.clear()
            self.tracker.reset()
            self._thread = threading.Thread(target=self._loop, daemon=True, name="rebot-eskf-tracker")
            self._thread.start()
        return self.status_dict()

    def stop(self) -> dict[str, Any]:
        self._stop_evt.set()
        with self._lock:
            self._active = False
            t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.2)
        with self._lock:
            self._thread = None
        return self.status_dict()

    def step_once(self) -> dict[str, Any]:
        from .plugin_registry import PluginExecutionContext

        with self._lock:
            cam_id = self._cam_id
            query = self._target_query
            alpha = self._alpha
            beta = self._beta
            lead_s = self._lead_s
            preplan = self._preplan_grasp

        pctx = PluginExecutionContext(
            bridge=self.bridge,
            belief=self.belief,
            profile=self.profile,
            vram=self.vram,
            execution_mode=ExecutionMode.SIM_RUN,
            vision_config_store=self.vision_config_store,
        )
        try:
            plugin_id = "perception.detect_scene"
            det_params: dict[str, Any] = {"cam_id": cam_id}
            if query:
                det_params["query"] = query
            det_res = self.registry.execute_plugin(plugin_id, pctx, det_params)
            if not det_res.ok:
                with self._lock:
                    self._last_error = det_res.summary or det_res.error
                return self.status_dict()

            objs = list(self.belief.detected_objects)
            model_tracks, rich_tracks = self.tracker.update(
                objs, alpha=alpha, beta=beta, lead_s=lead_s
            )
            self.belief.update_tracks(model_tracks)

            locked_id: int | None = None
            if rich_tracks:
                if query:
                    q_low = query.lower()
                    hit = next(
                        (
                            t
                            for t in rich_tracks
                            if q_low in str(t["label"]).lower()
                            or q_low == f"#{t['track_id']}"
                            or q_low == f"#{t['obj_id']}"
                            or q_low == str(t["color_tag"]).lower()
                        ),
                        None,
                    )
                    locked_id = int(hit["track_id"]) if hit is not None else int(rich_tracks[0]["track_id"])
                else:
                    locked_id = int(rich_tracks[0]["track_id"])

            if preplan and locked_id is not None:
                locked = next((t for t in rich_tracks if t["track_id"] == locked_id), None)
                if locked is not None and not locked.get("coasting"):
                    self.registry.execute_plugin(
                        "grasp.plan_candidates",
                        pctx,
                        {"target": f"#{locked['obj_id']}", "algorithm": "obb"},
                    )

            with self._lock:
                self._rich_tracks = rich_tracks
                self._locked_track_id = locked_id
                self._tick_count += 1
                self._last_error = ""
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
        return self.status_dict()

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            t0 = time.monotonic()
            with self._lock:
                active = self._active
                hz = self._hz
            if not active:
                break
            yielding = False
            if callable(self._should_yield_fn):
                try:
                    yielding = bool(self._should_yield_fn())
                except Exception:
                    yielding = False
            if not yielding:
                st = self.bridge.read_joint_state() or self.belief.joint_state
                if st is not None and int(st.active_mode) in (
                    int(ControlMode.FREE_TEACH),
                    int(ControlMode.SAFE_HOMING),
                ):
                    yielding = True
            if not yielding:
                self.step_once()
            period = 1.0 / max(1.0, hz)
            rem = period - (time.monotonic() - t0)
            if rem > 0.0:
                self._stop_evt.wait(timeout=rem)

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            locked = next(
                (t for t in self._rich_tracks if t["track_id"] == self._locked_track_id),
                None,
            )
            return {
                "active": bool(self._active),
                "running": bool(self._thread is not None and self._thread.is_alive()),
                "cam_id": self._cam_id,
                "target_query": self._target_query,
                "alpha": round(self._alpha, 2),
                "beta": round(self._beta, 2),
                "lead_s": round(self._lead_s, 2),
                "hz": round(self._hz, 1),
                "preplan_grasp": self._preplan_grasp,
                "tick_count": self._tick_count,
                "locked_track_id": self._locked_track_id,
                "locked_track": copy.deepcopy(locked),
                "tracks": copy.deepcopy(self._rich_tracks),
                "last_error": self._last_error,
            }
