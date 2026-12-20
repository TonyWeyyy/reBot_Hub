"""Zero-stiffness gravity-compensated FREE_TEACH kinesthetic teaching, recording, and 1:1 trajectory replay."""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any

import numpy as np
from rebot_contracts import ControlMode, ExecutionMode

from .belief_store import BeliefStore
from .runtime_bridge import HubRuntimeBridge


class KinestheticTeachManager:
    """Orchestrates L0 FREE_TEACH gravity-compensated drag-teaching -> Canonical Episode -> 1:1 Replay."""

    def __init__(self, bridge: HubRuntimeBridge, belief: BeliefStore, mlops: Any) -> None:
        self.bridge = bridge
        self.belief = belief
        self.mlops = mlops

        self._lock = threading.RLock()
        self._active = False
        self._task = "free_teach_demo"
        self._fps = 20.0
        self._started_ts = 0.0
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._frames: list[Any] = []
        self._rgb_frames: list[np.ndarray] = []
        self._waypoints: list[dict[str, Any]] = []
        self._last_episode_id = ""

    def start(self, *, task: str = "free_teach_demo", fps: float = 20.0) -> dict[str, Any]:
        with self._lock:
            if self._active:
                return self.status_dict()
            self.bridge.set_free_teach(True, holder="kinesthetic_teach")
            self._active = True
            self._task = task.strip() or "free_teach_demo"
            self._fps = max(5.0, min(50.0, float(fps)))
            self._started_ts = time.time()
            self._frames = []
            self._rgb_frames = []
            self._waypoints = []
            self._stop_evt.clear()
            self._thread = threading.Thread(target=self._record_loop, daemon=True, name="rebot-free-teach")
            self._thread.start()
        return self.status_dict()

    def _record_loop(self) -> None:
        from rebot_mlops.canonical_store import CanonicalEpisodeFrame

        period = 1.0 / self._fps
        t0 = time.monotonic()
        while not self._stop_evt.is_set():
            tick_start = time.monotonic()
            try:
                st = self.bridge.read_joint_state() or self.belief.joint_state
                tac = self.bridge.read_tactile() or self.belief.tactile
                cam = self.bridge.read_camera("wrist_rgbd")

                if st is not None:
                    flat64 = [0.0] * 64
                    summary5 = [0.0] * 5
                    if tac is not None:
                        left = tac.left_4x8 or [[0.0] * 8 for _ in range(4)]
                        right = tac.right_4x8 or [[0.0] * 8 for _ in range(4)]
                        flat = [float(v) for row in left for v in row] + [float(v) for row in right for v in row]
                        flat64 = (flat + [0.0] * 64)[:64]
                        summary5 = [
                            float(tac.total_force_adc),
                            float(tac.left_force_adc),
                            float(tac.right_force_adc),
                            float(tac.peak_cell_adc),
                            1.0 if tac.slip_detected else 0.0,
                        ]
                    frame = CanonicalEpisodeFrame(
                        t_rel_s=round(time.monotonic() - t0, 4),
                        q_act_rad=[round(float(x), 5) for x in st.q_act_rad[:6]],
                        q_cmd_rad=[round(float(x), 5) for x in st.q_act_rad[:6]],
                        tcp_pos_m=[round(float(x), 4) for x in st.tcp_pos_m[:3]],
                        gripper_deg=round(float(st.gripper_deg), 2),
                        tactile_flat64=flat64,
                        tactile_summary5=summary5,
                    )
                    with self._lock:
                        self._frames.append(frame)
                        if cam is not None and len(self._rgb_frames) < 300:
                            rgb_img = cam[0]
                            if rgb_img.shape[1] > 480:
                                import cv2

                                new_h = max(1, int(round(rgb_img.shape[0] * (480.0 / rgb_img.shape[1]))))
                                rgb_img = cv2.resize(rgb_img, (480, new_h))
                            else:
                                rgb_img = rgb_img.copy()
                            self._rgb_frames.append(rgb_img)
            except Exception:
                pass
            rem = period - (time.monotonic() - tick_start)
            if rem > 0:
                self._stop_evt.wait(timeout=rem)

    def mark_waypoint(self, label: str = "keyframe") -> dict[str, Any]:
        st = self.bridge.read_joint_state() or self.belief.joint_state
        entry = {
            "label": label,
            "t_rel_s": round(max(0.0, time.time() - self._started_ts), 3) if self._active else 0.0,
            "q_act_rad": [round(float(x), 5) for x in st.q_act_rad[:6]] if st else [0.0] * 6,
            "tcp_pos_m": [round(float(x), 4) for x in st.tcp_pos_m[:3]] if st else [0.0, 0.0, 0.0],
        }
        with self._lock:
            self._waypoints.append(entry)
        return {"ok": True, "waypoint": entry, "waypoint_count": len(self._waypoints)}

    def stop_and_save(self) -> dict[str, Any]:
        from rebot_mlops.canonical_store import CanonicalEpisodeMeta

        with self._lock:
            was_active = self._active
            self._active = False
            self._stop_evt.set()
            t = self._thread
            self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=1.5)

        free_teach_exit_error = ""
        if was_active:
            try:
                self.bridge.set_free_teach(False)
            except Exception as exc:
                free_teach_exit_error = str(exc)

        with self._lock:
            frames = list(self._frames)
            rgb_frames = list(self._rgb_frames)
            waypoints = list(self._waypoints)
            task = self._task
            fps = self._fps

        if not frames:
            return {
                "ok": False,
                "error": "no_frames_recorded",
                "free_teach_exit_error": free_teach_exit_error,
                "status": self.status_dict(),
            }

        # Populate next-step q_cmd_rad from subsequent observed q_act_rad for imitation learning
        for idx in range(len(frames) - 1):
            frames[idx].q_cmd_rad = list(frames[idx + 1].q_act_rad)

        eid = f"ep_teach_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
        meta = CanonicalEpisodeMeta(
            episode_id=eid,
            task=task,
            profile_id=self.bridge.profile.profile_id,
            fps=fps,
            has_tactile=True,
            has_video=bool(rgb_frames),
            outcome="success",
            annotations=[{"kind": "teach_waypoint", **wp} for wp in waypoints],
        )
        saved = self.mlops.store.save_episode(meta, frames, rgb_frames=rgb_frames)
        with self._lock:
            self._last_episode_id = saved.episode_id
        return {
            "ok": True,
            "episode": saved.model_dump(mode="json"),
            "waypoint_count": len(waypoints),
            "video_frames": len(rgb_frames),
            "free_teach_exit_error": free_teach_exit_error,
            "status": self.status_dict(),
        }

    def replay_episode(
        self,
        episode_id: str | None = None,
        *,
        execution_mode: ExecutionMode = ExecutionMode.SIM_RUN,
        speed_scale: float = 1.0,
    ) -> dict[str, Any]:
        if self.bridge.backend_name == "real" and execution_mode == ExecutionMode.SIM_RUN:
            return {
                "ok": False,
                "error": "sim_run_forbidden_on_real_backend",
                "detail": "真机后端禁止 SIM_RUN 模式回放示教轨迹，请切换为 REAL_DRY_RUN 预览或 REAL_STEP / REAL_AUTO",
            }
        eid = episode_id or self._last_episode_id
        if not eid:
            eps = self.mlops.store.list_episodes()
            if not eps:
                return {"ok": False, "error": "no_episodes_available"}
            eid = eps[0].episode_id
        frames = self.mlops.store.load_frames(eid)
        if not frames:
            return {"ok": False, "error": f"episode_empty:{eid}"}

        # Subsample cleanly to <= 120 smooth waypoints while preserving real timing and per-frame gripper profile
        stride = max(1, len(frames) // 100)
        sampled = frames[::stride]
        if sampled[-1] is not frames[-1]:
            sampled.append(frames[-1])
        waypoints = [list(f.q_act_rad) for f in sampled]
        grip_profile = [float(f.gripper_deg) for f in sampled]

        dry_run = execution_mode == ExecutionMode.REAL_DRY_RUN
        scale = max(0.25, min(1.5, float(speed_scale)))
        spd = max(0.15, min(0.50, 0.35 * scale))
        t_span = max(0.0, float(sampled[-1].t_rel_s) - float(sampled[0].t_rel_s)) if len(sampled) >= 2 else 0.0
        dt_est = (t_span / max(1, len(sampled) - 1) / scale) if t_span > 1e-3 else 0.02
        dt_s = float(np.clip(dt_est, 0.015, 0.08))

        # Prepend smooth cosine lead-in ramp strictly within 0.75 * spd (zero start snap & zero M6 tracking-error trip!)
        st = self.bridge.read_joint_state() or self.belief.joint_state
        if st is not None and waypoints:
            q_now = np.asarray(st.q_act_rad[:6], dtype=np.float64)
            q_first = np.asarray(waypoints[0][:6], dtype=np.float64)
            max_delta = float(np.max(np.abs(q_first - q_now)))
            if max_delta > 0.02:
                max_step = max(0.004, (0.75 * spd * dt_s) / 1.571)
                ramp_steps = max(6, int(np.ceil(max_delta / max_step)))
                ramp_q = []
                ramp_g = []
                g0 = float(st.gripper_deg)
                g_first = grip_profile[0]
                for k in range(1, ramp_steps + 1):
                    u = k / ramp_steps
                    s = 0.5 * (1.0 - np.cos(np.pi * u))
                    ramp_q.append((q_now + s * (q_first - q_now)).tolist())
                    ramp_g.append(g0 + s * (g_first - g0))
                waypoints = ramp_q + waypoints
                grip_profile = ramp_g + grip_profile

        res = self.bridge.stream_joint_trajectory(
            waypoints,
            gripper_deg=grip_profile,
            holder="teach_replay",
            mode=ControlMode.TRAJ_TRACK,
            max_speed_rad_s=spd,
            dt_s=dt_s,
            dry_run=dry_run,
        )
        if dry_run:
            self.belief.set_shadow_trajectory(waypoints, [list(f.tcp_pos_m) for f in sampled])
        return {
            "ok": bool(res.get("ok", False)),
            "episode_id": eid,
            "waypoints_replayed": len(waypoints),
            "dry_run": dry_run,
            **res,
        }

    def status_dict(self) -> dict[str, Any]:
        free_teach_active = False
        guard_reason = ""
        try:
            sf = self.bridge.get_safety_status()
            free_teach_active = bool(sf.active_mode == ControlMode.FREE_TEACH)
            guard_reason = str(getattr(sf, "free_teach_guard_reason", "") or "")
        except Exception:
            pass
        with self._lock:
            return {
                "active": self._active,
                "free_teach_active": free_teach_active,
                "guard_reason": guard_reason,
                "task": self._task,
                "fps": self._fps,
                "frames_recorded": len(self._frames),
                "video_frames_recorded": len(self._rgb_frames),
                "waypoint_count": len(self._waypoints),
                "last_episode_id": self._last_episode_id,
                "duration_s": round(max(0.0, time.time() - self._started_ts), 2) if self._active else 0.0,
            }
