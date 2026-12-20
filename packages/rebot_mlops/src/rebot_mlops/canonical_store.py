"""Version-frozen Canonical Episode Store decoupled from upstream LeRobot directory/schema churn."""

from __future__ import annotations

import json
import math
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from mcap.reader import make_reader
from pydantic import BaseModel, Field
from rebot_contracts import get_assets_root


class CanonicalEpisodeFrame(BaseModel):
    t_rel_s: float
    q_act_rad: list[float]
    q_cmd_rad: list[float]
    tcp_pos_m: list[float]
    gripper_deg: float = 240.0
    tactile_flat64: list[float] = Field(default_factory=lambda: [0.0] * 64)
    tactile_summary5: list[float] = Field(default_factory=lambda: [0.0] * 5)  # total, left, right, peak, slip


class CanonicalEpisodeMeta(BaseModel):
    schema_version: str = "rebot_canonical_v1"
    episode_id: str
    task: str = "pick_and_place_tactile"
    profile_id: str = "b601_rs_gemini305_soft_tactile"
    fps: float = 20.0
    frame_count: int = 0
    duration_s: float = 0.0
    has_tactile: bool = True
    has_video: bool = False
    video_path: str = ""
    source_mcap: str = ""
    augmented: bool = False
    parent_episode_id: str = ""
    outcome: str = "unknown"  # success | failure | intervention | unknown
    created_ts: float = Field(default_factory=time.time)
    annotations: list[dict[str, Any]] = Field(default_factory=list)


class CanonicalEpisodeStore:
    """Stores version-frozen Canonical Episodes (MCAP + episode_meta.json + frames.npz) under rebot_assets."""

    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else (get_assets_root() / "datasets" / "canonical")
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _ep_dir(self, episode_id: str) -> Path:
        return self.root_dir / episode_id

    def list_episodes(self) -> list[CanonicalEpisodeMeta]:
        out: list[CanonicalEpisodeMeta] = []
        if not self.root_dir.exists():
            return out
        for meta_path in sorted(self.root_dir.glob("*/episode_meta.json"), reverse=True):
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                out.append(CanonicalEpisodeMeta.model_validate(raw))
            except Exception:
                continue
        return out

    def load_frames(self, episode_id: str) -> list[CanonicalEpisodeFrame]:
        f_path = self._ep_dir(episode_id) / "frames.jsonl"
        if not f_path.is_file():
            return []
        frames: list[CanonicalEpisodeFrame] = []
        for line in f_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                frames.append(CanonicalEpisodeFrame.model_validate_json(line))
        return frames

    def load_meta(self, episode_id: str) -> CanonicalEpisodeMeta:
        meta_path = self._ep_dir(episode_id) / "episode_meta.json"
        return CanonicalEpisodeMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))

    def save_episode(
        self,
        meta: CanonicalEpisodeMeta,
        frames: list[CanonicalEpisodeFrame],
        *,
        source_mcap_path: Path | None = None,
        rgb_frames: list[np.ndarray] | None = None,
    ) -> CanonicalEpisodeMeta:
        ep_dir = self._ep_dir(meta.episode_id)
        ep_dir.mkdir(parents=True, exist_ok=True)
        meta.frame_count = len(frames)
        if frames:
            meta.duration_s = round(max(0.0, frames[-1].t_rel_s - frames[0].t_rel_s), 3)
        if source_mcap_path is not None and source_mcap_path.is_file():
            dst = ep_dir / "source.mcap"
            if not dst.exists():
                shutil.copy2(source_mcap_path, dst)
            meta.source_mcap = str(dst)

        # Persist synchronized RGB camera video track (MP4 via OpenCV if available, else JPEG keyframes)
        if rgb_frames:
            vid_dir = ep_dir / "videos"
            vid_dir.mkdir(parents=True, exist_ok=True)
            mp4_path = vid_dir / "wrist_rgbd.mp4"
            wrote_video = False
            try:
                import cv2  # type: ignore

                h, w = rgb_frames[0].shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(mp4_path), fourcc, max(5.0, float(meta.fps)), (w, h))
                if writer.isOpened():
                    for img in rgb_frames:
                        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                        if bgr.shape[:2] != (h, w):
                            bgr = cv2.resize(bgr, (w, h))
                        writer.write(bgr)
                    writer.release()
                    wrote_video = mp4_path.is_file() and mp4_path.stat().st_size > 0
            except Exception:
                wrote_video = False
            if wrote_video:
                meta.has_video = True
                meta.video_path = str(mp4_path)
            else:
                # Lightweight lossless fallback (NPZ keyframes)
                npz_path = vid_dir / "wrist_rgbd_frames.npz"
                np.savez_compressed(npz_path, rgb=np.stack(rgb_frames[:30], axis=0))
                meta.has_video = True
                meta.video_path = str(npz_path)

        (ep_dir / "episode_meta.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")
        lines = [fr.model_dump_json() for fr in frames]
        (ep_dir / "frames.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return meta

    def ingest_mcap(
        self,
        mcap_path: Path,
        *,
        task: str = "pick_and_place_tactile",
        episode_id: str | None = None,
    ) -> CanonicalEpisodeMeta:
        """Convert a recorded ReBot Hub MCAP blackbox file into a version-frozen Canonical Episode."""
        mcap_path = Path(mcap_path).resolve()
        if not mcap_path.is_file():
            raise FileNotFoundError(f"MCAP file not found: {mcap_path}")

        profile_id = "b601_rs_gemini305_soft_tactile"
        joint_msgs: list[tuple[int, dict[str, Any]]] = []
        tactile_msgs: list[tuple[int, dict[str, Any]]] = []
        annotations: list[dict[str, Any]] = []
        t0_ns: int | None = None

        with mcap_path.open("rb") as fh:
            reader = make_reader(fh)
            for _schema, channel, message in reader.iter_messages():
                if t0_ns is None:
                    t0_ns = message.log_time
                try:
                    data = json.loads(message.data.decode("utf-8"))
                except Exception:
                    continue
                if channel.topic == "/meta/profile":
                    profile_id = str(data.get("profile_id", profile_id))
                elif channel.topic == "/robot/joint_state":
                    joint_msgs.append((message.log_time, data))
                elif channel.topic == "/robot/tactile":
                    tactile_msgs.append((message.log_time, data))
                elif channel.topic.startswith("/companion/"):
                    annotations.append(data)

        if t0_ns is None:
            t0_ns = time.time_ns()

        frames: list[CanonicalEpisodeFrame] = []
        tac_idx = 0
        for ts_ns, js in joint_msgs:
            while tac_idx + 1 < len(tactile_msgs) and tactile_msgs[tac_idx + 1][0] <= ts_ns:
                tac_idx += 1
            tac = tactile_msgs[tac_idx][1] if tactile_msgs else {}
            left = tac.get("left_4x8") or [[0.0] * 8 for _ in range(4)]
            right = tac.get("right_4x8") or [[0.0] * 8 for _ in range(4)]
            flat64 = [float(v) for row in left for v in row] + [float(v) for row in right for v in row]
            if len(flat64) != 64:
                flat64 = (flat64 + [0.0] * 64)[:64]
            summary5 = [
                float(tac.get("total_force_adc", 0.0)),
                float(tac.get("left_force_adc", 0.0)),
                float(tac.get("right_force_adc", 0.0)),
                float(tac.get("peak_cell_adc", 0.0)),
                1.0 if tac.get("slip_detected") else 0.0,
            ]
            q_act = [float(x) for x in (js.get("q_act_rad") or [0.0] * 6)[:6]]
            q_cmd = [float(x) for x in (js.get("q_cmd_rad") or q_act)[:6]]
            tcp = [float(x) for x in (js.get("tcp_pos_m") or [0.25, 0.0, 0.15])[:3]]
            frames.append(
                CanonicalEpisodeFrame(
                    t_rel_s=round((ts_ns - t0_ns) * 1e-9, 4),
                    q_act_rad=q_act,
                    q_cmd_rad=q_cmd,
                    tcp_pos_m=tcp,
                    gripper_deg=float(js.get("gripper_deg", 240.0)),
                    tactile_flat64=flat64,
                    tactile_summary5=summary5,
                )
            )

        outcome = "unknown"
        for ann in reversed(annotations):
            if ann.get("outcome") in ("success", "failure", "intervention"):
                outcome = str(ann["outcome"])
                break

        eid = episode_id or f"ep_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:5]}"
        fps = round(len(frames) / max(0.05, frames[-1].t_rel_s), 1) if len(frames) >= 2 and frames[-1].t_rel_s > 0 else 20.0
        meta = CanonicalEpisodeMeta(
            episode_id=eid,
            task=task,
            profile_id=profile_id,
            fps=min(60.0, max(5.0, fps)),
            has_tactile=bool(tactile_msgs),
            outcome=outcome,
            annotations=annotations,
        )
        return self.save_episode(meta, frames, source_mcap_path=mcap_path)

    def synthesize_demo_episode(
        self,
        *,
        task: str = "pick_and_place_tactile",
        profile_id: str = "b601_rs_gemini305_soft_tactile",
        num_frames: int = 40,
        fps: float = 20.0,
    ) -> CanonicalEpisodeMeta:
        """Create a realistic smooth synthetic B601-RS pick-and-place canonical episode (for MuJoCo/offline workflows)."""
        frames: list[CanonicalEpisodeFrame] = []
        q0 = np.array([0.0, 0.30, 0.45, 0.10, 0.0, 0.0], dtype=np.float64)
        q1 = np.array([-0.24, 0.62, 0.78, -0.18, 0.12, 0.05], dtype=np.float64)
        for i in range(max(10, num_frames)):
            s = i / max(1, num_frames - 1)
            smooth = 0.5 - 0.5 * math.cos(math.pi * s)
            q = (1.0 - smooth) * q0 + smooth * q1
            q_next = (1.0 - min(1.0, smooth + 0.03)) * q0 + min(1.0, smooth + 0.03) * q1
            contact = 1.0 if 0.45 <= s <= 0.85 else 0.0
            grip = 260.0 - 150.0 * contact
            total_adc = 220.0 * contact
            flat = [0.0] * 64
            if contact > 0:
                flat[12] = 65.0
                flat[44] = 62.0
            tcp = [round(0.24 + 0.06 * smooth, 4), round(-0.08 + 0.16 * smooth, 4), round(0.18 - 0.11 * math.sin(math.pi * s), 4)]
            frames.append(
                CanonicalEpisodeFrame(
                    t_rel_s=round(i / fps, 4),
                    q_act_rad=[round(float(x), 5) for x in q],
                    q_cmd_rad=[round(float(x), 5) for x in q_next],
                    tcp_pos_m=tcp,
                    gripper_deg=round(grip, 2),
                    tactile_flat64=flat,
                    tactile_summary5=[total_adc, total_adc * 0.5, total_adc * 0.5, 65.0 * contact, 0.0],
                )
            )

        eid = f"ep_demo_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
        # Synthesize compact 240x180 RGB visual sequence for genuine LeRobot video track export
        rgb_frames: list[np.ndarray] = []
        for i in range(len(frames)):
            s = i / max(1, len(frames) - 1)
            img = np.full((180, 240, 3), (236, 240, 246), dtype=np.uint8)
            cx = int(75 + 85 * s)
            cy = int(115 - 35 * math.sin(math.pi * s))
            img[max(0, cy - 18) : min(180, cy + 18), max(0, cx - 14) : min(240, cx + 14)] = (38, 92, 210)
            rgb_frames.append(img)

        meta = CanonicalEpisodeMeta(
            episode_id=eid,
            task=task,
            profile_id=profile_id,
            fps=fps,
            has_tactile=True,
            has_video=True,
            outcome="success",
        )
        return self.save_episode(meta, frames, rgb_frames=rgb_frames)
