"""Pluggable LeRobotVersionAdapter (v2.1 / v3.0 / vNext) decoupling Canonical MCAP from upstream LeRobot churn."""

from __future__ import annotations

import json
import shutil
import time
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from .canonical_store import CanonicalEpisodeFrame, CanonicalEpisodeMeta, CanonicalEpisodeStore


class TactileExportMode(str, Enum):
    FULL_MATRIX = "full_matrix"       # 64-dim flattened left+right 4x8
    SUMMARY_VECTOR = "summary_vector" # 5-dim [total, left, right, peak, slip]
    OMIT = "omit"                     # exclude tactile from observation vector


class LeRobotExportReport(BaseModel):
    ok: bool = True
    target_version: str
    worker_env: str
    dataset_dir: str
    tactile_mode: TactileExportMode
    episode_count: int
    total_frames: int
    video_files_exported: int = 0
    feature_keys: list[str]
    created_ts: float


def _build_obs_and_action(
    frame: CanonicalEpisodeFrame,
    tactile_mode: TactileExportMode,
    *,
    gripper_closed_deg: float = 0.0,
    gripper_open_deg: float = 300.0,
) -> dict[str, Any]:
    span = float(gripper_open_deg) - float(gripper_closed_deg)
    if abs(span) < 1e-6:
        span = 300.0
    grip_norm = max(0.0, min(1.0, (float(frame.gripper_deg) - float(gripper_closed_deg)) / span))
    state = list(frame.q_act_rad) + [grip_norm]
    action = list(frame.q_cmd_rad) + [grip_norm]
    row: dict[str, Any] = {
        "timestamp": frame.t_rel_s,
        "observation.state": [round(float(v), 5) for v in state],
        "action": [round(float(v), 5) for v in action],
    }
    if tactile_mode == TactileExportMode.FULL_MATRIX:
        row["observation.tactile"] = [round(float(v), 2) for v in frame.tactile_flat64]
    elif tactile_mode == TactileExportMode.SUMMARY_VECTOR:
        row["observation.tactile"] = [round(float(v), 2) for v in frame.tactile_summary5]
    return row


def _compute_stats(rows: list[dict[str, Any]], key: str) -> dict[str, list[float]]:
    arr = np.asarray([r[key] for r in rows], dtype=np.float64)
    if arr.size == 0:
        return {"mean": [], "std": [], "min": [], "max": []}
    return {
        "mean": [round(float(x), 5) for x in arr.mean(axis=0)],
        "std": [round(float(x), 5) for x in np.maximum(arr.std(axis=0), 1e-4)],
        "min": [round(float(x), 5) for x in arr.min(axis=0)],
        "max": [round(float(x), 5) for x in arr.max(axis=0)],
    }


def _probe_video_shape(video_path: str | Path | None) -> list[int]:
    if not video_path:
        return [180, 240, 3]
    try:
        import cv2  # noqa: PLC0415

        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            cap.release()
            if w > 0 and h > 0:
                return [h, w, 3]
        cap.release()
    except Exception:
        pass
    return [180, 240, 3]


class BaseLeRobotVersionAdapter(ABC):
    version: str
    worker_env: str

    @abstractmethod
    def export(
        self,
        store: CanonicalEpisodeStore,
        episode_ids: list[str],
        output_dir: Path,
        *,
        tactile_mode: TactileExportMode = TactileExportMode.SUMMARY_VECTOR,
        gripper_closed_deg: float = 0.0,
        gripper_open_deg: float = 300.0,
    ) -> LeRobotExportReport:
        """Export version-frozen Canonical Episodes into target LeRobot directory structure."""


class LeRobotV21Adapter(BaseLeRobotVersionAdapter):
    """Exports LeRobot v2.1 layout (compatible with NVIDIA GR00T N1.7 & ACT/DP3 v2.1)."""

    version = "v2.1"
    worker_env = ".envs/workers/lerobot_v2"

    def export(
        self,
        store: CanonicalEpisodeStore,
        episode_ids: list[str],
        output_dir: Path,
        *,
        tactile_mode: TactileExportMode = TactileExportMode.SUMMARY_VECTOR,
        gripper_closed_deg: float = 0.0,
        gripper_open_deg: float = 300.0,
    ) -> LeRobotExportReport:
        out = Path(output_dir)
        meta_dir = out / "meta"
        chunk_dir = out / "data" / "chunk-000"
        meta_dir.mkdir(parents=True, exist_ok=True)
        chunk_dir.mkdir(parents=True, exist_ok=True)

        all_rows: list[dict[str, Any]] = []
        ep_records: list[dict[str, Any]] = []
        tasks_seen: dict[str, int] = {}
        fps = 20.0
        video_count = 0
        video_shape = [180, 240, 3]
        vid_out_dir = out / "videos" / "chunk-000" / "observation.images.wrist_rgbd"

        for ep_idx, eid in enumerate(episode_ids):
            meta: CanonicalEpisodeMeta = store.load_meta(eid)
            frames = store.load_frames(eid)
            if not frames:
                continue
            fps = meta.fps
            task_id = tasks_seen.setdefault(meta.task, len(tasks_seen))
            if meta.video_path and Path(meta.video_path).is_file():
                vid_out_dir.mkdir(parents=True, exist_ok=True)
                ext = Path(meta.video_path).suffix or ".mp4"
                shutil.copy2(meta.video_path, vid_out_dir / f"episode_{ep_idx:06d}{ext}")
                if video_count == 0:
                    video_shape = _probe_video_shape(meta.video_path)
                video_count += 1
            ep_rows = []
            for f_idx, fr in enumerate(frames):
                row = _build_obs_and_action(
                    fr, tactile_mode, gripper_closed_deg=gripper_closed_deg, gripper_open_deg=gripper_open_deg
                )
                row["episode_index"] = ep_idx
                row["frame_index"] = f_idx
                row["task_index"] = task_id
                ep_rows.append(row)
                all_rows.append(row)
            (chunk_dir / f"episode_{ep_idx:06d}.jsonl").write_text(
                "\n".join(json.dumps(r) for r in ep_rows) + "\n",
                encoding="utf-8",
            )
            ep_records.append(
                {
                    "episode_index": ep_idx,
                    "canonical_id": meta.episode_id,
                    "tasks": [meta.task],
                    "length": len(ep_rows),
                    "outcome": meta.outcome,
                    "augmented": meta.augmented,
                }
            )

        feature_keys = ["observation.state", "action"]
        if tactile_mode != TactileExportMode.OMIT:
            feature_keys.append("observation.tactile")

        stats = {k: _compute_stats(all_rows, k) for k in feature_keys}
        info = {
            "codebase_version": "v2.1",
            "robot_type": "seeed_b601_rs",
            "fps": fps,
            "total_episodes": len(ep_records),
            "total_frames": len(all_rows),
            "tactile_mode": tactile_mode.value,
            "worker_env": self.worker_env,
            "features": {
                "observation.state": {"dtype": "float32", "shape": [7]},
                "action": {"dtype": "float32", "shape": [7]},
                **(
                    {
                        "observation.tactile": {
                            "dtype": "float32",
                            "shape": [64 if tactile_mode == TactileExportMode.FULL_MATRIX else 5],
                        }
                    }
                    if tactile_mode != TactileExportMode.OMIT
                    else {}
                ),
                **(
                    {
                        "observation.images.wrist_rgbd": {
                            "dtype": "video",
                            "shape": video_shape,
                            "names": ["height", "width", "channel"],
                        }
                    }
                    if video_count > 0
                    else {}
                ),
            },
        }
        if video_count > 0:
            feature_keys.append("observation.images.wrist_rgbd")
        (meta_dir / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        (meta_dir / "episodes.jsonl").write_text(
            "\n".join(json.dumps(e, ensure_ascii=False) for e in ep_records) + "\n",
            encoding="utf-8",
        )
        (meta_dir / "tasks.jsonl").write_text(
            "\n".join(json.dumps({"task_index": tid, "task": t}, ensure_ascii=False) for t, tid in tasks_seen.items()) + "\n",
            encoding="utf-8",
        )
        (meta_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

        return LeRobotExportReport(
            target_version=self.version,
            worker_env=self.worker_env,
            dataset_dir=str(out),
            tactile_mode=tactile_mode,
            episode_count=len(ep_records),
            total_frames=len(all_rows),
            video_files_exported=video_count,
            feature_keys=feature_keys,
            created_ts=time.time(),
        )


class LeRobotV30Adapter(BaseLeRobotVersionAdapter):
    """Exports consolidated LeRobot v3.0 chunked layout (`data/chunk-000/file-000.jsonl` + `meta/episodes/chunk-000/`)."""

    version = "v3.0"
    worker_env = ".envs/workers/lerobot_v3"

    def export(
        self,
        store: CanonicalEpisodeStore,
        episode_ids: list[str],
        output_dir: Path,
        *,
        tactile_mode: TactileExportMode = TactileExportMode.SUMMARY_VECTOR,
        gripper_closed_deg: float = 0.0,
        gripper_open_deg: float = 300.0,
    ) -> LeRobotExportReport:
        out = Path(output_dir)
        meta_dir = out / "meta"
        meta_ep_dir = meta_dir / "episodes" / "chunk-000"
        data_dir = out / "data" / "chunk-000"
        meta_ep_dir.mkdir(parents=True, exist_ok=True)
        data_dir.mkdir(parents=True, exist_ok=True)

        all_rows: list[dict[str, Any]] = []
        ep_records: list[dict[str, Any]] = []
        tasks_seen: dict[str, int] = {}
        fps = 20.0
        global_idx = 0
        video_count = 0
        video_shape = [180, 240, 3]
        vid_out_dir = out / "videos" / "observation.images.wrist_rgbd" / "chunk-000"

        for ep_idx, eid in enumerate(episode_ids):
            meta = store.load_meta(eid)
            frames = store.load_frames(eid)
            if not frames:
                continue
            fps = meta.fps
            task_id = tasks_seen.setdefault(meta.task, len(tasks_seen))
            if meta.video_path and Path(meta.video_path).is_file():
                vid_out_dir.mkdir(parents=True, exist_ok=True)
                ext = Path(meta.video_path).suffix or ".mp4"
                shutil.copy2(meta.video_path, vid_out_dir / f"file-{ep_idx:03d}{ext}")
                if video_count == 0:
                    video_shape = _probe_video_shape(meta.video_path)
                video_count += 1
            start_idx = global_idx
            for f_idx, fr in enumerate(frames):
                row = _build_obs_and_action(
                    fr, tactile_mode, gripper_closed_deg=gripper_closed_deg, gripper_open_deg=gripper_open_deg
                )
                row["index"] = global_idx
                row["episode_index"] = ep_idx
                row["frame_index"] = f_idx
                row["task_index"] = task_id
                all_rows.append(row)
                global_idx += 1
            ep_records.append(
                {
                    "episode_index": ep_idx,
                    "canonical_id": meta.episode_id,
                    "dataset_from_index": start_idx,
                    "dataset_to_index": global_idx,
                    "tasks": [meta.task],
                    "length": global_idx - start_idx,
                    "data_chunk_index": 0,
                    "data_file_index": 0,
                    "outcome": meta.outcome,
                }
            )

        feature_keys = ["observation.state", "action"]
        if tactile_mode != TactileExportMode.OMIT:
            feature_keys.append("observation.tactile")

        stats = {k: _compute_stats(all_rows, k) for k in feature_keys}
        if video_count > 0:
            feature_keys.append("observation.images.wrist_rgbd")
        info = {
            "codebase_version": self.version,
            "robot_type": "seeed_b601_rs",
            "fps": fps,
            "total_episodes": len(ep_records),
            "total_frames": len(all_rows),
            "tactile_mode": tactile_mode.value,
            "worker_env": self.worker_env,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.jsonl",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": {
                k: (
                    {"dtype": "video", "shape": video_shape}
                    if k == "observation.images.wrist_rgbd"
                    else {"dtype": "float32", "shape": [64 if tactile_mode == TactileExportMode.FULL_MATRIX else 5] if k == "observation.tactile" else [7]}
                )
                for k in feature_keys
            },
        }
        (data_dir / "file-000.jsonl").write_text(
            "\n".join(json.dumps(r) for r in all_rows) + ("\n" if all_rows else ""),
            encoding="utf-8",
        )
        (meta_ep_dir / "file-000.jsonl").write_text(
            "\n".join(json.dumps(e, ensure_ascii=False) for e in ep_records) + ("\n" if ep_records else ""),
            encoding="utf-8",
        )
        (meta_dir / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        (meta_dir / "tasks.jsonl").write_text(
            "\n".join(json.dumps({"task_index": tid, "task": t}, ensure_ascii=False) for t, tid in tasks_seen.items()) + "\n",
            encoding="utf-8",
        )
        (meta_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

        return LeRobotExportReport(
            target_version=self.version,
            worker_env=self.worker_env,
            dataset_dir=str(out),
            tactile_mode=tactile_mode,
            episode_count=len(ep_records),
            total_frames=len(all_rows),
            video_files_exported=video_count,
            feature_keys=feature_keys,
            created_ts=time.time(),
        )


class LeRobotVNextAdapter(LeRobotV30Adapter):
    """Forward-compatible future LeRobot major-version slot mapped to `.envs/workers/lerobot_vnext`."""

    version = "vNext"
    worker_env = ".envs/workers/lerobot_vnext"


class LeRobotAdapterRegistry:
    """Registry of pluggable version-decoupled LeRobot exporters."""

    def __init__(self) -> None:
        self._adapters: dict[str, BaseLeRobotVersionAdapter] = {
            "v2.1": LeRobotV21Adapter(),
            "v3.0": LeRobotV30Adapter(),
            "vNext": LeRobotVNextAdapter(),
        }

    def list_versions(self) -> list[dict[str, str]]:
        return [{"version": a.version, "worker_env": a.worker_env} for a in self._adapters.values()]

    def get(self, version: str) -> BaseLeRobotVersionAdapter:
        if version not in self._adapters:
            raise KeyError(f"Unsupported LeRobot version '{version}'. Available: {list(self._adapters)}")
        return self._adapters[version]
