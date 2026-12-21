"""Persistent fixed-folder storage for named kinesthetic drag-teaching paths."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator
from rebot_contracts import get_teach_paths_dir

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")
_MAX_NAME_LEN = 80


def sanitize_path_name(raw_name: str) -> str:
    """Validate and normalize a user-supplied path name (Unicode/Chinese supported, traversal blocked)."""
    if raw_name is None:
        raise ValueError("路径名称不能为空")
    s = str(raw_name).strip()
    if not s:
        raise ValueError("路径名称不能为空")
    if "/" in s or "\\" in s or ".." in s or "\x00" in s:
        raise ValueError("路径名称不能包含路径分隔符或 '..'")
    if _CTRL_RE.search(s):
        raise ValueError("路径名称不能包含控制字符")
    s = _WHITESPACE_RE.sub(" ", s).strip()
    if s in (".", ".."):
        raise ValueError("非法的路径名称")
    if s.lower().endswith(".json"):
        s = s[:-5].strip()
    if not s:
        raise ValueError("路径名称不能为空")
    if s.lower().endswith(".json") or s.startswith(".tmp_teach_") or len(s.encode()) > 250:
        raise ValueError("路径名后缀重复、含保留前缀或文件名过长")
    if len(s) > _MAX_NAME_LEN:
        raise ValueError(f"路径名称不能超过 {_MAX_NAME_LEN} 个字符")
    return s


class TaughtPathFrame(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    t_rel_s: float = Field(ge=0)
    q_act_rad: list[float] = Field(min_length=6, max_length=6)
    tcp_pos_m: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)
    gripper_deg: float = 240.0
    segment_id: int = 0
    event: str = ""  # "" | "resume" | "gripper_open" | "gripper_close" | "waypoint"


class TaughtPathMeta(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    assembly_hash: str = ""
    schema_version: str = "rebot_teach_path_v1"
    name: str
    filename: str
    description: str = ""
    profile_id: str = ""
    fps: float = 20.0
    frame_count: int = 0
    duration_s: float = 0.0
    segment_count: int = 1
    gripper_toggle_count: int = 0
    start_q_rad: list[float] = Field(default_factory=list)
    end_q_rad: list[float] = Field(default_factory=list)
    created_ts: float = Field(default_factory=time.time)
    updated_ts: float = Field(default_factory=time.time)
    canonical_episode_id: str = ""


class TaughtPathFile(BaseModel):
    meta: TaughtPathMeta
    frames: list[TaughtPathFrame] = Field(default_factory=list)
    waypoints: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_timeline(self):
        if self.meta.schema_version != "rebot_teach_path_v1":
            raise ValueError("不支持的示教路径版本")
        if any(b.t_rel_s < a.t_rel_s for a, b in zip(self.frames, self.frames[1:])):
            raise ValueError("示教帧时间戳倒退")
        return self

    def revision(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class TeachPathStore:
    """Atomic JSON store under ``${REBOT_ASSETS_ROOT}/teach_paths/<name>.json``."""

    def __init__(self, root_dir: Path | str | None = None) -> None:
        self.root_dir = Path(root_dir).expanduser().resolve() if root_dir is not None else get_teach_paths_dir()
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _file_path(self, name: str) -> tuple[str, Path]:
        clean = sanitize_path_name(name)
        candidate = self.root_dir / f"{clean}.json"
        if candidate.is_symlink() or candidate.parent != self.root_dir.resolve():
            raise ValueError("路径名称越界")
        return clean, candidate

    def path_for(self, name: str) -> Path:
        _, fpath = self._file_path(name)
        return fpath

    def exists(self, name: str) -> bool:
        try:
            _, fpath = self._file_path(name)
        except ValueError:
            return False
        return fpath.is_file()

    def save_path(self, path_file: TaughtPathFile, *, overwrite: bool = False) -> tuple[TaughtPathMeta, Path]:
        clean, fpath = self._file_path(path_file.meta.name)
        if fpath.exists() and not overwrite:
            raise FileExistsError(f"示教路径 '{clean}' 已存在")

        now = time.time()
        created_ts = float(path_file.meta.created_ts or now)
        if fpath.exists() and overwrite:
            try:
                old = TaughtPathFile.model_validate_json(fpath.read_text(encoding="utf-8"))
                created_ts = float(old.meta.created_ts or created_ts)
            except Exception:
                pass

        frames = path_file.frames
        seg_ids = {int(f.segment_id) for f in frames} if frames else {0}
        meta = path_file.meta.model_copy(
            update={
                "name": clean,
                "filename": fpath.name,
                "frame_count": len(frames),
                "duration_s": round(max(0.0, float(frames[-1].t_rel_s) - float(frames[0].t_rel_s)), 3)
                if len(frames) >= 2
                else 0.0,
                "segment_count": max(1, len(seg_ids)),
                "start_q_rad": [round(float(x), 5) for x in frames[0].q_act_rad[:6]] if frames else [],
                "end_q_rad": [round(float(x), 5) for x in frames[-1].q_act_rad[:6]] if frames else [],
                "created_ts": created_ts,
                "updated_ts": now,
            }
        )
        payload = TaughtPathFile(meta=meta, frames=frames, waypoints=path_file.waypoints).model_dump_json(indent=2)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.root_dir,
            prefix=".tmp_teach_",
            suffix=".json",
            delete=False,
        ) as tmp:
            staged = Path(tmp.name)
            try:
                tmp.write(payload)
                tmp.flush()
                os.fsync(tmp.fileno())
                if overwrite:
                    staged.replace(fpath)
                else:
                    # Atomic create even when two processes chose the same name.
                    os.link(staged, fpath)
            finally:
                staged.unlink(missing_ok=True)
        return meta, fpath

    def load_path(self, name: str) -> TaughtPathFile:
        clean, fpath = self._file_path(name)
        if not fpath.is_file():
            raise FileNotFoundError(f"未找到示教路径 '{clean}'")
        raw = json.loads(fpath.read_text(encoding="utf-8"))
        path = TaughtPathFile.model_validate(raw)
        if path.meta.name != clean or path.meta.filename != fpath.name:
            raise ValueError("示教文件与路径名称不匹配")
        return path

    def count_paths(self) -> int:
        # WebSocket snapshots run at 20 Hz. Never deserialize trajectories here.
        stamp = self.root_dir.stat().st_mtime_ns if self.root_dir.exists() else None
        if getattr(self, "_count_stamp", -1) != stamp:
            self._count = len(self.list_paths())
            self._count_stamp = stamp
        return self._count

    def list_paths(self) -> list[TaughtPathMeta]:
        out: list[TaughtPathMeta] = []
        if not self.root_dir.exists():
            return out
        for fpath in self.root_dir.glob("*.json"):
            if fpath.name.startswith(".tmp_teach_") or fpath.is_symlink():
                continue
            try:
                raw = json.loads(fpath.read_text(encoding="utf-8"))
                meta_raw = raw.get("meta") if isinstance(raw, dict) else None
                if isinstance(meta_raw, dict):
                    meta = TaughtPathMeta.model_validate(meta_raw)
                    if meta.filename == fpath.name == f"{meta.name}.json":
                        out.append(meta)
            except Exception:
                continue
        out.sort(key=lambda m: (float(m.updated_ts), m.name), reverse=True)
        return out

    def find_paths(self, query: str) -> list[TaughtPathMeta]:
        """Three-tier lookup: exact -> case/whitespace-insensitive -> substring fuzzy match."""
        q_raw = str(query or "").strip()
        if not q_raw:
            return []
        if q_raw.lower().endswith(".json"):
            q_raw = q_raw[:-5].strip()
        all_paths = self.list_paths()
        if not all_paths:
            return []

        exact = [m for m in all_paths if m.name == q_raw]
        if exact:
            return exact

        q_norm = _WHITESPACE_RE.sub("", q_raw).lower()
        ci = [m for m in all_paths if _WHITESPACE_RE.sub("", m.name).lower() == q_norm]
        if ci:
            return ci

        fuzzy: list[TaughtPathMeta] = []
        for m in all_paths:
            n_norm = _WHITESPACE_RE.sub("", m.name).lower()
            if q_norm and (q_norm in n_norm or n_norm in q_norm):
                fuzzy.append(m)
        return fuzzy

    def delete_path(self, name: str) -> bool:
        _, fpath = self._file_path(name)
        if not fpath.is_file():
            return False
        fpath.unlink()
        self._count_stamp = -1
        return True

    def rename_path(
        self,
        old_name: str,
        new_name: str,
        *,
        overwrite: bool = False,
        description: str | None = None,
    ) -> tuple[TaughtPathMeta, Path]:
        """Atomically rename a saved teaching path while preserving creation timestamp & frames."""
        old_clean, old_fpath = self._file_path(old_name)
        if not old_fpath.is_file():
            raise FileNotFoundError(f"未找到示教路径 '{old_clean}'")
        new_clean, new_fpath = self._file_path(new_name)
        existing = self.load_path(old_clean)
        if new_clean == old_clean and description is None:
            return existing.meta, old_fpath
        if new_clean != old_clean and new_fpath.exists() and not overwrite:
            raise FileExistsError(f"示教路径 '{new_clean}' 已存在")

        now = time.time()
        updates: dict[str, Any] = {
            "name": new_clean,
            "filename": new_fpath.name,
            "updated_ts": now,
        }
        if description is not None:
            updates["description"] = str(description).strip()
        new_meta = existing.meta.model_copy(update=updates)
        payload = TaughtPathFile(
            meta=new_meta,
            frames=existing.frames,
            waypoints=existing.waypoints,
        ).model_dump_json(indent=2)

        self.root_dir.mkdir(parents=True, exist_ok=True)
        in_place = new_fpath == old_fpath
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.root_dir,
            prefix=".tmp_teach_",
            suffix=".json",
            delete=False,
        ) as tmp:
            staged = Path(tmp.name)
            try:
                tmp.write(payload)
                tmp.flush()
                os.fsync(tmp.fileno())
                if overwrite or in_place:
                    staged.replace(new_fpath)
                else:
                    os.link(staged, new_fpath)
            finally:
                staged.unlink(missing_ok=True)
        if not in_place:
            old_fpath.unlink(missing_ok=True)
        self._count_stamp = -1
        return new_meta, new_fpath
