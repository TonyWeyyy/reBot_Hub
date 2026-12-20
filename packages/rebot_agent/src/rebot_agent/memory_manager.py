"""Three-tier agent memory: Working turns, Episodic task/MCAP runs, and Physical/Skill memory."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rebot_contracts import get_assets_root


@dataclass
class ChatTurn:
    role: str  # user | assistant | system
    content: str
    timestamp: float
    meta: dict[str, Any]


@dataclass
class EpisodicRecord:
    run_id: str
    instruction: str
    graph_id: str
    status: str
    summary: str
    mcap_file: str = ""
    timestamp: float = 0.0


class ThreeTierMemoryManager:
    """Combines short-term chat context, persisted episodic runs, and physical tactile grasp memory."""

    def __init__(self, storage_dir: Path | None = None, *, max_working_turns: int = 30) -> None:
        self.storage_dir = Path(storage_dir or (get_assets_root() / "calibrations"))
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.episodic_path = self.storage_dir / "agent_episodic_memory.json"
        self.grasp_memory_path = self.storage_dir / "grasp_memory.json"
        self.max_working_turns = max_working_turns

        self._lock = threading.RLock()
        self._working: list[ChatTurn] = []
        self._episodic: list[EpisodicRecord] = []
        self._load_episodic()

    def _load_episodic(self) -> None:
        if not self.episodic_path.is_file():
            return
        try:
            raw = json.loads(self.episodic_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                self._episodic = [EpisodicRecord(**x) for x in raw if isinstance(x, dict)]
        except Exception:
            self._episodic = []

    def _save_episodic(self) -> None:
        tmp = self.episodic_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps([asdict(r) for r in self._episodic[-200:]], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(self.episodic_path)

    def append_turn(self, role: str, content: str, meta: dict[str, Any] | None = None) -> None:
        with self._lock:
            self._working.append(ChatTurn(role=role, content=content, timestamp=time.time(), meta=dict(meta or {})))
            if len(self._working) > self.max_working_turns:
                self._working = self._working[-self.max_working_turns :]

    def get_working_turns(self, limit: int = 12) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(t) for t in self._working[-limit:]]

    def clear_working(self) -> None:
        with self._lock:
            self._working.clear()

    def record_episode(self, rec: EpisodicRecord) -> None:
        with self._lock:
            if not rec.timestamp:
                rec.timestamp = time.time()
            self._episodic.append(rec)
            self._save_episodic()

    def list_episodes(self, limit: int = 15) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(r) for r in reversed(self._episodic[-limit:])]

    def read_tactile_memory(self, limit: int = 10) -> list[dict[str, Any]]:
        if not self.grasp_memory_path.is_file():
            return []
        try:
            raw = json.loads(self.grasp_memory_path.read_text(encoding="utf-8"))
            return list(reversed(raw[-limit:])) if isinstance(raw, list) else []
        except Exception:
            return []

    def summary_dict(self) -> dict[str, Any]:
        return {
            "working_turns": self.get_working_turns(12),
            "recent_episodes": self.list_episodes(10),
            "tactile_memory": self.read_tactile_memory(10),
        }
