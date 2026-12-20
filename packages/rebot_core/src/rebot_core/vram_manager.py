"""RTX 4090 D (48 GB) VRAM Slot Manager with automatic local-VLM unload -> cloud failover."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class VramSlot:
    name: str
    vram_mb: int
    priority: int = 50  # higher = harder to evict; local_vlm defaults to 20
    evictable: bool = True
    acquired_at: float = field(default_factory=time.time)


class VramSlotManager:
    """Tracks GPU VRAM budget and coordinates local Qwen3-VL-32B <-> Cloud API hot failover."""

    def __init__(
        self,
        total_mb: int = 49140,
        reserve_mb: int = 4096,
        cloud_failover_provider: str = "gemini",
        probe_gpu: bool = True,
    ) -> None:
        self.total_mb = int(total_mb)
        self.reserve_mb = int(reserve_mb)
        self.cloud_failover_provider = cloud_failover_provider
        self.probe_gpu = probe_gpu
        self._lock = threading.RLock()
        self._slots: dict[str, VramSlot] = {}
        self._evict_callbacks: list[Callable[[str, str], None]] = []
        self._restore_callbacks: list[Callable[[], None]] = []
        self.cloud_failover_active: bool = False
        self.failover_reason: str = ""

    def register_evict_callback(self, fn: Callable[[str, str], None]) -> None:
        with self._lock:
            self._evict_callbacks.append(fn)

    def register_restore_callback(self, fn: Callable[[], None]) -> None:
        with self._lock:
            self._restore_callbacks.append(fn)

    def query_hardware_vram_mb(self) -> tuple[int, int, int]:
        """Return (total_mb, used_mb, free_mb) via nvidia-smi or configured budget fallback."""
        if self.probe_gpu and shutil.which("nvidia-smi"):
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=1.5,
                ).strip()
                first = out.splitlines()[0]
                parts = [int(x.strip()) for x in first.split(",")]
                if len(parts) == 3:
                    self.total_mb = parts[0]
                    return parts[0], parts[1], parts[2]
            except Exception:
                pass
        allocated = sum(s.vram_mb for s in self._slots.values())
        return self.total_mb, allocated, max(0, self.total_mb - allocated)

    def allocated_mb(self) -> int:
        with self._lock:
            return sum(s.vram_mb for s in self._slots.values())

    def available_budget_mb(self) -> int:
        with self._lock:
            return max(0, self.total_mb - self.reserve_mb - self.allocated_mb())

    def request_slot(
        self,
        name: str,
        vram_mb: int,
        *,
        priority: int = 50,
        evictable: bool = True,
    ) -> tuple[bool, list[str]]:
        """Reserve VRAM slot; automatically evicts lower-priority local_vlm if needed."""
        evicted: list[str] = []
        with self._lock:
            if name in self._slots:
                return True, evicted
            usable = self.total_mb - self.reserve_mb
            if vram_mb > usable:
                return False, evicted

            while self.available_budget_mb() < vram_mb:
                candidates = [
                    s for s in self._slots.values() if s.evictable and s.priority < priority
                ]
                if not candidates:
                    return False, evicted
                victim = sorted(candidates, key=lambda s: (s.priority, -s.vram_mb))[0]
                del self._slots[victim.name]
                evicted.append(victim.name)
                if victim.name == "local_vlm":
                    self.cloud_failover_active = True
                    self.failover_reason = f"Evicted local_vlm ({victim.vram_mb} MB) for {name} ({vram_mb} MB)"
                for cb in list(self._evict_callbacks):
                    try:
                        cb(victim.name, name)
                    except Exception:
                        pass

            self._slots[name] = VramSlot(name=name, vram_mb=int(vram_mb), priority=priority, evictable=evictable)
            return True, evicted

    def release_slot(self, name: str) -> None:
        with self._lock:
            self._slots.pop(name, None)
            if self.cloud_failover_active and self.available_budget_mb() >= 26000:
                self.cloud_failover_active = False
                self.failover_reason = ""
                for cb in list(self._restore_callbacks):
                    try:
                        cb()
                    except Exception:
                        pass

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            hw_total, hw_used, hw_free = self.query_hardware_vram_mb()
            return {
                "total_mb": hw_total,
                "reserve_mb": self.reserve_mb,
                "hw_used_mb": hw_used,
                "hw_free_mb": hw_free,
                "allocated_slots_mb": self.allocated_mb(),
                "available_budget_mb": self.available_budget_mb(),
                "slots": [
                    {"name": s.name, "vram_mb": s.vram_mb, "priority": s.priority, "evictable": s.evictable}
                    for s in self._slots.values()
                ],
                "cloud_failover_active": self.cloud_failover_active,
                "cloud_failover_provider": self.cloud_failover_provider,
                "failover_reason": self.failover_reason,
            }
