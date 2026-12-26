"""On-demand vision model lifecycle manager with idle auto-unload and clean shutdown."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

from rebot_contracts.hub_logging import log_hub_event


def _query_yoloe_status() -> dict[str, Any]:
    try:
        from rebot_perception_plugins.yoloe_detector import yoloe_detector_status  # noqa: PLC0415

        return yoloe_detector_status()
    except Exception:
        return {"loaded": False, "device": "", "idle_s": None, "classes_count": 0}


def _unload_yoloe() -> bool:
    try:
        from rebot_perception_plugins.yoloe_detector import unload_yoloe_detector  # noqa: PLC0415

        return bool(unload_yoloe_detector())
    except Exception:
        return False


def _query_deep_grasp_status() -> dict[str, Any]:
    try:
        from rebot_grasp_plugins.deep_grasp_estimators import deep_grasp_models_status  # noqa: PLC0415

        return deep_grasp_models_status()
    except Exception:
        return {"graspnet": {"loaded": False, "idle_s": None}, "anygrasp": {"loaded": False, "idle_s": None}}


def _unload_deep_grasp(targets: tuple[str, ...]) -> dict[str, bool]:
    try:
        from rebot_grasp_plugins.deep_grasp_estimators import unload_deep_grasp_models  # noqa: PLC0415

        return dict(unload_deep_grasp_models(targets=targets))
    except Exception:
        return {t: False for t in targets}


class VisionModelLifecycleManager:
    """Reaps idle in-process vision models (YOLOE/GraspNet/AnyGrasp) and managed FoundationPose."""

    def __init__(
        self,
        *,
        idle_timeout_s: float = 60.0,
        poll_interval_s: float = 5.0,
        is_busy_fn: Callable[[], dict[str, bool]] | None = None,
        fp_client_getter: Callable[[], Any] | None = None,
        vram: Any = None,
        on_unload: Callable[[list[str]], None] | None = None,
    ) -> None:
        self.idle_timeout_s = max(0.01, float(idle_timeout_s))
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self._is_busy_fn = is_busy_fn
        self._fp_client_getter = fp_client_getter
        self.vram = vram
        self._on_unload = on_unload

        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_unload_ts: float = 0.0
        self._last_unloaded: list[str] = []

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_evt.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True, name="rebot-vision-reaper")
            self._thread.start()

    def stop(self, *, unload: bool = True) -> None:
        self._stop_evt.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.0)
        with self._lock:
            self._thread = None
        if unload:
            self.unload_all(stop_foundationpose=True)

    def _safe_busy(self) -> dict[str, bool]:
        if self._is_busy_fn is None:
            return {}
        try:
            raw = self._is_busy_fn()
            return dict(raw) if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _fp_status(self) -> tuple[bool, float | None]:
        if self._fp_client_getter is None:
            return False, None
        try:
            client = self._fp_client_getter()
            if client is None:
                return False, None
            idle_fn = getattr(client, "idle_seconds", None)
            idle = idle_fn() if callable(idle_fn) else None
            proc = getattr(client, "_proc", None)
            running = proc is not None and proc.poll() is None
            return bool(running), (float(idle) if isinstance(idle, (int, float)) else None)
        except Exception:
            return False, None

    def _record_unloaded(self, unloaded: list[str], *, reason: str) -> None:
        if not unloaded:
            return
        with self._lock:
            self._last_unload_ts = time.time()
            self._last_unloaded = list(unloaded)
        try:
            log_hub_event(
                "perception",
                "vision_models_auto_unloaded",
                level="INFO",
                summary=f"Unloaded vision models ({reason}): {', '.join(unloaded)}",
                data={"models": unloaded, "reason": reason},
            )
        except Exception:
            pass
        if callable(self._on_unload):
            try:
                self._on_unload(list(unloaded))
            except Exception:
                pass

    def reap_idle_once(self, idle_timeout_s: float | None = None) -> dict[str, Any]:
        timeout = self.idle_timeout_s if idle_timeout_s is None else max(0.0, float(idle_timeout_s))
        busy = self._safe_busy()
        unloaded: list[str] = []

        if not busy.get("yoloe"):
            y_st = _query_yoloe_status()
            if y_st.get("loaded") and y_st.get("idle_s") is not None and float(y_st["idle_s"]) >= timeout:
                if _unload_yoloe():
                    unloaded.append("yoloe")

        if not busy.get("deep_grasp"):
            dg_st = _query_deep_grasp_status()
            targets_to_drop: list[str] = []
            for key in ("graspnet", "anygrasp"):
                info = dg_st.get(key) or {}
                if info.get("loaded") and info.get("idle_s") is not None and float(info["idle_s"]) >= timeout:
                    targets_to_drop.append(key)
            if targets_to_drop:
                res = _unload_deep_grasp(tuple(targets_to_drop))
                for key, dropped in res.items():
                    if dropped:
                        unloaded.append(key)

        if not busy.get("foundationpose"):
            fp_running, fp_idle = self._fp_status()
            if fp_running and fp_idle is not None and fp_idle >= timeout and self._fp_client_getter is not None:
                client = self._fp_client_getter()
                if client is not None and hasattr(client, "stop_server"):
                    try:
                        client.stop_server()
                        unloaded.append("foundationpose")
                    except Exception:
                        pass

        self._record_unloaded(unloaded, reason=f"idle>={timeout:g}s")
        return {"ok": True, "unloaded": unloaded, "status": self.status_dict()}

    def unload_all(self, *, stop_foundationpose: bool = True) -> dict[str, Any]:
        unloaded: list[str] = []
        if _unload_yoloe():
            unloaded.append("yoloe")
        dg_res = _unload_deep_grasp(("graspnet", "anygrasp"))
        for key, dropped in dg_res.items():
            if dropped:
                unloaded.append(key)
        if stop_foundationpose and self._fp_client_getter is not None:
            fp_running, _ = self._fp_status()
            if fp_running:
                client = self._fp_client_getter()
                if client is not None and hasattr(client, "stop_server"):
                    try:
                        client.stop_server()
                        unloaded.append("foundationpose")
                    except Exception:
                        pass
        self._record_unloaded(unloaded, reason="manual_or_shutdown")
        return {"ok": True, "unloaded": unloaded, "status": self.status_dict()}

    def status_dict(self) -> dict[str, Any]:
        busy = self._safe_busy()
        y_st = _query_yoloe_status()
        dg_st = _query_deep_grasp_status()
        fp_running, fp_idle = self._fp_status()
        active_consumers = [k for k, v in busy.items() if v]
        any_loaded = bool(
            y_st.get("loaded")
            or (dg_st.get("graspnet") or {}).get("loaded")
            or (dg_st.get("anygrasp") or {}).get("loaded")
            or fp_running
        )
        with self._lock:
            last_unload_ts = self._last_unload_ts
            last_unloaded = list(self._last_unloaded)
        return {
            "mode": "on_demand",
            "idle_timeout_s": self.idle_timeout_s,
            "any_loaded": any_loaded,
            "active_consumers": active_consumers,
            "yoloe": y_st,
            "graspnet": dg_st.get("graspnet") or {"loaded": False, "idle_s": None},
            "anygrasp": dg_st.get("anygrasp") or {"loaded": False, "idle_s": None},
            "foundationpose": {
                "managed_running": fp_running,
                "idle_s": round(fp_idle, 1) if fp_idle is not None else None,
            },
            "last_unload_ts": last_unload_ts,
            "last_unloaded": last_unloaded,
        }

    def _loop(self) -> None:
        while not self._stop_evt.wait(timeout=self.poll_interval_s):
            try:
                self.reap_idle_once()
            except Exception:
                pass
