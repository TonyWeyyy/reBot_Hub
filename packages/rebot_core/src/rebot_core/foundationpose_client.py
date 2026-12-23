"""HTTP client & managed local launcher for FoundationPose 6D pose service (:5055)."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_FP_URL = os.environ.get("REBOT_FOUNDATIONPOSE_URL", "http://127.0.0.1:5055")
DEFAULT_FP_PYTHON = os.environ.get("REBOT_FOUNDATIONPOSE_PYTHON", "/home/tony/miniforge3/envs/foundationpose/bin/python")
DEFAULT_FP_SCRIPT = os.environ.get(
    "REBOT_FOUNDATIONPOSE_SCRIPT",
    "/home/tony/wey/rebot_developer/rebot_more/04_dynamic_6d_cbf_grasping/scripts/foundationpose_server.py",
)
DEFAULT_FP_MESH_DIRS = [
    os.environ.get("REBOT_FOUNDATIONPOSE_MESH_DIR", ""),
    "/home/tony/wey/rebot_developer/rebot_more/04_dynamic_6d_cbf_grasping/assets/meshes",
]


def list_foundationpose_meshes() -> list[dict[str, str]]:
    """List available .obj/.ply/.stl CAD meshes for FoundationPose 6D tracking."""
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for raw_dir in DEFAULT_FP_MESH_DIRS:
        if not raw_dir:
            continue
        p = Path(raw_dir)
        if not p.is_dir():
            continue
        for ext in ("*.obj", "*.ply", "*.stl"):
            for f in sorted(p.glob(ext)):
                fp = str(f.resolve())
                if fp in seen:
                    continue
                seen.add(fp)
                out.append({"name": f.stem, "filename": f.name, "path": fp})
    return out


class FoundationPoseClient:
    """Thread-safe HTTP client + one-click subprocess manager for local FoundationPose."""

    def __init__(self, base_url: str = DEFAULT_FP_URL) -> None:
        self.base_url = base_url.rstrip("/")
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[str] | None = None
        self._last_error = ""
        self._active_mesh = ""

    def health(self, timeout_s: float = 0.8) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}/health", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return {"online": True, "url": self.base_url, "data": data}
        except Exception as exc:
            return {"online": False, "url": self.base_url, "error": str(exc)}

    def status_dict(self) -> dict[str, Any]:
        h = self.health(timeout_s=0.35)
        with self._lock:
            proc_running = self._proc is not None and self._proc.poll() is None
            return {
                "online": bool(h.get("online")),
                "managed_running": proc_running,
                "url": self.base_url,
                "python_exists": Path(DEFAULT_FP_PYTHON).is_file(),
                "script_exists": Path(DEFAULT_FP_SCRIPT).is_file(),
                "active_mesh": self._active_mesh,
                "meshes": list_foundationpose_meshes(),
                "last_error": self._last_error,
            }

    def start_server(self, *, mesh_path: str = "", port: int = 5055, wait_s: float = 12.0) -> dict[str, Any]:
        h = self.health(timeout_s=0.5)
        if h.get("online"):
            with self._lock:
                if mesh_path:
                    self._active_mesh = mesh_path
            return {"ok": True, "already_running": True, **self.status_dict()}
        if not Path(DEFAULT_FP_PYTHON).is_file():
            err = f"未找到 FoundationPose Python 环境: {DEFAULT_FP_PYTHON}"
            with self._lock:
                self._last_error = err
            return {"ok": False, "error": err, **self.status_dict()}
        if not Path(DEFAULT_FP_SCRIPT).is_file():
            err = f"未找到 FoundationPose 服务脚本: {DEFAULT_FP_SCRIPT}"
            with self._lock:
                self._last_error = err
            return {"ok": False, "error": err, **self.status_dict()}

        cmd = [DEFAULT_FP_PYTHON, DEFAULT_FP_SCRIPT, "--port", str(int(port))]
        if mesh_path:
            cmd.extend(["--mesh", mesh_path])
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()
            try:
                self._proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                self._active_mesh = mesh_path
                self._last_error = ""
            except Exception as exc:
                self._last_error = str(exc)
                return {"ok": False, "error": str(exc), **self.status_dict()}

        deadline = time.monotonic() + max(1.0, float(wait_s))
        while time.monotonic() < deadline:
            if self.health(timeout_s=0.5).get("online"):
                return {"ok": True, **self.status_dict()}
            with self._lock:
                if self._proc is not None and self._proc.poll() is not None:
                    stderr_txt = ""
                    try:
                        stderr_txt = (self._proc.stderr.read() or "")[-400:] if self._proc.stderr else ""
                    except Exception:
                        pass
                    self._last_error = f"FoundationPose 进程提前退出: {stderr_txt}"
                    return {"ok": False, "error": self._last_error, **self.status_dict()}
            time.sleep(0.35)
        return {"ok": True, "starting": True, **self.status_dict()}

    def stop_server(self) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=3.0)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
                self._proc = None
        return {"ok": True, **self.status_dict()}

    def _post_json(self, path: str, payload: dict[str, Any], timeout_s: float = 2.0) -> dict[str, Any] | None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
            return None

    def register_or_track(
        self,
        *,
        rgb_u8: np.ndarray,
        depth_m: np.ndarray,
        K: np.ndarray,
        mask_u8: np.ndarray | None = None,
        mesh_path: str = "",
        mode: str = "track",
    ) -> np.ndarray | None:
        """Query :5055 FoundationPose for 4x4 T_obj2cam pose matrix, returning None on failure."""
        try:
            import cv2

            _, rgb_buf = cv2.imencode(".jpg", cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            depth_mm = np.clip(np.nan_to_num(depth_m, nan=0.0) * 1000.0, 0, 65535).astype(np.uint16)
            _, d_buf = cv2.imencode(".png", depth_mm)
            payload: dict[str, Any] = {
                "rgb_b64": base64.b64encode(rgb_buf.tobytes()).decode("ascii"),
                "depth_b64": base64.b64encode(d_buf.tobytes()).decode("ascii"),
                "K": np.asarray(K, dtype=np.float64).reshape(3, 3).tolist(),
                "mesh_path": mesh_path or self._active_mesh,
            }
            if mask_u8 is not None:
                _, m_buf = cv2.imencode(".png", mask_u8.astype(np.uint8))
                payload["mask_b64"] = base64.b64encode(m_buf.tobytes()).decode("ascii")
            ep = "/register" if mode == "register" else "/track"
            resp = self._post_json(ep, payload, timeout_s=1.8)
            if not resp or not resp.get("ok"):
                return None
            pose = resp.get("pose_4x4") or resp.get("T_obj2cam")
            if pose is None:
                return None
            T = np.asarray(pose, dtype=np.float64).reshape(4, 4)
            if not np.all(np.isfinite(T)):
                return None
            return T
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
            return None
