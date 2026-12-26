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
from rebot_contracts.env_guard import get_hub_root

_WORKER = get_hub_root() / "workers" / "foundationpose"
DEFAULT_FP_SCRIPT = os.environ.get("REBOT_FOUNDATIONPOSE_SCRIPT", str(_WORKER / "scripts/foundationpose_server.py"))
DEFAULT_FP_MESH_DIRS = [os.environ.get("REBOT_FOUNDATIONPOSE_MESH_DIR", ""), str(_WORKER / "assets/meshes")]


_EXTENTS_CACHE: dict[tuple[str, float], list[float]] = {}


def _probe_mesh_extents_cm(path: Path) -> list[float] | None:
    """Lightweight cached OBJ/PLY vertex min/max extent lookup in cm (no Open3D required)."""
    try:
        st = path.stat()
        key = (str(path.resolve()), float(st.st_mtime))
        if key in _EXTENTS_CACHE:
            return list(_EXTENTS_CACHE[key])
        suffix = path.suffix.lower()
        mins = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
        maxs = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
        found = 0
        if suffix == ".obj":
            with path.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.startswith("v "):
                        parts = line.split()
                        if len(parts) >= 4:
                            vx, vy, vz = float(parts[1]), float(parts[2]), float(parts[3])
                            if np.isfinite(vx) and np.isfinite(vy) and np.isfinite(vz):
                                mins = np.minimum(mins, (vx, vy, vz))
                                maxs = np.maximum(maxs, (vx, vy, vz))
                                found += 1
        if found >= 4 and np.isfinite(mins).all() and np.isfinite(maxs).all():
            ext_cm = [round(float(x) * 100.0, 2) for x in (maxs - mins).tolist()]
            _EXTENTS_CACHE[key] = ext_cm
            return list(ext_cm)
    except Exception:
        pass
    return None


def list_foundationpose_meshes() -> list[dict[str, Any]]:
    """List available .obj/.ply/.stl CAD meshes for FoundationPose 6D tracking."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_dir in DEFAULT_FP_MESH_DIRS:
        if not raw_dir:
            continue
        p = Path(raw_dir)
        if not p.is_dir():
            continue
        for ext in ("*.obj", "*.ply", "*.stl", "*.glb"):
            for f in sorted(p.glob(ext)):
                fp = str(f.resolve())
                if fp in seen:
                    continue
                seen.add(fp)
                item: dict[str, Any] = {"name": f.stem, "filename": f.name, "path": fp, "oversized": False}
                meta_p = f.with_suffix(".scan.json")
                if meta_p.is_file():
                    try:
                        m = json.loads(meta_p.read_text(encoding="utf-8"))
                        if isinstance(m.get("extents_cm"), list):
                            ext_cm = [float(x) for x in m["extents_cm"]]
                            item["extents_cm"] = ext_cm
                            if ext_cm and max(ext_cm) > 35.0:
                                item["oversized"] = True
                        if m.get("mode"):
                            item["scan_mode"] = str(m["mode"])
                        if m.get("label"):
                            item["label"] = str(m["label"])
                        if isinstance(m.get("preview_jpeg_b64"), str) and m["preview_jpeg_b64"]:
                            item["preview_jpeg_b64"] = m["preview_jpeg_b64"]
                    except Exception:
                        pass
                if "extents_cm" not in item:
                    probed = _probe_mesh_extents_cm(f)
                    if probed is not None:
                        item["extents_cm"] = probed
                        if max(probed) > 35.0:
                            item["oversized"] = True
                out.append(item)
    return out


def valid_camera_pose(T):
    return (T.shape==(4,4) and np.isfinite(T).all() and T[2,3]>0
            and np.allclose(T[3],(0,0,0,1),atol=1e-5)
            and np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=.005)
            and np.linalg.det(T[:3,:3])>.995)


class FoundationPoseClient:
    """Thread-safe HTTP client + one-click subprocess manager for local FoundationPose."""

    def __init__(self, base_url: str = DEFAULT_FP_URL) -> None:
        self.base_url = base_url.rstrip("/")
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[str] | None = None
        self._log_fh: Any = None
        self._log_path: str = ""
        self._last_error = ""
        self._active_mesh = ""
        self._last_used_mono: float = 0.0

    def _resolve_log_path(self) -> Path:
        try:
            from rebot_contracts.hub_logging import get_active_log_session_dir

            session_dir = get_active_log_session_dir()
            if session_dir is not None:
                return Path(session_dir) / "foundationpose.log"
        except Exception:
            pass
        fallback = Path("/tmp/rebot_hub/foundationpose.log")
        fallback.parent.mkdir(parents=True, exist_ok=True)
        return fallback

    def _close_log_fh_locked(self) -> None:
        if self._log_fh is not None:
            try:
                self._log_fh.flush()
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    def _tail_log_locked(self, max_chars: int = 600) -> str:
        if not self._log_path:
            return ""
        try:
            p = Path(self._log_path)
            if p.is_file():
                return p.read_text(encoding="utf-8", errors="ignore")[-max_chars:].strip()
        except Exception:
            pass
        return ""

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
        h_data = h.get("data") if isinstance(h.get("data"), dict) else {}
        with self._lock:
            proc_running = self._proc is not None and self._proc.poll() is None
            return {
                "online": bool(h.get("online")),
                "managed_running": proc_running,
                "url": self.base_url,
                "python_exists": Path(DEFAULT_FP_PYTHON).is_file(),
                "script_exists": Path(DEFAULT_FP_SCRIPT).is_file(),
                "active_mesh": str(h_data.get("active_mesh") or self._active_mesh),
                "device": str(h_data.get("device") or ""),
                "avg_track_ms": float(h_data.get("avg_track_ms") or 0.0),
                "registered": bool(h_data.get("registered", False)),
                "log_path": self._log_path,
                "meshes": list_foundationpose_meshes(),
                "last_error": self._last_error,
            }

    def start_server(self, *, mesh_path: str = "", port: int = 5055, wait_s: float = 25.0) -> dict[str, Any]:
        h = self.health(timeout_s=0.5)
        if h.get("online"):
            with self._lock:
                if mesh_path:
                    self._active_mesh = mesh_path
                self._last_used_mono = time.monotonic()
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
            self._close_log_fh_locked()
            log_path = self._resolve_log_path()
            self._log_path = str(log_path)
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                self._log_fh = log_path.open("a", encoding="utf-8")
                self._log_fh.write(f"\n=== FoundationPose starting @ {time.strftime('%Y-%m-%d %H:%M:%S')} cmd={cmd} ===\n")
                self._log_fh.flush()
                self._proc = subprocess.Popen(
                    cmd,
                    stdout=self._log_fh,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                self._active_mesh = mesh_path
                self._last_used_mono = time.monotonic()
                self._last_error = ""
            except Exception as exc:
                self._close_log_fh_locked()
                self._last_error = str(exc)
                return {"ok": False, "error": str(exc), **self.status_dict()}

        t_start = time.perf_counter()
        try:
            from rebot_contracts.hub_logging import log_hub_event as _log_fp
        except Exception:
            _log_fp = None
        if _log_fp is not None:
            _log_fp(
                "vision.foundationpose",
                "fp_server_starting",
                level="INFO",
                summary=f"Starting FoundationPose server on :{port} (mesh={mesh_path or 'default'})",
                data={"port": int(port), "mesh_path": mesh_path, "log_path": self._log_path},
            )
        deadline = time.monotonic() + max(1.0, float(wait_s))
        while time.monotonic() < deadline:
            if self.health(timeout_s=0.5).get("online"):
                st = self.status_dict()
                if _log_fp is not None:
                    _log_fp(
                        "vision.foundationpose",
                        "fp_server_ready",
                        level="INFO",
                        summary=f"FoundationPose server ready ({st.get('device') or 'unknown'})",
                        duration_ms=(time.perf_counter() - t_start) * 1000.0,
                        data={"device": st.get("device"), "active_mesh": st.get("active_mesh"), "port": int(port)},
                    )
                return {"ok": True, **st}
            with self._lock:
                if self._proc is not None and self._proc.poll() is not None:
                    rc = self._proc.returncode
                    tail = self._tail_log_locked(600)
                    self._close_log_fh_locked()
                    self._last_error = f"FoundationPose 进程提前退出: {tail} (日志: {self._log_path})"
                    if _log_fp is not None:
                        _log_fp(
                            "vision.foundationpose",
                            "fp_server_exited_early",
                            level="ERROR",
                            summary=f"FoundationPose exited early (rc={rc})",
                            reason_code="fp_process_exited",
                            duration_ms=(time.perf_counter() - t_start) * 1000.0,
                            data={"returncode": rc, "log_tail": tail[:400], "log_path": self._log_path},
                        )
                    return {"ok": False, "error": self._last_error, **self.status_dict()}
            time.sleep(0.35)
        return {"ok": True, "starting": True, **self.status_dict()}

    def idle_seconds(self) -> float | None:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return None
            return max(0.0, time.monotonic() - self._last_used_mono) if self._last_used_mono > 0.0 else 0.0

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
            self._last_used_mono = 0.0
            self._close_log_fh_locked()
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

    def reset(self) -> bool:
        return bool((self._post_json("/reset", {}) or {}).get("ok"))

    def reload_mesh(self, mesh_path: str, mesh_name: str = "") -> dict[str, Any]:
        """Hot-reload a newly scanned or overwritten mesh into the running :5055 FoundationPose server."""
        p = str(Path(mesh_path).expanduser().resolve())
        name = mesh_name or Path(p).stem
        with self._lock:
            self._active_mesh = p
            self._last_used_mono = time.monotonic()
        if not self.health(timeout_s=0.35).get("online"):
            return {"ok": True, "online": False, "active_mesh": p, "mesh_name": name}
        resp = self._post_json("/reload_mesh", {"mesh_path": p, "mesh_name": name}, timeout_s=5.0)
        return resp or {"ok": False, "online": True, "error": self._last_error}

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
        with self._lock:
            self._last_used_mono = time.monotonic()
        try:
            import cv2

            _, rgb_buf = cv2.imencode(".jpg", cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            depth_mm = np.clip(np.nan_to_num(depth_m, nan=0.0) * 1000.0, 0, 65535).astype(np.uint16)
            _, d_buf = cv2.imencode(".png", depth_mm)
            payload: dict[str, Any] = {
                "rgb_jpeg_b64": base64.b64encode(rgb_buf.tobytes()).decode("ascii"),
                "depth_png_b64": base64.b64encode(d_buf.tobytes()).decode("ascii"),
                "K": np.asarray(K, dtype=np.float64).reshape(3, 3).tolist(),
                "mesh_name": Path(mesh_path or self._active_mesh).stem or "target_box",
            }
            if mask_u8 is not None:
                _, m_buf = cv2.imencode(".png", mask_u8.astype(np.uint8))
                payload["mask_png_b64"] = base64.b64encode(m_buf.tobytes()).decode("ascii")
            ep = "/register" if mode == "register" else "/track_one"
            resp = self._post_json(ep, payload, timeout_s=1.8)
            if not resp or not resp.get("ok"):
                return None
            pose = resp.get("pose_4x4") or resp.get("T_obj2cam")
            if pose is None:
                return None
            T = np.asarray(pose, dtype=np.float64).reshape(4, 4)
            if not valid_camera_pose(T):
                return None
            return T
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
            return None
