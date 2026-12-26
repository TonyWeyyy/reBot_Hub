"""Persistent configuration store for force-control spots & panoramic scan viewpoints."""

from __future__ import annotations

import copy
import json
import math
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any


def default_skill_workspace_config_path() -> Path:
    return Path("~/.config/rebot_hub/skill_workspace_config.json").expanduser()


def _default_home_q() -> list[float]:
    return [-0.4313, 0.3445, 0.3691, 0.0938, 0.0018, -0.0015]


def _clamp_vec3(raw: Any, fallback: list[float]) -> list[float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        return list(fallback)
    vals = [float(v) for v in raw]
    if not all(math.isfinite(v) for v in vals):
        return list(fallback)
    return [
        round(max(0.10, min(0.50, vals[0])), 4),
        round(max(-0.38, min(0.42, vals[1])), 4),
        round(max(0.025, min(0.48, vals[2])), 4),
    ]


def _validate_q6(raw: Any) -> list[float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 6:
        raise ValueError("关节位姿必须包含 6 个关节角 (rad)")
    vals = [float(v) for v in raw]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("关节位姿包含非有限数值")
    if any(abs(v) > 3.2 for v in vals):
        raise ValueError("关节角超出安全范围 [-3.2, 3.2] rad")
    return [round(v, 5) for v in vals]


def _build_default_panoramic_viewpoints(home_q: list[float] | None = None) -> list[dict[str, Any]]:
    base = _validate_q6(home_q) if home_q and len(home_q) == 6 else _default_home_q()
    offsets = [
        ("vp_left", "左侧视角", 0.35),
        ("vp_center", "正中视角", 0.0),
        ("vp_right", "右侧视角", -0.22),
    ]
    out: list[dict[str, Any]] = []
    for vid, name, dj1 in offsets:
        q = list(base)
        q[0] = round(max(-1.6, min(1.6, q[0] + dj1)), 5)
        out.append(
            {
                "id": vid,
                "name": name,
                "q_rad": q,
                "q_deg": [round(math.degrees(v), 1) for v in q],
                "enabled": True,
                "source": "preset",
            }
        )
    return out


class SkillWorkspaceConfigStore:
    """Thread-safe persisted store for patrol, wipe, place, handover & panoramic viewpoints."""

    def __init__(self, config_path: Path | str | None = None) -> None:
        self._path = Path(config_path).expanduser() if config_path else default_skill_workspace_config_path()
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {
            "dynamic_grasp": {},
            "contact_tasks": {},
            "patrol_waypoints": [
                {"id": "wp_left", "name": "左视点", "pos_m": [0.24, 0.14, 0.26], "q_rad": None, "source": "preset"},
                {"id": "wp_mid", "name": "中视点", "pos_m": [0.26, 0.0, 0.28], "q_rad": None, "source": "preset"},
                {"id": "wp_right", "name": "右视点", "pos_m": [0.24, -0.10, 0.26], "q_rad": None, "source": "preset"},
            ],
            "patrol_collision_torque_nm": 2.8,
            "wipe_patch": {
                "center_m": [0.26, 0.0, 0.055],
                "half_extent_x_m": 0.04,
                "half_extent_y_m": 0.07,
                "normal_force_n": 3.5,
                "cycles": 2,
                "has_taught_center": False,
                "taught_q_rad": None,
            },
            "place_spot": {
                "pos_m": [0.26, 0.0, 0.04],
                "use_current_xy": True,
                "stiffness_z": 80.0,
                "down_force_n": 1.4,
                "contact_torque_nm": 2.2,
                "has_taught_spot": False,
                "taught_q_rad": None,
            },
            "handover_pose": {
                "pos_m": [0.32, 0.0, 0.28],
                "q_rad": None,
                "q_deg": None,
                "pull_torque_nm": 1.5,
                "collision_torque_nm": 2.6,
                "wait_timeout_s": 15.0,
                "has_taught_pose": False,
            },
            "handover_points": [
                {
                    "id": "hp_default",
                    "name": "默认递物点",
                    "pos_m": [0.32, 0.0, 0.28],
                    "q_rad": None,
                    "q_deg": None,
                    "source": "preset",
                    "is_default": True,
                }
            ],
            "default_handover_point_id": "hp_default",
            "panoramic_viewpoints": _build_default_panoramic_viewpoints(),
            "updated_at": time.time(),
        }
        self._load()

    @property
    def config_path(self) -> Path:
        return self._path

    def _load(self) -> None:
        with self._lock:
            if not self._path.is_file():
                return
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    return
                for key in ("dynamic_grasp", "contact_tasks", "patrol_waypoints", "patrol_collision_torque_nm", "wipe_patch", "place_spot", "handover_pose", "handover_points", "default_handover_point_id", "panoramic_viewpoints"):
                    if key in raw and raw[key] is not None:
                        if isinstance(self._data.get(key), dict) and isinstance(raw[key], dict):
                            self._data[key].update(raw[key])
                        else:
                            self._data[key] = raw[key]
            except Exception:
                pass

    def _save_unlocked(self) -> None:
        self._data["updated_at"] = time.time()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self._path)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)

    # ── Patrol ────────────────────────────────────────────────────────────
    def save_task_settings(self, key, settings):
        if key not in ("dynamic_grasp", "contact_tasks"):
            raise ValueError(key)
        with self._lock:
            self._data[key] = dict(settings)
            self._save_unlocked()
        return self.snapshot()[key]

    def _clear_confirmation(self, task):
        state = self._data.get("contact_tasks", {}).get(task)
        if state:
            state["confirmed"] = False
            if task == "patrol":
                state.update(resume_index=0, clearance_m=0.0)

    def update_patrol(self, *, collision_torque_nm: float | None = None, waypoints: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        with self._lock:
            self._clear_confirmation("patrol")
            if collision_torque_nm is not None:
                self._data["patrol_collision_torque_nm"] = round(max(1.2, min(6.0, float(collision_torque_nm))), 2)
            if isinstance(waypoints, list):
                cleaned: list[dict[str, Any]] = []
                for idx, wp in enumerate(waypoints[:8], start=1):
                    if not isinstance(wp, dict):
                        continue
                    cleaned.append(
                        {
                            "id": str(wp.get("id") or f"wp_{uuid.uuid4().hex[:5]}"),
                            "name": str(wp.get("name") or f"视点{idx}").strip(),
                            "pos_m": _clamp_vec3(wp.get("pos_m"), [0.25, 0.0, 0.26]),
                            "q_rad": _validate_q6(wp["q_rad"]) if isinstance(wp.get("q_rad"), list) and len(wp["q_rad"]) == 6 else None,
                            "source": str(wp.get("source") or "custom"),
                        }
                    )
                if cleaned or not waypoints:
                    self._data["patrol_waypoints"] = cleaned
            self._save_unlocked()
            return self.snapshot()

    def add_patrol_waypoint(self, *, name: str, pos_m: list[float], q_rad: list[float] | None = None) -> dict[str, Any]:
        with self._lock:
            wps = list(self._data.get("patrol_waypoints") or [])
            if len(wps) >= 8:
                wps = wps[-7:]
            wps.append(
                {
                    "id": f"wp_{uuid.uuid4().hex[:5]}",
                    "name": (name or f"拖教点{len(wps) + 1}").strip()[:24],
                    "pos_m": _clamp_vec3(pos_m, [0.25, 0.0, 0.26]),
                    "q_rad": _validate_q6(q_rad) if q_rad is not None else None,
                    "source": "taught",
                }
            )
            self._clear_confirmation("patrol")
            self._data["patrol_waypoints"] = wps
            self._save_unlocked()
            return self.snapshot()

    def remove_patrol_waypoint(self, wp_id: str) -> dict[str, Any]:
        with self._lock:
            wps = [w for w in (self._data.get("patrol_waypoints") or []) if w.get("id") != wp_id]
            self._clear_confirmation("patrol")
            self._data["patrol_waypoints"] = wps
            self._save_unlocked()
            return self.snapshot()

    # ── Wipe ──────────────────────────────────────────────────────────────
    def update_wipe_patch(self, patch: dict[str, Any], *, taught_q_rad: list[float] | None = None) -> dict[str, Any]:
        with self._lock:
            cur = dict(self._data["wipe_patch"])
            if "center_m" in patch and patch["center_m"] is not None:
                cur["center_m"] = _clamp_vec3(patch["center_m"], cur["center_m"])
            if "half_extent_x_m" in patch and patch["half_extent_x_m"] is not None:
                cur["half_extent_x_m"] = round(max(0.015, min(0.09, float(patch["half_extent_x_m"]))), 4)
            if "half_extent_y_m" in patch and patch["half_extent_y_m"] is not None:
                cur["half_extent_y_m"] = round(max(0.02, min(0.14, float(patch["half_extent_y_m"]))), 4)
            if "normal_force_n" in patch and patch["normal_force_n"] is not None:
                cur["normal_force_n"] = round(max(1.0, min(8.0, float(patch["normal_force_n"]))), 2)
            if "cycles" in patch and patch["cycles"] is not None:
                cur["cycles"] = max(1, min(5, int(patch["cycles"])))
            if taught_q_rad is not None:
                cur["taught_q_rad"] = _validate_q6(taught_q_rad)
                cur["has_taught_center"] = True
            elif "has_taught_center" in patch:
                cur["has_taught_center"] = bool(patch["has_taught_center"])
            self._clear_confirmation("wipe")
            self._data["wipe_patch"] = cur
            self._save_unlocked()
            return self.snapshot()

    # ── Compliant Place ───────────────────────────────────────────────────
    def update_place_spot(self, patch: dict[str, Any], *, taught_q_rad: list[float] | None = None) -> dict[str, Any]:
        with self._lock:
            cur = dict(self._data["place_spot"])
            if "pos_m" in patch and patch["pos_m"] is not None:
                cur["pos_m"] = _clamp_vec3(patch["pos_m"], cur["pos_m"])
            if "use_current_xy" in patch and patch["use_current_xy"] is not None:
                cur["use_current_xy"] = bool(patch["use_current_xy"])
            if "stiffness_z" in patch and patch["stiffness_z"] is not None:
                cur["stiffness_z"] = round(max(30.0, min(220.0, float(patch["stiffness_z"]))), 1)
            if "down_force_n" in patch and patch["down_force_n"] is not None:
                cur["down_force_n"] = round(max(0.5, min(5.0, float(patch["down_force_n"]))), 2)
            if "contact_torque_nm" in patch and patch["contact_torque_nm"] is not None:
                cur["contact_torque_nm"] = round(max(1.0, min(5.0, float(patch["contact_torque_nm"]))), 2)
            if taught_q_rad is not None:
                cur["taught_q_rad"] = _validate_q6(taught_q_rad)
                cur["has_taught_spot"] = True
                cur["use_current_xy"] = False
            elif "has_taught_spot" in patch:
                cur["has_taught_spot"] = bool(patch["has_taught_spot"])
            self._clear_confirmation("place")
            self._data["place_spot"] = cur
            self._save_unlocked()
            return self.snapshot()

    # ── Handover ──────────────────────────────────────────────────────────
    def update_handover_pose(self, patch: dict[str, Any], *, taught_q_rad: list[float] | None = None) -> dict[str, Any]:
        with self._lock:
            cur = dict(self._data["handover_pose"])
            if "pos_m" in patch and patch["pos_m"] is not None:
                cur["pos_m"] = _clamp_vec3(patch["pos_m"], cur["pos_m"])
            if "pull_torque_nm" in patch and patch["pull_torque_nm"] is not None:
                cur["pull_torque_nm"] = round(max(0.8, min(4.0, float(patch["pull_torque_nm"]))), 2)
            if "collision_torque_nm" in patch and patch["collision_torque_nm"] is not None:
                cur["collision_torque_nm"] = round(max(1.2, min(5.0, float(patch["collision_torque_nm"]))), 2)
            if "wait_timeout_s" in patch and patch["wait_timeout_s"] is not None:
                cur["wait_timeout_s"] = round(max(3.0, min(60.0, float(patch["wait_timeout_s"]))), 1)
            if taught_q_rad is not None:
                q_ok = _validate_q6(taught_q_rad)
                cur["q_rad"] = q_ok
                cur["q_deg"] = [round(math.degrees(v), 1) for v in q_ok]
                cur["has_taught_pose"] = True
            elif "has_taught_pose" in patch:
                cur["has_taught_pose"] = bool(patch["has_taught_pose"])
            self._data["handover_pose"] = cur
            self._save_unlocked()
            return self.snapshot()

    def list_handover_points(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(list(self._data.get("handover_points") or []))

    def add_handover_point(
        self,
        *,
        name: str,
        pos_m: list[float],
        q_rad: list[float] | None = None,
        set_default: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            pts = list(self._data.get("handover_points") or [])
            clean_name = (name or f"递物点{len(pts) + 1}").strip()[:24]
            q_ok = _validate_q6(q_rad) if q_rad is not None else None
            p_ok = _clamp_vec3(pos_m, [0.32, 0.0, 0.28])
            entry = {
                "id": f"hp_{uuid.uuid4().hex[:5]}",
                "name": clean_name,
                "pos_m": p_ok,
                "q_rad": q_ok,
                "q_deg": [round(math.degrees(v), 1) for v in q_ok] if q_ok is not None else None,
                "source": "taught",
                "is_default": bool(set_default),
            }
            if set_default:
                for pt in pts:
                    pt["is_default"] = False
                self._data["default_handover_point_id"] = entry["id"]
                self._data["handover_pose"]["pos_m"] = list(p_ok)
                if q_ok is not None:
                    self._data["handover_pose"]["q_rad"] = list(q_ok)
                    self._data["handover_pose"]["q_deg"] = list(entry["q_deg"])
                    self._data["handover_pose"]["has_taught_pose"] = True
            # Replace existing with same name if present
            pts = [pt for pt in pts if pt.get("name") != clean_name]
            pts.append(entry)
            self._data["handover_points"] = pts[-10:]
            self._save_unlocked()
            return copy.deepcopy(entry)

    def remove_handover_point(self, hp_id: str) -> dict[str, Any]:
        with self._lock:
            pts = [pt for pt in (self._data.get("handover_points") or []) if pt.get("id") != hp_id]
            self._data["handover_points"] = pts
            if self._data.get("default_handover_point_id") == hp_id:
                if pts:
                    pts[0]["is_default"] = True
                    self._data["default_handover_point_id"] = pts[0]["id"]
                else:
                    self._data["default_handover_point_id"] = ""
            self._save_unlocked()
            return self.snapshot()

    def set_default_handover_point(self, hp_id_or_name: str) -> dict[str, Any] | None:
        with self._lock:
            key = str(hp_id_or_name or "").strip().lower()
            target = None
            for pt in (self._data.get("handover_points") or []):
                if str(pt.get("id", "")).lower() == key or str(pt.get("name", "")).lower() == key:
                    target = pt
                    break
            if target is None:
                return None
            for pt in (self._data.get("handover_points") or []):
                pt["is_default"] = pt.get("id") == target.get("id")
            self._data["default_handover_point_id"] = target["id"]
            self._data["handover_pose"]["pos_m"] = list(target["pos_m"])
            if target.get("q_rad") is not None:
                self._data["handover_pose"]["q_rad"] = list(target["q_rad"])
                self._data["handover_pose"]["q_deg"] = list(target.get("q_deg") or [])
                self._data["handover_pose"]["has_taught_pose"] = True
            self._save_unlocked()
            return copy.deepcopy(target)

    def resolve_handover_point(self, name_or_id: str = "") -> dict[str, Any]:
        with self._lock:
            pts = list(self._data.get("handover_points") or [])
            key = str(name_or_id or "").strip().lower()
            if key:
                for pt in pts:
                    if str(pt.get("id", "")).lower() == key or key in str(pt.get("name", "")).lower():
                        return copy.deepcopy(pt)
            def_id = self._data.get("default_handover_point_id")
            for pt in pts:
                if pt.get("id") == def_id or pt.get("is_default"):
                    return copy.deepcopy(pt)
            hp = self._data.get("handover_pose") or {}
            return {
                "id": "hp_default",
                "name": "默认递物点",
                "pos_m": list(hp.get("pos_m") or [0.32, 0.0, 0.28]),
                "q_rad": copy.deepcopy(hp.get("q_rad")),
                "q_deg": copy.deepcopy(hp.get("q_deg")),
                "is_default": True,
            }

    # ── Panoramic Viewpoints ──────────────────────────────────────────────
    def list_panoramic_viewpoints(self, *, enabled_only: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            vps = copy.deepcopy(list(self._data.get("panoramic_viewpoints") or []))
            if enabled_only:
                vps = [v for v in vps if v.get("enabled", True)]
            return vps

    def add_panoramic_viewpoint(self, *, name: str, q_rad: list[float]) -> dict[str, Any]:
        with self._lock:
            q_ok = _validate_q6(q_rad)
            vps = list(self._data.get("panoramic_viewpoints") or [])
            if len(vps) >= 8:
                raise ValueError("全景扫描视点最多保存 8 个，请先删除不需要的视点")
            entry = {
                "id": f"vp_{uuid.uuid4().hex[:5]}",
                "name": (name or f"自定义视角 #{len(vps) + 1}").strip()[:24],
                "q_rad": q_ok,
                "q_deg": [round(math.degrees(v), 1) for v in q_ok],
                "enabled": True,
                "source": "taught",
            }
            vps.append(entry)
            self._data["panoramic_viewpoints"] = vps
            self._save_unlocked()
            return copy.deepcopy(entry)

    def remove_panoramic_viewpoint(self, vp_id: str) -> dict[str, Any]:
        with self._lock:
            vps = [v for v in (self._data.get("panoramic_viewpoints") or []) if v.get("id") != vp_id and v.get("vp_id") != vp_id]
            self._data["panoramic_viewpoints"] = vps
            self._save_unlocked()
            return self.snapshot()

    delete_panoramic_viewpoint = remove_panoramic_viewpoint

    def clear_panoramic_viewpoints(self) -> dict[str, Any]:
        with self._lock:
            self._data["panoramic_viewpoints"] = []
            self._save_unlocked()
            return self.snapshot()

    def reset_panoramic_viewpoints(self, home_q_rad: list[float] | None = None) -> dict[str, Any]:
        with self._lock:
            self._data["panoramic_viewpoints"] = _build_default_panoramic_viewpoints(home_q_rad)
            self._save_unlocked()
            return self.snapshot()

    def update_panoramic_viewpoints(self, viewpoints: list[dict[str, Any]]) -> dict[str, Any]:
        with self._lock:
            cleaned: list[dict[str, Any]] = []
            for idx, vp in enumerate(viewpoints[:8], start=1):
                if not isinstance(vp, dict):
                    continue
                q_ok = _validate_q6(vp["q_rad"])
                cleaned.append(
                    {
                        "id": str(vp.get("id") or f"vp_{uuid.uuid4().hex[:5]}"),
                        "name": str(vp.get("name") or f"视角{idx}").strip()[:24],
                        "q_rad": q_ok,
                        "q_deg": [round(math.degrees(v), 1) for v in q_ok],
                        "enabled": bool(vp.get("enabled", True)),
                        "source": str(vp.get("source") or "custom"),
                    }
                )
            if cleaned:
                self._data["panoramic_viewpoints"] = cleaned
                self._save_unlocked()
            return self.snapshot()
