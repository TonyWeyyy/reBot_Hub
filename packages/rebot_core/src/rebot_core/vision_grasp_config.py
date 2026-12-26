"""Persistent runtime configuration & capability probe for Vision-Guided Grasping."""

from __future__ import annotations

import contextlib
import copy
import importlib
import importlib.util
import io
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

DEFAULT_VISION_GRASP_CLASSES: list[str] = [
    "bottle",
    "cup",
    "box",
    "cube",
    "mug",
    "can",
    "bowl",
    "apple",
    "orange",
    "banana",
    "snack",
    "phone",
    "pen",
    "mouse",
    "remote",
    "toy",
    "tool",
    "tray",
    "plate",
    "container",
    "basket",
    "object",
]

VALID_GRASP_ALGORITHMS: tuple[str, ...] = ("obb", "graspnet", "anygrasp")
VALID_ACTION_MODES: tuple[str, ...] = ("pick_only", "pick_and_place")
VALID_MOTION_SPEEDS: tuple[str, ...] = ("slow", "standard", "fast", "turbo")

ORIGINAL_CUP_GRASP_XYZ_OFFSET_M: list[float] = [-0.015, 0.0, 0.015]
ORIGINAL_CUP_RADIAL_BIAS_M: float = -0.010
ORIGINAL_CUP_SENSOR_PAD_OFFSET_M: float = 0.0171

DEFAULT_VISION_GRASP_ADVANCED: dict[str, Any] = {
    "workspace_max_radius_m": 0.42,
    "grasp_xyz_offset_m": [0.0, 0.0, 0.0],
    "cup_grasp_xyz_offset_m": list(ORIGINAL_CUP_GRASP_XYZ_OFFSET_M),
    "cup_radial_bias_m": ORIGINAL_CUP_RADIAL_BIAS_M,
    "place_xyz_offset_m": [0.0, 0.0, 0.0],
    "grasp_depth_bias_m": 0.0,
    "table_clearance_m": 0.010,
    "cbf_enabled": True,
}

VISION_GRASP_SPEED_PRESETS: dict[str, dict[str, Any]] = {
    "slow": {
        "key": "slow",
        "label": "轻柔",
        "transit_rad_s": 0.25,
        "approach_rad_s": 0.18,
        "retreat_rad_s": 0.22,
        "move_ready_rad_s": 0.25,
    },
    "standard": {
        "key": "standard",
        "label": "标准",
        "transit_rad_s": 0.45,
        "approach_rad_s": 0.32,
        "retreat_rad_s": 0.40,
        "move_ready_rad_s": 0.45,
    },
    "fast": {
        "key": "fast",
        "label": "高效",
        "transit_rad_s": 0.68,
        "approach_rad_s": 0.45,
        "retreat_rad_s": 0.60,
        "move_ready_rad_s": 0.65,
    },
    "turbo": {
        "key": "turbo",
        "label": "敏捷",
        "transit_rad_s": 0.90,
        "approach_rad_s": 0.55,
        "retreat_rad_s": 0.78,
        "move_ready_rad_s": 0.85,
    },
}

_SPEED_ALIASES: dict[str, str] = {
    "slow": "slow",
    "careful": "slow",
    "gentle": "slow",
    "轻柔": "slow",
    "慢": "slow",
    "慢速": "slow",
    "温柔": "slow",
    "standard": "standard",
    "normal": "standard",
    "medium": "standard",
    "标准": "standard",
    "适中": "standard",
    "正常": "standard",
    "常规": "standard",
    "fast": "fast",
    "quick": "fast",
    "高效": "fast",
    "快": "fast",
    "快速": "fast",
    "较快": "fast",
    "turbo": "turbo",
    "agile": "turbo",
    "rapid": "turbo",
    "敏捷": "turbo",
    "极速": "turbo",
    "高速": "turbo",
}


def normalize_motion_speed(raw: Any) -> str | None:
    if raw is None:
        return None
    norm = str(raw).strip().lower()
    if norm in _SPEED_ALIASES:
        return _SPEED_ALIASES[norm]
    if norm in VALID_MOTION_SPEEDS:
        return norm
    return None


def resolve_motion_speed_profile(tier: str | None) -> dict[str, Any]:
    key = normalize_motion_speed(tier) or "standard"
    return dict(VISION_GRASP_SPEED_PRESETS[key])


def _sanitize_target_and_dest(selected_target: str, destination: str) -> tuple[str, str, bool]:
    tgt = str(selected_target or "").strip()
    dst = str(destination or "").strip()
    extracted = False
    m = re.match(r"^(?:把|将)?(.+?)(?:放置到|放到|放进|放入|置入)(.+)$", tgt, flags=re.IGNORECASE)
    if m:
        clean_tgt = m.group(1).strip(" 。！!？?，,、的")
        clean_dst = re.sub(r"(?:里面|之中|里头|中|里|内|上)$", "", m.group(2).strip(" 。！!？?，,、的")).strip()
        if clean_tgt:
            tgt = clean_tgt
        if clean_dst and not dst:
            dst = clean_dst
            extracted = True
        elif clean_dst:
            dst = clean_dst
            extracted = True
    return tgt, dst, extracted


def default_vision_grasp_config_path() -> Path:
    return Path("~/.config/rebot_hub/vision_grasp_config.json").expanduser()


def _normalize_class_list(raw: Any) -> list[str]:
    if isinstance(raw, str):
        items = [s.strip().lower() for s in raw.replace("，", ",").split(",")]
    elif isinstance(raw, (list, tuple, set)):
        items = [str(s).strip().lower() for s in raw]
    else:
        return list(DEFAULT_VISION_GRASP_CLASSES)
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if not item or item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out or list(DEFAULT_VISION_GRASP_CLASSES)


def _validate_pose_rad(raw: Any) -> list[float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 6:
        raise ValueError("观测位姿必须包含 6 个关节角 (rad)")
    vals = [float(x) for x in raw]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("观测位姿包含非有限数值 (NaN/Inf)")
    if any(abs(v) > 3.2 for v in vals):
        raise ValueError("观测位姿关节角超出合法物理边界 [-3.2, 3.2] rad，请检查机械臂零位")
    return [round(v, 5) for v in vals]


class VisionGraspConfigStore:
    """Thread-safe persisted config store synced across Agent tools, WorldWatcher, and UI."""

    def __init__(self, config_path: Path | str | None = None) -> None:
        self._path = Path(config_path).expanduser() if config_path else default_vision_grasp_config_path()
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {
            "detector_model": "yoloe-26l-seg.pt",
            "conf_threshold": 0.25,
            "iou_threshold": 0.45,
            "classes": list(DEFAULT_VISION_GRASP_CLASSES),
            "grasp_algorithm": "obb",
            "use_sidecup": True,
            "action_mode": "pick_only",
            "motion_speed": "standard",
            "selected_target": "",
            "destination": "",
            "home_before_detect": True,
            "workspace_max_radius_m": 0.42,
            "workspace_min_m": [0.08, -0.30, 0.02],
            "workspace_max_m": [0.42, 0.35, 0.55],
            "grasp_xyz_offset_m": [0.0, 0.0, 0.0],
            "cup_grasp_xyz_offset_m": list(ORIGINAL_CUP_GRASP_XYZ_OFFSET_M),
            "cup_radial_bias_m": ORIGINAL_CUP_RADIAL_BIAS_M,
            "place_xyz_offset_m": [0.0, 0.0, 0.0],
            "grasp_depth_bias_m": 0.0,
            "table_clearance_m": 0.010,
            "force_control_mode": "tiered",
            "last_force_tier": "L4_standard",
            "force_tier": "L4_standard",
            "stepless_target_force_adc": None,
            "gravity_feedforward_enabled": False,
            "vlm_prior_enabled": True,
            "auto_grasp_overrides": {},
            "cbf_enabled": True,
            "confirm_rehearsal": True,
            "observation_pose_rad": None,
            "observation_pose_deg": None,
            "observation_pose_saved_at": None,
            "has_observation_pose": False,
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
                if isinstance(raw, dict):
                    self._apply_patch_unlocked(raw, persist=False)
            except Exception:
                pass

    def _save_unlocked(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # v2.0 policy: NEVER persist selected_target to disk (user must always set target explicitly).
        payload = dict(self._data)
        payload["selected_target"] = ""
        payload["stepless_target_force_adc"] = None
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self._path)

    def _apply_patch_unlocked(self, patch: dict[str, Any], *, persist: bool = True) -> None:
        if "detector_model" in patch and patch["detector_model"]:
            self._data["detector_model"] = str(patch["detector_model"]).strip()
        if "conf_threshold" in patch and patch["conf_threshold"] is not None:
            val = float(patch["conf_threshold"])
            self._data["conf_threshold"] = round(max(0.05, min(0.95, val)), 3)
        if "iou_threshold" in patch and patch["iou_threshold"] is not None:
            val = float(patch["iou_threshold"])
            self._data["iou_threshold"] = round(max(0.10, min(0.95, val)), 3)
        if "classes" in patch and patch["classes"] is not None:
            self._data["classes"] = _normalize_class_list(patch["classes"])
        if "grasp_algorithm" in patch and patch["grasp_algorithm"]:
            alg = str(patch["grasp_algorithm"]).strip().lower()
            if alg in VALID_GRASP_ALGORITHMS:
                self._data["grasp_algorithm"] = alg
        if "use_sidecup" in patch and patch["use_sidecup"] is not None:
            self._data["use_sidecup"] = bool(patch["use_sidecup"])
        if "action_mode" in patch and patch["action_mode"]:
            mode = str(patch["action_mode"]).strip().lower()
            if mode in VALID_ACTION_MODES:
                self._data["action_mode"] = mode
        if "motion_speed" in patch and patch["motion_speed"] is not None:
            sp = normalize_motion_speed(patch["motion_speed"])
            if sp in VALID_MOTION_SPEEDS:
                self._data["motion_speed"] = sp
        if "selected_target" in patch and patch["selected_target"] is not None:
            # Never auto-restore selected_target from disk on load (persist=False).
            if persist:
                self._data["selected_target"] = str(patch["selected_target"]).strip()
            else:
                self._data["selected_target"] = ""
        if "destination" in patch and patch["destination"] is not None:
            self._data["destination"] = str(patch["destination"]).strip()
        if "workspace_max_radius_m" in patch and patch["workspace_max_radius_m"] is not None:
            self._data["workspace_max_radius_m"] = round(max(0.18, min(0.50, float(patch["workspace_max_radius_m"]))), 3)
        for vec_key in (
            "workspace_min_m",
            "workspace_max_m",
            "grasp_xyz_offset_m",
            "cup_grasp_xyz_offset_m",
            "place_xyz_offset_m",
        ):
            raw_v = patch.get(vec_key)
            if isinstance(raw_v, (list, tuple)) and len(raw_v) == 3:
                try:
                    vals = [float(x) for x in raw_v]
                    if all(math.isfinite(x) for x in vals):
                        if "offset" in vec_key:
                            vals = [round(max(-0.08, min(0.08, x)), 4) for x in vals]
                        else:
                            vals = [round(x, 4) for x in vals]
                        self._data[vec_key] = vals
                except Exception:
                    pass
        if "cup_radial_bias_m" in patch and patch["cup_radial_bias_m"] is not None:
            self._data["cup_radial_bias_m"] = round(max(-0.03, min(0.03, float(patch["cup_radial_bias_m"]))), 4)
        if "grasp_depth_bias_m" in patch and patch["grasp_depth_bias_m"] is not None:
            self._data["grasp_depth_bias_m"] = round(max(-0.03, min(0.03, float(patch["grasp_depth_bias_m"]))), 4)
        if "table_clearance_m" in patch and patch["table_clearance_m"] is not None:
            self._data["table_clearance_m"] = round(max(0.002, min(0.06, float(patch["table_clearance_m"]))), 4)
        if patch.get("force_tier") is not None or patch.get("force_control_mode") is not None:
            from rebot_contracts.v13 import resolve_force, normalize_tier
            tier = resolve_force(patch, self._data)
            if not persist and patch.get("last_force_tier"):
                last = normalize_tier(patch["last_force_tier"])
                if last != "auto":
                    self._data["last_force_tier"] = last
            if tier != "auto":
                self._data["last_force_tier"] = tier
            self._data.update(force_tier=tier, force_control_mode="stepless" if tier == "auto" else "tiered",
                              stepless_target_force_adc=None)
        if "stepless_target_force_adc" in patch and persist:
            target = patch["stepless_target_force_adc"]
            if target is not None and (
                not 300 <= float(target) <= 12500 or self._data["force_tier"] != "auto"
            ):
                raise ValueError("手动目标力要求 AUTO 且在 300–12500 ADC")
            self._data["stepless_target_force_adc"] = None if target is None else float(target)
        for key in ("gravity_feedforward_enabled", "vlm_prior_enabled"):
            if key in patch and isinstance(patch[key], bool):
                self._data[key] = patch[key]
        if "auto_grasp_overrides" in patch:
            from rebot_contracts import AutoGraspConfig

            self._data["auto_grasp_overrides"] = AutoGraspConfig.model_validate(
                patch["auto_grasp_overrides"]
            ).model_dump(exclude_unset=True)
        if "cbf_enabled" in patch and patch["cbf_enabled"] is not None:
            self._data["cbf_enabled"] = bool(patch["cbf_enabled"])
        if "confirm_rehearsal" in patch and patch["confirm_rehearsal"] is not None:
            self._data["confirm_rehearsal"] = bool(patch["confirm_rehearsal"])

        clean_tgt, clean_dst, extracted_place = _sanitize_target_and_dest(
            str(self._data.get("selected_target") or ""),
            str(self._data.get("destination") or ""),
        )
        self._data["selected_target"] = clean_tgt
        self._data["destination"] = clean_dst
        if extracted_place:
            self._data["action_mode"] = "pick_and_place"
        if persist and ("selected_target" in patch or "destination" in patch):
            cur_classes = list(self._data.get("classes") or DEFAULT_VISION_GRASP_CLASSES)
            changed_cls = False
            for raw_lbl in (
                clean_tgt if "selected_target" in patch else "",
                clean_dst if "destination" in patch else "",
            ):
                norm_lbl = str(raw_lbl).strip().lower()
                if (
                    norm_lbl
                    and not norm_lbl.startswith("#")
                    and not norm_lbl.isdigit()
                    and len(norm_lbl) <= 32
                    and not any(ch in norm_lbl for ch in ("，", "。", "！", "？"))
                    and norm_lbl not in cur_classes
                ):
                    cur_classes.append(norm_lbl)
                    changed_cls = True
            if changed_cls:
                self._data["classes"] = cur_classes
        if "home_before_detect" in patch and patch["home_before_detect"] is not None:
            self._data["home_before_detect"] = bool(patch["home_before_detect"])
        if patch.get("clear_observation_pose"):
            self._data["observation_pose_rad"] = None
            self._data["observation_pose_deg"] = None
            self._data["observation_pose_saved_at"] = None
            self._data["has_observation_pose"] = False
        elif "observation_pose_rad" in patch and patch["observation_pose_rad"] is not None:
            try:
                saved = _validate_pose_rad(patch["observation_pose_rad"])
            except ValueError:
                if persist:
                    raise
            else:
                self._data["observation_pose_rad"] = saved
                self._data["observation_pose_deg"] = [round(math.degrees(v), 2) for v in saved]
                raw_ts = patch.get("observation_pose_saved_at")
                self._data["observation_pose_saved_at"] = float(raw_ts) if isinstance(raw_ts, (int, float)) else time.time()
                self._data["has_observation_pose"] = True
        self._data["updated_at"] = time.time()
        if persist:
            self._save_unlocked()

    def consume_stepless_target(self) -> float | None:
        """Take a pending manual target once, immediately before a real AUTO close."""
        with self._lock:
            target = self._data["stepless_target_force_adc"]
            self._data["stepless_target_force_adc"] = None
            return target

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            snap = copy.deepcopy(self._data)
            obs = snap.get("observation_pose_rad")
            snap["has_observation_pose"] = bool(isinstance(obs, list) and len(obs) == 6)
            return snap

    def set_observation_pose(self, q_rad: list[float]) -> dict[str, Any]:
        with self._lock:
            saved = _validate_pose_rad(q_rad)
            self._data["observation_pose_rad"] = saved
            self._data["observation_pose_deg"] = [round(math.degrees(v), 2) for v in saved]
            self._data["observation_pose_saved_at"] = time.time()
            self._data["has_observation_pose"] = True
            self._data["updated_at"] = time.time()
            self._save_unlocked()
            return self.snapshot()

    def clear_observation_pose(self) -> dict[str, Any]:
        with self._lock:
            self._data["observation_pose_rad"] = None
            self._data["observation_pose_deg"] = None
            self._data["observation_pose_saved_at"] = None
            self._data["has_observation_pose"] = False
            self._data["updated_at"] = time.time()
            self._save_unlocked()
            return self.snapshot()

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if patch.get("reset_advanced"):
                self._apply_patch_unlocked(copy.deepcopy(DEFAULT_VISION_GRASP_ADVANCED), persist=False)
            if patch.get("reset_cup_params"):
                self._apply_patch_unlocked(
                    {
                        "cup_grasp_xyz_offset_m": list(ORIGINAL_CUP_GRASP_XYZ_OFFSET_M),
                        "cup_radial_bias_m": ORIGINAL_CUP_RADIAL_BIAS_M,
                    },
                    persist=False,
                )
            if patch.get("reset_classes"):
                self._data["classes"] = list(DEFAULT_VISION_GRASP_CLASSES)
            if patch.get("add_classes"):
                self.add_classes(list(patch["add_classes"]))
            if patch.get("remove_classes"):
                self.remove_classes(list(patch["remove_classes"]))
            if isinstance(patch.get("rename_class"), dict):
                rn = patch["rename_class"]
                old_name = str(rn.get("old") or rn.get("from") or "").strip()
                new_name = str(rn.get("new") or rn.get("to") or "").strip()
                if old_name and new_name:
                    self.rename_class(old_name, new_name)
            previous = copy.deepcopy(self._data)
            try:
                self._apply_patch_unlocked(patch, persist=True)
            except (ValueError, TypeError, OSError):
                self._data = previous
                raise
            return copy.deepcopy(self._data)

    def add_classes(self, items: list[str]) -> dict[str, Any]:
        with self._lock:
            cur = list(self._data["classes"])
            for raw in items:
                norm = str(raw).strip().lower()
                if norm and norm not in cur:
                    cur.append(norm)
            self._data["classes"] = cur or list(DEFAULT_VISION_GRASP_CLASSES)
            self._data["updated_at"] = time.time()
            self._save_unlocked()
            return copy.deepcopy(self._data)

    def remove_classes(self, items: list[str]) -> dict[str, Any]:
        with self._lock:
            rm = {str(x).strip().lower() for x in items if str(x).strip()}
            cur = [c for c in self._data["classes"] if c not in rm]
            self._data["classes"] = cur or ["object"]
            self._data["updated_at"] = time.time()
            self._save_unlocked()
            return copy.deepcopy(self._data)

    def rename_class(self, old_name: str, new_name: str) -> dict[str, Any]:
        with self._lock:
            old_n = old_name.strip().lower()
            new_n = new_name.strip().lower()
            if old_n and new_n:
                cur = list(self._data["classes"])
                updated: list[str] = []
                replaced = False
                for c in cur:
                    if c == old_n:
                        if new_n not in updated:
                            updated.append(new_n)
                        replaced = True
                    elif c not in updated:
                        updated.append(c)
                if not replaced and new_n not in updated:
                    updated.append(new_n)
                self._data["classes"] = updated or list(DEFAULT_VISION_GRASP_CLASSES)
                self._data["updated_at"] = time.time()
                self._save_unlocked()
            return copy.deepcopy(self._data)

    def reset_classes(self) -> dict[str, Any]:
        with self._lock:
            self._data["classes"] = list(DEFAULT_VISION_GRASP_CLASSES)
            self._data["updated_at"] = time.time()
            self._save_unlocked()
            return copy.deepcopy(self._data)

    @staticmethod
    def probe_capabilities(assets_cfg: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
        """Inspect in-process dependencies & model weights for YOLOE, OBB, GraspNet, and AnyGrasp."""
        assets_root = Path(os.environ.get("REBOT_ASSETS_ROOT", "/home/tony/wey/rebot_assets")).expanduser()
        models = (assets_cfg or {}).get("models", {}) if isinstance(assets_cfg, dict) else {}

        def _resolve(raw: str | None, fallback: str) -> Path:
            s = str(raw or fallback).replace("${assets_root}", str(assets_root))
            return Path(s).expanduser()

        yoloe_weights = _resolve(models.get("yoloe"), f"{assets_root}/models/vision/yoloe-26l-seg.pt")
        mobileclip_ts = _resolve(models.get("mobileclip2"), f"{assets_root}/models/vision/mobileclip2_b.ts")
        anygrasp_root = _resolve(models.get("anygrasp_sdk"), f"{assets_root}/models/vision/anygrasp_sdk")
        graspnet_root = _resolve(
            models.get("graspnet_baseline"),
            "/home/tony/wey/rebot_developer/rebot_grasp/sdk/graspnet-baseline",
        )
        graspnet_ckpt = _resolve(
            models.get("graspnet_checkpoint"),
            "/home/tony/wey/rebot_developer/rebot_grasp/sdk/graspnet-baseline/checkpoints/checkpoint-rs.tar",
        )

        has_torch = importlib.util.find_spec("torch") is not None
        cuda_ok = False
        if has_torch:
            try:
                import torch  # noqa: PLC0415

                cuda_ok = bool(torch.cuda.is_available())
            except Exception:
                cuda_ok = False

        has_ultralytics = importlib.util.find_spec("ultralytics") is not None
        has_clip = importlib.util.find_spec("clip") is not None
        has_o3d = importlib.util.find_spec("open3d") is not None
        has_graspnet_api = importlib.util.find_spec("graspnetAPI") is not None
        has_pointnet2 = importlib.util.find_spec("pointnet2") is not None
        has_knn = importlib.util.find_spec("knn_pytorch") is not None
        has_minkowski_spec = importlib.util.find_spec("MinkowskiEngine") is not None
        has_minkowski = False
        minkowski_err = ""
        if has_minkowski_spec:
            os.environ.setdefault("OMP_NUM_THREADS", "8")
            try:
                importlib.import_module("MinkowskiEngine")
                has_minkowski = True
            except Exception as exc:
                minkowski_err = str(exc)

        yoloe_ok = has_torch and has_ultralytics and yoloe_weights.is_file()
        yoloe_reasons = []
        if not has_torch:
            yoloe_reasons.append("缺少 torch")
        if not has_ultralytics:
            yoloe_reasons.append("缺少 ultralytics")
        if not yoloe_weights.is_file():
            yoloe_reasons.append(f"缺少权重 {yoloe_weights.name}")
        if not mobileclip_ts.is_file():
            yoloe_reasons.append("缺少 mobileclip2_b.ts")
        if not has_clip:
            yoloe_reasons.append("建议安装 clip")

        graspnet_ok = (
            has_torch
            and cuda_ok
            and has_graspnet_api
            and has_pointnet2
            and has_knn
            and graspnet_root.exists()
            and graspnet_ckpt.is_file()
        )
        graspnet_reasons = []
        if not has_torch or not cuda_ok:
            graspnet_reasons.append("需 PyTorch CUDA")
        if not has_graspnet_api:
            graspnet_reasons.append("缺少 graspnetAPI")
        if not has_pointnet2:
            graspnet_reasons.append("缺少 pointnet2")
        if not has_knn:
            graspnet_reasons.append("缺少 knn_pytorch")
        if not graspnet_ckpt.is_file():
            graspnet_reasons.append(f"缺少权重 {graspnet_ckpt.name}")

        anygrasp_det = anygrasp_root / "grasp_detection" if anygrasp_root.name != "grasp_detection" else anygrasp_root
        anygrasp_so = anygrasp_det / "gsnet.so"
        anygrasp_ckpt = anygrasp_det / "log" / "checkpoint_detection.tar"
        anygrasp_lic = anygrasp_det / "license"
        anygrasp_lic_ok = False
        anygrasp_lic_err = ""
        if has_torch and cuda_ok and has_minkowski and anygrasp_so.is_file() and anygrasp_lic.exists():
            det_str = str(anygrasp_det)
            added_path = det_str not in sys.path
            if added_path:
                sys.path.insert(0, det_str)
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    gsnet_mod = importlib.import_module("gsnet")
                    lic_fn = getattr(gsnet_mod, "check_license", None)
                    if callable(lic_fn):
                        lic_res = lic_fn(str(anygrasp_lic))
                        if isinstance(lic_res, bool):
                            anygrasp_lic_ok = lic_res
                        elif isinstance(lic_res, (tuple, list)) and len(lic_res) > 0:
                            anygrasp_lic_ok = bool(lic_res[0])
                        elif lic_res is not None and hasattr(lic_res, "__bool__"):
                            anygrasp_lic_ok = bool(lic_res)
                        else:
                            anygrasp_lic_ok = True
                        if not anygrasp_lic_ok:
                            fid = "unknown"
                            fid_fn = getattr(gsnet_mod, "get_feature_id", None)
                            if callable(fid_fn):
                                try:
                                    fid = str(fid_fn()).strip() or "unknown"
                                except Exception:
                                    pass
                            anygrasp_lic_err = f"License 未通过 (Feature ID={fid})"
                    else:
                        anygrasp_lic_ok = True
            except Exception as exc:
                anygrasp_lic_err = f"gsnet/License 检查失败: {exc}"
            finally:
                if added_path:
                    try:
                        sys.path.remove(det_str)
                    except ValueError:
                        pass

        anygrasp_ok = (
            has_torch
            and cuda_ok
            and has_graspnet_api
            and has_minkowski
            and anygrasp_so.is_file()
            and anygrasp_ckpt.is_file()
            and anygrasp_lic.exists()
            and anygrasp_lic_ok
        )
        anygrasp_reasons = []
        if not has_torch or not cuda_ok:
            anygrasp_reasons.append("需 PyTorch CUDA")
        if not has_minkowski_spec:
            anygrasp_reasons.append("缺少 MinkowskiEngine")
        elif not has_minkowski:
            anygrasp_reasons.append(f"MinkowskiEngine 加载失败: {minkowski_err}")
        if not has_graspnet_api:
            anygrasp_reasons.append("缺少 graspnetAPI")
        if not anygrasp_so.is_file():
            anygrasp_reasons.append("缺少 gsnet.so")
        if not anygrasp_ckpt.is_file():
            anygrasp_reasons.append("缺少 checkpoint_detection.tar")
        if not anygrasp_lic.exists():
            anygrasp_reasons.append("缺少 license")
        elif anygrasp_lic_err:
            anygrasp_reasons.append(anygrasp_lic_err)

        return {
            "yoloe": {
                "available": yoloe_ok,
                "label": "YOLOE-26l-seg",
                "reason": "就绪 (CUDA)" if (yoloe_ok and cuda_ok) else ("就绪 (CPU)" if yoloe_ok else "; ".join(yoloe_reasons)),
            },
            "obb": {
                "available": True,
                "label": "OBB 几何抓取",
                "reason": "Open3D/Mask 短轴平面几何就绪" if has_o3d else "内置尺寸几何就绪",
            },
            "graspnet": {
                "available": graspnet_ok,
                "label": "GraspNet-baseline",
                "reason": "RTX CUDA 6-DoF 点云引擎就绪" if graspnet_ok else "; ".join(graspnet_reasons),
            },
            "anygrasp": {
                "available": anygrasp_ok,
                "label": "AnyGrasp SDK",
                "reason": "MinkowskiNet + License 就绪" if anygrasp_ok else "; ".join(anygrasp_reasons),
            },
        }
