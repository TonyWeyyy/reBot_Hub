"""Thread-safe in-process YOLOE-26l-seg open-vocabulary segmentation detector."""

from __future__ import annotations

import gc
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_FRAGILITY_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("strawberry", "tofu", "tomato", "grape", "berry", "cake", "chip", "raspberry", "egg yolk"), "L1_ultra_fragile"),
    (("cup", "paper cup", "coffee cup", "glass", "wine glass", "ceramic", "egg", "bulb", "mug"), "L2_fragile"),
    (("banana", "orange", "apple", "peach", "mango", "sponge", "bread", "snack", "plush", "cloth", "towel", "fruit"), "L3_soft"),
    (("bowl", "pot", "ceramic mug", "brick"), "L5_heavy"),
    (("bottle", "water bottle", "water_bottle", "can", "metal", "tool", "wrench", "hammer", "pliers", "plate", "tray", "phone", "remote"), "L6_firm"),
)


def infer_fragility_for_label(label: str) -> str:
    low = str(label or "").strip().lower()
    if not low:
        return "L4_standard"
    for keywords, tier in _FRAGILITY_RULES:
        if any(k in low for k in keywords):
            return tier
    return "L4_standard"


def resolve_vision_asset(env_default_rel: str, fallback_abs: str) -> Path:
    assets_root = Path(os.environ.get("REBOT_ASSETS_ROOT", "/home/tony/wey/rebot_assets")).expanduser()
    cand = assets_root / env_default_rel
    if cand.exists():
        return cand
    return Path(fallback_abs).expanduser()


class YoloeSceneDetector:
    """Lazy thread-safe singleton around Ultralytics YOLOE (`yoloe-26l-seg.pt`)."""

    def __init__(self, weights_path: Path | str | None = None, mobileclip_path: Path | str | None = None) -> None:
        self._lock = threading.RLock()
        self.weights_path = (
            Path(weights_path).expanduser()
            if weights_path
            else resolve_vision_asset("models/vision/yoloe-26l-seg.pt", "/home/tony/wey/rebot_assets/models/vision/yoloe-26l-seg.pt")
        )
        self.mobileclip_path = (
            Path(mobileclip_path).expanduser()
            if mobileclip_path
            else resolve_vision_asset("models/vision/mobileclip2_b.ts", "/home/tony/wey/rebot_assets/models/vision/mobileclip2_b.ts")
        )
        self._model: Any = None
        self._device: str = "cpu"
        self._active_classes: tuple[str, ...] = ()
        self._load_error: str = ""
        self._loaded_at_mono: float = 0.0
        self._last_used_mono: float = 0.0

    def _ensure_mobileclip_visible(self) -> None:
        if not self.mobileclip_path.is_file():
            return
        # Ensure both the weights directory and cwd/assets find mobileclip2_b.ts offline without downloading
        for target_dir in (self.weights_path.parent, Path.cwd()):
            dst = target_dir / "mobileclip2_b.ts"
            if not dst.exists():
                try:
                    dst.symlink_to(self.mobileclip_path)
                except Exception:
                    pass

    def _ensure_loaded(self, classes: list[str]) -> None:
        with self._lock:
            norm_classes = tuple(str(c).strip().lower() for c in classes if str(c).strip()) or ("object",)
            if self._model is None:
                if not self.weights_path.is_file():
                    raise FileNotFoundError(f"YOLOE weights not found: {self.weights_path}")
                import torch  # noqa: PLC0415
                from ultralytics import YOLOE  # type: ignore[attr-defined]  # noqa: PLC0415

                self._ensure_mobileclip_visible()
                self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
                try:
                    model = YOLOE(str(self.weights_path))
                except Exception:
                    from ultralytics import YOLO  # noqa: PLC0415

                    model = YOLO(str(self.weights_path))
                try:
                    model.to(self._device)
                except Exception:
                    self._device = "cpu"
                self._model = model
                self._active_classes = ()
                now_m = time.monotonic()
                self._loaded_at_mono = now_m
                self._last_used_mono = now_m

            if norm_classes != self._active_classes:
                cls_list = list(norm_classes)
                self._ensure_mobileclip_visible()
                if hasattr(self._model, "get_text_pe"):
                    tpe = self._model.get_text_pe(cls_list)
                    self._model.set_classes(cls_list, tpe)
                elif hasattr(self._model, "set_classes"):
                    self._model.set_classes(cls_list)
                self._active_classes = norm_classes

    def predict(
        self,
        image: np.ndarray,
        classes: list[str],
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        *,
        input_is_rgb: bool = True,
    ) -> list[dict[str, Any]]:
        """Run open-vocabulary YOLOE instance segmentation on an RGB or BGR uint8 image."""
        with self._lock:
            self._ensure_loaded(classes)
            self._last_used_mono = time.monotonic()
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if input_is_rgb else image
            h, w = bgr.shape[:2]
            results = self._model.predict(
                bgr,
                verbose=False,
                device=self._device,
                conf=float(max(0.01, min(0.99, conf_threshold))),
                iou=float(max(0.05, min(0.99, iou_threshold))),
            )
            self._last_used_mono = time.monotonic()

        out: list[dict[str, Any]] = []
        if not results:
            return out
        res = results[0]
        boxes = getattr(res, "boxes", None)
        names = getattr(res, "names", {}) or {}
        masks = getattr(res, "masks", None)
        mask_data = getattr(masks, "data", None) if masks is not None else None
        if boxes is None or len(boxes) == 0:
            return out

        for idx in range(len(boxes)):
            try:
                box = boxes[idx]
                xyxy = box.xyxy[0].detach().cpu().numpy().tolist()
                cls_id = int(box.cls[0].detach().cpu().item())
                conf = float(box.conf[0].detach().cpu().item())
                x1 = int(max(0, min(w - 1, math.floor(xyxy[0]))))
                y1 = int(max(0, min(h - 1, math.floor(xyxy[1]))))
                x2 = int(max(x1 + 1, min(w, math.ceil(xyxy[2]))))
                y2 = int(max(y1 + 1, min(h, math.ceil(xyxy[3]))))
                if isinstance(names, dict):
                    label = str(names.get(cls_id, f"obj_{cls_id}")).strip()
                elif isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
                    label = str(names[cls_id]).strip()
                else:
                    label = f"obj_{cls_id}"

                seg_mask: np.ndarray | None = None
                if mask_data is not None and idx < len(mask_data):
                    m_raw = mask_data[idx].detach().cpu().numpy().astype(np.float32)
                    if m_raw.shape != (h, w):
                        m_raw = cv2.resize(m_raw, (w, h), interpolation=cv2.INTER_NEAREST)
                    seg_mask = m_raw > 0.5
                if seg_mask is None:
                    seg_mask = np.zeros((h, w), dtype=bool)
                    seg_mask[y1:y2, x1:x2] = True

                area_px = int(np.count_nonzero(seg_mask))
                if area_px < 25:
                    continue
                out.append(
                    {
                        "label": label,
                        "confidence": round(conf, 4),
                        "bbox_xyxy": (float(x1), float(y1), float(x2), float(y2)),
                        "mask": seg_mask,
                        "area_px": area_px,
                        "fragility": infer_fragility_for_label(label),
                    }
                )
            except Exception:
                continue

        out.sort(key=lambda item: float(item["confidence"]), reverse=True)
        return out

    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None

    def idle_seconds(self) -> float | None:
        with self._lock:
            if self._model is None:
                return None
            ref = self._last_used_mono or self._loaded_at_mono
            return max(0.0, time.monotonic() - ref) if ref > 0.0 else 0.0

    def unload(self) -> bool:
        with self._lock:
            if self._model is None:
                return False
            self._model = None
            self._active_classes = ()
            self._last_used_mono = 0.0
            self._loaded_at_mono = 0.0
        gc.collect()
        if "torch" in sys.modules:
            try:
                tmod = sys.modules["torch"]
                if hasattr(tmod, "cuda") and tmod.cuda.is_available():
                    tmod.cuda.empty_cache()
            except Exception:
                pass
        return True

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            loaded = self._model is not None
            idle = None
            if loaded:
                ref = self._last_used_mono or self._loaded_at_mono
                idle = max(0.0, time.monotonic() - ref) if ref > 0.0 else 0.0
            return {
                "loaded": loaded,
                "device": self._device if loaded else "",
                "idle_s": round(idle, 1) if idle is not None else None,
                "classes_count": len(self._active_classes),
            }


import math  # noqa: E402

_DETECTOR_SINGLETON: YoloeSceneDetector | None = None
_SINGLETON_LOCK = threading.Lock()


def get_yoloe_detector() -> YoloeSceneDetector:
    global _DETECTOR_SINGLETON
    with _SINGLETON_LOCK:
        if _DETECTOR_SINGLETON is None:
            _DETECTOR_SINGLETON = YoloeSceneDetector()
        return _DETECTOR_SINGLETON


def unload_yoloe_detector() -> bool:
    with _SINGLETON_LOCK:
        det = _DETECTOR_SINGLETON
    if det is None:
        return False
    return det.unload()


def yoloe_detector_status() -> dict[str, Any]:
    with _SINGLETON_LOCK:
        det = _DETECTOR_SINGLETON
    if det is None:
        return {"loaded": False, "device": "", "idle_s": None, "classes_count": 0}
    return det.status_dict()
