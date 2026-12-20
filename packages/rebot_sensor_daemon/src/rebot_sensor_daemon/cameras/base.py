"""BaseCameraDriver contract and raw-depth -> metric float32 converter."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class CapturedFrame:
    rgb: np.ndarray  # (H, W, 3) uint8 RGB
    depth_m: np.ndarray | None  # (H, W) float32 meters (invalid pixels = 0.0)
    fx: float
    fy: float
    cx: float
    cy: float
    monotonic_ns: int
    depth_scale_m_per_unit: float = 0.001


def convert_raw_depth_to_meters(
    depth_raw: np.ndarray,
    depth_scale_m_per_unit: float,
    valid_min_m: float = 0.07,
    valid_max_m: float = 1.20,
) -> np.ndarray:
    """Convert raw uint16 depth units (1.0mm / 0.25mm / 0.1mm) to masked float32 meters."""
    depth_m = depth_raw.astype(np.float32) * float(depth_scale_m_per_unit)
    invalid = (~np.isfinite(depth_m)) | (depth_m < valid_min_m) | (depth_m > valid_max_m)
    depth_m[invalid] = 0.0
    return np.ascontiguousarray(depth_m, dtype=np.float32)


class BaseCameraDriver(ABC):
    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def read_frame(self) -> CapturedFrame | None: ...

    @abstractmethod
    def close(self) -> None: ...

    def hardware_info(self) -> dict[str, Any]:
        return {}
