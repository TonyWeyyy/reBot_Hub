"""BaseTactileDriver contract and 4x8 CoP / balance / slip feature extraction."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np

from rebot_contracts import TactileFrame


def _center_of_pressure(mat_4x8: np.ndarray) -> tuple[float, float]:
    total = float(np.sum(mat_4x8))
    if total < 1e-3:
        return (1.5, 3.5)
    rows = np.arange(4, dtype=np.float64)[:, None]
    cols = np.arange(8, dtype=np.float64)[None, :]
    r_c = float(np.sum(mat_4x8 * rows) / total)
    c_c = float(np.sum(mat_4x8 * cols) / total)
    return (r_c, c_c)


def compute_tactile_features(
    left_4x8: np.ndarray,
    right_4x8: np.ndarray,
    *,
    robot_id: str = "b601_rs_primary",
    seq: int = 0,
    prev_cop_left: tuple[float, float] | None = None,
    prev_cop_right: tuple[float, float] | None = None,
    prev_total: float = 0.0,
    force_tier: str = "L4_standard",
    sensor_ok: bool = True,
) -> TactileFrame:
    l_mat = np.maximum(np.asarray(left_4x8, dtype=np.float32).reshape(4, 8), 0.0)
    r_mat = np.maximum(np.asarray(right_4x8, dtype=np.float32).reshape(4, 8), 0.0)
    l_sum = float(np.sum(l_mat))
    r_sum = float(np.sum(r_mat))
    total = l_sum + r_sum
    peak = float(max(np.max(l_mat), np.max(r_mat)))
    cop_l = _center_of_pressure(l_mat)
    cop_r = _center_of_pressure(r_mat)
    balance = (l_sum / total) if total > 1e-3 else 0.5

    slip = False
    if sensor_ok and total > 80.0:
        shift_l = (
            abs(cop_l[0] - prev_cop_left[0]) + abs(cop_l[1] - prev_cop_left[1])
            if prev_cop_left is not None and l_sum > 40.0
            else 0.0
        )
        shift_r = (
            abs(cop_r[0] - prev_cop_right[0]) + abs(cop_r[1] - prev_cop_right[1])
            if prev_cop_right is not None and r_sum > 40.0
            else 0.0
        )
        if max(shift_l, shift_r) > 0.75 or (prev_total > 120.0 and total < 0.75 * prev_total):
            slip = True

    return TactileFrame(
        robot_id=robot_id,
        left_4x8=l_mat.tolist(),
        right_4x8=r_mat.tolist(),
        total_force_adc=total,
        left_force_adc=l_sum,
        right_force_adc=r_sum,
        peak_cell_adc=peak,
        cop_left_rc=cop_l,
        cop_right_rc=cop_r,
        balance_ratio=balance,
        slip_detected=slip,
        force_tier=force_tier,
        sensor_ok=bool(sensor_ok),
        seq=seq,
        monotonic_ns=time.monotonic_ns(),
    )


class BaseTactileDriver(ABC):
    @property
    def is_healthy(self) -> bool:
        return True

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def tare(self, samples: int = 10) -> None: ...

    @abstractmethod
    def read_raw_arrays(self) -> tuple[np.ndarray, np.ndarray]: ...

    @abstractmethod
    def close(self) -> None: ...
