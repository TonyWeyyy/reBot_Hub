"""Deterministic mock dual-finger 4x8 SEN0705 tactile driver."""

from __future__ import annotations

import numpy as np

from .base import BaseTactileDriver


class MockTactileDriver(BaseTactileDriver):
    def __init__(self, robot_id: str = "b601_rs_primary") -> None:
        self.robot_id = robot_id
        self._baseline_l = np.zeros((4, 8), dtype=np.float32)
        self._baseline_r = np.zeros((4, 8), dtype=np.float32)
        self.simulated_left = np.zeros((4, 8), dtype=np.float32)
        self.simulated_right = np.zeros((4, 8), dtype=np.float32)
        self._opened = False
        self.last_raw_changed = True
        self._vibration = (0.,0.)
        self._index = 0

    def set_vibration(self, amplitude, freq_hz):
        self._vibration = amplitude,freq_hz

    def set_raw_changed(self, changed):
        self.last_raw_changed = changed

    def open(self) -> None:
        self._opened = True

    def tare(self, samples: int = 10) -> None:
        self._baseline_l = self.simulated_left.copy()
        self._baseline_r = self.simulated_right.copy()

    def set_contact_force(self, per_cell_adc: float, row: int = 1, col: int = 3) -> None:
        self.simulated_left[:] = 0.0
        self.simulated_right[:] = 0.0
        self.simulated_left[row : row + 2, col : col + 2] = per_cell_adc
        self.simulated_right[row : row + 2, col : col + 2] = per_cell_adc

    def read_raw_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        l_corr = np.maximum(self.simulated_left - self._baseline_l, 0.0)
        r_corr = np.maximum(self.simulated_right - self._baseline_r, 0.0)
        amplitude,freq = self._vibration
        offset = amplitude*np.sin(2*np.pi*freq*self._index/50)
        self._index += 1
        return np.maximum(0,l_corr+offset),np.maximum(0,r_corr+offset)

    def close(self) -> None:
        self._opened = False
