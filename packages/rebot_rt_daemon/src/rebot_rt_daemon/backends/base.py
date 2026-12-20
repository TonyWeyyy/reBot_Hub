"""Abstract ArmBackend and swappable EndEffectorAdapter contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class BackendFeedback:
    q_act: np.ndarray  # (6,) rad
    dq_act: np.ndarray  # (6,) rad/s
    tau_act: np.ndarray  # (6,) Nm
    t_mos_c: np.ndarray  # (7,) deg C
    gripper_deg: float = 285.2
    gripper_vel_rad_s: float = 0.0
    gripper_torque_nm: float = 0.0
    can_ok: bool = True
    extra: dict = field(default_factory=dict)


class EndEffectorAdapter(ABC):
    """Pluggable end-effector interface (parallel gripper, future suction or dexterous hand)."""

    @abstractmethod
    def clamp_command(self, value: float) -> float: ...

    @abstractmethod
    def normalized_open_fraction(self, raw_value: float) -> float: ...


class ParallelGripperAdapter(EndEffectorAdapter):
    """B601-RS J7 RobStride RS-00 parallel gripper adapter."""

    def __init__(self, closed_deg: float = 5.2, open_deg: float = 285.2) -> None:
        self.closed_deg = float(closed_deg)
        self.open_deg = float(open_deg)

    def clamp_command(self, value: float) -> float:
        return float(np.clip(value, self.closed_deg, self.open_deg))

    def normalized_open_fraction(self, raw_value: float) -> float:
        span = max(self.open_deg - self.closed_deg, 1e-3)
        return float(np.clip((raw_value - self.closed_deg) / span, 0.0, 1.0))


class ArmBackend(ABC):
    """Unified robot hardware/simulation backend enforcing LazyArm startup."""

    @property
    @abstractmethod
    def enabled(self) -> bool: ...

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def enable(self) -> None: ...

    @abstractmethod
    def disable(self, *, force: bool = False) -> None: ...

    @abstractmethod
    def read_feedback(self) -> BackendFeedback: ...

    @abstractmethod
    def send_mit(
        self,
        q_des: np.ndarray,
        dq_des: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        tau_ff: np.ndarray,
        gripper_deg: float,
        gripper_mit: tuple[float, float, float, float, float] | None = None,
    ) -> bool: ...

    def clear_faults(self) -> None:
        """Optional hook to clear latched hardware motor faults on E-Stop/M6 recovery."""

    @property
    def bus_connected(self) -> bool:
        return True

    def release_bus(self) -> None:
        """Optional hook to cleanly release exclusive hardware bus while motors are disabled."""

    def reacquire_bus(self) -> None:
        """Optional hook to re-open exclusive hardware bus after diagnostics/calibration."""

    @abstractmethod
    def close(self) -> None: ...
