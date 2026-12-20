"""L0 zero-AI hard real-time safety and control daemon for ReBot Hub."""

from .cbf_qp import CBFQPFilter, CBFResult
from .gmo_osc import (
    CartesianImpedanceController,
    CartesianImpedanceTelemetry,
    GeneralizedMomentumObserver,
    OperationalSpaceController,
)
from .keyboard_safety import EvdevKeyboardSafetyAdapter, SafetyEvent, SafetyInputAdapter
from .mit_v15_core import (
    CanFaultMonitor,
    GainScheduler,
    PinocchioDynamicsModel,
    SafetySupervisor,
    compute_p1_mit_step,
)
from .safety_shield import ControlCommand, SafetyShield, ShieldedCommand
from .tactile_guard import FORCE_TIER_SPECS, TactileGraspGuard
from .teleop_guard import SafeTeleopConfig, SafeTeleopController, TeleopStepResult

__all__ = [
    "CBFQPFilter",
    "CBFResult",
    "CanFaultMonitor",
    "CartesianImpedanceController",
    "CartesianImpedanceTelemetry",
    "ControlCommand",
    "EvdevKeyboardSafetyAdapter",
    "FORCE_TIER_SPECS",
    "GainScheduler",
    "GeneralizedMomentumObserver",
    "OperationalSpaceController",
    "PinocchioDynamicsModel",
    "RTDaemonClient",
    "ReBotRTDaemon",
    "SafeTeleopConfig",
    "SafeTeleopController",
    "SafetyEvent",
    "SafetyInputAdapter",
    "SafetyShield",
    "SafetySupervisor",
    "ShieldedCommand",
    "TactileGraspGuard",
    "TeleopStepResult",
    "compute_p1_mit_step",
]


def __getattr__(name: str):
    if name in ("ReBotRTDaemon", "RTDaemonClient"):
        from . import daemon as _daemon

        return getattr(_daemon, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
