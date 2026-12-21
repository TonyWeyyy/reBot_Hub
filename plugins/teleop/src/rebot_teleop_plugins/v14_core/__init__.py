"""Vendored pure-math v14.0 visual servoing & v15.0 MuJoCo UDP bridge modules."""

from __future__ import annotations

from .config import (
    CameraConfig,
    DepthGuardConfig,
    EstimatorConfig,
    FSMConfig,
    HARD_MAX_JOINT_SPEED,
    PBVSConfig,
    SafetyConfig,
    SimConfig,
    V14Config,
    load_v14_config,
    validate_v14_config,
)
from .controller_pbvs import WorldPBVSController
from .depth_guard import DepthGuardResult, DepthProtectionChain
from .estimator import WorldTargetEstimator
from .mujoco_bridge import (
    DEFAULT_MUJOCO_HOST,
    DEFAULT_MUJOCO_PORT,
    DEFAULT_TELEOP_CMD_PORT,
    MuJoCoTeleopCmdPublisher,
    MuJoCoTeleopCmdReceiver,
    MuJoCoTwinPublisher,
    MuJoCoTwinReceiver,
)
from .native_orbbec_camera import NativeOrbbecPalmCamera
from .palm_detection import (
    LKPalmBridge,
    OneEuroFilter,
    PalmDetector,
    PalmTracker,
    pinch_distance_px,
    pinch_ratio_and_px,
    pixel_to_3d,
)
from .pipeline import ServoV14Pipeline
from .safety_shield import SafetyShield
from .servo_timing import CameraTimestampCalibrator
from .state_machine import ServoFSM
from .types import (
    ControlCommand,
    FSMDecision,
    FSMMode,
    Observation,
    RobotState,
    ServoTickTelemetry,
    ShieldedCommand,
    TargetEstimate,
)

__all__ = [
    "CameraConfig",
    "CameraTimestampCalibrator",
    "ControlCommand",
    "DEFAULT_MUJOCO_HOST",
    "DEFAULT_MUJOCO_PORT",
    "DEFAULT_TELEOP_CMD_PORT",
    "DepthGuardConfig",
    "DepthGuardResult",
    "DepthProtectionChain",
    "EstimatorConfig",
    "FSMConfig",
    "FSMDecision",
    "FSMMode",
    "HARD_MAX_JOINT_SPEED",
    "LKPalmBridge",
    "MuJoCoTeleopCmdPublisher",
    "MuJoCoTeleopCmdReceiver",
    "MuJoCoTwinPublisher",
    "MuJoCoTwinReceiver",
    "NativeOrbbecPalmCamera",
    "Observation",
    "OneEuroFilter",
    "PBVSConfig",
    "PalmDetector",
    "PalmTracker",
    "RobotState",
    "SafetyConfig",
    "SafetyShield",
    "ServoFSM",
    "ServoTickTelemetry",
    "ServoV14Pipeline",
    "ShieldedCommand",
    "SimConfig",
    "TargetEstimate",
    "V14Config",
    "WorldPBVSController",
    "WorldTargetEstimator",
    "load_v14_config",
    "pinch_distance_px",
    "pinch_ratio_and_px",
    "pixel_to_3d",
    "validate_v14_config",
]
