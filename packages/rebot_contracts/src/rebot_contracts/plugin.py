"""Plugin manifest, Server-Driven UI card, and Hybrid Task Graph contracts."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class RiskTier(str, Enum):
    L0_READONLY = "L0_READONLY"
    L1_SIM_OR_FILTER = "L1_SIM_OR_FILTER"
    L2_REAL_MOTION = "L2_REAL_MOTION"
    L3_CONTACT_OR_CALIB = "L3_CONTACT_OR_CALIB"


class PluginArchetype(str, Enum):
    SYNC_TOOL = "sync_tool"
    STREAMING_NODE = "streaming_node"
    CONTROL_MODE = "control_mode"
    MIDDLEWARE_FILTER = "middleware_filter"
    WIZARD = "wizard"
    POLICY = "policy"


class ExecutionMode(str, Enum):
    SIM_RUN = "SIM_RUN"
    REAL_DRY_RUN = "REAL_DRY_RUN"
    REAL_STEP = "REAL_STEP"
    REAL_AUTO = "REAL_AUTO"


class PluginRuntimeSpec(BaseModel):
    mode: Literal["in_process", "worker_subprocess"] = "in_process"
    env: str = "hub"
    vram_mb: int = Field(default=0, ge=0)


class PluginManifest(BaseModel):
    id: str
    version: str = "0.1.0"
    domain: Literal["calibration", "perception", "planning", "control", "teleop", "policy", "mlops", "rl", "simulation", "utility"]
    archetype: PluginArchetype
    description: str = ""
    runtime: PluginRuntimeSpec = Field(default_factory=PluginRuntimeSpec)
    backends: list[str] = Field(default_factory=lambda: ["real", "mujoco", "isaacsim", "mock"])
    robot_families: list[str] = Field(default_factory=lambda: ["b601_rs"])
    requires_calibration: list[str] = Field(default_factory=list)
    inputs: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    risk_tier: RiskTier = RiskTier.L0_READONLY
    requires_lease: bool = False
    ui_schema: dict[str, Any] = Field(default_factory=dict)


class UICardSchema(BaseModel):
    card_id: str
    card_type: Literal[
        "ApprovalCard",
        "CalibrationWizardCard",
        "VisualGraspCard",
        "TeachPathCard",
        "ParameterTunerCard",
        "JobProgressCard",
        "TrainingMonitorCard",
        "ErrorReplanCard",
        "ResultSummaryCard",
        "SortingCard",
        "ForceControlCard",
        "EskfTrackCard",
        "PanoramicScanCard",
        "AutotuneReportCard",
        "TcpPivotWizardCard",
        "GripperCheckCard",
        "TactileCalibCard",
    ]
    title: str
    summary: str = ""
    risk_tier: RiskTier = RiskTier.L0_READONLY
    fields: list[dict[str, Any]] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=lambda: ["approve", "reject"])


class TaskNodeSpec(BaseModel):
    id: str
    kind: Literal["action", "pipeline_stage", "skill", "condition", "loop", "human_gate", "agent_replan"]
    plugin: str = ""
    skill_name: str = ""
    label: str = ""
    collapsed: bool = True
    position: dict[str, float] | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    breakpoint: bool = False
    streaming_nodes: list[dict[str, Any]] = Field(default_factory=list)
    exit_conditions: dict[str, Any] = Field(default_factory=dict)
    max_iter: int = Field(default=10, ge=1, le=200)
    next: str | None = None
    on_success: str | None = None
    on_failure: str | None = None


class HybridTaskGraphSpec(BaseModel):
    graph_id: str
    version: str = "1.0"
    robot_id: str = "b601_rs_primary"
    execution_mode: ExecutionMode = ExecutionMode.REAL_DRY_RUN
    global_safety: dict[str, Any] = Field(default_factory=dict)
    nodes: list[TaskNodeSpec] = Field(default_factory=list)
