"""Universal strongly-typed data contracts shared across all ReBot Hub layers.

Every state, perception, planning, and control contract explicitly carries
``robot_id`` / ``arm_group`` / ``frame_id`` / ``monotonic_ns`` to guarantee
multi-arm forward compatibility and exact temporal interpolation.
"""

from __future__ import annotations

import time
from enum import Enum, IntEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


def now_monotonic_ns() -> int:
    return time.monotonic_ns()


class ControlMode(IntEnum):
    """Canonical L0 real-time control mode state machine values."""

    DISCONNECTED = 0
    STANDBY_ZERO = 1
    HOLD_GRAVITY = 2
    TRAJ_TRACK = 3
    GMO_OSC = 4
    VISUAL_SERVO = 5
    TELEOP_STREAM = 6
    POLICY_STREAM = 7
    FREE_TEACH = 8
    SAFE_HOMING = 9
    ESTOP_LATCHED = 10
    CARTESIAN_IMPEDANCE = 11
    TCP_PIVOT = 12


class TransformSE3(BaseModel):
    """Rigid 3D transform represented as position (m) + unit quaternion (w, x, y, z)."""

    parent_frame: str = "base_link"
    child_frame: str = "gripper_end"
    position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    monotonic_ns: int = Field(default_factory=now_monotonic_ns)


class TCPPose(BaseModel):
    """End-effector TCP pose in base frame."""

    robot_id: str = "b601_rs_primary"
    frame_id: str = "base_link"
    position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    monotonic_ns: int = Field(default_factory=now_monotonic_ns)


class JointState(BaseModel):
    """Authoritative 6-DoF arm + J7 gripper telemetry snapshot."""

    robot_id: str = "b601_rs_primary"
    arm_group: str = "main"
    q_act_rad: list[float] = Field(default_factory=lambda: [0.0] * 6)
    q_cmd_rad: list[float] = Field(default_factory=lambda: [0.0] * 6)
    dq_act_rad_s: list[float] = Field(default_factory=lambda: [0.0] * 6)
    tau_act_nm: list[float] = Field(default_factory=lambda: [0.0] * 6)
    tau_cmd_nm: list[float] = Field(default_factory=lambda: [0.0] * 6)
    tau_ff_nm: list[float] = Field(default_factory=lambda: [0.0] * 6)
    tau_ext_gmo_nm: list[float] = Field(default_factory=lambda: [0.0] * 6)
    t_mos_c: list[float] = Field(default_factory=lambda: [25.0] * 7)
    tcp_pos_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tcp_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    gripper_deg: float = 285.2
    gripper_torque_nm: float = 0.0
    active_mode: ControlMode = ControlMode.STANDBY_ZERO
    motors_enabled: bool = False
    m6_fault_latched: bool = False
    estop_latched: bool = False
    thermal_speed_scale: float = 1.0
    safety_fault_epoch: int = 0
    seq: int = 0
    monotonic_ns: int = Field(default_factory=now_monotonic_ns)

    @field_validator("q_act_rad", "q_cmd_rad", "dq_act_rad_s", "tau_act_nm", "tau_cmd_nm", "tau_ff_nm", "tau_ext_gmo_nm")
    @classmethod
    def _len6(cls, v: list[float]) -> list[float]:
        if len(v) != 6:
            raise ValueError("Arm joint vectors must have length 6")
        return v


class TactileFrame(BaseModel):
    """Dual-finger 4x8 SEN0705 tactile array snapshot."""

    robot_id: str = "b601_rs_primary"
    left_4x8: list[list[float]] = Field(default_factory=lambda: [[0.0] * 8 for _ in range(4)])
    right_4x8: list[list[float]] = Field(default_factory=lambda: [[0.0] * 8 for _ in range(4)])
    total_force_adc: float = 0.0
    left_force_adc: float = 0.0
    right_force_adc: float = 0.0
    peak_cell_adc: float = 0.0
    cop_left_rc: tuple[float, float] = (1.5, 3.5)
    cop_right_rc: tuple[float, float] = (1.5, 3.5)
    balance_ratio: float = 0.5
    slip_detected: bool = False
    force_tier: str = "L4_standard"
    sensor_ok: bool = True
    v13_verified: bool = False
    raw_changed: bool = True
    sample_fresh: bool = True
    pair_valid: bool = True
    sensor_error: str = ""
    pair_skew_ms: float = 0.
    calibration_tag: int = 0
    seq: int = 0
    monotonic_ns: int = Field(default_factory=now_monotonic_ns)


class CameraFrameMeta(BaseModel):
    """Metadata header accompanying a zero-copy RGB + metric depth_m SHM frame."""

    cam_id: str = "wrist_rgbd"
    role: Literal["eye_in_hand", "eye_to_hand"] = "eye_in_hand"
    frame_id: str = "cam_color_optical"
    width: int = 848
    height: int = 480
    fx: float = 600.0
    fy: float = 600.0
    cx: float = 424.0
    cy: float = 240.0
    has_depth: bool = True
    depth_valid_min_m: float = 0.07
    depth_valid_max_m: float = 1.20
    t_cam2base_flat16: list[float] = Field(
        default_factory=lambda: [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]
    )
    seq: int = 0
    monotonic_ns: int = Field(default_factory=now_monotonic_ns)


class ObstacleSphere(BaseModel):
    center_m: tuple[float, float, float]
    radius_m: float = Field(gt=0.0)
    is_dynamic: bool = False
    velocity_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    label: str = "obstacle"


class ObstacleBox(BaseModel):
    center_m: tuple[float, float, float]
    half_extents_m: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    expires_monotonic_ns: int = 0
    label: str = "box_obstacle"


class ObstacleField(BaseModel):
    frame_id: str = "base_link"
    spheres: list[ObstacleSphere] = Field(default_factory=list)
    boxes: list[ObstacleBox] = Field(default_factory=list)
    table_z_m: float = 0.0
    seq: int = 0
    monotonic_ns: int = Field(default_factory=now_monotonic_ns)


class DetectedObject(BaseModel):
    obj_id: int
    label: str
    color_tag: str = "unknown"
    confidence: float = 0.0
    bbox_xyxy: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    position_base_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    size_3d_m: tuple[float, float, float] = (0.05, 0.05, 0.05)
    fragility_hint: str = "L4_standard"
    freshness_s: float = 0.0


class ObjectTrack6D(BaseModel):
    obj_id: int
    label: str
    frame_id: str = "base_link"
    position_m: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    linear_vel_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angular_vel_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    confidence: float = 1.0
    monotonic_ns: int = Field(default_factory=now_monotonic_ns)


class GraspCandidate(BaseModel):
    grasp_id: str
    frame_id: str = "base_link"
    pregrasp_pos_m: tuple[float, float, float]
    grasp_pos_m: tuple[float, float, float]
    retreat_pos_m: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    width_m: float = 0.06
    score: float = 0.5
    recommended_force_tier: str = "L4_standard"
    planner_layer: Literal["anygrasp", "graspnet", "sidecup", "obb"] = "obb"


class RTCommandPacket(BaseModel):
    """Streaming control command written to L0 SHM command channel."""

    robot_id: str = "b601_rs_primary"
    lease_id: str = ""
    mode: ControlMode = ControlMode.HOLD_GRAVITY
    q_des_rad: list[float] = Field(default_factory=lambda: [0.0] * 6)
    dq_des_rad_s: list[float] = Field(default_factory=lambda: [0.0] * 6)
    tcp_pos_des_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tcp_quat_des_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    osc_force_des_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    osc_stiffness_xyz: tuple[float, float, float] = (180.0, 180.0, 180.0)
    gripper_deg: float = 285.2
    gripper_max_rate_deg_s: float = 0.0
    max_speed_rad_s: float = 0.50
    cbf_enabled: bool = False
    tactile_guard_enabled: bool = False
    tactile_force_tier: str = ""
    exempt_grasp_center_m: tuple[float, float, float] | None = None
    deadman_pressed: bool = False
    armed: bool = False
    heartbeat_seq: int = 0
    monotonic_ns: int = Field(default_factory=now_monotonic_ns)


class LeaseInfo(BaseModel):
    lease_id: str = ""
    holder: str = ""
    robot_id: str = "b601_rs_primary"
    mode: ControlMode = ControlMode.HOLD_GRAVITY
    acquired_ns: int = 0
    last_heartbeat_ns: int = 0


class SafetyStatus(BaseModel):
    robot_id: str = "b601_rs_primary"
    active_mode: ControlMode = ControlMode.STANDBY_ZERO
    motors_enabled: bool = False
    estop_latched: bool = False
    estop_source: str = ""
    safety_fault_epoch: int = 0
    reset_ready: bool = False
    reset_blockers: list[str] = Field(default_factory=list)
    reset_checks: dict[str, bool] = Field(default_factory=dict)
    feedback_trusted: bool = False
    feedback_jump_ids: list[int] = Field(default_factory=list)
    secondary_faults: list[str] = Field(default_factory=list)
    home_status: str = "idle"
    home_error: str = ""
    home_gripper_reason: str = ""
    home_gripper_deg: float | None = None
    arm_motionless: bool | None = None
    gripper_target_deg: float | None = None
    gripper_speed_deg_s: float | None = None
    gripper_limit_reason: str = ""
    gripper_phase: str = ""
    m6_fault_latched: bool = False
    m6_reason: str = ""
    watchdog_tripped: bool = False
    deadman_required: bool = False
    deadman_pressed: bool = False
    evdev_active_devices: int = 0
    bus_released: bool = False
    can_ifindex: int | None = None
    can_error: str = ""
    can_feedback_fresh: bool = False
    rt_connected: bool = True
    can_feedback_count: int = 0
    can_missing_ids: list[int] = Field(default_factory=list)
    can_last_reply_ts: float | None = None
    can_operation_id: str = ""
    can_last_operation_id: str = ""
    can_recovery: str = ""
    right_clearance_m: float | None = None
    predicted_clearance_m: float | None = None
    limiting_link: str = ""
    right_guard_reason: str = ""
    right_guard_details: dict[str, Any] = Field(default_factory=dict)
    right_wall_signature: str = ""
    motion_safety_scope: str = "normal"
    right_wall_verified: bool = True
    right_wall_reason: str = ""
    right_wall_measurements: dict[str, float] | None = None
    gravity_stale: bool = False
    max_mos_temp_c: float = 25.0
    thermal_speed_scale: float = 1.0
    can_consecutive_failures: int = 0
    can_total_failures: int = 0
    free_teach_guard_reason: str = ""
    active_lease: LeaseInfo = Field(default_factory=LeaseInfo)
    monotonic_ns: int = Field(default_factory=now_monotonic_ns)


class ForceTier(str, Enum):
    L1_ULTRA_FRAGILE = "L1_ultra_fragile"
    L2_FRAGILE = "L2_fragile"
    L3_SOFT = "L3_soft"
    L4_STANDARD = "L4_standard"
    L5_HEAVY = "L5_heavy"
    L6_FIRM = "L6_firm"


CARTESIAN_IMPEDANCE_PRESETS: dict[str, dict[str, Any]] = {
    "bouncy_qq": {
        "label": "QQ弹弹",
        "description": "轻推柔顺欠阻尼弹性阻抗 + 防抖精确回位，松手 Q 弹回中",
        "submode": "impedance",
        "k_pos_xyz": (84.0, 84.0, 84.0),
        "k_rot_rpy": (5.4, 5.4, 5.4),
        "d_pos_xyz": (6.0, 6.0, 6.0),
        "d_rot_rpy": (0.25, 0.25, 0.25),
        "use_damping_ratio": True,
        "damping_ratio": 0.22,
        "null_kp": 0.5,
        "null_kd": 0.10,
        "joint_kd_scale": 0.38,
        "return_assist_scale": 1.0,
        "fric_assist_scale": 0.40,
    },
    "soft_jelly": {
        "label": "超软果冻",
        "description": "极低刚度柔顺阻抗，大范围轻量摆动与Q弹回中",
        "submode": "impedance",
        "k_pos_xyz": (52.0, 52.0, 52.0),
        "k_rot_rpy": (3.4, 3.4, 3.4),
        "d_pos_xyz": (4.0, 4.0, 4.0),
        "d_rot_rpy": (0.18, 0.18, 0.18),
        "use_damping_ratio": True,
        "damping_ratio": 0.18,
        "null_kp": 0.3,
        "null_kd": 0.08,
        "joint_kd_scale": 0.32,
        "return_assist_scale": 0.85,
        "fric_assist_scale": 0.40,
    },
    "compliant_std": {
        "label": "标准柔顺",
        "description": "近临界阻尼笛卡尔阻抗，平稳让位、无过冲精准回位",
        "submode": "impedance",
        "k_pos_xyz": (115.0, 115.0, 115.0),
        "k_rot_rpy": (7.0, 7.0, 7.0),
        "d_pos_xyz": (16.0, 16.0, 16.0),
        "d_rot_rpy": (0.65, 0.65, 0.65),
        "use_damping_ratio": True,
        "damping_ratio": 0.60,
        "null_kp": 1.2,
        "null_kd": 0.25,
        "joint_kd_scale": 0.65,
        "return_assist_scale": 1.0,
        "fric_assist_scale": 0.25,
    },
    "firm_precise": {
        "label": "高刚精控",
        "description": "高刚度高精度保持，保留小幅顺应避免硬碰撞",
        "submode": "impedance",
        "k_pos_xyz": (210.0, 210.0, 210.0),
        "k_rot_rpy": (12.0, 12.0, 12.0),
        "d_pos_xyz": (30.0, 30.0, 30.0),
        "d_rot_rpy": (1.2, 1.2, 1.2),
        "use_damping_ratio": True,
        "damping_ratio": 0.85,
        "null_kp": 2.5,
        "null_kd": 0.45,
        "joint_kd_scale": 0.95,
        "return_assist_scale": 1.2,
        "fric_assist_scale": 0.15,
    },
    "damped_float": {
        "label": "笛卡尔阻尼悬停",
        "description": "零刚度纯重力补偿 + 6-DoF 笛卡尔粘滞阻尼，单手拖动任意姿态松手悬停",
        "submode": "damped_gravity",
        "k_pos_xyz": (0.0, 0.0, 0.0),
        "k_rot_rpy": (0.0, 0.0, 0.0),
        "d_pos_xyz": (10.0, 10.0, 10.0),
        "d_rot_rpy": (0.45, 0.45, 0.45),
        "use_damping_ratio": False,
        "damping_ratio": 0.60,
        "null_kp": 0.0,
        "null_kd": 0.10,
        "joint_kd_scale": 0.60,
        "return_assist_scale": 0.0,
        "fric_assist_scale": 0.0,
    },
}


class CartesianImpedanceConfig(BaseModel):
    """6-DoF Cartesian impedance & damped gravity compensation parameters."""

    submode: Literal["damped_gravity", "impedance"] = "impedance"
    preset: str = "bouncy_qq"
    k_pos_xyz: tuple[float, float, float] = (84.0, 84.0, 84.0)
    k_rot_rpy: tuple[float, float, float] = (5.4, 5.4, 5.4)
    d_pos_xyz: tuple[float, float, float] = (6.0, 6.0, 6.0)
    d_rot_rpy: tuple[float, float, float] = (0.25, 0.25, 0.25)
    use_damping_ratio: bool = True
    damping_ratio: float = Field(default=0.22, ge=0.10, le=2.0)
    null_kp: float = Field(default=0.5, ge=0.0, le=15.0)
    null_kd: float = Field(default=0.10, ge=0.0, le=3.0)
    joint_kd_scale: float = Field(default=0.38, ge=0.10, le=2.0)
    coriolis_scale: float = Field(default=0.50, ge=0.0, le=1.0)
    return_assist_scale: float = Field(default=1.0, ge=0.0, le=2.0)
    fric_assist_scale: float | None = Field(default=0.40, ge=0.0, le=0.50)
    max_pos_err_m: float = Field(default=0.18, ge=0.03, le=0.25)
    max_rot_err_rad: float = Field(default=0.80, ge=0.15, le=1.50)
    force_ff_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @model_validator(mode="after")
    def _clamp_vectors(self) -> "CartesianImpedanceConfig":
        self.k_pos_xyz = tuple(max(0.0, min(400.0, float(v))) for v in self.k_pos_xyz)  # type: ignore[assignment]
        self.k_rot_rpy = tuple(max(0.0, min(30.0, float(v))) for v in self.k_rot_rpy)  # type: ignore[assignment]
        self.d_pos_xyz = tuple(max(0.0, min(80.0, float(v))) for v in self.d_pos_xyz)  # type: ignore[assignment]
        self.d_rot_rpy = tuple(max(0.0, min(6.0, float(v))) for v in self.d_rot_rpy)  # type: ignore[assignment]
        self.force_ff_xyz = tuple(max(-20.0, min(20.0, float(v))) for v in self.force_ff_xyz)  # type: ignore[assignment]
        return self

    @classmethod
    def from_preset(cls, preset_name: str, **overrides: Any) -> "CartesianImpedanceConfig":
        key = str(preset_name or "bouncy_qq")
        base = dict(CARTESIAN_IMPEDANCE_PRESETS.get(key, CARTESIAN_IMPEDANCE_PRESETS["bouncy_qq"]))
        base.pop("label", None)
        base.pop("description", None)
        base["preset"] = key if key in CARTESIAN_IMPEDANCE_PRESETS else "bouncy_qq"
        for k, v in overrides.items():
            if v is not None:
                base[k] = v
        return cls.model_validate(base)


TCP_PIVOT_PATTERNS: tuple[str, ...] = (
    "manual",
    "multi_pose_medley",
    "spiral_cone",
    "sway_twist",
    "clover_star",
    "hemisphere_wander",
    "cone_roll",
    "cone_sweep",
    "figure8",
    "axis_demo",
)


TCP_PIVOT_OFFSET_PRESETS: dict[str, dict[str, Any]] = {
    "soft_fingertip": {
        "label": "软指最前端 (+28.6mm)",
        "description": "锁定软爪指垫最前端尖端 (+28.6mm)",
        "tcp_offset_xyz_m": (0.0286, 0.0, 0.0),
    },
    "grasp_center": {
        "label": "抓取中心 (0mm)",
        "description": "锁定 URDF gripper_end 指垫抓取中心 (0mm)",
        "tcp_offset_xyz_m": (0.0, 0.0, 0.0),
    },
    "extended_tool": {
        "label": "外延工具尖端 (+80mm)",
        "description": "锁定夹持外延工具前端 (+80mm)",
        "tcp_offset_xyz_m": (0.080, 0.0, 0.0),
    },
}


TCP_PIVOT_PRESETS: dict[str, dict[str, Any]] = {
    "ultra_steady": {
        "label": "精细超稳",
        "description": "低速高刚精控，螺旋锥面极小漂移",
        "pattern": "spiral_cone",
        "pitch_amp_deg": 16.0,
        "yaw_amp_deg": 16.0,
        "roll_amp_deg": 30.0,
        "period_s": 14.0,
        "max_speed_deg_s": 28.0,
        "kp_scale": 1.25,
        "kd_scale": 1.10,
        "pos_fb_gain": 0.50,
        "vel_ff_scale": 0.98,
        "dyn_ff_enable": True,
    },
    "standard": {
        "label": "标准展示",
        "description": "平衡姿态幅度与定点锁定精度，全姿态多段巡游",
        "pattern": "multi_pose_medley",
        "pitch_amp_deg": 20.0,
        "yaw_amp_deg": 20.0,
        "roll_amp_deg": 42.0,
        "period_s": 11.0,
        "max_speed_deg_s": 42.0,
        "kp_scale": 1.20,
        "kd_scale": 1.00,
        "pos_fb_gain": 0.45,
        "vel_ff_scale": 0.98,
        "dyn_ff_enable": True,
    },
    "dynamic": {
        "label": "大姿态动感",
        "description": "更大俯仰/偏航/自转摆角与较高关节协同速度",
        "pattern": "multi_pose_medley",
        "pitch_amp_deg": 26.0,
        "yaw_amp_deg": 26.0,
        "roll_amp_deg": 56.0,
        "period_s": 8.5,
        "max_speed_deg_s": 52.0,
        "kp_scale": 1.20,
        "kd_scale": 1.00,
        "pos_fb_gain": 0.45,
        "vel_ff_scale": 1.00,
        "dyn_ff_enable": True,
    },
    "manual_tune": {
        "label": "手动调姿",
        "description": "保持定点手动调节目标 RPY 姿态",
        "pattern": "manual",
        "pitch_amp_deg": 20.0,
        "yaw_amp_deg": 20.0,
        "roll_amp_deg": 42.0,
        "period_s": 11.0,
        "max_speed_deg_s": 35.0,
        "kp_scale": 1.20,
        "kd_scale": 1.00,
        "pos_fb_gain": 0.45,
        "vel_ff_scale": 0.98,
        "dyn_ff_enable": True,
    },
}


class TcpPivotConfig(BaseModel):
    """Closed-loop L0 200 Hz fixed-TCP multi-pose controller parameters."""

    preset: str = "standard"
    pattern: str = "multi_pose_medley"
    offset_preset: str = "soft_fingertip"
    tcp_offset_xyz_m: tuple[float, float, float] = (0.0286, 0.0, 0.0)
    pitch_amp_deg: float = Field(default=22.0, ge=0.0, le=42.0)
    yaw_amp_deg: float = Field(default=22.0, ge=0.0, le=42.0)
    roll_amp_deg: float = Field(default=45.0, ge=0.0, le=95.0)
    manual_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    period_s: float = Field(default=9.0, ge=3.5, le=24.0)
    max_speed_deg_s: float = Field(default=35.0, ge=8.0, le=75.0)
    kp_scale: float = Field(default=1.15, ge=0.5, le=1.5)
    kd_scale: float = Field(default=1.00, ge=0.6, le=1.5)
    pos_fb_gain: float = Field(default=0.35, ge=0.0, le=1.0)
    vel_ff_scale: float = Field(default=0.95, ge=0.0, le=1.2)
    dyn_ff_enable: bool = True
    dyn_ff_scale: float = Field(default=0.85, ge=0.0, le=1.2)
    close_gripper: bool = True
    gripper_deg: float | None = None
    record_csv_trace: bool = True

    @model_validator(mode="after")
    def _clamp_pivot_fields(self) -> "TcpPivotConfig":
        pat = str(self.pattern or "multi_pose_medley").strip().lower()
        self.pattern = pat if pat in TCP_PIVOT_PATTERNS else "multi_pose_medley"
        ox, oy, oz = (float(v) for v in self.tcp_offset_xyz_m)
        self.tcp_offset_xyz_m = (
            max(-0.03, min(0.15, ox)),
            max(-0.04, min(0.04, oy)),
            max(-0.04, min(0.04, oz)),
        )
        rr, pp, yy = (float(v) for v in self.manual_rpy_deg)
        self.manual_rpy_deg = (
            max(-100.0, min(100.0, rr)),
            max(-45.0, min(45.0, pp)),
            max(-45.0, min(45.0, yy)),
        )
        if self.gripper_deg is not None:
            self.gripper_deg = max(0.0, min(320.0, float(self.gripper_deg)))
        return self

    @classmethod
    def from_preset(cls, preset_name: str, **overrides: Any) -> "TcpPivotConfig":
        key = str(preset_name or "standard")
        base = dict(TCP_PIVOT_PRESETS.get(key, TCP_PIVOT_PRESETS["standard"]))
        base.pop("label", None)
        base.pop("description", None)
        base["preset"] = key if key in TCP_PIVOT_PRESETS else "standard"
        for k, v in overrides.items():
            if v is not None:
                base[k] = v
        return cls.model_validate(base)
