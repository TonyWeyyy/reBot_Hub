"""Versioned HardwareProfile schemas and persistence helpers."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from .grippers import GRIPPERS, sync_gripper
from .env_guard import get_assets_root, load_yaml_expanded

# Absolute code-level hardware ceilings (RS06: 36 Nm, RS00: 14 Nm)
HARD_RS06_KP_RANGE = (20.0, 260.0)
HARD_RS06_KD_RANGE = (1.5, 18.0)
HARD_RS00_KP_RANGE = (15.0, 80.0)
HARD_RS00_KD_RANGE = (1.0, 5.0)
HARD_MAX_GRAVITY_TAU_NM = (0.0, 14.0, 14.0, 3.5, 2.5, 1.5)
HARD_MAX_GRAVITY_BIAS_NM = (0.0, 0.8, 0.8, 0.5, 0.3, 0.2)
HARD_MAX_PAYLOAD_DELTA_INERTIAL = (0.50, 0.12, 0.12, 0.12)
# Per-joint ceiling (Nm) for the full-arm static gravity base delta Y(q) @ delta_pi contribution
HARD_MAX_STATIC_DELTA_TAU_NM = (0.0, 2.0, 1.5, 0.8, 0.6, 0.3)
HARD_MAX_STATIC_DELTA_PARAM = 2.0
HARD_MAX_STATIC_BASE_PARAM = 6.0
HARD_MAX_DYN_FF_TAU_NM = (6.0, 10.0, 10.0, 3.0, 2.5, 1.5)
HARD_MAX_FRIC_ASSIST_SCALE = 0.50
HARD_MAX_FRICTION_COULOMB_NM = (2.0, 2.0, 2.0, 1.0, 1.0, 1.0)
HARD_MAX_FRICTION_VISCOUS_NMS = (2.0, 2.0, 2.0, 1.0, 1.0, 1.0)
HARD_MOTOR_PEAK_TAU_NM = (36.0, 36.0, 36.0, 14.0, 14.0, 14.0)


class AssemblySpec(BaseModel):
    model_config = {"allow_inf_nan": False}
    arm_base: str = "b601_rs_core"
    end_effector: str = "soft_gripper_tpu"
    wrist_mount: str = "gemini305_case_v3"
    camera_model: str | None = None  # None infers the original single-camera preset.
    # Optional measured overrides. A missing transform uses the paired mount preset.
    wrist_xyz_m: tuple[float, float, float] | None = None
    wrist_rpy_rad: tuple[float, float, float] | None = None
    camera_mass_kg: float | None = Field(default=None, ge=0.001, le=1)
    mount_mass_kg: float | None = Field(default=None, ge=0.001, le=1)
    wrist_mass_kg: float | None = Field(default=None, gt=0, le=2)
    v13_finger_mass_kg: float = Field(default=0.050, gt=0, le=0.3)
    tactile_pads: str | None = "none"

    @model_validator(mode="after")
    def match_fingers(self):
        if self.end_effector in GRIPPERS:
            self.tactile_pads = GRIPPERS[self.end_effector].pads
        return self
    custom_attachments: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def mass_sources(self) -> tuple[str, str]:
        """Mount and camera provenance, derived so it cannot contradict the overrides."""
        if self.wrist_mass_kg is not None:
            return ("按总重分摊", "按总重分摊")
        return ("实测" if self.mount_mass_kg is not None else "CAD 估算",
                "实测" if self.camera_mass_kg is not None else "标称")


class MotorConfig(BaseModel):
    name: str
    motor_id: int = Field(ge=1, le=32)
    model: Literal["rs-06", "rs-00"]
    kp: float = Field(ge=0.0)
    kd: float = Field(ge=0.0)
    torque_soft_nm: float = Field(gt=0.0)
    torque_hard_nm: float = Field(gt=0.0)


class MITv15Config(BaseModel):
    can_fault_window_s: float = Field(default=0.03, ge=0.01, le=0.10)
    can_fault_action: Literal["return_to_zero", "emergency"] = "return_to_zero"
    feedback_cache: bool = True
    feedback_trusted: bool = True
    feedback_max_age_s: float = Field(default=0.05, ge=0.01, le=0.20)

    vel_ff_enable: bool = True
    vel_ff_scale: list[float] = Field(default_factory=lambda: [0.70, 0.85, 0.85, 0.90, 0.90, 0.90])
    foh_interp_enable: bool = True
    foh_upper_dt_s: float = Field(default=0.010, ge=0.005, le=0.050)
    vel_ff_watchdog_s: float = Field(default=0.040, ge=0.015, le=0.150)
    vel_ff_watchdog_tau_s: float = Field(default=0.030, ge=0.005, le=0.100)
    vel_ff_lpf_tau_s: float = Field(default=0.008, ge=0.0, le=0.050)

    gravity_ff_enable: bool = True
    gravity_ff_scale: list[float] = Field(default_factory=lambda: [0.0, 0.65, 0.80, 0.80, 0.0, 0.0])
    gravity_ff_bias_nm: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    gravity_ff_max_nm: list[float] = Field(default_factory=lambda: [0.0, 12.0, 12.0, 2.5, 2.0, 1.0])
    gravity_payload_mass_kg: float = Field(default=0.095, ge=0.0, le=2.5)
    gravity_payload_com_link6_m: list[float] = Field(default_factory=lambda: [0.063, -0.010, 0.079])
    gravity_payload_delta_inertial: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    # Full-arm minimum-norm static inertial delta [dm, dm*cx, dm*cy, dm*cz] per Pinocchio body (4 * n_bodies),
    # bound to the compiled URDF hash so a rebuilt assembly never applies a stale delta.
    gravity_static_delta: list[float] = Field(default_factory=list)
    gravity_static_delta_hash: str = ""
    # Stage 1 canonical 6-DOF CPQR static gravity base parameters (rebot_parameter_identify compatible)
    gravity_model_mode: Literal["legacy", "static_base_v2"] = "legacy"
    gravity_static_base_cols: list[int] = Field(default_factory=list)
    gravity_static_base_params: list[float] = Field(default_factory=list)
    gravity_static_base_offset_nm: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    gravity_static_base_hash: str = ""
    # Stage 2 physical-feasibility SDP full inertial parameters (60-dim) & non-negative joint friction
    dynamics_identified_enable: bool = False
    dynamics_pi_phys: list[float] = Field(default_factory=list)
    dynamics_pi_phys_hash: str = ""
    dynamics_coulomb_nm: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    dynamics_viscous_nms_rad: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    dynamics_coulomb_v0_rad_s: float = Field(default=0.05, ge=0.01, le=0.50)
    # Runtime friction drag assist & TRAJ_TRACK dynamic feedforward switches
    free_teach_fric_assist_scale: float = Field(default=0.0, ge=0.0, le=0.50)
    free_teach_fric_v0_rad_s: float = Field(default=0.10, ge=0.02, le=0.50)
    traj_dyn_ff_enable: bool = False
    traj_dyn_ff_scale: float = Field(default=0.85, ge=0.0, le=1.0)
    traj_fric_ff_scale: float = Field(default=0.35, ge=0.0, le=0.60)
    gravity_ff_ramp_in_s: float = Field(default=0.50, ge=0.05, le=3.0)
    gravity_ff_slew_nm_s: float = Field(default=30.0, ge=2.0, le=80.0)

    gain_sched_enable: bool = True
    gain_sched_r_min_m: float = Field(default=0.18, ge=0.05, le=0.35)
    gain_sched_r_max_m: float = Field(default=0.36, ge=0.15, le=0.45)
    gain_sched_kd_near: list[float] = Field(default_factory=lambda: [4.6, 13.5, 14.0, 5.0, 4.0, 4.0])
    gain_sched_kd_far: list[float] = Field(default_factory=lambda: [6.4, 14.5, 15.0, 5.0, 4.0, 4.0])
    gain_sched_slew_per_s: float = Field(default=10.0, ge=1.0, le=40.0)

    supervisor_enable: bool = True
    track_err_limit_deg: float = Field(default=12.0, ge=4.0, le=25.0)
    track_err_window_s: float = Field(default=0.08, ge=0.02, le=0.50)
    tau_limit_window_s: float = Field(default=0.08, ge=0.02, le=0.50)
    thermal_derate_start_c: float = Field(default=90.0, ge=50.0, le=105.0)
    thermal_derate_full_c: float = Field(default=110.0, ge=60.0, le=120.0)
    thermal_derate_min_scale: float = Field(default=0.40, ge=0.20, le=1.0)
    temp_alarm_c: float = Field(default=110.0, ge=60.0, le=120.0)
    temp_return_zero_c: float = Field(default=125.0, ge=90.0, le=135.0)
    temp_disconnect_c: float = Field(default=140.0, ge=110.0, le=150.0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "MITv15Config":
        if self.gain_sched_r_max_m <= self.gain_sched_r_min_m:
            raise ValueError("gain_sched_r_max_m must exceed gain_sched_r_min_m")
        if not (self.thermal_derate_start_c < self.thermal_derate_full_c):
            raise ValueError("thermal_derate_full_c must exceed thermal_derate_start_c")
        if not (self.temp_alarm_c < self.temp_return_zero_c < self.temp_disconnect_c):
            raise ValueError("Temperatures must satisfy alarm < return_zero < disconnect")
        if self.gravity_ff_scale[0] != 0.0:
            raise ValueError("Joint 1 is vertical yaw axis; gravity_ff_scale[0] must be 0.0")
        if len(self.gravity_ff_bias_nm) != 6 or not all(
            isinstance(v, (int, float)) and abs(float(v)) < float("inf") for v in self.gravity_ff_bias_nm
        ):
            raise ValueError("gravity_ff_bias_nm must contain 6 finite numbers")
        if self.gravity_ff_bias_nm[0] != 0.0:
            raise ValueError("Joint 1 is vertical yaw axis; gravity_ff_bias_nm[0] must be 0.0")
        for i, ceiling in enumerate(HARD_MAX_GRAVITY_BIAS_NM):
            if abs(float(self.gravity_ff_bias_nm[i])) > ceiling:
                raise ValueError(
                    f"abs(gravity_ff_bias_nm[{i}])={abs(float(self.gravity_ff_bias_nm[i]))} exceeds hard cap {ceiling}"
                )
        if len(self.gravity_payload_delta_inertial) != 4 or not all(
            isinstance(v, (int, float)) and abs(float(v)) < float("inf") for v in self.gravity_payload_delta_inertial
        ):
            raise ValueError("gravity_payload_delta_inertial must contain 4 finite numbers")
        for i, ceiling in enumerate(HARD_MAX_PAYLOAD_DELTA_INERTIAL):
            if abs(float(self.gravity_payload_delta_inertial[i])) > ceiling:
                raise ValueError(
                    f"abs(gravity_payload_delta_inertial[{i}])={abs(float(self.gravity_payload_delta_inertial[i]))} exceeds hard cap {ceiling}"
                )
        if len(self.gravity_static_delta) > 256:
            raise ValueError("gravity_static_delta has too many entries (max 256)")
        for v in self.gravity_static_delta:
            if not isinstance(v, (int, float)) or not (abs(float(v)) <= HARD_MAX_STATIC_DELTA_PARAM):
                raise ValueError(
                    f"gravity_static_delta entries must be finite with abs <= {HARD_MAX_STATIC_DELTA_PARAM}"
                )
        if len(self.gravity_static_base_cols) > 24 or len(self.gravity_static_base_params) > 24:
            raise ValueError("gravity_static_base cols/params cannot exceed 24 entries")
        if len(self.gravity_static_base_cols) != len(self.gravity_static_base_params):
            raise ValueError("gravity_static_base_cols and gravity_static_base_params must match in length")
        for col_idx in self.gravity_static_base_cols:
            if not isinstance(col_idx, int) or isinstance(col_idx, bool) or not (0 <= col_idx < 24):
                raise ValueError(f"gravity_static_base_cols index {col_idx!r} out of range 0..23")
        for pval in self.gravity_static_base_params:
            if not isinstance(pval, (int, float)) or not (abs(float(pval)) <= HARD_MAX_STATIC_BASE_PARAM):
                raise ValueError(
                    f"gravity_static_base_params entries must be finite with abs <= {HARD_MAX_STATIC_BASE_PARAM}"
                )
        if len(self.gravity_static_base_offset_nm) != 6 or not all(
            isinstance(v, (int, float)) and abs(float(v)) < float("inf") for v in self.gravity_static_base_offset_nm
        ):
            raise ValueError("gravity_static_base_offset_nm must contain 6 finite numbers")
        if self.gravity_static_base_offset_nm[0] != 0.0:
            raise ValueError("Joint 1 is vertical yaw axis; gravity_static_base_offset_nm[0] must be 0.0")
        for i, ceiling in enumerate(HARD_MAX_GRAVITY_BIAS_NM):
            if abs(float(self.gravity_static_base_offset_nm[i])) > ceiling:
                raise ValueError(
                    f"abs(gravity_static_base_offset_nm[{i}]) exceeds hard cap {ceiling}"
                )
        if len(self.dynamics_pi_phys) not in (0, 60):
            raise ValueError("dynamics_pi_phys must have length 0 or 60")
        if not all(isinstance(v, (int, float)) and abs(float(v)) < float("inf") for v in self.dynamics_pi_phys):
            raise ValueError("dynamics_pi_phys entries must be finite")
        if len(self.dynamics_coulomb_nm) != 6:
            raise ValueError("dynamics_coulomb_nm must have 6 entries")
        for i, ceiling in enumerate(HARD_MAX_FRICTION_COULOMB_NM):
            val = float(self.dynamics_coulomb_nm[i])
            if not (0.0 <= val <= ceiling):
                raise ValueError(f"dynamics_coulomb_nm[{i}]={val} out of range [0, {ceiling}]")
        if len(self.dynamics_viscous_nms_rad) != 6:
            raise ValueError("dynamics_viscous_nms_rad must have 6 entries")
        for i, ceiling in enumerate(HARD_MAX_FRICTION_VISCOUS_NMS):
            val = float(self.dynamics_viscous_nms_rad[i])
            if not (0.0 <= val <= ceiling):
                raise ValueError(f"dynamics_viscous_nms_rad[{i}]={val} out of range [0, {ceiling}]")
        if float(self.free_teach_fric_assist_scale) > HARD_MAX_FRIC_ASSIST_SCALE:
            raise ValueError("free_teach_fric_assist_scale exceeds hard cap")
        for i, ceiling in enumerate(HARD_MAX_GRAVITY_TAU_NM):
            if self.gravity_ff_max_nm[i] > ceiling:
                raise ValueError(
                    f"gravity_ff_max_nm[{i}]={self.gravity_ff_max_nm[i]} exceeds hard cap {ceiling}"
                )
        return self


class SafetyShieldConfig(BaseModel):
    workspace_min_m: list[float] = Field(default_factory=lambda: [0.08, -0.38, 0.02])
    workspace_max_m: list[float] = Field(default_factory=lambda: [0.60, 0.42, 0.65])
    workspace_max_radius_m: float = Field(default=0.58, ge=0.10, le=0.65)
    hard_wall_margin_m: float = Field(default=0.05, ge=0.01, le=0.15)
    table_z_m: float = 0.0
    table_clearance_m: float = Field(default=0.02, ge=0.005, le=0.15)
    exempt_radius_m: float = Field(default=0.15, ge=0.02, le=0.30)
    ik_limit_margin_rad: float = Field(default=0.025, ge=0.005, le=0.20)
    shield_joint_margin_rad: float = Field(default=0.020, ge=0.001, le=0.19)
    joint_limit_cushion_rad: float = Field(default=0.08, ge=0.02, le=0.30)
    manipulability_threshold: float = Field(default=0.003, ge=0.001, le=0.10)
    min_manip_speed_scale: float = Field(default=0.35, ge=0.05, le=1.0)
    max_tcp_vel_m_s: float = Field(default=0.65, ge=0.05, le=0.85)
    max_tcp_ang_vel_rad_s: float = Field(default=1.50, ge=0.10, le=3.0)

    @model_validator(mode="after")
    def _check_margin_invariant(self) -> "SafetyShieldConfig":
        if self.ik_limit_margin_rad <= self.shield_joint_margin_rad:
            raise ValueError(
                "Safety invariant violated: ik_limit_margin_rad must be strictly greater than "
                "shield_joint_margin_rad"
            )
        return self


class RobotAssetsConfig(BaseModel):
    urdf: str
    mjcf: str
    tcp_frame: str = "gripper_end"
    compiled_hash: str = ""


class EndEffectorConfig(BaseModel):
    type: Literal["parallel_gripper_tactile", "parallel_gripper", "vacuum_suction", "dexterous_hand"] = (
        "parallel_gripper_tactile"
    )
    joint_name: str = "joint7"
    open_deg: float = 285.2
    closed_deg: float = 5.2
    tactile_sensor: str | None = "sen0705_dual_4x8"
    tactile_port: str = "/dev/tactile_left"
    tactile_left_port: str = "/dev/tactile_left"
    tactile_right_port: str = "/dev/tactile_right"
    tactile_baudrate: int = 115200
    tactile_left_gain: float = 1.0
    tactile_right_gain: float = 1.0
    tactile_left_flip_length: bool = False
    tactile_left_flip_width: bool = False
    tactile_right_flip_length: bool = False
    tactile_right_flip_width: bool = False


class MITGainPreset(BaseModel):
    style: Literal["soft_teleop", "precision_grasp", "fast_servo"]
    kp: list[float]
    kd_near: list[float]
    kd_far: list[float]
    created_at_utc: str = ""
    metrics: dict[str, Any] = Field(default_factory=dict)


class CalibrationStatus(BaseModel):
    gravity_stale: bool = False
    gravity_verified_digest: str = ""
    handeye_stale: bool = False
    tactile_stale: bool = False
    mit_gains_stale: bool = False
    gripper_stale: bool = False
    last_updated_utc: str = ""


class RobotConfig(BaseModel):
    robot_id: str = "b601_rs_primary"
    arm_group: str = "main"
    family: str = "b601_rs"
    backend: Literal["real", "mujoco", "isaacsim", "mock"] = "mock"
    lazy_enable: bool = True
    can_channel: str = "can0"
    host_id: int = 0xFD
    control_hz: float = Field(default=200.0, ge=20.0, le=500.0)
    gmo_osc_hz: float = Field(default=500.0, ge=100.0, le=1000.0)
    cbf_hz: float = Field(default=100.0, ge=20.0, le=250.0)
    tactile_enhanced_limits: bool = False
    tactile_gravity_ff: bool = False
    tactile_dynamic_auto: bool = False
    tactile_hz: float = Field(default=50.0, ge=10.0, le=100.0)
    urdf_variant: str = "soft_gripper"
    assets: RobotAssetsConfig
    home_joints_rad: list[float] = Field(
        default_factory=lambda: [-0.4313, 0.3445, 0.3691, 0.0938, 0.0018, -0.0015]
    )
    joint_offset_rad: list[float] = Field(default_factory=lambda: [0.0] * 6)
    motors: list[MotorConfig]
    mit_v15: MITv15Config = Field(default_factory=MITv15Config)
    safety_shield: SafetyShieldConfig = Field(default_factory=SafetyShieldConfig)
    end_effector: EndEffectorConfig = Field(default_factory=EndEffectorConfig)
    active_mit_preset: str = "precision_grasp"
    mit_presets: dict[str, MITGainPreset] = Field(default_factory=dict)
    calibration_status: CalibrationStatus = Field(default_factory=CalibrationStatus)


class CameraConfig(BaseModel):
    cam_id: str
    mount_slot: Literal["wrist", "front", "side", "overhead", "custom"] = "wrist"
    role: Literal["eye_in_hand", "eye_to_hand"] = "eye_in_hand"
    driver: Literal[
        "orbbec_gemini305", "orbbec_gemini2", "orbbec_gemini336", "realsense_d405", "realsense_d435i", "uvc", "mock"
    ] = "orbbec_gemini305"
    serial: str = ""
    device: str = ""
    usb_port: str = ""
    product_name: str = ""
    width: int = 848
    height: int = 480
    fps: int = 60
    depth_valid_range_m: tuple[float, float] = (0.07, 1.20)
    mount_parent: str = "b601_rs_primary/gripper_end"
    required: bool = True
    manual_bind_on_startup: bool = False

    @model_validator(mode="after")
    def _infer_mount_slot(self) -> "CameraConfig":
        # Keep backwards compatibility for existing YAML profiles without explicit mount_slot
        if "mount_slot" not in self.model_fields_set:
            cid = self.cam_id.lower()
            if "wrist" in cid or self.role == "eye_in_hand":
                self.mount_slot = "wrist"
            elif "front" in cid:
                self.mount_slot = "front"
            elif "side" in cid:
                self.mount_slot = "side"
            elif "overhead" in cid:
                self.mount_slot = "overhead"
            else:
                self.mount_slot = "custom"
        return self


class HardwareProfile(BaseModel):
    profile_id: str
    version: str = "2026.12.07-r1"
    description: str = ""
    assembly: AssemblySpec = Field(default_factory=AssemblySpec)
    robots: list[RobotConfig]
    cameras: list[CameraConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def match_sensor(self):
        if self.assembly.end_effector in GRIPPERS:
            sync_gripper(self)
        return self

    def primary_robot(self) -> RobotConfig:
        if not self.robots:
            raise ValueError("HardwareProfile contains no robots")
        return self.robots[0]


def load_profile(path: str | Path) -> HardwareProfile:
    raw = load_yaml_expanded(path)
    return HardwareProfile.model_validate(raw)


def save_profile_snapshot(
    profile: HardwareProfile,
    snapshot_dir: str | Path | None = None,
    tag: str = "update",
) -> Path:
    """Save a versioned YAML snapshot under REBOT_ASSETS_ROOT/calibrations/profiles/."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(snapshot_dir) if snapshot_dir else (get_assets_root() / "calibrations" / "profiles" / profile.profile_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    cloned = copy.deepcopy(profile)
    cloned.version = f"{ts}-{tag}"
    out_path = out_dir / f"{cloned.profile_id}_{ts}_{tag}.yaml"
    latest_path = out_dir / "latest.yaml"
    dumped = yaml.safe_dump(cloned.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
    out_path.write_text(dumped, encoding="utf-8")
    latest_path.write_text(dumped, encoding="utf-8")
    return out_path
