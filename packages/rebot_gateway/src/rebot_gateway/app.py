"""ReBot Hub L3 FastAPI Gateway: REST, WebSocket telemetry, SSE chat, MJPEG/WebRTC, Control Lease, QR pairing."""

from __future__ import annotations

from dataclasses import replace
from rebot_contracts.control_parameters import parameters as control_parameters
from functools import wraps
from rebot_contracts.camera_binding import bind_handeye, bound_handeye, camera_intrinsics, save_intrinsics
from rebot_calib_plugins.camera_calibration import Checkerboard, physical_camera, check_capture

import asyncio
import uuid
from datetime import datetime, timezone
import base64
import hashlib
from contextlib import asynccontextmanager
import ipaddress
import json
import math
import mimetypes
import os
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator, Literal

import yaml
from fastapi import Body, FastAPI, File, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.routing import APIRoute
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from rebot_contracts.workspace import assembly_gravity_signature, gravity_digest, visual_grasp_scope
from rebot_agent import (
    EpisodicRecord,
    MultiBackendLLMRouter,
    ReBotAgentOrchestrator,
    SkillLoader,
    ThreeTierMemoryManager,
)
import cv2
import numpy as np
from rebot_calib_plugins import (
    MITGainAutoTuner,
    MotorDiagnosticsService,
    calibrate_tactile_thresholds,
    compute_applied_gravity_bias,
    compute_applied_gravity_scale,
    compute_applied_static_base,
    detect_aruco_marker_pose,
    export_param_id_npz,
    fit_gravity_and_friction,
    get_shared_handeye_dir,
    import_param_id_npz,
    load_handeye_registry,
    load_saved_handeye_summary,
    load_shared_handeye,
    run_doctor,
    solve_handeye_eih_axxb,
    solve_handeye_eth_axxb,
    solve_handeye_eye_to_hand,
    solve_handeye_rigid,
)
from rebot_calib_plugins.plugin_entry import set_handeye_runtime_hooks
from rebot_contracts import (
    CameraConfig,
    ControlMode,
    ExecutionMode,
    HardwareProfile,
    HybridTaskGraphSpec,
    IncidentManager,
    PhaseTimer,
    allocate_op_id,
    delete_log_sessions,
    evaluate_cleanup_plan,
    get_assets_root,
    get_hub_log_root,
    get_hub_root,
    get_log_context,
    get_log_storage_stats,
    get_teach_paths_dir,
    list_log_sessions,
    load_profile,
    load_retention_policy,
    log_context,
    log_health_sample,
    log_hub_event,
    log_operation,
    mark_session_clean_shutdown,
    new_trace_id,
    read_log_tail,
    run_log_cleanup,
    save_profile_snapshot,
    save_retention_policy,
    set_session_pinned,
    update_session_meta,
    v13,
)
from rebot_core.dynamic_scene import DynamicSettings
from rebot_core import (
    BeliefStore,
    EskfTrackerSession,
    HubRuntimeBridge,
    HybridTaskGraphEngine,
    KinestheticTeachManager,
    MCAPBlackboxRecorder,
    MCAPBlackboxReplayer,
    PluginExecutionContext,
    PluginRegistry,
    SkillWorkspaceConfigStore,
    SortingConfigStore,
    VisionGraspConfigStore,
    get_plugin_composability,
    get_skill_composability,
    VramSlotManager,
    VisionModelLifecycleManager,
    WorkerManager,
    WorldWatcher,
    resolve_motion_speed_profile,
)
from rebot_mlops import MLOpsManager, TactileExportMode
from rebot_rl import ActionSpaceMode, RLEngineType, RLTrainingManager, register_checkpoint_as_policy_plugin
from rebot_rt_daemon.backends import MockArmBackend, MuJoCoArmBackend, RealB601RSBackend
from rebot_sensor_daemon import DetectedUsbCamera, recommend_slot_assignments, resolve_orbbec_model, scan_usb_cameras
from rebot_teleop_plugins import (
    DigitalTwinTeleopV15Service,
    PalmFollowV14Service,
    TeleopHardwareRunner,
    get_active_palm_v14_service,
    get_active_teach_manager,
    get_active_teleop_runner,
    get_active_twin_v15_service,
    get_teleop_device_manager,
    set_active_palm_v14_service,
    set_active_teach_manager,
    set_active_teleop_runner,
    set_active_twin_v15_service,
)
from rebot_urdf_studio import wrist
from . import workbench
from rebot_contracts.grippers import GRIPPERS, gripper_capabilities
from rebot_urdf_studio import WRIST_CAMERAS, build_and_sync_profile, convert_cad_to_stl, list_components
from rebot_voice import ReBotVoiceService, VoiceSource

from .lan_discovery import LanDiscoveryResponder
from .mobile_companion import ArmSideCompanionStore, MobileSafetyWatchdog, generate_pairing_qr_svg
from .urdf_meshes import extract_urdf_mesh_manifest
from .video_renderer import MultiStreamVideoRenderer


APP_VERSION = "3.0.0"
# Live camera streams forward each exposure once, newest first, capped at 30 FPS.
STREAM_MIN_FRAME_S = 1.0 / 30.0
STREAM_POLL_S = 0.004

_VIRTUAL_IFACE_PREFIXES = (
    "lo",
    "docker",
    "br-",
    "virbr",
    "veth",
    "tun",
    "tap",
    "utun",
    "meta",
    "mihomo",
    "clash",
    "sing",
    "tailscale",
    "wg",
    "zt",
    "cni",
    "flannel",
)
_FAKE_IP_NETS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("198.18.0.0/15"),  # Clash / Mihomo TUN fake-IP range
    ipaddress.ip_network("100.64.0.0/10"),  # CGNAT / Tailscale
)


def _is_physical_lan_ipv4(ip_str: str, iface: str = "") -> bool:
    if iface:
        low = iface.lower()
        if any(low == p or low.startswith(p) for p in _VIRTUAL_IFACE_PREFIXES):
            return False
    try:
        addr = ipaddress.IPv4Address(ip_str)
    except ValueError:
        return False
    if any(addr in net for net in _FAKE_IP_NETS):
        return False
    return addr.is_private


def _detect_lan_candidates() -> list[dict[str, str]]:
    """Return real physical LAN IPv4 addresses sorted by default-route priority (skipping VPN/Clash/Docker)."""
    default_ifaces: list[str] = []
    try:
        rt = subprocess.check_output(["ip", "-4", "route", "show", "default"], text=True, timeout=1.5)
        for line in rt.splitlines():
            parts = line.split()
            if "dev" in parts:
                idx = parts.index("dev")
                if idx + 1 < len(parts):
                    default_ifaces.append(parts[idx + 1])
    except Exception:
        pass

    scored: list[tuple[int, dict[str, str]]] = []
    try:
        out = subprocess.check_output(["ip", "-4", "-br", "addr", "show"], text=True, timeout=1.5)
        for line in out.splitlines():
            cols = line.split()
            if len(cols) < 3:
                continue
            iface, state = cols[0], cols[1].upper()
            if state == "DOWN":
                continue
            for token in cols[2:]:
                ip_str = token.split("/")[0]
                if not _is_physical_lan_ipv4(ip_str, iface):
                    continue
                score = 0
                if iface in default_ifaces:
                    score += 100
                if state == "UP":
                    score += 50
                if ip_str.startswith("192.168."):
                    score += 20
                elif ip_str.startswith("10."):
                    score += 15
                if iface.startswith(("wl", "en", "eth")):
                    score += 10
                scored.append((score, {"iface": iface, "ip": ip_str, "state": state}))
    except Exception:
        pass

    scored.sort(key=lambda x: x[0], reverse=True)
    seen: set[str] = set()
    unique: list[dict[str, str]] = []
    for _, item in scored:
        if item["ip"] not in seen:
            seen.add(item["ip"])
            unique.append(item)
    return unique


def _detect_lan_ip() -> str:
    cands = _detect_lan_candidates()
    if cands:
        return cands[0]["ip"]
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if _is_physical_lan_ipv4(ip):
                return ip
    except Exception:
        pass
    return "127.0.0.1"


class ChatRequest(BaseModel):
    message: str
    execution_mode: ExecutionMode = ExecutionMode.REAL_DRY_RUN
    include_image: bool = False
    request_id: str = Field(default="",max_length=100)
    session_id: str = Field(default="main",max_length=100)
    mode: Literal["auto","operate","help","diagnose","research","develop"] = "auto"
    panel: str = ""
    control: str = ""
    draft: dict | None = None
    image: str = Field(default="",max_length=6000000)
    attachment: str = Field(default="",max_length=20000)
    web: bool = False
    cloud: bool = False
    share: bool = False
    source: str = "web"


class RightWallSubmission(BaseModel, extra="forbid", strict=True):
    signature: str = Field(pattern="^[0-9a-f]{64}$")
    minus_y_confirmed: bool
    envelope_confirmed: bool
    loaded_stop_verified: bool
    margin_m: float = Field(allow_inf_nan=False)
    latency_s: float = Field(allow_inf_nan=False)
    min_decel_rad_s2: float = Field(allow_inf_nan=False)


class GravityPlanPreviewRequest(BaseModel, extra="forbid", strict=True):
    num_poses: Literal[20, 40, 80]


class GravityPlanAcceptanceRequest(GravityPlanPreviewRequest):
    report_digest: str = Field(pattern="^[0-9a-f]{64}$")
    boundary_verified: bool
    feedback_verified: bool
    hover_verified: bool = True


class GravityPlanStepRequest(GravityPlanPreviewRequest):
    report_digest: str = Field(pattern="^[0-9a-f]{64}$")
    step_index: int = Field(ge=0)


class GravityPlanCancelRequest(GravityPlanPreviewRequest):
    report_digest: str = Field(pattern="^[0-9a-f]{64}$")


class GraphRunRequest(BaseModel):
    graph: HybridTaskGraphSpec
    start_node_id: str | None = None


class ApproveGraphRequest(BaseModel):
    force_tier: str | None = None
    force_control_mode: Literal["tiered","stepless"] | None = None
    graph_id: str
    execution_mode: ExecutionMode | None = None


class SaveSkillRequest(BaseModel):
    name: str
    title: str = ""
    description: str = ""
    category: str = "自定义组合"
    risk_tier: str = "L2_REAL_MOTION"
    triggers: list[str] = Field(default_factory=list)
    graph: HybridTaskGraphSpec


class SkillWorkspaceTeachEnterRequest(BaseModel):
    target: str
    label: str = ""


class SkillWorkspaceTeachRecordRequest(BaseModel):
    target: str
    name: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)


class MitAutotuneRunRequest(BaseModel):
    style: str = "precision_grasp"
    backend: str = "mujoco"
    step_deg: float = 2.5


class SortingRulesRequest(BaseModel):
    rule_mode: str | None = None
    rules: list[dict[str, Any]] | None = None
    instruction: str | None = None


class SortingPlanRequest(BaseModel):
    rescan: bool = True
    rule_mode: str | None = None
    instruction: str | None = None


class SortingExecuteRequest(BaseModel):
    execution_mode: ExecutionMode = ExecutionMode.REAL_DRY_RUN
    max_retries_per_item: int = 1
    rescan_each_cycle: bool = True


class EskfConfigRequest(BaseModel):
    cam_id: str | None = None
    tracking_mode: Literal["model_free", "foundationpose"] | None = None
    target_label: str | None = None
    target_query: str | None = None
    backend: Literal["auto", "pca_icp", "foundationpose", "aruco", "icp", "yoloe_icp"] | None = None
    mesh_path: str | None = None
    alpha: float | None = None
    beta: float | None = None
    lead_s: float | None = Field(None, ge=0, le=0.6)
    hz: float | None = Field(None, ge=1, le=30)
    preplan_grasp: bool | None = None
    display_mode: Literal["simple", "full", "debug"] | None = None
    detection_conf: float | None = Field(None, ge=0.15, le=0.90)
    marker_size_m: float | None = Field(None, ge=0.01, le=0.30)
    marker_id: int | None = Field(None, ge=0, le=49)
    layers: list[Literal["depth", "obstacles", "pose", "masks", "path", "tactile"]] | None = None
    target_uv: tuple[float, float] | None = None

    @field_validator("target_uv")
    @classmethod
    def require_image_point(cls, value):
        return DynamicSettings.image_point(value)

    def tracking_options(self):
        cfg = self.model_dump(exclude_none=True)
        if "target_uv" in self.model_fields_set:
            cfg["target_uv"] = self.target_uv
        return dict(cfg, dynamic=False)


class EskfDisplayRequest(BaseModel):
    display_mode: Literal["simple", "full", "debug"]
    layers: list[Literal["depth", "obstacles", "pose", "masks", "path", "tactile"]]


class LeaseAcquireRequest(BaseModel):
    holder: str
    mode: int = int(ControlMode.TRAJ_TRACK)


class LeaseIdRequest(BaseModel):
    lease_id: str | None = None


class AutotuneRequest(BaseModel):
    style: str = "precision_grasp"
    backend: str = "mujoco"
    step_deg: float = 2.5


class ProfileSwitchRequest(BaseModel):
    profile_id: str


class BackendSwitchRequest(BaseModel):
    backend: str


class ProviderConfigRequest(BaseModel):
    provider_id: str
    api_key: str | None = None
    base_url: str | None = None
    model_id: str | None = None
    clear_key: bool = False


class PointcloudViewRequest(BaseModel):
    yaw_delta_deg: float | None = None
    pitch_delta_deg: float | None = None
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    live_anygrasp: bool | None = None


class JogRequest(BaseModel):
    delta_q_rad: list[float]
    max_speed_rad_s: float = 0.35
    execution_mode: ExecutionMode = ExecutionMode.SIM_RUN


class PairingVerifyRequest(BaseModel):
    token: str
    client_id: str = "mobile_1"
    device_name: str = "Mobile Companion"


class MobileHeartbeatRequest(BaseModel):
    client_id: str = "mobile_1"
    device_name: str = "Mobile Companion"
    armed: bool = False
    screen_locked: bool = False
    page_hidden: bool = False
    rtt_ms: float = 0.0
    battery_pct: int | None = None


class CompanionAnnotateRequest(BaseModel):
    outcome: str = "success"  # success | failure | intervention | note
    note: str = ""
    tags: list[str] = Field(default_factory=list)
    source: str = "mobile_companion"


class CompanionCalibRequest(BaseModel):
    label: str = "handeye_pose"
    cam_id: str = "wrist_rgbd"
    mode: Literal["eye_in_hand", "eye_to_hand"] = "eye_in_hand"
    marker_size_m: float = 0.05
    aruco_dict: str = "DICT_4X4_50"


class MobileTeleop6DRequest(BaseModel):
    client_id: str = "mobile_1"
    delta_xyz_m: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    delta_rpy_rad: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    gripper_delta_deg: float = 0.0
    execution_mode: ExecutionMode = ExecutionMode.SIM_RUN


class VoiceUtteranceRequest(BaseModel):
    text: str = ""
    audio_b64: str | None = None
    sample_rate_hz: int = 16000
    source: VoiceSource = VoiceSource.MOBILE_MIC
    execution_mode: ExecutionMode = ExecutionMode.SIM_RUN


class VoiceToggleRequest(BaseModel):
    enabled: bool | None = None
    tts_enabled: bool | None = None


class VoiceSerialFrameRequest(BaseModel):
    hex_frame: str | None = None
    ascii_line: str | None = None
    execution_mode: ExecutionMode = ExecutionMode.SIM_RUN


class YahboomBroadcastRequest(BaseModel):
    broadcast: str | int = "init_done"  # e.g. "init_done" (0x67), "detected_blue" (0x65), or 0x67


class CanonicalDemoRequest(BaseModel):
    task_name: str = "pick_blue_cup"
    num_steps: int = 36


class CanonicalIngestRequest(BaseModel):
    file_id: str
    task_name: str = "teleop_demo"


class LeRobotExportRequest(BaseModel):
    version: str = "v3.0"  # v2.1 | v3.0 | vNext
    tactile_mode: TactileExportMode = TactileExportMode.SUMMARY_VECTOR
    episode_ids: list[str] | None = None
    demogen_factor: int = 1
    dataset_name: str = ""


class BCTrainStartRequest(BaseModel):
    policy_arch: str = "act"  # act | dp3 | diffusion | groot_n17
    lerobot_version: str = "v3.0"
    dataset_dir: str = ""
    total_epochs: int = 10
    vram_mb: int = 24000
    synchronous: bool = False


class RLTrainStartRequest(BaseModel):
    task_name: str = "pick_blue_cup_residual"
    engine: RLEngineType = RLEngineType.SIM2REAL_PPO_SAC
    action_mode: ActionSpaceMode = ActionSpaceMode.RESIDUAL_OSC
    total_iterations: int = 10
    vram_mb: int = 26000
    warmstart_bc_id: str = ""
    synchronous: bool = False


class RLGauntletRunRequest(BaseModel):
    checkpoint_id: str
    episodes_per_tier: int = 8


class RLRegisterPluginRequest(BaseModel):
    allow_uncertified: bool = False


class TeleopArmRequest(BaseModel):
    device_id: str = "xbox_gamepad"
    arm: bool = True
    leader_q_rad: list[float] | None = None
    clear_lock: bool = False
    start_stream: bool = True
    cam_id: str = ""
    serial_port: str = ""


class WorldWatcherRequest(BaseModel):
    enabled: bool | None = None
    scan_now: bool = False
    clear_detections: bool = False


class TactileConfigRequest(BaseModel, extra="forbid", allow_inf_nan=False):
    session_id: str | None = None
    force_control_mode: Literal["tiered", "stepless"] | None = None
    force_tier: str | None = None
    stepless_target_force_adc: float | None = Field(None,ge=300,le=12500)
    gravity_feedforward_enabled: bool | None = None
    vlm_prior_enabled: bool | None = None


class VisionGraspConfigRequest(BaseModel):
    conf_threshold: float | None = None
    iou_threshold: float | None = None
    classes: list[str] | None = None
    add_classes: list[str] | None = None
    remove_classes: list[str] | None = None
    rename_class: dict[str, str] | None = None
    reset_classes: bool = False
    grasp_algorithm: Literal["obb", "graspnet", "anygrasp"] | None = None
    use_sidecup: bool | None = None
    action_mode: Literal["pick_only", "pick_and_place"] | None = None
    motion_speed: Literal["slow", "standard", "fast", "turbo"] | None = None
    selected_target: str | None = None
    destination: str | None = None
    workspace_max_radius_m: float | None = None
    workspace_min_m: list[float] | None = None
    workspace_max_m: list[float] | None = None
    grasp_xyz_offset_m: list[float] | None = None
    cup_grasp_xyz_offset_m: list[float] | None = None
    cup_radial_bias_m: float | None = None
    place_xyz_offset_m: list[float] | None = None
    grasp_depth_bias_m: float | None = None
    table_clearance_m: float | None = None
    force_control_mode: Literal["tiered", "stepless"] | None = None
    force_tier: str | None = None
    cbf_enabled: bool | None = None
    confirm_rehearsal: bool | None = None
    reset_advanced: bool = False
    reset_cup_params: bool = False
    trigger_redetect: bool = True


class VisionGraspHomeDetectRequest(BaseModel):
    execution_mode: ExecutionMode | None = None


class VisionGraspRecordPoseRequest(BaseModel):
    execution_mode: ExecutionMode | None = None
    auto_detect: bool = True
    q_rad: list[float] | None = None


class VisionGraspMoveObserveRequest(BaseModel):
    execution_mode: ExecutionMode | None = None
    detect: bool = True


class VisionGraspExecuteRequest(BaseModel):
    target: str | None = None
    destination: str | None = None
    mode: Literal["pick_only", "pick_and_place"] | None = None
    algorithm: Literal["obb", "graspnet", "anygrasp"] | None = None
    motion_speed: Literal["slow", "standard", "fast", "turbo"] | None = None
    use_sidecup: bool | None = None
    home_first: bool = True
    move_to_observe_first: bool | None = None
    force_control_mode: Literal["tiered", "stepless"] | None = None
    force_tier: str | None = None
    grasp_id: str | None = None
    skip_replan: bool = False
    execution_mode: ExecutionMode | None = None


class VisionGraspRehearseRequest(BaseModel):
    target: str | None = None
    destination: str | None = None
    mode: Literal["pick_only", "pick_and_place"] | None = None
    algorithm: Literal["obb", "graspnet", "anygrasp"] | None = None
    motion_speed: Literal["slow", "standard", "fast", "turbo"] | None = None
    use_sidecup: bool | None = None
    grasp_id: str | None = None
    redetect: bool = False
    replan: bool | None = None
    include_observe_move: bool = False


class VisionGraspSelectGraspRequest(BaseModel):
    grasp_id: str
    rebuild_rehearsal: bool = True


class UrdfAssembleRequest(BaseModel):
    model_config = {"allow_inf_nan": False}
    end_effector: str | None = None
    wrist_mount: str | None = None
    camera_model: str | None = None
    wrist_xyz_m: tuple[float, float, float] | None = None
    wrist_rpy_rad: tuple[float, float, float] | None = None
    camera_mass_kg: float | None = Field(default=None, ge=0.001, le=1)
    mount_mass_kg: float | None = Field(default=None, ge=0.001, le=1)
    wrist_mass_kg: float | None = Field(default=None, gt=0, le=2)
    v13_finger_mass_kg: float | None = Field(default=None, gt=0, le=0.3)
    tactile_pads: str | None = None
    custom_attachments: list[dict[str, Any]] | None = None


class HandEyeSolveRequest(BaseModel):
    mode: Literal["eye_in_hand", "eye_to_hand"] = "eye_in_hand"
    cam_id: str = ""
    compensation_m: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    auto_sample_if_insufficient: bool = True
    force_save: bool = False
    marker_size_m: float | None = None
    aruco_dict: str | None = None
    exclude_sample_indices: list[int] | None = None


class HandEyeSessionRequest(BaseModel):
    active: bool | None = None
    stage: Literal["idle", "confirm_camera", "confirm_mode", "calibrate"] | None = None
    mode: Literal["eye_in_hand", "eye_to_hand"] | None = None
    cam_id: str | None = None
    workflow_mode: Literal["manual", "auto"] | None = None
    marker_size_m: float | None = None
    aruco_dict: str | None = None


class HandEyeSampleDeleteRequest(BaseModel):
    sample_idx: int
    mode: Literal["eye_in_hand", "eye_to_hand"] | None = None
    cam_id: str | None = None


class HandEyeAutoStartRequest(BaseModel):
    mode: Literal["eye_in_hand", "eye_to_hand"] | None = None
    cam_id: str | None = None
    marker_size_m: float | None = None
    aruco_dict: str | None = None
    num_poses: int = 8
    max_speed_rad_s: float = 0.35
    execution_mode: ExecutionMode = ExecutionMode.SIM_RUN
    force_save: bool = False
    clear_existing: bool = True


class HandEyeClearRequest(BaseModel):
    mode: Literal["eye_in_hand", "eye_to_hand"] | None = None
    cam_id: str | None = None


class CameraAssignRequest(BaseModel):
    wrist: str = "mock"
    front: str = "none"
    side: str = "none"


class CanBringupRequest(BaseModel, extra="forbid", strict=True):
    confirm_reconfigure: bool = False


class CanAutoRequest(BaseModel, extra="forbid", strict=True):
    enabled: bool


class MotorScanRequest(BaseModel):
    channel: str = "can0"
    transport: str = "socketcan"
    vendor: str = "robstride"
    model: str = "rs-00"
    start_id: int = 1
    end_id: int = 7
    host_ids: list[int] | None = None
    timeout_ms: int = 250
    use_simulated_if_down: bool = True


class MotorManualCardRequest(BaseModel):
    vendor: str = "robstride"
    model: str = "rs-00"
    motor_id: int = 1
    master_id: int = 0xFD


class MotorZeroRequest(BaseModel):
    motor_ids: list[int]
    vendor: str = "robstride"
    channel: str = "can0"
    master_id: int = 0xFD
    confirm_safe_pose: bool = False


class MotorSetIdRequest(BaseModel):
    vendor: str = "robstride"
    channel: str = "can0"
    old_id: int
    new_id: int
    master_id: int = 0xFD
    new_master_id: int | None = None
    confirm_high_risk: bool = False


class MotorParamReadRequest(BaseModel):
    vendor: str = "robstride"
    channel: str = "can0"
    motor_id: int
    master_id: int = 0xFD
    param_addr: int
    data_type: str = "f32"


class MotorParamWriteRequest(BaseModel):
    vendor: str = "robstride"
    channel: str = "can0"
    motor_id: int
    master_id: int = 0xFD
    param_addr: int
    data_type: str = "f32"
    value: float
    store: bool = False
    confirm_high_risk: bool = False


class MotorActionRequest(BaseModel):
    action: str  # refresh | fault_report | clear_fault | store_params | ensure_mode | enable | disable | stop | move
    vendor: str = "robstride"
    channel: str = "can0"
    motor_id: int
    master_id: int = 0xFD
    mode: str = "mit"
    target_pos: float = 0.0
    target_vel: float = 0.0
    kp: float = 20.0
    kd: float = 2.0
    tau: float = 0.0


class MotorTsvImportRequest(BaseModel):
    tsv_text: str
    channel: str = "can0"
    confirm_high_risk: bool = False


class MotorDefaultsWriteRequest(BaseModel):
    channel: str = "can0"
    confirm_high_risk: bool = False


class TeachStartRequest(BaseModel):
    task_name: str = "kinesthetic_demo"
    fps: float = 20.0


class TeachWaypointRequest(BaseModel):
    label: str = "keyframe"


class TeachReplayRequest(BaseModel):
    episode_id: str | None = None
    speed_scale: float = 1.0
    execution_mode: ExecutionMode = ExecutionMode.SIM_RUN


class TeachSessionOpenRequest(BaseModel):
    fps: float | None = None
    enable_evdev: bool | None = None


class TeachHotkeyActionRequest(BaseModel):
    source: str = "web_ui"


class TeachSavePathRequest(BaseModel):
    name: str
    overwrite: bool = False
    description: str = ""


class TeachRenamePathRequest(BaseModel):
    new_name: str
    overwrite: bool = False
    description: str | None = None


class TeachPathReplayRequest(BaseModel):
    name: str
    card_id: str | None = None
    revision: str | None = None
    speed_scale: float = Field(default=1.0, ge=0.25, le=1.5)
    execution_mode: ExecutionMode = ExecutionMode.SIM_RUN
    background: bool = True


class TeleopStreamStartRequest(BaseModel):
    device_id: str = "xbox_gamepad"
    serial_port: str = ""
    cam_id: str = ""


class PalmFollowStartRequest(BaseModel):
    force_tier: str | None = None
    force_control_mode: Literal["tiered","stepless"] | None = None
    cam_id: str = "wrist_rgbd"
    distance_m: float = 0.35
    enable_gripper: bool = True
    move_to_home: bool = True
    virtual_preview: bool = False
    udp_sync: bool = False
    start_following: bool | None = None


class PalmSpeedRequest(BaseModel):
    level: Literal["low", "medium", "high", "full"]


class PalmFollowToggleRequest(BaseModel):
    following: bool = True


class PalmOptionsRequest(BaseModel):
    enable_gripper: bool | None = None
    distance_m: float | None = Field(default=None, ge=0.15, le=0.58)
    gripper_speed_level: Literal["slow", "medium", "fast"] | None = None


class HomePoseSaveRequest(BaseModel):
    q_rad: list[float] | None = None
    use_current: bool = True


class HomePoseMoveRequest(BaseModel):
    speed_deg_s: float = 25.0


class OpenGripperRequest(BaseModel, extra="forbid"):
    action: Literal["open"]


class GripperCalibJogRequest(BaseModel):
    delta_deg: float | None = None
    target_deg: float | None = None


class GripperCalibMarkRequest(BaseModel):
    which: Literal["closed", "open"]
    angle_deg: float | None = None


class GripperCalibSaveRequest(BaseModel):
    closed_deg: float | None = None
    open_deg: float | None = None
    confirm_current: bool = False


class GravityScaleTuneRequest(BaseModel):
    joint_index: int  # 1=J2, 2=J3, 3=J4
    delta: float | None = None
    value: float | None = None


class DynamicsRuntimeUpdateRequest(BaseModel):
    dynamics_identified_enable: bool | None = None
    free_teach_fric_assist_scale: float | None = Field(default=None, ge=0.0, le=0.50)
    free_teach_fric_v0_rad_s: float | None = Field(default=None, ge=0.02, le=0.50)
    traj_dyn_ff_enable: bool | None = None
    traj_dyn_ff_scale: float | None = Field(default=None, ge=0.0, le=1.0)
    traj_fric_ff_scale: float | None = Field(default=None, ge=0.0, le=0.60)
    persist: bool = False


class DynamicsNpzImportRequest(BaseModel):
    npz_path: str
    force_override: bool = False
    enable_identified_inertias: bool = True
    persist: bool = True


class DynamicsPromoteCandidateRequest(BaseModel):
    enable_traj_dyn_ff: bool = False
    persist: bool = True


class TwinTeleopOpenRequest(BaseModel):
    mode: Literal["MONITOR", "JOINT", "IK_3D", "TCP_PIVOT"] = "JOINT"
    max_speed_deg_s: float = 25.0
    udp_bridge: bool = False


class TwinTeleopArmRequest(BaseModel):
    armed: bool = True


class TwinTeleopCommandRequest(BaseModel):
    mode: Literal["MONITOR", "JOINT", "IK_3D", "TCP_PIVOT"] | None = None
    q_des_rad: list[float] | None = None
    gripper_deg: float | None = None
    max_speed_deg_s: float | None = None
    ik_target_xyz: list[float] | None = None
    ik_lock_orientation: bool | None = None
    udp_bridge: bool | None = None
    pivot_lock_current: bool | None = None
    pivot_reset_attitude: bool | None = None
    pivot_tcp_offset_m: float | None = None
    pivot_rpy_deg: list[float] | None = None
    pivot_pattern: Literal[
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
    ] | None = None
    pivot_auto_running: bool | None = None
    pivot_pitch_amp_deg: float | None = None
    pivot_yaw_amp_deg: float | None = None
    pivot_roll_amp_deg: float | None = None
    pivot_period_s: float | None = None
    pivot_action: Literal["start", "pause", "resume", "toggle_pause", "stop"] | None = None


class DisableRobotRequest(BaseModel):
    confirm_viscous_disable: bool = False


class TwinOperatorRequest(BaseModel):
    action: Literal["sync", "preview", "home", "start", "run", "arm_live", "pulse", "release", "leave"]
    token: str = Field(default="", max_length=64, pattern="^[a-f0-9]*$")
    seq: int = Field(ge=0)
    sent_ms: int = Field(ge=0)
    live: bool = False
    payload: TwinTeleopCommandRequest = Field(default_factory=TwinTeleopCommandRequest)


class TcpPivotToggleRequest(BaseModel):
    running: bool | None = None


class TcpPivotStopRequest(BaseModel):
    return_to_anchor: bool = True


class WorkerProvisionRequest(BaseModel):
    dry_run: bool = True


class AuthPolicyRequest(BaseModel):
    auth_enforced: bool


class _CartesianImpedanceGainsRequest(BaseModel):
    submode: Literal["damped_gravity", "impedance"] | None = None
    preset: str | None = None
    k_pos_xyz: list[float] | None = None
    k_rot_rpy: list[float] | None = None
    d_pos_xyz: list[float] | None = None
    d_rot_rpy: list[float] | None = None
    use_damping_ratio: bool | None = None
    damping_ratio: float | None = Field(default=None, ge=0.10, le=2.0)
    null_kp: float | None = Field(default=None, ge=0.0, le=15.0)
    null_kd: float | None = Field(default=None, ge=0.0, le=3.0)
    joint_kd_scale: float | None = Field(default=None, ge=0.10, le=2.0)
    coriolis_scale: float | None = Field(default=None, ge=0.0, le=1.0)
    return_assist_scale: float | None = Field(default=None, ge=0.0, le=2.0)
    fric_assist_scale: float | None = Field(default=None, ge=0.0, le=0.50)


class CartesianImpedanceStartRequest(_CartesianImpedanceGainsRequest):
    # Smoothly drive to profile HOME first so the spring equilibrium is captured at HOME.
    move_to_home: bool = True


class CartesianImpedanceUpdateRequest(_CartesianImpedanceGainsRequest):
    recenter: bool = False


class _TcpPivotParamsRequest(BaseModel):
    preset: str | None = None
    pattern: str | None = None
    offset_preset: str | None = None
    tcp_offset_xyz_m: list[float] | None = None
    pitch_amp_deg: float | None = Field(default=None, ge=0.0, le=42.0)
    yaw_amp_deg: float | None = Field(default=None, ge=0.0, le=42.0)
    roll_amp_deg: float | None = Field(default=None, ge=0.0, le=95.0)
    manual_rpy_deg: list[float] | None = None
    period_s: float | None = Field(default=None, ge=3.5, le=24.0)
    max_speed_deg_s: float | None = Field(default=None, ge=8.0, le=75.0)
    kp_scale: float | None = Field(default=None, ge=0.5, le=1.5)
    kd_scale: float | None = Field(default=None, ge=0.6, le=1.5)
    pos_fb_gain: float | None = Field(default=None, ge=0.0, le=1.0)
    vel_ff_scale: float | None = Field(default=None, ge=0.0, le=1.2)
    dyn_ff_enable: bool | None = None
    dyn_ff_scale: float | None = Field(default=None, ge=0.0, le=1.2)
    close_gripper: bool | None = None
    gripper_deg: float | None = Field(default=None, ge=0.0, le=320.0)
    record_csv_trace: bool | None = None


class TcpPivotStartRequest(_TcpPivotParamsRequest):
    move_to_home: bool = True


class TcpPivotUpdateRequest(_TcpPivotParamsRequest):
    recenter: bool = False


def _format_free_teach_guard_message(reason: str) -> str:
    txt = str(reason or "").strip()
    if not txt:
        return ""
    m = re.match(r"^free_teach_runaway_(J\d+)_([+-]?\d+(?:\.\d+)?)deg_s$", txt)
    if m:
        joint, speed = m.group(1), m.group(2)
        return f"自由拖动触发安全防飞车保护（{joint} 速度过快 {speed}°/s），已自动锁紧当前位姿，可点击「重新拖动」继续"
    return f"自由拖动触发安全保护（{txt}），已自动锁紧当前位姿，可点击「重新拖动」继续"


def _format_impedance_guard_message(reason: str) -> str:
    txt = str(reason or "").strip()
    if not txt:
        return ""
    m = re.match(r"^cartesian_impedance_runaway_(J\d+)_([+-]?\d+(?:\.\d+)?)deg_s$", txt)
    if m:
        joint, speed = m.group(1), m.group(2)
        return f"笛卡尔阻抗触发安全防飞车保护（{joint} 速度过快 {speed}°/s），已自动锁紧当前位姿，可重新开启继续"
    return f"笛卡尔阻抗触发安全保护（{txt}），已自动锁紧当前位姿，可重新开启继续"


class ReBotGatewayContext:
    """Owns the full L0-L3 runtime stack attached to the FastAPI gateway."""

    def __init__(
        self,
        profile_path: str | Path,
        *,
        backend: str = "mock",
        mock_sensors: bool = True,
        embedded: bool = True,
        enable_evdev: bool = False,
        port: int = 8080,
        recordings_dir: Path | None = None,
        datasets_root: Path | None = None,
        rl_checkpoints_root: Path | None = None,
        generated_plugins_dir: Path | None = None,
        shm_prefix: str = "rebot_shm",
        socket_path: str | Path | None = None,
        split_rt_process: bool | None = None,
        persist_profile_changes: bool = False,
        auth_enforced: bool | None = None,
    ) -> None:
        self.profile_path = Path(profile_path).resolve()
        self.profile: HardwareProfile = load_profile(self.profile_path)
        self.persist_profile_changes = bool(persist_profile_changes)
        self.port = int(port)
        self.pairing_token = secrets.token_urlsafe(12)
        self.auth_enforced = (
            bool(auth_enforced)
            if auth_enforced is not None
            else os.environ.get("REBOT_ENFORCE_AUTH", "0").strip().lower() in ("1", "true", "yes")
        )
        self._assembly_lock = threading.RLock()
        self._mesh_allowlist: dict[str, Path] = {}
        self._camera_preview_locks: dict[str, threading.Lock] = {}
        self._camera_preview_locks_guard = threading.Lock()
        self._camera_probe_lock = threading.Lock()
        self._right_wall_cache_lock = threading.Lock()
        self._right_wall_cache: tuple[tuple[Any, ...], Any] | None = None
        self._session_bound_slots: set[str] = {"wrist"}
        if mock_sensors:
            for c in self.profile.cameras:
                if c.mount_slot in ("wrist", "front", "side"):
                    self._session_bound_slots.add(c.mount_slot)
        self._baseline_camera_identity: dict[str, dict[str, str]] = {}
        self._load_baseline_camera_identities()

        self.belief = BeliefStore(robot_id=self.profile.primary_robot().robot_id)
        self.vram = VramSlotManager()
        self.belief.update_vram_status(self.vram.status_dict())

        self.bridge = HubRuntimeBridge(
            self.profile,
            self.belief,
            backend=backend,
            mock_sensors=mock_sensors,
            embedded=embedded,
            enable_evdev=enable_evdev,
            shm_prefix=shm_prefix,
            socket_path=socket_path,
            profile_path=self.profile_path,
            split_rt_process=split_rt_process,
        )
        self.registry = PluginRegistry()
        self.registry.discover_builtin_plugins()

        self.video = MultiStreamVideoRenderer(self.bridge, self.belief)
        self.recorder = MCAPBlackboxRecorder(
            self.belief,
            self.profile,
            output_dir=recordings_dir,
            camera_frame_getter=self.video.get_jpeg,
            rgbd_getter=lambda: self.bridge.read_camera("wrist_rgbd", max_age_s=.30),
        )
        self.replayer = MCAPBlackboxReplayer(recordings_dir=self.recorder.output_dir)

        self.vision_grasp_config = VisionGraspConfigStore()
        self._vision_grasp_lock = threading.RLock()
        self._gripper_action_lock = threading.Lock()
        self._vision_grasp_state: dict[str, Any] = {
            "active": False,
            "stage": "idle",
            "at_home": False,
            "at_observe_pose": False,
            "pose_drag_active": False,
            "last_message": "",
            "last_error": "",
            "tactile_warning": "",
            "updated_at": time.time(),
        }
        try:
            assets_cfg = yaml.safe_load((get_hub_root() / "configs" / "assets.yaml").read_text(encoding="utf-8"))
        except Exception:
            assets_cfg = None
        self._vision_grasp_caps = VisionGraspConfigStore.probe_capabilities(assets_cfg)
        self.video.set_vision_grasp_meta_getter(self.vision_grasp_config.snapshot)

        self.skill_loader = SkillLoader()
        self.skill_config_store = SkillWorkspaceConfigStore()
        self.sorting_config_store = SortingConfigStore()
        self.handover_release_event = threading.Event()
        self._ws_teach_lock = threading.RLock()
        self._ws_teach_state: dict[str, Any] = {
            "active": False,
            "target": "",
            "label": "",
            "last_message": "",
            "updated_at": time.time(),
        }
        self._sorting_lock = threading.RLock()
        self._sorting_session_state: dict[str, Any] = {
            "status": "idle",
            "plan": None,
            "last_result": None,
            "error": "",
            "updated_at": time.time(),
        }
        self._mit_autotune_lock = threading.RLock()
        self._mit_autotune_state: dict[str, Any] = {
            "running": False,
            "doctor": None,
            "last_report": None,
            "previous_gains": None,
            "applied": False,
            "error": "",
            "updated_at": time.time(),
        }
        self._tactile_calib_lock = threading.RLock()
        self._tactile_calib_session: dict[str, Any] = {
            "active": False,
            "step": 0,
            "steps_status": {},
            "required_done": False,
            "calib_path": "",
            "last_result": None,
            "last_message": "",
            "updated_at": time.time(),
        }
        self._gripper_check_lock = threading.RLock()
        self._gripper_check_session: dict[str, Any] = {
            "running": False,
            "ok": None,
            "stages": [],
            "tactile_check": None,
            "summary_zh": "",
            "diagnosis_zh": "",
            "updated_at": time.time(),
        }
        self.engine = HybridTaskGraphEngine(
            self.registry,
            self.bridge,
            self.belief,
            self.profile,
            self.vram,
            mcap_recorder=self.recorder,
            on_event=self._on_graph_event,
            persist_profile_fn=self.persist_profile,
            vision_config_store=self.vision_grasp_config,
            skill_loader=self.skill_loader,
            skill_config_store=self.skill_config_store,
            sorting_config_store=self.sorting_config_store,
            handover_release_event=self.handover_release_event,
        )
        self.eskf_session = EskfTrackerSession(
            registry=self.registry,
            bridge=self.bridge,
            belief=self.belief,
            profile=self.profile,
            vram=self.vram,
            vision_config_store=self.vision_grasp_config,
            should_yield_fn=lambda: self.engine.snapshot().get("status") == "running",
        )
        self.engine.eskf_session = self.eskf_session
        self.teleop_devices = get_teleop_device_manager()
        self.teleop_devices.disarm_all()
        self.teleop_devices.clear_estop_lock()
        self.teleop_hw = TeleopHardwareRunner(self.teleop_devices, self.bridge)
        set_active_teleop_runner(self.teleop_hw)

        self.palm_v14 = PalmFollowV14Service(self.bridge, self.belief, self.profile)
        self.palm_v14.force_preferences = self.vision_grasp_config.snapshot
        self.skill_config_store.force_preferences = self.vision_grasp_config.snapshot
        self.video.set_palm_overlay_getter(self.palm_v14.get_vis_overlay)
        self.video.set_eskf_overlay_getter(self.eskf_session.get_overlay_snapshot)
        self.video.set_palm_dedicated_getter(lambda: self.palm_v14.dedicated_window_active)
        self.twin_v15 = DigitalTwinTeleopV15Service(self.bridge, self.belief, self.profile)
        self.palm_v14.set_before_start_hook(
            lambda: (
                self.twin_v15.close(),
                self.teleop_hw.stop_stream(),
                self._stop_cartesian_impedance_if_active(),
                self._stop_tcp_pivot_if_active(),
            )
        )
        self.twin_v15.set_before_start_hook(
            lambda: (
                self.palm_v14.stop(),
                self.teleop_hw.stop_stream(),
                self._stop_cartesian_impedance_if_active(),
                self._stop_tcp_pivot_if_active(),
            )
        )
        set_active_palm_v14_service(self.palm_v14)
        set_active_twin_v15_service(self.twin_v15)

        def _on_estop_all() -> None:
            self._clear_gravity_test_state()
            self.palm_v14.on_estop()
            self.twin_v15.on_estop()
            self.teleop_hw.stop_stream()
            self.teleop_devices.on_estop()
            if hasattr(self, "eskf_session") and self.eskf_session is not None:
                self.eskf_session.stop()
            if hasattr(self, "handover_release_event") and self.handover_release_event is not None:
                self.handover_release_event.clear()
            if hasattr(self, "_ws_teach_lock"):
                with self._ws_teach_lock:
                    self._ws_teach_state["active"] = False
            if hasattr(self, "teach") and self.teach is not None:
                self.teach.on_estop()
                self.agent.clear_teach_approval()

        self.memory = ThreeTierMemoryManager()
        self.llm_router = MultiBackendLLMRouter(vram=self.vram)
        self.agent = ReBotAgentOrchestrator(
            registry=self.registry,
            bridge=self.bridge,
            belief=self.belief,
            profile=self.profile,
            engine=self.engine,
            vram=self.vram,
            llm_router=self.llm_router,
            skill_loader=self.skill_loader,
            memory=self.memory,
            on_estop=_on_estop_all,
            hub_log_dir=get_hub_log_root(),
        )
        self.mobile_watchdog = MobileSafetyWatchdog(
            self.bridge,
            self.engine,
            timeout_ms=300.0,
            on_estop=_on_estop_all,
        )
        self.companion = ArmSideCompanionStore(self.belief, self.recorder)
        self.voice = ReBotVoiceService(
            bridge=self.bridge,
            engine=self.engine,
            agent=self.agent,
            registry=self.registry,
            belief=self.belief,
            profile=self.profile,
            vram=self.vram,
            tts_backend="auto",
            on_estop=_on_estop_all,
        )
        self.mlops = MLOpsManager(self.vram, datasets_root=datasets_root)
        self.rl = RLTrainingManager(self.vram, checkpoints_root=rl_checkpoints_root, profile=self.profile)
        self.generated_plugins_dir = generated_plugins_dir
        self.workers = WorkerManager()
        self.teach = KinestheticTeachManager(
            self.bridge,
            self.belief,
            self.mlops,
            paths_dir=get_teach_paths_dir(),
            enable_evdev=None if enable_evdev else False,
        )
        set_active_teach_manager(self.teach)
        self._gripper_calib_draft: dict[str, float | None] = {"closed_deg": None, "open_deg": None}
        self._handeye_lock = threading.RLock()
        self._checkerboards = {}
        self.bridge.handeye_anchor = None
        self._handeye_session: dict[str, Any] = {
            "active": False,
            "stage": "idle",
            "mode": "eye_in_hand",
            "cam_id": "wrist_rgbd",
            "camera_model": "",
            "camera_serial": "",
            "workflow_mode": "manual",
            "marker_size_m": 0.05,
            "aruco_dict": "DICT_4X4_50",
            "drag_active": False,
            "auto_running": False,
            "auto_progress": None,
            "live_detection": None,
            "last_result": None,
            "shared_dir": str(get_shared_handeye_dir()),
        }
        self.video.set_handeye_overlay_getter(self.get_handeye_overlay_config)
        set_handeye_runtime_hooks(
            on_progress=self._on_auto_handeye_progress,
            on_sample=self._on_auto_handeye_sample,
            on_result=self._on_auto_handeye_result,
        )
        self._gravity_test_lock = threading.Lock()
        self._gravity_test_active: bool = False
        self._gravity_test_anchor_q_rad: list[float] | None = None
        self._gravity_test_settled_since: float = 0.0
        self._gravity_test_saved_scale: list[float] = [
            round(float(x), 4) for x in self.profile.primary_robot().mit_v15.gravity_ff_scale[:6]
        ]
        self._gravity_test_saved_bias: list[float] = [
            round(float(x), 4) for x in self.profile.primary_robot().mit_v15.gravity_ff_bias_nm[:6]
        ]
        self._gravity_test_saved_payload_delta: list[float] = [
            round(float(x), 5) for x in self.profile.primary_robot().mit_v15.gravity_payload_delta_inertial[:4]
        ]
        self._gravity_test_saved_static_delta: list[float] = [
            round(float(x), 6) for x in self.profile.primary_robot().mit_v15.gravity_static_delta
        ]
        self._gravity_test_saved_static_delta_hash: str = str(
            self.profile.primary_robot().mit_v15.gravity_static_delta_hash or ""
        )
        self.motors = MotorDiagnosticsService(
            profile_getter=lambda: self.profile,
            bridge_getter=lambda: self.bridge,
            belief_getter=lambda: self.belief,
        )
        self.world_watcher = WorldWatcher(
            registry=self.registry,
            bridge=self.bridge,
            belief=self.belief,
            profile=self.profile,
            vram=self.vram,
            cam_id="wrist_rgbd",
            hz=3.0,
            on_tick=self.video.render_once,
            vision_config_store=self.vision_grasp_config,
            should_yield_fn=lambda: bool(
                getattr(self.eskf_session, "_active", False)
                or getattr(self.palm_v14, "is_active", False)
                or bool(getattr(self, "_handeye_session", {}).get("active"))
            ),
        )
        self.vision_lifecycle = VisionModelLifecycleManager(
            idle_timeout_s=60.0,
            poll_interval_s=5.0,
            is_busy_fn=lambda: {
                "yoloe": bool(
                    self.world_watcher.status_dict().get("enabled")
                    or getattr(self.eskf_session, "_active", False)
                    or self._vision_grasp_state.get("stage") in ("detecting", "planning", "executing")
                    or self.engine.snapshot().get("status") in ("running", "paused")
                ),
                "deep_grasp": bool(
                    self._vision_grasp_state.get("stage") in ("detecting", "planning", "executing")
                    or (getattr(self.eskf_session, "_dynamic", False) and getattr(self.eskf_session, "_active", False))
                    or self.engine.snapshot().get("status") in ("running", "paused")
                ),
                "foundationpose": bool(
                    getattr(self.eskf_session, "_active", False)
                    and getattr(self.eskf_session, "_tracking_mode", "") == "foundationpose"
                ),
            },
            fp_client_getter=lambda: getattr(getattr(self, "eskf_session", None), "fp_client", None),
            vram=self.vram,
        )
        self.agent.bind_runtime_ops(
            recorder=self.recorder,
            teach=self.teach,
            world_watcher=self.world_watcher,
            motors=self.motors,
            mlops=self.mlops,
            rl=self.rl,
            teleop_devices=self.teleop_devices,
            teleop_hw=self.teleop_hw,
            palm_v14=self.palm_v14,
            twin_v15=self.twin_v15,
            calib_ops=self,
            vision_grasp_ops=self,
            skill_config_store=self.skill_config_store,
            sorting_config_store=self.sorting_config_store,
            eskf_session=self.eskf_session,
            handover_release_event=self.handover_release_event,
            skills_ops=self,
        )
        self.shutdown_event = threading.Event()
        self._stop_lock = threading.Lock()
        self._stopped = False
        self._last_retention_sweep_mono: float = 0.0
        self._retention_check_interval_override_s: float | None = None
        self.discovery = LanDiscoveryResponder(
            lambda: {
                "service": "rebot_hub",
                "ip": _detect_lan_ip(),
                "port": self.port,
                "url": f"http://{_detect_lan_ip()}:{self.port}",
                "profile_id": self.profile.profile_id,
                "backend": self.bridge.backend_name,
                "auth_enforced": self.auth_enforced,
            }
        )

    def _on_graph_event(self, payload: dict[str, Any]) -> None:
        """Record terminal HybridTaskGraph outcomes into Agent episodic & working memory."""
        try:
            ev = payload.get("event") or {}
            ev_type = str(ev.get("type") or "")
            if ev_type not in ("graph_finished", "graph_failed", "graph_cancelled"):
                return
            gs = payload.get("graph_state") or {}
            g_spec = gs.get("graph") or {}
            graph_id = str(g_spec.get("graph_id") or "")
            run_id = str(gs.get("run_id") or ev.get("run_id") or "")
            status = str(gs.get("status") or "")
            exec_mode = str(g_spec.get("execution_mode") or "")
            nodes_map = gs.get("nodes") or {}
            node_defs = {str(n.get("id")): n for n in (g_spec.get("nodes") or []) if isinstance(n, dict)}

            if graph_id.startswith("sorting_run_"):
                final_res = None
                for nd in nodes_map.values():
                    if isinstance(nd, dict) and isinstance(nd.get("output"), dict) and "succeeded" in nd["output"]:
                        final_res = nd["output"]
                with self._sorting_lock:
                    self._sorting_session_state["status"] = (
                        "completed" if ev_type == "graph_finished" else ("cancelled" if ev_type == "graph_cancelled" else "error")
                    )
                    if final_res is not None:
                        self._sorting_session_state["last_result"] = final_res
                    self._sorting_session_state["updated_at"] = time.time()
                self.world_watcher.deactivate(clear_belief=True)

            parts: list[str] = []
            for nid, nd in nodes_map.items():
                if not isinstance(nd, dict):
                    continue
                n_status = str(nd.get("status") or "")
                n_sum = str(nd.get("summary") or nd.get("error") or "").strip()
                n_out = nd.get("output") if isinstance(nd.get("output"), dict) else {}
                plug = str((node_defs.get(str(nid)) or {}).get("plugin") or "")
                if plug == "calibration.auto_gravity_friction" and n_out and not n_out.get("dry_run"):
                    sc_after = n_out.get("gravity_scale_after") or n_out.get("gravity_scale")
                    parts.append(
                        f"{nid}[{n_status}]: gravity_ff_scale={sc_after}, rmse={n_out.get('residual_rmse_nm')}, "
                        f"rt_reloaded={n_out.get('applied_to_rt')}, persisted={n_out.get('profile_persisted')}"
                    )
                elif plug == "calibration.gravity_comp_test" and n_out and not n_out.get("dry_run"):
                    parts.append(
                        f"{nid}[{n_status}]: passed={n_out.get('passed')}, max_sag_deg={n_out.get('max_sag_deg')}° "
                        f"({n_out.get('worst_joint')}), tcp_drop_mm={n_out.get('tcp_drop_mm')}, "
                        f"early_aborted={n_out.get('early_aborted')}"
                    )
                elif plug == "calibration.dynamic_sdp_sysid" and n_out and not n_out.get("dry_run"):
                    val_ov = (n_out.get("val_metrics") or {}).get("overall") or {}
                    spd_inf = n_out.get("spd_info") or {}
                    parts.append(
                        f"{nid}[{n_status}]: phase={n_out.get('phase')}, accepted={n_out.get('accepted')}, "
                        f"val_rmse={val_ov.get('rmse_nm')}, val_r2={val_ov.get('r2')}, "
                        f"spd={spd_inf.get('n_spd')}/{spd_inf.get('n_poses')}"
                    )
                elif plug == "calibration.auto_handeye" and not (n_out or {}).get("dry_run"):
                    n_out = n_out or {}
                    with self._handeye_lock:
                        if self._handeye_session.get("auto_running") and not n_out.get("evaluation"):
                            self._handeye_session["auto_progress"] = dict(active=False,status="failed",
                                message=n_sum or "标定预检中断，请检查初始位置和相机后重试")
                        self._handeye_session["auto_running"] = False
                        if isinstance(n_out, dict) and n_out.get("evaluation"):
                            self._handeye_session["last_result"] = n_out
                    parts.append(
                        f"{nid}[{n_status}]: mode={n_out.get('mode')}, cam={n_out.get('cam_id')}, "
                        f"grade={n_out.get('grade')}, rmse_m={n_out.get('residual_pos_rmse_m')}, "
                        f"saved_to_shared={n_out.get('saved_to_shared')}"
                    )
                elif n_sum:
                    parts.append(f"{nid}[{n_status}]: {n_sum[:140]}")

            detail = " | ".join(parts) if parts else f"status={status}"
            summary_line = f"[任务图{status}] {graph_id} (run_id={run_id}, mode={exec_mode}) — {detail}"
            if hasattr(self, "memory") and self.memory is not None:
                self.memory.record_episode(
                    EpisodicRecord(
                        run_id=run_id or f"run_{int(time.time())}",
                        instruction=f"TaskGraph {graph_id}",
                        graph_id=graph_id,
                        status=status,
                        summary=detail[:400],
                    )
                )
                self.memory.append_turn("assistant", summary_line, {"graph_event": ev_type, "run_id": run_id, "graph_id": graph_id})
        except Exception:
            pass

    def get_camera_preview_lock(self, device: str) -> threading.Lock:
        with self._camera_preview_locks_guard:
            lock = self._camera_preview_locks.get(device)
            if lock is None:
                lock = threading.Lock()
                self._camera_preview_locks[device] = lock
            return lock

    def _load_baseline_camera_identities(self) -> None:
        self._baseline_camera_identity.clear()
        for c in self.profile.cameras:
            if c.mount_slot in ("wrist", "front", "side"):
                self._baseline_camera_identity[c.mount_slot] = {
                    "serial": (c.serial or "").strip(),
                    "product_name": (c.product_name or "").strip(),
                    "driver": (c.driver or "").strip(),
                }
        # A slot-level latest file may belong to a different wrist or camera serial.

    def _publish_hardware(self, candidate: HardwareProfile, *, manual=False):
        # A gripper-only change must preserve manually bound external cameras.
        active_ids = set(self.bridge.active_camera_ids())
        keep_manual = any(c.cam_id in active_ids and c.device and c.mount_slot in ("front", "side")
                          for c in candidate.cameras)
        old_ee = self.profile.primary_robot().end_effector
        old_asm = self.profile.assembly
        tactile_changed = (
            old_asm.end_effector != candidate.assembly.end_effector
            or old_asm.tactile_pads != candidate.assembly.tactile_pads
            or old_ee.tactile_left_port != candidate.primary_robot().end_effector.tactile_left_port
            or old_ee.tactile_right_port != candidate.primary_robot().end_effector.tactile_right_port
        )
        # Keep the profile object held by graph, agent, recorder, watcher and teleoperation.
        for field in type(candidate).model_fields:
            setattr(self.profile, field, getattr(candidate, field))
        if self.bridge.sensor_daemon:
            sd = self.bridge.sensor_daemon
            sd.robot_cfg = self.profile.primary_robot()
            sd.profile = self.profile
            if tactile_changed:
                sd.reconfigure_tactile()
                from rebot_contracts import TactileFrame
                self.belief.update_tactile(TactileFrame(sensor_ok=False))
        result = self.bridge.rebind_cameras(
            self.profile.cameras,
            skip_manual_bind=not (manual or keep_manual or self.bridge.mock_sensors),
            reuse_unchanged=not manual,
        )
        if not result.get("ok"):
            raise RuntimeError(result.get("error", "Camera rebind failed"))
        missing = [c.cam_id for c in self.profile.cameras if c.required and
                   c.cam_id not in self.bridge.active_camera_ids()]
        if missing and not self.bridge.mock_sensors:
            raise RuntimeError(f"未能打开所选相机 {missing}: {result.get('errors')}")
        self._mesh_allowlist = {}
        self.palm_v14.refresh_profile_config()
        if hasattr(self.twin_v15, "refresh_profile_config"):
            self.twin_v15.refresh_profile_config()
        self._load_baseline_camera_identities()
        self._clear_gravity_test_state()
        cfg = self.profile.primary_robot().mit_v15
        with self._gravity_test_lock:
            self._gravity_test_saved_scale = list(cfg.gravity_ff_scale)
            self._gravity_test_saved_bias = list(cfg.gravity_ff_bias_nm)
            self._gravity_test_saved_payload_delta = list(cfg.gravity_payload_delta_inertial)
            self._gravity_test_saved_static_delta = list(cfg.gravity_static_delta)
            self._gravity_test_saved_static_delta_hash = cfg.gravity_static_delta_hash
        self.belief.update_detections([])
        self.belief.update_grasps([])
        self.belief.clear_shadow_trajectory()
        self.belief.clear_twin_rehearsal()
        self.belief.update_grasp_vis_snapshot(None)
        self.twin_v15 = DigitalTwinTeleopV15Service(self.bridge, self.belief, self.profile,
            on_before_start=self.twin_v15._on_before_start)
        set_active_twin_v15_service(self.twin_v15)
        try:
            self.agent.bind_runtime_ops(twin_v15=self.twin_v15)
        except Exception:
            pass

    def apply_hardware(self, candidate: HardwareProfile, *, path=None, manual=False):
        """Prepare privately, then publish all consumers under an RT enable interlock."""
        with self._assembly_lock:
            teach_state = str(self.teach.status_dict().get("state") or "idle")
            teleop_active = bool(getattr(self.teleop_hw, "active_device", None))
            imp_active = bool(self.get_cartesian_impedance_status().get("active"))
            piv_active = bool(self.get_tcp_pivot_status().get("active"))
            if (self.engine.snapshot()["status"] in ("running", "paused") or self.recorder.is_recording
                    or self.palm_v14.is_active or self.twin_v15.is_active or self.belief.held_object
                    or teach_state != "idle" or teleop_active or imp_active or piv_active
                    or self._vision_grasp_state["stage"] in {"detecting", "teaching_pose", "moving_observe", "planning", "executing"}
                    or self._handeye_session.get("drag_active") or self._handeye_session.get("auto_running")):
                raise HTTPException(409, "请先结束任务、示教、阻抗/定点环绕、标定、遥操作和录制，释放工件后再更换装配")
            if getattr(self, "eskf_session", None) is not None:
                try:
                    self.eskf_session.stop()
                except Exception:
                    pass
            previous = self.profile.model_copy(deep=True)
            prev_path = self.profile_path
            prepared = False
            installed = False
            stage = "实时服务互锁"
            try:
                self.bridge.assembly_update("begin")
                prepared = True
                if path is None and self.persist_profile_changes and prev_path.parent in (get_hub_root() / "configs/profiles", workbench.personal()):
                    # Named factory presets remain available after editing one of them.
                    candidate.profile_id = "b601_rs_workstation"
                    candidate.description = "B601-RS · 当前工作站（可更换夹爪和腕部相机）"
                    path = get_hub_root() / "configs/profiles/b601_rs_workstation.yaml"
                stage = "生成与校验模型"
                candidate = HardwareProfile.model_validate(candidate.model_dump())
                built = build_and_sync_profile(candidate, save_snapshot=False)
                conflicts = workbench.collisions(built, candidate)
                if conflicts:
                    raise ValueError("CAD 干涉 " + "、".join(conflicts))
                old_hash = previous.primary_robot().assets.compiled_hash
                if self.persist_profile_changes and old_hash and old_hash != built.assembled.assembly_hash:
                    # Record the outgoing model and manual tuning without touching latest.yaml.
                    key = hashlib.sha256(old_hash.encode()).hexdigest() if not re.fullmatch("[a-f0-9]{12}", old_hash) else old_hash
                    save_profile_snapshot(previous, snapshot_dir=get_assets_root()/"calibrations"/"assemblies"/key,
                                          tag="before_change")
                stage = "加载实时模型"
                installed = True  # A lost IPC acknowledgement still requires rollback.
                self.bridge.assembly_update("install", candidate)
                stage = "应用传感器及装配配置"
                self._publish_hardware(candidate, manual=manual)
                stage = "保存工作站配置"
                self.profile_path = path or prev_path
                self.bridge.profile_path = self.profile_path
                if self.persist_profile_changes and not self.persist_profile():
                    raise RuntimeError("硬件配置写入失败")
                if (previous.assembly != candidate.assembly or previous.cameras != candidate.cameras
                        or previous.primary_robot().assets.compiled_hash != built.assembled.assembly_hash):
                    self._gripper_calib_draft = {"closed_deg": None, "open_deg": None}
                    self.companion.clear_calib_samples()
                    with self._handeye_lock:
                        self._handeye_session.update(active=False, stage="idle", auto_progress=None, last_result=None,
                            live_detection=None, camera_model="", camera_serial="")
                    with self._vision_grasp_lock:
                        self._vision_grasp_state.update(active=False, stage="idle", at_observe_pose=False)
            except Exception as exc:
                detail = f"{stage}失败。{exc}"
                log_hub_event("urdf", "assembly_failed", level="WARNING", summary=detail,
                              data={"stage": stage, "camera": candidate.assembly.camera_model,
                                    "mount": candidate.assembly.wrist_mount,
                                    "gripper": candidate.assembly.end_effector})
                if installed:
                    self.profile_path = self.bridge.profile_path = prev_path
                    try:
                        self.bridge.assembly_update("install", previous)
                        self._publish_hardware(previous)
                    except Exception as rollback:
                        prepared = False  # Keep motor enable blocked on uncertain state.
                        problem = f"{detail}。回滚失败，已禁止使能，请重启检查。{rollback}"
                        log_hub_event("urdf", "assembly_rollback_failed", level="ERROR", summary=problem)
                        raise HTTPException(503, problem) from exc
                    detail += "。已恢复原装配"
                    log_hub_event("urdf", "assembly_rolled_back", level="INFO", summary=detail)
                raise HTTPException(400 if isinstance(exc, (KeyError, ValueError, FileNotFoundError)) else 409,
                                    detail) from exc
            finally:
                if prepared:
                    self.bridge.assembly_update("finish")
            # Only a committed installation may update the latest profile snapshot.
            try:
                snap = save_profile_snapshot(self.profile, tag=f"urdf_{built.assembled.assembly_hash}")
            except OSError as exc:
                log_hub_event("urdf", "snapshot_failed", level="WARNING", summary=str(exc))
                return built
            return replace(built, profile_snapshot_path=snap)

    def persist_profile(self) -> bool:
        """Persist updated assembly & calibration freshness back to the active profile YAML when enabled."""
        if not self.persist_profile_changes:
            return False
        try:
            import yaml

            payload = self.profile.model_dump(mode="json")
            # Never persist hardcoded /dev/video* nodes; external UVC front/side always await manual selection after reboot
            for cam in payload.get("cameras", []) or []:
                if isinstance(cam, dict):
                    cam["device"] = ""
                    if cam.get("mount_slot") in ("front", "side") and cam.get("driver") == "uvc":
                        cam["usb_port"] = ""
                        cam["manual_bind_on_startup"] = True
            target = self.profile_path
            if target.parent == workbench.personal() or (
                target.parent == get_hub_root() / "configs/profiles" and target.stem != "b601_rs_workstation"
            ):
                target = get_hub_root() / "configs/profiles/b601_rs_workstation.yaml"
                payload["profile_id"] = target.stem
                payload["description"] = "当前工作站"
            tmp = target.with_suffix(".yaml.tmp")
            tmp.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
            tmp.replace(target)
            with self._gravity_test_lock:
                self._gravity_test_saved_scale = [
                    round(float(x), 4) for x in self.profile.primary_robot().mit_v15.gravity_ff_scale[:6]
                ]
            return True
        except Exception:
            return False

    def get_cameras_runtime_summary(self, *, refresh_usb: bool = False) -> list[dict[str, Any]]:
        active_ids = set(self.bridge.active_camera_ids())
        hw_map = self.bridge.get_camera_hardware_info() if hasattr(self.bridge, "get_camera_hardware_info") else {}
        is_mock_global = bool(getattr(self.bridge, "mock_sensors", False))

        detected: list[DetectedUsbCamera] = []
        if refresh_usb and not is_mock_global:
            try:
                detected = scan_usb_cameras(probe_v4l2_caps=False)
            except Exception:
                detected = []
        by_serial = {c.serial: c for c in detected if c.serial}
        by_device = {c.device: c for c in detected if c.device}
        by_port = {c.usb_port: c for c in detected if c.usb_port}

        out: list[dict[str, Any]] = []
        for c in self.profile.cameras:
            hw = hw_map.get(c.cam_id) or {}
            matched_usb = None
            if detected:
                if c.serial and c.serial in by_serial:
                    matched_usb = by_serial[c.serial]
                elif c.device and c.device in by_device:
                    matched_usb = by_device[c.device]
                elif c.usb_port and c.usb_port in by_port:
                    matched_usb = by_port[c.usb_port]
                elif c.mount_slot == "wrist" and c.driver.startswith("orbbec"):
                    matched_usb = next((d for d in detected if d.has_depth and d.vendor_id == "2bc5"), None)

            is_mock = bool(is_mock_global or hw.get("is_mock") or c.driver == "mock")
            if "has_depth" in hw:
                has_depth = bool(hw["has_depth"])
            elif matched_usb is not None:
                has_depth = bool(matched_usb.has_depth)
            else:
                has_depth = bool(
                    c.driver in ("orbbec_gemini305", "orbbec_gemini2", "orbbec_gemini336", "mock_rgbd", "realsense_d435i", "realsense_d405")
                    or (c.driver == "mock" and c.mount_slot == "wrist")
                )

            if is_mock:
                model_name = "模拟深度相机 (Mock RGB-D)" if has_depth else "模拟彩色相机 (Mock RGB)"
                resolved_driver = "mock"
            else:
                hw_model = str(hw.get("detected_model") or "").strip()
                usb_model = str(matched_usb.product_name).strip() if matched_usb else ""
                cfg_model = str(c.product_name or "").strip()
                if hw_model:
                    model_name = hw_model
                elif usb_model:
                    model_name = usb_model
                elif cfg_model.lower() in ("orbbec(r) gemini(tm)", "orbbec gemini", "gemini", "orbbec"):
                    model_name = "Orbbec RGB-D"
                elif cfg_model:
                    model_name = cfg_model
                elif c.driver.startswith("orbbec"):
                    model_name, _ = resolve_orbbec_model("2bc5", "", c.driver)
                else:
                    model_name = "USB UVC Camera"
                resolved_driver = (
                    str(hw.get("detected_driver") or "").strip()
                    or (matched_usb.recommended_driver if matched_usb else "")
                    or c.driver
                )

            awaiting_selection = bool(
                not is_mock_global
                and c.mount_slot in ("front", "side")
                and c.driver == "uvc"
                and c.cam_id not in active_ids
                and c.mount_slot not in self._session_bound_slots
            )

            out.append(
                {
                    "cam_id": c.cam_id,
                    "role": c.role,
                    "mount_slot": c.mount_slot,
                    "driver": resolved_driver,
                    "configured_driver": c.driver,
                    "product_name": model_name,
                    "detected_model": model_name,
                    "has_depth": has_depth,
                    "active": c.cam_id in active_ids,
                    "required": c.required,
                    "warming": c.cam_id in getattr(self.bridge.sensor_daemon, "camera_starting", ())
                               or c.cam_id in getattr(self.bridge.sensor_daemon, "camera_warming", ()),
                    "camera_error": getattr(self.bridge.sensor_daemon, "camera_errors", {}).get(c.cam_id, ""),
                    "is_mock": is_mock,
                    "awaiting_selection": awaiting_selection,
                    "width": int(c.width),
                    "height": int(c.height),
                    "fps": int(c.fps),
                    "serial": str(hw.get("serial") or (matched_usb.serial if matched_usb else "") or c.serial),
                    "usb_port": str(hw.get("usb_port") or (matched_usb.usb_port if matched_usb else "") or c.usb_port),
                    "device": str(hw.get("device") or (matched_usb.device if matched_usb else "") or c.device),
                    "vendor_id": str(hw.get("vendor_id") or (matched_usb.vendor_id if matched_usb else "")),
                    "product_id": str(hw.get("product_id") or (matched_usb.product_id if matched_usb else "")),
                }
            )
        return out

    # ── Conversational & UI Calibration Helpers (HOME / Gripper / Hand-Eye) ──
    def get_home_calib_status(self) -> dict[str, Any]:
        robot = self.profile.primary_robot()
        js = self.bridge.read_joint_state() or self.belief.joint_state
        sf = self.bridge.get_safety_status()
        home_rad = [round(float(x), 5) for x in (robot.home_joints_rad or [0.0, 0.35, 0.37, 0.0, 0.0, 0.0])[:6]]
        cur_rad = [round(float(x), 5) for x in js.q_act_rad[:6]]
        return {
            "ok": True,
            "home_joints_rad": home_rad,
            "home_joints_deg": [round(float(np.degrees(x)), 2) for x in home_rad],
            "current_q_rad": cur_rad,
            "current_q_deg": [round(float(np.degrees(x)), 2) for x in cur_rad],
            "free_teach_active": bool(self.teach.status_dict().get("active") or sf.active_mode == ControlMode.FREE_TEACH),
            "motors_enabled": bool(sf.motors_enabled),
            "estop_latched": bool(sf.estop_latched or sf.m6_fault_latched),
            "profile_path": str(self.profile_path),
        }

    def save_home_pose(self, q_rad: list[float] | None = None) -> dict[str, Any]:
        if q_rad is None:
            js = self.bridge.read_joint_state() or self.belief.joint_state
            raw_q = list(js.q_act_rad[:6])
        else:
            raw_q = [float(x) for x in q_rad]
        if len(raw_q) != 6 or not all(np.isfinite(raw_q)):
            raise ValueError("HOME 姿态必须包含 6 个有限关节角 (rad)")
        if any(abs(v) > 3.2 for v in raw_q):
            raise ValueError("关节角超出合法物理边界 [-3.2, 3.2] rad，请检查机械臂零位")
        saved = [round(float(v), 5) for v in raw_q]
        robot = self.profile.primary_robot()
        robot.home_joints_rad = saved
        snap_path = save_profile_snapshot(self.profile, tag="home_pose")
        persisted = self.persist_profile()
        self.palm_v14.refresh_profile_config()
        if hasattr(self.twin_v15, "refresh_profile_config"):
            self.twin_v15.refresh_profile_config()
        self.twin_v15.refresh_home_pose()
        log_hub_event(
            "calibration",
            "home_pose_saved",
            level="INFO",
            summary=f"Saved HOME joints (deg): {[round(float(np.degrees(x)), 1) for x in saved]}",
            data={"home_joints_rad": saved, "profile_persisted": persisted},
        )
        return {
            **self.get_home_calib_status(),
            "ok": True,
            "snapshot_path": str(snap_path),
            "profile_persisted": persisted,
        }

    def move_to_saved_home(self, speed_deg_s: float = 25.0) -> dict[str, Any]:
        sf = self.bridge.get_safety_status()
        if sf.estop_latched or sf.m6_fault_latched:
            raise ValueError("急停或 M6 安全监督已锁存，请先解除急停后再测试移动到 HOME")
        if self.bridge.backend_name == "real" and not sf.motors_enabled:
            raise ValueError("实机 48V 电机未使能，请先使能后再执行移动到 HOME")
        teach_status = self.teach.status_dict()
        if teach_status["legacy_mode"]:
            self.teach.stop_and_save()
        elif teach_status["state"] != "idle":
            raise ValueError("请先结束交互式示教或回放")
        elif sf.active_mode == ControlMode.FREE_TEACH:
            self.bridge.set_free_teach(False)
        robot = self.profile.primary_robot()
        home_q = [float(x) for x in (robot.home_joints_rad or [0.0, 0.35, 0.37, 0.0, 0.0, 0.0])[:6]]
        js = self.bridge.read_joint_state() or self.belief.joint_state
        max_spd = float(np.clip(np.radians(float(speed_deg_s)), 0.15, 0.55))
        res = self.bridge.stream_joint_trajectory(
            [home_q],
            gripper_deg=float(js.gripper_deg),
            holder="calib_home_move",
            mode=ControlMode.TRAJ_TRACK,
            max_speed_rad_s=max_spd,
            dt_s=0.02,
            wait_for_arrival=True,
            wait_in_mock=True,
        )
        return {**self.get_home_calib_status(), "ok": bool(res.get("ok", True)), "motion": res}

    def get_gripper_calib_status(self) -> dict[str, Any]:
        robot = self.profile.primary_robot()
        js = self.bridge.read_joint_state() or self.belief.joint_state
        tac = self.bridge.read_tactile() or self.belief.tactile
        sf = self.bridge.get_safety_status()
        return {
            "ok": True,
            "closed_deg": round(float(robot.end_effector.closed_deg), 2),
            "open_deg": round(float(robot.end_effector.open_deg), 2),
            "draft_closed_deg": (
                round(float(self._gripper_calib_draft["closed_deg"]), 2)
                if self._gripper_calib_draft.get("closed_deg") is not None
                else None
            ),
            "draft_open_deg": (
                round(float(self._gripper_calib_draft["open_deg"]), 2)
                if self._gripper_calib_draft.get("open_deg") is not None
                else None
            ),
            "current_gripper_deg": round(float(js.gripper_deg), 2),
            "total_force_adc": round(float(tac.total_force_adc), 1),
            "free_teach_active": bool(self.teach.status_dict().get("active") or sf.active_mode == ControlMode.FREE_TEACH),
            "gripper_stale": bool(robot.calibration_status.gripper_stale),
            "motors_enabled": bool(sf.motors_enabled),
            "estop_latched": bool(sf.estop_latched or sf.m6_fault_latched),
        }

    def jog_gripper(self, *, delta_deg: float | None = None, target_deg: float | None = None) -> dict[str, Any]:
        sf = self.bridge.get_safety_status()
        if sf.estop_latched or sf.m6_fault_latched:
            raise ValueError("急停或 M6 安全监督已锁存，请先解除急停")
        if self.bridge.backend_name == "real" and not sf.motors_enabled:
            raise ValueError("实机 48V 电机未使能，请先使能后再点动夹爪")
        if delta_deg is None and target_deg is None:
            raise ValueError("请提供 delta_deg 或 target_deg")
        teach_status = self.teach.status_dict()
        if teach_status["legacy_mode"]:
            self.teach.stop_and_save()
        elif teach_status["state"] != "idle":
            raise ValueError("请先结束交互式示教或回放")
        elif sf.active_mode == ControlMode.FREE_TEACH:
            self.bridge.set_free_teach(False)
        js = self.bridge.read_joint_state()
        if self.bridge.backend_name == "real":
            if (js is None or not 0 <= time.monotonic_ns() - js.monotonic_ns <= 150_000_000
                    or not sf.can_feedback_fresh or sf.can_error or not js.motors_enabled
                    or not np.isfinite([*js.q_act_rad, js.gripper_deg]).all()):
                raise RuntimeError("夹爪点动需要新鲜、有效的七轴反馈")
            try:
                guard = self.bridge.get_tactile_guard_status()
            except (OSError, ValueError) as exc:
                raise RuntimeError("无法核实夹持状态，请检查实时服务") from exc
            if not guard.get("ok"):
                raise RuntimeError("无法核实夹持状态，请检查实时服务")
            if self.belief.held_object or guard.get("session_id") or guard.get("v13_held"):
                raise RuntimeError("请先安全释放持物，再标定夹爪行程")
        js = js or self.belief.joint_state
        cur_g = float(js.gripper_deg)
        if target_deg is not None:
            tgt = float(np.clip(float(target_deg), 0.0, 320.0))
        else:
            step = float(np.clip(float(delta_deg or 0.0), -60.0, 60.0))
            tgt = float(np.clip(cur_g + step, 0.0, 320.0))
        is_closing = tgt < cur_g - 0.1
        is_v13_real = (
            self.bridge.backend_name == "real"
            and self.profile.assembly.end_effector == "tactile_gripper_v13"
        )
        if is_closing and is_v13_real:
            from rebot_contracts import v13 as _v13

            tac_chk = self.bridge.read_tactile() or self.belief.tactile
            if not _v13.ready(tac_chk):
                raise ValueError("SEN0705 双指触觉未通过核验或离线，L0 安全门禁禁止盲闭，请先完成触觉归零与双指核验")
        ee = self.profile.primary_robot().end_effector
        if self.bridge.backend_name != "real" and (tgt < ee.closed_deg or tgt > ee.open_deg):
            self.bridge.set_gripper_range(min(float(ee.closed_deg), tgt), max(float(ee.open_deg), tgt))
        q_cur = [float(x) for x in js.q_act_rad[:6]]
        steps = max(2, int(np.ceil(abs(tgt - cur_g) / 10.0)))
        if self.bridge.backend_name == "mock":
            # Allow the rate-limited mock actuator to settle, just like the real readback.
            steps += 8
        res = self.bridge.stream_joint_trajectory(
            [q_cur] * steps,
            gripper_deg=tgt,
            holder="calib_gripper_jog",
            mode=ControlMode.TRAJ_TRACK,
            max_speed_rad_s=0.35,
            tactile_guard_enabled=is_closing,
            tactile_force_tier="L4_standard" if is_closing else "",
            dt_s=0.02,
            wait_for_arrival=True,
            wait_in_mock=True,
            require_arrival=False,
        )
        if not res.get("ok"):
            raise RuntimeError(res.get("error") or "夹爪点动中止，请检查反馈和控制权")
        status_after = self.get_gripper_calib_status()
        after_g = float(status_after["current_gripper_deg"])
        if not np.isfinite(after_g) or status_after["estop_latched"]:
            raise RuntimeError("点动后反馈异常或安全保护已触发")
        arrived = bool(res.get("arrived") and abs(after_g - tgt) <= 1.0)
        contact_stopped = False
        open_stop_hit = False
        if is_closing and is_v13_real and not arrived:
            pad = self.bridge.read_tactile()
            contact_stopped = bool(_v13.ready(pad) and not pad.slip_detected
                                   and pad.total_force_adc >= _v13.LEVELS["L4_standard"]["touch"])
        if not is_closing and not arrived and self.bridge.backend_name == "real":
            js_after = self.bridge.read_joint_state()
            if js_after is not None:
                torq_nm = float(getattr(js_after, "gripper_torque_nm", 0.0) or 0.0)
                vel_rad_s = float(getattr(js_after, "gripper_vel_rad_s", 0.0) or 0.0)
                open_stop_hit = bool(
                    (math.isfinite(torq_nm) and abs(torq_nm) >= 1.2)
                    or (after_g >= cur_g + 1.0 and abs(vel_rad_s) < 0.08)
                )
        if not arrived and not contact_stopped and not open_stop_hit:
            raise RuntimeError(f"夹爪未确认到位，目标 {tgt:.1f}°，实测 {after_g:.1f}°，请检查电机反馈和触觉保护")
        if contact_stopped:
            note = f"检测到接触，已停止收紧，实测 {after_g:.1f}°，请核实指尖和限位"
        elif open_stop_hit:
            note = f"检测到机械张开限位（力矩保护已停止），当前实测 {after_g:.1f}°，可直接点击「记录张开位」"
        else:
            note = f"已到位 {after_g:.1f}°"
        return {
            **status_after,
            "ok": bool(res.get("ok", True)),
            "target_deg": round(tgt, 2),
            "arrived": arrived,
            "contact_stopped": contact_stopped,
            "mechanical_stop": open_stop_hit,
            "note": note,
        }

    def mark_gripper_limit(self, which: Literal["closed", "open"], angle_deg: float | None = None) -> dict[str, Any]:
        js = self.bridge.read_joint_state() or self.belief.joint_state
        val = float(angle_deg) if angle_deg is not None else float(js.gripper_deg)
        if not np.isfinite(val):
            raise ValueError(f"夹爪角度 {val} 无效")
        # Tolerate minor encoder negative zero-drift (e.g. -0.3° .. -5.0°) at mechanical closed stop
        if -5.0 <= val < 0.0:
            val = 0.0
        if not (0.0 <= val <= 320.0):
            raise ValueError(f"夹爪角度 {val} 超出合法范围 [0.0, 320.0]°")
        self._gripper_calib_draft[f"{which}_deg"] = round(val, 2)
        return self.get_gripper_calib_status()

    def _check_real_right_wall_ready(self) -> tuple[bool, str]:
        return True, ""

    def save_gripper_range(
        self,
        *,
        closed_deg: float | None = None,
        open_deg: float | None = None,
        confirm_current: bool = False,
    ) -> dict[str, Any]:
        robot = self.profile.primary_robot()
        old_c = round(float(robot.end_effector.closed_deg), 2)
        old_o = round(float(robot.end_effector.open_deg), 2)
        if confirm_current:
            c_val, o_val = old_c, old_o
        else:
            c_val = (
                float(closed_deg)
                if closed_deg is not None
                else (
                    float(self._gripper_calib_draft["closed_deg"])
                    if self._gripper_calib_draft.get("closed_deg") is not None
                    else float(robot.end_effector.closed_deg)
                )
            )
            o_val = (
                float(open_deg)
                if open_deg is not None
                else (
                    float(self._gripper_calib_draft["open_deg"])
                    if self._gripper_calib_draft.get("open_deg") is not None
                    else float(robot.end_effector.open_deg)
                )
            )
        if not (np.isfinite(c_val) and np.isfinite(o_val)):
            raise ValueError("夹爪闭/开角度必须为有效数字")
        if not (0.0 <= c_val < o_val <= 320.0) or (o_val - c_val) < 10.0:
            raise ValueError(
                f"夹爪行程无效：闭合角={c_val:.1f}°, 张开角={o_val:.1f}°（必须满足 0 <= 闭合 < 张开 <= 320° 且行程 >= 10°）"
            )
        new_c = round(c_val, 2)
        new_o = round(o_val, 2)
        changed = abs(new_c - old_c) > 1e-4 or abs(new_o - old_o) > 1e-4

        # Sync L0 RT daemon FIRST so a rejected RPC never mutates profile/YAML or causes split-brain.
        try:
            rt_sync = self.bridge.set_gripper_range(new_c, new_o)
        except Exception as exc:
            rt_sync = {"ok": False, "error": str(exc)}
        if not (isinstance(rt_sync, dict) and rt_sync.get("ok")):
            rt_err = str((rt_sync or {}).get("error") or "RT 同步夹爪行程失败")
            raise RuntimeError(rt_err)

        robot.end_effector.closed_deg = new_c
        robot.end_effector.open_deg = new_o
        robot.calibration_status.gripper_stale = False
        self.palm_v14.refresh_profile_config()
        if hasattr(self.twin_v15, "refresh_profile_config"):
            self.twin_v15.refresh_profile_config()
        snap_path = save_profile_snapshot(self.profile, tag="gripper_range")
        persisted = self.persist_profile()
        self._gripper_calib_draft = {"closed_deg": None, "open_deg": None}
        self.belief.update_safety(self.bridge.get_safety_status())
        rw_ok, rw_reason = True, ""
        log_hub_event(
            "calibration",
            "gripper_range_saved",
            level="INFO",
            summary=f"Saved gripper range [{robot.end_effector.closed_deg:.1f}°, {robot.end_effector.open_deg:.1f}°] (changed={changed})",
            data={
                "closed_deg": robot.end_effector.closed_deg,
                "open_deg": robot.end_effector.open_deg,
                "changed": changed,
                "confirm_current": bool(confirm_current),
                "right_wall_verified": rw_ok,
                "right_wall_reason": rw_reason,
                "rt_sync": rt_sync,
                "profile_persisted": persisted,
            },
        )
        return {
            **self.get_gripper_calib_status(),
            "ok": True,
            "changed": changed,
            "right_wall_verified": rw_ok,
            "right_wall_reason": rw_reason,
            "rt_sync": rt_sync,
            "snapshot_path": str(snap_path),
            "profile_persisted": persisted,
            "calibration_status": robot.calibration_status.model_dump(mode="json"),
        }

    def _resolve_camera_meta(self, cam_id: str) -> tuple[str, str]:
        cfg = next((c for c in self.profile.cameras if c.cam_id == cam_id), None)
        if cfg is None:
            return "", ""
        return str(cfg.product_name or ""), str(cfg.serial or "")

    def _on_handeye_live_detection(self, cam_id: str, det: dict[str, Any] | None) -> None:
        with self._handeye_lock:
            if self._handeye_session.get("cam_id") != cam_id and not self._handeye_session.get("active"):
                return
            if det and det.get("detected"):
                xyz = det.get("marker_cam_xyz") or [0.0, 0.0, 0.0]
                sharp = float(det.get("sharpness", 0.0))
                hint = "姿态清晰，可直接采帧" if sharp >= 35.0 else "轻微模糊，请稳住后再采"
                self._handeye_session["live_detection"] = {
                    "detected": True,
                    "marker_id": int(det.get("marker_id", 0)),
                    "marker_cam_xyz": xyz,
                    "distance_m": round(float(xyz[2]) if len(xyz) >= 3 else 0.0, 4),
                    "depth_refined": bool(det.get("depth_refined", False)),
                    "sharpness": round(sharp, 1),
                    "area_ratio": float(det.get("area_ratio", 0.0)),
                    "reproj_err_px": float(det.get("reproj_err_px", 0.0)),
                    "hint": hint,
                    "updated_ts": round(time.time(), 3),
                }
            else:
                self._handeye_session["live_detection"] = {
                    "detected": False,
                    "marker_id": None,
                    "marker_cam_xyz": None,
                    "distance_m": None,
                    "depth_refined": False,
                    "sharpness": 0.0,
                    "area_ratio": 0.0,
                    "reproj_err_px": 0.0,
                    "hint": "未检出 ArUco 标定板，请确保 4x4 标定板完整入镜且无反光",
                    "updated_ts": round(time.time(), 3),
                }

    def _on_auto_handeye_progress(self, payload: dict[str, Any]) -> None:
        with self._handeye_lock:
            prog = dict(payload)
            if prog.get("status") == "running" and prog.get("current") == 0 and self.bridge.backend_name == "real":
                self.companion.clear_calib_samples(mode=prog["mode"], cam_id=prog["cam_id"])
            self._handeye_session["auto_running"] = bool(prog.get("active", False))
            self._handeye_session["auto_progress"] = prog

    def _on_auto_handeye_sample(self, payload: dict[str, Any]) -> None:
        self.companion.capture_calib_sample(
            label=str(payload.get("label") or "auto_pose"),
            cam_id=str(payload.get("cam_id") or "wrist_rgbd"),
            mode=str(payload.get("mode") or "eye_in_hand"),
            marker_info=payload.get("marker_info"),
            source="auto",
            q_act_rad=payload.get("q_act_rad"),
            tcp_pos_m=payload.get("tcp_pos_m"),
            tcp_quat_wxyz=payload.get("tcp_quat_wxyz"),
        )

    def _on_auto_handeye_result(self, payload: dict[str, Any]) -> None:
        with self._handeye_lock:
            self._handeye_session["auto_running"] = False
            self._handeye_session["last_result"] = dict(payload)

    def get_handeye_overlay_config(self, cam_id: str) -> dict[str, Any] | None:
        with self._handeye_lock:
            if not self._handeye_session.get("active"):
                return None
            if self._handeye_session.get("cam_id") != cam_id:
                return None
            sess = dict(self._handeye_session)
        comp = self.companion.snapshot()
        sample_cnt = int((comp.get("calib_sample_counts_by_cam") or {}).get(cam_id, 0))
        valid_cnt = int((comp.get("aruco_detected_counts_by_cam") or {}).get(cam_id, 0))
        return {
            "active": True,
            "cam_id": cam_id,
            "mode": sess["mode"],
            "intrinsics": camera_intrinsics(next((c for c in self.profile.cameras if c.cam_id == cam_id), None)),
            "marker_size_m": sess["marker_size_m"],
            "aruco_dict": sess["aruco_dict"],
            "workflow_mode": sess["workflow_mode"],
            "auto_progress": sess.get("auto_progress"),
            "sample_count": sample_cnt,
            "valid_count": valid_cnt,
            "on_detection": self._on_handeye_live_detection,
        }

    def get_handeye_session(self) -> dict[str, Any]:
        sf = self.bridge.get_safety_status()
        l0_ft_active = bool(
            sf.active_mode == ControlMode.FREE_TEACH
            and not sf.estop_latched
            and not sf.m6_fault_latched
            and (self.bridge.backend_name != "real" or sf.motors_enabled)
        )
        guard_reason = str(getattr(sf, "free_teach_guard_reason", "") or "")
        with self._gravity_test_lock:
            if self._gravity_test_active and not l0_ft_active:
                self._gravity_test_active = False
                self._gravity_test_anchor_q_rad = None
            grav_active = bool(self._gravity_test_active)
        with self._handeye_lock:
            if self._handeye_session.get("drag_active") and not (l0_ft_active and grav_active):
                self._handeye_session["drag_active"] = False
            sess = dict(self._handeye_session)
            cam_id = str(sess.get("cam_id") or "wrist_rgbd")
            mode = str(sess.get("mode") or "eye_in_hand")
            cmodel, cserial = self._resolve_camera_meta(cam_id)
            if cmodel:
                sess["camera_model"] = cmodel
            if cserial:
                sess["camera_serial"] = cserial
            sess["drag_active"] = bool(l0_ft_active and grav_active and sess.get("drag_active"))
        prof_grav_stale = bool(self.profile.primary_robot().calibration_status.gravity_stale)
        sf_grav_stale = bool(getattr(sf, "gravity_stale", prof_grav_stale))
        sess["gravity_stale"] = bool(sf_grav_stale or prof_grav_stale) if self.bridge.backend_name == "real" else sf_grav_stale
        cam_cfg = next((c for c in self.profile.cameras if c.cam_id == cam_id and c.role == mode), None)
        anchor = self.bridge.handeye_anchor
        sess["anchor_recorded"] = bool(anchor and anchor["expires"] > time.monotonic()
            and anchor["key"][:2] == (mode, cam_id))
        sess["anchor_previewed"] = bool(sess["anchor_recorded"] and anchor.get("preview"))
        sess["intrinsics_ready"] = bool(cam_cfg and (cam_cfg.driver != "uvc" or camera_intrinsics(cam_cfg)))
        sess["assembly_bound"] = bool(cam_cfg is not None and bound_handeye(self.profile, cam_cfg) is not None)
        sess["guard_reason"] = guard_reason
        sess["guard_message"] = _format_free_teach_guard_message(guard_reason)
        comp = self.companion.snapshot()
        all_samples = [
            s
            for s in (comp.get("calib_samples") or [])
            if s.get("cam_id") == cam_id and s.get("mode", "eye_in_hand") == mode
        ]
        sess["samples"] = all_samples
        sess["sample_count"] = len(all_samples)
        sess["valid_count"] = sum(1 for s in all_samples if s.get("marker_detected"))
        sess["saved_shared"] = load_shared_handeye(mode=mode, cam_id=cam_id)
        sess["handeye_calibrations"] = load_saved_handeye_summary()
        return sess

    def update_handeye_session(
        self,
        *,
        active: bool | None = None,
        stage: str | None = None,
        mode: Literal["eye_in_hand", "eye_to_hand"] | None = None,
        cam_id: str | None = None,
        workflow_mode: Literal["manual", "auto"] | None = None,
        marker_size_m: float | None = None,
        aruco_dict: str | None = None,
    ) -> dict[str, Any]:
        with self._handeye_lock:
            if (active is False or any(val is not None and self._handeye_session.get(key) != val
                 for key, val in (("mode",mode),("cam_id",cam_id),("marker_size_m",marker_size_m),
                                  ("aruco_dict",aruco_dict),("workflow_mode",workflow_mode)))):
                self.bridge.handeye_anchor = None
            if active is not None:
                self._handeye_session["active"] = bool(active)
                if not active:
                    self._handeye_session["stage"] = "idle"
            if stage is not None:
                self._handeye_session["stage"] = str(stage)
            if mode is not None:
                self._handeye_session["mode"] = "eye_to_hand" if mode == "eye_to_hand" else "eye_in_hand"
                if cam_id is None:
                    cur_cam = str(self._handeye_session.get("cam_id") or "")
                    if self._handeye_session["mode"] == "eye_to_hand" and cur_cam == "wrist_rgbd":
                        self._handeye_session["cam_id"] = "front_rgb"
                    elif self._handeye_session["mode"] == "eye_in_hand" and cur_cam in ("front_rgb", "side_rgb"):
                        self._handeye_session["cam_id"] = "wrist_rgbd"
            if cam_id is not None and cam_id.strip():
                self._handeye_session["cam_id"] = cam_id.strip()
            if workflow_mode is not None:
                self._handeye_session["workflow_mode"] = "auto" if workflow_mode == "auto" else "manual"
            if marker_size_m is not None and float(marker_size_m) > 0.005:
                self._handeye_session["marker_size_m"] = float(marker_size_m)
            if aruco_dict is not None and aruco_dict.strip():
                self._handeye_session["aruco_dict"] = aruco_dict.strip()
            cmodel, cserial = self._resolve_camera_meta(str(self._handeye_session["cam_id"]))
            self._handeye_session["camera_model"] = cmodel
            self._handeye_session["camera_serial"] = cserial
        return self.get_handeye_session()

    def enter_handeye_drag(self) -> dict[str, Any]:
        if self.bridge.backend_name == "real":
            sf = self.bridge.get_safety_status()
            if bool(getattr(sf, "gravity_stale", False)) or bool(
                self.profile.primary_robot().calibration_status.gravity_stale
            ):
                raise ValueError(
                    "当前装配重力补偿待复核（gravity_stale=True），L0 禁止进入自由拖动。"
                    "请先完成受保护的重力补偿验证，或先失能电机并在人工托举下摆姿后直接点击「采集样本」完成手动手眼标定。"
                )
        session = self.get_handeye_session()
        if session.get("auto_running"):
            raise ValueError("请先停止自动标定")
        if self.bridge.backend_name == "real" and session["workflow_mode"] == "auto":
            physical_camera(self.profile,session["cam_id"],session["mode"])
        self.enter_gravity_comp_test()
        with self._handeye_lock:
            self._handeye_session["active"] = True
            self._handeye_session["stage"] = "calibrate"
            self.bridge.handeye_anchor = None
            self._handeye_session["drag_active"] = True
        return self.get_handeye_session()

    def record_handeye_anchor(self):
        session = self.get_handeye_session()
        if not session["drag_active"] or session.get("auto_running"):
            raise ValueError("先开启自由拖动并将标记放在画面中心")
        mode, cid = session["mode"], session["cam_id"]
        cam, intr = physical_camera(self.profile, cid, mode)
        size, dictionary = session["marker_size_m"], session["aruco_dict"]
        self.exit_handeye_drag()
        deadline = time.monotonic() + 3
        message = "未收到当前相机画面"
        first = None
        while time.monotonic() < deadline:
            time.sleep(.05)
            frm = self.bridge.read_camera(cid, max_age_s=.2)
            if frm is None:
                continue
            st = self.bridge.read_joint_state()
            det = detect_aruco_marker_pose(*frm, marker_size_m=size, dict_name=dictionary, intrinsics=intr)
            try:
                check_capture(det, st, frm[2])
            except ValueError as exc:
                message, first = str(exc), None
                continue
            if (not first or first[2] != det["marker_id"] or
                np.max(np.abs(np.subtract(first[1], st.q_act_rad))) > .005):
                first = (frm[2].monotonic_ns, st.q_act_rad, det["marker_id"])
                continue
            if frm[2].monotonic_ns - first[0] >= 250_000_000:
                self.bridge.handeye_anchor = dict(key=(mode,cid,size,dictionary,cam.serial,intr),
                    marker_id=det["marker_id"], q=list(st.q_act_rad), grip=st.gripper_deg,
                    expires=time.monotonic()+300, preview=None, id=uuid.uuid4().hex)
                return self.get_handeye_session()
        raise ValueError(message + "。已结束拖动，请重新开启并记录初始位置")

    def exit_handeye_drag(self) -> dict[str, Any]:
        self.exit_gravity_comp_test()
        with self._handeye_lock:
            self._handeye_session["drag_active"] = False
        return self.get_handeye_session()

    def delete_handeye_sample(
        self,
        sample_idx: int,
        *,
        mode: str | None = None,
        cam_id: str | None = None,
    ) -> dict[str, Any]:
        removed = self.companion.delete_calib_sample(sample_idx, mode=mode, cam_id=cam_id)
        sess = self.get_handeye_session()
        sess["removed"] = removed
        return sess

    def start_auto_handeye(self, req: HandEyeAutoStartRequest) -> dict[str, Any]:
        is_dry = req.execution_mode == ExecutionMode.REAL_DRY_RUN
        if self.bridge.backend_name == "real" and not is_dry:
            if req.execution_mode not in (ExecutionMode.REAL_STEP, ExecutionMode.REAL_AUTO):
                raise ValueError("真机标定需明确选择实机执行模式")
            safety = self.bridge.get_safety_status()
            if safety.estop_latched:
                raise ValueError("急停已锁存，无法启动自动手眼标定")
            if safety.m6_fault_latched:
                raise ValueError(f"M6 保护故障锁存 ({safety.m6_reason})，请先清除故障后再启动自动手眼标定")
            if not safety.motors_enabled:
                raise ValueError("48V 实机电机尚未使能：请先点击左侧安全栏「使能」让机械臂进入重力保位，再启动自动手眼标定")
            if bool(getattr(safety, "gravity_stale", False)) or bool(
                self.profile.primary_robot().calibration_status.gravity_stale
            ):
                raise ValueError(
                    "当前装配重力补偿待复核（gravity_stale=True），L0 禁止启动自动多视角手眼标定。"
                    "请先完成受保护的重力补偿验证，或先使用「3D 预演」/失能人工托举手动采帧。"
                )

        with self._handeye_lock:
            mode = req.mode or self._handeye_session.get("mode") or "eye_in_hand"
            cam_id = (req.cam_id or "").strip() or self._handeye_session.get("cam_id") or (
                "front_rgb" if mode == "eye_to_hand" else "wrist_rgbd"
            )
            marker_size_m = float(req.marker_size_m or self._handeye_session.get("marker_size_m") or 0.05)
            aruco_dict = str(req.aruco_dict or self._handeye_session.get("aruco_dict") or "DICT_4X4_50")
            num_poses = max(4, min(10, int(req.num_poses)))
            max_speed = min(0.45, max(0.05, float(req.max_speed_rad_s)))

        anchor = self.bridge.handeye_anchor
        if self._handeye_session.get("auto_running"):
            raise ValueError("自动采集正在运行，请等待或停止")
        if self.bridge.backend_name == "real" and not is_dry:
            if self._handeye_session.get("drag_active"):
                raise ValueError("请先结束拖动或当前标定")
            if not anchor or not anchor.get("preview") or anchor["expires"] < time.monotonic():
                raise ValueError("请先拖动、记录初始位置并完成本次 3D 预演")
        if not is_dry:
            self.release_interactive_gravity_if_active("auto_handeye")
        if not is_dry and req.clear_existing and self.bridge.backend_name != "real":
            self.companion.clear_calib_samples(mode=mode, cam_id=cam_id)

        from rebot_contracts import TaskNodeSpec

        graph = HybridTaskGraphSpec(
            graph_id=f"auto_handeye_{cam_id}_{int(time.time())}",
            version="1.0",
            robot_id=self.profile.primary_robot().robot_id,
            execution_mode=req.execution_mode,
            global_safety={"cbf_enabled": False, "tactile_guard": False, "max_speed_rad_s": max_speed},
            nodes=[
                TaskNodeSpec(
                    id="auto_handeye",
                    kind="action",
                    plugin="calibration.auto_handeye",
                    params={
                        "anchor_id": anchor["id"] if anchor else "",
                        "mode": mode,
                        "cam_id": cam_id,
                        "marker_size_m": marker_size_m,
                        "aruco_dict": aruco_dict,
                        "num_poses": num_poses,
                        "max_speed_rad_s": max_speed,
                        "force_save": bool(req.force_save),
                    },
                )
            ],
        )

        with self._handeye_lock:
            self._handeye_session["active"] = True
            self._handeye_session["stage"] = "calibrate"
            self._handeye_session["mode"] = mode
            self._handeye_session["cam_id"] = cam_id
            self._handeye_session["workflow_mode"] = "auto"
            self._handeye_session["marker_size_m"] = marker_size_m
            self._handeye_session["aruco_dict"] = aruco_dict
            self._handeye_session["drag_active"] = False
            if not is_dry:
                self._handeye_session["last_result"] = None
            self._handeye_session["auto_running"] = not is_dry
            self._handeye_session["auto_progress"] = {
                "active": not is_dry,
                "status": "preview" if is_dry else "running",
                "mode": mode,
                "cam_id": cam_id,
                "current": 0,
                "total": num_poses,
                "message": "正在生成 3D 预演轨迹…" if is_dry else "正在启动自动多视角手眼标定…",
            }

        try:
            run_id = self.engine.start_async(graph)
        except Exception as exc:
            with self._handeye_lock:
                self._handeye_session["auto_running"] = False
                self._handeye_session["auto_progress"] = {
                    "active": False,
                    "status": "failed",
                    "mode": mode,
                    "cam_id": cam_id,
                    "current": 0,
                    "total": num_poses,
                    "error": str(exc),
                    "message": f"启动自动手眼标定失败: {exc}",
                }
            log_hub_event(
                "calibration",
                "auto_handeye_start_failed",
                level="ERROR",
                summary=f"启动自动手眼标定失败: {exc}",
                exc=exc,
            )
            raise

        return {
            "ok": True,
            "run_id": run_id,
            "graph": graph.model_dump(mode="json"),
            "graph_state": self.engine.snapshot(),
            "handeye_session": self.get_handeye_session(),
        }

    def cancel_auto_handeye(self) -> dict[str, Any]:
        snap = self.engine.cancel()
        with self._handeye_lock:
            prev_prog = self._handeye_session.get("auto_progress") or {}
            cur_mode = self._handeye_session.get("mode") or "eye_in_hand"
            cur_cam = self._handeye_session.get("cam_id") or "wrist_rgbd"
            self._handeye_session["auto_running"] = False
            self._handeye_session["auto_progress"] = {
                "active": False,
                "status": "cancelled",
                "mode": cur_mode,
                "cam_id": cur_cam,
                "current": int(prev_prog.get("current", 0)),
                "total": int(prev_prog.get("total", 8)),
                "message": "已手动停止自动手眼标定",
            }
        return {"ok": True, "graph_state": snap, "handeye_session": self.get_handeye_session()}

    def get_vision_grasp_session(self) -> dict[str, Any]:
        cfg = self.vision_grasp_config.snapshot()
        tac = self.bridge.read_tactile() or self.belief.tactile
        sf = self.bridge.get_safety_status()
        js = self.bridge.read_joint_state() or self.belief.joint_state
        holder = str(getattr(sf.active_lease, "holder", "") or "")
        guard_reason = str(getattr(sf, "free_teach_guard_reason", "") or "")
        l0_vg_drag = bool(
            sf.active_mode == ControlMode.FREE_TEACH
            and holder == "vision_grasp_pose"
            and not sf.estop_latched
            and not sf.m6_fault_latched
            and (self.bridge.backend_name != "real" or sf.motors_enabled)
        )
        with self._vision_grasp_lock:
            if self._vision_grasp_state.get("pose_drag_active", False) and not l0_vg_drag:
                self._vision_grasp_state["pose_drag_active"] = False
                if self._vision_grasp_state.get("stage") == "teaching_pose":
                    self._vision_grasp_state["stage"] = "idle"
                guard_msg = _format_free_teach_guard_message(guard_reason)
                if guard_msg:
                    self._vision_grasp_state["last_error"] = guard_msg
                    self._vision_grasp_state["last_message"] = guard_msg
                else:
                    self._vision_grasp_state["last_message"] = "自由拖动已退出并锁紧当前位姿（可点击「重新拖动」继续）"
                self._vision_grasp_state["updated_at"] = time.time()
            state = dict(self._vision_grasp_state)
        pose_drag_active = l0_vg_drag
        obs_rad = cfg.get("observation_pose_rad")
        obs_deg = cfg.get("observation_pose_deg")
        has_obs = bool(isinstance(obs_rad, list) and len(obs_rad) == 6)
        at_obs = bool(state.get("at_observe_pose", state.get("at_home", False)))
        if (
            not at_obs
            and has_obs
            and not pose_drag_active
            and len(js.q_act_rad) >= 6
            and state.get("stage", "idle") == "idle"
        ):
            if max(abs(float(js.q_act_rad[i]) - float(obs_rad[i])) for i in range(6)) <= 0.08:
                at_obs = True
        from rebot_contracts import v13
        tactile_online = bool(getattr(tac, "sensor_ok", False))
        if not v13.installed(self.profile):
            tactile_mode = "motor_torque_fallback"
        elif bool(getattr(self.bridge, "mock_sensors", True)):
            tactile_mode = "mock"
        elif v13.installed(self.profile) and not v13.ready(tac):
            tactile_mode = "v13_unverified"
        elif tactile_online:
            tactile_mode = "sen0705_closed_loop"
        else:
            tactile_mode = "motor_torque_fallback"
        robot = self.profile.primary_robot()
        stale_calibs: list[str] = []
        if self.bridge.backend_name == "real":
            pctx_check = PluginExecutionContext(
                bridge=self.bridge,
                belief=self.belief,
                profile=self.profile,
                vram=self.vram,
                execution_mode=ExecutionMode.REAL_AUTO,
            )
            stale_calibs = self.registry.get_stale_calibrations(pctx_check, "grasp.execute_pick")
        cands = self.belief.grasp_candidates
        top_score = float(cands[0].score) if cands else None
        return {
            "active": bool(state.get("active", False)),
            "stage": str(state.get("stage") or "idle"),
            "at_home": at_obs,
            "at_observe_pose": at_obs,
            "pose_drag_active": pose_drag_active,
            "has_observation_pose": has_obs,
            "observation_pose_rad": obs_rad if has_obs else None,
            "observation_pose_deg": obs_deg if has_obs else None,
            "current_q_deg": [round(float(np.degrees(x)), 1) for x in js.q_act_rad[:6]],
            "config": cfg,
            "capabilities": dict(self._vision_grasp_caps),
            "detector_backend": getattr(self.world_watcher, "last_detector_backend", "mock"),
            "tactile_mode": tactile_mode,
            "detections_count": len(self.belief.detected_objects),
            "candidates_count": len(cands),
            "top_score": round(top_score, 4) if top_score is not None else None,
            "last_message": str(state.get("last_message") or ""),
            "last_error": str(state.get("last_error") or getattr(self.world_watcher, "last_planner_diagnostic", "") or ""),
            "guard_reason": guard_reason,
            "tactile_warning": str(state.get("tactile_warning") or ""),
            "stale_calibrations": stale_calibs,
            "calibration_status": robot.calibration_status.model_dump(mode="json"),
            "requires_right_wall": False,
            "updated_at": float(state.get("updated_at") or time.time()),
        }

    def update_vision_grasp_config(
        self,
        patch: dict[str, Any],
        *,
        trigger_redetect: bool = True,
    ) -> dict[str, Any]:
        if {"force_control_mode", "force_tier"} & patch.keys():
            guard = self.bridge.get_tactile_guard_status()
            if not guard.get("ok") or guard.get("session_id") or guard.get("v13_held") or self.belief.held_object:
                raise ValueError("夹持过程中无法切换力控模式，请先完成放置")
        cfg = self.vision_grasp_config.update(patch)
        if any(
            k in patch
            for k in (
                "grasp_xyz_offset_m",
                "cup_grasp_xyz_offset_m",
                "cup_radial_bias_m",
                "place_xyz_offset_m",
                "grasp_depth_bias_m",
                "table_clearance_m",
                "workspace_max_radius_m",
                "reset_advanced",
                "reset_cup_params",
            )
        ):
            self.belief.clear_twin_rehearsal()
        with self._vision_grasp_lock:
            self._vision_grasp_state["active"] = True
            self._vision_grasp_state["last_error"] = ""
            self._vision_grasp_state["updated_at"] = time.time()
        if trigger_redetect:
            if not getattr(self.bridge, "mock_sensors", True):
                # Coalesce async scan on real camera/GPU so HTTP config updates stay responsive (<20 ms)
                self.world_watcher.request_scan_soon(
                    run_selected_planner=True,
                    target_query=str(cfg.get("selected_target") or ""),
                )
                with self._vision_grasp_lock:
                    self._vision_grasp_state["stage"] = "detecting"
                    self._vision_grasp_state["last_message"] = (
                        f"已更新配置（异步重算中）：alg={cfg.get('grasp_algorithm')} · thresh={cfg.get('conf_threshold')} · 类别={len(cfg.get('classes', []))} 项"
                    )
                    self._vision_grasp_state["updated_at"] = time.time()
            else:
                with self._vision_grasp_lock:
                    self._vision_grasp_state["stage"] = "detecting"
                self.world_watcher.scan_once(
                    force=True,
                    run_selected_planner=True,
                    target_query=str(cfg.get("selected_target") or ""),
                )
                diag = str(getattr(self.world_watcher, "last_planner_diagnostic", "") or "")
                with self._vision_grasp_lock:
                    self._vision_grasp_state["stage"] = "idle" if not diag else "error"
                    self._vision_grasp_state["last_error"] = diag
                    self._vision_grasp_state["last_message"] = (
                        f"已同步配置：alg={cfg.get('grasp_algorithm')} · thresh={cfg.get('conf_threshold')} · 类别={len(cfg.get('classes', []))} 项"
                    )
                    self._vision_grasp_state["updated_at"] = time.time()
        return self.get_vision_grasp_session()

    def _resolve_vg_exec_mode(self, execution_mode: ExecutionMode | None) -> ExecutionMode:
        if execution_mode is not None:
            return execution_mode
        return ExecutionMode.REAL_AUTO if getattr(self.bridge, "backend_name", "") == "real" else ExecutionMode.SIM_RUN

    @visual_grasp_scope()
    def vision_grasp_enter_pose_drag(self) -> dict[str, Any]:
        sf = self.bridge.get_safety_status()
        if sf.estop_latched or sf.m6_fault_latched:
            raise ValueError("急停或 M6 安全监督已锁存，请先解除急停后再开启自由拖动设定观测位姿")
        if self.bridge.backend_name == "real" and not sf.motors_enabled:
            raise ValueError("实机 48V 电机未使能，请先在左侧安全栏使能电机后再开启重力补偿自由拖动")

        self.palm_v14.stop()
        self.twin_v15.close()
        self.teleop_hw.stop_stream()
        teach_status = self.teach.status_dict()
        if teach_status["legacy_mode"]:
            self.teach.stop_and_save()
        elif teach_status["state"] != "idle":
            raise ValueError("请先结束交互式示教或回放")
        self.release_interactive_gravity_if_active("vision_grasp_enter_pose_drag")
        self._sync_calibrated_gravity_to_rt()
        self.bridge.set_free_teach(True, holder="vision_grasp_pose")
        with self._vision_grasp_lock:
            self._vision_grasp_state["active"] = True
            self._vision_grasp_state["stage"] = "teaching_pose"
            self._vision_grasp_state["pose_drag_active"] = True
            self._vision_grasp_state["at_observe_pose"] = False
            self._vision_grasp_state["at_home"] = False
            self._vision_grasp_state["last_error"] = ""
            self._vision_grasp_state["last_message"] = (
                "已开启重力补偿自由拖动：请轻扶机械臂拖至可清晰俯视桌面物体的观测位姿，然后点击「锁定并记录位姿」"
            )
            self._vision_grasp_state["updated_at"] = time.time()
        log_hub_event(
            "vision_grasp",
            "vision_grasp_pose_drag_started",
            level="INFO",
            summary="Entered FREE_TEACH (vision_grasp_pose) for observation pose dragging",
        )
        return {
            "ok": True,
            "summary": self._vision_grasp_state["last_message"],
            "vision_grasp_session": self.get_vision_grasp_session(),
        }

    def vision_grasp_cancel_pose_drag(self) -> dict[str, Any]:
        self.bridge.set_free_teach(False)
        if self.bridge.backend_name == "real":
            time.sleep(0.12)
        with self._vision_grasp_lock:
            self._vision_grasp_state["pose_drag_active"] = False
            self._vision_grasp_state["stage"] = "idle"
            self._vision_grasp_state["last_message"] = "已退出自由拖动并锁紧当前位姿（原默认观测位姿未覆盖）"
            self._vision_grasp_state["updated_at"] = time.time()
        return {
            "ok": True,
            "summary": self._vision_grasp_state["last_message"],
            "vision_grasp_session": self.get_vision_grasp_session(),
        }

    @visual_grasp_scope()
    def vision_grasp_record_pose_and_detect(
        self,
        *,
        execution_mode: ExecutionMode | None = None,
        auto_detect: bool = True,
        q_rad: list[float] | None = None,
    ) -> dict[str, Any]:
        sf = self.bridge.get_safety_status()
        holder = str(getattr(sf.active_lease, "holder", "") or "")
        with self._vision_grasp_lock:
            drag_was_active = bool(self._vision_grasp_state.get("pose_drag_active", False))
        if drag_was_active or sf.active_mode == ControlMode.FREE_TEACH:
            if holder == "gravity_comp_interactive":
                self.exit_gravity_comp_test()
            else:
                self.bridge.set_free_teach(False)
            if self.bridge.backend_name == "real":
                time.sleep(0.18)

        js = self.bridge.read_joint_state() or self.belief.joint_state
        if q_rad is not None:
            raw_q = [float(x) for x in q_rad]
            if drag_was_active or auto_detect:
                at_obs_now = True
            else:
                at_obs_now = len(js.q_act_rad) >= 6 and max(abs(float(js.q_act_rad[i]) - raw_q[i]) for i in range(6)) <= 0.08
        else:
            raw_q = list(js.q_act_rad[:6])
            at_obs_now = True

        cfg = self.vision_grasp_config.set_observation_pose(raw_q)
        deg = list(cfg.get("observation_pose_deg") or [])
        with self._vision_grasp_lock:
            self._vision_grasp_state["active"] = True
            self._vision_grasp_state["pose_drag_active"] = False
            self._vision_grasp_state["at_observe_pose"] = at_obs_now
            self._vision_grasp_state["at_home"] = at_obs_now
            self._vision_grasp_state["last_error"] = ""
            self._vision_grasp_state["updated_at"] = time.time()

        log_hub_event(
            "vision_grasp",
            "vision_grasp_pose_recorded",
            level="INFO",
            summary=f"Recorded vision grasp observation pose (deg): {deg}",
            data={"observation_pose_rad": cfg.get("observation_pose_rad"), "observation_pose_deg": deg},
        )

        if not auto_detect:
            with self._vision_grasp_lock:
                self._vision_grasp_state["stage"] = "idle"
                self._vision_grasp_state["last_message"] = f"已锁紧机械臂并保存默认观测位姿 {deg}°"
                self._vision_grasp_state["updated_at"] = time.time()
            return {
                "ok": True,
                "summary": self._vision_grasp_state["last_message"],
                "error": "",
                "observation_pose_rad": cfg.get("observation_pose_rad"),
                "observation_pose_deg": deg,
                "objects": [o.model_dump(mode="json") for o in self.belief.detected_objects],
                "candidates": [g.model_dump(mode="json") for g in self.belief.grasp_candidates[:12]],
                "vision_grasp_session": self.get_vision_grasp_session(),
            }

        eff_mode = self._resolve_vg_exec_mode(execution_mode)
        if eff_mode in (ExecutionMode.REAL_AUTO, ExecutionMode.REAL_STEP):
            issue = self.bridge.camera_unavailable_reason()
            if issue or self.belief.held_object:
                return {"ok": False, "error": "camera_unavailable" if issue else "object_held",
                        "summary": issue or "当前仍在持物，请先安全释放"}
        pctx = PluginExecutionContext(
            bridge=self.bridge,
            belief=self.belief,
            profile=self.profile,
            vram=self.vram,
            execution_mode=eff_mode,
            persist_profile_fn=self.persist_profile,
            vision_config_store=self.vision_grasp_config,
        )
        open_res = self.registry.execute_plugin("teleop.gripper_set", pctx, {"action": "open"})
        if not open_res.ok:
            with self._vision_grasp_lock:
                self._vision_grasp_state["stage"] = "error"
                self._vision_grasp_state["last_error"] = open_res.summary or open_res.error
                self._vision_grasp_state["updated_at"] = time.time()
            return {
                "ok": False,
                "error": open_res.error or "gripper_open_failed",
                "summary": open_res.summary,
                "observation_pose_rad": cfg.get("observation_pose_rad"),
                "observation_pose_deg": deg,
                "vision_grasp_session": self.get_vision_grasp_session(),
            }

        with self._vision_grasp_lock:
            self._vision_grasp_state["stage"] = "detecting"
            self._vision_grasp_state["last_message"] = f"已锁紧观测位姿 {deg}° 并张开夹爪，正在执行视觉识别与抓取规划…"
            self._vision_grasp_state["updated_at"] = time.time()

        self.world_watcher.scan_once(
            force=True,
            run_selected_planner=True,
            target_query=str(cfg.get("selected_target") or ""),
        )
        diag = str(getattr(self.world_watcher, "last_planner_diagnostic", "") or "")
        with self._vision_grasp_lock:
            self._vision_grasp_state["stage"] = "idle" if not diag else "error"
            self._vision_grasp_state["last_error"] = diag
            self._vision_grasp_state["last_message"] = (
                f"已记录默认观测位姿并识别到 {len(self.belief.detected_objects)} 个物体，产出 {len(self.belief.grasp_candidates)} 个 {cfg.get('grasp_algorithm', 'obb').upper()} 抓姿候选"
            )
            self._vision_grasp_state["updated_at"] = time.time()
        return {
            "ok": not bool(diag),
            "summary": self._vision_grasp_state["last_message"],
            "error": diag,
            "observation_pose_rad": cfg.get("observation_pose_rad"),
            "observation_pose_deg": deg,
            "objects": [o.model_dump(mode="json") for o in self.belief.detected_objects],
            "candidates": [g.model_dump(mode="json") for g in self.belief.grasp_candidates[:12]],
            "vision_grasp_session": self.get_vision_grasp_session(),
        }

    @visual_grasp_scope()
    def vision_grasp_move_observe_and_detect(
        self,
        *,
        execution_mode: ExecutionMode | None = None,
        detect: bool = True,
    ) -> dict[str, Any]:
        eff_mode = self._resolve_vg_exec_mode(execution_mode)
        if eff_mode in (ExecutionMode.REAL_AUTO, ExecutionMode.REAL_STEP):
            issue = self.bridge.camera_unavailable_reason()
            if issue:
                return {"ok": False, "error": "camera_unavailable", "summary": issue, "message": issue}
            if self.belief.held_object:
                return {"ok": False, "error": "object_held", "summary": "当前仍在持物，请先安全释放"}
        self.release_interactive_gravity_if_active("vision_grasp_move_observe")
        cfg = self.vision_grasp_config.snapshot()
        obs_q = cfg.get("observation_pose_rad")
        if not isinstance(obs_q, list) or len(obs_q) != 6:
            msg = "尚未记录视觉观测位姿，请先开启自由拖动并将机械臂拖至桌面观测位姿后记录。"
            with self._vision_grasp_lock:
                self._vision_grasp_state["active"] = True
                self._vision_grasp_state["stage"] = "idle"
                self._vision_grasp_state["at_observe_pose"] = False
                self._vision_grasp_state["at_home"] = False
                self._vision_grasp_state["last_error"] = msg
                self._vision_grasp_state["last_message"] = msg
                self._vision_grasp_state["updated_at"] = time.time()
            return {
                "ok": False,
                "error": "observation_pose_not_set",
                "needs_pose_setup": True,
                "summary": msg,
                "vision_grasp_session": self.get_vision_grasp_session(),
            }

        pctx = PluginExecutionContext(
            bridge=self.bridge,
            belief=self.belief,
            profile=self.profile,
            vram=self.vram,
            execution_mode=eff_mode,
            persist_profile_fn=self.persist_profile,
            vision_config_store=self.vision_grasp_config,
        )
        with self._vision_grasp_lock:
            self._vision_grasp_state["active"] = True
            self._vision_grasp_state["stage"] = "moving_observe"
            self._vision_grasp_state["last_error"] = ""
            self._vision_grasp_state["last_message"] = "正在张开夹爪并平滑移至已记录的默认观测位姿…"
            self._vision_grasp_state["updated_at"] = time.time()

        open_res = self.registry.execute_plugin("teleop.gripper_set", pctx, {"action": "open"})
        if not open_res.ok:
            with self._vision_grasp_lock:
                self._vision_grasp_state["stage"] = "error"
                self._vision_grasp_state["last_error"] = open_res.summary or open_res.error
                self._vision_grasp_state["updated_at"] = time.time()
            return {"ok": False, "error": open_res.error or "gripper_open_failed", "summary": open_res.summary, "vision_grasp_session": self.get_vision_grasp_session()}

        speed_prof = resolve_motion_speed_profile(cfg.get("motion_speed"))
        obs_res = self.registry.execute_plugin(
            "teleop.move_ready",
            pctx,
            {
                "q_target_rad": obs_q,
                "use_vision_obs_pose": True,
                "settle_s": 0.4,
                "motion_speed": speed_prof["key"],
                "max_speed_rad_s": speed_prof["move_ready_rad_s"],
            },
        )
        if not obs_res.ok:
            with self._vision_grasp_lock:
                self._vision_grasp_state["stage"] = "error"
                self._vision_grasp_state["at_observe_pose"] = False
                self._vision_grasp_state["at_home"] = False
                self._vision_grasp_state["last_error"] = obs_res.summary or obs_res.error
                self._vision_grasp_state["updated_at"] = time.time()
            return {"ok": False, "error": obs_res.error or "move_observe_failed", "summary": obs_res.summary, "vision_grasp_session": self.get_vision_grasp_session()}

        deg = list(cfg.get("observation_pose_deg") or [])
        with self._vision_grasp_lock:
            self._vision_grasp_state["at_observe_pose"] = True
            self._vision_grasp_state["at_home"] = True
            self._vision_grasp_state["updated_at"] = time.time()

        if not detect:
            with self._vision_grasp_lock:
                self._vision_grasp_state["stage"] = "idle"
                self._vision_grasp_state["last_error"] = ""
                self._vision_grasp_state["last_message"] = f"已平滑返回默认观测位姿 {deg}°"
                self._vision_grasp_state["updated_at"] = time.time()
            return {
                "ok": True,
                "dry_run": eff_mode == ExecutionMode.REAL_DRY_RUN,
                "summary": self._vision_grasp_state["last_message"],
                "error": "",
                "objects": [o.model_dump(mode="json") for o in self.belief.detected_objects],
                "candidates": [g.model_dump(mode="json") for g in self.belief.grasp_candidates[:12]],
                "vision_grasp_session": self.get_vision_grasp_session(),
            }

        with self._vision_grasp_lock:
            self._vision_grasp_state["stage"] = "detecting"
            self._vision_grasp_state["last_message"] = "已抵达默认观测位姿，正在执行视觉识别与抓取规划…"
            self._vision_grasp_state["updated_at"] = time.time()

        self.world_watcher.scan_once(
            force=True,
            run_selected_planner=True,
            target_query=str(cfg.get("selected_target") or ""),
        )
        diag = str(getattr(self.world_watcher, "last_planner_diagnostic", "") or "")
        with self._vision_grasp_lock:
            self._vision_grasp_state["stage"] = "idle" if not diag else "error"
            self._vision_grasp_state["last_error"] = diag
            self._vision_grasp_state["last_message"] = (
                f"默认观测位姿就位并识别到 {len(self.belief.detected_objects)} 个物体，产出 {len(self.belief.grasp_candidates)} 个 {cfg.get('grasp_algorithm', 'obb').upper()} 抓姿候选"
            )
            self._vision_grasp_state["updated_at"] = time.time()
        return {
            "ok": not bool(diag),
            "dry_run": eff_mode == ExecutionMode.REAL_DRY_RUN,
            "summary": self._vision_grasp_state["last_message"],
            "error": diag,
            "objects": [o.model_dump(mode="json") for o in self.belief.detected_objects],
            "candidates": [g.model_dump(mode="json") for g in self.belief.grasp_candidates[:12]],
            "vision_grasp_session": self.get_vision_grasp_session(),
        }

    def vision_grasp_clear_observation_pose(self) -> dict[str, Any]:
        self.vision_grasp_config.clear_observation_pose()
        with self._vision_grasp_lock:
            self._vision_grasp_state["at_observe_pose"] = False
            self._vision_grasp_state["at_home"] = False
            self._vision_grasp_state["last_error"] = ""
            self._vision_grasp_state["last_message"] = "已清空已保存的默认视觉观测位姿"
            self._vision_grasp_state["updated_at"] = time.time()
        return {
            "ok": True,
            "summary": self._vision_grasp_state["last_message"],
            "vision_grasp_session": self.get_vision_grasp_session(),
        }

    @visual_grasp_scope()
    def vision_grasp_home_and_detect(
        self,
        *,
        execution_mode: ExecutionMode | None = None,
    ) -> dict[str, Any]:
        return self.vision_grasp_move_observe_and_detect(execution_mode=execution_mode, detect=True)

    @visual_grasp_scope()
    def vision_grasp_execute(self, req=None, *, execution_mode=None):
        if not self._gripper_action_lock.acquire(blocking=False):
            return {"ok": False, "error": "gripper_busy", "summary": "夹爪动作或视觉抓取尚未完成"}
        try:
            return self._execute_visual_grasp(req, execution_mode=execution_mode)
        finally:
            self._gripper_action_lock.release()

    def _execute_visual_grasp(
        self,
        req: dict[str, Any] | None = None,
        *,
        execution_mode: ExecutionMode | None = None,
    ) -> dict[str, Any]:
        payload = dict(req or {})
        patch: dict[str, Any] = {}
        if payload.get("target") is not None:
            patch["selected_target"] = str(payload["target"]).strip()
        if payload.get("destination") is not None:
            patch["destination"] = str(payload["destination"]).strip()
        if payload.get("mode"):
            patch["action_mode"] = str(payload["mode"]).strip().lower()
        if payload.get("algorithm"):
            patch["grasp_algorithm"] = str(payload["algorithm"]).strip().lower()
        if payload.get("motion_speed"):
            patch["motion_speed"] = str(payload["motion_speed"]).strip().lower()
        if payload.get("use_sidecup") is not None:
            patch["use_sidecup"] = bool(payload["use_sidecup"])
        cfg = self.vision_grasp_config.update(patch) if patch else self.vision_grasp_config.snapshot()

        eff_mode = self._resolve_vg_exec_mode(execution_mode)
        if eff_mode in (ExecutionMode.REAL_AUTO, ExecutionMode.REAL_STEP):
            issue = self.bridge.camera_unavailable_reason()
            if issue:
                return {"ok": False, "error": "camera_unavailable", "summary": issue, "message": issue}
            if self.belief.held_object:
                return {"ok": False, "error": "object_held", "summary": "当前仍在持物，请先安全释放"}
        move_obs_first = (
            bool(payload["move_to_observe_first"])
            if payload.get("move_to_observe_first") is not None
            else bool(payload.get("home_first", True))
        )
        target_q = str(cfg.get("selected_target") or payload.get("target") or "").strip()
        dest_q = str(cfg.get("destination") or payload.get("destination") or "").strip()
        action_mode = str(cfg.get("action_mode") or payload.get("mode") or "pick_only").strip().lower()
        alg = str(payload.get("algorithm") or cfg.get("grasp_algorithm") or "obb").strip().lower()
        speed_prof = resolve_motion_speed_profile(payload.get("motion_speed") or cfg.get("motion_speed"))
        motion_speed = str(speed_prof["key"])
        use_sidecup = bool(payload["use_sidecup"]) if payload.get("use_sidecup") is not None else bool(cfg.get("use_sidecup", True))
        use_fusion = bool(payload.get("use_depth_fusion", not getattr(self.bridge, "mock_sensors", True)))
        cbf_enabled = bool(payload.get("cbf_enabled", cfg.get("cbf_enabled", True)))
        req_grasp_id = str(payload.get("grasp_id") or "").strip()
        skip_replan = bool(payload.get("skip_replan", False))
        excl_dest = dest_q.strip().lower() if action_mode == "pick_and_place" else ""

        with self.world_watcher.suspend("vision_grasp_execute"):
            with self._vision_grasp_lock:
                at_obs_now = bool(self._vision_grasp_state.get("at_observe_pose", self._vision_grasp_state.get("at_home", False)))
            snap_obj = self.belief.get_object_by_id_or_label(target_q) if target_q else None

            pctx = PluginExecutionContext(
                bridge=self.bridge,
                belief=self.belief,
                profile=self.profile,
                vram=self.vram,
                execution_mode=eff_mode,
                persist_profile_fn=self.persist_profile,
                vision_config_store=self.vision_grasp_config,
            )

            # Fail fast BEFORE moving the arm or running perception if required calibrations are missing.
            if self.bridge.backend_name == "real" and eff_mode in (ExecutionMode.REAL_STEP, ExecutionMode.REAL_AUTO):
                stale_calibs = self.registry.get_stale_calibrations(pctx, "grasp.execute_pick")
                if stale_calibs:
                    label_map = {
                        "gripper": "夹爪行程校准（gripper_stale）",
                        "tactile": "双指触觉标定（tactile_stale）",
                        "handeye": "手眼标定（handeye_stale）",
                        "gravity": "重力与摩擦标定（gravity_stale）",
                        "mit_gains": "MIT 增益标定（mit_gains_stale）",
                    }
                    stale_cn = "、".join(label_map.get(s, s) for s in stale_calibs)
                    if "gripper" in stale_calibs:
                        hint = "请点击「设置夹爪」核对闭合/张开角并点击「保存夹爪行程」后重试。"
                    else:
                        hint = "请前往「标定与调参」中心完成对应校准后重试。"
                    msg = f"实机抓取已拦截：{stale_cn}待确认。{hint}"
                    with self._vision_grasp_lock:
                        self._vision_grasp_state["stage"] = "error"
                        self._vision_grasp_state["last_error"] = msg
                        self._vision_grasp_state["updated_at"] = time.time()
                    log_hub_event(
                        "vision_grasp",
                        "vision_grasp_blocked_stale_calib",
                        level="WARNING",
                        summary=msg,
                        data={"stale_calibrations": stale_calibs, "mode": eff_mode.value},
                    )
                    return {
                        "ok": False,
                        "error": f"stale_calibration:{','.join(stale_calibs)}",
                        "stale_calibrations": stale_calibs,
                        "summary": msg,
                        "vision_grasp_session": self.get_vision_grasp_session(),
                    }
                from rebot_contracts import v13 as _v13
                if _v13.installed(self.profile) and not bool(getattr(self.bridge, "mock_sensors", True)):
                    tac_now = self.bridge.read_tactile() or self.belief.tactile
                    if not _v13.ready(tac_now):
                        if tac_now is None or not getattr(tac_now, "sensor_ok", False):
                            t_reason = "SEN0705 触觉传感器离线或单指丢帧，请检查 USB 连接后重试"
                        elif not getattr(tac_now, "v13_verified", False):
                            t_reason = "尚未完成 V13.1 空载归零与双指核验，请前往「标定与调参 → 触觉」完成核验"
                        else:
                            t_reason = "SEN0705 触觉数据过期 (>200ms)，请确认触觉采集服务正常"
                        msg = f"实机视觉抓取已拦截：{t_reason}。"
                        with self._vision_grasp_lock:
                            self._vision_grasp_state["stage"] = "error"
                            self._vision_grasp_state["last_error"] = msg
                            self._vision_grasp_state["updated_at"] = time.time()
                        log_hub_event(
                            "vision_grasp",
                            "vision_grasp_blocked_tactile_unready",
                            level="WARNING",
                            summary=msg,
                            data={"mode": eff_mode.value},
                        )
                        return {
                            "ok": False,
                            "error": "tactile_unavailable",
                            "summary": msg,
                            "vision_grasp_session": self.get_vision_grasp_session(),
                        }

            preselected_grasp = self.belief.select_grasp_by_id(req_grasp_id) if req_grasp_id else None
            need_detect_cycle = move_obs_first or not at_obs_now or not self.belief.detected_objects
            if skip_replan and preselected_grasp is not None and self.belief.detected_objects and not bool(payload.get("move_to_observe_first", False)):
                need_detect_cycle = False

            if need_detect_cycle:
                hd = self.vision_grasp_move_observe_and_detect(execution_mode=eff_mode, detect=False)
                if not hd.get("ok"):
                    return hd
                with self._vision_grasp_lock:
                    self._vision_grasp_state["stage"] = "detecting"
                    self._vision_grasp_state["last_error"] = ""
                    self._vision_grasp_state["last_message"] = "已抵达默认观测位姿，正在融合多帧深度并识别目标…"
                    self._vision_grasp_state["updated_at"] = time.time()
                cls_for_det = list(cfg.get("classes") or [])
                for extra_lbl in (target_q, dest_q if action_mode == "pick_and_place" else ""):
                    clean_e = str(extra_lbl or "").strip().lower()
                    if clean_e and not clean_e.startswith("#") and not clean_e.isdigit() and clean_e not in cls_for_det:
                        cls_for_det.append(clean_e)
                det_res = self.registry.execute_plugin(
                    "perception.detect_scene",
                    pctx,
                    {
                        "cam_id": "wrist_rgbd",
                        "query": "" if (target_q.startswith("#") or not target_q) else target_q,
                        "conf_threshold": float(cfg.get("conf_threshold", 0.25)),
                        "iou_threshold": float(cfg.get("iou_threshold", 0.45)),
                        "classes": cls_for_det,
                        "use_depth_fusion": use_fusion,
                        "depth_fusion_frames": 3,
                    },
                )
                if det_res and not det_res.ok:
                    with self._vision_grasp_lock:
                        self._vision_grasp_state["stage"] = "error"
                        self._vision_grasp_state["last_error"] = det_res.summary or det_res.error
                        self._vision_grasp_state["updated_at"] = time.time()
                    return {
                        "ok": False,
                        "error": det_res.error or "detect_failed",
                        "summary": det_res.summary,
                        "data": det_res.data,
                        "vision_grasp_session": self.get_vision_grasp_session(),
                    }
                # Stabilize #id target selection across re-detection using prior label + 3D proximity
                if snap_obj is not None and self.belief.detected_objects:
                    sx, sy, sz = (
                        float(snap_obj.position_base_m[0]),
                        float(snap_obj.position_base_m[1]),
                        float(snap_obj.position_base_m[2]),
                    )
                    same_label = [
                        o for o in self.belief.detected_objects if o.label.lower() == snap_obj.label.lower()
                    ]
                    pool = same_label or list(self.belief.detected_objects)
                    best_obj = min(
                        pool,
                        key=lambda o: (
                            (float(o.position_base_m[0]) - sx) ** 2
                            + (float(o.position_base_m[1]) - sy) ** 2
                            + (float(o.position_base_m[2]) - sz) ** 2
                        ),
                    )
                    dist = (
                        (float(best_obj.position_base_m[0]) - sx) ** 2
                        + (float(best_obj.position_base_m[1]) - sy) ** 2
                        + (float(best_obj.position_base_m[2]) - sz) ** 2
                    ) ** 0.5
                    if (self.bridge.backend_name == "real" and eff_mode in (ExecutionMode.REAL_AUTO, ExecutionMode.REAL_STEP)
                            and (not same_label or not dist <= .15)):
                        self.belief.update_grasps([])
                        self.belief.clear_twin_rehearsal()
                        return {"ok": False, "error": "target_changed", "summary": "无法确认原目标，请重新选择"}
                    if dist <= 0.15 and (same_label or dist <= 0.10):
                        target_q = f"#{best_obj.obj_id}"
                    if not target_q and hasattr(self, "vision_grasp_config"):
                        pass
                self.registry.execute_plugin("perception.update_obstacles", pctx, {"exclude_label": target_q})
            else:
                self.registry.execute_plugin("perception.update_obstacles", pctx, {"exclude_label": target_q})

            if skip_replan and preselected_grasp is not None and not need_detect_cycle:
                if self.bridge.backend_name == "real" and eff_mode in (ExecutionMode.REAL_AUTO, ExecutionMode.REAL_STEP):
                    from rebot_grasp_plugins.grasp_planner import target_position_issue
                    issue = "抓姿与当前目标不匹配，请重新识别并规划"
                    if snap_obj is not None and self.belief.grasp_target_id == snap_obj.obj_id:
                        issue = target_position_issue(snap_obj, self.profile.primary_robot())
                    if issue:
                        self.belief.update_grasps([])
                        self.belief.clear_twin_rehearsal()
                        return {"ok": False, "error": "invalid_grasp_target", "summary": issue}
                plan_res_ok = True
                resolved_lbl = snap_obj.label if snap_obj is not None else (target_q or "target")
                plan_res_data: dict[str, Any] = {
                    "target_label": resolved_lbl,
                    "algorithm_used": preselected_grasp.planner_layer,
                    "selected_grasp": preselected_grasp.model_dump(mode="json"),
                }
            else:
                with self._vision_grasp_lock:
                    self._vision_grasp_state["stage"] = "planning"
                    self._vision_grasp_state["last_error"] = ""
                    self._vision_grasp_state["last_message"] = f"正在使用 {alg.upper()} 规划抓取姿态…"
                    self._vision_grasp_state["updated_at"] = time.time()

                plan_res = self.registry.execute_plugin(
                    "grasp.plan_candidates",
                    pctx,
                    {
                        "target": target_q,
                        "exclude_destination": excl_dest,
                        "algorithm": alg,
                        "use_sidecup": use_sidecup,
                        "use_depth_fusion": use_fusion,
                        "depth_fusion_frames": 3,
                    },
                )
                plan_res_ok = bool(plan_res.ok)
                plan_res_data = dict(plan_res.data or {})
                if not plan_res_ok:
                    with self._vision_grasp_lock:
                        self._vision_grasp_state["stage"] = "error"
                        self._vision_grasp_state["last_error"] = plan_res.summary or plan_res.error
                        self._vision_grasp_state["updated_at"] = time.time()
                    return {"ok": False, "error": plan_res.error or "plan_failed", "summary": plan_res.summary, "data": plan_res.data, "vision_grasp_session": self.get_vision_grasp_session()}

            with self._vision_grasp_lock:
                self._vision_grasp_state["stage"] = "executing"
                self._vision_grasp_state["at_observe_pose"] = False
                self._vision_grasp_state["at_home"] = False
                self._vision_grasp_state["last_message"] = f"正在执行安全抓取 ({target_q or plan_res_data.get('target_label', 'target')} · {speed_prof['label']})…"
                self._vision_grasp_state["updated_at"] = time.time()

            pick_params: dict[str, Any] = {
                "target": target_q,
                "algorithm": alg,
                "motion_speed": motion_speed,
                "max_speed_rad_s": speed_prof["transit_rad_s"],
                "use_sidecup": use_sidecup,
                "cbf_enabled": cbf_enabled,
                "tactile_guard": True,
                "return_to_observe": bool(payload.get("return_to_observe", action_mode != "pick_and_place")),
            }
            if self.belief.selected_grasp is not None:
                pick_params["grasp_id"] = self.belief.selected_grasp.grasp_id
            if payload.get("force_control_mode"):
                pick_params["force_control_mode"] = payload["force_control_mode"]
            if payload.get("force_tier"):
                pick_params["force_tier"] = payload["force_tier"]
            pick_res = self.registry.execute_plugin("grasp.execute_pick", pctx, pick_params)
            if not pick_res.ok:
                returned_obs = bool((pick_res.data or {}).get("returned_to_observe", False))
                with self._vision_grasp_lock:
                    self._vision_grasp_state["stage"] = "error"
                    self._vision_grasp_state["at_observe_pose"] = returned_obs
                    self._vision_grasp_state["at_home"] = returned_obs
                    self._vision_grasp_state["last_error"] = pick_res.summary or pick_res.error
                    self._vision_grasp_state["updated_at"] = time.time()
                return {"ok": False, "error": pick_res.error or "pick_failed", "summary": pick_res.summary, "data": pick_res.data, "vision_grasp_session": self.get_vision_grasp_session()}

            tac_warn = str((pick_res.data or {}).get("tactile_warning") or "")
            place_res_data: dict[str, Any] | None = None
            final_summary = pick_res.summary
            returned_obs_final = bool((pick_res.data or {}).get("returned_to_observe", False))
            if action_mode == "pick_and_place":
                place_res = self.registry.execute_plugin(
                    "grasp.execute_place",
                    pctx,
                    {
                        "destination": dest_q or "tray",
                        "force_tier": (pick_res.data or {}).get("force_tier"),
                        "motion_speed": motion_speed,
                        "max_speed_rad_s": speed_prof["transit_rad_s"],
                        "cbf_enabled": cbf_enabled,
                        "place_xyz_offset_m": cfg.get("place_xyz_offset_m", [0.0, 0.0, 0.0]),
                        "table_clearance_m": cfg.get("table_clearance_m"),
                        "return_to_observe": bool(payload.get("return_to_observe", True)),
                    },
                )
                if not place_res.ok:
                    with self._vision_grasp_lock:
                        self._vision_grasp_state["stage"] = "error"
                        self._vision_grasp_state["tactile_warning"] = tac_warn
                        self._vision_grasp_state["last_error"] = place_res.summary or place_res.error
                        self._vision_grasp_state["updated_at"] = time.time()
                    return {"ok": False, "error": place_res.error or "place_failed", "summary": place_res.summary, "vision_grasp_session": self.get_vision_grasp_session()}
                place_res_data = dict(place_res.data)
                returned_obs_final = bool(place_res_data.get("returned_to_observe", False))
                final_summary = f"{pick_res.summary} -> {place_res.summary}"

            self.belief.clear_twin_rehearsal()
            self.world_watcher.deactivate(clear_belief=True)
            with self._vision_grasp_lock:
                self._vision_grasp_state["active"] = False
                self._vision_grasp_state["stage"] = "done"
                self._vision_grasp_state["at_observe_pose"] = returned_obs_final
                self._vision_grasp_state["at_home"] = returned_obs_final
                self._vision_grasp_state["tactile_warning"] = tac_warn
                self._vision_grasp_state["last_error"] = ""
                self._vision_grasp_state["last_message"] = final_summary
                self._vision_grasp_state["updated_at"] = time.time()
            return {
                "ok": True,
                "dry_run": eff_mode == ExecutionMode.REAL_DRY_RUN,
                "summary": final_summary,
                "pick": pick_res.data,
                "place": place_res_data,
                "vision_grasp_session": self.get_vision_grasp_session(),
            }

    def close_vision_grasp_session(self, *, clear_detections: bool = True) -> dict[str, Any]:
        with self._vision_grasp_lock:
            cur_stage = str(self._vision_grasp_state.get("stage") or "idle")
            if cur_stage not in ("executing", "teaching_pose", "moving_observe"):
                self._vision_grasp_state["active"] = False
                self._vision_grasp_state["stage"] = "idle"
                self._vision_grasp_state["updated_at"] = time.time()
        if clear_detections and cur_stage not in ("executing", "teaching_pose", "moving_observe"):
            self.world_watcher.deactivate(clear_belief=True)
        return self.get_vision_grasp_session()

    @visual_grasp_scope()
    def vision_grasp_rehearse(self, req: dict[str, Any] | None = None) -> dict[str, Any]:
        """Plan & validate a full 3D Digital Twin pick/place ghost rehearsal without moving real motors."""
        from rebot_grasp_plugins import build_twin_grasp_rehearsal  # noqa: PLC0415

        payload = dict(req or {})
        patch: dict[str, Any] = {}
        if payload.get("target") is not None:
            patch["selected_target"] = str(payload["target"]).strip()
        if payload.get("destination") is not None:
            patch["destination"] = str(payload["destination"]).strip()
        if payload.get("mode"):
            patch["action_mode"] = str(payload["mode"]).strip().lower()
        if payload.get("algorithm"):
            patch["grasp_algorithm"] = str(payload["algorithm"]).strip().lower()
        if payload.get("motion_speed"):
            patch["motion_speed"] = str(payload["motion_speed"]).strip().lower()
        if payload.get("use_sidecup") is not None:
            patch["use_sidecup"] = bool(payload["use_sidecup"])
        cfg = self.vision_grasp_config.update(patch) if patch else self.vision_grasp_config.snapshot()

        target_q = str(cfg.get("selected_target") or payload.get("target") or "").strip()
        dest_q = str(cfg.get("destination") or payload.get("destination") or "").strip()
        action_mode = str(cfg.get("action_mode") or payload.get("mode") or "pick_only").strip().lower()
        alg = str(payload.get("algorithm") or cfg.get("grasp_algorithm") or "obb").strip().lower()
        speed_prof = resolve_motion_speed_profile(payload.get("motion_speed") or cfg.get("motion_speed"))
        use_sidecup = bool(payload["use_sidecup"]) if payload.get("use_sidecup") is not None else bool(cfg.get("use_sidecup", True))
        use_fusion = bool(payload.get("use_depth_fusion", not getattr(self.bridge, "mock_sensors", True)))
        excl_dest = dest_q.strip().lower() if action_mode == "pick_and_place" else ""
        req_gid = str(payload.get("grasp_id") or "").strip()

        with self.world_watcher.suspend("vision_grasp_rehearse"):
            pctx = PluginExecutionContext(
                bridge=self.bridge,
                belief=self.belief,
                profile=self.profile,
                vram=self.vram,
                execution_mode=ExecutionMode.REAL_DRY_RUN,
                persist_profile_fn=self.persist_profile,
                vision_config_store=self.vision_grasp_config,
            )
            if bool(payload.get("redetect", False)) or not self.belief.detected_objects:
                cls_for_det = list(cfg.get("classes") or [])
                for extra_lbl in (target_q, dest_q if action_mode == "pick_and_place" else ""):
                    clean_e = str(extra_lbl or "").strip().lower()
                    if clean_e and not clean_e.startswith("#") and not clean_e.isdigit() and clean_e not in cls_for_det:
                        cls_for_det.append(clean_e)
                det_res = self.registry.execute_plugin(
                    "perception.detect_scene",
                    pctx,
                    {
                        "cam_id": "wrist_rgbd",
                        "query": "" if (target_q.startswith("#") or not target_q) else target_q,
                        "conf_threshold": float(cfg.get("conf_threshold", 0.25)),
                        "iou_threshold": float(cfg.get("iou_threshold", 0.45)),
                        "classes": cls_for_det,
                        "use_depth_fusion": use_fusion,
                        "depth_fusion_frames": 3,
                    },
                )
                if det_res and not det_res.ok:
                    return {
                        "ok": False,
                        "error": det_res.error or "detect_failed",
                        "summary": det_res.summary,
                        "vision_grasp_session": self.get_vision_grasp_session(),
                    }
            self.registry.execute_plugin("perception.update_obstacles", pctx, {"exclude_label": target_q})

            matched_gid = self.belief.select_grasp_by_id(req_gid) if req_gid else None
            cur_sel = matched_gid or self.belief.selected_grasp
            need_replan = payload.get("replan")
            if need_replan is None:
                if matched_gid is not None:
                    need_replan = False
                elif cur_sel is None or not self.belief.grasp_candidates:
                    need_replan = True
                elif cur_sel.planner_layer != alg and not (use_sidecup and cur_sel.planner_layer == "sidecup"):
                    need_replan = True
                elif target_q:
                    tgt_obj = self.belief.get_object_by_id_or_label(target_q)
                    if tgt_obj is not None:
                        cur_tid = getattr(self.belief, "grasp_target_id", None)
                        cur_tlbl = str(getattr(self.belief, "grasp_target_label", "") or "").lower()
                        if cur_tid is not None:
                            need_replan = int(cur_tid) != int(tgt_obj.obj_id)
                        elif cur_tlbl:
                            need_replan = cur_tlbl != tgt_obj.label.lower()
                        else:
                            need_replan = False
                    else:
                        need_replan = False
                else:
                    need_replan = False

            if bool(need_replan):
                plan_res = self.registry.execute_plugin(
                    "grasp.plan_candidates",
                    pctx,
                    {
                        "target": target_q,
                        "exclude_destination": excl_dest,
                        "algorithm": alg,
                        "use_sidecup": use_sidecup,
                        "use_depth_fusion": use_fusion,
                        "depth_fusion_frames": 3,
                    },
                )
                if not plan_res.ok:
                    with self._vision_grasp_lock:
                        self._vision_grasp_state["stage"] = "error"
                        self._vision_grasp_state["last_error"] = plan_res.summary or plan_res.error
                        self._vision_grasp_state["updated_at"] = time.time()
                    return {
                        "ok": False,
                        "error": plan_res.error or "plan_failed",
                        "summary": plan_res.summary,
                        "vision_grasp_session": self.get_vision_grasp_session(),
                    }

            reh_res = build_twin_grasp_rehearsal(
                pctx,
                {
                    "target": target_q,
                    "destination": dest_q,
                    "mode": action_mode,
                    "motion_speed": speed_prof["key"],
                    "grasp_id": req_gid or (self.belief.selected_grasp.grasp_id if self.belief.selected_grasp else ""),
                    "include_observe_move": bool(payload.get("include_observe_move", False)),
                },
            )
            if not reh_res.get("ok"):
                return {
                    **reh_res,
                    "vision_grasp_session": self.get_vision_grasp_session(),
                }
            plan = reh_res["rehearsal"]
            with self._vision_grasp_lock:
                self._vision_grasp_state["active"] = True
                self._vision_grasp_state["stage"] = "rehearsed"
                self._vision_grasp_state["last_error"] = ""
                self._vision_grasp_state["last_message"] = str(reh_res.get("summary") or "已生成 3D 数字孪生全流程预演")
                self._vision_grasp_state["updated_at"] = time.time()
            return {
                "ok": True,
                "summary": str(reh_res.get("summary") or ""),
                "rehearsal": plan,
                "selected_grasp": self.belief.selected_grasp.model_dump(mode="json") if self.belief.selected_grasp else None,
                "grasp_candidates": [g.model_dump(mode="json") for g in self.belief.grasp_candidates[:16]],
                "vision_grasp_session": self.get_vision_grasp_session(),
            }

    def vision_grasp_select_grasp(self, grasp_id: str, *, rebuild_rehearsal: bool = True) -> dict[str, Any]:
        """Select a specific 6-DoF grasp candidate by grasp_id and optionally refresh Twin rehearsal."""
        matched = self.belief.select_grasp_by_id(grasp_id)
        if matched is None:
            return {
                "ok": False,
                "error": "grasp_not_found",
                "summary": f"未找到抓姿候选 {grasp_id}",
                "vision_grasp_session": self.get_vision_grasp_session(),
            }
        rehearsal: dict[str, Any] | None = None
        if rebuild_rehearsal:
            reh = self.vision_grasp_rehearse({"grasp_id": matched.grasp_id, "replan": False})
            if not reh.get("ok"):
                return reh
            rehearsal = reh.get("rehearsal")
        return {
            "ok": True,
            "summary": f"已切换至抓姿 {matched.grasp_id} ({matched.planner_layer.upper()} · score={matched.score:.2f})",
            "selected_grasp": matched.model_dump(mode="json"),
            "rehearsal": rehearsal,
            "vision_grasp_session": self.get_vision_grasp_session(),
        }

    def vision_grasp_clear_rehearsal(self) -> dict[str, Any]:
        self.belief.clear_twin_rehearsal()
        self.belief.clear_shadow_trajectory()
        with self._vision_grasp_lock:
            if self._vision_grasp_state.get("stage") == "rehearsed":
                self._vision_grasp_state["stage"] = "idle"
            self._vision_grasp_state["updated_at"] = time.time()
        return {
            "ok": True,
            "summary": "已清除 3D 孪生预演轨迹",
            "vision_grasp_session": self.get_vision_grasp_session(),
        }

    def get_twin_pointcloud_payload(self, max_points: int = 10000) -> dict[str, Any]:
        """Return workspace-cropped colored RGB-D point cloud in robot base frame as base64 Float32 + Uint8."""
        limit = max(500, min(int(max_points), 24000))
        pts_base = np.empty((0, 3), dtype=np.float32)
        cols_u8 = np.empty((0, 3), dtype=np.uint8)
        source_tag = "empty"

        def _valid_tf(T: np.ndarray | None) -> bool:
            return bool(
                T is not None
                and T.shape == (4, 4)
                and np.all(np.isfinite(T))
                and not np.allclose(T, np.eye(4), atol=1e-6)
                and abs(float(np.linalg.det(T[:3, :3])) - 1.0) < 0.1
            )

        vis_snap = self.belief.get_grasp_vis_snapshot()
        if vis_snap is not None and isinstance(vis_snap.get("points_xyz"), np.ndarray) and len(vis_snap["points_xyz"]) > 0:
            T_raw = vis_snap.get("t_cam2base")
            T_cam = np.asarray(T_raw, dtype=np.float64).reshape(4, 4) if T_raw is not None else None
            if _valid_tf(T_cam):
                assert T_cam is not None
                pts_cam = np.asarray(vis_snap["points_xyz"], dtype=np.float64)
                pts_tf = (T_cam[:3, :3] @ pts_cam.T).T + T_cam[:3, 3]
                ws = (
                    np.isfinite(pts_tf).all(axis=1)
                    & (pts_tf[:, 0] >= -0.05)
                    & (pts_tf[:, 0] <= 0.85)
                    & (pts_tf[:, 1] >= -0.55)
                    & (pts_tf[:, 1] <= 0.55)
                    & (pts_tf[:, 2] >= -0.08)
                    & (pts_tf[:, 2] <= 0.60)
                )
                if int(np.count_nonzero(ws)) >= 80:
                    pts_tf = pts_tf[ws]
                    cols_raw = vis_snap.get("colors_rgb")
                    if isinstance(cols_raw, np.ndarray) and len(cols_raw) == len(ws):
                        cols_arr = np.asarray(cols_raw[ws], dtype=np.float32)
                    else:
                        cols_arr = np.full((len(pts_tf), 3), 0.72, dtype=np.float32)
                    pts_base = pts_tf.astype(np.float32)
                    cols_u8 = np.clip(cols_arr * 255.0, 0, 255).astype(np.uint8)
                    source_tag = f"{vis_snap.get('algorithm', 'grasp')}_snapshot"

        if len(pts_base) == 0:
            max_age = None if getattr(self.bridge, "mock_sensors", True) else 2.0
            frm = self.bridge.read_camera("wrist_rgbd", max_age_s=max_age)
            if frm is not None:
                rgb, depth_m, meta = frm
                h, w = depth_m.shape[:2]
                dmin = float(getattr(meta, "depth_valid_min_m", 0.06) or 0.06)
                dmax = float(getattr(meta, "depth_valid_max_m", 1.15) or 1.15)
                valid = np.isfinite(depth_m) & (depth_m > max(0.05, dmin)) & (depth_m < min(1.25, dmax))
                vs, us = np.nonzero(valid)
                if us.size >= 80:
                    step = max(1, us.size // limit)
                    us = us[::step]
                    vs = vs[::step]
                    z = depth_m[vs, us].astype(np.float64)
                    fx = max(float(getattr(meta, "fx", 420.0) or 420.0), 1.0)
                    fy = max(float(getattr(meta, "fy", 420.0) or 420.0), 1.0)
                    cx = float(getattr(meta, "cx", w * 0.5))
                    cy = float(getattr(meta, "cy", h * 0.5))
                    x = (us.astype(np.float64) - cx) * z / fx
                    y = (vs.astype(np.float64) - cy) * z / fy
                    pts_cam = np.stack([x, y, z], axis=-1)
                    if rgb is not None and rgb.shape[:2] == (h, w):
                        cols_live = rgb[vs, us, :3].astype(np.uint8)
                    else:
                        cols_live = np.full((len(pts_cam), 3), 184, dtype=np.uint8)
                    flat16 = getattr(meta, "t_cam2base_flat16", None)
                    T_meta = np.asarray(flat16, dtype=np.float64).reshape(4, 4) if flat16 and len(flat16) == 16 else None
                    if _valid_tf(T_meta):
                        assert T_meta is not None
                        pts_tf = (T_meta[:3, :3] @ pts_cam.T).T + T_meta[:3, 3]
                        ws = (
                            np.isfinite(pts_tf).all(axis=1)
                            & (pts_tf[:, 0] >= -0.05)
                            & (pts_tf[:, 0] <= 0.85)
                            & (pts_tf[:, 1] >= -0.55)
                            & (pts_tf[:, 1] <= 0.55)
                            & (pts_tf[:, 2] >= -0.08)
                            & (pts_tf[:, 2] <= 0.60)
                        )
                        if int(np.count_nonzero(ws)) >= 80:
                            pts_base = pts_tf[ws].astype(np.float32)
                            cols_u8 = cols_live[ws]
                            source_tag = "live_rgbd"

        # Synthetic tabletop + detected objects cloud in mock/sim when hardware depth tf is unavailable
        if len(pts_base) == 0 and getattr(self.bridge, "mock_sensors", True):
            rng = np.random.default_rng(42)
            tbl_z = float(self.profile.primary_robot().safety_shield.table_z_m)
            tx = rng.uniform(0.12, 0.48, size=1400)
            ty = rng.uniform(-0.28, 0.28, size=1400)
            tz = np.full_like(tx, tbl_z) + rng.normal(0.0, 0.001, size=1400)
            pts_chunks = [np.stack([tx, ty, tz], axis=-1).astype(np.float32)]
            cols_chunks = [np.tile(np.array([[140, 152, 168]], dtype=np.uint8), (len(tx), 1))]
            color_lut = {"blue": (59, 130, 246), "red": (220, 76, 62), "green": (47, 158, 114), "yellow": (234, 179, 8)}
            for obj in self.belief.detected_objects[:8]:
                ox, oy, oz = [float(v) for v in obj.position_base_m]
                sx, sy, sz = [max(0.02, float(v)) for v in obj.size_3d_m]
                n_obj = 320
                px = ox + rng.uniform(-0.5 * sx, 0.5 * sx, size=n_obj)
                py = oy + rng.uniform(-0.5 * sy, 0.5 * sy, size=n_obj)
                pz = oz + rng.uniform(-0.5 * sz, 0.5 * sz, size=n_obj)
                pts_chunks.append(np.stack([px, py, pz], axis=-1).astype(np.float32))
                c = color_lut.get(obj.color_tag.lower(), (99, 102, 241))
                cols_chunks.append(np.tile(np.array([c], dtype=np.uint8), (n_obj, 1)))
            pts_base = np.vstack(pts_chunks)
            cols_u8 = np.vstack(cols_chunks)
            source_tag = "mock_scene"

        if len(pts_base) > limit:
            step = max(1, len(pts_base) // limit)
            pts_base = pts_base[::step][:limit]
            cols_u8 = cols_u8[::step][:limit]

        pts_bytes = np.ascontiguousarray(pts_base, dtype="<f4").tobytes()
        cols_bytes = np.ascontiguousarray(cols_u8, dtype=np.uint8).tobytes()
        return {
            "ok": True,
            "count": int(len(pts_base)),
            "frame": "base",
            "source": source_tag,
            "timestamp": time.time(),
            "positions_b64": base64.b64encode(pts_bytes).decode("ascii"),
            "colors_b64": base64.b64encode(cols_bytes).decode("ascii"),
        }

    def capture_handeye_sample(
        self,
        *,
        cam_id: str = "wrist_rgbd",
        mode: Literal["eye_in_hand", "eye_to_hand"] = "eye_in_hand",
        label: str = "calib_pose",
        marker_size_m: float | None = None,
        aruco_dict: str | None = None,
    ) -> dict[str, Any]:
        with self._handeye_lock:
            resolved_size = float(marker_size_m if marker_size_m is not None else self._handeye_session.get("marker_size_m", 0.05))
            resolved_dict = str(aruco_dict if aruco_dict is not None else self._handeye_session.get("aruco_dict", "DICT_4X4_50"))
            self._handeye_session["active"] = True
            self._handeye_session["stage"] = "calibrate"
            self._handeye_session["mode"] = mode
            self._handeye_session["cam_id"] = cam_id
        physical = self.bridge.backend_name == "real" or not self.bridge.mock_sensors
        intr = physical_camera(self.profile, cam_id, mode)[1] if physical else None
        previous = self.companion.get_calib_samples(mode=mode, cam_id=cam_id)
        locked_id = previous[0].get("marker_id") if physical and previous else None
        marker_info = None
        frm = self.bridge.read_camera(cam_id, max_age_s=None if self.bridge.mock_sensors else 2.0)
        if frm is not None:
            rgb, depth_m, meta = frm
            try:
                marker_info = detect_aruco_marker_pose(
                    rgb,
                    depth_m,
                    meta,
                    marker_size_m=resolved_size,
                    dict_name=resolved_dict, intrinsics=intr, marker_id=locked_id,
                )
            except Exception:
                marker_info = None
        st = self.bridge.read_joint_state() if physical else None
        if physical:
            if not frm:
                raise ValueError("相机无新鲜图像")
            check_capture(marker_info, st, frm[2], locked_id, previous)
            if previous and (previous[0].get("marker_size_m"), previous[0].get("dict_name")) != (resolved_size, resolved_dict):
                raise ValueError("标记参数已改变，请清空旧样本")
        self._on_handeye_live_detection(cam_id, marker_info)
        sample = self.companion.capture_calib_sample(
            label=label,
            cam_id=cam_id,
            mode=mode,
            marker_info=marker_info,
            q_act_rad=st.q_act_rad if st else None,
            tcp_pos_m=st.tcp_pos_m if st else None,
            tcp_quat_wxyz=st.tcp_quat_wxyz if st else None,
            source="manual",
        )
        return {
            "ok": True,
            "marker_detected": bool(sample.get("marker_detected", False)),
            "sample": sample,
            "companion": self.companion.snapshot(),
            "handeye_session": self.get_handeye_session(),
        }

    def solve_handeye_calib(
        self,
        *,
        mode: Literal["eye_in_hand", "eye_to_hand"] = "eye_in_hand",
        cam_id: str = "",
        compensation_m: list[float] | tuple[float, ...] = (0.0, 0.0, 0.0),
        auto_sample_if_insufficient: bool = True,
        force_save: bool = False,
        marker_size_m: float | None = None,
        aruco_dict: str | None = None,
        exclude_sample_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        resolved_mode: Literal["eye_in_hand", "eye_to_hand"] = "eye_to_hand" if mode == "eye_to_hand" else "eye_in_hand"
        resolved_cam = cam_id.strip() or ("front_rgb" if resolved_mode == "eye_to_hand" else "wrist_rgbd")
        with self._handeye_lock:
            resolved_size = float(marker_size_m if marker_size_m is not None else self._handeye_session.get("marker_size_m", 0.05))
            resolved_dict = str(aruco_dict if aruco_dict is not None else self._handeye_session.get("aruco_dict", "DICT_4X4_50"))
        cam_model, cam_serial = self._resolve_camera_meta(resolved_cam)

        is_real_mode = (self.bridge.backend_name == "real") or (not self.bridge.mock_sensors)
        if self.bridge.backend_name == "real" and self.bridge.mock_sensors:
            raise ValueError("真机标定禁止使用模拟相机")
        samples = self.companion.get_calib_samples(mode=resolved_mode, cam_id=resolved_cam)
        if exclude_sample_indices:
            excl = {int(x) for x in exclude_sample_indices}
            samples = [s for s in samples if int(s.get("sample_idx") or -1) not in excl]
        if not is_real_mode and len(samples) < 4 and auto_sample_if_insufficient:
            for idx in range(4 - len(samples)):
                self.companion.capture_calib_sample(
                    label=f"auto_{'eth' if resolved_mode == 'eye_to_hand' else 'eih'}_pose_{idx + 1}",
                    cam_id=resolved_cam,
                    mode=resolved_mode,
                    source="manual",
                )
            samples = self.companion.get_calib_samples(mode=resolved_mode, cam_id=resolved_cam)

        if len(samples) < 4:
            raise ValueError(
                f"{'眼在手外' if resolved_mode == 'eye_to_hand' else '眼在手上'}手眼标定 ({resolved_cam}) 至少需要 4 组位姿样本（当前 {len(samples)} 组），请移动机械臂至不同非共面位姿并采集"
            )

        aruco_samples = [
            s for s in samples if s.get("marker_detected") and "marker_cam_xyz" in s and "tcp_pos_m" in s
        ]
        comp_list = list(compensation_m)
        comp_tuple = (
            float(comp_list[0]) if len(comp_list) > 0 else 0.0,
            float(comp_list[1]) if len(comp_list) > 1 else 0.0,
            float(comp_list[2]) if len(comp_list) > 2 else 0.0,
        )

        # Compute link6->tcp transform if Pinocchio dynamics model is available
        t_l6_g = None
        if resolved_mode == "eye_in_hand":
            try:
                from rebot_calib_plugins.plugin_entry import _build_pinocchio_model
                import pinocchio as pin

                dyn = _build_pinocchio_model(self.profile.primary_robot())
                if dyn.model.existFrame("link6") and dyn.model.existFrame("gripper_end"):
                    with dyn._lock:
                        qz = pin.neutral(dyn.model)
                        pin.forwardKinematics(dyn.model, dyn.data, qz)
                        pin.updateFramePlacements(dyn.model, dyn.data)
                        oMf_l6 = dyn.data.oMf[dyn.model.getFrameId("link6")]
                        oMf_tcp = dyn.data.oMf[dyn.model.getFrameId("gripper_end")]
                        t_l6_g = np.asarray((oMf_l6.inverse() * oMf_tcp).homogeneous, dtype=np.float64)
            except Exception:
                t_l6_g = None

        if len(aruco_samples) >= 4:
            marker_source = data_source = "real_aruco_3d" if self.bridge.backend_name=="real" else "sim_synthetic"
            if is_real_mode:
                force_save = False
            has_quats = all("marker_cam_quat_wxyz" in s and "tcp_quat_wxyz" in s for s in aruco_samples)
            if resolved_mode == "eye_in_hand" and has_quats:
                try:
                    res = solve_handeye_eih_axxb(
                        aruco_samples,
                        cam_id=resolved_cam,
                        compensation_m=comp_tuple,
                        data_source=data_source,
                        force_save=force_save,
                        t_link6_to_tcp_4x4=t_l6_g,
                        camera_model=cam_model,
                        camera_serial=cam_serial,
                        marker_size_m=resolved_size,
                        aruco_dict=resolved_dict,
                    )
                except ValueError as exc:
                    raise ValueError(f"AX=XB 手眼求解失败: {exc}") from exc
            elif resolved_mode == "eye_to_hand" and has_quats:
                intr = physical_camera(self.profile, resolved_cam, resolved_mode)[1] if is_real_mode else None
                if is_real_mode and any((s.get("marker_id"), s.get("marker_size_m"), s.get("dict_name"), s.get("intrinsics"))
                    != (aruco_samples[0]["marker_id"], resolved_size, resolved_dict, intr) for s in aruco_samples):
                    raise ValueError("标记 ID、尺寸、字典或内参不一致，请重新采集")
                res = solve_handeye_eth_axxb(aruco_samples, cam_id=resolved_cam, compensation_m=comp_tuple,
                    data_source=data_source, force_save=False, camera_model=cam_model, camera_serial=cam_serial,
                    marker_size_m=resolved_size, aruco_dict=resolved_dict, intrinsics=intr)
            else:
                raise ValueError("手眼标定需要完整的标记和末端旋转姿态，请重新采集")
            samples_used = len(aruco_samples)
        else:
            if is_real_mode:
                raise ValueError(
                    f"真机/实机相机模式下拒绝合成假标定：相机 {resolved_cam} 当前仅检测到 {len(aruco_samples)}/4 组有效 ArUco 标定板样本。"
                    f"请确保 4x4 ArUco 标定板（{resolved_size*1000:.0f}mm）在画面中清晰可见，移动机械臂至 >=4 组不同姿态分别点击采集后再求解"
                )
            marker_source = "sim_synthetic"
            data_source = "sim_synthetic"
            n = max(4, len(samples))
            if resolved_mode == "eye_to_hand":
                rng = np.random.default_rng(31 if "front" in resolved_cam else 47)
                pts_cam = np.array(
                    [
                        [
                            0.14 * np.cos(i * 1.15) - 0.02,
                            0.11 * np.sin(i * 1.15) + 0.03 * ((i % 2) - 0.5),
                            0.58 + 0.06 * (i % 3),
                        ]
                        for i in range(n)
                    ],
                    dtype=np.float64,
                )
                if "side" in resolved_cam:
                    R_true = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
                    t_true = np.array([0.28, -0.76, 0.46], dtype=np.float64)
                else:
                    R_true = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
                    t_true = np.array([0.82, 0.02, 0.52], dtype=np.float64)
                pts_target = (R_true @ pts_cam.T).T + t_true + rng.normal(0.0, 0.0014, size=pts_cam.shape)
                res = solve_handeye_eye_to_hand(
                    pts_cam,
                    pts_target,
                    cam_id=resolved_cam,
                    compensation_m=comp_tuple,
                    data_source=data_source,
                    force_save=force_save,
                    camera_model=cam_model,
                    camera_serial=cam_serial,
                    marker_size_m=resolved_size,
                    aruco_dict=resolved_dict,
                )
            else:
                rng = np.random.default_rng(23)
                pts_cam = np.array(
                    [
                        [0.05 * np.cos(i * 1.1) + 0.02, 0.05 * np.sin(i * 1.1) - 0.01, 0.24 + 0.03 * (i % 3)]
                        for i in range(n)
                    ],
                    dtype=np.float64,
                )
                t_true = np.array([0.063, -0.010, 0.079], dtype=np.float64)
                pts_target = pts_cam + t_true + rng.normal(0.0, 0.0012, size=pts_cam.shape)
                res = solve_handeye_rigid(
                    pts_cam,
                    pts_target,
                    cam_id=resolved_cam,
                    mode="eye_in_hand",
                    compensation_m=comp_tuple,
                    data_source=data_source,
                    force_save=force_save,
                    camera_model=cam_model,
                    camera_serial=cam_serial,
                    marker_size_m=resolved_size,
                    aruco_dict=resolved_dict,
                )
            samples_used = len(pts_cam)

        cstatus = self.profile.primary_robot().calibration_status
        persisted = False
        if res.saved_to_shared or (res.calibrated and data_source == "sim_synthetic"):
            if data_source == "sim_synthetic":
                if self.bridge.backend_name != "real":
                    cstatus.handeye_stale = False
            elif not bind_handeye(self.profile, res):
                if res.mode == "eye_in_hand":
                    cstatus.handeye_stale = True
            elif res.mode == "eye_in_hand":
                cstatus.handeye_stale = False
            self.bridge.reload_handeye(resolved_cam)
            persisted = self.persist_profile()
        mat_rounded = [[round(float(v), 5) for v in row] for row in res.transform_4x4.tolist()]
        comp_snap = self.companion.snapshot()
        eval_dict = res.evaluation or {}
        out_payload = {
            "ok": res.calibrated,
            "calibrated": res.calibrated,
            "mode": res.mode,
            "cam_id": resolved_cam,
            "transform_name": res.transform_name,
            "transform_4x4": mat_rounded,
            "marker_source": marker_source,
            "data_source": data_source,
            "samples_used": samples_used,
            "handeye_samples_by_mode": comp_snap.get("calib_sample_counts_by_mode", {}),
            "handeye_samples_by_cam": comp_snap.get("calib_sample_counts_by_cam", {}),
            "aruco_detected_by_cam": comp_snap.get("aruco_detected_counts_by_cam", {}),
            "handeye_calibrations": load_saved_handeye_summary(),
            "residual_pos_rmse_m": round(res.residual_pos_rmse_m, 6),
            "residual_rot_rmse_deg": round(res.residual_rot_rmse_deg, 4),
            "grade": res.grade,
            "verdict_label": str(eval_dict.get("verdict_label") or ""),
            "evaluation": eval_dict,
            "saved_to_shared": res.saved_to_shared,
            "protected_existing": res.protected_existing,
            "shared_dir": str(get_shared_handeye_dir()),
            "shared_file_path": str(res.shared_file_path) if res.shared_file_path else "",
            "registry_path": str(res.registry_path) if res.registry_path else "",
            "t_cam2tcp_4x4": [[round(float(v), 5) for v in row] for row in res.t_cam2tcp_4x4.tolist()],
            "t_cam2link6_4x4": (
                [[round(float(v), 5) for v in row] for row in res.t_cam2link6_4x4.tolist()]
                if res.t_cam2link6_4x4 is not None
                else None
            ),
            "t_cam2base_4x4": (
                [[round(float(v), 5) for v in row] for row in res.t_cam2base_4x4.tolist()]
                if res.t_cam2base_4x4 is not None
                else None
            ),
            "snapshot_path": str(res.snapshot_path) if res.snapshot_path else "",
            "profile_persisted": persisted,
            "calibration_status": cstatus.model_dump(mode="json"),
        }
        with self._handeye_lock:
            self._handeye_session["last_result"] = out_payload
        return out_payload

    def clear_handeye_samples(self, *, mode: str | None = None, cam_id: str | None = None) -> dict[str, Any]:
        removed = self.companion.clear_calib_samples(mode=mode, cam_id=cam_id)
        with self._handeye_lock:
            self._handeye_session["last_result"] = None
        comp_snap = self.companion.snapshot()
        return {
            "ok": True,
            "removed": removed,
            "handeye_samples": comp_snap["calib_sample_count"],
            "handeye_samples_by_mode": comp_snap.get("calib_sample_counts_by_mode", {}),
            "handeye_samples_by_cam": comp_snap.get("calib_sample_counts_by_cam", {}),
        }

    # ── Pure Interactive Gravity-Compensation Test & Live Scale Tuning ──────
    def _clear_gravity_test_state(self) -> None:
        with self._gravity_test_lock:
            self._gravity_test_active = False
            self._gravity_test_anchor_q_rad = None

    def get_gravity_comp_test_status(self) -> dict[str, Any]:
        robot = self.profile.primary_robot()
        js = self.bridge.read_joint_state() or self.belief.joint_state
        sf = self.bridge.get_safety_status()
        cur_q_rad = [float(x) for x in js.q_act_rad[:6]]
        cur_q_deg = [round(float(np.degrees(x)), 2) for x in cur_q_rad]
        dq_deg_s = [round(float(np.degrees(x)), 2) for x in js.dq_act_rad_s[:6]]
        max_dq_deg_s = round(max((abs(v) for v in dq_deg_s), default=0.0), 2)

        with self._gravity_test_lock:
            if self._gravity_test_active and (
                sf.active_mode != ControlMode.FREE_TEACH
                or sf.estop_latched
                or sf.m6_fault_latched
                or (self.bridge.backend_name == "real" and not sf.motors_enabled)
            ):
                self._gravity_test_active = False
                self._gravity_test_anchor_q_rad = None

            active = bool(self._gravity_test_active)
            if not active:
                release_state = "locked"
                release_drift_deg = 0.0
                release_worst_joint = ""
            elif max_dq_deg_s > 4.0 or self._gravity_test_anchor_q_rad is None:
                self._gravity_test_anchor_q_rad = list(cur_q_rad)
                self._gravity_test_settled_since = time.monotonic()
                release_state = "moving"
                release_drift_deg = 0.0
                release_worst_joint = ""
            else:
                deltas_deg = [
                    abs(float(np.degrees(cur_q_rad[i] - self._gravity_test_anchor_q_rad[i])))
                    for i in range(6)
                ]
                worst_i = int(np.argmax(deltas_deg)) if deltas_deg else 0
                release_drift_deg = round(float(deltas_deg[worst_i]) if deltas_deg else 0.0, 2)
                release_worst_joint = f"J{worst_i + 1}"
                if release_drift_deg > 2.5:
                    release_state = "drifting"
                elif release_drift_deg <= 1.5 and max_dq_deg_s <= 2.0:
                    release_state = "holding_stable"
                else:
                    release_state = "settling"

            cur_scale = [round(float(x), 4) for x in robot.mit_v15.gravity_ff_scale[:6]]
            cur_bias = [round(float(x), 4) for x in robot.mit_v15.gravity_ff_bias_nm[:6]]
            cur_pdelta = [round(float(x), 5) for x in robot.mit_v15.gravity_payload_delta_inertial[:4]]
            cur_sdelta = [round(float(x), 6) for x in robot.mit_v15.gravity_static_delta]
            cur_sdelta_hash = str(robot.mit_v15.gravity_static_delta_hash or "")
            saved_scale = list(self._gravity_test_saved_scale)
            saved_bias = list(self._gravity_test_saved_bias)
            saved_pdelta = list(self._gravity_test_saved_payload_delta)
            saved_sdelta = list(self._gravity_test_saved_static_delta)
            has_unsaved = any(
                abs(cur_scale[i] - saved_scale[i]) > 1e-4 or abs(cur_bias[i] - saved_bias[i]) > 1e-4
                for i in range(6)
            ) or any(abs(cur_pdelta[i] - saved_pdelta[i]) > 1e-5 for i in range(4)) or (cur_sdelta != saved_sdelta)

        return {
            "ok": True,
            "active": active,
            "free_teach_active": bool(sf.active_mode == ControlMode.FREE_TEACH),
            "motors_enabled": bool(sf.motors_enabled),
            "estop_latched": bool(sf.estop_latched or sf.m6_fault_latched),
            "active_mode": int(sf.active_mode),
            "gravity_ff_scale": cur_scale,
            "saved_gravity_ff_scale": saved_scale,
            "gravity_ff_bias_nm": cur_bias,
            "saved_gravity_ff_bias_nm": saved_bias,
            "gravity_payload_delta_inertial": cur_pdelta,
            "saved_gravity_payload_delta_inertial": saved_pdelta,
            "gravity_static_delta_active": bool(cur_sdelta),
            "gravity_static_delta_hash": cur_sdelta_hash,
            "gravity_model_mode": str(getattr(robot.mit_v15, "gravity_model_mode", "legacy")),
            "gravity_static_base_active": bool(
                getattr(robot.mit_v15, "gravity_model_mode", "legacy") == "static_base_v2"
                and getattr(robot.mit_v15, "gravity_static_base_cols", [])
            ),
            "gravity_static_base_hash": str(getattr(robot.mit_v15, "gravity_static_base_hash", "") or ""),
            "dynamics_identified_enable": bool(getattr(robot.mit_v15, "dynamics_identified_enable", False)),
            "pi_phys_active": bool(
                getattr(robot.mit_v15, "dynamics_identified_enable", False)
                and len(getattr(robot.mit_v15, "dynamics_pi_phys", [])) == 60
            ),
            "dynamics_coulomb_nm": [round(float(x), 4) for x in getattr(robot.mit_v15, "dynamics_coulomb_nm", [0.0] * 6)[:6]],
            "dynamics_viscous_nms_rad": [round(float(x), 4) for x in getattr(robot.mit_v15, "dynamics_viscous_nms_rad", [0.0] * 6)[:6]],
            "free_teach_fric_assist_scale": round(float(getattr(robot.mit_v15, "free_teach_fric_assist_scale", 0.0)), 4),
            "free_teach_fric_v0_rad_s": round(float(getattr(robot.mit_v15, "free_teach_fric_v0_rad_s", 0.10)), 4),
            "traj_dyn_ff_enable": bool(getattr(robot.mit_v15, "traj_dyn_ff_enable", False)),
            "traj_dyn_ff_scale": round(float(getattr(robot.mit_v15, "traj_dyn_ff_scale", 0.85)), 4),
            "traj_fric_ff_scale": round(float(getattr(robot.mit_v15, "traj_fric_ff_scale", 0.35)), 4),
            "has_unsaved_changes": has_unsaved,
            "gravity_stale": bool(robot.calibration_status.gravity_stale),
            "current_q_deg": cur_q_deg,
            "dq_deg_s": dq_deg_s,
            "max_dq_deg_s": max_dq_deg_s,
            "release_drift_deg": release_drift_deg,
            "release_worst_joint": release_worst_joint,
            "release_state": release_state,
            "guard_reason": str(getattr(sf, "free_teach_guard_reason", "") or ""),
            "guard_message": _format_free_teach_guard_message(getattr(sf, "free_teach_guard_reason", "")),
            "last_updated_utc": str(robot.calibration_status.last_updated_utc or ""),
        }

    def enter_gravity_comp_test(self) -> dict[str, Any]:
        sf = self.bridge.get_safety_status()
        if sf.estop_latched or sf.m6_fault_latched:
            raise ValueError("急停或 M6 安全监督已锁存，请先解除急停后再开启重力补偿测试")
        if self.bridge.backend_name == "real" and not sf.motors_enabled:
            raise ValueError("实机 48V 电机未使能，请先确认安全后使能电机，再开启重力补偿测试")
        if self.bridge.backend_name == "real" and self.profile.primary_robot().calibration_status.gravity_stale:
            raise ValueError("当前装配重力补偿待复核（gravity_stale=True），请先在标定中心完成一阶段重力标定与悬停验证后再进入自由拖动测试")

        # Ensure conflicting streaming controllers & kinesthetic recording stay stopped
        self.palm_v14.stop()
        self.twin_v15.close()
        self.teleop_hw.stop_stream()
        self._stop_cartesian_impedance_if_active()
        self._stop_tcp_pivot_if_active()
        teach_status = self.teach.status_dict()
        if teach_status["legacy_mode"]:
            self.teach.stop_and_save()
        elif teach_status["state"] != "idle":
            raise ValueError("请先结束交互式示教或回放")

        robot = self.profile.primary_robot()
        cur_scale = [round(float(x), 4) for x in robot.mit_v15.gravity_ff_scale[:6]]
        cur_bias = [round(float(x), 4) for x in robot.mit_v15.gravity_ff_bias_nm[:6]]
        cur_pdelta = [round(float(x), 5) for x in robot.mit_v15.gravity_payload_delta_inertial[:4]]
        cur_sdelta = [round(float(x), 6) for x in robot.mit_v15.gravity_static_delta]
        cur_sdelta_hash = str(robot.mit_v15.gravity_static_delta_hash or "")
        self.bridge.set_gravity_scale(
            cur_scale,
            gravity_ff_bias_nm=cur_bias,
            gravity_payload_delta_inertial=cur_pdelta,
            gravity_static_delta=cur_sdelta,
            gravity_static_delta_hash=cur_sdelta_hash,
            gravity_model_mode=str(getattr(robot.mit_v15, "gravity_model_mode", "legacy")),
            gravity_static_base_cols=list(getattr(robot.mit_v15, "gravity_static_base_cols", [])),
            gravity_static_base_params=list(getattr(robot.mit_v15, "gravity_static_base_params", [])),
            gravity_static_base_offset_nm=list(getattr(robot.mit_v15, "gravity_static_base_offset_nm", [0.0] * 6)),
            gravity_static_base_hash=str(getattr(robot.mit_v15, "gravity_static_base_hash", "") or ""),
            gravity_stale=bool(robot.calibration_status.gravity_stale),
        )
        self.bridge.set_free_teach(True, holder="gravity_comp_interactive")
        js = self.bridge.read_joint_state() or self.belief.joint_state
        with self._gravity_test_lock:
            self._gravity_test_active = True
            self._gravity_test_anchor_q_rad = [float(x) for x in js.q_act_rad[:6]]
            self._gravity_test_settled_since = time.monotonic()

        log_hub_event(
            "calibration",
            "gravity_comp_test_entered",
            level="INFO",
            summary=f"Entered interactive gravity-compensation float test (scale={cur_scale})",
            data={"gravity_ff_scale": cur_scale},
        )
        return self.get_gravity_comp_test_status()

    def exit_gravity_comp_test(self) -> dict[str, Any]:
        try:
            self.bridge.set_free_teach(False)
        finally:
            self._clear_gravity_test_state()
        log_hub_event(
            "calibration",
            "gravity_comp_test_exited",
            level="INFO",
            summary="Exited interactive gravity-compensation test -> HOLD_GRAVITY",
        )
        return self.get_gravity_comp_test_status()

    def release_interactive_gravity_if_active(self, reason: str = "task_graph") -> bool:
        """Auto-exit interactive gravity-comp / vision-pose FREE_TEACH before launching a motion task graph."""
        sf = self.bridge.get_safety_status()
        holder = str(getattr(sf.active_lease, "holder", "") or "")
        with self._gravity_test_lock:
            grav_active = bool(self._gravity_test_active)
        with self._vision_grasp_lock:
            vg_drag_active = bool(self._vision_grasp_state.get("pose_drag_active", False))
        if vg_drag_active or (sf.active_mode == ControlMode.FREE_TEACH and holder == "vision_grasp_pose"):
            try:
                self.bridge.set_free_teach(False)
            finally:
                with self._vision_grasp_lock:
                    self._vision_grasp_state["pose_drag_active"] = False
                    if self._vision_grasp_state.get("stage") == "teaching_pose":
                        self._vision_grasp_state["stage"] = "idle"
            if self.bridge.backend_name == "real":
                time.sleep(0.18)
            log_hub_event(
                "vision_grasp",
                "vision_grasp_pose_drag_auto_released",
                level="INFO",
                summary=f"Auto-exited vision_grasp_pose FREE_TEACH -> HOLD_GRAVITY before {reason}",
                data={"reason": reason},
            )
            return True
        if grav_active or (sf.active_mode == ControlMode.FREE_TEACH and holder == "gravity_comp_interactive"):
            self.exit_gravity_comp_test()
            if self.bridge.backend_name == "real":
                time.sleep(0.18)
            log_hub_event(
                "calibration",
                "gravity_comp_auto_released",
                level="INFO",
                summary=f"Auto-exited interactive gravity-comp FREE_TEACH -> HOLD_GRAVITY before {reason}",
                data={"reason": reason},
            )
            return True
        if sf.active_mode == ControlMode.CARTESIAN_IMPEDANCE:
            self.stop_cartesian_impedance()
            if self.bridge.backend_name == "real":
                time.sleep(0.18)
            log_hub_event(
                "force_control",
                "cartesian_impedance_auto_released",
                level="INFO",
                summary=f"Auto-exited CARTESIAN_IMPEDANCE -> HOLD_GRAVITY before {reason}",
                data={"reason": reason},
            )
            return True
        if sf.active_mode == ControlMode.TCP_PIVOT:
            self.stop_tcp_pivot(return_to_anchor=False)
            if self.bridge.backend_name == "real":
                time.sleep(0.18)
            log_hub_event(
                "tcp_pivot",
                "tcp_pivot_auto_released",
                level="INFO",
                summary=f"Auto-exited TCP_PIVOT -> HOLD_GRAVITY before {reason}",
                data={"reason": reason},
            )
            return True
        if sf.active_mode == ControlMode.FREE_TEACH and holder and holder not in ("gravity_comp_interactive", "vision_grasp_pose"):
            raise ValueError(
                f"当前机械臂正处于 '{holder}' 自由拖动/示教模式，无法直接启动任务图；请先停止示教或退出自由拖动后再试"
            )
        return False

    def _stop_cartesian_impedance_if_active(self) -> None:
        try:
            sf = self.bridge.get_safety_status()
            if sf.active_mode == ControlMode.CARTESIAN_IMPEDANCE:
                self.bridge.set_cartesian_impedance(False)
        except Exception:
            pass

    def _stop_tcp_pivot_if_active(self) -> None:
        try:
            sf = self.bridge.get_safety_status()
            if sf.active_mode == ControlMode.TCP_PIVOT:
                self.bridge.set_tcp_pivot(False)
        except Exception:
            pass

    def _sync_calibrated_dynamics_to_l0(self) -> None:
        robot = self.profile.primary_robot()
        mit = robot.mit_v15
        cur_scale = [round(float(x), 4) for x in mit.gravity_ff_scale[:6]]
        cur_bias = [round(float(x), 4) for x in mit.gravity_ff_bias_nm[:6]]
        cur_pdelta = [round(float(x), 5) for x in mit.gravity_payload_delta_inertial[:4]]
        cur_sdelta = [round(float(x), 6) for x in mit.gravity_static_delta]
        cur_sdelta_hash = str(mit.gravity_static_delta_hash or "")
        self.bridge.set_gravity_scale(
            cur_scale,
            gravity_ff_bias_nm=cur_bias,
            gravity_payload_delta_inertial=cur_pdelta,
            gravity_static_delta=cur_sdelta,
            gravity_static_delta_hash=cur_sdelta_hash,
            gravity_model_mode=str(getattr(mit, "gravity_model_mode", "legacy")),
            gravity_static_base_cols=list(getattr(mit, "gravity_static_base_cols", [])),
            gravity_static_base_params=list(getattr(mit, "gravity_static_base_params", [])),
            gravity_static_base_offset_nm=list(getattr(mit, "gravity_static_base_offset_nm", [0.0] * 6)),
            gravity_static_base_hash=str(getattr(mit, "gravity_static_base_hash", "") or ""),
            gravity_stale=bool(robot.calibration_status.gravity_stale),
        )
        self.bridge.set_dynamics_model(
            dynamics_identified_enable=bool(getattr(mit, "dynamics_identified_enable", False)),
            dynamics_pi_phys=list(getattr(mit, "dynamics_pi_phys", [])),
            dynamics_pi_phys_hash=str(getattr(mit, "dynamics_pi_phys_hash", "") or ""),
            dynamics_coulomb_nm=list(getattr(mit, "dynamics_coulomb_nm", [0.0] * 6)),
            dynamics_viscous_nms_rad=list(getattr(mit, "dynamics_viscous_nms_rad", [0.0] * 6)),
            dynamics_coulomb_v0_rad_s=float(getattr(mit, "dynamics_coulomb_v0_rad_s", 0.05)),
            free_teach_fric_assist_scale=float(getattr(mit, "free_teach_fric_assist_scale", 0.0)),
            free_teach_fric_v0_rad_s=float(getattr(mit, "free_teach_fric_v0_rad_s", 0.10)),
        )

    def get_cartesian_impedance_status(self) -> dict[str, Any]:
        robot = self.profile.primary_robot()
        st = self.bridge.get_cartesian_impedance_status()
        if not isinstance(st, dict):
            st = {"ok": False, "active": False}
        guard_reason = str(st.get("guard_reason", "") or "")
        st["guard_message"] = _format_impedance_guard_message(guard_reason)
        st["gravity_model_mode"] = str(getattr(robot.mit_v15, "gravity_model_mode", "legacy"))
        st["dynamics_identified_enable"] = bool(getattr(robot.mit_v15, "dynamics_identified_enable", False))
        st["gravity_stale"] = bool(robot.calibration_status.gravity_stale)
        fc = [round(float(x), 4) for x in getattr(robot.mit_v15, "dynamics_coulomb_nm", [0.0] * 6)[:6]]
        st["dynamics_coulomb_nm"] = fc
        st["coulomb_calibrated"] = any(abs(x) > 1e-5 for x in fc)
        st["fric_source"] = "calibrated" if st["coulomb_calibrated"] else "nominal_b601_rs"
        return st

    def start_cartesian_impedance(
        self,
        cfg: dict[str, Any] | None = None,
        *,
        move_to_home: bool = True,
    ) -> dict[str, Any]:
        """Enter Cartesian impedance; by default first glide to HOME so the equilibrium is the HOME pose."""
        sf = self.bridge.get_safety_status()
        if sf.estop_latched or sf.m6_fault_latched:
            raise ValueError("急停或 M6 安全监督已锁存，请先解除急停后再开启笛卡尔阻抗控制")
        if self.bridge.backend_name == "real" and not sf.motors_enabled:
            raise ValueError("实机 48V 电机未使能，请先确认安全后使能电机，再开启笛卡尔阻抗控制")
        if self.bridge.backend_name == "real" and self.profile.primary_robot().calibration_status.gravity_stale:
            raise ValueError("当前装配重力补偿待复核（gravity_stale=True），请先在标定中心完成一阶段重力标定与悬停验证后再开启笛卡尔阻抗控制")

        self.palm_v14.stop()
        self.twin_v15.close()
        self.teleop_hw.stop_stream()
        self._clear_gravity_test_state()
        self._stop_tcp_pivot_if_active()
        teach_status = self.teach.status_dict()
        if teach_status["legacy_mode"]:
            self.teach.stop_and_save()
        elif teach_status["state"] != "idle":
            raise ValueError("请先结束交互式示教或回放")
        elif sf.active_mode == ControlMode.FREE_TEACH:
            self.bridge.set_free_teach(False)

        self._sync_calibrated_dynamics_to_l0()
        home_move: dict[str, Any] | None = None
        if move_to_home:
            home_move = self._move_home_before_impedance()
        self.bridge.set_cartesian_impedance(True, config=cfg or None, holder="cartesian_impedance")
        res = self.get_cartesian_impedance_status()
        res["home_move"] = home_move
        log_hub_event(
            "force_control",
            "cartesian_impedance_started",
            level="INFO",
            summary=f"Started Cartesian impedance (submode={(res.get('config') or {}).get('submode')}, preset={(res.get('config') or {}).get('preset')})",
            data={"config": res.get("config")},
        )
        return res

    def _move_home_before_impedance(self) -> dict[str, Any]:
        """Release any running impedance lease and glide to HOME (<=0.30 rad/s); raise if not arrived."""
        self._stop_cartesian_impedance_if_active()
        self._stop_tcp_pivot_if_active()
        log_hub_event(
            "force_control",
            "cartesian_impedance_homing",
            level="INFO",
            summary="Moving to HOME before entering Cartesian impedance",
            data={"home_joints_rad": self.bridge.home_joints_rad()},
        )
        res = self.bridge.move_to_home_smooth(holder="cartesian_impedance_home", max_speed_rad_s=0.30)
        if not res.get("ok"):
            err = res.get("error") or "unknown"
            raise ValueError(
                f"回到 HOME 位姿失败（{err}，残余误差 {res.get('final_joint_err_rad')} rad），"
                "机械臂已保持重力补偿锁紧，未开启笛卡尔阻抗；请检查急停/障碍后重试"
            )
        return res

    def update_cartesian_impedance(self, cfg: dict[str, Any], *, recenter: bool = False) -> dict[str, Any]:
        self.bridge.update_cartesian_impedance(cfg, recenter=recenter)
        return self.get_cartesian_impedance_status()

    def recenter_cartesian_impedance(self) -> dict[str, Any]:
        self.bridge.recenter_cartesian_impedance()
        return self.get_cartesian_impedance_status()

    def stop_cartesian_impedance(self) -> dict[str, Any]:
        self.bridge.set_cartesian_impedance(False)
        log_hub_event(
            "force_control",
            "cartesian_impedance_stopped",
            level="INFO",
            summary="Exited CARTESIAN_IMPEDANCE -> HOLD_GRAVITY",
        )
        return self.get_cartesian_impedance_status()

    def get_tcp_pivot_status(self) -> dict[str, Any]:
        st = self.bridge.get_tcp_pivot_status()
        if not isinstance(st, dict):
            return {"ok": False, "active": False}
        return st

    def start_tcp_pivot(
        self,
        cfg: dict[str, Any] | None = None,
        *,
        move_to_home: bool = False,
    ) -> dict[str, Any]:
        """Enter L0 200 Hz closed-loop fixed-TCP multi-pose mode anchored at current physical TCP."""
        if self.bridge.backend_name == "real" and self.twin_v15.is_active:
            raise ValueError("孪生遥控期间请使用定点旋转并按住执行")
        sf = self.bridge.get_safety_status()
        if sf.estop_latched or sf.m6_fault_latched:
            raise ValueError("急停或 M6 安全监督已锁存，请先解除急停后再开启 TCP 定点多姿态运动")
        if self.bridge.backend_name == "real" and not sf.motors_enabled:
            raise ValueError("实机 48V 电机未使能，请先确认安全后使能电机，再开启 TCP 定点多姿态运动")

        self.palm_v14.stop()
        self.twin_v15.close()
        self.teleop_hw.stop_stream()
        self._clear_gravity_test_state()
        self._stop_cartesian_impedance_if_active()
        self._stop_tcp_pivot_if_active()
        teach_status = self.teach.status_dict()
        if teach_status["legacy_mode"]:
            self.teach.stop_and_save()
        elif teach_status["state"] != "idle":
            raise ValueError("请先结束交互式示教或回放")
        elif sf.active_mode == ControlMode.FREE_TEACH:
            self.bridge.set_free_teach(False)

        self._sync_calibrated_dynamics_to_l0()
        home_move: dict[str, Any] | None = None
        if move_to_home:
            robot = self.profile.primary_robot()
            home_q = [float(x) for x in (robot.home_joints_rad or self.bridge.home_joints_rad())]
            home_move = self.bridge.stream_joint_trajectory(
                [home_q] * 40,
                gripper_deg=float(robot.end_effector.closed_deg),
                holder="tcp_pivot_ready",
                mode=ControlMode.TRAJ_TRACK,
                max_speed_rad_s=0.35,
                dt_s=0.025,
                wait_for_arrival=True,
                arrival_tol_rad=0.03,
            )
            if not home_move.get("ok"):
                err = home_move.get("error") or "unknown"
                raise ValueError(f"移动到就绪锚点失败（{err}），已取消启动 TCP 定点运动")

        res = self.bridge.set_tcp_pivot(True, config=cfg or None, holder="tcp_pivot")
        res = {**res, "home_move": home_move}
        tel = res.get("telemetry") or {}
        cfg_eff = res.get("config") or {}
        log_hub_event(
            "tcp_pivot",
            "tcp_pivot_started",
            level="INFO",
            summary=(
                f"Started L0 TCP_PIVOT (preset={cfg_eff.get('preset')}, pattern={cfg_eff.get('pattern')}, "
                f"offset_xyz_m={cfg_eff.get('tcp_offset_xyz_m')}, anchor={tel.get('anchor_pos_m')})"
            ),
            data={
                "config": cfg_eff,
                "anchor_pos_m": tel.get("anchor_pos_m"),
                "trace_file": tel.get("trace_file", ""),
            },
        )
        return res

    def update_tcp_pivot(self, cfg: dict[str, Any], *, recenter: bool = False) -> dict[str, Any]:
        res = self.bridge.update_tcp_pivot(cfg, recenter=recenter)
        log_hub_event(
            "tcp_pivot",
            "tcp_pivot_updated",
            level="INFO",
            summary=f"Updated L0 TCP_PIVOT params ({', '.join(sorted(cfg.keys()))}, recenter={recenter})",
            data={"patch": cfg, "recenter": recenter, "config": res.get("config")},
        )
        return res

    def recenter_tcp_pivot(self) -> dict[str, Any]:
        res = self.bridge.recenter_tcp_pivot()
        tel = res.get("telemetry") or {}
        log_hub_event(
            "tcp_pivot",
            "tcp_pivot_recentered",
            level="INFO",
            summary=f"Recentered TCP_PIVOT anchor={tel.get('anchor_pos_m')}",
            data={"anchor_pos_m": tel.get("anchor_pos_m")},
        )
        return res

    def toggle_tcp_pivot_pause(self, running: bool | None = None) -> dict[str, Any]:
        res = self.bridge.toggle_tcp_pivot_pause(running=running)
        tel = res.get("telemetry") or {}
        log_hub_event(
            "tcp_pivot",
            "tcp_pivot_toggled",
            level="INFO",
            summary=f"TCP_PIVOT state -> {tel.get('state')}",
            data={"state": tel.get("state"), "actual_err_max_mm": tel.get("actual_err_max_mm")},
        )
        return res

    def stop_tcp_pivot(self, *, return_to_anchor: bool = True) -> dict[str, Any]:
        res = self.bridge.stop_tcp_pivot(return_to_anchor=return_to_anchor)
        tel = res.get("telemetry") or {}
        log_hub_event(
            "tcp_pivot",
            "tcp_pivot_stopped",
            level="INFO",
            summary=(
                f"Stopped L0 TCP_PIVOT (return_to_anchor={return_to_anchor}, "
                f"act_err_max={tel.get('actual_err_max_mm')}mm, p95={tel.get('actual_err_p95_mm')}mm)"
            ),
            data={
                "return_to_anchor": return_to_anchor,
                "actual_err_max_mm": tel.get("actual_err_max_mm"),
                "actual_err_p95_mm": tel.get("actual_err_p95_mm"),
                "cmd_err_max_mm": tel.get("cmd_err_max_mm"),
                "trace_file": tel.get("trace_file", ""),
            },
        )
        return res

    def tune_gravity_scale(
        self,
        joint_index: int,
        *,
        delta: float | None = None,
        value: float | None = None,
    ) -> dict[str, Any]:
        if int(joint_index) not in (1, 2, 3, 4):
            raise ValueError("仅支持实时微调肩/肘/腕俯仰/腕滚转轴 J2–J5 (index=1..4)")
        idx = int(joint_index)
        robot = self.profile.primary_robot()
        cur = float(robot.mit_v15.gravity_ff_scale[idx])
        if value is not None:
            new_val = float(np.clip(float(value), 0.55, 1.35))
        elif delta is not None:
            step = float(np.clip(float(delta), -0.10, 0.10))
            new_val = float(np.clip(cur + step, 0.55, 1.35))
        else:
            raise ValueError("必须提供 delta 或 value")
        new_rounded = round(new_val, 4)
        if self.bridge.backend_name == "real":
            robot.calibration_status.gravity_stale = True
            robot.calibration_status.gravity_verified_digest = ""
        robot.mit_v15.gravity_ff_scale[idx] = new_rounded
        full_scale = [round(float(x), 4) for x in robot.mit_v15.gravity_ff_scale[:6]]
        full_bias = [round(float(x), 4) for x in robot.mit_v15.gravity_ff_bias_nm[:6]]
        full_pdelta = [round(float(x), 5) for x in robot.mit_v15.gravity_payload_delta_inertial[:4]]
        full_sdelta = [round(float(x), 6) for x in robot.mit_v15.gravity_static_delta]
        full_sdelta_hash = str(robot.mit_v15.gravity_static_delta_hash or "")
        rt_res = self.bridge.set_gravity_scale(
            full_scale,
            gravity_ff_bias_nm=full_bias,
            gravity_payload_delta_inertial=full_pdelta,
            gravity_static_delta=full_sdelta,
            gravity_static_delta_hash=full_sdelta_hash,
            gravity_model_mode=str(getattr(robot.mit_v15, "gravity_model_mode", "legacy")),
            gravity_static_base_cols=list(getattr(robot.mit_v15, "gravity_static_base_cols", [])),
            gravity_static_base_params=list(getattr(robot.mit_v15, "gravity_static_base_params", [])),
            gravity_static_base_offset_nm=list(getattr(robot.mit_v15, "gravity_static_base_offset_nm", [0.0] * 6)),
            gravity_static_base_hash=str(getattr(robot.mit_v15, "gravity_static_base_hash", "") or ""),
            gravity_stale=self.bridge.backend_name == "real",
        )
        with self._gravity_test_lock:
            self._gravity_test_anchor_q_rad = None
        log_hub_event(
            "calibration",
            "gravity_scale_tuned",
            level="INFO",
            summary=f"Tuned J{idx + 1} gravity_ff_scale -> {new_rounded} (all={full_scale})",
            data={"joint_index": idx, "value": new_rounded, "gravity_ff_scale": full_scale},
        )
        return {
            **self.get_gravity_comp_test_status(),
            "applied_to_rt": bool(isinstance(rt_res, dict) and rt_res.get("ok")),
            "tuned_joint": f"J{idx + 1}",
            "tuned_value": new_rounded,
        }

    def save_gravity_scale(self) -> dict[str, Any]:
        robot = self.profile.primary_robot()
        snap_path = save_profile_snapshot(self.profile, tag="pre_gravity_manual_tune")
        robot.calibration_status.gravity_stale = self.bridge.backend_name == "real"
        if robot.calibration_status.gravity_stale:
            robot.calibration_status.gravity_verified_digest = ""
        full_scale = [round(float(x), 4) for x in robot.mit_v15.gravity_ff_scale[:6]]
        full_bias = [round(float(x), 4) for x in robot.mit_v15.gravity_ff_bias_nm[:6]]
        full_pdelta = [round(float(x), 5) for x in robot.mit_v15.gravity_payload_delta_inertial[:4]]
        full_sdelta = [round(float(x), 6) for x in robot.mit_v15.gravity_static_delta]
        full_sdelta_hash = str(robot.mit_v15.gravity_static_delta_hash or "")
        self.bridge.set_gravity_scale(
            full_scale,
            gravity_ff_bias_nm=full_bias,
            gravity_payload_delta_inertial=full_pdelta,
            gravity_static_delta=full_sdelta,
            gravity_static_delta_hash=full_sdelta_hash,
            gravity_model_mode=str(getattr(robot.mit_v15, "gravity_model_mode", "legacy")),
            gravity_static_base_cols=list(getattr(robot.mit_v15, "gravity_static_base_cols", [])),
            gravity_static_base_params=list(getattr(robot.mit_v15, "gravity_static_base_params", [])),
            gravity_static_base_offset_nm=list(getattr(robot.mit_v15, "gravity_static_base_offset_nm", [0.0] * 6)),
            gravity_static_base_hash=str(getattr(robot.mit_v15, "gravity_static_base_hash", "") or ""),
            gravity_stale=self.bridge.backend_name == "real",
        )
        persisted = self.persist_profile()
        with self._gravity_test_lock:
            self._gravity_test_saved_scale = list(full_scale)
            self._gravity_test_saved_bias = list(full_bias)
            self._gravity_test_saved_payload_delta = list(full_pdelta)
            self._gravity_test_saved_static_delta = list(full_sdelta)
            self._gravity_test_saved_static_delta_hash = full_sdelta_hash
        log_hub_event(
            "calibration",
            "gravity_scale_saved",
            level="INFO",
            summary=f"Saved manual gravity_ff_scale={full_scale}, bias={full_bias}, payload_delta={full_pdelta} (persisted={persisted})",
            data={"gravity_ff_scale": full_scale, "gravity_ff_bias_nm": full_bias, "gravity_payload_delta_inertial": full_pdelta, "profile_persisted": persisted},
        )
        return {
            **self.get_gravity_comp_test_status(),
            "profile_persisted": persisted,
            "snapshot_path": str(snap_path),
        }

    def reset_gravity_scale(self) -> dict[str, Any]:
        robot = self.profile.primary_robot()
        with self._gravity_test_lock:
            saved = list(self._gravity_test_saved_scale)
            saved_bias = list(self._gravity_test_saved_bias)
            saved_pdelta = list(self._gravity_test_saved_payload_delta)
            saved_sdelta = list(self._gravity_test_saved_static_delta)
            saved_sdelta_hash = str(self._gravity_test_saved_static_delta_hash or "")
            self._gravity_test_anchor_q_rad = None
        robot.mit_v15.gravity_ff_scale = saved
        robot.mit_v15.gravity_ff_bias_nm = saved_bias
        robot.mit_v15.gravity_payload_delta_inertial = saved_pdelta
        robot.mit_v15.gravity_static_delta = saved_sdelta
        robot.mit_v15.gravity_static_delta_hash = saved_sdelta_hash
        self.bridge.set_gravity_scale(
            saved,
            gravity_ff_bias_nm=saved_bias,
            gravity_payload_delta_inertial=saved_pdelta,
            gravity_static_delta=saved_sdelta,
            gravity_static_delta_hash=saved_sdelta_hash,
            gravity_model_mode=str(getattr(robot.mit_v15, "gravity_model_mode", "legacy")),
            gravity_static_base_cols=list(getattr(robot.mit_v15, "gravity_static_base_cols", [])),
            gravity_static_base_params=list(getattr(robot.mit_v15, "gravity_static_base_params", [])),
            gravity_static_base_offset_nm=list(getattr(robot.mit_v15, "gravity_static_base_offset_nm", [0.0] * 6)),
            gravity_static_base_hash=str(getattr(robot.mit_v15, "gravity_static_base_hash", "") or ""),
            gravity_stale=bool(robot.calibration_status.gravity_stale),
        )
        log_hub_event(
            "calibration",
            "gravity_scale_reset",
            level="INFO",
            summary=f"Reset gravity_ff_scale back to saved {saved}, bias={saved_bias}",
            data={"gravity_ff_scale": saved, "gravity_ff_bias_nm": saved_bias},
        )
        return self.get_gravity_comp_test_status()

    def _get_cached_right_wall(self, robot: Any) -> Any:
        """Cache compiled RightWall MuJoCo geometry across polling requests; always re-read acceptance JSON."""
        from rebot_contracts import resolve_asset_path
        from rebot_contracts.workspace import RightWall

        mjcf_p = resolve_asset_path(robot.assets.mjcf)
        urdf_p = resolve_asset_path(robot.assets.urdf)
        mj_st = mjcf_p.stat()
        ur_st = urdf_p.stat()
        cache_key = (
            RightWall.config_key(robot),
            int(mj_st.st_mtime_ns),
            int(mj_st.st_size),
            int(ur_st.st_mtime_ns),
            int(ur_st.st_size),
        )
        with self._right_wall_cache_lock:
            cached = self._right_wall_cache
            if cached is not None and cached[0] == cache_key:
                wall = cached[1]
            else:
                wall = RightWall.from_robot(robot)
                self._right_wall_cache = (cache_key, wall)
        if self.bridge.backend_name == "real":
            wall.check_acceptance(robot)
        return wall

    def _read_staged_dynamics_candidate(self, *, include_pi_phys: bool = False) -> dict[str, Any] | None:
        """Read and validate the staged Stage-2 SDP candidate YAML for the active robot & assembly hash."""
        from rebot_contracts import HARD_MAX_FRICTION_COULOMB_NM, HARD_MAX_FRICTION_VISCOUS_NMS
        from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

        robot = self.profile.primary_robot()
        cand_path = (
            get_assets_root() / "calibrations" / f"{robot.robot_id}_candidate" / "dynamics_sdp_latest.yaml"
        )
        if not cand_path.exists():
            return None
        try:
            payload = yaml.safe_load(cand_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None

        asset_hash = str(getattr(robot.assets, "compiled_hash", "") or "")
        cand_hash = str(payload.get("compiled_hash") or "")
        pi_raw = payload.get("pi_phys")
        fc_raw = payload.get("fc_nm")
        fv_raw = payload.get("fv_nms_rad")
        spd_info = payload.get("spd_info") if isinstance(payload.get("spd_info"), dict) else {}
        suff = payload.get("data_sufficiency") if isinstance(payload.get("data_sufficiency"), dict) else {}
        val_metrics = payload.get("val_metrics") if isinstance(payload.get("val_metrics"), dict) else {}
        val_overall = val_metrics.get("overall") if isinstance(val_metrics.get("overall"), dict) else {}

        reason = ""
        pi_list: list[float] = []
        fc_list: list[float] = []
        fv_list: list[float] = []
        if payload.get("accepted") is False:
            reason = "candidate_not_accepted"
        elif asset_hash and cand_hash != asset_hash:
            reason = "compiled_hash_mismatch"
        elif not isinstance(pi_raw, list) or len(pi_raw) != 60:
            reason = "invalid_pi_phys_len"
        elif not isinstance(fc_raw, list) or len(fc_raw) < 6 or not isinstance(fv_raw, list) or len(fv_raw) < 6:
            reason = "invalid_friction_dims"
        else:
            try:
                pi_arr = np.asarray(pi_raw, dtype=np.float64)
                fc_arr = np.asarray(fc_raw[:6], dtype=np.float64)
                fv_arr = np.asarray(fv_raw[:6], dtype=np.float64)
            except (TypeError, ValueError):
                reason = "invalid_numeric_values"
            else:
                if not (np.all(np.isfinite(pi_arr)) and np.all(np.isfinite(fc_arr)) and np.all(np.isfinite(fv_arr))):
                    reason = "nonfinite_candidate"
                elif not spd_info.get("all_spd", False) or not PinocchioDynamicsModel._validate_pi_phys_spd(pi_arr):
                    reason = "spd_check_failed"
                else:
                    pi_list = [float(x) for x in pi_arr.tolist()]
                    fc_list = [
                        round(float(np.clip(fc_arr[i], 0.0, HARD_MAX_FRICTION_COULOMB_NM[i])), 4)
                        for i in range(6)
                    ]
                    fv_list = [
                        round(float(np.clip(fv_arr[i], 0.0, HARD_MAX_FRICTION_VISCOUS_NMS[i])), 4)
                        for i in range(6)
                    ]

        ready = not reason
        already_applied = False
        cur_pi = getattr(robot.mit_v15, "dynamics_pi_phys", [])
        if (
            ready
            and bool(getattr(robot.mit_v15, "dynamics_identified_enable", False))
            and str(getattr(robot.mit_v15, "dynamics_pi_phys_hash", "") or "") == cand_hash
            and len(cur_pi) == 60
        ):
            try:
                already_applied = bool(
                    np.max(np.abs(np.asarray(cur_pi, dtype=np.float64) - np.asarray(pi_list, dtype=np.float64))) <= 1e-5
                )
            except Exception:
                already_applied = False

        out: dict[str, Any] = {
            "ready": ready,
            "reason": reason,
            "already_applied": already_applied,
            "timestamp_utc": str(payload.get("timestamp_utc") or ""),
            "compiled_hash": cand_hash,
            "two_stage": bool(payload.get("two_stage", True)),
            "gravity_lock_mode": str(payload.get("gravity_lock_mode") or ""),
            "val_rmse_nm": val_overall.get("rmse_nm"),
            "val_r2": val_overall.get("r2"),
            "cond_norm": suff.get("cond_norm"),
            "rank": suff.get("rank"),
            "n_params": suff.get("n_params"),
            "spd_n_spd": spd_info.get("n_spd"),
            "spd_n_poses": spd_info.get("n_poses"),
            "all_spd": bool(spd_info.get("all_spd", False)),
            "fc_nm": fc_list,
            "fv_nms_rad": fv_list,
            "coulomb_v0_rad_s": float(payload.get("coulomb_v0", 0.05)),
            "yaml_path": str(cand_path),
            "dynamic_npz_path": str(payload.get("dynamic_npz_path") or ""),
        }
        if include_pi_phys:
            out["pi_phys"] = pi_list
        return out

    def get_dynamics_status(self) -> dict[str, Any]:
        """Return Stage-2 dynamic SDP readiness, invalidation reason, staged candidate, and recommended wizard step."""
        base = dict(self.get_gravity_comp_test_status())
        robot = self.profile.primary_robot()
        sf = self.bridge.get_safety_status()
        sig = assembly_gravity_signature(robot)
        wall_ok = True
        wall_reason = ""
        stage1_ready = not bool(sf.gravity_stale) if self.bridge.backend_name == "real" else True
        motors_enabled = bool(sf.motors_enabled)
        estop_or_m6 = bool(sf.estop_latched or sf.m6_fault_latched)
        cand = self._read_staged_dynamics_candidate(include_pi_phys=False)
        cand_pending = bool(cand and cand.get("ready") and not cand.get("already_applied"))
        session = getattr(self.bridge, "dynamic_preflight", None)
        preflight_valid = False
        half_speed_passed = False
        invalidation_reason = ""
        if estop_or_m6:
            invalidation_reason = f"安全故障已锁存（{sf.estop_source or sf.m6_reason or 'ESTOP'}），请先排除并手动复位"
        elif not stage1_ready:
            invalidation_reason = "阶段一重力补偿待复核，请先完成静态重力辨识与悬停验证"
        elif cand_pending:
            invalidation_reason = "已完成 ③ 1.0x 正式辨识，候选模型已暂存，请点击「④ 验证并应用候选模型」热生效至 RT"
        elif isinstance(session, dict) and session:
            sess_key = session.get("key")
            sess_epoch = sess_key[3] if isinstance(sess_key, tuple) and len(sess_key) > 3 else None
            sess_sig = sess_key[2] if isinstance(sess_key, tuple) and len(sess_key) > 2 else None
            if self.bridge.backend_name == "real" and sess_epoch is not None and sess_epoch != sf.safety_fault_epoch:
                invalidation_reason = "安全状态周期已变化（如触发急停或复位），请重新执行 ① 离线安全预检"
            elif sess_sig is not None and sess_sig != sig:
                invalidation_reason = "装配或动力学参数已变更，请重新执行 ① 离线安全预检"
            else:
                preflight_valid = True
                half_speed_passed = bool(session.get("passed"))
                if not half_speed_passed:
                    invalidation_reason = "已完成 ① 离线安全预检，下一步请执行 ② 0.5x 半速试跑"
        elif base.get("pi_phys_active"):
            invalidation_reason = ""
        else:
            invalidation_reason = "尚未执行 ① 离线安全预检"

        if estop_or_m6 or not stage1_ready or not wall_ok:
            recommended_step = 0
        elif cand_pending or base.get("pi_phys_active"):
            recommended_step = 4
        elif not preflight_valid:
            recommended_step = 1
        elif not half_speed_passed:
            recommended_step = 2
        else:
            recommended_step = 3

        return {
            **base,
            "ok": True,
            "stage1_ready": stage1_ready,
            "right_wall_accepted": wall_ok,
            "right_wall_reason": wall_reason,
            "motors_enabled": motors_enabled,
            "estop_latched": bool(sf.estop_latched),
            "m6_fault_latched": bool(sf.m6_fault_latched),
            "preflight_valid": preflight_valid,
            "half_speed_passed": half_speed_passed,
            "invalidation_reason": invalidation_reason,
            "recommended_step": recommended_step,
            "candidate": cand,
        }

    def promote_dynamics_candidate(
        self,
        *,
        enable_traj_dyn_ff: bool = False,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Validate and promote the staged Stage-2 SDP candidate into live RT & profile without clearing Stage-1 gravity."""
        from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

        with self._assembly_lock:
            sf = self.bridge.get_safety_status()
            if sf.estop_latched or sf.m6_fault_latched:
                raise RuntimeError("急停或 M6 故障锁存中，禁止应用候选动力学模型")
            if sf.active_lease.lease_id or self.engine.snapshot()["status"] in ("running", "paused"):
                raise RuntimeError("当前存在活动控制任务或运动租约，请结束后再应用候选模型")
            robot = self.profile.primary_robot()
            is_real = self.bridge.backend_name == "real"
            if is_real and (robot.calibration_status.gravity_stale or sf.gravity_stale):
                raise RuntimeError("阶段一重力补偿待复核，禁止启用阶段二动力学候选模型")

            cand = self._read_staged_dynamics_candidate(include_pi_phys=True)
            if cand is None:
                raise ValueError("未找到暂存的阶段二候选模型（dynamics_sdp_latest.yaml）")
            if not cand.get("ready"):
                raise ValueError(f"候选动力学模型未通过安全校验：{cand.get('reason')}")
            pi_phys = list(cand["pi_phys"])
            if not PinocchioDynamicsModel._validate_pi_phys_spd(np.asarray(pi_phys, dtype=np.float64)):
                raise ValueError("候选动力学模型未通过 4x4 伪惯性正定 (SPD) 检查")

            asset_hash = str(getattr(robot.assets, "compiled_hash", "") or "")
            if asset_hash and cand["compiled_hash"] != asset_hash:
                raise ValueError("候选动力学模型装配哈希与当前机械臂不匹配，请重新辨识")

            prev_cfg = robot.mit_v15.model_copy(deep=True)
            updated = robot.mit_v15.model_copy(deep=True)
            updated.dynamics_identified_enable = True
            updated.dynamics_pi_phys = pi_phys
            updated.dynamics_pi_phys_hash = str(cand["compiled_hash"])
            updated.dynamics_coulomb_nm = list(cand["fc_nm"])
            updated.dynamics_viscous_nms_rad = list(cand["fv_nms_rad"])
            updated.dynamics_coulomb_v0_rad_s = float(cand.get("coulomb_v0_rad_s", 0.05))
            updated.traj_dyn_ff_enable = bool(enable_traj_dyn_ff)

            robot.mit_v15 = updated
            try:
                rt_res = self.bridge.set_dynamics_model(
                    dynamics_identified_enable=True,
                    dynamics_pi_phys=pi_phys,
                    dynamics_pi_phys_hash=str(cand["compiled_hash"]),
                    dynamics_coulomb_nm=list(cand["fc_nm"]),
                    dynamics_viscous_nms_rad=list(cand["fv_nms_rad"]),
                    dynamics_coulomb_v0_rad_s=float(cand.get("coulomb_v0_rad_s", 0.05)),
                    traj_dyn_ff_enable=bool(enable_traj_dyn_ff),
                )
                if not (isinstance(rt_res, dict) and rt_res.get("ok")):
                    raise RuntimeError(f"RT 热加载阶段二模型失败：{rt_res}")
            except Exception:
                robot.mit_v15 = prev_cfg
                raise

            # Archive promoted candidate under the primary calibration directory
            try:
                src_yaml = Path(str(cand["yaml_path"]))
                dst_dir = get_assets_root() / "calibrations" / robot.robot_id
                dst_dir.mkdir(parents=True, exist_ok=True)
                if src_yaml.exists():
                    (dst_dir / "dynamics_sdp_latest.yaml").write_bytes(src_yaml.read_bytes())
            except Exception:
                pass

            persisted = self.persist_profile() if persist else False
            log_hub_event(
                "calibration",
                "dynamics_candidate_promoted",
                level="INFO",
                summary=(
                    f"Promoted Stage-2 SDP candidate to RT (hash={cand['compiled_hash']}, "
                    f"val_r2={cand.get('val_r2')}, val_rmse={cand.get('val_rmse_nm')}, "
                    f"traj_dyn_ff={bool(enable_traj_dyn_ff)}, persisted={persisted})"
                ),
                data={
                    "compiled_hash": cand["compiled_hash"],
                    "timestamp_utc": cand.get("timestamp_utc"),
                    "val_rmse_nm": cand.get("val_rmse_nm"),
                    "val_r2": cand.get("val_r2"),
                    "fc_nm": cand.get("fc_nm"),
                    "fv_nms_rad": cand.get("fv_nms_rad"),
                    "enable_traj_dyn_ff": bool(enable_traj_dyn_ff),
                    "profile_persisted": persisted,
                },
            )
            return {
                **self.get_dynamics_status(),
                "applied_to_rt": True,
                "profile_persisted": persisted,
                "promoted_timestamp_utc": cand.get("timestamp_utc"),
            }

    def update_dynamics_runtime(self, updates: dict[str, Any], *, persist: bool = False) -> dict[str, Any]:
        """Hot-reload Stage-2 dynamics & friction-assist runtime toggles into L0 RT and optionally persist."""
        robot = self.profile.primary_robot()
        merged = robot.mit_v15.model_dump()
        allowed = (
            "dynamics_identified_enable",
            "free_teach_fric_assist_scale",
            "free_teach_fric_v0_rad_s",
            "traj_dyn_ff_enable",
            "traj_dyn_ff_scale",
            "traj_fric_ff_scale",
        )
        patch: dict[str, Any] = {}
        for k in allowed:
            if k in updates and updates[k] is not None:
                merged[k] = updates[k]
                patch[k] = updates[k]
        validated = robot.mit_v15.__class__.model_validate(merged)
        if self.bridge.backend_name == "real" and robot.calibration_status.gravity_stale:
            if validated.dynamics_identified_enable or validated.traj_dyn_ff_enable:
                raise RuntimeError("真机重力参数待验证，禁止启用辨识动力学前馈或动态轨迹前馈")
        robot.mit_v15 = validated
        rt_res = self.bridge.set_dynamics_model(
            dynamics_identified_enable=bool(validated.dynamics_identified_enable),
            dynamics_pi_phys=list(validated.dynamics_pi_phys),
            dynamics_pi_phys_hash=str(validated.dynamics_pi_phys_hash or ""),
            dynamics_coulomb_nm=list(validated.dynamics_coulomb_nm),
            dynamics_viscous_nms_rad=list(validated.dynamics_viscous_nms_rad),
            free_teach_fric_assist_scale=float(validated.free_teach_fric_assist_scale),
            free_teach_fric_v0_rad_s=float(validated.free_teach_fric_v0_rad_s),
            traj_dyn_ff_enable=bool(validated.traj_dyn_ff_enable),
            traj_dyn_ff_scale=float(validated.traj_dyn_ff_scale),
            traj_fric_ff_scale=float(validated.traj_fric_ff_scale),
        )
        persisted = self.persist_profile() if persist else False
        return {
            **self.get_dynamics_status(),
            "applied_to_rt": bool(isinstance(rt_res, dict) and rt_res.get("ok")),
            "profile_persisted": persisted,
            "updated_fields": list(patch.keys()),
        }

    def import_dynamics_npz(
        self,
        npz_path: str | Path,
        *,
        force_override: bool = False,
        enable_identified_inertias: bool = True,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Import a rebot_parameter_identify static/dynamic .npz with bare-arm vs tool-payload mismatch detection."""
        from rebot_calib_plugins.plugin_entry import _build_pinocchio_model

        robot = self.profile.primary_robot()
        dyn = _build_pinocchio_model(robot)
        imp = import_param_id_npz(npz_path, dyn, force_override=bool(force_override))
        if imp.get("requires_force_override"):
            return imp

        is_real = self.bridge.backend_name == "real"
        asset_hash = str(getattr(robot.assets, "compiled_hash", "") or "")
        if is_real:
            # Real-hardware policy: imported dynamics are staged as candidate only; never auto-activate without hover verification.
            from rebot_contracts import get_assets_root
            cand_dir = get_assets_root() / "calibrations" / f"{robot.robot_id}_candidate" / (asset_hash or "unversioned")
            cand_dir.mkdir(parents=True, exist_ok=True)
            cand_path = cand_dir / "imported_dynamics_candidate.yaml"
            cand_payload = {
                "source_npz": str(npz_path),
                "asset_hash": asset_hash,
                "imported": imp,
            }
            cand_path.write_text(yaml.safe_dump(cand_payload, sort_keys=False), encoding="utf-8")
            robot.calibration_status.gravity_stale = True
            robot.calibration_status.gravity_verified_digest = ""
            robot.mit_v15.dynamics_identified_enable = False
            return {
                **imp,
                "candidate_only": True,
                "candidate_path": str(cand_path),
                "applied_to_rt": False,
                "profile_persisted": False,
                "dynamics_identified_enable": False,
                "summary": f"真机模式仅保存候选动力学文件 ({cand_path.name})，需通过独立验证与悬停验收后方可启用",
            }
        if imp["static_cols"] and imp["static_params"]:
            robot.mit_v15.gravity_model_mode = "static_base_v2"
            robot.mit_v15.gravity_static_base_cols = list(imp["static_cols"])
            robot.mit_v15.gravity_static_base_params = list(imp["static_params"])
            robot.mit_v15.gravity_static_base_offset_nm = list(imp["static_offset_nm"])
            robot.mit_v15.gravity_static_base_hash = asset_hash
            robot.mit_v15.gravity_ff_scale = [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
            robot.mit_v15.gravity_ff_bias_nm = [0.0] * 6
            robot.calibration_status.gravity_stale = self.bridge.backend_name == "real"
            robot.calibration_status.last_updated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if imp["pi_phys"]:
            robot.mit_v15.dynamics_pi_phys = list(imp["pi_phys"])
            robot.mit_v15.dynamics_pi_phys_hash = asset_hash
            robot.mit_v15.dynamics_identified_enable = bool(enable_identified_inertias)
        if any(float(x) > 0.0 for x in imp["fc"]):
            robot.mit_v15.dynamics_coulomb_nm = list(imp["fc"])
        if any(float(x) > 0.0 for x in imp["fv"]):
            robot.mit_v15.dynamics_viscous_nms_rad = list(imp["fv"])
        robot.mit_v15.dynamics_coulomb_v0_rad_s = float(imp["coulomb_v0"])

        rt_res = self.bridge.set_dynamics_model(
            gravity_model_mode=str(robot.mit_v15.gravity_model_mode),
            gravity_static_base_cols=list(robot.mit_v15.gravity_static_base_cols),
            gravity_static_base_params=list(robot.mit_v15.gravity_static_base_params),
            gravity_static_base_offset_nm=list(robot.mit_v15.gravity_static_base_offset_nm),
            gravity_static_base_hash=str(robot.mit_v15.gravity_static_base_hash),
            gravity_ff_scale=list(robot.mit_v15.gravity_ff_scale),
            gravity_ff_bias_nm=list(robot.mit_v15.gravity_ff_bias_nm),
            dynamics_identified_enable=bool(robot.mit_v15.dynamics_identified_enable),
            dynamics_pi_phys=list(robot.mit_v15.dynamics_pi_phys),
            dynamics_pi_phys_hash=str(robot.mit_v15.dynamics_pi_phys_hash),
            dynamics_coulomb_nm=list(robot.mit_v15.dynamics_coulomb_nm),
            dynamics_viscous_nms_rad=list(robot.mit_v15.dynamics_viscous_nms_rad),
            dynamics_coulomb_v0_rad_s=float(robot.mit_v15.dynamics_coulomb_v0_rad_s),
            gravity_stale=bool(robot.calibration_status.gravity_stale),
        )
        persisted = self.persist_profile() if persist else False
        return {
            **imp,
            "applied_to_rt": bool(isinstance(rt_res, dict) and rt_res.get("ok")),
            "profile_persisted": persisted,
            "gravity_comp_test": self.get_gravity_comp_test_status(),
        }

    def export_dynamics_npz(self) -> dict[str, Any]:
        """Export current Stage-1 static base and/or Stage-2 SDP inertias into .npz files."""
        from rebot_calib_plugins.two_stage_sysid import build_structural_dynamic_base
        from rebot_calib_plugins.plugin_entry import _build_pinocchio_model

        robot = self.profile.primary_robot()
        out_dir = (
            (get_assets_root() / "calibrations" / f"{robot.robot_id}_mock")
            if self.bridge.backend_name == "mock"
            else (get_assets_root() / "calibrations" / robot.robot_id)
        )
        asset_hash = str(getattr(robot.assets, "compiled_hash", "") or "")
        static_res: dict[str, Any] | None = None
        if robot.mit_v15.gravity_static_base_cols and robot.mit_v15.gravity_static_base_params:
            static_res = {
                "idx_g": np.asarray(robot.mit_v15.gravity_static_base_cols, dtype=np.int64),
                "pi_g": np.asarray(robot.mit_v15.gravity_static_base_params, dtype=np.float64),
                "offset": np.asarray(robot.mit_v15.gravity_static_base_offset_nm[:6], dtype=np.float64),
                "f_c_static": np.asarray(robot.mit_v15.dynamics_coulomb_nm[:6], dtype=np.float64),
                "rmse": 0.0,
                "rmse_per_joint": np.zeros(6, dtype=np.float64),
            }
        dynamic_res: dict[str, Any] | None = None
        if len(robot.mit_v15.dynamics_pi_phys) == 60:
            dyn = _build_pinocchio_model(robot)
            pin_ctx = build_structural_dynamic_base(dyn.arm6_model_copy(), dynamic_only=True)
            pi_arr = np.asarray(robot.mit_v15.dynamics_pi_phys, dtype=np.float64)
            B = np.zeros((pin_ctx["r_struct"], 60), dtype=np.float64)
            B[np.arange(pin_ctx["r_struct"]), pin_ctx["base_cols"]] = 1.0
            if pin_ctx["dep_cols"].size > 0:
                B[:, pin_ctx["dep_cols"]] = pin_ctx["Kd"]
            beta_in = B @ pi_arr
            fv_arr = np.asarray(robot.mit_v15.dynamics_viscous_nms_rad[:6], dtype=np.float64)
            fc_arr = np.asarray(robot.mit_v15.dynamics_coulomb_nm[:6], dtype=np.float64)
            dynamic_res = {
                "param_names": list(pin_ctx["base_names"]) + [f"fv_joint{j}" for j in range(1, 7)] + [f"fc_joint{j}" for j in range(1, 7)],
                "theta_hat": np.concatenate([beta_in, fv_arr, fc_arr]),
                "param_std": np.zeros(pin_ctx["r_struct"] + 12, dtype=np.float64),
                "beta_inertial": beta_in,
                "beta_cad": pin_ctx["beta_cad"],
                "base_cols": pin_ctx["base_cols"],
                "dep_cols": pin_ctx["dep_cols"],
                "Kd": pin_ctx["Kd"],
                "fv": fv_arr,
                "fc": fc_arr,
                "pi_phys": pi_arr,
                "coulomb_v0": float(robot.mit_v15.dynamics_coulomb_v0_rad_s),
                "static_gravity": static_res,
            }
        if static_res is None and dynamic_res is None:
            raise ValueError("当前尚未存在可导出的 Stage-1 static_base_v2 或 Stage-2 SDP 动力学参数")
        paths = export_param_id_npz(
            out_dir,
            robot_id=robot.robot_id,
            compiled_hash=asset_hash,
            urdf_path=str(robot.assets.urdf),
            static_result=static_res,
            dynamic_result=dynamic_res,
        )
        return {"ok": True, **paths}

    # ── Skill Workspace Config, Drag-Teach, Handover, MIT Autotune, Sorting & ESKF ──

    def _sync_calibrated_gravity_to_rt(self) -> None:
        """Push calibrated gravity feedforward parameters from profile to L0 RT daemon."""
        robot = self.profile.primary_robot()
        try:
            self.bridge.set_gravity_scale(
                [round(float(x), 4) for x in robot.mit_v15.gravity_ff_scale[:6]],
                gravity_ff_bias_nm=[round(float(x), 4) for x in robot.mit_v15.gravity_ff_bias_nm[:6]],
                gravity_payload_delta_inertial=[round(float(x), 5) for x in robot.mit_v15.gravity_payload_delta_inertial[:4]],
                gravity_static_delta=[round(float(x), 6) for x in robot.mit_v15.gravity_static_delta],
                gravity_static_delta_hash=str(robot.mit_v15.gravity_static_delta_hash or ""),
                gravity_model_mode=str(getattr(robot.mit_v15, "gravity_model_mode", "legacy")),
                gravity_static_base_cols=list(getattr(robot.mit_v15, "gravity_static_base_cols", [])),
                gravity_static_base_params=list(getattr(robot.mit_v15, "gravity_static_base_params", [])),
                gravity_static_base_offset_nm=list(getattr(robot.mit_v15, "gravity_static_base_offset_nm", [0.0] * 6)),
                gravity_static_base_hash=str(getattr(robot.mit_v15, "gravity_static_base_hash", "") or ""),
                gravity_stale=bool(robot.calibration_status.gravity_stale),
            )
        except Exception:
            pass

    def _clear_ws_teach_state(self, message: str = "") -> None:
        with self._ws_teach_lock:
            self._ws_teach_state = {
                "active": False,
                "target": "",
                "label": "",
                "last_message": message,
                "updated_at": time.time(),
            }

    def get_tactile_calib_session(self) -> dict[str, Any]:
        with self._tactile_calib_lock:
            snap = dict(self._tactile_calib_session)
            slip_mon = getattr(self, "_tactile_slip_monitor_state", None)
        if slip_mon and slip_mon.get("active"):
            try:
                f = self.bridge.read_tactile()
                if f is not None and f.sensor_ok:
                    ref = slip_mon["ref"]
                    ref_f = max(float(ref["total_force"]), 1.0)
                    cop_l = float(f.cop_left_rc[1]) if float(f.left_force_adc) >= 40.0 else None
                    cop_r = float(f.cop_right_rc[1]) if float(f.right_force_adc) >= 40.0 else None
                    cow_l = float(f.cop_left_rc[0]) if float(f.left_force_adc) >= 40.0 else None
                    cow_r = float(f.cop_right_rc[0]) if float(f.right_force_adc) >= 40.0 else None
                    dl = max(
                        abs(cop_l - ref["cop_l"]) if (cop_l is not None and ref["cop_l"] is not None) else 0.0,
                        abs(cop_r - ref["cop_r"]) if (cop_r is not None and ref["cop_r"] is not None) else 0.0,
                    )
                    dw = max(
                        abs(cow_l - ref["cow_l"]) if (cow_l is not None and ref["cow_l"] is not None) else 0.0,
                        abs(cow_r - ref["cow_r"]) if (cow_r is not None and ref["cow_r"] is not None) else 0.0,
                    )
                    drop = max(0.0, (ref_f - float(f.total_force_adc)) / ref_f)
                    slip_mon["max_cop_l"] = max(slip_mon["max_cop_l"], dl)
                    slip_mon["max_cop_w"] = max(slip_mon["max_cop_w"], dw)
                    slip_mon["max_drop_ratio"] = max(slip_mon["max_drop_ratio"], drop)
                    if dl >= 0.38 or dw >= 0.45 or drop >= 0.20:
                        if not slip_mon["triggered"]:
                            slip_mon["triggered"] = True
                            slip_mon["first_reason"] = (
                                "cop_length_shift" if dl >= 0.38 else ("cop_width_shift" if dw >= 0.45 else "force_drop")
                            )
                    snap["slip_live"] = {
                        "active": True,
                        "ref_force": round(ref_f, 1),
                        "cur_force": round(float(f.total_force_adc), 1),
                        "max_cop_l": round(float(slip_mon["max_cop_l"]), 2),
                        "max_cop_w": round(float(slip_mon["max_cop_w"]), 2),
                        "max_drop_ratio": round(float(slip_mon["max_drop_ratio"]), 3),
                        "triggered": bool(slip_mon["triggered"]),
                        "first_reason": str(slip_mon["first_reason"]),
                    }
            except Exception:
                pass
        return snap

    def get_gripper_check_session(self) -> dict[str, Any]:
        with self._gripper_check_lock:
            return dict(self._gripper_check_session)

    def get_skill_workspace_state(self) -> dict[str, Any]:
        with self._ws_teach_lock:
            teach = dict(self._ws_teach_state)
        return {
            "progress":getattr(self.belief,"contact_progress",{}),
            "config": self.skill_config_store.snapshot(),
            "teach_state": teach,
            "handover_waiting": bool(getattr(self.belief, "handover_waiting", False)),
        }

    def workspace_teach_enter_drag(self, target: str, label: str = "") -> dict[str, Any]:
        sf = self.bridge.get_safety_status()
        if sf.estop_latched or sf.m6_fault_latched:
            raise ValueError("急停或 M6 安全监督已锁存，请先解除急停后再开启自由拖动示教")
        if self.bridge.backend_name == "real" and not sf.motors_enabled:
            raise ValueError("实机 48V 电机未使能，请先在左侧安全栏使能电机")
        self.palm_v14.stop()
        self.twin_v15.close()
        self.teleop_hw.stop_stream()
        self.release_interactive_gravity_if_active("skill_workspace_teach")
        self._sync_calibrated_gravity_to_rt()
        self.bridge.set_free_teach(True, holder="skill_workspace_teach")
        with self._ws_teach_lock:
            self._ws_teach_state = {
                "active": True,
                "target": str(target or "").strip(),
                "label": str(label or target or "").strip(),
                "last_message": f"已开启自由拖动示教（目标：{label or target}），请轻扶机械臂摆好位置后点击「锁定并记录」",
                "updated_at": time.time(),
            }
        return {"ok": True, "skill_workspace": self.get_skill_workspace_state()}

    def workspace_teach_cancel_drag(self) -> dict[str, Any]:
        self.bridge.set_free_teach(False)
        self._clear_ws_teach_state("已取消拖动并锁紧保位")
        return {"ok": True, "skill_workspace": self.get_skill_workspace_state()}

    def workspace_teach_record(self, target: str, name: str = "", extra: dict[str, Any] | None = None) -> dict[str, Any]:
        extra = dict(extra or {})
        tgt = str(target or "").strip()
        raw_name = str(name or extra.get("label") or "").strip()
        saved: dict[str, Any] | None = None
        q_rad: list[float] = []
        pos_m: list[float] = []
        err_msg = ""
        try:
            self.bridge.set_free_teach(False)
            st = self.bridge.read_joint_state() or self.belief.joint_state
            q_rad = [round(float(v), 5) for v in st.q_act_rad[:6]]
            pos_m = [round(float(v), 4) for v in st.tcp_pos_m[:3]]
            if tgt == "patrol_waypoint":
                saved = self.skill_config_store.add_patrol_waypoint(name=raw_name or "巡检视点", pos_m=pos_m, q_rad=q_rad)
            elif tgt == "wipe_center":
                saved = self.skill_config_store.update_wipe_patch({"center_m": pos_m, **extra}, taught_q_rad=q_rad)
            elif tgt == "place_spot":
                saved = self.skill_config_store.update_place_spot({"pos_m": pos_m, "use_current_xy": False, **extra}, taught_q_rad=q_rad)
            elif tgt == "handover_pose":
                hp_name = raw_name or str(extra.get("name") or "").strip()
                if hp_name and hasattr(self.skill_config_store, "add_handover_point"):
                    saved = self.skill_config_store.add_handover_point(name=hp_name, pos_m=pos_m, q_rad=q_rad, set_default=True)
                else:
                    saved = self.skill_config_store.update_handover_pose({"pos_m": pos_m, **extra}, taught_q_rad=q_rad)
            elif tgt == "panoramic_viewpoint":
                cur_vps = list(self.skill_config_store.snapshot().get("panoramic_viewpoints") or [])
                if not raw_name or raw_name == "panoramic_viewpoint":
                    label = f"自定义视角 #{len(cur_vps) + 1}"
                else:
                    label = raw_name
                saved = self.skill_config_store.add_panoramic_viewpoint(name=label, q_rad=q_rad)
            elif tgt == "sorting_zone":
                zid = str(extra.get("zone_id") or f"zone_{uuid.uuid4().hex[:5]}")
                saved = self.sorting_config_store.upsert_zone(
                    {
                        "zone_id": zid,
                        "label": raw_name or "示教分区",
                        "source": "taught",
                        "pos_m": pos_m,
                        "rim_clearance_m": float(extra.get("rim_clearance_m", 0.08)),
                        "color_hint": str(extra.get("color_hint", "")),
                    }
                )
            elif tgt == "vision_obs_pose":
                saved = self.vision_grasp_config.update({"observation_pose_rad": q_rad})
            else:
                raise ValueError(f"不支持的示教目标: {tgt}")
        except Exception as exc:
            err_msg = str(exc)
            raise
        finally:
            if err_msg:
                self._clear_ws_teach_state(f"记录 {tgt} 失败：{err_msg}")
            else:
                vp_count_note = ""
                if tgt == "panoramic_viewpoint":
                    cnt = len(self.skill_config_store.snapshot().get("panoramic_viewpoints") or [])
                    vp_count_note = f"，当前共 {cnt} 个视角"
                self._clear_ws_teach_state(f"已记录 {tgt}（TCP={pos_m} m{vp_count_note}）")
        agent_msg = ""
        if tgt == "panoramic_viewpoint" and isinstance(saved, dict):
            cnt = len(self.skill_config_store.snapshot().get("panoramic_viewpoints") or [])
            agent_msg = f"已记录全景观测视角「{saved.get('name', saved.get('id', ''))}」（共 {cnt} 个视角）。"
        elif tgt == "handover_pose" and isinstance(saved, dict):
            agent_msg = f"已记录递物点「{saved.get('name', '默认递物点')}」（TCP={pos_m} m）。"
        elif tgt == "sorting_zone" and isinstance(saved, dict):
            agent_msg = f"已记录分拣分区「{saved.get('label', saved.get('name', ''))}」（TCP={pos_m} m）。"
        elif tgt == "patrol_waypoint" and isinstance(saved, dict):
            agent_msg = f"已记录巡检视点「{saved.get('name', '')}」（TCP={pos_m} m）。"
        return {
            "ok": True,
            "target": tgt,
            "q_rad": q_rad,
            "pos_m": pos_m,
            "saved": saved,
            "agent_message": agent_msg,
            "skill_workspace": self.get_skill_workspace_state(),
            "sorting_session": self.get_sorting_session_state(),
        }

    def confirm_handover_release(self) -> dict[str, Any]:
        self.handover_release_event.set()
        return {"ok": True, "message": "已发送「已接住·松爪」确认信号"}

    def get_mit_autotune_state(self) -> dict[str, Any]:
        with self._mit_autotune_lock:
            return dict(self._mit_autotune_state)

    def run_mit_autotune_check(self, *, style: str = "precision_grasp", backend: str = "mujoco", step_deg: float = 2.5) -> dict[str, Any]:
        eff_backend = "mujoco" if str(backend or "mujoco").lower() not in ("mock", "mujoco") else str(backend or "mujoco").lower()
        robot = self.profile.primary_robot()
        preset_obj = robot.mit_presets.get(robot.active_mit_preset)
        prev_gains = {
            "active_mit_preset": robot.active_mit_preset,
            "kp": list(preset_obj.kp) if preset_obj else [],
            "kd_near": list(robot.mit_v15.gain_sched_kd_near),
            "kd_far": list(robot.mit_v15.gain_sched_kd_far),
        }
        with self._mit_autotune_lock:
            self._mit_autotune_state["running"] = True
            self._mit_autotune_state["error"] = ""
            self._mit_autotune_state["updated_at"] = time.time()
        try:
            pctx = PluginExecutionContext(
                bridge=self.bridge,
                belief=self.belief,
                profile=self.profile,
                vram=self.vram,
                execution_mode=ExecutionMode.SIM_RUN,
            )
            doc_res = self.registry.execute_plugin("calibration.doctor", pctx, {"probe_mit": False})
            tune_res = self.registry.execute_plugin(
                "calibration.mit_gain_autotuner",
                pctx,
                {"style": style, "backend": eff_backend, "step_deg": float(step_deg), "apply_immediately": False},
            )
            with self._mit_autotune_lock:
                self._mit_autotune_state = {
                    "running": False,
                    "doctor": dict(doc_res.data or {}),
                    "last_report": dict(tune_res.data or {}),
                    "previous_gains": prev_gains,
                    "applied": False,
                    "error": "" if tune_res.ok else (tune_res.error or tune_res.summary),
                    "updated_at": time.time(),
                }
            return {"ok": bool(tune_res.ok), "summary": tune_res.summary, "mit_autotune": self.get_mit_autotune_state()}
        except Exception as exc:
            with self._mit_autotune_lock:
                self._mit_autotune_state["running"] = False
                self._mit_autotune_state["error"] = str(exc)
                self._mit_autotune_state["updated_at"] = time.time()
            raise

    def apply_mit_autotune_gains(self) -> dict[str, Any]:
        with self._mit_autotune_lock:
            rep = self._mit_autotune_state.get("last_report")
            if not isinstance(rep, dict) or not rep.get("kp_after"):
                raise ValueError("尚无待确认的 MIT 调参报告，请先运行体检与仿真调参")
            kp_after = [round(float(x), 3) for x in rep["kp_after"][:6]]
            kd_near_after = [round(float(x), 3) for x in rep.get("kd_near_after", [])[:6]]
            kd_far_after = [round(float(x), 3) for x in rep.get("kd_far_after", [])[:6]]
            style = str(rep.get("style") or self.profile.primary_robot().active_mit_preset)

        robot = self.profile.primary_robot()
        prev_snapshot = {
            "active_mit_preset": str(robot.active_mit_preset),
            "kp": [round(float(m.kp), 3) for m in robot.motors[:6]],
            "kd_near": [round(float(x), 3) for x in robot.mit_v15.gain_sched_kd_near[:6]],
            "kd_far": [round(float(x), 3) for x in robot.mit_v15.gain_sched_kd_far[:6]],
            "mit_gains_stale": bool(robot.calibration_status.mit_gains_stale),
        }
        try:
            if style not in robot.mit_presets:
                from rebot_contracts import MITGainPreset

                robot.mit_presets[style] = MITGainPreset(
                    style=style,
                    kp=list(kp_after),
                    kd_near=list(kd_near_after) if kd_near_after else [float(m.kd) for m in robot.motors[:6]],
                    kd_far=list(kd_far_after) if kd_far_after else [float(m.kd) for m in robot.motors[:6]],
                )
            else:
                robot.mit_presets[style].kp = list(kp_after)
                if kd_near_after:
                    robot.mit_presets[style].kd_near = list(kd_near_after)
                if kd_far_after:
                    robot.mit_presets[style].kd_far = list(kd_far_after)
            for i in range(min(6, len(robot.motors))):
                robot.motors[i].kp = kp_after[i]
                if i < len(kd_near_after):
                    robot.motors[i].kd = kd_near_after[i]
            robot.active_mit_preset = style
            if kd_near_after:
                robot.mit_v15.gain_sched_kd_near = list(kd_near_after)
            if kd_far_after:
                robot.mit_v15.gain_sched_kd_far = list(kd_far_after)
            robot.calibration_status.mit_gains_stale = False
            if hasattr(self.bridge, "set_mit_gains"):
                self.bridge.set_mit_gains(kp_after, kd_near_after, kd_far_after)
            persisted = self.persist_profile()
        except Exception:
            # Atomic rollback on any failure
            for i in range(min(6, len(robot.motors))):
                robot.motors[i].kp = prev_snapshot["kp"][i]
                robot.motors[i].kd = prev_snapshot["kd_near"][i]
            robot.active_mit_preset = prev_snapshot["active_mit_preset"]
            robot.mit_v15.gain_sched_kd_near = list(prev_snapshot["kd_near"])
            robot.mit_v15.gain_sched_kd_far = list(prev_snapshot["kd_far"])
            robot.calibration_status.mit_gains_stale = prev_snapshot["mit_gains_stale"]
            raise

        # Build rich 6-axis Before -> After -> Δ% Markdown report for Agent chat & memory
        lines = [
            f"### MIT 增益已原子应用并持久化（风格：`{style}`）",
            "| 轴 | kp 前 → 后 (Δ%) | kd_near 前 → 后 (Δ%) | kd_far 后 |",
            "|---|---|---|---|",
        ]
        for i in range(6):
            k0, k1 = prev_snapshot["kp"][i], kp_after[i]
            dk = ((k1 - k0) / max(1e-6, k0)) * 100.0
            d0 = prev_snapshot["kd_near"][i] if i < len(prev_snapshot["kd_near"]) else 0.0
            d1 = kd_near_after[i] if i < len(kd_near_after) else d0
            dd = ((d1 - d0) / max(1e-6, d0)) * 100.0 if d0 > 0 else 0.0
            df1 = kd_far_after[i] if i < len(kd_far_after) else d1
            lines.append(f"| J{i+1} | {k0:.2f} → {k1:.2f} ({dk:+.1f}%) | {d0:.2f} → {d1:.2f} ({dd:+.1f}%) | {df1:.2f} |")
        agent_msg = "\n".join(lines)
        with self._mit_autotune_lock:
            self._mit_autotune_state["previous_gains"] = prev_snapshot
            self._mit_autotune_state["applied"] = True
            self._mit_autotune_state["updated_at"] = time.time()
        return {"ok": True, "persisted": persisted, "agent_message": agent_msg, "mit_autotune": self.get_mit_autotune_state()}

    def rollback_mit_autotune_gains(self) -> dict[str, Any]:
        with self._mit_autotune_lock:
            prev = self._mit_autotune_state.get("previous_gains")
            if not isinstance(prev, dict):
                raise ValueError("暂无可回滚的历史增益快照")
        robot = self.profile.primary_robot()
        preset_name = str(prev.get("active_mit_preset") or robot.active_mit_preset)
        kp = [float(x) for x in prev.get("kp") or []]
        kd_near = [float(x) for x in prev.get("kd_near") or []]
        kd_far = [float(x) for x in prev.get("kd_far") or []]
        if preset_name in robot.mit_presets and kp:
            robot.mit_presets[preset_name].kp = kp
            if kd_near:
                robot.mit_presets[preset_name].kd_near = kd_near
            if kd_far:
                robot.mit_presets[preset_name].kd_far = kd_far
        if kd_near:
            robot.mit_v15.gain_sched_kd_near = kd_near
        if kd_far:
            robot.mit_v15.gain_sched_kd_far = kd_far
        try:
            if hasattr(self.bridge, "set_mit_gains") and kp:
                self.bridge.set_mit_gains(kp, kd_near, kd_far)
        except Exception:
            pass
        self.persist_profile()
        with self._mit_autotune_lock:
            self._mit_autotune_state["applied"] = False
            self._mit_autotune_state["updated_at"] = time.time()
        return {"ok": True, "mit_autotune": self.get_mit_autotune_state()}

    def get_sorting_session_state(self) -> dict[str, Any]:
        with self._sorting_lock:
            st = dict(self._sorting_session_state)
        st["config"] = self.sorting_config_store.snapshot()
        return st

    def sorting_plan_now(self, *, rescan: bool = True, rule_mode: str | None = None, instruction: str | None = None) -> dict[str, Any]:
        pctx = PluginExecutionContext(
            bridge=self.bridge,
            belief=self.belief,
            profile=self.profile,
            vram=self.vram,
            execution_mode=ExecutionMode.SIM_RUN,
            vision_config_store=self.vision_grasp_config,
            sorting_config_store=self.sorting_config_store,
        )
        params: dict[str, Any] = {"rescan": bool(rescan)}
        if rule_mode:
            params["rule_mode"] = rule_mode
        if instruction:
            params["instruction"] = instruction
        res = self.registry.execute_plugin("sorting.plan_batch", pctx, params)
        with self._sorting_lock:
            self._sorting_session_state["status"] = "planned" if res.ok else "error"
            self._sorting_session_state["plan"] = dict(res.data or {}) if res.ok else None
            self._sorting_session_state["error"] = "" if res.ok else (res.error or res.summary)
            self._sorting_session_state["updated_at"] = time.time()
        return {"ok": bool(res.ok), "summary": res.summary, "sorting_session": self.get_sorting_session_state()}

    def sorting_execute_now(
        self,
        *,
        execution_mode: ExecutionMode = ExecutionMode.REAL_DRY_RUN,
        max_retries_per_item: int = 1,
        rescan_each_cycle: bool = True,
    ) -> dict[str, Any]:
        wf = self.skill_loader.load_workflow("tabletop_bin_sorting")
        graph = wf.model_copy(deep=True, update={"graph_id": f"sorting_run_{uuid.uuid4().hex[:6]}", "execution_mode": execution_mode})
        for n in graph.nodes:
            if n.plugin == "sorting.execute_batch":
                n.params["max_retries_per_item"] = max(0, min(3, int(max_retries_per_item)))
                n.params["rescan_each_cycle"] = bool(rescan_each_cycle)
        self.engine.check_wall_preflight(graph)
        run_id = self.engine.start_async(graph)
        with self._sorting_lock:
            self._sorting_session_state["status"] = "running"
            self._sorting_session_state["error"] = ""
            self._sorting_session_state["updated_at"] = time.time()
        return {"ok": True, "run_id": run_id, "sorting_session": self.get_sorting_session_state(), "graph_state": self.engine.snapshot()}

    def get_eskf_tracking_state(self) -> dict[str, Any]:
        state = self.eskf_session.status_dict()
        if state["running"]:
            state.update(self.video.tracking_stats(state["cam_id"]))
        return state

    def _read_proc_cpu_mem(self) -> dict[str, Any]:
        import shutil as _shutil

        out: dict[str, Any] = {
            "cpu_pct": None,
            "mem_total_mb": None,
            "mem_used_mb": None,
            "mem_pct": None,
            "rss_mb": None,
            "disk_free_gb": None,
            "disk_used_pct": None,
            "gpu_util_pct": None,
            "vram_used_mb": None,
            "vram_total_mb": None,
        }
        try:
            stat_line = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0]
            nums = [int(x) for x in stat_line.split()[1:9]]
            total = sum(nums)
            idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
            prev = getattr(self, "_last_cpu_sample", None)
            self._last_cpu_sample = (total, idle)
            if prev is not None and total > prev[0]:
                out["cpu_pct"] = round(100.0 * (1.0 - (idle - prev[1]) / float(total - prev[0])), 1)
        except Exception:
            pass
        try:
            mem: dict[str, int] = {}
            for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                parts = ln.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    mem[parts[0][:-1]] = int(parts[1])
            tot_kb = mem.get("MemTotal", 0)
            avail_kb = mem.get("MemAvailable", mem.get("MemFree", 0))
            if tot_kb > 0:
                used_kb = max(0, tot_kb - avail_kb)
                out["mem_total_mb"] = round(tot_kb / 1024.0, 1)
                out["mem_used_mb"] = round(used_kb / 1024.0, 1)
                out["mem_pct"] = round(100.0 * used_kb / tot_kb, 1)
        except Exception:
            pass
        try:
            for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
                if ln.startswith("VmRSS:"):
                    out["rss_mb"] = round(int(ln.split()[1]) / 1024.0, 1)
                    break
        except Exception:
            pass
        try:
            du = _shutil.disk_usage(get_hub_log_root())
            out["disk_free_gb"] = round(du.free / (1024.0 ** 3), 2)
            out["disk_used_pct"] = round(100.0 * du.used / max(1, du.total), 1)
        except Exception:
            pass
        return out

    def _maybe_run_scheduled_log_cleanup(self) -> dict[str, Any] | None:
        try:
            policy = load_retention_policy()
            if not policy.get("enabled", True):
                return None
            if self._retention_check_interval_override_s is not None:
                interval_s = max(0.05, float(self._retention_check_interval_override_s))
            else:
                interval_s = max(60.0, float(policy.get("check_interval_minutes", 30)) * 60.0)
            now_m = time.monotonic()
            if (now_m - self._last_retention_sweep_mono) < interval_s:
                return None
            self._last_retention_sweep_mono = now_m
            return run_log_cleanup(dry_run=False, trigger="scheduled")
        except Exception as exc:
            log_hub_event("hub_logging", "log_retention_error", level="WARNING", summary=f"Scheduled log cleanup failed: {exc}")
            return None

    def _sys_health_loop(self) -> None:
        tick = 0
        while not self.shutdown_event.is_set():
            wait_s = 5.0
            if self._retention_check_interval_override_s is not None:
                wait_s = min(5.0, max(0.05, float(self._retention_check_interval_override_s)))
            if self.shutdown_event.wait(timeout=wait_s):
                break
            tick += 1
            if self._retention_check_interval_override_s is not None or tick % 6 == 0:
                self._maybe_run_scheduled_log_cleanup()
            if wait_s < 4.9 and tick % max(1, int(round(5.0 / wait_s))) != 0:
                continue
            try:
                sf = self.bridge.get_safety_status()
                cams = self.get_cameras_runtime_summary(refresh_usb=False)
                cam_states = {
                    c["cam_id"]: {
                        "active": bool(c.get("active")),
                        "warming": bool(c.get("warming")),
                        "error": str(c.get("camera_error") or ""),
                    }
                    for c in cams
                }
                tf = None
                try:
                    tf = self.bridge.read_tactile()
                except Exception:
                    pass
                tactile_info = {
                    "ok": bool(tf and getattr(tf, "sensor_ok", False)),
                    "pair_valid": bool(tf and getattr(tf, "pair_valid", False)),
                    "total_adc": round(float(tf.total_force_adc), 1) if (tf and np.isfinite(tf.total_force_adc)) else None,
                    "age_ms": round((time.monotonic_ns() - int(tf.monotonic_ns)) / 1e6, 2) if (tf and getattr(tf, "monotonic_ns", 0)) else None,
                    "slip": bool(tf and getattr(tf, "slip_detected", False)),
                } if tf is not None else {"ok": None}
                log_health_sample(
                    "hub_health",
                    {
                        "rt_connected": bool(sf.rt_connected),
                        "motors_enabled": bool(sf.motors_enabled),
                        "estop_latched": bool(sf.estop_latched),
                        "m6_fault_latched": bool(sf.m6_fault_latched),
                        "active_mode": sf.active_mode.name,
                        "lease_holder": str(sf.active_lease.holder or ""),
                        "cameras": cam_states,
                        "tactile": tactile_info,
                        "vision_lifecycle": self.vision_lifecycle.status_dict() if hasattr(self, "vision_lifecycle") else {},
                        "eskf_active": bool(getattr(self.eskf_session, "_active", False)),
                    },
                    subsystem="gateway",
                )
            except Exception:
                pass
            if tick % 2 == 0:
                try:
                    res = self._read_proc_cpu_mem()
                    res["mcap_recording"] = bool(self.recorder.is_recording)
                    res["graph_status"] = str(self.engine.snapshot().get("status") or "idle")
                    log_health_sample("system_resources", res, subsystem="system")
                except Exception:
                    pass

    def start(self) -> None:
        self._stopped = False
        self.shutdown_event.clear()
        if not hasattr(self, "incident_mgr") or self.incident_mgr is None:
            self.incident_mgr = IncidentManager(pre_s=5.0, post_s=3.0, coalesce_s=3.0, marker_callback=self.recorder.record_fault_marker)
        else:
            self.incident_mgr.set_marker_callback(self.recorder.record_fault_marker)
        t_start = time.perf_counter()
        log_hub_event(
            "gateway",
            "context_starting",
            level="INFO",
            summary=f"Starting ReBotGatewayContext (profile={self.profile.profile_id}, backend={self.bridge.backend_name}, mock_sensors={self.bridge.mock_sensors}, port={self.port})",
            data={
                "profile_id": self.profile.profile_id,
                "backend": self.bridge.backend_name,
                "mock_sensors": self.bridge.mock_sensors,
                "split_rt_process": self.bridge.split_rt_process,
                "port": self.port,
            },
        )
        phase_ms: dict[str, float] = {}
        try:
            t0 = time.perf_counter()
            self.bridge.start()
            phase_ms["bridge_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            active_cam_ids = set(self.bridge.active_camera_ids())
            for cam in self.profile.cameras:
                if cam.cam_id in active_cam_ids and cam.mount_slot in ("wrist", "front", "side"):
                    self._session_bound_slots.add(cam.mount_slot)
            t0 = time.perf_counter()
            self.video.start()
            self.mobile_watchdog.start()
            self.voice.start()
            self.world_watcher.start()
            self.vision_lifecycle.start()
            self.discovery.start()
            if self.bridge.embedded:
                self.motors.can_setup.start()
            phase_ms["services_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        except Exception as exc:
            log_hub_event("gateway", "context_start_failed", level="ERROR", summary=f"Gateway start failed: {exc}", exc=exc)
            raise
        try:
            rob = self.profile.primary_robot()
            update_session_meta({
                "app_version": APP_VERSION,
                "assembly_hash": str(rob.assets.compiled_hash or ""),
                "calibration": {
                    "tactile_v13_version": str(getattr(v13, "VERSION", "")),
                    "gravity_stale": bool(rob.calibration_status.gravity_stale),
                    "gravity_verified_digest": str(rob.calibration_status.gravity_verified_digest or ""),
                    "open_deg": float(rob.end_effector.open_deg),
                    "closed_deg": float(rob.end_effector.closed_deg),
                },
                "devices": {
                    "cameras_active": list(self.bridge.active_camera_ids()),
                    "end_effector": str(self.profile.assembly.end_effector or ""),
                    "tactile_sensor": bool(rob.end_effector.tactile_sensor),
                    "mock_sensors": bool(self.bridge.mock_sensors),
                },
                "startup_phase_ms": phase_ms,
            })
        except Exception:
            pass
        self._last_retention_sweep_mono = time.monotonic()
        self._sys_health_thread = threading.Thread(target=self._sys_health_loop, daemon=True, name="rebot-sys-health")
        self._sys_health_thread.start()
        log_hub_event(
            "gateway",
            "context_started",
            level="INFO",
            duration_ms=(time.perf_counter() - t_start) * 1000.0,
            summary=f"ReBotGatewayContext ready (cameras={self.bridge.active_camera_ids()}, plugins={len(self.registry.list_manifests())})",
            data={"cameras": self.bridge.active_camera_ids(), "plugins": len(self.registry.list_manifests()), "phase_timings_ms": phase_ms},
        )

    def stop(self) -> None:
        with self._stop_lock:
            if self._stopped:
                return
            self._stopped = True
        log_hub_event("gateway", "context_stopping", level="INFO", summary="Stopping ReBotGatewayContext safely")
        self.shutdown_event.set()
        self.motors.can_setup.stop()
        self._clear_gravity_test_state()
        self.discovery.stop()
        self.palm_v14.stop()
        self.twin_v15.close()
        self.teleop_hw.stop_stream()
        if get_active_palm_v14_service() is self.palm_v14:
            set_active_palm_v14_service(None)
        if get_active_twin_v15_service() is self.twin_v15:
            set_active_twin_v15_service(None)
        if get_active_teach_manager() is self.teach:
            set_active_teach_manager(None)
        if get_active_teleop_runner() is self.teleop_hw:
            set_active_teleop_runner(None)
        self.teach.shutdown()
        if hasattr(self, "eskf_session") and self.eskf_session is not None:
            self.eskf_session.stop()
            fp = getattr(self.eskf_session, "fp_client", None)
            if fp is not None and hasattr(fp, "stop_server"):
                try:
                    fp.stop_server()
                except Exception:
                    pass
        self.world_watcher.stop()
        if hasattr(self, "vision_lifecycle") and self.vision_lifecycle is not None:
            self.vision_lifecycle.stop(unload=True)
        if self.recorder.is_recording:
            self.recorder.stop()
        if hasattr(self, "incident_mgr") and self.incident_mgr is not None:
            try:
                self.incident_mgr.flush_pending(exit_reason="gateway_stop")
            except Exception:
                pass
        if hasattr(self, "_sys_health_thread") and self._sys_health_thread is not None:
            self._sys_health_thread.join(timeout=0.5)
        self.voice.stop()
        self.mobile_watchdog.stop()
        self.engine.cancel()
        self.video.stop()
        self.bridge.stop()
        import gc
        import sys

        gc.collect()
        if "torch" in sys.modules:
            try:
                tmod = sys.modules["torch"]
                if hasattr(tmod, "cuda") and tmod.cuda.is_available():
                    tmod.cuda.empty_cache()
            except Exception:
                pass


def create_gateway_app(ctx: ReBotGatewayContext, *, manage_lifecycle: bool = False) -> FastAPI:
    """Create the unified ReBot Hub FastAPI application."""

    from .motion import MotionBroker, guarded, group, requires_card
    from rebot_contracts.authorization import motion_approval, reviewed_plan, reviewed_gate

    motion = MotionBroker(ctx)
    ctx.agent.propose_motion = lambda path, source: motion.propose(path, "语音或文字")
    ctx.agent.propose_graph = lambda graph_id, mode: motion.propose("agent/approve", "语音或远程",
        {"graph_id": graph_id, "execution_mode": mode})
    ctx.bridge.operator_required = True

    class _PulseAggregator:
        """Aggregate high-frequency control heartbeats into periodic summary events."""

        def __init__(self, flush_interval_s: float = 15.0) -> None:
            self._lock = threading.Lock()
            self._flush_interval_s = flush_interval_s
            self._buckets: dict[tuple[str, str, str], dict[str, Any]] = {}

        def record_ok(self, path: str, session_id: str, scope: str, latency_ms: float) -> None:
            now_m = time.monotonic()
            key = (path, session_id[:12] if session_id else "", scope or "")
            emit_doc: dict[str, Any] | None = None
            with self._lock:
                b = self._buckets.get(key)
                if b is None:
                    self._buckets[key] = {
                        "count": 1,
                        "timeout_count": 0,
                        "last_mono": now_m,
                        "first_mono": now_m,
                        "max_gap_ms": 0.0,
                        "latencies": [latency_ms],
                    }
                    return
                gap_ms = max(0.0, (now_m - b["last_mono"]) * 1000.0)
                b["last_mono"] = now_m
                b["count"] += 1
                if gap_ms > b["max_gap_ms"]:
                    b["max_gap_ms"] = gap_ms
                if gap_ms > 500.0:
                    b["timeout_count"] += 1
                if len(b["latencies"]) < 256:
                    b["latencies"].append(latency_ms)
                if (now_m - b["first_mono"]) >= self._flush_interval_s:
                    emit_doc = self._pop_summary_locked(key, b, now_m)
            if emit_doc is not None:
                self._emit(emit_doc)

        def flush_key(self, path: str = "", session_id: str = "") -> None:
            sid_p = session_id[:12] if session_id else ""
            now_m = time.monotonic()
            emits: list[dict[str, Any]] = []
            with self._lock:
                keys = [k for k in self._buckets if (not path or k[0] == path) and (not sid_p or k[1] == sid_p)]
                for k in keys:
                    emits.append(self._pop_summary_locked(k, self._buckets[k], now_m))
            for doc in emits:
                self._emit(doc)

        def _pop_summary_locked(self, key: tuple[str, str, str], b: dict[str, Any], now_m: float) -> dict[str, Any]:
            self._buckets.pop(key, None)
            lats = sorted(float(x) for x in b["latencies"])
            n = len(lats)
            p50 = lats[n // 2] if n else 0.0
            p95 = lats[min(n - 1, int(n * 0.95))] if n else 0.0
            mx = lats[-1] if n else 0.0
            return {
                "path": key[0],
                "session_prefix": key[1],
                "scope": key[2],
                "count": b["count"],
                "window_s": round(max(0.0, now_m - b["first_mono"]), 2),
                "max_gap_ms": round(b["max_gap_ms"], 2),
                "timeout_count": b["timeout_count"],
                "latency_p50_ms": round(p50, 2),
                "latency_p95_ms": round(p95, 2),
                "latency_max_ms": round(mx, 2),
            }

        @staticmethod
        def _emit(doc: dict[str, Any]) -> None:
            log_hub_event(
                "gateway.motion",
                "motion_pulse_summary",
                level="WARNING" if doc["timeout_count"] > 0 else "INFO",
                summary=(
                    f"Heartbeat summary {doc['path']}: count={doc['count']} "
                    f"max_gap={doc['max_gap_ms']}ms p95={doc['latency_p95_ms']}ms timeouts={doc['timeout_count']}"
                ),
                data=doc,
            )

    _pulse_agg = _PulseAggregator()
    _client_err_dedup: dict[tuple[str, str, str], dict[str, Any]] = {}
    _client_err_lock = threading.Lock()

    def _safe_extract_error(response: Any) -> tuple[str, str]:
        """Extract `(reason_code, detail)` safely from a FastAPI/Starlette error response."""
        body = getattr(response, "body", None)
        if not body or len(body) > 65_536:
            return "", ""
        try:
            payload = json.loads(body)
        except Exception:
            return "", ""
        if not isinstance(payload, dict):
            return "", ""
        det = payload.get("detail")
        if isinstance(det, dict):
            rc = str(det.get("code") or det.get("reason_code") or "")
            msg = str(det.get("detail") or det.get("message") or det.get("error") or rc)
            if det.get("proposal") and isinstance(det["proposal"], dict):
                return rc or "confirmation_required", msg
            return rc[:80], msg[:400]
        rc = str(payload.get("reason_code") or payload.get("code") or payload.get("error") or "")
        msg = str(det if det is not None else (payload.get("summary") or payload.get("message") or rc))
        return rc[:80], msg[:400]

    def _request_source_label(request: Request) -> str:
        cli = request.headers.get("x-rebot-client", "").strip().lower()
        if cli == "desktop":
            return "desktop"
        if cli == "mobile":
            return "mobile"
        if request.headers.get("x-rebot-source"):
            return str(request.headers.get("x-rebot-source"))[:40]
        host = request.client.host if request.client else ""
        return "local_web" if host in ("127.0.0.1", "::1", "localhost", "testclient") else "remote_web"

    async def watch_sessions():
        while not ctx.shutdown_event.is_set():
            await asyncio.sleep(.075)
            if motion.owner:
                try:
                    await asyncio.to_thread(motion.release, expired_only=True)
                except Exception as exc:
                    log_hub_event("gateway", "session_release_failed", level="ERROR", exc=exc)

    def _install_asyncio_exception_handler() -> None:
        loop = asyncio.get_running_loop()
        orig = loop.get_exception_handler()

        def _handler(lp: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
            exc = context.get("exception")
            msg = str(context.get("message") or "Unhandled asyncio exception")
            if exc is not None or "exception" in msg.lower():
                log_hub_event(
                    "gateway.asyncio",
                    "asyncio_unhandled_exception",
                    level="ERROR",
                    summary=msg[:400],
                    reason_code=type(exc).__name__ if exc else "asyncio_error",
                    exc=exc,
                )
            if orig is not None:
                orig(lp, context)

        loop.set_exception_handler(_handler)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        _install_asyncio_exception_handler()
        watchdog = asyncio.create_task(watch_sessions())
        log_hub_event("gateway", "lifespan_started", level="INFO", summary="FastAPI lifespan active")
        try:
            yield
        finally:
            ctx.shutdown_event.set()
            _pulse_agg.flush_key()
            watchdog.cancel()
            await asyncio.gather(watchdog, return_exceptions=True)
            await asyncio.to_thread(motion.release, reason="gateway_shutdown")
            if manage_lifecycle:
                ctx.stop()
            mark_session_clean_shutdown("gateway_lifespan_exit")

    class OperationRoute(APIRoute):
        def get_route_handler(self):
            handler = super().get_route_handler()
            async def record_failure(request):
                path = self.path.removeprefix("/api/")
                data = {}
                started_session = False
                plan = gate = None
                real = ctx.bridge.backend_name == "real" and request.method == "POST"
                sid = request.headers.get("x-rebot-session", "")
                approval = ""
                if real and path == "robot/safe_home":
                    check_home_latch(ctx.bridge.get_safety_status())
                if real and guarded(path) and path != "motors/right_wall/brake_probe/start":
                    try:
                        data = await request.json() if await request.body() else {}
                        if not isinstance(data, dict):
                            raise ValueError("动作参数必须是对象")
                        pause_only = (path == "teach/replay/toggle_pause" and
                                      ctx.teach.status_dict().get("replaying"))
                        live_frame = (path == "twin/teleop/operator" and
                                      (data.get("action") == "pulse" or (data.get("action") == "preview"
                                       and ctx.twin_v15.status_dict().get("armed"))))
                        if not pause_only and (live_frame or requires_card(path, data)):
                            key = request.headers.get("x-rebot-approval", "")
                            try:
                                require_local_operator(request)
                                local = bool(sid) and request.headers.get("x-rebot-client") == "desktop"
                            except HTTPException:
                                local = False
                            query = request.url.query
                            scope = group(path, data)
                            if path == "twin/teleop/operator":
                                # An operator frame has a 250 ms deadline. Never queue or replay
                                # it after a modal dialog. The session is authorized separately.
                                if not local or not await asyncio.to_thread(motion.heartbeat, sid, "twin"):
                                    raise HTTPException(409, "请先确认本机孪生控制会话，再按住操作")
                                approval = sid
                            elif key:
                                if not local:
                                    raise HTTPException(403, "真机动作只允许本机确认")
                                ticket = await asyncio.to_thread(motion.consume, key, sid, path, data, query)
                                approval = ticket.approval_id
                                if path in ("graph/run", "agent/approve"):
                                    plan = ticket.detail["plan"]
                                elif path in ("graph/resume", "graph/step"):
                                    gate = (ticket.run_id, ticket.detail["node"], ticket.detail["gate"])
                                started_session = bool(motion.owner and motion.owner[0] == sid)
                            elif local and scope and await asyncio.to_thread(motion.heartbeat, sid, scope):
                                approval = sid
                            else:
                                proposal = await asyncio.to_thread(motion.propose, path,
                                    "本机" if local else "远程", data, query, sid if local else "")
                                if not local:
                                    proposal = {k: proposal[k] for k in ("approval_id", "path", "expires_in_s")}
                                raise HTTPException(428, dict(code="confirmation_required",
                                    local=local, proposal=proposal))
                    except (ValueError, TypeError, AttributeError) as exc:
                        raise HTTPException(422, str(exc)) from exc
                gate_token = reviewed_gate.set(gate)
                plan_token = reviewed_plan.set(plan)
                token = motion_approval.set(approval)
                try:
                    response = await handler(request)
                except BaseException:
                    if started_session:
                        await asyncio.to_thread(motion.release, sid)
                    raise
                finally:
                    motion_approval.reset(token)
                    reviewed_plan.reset(plan_token)
                    reviewed_gate.reset(gate_token)
                if real and response.status_code < 400:
                    motion.stopped(path, data, sid)
                    if path in ("graph/pause", "graph/cancel") and motion.graph_owner:
                        await asyncio.to_thread(motion.release)
                body = getattr(response, "body", None)
                if (request.method == "POST" and response.status_code == 200 and response.media_type == "application/json"
                        and body and len(body) <= 512_000
                        and request.url.path not in ("/api/twin/teleop/operator", "/api/motion/session/pulse")):
                    try:
                        payload = json.loads(body)
                    except ValueError:
                        return response
                    if isinstance(payload, dict) and payload.get("ok") is False:
                        if started_session:
                            await asyncio.to_thread(motion.release, sid, reason="operation_failed")
                        detail = payload.get("summary") or payload.get("message") or payload.get("detail") or payload.get("error")
                        rc = str(payload.get("reason_code") or payload.get("code") or payload.get("error") or "business_failed")[:80]
                        log_hub_event(
                            "gateway.http",
                            "operation_failed",
                            level="WARNING",
                            summary=f"{request.url.path} [{rc}] {str(detail)[:400]}",
                            reason_code=rc,
                            data={"path": request.url.path, "error": str(payload.get("error", ""))[:160], "reason_code": rc},
                        )
                return response
            return record_failure

    app = FastAPI(title="ReBot Hub Gateway", version=APP_VERSION, lifespan=lifespan)
    app.router.route_class = OperationRoute
    _ALLOWED_CORS_ORIGINS = [
        "http://127.0.0.1:8080",
        "http://localhost:8080",
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://localhost",
        "capacitor://localhost",
        "tauri://localhost",
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_ALLOWED_CORS_ORIGINS,
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost|\[::1\]|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+|192\.168\.\d+\.\d+)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.ctx = ctx

    # Shared short-TTL cache for blocking RT status RPCs so ws_telemetry never blocks the asyncio event loop.
    _rt_tel_cache: dict[str, Any] = {
        "ts": 0.0,
        "gravity_comp_test": None,
        "cartesian_impedance": None,
        "tcp_pivot": None,
    }
    _rt_tel_lock = asyncio.Lock()

    async def _get_cached_rt_statuses() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        now_m = time.monotonic()
        if (now_m - float(_rt_tel_cache["ts"])) < 0.08 and _rt_tel_cache["gravity_comp_test"] is not None:
            return (
                _rt_tel_cache["gravity_comp_test"],
                _rt_tel_cache["cartesian_impedance"],
                _rt_tel_cache["tcp_pivot"],
            )
        async with _rt_tel_lock:
            now_m = time.monotonic()
            if (now_m - float(_rt_tel_cache["ts"])) < 0.08 and _rt_tel_cache["gravity_comp_test"] is not None:
                return (
                    _rt_tel_cache["gravity_comp_test"],
                    _rt_tel_cache["cartesian_impedance"],
                    _rt_tel_cache["tcp_pivot"],
                )
            def _fetch() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
                return (
                    ctx.get_gravity_comp_test_status(),
                    ctx.get_cartesian_impedance_status(),
                    ctx.get_tcp_pivot_status(),
                )
            g_st, c_st, p_st = await asyncio.to_thread(_fetch)
            _rt_tel_cache["ts"] = time.monotonic()
            _rt_tel_cache["gravity_comp_test"] = g_st
            _rt_tel_cache["cartesian_impedance"] = c_st
            _rt_tel_cache["tcp_pivot"] = p_st
            return g_st, c_st, p_st

    @app.middleware("http")
    async def no_cache_html_middleware(request: Any, call_next: Any) -> Any:
        # Optional LAN Bearer Token guard on non-localhost mutation routes.
        # Safety invariant: /api/robot/estop is ALWAYS 100% unauthenticated and zero-barrier.
        if ctx.auth_enforced and request.method.upper() not in ("GET", "HEAD", "OPTIONS"):
            p_check = request.url.path
            always_open = (
                p_check == "/api/robot/estop"
                or p_check == "/api/pairing/verify"
                or p_check == "/api/health"
                or p_check == "/api/network/discover"
                or p_check.startswith("/downloads/")
            )
            client_host = request.client.host if request.client else ""
            sim_remote = request.headers.get("x-rebot-simulate-remote", "").strip() == "1"
            is_local = (client_host in ("127.0.0.1", "::1", "localhost", "testclient")) and not sim_remote
            if not always_open and not is_local:
                auth_hdr = request.headers.get("authorization", "")
                bearer = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
                tok = bearer or request.headers.get("x-rebot-token", "").strip() or request.query_params.get("token", "").strip()
                if tok != ctx.pairing_token:
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "LAN pairing token required (Authorization: Bearer <token> or X-ReBot-Token)"},
                    )

        t_req = time.perf_counter()
        p = request.url.path
        is_mutation = request.method.upper() not in ("GET", "HEAD", "OPTIONS")
        is_stream = p.startswith("/api/video/") or p.startswith("/ws/") or p.endswith("/stream")
        is_pulse = p == "/api/motion/session/pulse"
        is_log_api = p.startswith("/api/logs/")
        timer = PhaseTimer()
        request.state.phase_timer = timer
        req_id = request.headers.get("x-rebot-request-id", "").strip()
        trace_id = request.headers.get("x-rebot-trace-id", "").strip() or new_trace_id()
        op_id = "" if (is_pulse or is_stream or is_log_api or not is_mutation) else allocate_op_id()
        src = _request_source_label(request)
        q_params = {k: v for k, v in request.query_params.items()} if request.query_params else None

        with log_context(trace_id=trace_id, op_id=op_id, request_id=req_id, source=src):
            try:
                response = await call_next(request)
            except Exception as exc:
                elapsed_ms = round((time.perf_counter() - t_req) * 1000.0, 2)
                log_hub_event(
                    "gateway.http",
                    "unhandled_exception",
                    level="ERROR",
                    summary=f"{request.method} {p} crashed after {elapsed_ms}ms: {exc}",
                    reason_code=f"unhandled_{type(exc).__name__}",
                    duration_ms=elapsed_ms,
                    data={"method": request.method, "path": p, "elapsed_ms": elapsed_ms, "query": q_params},
                    exc=exc,
                )
                if is_mutation and not is_pulse:
                    log_operation(
                        f"{request.method} {p}",
                        status="failed",
                        reason_code=f"unhandled_{type(exc).__name__}",
                        summary=str(exc)[:300],
                        duration_ms=elapsed_ms,
                        params=q_params,
                        phase_timings_ms=timer.snapshot() or None,
                    )
                raise

            elapsed_ms = round((time.perf_counter() - t_req) * 1000.0, 2)
            phases = timer.snapshot()
            try:
                response.headers["X-ReBot-Trace-Id"] = trace_id
                if op_id:
                    response.headers["X-ReBot-Op-Id"] = op_id
            except Exception:
                pass

            if is_pulse and response.status_code == 200:
                sid = request.headers.get("x-rebot-session", "")
                scope = motion.owner[1] if (motion.owner and motion.owner[0] == sid) else ""
                body_bytes = getattr(response, "body", b"")
                ok_flag = True
                if body_bytes and b'"ok":false' in body_bytes.replace(b" ", b""):
                    ok_flag = False
                if ok_flag:
                    _pulse_agg.record_ok(p, sid, scope, elapsed_ms)
            elif response.status_code == 428:
                # Normal local-operator confirmation challenge -> INFO, never pollutes errors.log
                rc, msg = _safe_extract_error(response)
                log_hub_event(
                    "gateway.approval",
                    "approval_challenge",
                    level="INFO",
                    summary=f"{request.method} {p} -> 428 confirmation_required ({elapsed_ms}ms)",
                    reason_code=rc or "confirmation_required",
                    duration_ms=elapsed_ms,
                    data={"method": request.method, "path": p, "status": 428, "elapsed_ms": elapsed_ms, "detail": msg},
                )
            elif response.status_code >= 500:
                rc, msg = _safe_extract_error(response)
                log_hub_event(
                    "gateway.http",
                    "http_5xx",
                    level="ERROR",
                    summary=f"{request.method} {p} -> {response.status_code} ({elapsed_ms}ms): {msg}",
                    reason_code=rc or f"http_{response.status_code}",
                    duration_ms=elapsed_ms,
                    data={"method": request.method, "path": p, "status": response.status_code, "elapsed_ms": elapsed_ms, "detail": msg, "query": q_params, "phase_timings_ms": phases or None},
                )
                if not is_pulse and not is_log_api:
                    log_operation(
                        f"{request.method} {p}",
                        status="failed",
                        http_status=response.status_code,
                        reason_code=rc or f"http_{response.status_code}",
                        summary=msg,
                        duration_ms=elapsed_ms,
                        params=q_params,
                        phase_timings_ms=phases or None,
                    )
            elif response.status_code >= 400:
                rc, msg = _safe_extract_error(response)
                log_hub_event(
                    "gateway.http",
                    "http_4xx",
                    level="WARNING",
                    summary=f"{request.method} {p} -> {response.status_code} ({elapsed_ms}ms): {msg}",
                    reason_code=rc or f"http_{response.status_code}",
                    duration_ms=elapsed_ms,
                    data={"method": request.method, "path": p, "status": response.status_code, "elapsed_ms": elapsed_ms, "detail": msg, "query": q_params, "phase_timings_ms": phases or None},
                )
                if not is_pulse and not is_log_api:
                    log_operation(
                        f"{request.method} {p}",
                        status="rejected" if response.status_code in (401, 403) else "failed",
                        http_status=response.status_code,
                        reason_code=rc or f"http_{response.status_code}",
                        summary=msg,
                        duration_ms=elapsed_ms,
                        params=q_params,
                        phase_timings_ms=phases or None,
                    )
            elif is_mutation and p not in ("/api/logs/client", "/api/twin/teleop/command", "/api/twin/teleop/operator"):
                log_hub_event(
                    "gateway.http",
                    "http_mutation",
                    level="INFO",
                    summary=f"{request.method} {p} -> {response.status_code} ({elapsed_ms}ms)",
                    duration_ms=elapsed_ms,
                    data={"method": request.method, "path": p, "status": response.status_code, "elapsed_ms": elapsed_ms, "query": q_params, "phase_timings_ms": phases or None},
                )
                biz_status = "succeeded"
                biz_rc = ""
                biz_msg = ""
                body_b = getattr(response, "body", None)
                if body_b and len(body_b) <= 65_536 and response.media_type == "application/json":
                    try:
                        pl = json.loads(body_b)
                        if isinstance(pl, dict):
                            if pl.get("ok") is False:
                                biz_status = "failed"
                                biz_rc = str(pl.get("reason_code") or pl.get("error") or "business_failed")[:80]
                                biz_msg = str(pl.get("detail") or pl.get("summary") or pl.get("message") or "")[:300]
                            elif pl.get("status") in ("running", "accepted", "queued") or pl.get("starting") is True:
                                biz_status = "accepted"
                    except Exception:
                        pass
                log_operation(
                    f"{request.method} {p}",
                    status=biz_status,
                    http_status=response.status_code,
                    reason_code=biz_rc,
                    summary=biz_msg,
                    duration_ms=elapsed_ms,
                    params=q_params,
                    phase_timings_ms=phases or None,
                )
            elif not is_stream and elapsed_ms > 500.0:
                log_hub_event(
                    "gateway.http",
                    "http_slow",
                    level="WARNING",
                    summary=f"Slow {request.method} {p} -> {response.status_code} ({elapsed_ms}ms)",
                    reason_code="slow_http_request",
                    duration_ms=elapsed_ms,
                    data={"method": request.method, "path": p, "status": response.status_code, "elapsed_ms": elapsed_ms, "phase_timings_ms": phases or None},
                )
            if p in ("/", "/mobile", "/mobile/") or p.endswith(".html"):
                response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
                response.headers["Pragma"] = "no-cache"
            return response

    # ── Hub Runtime Diagnostics Logs (`hub_log/`) ─────────────────────────
    def require_local_operator(request: Request, *, read=False) -> None:
        # This gateway also serves LAN clients and has permissive CORS for mobile.
        host = request.headers.get("host", "")
        origin = request.headers.get("origin", "")
        if read and not origin and request.headers.get("sec-fetch-site") == "same-origin":
            origin = f"http://{host}"
        allowed_hosts = {f"{name}:{ctx.port}" for name in ("localhost", "127.0.0.1", "[::1]")}
        allowed_origins = {f"http://{h}" for h in allowed_hosts} | {
            "tauri://localhost",
            "http://tauri.localhost",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        }
        is_loopback = bool(request.client and request.client.host in ("127.0.0.1", "::1"))
        fetch_site = request.headers.get("sec-fetch-site", "same-origin")
        is_tauri_or_dev = origin in ("tauri://localhost", "http://tauri.localhost", "http://localhost:5173", "http://127.0.0.1:5173")
        if (
            not is_loopback
            or host not in allowed_hosts
            or origin not in allowed_origins
            or (fetch_site != "same-origin" and not is_tauri_or_dev)
            or any(h in request.headers for h in ("forwarded", "x-forwarded-for", "x-forwarded-host"))
            or request.headers.get("x-rebot-simulate-remote") == "1"
        ):
            raise HTTPException(403, "仅允许本机同源 ReBot Hub 页面操作")

    def _require_local_logs_access(request: Request) -> None:
        if os.environ.get("REBOT_LOGS_ALLOW_REMOTE", "").strip() == "1":
            return
        client_host = request.client.host if request.client else ""
        sim_remote = request.headers.get("x-rebot-simulate-remote", "").strip() == "1"
        is_local = (client_host in ("127.0.0.1", "::1", "localhost", "testclient")) and not sim_remote
        if not is_local:
            raise HTTPException(status_code=403, detail="运行日志详情与诊断包导出默认仅限本机访问")

    def _retention_preview_counts(plan: dict[str, Any]) -> dict[str, int]:
        return {
            "sessions_count": len(plan.get("sessions_to_delete") or []),
            "shards_count": len(plan.get("active_shards_to_delete") or []),
            "safety_files_count": len(plan.get("safety_files_to_delete") or []),
            "total_freed_bytes": int(plan.get("total_freed_bytes") or 0),
        }

    @app.get("/api/logs/sessions")
    def api_logs_sessions(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        return {"ok": True, "sessions": list_log_sessions(limit=limit)}

    @app.get("/api/logs/retention")
    def api_logs_retention_get(request: Request) -> dict[str, Any]:
        _require_local_logs_access(request)
        policy = load_retention_policy()
        storage = get_log_storage_stats()
        plan = evaluate_cleanup_plan(policy=policy)
        return {"ok": True, "policy": policy, "storage": storage, "preview": _retention_preview_counts(plan)}

    @app.post("/api/logs/retention")
    async def api_logs_retention_post(request: Request) -> dict[str, Any]:
        _require_local_logs_access(request)
        require_local_operator(request)
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Invalid retention policy payload")
        reset = bool(body.get("reset", False))
        patch = body.get("patch") if isinstance(body.get("patch"), dict) else {k: v for k, v in body.items() if k != "reset"}
        policy = save_retention_policy(patch, reset=reset)
        storage = get_log_storage_stats()
        plan = evaluate_cleanup_plan(policy=policy)
        log_hub_event("hub_logging", "retention_policy_updated", level="INFO", summary=f"Updated retention policy (enabled={policy['enabled']}, days={policy['max_age_days']}, keep={policy['keep_sessions']}, max_mb={policy['max_total_mb']})", data=policy)
        return {"ok": True, "policy": policy, "storage": storage, "preview": _retention_preview_counts(plan)}

    @app.post("/api/logs/cleanup")
    async def api_logs_cleanup(request: Request) -> dict[str, Any]:
        _require_local_logs_access(request)
        require_local_operator(request)
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        dry_run = bool(body.get("dry_run", True))
        override_keys = ("max_age_days", "keep_sessions", "max_total_mb", "include_legacy_timestamped", "clean_safety_events", "active_session_cap_ratio")
        override = {k: body[k] for k in override_keys if k in body and body[k] is not None}
        result = run_log_cleanup(policy=override or None, dry_run=dry_run, trigger="manual_policy")
        return {
            "ok": True,
            "result": result,
            "storage": get_log_storage_stats(),
            "sessions": list_log_sessions(limit=50),
        }

    @app.post("/api/logs/sessions/delete_batch")
    async def api_logs_sessions_delete_batch(request: Request) -> dict[str, Any]:
        _require_local_logs_access(request)
        require_local_operator(request)
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Invalid delete payload")
        delete_all_closed = bool(body.get("delete_all_closed", False))
        raw_ids = body.get("session_ids") or []
        if not isinstance(raw_ids, list):
            raise HTTPException(status_code=400, detail="session_ids must be a list")
        try:
            res = delete_log_sessions([str(x) for x in raw_ids], delete_all_closed=delete_all_closed)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return {
            **res,
            "storage": get_log_storage_stats(),
            "sessions": list_log_sessions(limit=50),
        }

    @app.delete("/api/logs/sessions/{session_id}")
    def api_logs_session_delete(request: Request, session_id: str) -> dict[str, Any]:
        _require_local_logs_access(request)
        require_local_operator(request)
        try:
            res = delete_log_sessions([session_id])
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        if not res["deleted"] and res["skipped"]:
            raise HTTPException(status_code=409, detail=res["skipped"][0]["reason"])
        return {
            "ok": True,
            "deleted": res["deleted"],
            "freed_bytes": res["freed_bytes"],
            "storage": get_log_storage_stats(),
            "sessions": list_log_sessions(limit=50),
        }

    @app.post("/api/logs/sessions/{session_id}/pin")
    async def api_logs_session_pin(request: Request, session_id: str) -> dict[str, Any]:
        _require_local_logs_access(request)
        require_local_operator(request)
        try:
            body = await request.json()
        except Exception:
            body = {}
        pinned = bool(body.get("pinned", True)) if isinstance(body, dict) else True
        try:
            res = set_session_pinned(session_id, pinned)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return {
            **res,
            "storage": get_log_storage_stats(),
            "sessions": list_log_sessions(limit=50),
        }

    @app.get("/api/logs/tail")
    def api_logs_tail(
        request: Request,
        file: str = Query(default="hub.log"),
        lines: int = Query(default=120, ge=1, le=2000),
        session: str = Query(default="latest"),
    ) -> dict[str, Any]:
        _require_local_logs_access(request)
        try:
            return read_log_tail(filename=file, lines=lines, session=session)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/logs/summary")
    def api_logs_summary(
        request: Request,
        session: str = Query(default="latest"),
        refresh: bool = Query(default=False),
    ) -> dict[str, Any]:
        _require_local_logs_access(request)
        from rebot_contracts import resolve_session_dir
        from rebot_contracts.diagnosis_engine import analyze_session, write_session_reports

        try:
            if refresh:
                write_session_reports(resolve_session_dir(session))
            return {"ok": True, **analyze_session(session=session)}
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/logs/events")
    def api_logs_events(
        request: Request,
        session: str = Query(default="latest"),
        subsystem: str = Query(default=""),
        level: str = Query(default=""),
        trace_id: str = Query(default=""),
        run_id: str = Query(default=""),
        reason_code: str = Query(default=""),
        q: str = Query(default=""),
        since_ts: float | None = Query(default=None),
        until_ts: float | None = Query(default=None),
        include_normal_428: bool = Query(default=True),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        _require_local_logs_access(request)
        from rebot_contracts.diagnosis_engine import query_events

        try:
            return query_events(
                session=session,
                subsystem=subsystem,
                level=level,
                trace_id=trace_id,
                run_id=run_id,
                reason_code=reason_code,
                q=q,
                since_ts=since_ts,
                until_ts=until_ts,
                include_normal_428=include_normal_428,
                limit=limit,
                offset=offset,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/logs/operations")
    def api_logs_operations(
        request: Request,
        session: str = Query(default="latest"),
        status: str = Query(default=""),
        subsystem: str = Query(default=""),
        q: str = Query(default=""),
        failed_only: bool = Query(default=False),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        _require_local_logs_access(request)
        from rebot_contracts.diagnosis_engine import query_operations

        try:
            return query_operations(
                session=session,
                status=status,
                subsystem=subsystem,
                q=q,
                failed_only=failed_only,
                limit=limit,
                offset=offset,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/logs/trace/{trace_id}")
    def api_logs_trace(
        request: Request,
        trace_id: str,
        session: str = Query(default="latest"),
    ) -> dict[str, Any]:
        _require_local_logs_access(request)
        from rebot_contracts.diagnosis_engine import trace_operation

        try:
            return trace_operation(trace_id, session=session)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/logs/incidents")
    def api_logs_incidents(
        request: Request,
        session: str = Query(default="latest"),
    ) -> dict[str, Any]:
        _require_local_logs_access(request)
        from rebot_contracts.diagnosis_engine import list_incidents

        return {"ok": True, "session_id": session, "incidents": list_incidents(session=session)}

    @app.get("/api/logs/incidents/{incident_id}")
    def api_logs_incident_detail(
        request: Request,
        incident_id: str,
        session: str = Query(default="latest"),
        max_points: int = Query(default=480, ge=20, le=2000),
    ) -> dict[str, Any]:
        _require_local_logs_access(request)
        from rebot_contracts.diagnosis_engine import load_incident_detail

        try:
            return load_incident_detail(incident_id, session=session, max_points=max_points)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/logs/diagnosis")
    def api_logs_diagnosis(
        request: Request,
        session: str = Query(default="latest"),
        refresh: bool = Query(default=False),
    ) -> dict[str, Any]:
        _require_local_logs_access(request)
        from rebot_contracts import resolve_session_dir
        from rebot_contracts.diagnosis_engine import analyze_session, render_diagnosis_markdown, write_session_reports

        try:
            if refresh:
                write_session_reports(resolve_session_dir(session))
            analysis = analyze_session(session=session)
            return {"ok": True, "session_id": analysis["session_id"], "analysis": analysis, "markdown": render_diagnosis_markdown(analysis)}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/logs/export")
    def api_logs_export(
        request: Request,
        session: str = Query(default="latest"),
        include_mcap: bool = Query(default=False),
    ) -> Any:
        _require_local_logs_access(request)
        import tempfile
        from fastapi.responses import FileResponse
        from rebot_contracts.diagnosis_engine import export_sanitized_bundle

        try:
            tmp_dir = Path(tempfile.mkdtemp(prefix="rebot_diag_"))
            out_zip = export_sanitized_bundle(
                session=session,
                output_path=tmp_dir / f"rebot_diag_{Path(session).name}.zip",
                include_mcap=include_mcap,
            )
            return FileResponse(
                path=str(out_zip),
                media_type="application/zip",
                filename=out_zip.name,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/logs/artifact")
    def api_logs_artifact(
        request: Request,
        artifact_id: str = Query(...),
        session: str = Query(default="latest"),
    ) -> Any:
        _require_local_logs_access(request)
        from fastapi.responses import FileResponse
        from rebot_contracts.diagnosis_engine import analyze_session

        try:
            analysis = analyze_session(session=session)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        match = next((a for a in (analysis.get("artifacts") or []) if a.get("artifact_id") == artifact_id), None)
        if not match:
            raise HTTPException(status_code=404, detail="Artifact not found")
        ap = Path(str(match.get("path") or ""))
        if not ap.is_file():
            raise HTTPException(status_code=404, detail="Artifact file missing")
        return FileResponse(path=str(ap), filename=ap.name)

    @app.post("/api/logs/client")
    async def api_logs_client(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception:
            body = {}
        lvl = str(body.get("level", "ERROR")).upper()
        if lvl == "WARN":
            lvl = "WARNING"
        if lvl not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            lvl = "ERROR"
        msg = str(body.get("message", ""))[:1000]
        src = str(body.get("source", "web_client"))[:120]
        detail_obj = body.get("detail")
        err_type = str(body.get("error_type") or (detail_obj.get("name") if isinstance(detail_obj, dict) else "") or "")[:80]
        loc = str(body.get("location") or (detail_obj.get("stack", "").splitlines()[0] if isinstance(detail_obj, dict) and isinstance(detail_obj.get("stack"), str) and detail_obj.get("stack") else ""))[:120]
        sig = (src, err_type or lvl, (loc or msg)[:120])
        now_m = time.monotonic()
        repeat_count = 1
        first_ts = time.time()
        with _client_err_lock:
            entry = _client_err_dedup.get(sig)
            if entry and (now_m - entry["last_mono"]) < 60.0:
                entry["count"] += 1
                entry["last_mono"] = now_m
                entry["last_ts"] = time.time()
                if entry["count"] not in (2, 5, 10, 20, 50, 100) and entry["count"] % 100 != 0:
                    return {"ok": True, "deduplicated": True, "repeat_count": entry["count"]}
                repeat_count = entry["count"]
                first_ts = entry["first_ts"]
            else:
                if len(_client_err_dedup) > 256:
                    _client_err_dedup.clear()
                _client_err_dedup[sig] = {"first_ts": first_ts, "last_ts": first_ts, "last_mono": now_m, "count": 1}
        suffix = f" (repeat={repeat_count})" if repeat_count > 1 else ""
        log_hub_event(
            "web_client",
            "client_log",
            level=lvl,
            summary=f"[{src}] {msg}{suffix}",
            reason_code=err_type or "client_error",
            source=src,
            data={
                "source": src,
                "error_type": err_type,
                "location": loc,
                "detail": detail_obj,
                "repeat_count": repeat_count,
                "first_ts": round(first_ts, 3),
                "last_ts": round(time.time(), 3),
            },
        )
        return {"ok": True, "repeat_count": repeat_count}

    # ── Health, Network Discovery, LAN Auth & Pairing ─────────────────────
    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        rt = ctx.bridge.is_rt_connected() and ctx.bridge.get_safety_status().rt_connected
        cameras = ctx.get_cameras_runtime_summary(refresh_usb=False)
        missing = [c["cam_id"] for c in cameras if c["required"] and
                   (not c["active"] or c["warming"] or c["camera_error"])]
        errors = {c["cam_id"]: c["camera_error"] for c in cameras if c["camera_error"]}
        return {
            "ready": rt,
            "startup_stage": ("rt_offline" if not rt else "degraded" if errors else
                              "cameras_starting" if any(c["warming"] for c in cameras) else
                              "degraded" if missing else "ready"),
            "missing_required_cameras": missing,
            "camera_errors": errors,
            "ok": True,
            "version": APP_VERSION,
            "pid": os.getpid(),
            "profile_id": ctx.profile.profile_id,
            "backend": ctx.bridge.backend_name,
            "rt_connected": rt,
            "plugins": len(ctx.registry.list_manifests()),
            "skills": len(ctx.skill_loader.list_skills()),
            "cameras": ctx.bridge.active_camera_ids(),
            "voice_enabled": ctx.voice.enabled,
            "mobile_armed": ctx.mobile_watchdog.status_dict()["armed_count"],
            "auth_enforced": ctx.auth_enforced,
            "free_teach_active": ctx.teach.status_dict()["active"],
        }

    @app.get("/api/network/discover")
    def api_network_discover() -> dict[str, Any]:
        cands = _detect_lan_candidates()
        lan_ip = cands[0]["ip"] if cands else _detect_lan_ip()
        return {
            "ok": True,
            "service": "rebot_hub",
            "lan_ip": lan_ip,
            "lan_candidates": cands,
            "port": ctx.port,
            "url": f"http://{lan_ip}:{ctx.port}",
            "udp_discovery_port": ctx.discovery.bound_port,
            "profile_id": ctx.profile.profile_id,
            "backend": ctx.bridge.backend_name,
            "auth_enforced": ctx.auth_enforced,
        }

    @app.get("/api/security/auth")
    def api_security_auth_get() -> dict[str, Any]:
        return {
            "ok": True,
            "auth_enforced": ctx.auth_enforced,
            "estop_always_exempt": True,
            "token_preview": f"{ctx.pairing_token[:4]}***",
        }

    @app.post("/api/security/auth")
    def api_security_auth_set(request: Request, req: AuthPolicyRequest) -> dict[str, Any]:
        require_local_operator(request)
        ctx.auth_enforced = bool(req.auth_enforced)
        return {
            "ok": True,
            "auth_enforced": ctx.auth_enforced,
            "estop_always_exempt": True,
        }

    def _find_android_apk() -> Path | None:
        hub_root = get_hub_root()
        candidates = [
            hub_root / "apps" / "mobile-capacitor" / "releases" / "ReBot-Mobile.apk",
            hub_root / "apps" / "mobile-capacitor" / "android" / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk",
        ]
        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    @app.get("/downloads/ReBot-Mobile.apk")
    def api_download_android_apk() -> FileResponse:
        apk = _find_android_apk()
        if apk is None:
            raise HTTPException(status_code=404, detail="Android APK not built yet; run bash scripts/build_android_apk.sh")
        return FileResponse(
            path=str(apk),
            media_type="application/vnd.android.package-archive",
            filename="ReBot-Mobile.apk",
        )

    @app.get("/api/pairing/qr")
    def api_pairing_qr(request: Request, ip: str | None = Query(default=None), target: str = Query(default="mobile")) -> dict[str, Any]:
        client_host = request.client.host if request.client else ""
        sim_remote = request.headers.get("x-rebot-simulate-remote", "").strip() == "1"
        is_local = (client_host in ("127.0.0.1", "::1", "localhost", "testclient")) and not sim_remote
        if not is_local:
            raise HTTPException(status_code=403, detail="Pairing QR and token are only accessible from localhost")
        cands = _detect_lan_candidates()
        chosen_ip = ip.strip() if ip and ip.strip() else (cands[0]["ip"] if cands else _detect_lan_ip())
        url = f"http://{chosen_ip}:{ctx.port}"
        mobile_url = f"{url}/mobile/?hub={url}&token={ctx.pairing_token}"
        apk_url = f"{url}/downloads/ReBot-Mobile.apk"
        apk_path = _find_android_apk()
        pairing_uri = f"rebot-hub://pair?url={url}&token={ctx.pairing_token}"
        qr_payload = apk_url if target == "apk" else mobile_url
        return {
            "lan_ip": chosen_ip,
            "lan_candidates": cands,
            "port": ctx.port,
            "url": url,
            "mobile_url": mobile_url,
            "apk_url": apk_url,
            "apk_available": apk_path is not None,
            "apk_size_mb": round(apk_path.stat().st_size / (1024 * 1024), 2) if apk_path is not None else 0.0,
            "qr_target": "apk" if target == "apk" else "mobile",
            "token": ctx.pairing_token,
            "pairing_uri": pairing_uri,
            "qr_svg": generate_pairing_qr_svg(qr_payload),
        }

    @app.post("/api/pairing/verify")
    def api_pairing_verify(req: PairingVerifyRequest) -> dict[str, Any]:
        if req.token != ctx.pairing_token:
            raise HTTPException(status_code=403, detail="Invalid pairing token")
        status = ctx.mobile_watchdog.register_session(req.client_id, req.device_name)
        return {
            "ok": True,
            "client_id": req.client_id,
            "profile_id": ctx.profile.profile_id,
            "mobile": status,
        }

    def _serialize_camera_list() -> list[dict[str, Any]]:
        return ctx.get_cameras_runtime_summary(refresh_usb=False)

    tactile_cache = {}
    tactile_cache_lock = threading.Lock()

    def tactile_snapshot():
        now = time.monotonic()
        if now - tactile_cache.get("at", -1.0) > 0.05 and tactile_cache_lock.acquire(False):

            def refresh_guard():
                try:
                    guard = ctx.bridge.get_tactile_guard_status()
                    tactile_cache.update(guard=guard, at=time.monotonic())
                except Exception:
                    tactile_cache.update(guard={"ok": False}, at=time.monotonic())
                finally:
                    tactile_cache_lock.release()

            threading.Thread(target=refresh_guard, name="tactile-status", daemon=True).start()
        cfg_snap = {
            k: v
            for k, v in ctx.vision_grasp_config.snapshot().items()
            if k in TactileConfigRequest.model_fields
        }
        merged_guard = (
            dict(tactile_cache.get("guard", {}))
            if now - tactile_cache.get("at", -1.0) < 0.3
            else {"ok": False}
        )
        if not merged_guard.get("session_id"):
            cfg_tier = str(cfg_snap.get("force_tier") or merged_guard.get("active_tier") or "L4_standard")
            if cfg_tier == "auto":
                merged_guard["auto_mode"] = True
                manual_req = cfg_snap.get("stepless_target_force_adc")
                merged_guard["target_force_adc"] = float(manual_req) if manual_req is not None else None
            elif cfg_tier in v13.LEVELS:
                eff_target, eff_peak, eff_hold = v13.LEVELS[cfg_tier]["effective"]
                merged_guard["auto_mode"] = False
                merged_guard["active_tier"] = cfg_tier
                merged_guard["target_force_adc"] = float(eff_target)
                merged_guard["max_peak_taxel_adc"] = float(eff_peak)
                merged_guard["max_hold_force_adc"] = float(eff_hold)
        return {
            "max_target_adc": 12500 if ctx.profile.primary_robot().tactile_enhanced_limits else 8000,
            "gravity_ff_available": ctx.profile.primary_robot().tactile_gravity_ff,
            **merged_guard,
            "sampling": getattr(ctx.bridge.sensor_daemon, "tactile_rates", {}),
            "calibration": getattr(ctx.bridge.sensor_daemon, "tare_status", {}),
            "config": cfg_snap,
        }

    @app.post("/api/tactile/config")
    def tactile_config(req: TactileConfigRequest):
        status = ctx.bridge.get_tactile_guard_status()
        if not status.get("ok") or status.get("session_id") != req.session_id:
            raise HTTPException(409, "触觉会话已变更或不可用")
        patch = req.model_dump(exclude_unset=True, exclude={"session_id"})
        try:
            if req.session_id:
                if set(patch) != {"stepless_target_force_adc"} or status.get("phase") != "HOLDING":
                    raise HTTPException(409, "持物时仅允许微调目标力")
                result = ctx.bridge.set_tactile_config(
                    session_id=req.session_id, manual_target_force_adc=req.stepless_target_force_adc
                )
                if not result.get("ok"):
                    raise HTTPException(409, result.get("error", "触觉控制器拒绝修改"))
                return result
            if (
                patch.get("gravity_feedforward_enabled")
                and not ctx.profile.primary_robot().tactile_gravity_ff
            ):
                raise HTTPException(409, "工作站未启用重力前馈")
            if status.get("v13_held") or ctx.belief.held_object:
                raise HTTPException(409, "持物期间力控模式已锁定")
            config = ctx.vision_grasp_config.update(patch)
            eff_tier = config.get("force_tier")
            if eff_tier == "auto" or eff_tier in v13.LEVELS:
                try:
                    ctx.bridge.set_tactile_config(force_tier=str(eff_tier))
                    tactile_cache.pop("at", None)
                except Exception:
                    pass
            return {
                "ok": True,
                "config": {k: v for k, v in config.items() if k in TactileConfigRequest.model_fields},
            }
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/tactile/memory")
    def tactile_memory(limit: int = Query(20, ge=1, le=100)):
        from rebot_grasp_plugins.force_policy import GraspMemoryStore

        return {"items": GraspMemoryStore().list_recent(limit)}

    @app.get("/api/state")
    def api_state() -> dict[str, Any]:
        ctx.belief.update_vram_status(ctx.vram.status_dict())
        snap = ctx.belief.snapshot_dict()
        snap["app_version"] = APP_VERSION
        snap["profile_id"] = ctx.profile.profile_id
        snap["assembly_hash"] = ctx.profile.primary_robot().assets.compiled_hash
        snap["has_tactile"] = bool(ctx.profile.primary_robot().end_effector.tactile_sensor)
        _ee = ctx.profile.primary_robot().end_effector
        snap["gripper_range"] = {"closed_deg": float(_ee.closed_deg), "open_deg": float(_ee.open_deg)}
        snap["backend"] = ctx.bridge.backend_name
        snap["mock_sensors"] = bool(ctx.bridge.mock_sensors)
        snap["cameras"] = _serialize_camera_list()
        snap["llm"] = ctx.llm_router.status_dict(allow_blocking_probe=False)
        snap["recording"] = {
            "active": ctx.recorder.is_recording,
            "file_id": ctx.recorder.active_path.name if ctx.recorder.active_path else "",
        }
        snap["pointcloud_meta"] = ctx.video.pointcloud_meta()
        snap["voice"] = ctx.voice.status().model_dump(mode="json")
        snap["world_watcher"] = ctx.world_watcher.status_dict()
        snap["vision_models"] = ctx.vision_lifecycle.status_dict()
        snap["free_teach"] = ctx.teach.status_dict()
        snap["gravity_comp_test"] = ctx.get_gravity_comp_test_status()
        snap["cartesian_impedance"] = ctx.get_cartesian_impedance_status()
        snap["tcp_pivot"] = ctx.get_tcp_pivot_status()
        snap["handeye_session"] = ctx.get_handeye_session()
        snap["vision_grasp_session"] = ctx.get_vision_grasp_session()
        snap["palm_follow"] = ctx.palm_v14.status_dict()
        snap["twin_teleop"] = ctx.twin_v15.status_dict()
        snap["skill_workspace"] = ctx.get_skill_workspace_state()
        snap["sorting_session"] = ctx.get_sorting_session_state()
        snap["eskf_tracking"] = ctx.get_eskf_tracking_state()
        snap["mit_autotune"] = ctx.get_mit_autotune_state()
        snap["control_parameters"] = control_parameters()
        snap["tactile_guard"]=tactile_snapshot()
        snap["tactile_calib_session"] = ctx.get_tactile_calib_session()
        snap["gripper_check_session"] = ctx.get_gripper_check_session()
        snap["security"] = {"auth_enforced": ctx.auth_enforced}
        snap["mobile"] = {
            "watchdog": ctx.mobile_watchdog.status_dict(),
            "companion": ctx.companion.snapshot(),
        }
        return snap

    # ── L0 Robot Safety & Control Lease ───────────────────────────────────
    @app.post("/api/robot/enable")
    def api_robot_enable() -> dict[str, Any]:
        try:
            st = ctx.bridge.enable_motors()
            return {"ok": True, "safety": st.model_dump(mode="json")}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/robot/disable")
    def api_robot_disable(req: DisableRobotRequest | None = Body(default=None)) -> dict[str, Any]:
        confirm_viscous = bool(req.confirm_viscous_disable) if req is not None else False
        # Pre-check if viscous confirmation will be required BEFORE tearing down active controllers.
        if not confirm_viscous:
            st_pre = ctx.bridge.get_safety_status()
            if st_pre.motors_enabled and (st_pre.estop_latched or st_pre.m6_fault_latched):
                js_pre = ctx.bridge.read_joint_state()
                q_pre = np.asarray(js_pre.q_act_rad, dtype=float) if js_pre is not None else None
                elevated_pre = q_pre is None or not np.isfinite(q_pre).all() or float(np.max(np.abs(q_pre))) > 0.12
                if elevated_pre:
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            "viscous_disable_confirm_required: 机械臂处于抬起状态且存在急停/M6故障锁定，"
                            "无法自动安全归零；请先人工可靠托住机械臂，再确认执行防摔阻尼失能"
                        ),
                    )
        ctx._clear_gravity_test_state()
        ctx._stop_cartesian_impedance_if_active()
        ctx._stop_tcp_pivot_if_active()
        ctx.palm_v14.on_estop()
        ctx.twin_v15.close()
        ctx.teleop_hw.stop_stream()
        try:
            st = ctx.bridge.disable_motors(confirm_viscous_disable=confirm_viscous)
            return {"ok": True, "safety": st.model_dump(mode="json")}
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    def check_home_latch(st):
        if st.estop_latched or st.m6_fault_latched:
            details = st.right_guard_details or {}
            reasons = [st.estop_source, st.m6_reason, *st.secondary_faults]
            missing = st.can_missing_ids or details.get("missing_ids_20ms") or details.get("missing_ids_budget")
            if missing:
                reasons.append(f"缺帧电机 ID={missing}")
            if details.get("max_feedback_age_ms") is not None:
                reasons.append(f"最大帧龄={details['max_feedback_age_ms']}ms")
            if details.get("predicted_clearance_m") is not None:
                reasons.append(f"预计停止间隙 {details['predicted_clearance_m']*1000:.1f} mm")
            reasons.extend(st.reset_blockers)
            reasons.append("禁止自动归位。排除故障并确认现场安全后手动复位急停及故障，再单独请求归位")
            raise HTTPException(status_code=409, detail="；".join(dict.fromkeys(filter(None, reasons))))

    @app.post("/api/robot/safe_home")
    def api_robot_safe_home(disable_on_done: bool = False) -> dict[str, Any]:
        ctx._clear_gravity_test_state()
        ctx._clear_ws_teach_state()
        ctx._stop_cartesian_impedance_if_active()
        ctx._stop_tcp_pivot_if_active()
        ctx.palm_v14.on_estop()
        ctx.twin_v15.close()
        ctx.teleop_hw.stop_stream()
        ctx.engine.cancel()
        try:
            st = ctx.bridge.safe_home(disable_on_done=disable_on_done)
        except RuntimeError as exc:
            st = ctx.bridge.get_safety_status()
            if not (st.estop_latched or st.m6_fault_latched):
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        check_home_latch(st)
        return {"ok": True, "safety": st.model_dump(mode="json")}

    @app.post("/api/robot/estop")
    def api_robot_estop() -> dict[str, Any]:
        # 1. Hardware L0 E-Stop FIRST (<3 ms) — never wait on L2/GPU teardown before freezing 48V motors!
        try:
            st = ctx.bridge.trigger_estop(source="web_ui_button")
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        ctx._clear_gravity_test_state()
        ctx.engine.cancel()
        ctx.palm_v14.on_estop()
        ctx.twin_v15.on_estop()
        ctx.teleop_hw.stop_stream()
        ctx.teleop_devices.on_estop()
        ctx.teach.on_estop()
        ctx.agent.clear_teach_approval()
        return {"ok": True, "safety": st.model_dump(mode="json")}

    @app.post("/api/robot/clear_estop")
    def api_robot_clear_estop() -> dict[str, Any]:
        try:
            st = ctx.bridge.clear_estop()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if st.estop_latched or st.m6_fault_latched or not st.rt_connected:
            raise HTTPException(status_code=409, detail="；".join(st.reset_blockers) or "未确认实时层复位成功")
        ctx.teleop_devices.clear_estop_lock()
        return {"ok": True, "safety": st.model_dump(mode="json")}

    @app.post("/api/robot/jog")
    def api_robot_jog(req: JogRequest) -> dict[str, Any]:
        from rebot_core import PluginExecutionContext

        pctx = PluginExecutionContext(
            bridge=ctx.bridge,
            belief=ctx.belief,
            profile=ctx.profile,
            vram=ctx.vram,
            execution_mode=req.execution_mode,
        )
        res = ctx.registry.execute_plugin(
            "teleop.delta_jog",
            pctx,
            {"delta_q_rad": req.delta_q_rad, "max_speed_rad_s": req.max_speed_rad_s},
        )
        return {"ok": res.ok, "summary": res.summary, "data": res.data, "error": res.error}

    @app.post("/api/lease/acquire")
    def api_lease_acquire(req: LeaseAcquireRequest) -> dict[str, Any]:
        if ctx.bridge.backend_name == "real" and (req.holder == "digital_twin_v15" or ctx.twin_v15.is_active):
            raise HTTPException(409, "请通过本机孪生会话操作")
        try:
            lease = ctx.bridge.acquire_motion_lease(req.holder, ControlMode(req.mode), auto_enable_in_sim=True)
            return {"ok": True, "lease": lease.model_dump(mode="json")}
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/lease/heartbeat")
    def api_lease_heartbeat(req: LeaseIdRequest) -> dict[str, Any]:
        try:
            lease = ctx.bridge.leases.heartbeat(req.lease_id or "")
            return {"ok": True, "lease": lease.model_dump(mode="json")}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/lease/release")
    def api_lease_release(req: LeaseIdRequest) -> dict[str, Any]:
        try:
            st = ctx.bridge.release_motion_lease(req.lease_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"ok": True, "lease": st.active_lease.model_dump(mode="json"), "safety": st.model_dump(mode="json")}

    # ── Agent Chat (JSON & SSE) + Memory ──────────────────────────────────
    from .agent_workspace import Workspace
    workspace = Workspace(ctx, app)

    @app.post("/api/agent/chat")
    def api_agent_chat(req: ChatRequest, request: Request) -> dict[str, Any]:
        try:
            return workspace.run(req, workspace.authorize(request,req))
        except (ValueError,RuntimeError) as exc:
            raise HTTPException(409,str(exc)) from exc

    @app.post("/api/agent/chat/stream")
    async def api_agent_chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
        local_user = workspace.authorize(request,req)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        def _on_agent_event(ev: dict[str, Any]) -> None:
            ev_type = str(ev.get("type") or "status")
            loop.call_soon_threadsafe(queue.put_nowait, (ev_type, ev))

        def _worker() -> None:
            try:
                payload = workspace.run(req,local_user,_on_agent_event)
                loop.call_soon_threadsafe(queue.put_nowait, ("done", payload))
            except Exception as exc:
                log_hub_event("gateway", "chat_stream_error", level="ERROR", summary=f"SSE chat error: {exc}")
                loop.call_soon_threadsafe(queue.put_nowait, ("error", {"type": "error", "error": str(exc)}))

        threading.Thread(target=_worker, daemon=True, name="rebot-agent-sse").start()

        async def event_gen() -> AsyncIterator[str]:
            while True:
                ev_type, ev_payload = await queue.get()
                yield f"event: {ev_type}\ndata: {json.dumps(ev_payload, ensure_ascii=False)}\n\n"
                if ev_type in ("done", "error"):
                    break

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/agent/approve")
    def api_agent_approve(req: ApproveGraphRequest) -> dict[str, Any]:
        try:
            result = ctx.agent.approve_and_run(req.graph_id, execution_mode=req.execution_mode,
                force_tier=req.force_tier, force_control_mode=req.force_control_mode)
            if req.graph_id not in ctx.agent.pending_graphs:
                ctx.companion.clear_mirrored_card()
            return result
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/agent/reject/{graph_id}")
    def api_agent_reject(graph_id: str):
        if not motion.reject_graph(graph_id):
            raise HTTPException(409, "提案已失效或已消费")
        return {"ok": True, "graph_id": graph_id}

    @app.get("/api/agent/models")
    def api_agent_models() -> dict[str, Any]:
        return {
            "ok": True,
            "active_backend": ctx.llm_router.active_backend,
            "llm": ctx.llm_router.status_dict(),
            "models": ctx.llm_router.list_models(),
            "providers": ctx.llm_router.list_providers(),
        }

    @app.post("/api/agent/models/refresh")
    def api_agent_models_refresh() -> dict[str, Any]:
        ctx.llm_router.refresh_local_models(force=True, allow_blocking=True)
        return {
            "ok": True,
            "active_backend": ctx.llm_router.active_backend,
            "llm": ctx.llm_router.status_dict(allow_blocking_probe=True),
            "models": ctx.llm_router.list_models(allow_blocking_probe=True),
            "providers": ctx.llm_router.list_providers(allow_blocking_probe=True),
        }

    @app.post("/api/agent/models/config")
    def api_agent_models_config(req: ProviderConfigRequest) -> dict[str, Any]:
        try:
            res = ctx.llm_router.configure_provider(
                req.provider_id,
                api_key=req.api_key,
                base_url=req.base_url,
                model_id=req.model_id,
                clear_key=req.clear_key,
            )
            return {
                **res,
                "llm": ctx.llm_router.status_dict(),
                "models": ctx.llm_router.list_models(),
                "providers": ctx.llm_router.list_providers(),
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/agent/models/test")
    def api_agent_models_test(req: BackendSwitchRequest) -> dict[str, Any]:
        try:
            return ctx.llm_router.test_backend(req.backend)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/agent/backend")
    def api_agent_backend(req: BackendSwitchRequest) -> dict[str, Any]:
        try:
            ctx.llm_router.set_backend(req.backend)
            return {"ok": True, "llm": ctx.llm_router.status_dict()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/agent/memory")
    def api_agent_memory() -> dict[str, Any]:
        return ctx.memory.summary_dict()

    @app.post("/api/agent/clear")
    def api_agent_clear() -> dict[str, Any]:
        ctx.memory.clear_working()
        ctx.agent.pending_graphs.clear()
        ctx.agent.clear_teach_approval()
        return {"ok": True, "memory": ctx.memory.summary_dict()}

    # ── Plugins, Skills & HybridTaskGraph ─────────────────────────────────
    @app.get("/api/plugins")
    def api_plugins() -> dict[str, Any]:
        out = []
        for m in ctx.registry.list_manifests():
            d = m.model_dump(mode="json")
            comp = get_plugin_composability(m.id)
            d["composable"] = comp["composable"]
            d["composability_reason"] = comp["composability_reason"]
            d["category_cn"] = comp["category_cn"]
            d["label_cn"] = comp["label_cn"]
            if comp["ui_schema"]:
                d["ui_schema"] = comp["ui_schema"]
            out.append(d)
        return {"plugins": out}

    @app.get("/api/skills")
    def api_skills() -> dict[str, Any]:
        out = []
        from rebot_contracts.grippers import skill_available
        for s in ctx.skill_loader.list_skills():
            if not skill_available(ctx.profile, s.name):
                continue
            wf_spec = ctx.skill_loader.load_workflow(s.name) if s.has_workflow else None
            wf = wf_spec.model_dump(mode="json") if wf_spec is not None else None
            comp = get_skill_composability(s.name, wf_spec)
            out.append(
                {
                    "name": s.name,
                    "title": s.title,
                    "category": s.category,
                    "description": s.description,
                    "triggers": s.triggers,
                    "risk_tier": s.risk_tier,
                    "composable": comp["composable"],
                    "composability_reason": comp["composability_reason"],
                    "block_params_schema": comp["block_params_schema"],
                    "workflow": wf,
                }
            )
        return {"skills": out}

    @app.post("/api/graph/run")
    def api_graph_run(req: GraphRunRequest) -> dict[str, Any]:
        try:
            ctx.engine.validate_start(req.graph, req.start_node_id)
            run_id = ctx.engine.start_async(req.graph, start_node_id=req.start_node_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return {"ok": True, "run_id": run_id, "graph_state": ctx.engine.snapshot()}

    @app.post("/api/graph/update")
    def api_graph_update(req: GraphRunRequest) -> dict[str, Any]:
        try:
            snap = ctx.engine.update_graph(req.graph)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"ok": True, "graph_state": snap}

    @app.post("/api/graph/pause")
    def api_graph_pause() -> dict[str, Any]:
        return {"ok": True, "graph_state": ctx.engine.pause()}

    @app.post("/api/graph/resume")
    def api_graph_resume() -> dict[str, Any]:
        try:
            return {"ok": True, "graph_state": ctx.engine.resume()}
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/graph/step")
    def api_graph_step() -> dict[str, Any]:
        try:
            return {"ok": True, "graph_state": ctx.engine.step()}
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/graph/cancel")
    def api_graph_cancel() -> dict[str, Any]:
        return {"ok": True, "graph_state": ctx.engine.cancel()}

    @app.post("/api/graph/validate")
    def api_graph_validate(req: GraphRunRequest) -> dict[str, Any]:
        return ctx.engine.validate_graph(req.graph)

    @app.post("/api/graph/expand")
    def api_graph_expand(req: GraphRunRequest) -> dict[str, Any]:
        try:
            expanded, macro_meta = ctx.engine.expand_graph(req.graph)
            return {"ok": True, "graph": expanded.model_dump(mode="json"), "macro_meta": macro_meta}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/graph/save_skill")
    def api_graph_save_skill(req: SaveSkillRequest) -> dict[str, Any]:
        try:
            sk = ctx.skill_loader.save_graph_as_skill(
                req.graph,
                name=req.name,
                title=req.title,
                description=req.description,
                category=req.category,
                risk_tier=req.risk_tier,
                triggers=req.triggers or [req.name],
            )
            return {
                "ok": True,
                "skill": {
                    "name": sk.name,
                    "title": sk.title,
                    "category": sk.category,
                    "risk_tier": sk.risk_tier,
                    "dir": str(sk.skill_dir),
                },
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ── URDF Hardware Studio & Calibration Center ─────────────────────────
    @app.get("/api/profiles")
    def api_profiles() -> dict[str, Any]:
        items = []
        for p in workbench.paths():
            prof = load_profile(p)
            items.append(
                {
                    "profile_id": prof.profile_id,
                    "kind": "user" if p.parent == workbench.personal() else "workstation" if p.stem == "b601_rs_workstation" else "preset",
                    "description": prof.description,
                    "assembly": prof.assembly.model_dump(mode="json"),
                    "wrist": wrist.summary(prof.assembly),
                    "cameras": [c.model_dump(mode="json") for c in prof.cameras],
                    "calibration_status": prof.primary_robot().calibration_status.model_dump(mode="json"),
                    "active": prof.profile_id == ctx.profile.profile_id,
                }
            )
        return {"active_profile_id": ctx.profile.profile_id, "profiles": items}

    def serialize_hardware_edit(fn):
        # Lock before reading the current assembly, including partial updates.
        @wraps(fn)
        def locked(*args, **kwargs):
            with ctx._assembly_lock:
                return fn(*args, **kwargs)
        return locked

    @app.post("/api/profiles/switch")
    @serialize_hardware_edit
    def api_profile_switch(req: ProfileSwitchRequest) -> dict[str, Any]:
        cand = workbench.by_id(req.profile_id)
        ctx.apply_hardware(load_profile(cand), path=cand)
        ctx._session_bound_slots = {"wrist"} if not ctx.bridge.mock_sensors else {c.mount_slot for c in ctx.profile.cameras}
        return {"ok": True, "profile_id": ctx.profile.profile_id, "l0_dynamics_reloaded": True,
                "cameras_rebound": True, "active_camera_ids": ctx.bridge.active_camera_ids()}

    @app.post("/api/profiles/manage")
    @serialize_hardware_edit
    def manage_profiles(action: str, name: str = "", profile_id: str = ""):
        return workbench.manage(ctx.profile, action, name, profile_id)

    @app.get("/api/urdf/combinations")
    def hardware_options():
        return list(workbench.combinations())

    @app.get("/api/urdf/components")
    def api_urdf_components() -> dict[str, Any]:
        comps = [
            {
                "component_id": c.component_id,
                "category": c.category,
                "display_name": c.display_name,
                "parent_link": c.parent_link,
                "mass_kg": c.mass_kg,
                "finger_mass_kg": c.finger_mass_kg,
                "affects_calibrations": list(c.affects_calibrations),
            }
            for c in list_components()
        ]
        return {
            "ok": True,
            "active_profile_id": ctx.profile.profile_id,
            "assembly": ctx.profile.assembly.model_dump(mode="json"),
            "calibration_status": ctx.profile.primary_robot().calibration_status.model_dump(mode="json"),
            "components": comps,
            "combinations": list(workbench.combinations()),
            "payload": {"mass_kg": ctx.profile.primary_robot().mit_v15.gravity_payload_mass_kg,
                        "com_m": ctx.profile.primary_robot().mit_v15.gravity_payload_com_link6_m},
            "gripper_capabilities": gripper_capabilities(ctx.profile),
            "wrist": wrist.summary(ctx.profile.assembly),
            "mount_models": [{"id": k, "angle": m.angle, "drivers": m.drivers,
                              "origin_mm": m.origin_mm, "source": m.cad["source"],
                              "volume_cm3": m.cad["volume_cm3"]} for k,m in wrist.MOUNTS.items()],
            "camera_models": [{"driver": driver, "label": label, "mount": mount,
                               "mass_g": wrist.CAMERAS[driver][1]}
                              for mount, (driver, label) in WRIST_CAMERAS.items()],
            "assembly_hash": ctx.profile.primary_robot().assets.compiled_hash,
        }

    @app.post("/api/urdf/wrist_preview")
    def api_wrist_preview(req: UrdfAssembleRequest) -> dict[str, Any]:
        # Pure calculation. Do not lock the RT process or publish a draft model.
        asm = ctx.profile.assembly.model_copy(deep=True)
        try:
            if req.camera_model or req.wrist_mount:
                wrist.select_pair(asm, req.camera_model, req.wrist_mount)
            for key in ("wrist_xyz_m","wrist_rpy_rad","wrist_mass_kg","camera_mass_kg","mount_mass_kg"):
                if key in req.model_fields_set:
                    setattr(asm,key,getattr(req,key))
            return {"wrist": wrist.summary(asm)}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    def make_candidate(req: UrdfAssembleRequest):
        candidate = ctx.profile.model_copy(deep=True)
        asm = candidate.assembly
        changed_fields: list[str] = []
        if req.camera_model or req.wrist_mount:
            try:
                wrist.select_pair(asm, req.camera_model, req.wrist_mount)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            for key in ("wrist_mount","camera_model"):
                if getattr(ctx.profile.assembly,key) != getattr(asm,key):
                    changed_fields.append(key)
        for key in ("wrist_xyz_m", "wrist_rpy_rad", "wrist_mass_kg", "camera_mass_kg", "mount_mass_kg", "v13_finger_mass_kg"):
            if key in req.model_fields_set and getattr(req, key) != getattr(asm, key):
                setattr(asm, key, getattr(req, key))
                changed_fields.append(key)
        if req.end_effector and req.end_effector != asm.end_effector:
            asm.end_effector = req.end_effector
            changed_fields.append("end_effector")
        jaw = GRIPPERS.get(asm.end_effector)
        if not jaw or (req.tactile_pads and req.tactile_pads != jaw.pads):
            raise HTTPException(400, "夹爪与触觉阵列不兼容，硬爪和软爪无触觉，V13.1 固定双侧 SEN0705")
        if jaw.pads != asm.tactile_pads:
            asm.tactile_pads = jaw.pads
            changed_fields.append("tactile_pads")
        if req.custom_attachments is not None:
            allowed_parents = {"link6", "gripper_end", "link5", "link4", "link3", "link2", "link1", "base_link"}
            sanitized_att: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            for idx, raw_item in enumerate(req.custom_attachments):
                if not isinstance(raw_item, dict):
                    raise HTTPException(status_code=400, detail=f"Invalid custom_attachments[{idx}] entry")
                cid_raw = str(raw_item.get("id") or f"custom_{idx}")
                cid = re.sub(r"[^a-zA-Z0-9_-]+", "_", cid_raw.strip()).strip("_") or f"custom_{idx}"
                if cid in seen_ids:
                    raise HTTPException(status_code=400, detail=f"Duplicate custom attachment id: {cid}")
                seen_ids.add(cid)
                parent_link = str(raw_item.get("parent_link") or "link6").strip()
                if parent_link not in allowed_parents:
                    raise HTTPException(status_code=400, detail=f"Unsupported parent_link: {parent_link}")
                xyz = raw_item.get("mount_xyz_m", [0.0, 0.0, 0.05])
                rpy = raw_item.get("mount_rpy_rad", [0.0, 0.0, 0.0])
                if not isinstance(xyz, list) or len(xyz) != 3 or not isinstance(rpy, list) or len(rpy) != 3:
                    raise HTTPException(status_code=400, detail=f"mount_xyz_m and mount_rpy_rad must be length-3 lists")
                mass_kg = float(raw_item.get("mass_kg", 0.05))
                com = raw_item.get("com_m")
                if (not 0.001 <= mass_kg <= 5 or (com is not None and len(com) != 3)
                        or not np.isfinite(np.array([*xyz, *rpy, *(com or [])], dtype=float)).all()):
                    raise HTTPException(400, "无效的质量、位姿或质心")
                mesh_path_str = str(raw_item.get("mesh_path") or "").strip()
                if not mesh_path_str:
                    raise HTTPException(400, "请先导入部件")
                if mesh_path_str:
                    mp = Path(mesh_path_str).expanduser().resolve()
                    if mp != (get_assets_root() / "robot_assets/custom_meshes" / cid / (cid + "_visual.stl")):
                        raise HTTPException(400, "部件 ID 与导入的文件不匹配")
                    if not mp.is_file():
                        raise HTTPException(status_code=404, detail=f"Custom attachment mesh not found: {mesh_path_str}")
                    mesh_path_str = str(mp)
                sanitized_att.append(
                    {
                        "id": cid,
                        "name": str(raw_item.get("name") or cid).strip() or cid,
                        "parent_link": parent_link,
                        "mount_xyz_m": [float(v) for v in xyz],
                        "mount_rpy_rad": [float(v) for v in rpy],
                        "mass_kg": mass_kg,
                        "mesh_path": mesh_path_str, "normalized_m": True,
                        **({"com_m": [float(v) for v in com]} if com is not None else {}),
                    }
                )
            if sanitized_att != asm.custom_attachments:
                asm.custom_attachments = sanitized_att
                changed_fields.append("custom_attachments")

        return candidate, changed_fields

    @app.post("/api/urdf/preview")
    @serialize_hardware_edit
    def preview_hardware(req: UrdfAssembleRequest, profile_id: str = ""):
        try:
            candidate = load_profile(workbench.by_id(profile_id)) if profile_id else make_candidate(req)[0]
            return workbench.preview(ctx.profile, candidate)
        except (ValueError, RuntimeError, TypeError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/urdf/assemble")
    @serialize_hardware_edit
    def api_urdf_assemble(req: UrdfAssembleRequest) -> dict[str, Any]:
        try:
            candidate, changed_fields = make_candidate(req)
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
        res = ctx.apply_hardware(candidate)
        asm = ctx.profile.assembly
        cstatus = ctx.profile.primary_robot().calibration_status
        persisted = ctx.persist_profile_changes

        return {
            "ok": res.parity.passed,
            "changed_fields": changed_fields,
            "assembly": asm.model_dump(mode="json"),
            "wrist": wrist.summary(asm),
            "assembly_hash": res.assembled.assembly_hash,
            "urdf_path": str(res.assembled.urdf_path),
            "mjcf_path": str(res.mjcf_path),
            "l0_dynamics_reloaded": True,
            "profile_persisted": persisted,
            "parity": {
                "passed": res.parity.passed,
                "max_fk_pos_err_m": res.parity.max_fk_pos_err_m,
                "max_fk_rot_err_rad": res.parity.max_fk_rot_err_rad,
                "max_gravity_err_nm": res.parity.max_gravity_err_nm,
                "max_inertia_err_kg_m2": res.parity.max_inertia_err_kg_m2,
                "configs_tested": res.parity.samples_tested,
            },
            "snapshot_path": str(res.profile_snapshot_path),
            "recommended_calibrations": res.recommended_calibrations,
            "calibration_status": cstatus.model_dump(mode="json"),
        }

    def _resolve_camera_slot_assignments(
        detected: list[DetectedUsbCamera],
    ) -> dict[str, dict[str, Any]]:
        slot_defs = {
            "wrist": {"cam_id": "wrist_rgbd", "role": "eye_in_hand", "label": "腕部相机 (Wrist · 眼在手上)"},
            "front": {"cam_id": "front_rgb", "role": "eye_to_hand", "label": "前置相机 (Front · 眼在手外)"},
            "side": {"cam_id": "side_rgb", "role": "eye_to_hand", "label": "侧视相机 (Side · 眼在手外)"},
        }
        hw_map = ctx.bridge.get_camera_hardware_info() if hasattr(ctx.bridge, "get_camera_hardware_info") else {}
        by_serial_port = {(c.serial, c.usb_port): c for c in detected if c.serial and c.usb_port}
        by_serial = {c.serial: c for c in detected if c.serial}
        by_device = {c.device: c for c in detected if c.device}
        by_port = {c.usb_port: c for c in detected if c.usb_port}

        out: dict[str, dict[str, Any]] = {}
        for slot, meta in slot_defs.items():
            cfg = next(
                (
                    c
                    for c in ctx.profile.cameras
                    if c.mount_slot == slot or c.cam_id == meta["cam_id"]
                ),
                None,
            )
            if cfg is None:
                out[slot] = {
                    "slot": slot,
                    "cam_id": meta["cam_id"],
                    "role": meta["role"],
                    "label": meta["label"],
                    "hardware_id": "none",
                    "device": "",
                    "serial": "",
                    "usb_port": "",
                    "driver": "none",
                    "product_name": "",
                    "enabled": False,
                    "connected": False,
                    "awaiting_selection": False,
                }
                continue

            if (
                not ctx.bridge.mock_sensors
                and slot in ("front", "side")
                and cfg.driver == "uvc"
                and cfg.cam_id not in ctx.bridge.active_camera_ids()
                and slot not in ctx._session_bound_slots
            ):
                out[slot] = {
                    "slot": slot,
                    "cam_id": cfg.cam_id,
                    "role": cfg.role,
                    "label": meta["label"],
                    "hardware_id": "none",
                    "device": "",
                    "serial": "",
                    "usb_port": "",
                    "driver": "none",
                    "product_name": "",
                    "enabled": False,
                    "connected": False,
                    "awaiting_selection": True,
                    "last_serial": cfg.serial,
                    "last_product_name": cfg.product_name,
                }
                continue

            hw = hw_map.get(cfg.cam_id) or {}
            hw_dev = str(hw.get("device") or "").strip()
            hw_serial = str(hw.get("serial") or "").strip()
            hw_port = str(hw.get("usb_port") or "").strip()

            matched = None
            if hw_dev and hw_dev in by_device:
                matched = by_device[hw_dev]
            elif hw_serial and hw_port and (hw_serial, hw_port) in by_serial_port:
                matched = by_serial_port[(hw_serial, hw_port)]
            elif cfg.serial and cfg.usb_port and (cfg.serial, cfg.usb_port) in by_serial_port:
                matched = by_serial_port[(cfg.serial, cfg.usb_port)]
            elif cfg.serial and cfg.serial in by_serial:
                matched = by_serial[cfg.serial]
            elif cfg.device and cfg.device in by_device:
                matched = by_device[cfg.device]
            elif cfg.usb_port and cfg.usb_port in by_port:
                matched = by_port[cfg.usb_port]
            elif slot == "wrist" and cfg.driver.startswith("orbbec"):
                matched = next((c for c in detected if c.has_depth and c.vendor_id == "2bc5"), None)

            if cfg.driver == "mock":
                hw_id = "mock"
                connected = True
            elif matched is not None:
                hw_id = matched.hardware_id
                connected = True
            elif cfg.device or cfg.serial:
                hw_id = f"usb:offline:{cfg.serial or cfg.device}"
                connected = False
            else:
                # Configured in profile without an explicit physical USB binding yet
                hw_id = "mock"
                connected = False

            out[slot] = {
                "slot": slot,
                "cam_id": cfg.cam_id,
                "role": cfg.role,
                "label": meta["label"],
                "hardware_id": hw_id,
                "device": matched.device if matched else (hw_dev or cfg.device),
                "serial": matched.serial if matched else (hw_serial or cfg.serial),
                "usb_port": matched.usb_port if matched else (hw_port or cfg.usb_port),
                "driver": matched.recommended_driver if matched else cfg.driver,
                "product_name": matched.product_name if matched else cfg.product_name,
                "enabled": True,
                "connected": connected,
                "awaiting_selection": False,
            }
        return out

    @app.get("/api/hardware/cameras/scan")
    def api_hardware_cameras_scan() -> dict[str, Any]:
        with ctx._camera_probe_lock:
            detected = scan_usb_cameras()
        assignments = _resolve_camera_slot_assignments(detected)
        has_external_uvc = any(not c.has_depth for c in detected)
        awaiting_manual_slots = (
            [s for s in ("front", "side") if assignments.get(s, {}).get("awaiting_selection")]
            if (not ctx.bridge.mock_sensors and has_external_uvc)
            else []
        )
        live_serials = {(c.serial or "").strip() for c in detected if (c.serial or "").strip()}
        offline_configured: list[dict[str, Any]] = []
        if not ctx.bridge.mock_sensors:
            for cfg in ctx.profile.cameras:
                if cfg.driver == "mock":
                    continue
                exp_ser = (cfg.serial or "").strip()
                if exp_ser and exp_ser not in live_serials:
                    offline_configured.append({
                        "cam_id": cfg.cam_id,
                        "mount_slot": cfg.mount_slot,
                        "product_name": cfg.product_name or cfg.driver,
                        "expected_serial": exp_ser,
                        "last_usb_port": (cfg.usb_port or "").strip(),
                        "status": "offline_usb_disconnected",
                        "advice": "未在系统 USB 总线检测到该相机，请拔插该相机 USB 线缆（建议直连主板 USB3 口）后重新扫描",
                    })
        return {
            "ok": True,
            "detected": [c.to_dict() for c in detected],
            "assignments": assignments,
            "recommended": recommend_slot_assignments(detected),
            "active_camera_ids": ctx.bridge.active_camera_ids(),
            "awaiting_manual_slots": awaiting_manual_slots,
            "offline_configured_cameras": offline_configured,
        }

    @app.get("/api/hardware/cameras/preview")
    def api_hardware_cameras_preview(
        device: str = Query(..., description="Detected /dev/videoX path or active cam_id"),
    ) -> Response:
        hw_map = ctx.bridge.get_camera_hardware_info() if hasattr(ctx.bridge, "get_camera_hardware_info") else {}
        active_ids = set(ctx.bridge.active_camera_ids())
        detected = scan_usb_cameras(probe_v4l2_caps=False)
        allowed_cam = next((c for c in detected if c.device == device or device in c.video_nodes), None)

        # 1. If the device matches an already-active camera in SHM (via cam_id, live hw_map device/serial/port, or cfg.device),
        #    read directly from SHM without fighting V4L2/Orbbec exclusive device handles.
        for cfg in ctx.profile.cameras:
            if cfg.cam_id not in active_ids:
                continue
            hw = hw_map.get(cfg.cam_id) or {}
            hw_dev = str(hw.get("device") or "").strip()
            hw_serial = str(hw.get("serial") or "").strip()
            hw_port = str(hw.get("usb_port") or "").strip()
            matched_active = (
                device == cfg.cam_id
                or (hw_dev and device == hw_dev)
                or (cfg.device and device == cfg.device)
                or (
                    allowed_cam is not None
                    and hw_serial
                    and allowed_cam.serial
                    and hw_serial == allowed_cam.serial
                    and (not hw_port or not allowed_cam.usb_port or hw_port == allowed_cam.usb_port)
                )
            )
            if matched_active:
                frm = ctx.bridge.read_camera(cfg.cam_id, max_age_s=None if ctx.bridge.mock_sensors else 2.5)
                if frm is not None:
                    bgr = cv2.cvtColor(frm[0], cv2.COLOR_RGB2BGR)
                    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    if ok:
                        return Response(
                            content=buf.tobytes(),
                            media_type="image/jpeg",
                            headers={"Cache-Control": "no-store"},
                        )

        # 2. Otherwise verify device is in the live USB scan allowlist before opening a single preview frame
        if allowed_cam is None:
            raise HTTPException(status_code=404, detail=f"未检测到可用相机设备: {device}")
        # Never open Orbbec V4L2 color node while pyorbbecsdk owns it
        if allowed_cam.vendor_id == "2bc5":
            frm = ctx.bridge.read_camera("wrist_rgbd", max_age_s=None if ctx.bridge.mock_sensors else 2.5)
            if frm is not None:
                bgr = cv2.cvtColor(frm[0], cv2.COLOR_RGB2BGR)
                ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok:
                    return Response(
                        content=buf.tobytes(),
                        media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"},
                    )
        target_device = (
            device
            if (device.startswith("/dev/video") and (device == allowed_cam.device or device in allowed_cam.video_nodes))
            else allowed_cam.device
        )
        # Serialize V4L2 probe opens globally so concurrent browser previews never hang the same USB host controller.
        with ctx._camera_probe_lock:
            with ctx.get_camera_preview_lock(target_device):
                cap = cv2.VideoCapture(target_device, cv2.CAP_V4L2)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(target_device)
                try:
                    if not cap.isOpened():
                        raise HTTPException(status_code=503, detail=f"无法打开相机预览: {target_device}")
                    for prop_name, val in (("CAP_PROP_OPEN_TIMEOUT_MSEC", 1500), ("CAP_PROP_READ_TIMEOUT_MSEC", 1500)):
                        prop_id = getattr(cv2, prop_name, None)
                        if prop_id is not None:
                            try:
                                cap.set(prop_id, val)
                            except Exception:
                                pass
                    try:
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    except Exception:
                        pass
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    try:
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except Exception:
                        pass
                    bgr = None
                    for _ in range(4):
                        ok_f, f = cap.read()
                        if ok_f and f is not None:
                            bgr = f
                    if bgr is None:
                        raise HTTPException(status_code=503, detail=f"相机未返回图像帧: {target_device}")
                    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    if not ok:
                        raise HTTPException(status_code=500, detail="JPEG encode failed")
                    return Response(
                        content=buf.tobytes(),
                        media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"},
                    )
                finally:
                    cap.release()

    @app.post("/api/hardware/cameras/assign")
    @serialize_hardware_edit
    def api_hardware_cameras_assign(req: CameraAssignRequest) -> dict[str, Any]:
        detected = scan_usb_cameras()
        by_hw_id = {c.hardware_id: c for c in detected}
        requested = {
            "wrist": (req.wrist or "mock").strip(),
            "front": (req.front or "none").strip(),
            "side": (req.side or "none").strip(),
        }

        # Prevent assigning the same physical USB camera to multiple slots simultaneously
        seen_hw: dict[str, str] = {}
        for slot, hw_id in requested.items():
            if hw_id in ("none", "mock", ""):
                continue
            if hw_id in seen_hw:
                raise HTTPException(
                    status_code=400,
                    detail=f"同一台物理 USB 相机不能同时绑定到 {seen_hw[hw_id]} 和 {slot}，请分别为它们选择不同相机",
                )
            seen_hw[hw_id] = slot

        robot_id = ctx.profile.primary_robot().robot_id
        slot_meta = {
            "wrist": ("wrist_rgbd", "eye_in_hand", f"{robot_id}/gripper_end", True),
            "front": ("front_rgb", "eye_to_hand", "world", False),
            "side": ("side_rgb", "eye_to_hand", "world", False),
        }

        def _identity_changed(slot_name: str, new_driver: str, new_serial: str, new_product: str) -> bool:
            base = ctx._baseline_camera_identity.get(slot_name) or {}
            base_serial = (base.get("serial") or "").strip()
            base_product = (base.get("product_name") or "").strip()
            base_driver = (base.get("driver") or "").strip()
            ns = (new_serial or "").strip()
            np_name = (new_product or "").strip()
            nd = (new_driver or "").strip()
            if nd == "mock":
                return False
            if base_serial and ns:
                return base_serial != ns
            if base_serial and not ns:
                return True
            if not base_serial and ns:
                # Baseline had no serial (first time binding physical camera or unrecorded)
                if base_driver and base_driver not in ("", "none", "mock") and nd != base_driver:
                    return True
                return False
            if base_product and np_name and base_product != np_name:
                return True
            if base_driver and base_driver not in ("", "none", "mock") and nd != base_driver:
                return True
            return False

        bound_slots = set(ctx._session_bound_slots)
        active_ids = set(ctx.bridge.active_camera_ids())
        bound_slots.update(c.mount_slot for c in ctx.profile.cameras if c.cam_id in active_ids)
        new_cameras: list[CameraConfig] = []
        changed_slots: list[str] = []
        for slot in ("wrist", "front", "side"):
            hw_id = requested[slot]
            cam_id, role, mount_parent, required = slot_meta[slot]
            if hw_id in ("none", ""):
                bound_slots.discard(slot)
                continue

            if hw_id == "mock":
                cfg = CameraConfig(
                    cam_id=cam_id,
                    mount_slot=slot,  # type: ignore[arg-type]
                    role=role,  # type: ignore[arg-type]
                    driver="mock",
                    device="",
                    serial="",
                    usb_port="",
                    product_name="Mock Virtual Camera",
                    width=848 if slot == "wrist" else 640,
                    height=480,
                    fps=30,
                    mount_parent=mount_parent,
                    required=required,
                    manual_bind_on_startup=False,
                )
                bound_slots.add(slot)
            elif hw_id.startswith("usb:offline:"):
                existing_slot = next(
                    (c for c in ctx.profile.cameras if c.mount_slot == slot or c.cam_id == cam_id),
                    None,
                )
                if existing_slot is None:
                    continue
                cfg = existing_slot
                bound_slots.add(slot)
            else:
                cam_hw = by_hw_id.get(hw_id)
                if cam_hw is None:
                    raise HTTPException(
                        status_code=400,
                        detail=f"未检测到选中的 USB 相机 ({hw_id})，请先点击「重新扫描 USB」",
                    )
                cfg = CameraConfig(
                    cam_id=cam_id,
                    mount_slot=slot,  # type: ignore[arg-type]
                    role=role,  # type: ignore[arg-type]
                    driver=cam_hw.recommended_driver,  # type: ignore[arg-type]
                    device=cam_hw.device,
                    serial=cam_hw.serial,
                    usb_port=cam_hw.usb_port,
                    product_name=cam_hw.product_name,
                    width=848 if cam_hw.has_depth else 640,
                    height=480,
                    fps=60 if cam_hw.has_depth and not cam_hw.recommended_driver.startswith("realsense") else 30,
                    depth_valid_range_m=(0.04 if cam_hw.recommended_driver == "realsense_d405" else 0.07, 1.2),
                    mount_parent=mount_parent,
                    required=required,
                    manual_bind_on_startup=(slot in ("front", "side") and cam_hw.recommended_driver == "uvc"),
                )
                bound_slots.add(slot)

            if _identity_changed(slot, cfg.driver, cfg.serial, cfg.product_name):
                changed_slots.append(slot)
            new_cameras.append(cfg)

        # Preserve any non-standard custom cameras outside wrist/front/side
        for existing in ctx.profile.cameras:
            if existing.mount_slot not in ("wrist", "front", "side") and existing.cam_id not in (
                "wrist_rgbd",
                "front_rgb",
                "side_rgb",
            ):
                new_cameras.append(existing)

        candidate = ctx.profile.model_copy(deep=True)
        candidate.cameras = new_cameras
        old_wrist = next((c for c in ctx.profile.cameras if c.mount_slot == "wrist"), None)
        wrist = next((c for c in new_cameras if c.mount_slot == "wrist"), None)
        wrist_unchanged = (
            (old_wrist is None and wrist is None)
            or (
                old_wrist is not None
                and wrist is not None
                and (old_wrist.driver, old_wrist.serial, old_wrist.device, old_wrist.usb_port)
                == (wrist.driver, wrist.serial, wrist.device, wrist.usb_port)
            )
        )
        mount = next((k for k, v in WRIST_CAMERAS.items() if wrist and v[0] == wrist.driver), None)
        if wrist_unchanged and all(s in ("front", "side") for s in changed_slots):
            # External UVC-only bind/swap: do NOT disturb RT daemon, wrist camera, or V13 tactile verification.
            ctx.profile.cameras = new_cameras
            if changed_slots:
                ctx.profile.primary_robot().calibration_status.handeye_stale = True
            rebind_info = ctx.bridge.rebind_cameras(new_cameras, skip_manual_bind=False, reuse_unchanged=True)
            if not rebind_info.get("ok"):
                raise HTTPException(status_code=409, detail=str(rebind_info.get("error", "外部相机绑定失败")))
            persisted = ctx.persist_profile() if ctx.persist_profile_changes else False
            snap_path = save_profile_snapshot(ctx.profile, tag="external_camera_assign")
        elif mount or not wrist:
            if changed_slots:
                candidate.primary_robot().calibration_status.handeye_stale = True
            from rebot_urdf_studio.wrist import select_pair
            select_pair(candidate.assembly, wrist.driver if wrist else None, None if wrist else "none")
            built = ctx.apply_hardware(candidate, manual=True)
            rebind_info = {"ok": True, "active_cameras": ctx.bridge.active_camera_ids()}
            snap_path = built.profile_snapshot_path
            persisted = ctx.persist_profile_changes
        else:
            # Legacy auxiliary devices and virtual previews have no calibrated wrist geometry.
            if ctx.bridge.backend_name == "real":
                raise HTTPException(400, "请选择与腕部支架配套的 RGB-D 相机")
            ctx.profile.cameras = new_cameras
            ctx.profile.primary_robot().calibration_status.handeye_stale = True
            rebind_info = ctx.bridge.rebind_cameras(new_cameras, skip_manual_bind=False)
            ctx.bridge.reload_handeye()
            snap_path = save_profile_snapshot(ctx.profile, tag="camera_assign")
            persisted = False
        ctx._session_bound_slots = bound_slots
        cstatus = ctx.profile.primary_robot().calibration_status

        assignments = _resolve_camera_slot_assignments(detected)
        has_external_uvc = any(not c.has_depth for c in detected)
        awaiting_manual_slots = (
            [s for s in ("front", "side") if assignments.get(s, {}).get("awaiting_selection")]
            if (not ctx.bridge.mock_sensors and has_external_uvc)
            else []
        )
        return {
            "ok": True,
            "changed_slots": changed_slots,
            "detected": [c.to_dict() for c in detected],
            "assignments": assignments,
            "cameras": [c.model_dump(mode="json") for c in ctx.profile.cameras],
            "active_camera_ids": ctx.bridge.active_camera_ids(),
            "awaiting_manual_slots": awaiting_manual_slots,
            "rebind": rebind_info,
            "calibration_status": cstatus.model_dump(mode="json"),
            "snapshot_path": str(snap_path),
            "profile_persisted": persisted,
        }

    # ── MotorBridge Studio Native Diagnostics, Calibration & Register API ──
    @app.get("/api/motors/status")
    def api_motors_status() -> dict[str, Any]:
        return ctx.motors.status_payload()

    @app.get("/api/motion/inbox")
    def motion_inbox(request: Request):
        require_local_operator(request, read=True)
        return {"items": motion.inbox()}

    @app.post("/api/motion/reject/{key}")
    def reject_motion(request: Request, key: str):
        require_local_operator(request)
        return {"ok": motion.reject(key)}

    @app.post("/api/motion/session/{action}")
    def session_control(request: Request, action: Literal["pulse", "release"]):
        require_local_operator(request)
        sid = request.headers.get("x-rebot-session", "")
        if action == "release":
            _pulse_agg.flush_key("/api/motion/session/pulse", sid)
            motion.release(sid, reason="explicit_release")
            return {"ok": True}
        ok, reason_code, info = motion.heartbeat_check(sid)
        if ok:
            return {"ok": True, "active_scope": info.get("active_scope", "")}
        _pulse_agg.flush_key("/api/motion/session/pulse", sid)
        detail_msg = str(info.get("detail") or reason_code)
        log_hub_event(
            "gateway.motion",
            "motion_pulse_failed",
            level="INFO" if reason_code == "explicitly_released" else "WARNING",
            summary=f"控制会话心跳失败 [{reason_code}]: {detail_msg}",
            reason_code=reason_code,
            data={"path": "/api/motion/session/pulse", "session_prefix": str(sid)[:8], **info},
        )
        return {"ok": False, "reason_code": reason_code, "detail": detail_msg, "context": info}

    @app.post("/api/robot/gripper")
    @visual_grasp_scope()
    def open_gripper(request: Request, req: OpenGripperRequest) -> dict[str, Any]:
        from rebot_grasp_plugins.tactile_pick_place import _open_gripper_and_settle
        real = ctx.bridge.backend_name == "real"
        if real:
            require_local_operator(request)
        if not ctx._gripper_action_lock.acquire(blocking=False):
            raise HTTPException(409, "夹爪动作尚未完成")
        try:
            sf = ctx.bridge.get_safety_status()
            if (ctx.shutdown_event.is_set() or sf.estop_latched or sf.m6_fault_latched
                    or sf.active_lease.lease_id or sf.active_mode == ControlMode.SAFE_HOMING
                    or ctx.engine.snapshot()["status"] in ("running", "paused")):
                raise HTTPException(409, "任务占用或保护已触发，请先停止任务并检查安全状态")
            if real and (not sf.rt_connected or not sf.motors_enabled or not sf.can_feedback_fresh or sf.can_error
                         or sf.active_mode != ControlMode.HOLD_GRAVITY):
                raise HTTPException(409, "请确认已使能、七轴反馈正常且机械臂处于重力保位")
            st = ctx.bridge.read_joint_state()
            if (st is None or not 0 <= time.monotonic_ns()-st.monotonic_ns <= 150_000_000
                    or st.estop_latched or st.m6_fault_latched or (real and not st.motors_enabled)
                    or not np.isfinite([*st.q_act_rad, st.gripper_deg]).all()):
                raise HTTPException(409, "关节反馈缺失或过期")
            goal = ctx.profile.primary_robot().end_effector.open_deg
            pc = PluginExecutionContext(bridge=ctx.bridge, belief=ctx.belief,
                profile=ctx.profile, vram=ctx.vram,
                execution_mode=ExecutionMode.REAL_AUTO if real else ExecutionMode.SIM_RUN)
            _open_gripper_and_settle(pc, list(st.q_act_rad), goal,
                                     is_mock_backend=ctx.bridge.backend_name == "mock", verify_mock=True)
            final = ctx.bridge.read_joint_state()
            if (not final or not 0 <= time.monotonic_ns()-final.monotonic_ns <= 150_000_000
                    or not abs(final.gripper_deg-goal) <= 4 or final.estop_latched or final.m6_fault_latched
                    or (real and (not final.motors_enabled or final.safety_fault_epoch != st.safety_fault_epoch))):
                raise HTTPException(409, "张爪到位尚未确认，保留持物记录，请检查夹爪反馈")
            ctx.belief.set_held_object(None)
            return dict(ok=True, action=req.action, target_deg=goal, measured_deg=final.gripper_deg)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc
        finally:
            ctx._gripper_action_lock.release()

    def require_local_read(request: Request) -> None:
        # Same-origin browser GET requests omit the Origin header.
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        sec_site = request.headers.get("sec-fetch-site", "same-origin")
        names = ("localhost", "127.0.0.1", "[::1]")
        allowed = {f"{name}:{ctx.port}" for name in names}
        if ctx.port in (80, 443):
            allowed.update(names)
        if (not request.client or request.client.host not in ("127.0.0.1", "::1")
                or host not in allowed or (origin is not None and origin != f"http://{host}")
                or sec_site not in ("", "same-origin", "none")
                or any(h in request.headers for h in ("forwarded", "x-forwarded-for", "x-forwarded-host"))
                or request.headers.get("x-rebot-simulate-remote") == "1"):
            raise HTTPException(403, "仅允许本机同源 ReBot Hub 页面读取")

    def require_local_can(request: Request) -> None:
        require_local_operator(request)
        if not ctx.motors.can_setup.managed() or ctx.shutdown_event.is_set():
            raise HTTPException(409, "仅运行中的真机 can0 支持初始化")

    with ctx._assembly_lock:
        if not hasattr(ctx, "_gravity_commissioning"):
            ctx._gravity_commissioning = {"reports": {}, "sessions": {}, "preview_lock": threading.Lock(),
                                         "session_lock": threading.Lock()}
        gravity_reports = ctx._gravity_commissioning["reports"]
        gravity_sessions = ctx._gravity_commissioning["sessions"]
        gravity_preview_lock = ctx._gravity_commissioning["preview_lock"]
        gravity_session_lock = ctx._gravity_commissioning["session_lock"]

    def gravity_field_motion_interlock():
        with gravity_session_lock:
            if any(s["busy"] or (s["next"] > 0 and not s["aborted"] and not s["submitted"])
                   for s in gravity_sessions.values()):
                raise ValueError("现场重力验收尚未结束，请先完成或取消验收")

    ctx.engine.real_motion_interlock = gravity_field_motion_interlock
    ctx.engine.before_execution = lambda: ctx.release_interactive_gravity_if_active(reason="graph_start")

    @app.get("/api/calib/gravity_plan/status")
    def api_gravity_plan_status() -> dict[str, Any]:
        from rebot_contracts.gravity_commissioning import POSE_COUNTS, PLANNER_VERSION
        robot = ctx.profile.primary_robot()
        sig = assembly_gravity_signature(robot)
        return {
            "version": PLANNER_VERSION,
            "signature": sig,
            "presets": {str(n): True for n in POSE_COUNTS},
            "real": ctx.bridge.backend_name == "real",
            "active_reports": {},
        }

    @app.post("/api/calib/gravity_plan/preview")
    def api_gravity_plan_preview(request: Request, req: GravityPlanPreviewRequest) -> dict[str, Any]:
        from rebot_calib_plugins.plugin_entry import _build_pinocchio_model
        from rebot_calib_plugins.gravity_field_check import offline_plan_evidence, spot_check_steps
        from rebot_calib_plugins.two_stage_sysid import MuJoCoSelfCollisionChecker
        from rebot_calib_plugins.gravity_safety import prepare_gravity_motion, schedule_preview
        from rebot_contracts.gravity_commissioning import MAX_SPEED, PLANNER_VERSION, planner_config_digest, report_digest
        from rebot_contracts.workspace import RightWall
        require_local_operator(request)
        if ctx.bridge.backend_name != "real" or ctx.shutdown_event.is_set():
            raise HTTPException(409, "仅运行中的真机工作站支持现场验收")
        status = ctx.bridge.get_safety_status()
        if (not status.rt_connected
                or status.active_lease.lease_id or ctx.engine.snapshot()["status"] in ("running", "paused")):
            raise HTTPException(409, "请先结束当前控制任务")
        if not gravity_preview_lock.acquire(blocking=False):
            raise HTTPException(409, "已有离线预检正在运行")
        try:
            robot = ctx.profile.primary_robot()
            wall = RightWall.from_robot(robot)
            if not wall.check_acceptance(robot) or wall.signature != status.right_wall_signature:
                raise ValueError("实时装配与边界验收记录不一致")
            dyn = _build_pinocchio_model(robot)
            plan = prepare_gravity_motion(dyn, robot, wall, robot.home_joints_rad,
                                         num_poses=req.num_poses, speed=MAX_SPEED)
            offline_ev = offline_plan_evidence(plan, wall, robot.home_joints_rad)
            digest = report_digest(plan)
            checker = MuJoCoSelfCollisionChecker(dyn, robot.assets.mjcf, safety_cfg=robot.safety_shield)
            checker.wall.margin = wall.margin
            min_clearance_mm = round(offline_ev["min_clearance_m"] * 1000.0, 1)
            min_prediction_mm = round(offline_ev["min_prediction_m"] * 1000.0, 1)
            report = {"report_digest": digest, "signature": wall.signature, "num_poses": req.num_poses,
                      "config_digest": planner_config_digest(robot),
                      "version": PLANNER_VERSION, "rank": plan["diag"]["base_regressor_rank"],
                      "condition": plan["diag"]["base_regressor_cond"], "visits": len(plan["visits"]),
                      "probes": len(plan["probes"]), "min_clearance_mm": min_clearance_mm,
                      "min_prediction_mm": min_prediction_mm, "created": time.monotonic()}
            steps = spot_check_steps(plan, wall, max_spots=3)
            spot_meta = [
                {
                    "index": idx,
                    "label": st["label"],
                    **({"clearance_mm": st["clearance_mm"]} if "clearance_mm" in st else {}),
                }
                for idx, st in enumerate(steps)
            ]
            ctx.belief.set_shadow_trajectory(schedule_preview(robot.home_joints_rad, plan))
            with ctx.engine.motion_lock, gravity_session_lock:
                if any(s["busy"] for s in gravity_sessions.values()):
                    raise HTTPException(409, "受控步骤正在执行")
                current = ctx.bridge.get_safety_status()
                if (current.active_lease.lease_id
                        or ctx.engine.snapshot()["status"] in ("running", "paused")
                        or current.safety_fault_epoch != status.safety_fault_epoch):
                    raise HTTPException(409, "预检期间任务或安全状态已变化")
                gravity_reports.clear()
                gravity_sessions.clear()
                gravity_reports[digest] = report
                gravity_sessions[digest] = {"steps": steps, "next": 0, "busy": False, "aborted": False,
                                            "submitted": False,
                                            "cancel": threading.Event(), "evidence": offline_ev,
                                            "fault_epoch": current.safety_fault_epoch, "checker": checker}
            return {**{k: v for k, v in report.items() if k != "created"},
                    "steps_total": len(steps), "first_label": steps[0]["label"] if steps else "",
                    "spot_steps": spot_meta, "shadow_pushed": True,
                    "home_rad": list(robot.home_joints_rad),
                    "motion": {k: plan[k] for k in ("visits", "probes", "validation", "validation_legs")}}
        except (ValueError, OSError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc
        finally:
            gravity_preview_lock.release()

    @app.post("/api/calib/gravity_plan/step")
    def api_gravity_plan_step(request: Request, req: GravityPlanStepRequest) -> dict[str, Any]:
        from rebot_calib_plugins.gravity_field_check import run_field_step
        from rebot_contracts.gravity_commissioning import (
            planner_config_digest, PLANNER_VERSION, invalidate_gravity_release,
        )
        from rebot_contracts.workspace import RightWall
        require_local_operator(request)
        with ctx.engine.motion_lock, gravity_session_lock:
            report, session = gravity_reports.get(req.report_digest), gravity_sessions.get(req.report_digest)
            robot = ctx.profile.primary_robot()
            status = ctx.bridge.get_safety_status()
            if session and session["fault_epoch"] != status.safety_fault_epoch:
                session["aborted"] = True
                raise HTTPException(409, "保护状态已变化，请重新执行离线预检")
            if (ctx.bridge.backend_name != "real" or ctx.shutdown_event.is_set() or not status.rt_connected
                    or not status.motors_enabled or status.estop_latched
                    or status.m6_fault_latched or status.bus_released or status.can_error
                    or not status.can_feedback_fresh or status.can_feedback_count != 7
                    or status.active_lease.lease_id or ctx.engine.snapshot()["status"] in ("running", "paused")):
                raise HTTPException(409, "请确认真机已使能、七轴反馈正常且没有其他控制任务")
            if (not report or not session or session["busy"] or session["aborted"] or session["submitted"]
                    or report["num_poses"] != req.num_poses or report["signature"] != status.right_wall_signature
                    or report["version"] != PLANNER_VERSION or report["config_digest"] != planner_config_digest(robot)
                    or time.monotonic() - report["created"] > 86400):
                raise HTTPException(409, "离线预检报告已失效，请重新执行离线预检")
            if req.step_index != session["next"] or req.step_index >= len(session["steps"]):
                raise HTTPException(409, "抽检步骤顺序不匹配")
            state = ctx.bridge.read_joint_state()
            if (state is None or not state.motors_enabled or state.estop_latched or state.m6_fault_latched
                    or not 0 <= time.monotonic_ns() - state.monotonic_ns <= 100_000_000
                    or not np.isfinite(state.q_act_rad).all()):
                raise HTTPException(409, "未获取到新鲜有效的七轴反馈，请确认使能和总线状态后重试")
            wall = RightWall.from_robot(robot)
            if not wall.check_acceptance(robot) or wall.signature != report["signature"]:
                session["aborted"] = True
                raise HTTPException(409, "装配或右侧边界验收已变化")
            step = session["steps"][req.step_index]
            session["busy"] = True
        try:
            evidence = run_field_step(ctx.bridge, ctx.profile, ctx.belief, ctx.vram, step, session["cancel"],
                                      wall, session["checker"], session["fault_epoch"])
            with gravity_session_lock:
                if (session["aborted"] or session["cancel"].is_set()
                        or ctx.bridge.get_safety_status().safety_fault_epoch != session["fault_epoch"]):
                    raise RuntimeError("边界抽检已中止")
                prior = session["evidence"]
                hover = evidence.get("hover", {})
                if step.get("hover") and (not isinstance(hover, dict) or
                        not all(k in hover and np.isfinite(hover[k]) for k in
                                ("max_sag_deg", "tcp_drop_mm", "tcp_rise_mm"))):
                    raise RuntimeError("缺少有效的悬停验证数据")
                prev_hover_count = int(prior.get("hover_count", 0)) if prior else 0
                new_hover_count = prev_hover_count + int(bool(step.get("hover")))
                merged: dict[str, Any] = {
                    "mode": "spot_check",
                    "step_count": (int(prior.get("step_count", 0)) if prior else 0) + 1,
                    "spot_checked": (int(prior.get("spot_checked", 0)) if prior else 0) + 1,
                    "hover_count": new_hover_count,
                    "min_clearance_m": min(prior["min_clearance_m"], evidence["min_clearance_m"]) if prior else evidence["min_clearance_m"],
                    "min_prediction_m": min(prior["min_prediction_m"], evidence["min_prediction_m"]) if prior else evidence["min_prediction_m"],
                    "max_velocity_rad_s": max(prior["max_velocity_rad_s"], evidence["max_velocity_rad_s"]) if prior else evidence["max_velocity_rad_s"],
                }
                if new_hover_count > 0:
                    merged["max_hover_sag_deg"] = max(prior.get("max_hover_sag_deg", 0.) if prior else 0., hover.get("max_sag_deg", 0.))
                    merged["max_hover_drop_mm"] = max(prior.get("max_hover_drop_mm", 0.) if prior else 0., hover.get("tcp_drop_mm", 0.))
                    merged["max_hover_rise_mm"] = max(prior.get("max_hover_rise_mm", 0.) if prior else 0., hover.get("tcp_rise_mm", 0.))
                session["evidence"] = merged
                session["next"] += 1
                n = session["next"]
                return {"ok": True, "next_step": n, "steps_total": len(session["steps"]),
                        "complete": n == len(session["steps"]),
                        "next_label": session["steps"][n]["label"] if n < len(session["steps"]) else "",
                        "evidence": session["evidence"]}
        except Exception as exc:
            with gravity_session_lock:
                session["aborted"] = True
            try:
                invalidate_gravity_release(robot, wall.signature, req.num_poses, "spot_check_failed")
            except OSError:
                pass
            raise HTTPException(409, f"边界抽检已中止：{exc}") from exc
        finally:
            with gravity_session_lock:
                session["busy"] = False

    @app.post("/api/calib/gravity_plan/cancel")
    def api_gravity_plan_cancel(request: Request, req: GravityPlanCancelRequest) -> dict[str, Any]:
        require_local_operator(request)
        with gravity_session_lock:
            report, session = gravity_reports.get(req.report_digest), gravity_sessions.get(req.report_digest)
            if not report or not session or session["submitted"] or report["num_poses"] != req.num_poses:
                raise HTTPException(409, "受控验收报告不存在")
            session["aborted"] = True
            session["cancel"].set()
            busy = session["busy"]
        if busy:
            ctx.bridge.trigger_estop("gravity_field_cancelled")
        ctx.belief.clear_shadow_trajectory()
        return {"ok": True}

    @app.post("/api/calib/gravity_plan/acceptance")
    def api_gravity_plan_acceptance(request: Request, req: GravityPlanAcceptanceRequest) -> dict[str, Any]:
        from rebot_contracts.gravity_commissioning import PLANNER_VERSION, planner_config_digest, save_gravity_release
        require_local_operator(request)
        with ctx._assembly_lock:
            status = ctx.bridge.get_safety_status()
            with gravity_session_lock:
                report = gravity_reports.get(req.report_digest)
                session = gravity_sessions.get(req.report_digest)
                evidence = session["evidence"] if (session and not session["busy"] and not session["aborted"]
                           and not session["submitted"]
                           and session["fault_epoch"] == status.safety_fault_epoch) else None
                if (ctx.bridge.backend_name != "real" or ctx.shutdown_event.is_set() or not status.rt_connected
                        or status.active_lease.lease_id
                        or status.estop_latched or status.m6_fault_latched or status.bus_released or status.can_error
                        or not status.can_feedback_fresh or status.can_feedback_count != 7
                        or ctx.engine.snapshot()["status"] in ("running", "paused")):
                    raise HTTPException(409, "请结束其他控制任务并确认总线及七轴反馈正常")
                if (not report or report["signature"] != status.right_wall_signature
                        or report["num_poses"] != req.num_poses or report["version"] != PLANNER_VERSION
                        or report["config_digest"] != planner_config_digest(ctx.profile.primary_robot())
                        or time.monotonic() - report["created"] > 86400):
                    raise HTTPException(409, "离线报告已失效，请重新预检")
                if not evidence:
                    raise HTTPException(409, "请先执行离线路径预检，已提交的验收不可重复使用")
                if not all((req.boundary_verified, req.feedback_verified)):
                    raise HTTPException(409, "请确认已完成离线路径边界核对与现场安全净空检查")
                try:
                    save_gravity_release(ctx.profile.primary_robot(), status.right_wall_signature, req.num_poses,
                                         req.report_digest, field_verified=True, field_evidence=evidence)
                except (OSError, ValueError) as exc:
                    raise HTTPException(409, str(exc)) from exc
                session["submitted"] = True
            ctx.belief.clear_shadow_trajectory()
            log_hub_event("safety", "gravity_plan_commissioned", level="INFO",
                          summary="现场人员已确认重力标定离线预检并放行", data=report)
            return {"ok": True}

    @app.post("/api/motors/right_wall/preview")
    def api_wall_preview(request: Request) -> dict[str, Any]:
        """Passive seven-axis feedback only. Never acquire a lease or write an acceptance record."""
        from rebot_contracts.workspace import RightWall
        from rebot_grasp_plugins import ChainedPinocchioIK

        require_local_operator(request)
        with ctx._assembly_lock:
            if ctx.bridge.backend_name != "real":
                raise HTTPException(409, "仅真机支持读取实际标定起点")
            robot = ctx.profile.primary_robot()
            wall = RightWall.from_robot(robot)
            accepted = wall.check_acceptance(robot)
            ik = ChainedPinocchioIK(ctx.profile)
            safety = ctx.bridge.get_safety_status()
            if not wall.asset_pair_ok or safety.right_wall_signature != wall.signature:
                raise HTTPException(409, "实时服务未连接或模型不一致，无法核对实测起点")
            if safety.motors_enabled or safety.bus_released or not safety.can_feedback_fresh:
                raise HTTPException(409, "仅在电机失能、七轴反馈正常时可检查起点")
            snap = ctx.bridge.get_motor_telemetry_snapshot()
            if not snap.get("ok") or snap.get("motors_enabled") is not False:
                raise HTTPException(409, "未获得失能状态下的完整反馈")
            q = np.asarray(snap.get("q_act_rad"), dtype=float)
            if q.shape != (6,) or not np.isfinite(q).all():
                raise HTTPException(409, "关节反馈不完整")
            gaps = wall.clearances(q)
            k = int(gaps.argmin())
            home = np.asarray(robot.home_joints_rad, dtype=float)
            collision = "" if ik.self_collision_free(q, home) else ik.last_collision
            probe_dir, _, probe_hint = wall.choose_safe_j1_brake_direction(q, ik.q_min, ik.q_max)
            if probe_dir != 0:
                q_probe_end = q.copy()
                q_probe_end[0] += probe_dir * 0.24
                if not ik.self_collision_free(q, q_probe_end):
                    probe_dir = 0
                    probe_hint = "当前处于折叠停放位，如需运行可选制动自测请先安全抬起离开停靠位，或直接保存默认保守验收参数"
            return {"signature": wall.signature, "clearance_mm": float(gaps[k] * 1000),
                    "limiting_link": wall.names[k], "margin_mm": wall.margin * 1000,
                    "measured_margin": accepted, "wall_clear": wall.segment_safe(q, home),
                    "collision": collision,
                    "q_act_deg": [round(float(v * 180.0 / np.pi), 1) for v in q],
                    "folded_start_hint": bool(collision and abs(float(q[1])) < 0.08 and abs(float(q[2])) < 0.08),
                    "wall_limit_mm": 340.0,
                    "brake_probe_clearance_ok": bool(probe_dir != 0),
                    "brake_probe_direction": int(probe_dir),
                    "brake_probe_hint": probe_hint}

    @app.post("/api/motors/right_wall/acceptance")
    def api_wall_acceptance(request: Request, req: RightWallSubmission) -> dict[str, Any]:
        require_local_operator(request)
        robot = ctx.profile.primary_robot()
        return {"ok": True, "signature": assembly_gravity_signature(robot), "deprecated": True}

    @app.post("/api/motors/right_wall/brake_probe/start")
    def api_wall_brake_probe_start(request: Request) -> dict[str, Any]:
        from rebot_contracts.workspace import RightWall
        from rebot_grasp_plugins import ChainedPinocchioIK

        require_local_operator(request)
        with ctx._assembly_lock:
            if ctx.bridge.backend_name != "real" or ctx.shutdown_event.is_set():
                raise HTTPException(409, "仅本机运行中的真机版可执行制动自测")
            if (ctx.engine.snapshot()["status"] in ("running", "paused") or ctx.palm_v14.is_active
                    or ctx.twin_v15.is_active or ctx._handeye_session.get("drag_active")
                    or ctx._handeye_session.get("auto_running") or ctx.belief.held_object):
                raise HTTPException(409, "请先结束任务、标定及遥操作")
            robot = ctx.profile.primary_robot()
            wall = RightWall.from_robot(robot)
            safety = ctx.bridge.get_safety_status()
            if not wall.asset_pair_ok or safety.right_wall_signature != wall.signature:
                raise HTTPException(409, "实时服务未连接或模型不一致，无法执行制动自测")
            if not safety.motors_enabled:
                raise HTTPException(409, "请先在左侧安全栏点击「使能」后再开始制动自测")
            if safety.estop_latched or safety.m6_fault_latched:
                raise HTTPException(409, "急停或安全故障锁存中，禁止执行制动自测")
            if safety.bus_released or not safety.can_feedback_fresh:
                raise HTTPException(409, "请先确认 CAN 总线与七轴反馈正常")
            snap = ctx.bridge.get_motor_telemetry_snapshot()
            q = np.asarray(snap.get("q_act_rad"), dtype=float)
            if not snap.get("ok") or q.shape != (6,) or not np.isfinite(q).all():
                raise HTTPException(409, "未获得完整的六轴关节反馈")
            ik = ChainedPinocchioIK(ctx.profile)
            probe_dir, _, probe_hint = wall.choose_safe_j1_brake_direction(q, ik.q_min, ik.q_max)
            if probe_dir == 0:
                raise HTTPException(409, probe_hint)
            q_probe_end = q.copy()
            q_probe_end[0] += probe_dir * 0.24
            if not ik.self_collision_free(q, q_probe_end):
                folded = abs(float(q[1])) < 0.08 and abs(float(q[2])) < 0.08
                hint = (
                    "当前处于折叠停放位，可选制动自测需要离开停靠位后再执行；你也可以直接保存默认保守验收参数，启动标定就绪时会自动抬离。"
                    if folded
                    else f"自测路径存在模型自碰撞（{ik.last_collision}），请调整姿态后重试。"
                )
                raise HTTPException(409, hint)
            path = "motors/right_wall/brake_probe/start"
            key = request.headers.get("x-rebot-approval", "")
            sid = request.headers.get("x-rebot-session", "")
            if not sid or request.headers.get("x-rebot-client") != "desktop":
                raise HTTPException(409, "请使用本机确认卡")
            if not key:
                item = motion.propose(path, "本机", session_id=sid)
                raise HTTPException(428, dict(code="confirmation_required", local=True, proposal=item))
            motion.consume(key, sid, path, {}, "")
            res = ctx.bridge.start_right_wall_brake_probe(stroke_rad=0.24, speed_rad_s=0.45)
            if not res.get("ok"):
                raise HTTPException(409, str(res.get("error") or "无法启动制动自测"))
            log_hub_event("safety", "right_wall_brake_probe_started", level="INFO",
                          summary="已启动远离右墙的 J1 低速制动自测", data={"direction": probe_dir})
            return res

    @app.get("/api/motors/right_wall/brake_probe/status")
    def api_wall_brake_probe_status(request: Request) -> dict[str, Any]:
        require_local_read(request)
        return ctx.bridge.get_right_wall_brake_probe()

    @app.post("/api/motors/right_wall/brake_probe/stop")
    def api_wall_brake_probe_stop(request: Request) -> dict[str, Any]:
        require_local_operator(request)
        return ctx.bridge.stop_right_wall_brake_probe("operator_stop")

    @app.post("/api/motors/can/bringup")
    def api_can_bringup(request: Request, req: CanBringupRequest) -> dict[str, Any]:
        require_local_can(request)
        try:
            return ctx.motors.can_setup.bringup(req.confirm_reconfigure)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/motors/can/auto")
    def api_can_auto(request: Request, req: CanAutoRequest) -> dict[str, Any]:
        require_local_can(request)
        try:
            ctx.motors.can_setup.set_auto(req.enabled)
        except (RuntimeError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"ok": True, "enabled": req.enabled}

    @app.get("/api/motors/catalog")
    def api_motors_catalog() -> dict[str, Any]:
        return ctx.motors.catalog_payload()

    @app.post("/api/motors/scan")
    def api_motors_scan(req: MotorScanRequest) -> dict[str, Any]:
        try:
            return ctx.motors.scan_bus(
                channel=req.channel,
                transport=req.transport,
                vendor=req.vendor,
                model=req.model,
                start_id=req.start_id,
                end_id=req.end_id,
                host_ids=req.host_ids,
                timeout_ms=req.timeout_ms,
                use_simulated_if_down=req.use_simulated_if_down,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/motors/manual")
    def api_motors_manual(req: MotorManualCardRequest) -> dict[str, Any]:
        try:
            return ctx.motors.add_manual_card(
                vendor=req.vendor,
                model=req.model,
                motor_id=req.motor_id,
                master_id=req.master_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/motors/self_check")
    def api_motors_self_check(channel: str = Query("can0")) -> dict[str, Any]:
        try:
            return ctx.motors.self_check_arm(channel=channel)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/motors/zero")
    def api_motors_zero(req: MotorZeroRequest) -> dict[str, Any]:
        try:
            return ctx.motors.zero_motors(
                motor_ids=req.motor_ids,
                vendor=req.vendor,
                channel=req.channel,
                master_id=req.master_id,
                confirm_safe_pose=req.confirm_safe_pose,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/motors/set_id")
    def api_motors_set_id(req: MotorSetIdRequest) -> dict[str, Any]:
        try:
            return ctx.motors.set_motor_can_id(
                vendor=req.vendor,
                channel=req.channel,
                old_id=req.old_id,
                new_id=req.new_id,
                master_id=req.master_id,
                new_master_id=req.new_master_id,
                confirm_high_risk=req.confirm_high_risk,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/motors/action")
    def api_motors_action(req: MotorActionRequest) -> dict[str, Any]:
        try:
            return ctx.motors.motor_action(
                action=req.action,
                vendor=req.vendor,
                channel=req.channel,
                motor_id=req.motor_id,
                master_id=req.master_id,
                mode=req.mode,
                target_pos=req.target_pos,
                target_vel=req.target_vel,
                kp=req.kp,
                kd=req.kd,
                tau=req.tau,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/motors/param/read")
    def api_motors_param_read(req: MotorParamReadRequest) -> dict[str, Any]:
        try:
            return ctx.motors.read_param(
                vendor=req.vendor,
                channel=req.channel,
                motor_id=req.motor_id,
                master_id=req.master_id,
                param_addr=req.param_addr,
                data_type=req.data_type,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/motors/param/write")
    def api_motors_param_write(req: MotorParamWriteRequest) -> dict[str, Any]:
        try:
            return ctx.motors.write_param(
                vendor=req.vendor,
                channel=req.channel,
                motor_id=req.motor_id,
                master_id=req.master_id,
                param_addr=req.param_addr,
                data_type=req.data_type,
                value=req.value,
                store=req.store,
                confirm_high_risk=req.confirm_high_risk,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/motors/params/export_tsv")
    def api_motors_export_tsv() -> dict[str, Any]:
        return {"ok": True, "filename": f"{ctx.profile.profile_id}_motors_params.tsv", "tsv": ctx.motors.export_params_tsv()}

    @app.post("/api/motors/params/import_tsv")
    def api_motors_import_tsv(req: MotorTsvImportRequest) -> dict[str, Any]:
        try:
            return ctx.motors.import_params_tsv(
                req.tsv_text,
                channel=req.channel,
                confirm_high_risk=req.confirm_high_risk,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/motors/params/write_defaults")
    def api_motors_write_defaults(req: MotorDefaultsWriteRequest) -> dict[str, Any]:
        try:
            return ctx.motors.write_default_params(
                channel=req.channel,
                confirm_high_risk=req.confirm_high_risk,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/urdf/meshes")
    def api_urdf_meshes() -> dict[str, Any]:
        manifest, allowlist = extract_urdf_mesh_manifest(ctx.profile)
        ctx._mesh_allowlist = allowlist
        return manifest

    @app.get("/api/urdf/mesh_file/{mesh_id}")
    def api_urdf_mesh_file(mesh_id: str) -> FileResponse:
        if mesh_id not in ctx._mesh_allowlist:
            _, allowlist = extract_urdf_mesh_manifest(ctx.profile)
            ctx._mesh_allowlist = allowlist
        target = ctx._mesh_allowlist.get(mesh_id)
        if target is None or not target.is_file():
            raise HTTPException(status_code=404, detail=f"STL mesh not found: {mesh_id}")
        return FileResponse(
            path=str(target),
            media_type="model/stl",
            filename=target.name,
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.post("/api/urdf/build")
    @serialize_hardware_edit
    def api_urdf_build() -> dict[str, Any]:
        res = ctx.apply_hardware(ctx.profile.model_copy(deep=True))
        return {
            "ok": res.parity.passed,
            "assembly_hash": res.assembled.assembly_hash,
            "urdf_path": str(res.assembled.urdf_path),
            "mjcf_path": str(res.mjcf_path),
            "parity": {
                "passed": res.parity.passed,
                "max_fk_pos_err_m": res.parity.max_fk_pos_err_m,
                "max_fk_rot_err_rad": res.parity.max_fk_rot_err_rad,
                "max_gravity_err_nm": res.parity.max_gravity_err_nm,
                "max_inertia_err_kg_m2": res.parity.max_inertia_err_kg_m2,
                "configs_tested": res.parity.samples_tested,
            },
            "snapshot_path": str(res.profile_snapshot_path),
            "recommended_calibrations": res.recommended_calibrations,
        }

    @app.get("/api/urdf/custom_meshes")
    def api_urdf_custom_meshes() -> dict[str, Any]:
        custom_root = (get_assets_root() / "robot_assets" / "custom_meshes").resolve()
        items: list[dict[str, Any]] = []
        if custom_root.is_dir():
            for d in sorted(custom_root.iterdir(), key=lambda p: p.name):
                if not d.is_dir():
                    continue
                meta_file = d / "metadata.json"
                if meta_file.is_file():
                    try:
                        meta = json.loads(meta_file.read_text(encoding="utf-8"))
                        if isinstance(meta, dict):
                            items.append(meta)
                            continue
                    except Exception:
                        pass
                vis = next(d.glob("*_visual.stl"), None)
                if vis is not None:
                    col = next(d.glob("*_collision_hull.stl"), None)
                    items.append(
                        {
                            "component_id": d.name,
                            "name": d.name,
                            "source_filename": vis.name,
                            "source_format": ".stl",
                            "converter_engine": "trimesh",
                            "mass_kg": 0.05,
                            "scale_applied": 1.0,
                            "extents_m": [0.04, 0.04, 0.04],
                            "com_m": [0.0, 0.0, 0.0],
                            "estimated_inertia_diag": [2e-5, 2e-5, 2e-5],
                            "visual_mesh": str(vis),
                            "collision_mesh": str(col) if col else "",
                            "hull_vertices": 0,
                        }
                    )
        return {
            "ok": True,
            "items": items,
            "attached": list(ctx.profile.assembly.custom_attachments),
            "parent_links": ["link6", "gripper_end", "link5", "link4", "link3", "link2", "link1", "base_link"],
        }

    @app.delete("/api/urdf/custom_meshes/{component_id}")
    @serialize_hardware_edit
    def api_urdf_delete_custom_mesh(component_id: str, force: bool = Query(False)) -> dict[str, Any]:
        safe_cid = re.sub(r"[^a-zA-Z0-9_-]+", "_", component_id.strip()).strip("_")
        if not safe_cid:
            raise HTTPException(status_code=400, detail="Invalid component_id")
        custom_root = (get_assets_root() / "robot_assets" / "custom_meshes").resolve()
        target_dir = (custom_root / safe_cid).resolve()
        if not target_dir.is_relative_to(custom_root) or target_dir == custom_root:
            raise HTTPException(status_code=400, detail=f"Invalid component_id: {component_id}")
        if not target_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Custom mesh not found: {safe_cid}")

        for profile in [ctx.profile, *(load_profile(p) for p in workbench.paths())]:
            if any(a["id"] == safe_cid for a in profile.assembly.custom_attachments):
                raise HTTPException(409, f"部件仍被档案 {profile.description} 引用，请先卸载")
        shutil.rmtree(target_dir)
        return {"ok": True, "deleted": safe_cid}

    @app.get("/api/urdf/custom_meshes/{cid}/{kind}")
    def custom_mesh_file(cid: str, kind: Literal["visual","collision_hull"]):
        if not re.fullmatch("[a-zA-Z0-9_-]+", cid):
            raise HTTPException(400, "无效部件 ID")
        path = get_assets_root() / "robot_assets/custom_meshes" / cid / f"{cid}_{kind}.stl"
        if not path.is_file() or path.resolve() != path:
            raise HTTPException(404, "网格不存在")
        return FileResponse(path, media_type="model/stl")

    @app.patch("/api/urdf/custom_meshes/{component_id}")
    @serialize_hardware_edit
    def api_urdf_rename_custom_mesh(component_id: str, body: dict[str, Any]) -> dict[str, Any]:
        safe_cid = re.sub(r"[^a-zA-Z0-9_-]+", "_", component_id.strip()).strip("_")
        if not safe_cid:
            raise HTTPException(status_code=400, detail="Invalid component_id")
        new_name = str(body.get("name") or "").strip()
        if not new_name or len(new_name) > 80:
            raise HTTPException(status_code=400, detail="请填写 1～80 字的部件名称")
        custom_root = (get_assets_root() / "robot_assets" / "custom_meshes").resolve()
        target_dir = (custom_root / safe_cid).resolve()
        if not target_dir.is_relative_to(custom_root) or not target_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Custom mesh not found: {safe_cid}")
        meta_path = target_dir / "metadata.json"
        if not meta_path.is_file():
            raise HTTPException(status_code=404, detail="metadata.json 不存在")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["name"] = new_name
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "component_id": safe_cid, "name": new_name}

    @app.post("/api/urdf/import_mesh")
    async def api_urdf_import_mesh(
        file: UploadFile = File(...),
        component_id: str = Query(""),
        unit: Literal["auto","mm","cm","m"] = "auto",
        mass_kg: float = Query(0.05),
        display_name: str = Query(""),
    ) -> dict[str, Any]:
        orig_name = Path(file.filename or "mesh.stl").name
        suffix = Path(orig_name).suffix.lower()
        if suffix not in (".stl", ".3mf", ".obj", ".ply", ".step", ".stp"):
            raise HTTPException(status_code=400, detail=f"Unsupported mesh format: {suffix}")
        safe_cid = re.sub(r"[^a-zA-Z0-9_-]+", "_", component_id.strip()).strip("_") or "custom_part"
        custom_root = (get_assets_root() / "robot_assets" / "custom_meshes").resolve()
        custom_root.mkdir(parents=True, exist_ok=True)
        if not component_id or (custom_root / safe_cid).exists() or safe_cid in {c.component_id for c in list_components()} | {"wrist_camera"}:
            safe_cid = "cad_" + secrets.token_hex(8)
        out_dir = (custom_root / safe_cid).resolve()
        if not out_dir.is_relative_to(custom_root):
            raise HTTPException(status_code=400, detail=f"Invalid component_id: {component_id}")
        out_dir.mkdir(parents=True, exist_ok=False)
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(await file.read())
            tmp_path = Path(tmp.name)
        clamped_mass = max(0.001, min(5.0, float(mass_kg)))
        clean_name = display_name.strip()[:80]
        try:
            try:
                analysis = convert_cad_to_stl(
                    tmp_path,
                    out_dir=out_dir,
                    name=safe_cid,
                    mass_kg=clamped_mass, unit=unit,
                )
            except (ValueError, RuntimeError) as exc:
                shutil.rmtree(out_dir, ignore_errors=True)
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            payload = {
                "ok": True,
                "component_id": safe_cid,
                "name": clean_name or Path(orig_name).stem or safe_cid,
                "source_filename": orig_name,
                "source_format": analysis.source_format or suffix,
                "converter_engine": analysis.converter_engine,
                "mass_kg": clamped_mass,
                "scale_applied": analysis.scale_applied, "inertia_source": analysis.inertia_source,
                "extents_m": list(analysis.extents_m),
                "com_m": list(analysis.center_of_mass_m),
                "estimated_inertia_diag": list(analysis.estimated_inertia_diag),
                "visual_mesh": str(analysis.visual_stl),
                "collision_mesh": str(analysis.collision_hull_stl),
                "hull_vertices": analysis.hull_vertices,
                "imported_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            (out_dir / "metadata.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return payload
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.get("/api/doctor")
    def api_doctor(probe_mit: bool = False) -> dict[str, Any]:
        rep = run_doctor(probe_mit=probe_mit, bridge=ctx.bridge)
        return {
            "ok": not rep.has_failures,
            "summary": rep.summary_counts,
            "items": [
                {"name": it.name, "status": it.status, "detail": it.detail, "hint": it.hint}
                for it in rep.items
            ],
        }

    @app.post("/api/calib/autotune")
    def api_calib_autotune(request: Request, req: AutotuneRequest) -> dict[str, Any]:
        require_local_operator(request)
        if req.backend == "real":
            raise HTTPException(
                status_code=400,
                detail="独立 MIT 自整定缺少 L0 整机保护，禁止直接驱动真机；请使用 MuJoCo 闭环仿真整定并在确认对比表后应用",
            )
        if req.backend == "mujoco":
            built = build_and_sync_profile(ctx.profile.model_copy(deep=True), save_snapshot=False)
            backend = MuJoCoArmBackend(built.mjcf_path, q_init=ctx.profile.primary_robot().home_joints_rad)
        elif req.backend == "mock":
            backend = MockArmBackend(q_init=ctx.profile.primary_robot().home_joints_rad)
        else:
            raise HTTPException(status_code=400, detail=f"Unknown backend: {req.backend}")
        tuner = MITGainAutoTuner(ctx.profile, backend)
        rep = tuner.run(style=req.style, step_deg=req.step_deg)  # type: ignore[arg-type]
        applied = False
        if rep.accepted and req.backend == "mujoco":
            ctx.profile.primary_robot().calibration_status.mit_gains_stale = False
            try:
                ctx.bridge.set_mit_gains(rep.kp_after, rep.kd_near_after, rep.kd_far_after)
            except Exception:
                pass
            ctx.persist_profile()
            applied = True
        return {
            "ok": rep.accepted,
            "accepted": rep.accepted,
            "applied": applied,
            "style": req.style,
            "backend": req.backend,
            "rollback_reason": rep.rollback_reason,
            "kp_before": rep.kp_before,
            "kp_after": rep.kp_after,
            "kd_near_after": rep.kd_near_after,
            "kd_far_after": rep.kd_far_after,
            "snapshot_path": str(rep.snapshot_path) if rep.snapshot_path else "",
            "calibration_status": ctx.profile.primary_robot().calibration_status.model_dump(mode="json"),
        }

    @app.get("/api/calib/status")
    def api_calib_status() -> dict[str, Any]:
        from rebot_contracts import v13
        comp_snap = ctx.companion.snapshot()
        eih_cams = [
            {"cam_id": c.cam_id, "label": f"腕部 ({c.cam_id})" + (f" · {c.product_name}" if c.product_name else "")}
            for c in ctx.profile.cameras
            if c.role == "eye_in_hand"
        ]
        if not eih_cams:
            eih_cams = [{"cam_id": "wrist_rgbd", "label": "腕部相机 (wrist_rgbd)"}]

        eth_cams = [
            {
                "cam_id": c.cam_id,
                "label": (
                    ("前置" if c.mount_slot == "front" else "侧视" if c.mount_slot == "side" else "外部")
                    + f" ({c.cam_id})"
                    + (f" · {c.product_name}" if c.product_name else "")
                ),
            }
            for c in ctx.profile.cameras
            if c.role == "eye_to_hand"
        ]
        # Always offer Front & Side Eye-to-Hand calibration targets even before physical binding
        eth_ids = {c["cam_id"] for c in eth_cams}
        if "front_rgb" not in eth_ids:
            eth_cams.insert(0, {"cam_id": "front_rgb", "label": "前置相机 (front_rgb)"})
        if "side_rgb" not in eth_ids:
            eth_cams.append({"cam_id": "side_rgb", "label": "侧视相机 (side_rgb)"})

        return {
            "ok": True,
            "profile_id": ctx.profile.profile_id,
            "backend": ctx.bridge.backend_name,
            "mock_sensors": ctx.bridge.mock_sensors,
            "calibration_status": ctx.profile.primary_robot().calibration_status.model_dump(mode="json"),
            "wrist": wrist.summary(ctx.profile.assembly),
            "assembly_hash": ctx.profile.primary_robot().assets.compiled_hash,
            "v13_levels": v13.LEVELS if v13.installed(ctx.profile) else None,
            "v13_report": v13.DIGEST if v13.installed(ctx.profile) else None,
            "tactile_step": getattr(ctx.bridge.sensor_daemon, "_pair_stage", "tare"),
            "handeye_samples": comp_snap["calib_sample_count"],
            "handeye_samples_by_mode": comp_snap.get(
                "calib_sample_counts_by_mode",
                {"eye_in_hand": comp_snap["calib_sample_count"], "eye_to_hand": 0},
            ),
            "handeye_samples_by_cam": comp_snap.get("calib_sample_counts_by_cam", {}),
            "aruco_detected_by_cam": comp_snap.get("aruco_detected_counts_by_cam", {}),
            "handeye_calibrations": load_saved_handeye_summary(),
            "camera_options": {
                "eye_in_hand": eih_cams,
                "eye_to_hand": eth_cams,
            },
        }

    @app.post("/api/calib/tactile")
    def api_calib_tactile(step: str = "tare", prepare_open: bool = False) -> dict[str, Any]:
        if not ctx.profile.primary_robot().end_effector.tactile_sensor:
            raise HTTPException(409, "当前夹爪不支持触觉标定")
        from rebot_calib_plugins.tactile_calib import run_tactile_check
        if not ctx._gripper_action_lock.acquire(blocking=False):
            raise HTTPException(409, "夹爪动作或标定尚未完成")
        try:
            if prepare_open and step=="tare" and ctx.bridge.backend_name=="real":
                from rebot_teleop_plugins.jog_controller import teleop_gripper_set
                sf = ctx.bridge.get_safety_status()
                if sf.motors_enabled:
                    if ctx.bridge.mock_sensors or sf.active_mode != ControlMode.HOLD_GRAVITY:
                        raise ValueError("请先停止其他任务，确认真机双指已连接且机械臂处于重力保位")
                    result = teleop_gripper_set(PluginExecutionContext(
                        bridge=ctx.bridge,belief=ctx.belief,profile=ctx.profile,vram=ctx.vram,
                        execution_mode=ExecutionMode.REAL_AUTO),dict(action="open",empty_only=True))
                    if not result.ok:
                        raise ValueError(result.summary)
            res = run_tactile_check(ctx, step)
            # Keep the Agent-side TactileCalibCard session synchronized with the Calibration Panel.
            with ctx._tactile_calib_lock:
                st = ctx._tactile_calib_session
                statuses = dict(st.get("steps_status") or {})
                if step == "tare":
                    if res.get("next_step") == "done":
                        statuses["1"] = "ok"
                        st.update(active=False, step=2, steps_status=statuses, last_message="模拟归零完成，不写入真机标定")
                    else:
                        statuses["1"] = "ok"
                        st.update(active=True, step=2, steps_status=statuses, required_done=False, last_message="空载基线已采集。请轻按左指尖并执行第 2 步核验。")
                elif step == "left":
                    statuses["2"] = "ok"
                    st.update(active=True, step=3, steps_status=statuses, last_message="左指核验通过。请松开左指，轻按右指尖并执行第 3 步核验。")
                elif step == "right":
                    statuses["3"] = "ok"
                    st.update(active=True, step=4, steps_status=statuses, required_done=True, last_message="双指核验通过，标定已保存生效。")
                st["updated_at"] = time.time()
            return res
        except (ValueError, RuntimeError) as exc:
            diag = getattr(exc, "diag", None)
            rc = getattr(exc, "reason_code", "tactile_calib_failed")
            if diag:
                raise HTTPException(
                    status_code=400,
                    detail={"code": rc, "message": str(exc), "detail": str(exc), "diag": diag},
                ) from exc
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        finally:
            ctx._gripper_action_lock.release()

    @app.post("/api/calib/gravity")
    def api_calib_gravity() -> dict[str, Any]:
        # On real hardware, sample live joint states and evaluate exact Pinocchio gravity(q)
        live_q: list[list[float]] = []
        live_tm: list[list[float]] = []
        live_tc: list[list[float]] = []
        live_dq: list[list[float]] = []
        tau_act_diag: np.ndarray | None = None
        torque_source = "sim_excitation"
        is_real_hw = ctx.bridge.backend_name == "real"
        if is_real_hw:
            safety = ctx.bridge.get_safety_status()
            if not safety.motors_enabled:
                raise HTTPException(
                    status_code=400,
                    detail="真机重力/摩擦辨识需要电机处于使能状态并采集多姿态样本，请先使能并在安全空间内缓速移动机械臂",
                )
            for _ in range(32):
                st = ctx.bridge.read_joint_state()
                if st is not None:
                    live_q.append(list(st.q_act_rad))
                    live_tm.append(list(st.tau_act_nm))
                    live_tc.append(list(getattr(st, "tau_cmd_nm", [0.0] * 6)))
                    live_dq.append(list(st.dq_act_rad_s))
                time.sleep(0.025)

            if len(live_q) < 12:
                raise HTTPException(status_code=400, detail="未能读取足够的真机关节状态样本 (需 >= 12 帧)")
            q_arr = np.asarray(live_q, dtype=np.float64)
            q_spread = float(np.max(np.std(q_arr[:, :4], axis=0)))
            if q_spread < 0.05:
                raise HTTPException(
                    status_code=400,
                    detail=f"真机关节姿态变化不足 (std={q_spread:.3f} rad < 0.05 rad)，静止单姿态无法辨识重力与摩擦系数；请开启自由拖动或缓慢扫动关节后重试",
                )
            from rebot_contracts import resolve_asset_path
            from rebot_rt_daemon.mit_v15_core import PinocchioDynamicsModel

            rob = ctx.profile.primary_robot()
            dyn = PinocchioDynamicsModel(
                resolve_asset_path(str(rob.assets.urdf)),
                tcp_frame=rob.assets.tcp_frame,
                joint_offset_rad=list(rob.joint_offset_rad),
                extra_payload_mass_kg=float(rob.mit_v15.gravity_payload_mass_kg),
                extra_payload_com_link6_m=list(rob.mit_v15.gravity_payload_com_link6_m),
            )
            tau_g = np.asarray([dyn.gravity(q_row) for q_row in q_arr], dtype=np.float64)
            tm_arr = np.asarray(live_tm, dtype=np.float64)
            tc_arr = np.asarray(live_tc, dtype=np.float64)
            if tc_arr.shape == tm_arr.shape and float(np.max(np.abs(tc_arr[:, 1:5]))) > 0.05:
                tau_meas = tc_arr
                tau_act_diag = tm_arr
                torque_source = "tau_cmd_nm"
            else:
                tau_meas = tm_arr
                torque_source = "tau_act_nm"
            dq = np.asarray(live_dq, dtype=np.float64)
            data_source = "real_pinocchio_telemetry"
        else:
            rng = np.random.default_rng(17)
            n = 48
            t = np.linspace(0.0, 2.0 * np.pi, n)
            tau_g = np.column_stack(
                [
                    np.zeros(n),
                    2.8 * np.sin(t) + 1.2,
                    1.9 * np.cos(t) + 0.6,
                    0.45 * np.sin(2 * t),
                    0.35 * np.cos(2 * t),
                    0.15 * np.sin(t),
                ]
            )
            dq = np.column_stack([0.35 * np.cos(t + j * 0.4) for j in range(6)])
            true_scales = np.array([0.0, 1.03, 0.98, 1.01, 0.99, 1.02])
            true_fc = np.array([0.12, 0.24, 0.20, 0.08, 0.07, 0.05])
            true_fv = np.array([0.05, 0.09, 0.08, 0.04, 0.03, 0.02])
            tau_meas = tau_g * true_scales + true_fc * np.tanh(dq / 0.03) + true_fv * dq + rng.normal(0.0, 0.015, size=(n, 6))
            data_source = "sim_excitation"

        rob_cfg = ctx.profile.primary_robot()
        before_scale = [round(float(x), 4) for x in rob_cfg.mit_v15.gravity_ff_scale[:6]]
        before_bias = [round(float(x), 4) for x in rob_cfg.mit_v15.gravity_ff_bias_nm[:6]]
        mock_save_dir = (
            (get_assets_root() / "calibrations" / f"{rob_cfg.robot_id}_mock")
            if not is_real_hw
            else None
        )
        res = fit_gravity_and_friction(
            tau_g,
            tau_meas,
            dq,
            robot_id=rob_cfg.robot_id,
            save_dir=mock_save_dir or (get_assets_root() / "calibrations" / f"{rob_cfg.robot_id}_candidate"),
            prev_gravity_scale=before_scale,
            write_snapshot=not is_real_hw,
            tau_act_meas=tau_act_diag,
            torque_source=torque_source,
        )
        applied_scale = compute_applied_gravity_scale(res, before_scale)
        applied_bias = compute_applied_gravity_bias(res)
        fit_ok = bool(res.residual_rmse_nm <= 1.2)
        applied_to_rt = False
        if fit_ok and not is_real_hw:
            try:
                save_profile_snapshot(ctx.profile, tag="pre_manual_gravity_sysid")
            except Exception:
                pass
            rob_cfg.mit_v15.gravity_ff_scale = list(applied_scale)
            rob_cfg.mit_v15.gravity_ff_bias_nm = list(applied_bias)
            rob_cfg.calibration_status.gravity_stale = False
            try:
                rt_res = ctx.bridge.set_gravity_scale(
                    applied_scale,
                    gravity_ff_bias_nm=applied_bias,
                    gravity_stale=False,
                )
                applied_to_rt = bool(isinstance(rt_res, dict) and rt_res.get("ok"))
            except Exception:
                applied_to_rt = False
        cstatus = rob_cfg.calibration_status
        persisted = ctx.persist_profile() if fit_ok and not is_real_hw else False
        return {
            "ok": fit_ok,
            "requires_hover_validation": is_real_hw,
            "data_source": data_source,
            "gravity_scale": applied_scale if fit_ok else res.gravity_scale,
            "gravity_scale_before": before_scale,
            "gravity_scale_after": applied_scale,
            "gravity_bias_nm_before": before_bias,
            "gravity_bias_nm_after": applied_bias,
            "applied_to_rt": applied_to_rt,
            "torque_bias_nm": res.torque_bias_nm,
            "coulomb_nm": res.coulomb_nm,
            "viscous_nms_rad": res.viscous_nms_rad,
            "residual_rmse_nm": round(res.residual_rmse_nm, 5),
            "snapshot_path": str(res.snapshot_path) if res.snapshot_path else "",
            "profile_persisted": persisted,
            "calibration_status": cstatus.model_dump(mode="json"),
        }

    @app.get("/api/calib/handeye/session")
    def api_calib_handeye_session_get() -> dict[str, Any]:
        return {"ok": True, "handeye_session": ctx.get_handeye_session()}

    @app.post("/api/calib/handeye/session")
    def api_calib_handeye_session_set(req: HandEyeSessionRequest) -> dict[str, Any]:
        sess = ctx.update_handeye_session(
            active=req.active,
            stage=req.stage,
            mode=req.mode,
            cam_id=req.cam_id,
            workflow_mode=req.workflow_mode,
            marker_size_m=req.marker_size_m,
            aruco_dict=req.aruco_dict,
        )
        return {"ok": True, "handeye_session": sess}

    @app.post("/api/calib/handeye/intrinsics")
    def handeye_intrinsics(body: dict[str, Any]):
        try:
            cid = body["cam_id"]
            cam = next((c for c in ctx.profile.cameras if c.cam_id == cid), None)
            if not cam or cam.driver != "uvc" or not cam.serial or ctx.bridge.mock_sensors:
                raise ValueError("请先绑定真实 USB 相机并打开预览")
            action = body["action"]
            with ctx._handeye_lock:
                if ctx._handeye_session.get("auto_running") or ctx._handeye_session.get("drag_active"):
                    raise ValueError("请先停止运动和拖动")
                fresh = Checkerboard(cam, float(body.get("square_mm", 20)))
                board = ctx._checkerboards.get(cid)
                if action == "reset" or not board or board.key != fresh.key:
                    board = ctx._checkerboards[cid] = fresh
                if action == "capture":
                    frame = ctx.bridge.read_camera(cid, max_age_s=.3)
                    if frame is None:
                        raise ValueError("相机未就绪")
                    board.capture(frame[0])
                elif action in ("solve","import"):
                    if action == "solve":
                        board.solve(cam)
                    else:
                        save_intrinsics(cam, body["data"])
                    ctx.bridge.handeye_anchor = None
                    ctx.bridge.reload_handeye(cid)
                    ctx.companion.clear_calib_samples(mode=cam.role, cam_id=cid)
                elif action not in ("reset","status"):
                    raise ValueError("无效操作")
                return dict(count=len(board.points), coverage=len(board.cells), intrinsics=camera_intrinsics(cam))
        except (KeyError, TypeError, ValueError, AttributeError, cv2.error) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/calib/handeye/anchor")
    def handeye_anchor():
        try:
            return {"ok": True, "handeye_session": ctx.record_handeye_anchor()}
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/calib/handeye/drag/enter")
    def api_calib_handeye_drag_enter() -> dict[str, Any]:
        try:
            return {"ok": True, "handeye_session": ctx.enter_handeye_drag()}
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/calib/handeye/drag/exit")
    def api_calib_handeye_drag_exit() -> dict[str, Any]:
        try:
            return {"ok": True, "handeye_session": ctx.exit_handeye_drag()}
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/calib/handeye/sample/delete")
    def api_calib_handeye_sample_delete(req: HandEyeSampleDeleteRequest) -> dict[str, Any]:
        sess = ctx.delete_handeye_sample(req.sample_idx, mode=req.mode, cam_id=req.cam_id)
        return {"ok": True, "removed": bool(sess.get("removed")), "handeye_session": sess}

    @app.post("/api/calib/handeye/auto_start")
    def api_calib_handeye_auto_start(req: HandEyeAutoStartRequest) -> dict[str, Any]:
        try:
            return ctx.start_auto_handeye(req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            log_hub_event("calibration", "auto_handeye_http_error", level="ERROR", summary=str(exc), exc=exc)
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/calib/handeye/auto_cancel")
    def api_calib_handeye_auto_cancel() -> dict[str, Any]:
        return ctx.cancel_auto_handeye()

    @app.get("/api/calib/handeye/registry")
    def api_calib_handeye_registry() -> dict[str, Any]:
        return {"ok": True, "registry": load_handeye_registry()}

    @app.post("/api/calib/handeye/clear")
    def api_calib_handeye_clear(req: HandEyeClearRequest) -> dict[str, Any]:
        return ctx.clear_handeye_samples(mode=req.mode, cam_id=req.cam_id)

    @app.post("/api/calib/handeye/solve")
    @serialize_hardware_edit
    def api_calib_handeye_solve(req: HandEyeSolveRequest) -> dict[str, Any]:
        try:
            return ctx.solve_handeye_calib(
                mode=req.mode,
                cam_id=req.cam_id,
                compensation_m=req.compensation_m,
                auto_sample_if_insufficient=req.auto_sample_if_insufficient,
                force_save=req.force_save,
                marker_size_m=req.marker_size_m,
                aruco_dict=req.aruco_dict,
                exclude_sample_indices=req.exclude_sample_indices,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/calib/home")
    def api_calib_home_status() -> dict[str, Any]:
        return ctx.get_home_calib_status()

    @app.post("/api/calib/home/save")
    def api_calib_home_save(req: HomePoseSaveRequest) -> dict[str, Any]:
        try:
            return ctx.save_home_pose(None if req.use_current else req.q_rad)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/calib/home/move")
    def api_calib_home_move(req: HomePoseMoveRequest) -> dict[str, Any]:
        try:
            return ctx.move_to_saved_home(speed_deg_s=req.speed_deg_s)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/calib/gripper")
    def api_calib_gripper_status() -> dict[str, Any]:
        return ctx.get_gripper_calib_status()

    def exclusive_gripper_action(fn):
        @wraps(fn)
        def guarded(*args, **kwargs):
            if not ctx._gripper_action_lock.acquire(blocking=False):
                raise HTTPException(409, "夹爪动作或视觉抓取尚未完成")
            try:
                return fn(*args, **kwargs)
            finally:
                ctx._gripper_action_lock.release()
        return guarded

    @app.post("/api/calib/gripper/jog")
    @exclusive_gripper_action
    def api_calib_gripper_jog(req: GripperCalibJogRequest) -> dict[str, Any]:
        try:
            return ctx.jog_gripper(delta_deg=req.delta_deg, target_deg=req.target_deg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/calib/gripper/mark")
    def api_calib_gripper_mark(req: GripperCalibMarkRequest) -> dict[str, Any]:
        try:
            return ctx.mark_gripper_limit(req.which, req.angle_deg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/calib/gripper/save")
    def api_calib_gripper_save(req: GripperCalibSaveRequest) -> dict[str, Any]:
        try:
            return ctx.save_gripper_range(
                closed_deg=req.closed_deg,
                open_deg=req.open_deg,
                confirm_current=req.confirm_current,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/calib/gravity_comp/status")
    def api_calib_gravity_comp_status() -> dict[str, Any]:
        return ctx.get_gravity_comp_test_status()

    @app.post("/api/calib/gravity_comp/enter")
    def api_calib_gravity_comp_enter() -> dict[str, Any]:
        try:
            return ctx.enter_gravity_comp_test()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/calib/gravity_comp/exit")
    def api_calib_gravity_comp_exit() -> dict[str, Any]:
        try:
            return ctx.exit_gravity_comp_test()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/calib/gravity_comp/tune")
    def api_calib_gravity_comp_tune(req: GravityScaleTuneRequest) -> dict[str, Any]:
        try:
            return ctx.tune_gravity_scale(req.joint_index, delta=req.delta, value=req.value)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/calib/gravity_comp/save")
    def api_calib_gravity_comp_save() -> dict[str, Any]:
        try:
            return ctx.save_gravity_scale()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/calib/gravity_comp/reset")
    def api_calib_gravity_comp_reset() -> dict[str, Any]:
        try:
            return ctx.reset_gravity_scale()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/calibration/dynamics/status")
    @app.get("/api/calib/dynamics/status")
    def api_calib_dynamics_status() -> dict[str, Any]:
        return ctx.get_dynamics_status()

    @app.post("/api/calibration/dynamics/promote_candidate")
    @app.post("/api/calib/dynamics/promote_candidate")
    def api_calib_dynamics_promote_candidate(
        request: Request,
        req: DynamicsPromoteCandidateRequest | None = None,
    ) -> dict[str, Any]:
        require_local_operator(request)
        body = req or DynamicsPromoteCandidateRequest()
        try:
            return ctx.promote_dynamics_candidate(
                enable_traj_dyn_ff=bool(body.enable_traj_dyn_ff),
                persist=bool(body.persist),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/calibration/dynamics/runtime")
    @app.post("/api/calib/dynamics/runtime")
    def api_calib_dynamics_runtime(req: DynamicsRuntimeUpdateRequest) -> dict[str, Any]:
        try:
            updates = req.model_dump(exclude={"persist"}, exclude_none=True)
            return ctx.update_dynamics_runtime(updates, persist=bool(req.persist))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/calibration/dynamics/import_npz")
    @app.post("/api/calib/dynamics/import_npz")
    def api_calib_dynamics_import_npz(req: DynamicsNpzImportRequest) -> dict[str, Any]:
        try:
            return ctx.import_dynamics_npz(
                req.npz_path,
                force_override=bool(req.force_override),
                enable_identified_inertias=bool(req.enable_identified_inertias),
                persist=bool(req.persist),
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/calibration/dynamics/export_npz")
    @app.get("/api/calib/dynamics/export_npz")
    def api_calib_dynamics_export_npz() -> dict[str, Any]:
        try:
            return ctx.export_dynamics_npz()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/perception/world_watcher")
    def api_world_watcher(req: WorldWatcherRequest) -> dict[str, Any]:
        if req.enabled is not None:
            ctx.world_watcher.set_enabled(req.enabled, clear_belief=not req.enabled)
        if req.clear_detections:
            status = ctx.world_watcher.clear_detections()
        elif req.scan_now:
            status = ctx.world_watcher.scan_once(force=True)
        else:
            status = ctx.world_watcher.status_dict()
        return {"ok": True, "world_watcher": status, "vision_models": ctx.vision_lifecycle.status_dict()}

    @app.post("/api/perception/models/unload")
    def api_unload_vision_models() -> dict[str, Any]:
        ctx.world_watcher.deactivate(clear_belief=True)
        vg_sess = ctx.close_vision_grasp_session(clear_detections=True)
        eskf_active = bool(getattr(ctx.eskf_session, "_active", False))
        res = ctx.vision_lifecycle.unload_all(stop_foundationpose=not eskf_active)
        return {
            "ok": True,
            "unloaded": res.get("unloaded", []),
            "vision_models": res.get("status", {}),
            "world_watcher": ctx.world_watcher.status_dict(),
            "vision_grasp_session": vg_sess,
        }

    @app.get("/api/vision_grasp/session")
    def api_vision_grasp_session() -> dict[str, Any]:
        return {"ok": True, "vision_grasp_session": ctx.get_vision_grasp_session()}

    @app.post("/api/vision_grasp/close")
    def api_vision_grasp_close() -> dict[str, Any]:
        return {
            "ok": True,
            "vision_grasp_session": ctx.close_vision_grasp_session(clear_detections=True),
            "world_watcher": ctx.world_watcher.status_dict(),
        }

    @app.post("/api/vision_grasp/config")
    def api_vision_grasp_config(req: VisionGraspConfigRequest) -> dict[str, Any]:
        patch = {
            k: v
            for k, v in req.model_dump(exclude_none=True).items()
            if k != "trigger_redetect"
        }
        try:
            sess = ctx.update_vision_grasp_config(patch, trigger_redetect=bool(req.trigger_redetect))
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"ok": True, "vision_grasp_session": sess}

    @app.post("/api/vision_grasp/pose/enter_drag")
    def api_vision_grasp_pose_enter_drag() -> dict[str, Any]:
        try:
            return ctx.vision_grasp_enter_pose_drag()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/vision_grasp/pose/cancel_drag")
    def api_vision_grasp_pose_cancel_drag() -> dict[str, Any]:
        try:
            return ctx.vision_grasp_cancel_pose_drag()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/vision_grasp/pose/record_and_detect")
    @exclusive_gripper_action
    def api_vision_grasp_pose_record_and_detect(req: VisionGraspRecordPoseRequest | None = None) -> dict[str, Any]:
        try:
            res = ctx.vision_grasp_record_pose_and_detect(
                execution_mode=req.execution_mode if req else None,
                auto_detect=bool(req.auto_detect) if req else True,
                q_rad=req.q_rad if req else None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not res.get("ok") and res.get("error") in ("safety_latched", "motors_not_enabled", "estop_or_m6_latched", "real_motors_disabled"):
            raise HTTPException(status_code=400, detail=str(res.get("summary") or res.get("error")))
        return res

    @app.post("/api/vision_grasp/pose/move_and_detect")
    @exclusive_gripper_action
    def api_vision_grasp_pose_move_and_detect(req: VisionGraspMoveObserveRequest | None = None) -> dict[str, Any]:
        res = ctx.vision_grasp_move_observe_and_detect(
            execution_mode=req.execution_mode if req else None,
            detect=bool(req.detect) if req else True,
        )
        if not res.get("ok") and res.get("error") in ("safety_latched", "motors_not_enabled", "estop_or_m6_latched", "real_motors_disabled"):
            raise HTTPException(status_code=400, detail=str(res.get("summary") or res.get("error")))
        return res

    @app.post("/api/vision_grasp/pose/clear")
    def api_vision_grasp_pose_clear() -> dict[str, Any]:
        return ctx.vision_grasp_clear_observation_pose()

    @app.post("/api/vision_grasp/home_and_detect")
    @exclusive_gripper_action
    def api_vision_grasp_home_and_detect(req: VisionGraspHomeDetectRequest | None = None) -> dict[str, Any]:
        res = ctx.vision_grasp_move_observe_and_detect(execution_mode=req.execution_mode if req else None, detect=True)
        if not res.get("ok") and res.get("error") in ("safety_latched", "motors_not_enabled", "estop_or_m6_latched", "real_motors_disabled"):
            raise HTTPException(status_code=400, detail=str(res.get("summary") or res.get("error")))
        return res

    @app.post("/api/vision_grasp/execute")
    def api_vision_grasp_execute(req: VisionGraspExecuteRequest) -> dict[str, Any]:
        res = ctx.vision_grasp_execute(
            req.model_dump(exclude_none=True),
            execution_mode=req.execution_mode,
        )
        if not res.get("ok") and res.get("error") in ("safety_latched", "motors_not_enabled", "estop_or_m6_latched", "real_motors_disabled"):
            raise HTTPException(status_code=400, detail=str(res.get("summary") or res.get("error")))
        return res

    @app.post("/api/vision_grasp/rehearse")
    def api_vision_grasp_rehearse(req: VisionGraspRehearseRequest | None = None) -> dict[str, Any]:
        return ctx.vision_grasp_rehearse(req.model_dump(exclude_none=True) if req is not None else {})

    @app.post("/api/vision_grasp/select_grasp")
    def api_vision_grasp_select_grasp(req: VisionGraspSelectGraspRequest) -> dict[str, Any]:
        return ctx.vision_grasp_select_grasp(req.grasp_id, rebuild_rehearsal=req.rebuild_rehearsal)

    @app.post("/api/vision_grasp/clear_rehearsal")
    def api_vision_grasp_clear_rehearsal() -> dict[str, Any]:
        return ctx.vision_grasp_clear_rehearsal()

    # ── Skill Workspace Config, Drag-Teach, Handover, MIT Autotune, Sorting & ESKF ──
    @app.post("/api/skills/contact/{task}")
    def contact_config(task: Literal["patrol","place","wipe"], body: dict[str,Any] = Body(...)):
        from rebot_force_plugins.contact import ContactSettings, select_surface
        from rebot_core.field_release import field_ready
        try:
            settings = ctx.skill_config_store.snapshot()["contact_tasks"]
            saved = settings.get(task,{})
            uv = body.pop("uv",None)
            if uv is not None:
                frame = ctx.bridge.read_camera("wrist_rgbd",max_age_s=.25)
                if frame is None or ctx.eskf_session.status_dict()["running"]:
                    raise ValueError("请停止动态追踪并等待新鲜腕部画面")
                if ctx.bridge.backend_name=="real":
                    st = ctx.bridge.read_joint_state()
                    from rebot_contracts.camera_binding import bound_handeye
                    cam=next((v for v in ctx.profile.cameras if v.cam_id=="wrist_rgbd"),None)
                    if (not cam or not bound_handeye(ctx.profile,cam) or not st or ctx.profile.primary_robot().calibration_status.handeye_stale
                        or max(map(abs,st.dq_act_rad_s))>.03 or abs(st.monotonic_ns-frame[2].monotonic_ns)>100_000_000):
                        raise ValueError("请先核对手眼标定并静止机械臂")
                body.update(confirmed=False,region=select_surface(frame,uv,point=task=="place"),mode="point" if task=="place" else "region")
            if body.get("mode")=="corners" and "corners" in body:
                p1,p2=np.asarray(body.pop("corners"),float).reshape(2,3)
                if abs(p1[2]-p2[2])>.01:
                    raise ValueError("请在相同桌面高度示教")
                body["confirmed"]=False
                body["region"]=[*((p1+p2)/2)[:2],float(min(p1[2],p2[2])-body.get("tool_offset_m",.055)),*(abs(p2-p1)/2)[:2]]
            if "mode" in body and body["mode"] in ("current","taught","saved"):
                body["region"]=None
            if body:
                candidate=ContactSettings(**{**saved,**body})
                candidate.check_mode(task)
                proposed=candidate.model_dump(mode="json")
                if any(v!=saved.get(k) for k,v in proposed.items() if k!="confirmed") and "confirmed" not in body:
                    proposed["confirmed"]=False
                settings[task]=proposed
                ctx.skill_config_store.save_task_settings("contact_tasks",settings)
            return {"ok":True,"settings":settings.get(task,{}),"field_ready":field_ready(ctx.profile,task),
                    "progress":getattr(ctx.belief,"contact_progress",{})}
        except (ValueError,TypeError) as exc:
            raise HTTPException(422,str(exc)) from exc

    @app.get("/api/skills/workspace_config")
    def api_skills_workspace_config_get() -> dict[str, Any]:
        return {"ok": True, "skill_workspace": ctx.get_skill_workspace_state()}

    @app.post("/api/skills/workspace_config")
    def api_skills_workspace_config_post(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        if "patrol" in body and isinstance(body["patrol"], dict):
            ctx.skill_config_store.update_patrol(**body["patrol"])
        if "wipe_patch" in body and isinstance(body["wipe_patch"], dict):
            ctx.skill_config_store.update_wipe_patch(body["wipe_patch"])
        if "place_spot" in body and isinstance(body["place_spot"], dict):
            ctx.skill_config_store.update_place_spot(body["place_spot"])
        if "handover_pose" in body and isinstance(body["handover_pose"], dict):
            ctx.skill_config_store.update_handover_pose(body["handover_pose"])
        if "panoramic_viewpoints" in body and isinstance(body["panoramic_viewpoints"], list):
            ctx.skill_config_store.update_panoramic_viewpoints(body["panoramic_viewpoints"])
        if body.get("reset_panoramic_presets"):
            ctx.skill_config_store.reset_panoramic_viewpoints(ctx.profile.primary_robot().home_joints_rad)
        if body.get("remove_panoramic_vp_id"):
            ctx.skill_config_store.remove_panoramic_viewpoint(str(body["remove_panoramic_vp_id"]))
        if body.get("remove_patrol_wp_id"):
            ctx.skill_config_store.remove_patrol_waypoint(str(body["remove_patrol_wp_id"]))
        return {"ok": True, "skill_workspace": ctx.get_skill_workspace_state()}

    @app.post("/api/skills/workspace_teach/enter_drag")
    def api_ws_teach_enter_drag(req: SkillWorkspaceTeachEnterRequest) -> dict[str, Any]:
        try:
            return ctx.workspace_teach_enter_drag(req.target, req.label)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/skills/workspace_teach/record")
    def api_ws_teach_record(req: SkillWorkspaceTeachRecordRequest) -> dict[str, Any]:
        try:
            return ctx.workspace_teach_record(req.target, req.name, req.extra)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/skills/workspace_teach/cancel_drag")
    def api_ws_teach_cancel_drag() -> dict[str, Any]:
        return ctx.workspace_teach_cancel_drag()

    @app.post("/api/skills/handover/confirm_release")
    def api_handover_confirm_release() -> dict[str, Any]:
        return ctx.confirm_handover_release()

    @app.get("/api/calibration/mit_autotune/status")
    def api_mit_autotune_status() -> dict[str, Any]:
        return {"ok": True, "mit_autotune": ctx.get_mit_autotune_state()}

    @app.post("/api/calibration/mit_autotune/tweak")
    def api_mit_autotune_tweak(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
        joint_idx = int(body.get("joint_idx", -1))
        if not (0 <= joint_idx < 6):
            raise HTTPException(status_code=400, detail="joint_idx 必须为 0..5")
        robot = ctx.profile.primary_robot()
        if "kp" in body and body["kp"] is not None:
            robot.motors[joint_idx].kp = round(max(10.0, min(320.0, float(body["kp"]))), 2)
        if "kd" in body and body["kd"] is not None:
            robot.motors[joint_idx].kd = round(max(0.5, min(25.0, float(body["kd"]))), 2)
        kp_all = [round(float(m.kp), 3) for m in robot.motors[:6]]
        kd_n = list(robot.mit_v15.gain_sched_kd_near[:6])
        kd_f = list(robot.mit_v15.gain_sched_kd_far[:6])
        kd_n[joint_idx] = round(float(robot.motors[joint_idx].kd), 3)
        robot.mit_v15.gain_sched_kd_near = kd_n
        if hasattr(ctx.bridge, "set_mit_gains"):
            try:
                ctx.bridge.set_mit_gains(kp_all, kd_n, kd_f)
            except Exception:
                pass
        ctx.persist_profile()
        msg = f"已微调 J{joint_idx + 1}：kp={robot.motors[joint_idx].kp:.2f}，kd_near={kd_n[joint_idx]:.2f} 并热更新至 L0。"
        return {"ok": True, "agent_message": msg, "mit_autotune": ctx.get_mit_autotune_state()}

    @app.post("/api/calibration/mit_autotune/verify_real")
    def api_mit_autotune_verify_real(body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        sf = ctx.bridge.get_safety_status()
        if sf.estop_latched or sf.m6_fault_latched:
            raise HTTPException(status_code=409, detail="急停或 M6 故障锁存，禁止运行复核")
        step_deg = max(0.5, min(2.0, float(body.get("step_deg", 2.0))))
        res = ctx.run_mit_autotune_check(style=str(body.get("style") or "precision_grasp"), backend="mujoco", step_deg=step_deg)
        res["sim_only"] = True
        res["agent_message"] = "MuJoCo 闭环预验证完成（未驱动真机 48V 电机）。"
        return res

    @app.post("/api/calibration/gripper_check/run")
    def api_gripper_check_run(body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        exec_mode = ExecutionMode(str(body.get("execution_mode") or "REAL_DRY_RUN"))
        with ctx._gripper_check_lock:
            ctx._gripper_check_session["running"] = True
            ctx._gripper_check_session["updated_at"] = time.time()
        try:
            pctx = PluginExecutionContext(
                bridge=ctx.bridge,
                belief=ctx.belief,
                profile=ctx.profile,
                vram=ctx.vram,
                execution_mode=exec_mode,
            )
            res = ctx.registry.execute_plugin("calibration.gripper_tactile_self_check", pctx, body)
            data = dict(res.data or {})
            with ctx._gripper_check_lock:
                ctx._gripper_check_session = {
                    "running": False,
                    "ok": bool(res.ok),
                    "stages": list(data.get("stages") or []),
                    "tactile_check": data.get("tactile_check"),
                    "summary_zh": str(data.get("summary_zh") or res.summary),
                    "diagnosis_zh": str(data.get("diagnosis_zh") or ""),
                    "updated_at": time.time(),
                }
            return {
                "ok": bool(res.ok),
                "agent_message": f"{res.summary}\n{data.get('diagnosis_zh', '')}".strip(),
                "gripper_check_session": ctx.get_gripper_check_session(),
            }
        except Exception as exc:
            with ctx._gripper_check_lock:
                ctx._gripper_check_session["running"] = False
                ctx._gripper_check_session["ok"] = False
                ctx._gripper_check_session["diagnosis_zh"] = str(exc)
                ctx._gripper_check_session["updated_at"] = time.time()
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/calibration/tactile_wizard/{action}")
    def api_tactile_wizard(action: str, body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        from rebot_contracts import v13 as _v13
        from rebot_calib_plugins.tactile_calib import (
            activate_force_curve,
            activate_gain_balance,
            activate_six_levels,
            activate_slip_thresholds,
            collect_tactile_window,
            compute_balance_gains,
            interpolate_six_level_targets,
        )

        if action == "start":
            ctx._tactile_slip_monitor_state = None
            with ctx._tactile_calib_lock:
                ctx._tactile_calib_session = {
                    "active": True,
                    "step": 1,
                    "steps_status": {},
                    "required_done": False,
                    "calib_path": _v13.ACTIVE_CALIB_PATH,
                    "gain_balance_data": None,
                    "anchors_data": {},
                    "six_levels_preview": None,
                    "force_points": [],
                    "slip_live": None,
                    "slip_result": None,
                    "last_result": None,
                    "last_message": "已开启 7 步渐进式触觉标定向导（步骤 1-3 核心必做，4-7 进阶可选可跳过）。",
                    "updated_at": time.time(),
                }
            return {
                "ok": True,
                "tactile_calib_session": ctx.get_tactile_calib_session(),
                "agent_message": "已开启 7 步触觉标定向导，请先清空夹爪后点击步骤 1 执行空载归零。",
            }
        if action == "goto":
            step = int(body.get("step", 4))
            if not 1 <= step <= 7:
                raise HTTPException(status_code=400, detail="步骤编号须在 1-7 之间")
            with ctx._tactile_calib_lock:
                st = ctx._tactile_calib_session
                if step >= 4 and not st.get("required_done"):
                    raise HTTPException(409, "请先完成步骤 1-3 核心双指核验")
                st["active"] = True
                st["step"] = step
                st["updated_at"] = time.time()
            return {"ok": True, "tactile_calib_session": ctx.get_tactile_calib_session()}
        if action == "skip":
            step = int(body.get("step", 4))
            if step < 4:
                raise HTTPException(status_code=400, detail="步骤 1-3 为核心必做项，不可跳过")
            with ctx._tactile_calib_lock:
                st = ctx._tactile_calib_session
                if not st.get("required_done") or step > 7:
                    raise HTTPException(409, "请先按顺序完成双指核验")
                if step == 7:
                    ctx._tactile_slip_monitor_state = None
                st.setdefault("steps_status", {})[str(step)] = "skipped"
                if step == 7:
                    st["active"] = False
                st["step"] = min(7, step + 1)
                st["last_message"] = f"已跳过进阶步骤 {step}。"
                st["updated_at"] = time.time()
            return {
                "ok": True,
                "tactile_calib_session": ctx.get_tactile_calib_session(),
                "agent_message": f"已跳过进阶步骤 {step}。",
            }
        if action == "substep":
            sub = str(body.get("subaction") or "").strip()
            with ctx._tactile_calib_lock:
                req_done = bool(ctx._tactile_calib_session.get("required_done"))
            if not req_done:
                raise HTTPException(409, "请先完成步骤 1-3 核心双指核验")
            msg = ""
            try:
                if sub == "capture_gain_balance":
                    stats = collect_tactile_window(ctx.bridge, duration_s=1.2)
                    fl = float(stats["f_left_median"] or 0.0)
                    fr = float(stats["f_right_median"] or 0.0)
                    if min(fl, fr) < 80.0:
                        raise ValueError(f"单侧受力过小 (L={fl:.0f}, R={fr:.0f} < 80 ADC)，请居中夹稳平直硬方块后重试")
                    rel_l, rel_r = compute_balance_gains(fl, fr)
                    cur_l, cur_r = _v13.GAINS
                    new_l = round(float(np.clip(cur_l * rel_l, 0.5, 2.0)), 4)
                    new_r = round(float(np.clip(cur_r * rel_r, 0.5, 2.0)), 4)
                    new_l_raw, new_r_raw = compute_balance_gains(fl / max(cur_l, 0.1), fr / max(cur_r, 0.1))
                    gb_data = {
                        **stats,
                        "old_gains": [round(cur_l, 4), round(cur_r, 4)],
                        "left_gain": new_l_raw if not ctx.bridge.mock_sensors else new_l,
                        "right_gain": new_r_raw if not ctx.bridge.mock_sensors else new_r,
                        "warn_light": bool(min(fl, fr) < 300.0),
                    }
                    with ctx._tactile_calib_lock:
                        ctx._tactile_calib_session["gain_balance_data"] = gb_data
                        ctx._tactile_calib_session["last_message"] = (
                            f"已采得等力配平数据（L={fl:.0f}, R={fr:.0f}）。推荐增益 L={gb_data['left_gain']:.4f} / R={gb_data['right_gain']:.4f}，"
                            "请松开夹爪归零后点击「保存配平增益并生效」。"
                        )
                        ctx._tactile_calib_session["updated_at"] = time.time()
                    msg = ctx._tactile_calib_session["last_message"]
                elif sub == "apply_gain_balance":
                    with ctx._tactile_calib_lock:
                        gb_data = dict(ctx._tactile_calib_session.get("gain_balance_data") or {})
                    if not gb_data:
                        raise ValueError("请先采集硬方块等力配平数据")
                    active_p = activate_gain_balance(ctx, float(gb_data["left_gain"]), float(gb_data["right_gain"]))
                    with ctx._tactile_calib_lock:
                        st = ctx._tactile_calib_session
                        st.setdefault("steps_status", {})["4"] = "ok"
                        st["calib_path"] = active_p
                        st["step"] = 5
                        st["last_message"] = f"左右指增益配平已热生效：L={gb_data['left_gain']:.4f} / R={gb_data['right_gain']:.4f}"
                        st["updated_at"] = time.time()
                    msg = ctx._tactile_calib_session["last_message"]
                elif sub == "capture_anchor":
                    anchor = str(body.get("anchor") or "").strip().lower()
                    if anchor not in ("soft", "medium", "hard"):
                        raise ValueError("锚点必须为 soft / medium / hard")
                    stats = collect_tactile_window(ctx.bridge, duration_s=1.2)
                    if float(stats["f_total_median"] or 0.0) < 60.0:
                        raise ValueError(f"当前总压力过小 ({stats['f_total_median']:.0f} ADC < 60)，请确认已稳稳夹住物体")
                    warn_ecc = abs(float(stats["balance_median"] or 0.0)) > 0.75
                    label_map = {"soft": "软物(L2)", "medium": "日常物(L4)", "hard": "重物(L6)"}
                    with ctx._tactile_calib_lock:
                        anchors = dict(ctx._tactile_calib_session.get("anchors_data") or {})
                        anchors[anchor] = stats
                        ctx._tactile_calib_session["anchors_data"] = anchors
                        if all(k in anchors for k in ("soft", "medium", "hard")):
                            s_a, m_a, h_a = anchors["soft"], anchors["medium"], anchors["hard"]
                            preview = interpolate_six_level_targets(
                                float(s_a["f_total_median"]),
                                float(m_a["f_total_median"]),
                                float(h_a["f_total_median"]),
                                fragile_peak=max(float(s_a["peak_p95"]) * 1.35, 110.0),
                                standard_peak=max(float(m_a["peak_p95"]) * 1.35, 500.0),
                                firm_peak=max(float(h_a["peak_p95"]) * 1.35, 950.0),
                            )
                            ctx._tactile_calib_session["six_levels_preview"] = preview
                        ctx._tactile_calib_session["last_message"] = (
                            f"已记录{label_map[anchor]}: 总力={stats['f_total_median']:.0f} ADC, peak_p95={stats['peak_p95']:.0f}"
                            + ("（⚠️ 受力偏心，建议居中重测）" if warn_ecc else "")
                        )
                        ctx._tactile_calib_session["updated_at"] = time.time()
                    msg = ctx._tactile_calib_session["last_message"]
                elif sub == "apply_anchors":
                    with ctx._tactile_calib_lock:
                        anchors = dict(ctx._tactile_calib_session.get("anchors_data") or {})
                        preview = ctx._tactile_calib_session.get("six_levels_preview")
                    if not preview or not all(k in anchors for k in ("soft", "medium", "hard")):
                        raise ValueError("请先依次采集「软物 / 日常物 / 重物」全部 3 个锚点")
                    active_p = activate_six_levels(ctx, preview)
                    with ctx._tactile_calib_lock:
                        st = ctx._tactile_calib_session
                        st.setdefault("steps_status", {})["5"] = "ok"
                        st["calib_path"] = active_p
                        st["step"] = 6
                        st["last_message"] = "3 锚点插值生成的 L1–L6 力控表已保存并热生效。"
                        st["updated_at"] = time.time()
                    msg = ctx._tactile_calib_session["last_message"]
                elif sub == "capture_force_point":
                    grams = float(body.get("grams", 0.0))
                    if not np.isfinite(grams) or grams <= 0.0 or grams > 5000.0:
                        raise ValueError("请输入有效克数 (1..5000 g)")
                    stats = collect_tactile_window(ctx.bridge, duration_s=1.0)
                    adc = max(float(stats["f_left_median"] or 0.0), float(stats["f_right_median"] or 0.0))
                    if adc < 20.0:
                        raise ValueError(f"当前按压读数过小 ({adc:.0f} ADC)，请将 {grams:.0f}g 砝码稳稳压在左指感应区中央")
                    fn = round((grams / 1000.0) * 9.80665, 3)
                    with ctx._tactile_calib_lock:
                        pts = list(ctx._tactile_calib_session.get("force_points") or [])
                        pts.append({"grams": round(grams, 1), "adc": round(adc, 1), "newtons": fn})
                        pts.sort(key=lambda x: x["adc"])
                        ctx._tactile_calib_session["force_points"] = pts
                        ctx._tactile_calib_session["last_message"] = f"已记录标定点：{grams:.0f}g ({fn:.2f}N) ↔ {adc:.0f} ADC（共 {len(pts)} 点）"
                        ctx._tactile_calib_session["updated_at"] = time.time()
                    msg = ctx._tactile_calib_session["last_message"]
                elif sub == "remove_force_point":
                    idx = int(body.get("index", -1))
                    with ctx._tactile_calib_lock:
                        pts = list(ctx._tactile_calib_session.get("force_points") or [])
                        if 0 <= idx < len(pts):
                            pts.pop(idx)
                        ctx._tactile_calib_session["force_points"] = pts
                        ctx._tactile_calib_session["updated_at"] = time.time()
                    msg = "已移除该标定点。"
                elif sub == "clear_force_points":
                    with ctx._tactile_calib_lock:
                        ctx._tactile_calib_session["force_points"] = []
                        ctx._tactile_calib_session["updated_at"] = time.time()
                    msg = "已清空力曲线标定点。"
                elif sub == "apply_force_curve":
                    with ctx._tactile_calib_lock:
                        pts = list(ctx._tactile_calib_session.get("force_points") or [])
                    if len(pts) < 2:
                        raise ValueError("请至少采集 2 个不同重量的标定点后再拟合曲线")
                    pairs = [[0.0, 0.0]] + [[float(p["adc"]), float(p["newtons"])] for p in pts]
                    active_p = activate_force_curve(ctx, {"points": pairs})
                    with ctx._tactile_calib_lock:
                        st = ctx._tactile_calib_session
                        st.setdefault("steps_status", {})["6"] = "ok"
                        st["calib_path"] = active_p
                        st["step"] = 7
                        st["last_message"] = f"ADC↔N 力曲线已拟合（{len(pts)} 点）并热生效：{active_p}"
                        st["updated_at"] = time.time()
                    msg = ctx._tactile_calib_session["last_message"]
                elif sub == "slip_lock_ref":
                    stats = collect_tactile_window(ctx.bridge, duration_s=0.6, min_frames=3)
                    ref_f = float(stats["f_total_median"] or 0.0)
                    if ref_f < 120.0:
                        raise ValueError(f"当前夹持参考力偏小 ({ref_f:.0f} ADC < 120)，请先双指夹稳物体再锁定参考")
                    f_now = ctx.bridge.read_tactile()
                    ref = {
                        "total_force": ref_f,
                        "cop_l": stats["cop_l_left"],
                        "cop_r": stats["cop_l_right"],
                        "cow_l": float(f_now.cop_left_rc[0]) if (f_now and float(f_now.left_force_adc) >= 40.0) else None,
                        "cow_r": float(f_now.cop_right_rc[0]) if (f_now and float(f_now.right_force_adc) >= 40.0) else None,
                    }
                    ctx._tactile_slip_monitor_state = {
                        "active": True,
                        "ref": ref,
                        "max_cop_l": 0.0,
                        "max_cop_w": 0.0,
                        "max_drop_ratio": 0.0,
                        "triggered": False,
                        "first_reason": "",
                    }
                    with ctx._tactile_calib_lock:
                        ctx._tactile_calib_session["slip_live"] = {
                            "active": True,
                            "ref_force": round(ref_f, 1),
                            "cur_force": round(ref_f, 1),
                            "max_cop_l": 0.0,
                            "max_cop_w": 0.0,
                            "max_drop_ratio": 0.0,
                            "triggered": False,
                            "first_reason": "",
                        }
                        ctx._tactile_calib_session["last_message"] = "已锁定滑移参考！请慢慢将物体向下拽 3-5 mm（可轻拧），观察实时滑移指示。"
                        ctx._tactile_calib_session["updated_at"] = time.time()
                    msg = ctx._tactile_calib_session["last_message"]
                elif sub == "slip_finish":
                    mon = getattr(ctx, "_tactile_slip_monitor_state", None)
                    ctx._tactile_slip_monitor_state = None
                    if not mon:
                        raise ValueError("请先点击「① 夹稳并锁定参考」并拉动测试物体")
                    # Derive safe recommended thresholds slightly below peak observed slip
                    rec_l = float(np.clip(mon["max_cop_l"] * 0.72 if mon["max_cop_l"] >= 0.25 else _v13.SLIP_THRESHOLDS["cop_shift"], 0.22, 0.90))
                    rec_w = float(np.clip(mon["max_cop_w"] * 0.72 if mon["max_cop_w"] >= 0.25 else _v13.SLIP_THRESHOLDS["cop_width_shift"], 0.25, 0.95))
                    rec_drop = float(np.clip(mon["max_drop_ratio"] * 0.80 if mon["max_drop_ratio"] >= 0.14 else _v13.SLIP_THRESHOLDS["force_drop_ratio"], 0.15, 0.40))
                    active_p = activate_slip_thresholds(
                        ctx,
                        cop_shift=rec_l,
                        cop_width_shift=rec_w,
                        force_drop_ratio=rec_drop,
                    )
                    with ctx._tactile_calib_lock:
                        st = ctx._tactile_calib_session
                        st["slip_live"] = None
                        st["slip_result"] = {
                            "max_cop_l": round(float(mon["max_cop_l"]), 2),
                            "max_cop_w": round(float(mon["max_cop_w"]), 2),
                            "max_drop_ratio": round(float(mon["max_drop_ratio"]), 3),
                            "triggered": bool(mon["triggered"]),
                            "first_reason": str(mon["first_reason"]),
                            "saved_cop_shift": round(rec_l, 3),
                            "saved_cop_width_shift": round(rec_w, 3),
                            "saved_force_drop_ratio": round(rec_drop, 3),
                        }
                        st.setdefault("steps_status", {})["7"] = "ok"
                        st["calib_path"] = active_p
                        st["active"] = False
                        st["last_message"] = (
                            f"2D 滑移阈值已保存并热生效：CoP_L={rec_l:.2f}, CoP_W={rec_w:.2f}, 掉力={rec_drop*100:.0f}%"
                        )
                        st["updated_at"] = time.time()
                    msg = ctx._tactile_calib_session["last_message"]
                else:
                    raise HTTPException(status_code=400, detail=f"未知子操作: {sub}")
            except HTTPException:
                raise
            except (ValueError, RuntimeError, OSError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {
                "ok": True,
                "tactile_calib_session": ctx.get_tactile_calib_session(),
                "agent_message": msg,
            }
        if action == "step":
            step = int(body.get("step", 1))
            msg = ""
            if not 1 <= step <= 7 or step != ctx.get_tactile_calib_session().get("step"):
                raise HTTPException(409, "请按顺序执行标定")
            if step <= 3:
                result = api_calib_tactile(("tare", "left", "right")[step - 1],
                    prepare_open=step==1 and body.get("prepare_open") is True)
                msg = (
                    "空载基线已采集。只轻按左指尖并保持，点击第 2 步核验。",
                    "请松开左指，只轻按右指尖并保持，点击第 3 步核验。",
                    "双指核验通过，核心标定已解锁！可继续步骤 4-7 进阶优化（也可直接跳过）。",
                )[step - 1]
                if result.get("data_source") == "sim_tactile":
                    msg = "模拟归零完成，不写入真机标定"
                elif step == 3:
                    with ctx._tactile_calib_lock:
                        ctx._tactile_calib_session["required_done"] = True
            elif step == 6:
                if not ctx.get_tactile_calib_session().get("required_done"):
                    raise HTTPException(409, "请先完成双指核验")
                try:
                    active_p = activate_force_curve(ctx, body.get("force_calibration"))
                    msg = f"双指合力曲线已生效 {active_p}"
                except (ValueError, RuntimeError, OSError) as exc:
                    raise HTTPException(400, str(exc)) from exc
            else:
                raise HTTPException(409, "请使用本步骤卡片内的交互采集按钮完成")
            with ctx._tactile_calib_lock:
                st = ctx._tactile_calib_session
                st.setdefault("steps_status", {})[str(step)] = "ok"
                if step == 1 and result.get("next_step") == "done":
                    st["active"] = False
                if step == 6:
                    st["calib_path"] = active_p
                st["step"] = min(7, step + 1)
                st["last_message"] = msg
                st["updated_at"] = time.time()
            return {
                "ok": True,
                "tactile_calib_session": ctx.get_tactile_calib_session(),
                "agent_message": msg,
            }
        if action == "save":
            if not ctx.get_tactile_calib_session().get("required_done"):
                raise HTTPException(409, "未完成真机双指核验，无法保存")
            active_p = _v13.ACTIVE_CALIB_PATH
            return {
                "ok": True,
                "calib_path": active_p,
                "tactile_calib_session": ctx.get_tactile_calib_session(),
                "agent_message": f"双指核验已完成，当前生效的标定为 {active_p}",
            }
        raise HTTPException(status_code=400, detail=f"未知标定向导操作: {action}")

    @app.get("/api/vlm/status")
    def api_vlm_status() -> dict[str, Any]:
        from rebot_core.vlm_service import VLMService

        if not hasattr(ctx, "_vlm_service"):
            ctx._vlm_service = VLMService()
        return {"ok": True, **ctx._vlm_service.status_dict()}

    @app.post("/api/vlm/start")
    def api_vlm_start() -> dict[str, Any]:
        from rebot_core.vlm_service import VLMService

        if not hasattr(ctx, "_vlm_service"):
            ctx._vlm_service = VLMService()
        res = ctx._vlm_service.start_local_qwen3_vl()
        return {**res, "agent_message": "正在启动本地 Qwen3-VL 服务，就绪后分拣将自动切换至 VLM Set-of-Mark 推理。"}

    @app.post("/api/vlm/stop")
    def api_vlm_stop() -> dict[str, Any]:
        from rebot_core.vlm_service import VLMService

        if not hasattr(ctx, "_vlm_service"):
            ctx._vlm_service = VLMService()
        return ctx._vlm_service.stop_local_qwen3_vl()

    @app.post("/api/calibration/mit_autotune/run")
    def api_mit_autotune_run(req: MitAutotuneRunRequest) -> dict[str, Any]:
        try:
            return ctx.run_mit_autotune_check(style=req.style, backend=req.backend, step_deg=req.step_deg)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/calibration/mit_autotune/apply")
    def api_mit_autotune_apply() -> dict[str, Any]:
        try:
            return ctx.apply_mit_autotune_gains()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/calibration/mit_autotune/rollback")
    def api_mit_autotune_rollback() -> dict[str, Any]:
        try:
            return ctx.rollback_mit_autotune_gains()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/sorting/session")
    def api_sorting_session() -> dict[str, Any]:
        return {"ok": True, "sorting_session": ctx.get_sorting_session_state()}

    @app.post("/api/sorting/zones")
    def api_sorting_zone_upsert(zone: dict[str, Any] = Body(...)) -> dict[str, Any]:
        ctx.sorting_config_store.upsert_zone(zone)
        return {"ok": True, "sorting_session": ctx.get_sorting_session_state()}

    @app.delete("/api/sorting/zones/{zone_id}")
    def api_sorting_zone_delete(zone_id: str) -> dict[str, Any]:
        ctx.sorting_config_store.delete_zone(zone_id)
        return {"ok": True, "sorting_session": ctx.get_sorting_session_state()}

    @app.post("/api/sorting/rules")
    def api_sorting_rules(req: SortingRulesRequest) -> dict[str, Any]:
        parsed: list[dict[str, Any]] = []
        if req.instruction:
            parsed = ctx.sorting_config_store.parse_nl_rules(req.instruction)
            if parsed:
                ctx.sorting_config_store.set_rules(parsed, rule_mode="custom")
        if req.rules is not None:
            ctx.sorting_config_store.set_rules(req.rules, rule_mode=req.rule_mode)
        elif req.rule_mode is not None and not parsed:
            ctx.sorting_config_store.update_settings({"rule_mode": req.rule_mode})
        return {"ok": True, "parsed_rules": parsed, "sorting_session": ctx.get_sorting_session_state()}

    @app.post("/api/sorting/plan")
    def api_sorting_plan(req: SortingPlanRequest | None = Body(default=None)) -> dict[str, Any]:
        r = req or SortingPlanRequest()
        return ctx.sorting_plan_now(rescan=r.rescan, rule_mode=r.rule_mode, instruction=r.instruction)

    @app.post("/api/sorting/execute")
    def api_sorting_execute(req: SortingExecuteRequest | None = Body(default=None)) -> dict[str, Any]:
        r = req or SortingExecuteRequest()
        try:
            return ctx.sorting_execute_now(
                execution_mode=r.execution_mode,
                max_retries_per_item=r.max_retries_per_item,
                rescan_each_cycle=r.rescan_each_cycle,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/sorting/cancel")
    def api_sorting_cancel() -> dict[str, Any]:
        snap = ctx.engine.cancel()
        ctx.world_watcher.deactivate(clear_belief=True)
        with ctx._sorting_lock:
            ctx._sorting_session_state["status"] = "cancelled"
            ctx._sorting_session_state["updated_at"] = time.time()
        return {"ok": True, "sorting_session": ctx.get_sorting_session_state(), "graph_state": snap}

    @app.get("/api/dynamic-grasp/status")
    def dynamic_status():
        from rebot_core.field_release import field_ready
        return {"ok": True, "tracking": ctx.eskf_session.status_dict(),
                "config": DynamicSettings(**ctx.skill_config_store.snapshot()["dynamic_grasp"]).model_dump(),
                "field_ready": field_ready(ctx.profile,"dynamic")}

    @app.post("/api/dynamic-grasp/config")
    def dynamic_config(req: DynamicSettings):
        if ctx.eskf_session._executing:
            raise HTTPException(409,"执行中不可修改配置")
        return {"ok": True, "config": ctx.skill_config_store.save_task_settings("dynamic_grasp",req.model_dump(mode="json"))}

    @app.post("/api/dynamic-grasp/track")
    def dynamic_track():
        from rebot_grasp_plugins.dynamic_pick import configured
        try:
            ctx.world_watcher.deactivate(clear_belief=True)
            opts = configured(ctx.skill_config_store)
            return {"ok":True, "tracking":ctx.eskf_session.start(dict(opts.model_dump(),dynamic=True,
                    target_query=opts.target,cam_id="wrist_rgbd",hz=30))}
        except (ValueError,RuntimeError) as exc:
            raise HTTPException(409,str(exc)) from exc

    @app.post("/api/dynamic-grasp/preflight")
    def dynamic_preview():
        from rebot_grasp_plugins.dynamic_pick import preview
        if ctx.eskf_session._executing:
            raise HTTPException(409,"执行中不可切换预演")
        try:
            return preview(ctx.eskf_session)
        except (ValueError,RuntimeError) as exc:
            raise HTTPException(409,str(exc)) from exc

    @app.post("/api/dynamic-grasp/replan")
    def dynamic_replan():
        sess = ctx.eskf_session
        with sess._frame_lock:
            if not sess._dynamic or sess._executing or not sess._scene:
                raise HTTPException(409,"请在动态追踪待机时请求重新规划")
            sess._scene.grasp.request_replan()
            sess._scene.plan_path = None
            sess._scene.paths.reset()
        return {"ok":True}

    @app.post("/api/dynamic-grasp/stop")
    def dynamic_stop():
        return {"ok":True,"tracking":ctx.eskf_session.stop()}

    @app.get("/api/tracking/eskf/status")
    def api_eskf_status() -> dict[str, Any]:
        return {"ok": True, "eskf_tracking": ctx.get_eskf_tracking_state()}

    @app.get("/api/tracking/eskf/candidates")
    def api_eskf_candidates(
        request: Request,
        cam_id: str = "wrist_rgbd",
        target_label: str = "",
        conf: float = 0.22,
    ) -> dict[str, Any]:
        """Run a single lightweight YOLOE-seg + depth check WITHOUT mutating belief/WorldWatcher."""
        import base64

        import cv2
        import numpy as np

        pt: PhaseTimer | None = getattr(request.state, "phase_timer", None)
        t_cam0 = time.perf_counter()
        frm = ctx.bridge.read_camera(cam_id, max_age_s=0.6)
        if pt is not None:
            pt.mark("camera_read_ms", (time.perf_counter() - t_cam0) * 1000.0)
        if frm is None:
            raise HTTPException(status_code=409, detail="未读取到新鲜 RGB-D 画面，请检查相机连接")
        rgb, depth, meta = frm
        h, w = rgb.shape[:2]
        labels_raw = target_label.strip()
        zh_map = {
            "玩具": "toy",
            "盒子": "box",
            "收纳盒": "bin",
            "瓶子": "bottle",
            "水瓶": "bottle",
            "杯子": "cup",
            "积木": "block",
            "碗": "bowl",
            "托盘": "tray",
            "苹果": "apple",
            "橘子": "orange",
            "球": "ball",
            "鼠标": "mouse",
            "手机": "phone",
            "遥控器": "remote",
        }
        mapped = zh_map.get(labels_raw, labels_raw).lower() if labels_raw else ""
        query_labels = (
            [mapped]
            if mapped
            else [
                "toy", "block", "bottle", "cup", "mug", "can", "box", "ball",
                "apple", "orange", "banana", "mouse", "remote", "phone", "tool", "object",
            ]
        )
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        dets: list[dict[str, Any]] = []
        det_error = ""
        t_inf0 = time.perf_counter()
        try:
            from rebot_perception_plugins.yoloe_detector import get_yoloe_detector

            dets = get_yoloe_detector().predict(
                bgr, query_labels, float(max(0.12, min(0.85, conf))), input_is_rgb=False
            )
        except Exception as exc:
            det_error = str(exc)
        if pt is not None:
            pt.mark("yoloe_infer_ms", (time.perf_counter() - t_inf0) * 1000.0)

        fx = float(getattr(meta, "fx", 0.0) or 0.0)
        fy = float(getattr(meta, "fy", 0.0) or 0.0)
        cx = float(getattr(meta, "cx", 0.0) or 0.0)
        cy = float(getattr(meta, "cy", 0.0) or 0.0)
        T_valid = False
        T_cb = np.eye(4, dtype=np.float64)
        try:
            T_raw = np.asarray(meta.t_cam2base_flat16, dtype=np.float64).reshape(4, 4)
            if (
                np.isfinite(T_raw).all()
                and fx > 0.0
                and fy > 0.0
                and not np.allclose(T_raw, np.eye(4))
            ):
                T_cb = T_raw
                T_valid = True
        except Exception:
            T_valid = False

        sh = ctx.profile.primary_robot().safety_shield
        ws_lo = np.asarray(sh.workspace_min_m, dtype=np.float64)
        ws_hi = np.asarray(sh.workspace_max_m, dtype=np.float64)
        # Match read-only expanded lateral margin (+0.18 m)
        ws_lo_ro = np.array([ws_lo[0] - 0.18, ws_lo[1] - 0.18, min(ws_lo[2], sh.table_z_m - 0.015)])
        ws_hi_ro = np.array([ws_hi[0] + 0.18, ws_hi[1] + 0.18, ws_hi[2]])

        vis = bgr.copy()
        candidates: list[dict[str, Any]] = []
        for idx, d in enumerate(dets[:12]):
            m_bool = np.asarray(d["mask"]).astype(bool)
            ys, xs = np.nonzero(m_bool)
            if ys.size < 40:
                continue
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            cu = float(xs.mean()) / float(max(1, w))
            cv_f = float(ys.mean()) / float(max(1, h))
            depth_valid = False
            distance_m: float | None = None
            pos_base_m: list[float] | None = None
            in_ws = False
            size_cm: list[float] | None = None
            if depth is not None and depth.shape[:2] == (h, w):
                dm = depth[ys, xs].astype(np.float64)
                good = np.isfinite(dm) & (dm >= 0.08) & (dm <= 1.50)
                if np.count_nonzero(good) >= 16:
                    depth_valid = True
                    distance_m = round(float(np.median(dm[good])), 3)
                    if T_valid:
                        zg = dm[good]
                        xg = (xs[good].astype(np.float64) - cx) * zg / fx
                        yg = (ys[good].astype(np.float64) - cy) * zg / fy
                        pts_c = np.column_stack((xg, yg, zg))
                        pts_b = (pts_c @ T_cb[:3, :3].T) + T_cb[:3, 3]
                        med_b = np.median(pts_b, axis=0)
                        pos_base_m = [round(float(v), 3) for v in med_b.tolist()]
                        in_ws = bool(np.all((med_b >= ws_lo_ro) & (med_b <= ws_hi_ro)))
                        ext_b = np.percentile(pts_b, 95, axis=0) - np.percentile(pts_b, 5, axis=0)
                        size_cm = [round(float(max(0.0, v) * 100.0), 1) for v in ext_b.tolist()]
            cand = {
                "idx": idx,
                "label": str(d.get("label") or "object"),
                "confidence": round(float(d.get("confidence", 0.0)), 3),
                "bbox_xyxy": [x0, y0, x1, y1],
                "center_uv": [round(cu, 4), round(cv_f, 4)],
                "depth_valid": depth_valid,
                "distance_m": distance_m,
                "pos_base_m": pos_base_m,
                "in_workspace": in_ws,
                "size_cm": size_cm,
            }
            candidates.append(cand)
            color = (70, 230, 100) if (depth_valid and in_ws) else (0, 200, 255)
            cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
            tag = f"#{idx + 1} {cand['label']} {int(cand['confidence'] * 100)}%"
            cv2.putText(vis, tag, (x0, max(16, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        if vis.shape[1] > 560:
            th = max(1, int(round(vis.shape[0] * 560 / float(vis.shape[1]))))
            vis = cv2.resize(vis, (560, th), interpolation=cv2.INTER_AREA)
        ok_enc, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        preview_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok_enc else ""
        return {
            "ok": True,
            "candidates": candidates,
            "count": len(candidates),
            "preview_jpeg_b64": preview_b64,
            "detector_error": det_error,
        }

    @app.post("/api/tracking/eskf/start")
    def api_eskf_start(req: EskfConfigRequest | None = Body(default=None)) -> dict[str, Any]:
        try:
            ctx.world_watcher.deactivate(clear_belief=True)
            status = ctx.eskf_session.start((req or EskfConfigRequest()).tracking_options())
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"ok": True, "eskf_tracking": status}

    @app.post("/api/control/tcp_pivot/enter_drag")
    def api_tcp_pivot_enter_drag() -> dict[str, Any]:
        if ctx.engine.snapshot()["status"] in ("running", "paused"):
            raise HTTPException(status_code=409, detail="当前有任务图或标定任务正在运行，请先结束后再进入拖动引导")
        sf = ctx.bridge.get_safety_status()
        if sf.estop_latched or sf.m6_fault_latched:
            raise HTTPException(status_code=409, detail="急停或 M6 故障锁存，请先解除急停")
        if ctx.bridge.backend_name == "real" and not sf.motors_enabled:
            raise HTTPException(status_code=409, detail="实机 48V 电机未使能，请先使能电机")
        ctx.palm_v14.stop()
        ctx.twin_v15.close()
        ctx.teleop_hw.stop_stream()
        ctx.release_interactive_gravity_if_active("tcp_pivot_anchor_drag")
        ctx._sync_calibrated_gravity_to_rt()
        ctx.bridge.set_free_teach(True, holder="tcp_pivot_anchor_drag")
        return {
            "ok": True,
            "drag_active": True,
            "agent_message": "已开启重力补偿自由拖动：请将机械臂轻扶至目标环绕中心点，然后点击「锁定当前 TCP 并预检」。",
        }

    @app.post("/api/control/tcp_pivot/lock_anchor")
    def api_tcp_pivot_lock_anchor(body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        ctx.bridge.set_free_teach(False)
        st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
        q_rad = [round(float(x), 5) for x in st.q_act_rad[:6]]
        pos_m = [round(float(x), 4) for x in st.tcp_pos_m[:3]]
        offset_preset = str(body.get("tcp_offset_preset") or "soft_fingertip")
        from rebot_contracts.types import TCP_PIVOT_OFFSET_PRESETS
        off_xyz = TCP_PIVOT_OFFSET_PRESETS.get(offset_preset, {}).get("tcp_offset_xyz_m", (0.0286, 0.0, 0.0))
        ws_sh = ctx.profile.primary_robot().safety_shield
        r_xy = math.hypot(pos_m[0], pos_m[1]) + math.hypot(float(off_xyz[0]), float(off_xyz[1]))
        reachable_warn = ""
        if (
            pos_m[2] < max(0.06, float(ws_sh.workspace_min_m[2]) + 0.04)
            or pos_m[0] < float(ws_sh.workspace_min_m[0])
            or pos_m[1] < float(ws_sh.workspace_min_m[1])
            or pos_m[1] > float(ws_sh.workspace_max_m[1])
            or r_xy < 0.10
            or r_xy > float(ws_sh.workspace_max_radius_m) - 0.05
        ):
            reachable_warn = "当前锚点（含虚拟 TCP 偏置）靠近工作空间边缘，建议适当减小偏转角或向工作区中央微调。"
        msg = f"已锁定 TCP 锚点（XYZ={pos_m} m，偏置={offset_preset}）。" + (
            f"提示：{reachable_warn}" if reachable_warn else "可达性预检通过，可立即开始原地多姿态环绕。"
        )
        return {
            "ok": True,
            "anchor_q_rad": q_rad,
            "anchor_pos_m": pos_m,
            "tcp_offset_preset": offset_preset,
            "reachable_ok": not bool(reachable_warn),
            "warning": reachable_warn,
            "agent_message": msg,
        }

    @app.post("/api/perception/eskf/enter_drag")
    def api_eskf_enter_drag() -> dict[str, Any]:
        sf = ctx.bridge.get_safety_status()
        if sf.estop_latched or sf.m6_fault_latched:
            raise HTTPException(status_code=409, detail="急停或 M6 故障锁存，请先解除急停")
        if ctx.bridge.backend_name == "real" and not sf.motors_enabled:
            raise HTTPException(status_code=409, detail="实机 48V 电机未使能，请先使能电机")
        ctx.palm_v14.stop()
        ctx.twin_v15.close()
        ctx.teleop_hw.stop_stream()
        ctx.world_watcher.deactivate(clear_belief=True)
        ctx.release_interactive_gravity_if_active("eskf_aim_drag")
        ctx._sync_calibrated_gravity_to_rt()
        ctx.bridge.set_free_teach(True, holder="eskf_aim_drag")
        ctx.eskf_session.set_aim_state(drag_active=True, locked=False)
        return {
            "ok": True,
            "eskf_tracking": ctx.get_eskf_tracking_state(),
            "agent_message": "已开启自由拖动：请将腕部相机对准待追踪的动态目标，然后点击「锁定观测位」。",
        }

    @app.post("/api/perception/eskf/lock_aim")
    def api_eskf_lock_aim() -> dict[str, Any]:
        ctx.bridge.set_free_teach(False)
        st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
        q_rad = [round(float(x), 5) for x in st.q_act_rad[:6]]
        ctx.eskf_session.set_aim_state(drag_active=False, locked=True, q_rad=q_rad)
        return {
            "ok": True,
            "aim_pose_q": q_rad,
            "eskf_tracking": ctx.get_eskf_tracking_state(),
            "agent_message": "已锁定 6D 追踪观测位姿，请选择目标/后端并点击「开始 6D 追踪」。",
        }

    @app.get("/api/perception/foundationpose/status")
    def api_foundationpose_status() -> dict[str, Any]:
        return {"ok": True, **ctx.eskf_session.fp_client.status_dict()}

    @app.post("/api/perception/foundationpose/start")
    def api_foundationpose_start(body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        res = ctx.eskf_session.fp_client.start_server(
            mesh_path=str(body.get("mesh_path") or ""),
            port=int(body.get("port") or 5055),
        )
        return res

    @app.post("/api/perception/foundationpose/stop")
    def api_foundationpose_stop() -> dict[str, Any]:
        return ctx.eskf_session.fp_client.stop_server()

    @app.post("/api/perception/foundationpose/ensure_ready")
    def api_foundationpose_ensure_ready(body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        """Start FoundationPose :5055 if offline AND hot-reload selected mesh_path in one call."""
        mesh_path = str(body.get("mesh_path") or "").strip()
        port = int(body.get("port") or 5055)
        st = ctx.eskf_session.fp_client.status_dict()
        if not st.get("online"):
            start_res = ctx.eskf_session.fp_client.start_server(mesh_path=mesh_path, port=port, wait_s=25.0)
            if not start_res.get("ok"):
                return {**start_res, "ready": False}
            if start_res.get("starting") and not start_res.get("online"):
                lp = start_res.get("log_path") or ""
                return {
                    **start_res,
                    "ok": False,
                    "ready": False,
                    "error": f"FoundationPose :5055 启动超时（仍在加载权重），请稍后重试或查看日志 {lp}",
                }
            st = start_res
        reload_res = None
        if mesh_path:
            reload_res = ctx.eskf_session.fp_client.reload_mesh(mesh_path)
            if reload_res and reload_res.get("ok") is False:
                return {
                    "ok": False,
                    "ready": False,
                    "error": reload_res.get("error") or reload_res.get("reason") or "模型热加载失败",
                    "log_path": st.get("log_path", ""),
                    "reload": reload_res,
                    **st,
                }
        return {"ok": True, "ready": True, "reload": reload_res, **ctx.eskf_session.fp_client.status_dict()}

    def _mesh_scanner():
        if not hasattr(ctx, "_mesh_scanner_inst") or ctx._mesh_scanner_inst is None:
            from rebot_core.object_mesh_scanner import ObjectMeshScanner

            ctx._mesh_scanner_inst = ObjectMeshScanner()
        return ctx._mesh_scanner_inst

    @app.get("/api/perception/mesh_scan/status")
    def api_mesh_scan_status() -> dict[str, Any]:
        return {"ok": True, **_mesh_scanner().status_dict()}

    @app.post("/api/perception/mesh_scan/capture")
    def api_mesh_scan_capture(body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        ctx.world_watcher.deactivate(clear_belief=True)
        cam_id = str(body.get("cam_id") or "wrist_rgbd")
        frm = ctx.bridge.read_camera(cam_id, max_age_s=0.5)
        if frm is None:
            raise HTTPException(status_code=409, detail="未读取到有效 RGB-D 相机帧，请检查相机连接")
        rgb, depth, meta = frm
        raw_uv = body.get("target_uv")
        uv = (float(raw_uv[0]), float(raw_uv[1])) if isinstance(raw_uv, (list, tuple)) and len(raw_uv) == 2 else None
        table_z = float(ctx.profile.primary_robot().safety_shield.table_z_m)
        try:
            return _mesh_scanner().capture_frame(
                rgb,
                depth,
                meta,
                target_label=str(body.get("target_label") or ""),
                target_uv=uv,
                table_z_m=table_z,
                conf=float(body.get("conf") or 0.25),
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/perception/mesh_scan/clear")
    def api_mesh_scan_clear() -> dict[str, Any]:
        return _mesh_scanner().clear()

    @app.delete("/api/perception/mesh_scan/views/{view_id}")
    def api_mesh_scan_delete_view(view_id: int) -> dict[str, Any]:
        return _mesh_scanner().delete_view(view_id)

    @app.post("/api/perception/mesh_scan/import")
    def api_mesh_scan_import(body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        import base64

        name = str(body.get("name") or "").strip()
        filename = str(body.get("filename") or "").strip()
        source_path = str(body.get("source_path") or "").strip() or None
        unit = str(body.get("unit") or "auto").strip().lower()
        file_b64 = body.get("file_b64")
        file_bytes: bytes | None = None
        if isinstance(file_b64, str) and file_b64.strip():
            raw_b64 = file_b64.split(",", 1)[-1]
            if len(raw_b64) > 42_000_000:
                raise HTTPException(status_code=413, detail="网格文件过大（上限 30 MB）")
            try:
                file_bytes = base64.b64decode(raw_b64)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"文件 base64 解码失败: {exc}") from exc
            if len(file_bytes) > 30 * 1024 * 1024:
                raise HTTPException(status_code=413, detail="网格文件过大（上限 30 MB）")
        try:
            built = _mesh_scanner().import_mesh(
                name,
                filename or (source_path or "mesh.obj"),
                file_bytes=file_bytes,
                source_path=source_path,
                unit=unit,
            )
            reload_res = ctx.eskf_session.fp_client.reload_mesh(built["obj_path"], mesh_name=built["name"])
            return {**built, "foundationpose_reload": reload_res}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/perception/mesh_scan/primitive")
    def api_mesh_scan_primitive(body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        name = str(body.get("name") or "").strip()
        shape = str(body.get("shape") or "box").strip().lower()
        raw_col = body.get("color_rgb")
        col = (
            (float(raw_col[0]), float(raw_col[1]), float(raw_col[2]))
            if isinstance(raw_col, (list, tuple)) and len(raw_col) >= 3
            else (0.75, 0.75, 0.78)
        )
        try:
            built = _mesh_scanner().build_primitive(
                name,
                shape=shape,
                length_cm=float(body.get("length_cm") or 6.0),
                width_cm=float(body.get("width_cm") or 6.0),
                height_cm=float(body.get("height_cm") or 8.0),
                diameter_cm=float(body.get("diameter_cm") or 6.5),
                color_rgb=col,
            )
            reload_res = ctx.eskf_session.fp_client.reload_mesh(built["obj_path"], mesh_name=built["name"])
            return {**built, "foundationpose_reload": reload_res}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/tracking/eskf/reregister")
    def api_eskf_reregister() -> dict[str, Any]:
        return {"ok": True, "eskf_tracking": ctx.eskf_session.force_reregister()}

    @app.post("/api/perception/mesh_scan/preview_mask")
    def api_mesh_scan_preview_mask(body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        cam_id = str(body.get("cam_id") or "wrist_rgbd")
        frm = ctx.bridge.read_camera(cam_id, max_age_s=0.6)
        if frm is None:
            raise HTTPException(status_code=409, detail="未读取到有效 RGB-D 相机帧，请检查相机连接")
        rgb, depth, meta = frm
        raw_uv = body.get("target_uv")
        uv = (float(raw_uv[0]), float(raw_uv[1])) if isinstance(raw_uv, (list, tuple)) and len(raw_uv) == 2 else None
        table_z = float(ctx.profile.primary_robot().safety_shield.table_z_m)
        try:
            return _mesh_scanner().preview_mask(
                rgb,
                depth,
                meta,
                target_label=str(body.get("target_label") or ""),
                target_uv=uv,
                conf=float(body.get("conf") or 0.25),
                table_z_m=table_z,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/perception/mesh_scan/build")
    def api_mesh_scan_build(body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        ctx.world_watcher.deactivate(clear_belief=True)
        mode = str(body.get("mode") or "multiview")
        name = str(body.get("name") or body.get("target_label") or "scanned_object").strip()
        cam_id = str(body.get("cam_id") or "wrist_rgbd")
        raw_uv = body.get("target_uv")
        uv = (float(raw_uv[0]), float(raw_uv[1])) if isinstance(raw_uv, (list, tuple)) and len(raw_uv) == 2 else None
        table_z = float(ctx.profile.primary_robot().safety_shield.table_z_m)
        single_frm = None
        if mode == "single_fast":
            frm = ctx.bridge.read_camera(cam_id, max_age_s=0.5)
            if frm is not None:
                single_frm = frm
        try:
            built = _mesh_scanner().build_mesh(
                name,
                mode=mode,
                table_z_m=table_z,
                single_frame=single_frm,
                target_label=str(body.get("target_label") or ""),
                target_uv=uv,
                conf=float(body.get("conf") or 0.25),
            )
            reload_res = ctx.eskf_session.fp_client.reload_mesh(built["obj_path"], mesh_name=built["name"])
            return {**built, "foundationpose_reload": reload_res}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/workspace/panoramic_viewpoints/{vp_id}")
    def api_delete_panoramic_viewpoint(vp_id: str) -> dict[str, Any]:
        ctx.skill_config_store.remove_panoramic_viewpoint(vp_id)
        cnt = len(ctx.skill_config_store.snapshot().get("panoramic_viewpoints") or [])
        return {
            "ok": True,
            "skill_workspace": ctx.get_skill_workspace_state(),
            "agent_message": f"已删除全景视角（剩余 {cnt} 个）。",
        }

    @app.post("/api/workspace/panoramic_viewpoints/clear")
    def api_clear_panoramic_viewpoints() -> dict[str, Any]:
        ctx.skill_config_store.clear_panoramic_viewpoints()
        return {
            "ok": True,
            "skill_workspace": ctx.get_skill_workspace_state(),
            "agent_message": "已清空全部全景观测视角，可拖动新增或恢复预设。",
        }

    @app.post("/api/tracking/eskf/stop")
    def api_eskf_stop() -> dict[str, Any]:
        return {"ok": True, "eskf_tracking": ctx.eskf_session.stop()}

    @app.post("/api/tracking/eskf/display")
    def api_eskf_display(req: EskfDisplayRequest) -> dict[str, Any]:
        return {"ok": True, "eskf_tracking": ctx.eskf_session.configure_display(req.display_mode, req.layers)}

    @app.post("/api/tracking/eskf/config")
    def api_eskf_config(req: EskfConfigRequest) -> dict[str, Any]:
        return {"ok": True, "eskf_tracking": ctx.eskf_session.configure(req.tracking_options())}

    # ── MCAP Blackbox Recording & Replay ──────────────────────────────────
    @app.get("/api/mcap/list")
    def api_mcap_list() -> dict[str, Any]:
        return {
            "recording": ctx.recorder.is_recording,
            "active_file": ctx.recorder.active_path.name if ctx.recorder.active_path else "",
            "recordings": ctx.replayer.list_recordings(),
        }

    @app.post("/api/mcap/record/start")
    def api_mcap_start(tag: str = "studio") -> dict[str, Any]:
        path = ctx.recorder.start(tag=tag)
        return {"ok": True, "file_id": path.name, "path": str(path)}

    @app.post("/api/mcap/record/stop")
    def api_mcap_stop() -> dict[str, Any]:
        return {"ok": True, **ctx.recorder.stop()}

    @app.get("/api/mcap/{file_id}/timeline")
    def api_mcap_timeline(file_id: str) -> dict[str, Any]:
        try:
            return ctx.replayer.read_timeline(file_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/mcap/{file_id}/frame")
    def api_mcap_frame(file_id: str, t: float = 0.0) -> dict[str, Any]:
        try:
            return ctx.replayer.get_frame_at(file_id, t)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/mcap/{file_id}/download")
    def api_mcap_download(file_id: str) -> FileResponse:
        try:
            path = ctx.replayer._resolve_file(file_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return FileResponse(path, media_type="application/octet-stream", filename=path.name)

    @app.delete("/api/mcap/{file_id}")
    def api_mcap_delete(file_id: str) -> dict[str, Any]:
        active = ctx.recorder.active_path if ctx.recorder.is_recording else None
        try:
            return ctx.replayer.delete_recording(file_id, active_path=active)
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=f"该录像正在录制中，请先停止录制后再删除: {exc}")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/mcap/delete_batch")
    def api_mcap_delete_batch(body: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        active = ctx.recorder.active_path if ctx.recorder.is_recording else None
        raw_ids = body.get("file_ids")
        file_ids = [str(x) for x in raw_ids] if isinstance(raw_ids, list) else None
        delete_all = bool(body.get("all", False))
        return ctx.replayer.delete_recordings(file_ids, delete_all=delete_all, active_path=active)

    # ── Video Streams (MJPEG + Snapshots + WebRTC fallback endpoint) ──────
    async def palm_stream(cam_id, request):
        key = None
        start = time.monotonic()
        count = 0
        while ctx.palm_v14.is_active and not ctx.shutdown_event.is_set():
            if await request.is_disconnected():
                break
            meta = ctx.bridge.read_camera_meta(cam_id)
            if not meta or key == (cam_id, meta.monotonic_ns, meta.seq):
                await asyncio.sleep(.004)
                continue
            result = await asyncio.to_thread(ctx.video.palm_jpeg, cam_id)
            if result and key != result[0]:
                key, data = result
                yield b"--frame\r\nContent-Type: image/jpeg\r\nCache-Control: no-cache\r\n\r\n" + data + b"\r\n"
                count += 1
            now = time.monotonic()
            if now - start >= 1.:
                ctx.bridge.palm_preview_fps = round(count / (now - start), 1)
                ctx.bridge.palm_preview_at = now
                start, count = now, 0

    @app.get("/stream/palm_dedicated")
    async def stream_palm_dedicated(request: Request) -> StreamingResponse:
        """Dedicated independent MJPEG stream solely for ReBot Hub's Palm Tracking popup window."""
        async def gen() -> AsyncIterator[bytes]:
            last_seq = 0
            idle_sent = False
            while not ctx.shutdown_event.is_set():
                if await request.is_disconnected():
                    break
                if ctx.palm_v14.dedicated_window_active:
                    idle_sent = False
                    res = ctx.palm_v14.read_dedicated_preview_jpeg(last_seq=last_seq)
                    if res is not None:
                        last_seq, data = res
                        yield b"--frame\r\nContent-Type: image/jpeg\r\nCache-Control: no-cache\r\n\r\n" + data + b"\r\n"
                    else:
                        await asyncio.sleep(0.004)
                    continue
                if ctx.palm_v14.is_active:
                    idle_sent = False
                    async for packet in palm_stream(ctx.palm_v14._cam_id, request):
                        yield packet
                    continue
                if not idle_sent:
                    idle_sent = True
                    data = ctx.video.get_palm_dedicated_placeholder_jpeg()
                    if data:
                        yield b"--frame\r\nContent-Type: image/jpeg\r\nCache-Control: no-cache\r\n\r\n" + data + b"\r\n"
                await asyncio.sleep(0.25)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/stream/{name}")
    async def stream_mjpeg(name: str, request: Request) -> StreamingResponse:
        if name not in ("rgb", "depth", "tactile", "pointcloud"):
            raise HTTPException(status_code=404, detail=f"Unknown stream: {name}")

        async def gen() -> AsyncIterator[bytes]:
            previous = None
            while not ctx.shutdown_event.is_set():
                if await request.is_disconnected():
                    break
                if name == "rgb" and ctx.palm_v14.dedicated_window_active:
                    data = ctx.video.get_palm_dedicated_placeholder_jpeg()
                    if data:
                        yield b"--frame\r\nContent-Type: image/jpeg\r\nCache-Control: no-cache\r\n\r\n" + data + b"\r\n"
                    await asyncio.sleep(1.0)
                    continue
                if name == "rgb" and ctx.palm_v14.is_active:
                    async for packet in palm_stream(ctx.palm_v14._cam_id, request):
                        yield packet
                    continue
                if name == "rgb":
                    shared = await asyncio.to_thread(ctx.video.tracking_jpeg, "wrist_rgbd")
                    if shared:
                        key, data = shared
                        if key != previous:
                            previous = key
                            yield (
                                b"--frame\r\nContent-Type: image/jpeg\r\nCache-Control: no-cache\r\n\r\n"
                                + data
                                + b"\r\n"
                            )
                        else:
                            await asyncio.sleep(0.005)
                        continue
                if name == "rgb" and not ctx.video._is_calibration_running():
                    key, data = await asyncio.to_thread(ctx.video.camera_frame_jpeg, "wrist_rgbd")
                    if key != previous:
                        previous = key
                        sent = time.monotonic()
                        if data:
                            yield (
                                b"--frame\r\nContent-Type: image/jpeg\r\nCache-Control: no-cache\r\n\r\n"
                                + data
                                + b"\r\n"
                            )
                        await asyncio.sleep(max(0.0, STREAM_MIN_FRAME_S - (time.monotonic() - sent)))
                    else:
                        await asyncio.sleep(STREAM_POLL_S if key[2] is not None else 0.1)
                    continue
                data = await asyncio.to_thread(ctx.video.get_jpeg, name)
                if data:
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\nCache-Control: no-cache\r\n\r\n"
                        + data
                        + b"\r\n"
                    )
                if name == "pointcloud":
                    interval = 1.0 / 8.0
                else:
                    interval = 1.0 / 15.0
                await asyncio.sleep(interval)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/stream/camera/{cam_id}")
    async def stream_camera_mjpeg(
        cam_id: str,
        request: Request,
        overlay: str | None = Query(default=None),
    ) -> StreamingResponse:
        if not cam_id or "/" in cam_id or ".." in cam_id:
            raise HTTPException(status_code=400, detail="Invalid cam_id")
        force_he = overlay == "handeye"

        async def gen() -> AsyncIterator[bytes]:
            previous = None
            while not ctx.shutdown_event.is_set():
                if await request.is_disconnected():
                    break
                if ctx.palm_v14.dedicated_window_active and ctx.palm_v14._cam_id == cam_id and not force_he:
                    data = ctx.video.get_palm_dedicated_placeholder_jpeg()
                    if data:
                        yield (
                            b"--frame\r\nContent-Type: image/jpeg\r\nCache-Control: no-cache\r\n\r\n"
                            + data
                            + b"\r\n"
                        )
                    await asyncio.sleep(1.0)
                    continue
                if ctx.palm_v14.is_active and ctx.palm_v14._cam_id == cam_id and not force_he:
                    async for packet in palm_stream(cam_id, request):
                        yield packet
                    continue
                if not force_he:
                    shared = await asyncio.to_thread(ctx.video.tracking_jpeg, cam_id)
                    if shared:
                        key, data = shared
                        if key != previous:
                            previous = key
                            yield (
                                b"--frame\r\nContent-Type: image/jpeg\r\nCache-Control: no-cache\r\n\r\n"
                                + data
                                + b"\r\n"
                            )
                        else:
                            await asyncio.sleep(0.005)
                        continue
                calibrating = ctx.video._is_calibration_running()
                key, data = await asyncio.to_thread(
                    ctx.video.camera_frame_jpeg, cam_id, force_handeye_overlay=force_he
                )
                if key != previous:
                    previous = key
                    sent = time.monotonic()
                    if data:
                        yield (
                            b"--frame\r\nContent-Type: image/jpeg\r\nCache-Control: no-cache\r\n\r\n"
                            + data
                            + b"\r\n"
                        )
                    # Calibration keeps the previous 15 FPS budget to leave CPU for the solver.
                    budget = 1.0 / 15.0 if calibrating else STREAM_MIN_FRAME_S
                    await asyncio.sleep(max(0.0, budget - (time.monotonic() - sent)))
                else:
                    await asyncio.sleep(STREAM_POLL_S if key[2] is not None else 0.1)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/snapshot/camera/{cam_id}.jpg")
    def snapshot_camera_jpeg(cam_id: str, overlay: str | None = Query(default=None)) -> Response:
        if not cam_id or "/" in cam_id or ".." in cam_id:
            raise HTTPException(status_code=400, detail="Invalid cam_id")
        data = ctx.video.get_camera_jpeg(cam_id, force_handeye_overlay=(overlay == "handeye"))
        if not data:
            raise HTTPException(status_code=503, detail="Camera stream warming up")
        return Response(content=data, media_type="image/jpeg")

    @app.get("/snapshot/{name}.jpg")
    def snapshot_jpeg(name: str) -> Response:
        if name not in ("rgb", "depth", "tactile", "pointcloud"):
            raise HTTPException(status_code=404, detail=f"Unknown stream: {name}")
        data = ctx.video.get_jpeg(name)
        if not data:
            raise HTTPException(status_code=503, detail="Stream warming up")
        return Response(content=data, media_type="image/jpeg")

    @app.post("/api/pointcloud/view")
    def api_pointcloud_view(req: PointcloudViewRequest) -> dict[str, Any]:
        meta = ctx.video.set_pointcloud_view(**req.model_dump())
        ctx.video.render_once()
        return {"ok": True, "pointcloud_meta": meta}

    @app.post("/api/webrtc/offer")
    def api_webrtc_offer() -> JSONResponse:
        # Phase 2 mobile WebRTC media track signaling hook; Phase 1 serves MJPEG fallback gracefully
        return JSONResponse(
            status_code=200,
            content={"mode": "mjpeg_fallback", "streams": ["/stream/rgb", "/stream/depth", "/stream/tactile", "/stream/pointcloud"]},
        )

    # ── Phase 2: Dual-Source Voice Pipeline & Mobile Companion APIs ───────
    @app.get("/api/voice/status")
    def api_voice_status() -> dict[str, Any]:
        return ctx.voice.status().model_dump(mode="json")

    @app.post("/api/voice/toggle")
    def api_voice_toggle(req: VoiceToggleRequest) -> dict[str, Any]:
        if req.enabled is not None:
            ctx.voice.enabled = bool(req.enabled)
        if req.tts_enabled is not None:
            ctx.voice.tts.enabled = bool(req.tts_enabled)
        return {"ok": True, "voice": ctx.voice.status().model_dump(mode="json")}

    @app.post("/api/voice/utterance")
    def api_voice_utterance(req: VoiceUtteranceRequest) -> dict[str, Any]:
        res = ctx.voice.process_text_or_audio(
            text=req.text,
            audio_b64=req.audio_b64,
            sample_rate_hz=req.sample_rate_hz,
            source=req.source,
            execution_mode=req.execution_mode,
        )
        out = res.model_dump(mode="json")
        if res.agent_turn and res.agent_turn.get("approval_card"):
            ctx.companion.set_mirrored_card(res.agent_turn["approval_card"])
        return out

    @app.post("/api/voice/serial_frame")
    def api_voice_serial_frame(req: VoiceSerialFrameRequest) -> dict[str, Any]:
        raw = b""
        if req.hex_frame:
            try:
                raw = bytes.fromhex(req.hex_frame.replace(" ", ""))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid hex_frame: {exc}")
        elif req.ascii_line is not None:
            raw = req.ascii_line.encode("utf-8")
        res = ctx.voice.process_serial_bytes(raw, execution_mode=req.execution_mode)
        return res.model_dump(mode="json")

    @app.get("/api/voice/yahboom/config")
    def api_voice_yahboom_config() -> dict[str, Any]:
        yb = ctx.voice.yahboom_adapter
        return {
            "ok": True,
            "active_port": yb.active_port or yb.resolve_port() or "",
            "baudrate": yb.baudrate,
            "hardware": yb.cfg.get("hardware", {}),
            "command_map": {f"0x{k:02X}": v for k, v in yb.command_map.items()},
            "broadcast_map": yb.broadcast_map,
        }

    @app.post("/api/voice/yahboom/broadcast")
    def api_voice_yahboom_broadcast(req: YahboomBroadcastRequest) -> dict[str, Any]:
        try:
            return ctx.voice.send_yahboom_broadcast(req.broadcast)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.websocket("/ws/voice")
    async def ws_voice(ws: WebSocket) -> None:
        if ctx.auth_enforced:
            token = ws.query_params.get("token", "") or ws.headers.get("x-rebot-token", "")
            auth = ws.headers.get("authorization", "")
            if not token and auth.lower().startswith("bearer "):
                token = auth[7:].strip()
            if not token or not secrets.compare_digest(token, ctx.pairing_token):
                await ws.close(code=4401)
                return
        await ws.accept()
        try:
            while not ctx.shutdown_event.is_set():
                try:
                    msg = await asyncio.wait_for(ws.receive_json(), timeout=0.25)
                except asyncio.TimeoutError:
                    continue
                text = str(msg.get("text", ""))
                audio_b64 = msg.get("audio_b64")
                src_raw = str(msg.get("source", VoiceSource.MOBILE_MIC.value))
                try:
                    src = VoiceSource(src_raw)
                except ValueError:
                    src = VoiceSource.MOBILE_MIC
                default_mode = ExecutionMode.REAL_DRY_RUN if ctx.bridge.backend_name == "real" else ExecutionMode.SIM_RUN
                mode_raw = str(msg.get("execution_mode", default_mode.value))
                try:
                    mode = ExecutionMode(mode_raw)
                except ValueError:
                    mode = default_mode
                res = await asyncio.to_thread(
                    ctx.voice.process_text_or_audio,
                    text=text,
                    audio_b64=audio_b64,
                    sample_rate_hz=int(msg.get("sample_rate_hz", 16000)),
                    source=src,
                    execution_mode=mode,
                )
                if res.agent_turn and res.agent_turn.get("approval_card"):
                    ctx.companion.set_mirrored_card(res.agent_turn["approval_card"])
                await ws.send_json(res.model_dump(mode="json"))
        except WebSocketDisconnect:
            return
        except Exception as exc:
            log_hub_event(
                "gateway.ws",
                "ws_telemetry_error",
                level="WARNING",
                summary=f"ws_telemetry unexpected error: {type(exc).__name__}: {exc}",
                reason_code=f"ws_err_{type(exc).__name__}",
                exc=exc,
            )
            return

    @app.get("/api/mobile/status")
    def api_mobile_status() -> dict[str, Any]:
        return {
            "watchdog": ctx.mobile_watchdog.status_dict(),
            "companion": ctx.companion.snapshot(),
        }

    @app.post("/api/mobile/heartbeat")
    def api_mobile_heartbeat(req: MobileHeartbeatRequest) -> dict[str, Any]:
        status = ctx.mobile_watchdog.heartbeat(
            client_id=req.client_id,
            device_name=req.device_name,
            armed=req.armed,
            screen_locked=req.screen_locked,
            page_hidden=req.page_hidden,
            rtt_ms=req.rtt_ms,
            battery_pct=req.battery_pct,
        )
        return {"ok": True, "watchdog": status}

    @app.post("/api/mobile/companion/annotate")
    def api_mobile_annotate(req: CompanionAnnotateRequest) -> dict[str, Any]:
        entry = ctx.companion.add_annotation(
            outcome=req.outcome,
            note=req.note,
            tags=req.tags,
            source=req.source,
        )
        return {"ok": True, "annotation": entry, "companion": ctx.companion.snapshot()}

    @app.post("/api/mobile/companion/calib_sample")
    def api_mobile_calib_sample(req: CompanionCalibRequest) -> dict[str, Any]:
        return ctx.capture_handeye_sample(
            cam_id=req.cam_id,
            mode=req.mode,
            label=req.label,
            marker_size_m=req.marker_size_m,
            aruco_dict=req.aruco_dict,
        )

    @app.post("/api/mobile/teleop_6d")
    def api_mobile_teleop_6d(req: MobileTeleop6DRequest) -> dict[str, Any]:
        wd = ctx.mobile_watchdog.status_dict()
        sess = next((s for s in wd["sessions"] if s["client_id"] == req.client_id), None)
        if ctx.bridge.backend_name == "real":
            if not motion_approval.get() and req.execution_mode != ExecutionMode.REAL_DRY_RUN:
                raise HTTPException(409, "真机微调需本机逐次确认")
        elif not sess or not sess["armed"]:
            raise HTTPException(
                status_code=409,
                detail="Mobile deadman must be armed (200ms heartbeat active) before 6D relative pose teleop",
            )
        ctx.companion.set_teleop_6d_enabled(ctx.bridge.backend_name != "real")
        dx, dy, dz = [max(-0.025, min(0.025, float(v))) for v in (req.delta_xyz_m + [0, 0, 0])[:3]]
        dr, dp, dyaw = [max(-0.15, min(0.15, float(v))) for v in (req.delta_rpy_rad + [0, 0, 0])[:3]]
        # Prefer Pinocchio DLS Jacobian IK for true Cartesian 6D teleop delta; bounded fallback otherwise
        try:
            from rebot_grasp_plugins.ik_solver import ChainedPinocchioIK

            st_now = ctx.bridge.read_joint_state() or ctx.belief.joint_state
            q_now = np.asarray(st_now.q_act_rad[:6], dtype=np.float64)
            ik_mob = ChainedPinocchioIK(ctx.profile)
            _, _, J6 = ik_mob.dyn.fk_and_jacobian(q_now)
            twist = np.array([dx, dy, dz, dr, dp, dyaw], dtype=np.float64)
            lam2 = 0.06 * 0.06
            dq_vec = J6.T @ np.linalg.solve(J6 @ J6.T + lam2 * np.eye(6), twist)
            dq = [round(float(np.clip(v, -0.12, 0.12)), 4) for v in dq_vec.tolist()]
        except Exception as exc:
            if ctx.bridge.backend_name == "real":
                raise HTTPException(409, "6D 逆解不可用，未执行微调") from exc
            dq = [
                round(dy * 1.6, 4),
                round(dx * 1.4, 4),
                round(dz * 1.6, 4),
                round(dp * 0.6, 4),
                round(dyaw * 0.6, 4),
                round(dr * 0.6, 4),
            ]
        pctx = PluginExecutionContext(
            bridge=ctx.bridge,
            belief=ctx.belief,
            profile=ctx.profile,
            vram=ctx.vram,
            execution_mode=req.execution_mode,
        )
        res = ctx.registry.execute_plugin("teleop.delta_jog", pctx, {"delta_q_rad": dq, "max_speed_rad_s": 0.30})
        return {
            "ok": res.ok,
            "clamped_delta_xyz_m": [dx, dy, dz],
            "mapped_delta_q_rad": dq,
            "summary": res.summary,
        }

    # ── Phase 3: Version-Immune MLOps (D13), RL & Gauntlet (D18), Workers & Multi-Device Teleop ──
    @app.get("/api/mlops/summary")
    def api_mlops_summary() -> dict[str, Any]:
        return {
            "ok": True,
            **ctx.mlops.summary(),
            "vram": ctx.vram.status_dict(),
        }

    @app.post("/api/mlops/canonical/demo")
    def api_mlops_canonical_demo(req: CanonicalDemoRequest) -> dict[str, Any]:
        meta = ctx.mlops.store.synthesize_demo_episode(task=req.task_name, num_frames=req.num_steps)
        return {"ok": True, "episode": meta.model_dump(mode="json"), "summary": ctx.mlops.summary()}

    @app.post("/api/mlops/canonical/ingest")
    def api_mlops_canonical_ingest(req: CanonicalIngestRequest) -> dict[str, Any]:
        fid = str(req.file_id).strip()
        if not fid or ".." in Path(fid).parts or "/" in fid or "\\" in fid:
            raise HTTPException(status_code=400, detail=f"Invalid MCAP file_id: {req.file_id}")
        rec_root = ctx.recorder.output_dir.resolve()
        mcap_path = (rec_root / fid).resolve()
        if not mcap_path.is_relative_to(rec_root) or not mcap_path.is_file():
            raise HTTPException(status_code=404, detail=f"MCAP recording not found: {req.file_id}")
        meta = ctx.mlops.store.ingest_mcap(mcap_path, task=req.task_name)
        return {"ok": True, "episode": meta.model_dump(mode="json"), "summary": ctx.mlops.summary()}

    @app.post("/api/mlops/export")
    def api_mlops_export(req: LeRobotExportRequest) -> dict[str, Any]:
        try:
            ee = ctx.profile.primary_robot().end_effector
            rep = ctx.mlops.export_lerobot(
                version=req.version,
                tactile_mode=req.tactile_mode,
                episode_ids=req.episode_ids,
                demogen_factor=req.demogen_factor,
                dataset_name=req.dataset_name,
                gripper_closed_deg=float(ee.closed_deg),
                gripper_open_deg=float(ee.open_deg),
            )
            return {"ok": True, "report": rep.model_dump(mode="json"), "summary": ctx.mlops.summary()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/mlops/train/start")
    def api_mlops_train_start(req: BCTrainStartRequest) -> dict[str, Any]:
        job = ctx.mlops.start_bc_training(
            policy_arch=req.policy_arch,
            lerobot_version=req.lerobot_version,
            dataset_dir=req.dataset_dir,
            total_epochs=req.total_epochs,
            vram_mb=req.vram_mb,
            synchronous=req.synchronous,
        )
        return {"ok": True, "job": job.model_dump(mode="json"), "summary": ctx.mlops.summary()}

    @app.get("/api/rl/summary")
    def api_rl_summary() -> dict[str, Any]:
        return {
            "ok": True,
            **ctx.rl.summary(),
            "vram": ctx.vram.status_dict(),
        }

    @app.post("/api/rl/train/start")
    def api_rl_train_start(req: RLTrainStartRequest) -> dict[str, Any]:
        hil_markers = ctx.companion.snapshot().get("recent_annotations", []) if req.engine == RLEngineType.HIL_SERL_ONLINE else []
        job = ctx.rl.start_training(
            task_name=req.task_name,
            engine=req.engine,
            action_mode=req.action_mode,
            total_iterations=req.total_iterations,
            vram_mb=req.vram_mb,
            warmstart_bc_id=req.warmstart_bc_id,
            hil_markers=hil_markers,
            synchronous=req.synchronous,
        )
        return {"ok": True, "job": job.model_dump(mode="json"), "summary": ctx.rl.summary()}

    @app.post("/api/rl/gauntlet/run")
    def api_rl_gauntlet_run(req: RLGauntletRunRequest) -> dict[str, Any]:
        try:
            rep = ctx.rl.run_gauntlet(req.checkpoint_id, episodes_per_tier=req.episodes_per_tier)
            return {"ok": True, "report": rep.model_dump(mode="json"), "summary": ctx.rl.summary()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/rl/checkpoints/{ckpt_id}/register_plugin")
    def api_rl_register_plugin(ckpt_id: str, req: RLRegisterPluginRequest | None = None) -> dict[str, Any]:
        allow_uncert = bool(req.allow_uncertified) if req is not None else False
        try:
            res = register_checkpoint_as_policy_plugin(
                ctx.rl,
                ckpt_id,
                ctx.registry,
                plugins_dir=ctx.generated_plugins_dir,
                allow_uncertified=allow_uncert,
            )
            return {**res, "plugins_count": len(ctx.registry.list_manifests()), "summary": ctx.rl.summary()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.get("/api/workers/list")
    def api_workers_list() -> dict[str, Any]:
        return {"ok": True, **ctx.workers.summary()}

    @app.post("/api/workers/{worker_name}/provision")
    def api_workers_provision(worker_name: str, req: WorkerProvisionRequest | None = None) -> dict[str, Any]:
        dry = True if req is None else bool(req.dry_run)
        try:
            res = ctx.workers.provision_worker(worker_name, dry_run=dry)
            return {**res, "summary": ctx.workers.summary()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    # ── Stage B1: Kinesthetic FREE_TEACH Gravity Drag Teaching & 1:1 Replay ──
    @app.get("/api/teach/status")
    def api_teach_status() -> dict[str, Any]:
        return {"ok": True, "free_teach": ctx.teach.status_dict()}

    @app.post("/api/teach/start")
    def api_teach_start(req: TeachStartRequest) -> dict[str, Any]:
        try:
            st = ctx.teach.start(task=req.task_name, fps=req.fps)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"ok": True, "free_teach": st}

    @app.post("/api/teach/waypoint")
    def api_teach_waypoint(req: TeachWaypointRequest) -> dict[str, Any]:
        res = ctx.teach.mark_waypoint(label=req.label or "keyframe")
        return {**res, "free_teach": ctx.teach.status_dict()}

    @app.post("/api/teach/stop")
    def api_teach_stop() -> dict[str, Any]:
        try:
            res = ctx.teach.stop_and_save()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {**res, "mlops": ctx.mlops.summary()}

    @app.post("/api/teach/replay")
    def api_teach_replay(req: TeachReplayRequest) -> dict[str, Any]:
        try:
            res = ctx.teach.replay_episode(
                episode_id=req.episode_id,
                execution_mode=req.execution_mode,
                speed_scale=req.speed_scale,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return res

    # ── Interactive Kinesthetic Drag-Teaching Session & Named Path Store ──
    @app.post("/api/teach/session/open")
    def api_teach_session_open(req: TeachSessionOpenRequest | None = None) -> dict[str, Any]:
        body = req or TeachSessionOpenRequest()
        try:
            st = ctx.teach.open_session(fps=body.fps, enable_evdev=body.enable_evdev)
            ctx.agent.clear_teach_approval()
            ctx.agent._pending_duplicate_teach_name = ""
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"ok": True, "free_teach": st}

    @app.post("/api/teach/session/toggle")
    def api_teach_session_toggle(req: TeachHotkeyActionRequest | None = None) -> dict[str, Any]:
        body = req or TeachHotkeyActionRequest()
        try:
            return ctx.teach.toggle_drag_pause(source=body.source)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/teach/session/gripper")
    def api_teach_session_gripper(req: TeachHotkeyActionRequest | None = None) -> dict[str, Any]:
        body = req or TeachHotkeyActionRequest()
        try:
            return ctx.teach.toggle_gripper(source=body.source)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/teach/session/finish")
    def api_teach_session_finish(req: TeachHotkeyActionRequest | None = None) -> dict[str, Any]:
        body = req or TeachHotkeyActionRequest()
        try:
            return ctx.teach.finish_session(source=body.source)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/teach/session/save")
    def api_teach_session_save(req: TeachSavePathRequest) -> dict[str, Any]:
        try:
            res = ctx.teach.save_named_path(
                req.name,
                overwrite=req.overwrite,
                description=req.description,
            )
            return {**res, "mlops": ctx.mlops.summary()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/teach/session/discard")
    def api_teach_session_discard() -> dict[str, Any]:
        try:
            result = ctx.teach.discard_session()
            ctx.agent._pending_duplicate_teach_name = ""
            return result
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/teach/paths")
    def api_teach_paths_list() -> dict[str, Any]:
        return {
            "ok": True,
            "paths_dir": str(ctx.teach.path_store.root_dir),
            "paths": ctx.teach.list_named_paths(),
        }

    @app.post("/api/teach/approvals/{card_id}/cancel")
    def api_cancel_teach_approval(card_id: str) -> dict[str, Any]:
        return {"ok": ctx.agent.clear_teach_approval(card_id)}

    @app.post("/api/teach/paths/replay")
    def api_teach_paths_replay(req: TeachPathReplayRequest) -> dict[str, Any]:
        try:
            if req.execution_mode != ExecutionMode.REAL_DRY_RUN:
                if req.card_id:
                    return ctx.agent.run_teach_approval(
                        req.card_id, req.execution_mode, speed_scale=req.speed_scale, name=req.name,
                    )
                if ctx.bridge.backend_name == "real" and not req.revision:
                    raise HTTPException(status_code=409, detail="请先预检示教路径并确认版本")
                ctx.agent.clear_teach_approval()
            return ctx.teach.replay_named_path(
                req.name,
                expected_revision=req.revision,
                execution_mode=req.execution_mode,
                speed_scale=req.speed_scale,
                background=req.background,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/teach/paths/{name}/preview")
    def api_teach_path_preview(name: str, speed_scale: float = 1.0) -> dict[str, Any]:
        try:
            return ctx.teach.inspect_replay_plan(name, speed_scale=speed_scale)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/teach/paths/{name}")
    def api_teach_path_rename(name: str, req: TeachRenamePathRequest) -> dict[str, Any]:
        try:
            return ctx.teach.rename_named_path(
                name,
                req.new_name,
                overwrite=req.overwrite,
                description=req.description,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.delete("/api/teach/paths/{name}")
    def api_teach_path_delete(name: str) -> dict[str, Any]:
        try:
            return ctx.teach.delete_named_path(name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/teach/replay/toggle_pause")
    def api_teach_replay_toggle_pause(req: TeachHotkeyActionRequest | None = None) -> dict[str, Any]:
        body = req or TeachHotkeyActionRequest()
        return ctx.teach.toggle_replay_pause(source=body.source)

    @app.post("/api/teach/replay/stop")
    def api_teach_replay_stop(req: TeachHotkeyActionRequest | None = None) -> dict[str, Any]:
        body = req or TeachHotkeyActionRequest()
        return ctx.teach.stop_replay(source=body.source)

    # ── Stage B2: Multi-Device Teleop + Live Physical Hardware Drivers ──
    @app.get("/api/teleop/devices")
    def api_teleop_devices() -> dict[str, Any]:
        return {"ok": True, "devices": ctx.teleop_devices.list_devices(), "hardware": ctx.teleop_hw.probe_hardware()}

    @app.get("/api/teleop/hardware")
    def api_teleop_hardware() -> dict[str, Any]:
        return {"ok": True, "hardware": ctx.teleop_hw.probe_hardware()}

    @app.post("/api/teleop/stream/start")
    def api_teleop_stream_start(req: TeleopStreamStartRequest) -> dict[str, Any]:
        if ctx.bridge.backend_name == "real":
            sf = ctx.bridge.get_safety_status()
            if sf.estop_latched or sf.m6_fault_latched or not sf.motors_enabled:
                err = "estop_or_m6_latched" if (sf.estop_latched or sf.m6_fault_latched) else "real_motors_disabled"
                return {
                    "ok": False,
                    "streaming": False,
                    "error": err,
                    "summary": "实机电机未使能或急停锁存中，无法启动实时遥操流",
                    "hardware": ctx.teleop_hw.probe_hardware(),
                }
        try:
            res = ctx.teleop_hw.start_stream(req.device_id, serial_port=req.serial_port, cam_id=req.cam_id)
            return {**res, "hardware": ctx.teleop_hw.probe_hardware()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/teleop/stream/stop")
    def api_teleop_stream_stop() -> dict[str, Any]:
        ctx.teleop_hw.stop_stream()
        return {"ok": True, "hardware": ctx.teleop_hw.probe_hardware()}

    @app.post("/api/teleop/arm")
    def api_teleop_arm(req: TeleopArmRequest) -> dict[str, Any]:
        if not req.arm:
            ctx.teleop_hw.stop_stream()
        elif ctx.bridge.backend_name == "real":
            sf = ctx.bridge.get_safety_status()
            if sf.estop_latched or sf.m6_fault_latched or not sf.motors_enabled:
                err = "estop_or_m6_latched" if (sf.estop_latched or sf.m6_fault_latched) else "real_motors_disabled"
                return {
                    "ok": False,
                    "armed": False,
                    "error": err,
                    "summary": "实机电机未使能或急停锁存中，拒绝武装遥操设备",
                    "devices": ctx.teleop_devices.list_devices(),
                }

        st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
        res = ctx.teleop_devices.arm_device(
            req.device_id,
            leader_q_rad=req.leader_q_rad,
            follower_q_rad=list(st.q_act_rad),
            arm=req.arm,
            clear_lock=req.clear_lock,
        )
        should_stream = (
            req.arm
            and req.start_stream
            and bool(res.get("ok"))
            and (
                req.device_id == "palm_vision_v15"
                or req.device_id in ("xbox_gamepad", "joycon")
                or (req.device_id == "arm102_leader" and bool(req.serial_port.strip()))
            )
        )
        if should_stream:
            s_res = ctx.teleop_hw.start_stream(req.device_id, serial_port=req.serial_port, cam_id=req.cam_id)
            if not s_res.get("ok"):
                ctx.teleop_devices.arm_device(req.device_id, arm=False)
                return {
                    **res,
                    **s_res,
                    "ok": False,
                    "armed": False,
                    "devices": ctx.teleop_devices.list_devices(),
                }
            return {
                **res,
                **s_res,
                "devices": ctx.teleop_devices.list_devices(),
                "hardware": ctx.teleop_hw.probe_hardware(),
            }
        return {**res, "devices": ctx.teleop_devices.list_devices()}

    # ── Stage B3: palm_follow_v14 (Visual Servo) & mujoco_teleop_v15 (Bidirectional 3D Twin) ──
    @app.get("/api/palm_follow/state")
    def api_palm_follow_state() -> dict[str, Any]:
        return {"ok": True, "palm_follow": ctx.palm_v14.status_dict()}

    @app.post("/api/palm_follow/start")
    def api_palm_follow_start(req: PalmFollowStartRequest) -> dict[str, Any]:
        try:
            ctx.world_watcher.deactivate(clear_belief=True)
            res = ctx.palm_v14.start(
                cam_id=req.cam_id,
                distance_m=req.distance_m,
                enable_gripper=req.enable_gripper,
                move_to_home=req.move_to_home,
                force_tier=req.force_tier, force_control_mode=req.force_control_mode,
                virtual_preview=req.virtual_preview,
                udp_sync=req.udp_sync,
                start_following=req.start_following,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {**res, "palm_follow": ctx.palm_v14.status_dict()}

    @app.post("/api/palm_follow/stop")
    def api_palm_follow_stop() -> dict[str, Any]:
        try:
            res = ctx.palm_v14.stop(wait_vision=False)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {**res, "palm_follow": ctx.palm_v14.status_dict()}

    @app.post("/api/palm_follow/speed")
    def api_palm_speed(req: PalmSpeedRequest):
        try:
            ctx.palm_v14.set_speed(req.level)
        except (ValueError, RuntimeError) as exc:
            diag = getattr(exc, "diag", None)
            rc = getattr(exc, "reason_code", "tactile_calib_failed")
            if diag:
                raise HTTPException(
                    status_code=400,
                    detail={"code": rc, "message": str(exc), "detail": str(exc), "diag": diag},
                ) from exc
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "palm_follow": ctx.palm_v14.status_dict()}

    @app.post("/api/palm_follow/toggle")
    def api_palm_follow_toggle(req: PalmFollowToggleRequest) -> dict[str, Any]:
        try:
            res = ctx.palm_v14.set_following(req.following)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {**res, "palm_follow": ctx.palm_v14.status_dict()}

    @app.post("/api/palm_follow/options")
    def api_palm_follow_options(req: PalmOptionsRequest) -> dict[str, Any]:
        if req.enable_gripper is not None:
            ctx.palm_v14.set_enable_gripper(req.enable_gripper)
        if req.distance_m is not None:
            ctx.palm_v14.set_distance_m(req.distance_m)
        if req.gripper_speed_level is not None:
            ctx.palm_v14.set_gripper_speed(req.gripper_speed_level)
        return {"ok": True, "palm_follow": ctx.palm_v14.status_dict()}

    @app.post("/api/twin/teleop/authorize")
    def authorize_twin(request: Request):
        require_local_operator(request)
        return {"ok": True}

    @app.post("/api/twin/teleop/operator")
    def api_twin_operator(request: Request, req: TwinOperatorRequest):
        require_local_operator(request)
        if ctx.shutdown_event.is_set():
            raise HTTPException(409, "服务正在停止")
        try:
            res = ctx.twin_v15.operator_action(**req.model_dump(exclude_none=True, exclude={"payload"}),
                                               payload=req.payload.model_dump(exclude_none=True))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if req.action not in ("pulse", "release", "leave"):
            res["twin_teleop"] = ctx.twin_v15.status_dict()
        return res

    @app.get("/api/twin/teleop/state")
    def api_twin_teleop_state() -> dict[str, Any]:
        return {"ok": True, "twin_teleop": ctx.twin_v15.status_dict()}

    @app.post("/api/twin/teleop/open")
    def api_twin_teleop_open(req: TwinTeleopOpenRequest, request: Request) -> dict[str, Any]:
        if ctx.bridge.backend_name == "real":
            require_local_operator(request)
        try:
            res = ctx.twin_v15.open(mode=req.mode, max_speed_deg_s=req.max_speed_deg_s, udp_bridge=req.udp_bridge)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {**res, "twin_teleop": ctx.twin_v15.status_dict()}

    @app.post("/api/twin/teleop/close")
    def api_twin_teleop_close(request: Request) -> dict[str, Any]:
        if ctx.bridge.backend_name == "real":
            require_local_operator(request)
        try:
            res = ctx.twin_v15.close()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {**res, "twin_teleop": ctx.twin_v15.status_dict()}

    @app.post("/api/twin/teleop/sync")
    def api_twin_teleop_sync(request: Request) -> dict[str, Any]:
        if ctx.bridge.backend_name == "real":
            require_local_operator(request)
        try:
            res = ctx.twin_v15.sync_to_real()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {**res, "twin_teleop": ctx.twin_v15.status_dict()}

    @app.post("/api/twin/teleop/arm")
    def api_twin_teleop_arm(req: TwinTeleopArmRequest, request: Request) -> dict[str, Any]:
        if ctx.bridge.backend_name == "real":
            require_local_operator(request)
        try:
            res = ctx.twin_v15.set_armed(req.armed)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {**res, "twin_teleop": ctx.twin_v15.status_dict()}

    @app.post("/api/twin/teleop/command")
    def api_twin_teleop_command(req: TwinTeleopCommandRequest, request: Request) -> dict[str, Any]:
        if ctx.bridge.backend_name == "real":
            require_local_operator(request)
        try:
            res = ctx.twin_v15.update_command(
                mode=req.mode,
                q_des_rad=req.q_des_rad,
                gripper_deg=req.gripper_deg,
                max_speed_deg_s=req.max_speed_deg_s,
                ik_target_xyz=req.ik_target_xyz,
                ik_lock_orientation=req.ik_lock_orientation,
                udp_bridge=req.udp_bridge,
                pivot_lock_current=req.pivot_lock_current,
                pivot_reset_attitude=req.pivot_reset_attitude,
                pivot_tcp_offset_m=req.pivot_tcp_offset_m,
                pivot_rpy_deg=req.pivot_rpy_deg,
                pivot_pattern=req.pivot_pattern,
                pivot_auto_running=req.pivot_auto_running,
                pivot_pitch_amp_deg=req.pivot_pitch_amp_deg,
                pivot_yaw_amp_deg=req.pivot_yaw_amp_deg,
                pivot_roll_amp_deg=req.pivot_roll_amp_deg,
                pivot_period_s=req.pivot_period_s,
                pivot_action=req.pivot_action,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {**res, "twin_teleop": ctx.twin_v15.status_dict()}

    @app.post("/api/twin/teleop/pivot/toggle")
    def api_twin_teleop_pivot_toggle(request: Request, req: TcpPivotToggleRequest | None = None) -> dict[str, Any]:
        if ctx.bridge.backend_name == "real":
            require_local_operator(request)
        want_run = req.running if req is not None else None
        try:
            if ctx.get_tcp_pivot_status().get("active"):
                res = ctx.toggle_tcp_pivot_pause(running=want_run)
                return {**res, "tcp_pivot": res, "twin_teleop": ctx.twin_v15.status_dict()}
            res = ctx.twin_v15.toggle_tcp_pivot_pause(want_run)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {**res, "twin_teleop": ctx.twin_v15.status_dict()}

    @app.post("/api/twin/teleop/pivot/stop")
    def api_twin_teleop_pivot_stop(request: Request, req: TcpPivotStopRequest | None = None) -> dict[str, Any]:
        if ctx.bridge.backend_name == "real":
            require_local_operator(request)
        return_to_anchor = bool(req.return_to_anchor) if req is not None else True
        try:
            if ctx.get_tcp_pivot_status().get("active"):
                res = ctx.stop_tcp_pivot(return_to_anchor=return_to_anchor)
                return {**res, "tcp_pivot": res, "twin_teleop": ctx.twin_v15.status_dict()}
            res = ctx.twin_v15.stop_tcp_pivot(return_to_anchor=return_to_anchor)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {**res, "twin_teleop": ctx.twin_v15.status_dict()}

    @app.post("/api/twin/teleop/home")
    def api_twin_teleop_home(request: Request) -> dict[str, Any]:
        if ctx.bridge.backend_name == "real":
            require_local_operator(request)
        try:
            res = ctx.twin_v15.reset_home()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {**res, "twin_teleop": ctx.twin_v15.status_dict()}

    @app.get("/api/twin/scan/latest")
    def latest_scan():
        from rebot_perception_plugins.scene_map import load_scan
        return load_scan(ctx.profile.primary_robot(), ctx.bridge.mock_sensors)

    @app.get("/api/twin/pointcloud")
    def api_twin_pointcloud(max_points: int = Query(default=10000, ge=500, le=24000)) -> dict[str, Any]:
        return ctx.get_twin_pointcloud_payload(max_points=max_points)

    # ── Cartesian Impedance & Damped Gravity Compensation ─────────────────
    @app.get("/api/impedance/status")
    def api_impedance_status() -> dict[str, Any]:
        return ctx.get_cartesian_impedance_status()

    @app.post("/api/impedance/start")
    def api_impedance_start(req: CartesianImpedanceStartRequest) -> dict[str, Any]:
        try:
            cfg = req.model_dump(exclude_none=True, exclude={"move_to_home"})
            return ctx.start_cartesian_impedance(cfg or None, move_to_home=req.move_to_home)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/impedance/update")
    def api_impedance_update(req: CartesianImpedanceUpdateRequest) -> dict[str, Any]:
        try:
            data = req.model_dump(exclude_none=True)
            recenter = bool(data.pop("recenter", False))
            return ctx.update_cartesian_impedance(data, recenter=recenter)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/impedance/recenter")
    def api_impedance_recenter() -> dict[str, Any]:
        try:
            return ctx.recenter_cartesian_impedance()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/impedance/stop")
    def api_impedance_stop() -> dict[str, Any]:
        try:
            return ctx.stop_cartesian_impedance()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ── L0 200 Hz Closed-Loop TCP Fixed-Point Control (TCP_PIVOT) ─────────
    @app.get("/api/control/tcp_pivot")
    def api_tcp_pivot_status() -> dict[str, Any]:
        return ctx.get_tcp_pivot_status()

    @app.post("/api/control/tcp_pivot/start")
    def api_tcp_pivot_start(req: TcpPivotStartRequest) -> dict[str, Any]:
        try:
            cfg = req.model_dump(exclude_none=True, exclude={"move_to_home"})
            return ctx.start_tcp_pivot(cfg or None, move_to_home=req.move_to_home)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/control/tcp_pivot/update")
    def api_tcp_pivot_update(req: TcpPivotUpdateRequest) -> dict[str, Any]:
        try:
            data = req.model_dump(exclude_none=True)
            recenter = bool(data.pop("recenter", False))
            return ctx.update_tcp_pivot(data, recenter=recenter)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/control/tcp_pivot/recenter")
    def api_tcp_pivot_recenter() -> dict[str, Any]:
        try:
            return ctx.recenter_tcp_pivot()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/control/tcp_pivot/toggle")
    def api_tcp_pivot_toggle(req: TcpPivotToggleRequest | None = None) -> dict[str, Any]:
        try:
            return ctx.toggle_tcp_pivot_pause(running=req.running if req is not None else None)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/control/tcp_pivot/stop")
    def api_tcp_pivot_stop(req: TcpPivotStopRequest | None = None) -> dict[str, Any]:
        try:
            return_to_anchor = bool(req.return_to_anchor) if req is not None else True
            return ctx.stop_tcp_pivot(return_to_anchor=return_to_anchor)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    def _ws_authorized(ws: WebSocket) -> bool:
        if not ctx.auth_enforced:
            return True
        client_host = ws.client.host if ws.client else ""
        if client_host in ("127.0.0.1", "::1", "testclient"):
            return True
        tok = ws.query_params.get("token") or ws.headers.get("x-rebot-token") or ""
        return bool(tok and secrets.compare_digest(tok, ctx.pairing_token))

    # ── WebSocket High-Rate 60-120 Hz 3D Twin Pose Telemetry ──────────────
    @app.websocket("/ws/twin_pose")
    async def ws_twin_pose(ws: WebSocket) -> None:
        if not _ws_authorized(ws):
            await ws.close(code=4401)
            return
        await ws.accept()
        try:
            raw_hz = float(ws.query_params.get("hz", "60"))
        except (TypeError, ValueError):
            raw_hz = 60.0
        target_hz = max(30.0, min(120.0, raw_hz))
        interval = 1.0 / target_hz
        try:
            next_t = time.perf_counter()
            while not ctx.shutdown_event.is_set():
                js = ctx.bridge.read_joint_state() or ctx.belief.joint_state
                payload: dict[str, Any] = {
                    "t": round(time.monotonic(), 4),
                    "q": [round(float(x), 5) for x in js.q_act_rad[:6]],
                    "dq": [round(float(x), 4) for x in js.dq_act_rad_s[:6]],
                    "g": round(float(js.gripper_deg), 2),
                }
                pf = ctx.palm_v14.fast_pose_dict()
                if pf is not None:
                    payload["pf"] = pf
                tt = ctx.twin_v15.fast_pose_dict()
                if tt is not None:
                    payload["tt"] = tt
                await ws.send_json(payload)
                eff_interval = 0.10 if ctx.palm_v14.dedicated_window_active else interval
                next_t += eff_interval
                now_t = time.perf_counter()
                remain = next_t - now_t
                if remain < -eff_interval:
                    next_t = now_t
                    remain = 0.002
                await asyncio.sleep(max(0.002, remain))
            await ws.close(code=1001)
        except WebSocketDisconnect:
            return
        except Exception as exc:
            log_hub_event(
                "gateway.ws",
                "ws_telemetry_error",
                level="WARNING",
                summary=f"ws_telemetry unexpected error: {type(exc).__name__}: {exc}",
                reason_code=f"ws_err_{type(exc).__name__}",
                exc=exc,
            )
            return

    # ── WebSocket 20 Hz Telemetry ─────────────────────────────────────────
    from .telemetry import SharedTelemetry

    async def make_snapshot():
        ctx.belief.update_vram_status(ctx.vram.status_dict())
        snap = ctx.belief.snapshot_dict()
        snap["app_version"] = APP_VERSION
        snap["profile_id"] = ctx.profile.profile_id
        snap["assembly_hash"] = ctx.profile.primary_robot().assets.compiled_hash
        snap["has_tactile"] = bool(ctx.profile.primary_robot().end_effector.tactile_sensor)
        snap["backend"] = ctx.bridge.backend_name
        snap["mock_sensors"] = bool(ctx.bridge.mock_sensors)
        snap["cameras"] = _serialize_camera_list()
        snap["llm"] = ctx.llm_router.status_dict(allow_blocking_probe=False)
        snap["pointcloud_meta"] = ctx.video.pointcloud_meta()
        snap["recording"] = {
            "active": ctx.recorder.is_recording,
            "file_id": ctx.recorder.active_path.name if ctx.recorder.active_path else "",
        }
        snap["voice"] = ctx.voice.status().model_dump(mode="json")
        snap["world_watcher"] = ctx.world_watcher.status_dict()
        snap["vision_models"] = ctx.vision_lifecycle.status_dict()
        snap["free_teach"] = ctx.teach.status_dict()
        grav_st, imp_st, piv_st = await _get_cached_rt_statuses()
        snap["gravity_comp_test"] = grav_st
        snap["cartesian_impedance"] = imp_st
        snap["tcp_pivot"] = piv_st
        snap["handeye_session"] = ctx.get_handeye_session()
        snap["vision_grasp_session"] = ctx.get_vision_grasp_session()
        snap["palm_follow"] = ctx.palm_v14.status_dict()
        snap["twin_teleop"] = ctx.twin_v15.status_dict()
        snap["skill_workspace"] = ctx.get_skill_workspace_state()
        snap["sorting_session"] = ctx.get_sorting_session_state()
        snap["eskf_tracking"] = ctx.get_eskf_tracking_state()
        snap["mit_autotune"] = ctx.get_mit_autotune_state()
        snap["control_parameters"] = control_parameters()
        snap["tactile_guard"]=tactile_snapshot()
        snap["tactile_calib_session"] = ctx.get_tactile_calib_session()
        snap["gripper_check_session"] = ctx.get_gripper_check_session()
        snap["security"] = {"auth_enforced": ctx.auth_enforced}
        snap["mobile"] = {
            "watchdog": ctx.mobile_watchdog.status_dict(),
            "companion": ctx.companion.snapshot(),
        }
        snap["sampled_at_ms"] = int(time.time() * 1000)
        return snap

    telemetry = SharedTelemetry(make_snapshot)

    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket) -> None:
        if not _ws_authorized(ws):
            await ws.close(code=4401)
            return
        await ws.accept()
        try:
            while not ctx.shutdown_event.is_set():
                await ws.send_text(await telemetry.sample())
                await asyncio.sleep(0.05)  # 20 Hz
            await ws.close(code=1001)
        except WebSocketDisconnect:
            return
        except Exception as exc:
            log_hub_event(
                "gateway.ws",
                "ws_telemetry_error",
                level="WARNING",
                summary=f"ws_telemetry unexpected error: {type(exc).__name__}: {exc}",
                reason_code=f"ws_err_{type(exc).__name__}",
                exc=exc,
            )
            return

    # ── Serve compiled Mobile Companion SPA at /mobile and Desktop Web Studio at / ──
    mimetypes.add_type("application/manifest+json", ".webmanifest")
    mobile_dist = get_hub_root() / "apps" / "mobile-capacitor" / "dist"
    if mobile_dist.is_dir():
        app.mount("/mobile", StaticFiles(directory=str(mobile_dist), html=True), name="mobile_companion")

    dist_dir = get_hub_root() / "apps" / "web" / "dist"
    if dist_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="web_studio")

    return app
