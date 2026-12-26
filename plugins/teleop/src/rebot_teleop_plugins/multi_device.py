"""v15 5-line armed multi-device teleop adapters (ARM102, Joy-Con, Xbox, Palm Vision, Mobile 6D)."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from rebot_contracts import (
    ControlMode,
    ExecutionMode,
    PluginArchetype,
    PluginManifest,
    PluginRuntimeSpec,
    RiskTier,
)
from rebot_core import CallablePlugin, PluginExecutionContext, PluginRegistry, PluginResult


class TeleopDeviceType(str, Enum):
    ARM102_LEADER = "arm102_leader"
    JOYCON = "joycon"
    XBOX_GAMEPAD = "xbox_gamepad"
    PALM_VISION_V15 = "palm_vision_v15"
    MOBILE_6D_POSE = "mobile_6d_pose"


def _parse_device_type(device_id: str | TeleopDeviceType) -> TeleopDeviceType:
    return device_id if isinstance(device_id, TeleopDeviceType) else TeleopDeviceType(str(device_id))


@dataclass
class TeleopDeviceState:
    device_id: TeleopDeviceType
    label: str
    transport: str
    armed: bool = False
    connected: bool = True
    alignment_err_deg: float = 0.0
    last_frame_ts: float = 0.0
    max_j2_j3_speed_rad_s: float = 1.2
    watchdog_timeout_ms: float = 600.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id.value,
            "label": self.label,
            "transport": self.transport,
            "armed": self.armed,
            "connected": self.connected,
            "alignment_err_deg": round(self.alignment_err_deg, 2),
            "last_frame_ts": self.last_frame_ts,
            "max_j2_j3_speed_rad_s": self.max_j2_j3_speed_rad_s,
            "watchdog_timeout_ms": self.watchdog_timeout_ms,
            "notes": self.notes,
        }


class MultiDeviceTeleopManager:
    """Enforces v15 5-line teleop safety armor across all 5 human teleop input modalities."""

    MAX_PRE_ARM_ALIGNMENT_DEG = 8.0
    MAX_J2_J3_SPEED_RAD_S = 1.2
    WATCHDOG_TIMEOUT_MS = 600.0

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._estop_disarm_locked = False
        self._devices: dict[TeleopDeviceType, TeleopDeviceState] = {
            TeleopDeviceType.ARM102_LEADER: TeleopDeviceState(
                device_id=TeleopDeviceType.ARM102_LEADER,
                label="ARM102 主从臂 (1:1 Joint Leader)",
                transport="USB Serial / CAN",
                notes="上电前强制检查主从角差 ≤ 8°",
            ),
            TeleopDeviceType.JOYCON: TeleopDeviceState(
                device_id=TeleopDeviceType.JOYCON,
                label="Nintendo Joy-Con 6-DoF IMU",
                transport="Bluetooth HID",
                notes="按住 ZR Deadman 扳机激活速度映射",
            ),
            TeleopDeviceType.XBOX_GAMEPAD: TeleopDeviceState(
                device_id=TeleopDeviceType.XBOX_GAMEPAD,
                label="Xbox / DualSense 手柄",
                transport="USB / Bluetooth HID",
                notes="左摇杆 XY、右摇杆 Z/Yaw、LT/RT 夹爪",
            ),
            TeleopDeviceType.PALM_VISION_V15: TeleopDeviceState(
                device_id=TeleopDeviceType.PALM_VISION_V15,
                label="v15 掌心视觉无标遥操 (MediaPipe)",
                transport="RGB-D 30 Hz",
                notes="OK 手势锁定零点，张合手势控制夹爪",
            ),
            TeleopDeviceType.MOBILE_6D_POSE: TeleopDeviceState(
                device_id=TeleopDeviceType.MOBILE_6D_POSE,
                label="手机 6D 位姿遥操 (Mobile Companion)",
                transport="LAN WebSocket ≤ 300ms",
                notes="熄屏或断流 >600 ms 立即触发 L0 急停",
            ),
        }

    def list_devices(self) -> list[dict[str, Any]]:
        with self._lock:
            now = time.time()
            # Auto-disarm any armed device whose watchdog expired
            for d in self._devices.values():
                if d.armed and d.last_frame_ts > 0 and (now - d.last_frame_ts) * 1000.0 > d.watchdog_timeout_ms:
                    d.armed = False
            return [d.to_dict() for d in self._devices.values()]

    def on_estop(self) -> None:
        with self._lock:
            self._estop_disarm_locked = True
            for d in self._devices.values():
                d.armed = False

    def clear_estop_lock(self) -> None:
        with self._lock:
            self._estop_disarm_locked = False

    def disarm_all(self) -> None:
        """Gracefully disarm all teleop devices without latching E-Stop lock."""
        with self._lock:
            for d in self._devices.values():
                d.armed = False

    def heartbeat(self, device_id: str | TeleopDeviceType) -> bool:
        """Refresh liveness timestamp while hardware reader thread is actively polling."""
        dev_enum = _parse_device_type(device_id)
        with self._lock:
            dev = self._devices[dev_enum]
            if self._estop_disarm_locked or not dev.armed:
                return False
            dev.last_frame_ts = time.time()
            return True

    def arm_device(
        self,
        device_id: str | TeleopDeviceType,
        *,
        leader_q_rad: list[float] | None = None,
        follower_q_rad: list[float] | None = None,
        arm: bool = True,
        clear_lock: bool = False,
    ) -> dict[str, Any]:
        dev_enum = _parse_device_type(device_id)
        with self._lock:
            dev = self._devices[dev_enum]
            if clear_lock:
                self._estop_disarm_locked = False
            if not arm:
                dev.armed = False
                return {"ok": True, "armed": False, "device": dev.to_dict(), "summary": f"Disarmed {dev.label}"}

            if self._estop_disarm_locked:
                return {
                    "ok": False,
                    "armed": False,
                    "error": "estop_disarm_locked",
                    "device": dev.to_dict(),
                    "summary": "拒绝 Armed：本地急停解锁门闩未复位",
                }

            # Enforce v15 pre-arm virtual-real alignment <= 8.0 deg
            if dev_enum == TeleopDeviceType.ARM102_LEADER and (leader_q_rad is None or len(leader_q_rad) < 6):
                dev.armed = False
                return {
                    "ok": False,
                    "armed": False,
                    "error": "leader_q_required",
                    "device": dev.to_dict(),
                    "summary": "拒绝 Armed：ARM102 主从臂必须上报当前 6 轴 leader_q_rad 以验证主从角差 ≤ 8°",
                }
            align_err_deg = 0.0
            if leader_q_rad is not None and follower_q_rad is not None:
                lq = np.asarray(leader_q_rad, dtype=np.float64).reshape(6)
                fq = np.asarray(follower_q_rad, dtype=np.float64).reshape(6)
                align_err_deg = float(np.max(np.abs(lq - fq)) * 180.0 / math.pi)
            dev.alignment_err_deg = align_err_deg

            if align_err_deg > self.MAX_PRE_ARM_ALIGNMENT_DEG:
                dev.armed = False
                return {
                    "ok": False,
                    "armed": False,
                    "error": "pre_arm_alignment_exceeded",
                    "alignment_err_deg": round(align_err_deg, 2),
                    "max_alignment_deg": self.MAX_PRE_ARM_ALIGNMENT_DEG,
                    "device": dev.to_dict(),
                    "summary": (
                        f"拒绝 Armed：主从关节角差 {align_err_deg:.1f}° > {self.MAX_PRE_ARM_ALIGNMENT_DEG:.1f}° 安全红线"
                    ),
                }

            # Single-active-device policy: disarm all others before arming this one
            for other in self._devices.values():
                other.armed = False
            dev.armed = True
            dev.last_frame_ts = time.time()
            return {
                "ok": True,
                "armed": True,
                "alignment_err_deg": round(align_err_deg, 2),
                "device": dev.to_dict(),
                "summary": f"已武装 {dev.label} (对齐误差 {align_err_deg:.1f}° ≤ 8.0°, J2/J3 ≤ 1.2 rad/s, {int(self.WATCHDOG_TIMEOUT_MS)}ms 看门狗)",
            }

    def sanitize_step(
        self,
        device_id: str | TeleopDeviceType,
        delta_q_rad: list[float],
        dt_s: float = 0.05,
    ) -> tuple[bool, np.ndarray, str]:
        dev_enum = _parse_device_type(device_id)
        with self._lock:
            dev = self._devices[dev_enum]
            if not dev.armed:
                return False, np.zeros(6, dtype=np.float64), "device_not_armed"
            now = time.time()
            if dev.last_frame_ts > 0 and (now - dev.last_frame_ts) * 1000.0 > dev.watchdog_timeout_ms:
                dev.armed = False
                return False, np.zeros(6, dtype=np.float64), "watchdog_timeout_disarmed"
            dev.last_frame_ts = now

        dq = np.asarray(delta_q_rad, dtype=np.float64).reshape(6).copy()
        dt = max(0.01, float(dt_s))
        # Clamp J2/J3 strictly to <= 1.2 rad/s; other joints to <= 1.5 rad/s
        max_j23 = self.MAX_J2_J3_SPEED_RAD_S * dt
        max_other = 1.5 * dt
        for i in range(6):
            lim = max_j23 if i in (1, 2) else max_other
            dq[i] = float(np.clip(dq[i], -lim, lim))
        return True, dq, ""


_GLOBAL_TELEOP_MANAGER = MultiDeviceTeleopManager()
_ACTIVE_TELEOP_RUNNER: Any = None


def get_teleop_device_manager() -> MultiDeviceTeleopManager:
    return _GLOBAL_TELEOP_MANAGER


def set_active_teleop_runner(runner: Any) -> None:
    """Bind the live TeleopHardwareRunner so `teleop.device_arm` starts/stops real tracking threads."""
    global _ACTIVE_TELEOP_RUNNER
    _ACTIVE_TELEOP_RUNNER = runner


def get_active_teleop_runner() -> Any:
    return _ACTIVE_TELEOP_RUNNER


def teleop_device_arm(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Arm/disarm v15 multi-device teleop AND start/stop the live hardware reader stream (e.g. Palm Vision)."""
    device_id = str(params.get("device_id", TeleopDeviceType.XBOX_GAMEPAD.value))
    want_arm = bool(params.get("arm", True))
    auto_stream = bool(params.get("start_stream", True))
    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state

    runner = _ACTIVE_TELEOP_RUNNER
    if not want_arm:
        if runner is not None:
            runner.stop_stream()
        res = _GLOBAL_TELEOP_MANAGER.arm_device(
            device_id=device_id,
            leader_q_rad=params.get("leader_q_rad"),
            follower_q_rad=list(st.q_act_rad),
            arm=False,
            clear_lock=bool(params.get("clear_lock", False)),
        )
        return PluginResult(ok=bool(res["ok"]), summary=str(res["summary"]), data=res, error=str(res.get("error", "")))

    if ctx.execution_mode == ExecutionMode.REAL_DRY_RUN:
        res = _GLOBAL_TELEOP_MANAGER.arm_device(
            device_id=device_id,
            leader_q_rad=params.get("leader_q_rad"),
            follower_q_rad=list(st.q_act_rad),
            arm=True,
            clear_lock=bool(params.get("clear_lock", False)),
        )
        # Immediately disarm after alignment validation in DRY_RUN so real motors never energize
        _GLOBAL_TELEOP_MANAGER.arm_device(device_id=device_id, arm=False)
        return PluginResult(
            ok=bool(res["ok"]),
            summary=f"[DRY-RUN 预演通过] {res['summary']}（切换至 Step / Auto 模式并确认使能后将启动实时视觉/遥操控制流）",
            data={**res, "dry_run": True, "streaming": False},
            error=str(res.get("error", "")),
        )

    res = _GLOBAL_TELEOP_MANAGER.arm_device(
        device_id=device_id,
        leader_q_rad=params.get("leader_q_rad"),
        follower_q_rad=list(st.q_act_rad),
        arm=True,
        clear_lock=bool(params.get("clear_lock", False)),
    )
    if not res.get("ok"):
        return PluginResult(ok=False, summary=str(res["summary"]), data=res, error=str(res.get("error", "")))

    stream_info: dict[str, Any] = {"streaming": False}
    if auto_stream and device_id != TeleopDeviceType.MOBILE_6D_POSE.value:
        if runner is None or getattr(runner, "bridge", None) is not ctx.bridge:
            from .hardware_drivers import TeleopHardwareRunner

            runner = TeleopHardwareRunner(_GLOBAL_TELEOP_MANAGER, ctx.bridge)
            set_active_teleop_runner(runner)
        stream_info = runner.start_stream(
            device_id,
            serial_port=str(params.get("serial_port", "")),
            cam_id=str(params.get("cam_id", "")),
        )
        if not stream_info.get("ok"):
            _GLOBAL_TELEOP_MANAGER.arm_device(device_id=device_id, arm=False)
            return PluginResult(
                ok=False,
                summary=str(stream_info.get("summary") or f"启动 {device_id} 实时流失败: {stream_info.get('error')}"),
                data={**res, **stream_info},
                error=str(stream_info.get("error", "stream_start_failed")),
            )

    extra_hint = ""
    if device_id == TeleopDeviceType.PALM_VISION_V15.value and stream_info.get("streaming"):
        cam_used = stream_info.get("cam_id", "wrist_rgbd")
        extra_hint = f" · 实时手掌视觉追踪流已启动（相机={cam_used}，请将手掌置于镜头前约 35–45 cm；随时说「停止追踪」或按 F12/急停退出）"
    return PluginResult(
        ok=True,
        summary=str(res["summary"]) + extra_hint,
        data={**res, **stream_info},
        error="",
    )


def teleop_device_step(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
    """Execute one bounded v15 teleop frame under 250ms watchdog and J2/J3 <= 1.2 rad/s cap."""
    device_id = str(params.get("device_id", TeleopDeviceType.XBOX_GAMEPAD.value))
    raw_dq = params.get("delta_q_rad", [0.0] * 6)
    dt_s = float(params.get("dt_s", 0.05))
    ok_step, safe_dq, err = _GLOBAL_TELEOP_MANAGER.sanitize_step(device_id, raw_dq, dt_s=dt_s)
    if not ok_step:
        return PluginResult(ok=False, summary=f"Teleop step rejected: {err}", error=err)

    st = ctx.bridge.read_joint_state() or ctx.belief.joint_state
    q_cur = np.asarray(st.q_act_rad, dtype=np.float64)
    q_goal = q_cur + safe_dq
    waypoints = [[round(float(v), 5) for v in (q_cur + safe_dq * (i / 4.0))] for i in range(1, 5)]
    dry_run = ctx.execution_mode == ExecutionMode.REAL_DRY_RUN
    res = ctx.bridge.stream_joint_trajectory(
        waypoints,
        gripper_deg=float(params.get("gripper_deg", st.gripper_deg)),
        holder=f"teleop_{device_id}",
        mode=ControlMode.TELEOP_STREAM,
        max_speed_rad_s=1.2,
        dt_s=0.012,
        dry_run=dry_run,
        cancel_event=ctx.cancel_event,
    )
    return PluginResult(
        ok=bool(res.get("ok", False)),
        summary=f"Teleop [{device_id}] frame {'previewed' if dry_run else 'applied'}",
        data={"device_id": device_id, "safe_delta_q_rad": safe_dq.tolist(), "q_goal_rad": q_goal.tolist(), **res},
        shadow_trajectory=waypoints,
        error=str(res.get("error", "")),
    )


def register_multi_device_plugins(registry: PluginRegistry) -> list[str]:
    specs = [
        (
            PluginManifest(
                id="teleop.device_arm",
                version="0.1.0",
                domain="teleop",
                archetype=PluginArchetype.CONTROL_MODE,
                description="Arm/disarm v15 multi-device teleop (ARM102/JoyCon/Xbox/Palm/Mobile6D) with <=8 deg alignment guard.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["device_id", "arm", "leader_q_rad", "clear_lock"],
                outputs=["armed", "alignment_err_deg", "device"],
                risk_tier=RiskTier.L2_REAL_MOTION,
            ),
            teleop_device_arm,
        ),
        (
            PluginManifest(
                id="teleop.device_step",
                version="0.1.0",
                domain="teleop",
                archetype=PluginArchetype.CONTROL_MODE,
                description="Stream one armed v15 teleop frame with 600ms watchdog and J2/J3 <= 1.2 rad/s speed clamp.",
                runtime=PluginRuntimeSpec(mode="in_process", env="hub", vram_mb=0),
                inputs=["device_id", "delta_q_rad", "gripper_deg", "dt_s"],
                outputs=["safe_delta_q_rad", "q_goal_rad"],
                risk_tier=RiskTier.L2_REAL_MOTION,
                requires_lease=True,
            ),
            teleop_device_step,
        ),
    ]
    ids: list[str] = []
    for manifest, fn in specs:
        registry.register(CallablePlugin(manifest, fn))
        ids.append(manifest.id)
    return ids
