"""Native MotorBridge Studio diagnostics, calibration, fault decoding, and register service.

Integrates MotorBridge 0.5.5 directly into ReBot Hub without requiring a separate external ws_gateway:
- Auto-detects Linux SocketCAN interfaces (can0/vcan0 state, bitrate, driver, TX/RX errors) & USB serial ports.
- Supports B601-RS 7-joint RobStride (RS-06 x3 + RS-00 x4) and multi-vendor scanning
  (robstride / damiao / myactuator / hightorque / hexfellow).
- Enforces single-owner CAN bus safety (blocks concurrent bus contention when L0 RT real backend is armed)
  and bounded single-motor test speeds (<= 0.50 rad/s).
- Provides complete RobStride 29-param catalog + Damiao 26-register catalog, Chinese fault bit decoding,
  Zero + Save calibration, CAN ID reassignment + verification, 7-joint self-check, and TSV param diff import/export.
"""

from __future__ import annotations

import copy
import math
import struct
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Literal

from rebot_contracts import HardwareProfile, can_link
from rebot_contracts.can_link import MESSAGES, inspect_link

from .can_setup import CanSetup

try:
    import motorbridge as _mb
except ImportError:  # pragma: no cover
    _mb = None  # type: ignore[assignment]

MotorVendor = Literal["robstride", "damiao", "myactuator", "hightorque", "hexfellow"]


def _close_mb_handles(ctrl: Any, motors: list[Any], *, disable_motors: bool = False) -> None:
    """Release native C motorbridge handles cleanly WITHOUT sending unwanted CAN disable_all."""
    if disable_motors and ctrl is not None:
        try:
            ctrl.shutdown()
        except Exception:
            pass
    for m in motors:
        try:
            if hasattr(m, "close"):
                m.close()
        except Exception:
            pass
    if ctrl is not None:
        if not disable_motors:
            try:
                if hasattr(ctrl, "close_bus"):
                    ctrl.close_bus()
            except Exception:
                pass
        try:
            if hasattr(ctrl, "close"):
                ctrl.close()
        except Exception:
            pass


# B601-RS RobStride safe URDF joint limits (rad) strictly within physical URDF hard stops
B601_RS_JOINT_LIMITS: dict[int, tuple[float, float]] = {
    1: (-2.53, 2.53),
    2: (0.00, 2.96),
    3: (0.00, 3.14),
    4: (-1.39, 1.57),
    5: (-1.57, 1.57),
    6: (-1.57, 1.57),
    7: (-0.05, 5.10),
}

# Full 29-parameter RobStride runtime & calibration catalog (parity with MotorBridge Studio v1.2.1)
ROBSTRIDE_PARAM_CATALOG: list[dict[str, Any]] = [
    {"id": "0x7005", "addr": 0x7005, "name": "run_mode", "data_type": "i8", "access": "RW", "range": "0:MIT 1:PP 2:Vel 3:Cur 5:CSP", "description": "运行控制模式"},
    {"id": "0x7006", "addr": 0x7006, "name": "iq_ref", "data_type": "f32", "access": "RW", "range": "[-23, 23] A", "description": "电流模式 Iq 目标值"},
    {"id": "0x700A", "addr": 0x700A, "name": "spd_ref", "data_type": "f32", "access": "RW", "range": "[-30, 30] rad/s", "description": "速度模式目标转速"},
    {"id": "0x700B", "addr": 0x700B, "name": "limit_torque", "data_type": "f32", "access": "RW", "range": "[0, 36] Nm", "description": "力矩上限限制"},
    {"id": "0x7010", "addr": 0x7010, "name": "cur_kp", "data_type": "f32", "access": "RW", "range": "[0, 5]", "description": "电流环比例增益 Kp"},
    {"id": "0x7011", "addr": 0x7011, "name": "cur_ki", "data_type": "f32", "access": "RW", "range": "[0, 1]", "description": "电流环积分增益 Ki"},
    {"id": "0x7014", "addr": 0x7014, "name": "cur_filter_gain", "data_type": "f32", "access": "RW", "range": "[0, 1]", "description": "电流滤波系数"},
    {"id": "0x7016", "addr": 0x7016, "name": "loc_ref", "data_type": "f32", "access": "RW", "range": "rad", "description": "位置模式目标角度"},
    {"id": "0x7017", "addr": 0x7017, "name": "limit_spd", "data_type": "f32", "access": "RW", "range": "[0, 30] rad/s", "description": "位置模式最大转速"},
    {"id": "0x7018", "addr": 0x7018, "name": "limit_cur", "data_type": "f32", "access": "RW", "range": "[0, 27] A", "description": "速度/位置模式电流上限"},
    {"id": "0x7019", "addr": 0x7019, "name": "mechPos", "data_type": "f32", "access": "RO", "range": "rad", "description": "负载端计圈机械角度"},
    {"id": "0x701A", "addr": 0x701A, "name": "iqf", "data_type": "f32", "access": "RO", "range": "A", "description": "滤波后相电流 Iq"},
    {"id": "0x701B", "addr": 0x701B, "name": "mechVel", "data_type": "f32", "access": "RO", "range": "rad/s", "description": "负载端当前转速"},
    {"id": "0x701C", "addr": 0x701C, "name": "VBUS", "data_type": "f32", "access": "RO", "range": "V", "description": "母线实时电压 (标称 24–48V)"},
    {"id": "0x701D", "addr": 0x701D, "name": "rotation", "data_type": "i16", "access": "RW", "range": "turns", "description": "编码器多圈圈数"},
    {"id": "0x701E", "addr": 0x701E, "name": "loc_kp", "data_type": "f32", "access": "RW", "range": "[0, 200]", "description": "位置环比例增益 Kp"},
    {"id": "0x701F", "addr": 0x701F, "name": "spd_kp", "data_type": "f32", "access": "RW", "range": "[0, 20]", "description": "速度环比例增益 Kp"},
    {"id": "0x7020", "addr": 0x7020, "name": "spd_ki", "data_type": "f32", "access": "RW", "range": "[0, 2]", "description": "速度环积分增益 Ki"},
    {"id": "0x7021", "addr": 0x7021, "name": "spd_filter_gain", "data_type": "f32", "access": "RW", "range": "[0, 1]", "description": "速度滤波系数"},
    {"id": "0x7022", "addr": 0x7022, "name": "acc_rad", "data_type": "f32", "access": "RW", "range": "rad/s²", "description": "速度模式加速度"},
    {"id": "0x7024", "addr": 0x7024, "name": "vel_max", "data_type": "f32", "access": "RW", "range": "rad/s", "description": "PP 模式最大速度"},
    {"id": "0x7025", "addr": 0x7025, "name": "acc_set", "data_type": "f32", "access": "RW", "range": "rad/s²", "description": "PP 模式加速度"},
    {"id": "0x7026", "addr": 0x7026, "name": "EPScan_time", "data_type": "u16", "access": "RW", "range": "ms", "description": "主动上报周期"},
    {"id": "0x7028", "addr": 0x7028, "name": "canTimeout", "data_type": "u32", "access": "RW", "range": "ms", "description": "CAN 通信超时保护阈值"},
    {"id": "0x7029", "addr": 0x7029, "name": "zero_sta", "data_type": "u8", "access": "RW", "range": "0:[0,2π) 1:[-π,π)", "description": "零点标志位区间模式"},
    {"id": "0x702A", "addr": 0x702A, "name": "damper", "data_type": "u8", "access": "RW", "range": "0/1", "description": "阻尼保护开关"},
    {"id": "0x702B", "addr": 0x702B, "name": "add_offset", "data_type": "f32", "access": "RW", "range": "rad", "description": "附加零点偏置角"},
    {"id": "0x702C", "addr": 0x702C, "name": "alveolous_open", "data_type": "u8", "access": "RW", "range": "0/1", "description": "齿槽转矩补偿使能"},
    {"id": "0x702D", "addr": 0x702D, "name": "iq_test", "data_type": "f32", "access": "RW", "range": "A", "description": "初始化标定测试电流"},
    {"id": "0x702E", "addr": 0x702E, "name": "dcc_set", "data_type": "f32", "access": "RW", "range": "rad/s²", "description": "PP 模式减速度"},
]

# Key parameters included in 7-joint TSV export / import diff table
TSV_ROBSTRIDE_PARAMS: list[tuple[str, int, str]] = [
    ("limit_torque", 0x700B, "f32"),
    ("limit_spd", 0x7017, "f32"),
    ("limit_cur", 0x7018, "f32"),
    ("loc_kp", 0x701E, "f32"),
    ("spd_kp", 0x701F, "f32"),
    ("spd_ki", 0x7020, "f32"),
    ("cur_kp", 0x7010, "f32"),
    ("cur_ki", 0x7011, "f32"),
    ("zero_sta", 0x7029, "u8"),
    ("canTimeout", 0x7028, "u32"),
]

# Default safe factory-baseline RobStride parameters for B601-RS (RS-06 & RS-00)
B601_DEFAULT_ROBSTRIDE_PARAMS: dict[str, dict[str, float | int]] = {
    "rs-06": {
        "limit_torque": 28.0,
        "limit_spd": 12.0,
        "limit_cur": 18.0,
        "loc_kp": 30.0,
        "spd_kp": 2.0,
        "spd_ki": 0.02,
        "cur_kp": 0.125,
        "cur_ki": 0.0158,
        "zero_sta": 1,
        "canTimeout": 200,
    },
    "rs-00": {
        "limit_torque": 12.0,
        "limit_spd": 15.0,
        "limit_cur": 12.0,
        "loc_kp": 30.0,
        "spd_kp": 1.5,
        "spd_ki": 0.02,
        "cur_kp": 0.125,
        "cur_ki": 0.0158,
        "zero_sta": 1,
        "canTimeout": 200,
    },
}

_ROBSTRIDE_FAULT_BITS: list[tuple[int, str]] = [
    (1 << 0, "欠压故障 (Under-voltage)"),
    (1 << 1, "过流故障 (Over-current)"),
    (1 << 2, "过温故障 (Over-temperature)"),
    (1 << 3, "磁编码器故障 (Magnetic encoder fault)"),
    (1 << 4, "HALL 编码器故障 (Hall fault)"),
    (1 << 5, "未标定 (Uncalibrated)"),
    (1 << 6, "过载保护 (Overload)"),
    (1 << 7, "CAN 通信超时 (CAN timeout)"),
    (1 << 14, "栅极驱动故障 (Gate driver fault)"),
]

_STATUS_CODE_NAMES: dict[int, str] = {
    0: "READY / IDLE",
    1: "ENABLED",
    8: "OVER_VOLTAGE",
    9: "UNDER_VOLTAGE",
    10: "OVER_CURRENT",
    11: "MOS_OVER_TEMP",
    12: "ROTOR_OVER_TEMP",
    13: "COMM_LOST",
    14: "OVERLOAD",
}


def decode_robstride_faults(fault_bits: int, warning_bits: int = 0) -> list[str]:
    """Decode RobStride hardware fault & warning bitmasks into readable Chinese descriptions."""
    msgs: list[str] = []
    fb = int(fault_bits)
    wb = int(warning_bits)
    for mask, text in _ROBSTRIDE_FAULT_BITS:
        if fb & mask:
            msgs.append(text)
    if fb and not msgs:
        msgs.append(f"未知故障位 (0x{fb:08X})")
    if wb:
        msgs.append(f"告警标志 (0x{wb:08X})")
    return msgs


def get_damiao_register_catalog() -> list[dict[str, Any]]:
    """Return Damiao 26 RW registers directly from installed motorbridge SDK."""
    if _mb is not None and hasattr(_mb, "DAMIAO_RW_REGISTERS"):
        out = []
        for rid, spec in sorted(_mb.DAMIAO_RW_REGISTERS.items()):
            out.append(
                {
                    "id": str(rid),
                    "addr": int(rid),
                    "name": getattr(spec, "variable", f"RID_{rid}"),
                    "data_type": getattr(spec, "data_type", "f32"),
                    "access": getattr(spec, "access", "RW"),
                    "range": getattr(spec, "range_str", ""),
                    "description": getattr(spec, "description", ""),
                    "high_impact": rid in getattr(_mb, "DAMIAO_HIGH_IMPACT_RIDS", set()),
                }
            )
        return out
    return [
        {"id": "7", "addr": 7, "name": "MST_ID", "data_type": "u32", "access": "RW", "range": "CAN ID", "description": "Feedback Master ID", "high_impact": True},
        {"id": "8", "addr": 8, "name": "ESC_ID", "data_type": "u32", "access": "RW", "range": "CAN ID", "description": "Motor CAN ID", "high_impact": True},
        {"id": "10", "addr": 10, "name": "CTRL_MODE", "data_type": "u32", "access": "RW", "range": "1..4", "description": "Control mode", "high_impact": True},
        {"id": "21", "addr": 21, "name": "PMAX", "data_type": "f32", "access": "RW", "range": "rad", "description": "Max position", "high_impact": False},
        {"id": "22", "addr": 22, "name": "VMAX", "data_type": "f32", "access": "RW", "range": "rad/s", "description": "Max velocity", "high_impact": False},
        {"id": "23", "addr": 23, "name": "TMAX", "data_type": "f32", "access": "RW", "range": "Nm", "description": "Max torque", "high_impact": False},
    ]


def probe_can_interfaces(*, net_root: str | Path = "/sys/class/net") -> list[dict[str, Any]]:
    """Inspect Linux SocketCAN interfaces (can0/vcan0) without modifying interface state."""
    root = Path(net_root)
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for entry in sorted(root.iterdir()):
        name = entry.name
        if not (name.startswith("can") or name.startswith("vcan") or name.startswith("slcan")):
            continue
        link = inspect_link(name, root)
        for field in ("tx_packets", "rx_packets"):
            try:
                link[field] = int((entry / "statistics" / field).read_text())
            except (OSError, ValueError):
                link[field] = None
        link["bringup_cmd"] = f"sudo ip link set {name} type can bitrate 1000000 && sudo ip link set {name} up"
        out.append(link)
    return out


@dataclass
class MotorCardRecord:
    key: str
    vendor: str
    model: str
    motor_id: int
    master_id: int
    joint_name: str = ""
    online: bool = False
    enabled: bool = False
    source: str = "simulated_preview"  # real_can | simulated_preview | manual
    mcu_id: str = ""
    status_code: int = 0
    status_name: str = "READY / IDLE"
    pos_rad: float = 0.0
    vel_rad_s: float = 0.0
    torq_nm: float = 0.0
    t_mos_c: float = 28.0
    t_rotor_c: float = 29.0
    vbus_v: float = 48.0
    vbus_read: float = 0.
    fault_read: float = 0.
    fault_bits: int = 0
    warning_bits: int = 0
    fault_messages: list[str] = field(default_factory=list)
    run_mode: str = "mit"
    limits_rad: tuple[float, float] = (-3.14, 3.14)
    params: dict[str, float | int] = field(default_factory=dict)
    updated_ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "vendor": self.vendor,
            "model": self.model,
            "motor_id": self.motor_id,
            "can_id_hex": f"0x{self.motor_id:02X}",
            "master_id": self.master_id,
            "master_id_hex": f"0x{self.master_id:02X}",
            "joint_name": self.joint_name,
            "online": self.online,
            "enabled": self.enabled,
            "source": self.source,
            "mcu_id": self.mcu_id,
            "status_code": self.status_code,
            "status_name": self.status_name,
            "pos_rad": round(float(self.pos_rad), 5),
            "pos_deg": round(float(self.pos_rad * 180.0 / 3.141592653589793), 2),
            "vel_rad_s": round(float(self.vel_rad_s), 4),
            "torq_nm": round(float(self.torq_nm), 4),
            "t_mos_c": round(float(self.t_mos_c), 1),
            "t_rotor_c": round(float(self.t_rotor_c), 1),
            "vbus_v": round(float(self.vbus_v), 2),
            "fault_bits": self.fault_bits,
            "fault_hex": f"0x{self.fault_bits:08X}",
            "warning_bits": self.warning_bits,
            "fault_messages": list(self.fault_messages),
            "run_mode": self.run_mode,
            "limits_rad": [self.limits_rad[0], self.limits_rad[1]],
            "params": dict(self.params),
            "updated_ts": round(self.updated_ts, 3),
        }


class MotorDiagnosticsService:
    """Thread-safe MotorBridge Studio diagnostics, calibration, and register service."""

    def __init__(self, profile_getter, bridge_getter=None, belief_getter=None) -> None:
        self.can_setup = CanSetup(bridge_getter, profile_getter)
        self._get_profile = profile_getter
        self._get_bridge = bridge_getter
        self._get_belief = belief_getter
        self._lock = threading.RLock()
        self._cards: dict[str, MotorCardRecord] = {}
        self._logs: list[dict[str, Any]] = []
        self._seed_b601_cards()

    def _log(self, level: str, message: str) -> None:
        entry = {"ts": round(time.time(), 3), "level": level, "message": message}
        self._logs.append(entry)
        if len(self._logs) > 120:
            self._logs = self._logs[-120:]

    def _profile(self) -> HardwareProfile:
        return self._get_profile()

    def _can_bus_busy_with_real_rt(self) -> tuple[bool, str]:
        bridge = self._get_bridge() if self._get_bridge else None
        if bridge is not None and getattr(bridge, "backend_name", "") == "real":
            try:
                st = bridge.live_safety_status()
                if st.motors_enabled:
                    return (
                        True,
                        "L0 实时安全核当前正持有真实 can0 且电机已使能。请先点击左侧安全栏「归位」并失能电机后再执行底层总线扫描/标零/改 ID。",
                    )
            except Exception as exc:
                return (True, f"无法确认实时服务总线状态，禁止操作。{exc}")
        return (False, "")

    @contextmanager
    def _exclusive_real_can_access(self, channel: str) -> Iterator[None]:
        """Coordinate single-owner CAN0 access with L0 RT daemon (yields bus cleanly while disabled)."""
        bridge = self._get_bridge() if self._get_bridge else None
        released = False
        if (
            bridge is not None
            and getattr(bridge, "backend_name", "") == "real"
            and channel == self._profile().primary_robot().can_channel
        ):
            st = bridge.live_safety_status()
            if st.motors_enabled:
                raise RuntimeError(
                    "L0 实时安全核当前正持有真实 can0 且电机已使能。请先点击左侧安全栏「归位」并失能电机后再执行底层总线操作。"
                )
            if st.bus_released:
                raise RuntimeError("总线正在维护，暂不可用")
            bridge.release_bus()
            released = True
        try:
            if released and channel == "can0" and not can_link._idle():
                raise RuntimeError(can_link.MESSAGES["busy"])
            yield
        finally:
            if released and bridge is not None and hasattr(bridge, "reacquire_bus"):
                bridge.reacquire_bus()

    @staticmethod
    def _read_rs_param_typed(m: Any, addr: int, data_type: str, timeout_ms: int = 800) -> float | int:
        if data_type == "f32":
            return float(m.robstride_get_param_f32(addr, timeout_ms))
        if data_type == "u32":
            return int(m.robstride_get_param_u32(addr, timeout_ms))
        if data_type == "i16":
            if hasattr(m, "robstride_get_param_i16"):
                return int(m.robstride_get_param_i16(addr, timeout_ms))
            raw_u16 = int(m.robstride_get_param_u16(addr, timeout_ms)) & 0xFFFF
            return int(struct.unpack("<h", struct.pack("<H", raw_u16))[0])
        if data_type == "u16":
            return int(m.robstride_get_param_u16(addr, timeout_ms))
        if data_type == "i8":
            return int(m.robstride_get_param_i8(addr, timeout_ms))
        return int(m.robstride_get_param_u8(addr, timeout_ms))

    @staticmethod
    def _write_rs_param_typed(m: Any, addr: int, data_type: str, value: float) -> None:
        if data_type == "f32":
            m.robstride_write_param_f32(addr, float(value))
        elif data_type == "u32":
            m.robstride_write_param_u32(addr, int(value))
        elif data_type == "i16":
            if hasattr(m, "robstride_write_param_i16"):
                m.robstride_write_param_i16(addr, int(value))
            else:
                raw_u16 = int(struct.unpack("<H", struct.pack("<h", max(-32768, min(32767, int(value)))))[0])
                m.robstride_write_param_u16(addr, raw_u16)
        elif data_type == "u16":
            m.robstride_write_param_u16(addr, int(value))
        elif data_type == "i8":
            m.robstride_write_param_i8(addr, int(value))
        else:
            m.robstride_write_param_u8(addr, int(value))

    def _seed_b601_cards(self) -> None:
        prof = self._profile()
        rcfg = prof.primary_robot()
        belief = self._get_belief() if self._get_belief else None
        js = belief.joint_state if belief is not None else None
        for idx, m in enumerate(rcfg.motors):
            key = f"robstride:{m.motor_id}"
            pos = 0.0
            vel = 0.0
            torq = 0.0
            t_mos = 28.0
            if js is not None:
                if idx < 6:
                    pos = float(js.q_act_rad[idx])
                    vel = float(js.dq_act_rad_s[idx])
                    torq = float(js.tau_act_nm[idx])
                    t_mos = float(js.t_mos_c[idx]) if idx < len(js.t_mos_c) else 28.0
                elif idx == 6:
                    pos = float(js.gripper_deg * 3.141592653589793 / 180.0)
                    torq = float(js.gripper_torque_nm)
                    t_mos = float(js.t_mos_c[6]) if len(js.t_mos_c) > 6 else 28.0
            defaults = copy.deepcopy(B601_DEFAULT_ROBSTRIDE_PARAMS.get(m.model, B601_DEFAULT_ROBSTRIDE_PARAMS["rs-00"]))
            defaults["limit_torque"] = float(m.torque_soft_nm)
            self._cards[key] = MotorCardRecord(
                key=key,
                vendor="robstride",
                model=m.model,
                motor_id=m.motor_id,
                master_id=rcfg.host_id,
                joint_name=m.name,
                online=True,
                enabled=bool(js.motors_enabled) if js is not None else False,
                source="simulated_preview",
                mcu_id=f"SIM-RS-{m.motor_id:02d}",
                status_code=1 if (js is not None and js.motors_enabled) else 0,
                status_name="ENABLED" if (js is not None and js.motors_enabled) else "READY / IDLE",
                pos_rad=pos,
                vel_rad_s=vel,
                torq_nm=torq,
                t_mos_c=t_mos,
                t_rotor_c=t_mos + 1.5,
                vbus_v=48.1,
                limits_rad=B601_RS_JOINT_LIMITS.get(m.motor_id, (-3.14, 3.14)),
                params=defaults,
            )

    def _sync_simulated_from_belief(self) -> None:
        belief = self._get_belief() if self._get_belief else None
        if belief is None:
            return
        js = belief.joint_state
        prof = self._profile()
        bridge = self._get_bridge() if self._get_bridge else None
        is_real_live = (
            bridge is not None
            and getattr(bridge, "backend_name", "") == "real"
            and int(getattr(js, "seq", 0)) > 0
        )
        for idx, m in enumerate(prof.primary_robot().motors):
            card = self._cards.get(f"robstride:{m.motor_id}")
            if card is None:
                continue
            if card.source == "real_can" and not is_real_live:
                continue
            if idx < 6:
                card.pos_rad = float(js.q_act_rad[idx])
                card.vel_rad_s = float(js.dq_act_rad_s[idx])
                card.torq_nm = float(js.tau_act_nm[idx])
                if idx < len(js.t_mos_c):
                    card.t_mos_c = float(js.t_mos_c[idx])
                    card.t_rotor_c = card.t_mos_c + 1.4
            elif idx == 6:
                card.pos_rad = float(js.gripper_deg * 3.141592653589793 / 180.0)
                card.torq_nm = float(js.gripper_torque_nm)
                if len(js.t_mos_c) > 6:
                    card.t_mos_c = float(js.t_mos_c[6])
                    card.t_rotor_c = card.t_mos_c + 1.2
            if is_real_live:
                card.source = "real_can"
                if card.mcu_id.startswith("SIM-"):
                    card.mcu_id = f"RT-CAN0-0x{m.motor_id:02X}"
            card.enabled = bool(js.motors_enabled)
            card.status_code = 1 if js.motors_enabled else 0
            card.status_name = "ENABLED" if js.motors_enabled else "READY / IDLE"
            card.updated_ts = time.time()

    def _is_channel_up(self, channel: str) -> bool:
        if self._get_bridge and self._get_bridge().backend_name != "real":
            return False
        if self.can_setup.managed() and _mb is None:
            raise RuntimeError("MotorBridge SDK 不可用，真机操作已取消")
        if channel == "can0" and self.can_setup.managed():
            code = inspect_link()["code"]
            if code != "ready":
                raise RuntimeError(MESSAGES[code])
            return True
        for iface in probe_can_interfaces():
            if iface["name"] == channel:
                return bool(iface["up"])
        return False

    def _open_controller(self, channel: str, transport: str = "socketcan"):
        if _mb is None:
            raise RuntimeError("motorbridge Python SDK 未安装")
        t = (transport or "socketcan").strip().lower()
        if t == "socketcanfd":
            return _mb.Controller.from_socketcanfd(channel)
        if t == "dm-serial":
            return _mb.Controller.from_dm_serial(channel)
        if t == "mcu-serial":
            return _mb.Controller.from_mcu_serial(channel)
        return _mb.Controller(channel)

    def _add_vendor_motor(self, ctrl: Any, vendor: str, motor_id: int, master_id: int, model: str):
        v = vendor.lower()
        if v == "robstride":
            return ctrl.add_robstride_motor(motor_id, master_id, model or "rs-00")
        if v == "damiao":
            return ctrl.add_damiao_motor(motor_id, master_id, model or "4310")
        if v == "myactuator":
            return ctrl.add_myactuator_motor(motor_id, master_id, model or "X8")
        if v == "hightorque":
            return ctrl.add_hightorque_motor(motor_id, master_id, model or "hightorque")
        if v == "hexfellow":
            return ctrl.add_hexfellow_motor(motor_id, master_id, model or "hexfellow")
        raise ValueError(f"Unsupported motor vendor: {vendor}")

    def status_payload(self) -> dict[str, Any]:
        with self._lock:
            self._sync_simulated_from_belief()
            simulation = self._get_bridge and self._get_bridge().backend_name != "real"
            ifaces = [] if simulation else probe_can_interfaces()
            can_setup = self.can_setup.status(ifaces)
            cards = [c.to_dict() for c in sorted(self._cards.values(), key=lambda x: (x.vendor, x.motor_id))]
            if can_setup:
                # A sequence number in SHM proves the loop is running, not that
                # a motor replied. Partial polls never form a valid full pose.
                snapshot = {}
                if can_setup["feedback"]:
                    try:
                        snapshot = self._get_bridge().get_motor_telemetry_snapshot()
                    except (RuntimeError, ValueError, OSError):
                        can_setup.update(error="实时遥测读取失败，请刷新确认", feedback=False, locked=True)
                axes = {m.motor_id: i for i, m in enumerate(self._profile().primary_robot().motors)}
                for card in cards:
                    if card["vendor"] != "robstride":
                        continue
                    idx = axes.get(card["motor_id"])
                    if idx is None:
                        continue
                    online = (can_setup["connected"] and card["motor_id"] not in can_setup["missing_ids"]
                              and can_setup["feedback_count"] > 0)
                    valid_pose = online and snapshot.get("ok") and can_setup["feedback"]
                    active = valid_pose and snapshot.get("motors_enabled") and can_setup["enabled"]
                    card.update(online=online, enabled=bool(active), source="real_can" if online else "unconfirmed",
                                status_name=("未确认通信" if not online else "等待完整反馈" if not valid_pose
                                             else "已使能" if active else "已失能"),
                                run_mode="mit" if active else "", mcu_id="" if card["mcu_id"].startswith(("SIM-", "RT-")) else card["mcu_id"],
                                updated_ts=can_setup["last_reply_ts"] if online else None)
                    card.update(pos_rad=None, pos_deg=None, vel_rad_s=None, torq_nm=None, t_mos_c=None)
                    if valid_pose:
                        position = snapshot["q_act_rad"][idx] if idx < 6 else math.radians(snapshot["gripper_deg"])
                        card.update(pos_rad=position, pos_deg=math.degrees(position))
                    if active:
                        card.update(t_mos_c=snapshot["t_mos_c"][idx],
                                    torq_nm=snapshot["tau_act_nm"][idx] if idx < 6 else snapshot["gripper_torque_nm"],
                                    vel_rad_s=snapshot["dq_act_rad_s"][idx] if idx < 6 else None)
                    # Optional registers are not part of passive 0x7019 or MIT.
                    rec = self._cards[card["key"]]
                    if not online or not rec.vbus_read or time.monotonic() - rec.vbus_read > 5:
                        card["vbus_v"] = None
                    if not online or not rec.fault_read or time.monotonic() - rec.fault_read > 5:
                        card.update(fault_bits=None, warning_bits=None, fault_hex="", fault_messages=[])
                    card["t_rotor_c"] = None
            serial_ports = sorted(str(p) for p in Path("/dev").glob("ttyUSB*")) + sorted(
                str(p) for p in Path("/dev").glob("ttyACM*")
            )
            rcfg = self._profile().primary_robot()
            if can_setup and not can_setup["rt_connected"]:
                busy, busy_reason = True, can_setup["error"]
            else:
                busy, busy_reason = self._can_bus_busy_with_real_rt()
            caps = _mb.abi_capabilities() if _mb is not None else {}
            sdk_ver = _mb.get_version() if _mb is not None else "not_installed"
            return {
                "ok": True,
                "sdk_available": _mb is not None,
                "sdk_version": sdk_ver,
                "capabilities": caps,
                "default_channel": rcfg.can_channel,
                "default_host_id": rcfg.host_id,
                "default_host_id_hex": f"0x{rcfg.host_id:02X}",
                "can_interfaces": ifaces,
                "can_setup": can_setup,
                "simulation": bool(simulation),
                "serial_ports": serial_ports,
                "bus_locked_by_rt": busy,
                "bus_lock_reason": busy_reason,
                "motors": cards,
                "logs": list(self._logs[-40:]),
            }

    def catalog_payload(self) -> dict[str, Any]:
        return {
            "ok": True,
            "robstride_params": ROBSTRIDE_PARAM_CATALOG,
            "damiao_registers": get_damiao_register_catalog(),
            "b601_joint_limits": {str(k): list(v) for k, v in B601_RS_JOINT_LIMITS.items()},
            "vendors": ["robstride", "damiao", "myactuator", "hightorque", "hexfellow"],
        }

    def add_manual_card(
        self,
        *,
        vendor: str = "robstride",
        model: str = "rs-00",
        motor_id: int = 1,
        master_id: int = 0xFD,
    ) -> dict[str, Any]:
        if motor_id < 1 or motor_id > 127:
            raise ValueError("motor_id 必须在 1..127 范围内")
        key = f"{vendor.lower()}:{motor_id}"
        with self._lock:
            defaults = (
                copy.deepcopy(B601_DEFAULT_ROBSTRIDE_PARAMS.get(model, B601_DEFAULT_ROBSTRIDE_PARAMS["rs-00"]))
                if vendor.lower() == "robstride"
                else {}
            )
            card = MotorCardRecord(
                key=key,
                vendor=vendor.lower(),
                model=model,
                motor_id=motor_id,
                master_id=master_id,
                joint_name=f"joint{motor_id}" if motor_id <= 6 else ("gripper" if motor_id == 7 else f"motor_{motor_id}"),
                online=False,
                source="manual",
                limits_rad=B601_RS_JOINT_LIMITS.get(motor_id, (-3.14, 3.14)),
                params=defaults,
            )
            self._cards[key] = card
            self._log("info", f"手动添加电机卡片 {vendor} {model} CAN_ID=0x{motor_id:02X} MASTER=0x{master_id:02X}")
            return {"ok": True, "motor": card.to_dict(), "motors": [c.to_dict() for c in self._cards.values()]}

    def scan_bus(
        self,
        *,
        channel: str = "can0",
        transport: str = "socketcan",
        vendor: str = "robstride",
        model: str = "rs-00",
        start_id: int = 1,
        end_id: int = 7,
        host_ids: list[int] | None = None,
        timeout_ms: int = 200,
        use_simulated_if_down: bool = True,
        read_parameters: bool = True,
    ) -> dict[str, Any]:
        busy, reason = self._can_bus_busy_with_real_rt()
        if busy:
            raise RuntimeError(reason)

        v = vendor.lower()
        start_id = max(1, min(127, int(start_id)))
        end_id = max(start_id, min(127, int(end_id)))
        timeout_ms = max(50, min(2000, int(timeout_ms)))
        if v == "robstride":
            candidates = host_ids or [0xFD, 0xFF, 0xFE]
        elif v == "damiao":
            # Guard against RobStride 0xFD host list accidentally passed for Damiao master offset
            if host_ids and len(host_ids) == 1 and 0 < host_ids[0] <= 0x40:
                candidates = host_ids
            else:
                candidates = [0x10]
        else:
            candidates = host_ids or [0x00]

        can_up = self._is_channel_up(channel) if transport in ("socketcan", "socketcanfd", "auto") else Path(channel).exists()
        if not can_up or _mb is None:
            if self.can_setup.managed():
                raise RuntimeError("真机总线或驱动不可用，无法执行扫描")
            with self._lock:
                self._seed_b601_cards()
                self._sync_simulated_from_belief()
                if use_simulated_if_down:
                    self._log(
                        "info",
                        f"{channel} 未使用真实总线，已返回 B601-RS 7 关节仿真预览数据",
                    )
                    matched = [
                        c.to_dict()
                        for c in sorted(self._cards.values(), key=lambda x: x.motor_id)
                        if c.vendor == v and start_id <= c.motor_id <= end_id
                    ]
                    return {
                        "ok": True,
                        "source": "simulated_preview",
                        "channel": channel,
                        "can_up": False,
                        "detected_count": len(matched),
                        "motors": matched,
                        "hint": "仿真预览。实机请打开真机版并检查 CAN 总线状态",
                    }
                return {
                    "ok": False,
                    "source": "real_can",
                    "channel": channel,
                    "can_up": False,
                    "detected_count": 0,
                    "motors": [],
                    "hint": f"CAN 接口 {channel} 未启动 (DOWN)",
                }

        # Real physical CAN bus scan via motorbridge (strictly single-owner CAN0 + zero ctrl.shutdown!)
        found: list[MotorCardRecord] = []
        prof_motors = {m.motor_id: m for m in self._profile().primary_robot().motors}
        with self._lock, self._exclusive_real_can_access(channel):
            if v == "robstride":
                found_ids: set[int] = set()
                # Open one fresh Controller per host_id (matches official motorbridge/cli/scan.py)
                for hid in candidates:
                    ctrl = self._open_controller(channel, transport)
                    opened_motors: list[Any] = []
                    try:
                        for mid in range(start_id, end_id + 1):
                            if mid in found_ids:
                                continue
                            cfg_m = prof_motors.get(mid)
                            use_model = cfg_m.model if cfg_m else model
                            try:
                                m = ctrl.add_robstride_motor(mid, hid, use_model)
                                opened_motors.append(m)
                                responder_id = 0
                                dev_id = mid
                                if read_parameters:
                                    try:
                                        dev_id, responder_id = m.robstride_ping_host_id(hid, timeout_ms)
                                    except Exception:
                                        pass  # Use the configured host for the position probe.
                                # A ping or a zero-filled SDK state is not a position reading.
                                pos = float(m.robstride_get_param_f32_host_id(0x7019, hid, timeout_ms))
                                if not math.isfinite(pos):
                                    continue
                                vbus = 0.0
                                vbus_read = fault_read = 0.
                                fault_bits, warn_bits = 0, 0
                                try:
                                    vbus = float(m.robstride_get_param_f32_host_id(0x701C, hid, timeout_ms))
                                    vbus_read = time.monotonic()
                                except Exception:
                                    pass
                                try:
                                    fault_bits, warn_bits = m.robstride_get_fault_report()
                                    fault_read = time.monotonic()
                                except Exception:
                                    pass
                                # Populate key TSV parameters so TSV export works immediately after real scan
                                live_params: dict[str, float | int] = {}
                                for pname, paddr, pdtype in (TSV_ROBSTRIDE_PARAMS if read_parameters else ()):
                                    try:
                                        live_params[pname] = self._read_rs_param_typed(m, paddr, pdtype, min(timeout_ms, 250))
                                    except Exception:
                                        pass
                                st = m.get_state()
                                rec = MotorCardRecord(
                                    key=f"robstride:{mid}",
                                    vendor="robstride",
                                    model=use_model,
                                    motor_id=int(dev_id or mid),
                                    master_id=hid,
                                    joint_name=cfg_m.name if cfg_m else f"motor_{mid}",
                                    online=True,
                                    enabled=False,
                                    source="real_can",
                                    mcu_id=f"0x{int(responder_id):02X}" if responder_id else "",
                                    status_code=int(getattr(st, "status_code", 0)) if st else 0,
                                    status_name=_STATUS_CODE_NAMES.get(int(getattr(st, "status_code", 0)) if st else 0, "READY / IDLE"),
                                    pos_rad=pos,
                                    vel_rad_s=float(getattr(st, "vel", 0.0)) if st else 0.0,
                                    torq_nm=float(getattr(st, "torq", 0.0)) if st else 0.0,
                                    t_mos_c=float(getattr(st, "t_mos", 0.0)) if st else 0.0,
                                    t_rotor_c=float(getattr(st, "t_rotor", 0.0)) if st else 0.0,
                                    vbus_v=vbus, vbus_read=vbus_read, fault_read=fault_read,
                                    fault_bits=int(fault_bits),
                                    warning_bits=int(warn_bits),
                                    fault_messages=decode_robstride_faults(fault_bits, warn_bits),
                                    limits_rad=B601_RS_JOINT_LIMITS.get(mid, (-3.14, 3.14)),
                                    params=live_params,
                                )
                                self._cards[rec.key] = rec
                                found.append(rec)
                                found_ids.add(mid)
                            except Exception:
                                continue
                    finally:
                        _close_mb_handles(ctrl, opened_motors, disable_motors=False)
            else:
                ctrl = self._open_controller(channel, transport)
                opened_motors = []
                try:
                    for mid in range(start_id, end_id + 1):
                        use_model = model
                        mst_id = mid + int(candidates[0]) if v == "damiao" else int(candidates[0])
                        try:
                            m = self._add_vendor_motor(ctrl, v, mid, mst_id, use_model)
                            opened_motors.append(m)
                            m.request_feedback()
                            time.sleep(min(0.05, timeout_ms / 1000.0))
                            ctrl.poll_feedback_once()
                            st = m.get_state()
                            if st is not None:
                                rec = MotorCardRecord(
                                    key=f"{v}:{mid}",
                                    vendor=v,
                                    model=use_model,
                                    motor_id=mid,
                                    master_id=mst_id,
                                    joint_name=f"{v}_{mid}",
                                    online=True,
                                    source="real_can",
                                    status_code=int(st.status_code),
                                    status_name=_STATUS_CODE_NAMES.get(int(st.status_code), f"CODE_{st.status_code}"),
                                    pos_rad=float(st.pos),
                                    vel_rad_s=float(st.vel),
                                    torq_nm=float(st.torq),
                                    t_mos_c=float(st.t_mos),
                                    t_rotor_c=float(st.t_rotor),
                                )
                                self._cards[rec.key] = rec
                                found.append(rec)
                        except Exception:
                            continue
                finally:
                    _close_mb_handles(ctrl, opened_motors, disable_motors=False)
            self._log("ok", f"真实总线 {channel} 扫描 {v} (0x{start_id:02X}..0x{end_id:02X}) 完成，发现 {len(found)} 台在线电机")
            return {
                "ok": True,
                "source": "real_can",
                "channel": channel,
                "can_up": True,
                "detected_count": len(found),
                "motors": [c.to_dict() for c in found],
                "hint": "",
            }

    def self_check_arm(self, *, channel: str = "can0") -> dict[str, Any]:
        """Run MotorBridge Studio 7-joint one-click self-check (CAN, VBUS, Thermal, Faults, Joint Limits)."""
        scan_res = self.scan_bus(
            channel=channel,
            vendor="robstride",
            start_id=1,
            end_id=7,
            host_ids=[self._profile().primary_robot().host_id], timeout_ms=50, read_parameters=False,
            use_simulated_if_down=True,
        )
        items: list[dict[str, Any]] = []
        can_up = bool(scan_res["can_up"])
        items.append(
            {
                "name": f"SocketCAN ({channel})",
                "status": "OK" if can_up else "WARN",
                "detail": f"{channel} 在线" if can_up else f"{channel} 未启动（当前为仿真预览模式）",
                "hint": "" if can_up else "实机请打开真机版并检查 CAN 总线状态",
            }
        )
        by_id = {int(m["motor_id"]): m for m in scan_res["motors"]}
        for cfg_m in self._profile().primary_robot().motors:
            m = by_id.get(cfg_m.motor_id)
            if not m or not m["online"]:
                items.append(
                    {
                        "name": f"{cfg_m.name} (ID=0x{cfg_m.motor_id:02X}, {cfg_m.model})",
                        "status": "FAIL",
                        "detail": "电机未返回有效位置",
                        "hint": "检查 48V 供电、物理急停、CAN 接线及电机 ID",
                    }
                )
                continue
            faults = m.get("fault_messages") or []
            t_mos = float(m.get("t_mos_c", 0.0))
            vbus = float(m.get("vbus_v", 0.0))
            pos = float(m.get("pos_rad", 0.0))
            lo, hi = B601_RS_JOINT_LIMITS.get(cfg_m.motor_id, (-3.14, 3.14))
            status = "OK"
            hints = []
            if scan_res["source"] == "real_can" and not self._cards[m["key"]].fault_read:
                status = "WARN"
                hints.append("故障字未读取")
            if scan_res["source"] == "real_can" and not vbus:
                status = "WARN"
                hints.append("未读到有效母线电压")
            if faults or t_mos >= 105.0 or (vbus > 0 and (vbus < 18.0 or vbus > 58.0)):
                status = "FAIL"
                if faults:
                    hints.append("；".join(faults))
                if t_mos >= 105.0:
                    hints.append(f"MOS 过温 ({t_mos:.1f}°C)")
                if vbus > 0 and (vbus < 18.0 or vbus > 58.0):
                    hints.append(f"母线电压异常 ({vbus:.1f}V)")
            elif t_mos >= 80.0 or pos < lo - 0.15 or pos > hi + 0.15:
                status = "WARN"
                if t_mos >= 80.0:
                    hints.append(f"温度偏高 ({t_mos:.1f}°C)")
                if pos < lo - 0.15 or pos > hi + 0.15:
                    hints.append(f"当前位置 {pos:.2f} rad 超出参考零位范围 [{lo}, {hi}]，建议标零")
            voltage = f"{vbus:.1f}V" if vbus else "—"
            temperature = f"{t_mos:.1f}°C" if t_mos else "—"
            items.append(
                {
                    "name": f"{cfg_m.name} (ID=0x{cfg_m.motor_id:02X}, {cfg_m.model})",
                    "status": status,
                    "detail": f"pos={pos:.3f} rad · VBUS={voltage} · MOS={temperature} · MCU={m.get('mcu_id') or '-'}",
                    "hint": " / ".join(hints) if hints else "在线正常",
                }
            )
        summary = {
            "OK": sum(1 for i in items if i["status"] == "OK"),
            "WARN": sum(1 for i in items if i["status"] == "WARN"),
            "FAIL": sum(1 for i in items if i["status"] == "FAIL"),
        }
        self._log("ok" if summary["FAIL"] == 0 else "err", f"7 关节一键自检完成: OK={summary['OK']} WARN={summary['WARN']} FAIL={summary['FAIL']}")
        return {"ok": summary["FAIL"] == 0, "source": scan_res["source"], "summary": summary, "items": items}

    def zero_motors(
        self,
        *,
        motor_ids: list[int],
        vendor: str = "robstride",
        channel: str = "can0",
        master_id: int = 0xFD,
        confirm_safe_pose: bool = False,
    ) -> dict[str, Any]:
        """Calibrate mechanical zero (set_zero_position + store_parameters) for one or all 7 joints."""
        if not confirm_safe_pose:
            raise ValueError("安全门禁：执行标零 (Zero + Save) 前必须勾选确认机械臂已稳固摆放至安全零位姿态")
        busy, reason = self._can_bus_busy_with_real_rt()
        if busy:
            raise RuntimeError(reason)
        if not motor_ids:
            raise ValueError("请至少指定一个电机 ID")

        v = vendor.lower()
        can_up = self._is_channel_up(channel)
        results: list[dict[str, Any]] = []
        all_ok = True
        with self._lock:
            if can_up and _mb is not None:
                with self._exclusive_real_can_access(channel):
                    prof_motors = {m.motor_id: m for m in self._profile().primary_robot().motors}
                    ctrl = self._open_controller(channel)
                    opened_motors: list[Any] = []
                    try:
                        for mid in motor_ids:
                            cfg_m = prof_motors.get(mid)
                            model = cfg_m.model if cfg_m else "rs-00"
                            m = self._add_vendor_motor(ctrl, v, mid, master_id, model)
                            opened_motors.append(m)
                            m.disable()
                            time.sleep(0.05)
                            m.set_zero_position()
                            time.sleep(0.03)
                            stored_ok = True
                            store_err = ""
                            try:
                                m.store_parameters()
                            except Exception as exc:
                                stored_ok = False
                                store_err = f"store_parameters failed: {exc}"
                            pos_after: float | None = None
                            if v == "robstride":
                                try:
                                    pos_after = float(m.robstride_get_param_f32(0x7019, 500))
                                except Exception as exc:
                                    stored_ok = False
                                    store_err = (store_err + "; " if store_err else "") + f"verify 0x7019 failed: {exc}"
                            else:
                                pos_after = 0.0
                            item_ok = bool(stored_ok and pos_after is not None and abs(pos_after) < 0.15)
                            if not item_ok:
                                all_ok = False
                            card = self._cards.get(f"{v}:{mid}")
                            if card and pos_after is not None:
                                card.pos_rad = pos_after
                                card.updated_ts = time.time()
                            results.append(
                                {
                                    "motor_id": mid,
                                    "ok": item_ok,
                                    "stored": stored_ok,
                                    "pos_after_rad": round(pos_after, 5) if pos_after is not None else None,
                                    "error": store_err,
                                    "source": "real_can",
                                }
                            )
                    finally:
                        _close_mb_handles(ctrl, opened_motors, disable_motors=False)
                source = "real_can"
            else:
                for mid in motor_ids:
                    key = f"{v}:{mid}"
                    card = self._cards.get(key)
                    if card is not None:
                        card.pos_rad = 0.0
                        card.vel_rad_s = 0.0
                        card.updated_ts = time.time()
                    results.append({"motor_id": mid, "ok": True, "stored": True, "pos_after_rad": 0.0, "source": "simulated_preview"})
                source = "simulated_preview"
            self._log("ok" if all_ok else "err", f"完成标零 (Zero + Save): IDs={motor_ids} ok={all_ok} ({source})")
            return {
                "ok": all_ok,
                "source": source,
                "zeroed_ids": list(motor_ids),
                "results": results,
                "motors": [c.to_dict() for c in sorted(self._cards.values(), key=lambda x: (x.vendor, x.motor_id))],
            }

    def set_motor_can_id(
        self,
        *,
        vendor: str = "robstride",
        channel: str = "can0",
        old_id: int,
        new_id: int,
        master_id: int = 0xFD,
        new_master_id: int | None = None,
        confirm_high_risk: bool = False,
    ) -> dict[str, Any]:
        """Reassign motor CAN ID and verify reachability on the new ID."""
        if not confirm_high_risk:
            raise ValueError("修改电机 CAN ID 属于高风险操作，请先确认总线上无 ID 冲突")
        if not (1 <= new_id <= 127) or not (1 <= old_id <= 127):
            raise ValueError("CAN ID 必须在 1..127 (0x01..0x7F) 范围内")
        busy, reason = self._can_bus_busy_with_real_rt()
        if busy:
            raise RuntimeError(reason)

        v = vendor.lower()
        target_master = new_master_id if new_master_id is not None else master_id
        can_up = self._is_channel_up(channel)
        verified = False
        with self._lock:
            old_card = self._cards.get(f"{v}:{old_id}")
            prof_m = next((pm for pm in self._profile().primary_robot().motors if pm.motor_id == old_id), None)
            use_model = old_card.model if old_card else (prof_m.model if prof_m else ("4310" if v == "damiao" else "rs-00"))
            if can_up and _mb is not None:
                with self._exclusive_real_can_access(channel):
                    ctrl = self._open_controller(channel)
                    opened_motors: list[Any] = []
                    try:
                        m = self._add_vendor_motor(ctrl, v, old_id, master_id, use_model)
                        opened_motors.append(m)
                        m.disable()
                        time.sleep(0.03)
                        if v == "robstride":
                            m.robstride_set_device_id(new_id)
                            time.sleep(0.08)
                            try:
                                m.store_parameters()
                            except Exception:
                                pass
                        elif v == "damiao":
                            m.write_register_u32(8, int(new_id))
                            if new_master_id is not None:
                                m.write_register_u32(7, int(new_master_id))
                            m.store_parameters()
                            verified = True
                        else:
                            raise ValueError(f"厂商 {v} 暂不支持在线修改 CAN ID")
                    finally:
                        _close_mb_handles(ctrl, opened_motors, disable_motors=False)

                    # Verify RobStride new CAN ID on a clean fresh Controller instance
                    if v == "robstride":
                        time.sleep(0.10)
                        ctrl_v = self._open_controller(channel)
                        v_motors: list[Any] = []
                        try:
                            m_new = ctrl_v.add_robstride_motor(new_id, target_master, use_model)
                            v_motors.append(m_new)
                            dev_id, _ = m_new.robstride_ping_host_id(target_master, 600)
                            verified = int(dev_id) == new_id
                        except Exception:
                            verified = False
                        finally:
                            _close_mb_handles(ctrl_v, v_motors, disable_motors=False)
                source = "real_can"
            else:
                verified = True
                source = "simulated_preview"

            old_key = f"{v}:{old_id}"
            new_key = f"{v}:{new_id}"
            existing = self._cards.pop(old_key, None)
            if existing is not None:
                existing.key = new_key
                existing.motor_id = new_id
                existing.master_id = target_master
                existing.updated_ts = time.time()
                self._cards[new_key] = existing
            self._log("ok", f"修改电机 CAN ID: 0x{old_id:02X} → 0x{new_id:02X} (verified={verified}, {source})")
            return {
                "ok": verified,
                "verified": verified,
                "source": source,
                "old_id": old_id,
                "new_id": new_id,
                "master_id": target_master,
                "motors": [c.to_dict() for c in sorted(self._cards.values(), key=lambda x: (x.vendor, x.motor_id))],
            }

    def read_param(
        self,
        *,
        vendor: str = "robstride",
        channel: str = "can0",
        motor_id: int,
        master_id: int = 0xFD,
        param_addr: int,
        data_type: str = "f32",
    ) -> dict[str, Any]:
        busy, reason = self._can_bus_busy_with_real_rt()
        if busy:
            raise RuntimeError(reason)
        v = vendor.lower()
        can_up = self._is_channel_up(channel)
        with self._lock:
            card = self._cards.get(f"{v}:{motor_id}")
            if can_up and _mb is not None:
                with self._exclusive_real_can_access(channel):
                    ctrl = self._open_controller(channel)
                    opened_motors: list[Any] = []
                    try:
                        m = self._add_vendor_motor(ctrl, v, motor_id, master_id, card.model if card else "rs-00")
                        opened_motors.append(m)
                        if v == "robstride":
                            val = self._read_rs_param_typed(m, param_addr, data_type, 800)
                        elif v == "damiao":
                            val = (
                                float(m.get_register_f32(param_addr, 800))
                                if data_type == "f32"
                                else int(m.get_register_u32(param_addr, 800))
                            )
                        else:
                            raise ValueError(f"厂商 {v} 不支持参数表读取")
                    finally:
                        _close_mb_handles(ctrl, opened_motors, disable_motors=False)
                source = "real_can"
            else:
                # Return accurate live/cached simulated parameter value
                _cat = get_damiao_register_catalog() if v == "damiao" else ROBSTRIDE_PARAM_CATALOG
                name = next((p["name"] for p in _cat if p["addr"] == param_addr), f"0x{param_addr:04X}")
                if v == "robstride" and card is not None and param_addr == 0x7019:
                    val = round(card.pos_rad, 5)
                elif v == "robstride" and card is not None and param_addr == 0x701B:
                    val = round(card.vel_rad_s, 4)
                elif v == "robstride" and card is not None and param_addr == 0x701C:
                    val = round(card.vbus_v, 2)
                elif card is not None and name in card.params:
                    val = card.params[name]
                else:
                    val = 0.0 if data_type == "f32" else 0
                source = "simulated_preview"
            self._log("info", f"读取参数 {v} ID=0x{motor_id:02X} addr=0x{param_addr:X} ({data_type}) = {val} [{source}]")
            return {
                "ok": True,
                "source": source,
                "motor_id": motor_id,
                "param_addr": param_addr,
                "param_hex": f"0x{param_addr:04X}" if v == "robstride" else str(param_addr),
                "data_type": data_type,
                "value": val,
            }

    def write_param(
        self,
        *,
        vendor: str = "robstride",
        channel: str = "can0",
        motor_id: int,
        master_id: int = 0xFD,
        param_addr: int,
        data_type: str = "f32",
        value: float,
        store: bool = False,
        confirm_high_risk: bool = False,
    ) -> dict[str, Any]:
        if not confirm_high_risk:
            raise ValueError("写入电机底层寄存器属于高风险操作，请先在界面开启高级模式并确认风险")
        busy, reason = self._can_bus_busy_with_real_rt()
        if busy:
            raise RuntimeError(reason)
        v = vendor.lower()
        spec = next((p for p in ROBSTRIDE_PARAM_CATALOG if p["addr"] == param_addr), None) if v == "robstride" else None
        if spec and spec["access"] == "RO":
            raise ValueError(f"参数 {spec['name']} ({spec['id']}) 为只读遥测项，禁止写入")

        can_up = self._is_channel_up(channel)
        if can_up and _mb is not None and (not spec or param_addr in {0x7005,0x7006,0x700A,0x7016,0x701D}):
            raise RuntimeError("禁止通过诊断寄存器直接设置运动目标、模式或位置基准")
        with self._lock:
            card = self._cards.get(f"{v}:{motor_id}")
            if can_up and _mb is not None:
                with self._exclusive_real_can_access(channel):
                    ctrl = self._open_controller(channel)
                    opened_motors: list[Any] = []
                    try:
                        m = self._add_vendor_motor(ctrl, v, motor_id, master_id, card.model if card else "rs-00")
                        opened_motors.append(m)
                        if v == "robstride":
                            self._write_rs_param_typed(m, param_addr, data_type, value)
                        elif v == "damiao":
                            if data_type == "f32":
                                m.write_register_f32(param_addr, float(value))
                            else:
                                m.write_register_u32(param_addr, int(value))
                        if store:
                            m.store_parameters()
                        if card is not None and spec is not None:
                            card.params[spec["name"]] = float(value) if data_type == "f32" else int(value)
                    finally:
                        _close_mb_handles(ctrl, opened_motors, disable_motors=False)
                source = "real_can"
            else:
                if card is not None and spec is not None:
                    card.params[spec["name"]] = float(value) if data_type == "f32" else int(value)
                source = "simulated_preview"
            self._log(
                "ok",
                f"写入参数 {v} ID=0x{motor_id:02X} addr=0x{param_addr:X} = {value} (store={store}, {source})",
            )
            return {"ok": True, "source": source, "motor_id": motor_id, "param_addr": param_addr, "value": value, "stored": store}

    def motor_action(
        self,
        *,
        action: str,
        vendor: str = "robstride",
        channel: str = "can0",
        motor_id: int,
        master_id: int = 0xFD,
        mode: str = "mit",
        target_pos: float = 0.0,
        target_vel: float = 0.0,
        kp: float = 20.0,
        kd: float = 2.0,
        tau: float = 0.0,
    ) -> dict[str, Any]:
        """Execute safe single-motor actions: refresh, fault_report, clear_fault, store_params, disable, stop, test_step."""
        v = vendor.lower()
        key = f"{v}:{motor_id}"
        busy, reason = self._can_bus_busy_with_real_rt()
        # NEVER open a second Controller("can0") while L0 real RT holds enabled 48V motors!
        # Route read-only refresh / fault_report through L0 cached telemetry snapshot instead.
        if busy:
            if action in ("refresh", "fault_report"):
                bridge = self._get_bridge() if self._get_bridge else None
                try:
                    snap = bridge.get_motor_telemetry_snapshot() if bridge else None
                except (OSError, ValueError) as exc:
                    raise RuntimeError("实时遥测不可用，请刷新确认") from exc
                if not snap or not snap.get("ok") or not snap.get("motors_enabled"):
                    raise RuntimeError("缺少有效的实时电机反馈")
                with self._lock:
                    card = self._cards.get(key)
                    if card is None:
                        self.add_manual_card(vendor=v, motor_id=motor_id, master_id=master_id)
                        card = self._cards[key]
                    if snap and snap.get("ok") and v == "robstride":
                        idx = motor_id - 1
                        if 0 <= idx < 6:
                            card.pos_rad = float(snap["q_act_rad"][idx])
                            card.vel_rad_s = float(snap["dq_act_rad_s"][idx])
                            card.torq_nm = float(snap["tau_act_nm"][idx])
                            card.t_mos_c = float(snap["t_mos_c"][idx])
                        elif idx == 6:
                            card.pos_rad = float(snap["gripper_deg"] * 3.141592653589793 / 180.0)
                            card.torq_nm = float(snap["gripper_torque_nm"])
                            if len(snap["t_mos_c"]) > 6:
                                card.t_mos_c = float(snap["t_mos_c"][6])
                        card.online = True
                        card.enabled = bool(snap.get("motors_enabled", True))
                        card.source = "rt_telemetry"
                        card.status_name = "ENABLED (L0 RT)" if card.enabled else "READY / IDLE"
                        card.updated_ts = time.time()
                    self._log("info", f"通过 L0 实时遥测只读刷新 {v} ID=0x{motor_id:02X}（严禁抢占在运 can0）")
                    return {"ok": True, "action": action, "source": "rt_telemetry", "motor": card.to_dict()}
            raise RuntimeError(reason)

        can_up = self._is_channel_up(channel)
        with self._lock:
            card = self._cards.get(key)
            if card is None:
                self.add_manual_card(vendor=v, motor_id=motor_id, master_id=master_id)
                card = self._cards[key]

            # Safety ceiling: cap single-motor test velocity to <= 0.50 rad/s and clamp to joint limits
            lo, hi = card.limits_rad
            safe_pos = max(lo, min(hi, float(target_pos)))
            safe_vel = max(-0.50, min(0.50, float(target_vel)))

            if can_up and _mb is not None:
                with self._exclusive_real_can_access(channel):
                    ctrl = self._open_controller(channel)
                    opened_motors: list[Any] = []
                    try:
                        m = self._add_vendor_motor(ctrl, v, motor_id, master_id, card.model)
                        opened_motors.append(m)
                        if action == "ping":
                            if v == "robstride":
                                dev_id, resp_id = m.robstride_ping_host_id(master_id, 500)
                                card.motor_id = int(dev_id or motor_id)
                                card.mcu_id = f"0x{int(resp_id):02X}"
                            else:
                                m.request_feedback()
                                time.sleep(0.03)
                                ctrl.poll_feedback_once()
                            card.online = True
                            card.source = "real_can"
                        elif action == "refresh":
                            m.request_feedback()
                            time.sleep(0.03)
                            ctrl.poll_feedback_once()
                            st = m.get_state()
                            if st:
                                card.pos_rad = float(st.pos)
                                card.vel_rad_s = float(st.vel)
                                card.torq_nm = float(st.torq)
                                card.t_mos_c = float(st.t_mos)
                                card.t_rotor_c = float(st.t_rotor)
                                card.status_code = int(st.status_code)
                                card.status_name = _STATUS_CODE_NAMES.get(card.status_code, f"CODE_{card.status_code}")
                            if v == "robstride":
                                try:
                                    card.pos_rad = float(m.robstride_get_param_f32_host_id(0x7019, master_id, 50))
                                    card.vbus_v = float(m.robstride_get_param_f32_host_id(0x701C, master_id, 50))
                                    card.vbus_read = time.monotonic()
                                    fb, wb = m.robstride_get_fault_report()
                                    card.fault_read = time.monotonic()
                                    card.fault_bits, card.warning_bits = int(fb), int(wb)
                                    card.fault_messages = decode_robstride_faults(fb, wb)
                                except Exception as exc:
                                    raise RuntimeError(f"电机 ID {motor_id} 未返回完整遥测，请检查通信") from exc
                            card.online = True
                            card.source = "real_can"
                        elif action == "fault_report":
                            if v == "robstride":
                                fb, wb = m.robstride_get_fault_report()
                                card.fault_read = time.monotonic()
                                card.fault_bits, card.warning_bits = int(fb), int(wb)
                                card.fault_messages = decode_robstride_faults(fb, wb)
                        elif action == "clear_fault":
                            m.clear_error()
                            card.fault_bits = 0
                            card.warning_bits = 0
                            card.fault_messages = []
                        elif action == "store_params":
                            m.store_parameters()
                        elif action in ("enable", "move"):
                            raise RuntimeError("单电机缺少全臂反馈，禁止绕过 RT 整机安全保护")
                        elif action in ("disable", "stop"):
                            m.disable()
                            card.enabled = False
                            card.status_code = 0
                            card.status_name = "READY / IDLE"
                        elif action == "ensure_mode":
                            mode_map = {"mit": _mb.Mode.MIT, "pos_vel": _mb.Mode.POS_VEL, "vel": _mb.Mode.VEL, "force_pos": _mb.Mode.FORCE_POS}
                            m.ensure_mode(mode_map.get(mode, _mb.Mode.MIT), 1000)
                            card.run_mode = mode
                    finally:
                        # NEVER call ctrl.shutdown() here (it sends disable_all even on read-only/enable ops!)
                        _close_mb_handles(ctrl, opened_motors, disable_motors=False)
                source = "real_can"
            else:
                if action == "ping":
                    card.online = True
                elif action == "clear_fault":
                    card.fault_bits = 0
                    card.warning_bits = 0
                    card.fault_messages = []
                elif action in ("disable", "stop"):
                    card.enabled = False
                    card.vel_rad_s = 0.0
                    card.status_code = 0
                    card.status_name = "READY / IDLE"
                elif action == "enable":
                    card.enabled = True
                    card.status_code = 1
                    card.status_name = "ENABLED"
                elif action == "ensure_mode":
                    card.run_mode = mode
                elif action == "move":
                    card.enabled = True
                    card.pos_rad = safe_pos
                    card.vel_rad_s = 0.0
                    card.status_code = 1
                    card.status_name = "ENABLED"
                source = "simulated_preview"

            card.updated_ts = time.time()
            self._log("ok", f"电机动作 {action} -> {v} ID=0x{motor_id:02X} ({source})")
            return {"ok": True, "action": action, "source": source, "motor": card.to_dict()}

    def export_params_tsv(self) -> str:
        """Export all 7 B601-RS joint parameters as MotorBridge Studio compatible TSV."""
        with self._lock:
            self._sync_simulated_from_belief()
            headers = ["joint", "motor_id", "model", *[p[0] for p in TSV_ROBSTRIDE_PARAMS]]
            lines = ["\t".join(headers)]
            for m in self._profile().primary_robot().motors:
                card = self._cards.get(f"robstride:{m.motor_id}")
                params = card.params if card else B601_DEFAULT_ROBSTRIDE_PARAMS.get(m.model, {})
                row = [
                    m.name,
                    f"0x{m.motor_id:02X}",
                    m.model,
                    *[str(params.get(pname, "")) for pname, _, _ in TSV_ROBSTRIDE_PARAMS],
                ]
                lines.append("\t".join(row))
            return "\n".join(lines) + "\n"

    def import_params_tsv(
        self,
        tsv_text: str,
        *,
        channel: str = "can0",
        confirm_high_risk: bool = False,
        force_write: bool = False,
    ) -> dict[str, Any]:
        """Parse exported TSV, batch-write differing parameters per motor, and store once per motor."""
        if not confirm_high_risk:
            raise ValueError("导入参数表会向电机写入底层参数，请先确认高风险操作")
        busy, reason = self._can_bus_busy_with_real_rt()
        if busy:
            raise RuntimeError(reason)
        lines = [ln.strip() for ln in tsv_text.splitlines() if ln.strip()]
        if len(lines) < 2:
            raise ValueError("TSV 格式无效：至少需要表头与一行电机参数")
        headers = lines[0].split("\t")
        if "motor_id" not in headers:
            raise ValueError("TSV 缺少必需列 motor_id")

        param_meta = {pname: (addr, dtype) for pname, addr, dtype in TSV_ROBSTRIDE_PARAMS}
        pending_by_motor: dict[int, list[tuple[str, int, str, float | int, Any]]] = {}
        skipped = 0
        for row_str in lines[1:]:
            cols = row_str.split("\t")
            row = {headers[i]: cols[i] for i in range(min(len(headers), len(cols)))}
            mid = int(row["motor_id"], 0)
            card = self._cards.get(f"robstride:{mid}")
            cur_params = card.params if card else {}
            for pname, (addr, dtype) in param_meta.items():
                raw_v = row.get(pname, "").strip()
                if not raw_v:
                    continue
                target_v: float | int = float(raw_v) if dtype == "f32" else int(float(raw_v))
                cur_v = cur_params.get(pname)
                if not force_write and cur_v is not None and abs(float(cur_v) - float(target_v)) < 1e-5:
                    skipped += 1
                    continue
                pending_by_motor.setdefault(mid, []).append((pname, addr, dtype, target_v, cur_v))

        applied: list[dict[str, Any]] = []
        can_up = self._is_channel_up(channel)
        host_id = self._profile().primary_robot().host_id
        prof_motors = {m.motor_id: m for m in self._profile().primary_robot().motors}

        with self._lock:
            if can_up and _mb is not None and pending_by_motor:
                with self._exclusive_real_can_access(channel):
                    ctrl = self._open_controller(channel)
                    opened_motors: list[Any] = []
                    try:
                        for mid, writes in pending_by_motor.items():
                            cfg_m = prof_motors.get(mid)
                            card = self._cards.get(f"robstride:{mid}")
                            model = card.model if card else (cfg_m.model if cfg_m else "rs-00")
                            m = self._add_vendor_motor(ctrl, "robstride", mid, host_id, model)
                            opened_motors.append(m)
                            for pname, addr, dtype, target_v, cur_v in writes:
                                self._write_rs_param_typed(m, addr, dtype, float(target_v))
                                if card is not None:
                                    card.params[pname] = target_v
                                applied.append({"motor_id": mid, "param": pname, "old": cur_v, "new": target_v})
                            m.store_parameters()
                    finally:
                        _close_mb_handles(ctrl, opened_motors, disable_motors=False)
            else:
                for mid, writes in pending_by_motor.items():
                    card = self._cards.get(f"robstride:{mid}")
                    for pname, _addr, _dtype, target_v, cur_v in writes:
                        if card is not None:
                            card.params[pname] = target_v
                        applied.append({"motor_id": mid, "param": pname, "old": cur_v, "new": target_v})

        self._log("ok", f"TSV 参数差异导入完成：更新 {len(applied)} 项，跳过未变化 {skipped} 项")
        return {"ok": True, "updated_count": len(applied), "skipped_count": skipped, "changes": applied}

    def write_default_params(self, *, channel: str = "can0", confirm_high_risk: bool = False) -> dict[str, Any]:
        """Write B601-RS safe factory-default RobStride parameters across all 7 joints."""
        if not confirm_high_risk:
            raise ValueError("写入默认参数属于高风险操作，请先确认")
        tsv_lines = ["\t".join(["joint", "motor_id", "model", *[p[0] for p in TSV_ROBSTRIDE_PARAMS]])]
        for m in self._profile().primary_robot().motors:
            defs = B601_DEFAULT_ROBSTRIDE_PARAMS.get(m.model, B601_DEFAULT_ROBSTRIDE_PARAMS["rs-00"])
            tsv_lines.append(
                "\t".join([m.name, f"0x{m.motor_id:02X}", m.model, *[str(defs[p[0]]) for p in TSV_ROBSTRIDE_PARAMS]])
            )
        return self.import_params_tsv("\n".join(tsv_lines), channel=channel, confirm_high_risk=True, force_write=True)
