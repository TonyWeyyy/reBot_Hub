"""DFRobot SEN0705 Modbus RTU dual-finger 4x8 tactile driver (CH343P / CP2102 USB-TTL & RS-485).

Wire protocol matches official DFRobot_TactileSensor (V1.0.0) & verified physical hardware:
- Function Code 0x04 (Read Input Registers):
  - 0x0000: VID (0x3343)
  - 0x0001: PID
  - 0x0005: Firmware version
  - 0x0006: Device state (1 = OK)
  - 0x0007..0x0026: 32 x uint16 ADC readings (4x8 matrix, row order reversed `[::-1, :]`)
  - 0x002B: Model (0 = 4x8 SEN0705, 1 = 6x6 SEN0704)
- Function Code 0x10 (Write Multiple Holding Registers, little-endian `<H` per register):
  - 0x0006: Hardware noise threshold [0..4095]
  - 0x0008: Sample rate (0 = 20 Hz, 1 = 50 Hz)

Hardware topology:
- Dual WCH CH343P USB-TTL mode (v2.0 standard B601-RS rig, `1a86:55d3`, `/dev/ttyACM*`):
  `/dev/tactile_left` (addr 1) + `/dev/tactile_right` (addr 1).
- Dual legacy CP2102 / FTDI / CH340 USB-TTL mode (`/dev/ttyUSB*`):
  `/dev/tactile_left` (addr 1) + `/dev/tactile_right` (addr 1).
- Legacy single-bus RS-485 mode: single `port` with `left_slave_id=1`, `right_slave_id=2`.
"""

from __future__ import annotations

import struct
import threading
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path
from typing import Any

import numpy as np
import serial

from .base import BaseTactileDriver

FC_READ_INPUT_REGISTERS = 0x04
FC_WRITE_MULTIPLE_REGISTERS = 0x10

INPUTREG_VID = 0x0000
INPUTREG_PID = 0x0001
INPUTREG_VERSION = 0x0005
INPUTREG_DEVSTATE = 0x0006
INPUTREG_GETDATAS = 0x0007
INPUTREG_MODEL = 0x002B

HOLDINGREG_THLD = 0x0006
HOLDINGREG_SAMPLE_RATE = 0x0008

# Known USB-to-TTL serial adapters used with DFRobot SEN0705 tactile fingers (CH343P preferred).
# Intentionally excludes Yahboom CI1302 voice module (1a86:7522) and USB camera CDC endpoints (2bdf:*).
KNOWN_USB_TTL_ADAPTERS: dict[tuple[int, int], str] = {
    (0x1A86, 0x55D3): "CH343P",
    (0x1A86, 0x55D4): "CH9102",
    (0x1A86, 0x7523): "CH340/CH341",
    (0x10C4, 0xEA60): "CP2102",
    (0x0403, 0x6001): "FT232",
    (0x0403, 0x6015): "FT231X",
}

_CH343P_VID_PID = (0x1A86, 0x55D3)
_YAHBOOM_VOICE_VID_PID = (0x1A86, 0x7522)
_CAMERA_CDC_VIDS = {0x2BDF, 0x2BC5}


def identify_tactile_adapter(vid: int | None, pid: int | None) -> str | None:
    """Return human-readable USB-TTL adapter chip name (e.g. 'CH343P', 'CP2102') if recognized."""
    if vid is None or pid is None:
        return None
    return KNOWN_USB_TTL_ADAPTERS.get((int(vid), int(pid)))


def _resolve_symlink_map(directory: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    root = Path(directory)
    if not root.is_dir():
        return mapping
    for entry in sorted(root.iterdir()):
        try:
            mapping[str(entry.resolve())] = str(entry)
        except OSError:
            continue
    return mapping


def inspect_tactile_serial_ports() -> list[dict[str, Any]]:
    """Return metadata for USB serial ports, tagging CH343P/CP2102 chips and excluding cameras/voice."""
    by_id_map = _resolve_symlink_map("/dev/serial/by-id")
    by_path_map = _resolve_symlink_map("/dev/serial/by-path")
    out: list[dict[str, Any]] = []
    try:
        from serial.tools import list_ports  # type: ignore

        for p in sorted(list_ports.comports(), key=lambda x: str(x.device)):
            if p.vid is None:
                continue
            dev = str(p.device)
            real_dev = str(Path(dev).resolve()) if Path(dev).exists() else dev
            desc = str(p.description or "")
            desc_l = desc.lower()
            vid, pid = int(p.vid), int(p.pid) if p.pid is not None else None
            chip = identify_tactile_adapter(vid, pid)
            is_voice = (vid, pid) == _YAHBOOM_VOICE_VID_PID
            is_camera = (vid in _CAMERA_CDC_VIDS) or ("camera" in desc_l) or ("webcam" in desc_l)
            out.append(
                {
                    "device": dev,
                    "realpath": real_dev,
                    "vid": vid,
                    "pid": pid,
                    "chip": chip,
                    "serial": str(p.serial_number) if p.serial_number else None,
                    "location": str(p.location) if p.location else None,
                    "description": desc,
                    "by_id": by_id_map.get(real_dev),
                    "by_path": by_path_map.get(real_dev),
                    "is_tactile_candidate": bool(chip is not None and not is_voice and not is_camera),
                    "is_voice": is_voice,
                    "is_camera": is_camera,
                }
            )
    except Exception:
        pass
    return out


def _lookup_port_chip(path: str) -> tuple[str, str | None]:
    """Return `(resolved_realpath, chip_name)` for a serial path or udev symlink."""
    try:
        real_dev = str(Path(path).resolve()) if Path(path).exists() else path
    except OSError:
        real_dev = path
    for info in inspect_tactile_serial_ports():
        if info["device"] == real_dev or info["realpath"] == real_dev:
            return real_dev, info["chip"]
    return real_dev, None


def generate_tactile_udev_rules(
    left_info: dict[str, Any] | None = None,
    right_info: dict[str, Any] | None = None,
    *,
    left_symlink: str = "tactile_left",
    right_symlink: str = "tactile_right",
) -> str:
    """Generate `/etc/udev/rules.d/99-rebot-tactile.rules` with ModemManager ignore flags for CH343P."""
    if left_info is None and right_info is None:
        raise ValueError("Provide at least one of left_info or right_info")
    dup_serial = (
        left_info is not None
        and right_info is not None
        and left_info.get("serial")
        and left_info.get("serial") == right_info.get("serial")
    )
    prefer_serial = not dup_serial

    def _rule_line(info: dict[str, Any], symlink: str) -> str:
        clauses = ['SUBSYSTEM=="tty"']
        if info.get("vid") is not None:
            clauses.append(f'ATTRS{{idVendor}}=="{int(info["vid"]):04x}"')
        if info.get("pid") is not None:
            clauses.append(f'ATTRS{{idProduct}}=="{int(info["pid"]):04x}"')
        if prefer_serial and info.get("serial"):
            clauses.append(f'ATTRS{{serial}}=="{info["serial"]}"')
        elif info.get("by_path"):
            id_path = Path(str(info["by_path"])).name
            if "-port" in id_path:
                id_path = id_path.rsplit("-port", 1)[0]
            clauses.append(f'ENV{{ID_PATH}}=="{id_path}"')
        elif info.get("location"):
            clauses.append(f'KERNELS=="{info["location"]}"')
        clauses.append('ENV{ID_MM_DEVICE_IGNORE}="1"')
        clauses.append('ENV{ID_MM_PORT_IGNORE}="1"')
        clauses.append(f'SYMLINK+="{symlink}"')
        clauses.append('MODE="0666"')
        return ", ".join(clauses)

    lines = [
        "# Persistent udev symlinks for reBot B601-RS DFRobot SEN0705 tactile fingers (CH343P / CP2102)",
        "# Install: sudo tee /etc/udev/rules.d/99-rebot-tactile.rules && sudo udevadm control --reload-rules && sudo udevadm trigger && sudo udevadm settle",
    ]
    if left_info is not None:
        lines.append(f"# Left finger ({left_info.get('chip') or 'USB-TTL'} currently {left_info.get('device')})")
        lines.append(_rule_line(left_info, left_symlink))
    if right_info is not None:
        lines.append(f"# Right finger ({right_info.get('chip') or 'USB-TTL'} currently {right_info.get('device')})")
        lines.append(_rule_line(right_info, right_symlink))
    return "\n".join(lines) + "\n"


def _crc16_modbus(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc >> 1) ^ 0xA001) if (crc & 1) else (crc >> 1)
    return crc & 0xFFFF


def discover_sen0705_ports() -> tuple[str | None, str | None]:
    """Return `(left_port, right_port)` preferring `/dev/tactile_left` & `/dev/tactile_right`, then CH343P -> legacy USB-TTL."""
    l_sym = Path("/dev/tactile_left")
    r_sym = Path("/dev/tactile_right")
    if l_sym.exists() or r_sym.exists():
        return (str(l_sym) if l_sym.exists() else None, str(r_sym) if r_sym.exists() else None)

    # Fallback: prefer native WCH CH343P (1a86:55d3, /dev/ttyACM*), then other known USB-TTL bridges (CP2102/CH9102/FTDI/CH340).
    # Never grab Yahboom voice module (1a86:7522) or USB camera CDC endpoints (2bdf:*).
    ports = [p for p in inspect_tactile_serial_ports() if p["is_tactile_candidate"]]
    ch343_ports = sorted(
        (p for p in ports if (p["vid"], p["pid"]) == _CH343P_VID_PID),
        key=lambda p: (p["serial"] or "", p["device"]),
    )
    selected = ch343_ports if ch343_ports else sorted(ports, key=lambda p: (p["serial"] or "", p["device"]))
    if len(selected) >= 2:
        return (str(selected[0]["device"]), str(selected[1]["device"]))
    if len(selected) == 1:
        return (str(selected[0]["device"]), None)
    return (None, None)


class SEN0705TactileDriver(BaseTactileDriver):
    """50 Hz Modbus RTU reader for dual DFRobot SEN0705 4x8 flexible pressure arrays."""

    def __init__(
        self,
        port: str = "/dev/tactile_left",
        baudrate: int = 115200,
        left_slave_id: int = 1,
        right_slave_id: int = 2,
        start_reg: int = INPUTREG_GETDATAS,
        timeout_s: float = 0.12,
        *,
        left_port: str | None = None,
        right_port: str | None = None,
        sample_rate_hz: int = 50,
        threshold: int | None = 20,
        verify_model: bool = True,
        left_gain: float = 1.0,
        right_gain: float = 1.0,
        left_flip_length: bool = False,
        left_flip_width: bool = False,
        right_flip_length: bool = False,
        right_flip_width: bool = False,
    ) -> None:
        self.port = port
        self.left_port = (left_port or "").strip()
        self.right_port = (right_port or "").strip()
        self.baudrate = int(baudrate)
        self.left_id = int(left_slave_id)
        self.right_id = int(right_slave_id)
        self.start_reg = int(start_reg)
        self.timeout_s = float(timeout_s)
        self.sample_rate_hz = int(sample_rate_hz)
        self.threshold = threshold
        self.verify_model = bool(verify_model)
        self.left_gain = float(left_gain)
        self.right_gain = float(right_gain)
        self.left_flip_length = bool(left_flip_length)
        self.left_flip_width = bool(left_flip_width)
        self.right_flip_length = bool(right_flip_length)
        self.right_flip_width = bool(right_flip_width)

        self._ser: Any = None  # Legacy/single-bus handle (or primary handle in dual-port mode)
        self._ser_left: Any = None
        self._ser_right: Any = None
        self._dual_port_mode: bool = False
        self._pair_lock = threading.RLock()
        self._workers = None
        self._previous_pair = None
        self.pair_skew_ms = 0.
        self.last_raw_changed = True
        self.effective_hz = 50.
        self.active_ports: dict[str, str] = {}
        self.resolved_ports: dict[str, str] = {}
        self.adapter_chips: dict[str, str] = {}
        self.device_info: dict[str, dict[str, int]] = {}

        self._baseline_l = np.zeros((4, 8), dtype=np.float32)
        self._baseline_r = np.zeros((4, 8), dtype=np.float32)
        self._last_l = np.zeros((4, 8), dtype=np.float32)
        self._last_r = np.zeros((4, 8), dtype=np.float32)
        self._consecutive_failures = 0
        self._max_consecutive_failures = 8
        self._has_ever_read = False
        self.last_pair_complete = False
        self.last_error_detail: str = ""
        self._last_io_error: str = ""

    def _any_serial_open(self) -> bool:
        for s in (self._ser_left, self._ser_right, self._ser):
            if s is not None and bool(getattr(s, "is_open", True)):
                return True
        return False

    @property
    def pair_skew_limit_ms(self) -> float:
        """Allow normal Linux USB/GPU scheduling jitter between dual CH343P 100 Hz threads."""
        if float(self.effective_hz) >= 80.0:
            return 25.0
        return float(max(20.0, 1000.0 / max(1.0, float(self.effective_hz))))

    def set_gains(self, left_gain: float, right_gain: float) -> None:
        lg = float(left_gain)
        rg = float(right_gain)
        if not (np.isfinite(lg) and np.isfinite(rg) and 0.35 <= lg <= 2.5 and 0.35 <= rg <= 2.5):
            raise ValueError(f"触觉增益超出安全范围 [0.35, 2.5]: left={lg}, right={rg}")
        with self._pair_lock:
            self.left_gain = lg
            self.right_gain = rg

    @property
    def is_healthy(self) -> bool:
        limit = self._max_consecutive_failures if self._has_ever_read else min(4, self._max_consecutive_failures)
        return self._any_serial_open() and self._consecutive_failures < limit

    def _read_exact(self, ser: Any, nbytes: int) -> bytes:
        buf = bytearray()
        deadline = time.monotonic() + max(0.02, self.timeout_s)
        while len(buf) < nbytes:
            chunk = ser.read(nbytes - len(buf))
            if chunk:
                buf.extend(chunk)
            elif time.monotonic() >= deadline:
                break
        return bytes(buf)

    def _read_input_regs(self, ser: Any, slave_id: int, start_reg: int, count: int) -> list[int] | None:
        if ser is None or not bool(getattr(ser, "is_open", True)):
            self._last_io_error = f"slave={slave_id}:serial_not_open"
            self.last_error_detail = self._last_io_error
            return None
        req = struct.pack(">BBHH", slave_id, FC_READ_INPUT_REGISTERS, start_reg, count)
        frame = req + struct.pack("<H", _crc16_modbus(req))
        try:
            ser.reset_input_buffer()
            ser.write(frame)
            if hasattr(ser, "flush"):
                ser.flush()
            hdr = self._read_exact(ser, 3)
            if len(hdr) != 3:
                self._last_io_error = f"slave={slave_id}:short_header(len={len(hdr)})"
                self.last_error_detail = self._last_io_error
                return None
            if hdr[0] != slave_id:
                self._last_io_error = f"slave={slave_id}:bad_addr(got={hdr[0]})"
                self.last_error_detail = self._last_io_error
                return None
            # Handle 5-byte Modbus RTU exception response cleanly (0x84 or legacy 0x83)
            if hdr[1] in (FC_READ_INPUT_REGISTERS | 0x80, 0x03 | 0x80):
                self._read_exact(ser, 2)
                self._last_io_error = f"slave={slave_id}:modbus_exc(fc=0x{hdr[1]:02x})"
                self.last_error_detail = self._last_io_error
                return None
            expected_bytes = count * 2
            if hdr[1] != FC_READ_INPUT_REGISTERS or hdr[2] != expected_bytes:
                self._last_io_error = f"slave={slave_id}:bad_header(fc=0x{hdr[1]:02x},len={hdr[2]})"
                self.last_error_detail = self._last_io_error
                return None
            body = self._read_exact(ser, expected_bytes + 2)
            if len(body) != expected_bytes + 2:
                self._last_io_error = f"slave={slave_id}:short_body(len={len(body)}/{expected_bytes + 2})"
                self.last_error_detail = self._last_io_error
                return None
            resp = hdr + body
            if struct.unpack("<H", resp[-2:])[0] != _crc16_modbus(resp[:-2]):
                self._last_io_error = f"slave={slave_id}:crc_mismatch"
                self.last_error_detail = self._last_io_error
                return None
            return list(struct.unpack(f">{count}H", resp[3 : 3 + expected_bytes]))
        except (serial.SerialException, OSError) as exc:
            self._last_io_error = f"slave={slave_id}:serial_error({exc})"
            self.last_error_detail = self._last_io_error
            try:
                if hasattr(ser, "reset_output_buffer"):
                    ser.reset_output_buffer()
            except Exception:
                pass
            try:
                ser.close()
            except Exception:
                pass
            if ser is self._ser_left:
                self._ser_left = None
                self.active_ports.pop("left", None)
            elif ser is self._ser_right:
                self._ser_right = None
                self.active_ports.pop("right", None)
            elif ser is self._ser:
                self._ser = None
                self.active_ports.pop("bus", None)
            if self._ser_left is None and self._ser_right is None and self._ser is None:
                self._consecutive_failures = self._max_consecutive_failures
            return None

    def _write_holding_le16(self, ser: Any, slave_id: int, start_reg: int, value: int) -> bool:
        if ser is None or not bool(getattr(ser, "is_open", True)):
            return False
        header = struct.pack(">BBHHB", slave_id, FC_WRITE_MULTIPLE_REGISTERS, start_reg, 1, 2)
        body = struct.pack("<H", int(value) & 0xFFFF)
        frame = header + body + struct.pack("<H", _crc16_modbus(header + body))
        try:
            ser.reset_input_buffer()
            ser.write(frame)
            if hasattr(ser, "flush"):
                ser.flush()
            resp = self._read_exact(ser, 8)
            time.sleep(0.02)
            return len(resp) == 8 and resp[:6] == header[:6] and struct.unpack("<H", resp[-2:])[0] == _crc16_modbus(resp[:-2])
        except (serial.SerialException, OSError):
            return False

    def _configure_sensor(self, ser: Any, slave_id: int, side: str) -> bool:
        time.sleep(0.05)
        ser.reset_input_buffer()
        info: dict[str, int] = {}
        if self.verify_model:
            mdl: list[int] | None = None
            # Retry once in case a newly opened CH343P CDC-ACM buffer had stale startup/AT bytes
            for attempt in range(2):
                mdl = self._read_input_regs(ser, slave_id, INPUTREG_MODEL, 1)
                if mdl is not None and mdl[0] == 0:
                    break
                if attempt == 0:
                    time.sleep(0.04)
                    ser.reset_input_buffer()
            if mdl is None or mdl[0] != 0:
                return False
            info["model"] = mdl[0]
        vid = self._read_input_regs(ser, slave_id, INPUTREG_VID, 1)
        pid = self._read_input_regs(ser, slave_id, INPUTREG_PID, 1)
        ver = self._read_input_regs(ser, slave_id, INPUTREG_VERSION, 1)
        if vid:
            info["vid"] = vid[0]
        if pid:
            info["pid"] = pid[0]
        if ver:
            info["version"] = ver[0]
        self.device_info[side] = info

        # Set 50 Hz scan rate & hardware noise threshold (non-fatal if device is busy)
        rate_code = 1 if self.sample_rate_hz >= 50 else 0
        rate_ok = self._write_holding_le16(ser, slave_id, HOLDINGREG_SAMPLE_RATE, rate_code)
        threshold_ok = False
        if self.threshold is not None:
            threshold_ok = self._write_holding_le16(ser, slave_id, HOLDINGREG_THLD, max(0, min(4095, int(self.threshold))))
        return not getattr(self, "require_v13", False) or (rate_ok and threshold_ok and self.verify_model)

    def _resolve_target_ports(self) -> tuple[str | None, str | None, bool]:
        """Resolve whether to open dual independent USB-TTL ports or a single shared bus port."""
        if self.left_port or self.right_port:
            lp = self.left_port if (self.left_port and Path(self.left_port).exists()) else None
            rp = self.right_port if (self.right_port and Path(self.right_port).exists()) else None
            if lp or rp:
                return (lp, rp, True)
            # If configured symlink absent, try CH343P/USB-TTL auto-discovery only if configured paths are default tactile symlinks
            if self.left_port in ("", "auto", "/dev/tactile_left") and self.right_port in ("", "auto", "/dev/tactile_right"):
                dl, dr = discover_sen0705_ports()
                if dl or dr:
                    return (dl, dr, True)
            return (self.left_port or None, self.right_port or None, True)

        # Auto-upgrade legacy default `/dev/ttyUSB0`, `/dev/ttyACM0`, or `/dev/tactile_left` when persistent tactile symlinks or CH343P exist
        if self.port in ("", "auto", "/dev/tactile_left", "/dev/ttyUSB0", "/dev/ttyACM0"):
            dl, dr = discover_sen0705_ports()
            if dl or dr:
                return (dl, dr, True)

        return (self.port, None, False)

    def _open_serial(self, path: str) -> Any:
        eff_write_timeout = max(0.15, float(self.timeout_s) * 3.0)
        try:
            return serial.Serial(
                path,
                baudrate=self.baudrate,
                bytesize=8,
                parity="N",
                stopbits=1,
                timeout=self.timeout_s,
                write_timeout=eff_write_timeout,
                exclusive=True,
            )
        except TypeError:
            return serial.Serial(
                path,
                baudrate=self.baudrate,
                bytesize=8,
                parity="N",
                stopbits=1,
                timeout=self.timeout_s,
                write_timeout=eff_write_timeout,
            )

    def open(self) -> None:
        self.close()
        self.active_ports = {}
        self.resolved_ports = {}
        self.adapter_chips = {}
        self.device_info = {}
        lp, rp, dual = self._resolve_target_ports()
        if dual and lp and rp and Path(lp).resolve() == Path(rp).resolve():
            raise OSError("双指并发采集需要两个独立串口")
        if getattr(self, "require_v13", False):
            from rebot_contracts.v13 import SERIALS
            ports = {i["realpath"]: i["serial"] for i in inspect_tactile_serial_ports()}
            if not dual or not lp or not rp or not Path(lp).exists() or not Path(rp).exists():
                raise OSError("V13 触觉串口离线/重枚举中，等待 USB 恢复")
            resolved_l, resolved_r = str(Path(lp).resolve()), str(Path(rp).resolve())
            if resolved_l not in ports or resolved_r not in ports:
                raise OSError("V13 触觉串口离线/重枚举中，等待 USB 恢复")
            actual_serials = (ports.get(resolved_l), ports.get(resolved_r))
            if lp != self.left_port or rp != self.right_port or actual_serials != SERIALS:
                raise RuntimeError(
                    f"V13 左右 CH343P 序列号不匹配，禁止自动分配 (实际={actual_serials}, 期望={SERIALS})"
                )
        self._dual_port_mode = dual

        if dual:
            opened_any = False
            errors: list[str] = []
            for side, path in (("left", lp), ("right", rp)):
                if not path:
                    continue
                try:
                    ser = self._open_serial(path)
                except Exception as exc:
                    errors.append(f"{side}({path}): {exc}")
                    continue
                if not self._configure_sensor(ser, 1, side):
                    try:
                        ser.close()
                    except Exception:
                        pass
                    errors.append(f"{side}({path}): SEN0705 model verify failed")
                    continue
                if side == "left":
                    self._ser_left = ser
                else:
                    self._ser_right = ser
                real_dev, chip = _lookup_port_chip(path)
                self.active_ports[side] = path
                self.resolved_ports[side] = real_dev
                if chip:
                    self.adapter_chips[side] = chip
                opened_any = True

            if getattr(self, "require_v13", False) and len(self.active_ports) != 2:
                self.close()
                raise OSError("V13 双指串口未完整打开")
            if not opened_any:
                detail = "; ".join(errors) if errors else "no SEN0705 ports found"
                raise OSError(f"Failed to open dual SEN0705 tactile sensors: {detail}")
            self._ser = self._ser_left or self._ser_right
            if self._ser_left and self._ser_right:
                self._workers = ThreadPoolExecutor(2, thread_name_prefix="sen0705")
                if all(self.adapter_chips.get(side) == "CH343P" for side in ("left","right")):
                    self.effective_hz = 100.
            self._consecutive_failures = 0
            return

        # Single-port shared RS-485 bus fallback
        if not lp:
            raise OSError("No SEN0705 serial port configured")
        ser = self._open_serial(lp)
        self._ser = ser
        self.active_ports["bus"] = lp
        self._consecutive_failures = 0

    def _read_slave_32(
        self,
        slave_id: int,
        ser: Any | None = None,
        *,
        flip_width: bool = False,
        flip_length: bool = False,
    ) -> np.ndarray | None:
        target_ser = ser if ser is not None else self._ser
        regs = self._read_input_regs(target_ser, slave_id, self.start_reg, 32)
        if regs is None:
            return None
        # Match DFRobot's official row ordering: row 0 corresponds to highest register block
        mat = np.asarray(regs, dtype=np.float32).reshape(4, 8)[::-1, :].copy()
        if flip_width:
            mat = mat[::-1, :].copy()
        if flip_length:
            mat = mat[:, ::-1].copy()
        return mat

    def _read_port(self, side):
        # Never let a disconnected right port fall through to the left handle.
        port = getattr(self, "_ser_" + side)
        mat = (
            None
            if port is None
            else self._read_slave_32(
                1,
                port,
                flip_width=getattr(self, side + "_flip_width"),
                flip_length=getattr(self, side + "_flip_length"),
            )
        )
        return mat, time.monotonic_ns()

    def _read_pair_raw(self):
        with self._pair_lock:
            if self._workers is not None:
                left, right = [self._workers.submit(self._read_port, s) for s in ("left", "right")]
                try:
                    l, tl = left.result()
                finally:
                    r, tr = right.result()
                self.pair_skew_ms = abs(tl - tr) / 1e6 if l is not None and r is not None else 0.
                if self.pair_skew_ms > self.pair_skew_limit_ms:
                    return None, None
                return l, r
            return self._read_serial_pair()

    def _read_serial_pair(self):
        if self._dual_port_mode:
            l_arr = (
                self._read_slave_32(1, self._ser_left, flip_width=self.left_flip_width, flip_length=self.left_flip_length)
                if self._ser_left is not None
                else None
            )
            r_arr = (
                self._read_slave_32(1, self._ser_right, flip_width=self.right_flip_width, flip_length=self.right_flip_length)
                if self._ser_right is not None
                else None
            )
            return l_arr, r_arr
        l_arr = self._read_slave_32(self.left_id, self._ser, flip_width=self.left_flip_width, flip_length=self.left_flip_length)
        r_arr = self._read_slave_32(self.right_id, self._ser, flip_width=self.right_flip_width, flip_length=self.right_flip_length)
        return l_arr, r_arr

    def tare(self, samples: int = 10) -> None:
        with self._pair_lock:
            self._tare_exclusive(samples)
            self._previous_pair = None

    def _tare_exclusive(self, samples):
        ls, rs = [], []
        for _ in range(max(1, samples)):
            l_arr, r_arr = self._read_pair_raw()
            if getattr(self, "require_v13", False):
                progress = f"归零原始采样 {len(ls)}/{samples}"
                if self.pair_skew_ms > self.pair_skew_limit_ms:
                    raise RuntimeError(f"{progress}，双指采样不同步，时差 {self.pair_skew_ms:.1f} ms")
                if l_arr is None or r_arr is None:
                    missing = "双指" if l_arr is r_arr else "左指" if l_arr is None else "右指"
                    raise RuntimeError(f"{progress}，{missing}无反馈，请检查串口")
                if not np.isfinite([l_arr, r_arr]).all() or l_arr.min() < 0 or r_arr.min() < 0:
                    raise RuntimeError(f"{progress}，触觉阵列数值异常")
                left, right = float(l_arr.sum()), float(r_arr.sum())
                if left + right >= 40.:
                    raise RuntimeError(f"{progress}，空载要求总压力低于 40 ADC，左 {left:.1f}，右 {right:.1f}")
            if l_arr is not None:
                ls.append(l_arr)
            if r_arr is not None:
                rs.append(r_arr)
            time.sleep(0.02)
        if ls:
            self._baseline_l = np.mean(ls, axis=0)
            self._has_ever_read = True
        if rs:
            self._baseline_r = np.mean(rs, axis=0)
            self._has_ever_read = True

    def read_raw_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        l_arr, r_arr = self._read_pair_raw()
        self.last_pair_complete = l_arr is not None and r_arr is not None
        self.last_raw_changed = False
        if self.last_pair_complete:
            pair = (l_arr,r_arr)
            self.last_raw_changed = self._previous_pair is None or any(
                not np.array_equal(a,b) for a,b in zip(pair,self._previous_pair))
            self._previous_pair = pair
        if (l_arr is None and r_arr is None) or (getattr(self, "require_v13", False) and not self.last_pair_complete):
            base_err = self._last_io_error or "no_response"
            if l_arr is None and r_arr is not None:
                self.last_error_detail = f"left_missing({base_err})"
            elif r_arr is None and l_arr is not None:
                self.last_error_detail = f"right_missing({base_err})"
            elif l_arr is None and r_arr is None:
                self.last_error_detail = f"both_missing({base_err})"
            self._consecutive_failures += 1
            if self._consecutive_failures >= self._max_consecutive_failures:
                # Never freeze stale contact force across a lost serial connection
                self._last_l.fill(0.0)
                self._last_r.fill(0.0)
        else:
            self._consecutive_failures = 0
            self._has_ever_read = True
            if l_arr is not None:
                self._last_l = np.maximum(l_arr - self._baseline_l, 0.0) * np.float32(self.left_gain)
            elif self._dual_port_mode and self._ser_left is None:
                self._last_l.fill(0.0)
            if r_arr is not None:
                self._last_r = np.maximum(r_arr - self._baseline_r, 0.0) * np.float32(self.right_gain)
            elif self._dual_port_mode and self._ser_right is None:
                self._last_r.fill(0.0)
        return self._last_l.copy(), self._last_r.copy()

    def close(self) -> None:
        with self._pair_lock:
            if self._workers:
                self._workers.shutdown(wait=True)
                self._workers = None
            self._previous_pair = None
            self.effective_hz = 50.
            self._close_ports()

    def _close_ports(self):
        closed_ids: set[int] = set()
        for attr in ("_ser_left", "_ser_right", "_ser"):
            s = getattr(self, attr, None)
            if s is not None and id(s) not in closed_ids:
                closed_ids.add(id(s))
                try:
                    s.close()
                except Exception:
                    pass
            setattr(self, attr, None)
