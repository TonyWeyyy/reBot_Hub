"""Full-stack workstation & B601-RS hardware diagnostics (`rebot doctor`)."""

from __future__ import annotations

import grp
import importlib.util
import os
import pwd
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rebot_contracts import get_assets_root, get_hub_root, can_link
from rebot_contracts.can_link import inspect_link, MESSAGES


@dataclass
class CheckItem:
    name: str
    status: str  # "OK" | "WARN" | "FAIL"
    detail: str
    hint: str = ""


@dataclass
class DoctorReport:
    items: list[CheckItem] = field(default_factory=list)

    @property
    def has_failures(self) -> bool:
        return any(i.status == "FAIL" for i in self.items)

    @property
    def summary_counts(self) -> dict[str, int]:
        counts = {"OK": 0, "WARN": 0, "FAIL": 0}
        for i in self.items:
            counts[i.status] = counts.get(i.status, 0) + 1
        return counts


def _user_groups() -> tuple[set[str], set[str]]:
    """Return `(active_session_groups, configured_etc_groups)` so pending re-logins are detected accurately."""
    user = pwd.getpwuid(os.getuid()).pw_name
    configured = {g.gr_name for g in grp.getgrall() if user in g.gr_mem}
    configured.add(grp.getgrgid(os.getgid()).gr_name)
    active: set[str] = set()
    for gid in os.getgroups():
        try:
            active.add(grp.getgrgid(gid).gr_name)
        except KeyError:
            pass
    active.add(grp.getgrgid(os.getgid()).gr_name)
    return active, configured


def _check_rt_env_isolation(hub_root: Path) -> CheckItem:
    rt_py = hub_root / ".envs" / "rt" / "bin" / "python"
    if not rt_py.exists():
        return CheckItem("standalone_env_rt", "WARN", ".envs/rt not built yet", "Run: bash scripts/setup_envs.sh")
    proc = subprocess.run(
        [
            str(rt_py),
            "-c",
            "import importlib.util, pinocchio, numpy, scipy, evdev, osqp, motorbridge, rebot_rt_daemon; "
            "assert importlib.util.find_spec('torch') is None; "
            "assert importlib.util.find_spec('fastapi') is None; "
            "print('clean')",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode == 0 and "clean" in proc.stdout:
        return CheckItem("standalone_env_rt", "OK", ".envs/rt verified zero-AI (Pinocchio/OSQP/motorbridge/evdev OK, no torch/fastapi)")
    return CheckItem("standalone_env_rt", "FAIL", f".envs/rt check failed: {proc.stderr.strip()[:160]}")


def _check_assets(assets_root: Path) -> CheckItem:
    required = [
        assets_root / "robot_assets" / "urdf" / "ReBot_Arm_RS_rigid.urdf",
        assets_root / "robot_assets" / "urdf" / "ReBot_Arm_RS_soft_gemini305.urdf",
        assets_root / "robot_assets" / "mjcf" / "rs_arm_base.xml",
        assets_root / "wheels" / "motorbridge-0.5.5-cp310-cp310-manylinux_2_17_x86_64.whl",
        assets_root / "wheels" / "pyorbbecsdk2-2.1.2-cp310-cp310-manylinux_2_27_x86_64.whl",
        assets_root / "udev" / "99-obsensor-libusb.rules",
    ]
    missing = [str(p.relative_to(assets_root)) for p in required if not p.exists()]
    if not missing:
        return CheckItem("rebot_assets_hub", "OK", f"All core symlinks intact under {assets_root}")
    return CheckItem(
        "rebot_assets_hub",
        "FAIL",
        f"Missing {len(missing)} assets: {', '.join(missing[:4])}",
        "Run: bash scripts/setup_assets.sh",
    )


def _check_ros_env_pollution() -> CheckItem:
    polluted = []
    for key in ("PYTHONPATH", "LD_LIBRARY_PATH"):
        val = os.environ.get(key, "")
        if "/opt/ros" in val:
            polluted.append(key)
    if not polluted:
        return CheckItem("ros_env_isolation", "OK", "No /opt/ros pollution in PYTHONPATH/LD_LIBRARY_PATH")
    return CheckItem(
        "ros_env_isolation",
        "WARN",
        f"/opt/ros detected in {', '.join(polluted)} (auto-stripped by rebot launcher)",
        "Use .envs/hub/bin/rebot or sanitize_ros_env() before importing pinocchio",
    )


def _check_groups_and_udev(assets_root: Path) -> list[CheckItem]:
    items: list[CheckItem] = []
    active_groups, configured_groups = _user_groups()
    user_name = os.environ.get("USER", "$USER")
    if "input" in active_groups:
        items.append(CheckItem("group_input_evdev", "OK", "User in 'input' group (evdev <2ms keyboard E-Stop ready)"))
    elif "input" in configured_groups:
        items.append(
            CheckItem(
                "group_input_evdev",
                "WARN",
                "User added to 'input' in /etc/group, but current login session has not reloaded it",
                "Log out and log back in (or reboot) to activate 'input' group",
            )
        )
    else:
        items.append(
            CheckItem(
                "group_input_evdev",
                "WARN",
                "User not in 'input' group (evdev keyboard E-Stop needs permission)",
                f"Run: sudo usermod -aG input {user_name} && re-login",
            )
        )
    if "dialout" in active_groups:
        items.append(CheckItem("group_dialout_serial", "OK", "User in 'dialout' group (SEN0705 / Arm102 / Voice serial ready)"))
    elif "dialout" in configured_groups:
        items.append(
            CheckItem(
                "group_dialout_serial",
                "WARN",
                "User added to 'dialout' in /etc/group, but current login session has not reloaded it",
                "Re-login/reboot for dialout to take effect (or use udev MODE=0666 rules for immediate access)",
            )
        )
    else:
        items.append(
            CheckItem(
                "group_dialout_serial",
                "WARN",
                "User not in 'dialout' group (required for RS-485 tactile, Voice & Arm102 UART)",
                f"Run: sudo usermod -aG dialout {user_name} && re-login",
            )
        )

    # Check brltty serial hijacker (official Seeed LeRobot/GettingStarted warning)
    brltty = shutil.which("brltty")
    if brltty:
        items.append(
            CheckItem(
                "brltty_serial_conflict",
                "WARN",
                f"brltty binary found at {brltty}; may hijack /dev/ttyUSB* devices",
                "If Arm102/SEN0705 serial disconnects, run: sudo apt remove -y brltty",
            )
        )
    else:
        items.append(CheckItem("brltty_serial_conflict", "OK", "No brltty serial conflict detected"))

    # Check Orbbec udev rules (including Gemini 305 PIDs 0840/0841/0842)
    udev_installed = Path("/etc/udev/rules.d/99-obsensor-libusb.rules")
    if udev_installed.exists():
        txt = udev_installed.read_text(errors="ignore")
        if "0840" in txt or "0841" in txt:
            items.append(CheckItem("orbbec_gemini305_udev", "OK", "Orbbec udev rules installed with Gemini 305 PIDs"))
        else:
            items.append(
                CheckItem(
                    "orbbec_gemini305_udev",
                    "WARN",
                    "Installed Orbbec udev rules may lack Gemini 305 PIDs (0840/0841/0842)",
                    f"Run: sudo cp {assets_root / 'udev' / '99-obsensor-libusb.rules'} /etc/udev/rules.d/ && sudo udevadm control --reload-rules",
                )
            )
    else:
        items.append(
            CheckItem(
                "orbbec_gemini305_udev",
                "WARN",
                "Orbbec udev rules not found in /etc/udev/rules.d/",
                f"Run: sudo cp {assets_root / 'udev' / '99-obsensor-libusb.rules'} /etc/udev/rules.d/ && sudo udevadm control --reload-rules",
            )
        )
    return items


def _check_can0() -> CheckItem:
    code = inspect_link()["code"]
    level = "OK" if code == "ready" else ("FAIL" if code in ("bus_off", "fault") else "WARN")
    hint = "" if level == "OK" else "请在真机版电机页查看 CAN 状态，排除故障后重试"
    return CheckItem("socketcan_can0", level, MESSAGES[code], hint)


def _check_core_imports() -> CheckItem:
    mods = ["rebot_contracts", "rebot_urdf_studio", "rebot_rt_daemon", "rebot_sensor_daemon", "mujoco", "pinocchio", "trimesh"]
    missing = [m for m in mods if importlib.util.find_spec(m) is None]
    if not missing:
        return CheckItem("hub_core_packages", "OK", "All Phase 0 Python packages importable")
    return CheckItem("hub_core_packages", "FAIL", f"Missing imports: {', '.join(missing)}")


def _check_tactile_and_voice_peripherals() -> list[CheckItem]:
    items: list[CheckItem] = []

    # Dual SEN0705 tactile ports (/dev/tactile_left & /dev/tactile_right -> CH343P /dev/ttyACM* or CP2102 /dev/ttyUSB*)
    from rebot_sensor_daemon import inspect_tactile_serial_ports

    serial_ports = inspect_tactile_serial_ports()
    port_by_real = {p["realpath"]: p for p in serial_ports}
    tactile_candidates = [p for p in serial_ports if p["is_tactile_candidate"]]

    left_p, right_p = Path("/dev/tactile_left"), Path("/dev/tactile_right")
    present_paths = [p for p in (left_p, right_p) if p.exists()]

    def _fmt_port(p: Path) -> str:
        try:
            rp = str(p.resolve())
        except OSError:
            rp = str(p)
        meta = port_by_real.get(rp)
        chip = meta["chip"] if meta and meta.get("chip") else "USB-TTL"
        return f"{p} -> {rp} [{chip}]"

    udev_tac = Path("/etc/udev/rules.d/99-rebot-tactile.rules")
    udev_txt = udev_tac.read_text(errors="ignore") if udev_tac.exists() else ""
    uses_acm = any("/dev/ttyACM" in str(p.resolve()) for p in present_paths)

    if len(present_paths) == 2:
        rw_ok = all(os.access(p, os.R_OK | os.W_OK) for p in present_paths)
        desc = ", ".join(_fmt_port(p) for p in present_paths)
        if rw_ok and (not uses_acm or "ID_MM_DEVICE_IGNORE" in udev_txt):
            items.append(
                CheckItem(
                    "tactile_sen0705_ports",
                    "OK",
                    f"Dual SEN0705 symlinks ready & R/W: {desc}",
                )
            )
        elif rw_ok and uses_acm:
            items.append(
                CheckItem(
                    "tactile_sen0705_ports",
                    "WARN",
                    f"Dual CH343P /dev/ttyACM* active ({desc}), but udev rule lacks ID_MM_DEVICE_IGNORE",
                    "Run `.envs/hub/bin/rebot sensor tactile-probe --udev` to add ModemManager ignore flags",
                )
            )
        else:
            items.append(
                CheckItem(
                    "tactile_sen0705_ports",
                    "WARN",
                    f"Tactile ports found ({desc}) but lack R/W permission",
                    "Check /etc/udev/rules.d/99-rebot-tactile.rules MODE='0666' or add user to dialout",
                )
            )
    elif len(present_paths) == 1:
        items.append(
            CheckItem(
                "tactile_sen0705_ports",
                "WARN",
                f"Only 1 SEN0705 symlink present: {_fmt_port(present_paths[0])}",
                "Verify both left/right CH343P (1a86:55d3) tactile cables are seated, or regenerate /etc/udev/rules.d/99-rebot-tactile.rules",
            )
        )
    elif tactile_candidates:
        cand_desc = ", ".join(f"{p['device']} [{p['chip']}]" for p in tactile_candidates)
        items.append(
            CheckItem(
                "tactile_sen0705_ports",
                "WARN",
                f"USB-TTL tactile adapters detected ({cand_desc}) without /dev/tactile_left|right symlinks",
                "Run `.envs/hub/bin/rebot sensor tactile-probe --udev` and install /etc/udev/rules.d/99-rebot-tactile.rules",
            )
        )
    else:
        items.append(
            CheckItem(
                "tactile_sen0705_ports",
                "WARN",
                "No /dev/tactile_left|right or CH343P/CP2102 tactile adapters detected",
                "Plug in dual SEN0705 CH343P (1a86:55d3) cables or verify /etc/udev/rules.d/99-rebot-tactile.rules",
            )
        )

    # Yahboom CI1302 voice module (/dev/myspeech or USB VID 1a86:7522)
    voice_port: str | None = None
    if Path("/dev/myspeech").exists():
        voice_port = "/dev/myspeech"
    else:
        try:
            from serial.tools import list_ports  # type: ignore

            for p in list_ports.comports():
                if p.vid == 0x1A86 and p.pid == 0x7522:
                    voice_port = str(p.device)
                    break
        except Exception:
            pass
    udev_voice = Path("/etc/udev/rules.d/99-yahboom-myspeech.rules")
    if voice_port:
        rw_ok = os.access(voice_port, os.R_OK | os.W_OK)
        if rw_ok and udev_voice.exists():
            items.append(
                CheckItem(
                    "yahboom_voice_serial",
                    "OK",
                    f"Yahboom CI1302 ready & R/W at {voice_port}",
                )
            )
        elif rw_ok:
            items.append(
                CheckItem(
                    "yahboom_voice_serial",
                    "WARN",
                    f"Yahboom CI1302 accessible at {voice_port}, but /dev/myspeech udev rule not installed",
                    "Run: bash scripts/install_yahboom_voice_udev.sh",
                )
            )
        else:
            items.append(
                CheckItem(
                    "yahboom_voice_serial",
                    "WARN",
                    f"Yahboom CI1302 detected at {voice_port} (1a86:7522), but permission denied",
                    "Run: bash scripts/install_yahboom_voice_udev.sh (sets MODE=0666 + /dev/myspeech)",
                )
            )
    else:
        items.append(
            CheckItem(
                "yahboom_voice_serial",
                "WARN",
                "Yahboom CI1302 voice module not detected (1a86:7522 / /dev/myspeech)",
                "Connect Type-C cable and verify slide switch is on the RIGHT (STC8 normal mode)",
            )
        )
    return items


def run_doctor(*, probe_mit: bool = False, bridge: Any = None) -> DoctorReport:
    """Execute full workstation and B601-RS diagnostic suite (read-only)."""
    hub_root = get_hub_root()
    assets_root = get_assets_root()
    report = DoctorReport()
    report.items.append(_check_ros_env_pollution())
    report.items.append(_check_assets(assets_root))
    report.items.append(_check_rt_env_isolation(hub_root))
    report.items.append(_check_core_imports())
    report.items.extend(_check_groups_and_udev(assets_root))
    report.items.extend(_check_tactile_and_voice_peripherals())
    link = _check_can0()
    report.items.append(link)

    if probe_mit:
        ctrl = None
        motors = []
        released = False
        try:
            if link.status != "OK":
                raise RuntimeError(link.detail)
            if bridge is not None:
                if bridge.backend_name != "real" or bridge.profile.primary_robot().can_channel != "can0":
                    raise RuntimeError("仅真机 can0 可运行电机探针")
                bridge.release_bus()
                released = True
            if not can_link._idle():
                raise RuntimeError(can_link.MESSAGES["busy"])
            from motorbridge import Controller

            ctrl = Controller("can0")
            models = ["rs-06", "rs-06", "rs-06", "rs-00", "rs-00", "rs-00", "rs-00"]
            online = []
            for idx, mdl in enumerate(models, start=1):
                m = ctrl.add_robstride_motor(idx, 0xFD, mdl)
                motors.append(m)
                pos = m.robstride_get_param_f32_host_id(0x7019, 0xFD, 50)
                online.append(f"J{idx}:{pos:.2f}rad")
            report.items.append(CheckItem("probe_mit_motors", "OK", f"7/7 motors online: {', '.join(online)}"))
        except Exception as exc:
            report.items.append(
                CheckItem(
                    "probe_mit_motors",
                    "WARN",
                    f"Real CAN0 motor probe skipped/unavailable: {exc}",
                    "Ensure B601-RS is powered on and can0 is UP @ 1 Mbps",
                )
            )
        finally:
            # Release C handles cleanly without sending disable_all
            for m in motors:
                try:
                    if hasattr(m, "close"):
                        m.close()
                except Exception:
                    pass
            if ctrl is not None:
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
            if released:
                try:
                    bridge.reacquire_bus()
                except RuntimeError as exc:
                    report.items.append(CheckItem("can_reconnect", "FAIL", str(exc)))
    return report


_DOCTOR_TITLES_ZH: dict[str, str] = {
    "ros_env_isolation": "ROS 环境隔离",
    "rebot_assets_hub": "模型与资产完整性",
    "standalone_env_rt": "RT 零 AI 独立环境",
    "hub_core_packages": "核心依赖包",
    "group_input_evdev": "全局键盘急停权限",
    "group_dialout_serial": "串口读写权限",
    "brltty_serial_conflict": "brltty 串口冲突",
    "orbbec_gemini305_udev": "Orbbec 深度相机规则",
    "tactile_sen0705_ports": "SEN0705 双指触觉串口",
    "yahboom_voice_serial": "语音模块串口",
    "socketcan_can0": "CAN0 通信链路",
    "probe_mit_motors": "7 轴电机在线探针",
    "can_reconnect": "CAN 总线重连",
}


def format_doctor_report_zh(report: DoctorReport) -> list[dict[str, str]]:
    """Return structured Chinese diagnostic items for Agent & UI report cards."""
    out: list[dict[str, str]] = []
    for it in report.items:
        out.append(
            {
                "name": it.name,
                "title": _DOCTOR_TITLES_ZH.get(it.name, it.name),
                "status": it.status,
                "detail": it.detail,
                "hint": it.hint,
            }
        )
    return out
