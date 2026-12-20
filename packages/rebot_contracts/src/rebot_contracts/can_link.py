#!/usr/bin/python3 -IS
"""SocketCAN inspection shared by L0, Hub, doctor and the standalone fixed-purpose helper.

The root-owned copy runs with isolated system Python, without site or project imports.
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

HELPER = Path("/usr/local/sbin/rebot-can0")
IP = "/usr/sbin/ip"
RATE = 1_000_000
MESSAGES = {
    "missing": "未检测到 can0，请插入 USB-CAN 适配器后重试",
    "unknown": "无法验证 can0 的接口类型或状态，请检查 iproute2 和驱动",
    "down": "can0 尚未启动",
    "ready": "can0 已就绪，1 Mbps",
    "wrong_rate": "can0 波特率不匹配，请确认当前无其他控制程序再重新配置",
    "bus_off": "BUS-OFF，请检查供电、CAN 接线及终端电阻，排除故障后再手动恢复",
    "fault": "CAN 控制器状态异常，请检查总线和驱动",
    "busy": "检测到其他 CAN 接收者或无法确认总线空闲，已拒绝配置",
    "failed": "can0 配置或复核失败，请检查驱动及接口状态",
}


def inspect_link(name: str = "can0", net_root: Path = Path("/sys/class/net")) -> dict:
    entry = net_root / name
    result = dict(name=name, state="UNKNOWN", can_state="UNKNOWN", up=False, bitrate=None,
                  driver="socketcan", tx_err=None, rx_err=None, code="unknown", ifindex=None)
    if not entry.exists():
        result["code"] = "missing"
        return result
    try:
        result["driver"] = (entry / "device/driver").resolve(strict=True).name
    except OSError:
        if name.startswith("vcan"):
            result["driver"] = "vcan"
    try:
        if net_root != Path("/sys/class/net"):  # sysfs fixtures, never authorize configuration
            state = (entry / "operstate").read_text().strip().upper()
            result.update(state=state, can_state=state, up=state == "UP")
            return result
        data = subprocess.run([IP, "-j", "-details", "link", "show", "dev", name],
                              capture_output=True, check=True, timeout=1.5).stdout
        link, = json.loads(data)
        info = link["linkinfo"]
        if link["ifname"] != name or link["link_type"] != "can":
            return result
        up = "UP" in link["flags"]
        details = info.get("info_data", {})
        state = details.get("state", "UNKNOWN")
        rate = details.get("bittiming", {}).get("bitrate")
        errs = details.get("berr_counter", {})
        result.update(state="UP" if up else "DOWN", can_state=state, bitrate=rate,
                      up=up and state != "BUS-OFF", tx_err=errs.get("tx"), rx_err=errs.get("rx"),
                      ifindex=int(link["ifindex"]))
        if info.get("info_kind") != "can":
            return result
        if state == "BUS-OFF":
            code = "bus_off"
        elif not up and state == "STOPPED":
            code = "down"
        elif not up or state != "ERROR-ACTIVE" or not rate:
            code = "fault"
        else:
            code = "ready" if rate == RATE else "wrong_rate"
        result["code"] = code
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, AttributeError):
        pass
    return result


def _idle() -> bool:
    # The USB driver can load before the SocketCAN protocol module on a cold boot.
    # Trigger protocol autoload without binding, subscribing or sending frames.
    try:
        if not Path("/proc/net/can/rcvlist_all").exists():
            with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW):
                pass
        for category in ("all", "eff", "err", "fil", "inv", "sff"):
            rows = Path("/proc/net/can/rcvlist_" + category).read_text().splitlines()
            if not any("receive list" in line for line in rows):
                return False
            for row in rows:
                columns = row.split()
                if columns and columns[0] in ("can0", "any"):
                    return False
    except OSError:
        return False
    return True


def configure(repair: bool) -> str:
    before = inspect_link()
    code = before["code"]
    if code != "down" and not (repair and code == "wrong_rate"):
        return code
    if not _idle():
        return "busy"
    current = inspect_link()
    if current["ifindex"] != before["ifindex"] or current["code"] != code:
        return "failed"

    def change(*args: str) -> None:
        subprocess.run([IP, "link", "set", "dev", "can0", *args], check=True, timeout=2,
                       capture_output=True)

    if code == "wrong_rate":
        change("down")
    change("type", "can", "bitrate", str(RATE))
    change("up")
    after = inspect_link()
    return "ready" if after["code"] == "ready" and after["ifindex"] == before["ifindex"] else "failed"


def _publish(path: Path, contents: bytes, mode: int, *, check_rule: bool = False) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".rebot-", delete=False) as tmp:
        try:
            tmp.write(contents)
            tmp.flush()
            os.fchmod(tmp.fileno(), mode)
            if check_rule:
                subprocess.run(["/usr/sbin/visudo", "-cf", tmp.name], check=True, timeout=5,
                               capture_output=True)
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def _install() -> None:
    uid = int(os.environ["PKEXEC_UID"])
    if uid <= 0:
        raise ValueError("Expected an unprivileged local user")
    rule = (f'#{uid} ALL=(root) NOPASSWD: NOSETENV: {HELPER} "", {HELPER} --repair\n')
    _publish(HELPER, Path(__file__).read_bytes(), 0o755)
    _publish(Path(f"/etc/sudoers.d/rebot-can0-{uid}"), rule.encode("ascii"), 0o440, check_rule=True)


def _main() -> int:
    if os.geteuid() != 0 or not sys.flags.isolated or not sys.flags.no_site:
        return 1
    if sys.argv[1:] == ["--install"]:
        _install()
        return 0
    if sys.argv[1:] not in ([], ["--repair"]):
        return 1
    try:
        with open("/run/rebot-can0.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = configure(len(sys.argv) == 2)
    except BlockingIOError:
        result = "busy"
    except (OSError, subprocess.SubprocessError):
        result = "failed"
    print(result)
    return 0 if result == "ready" else 2


if __name__ == "__main__":
    sys.exit(_main())
