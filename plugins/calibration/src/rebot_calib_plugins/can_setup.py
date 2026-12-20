"""Desktop-only orchestration. Never run a prompt or a network command on the RT loop."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import threading
import time

from rebot_contracts import can_link, log_hub_event


def _preference() -> Path:
    return Path.home() / ".config/rebot_hub/can0_auto_disabled"


def _run(args: list[str], timeout: int) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("CAN 授权或初始化超时，请重试") from exc
    except OSError as exc:
        raise RuntimeError(f"无法执行 {args[0]}，请检查系统安装") from exc


def _installed() -> bool:
    try:
        path = can_link.HELPER
        st = path.lstat()
        return (st.st_uid == 0 and not st.st_mode & 0o022 and not path.is_symlink()
                and path.read_bytes() == Path(can_link.__file__).read_bytes()
                and Path(f"/etc/sudoers.d/rebot-can0-{os.getuid()}").is_file())
    except OSError:
        return False


def _authorize() -> None:
    if _installed():
        return
    res = _run(["/usr/bin/pkexec", "--disable-internal-agent", "/usr/bin/python3", "-IS",
                str(Path(can_link.__file__).resolve()), "--install"], 120)
    if res.returncode == 126:
        raise RuntimeError("已取消系统授权，可在电机页重试")
    if res.returncode or not _installed():
        raise RuntimeError("CAN 授权失败，请在 Ubuntu 本机桌面重试，检查 polkit 和 sudoers")


def _configure(repair: bool) -> None:
    command = ["/usr/bin/sudo", "-n", "--", str(can_link.HELPER)]
    if repair:
        command.append("--repair")
    res = _run(command, 12)
    code = res.stdout.strip()
    if res.returncode == 1:
        raise RuntimeError("CAN 初始化权限不足，请检查专用 sudoers 规则")
    if res.returncode or code != "ready":
        raise RuntimeError(can_link.MESSAGES.get(code, can_link.MESSAGES["failed"]))


class CanSetup:
    def __init__(self, bridge_getter, profile_getter):
        self._bridge = bridge_getter
        self._profile = profile_getter
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self.last_error = ""
        self._error_code = ""
        self._usb_checked = 0.
        self._usb_message = ""

    def _usb_diagnostic(self) -> str:
        # Best effort only. Never request privileges for kernel logs, or infer
        # a hardware failure from RX=0. Restrict results to recent can0 events.
        if time.monotonic() - self._usb_checked >= 10:
            self._usb_checked = time.monotonic()
            self._usb_message = ""
            try:
                res = _run(["/usr/bin/journalctl", "-k", "-b", "--no-pager", "-n", "4",
                            "--since=-120s", "--grep=peak_usb .*can0: Rx urb aborted"], 1)
                if res.returncode == 0 and "can0: Rx urb aborted" in res.stdout:
                    self._usb_message = "近两分钟 USB-CAN 驱动报告接收异常，请检查适配器和 USB 连接"
            except RuntimeError:
                pass
        return self._usb_message

    def managed(self) -> bool:
        return bool(self._bridge and self._bridge().backend_name == "real"
                    and self._profile().primary_robot().can_channel == "can0")

    def set_auto(self, enabled: bool) -> None:
        if not self.managed():
            raise RuntimeError("仅真机 can0 支持自动初始化")
        path = _preference()
        if enabled:
            path.unlink(missing_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch(mode=0o600)

    def status(self, interfaces: list[dict]) -> dict | None:
        if not self.managed():
            return None
        link = next((i for i in interfaces if i["name"] == "can0"), None)
        code = link["code"] if link else "missing"
        result = dict(code=code, message=can_link.MESSAGES[code], auto=not _preference().exists(),
                      busy=self._lock.locked(), error=self.last_error if code == self._error_code else "", connected=False,
                      feedback=False, enabled=None, locked=True, rt_connected=False,
                      feedback_count=0, missing_ids=[], last_reply_ts=None, operation_id="",
                      recovery="", usb_warning="")
        try:
            st = self._bridge().live_safety_status()
        except (RuntimeError, OSError, ValueError) as exc:
            result["error"] = str(exc) or "无法读取实时服务状态，禁止初始化"
            return result
        connected = bool(code == "ready" and st.can_ifindex == link["ifindex"]
                         and not st.bus_released and not st.can_error)
        result.update(connected=connected, feedback=connected and st.can_feedback_fresh,
                      rt_connected=st.rt_connected, feedback_count=st.can_feedback_count if connected else 0,
                      missing_ids=st.can_missing_ids if connected else [m.motor_id for m in self._profile().primary_robot().motors],
                      last_reply_ts=st.can_last_reply_ts, operation_id=st.can_operation_id,
                      recovery=st.can_recovery,
                      enabled=st.motors_enabled, locked=bool(st.motors_enabled or st.bus_released
                      or st.active_lease.lease_id or st.estop_latched or st.m6_fault_latched))
        if st.bus_released:
            result.update(error="", message="CAN 维护中，结束后将自动接管")
        elif connected:
            result["error"] = ""
            if not result["feedback"]:
                result["message"] = ("部分电机未响应，请检查缺失关节" if result["feedback_count"] else
                                     "等待机械臂通信，请检查供电、急停和 CAN 接线。正在自动重试")
                if st.motors_enabled:
                    result["message"] = "使能期间反馈异常，请检查安全锁定状态"
                if link.get("driver") == "peak_usb":
                    result["usb_warning"] = self._usb_diagnostic()
            else:
                result["message"] = "七轴通信正常"
        elif not result["error"] and code == "ready":
            result["error"] = st.can_error or "实时服务尚未接管，请重新初始化"
        return result

    def start(self) -> None:
        self._stopping.clear()
        if not self.managed() or _preference().exists():
            return

        def worker():
            # Only wait for the initial USB enumeration. Never repeat a failed
            # authorization, repair or configuration in the background.
            while can_link.inspect_link()["code"] == "missing":
                if self._stopping.wait(2.) or _preference().exists() or not self.managed():
                    return
            try:
                self.bringup()
            except RuntimeError:
                pass  # recorded and visible on the motor page

        threading.Thread(target=worker, name="rebot-can-startup", daemon=True).start()

    def stop(self) -> None:
        self._stopping.set()

    def bringup(self, confirm_reconfigure: bool = False) -> dict:
        if not self.managed() or self._stopping.is_set():
            raise RuntimeError("仅运行中的真机 can0 支持初始化")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("CAN 正在初始化，请稍候")
        try:
            self.last_error = ""
            self._prepare(confirm_reconfigure)
            log_hub_event("can", "ready", level="INFO", summary=can_link.MESSAGES["ready"])
            return {"ok": True, "message": can_link.MESSAGES["ready"]}
        except (RuntimeError, OSError, ValueError) as exc:
            self.last_error = str(exc) or "CAN 初始化失败"
            log_hub_event("can", "pending", level="WARNING", summary=self.last_error)
            raise RuntimeError(self.last_error) from exc
        finally:
            self._lock.release()

    def _prepare(self, confirm: bool) -> None:
        bridge = self._bridge()
        link = can_link.inspect_link()
        self._error_code = link["code"]
        state = self.status([link])
        if state and not state["rt_connected"]:
            raise RuntimeError(state["error"])
        if not state or state["locked"]:
            raise RuntimeError("请确认实时服务在线、机械臂已失能且总线空闲，无安全锁定")
        if state["connected"]:
            return
        code = link["code"]
        if code not in ("ready", "down") and not (confirm and code == "wrong_rate"):
            raise RuntimeError(can_link.MESSAGES[code])
        if code != "ready":
            _authorize()
        # Recheck ownership inside L0 after any user prompt, before touching the interface.
        if self._stopping.is_set() or bridge is not self._bridge():
            raise RuntimeError("服务已停止或切换")
        bridge.release_bus(setup=True)
        try:
            current = can_link.inspect_link()
            if current["ifindex"] != link["ifindex"]:
                raise RuntimeError("CAN 设备发生变化，请重新确认")
            if current["code"] != "ready":
                if current["code"] != code:
                    raise RuntimeError("CAN 状态已变化，请重新确认")
                st = bridge.live_safety_status()
                if (self._stopping.is_set() or not st.bus_released or st.motors_enabled
                        or st.estop_latched or st.m6_fault_latched or st.active_lease.lease_id):
                    raise RuntimeError("实时服务或安全状态已变化，取消初始化")
                _configure(code == "wrong_rate")
            final = can_link.inspect_link()
            if final["code"] != "ready" or final["ifindex"] != link["ifindex"]:
                raise RuntimeError(can_link.MESSAGES["failed"])
        except BaseException:
            # Clear the maintenance lock without attaching an unverified or replaced device.
            try:
                bridge.reacquire_bus(failed_setup=True)
            except RuntimeError as exc:
                log_hub_event("can", "return_failed", level="WARNING", summary=str(exc))
            raise
        connected = bridge.reacquire_bus(expected_ifindex=link["ifindex"])
        if connected.can_ifindex != link["ifindex"]:
            raise RuntimeError("实时服务未接管原 CAN 接口，请重试")
