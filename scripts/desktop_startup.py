"""Shared loopback health gate for the two Linux desktop shells."""
import fcntl
import html
import http.client
import os
import socket
import json
from pathlib import Path
import time
import urllib.request


def reserve_startup(port):
    """Only one desktop can own a gateway launch. Existing services are attach-only."""
    folder = Path(os.environ.get("XDG_RUNTIME_DIR") or Path.home()/".cache")/"rebot-hub"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    handle = (folder/f"desktop-{port}.lock").open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    with socket.socket() as probe:
        try:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", port))
        except OSError:
            handle.close()
            return None
    return handle


def health_issue(data, backend, profile):
    if not isinstance(data, dict) or not data.get("ok") or not data.get("profile_id"):
        return "端口被其他服务占用，请检查网关端口"
    if data.get("backend") != backend or (profile and data["profile_id"] != Path(profile).stem):
        return "端口已被其他工作站或运行模式占用，请先关闭原实例"
    if data.get("rt_connected") is not True or data.get("ready") is False:
        return "实时控制服务未连接，请检查 RT 日志与已有实例"
    return ""


def diagnostic(reason):
    return f"""<!doctype html><meta charset="utf-8"><style>
    body{{margin:20vh auto;width:min(90%,520px);font:16px/1.8 sans-serif;color:#243450;background:#f4f7fb}}
    a{{color:#175cce}}</style><h2>ReBot Hub · 等待本机服务</h2>
    <p>{html.escape(reason)}</p><p>正在自动重试。若服务已退出，请查看 hub_log/latest/errors.log，排除故障后重新启动软件。</p>
    <a href="about:blank#retry">重新检查连接</a>　Ctrl+R"""


def wait_ready(shell, backend, profile, show, navigate):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    started = time.monotonic()
    last = None
    while not shell._closing:
        reason = ""
        try:
            with client.open(shell.url + "/api/health", timeout=.8) as resp:
                reason = health_issue(json.load(resp), backend, profile)
            if not reason:
                if not shell._closing:
                    navigate(f"{shell.url}/?_ts={time.time_ns()}")
                return
        except (ValueError, urllib.error.HTTPError, http.client.HTTPException):
            reason = "端口响应异常，请检查是否被其他服务占用"
        except OSError:
            proc = shell._backend_proc
            if proc is not None and proc.poll() is not None:
                reason = f"本地网关已退出（退出码 {proc.returncode}），请检查端口和启动日志"
            elif time.monotonic() - started > 8:
                reason = "网关尚未就绪，正在等待本机服务启动"
        if reason and reason != last and not shell._closing:
            show(diagnostic(reason))
            last = reason
        shell._retry.wait(.8 if last else .2)
        shell._retry.clear()


def monitor_backend(shell):
    proc = shell._backend_proc
    if proc is None:
        return
    while not shell._closing:
        if proc.poll() is not None:
            shell._retry.set()
            shell._wait_and_load_url()
            return
        time.sleep(.5)
