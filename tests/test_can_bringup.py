"""CAN bring-up regression tests. All system mutations and motor handles are fakes."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import Mock
import uuid

from fastapi.testclient import TestClient
import pytest

from rebot_calib_plugins import can_setup, doctor
from rebot_contracts import can_link, get_hub_root, load_profile, SafetyStatus
from rebot_core import BeliefStore, HubRuntimeBridge
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_rt_daemon import ReBotRTDaemon, RTDaemonClient
from rebot_rt_daemon.backends import real_rs

PROFILE = get_hub_root() / "configs/profiles/b601_rs_workstation.yaml"


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(can_setup, "_preference", lambda: tmp_path / "disabled")
    monkeypatch.setattr(can_setup, "_run", lambda *a: pytest.fail("unexpected privilege request"))
    monkeypatch.setattr(real_rs, "Controller", Mock(side_effect=AssertionError("unexpected CAN handle")))


@pytest.mark.parametrize("up,state,rate,code,level", [
    (False, "STOPPED", None, "down", "WARN"),
    (True, "ERROR-ACTIVE", 1000000, "ready", "OK"),
    (True, "ERROR-ACTIVE", 500000, "wrong_rate", "WARN"),
    (True, "BUS-OFF", 1000000, "bus_off", "FAIL"),
    (True, "ERROR-PASSIVE", 1000000, "fault", "FAIL"),
    (True, "ERROR-WARNING", 1000000, "fault", "FAIL"),
])
def test_link_and_doctor(monkeypatch, up, state, rate, code, level):
    link = dict(ifname="can0", ifindex=3, flags=["UP"] if up else [], link_type="can",
                linkinfo=dict(info_kind="can", info_data=dict(
                    state=state, bittiming=dict(bitrate=rate), berr_counter=dict(tx=3, rx=7))))
    monkeypatch.setattr(Path, "exists", lambda self: True)
    monkeypatch.setattr(can_link, "subprocess", SimpleNamespace(
        run=lambda *a, **k: SimpleNamespace(stdout=json.dumps([link])),
        SubprocessError=subprocess.SubprocessError))
    result = can_link.inspect_link()
    assert (result["code"], result["tx_err"], result["rx_err"]) == (code, 3, 7)
    assert doctor._check_can0().status == level


@pytest.mark.parametrize("code,confirm,free,changes", [
    ("ready", False, True, []), ("bus_off", True, True, []),
    ("wrong_rate", False, True, []), ("wrong_rate", True, False, []),
    ("down", False, False, []), ("down", False, True, ["type", "up"]),
    ("wrong_rate", True, True, ["down", "type", "up"]),
])
def test_fixed_helper(monkeypatch, code, confirm, free, changes):
    current = dict(code=code, ifindex=99)
    commands = []

    def run(cmd, **opts):
        assert cmd[:5] == ["/usr/sbin/ip", "link", "set", "dev", "can0"]
        assert opts["check"] and opts["timeout"] and "shell" not in opts
        commands.append(cmd[5])
        if cmd[5] == "type":
            assert cmd[6:] == ["can", "bitrate", "1000000"]
        if cmd[5] == "up":
            current.update(code="ready")

    monkeypatch.setattr(can_link, "inspect_link", lambda: current.copy())
    monkeypatch.setattr(can_link, "_idle", lambda: free)
    monkeypatch.setattr(can_link, "subprocess", SimpleNamespace(run=run))
    result = can_link.configure(confirm)
    assert commands == changes
    assert result == ("ready" if changes else "busy" if not free else code)


def test_privilege_boundary(monkeypatch):
    commands = []
    installed = False

    def run(cmd, timeout):
        nonlocal installed
        commands.append(cmd)
        if cmd[0].endswith("pkexec"):
            installed = True
        return SimpleNamespace(returncode=0, stdout="ready\n")

    monkeypatch.setattr(can_setup, "_installed", lambda: installed)
    monkeypatch.setattr(can_setup, "_run", run)
    can_setup._authorize()
    can_setup._authorize()
    can_setup._configure(False)
    assert len(commands) == 2
    assert commands[0][:4] == ["/usr/bin/pkexec", "--disable-internal-agent", "/usr/bin/python3", "-IS"]
    assert commands[1] == ["/usr/bin/sudo", "-n", "--", str(can_link.HELPER)]
    published = []
    monkeypatch.setenv("PKEXEC_UID", "1002")
    monkeypatch.setattr(can_link, "_publish", lambda *args, **kwargs: published.append((args, kwargs)))
    can_link._install()
    assert published[0][0][0] == can_link.HELPER
    (path, rule, mode), options = published[1]
    assert path == Path("/etc/sudoers.d/rebot-can0-1002") and mode == 0o440 and options["check_rule"]
    assert rule == b'#1002 ALL=(root) NOPASSWD: NOSETENV: /usr/local/sbin/rebot-can0 "", /usr/local/sbin/rebot-can0 --repair\n'


@pytest.fixture
def setup(monkeypatch):
    link = {"name": "can0", "code": "down", "ifindex": 4}
    monkeypatch.setattr(can_link, "inspect_link", lambda: link.copy())
    bridge = Mock(backend_name="real")
    bridge.live_safety_status.return_value = SafetyStatus()
    def release(**kwargs):
        bridge.live_safety_status.return_value = SafetyStatus(bus_released=True)

    def reacquire(**kwargs):
        bridge.live_safety_status.return_value = SafetyStatus(can_ifindex=None if kwargs.get("failed_setup") else 4)
        return bridge.live_safety_status.return_value

    bridge.release_bus.side_effect = release
    bridge.reacquire_bus.side_effect = reacquire
    service = can_setup.CanSetup(lambda: bridge, lambda: load_profile(PROFILE))
    return service, bridge, link


@pytest.mark.parametrize("code", ["missing", "bus_off", "wrong_rate", "unknown", "fault"])
def test_no_blind_reset(setup, code):
    service, bridge, link = setup
    link["code"] = code
    with pytest.raises(RuntimeError):
        service.bringup()
    bridge.release_bus.assert_not_called()


def test_permission_cancel_and_retry(setup, monkeypatch):
    service, bridge, link = setup
    monkeypatch.setattr(can_setup, "_installed", lambda: False)
    monkeypatch.setattr(can_setup, "_run", lambda *a: SimpleNamespace(returncode=126))
    with pytest.raises(RuntimeError, match="取消"):
        service.bringup()
    bridge.release_bus.assert_not_called()
    monkeypatch.setattr(can_setup, "_authorize", lambda: None)
    monkeypatch.setattr(can_setup, "_configure", lambda repair: None)
    with pytest.raises(RuntimeError, match="复核"):
        service.bringup()
    bridge.reacquire_bus.assert_called_once_with(failed_setup=True)
    link["code"] = "wrong_rate"

    def repair(confirmed):
        assert confirmed
        link["code"] = "ready"

    monkeypatch.setattr(can_setup, "_configure", repair)
    assert service.bringup(True)["ok"]
    assert not service.last_error


@pytest.mark.parametrize("backend", ["mock", "mujoco"])
def test_sim_never_configures(setup, backend, monkeypatch):
    service, bridge, _ = setup
    bridge.backend_name = backend
    monkeypatch.setattr(can_link, "inspect_link", lambda: pytest.fail("simulation touched CAN"))
    service.start()
    with pytest.raises(RuntimeError):
        service.bringup()
    assert service.status([]) is None


def test_startup_preference_and_ready_noop(setup, monkeypatch):
    service, bridge, link = setup
    service.set_auto(False)
    service.start()
    assert not service.status([link])["auto"]
    bridge.release_bus.assert_not_called()
    service.set_auto(True)
    monkeypatch.setattr(can_setup, "_authorize", lambda: None)
    monkeypatch.setattr(can_setup, "_configure", lambda repair: link.update(code="ready"))
    service.start()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and not bridge.reacquire_bus.called:
        time.sleep(0.01)
    bridge.reacquire_bus.assert_called_once()
    bridge.live_safety_status.return_value = SafetyStatus(can_ifindex=4)
    service.bringup()
    bridge.release_bus.assert_called_once_with(setup=True)
    assert not service.status([link])["feedback"]


@pytest.mark.parametrize("rpc", [False, True])
def test_l0_missing_then_retry_and_interlocks(tmp_path, monkeypatch, rpc):
    monkeypatch.setattr(can_link, "_idle", lambda: True)
    prof = load_profile(PROFILE)
    prof.primary_robot().lazy_enable = False
    path = tmp_path / "rt.sock"
    prefix = f"can_test_{uuid.uuid4().hex[:8]}"
    link = dict(name="can0", code="missing", ifindex=None)
    monkeypatch.setattr(real_rs, "inspect_link", lambda: link.copy())
    monkeypatch.setattr(can_link, "inspect_link", lambda: link.copy())
    ctrl = Mock()
    motor = ctrl.add_robstride_motor.return_value
    motor.robstride_get_param_f32_host_id.return_value = 0.25
    monkeypatch.setattr(real_rs, "Controller", Mock(return_value=ctrl))
    daemon = ReBotRTDaemon(prof, backend_override="real", socket_path=path, shm_prefix=prefix,
                           enable_keyboard_evdev=False)
    bridge = HubRuntimeBridge(prof, BeliefStore(daemon.robot_id), backend="real",
                              embedded=False, socket_path=path, shm_prefix=prefix)
    if rpc:
        bridge._rpc_client = RTDaemonClient(path)
    else:
        bridge.rt_daemon = daemon
    service = can_setup.CanSetup(lambda: bridge, lambda: prof)
    daemon.start()
    try:
        assert bridge.live_safety_status().can_error
        with pytest.raises(RuntimeError):
            bridge.enable_motors()
        real_rs.Controller.assert_not_called()
        link.update(code="down", ifindex=5)
        monkeypatch.setattr(can_setup, "_authorize", lambda: None)

        def configure(repair):
            assert not repair and bridge.live_safety_status().bus_released
            with pytest.raises(RuntimeError):
                bridge.enable_motors()
            with pytest.raises(RuntimeError):
                bridge.release_bus()
            with pytest.raises(RuntimeError):
                service.bringup()
            link["code"] = "ready"

        monkeypatch.setattr(can_setup, "_configure", configure)
        assert service.bringup()["ok"]
        assert bridge.live_safety_status().can_ifindex == 5
        deadline = time.monotonic() + 2
        while not bridge.live_safety_status().can_feedback_fresh and time.monotonic() < deadline:
            time.sleep(0.01)
        assert service.status([link])["feedback"]
        bridge.release_bus()
        with pytest.raises(RuntimeError):
            service.bringup()
        with pytest.raises(RuntimeError):
            bridge.enable_motors()
        bridge.reacquire_bus()
        link.update(ifindex=6)
        with pytest.raises(RuntimeError, match="适配器"):
            bridge.enable_motors()
        assert service.bringup()["ok"]
        assert bridge.live_safety_status().can_ifindex == 6
        motor.enable.assert_not_called()
        motor.send_mit.assert_not_called()
        daemon.trigger_estop()
        with pytest.raises(RuntimeError):
            service.bringup()
        assert bridge.live_safety_status().estop_latched
    finally:
        daemon.stop()


def test_gateway_rejects_remote_cross_origin_and_untrusted_input(tmp_path, monkeypatch):
    ctx = ReBotGatewayContext(PROFILE, backend="mock", mock_sensors=True, embedded=True,
                             port=18882, socket_path=tmp_path / "api.sock", recordings_dir=tmp_path)
    app = create_gateway_app(ctx)
    url = "http://127.0.0.1:18882"
    path = "/api/motors/can/bringup"
    local = TestClient(app, base_url=url, client=("127.0.0.1", 4444))
    remote = TestClient(app, base_url=url, client=("192.168.2.1", 4444))
    origin = {"Origin": url}
    assert local.post(path, headers=origin, json={}).status_code == 409
    ctx.bridge.backend_name = "real"
    action = Mock(return_value={"ok": True})
    monkeypatch.setattr(ctx.motors.can_setup, "bringup", action)
    assert remote.post(path, headers=origin, json={}).status_code == 403
    assert local.post(path, json={}).status_code == 403
    assert local.post(path, headers={"Origin": "https://example.com"}, json={}).status_code == 403
    assert local.post(path, headers={**origin, "x-forwarded-for": "127.0.0.1"}, json={}).status_code == 403
    assert local.post(path, headers=origin, json={"channel": "eth0"}).status_code == 422
    assert local.post(path, headers=origin, json={"confirm_reconfigure": "true"}).status_code == 422
    action.assert_not_called()
    assert local.post(path, headers=origin, json={}).status_code == 200
    action.assert_called_once_with(False)
    auto = "/api/motors/can/auto"
    assert remote.post(auto, headers=origin, json={"enabled": False}).status_code == 403
    assert local.post(auto, headers=origin, json={"enabled": False}).status_code == 200
    assert can_setup._preference().is_file()


@pytest.mark.parametrize("reason", ["enabled", "lease", "unreachable"])
def test_fail_closed_busy_or_unknown(setup, reason):
    service, bridge, _ = setup
    if reason == "enabled":
        bridge.live_safety_status.return_value = SafetyStatus(motors_enabled=True)
    elif reason == "lease":
        bridge.live_safety_status.return_value.active_lease.lease_id = "active"
    else:
        bridge.live_safety_status.side_effect = RuntimeError("offline")
    with pytest.raises(RuntimeError):
        service.bringup()
    bridge.release_bus.assert_not_called()


def test_separate_rt_python_auto_recovery(tmp_path, monkeypatch):
    """Launch the actual isolated CLI with fake driver and USB state, no evdev or sensors."""
    rt = get_hub_root() / ".envs/rt/bin/python"
    if not rt.exists():
        pytest.skip("isolated RT environment is not installed")
    path = tmp_path / "split.sock"
    marker = tmp_path / "up"
    prof = load_profile(PROFILE)
    bridge = HubRuntimeBridge(prof, BeliefStore(prof.primary_robot().robot_id), backend="real",
                              embedded=False, socket_path=path)
    bridge._rpc_client = RTDaemonClient(path)
    monkeypatch.setenv("REBOT_HUB_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.delenv("REBOT_LOG_SESSION_DIR", raising=False)
    bootstrap = """
import sys
from pathlib import Path
from unittest.mock import Mock
from rebot_rt_daemon.backends import real_rs
from rebot_rt_daemon.daemon import run_daemon_cli
from rebot_contracts import can_link
can_link._idle = lambda: True
marker = Path(sys.argv[3])
real_rs.inspect_link = lambda: dict(code="ready" if marker.exists() else "down", ifindex=42)
real_rs.Controller = Mock()
motor = real_rs.Controller.return_value.add_robstride_motor.return_value
motor.robstride_get_param_f32_host_id.return_value = 0.1
run_daemon_cli(sys.argv[1], "real", sys.argv[2], sys.argv[4], enable_evdev=False)
motor.enable.assert_not_called()
motor.send_mit.assert_not_called()
"""
    proc = subprocess.Popen([str(rt), "-B", "-c", bootstrap, str(PROFILE), str(path), str(marker),
                             "rb_can_" + uuid.uuid4().hex[:8]])
    try:
        deadline = time.monotonic() + 6
        while not path.exists() and time.monotonic() < deadline and proc.poll() is None:
            time.sleep(0.02)
        assert bridge.live_safety_status().can_error
        monkeypatch.setattr(can_link, "inspect_link", lambda: dict(
            name="can0", code="ready" if marker.exists() else "down", ifindex=42))
        monkeypatch.setattr(can_setup, "_authorize", lambda: None)
        monkeypatch.setattr(can_setup, "_configure", lambda repair: marker.touch())
        service = can_setup.CanSetup(lambda: bridge, lambda: prof)
        service.start()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and not bridge.live_safety_status().can_feedback_fresh:
            time.sleep(0.02)
        state = bridge.live_safety_status()
        assert state.can_ifindex == 42 and state.can_feedback_fresh
        assert not state.can_error and not state.motors_enabled
    finally:
        proc.terminate()
        proc.wait(timeout=5)
    assert proc.returncode == 0


def test_cold_boot_can_protocol_and_shared_receivers(monkeypatch):
    from unittest.mock import MagicMock

    probe = MagicMock()
    monkeypatch.setattr(can_link, "socket", SimpleNamespace(
        AF_CAN=29, SOCK_RAW=3, CAN_RAW=1, socket=probe))
    monkeypatch.setattr(Path, "exists", lambda self: False)
    rows = "receive list 'rx_all':\n  (any: no entry)\n  (can0: no entry)\n"
    monkeypatch.setattr(Path, "read_text", lambda self: rows)
    assert can_link._idle()
    probe.assert_called_once_with(29, 3, 1)
    probe.return_value.__exit__.assert_called_once()
    probe.return_value.__enter__.return_value.bind.assert_not_called()
    probe.return_value.__enter__.return_value.send.assert_not_called()
    for device in ("can0", "any"):
        monkeypatch.setattr(Path, "read_text", lambda self: rows + f"  {device} 000 00000000 raw\n")
        assert not can_link._idle()
    monkeypatch.setattr(Path, "read_text", Mock(side_effect=PermissionError))
    assert not can_link._idle()
