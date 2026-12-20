"""Regression tests for RT daemon IPC isolation, live-socket protection, and graceful disconnect handling."""

from __future__ import annotations

import socket
import time
from pathlib import Path

from fastapi.testclient import TestClient

from rebot_contracts import ControlMode, get_hub_root, load_profile
from rebot_core import BeliefStore, HubRuntimeBridge
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_rt_daemon import RTDaemonClient, ReBotRTDaemon


def _profile_path() -> Path:
    return get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


def test_mock_bridge_and_gateway_auto_isolate_from_real_socket(tmp_path: Path) -> None:
    prof = load_profile(_profile_path())
    real_sock = Path(f"/tmp/rebot_hub/rt_{prof.primary_robot().robot_id}.sock")

    belief = BeliefStore(robot_id=prof.primary_robot().robot_id)
    bridge = HubRuntimeBridge(prof, belief, backend="mock", mock_sensors=True, embedded=True, enable_evdev=False)
    assert bridge._socket_path != real_sock
    assert bridge._shm_prefix != "rebot_shm"

    bridge.start()
    try:
        assert bridge.is_rt_connected() is True
        assert bridge._socket_path.exists()
    finally:
        bridge.stop()
    assert not bridge._socket_path.exists()

    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
    )
    assert ctx.bridge._socket_path != real_sock
    assert ctx.bridge._shm_prefix != "rebot_shm"


def test_rt_daemon_refuses_to_overwrite_live_socket(tmp_path: Path) -> None:
    prof = load_profile(_profile_path())
    live_sock = tmp_path / "live_real.sock"

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(live_sock))
    srv.listen(4)
    try:
        daemon = ReBotRTDaemon(
            prof,
            backend_override="mock",
            socket_path=live_sock,
            shm_prefix="t_live_guard",
            enable_keyboard_evdev=False,
        )
        try:
            daemon.start()
            raise AssertionError("Expected RuntimeError when another live listener owns the socket")
        except RuntimeError as exc:
            assert "already active" in str(exc)

        # Crucially, failed startup / cleanup MUST NOT unlink the live listener's socket!
        assert live_sock.exists()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.5)
            probe.connect(str(live_sock))
    finally:
        srv.close()
        if live_sock.exists():
            live_sock.unlink()


def test_bridge_rpc_disconnect_degrades_gracefully_and_health_reports_false(tmp_path: Path) -> None:
    prof = load_profile(_profile_path())
    belief = BeliefStore(robot_id=prof.primary_robot().robot_id)
    missing_sock = tmp_path / "missing_rt.sock"

    bridge = HubRuntimeBridge(
        prof,
        belief,
        backend="mock",
        mock_sensors=True,
        embedded=False,
        enable_evdev=False,
        socket_path=missing_sock,
        shm_prefix="t_disc",
    )
    bridge._rpc_client = RTDaemonClient(missing_sock)

    assert bridge.is_rt_connected() is False
    st = bridge.get_safety_status()
    assert st.robot_id == prof.primary_robot().robot_id
    assert st.motors_enabled is False
    assert st.active_mode == ControlMode.STANDBY_ZERO

    try:
        bridge.enable_motors()
        raise AssertionError("Expected RuntimeError when RT socket is unreachable")
    except RuntimeError as exc:
        assert "断开" in str(exc) or "不可达" in str(exc)

    # Also verify /api/health & /api/state when simulated split_rt RPC client loses its socket
    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap2",
        shm_prefix="t_disc_gw",
        socket_path=tmp_path / "gw_disc.sock",
    )
    ctx.start()
    orig_rt_daemon = ctx.bridge.rt_daemon
    orig_rpc_client = ctx.bridge._rpc_client
    try:
        time.sleep(0.1)
        # Simulate split RT client whose UDS vanished
        ctx.bridge.rt_daemon = None
        ctx.bridge._rpc_client = RTDaemonClient(missing_sock)

        app = create_gateway_app(ctx)
        with TestClient(app) as client:
            h = client.get("/api/health")
            assert h.status_code == 200
            assert h.json()["rt_connected"] is False

            st_res = client.get("/api/state")
            assert st_res.status_code == 200
            assert st_res.json()["safety"]["motors_enabled"] is False

            en_res = client.post("/api/robot/enable")
            assert en_res.status_code == 400
            assert "断开" in en_res.json()["detail"] or "不可达" in en_res.json()["detail"]
    finally:
        ctx.bridge.rt_daemon = orig_rt_daemon
        ctx.bridge._rpc_client = orig_rpc_client
        ctx.stop()
