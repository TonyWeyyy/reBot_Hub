"""CAN recovery with isolated unix RPC and fake SDK only. No system link or CAN device access."""
import struct
import threading
import time
import uuid
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rebot_calib_plugins import motor_diagnostics as studio
from rebot_contracts import can_link, get_hub_root, load_profile
from rebot_core import BeliefStore, HubRuntimeBridge
from rebot_rt_daemon import ReBotRTDaemon, RTDaemonClient
from rebot_rt_daemon.backends import feedback_watch, real_rs


def wait_until(predicate, timeout=3.):
    end = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < end
        time.sleep(.01)


@pytest.fixture
def arm(tmp_path, monkeypatch):
    prof = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    path = tmp_path / "isolated.sock"
    link = dict(name="can0", ifindex=23, code="ready", up=True)
    monkeypatch.setattr(can_link, "_idle", lambda: True)
    for module in [real_rs, can_link, studio]:
        monkeypatch.setattr(module, "inspect_link", lambda *a: link.copy())
    monkeypatch.setattr(studio, "probe_can_interfaces", lambda: [link.copy()])
    replies = set()
    started = threading.Event()
    calls = []
    motors = {}
    def read(mid, param, host, timeout=1000):
        assert host == 253
        calls.append((mid, param, timeout, threading.current_thread().name))
        started.set()
        if mid not in replies:
            time.sleep(timeout / 1000)
            raise TimeoutError()
        return 48.2 if param == 0x701C else .01 * mid
    for mid in range(1, 8):
        m = motors[mid] = Mock()
        m.robstride_get_param_f32_host_id.side_effect = lambda *a, i=mid: read(i, *a)
        m.robstride_ping_host_id.side_effect = TimeoutError
        m.robstride_get_fault_report.return_value = (0, 0)
        m.robstride_get_param_i8.return_value = 0
        m.get_state.return_value = SimpleNamespace(pos=.01*mid, vel=0., torq=0., status_code=0, t_mos=26.)
    ctrl = Mock()
    ctrl.add_robstride_motor.side_effect = lambda mid, *a: motors[mid]
    monkeypatch.setattr(real_rs, "Controller", Mock(return_value=ctrl))
    monkeypatch.setattr(studio, "_mb", Mock(Controller=Mock(return_value=ctrl)))
    monkeypatch.setattr(feedback_watch, "FeedbackWatch", Mock(side_effect=AssertionError("unexpected CAN watch")))
    d = ReBotRTDaemon(prof, backend_override="real", socket_path=path, enable_keyboard_evdev=False,
                      shm_prefix="recover_"+uuid.uuid4().hex[:8])
    b = HubRuntimeBridge(prof, BeliefStore(d.robot_id), backend="real", embedded=False, socket_path=path)
    b._rpc_client = RTDaemonClient(path)
    service = studio.MotorDiagnosticsService(lambda: prof, lambda: b, lambda: b.belief)
    d.start()
    try:
        assert started.wait(1)
        yield SimpleNamespace(rt=d, bridge=b, service=service, link=link, motors=motors,
                              calls=calls, replies=replies, ctrl=ctrl)
    finally:
        d.stop()


def test_unpowered_partial_and_reconnect(arm):
    b = arm.bridge
    time.sleep(.4)
    assert len(arm.calls) == 7
    assert all(c[2:] == (38, "rebot-can-passive") for c in arm.calls)
    assert arm.rt._perf_ticks > 35  # L0 progressed throughout the offline read
    status = arm.service.status_payload()
    assert status["can_setup"]["connected"] and not status["can_setup"]["feedback"]
    assert status["can_setup"]["missing_ids"] == list(range(1, 8))
    for card in status["motors"]:
        assert not card["online"] and card["source"] == "unconfirmed"
        assert all(card[k] is None for k in ("vbus_v", "pos_rad", "t_mos_c", "fault_bits"))
    arm.replies.update(range(1, 7))
    wait_until(lambda: b.live_safety_status().can_feedback_count == 6)
    assert b.live_safety_status().can_missing_ids == [7]
    assert not arm.rt.backend.read_feedback().can_ok
    with pytest.raises(RuntimeError, match="七轴反馈"):
        b.enable_motors()
    arm.replies.add(7)
    wait_until(lambda: b.live_safety_status().can_feedback_fresh)
    assert b.live_safety_status().can_last_reply_ts
    assert arm.rt.backend.read_feedback().q_act.tolist() == pytest.approx([.01,.02,.03,.04,.05,.06])
    for m in arm.motors.values():
        m.enable.assert_not_called()
        m.send_mit.assert_not_called()
        m.disable.assert_not_called()


def test_no_reply_self_check_then_repeated_scan(arm):
    t = time.monotonic()
    report = arm.service.self_check_arm()
    assert not report["ok"] and report["summary"]["FAIL"] == 7
    assert time.monotonic() - t < 2
    first = arm.bridge.live_safety_status()
    assert first.can_last_operation_id and not first.bus_released and not first.can_error
    arm.replies.update(range(1, 8))
    for _ in range(2):
        result = arm.service.scan_bus(timeout_ms=50, read_parameters=False)
        assert result["detected_count"] == 7
        assert not arm.bridge.live_safety_status().bus_released
    wait_until(lambda: arm.bridge.live_safety_status().can_feedback_fresh)
    assert first.can_last_operation_id != arm.bridge.live_safety_status().can_last_operation_id
    arm.ctrl.shutdown.assert_not_called()


def test_lost_rpc_ack_owner_reconciled(arm, monkeypatch):
    b = arm.bridge
    call = b._rpc_client.call
    def lose_ack(req):
        result = call(req)
        if req["op"] in ("release_bus", "reacquire_bus"):
            assert result["ok"]
            raise TimeoutError("test dropped acknowledgement")
        return result
    monkeypatch.setattr(b._rpc_client, "call", lose_ack)
    with pytest.raises(RuntimeError, match="超时"):
        b.release_bus()
    assert not b.live_safety_status().bus_released
    assert arm.service.can_setup.status([arm.link])["connected"]


@pytest.mark.parametrize("occupied", [True, False])
def test_owner_dies_and_foreign_clients_cannot_steal(arm, monkeypatch, occupied):
    b = arm.bridge
    st = b.release_bus()
    assert st.can_operation_id and st.bus_released
    with pytest.raises(RuntimeError, match="编号"):
        arm.rt.reacquire_bus(operation=uuid.uuid4().hex)
    time.sleep(.35)
    assert b.live_safety_status().bus_released
    monkeypatch.setattr(can_link, "_idle", lambda: not occupied)
    b._maintenance.owner[1].close()
    b._maintenance.owner = None
    wait_until(lambda: not b.live_safety_status().bus_released)
    state = b.live_safety_status()
    assert not state.motors_enabled
    if occupied:
        assert state.can_recovery == "retry" and state.can_error and not arm.rt.backend.bus_connected
        monkeypatch.setattr(can_link, "_idle", lambda: True)
        assert arm.service.can_setup.bringup()["ok"]
    else:
        assert state.can_recovery == "recovered"
    assert arm.rt.backend.bus_connected


def test_adapter_replaced_during_action(arm):
    b = arm.bridge
    b.release_bus()
    arm.link["ifindex"] += 1
    with pytest.raises(RuntimeError, match="更换"):
        b.reacquire_bus()
    status = arm.service.can_setup.status([arm.link])
    assert not status["connected"] and not status["locked"] and status["recovery"] == "retry"
    assert arm.service.can_setup.bringup()["ok"]
    assert b.live_safety_status().can_ifindex == arm.link["ifindex"]


def test_lost_status_distinct_from_no_feedback(arm, monkeypatch):
    monkeypatch.setattr(arm.bridge._rpc_client, "call", Mock(side_effect=TimeoutError()))
    assert "超时" in arm.service.can_setup.status([arm.link])["error"]
    assert not arm.bridge.get_safety_status().rt_connected
    monkeypatch.setattr(arm.bridge._rpc_client, "call", Mock(side_effect=ConnectionRefusedError()))
    assert "断开" in arm.service.can_setup.status([arm.link])["error"]
    with pytest.raises(RuntimeError):
        arm.service.self_check_arm()


def test_watch_filters_old_and_partial_frames(monkeypatch):
    watch = feedback_watch.FeedbackWatch.__new__(feedback_watch.FeedbackWatch)
    watch.rx = dict.fromkeys(range(1, 8), 0.)
    watch.drive_status = {}
    watch.not_before = 99.99
    monkeypatch.setattr(feedback_watch, "time", SimpleNamespace(time=lambda: 100.))
    def packet(mid, ns):
        return (struct.pack("=IB3x8x", 0x828000FD | mid << 8, 8),
                [(feedback_watch.socket.SOL_SOCKET, 35, struct.pack("=qq", 99, ns))], 0, None)
    watch.sock = Mock()
    watch.sock.recvmsg.side_effect = [packet(i, 999000000) for i in range(1,7)] + [
        packet(7, 988000000), BlockingIOError(), packet(7, 999000000), BlockingIOError()]
    assert not watch.recent()
    assert watch.recent()
    assert watch.drive_status == dict.fromkeys(range(1, 8), 0x80)
    monkeypatch.setattr(feedback_watch, "time", SimpleNamespace(time=lambda: 100.021))
    assert not watch.fresh_ids()


@pytest.mark.parametrize("slow", [True, False])
def test_initial_handshake_uses_fake_handles_only(arm, monkeypatch, slow):
    arm.replies.update(range(1, 8))
    wait_until(lambda: arm.bridge.live_safety_status().can_feedback_fresh)
    watch = Mock()
    watch.rx = dict.fromkeys(range(1,8),time.time())
    watch.drive_status = dict.fromkeys(watch.rx, 0x80)
    watch._mono_rx = dict.fromkeys(watch.rx, time.monotonic())
    watch.ages_s.return_value = dict.fromkeys(watch.rx, .005)
    watch.fresh_ids.return_value = tuple(watch.rx)
    watch.recent.side_effect = (lambda: False) if slow else lambda: watch.recent.call_count > 2
    monkeypatch.setattr(feedback_watch, "FeedbackWatch", lambda cfg: watch)
    if slow:
        with pytest.raises(RuntimeError, match="握手"):
            arm.bridge.enable_motors()
        assert not arm.rt.backend.enabled
        for m in arm.motors.values():
            assert m.disable.call_count == 2
    else:
        assert arm.bridge.enable_motors().motors_enabled
        with pytest.raises(RuntimeError):
            arm.bridge.release_bus()
        arm.rt.backend.disable(force=True)


def test_maintenance_exception_and_partial_status(arm):
    with pytest.raises(ValueError, match="cancelled"):
        with arm.service._exclusive_real_can_access("can0"):
            raise ValueError("cancelled")
    assert arm.bridge.live_safety_status().can_ifindex == 23
    arm.replies.update(range(1, 8))
    wait_until(lambda: arm.bridge.live_safety_status().can_feedback_fresh)
    cards = arm.service.status_payload()["motors"]
    assert [m["pos_rad"] for m in cards] == pytest.approx([.01,.02,.03,.04,.05,.06,.07])
    assert all(m["online"] and m["t_mos_c"] is None and m["vbus_v"] is None for m in cards)
    arm.replies.remove(2)
    wait_until(lambda: arm.bridge.live_safety_status().can_feedback_count == 6)
    cards = arm.service.status_payload()["motors"]
    assert not cards[1]["online"] and cards[1]["pos_rad"] is None
    assert all(m["pos_rad"] is None for m in cards)


def test_delayed_release_cannot_run_after_timeout(arm, monkeypatch):
    b = arm.bridge
    call = b._rpc_client.call
    delayed = []
    def timeout_before_delivery(req):
        if req["op"] == "release_bus":
            delayed.append(req)
            raise TimeoutError()
        return call(req)
    monkeypatch.setattr(b._rpc_client, "call", timeout_before_delivery)
    with pytest.raises(RuntimeError, match="超时"):
        b.release_bus()
    assert not call(delayed[0])["ok"]
    assert b.live_safety_status().can_ifindex == 23
    assert not b.live_safety_status().bus_released


def test_orphan_during_estop_does_not_reopen(arm):
    b = arm.bridge
    b.release_bus()
    arm.rt.trigger_estop("test")
    b._maintenance.owner[1].close()
    b._maintenance.owner = None
    wait_until(lambda: not b.live_safety_status().bus_released)
    assert b.live_safety_status().estop_latched
    assert not arm.rt.backend.bus_connected
    with pytest.raises(RuntimeError):
        arm.service.can_setup.bringup()


def test_usb_warning_needs_driver_evidence(arm, monkeypatch):
    from rebot_calib_plugins import can_setup
    arm.link["driver"] = "peak_usb"
    monkeypatch.setattr(can_setup, "_run", Mock(return_value=SimpleNamespace(
        returncode=0, stdout="peak_usb x can0: Rx urb aborted (-32)")))
    status = arm.service.status_payload()["can_setup"]
    assert "USB-CAN" in status["usb_warning"]
    assert status["connected"] and not status["feedback"]


def test_feedback_watch_burst_drain_and_ntp_fallback(monkeypatch):
    watch = feedback_watch.FeedbackWatch.__new__(feedback_watch.FeedbackWatch)
    watch.rx = dict.fromkeys(range(1, 8), 0.)
    watch._mono_rx = dict.fromkeys(range(1, 8), 0.)
    watch.not_before = 100.0
    watch._mono_not_before = 10.0
    monkeypatch.setattr(feedback_watch, "time", SimpleNamespace(time=lambda: 100.005, monotonic=lambda: 10.005))

    def packet(mid, sec, ns):
        return (
            struct.pack("=IB3x8x", 0x820000FD | mid << 8, 8),
            [(feedback_watch.socket.SOL_SOCKET, 35, struct.pack("=qq", sec, ns))],
            0,
            None,
        )

    # Burst > 512 frames without BlockingIOError must still succeed using latest timestamps.
    burst = [packet(((i % 7) + 1), 100, 1_000_000) for i in range(520)]
    watch.sock = Mock()
    watch.sock.recvmsg.side_effect = burst
    assert watch.recent()

    # Simulated backward CLOCK_REALTIME (NTP step): wall clock is behind packet ts, monotonic is fresh.
    monkeypatch.setattr(feedback_watch, "time", SimpleNamespace(time=lambda: 99.900, monotonic=lambda: 10.015))
    assert len(watch.fresh_ids()) == 7

    # Once monotonic also expires past 20 ms, fresh_ids drops to empty.
    monkeypatch.setattr(feedback_watch, "time", SimpleNamespace(time=lambda: 99.900, monotonic=lambda: 10.030))
    assert len(watch.fresh_ids()) == 0


def test_feedback_watch_socketcan_filter_mask_excludes_can_err_flag(monkeypatch):
    assert (feedback_watch.FeedbackWatch.CAN_FILTER_MASK & 0x20000000) == 0
    assert feedback_watch.FeedbackWatch.CAN_FILTER_MASK == 0xDF0000FF

    fake_sock = Mock()
    monkeypatch.setattr(feedback_watch.socket, "socket", lambda *a, **k: fake_sock)
    cfg = SimpleNamespace(
        host_id=0xFD,
        can_channel="can0",
        motors=[SimpleNamespace(motor_id=i) for i in range(1, 8)],
    )
    feedback_watch.FeedbackWatch(cfg)

    expected_id = 0x82000000 | cfg.host_id
    expected_mask = 0xDF0000FF
    fake_sock.setsockopt.assert_any_call(
        feedback_watch.socket.SOL_CAN_RAW,
        feedback_watch.socket.CAN_RAW_FILTER,
        struct.pack("=II", expected_id, expected_mask),
    )

    # Bitwise match: disabled, enabled, and fault-flagged Type-2 replies match; TX/Type-17/wrong-host do not.
    for frame_id in (0x820001FD, 0x820007FD, 0x828001FD, 0x828007FD, 0x82BF07FD):
        assert (frame_id & expected_mask) == (expected_id & expected_mask)
    for frame_id in (0x8400FD01, 0x910001FD, 0x828001FE):
        assert (frame_id & expected_mask) != (expected_id & expected_mask)
