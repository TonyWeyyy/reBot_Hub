"""Tests for L1 rebot_sensor_daemon: Gemini 305 dynamic depth_scale, multi-cam SHM, and SEN0705 tactile SHM."""

from __future__ import annotations

import time
import uuid

import numpy as np
import pytest

from rebot_contracts import (
    ShmCameraRingBuffer,
    ShmTactileChannel,
    get_hub_root,
    load_profile,
)
from rebot_sensor_daemon import MockTactileDriver, ReBotSensorDaemon, convert_raw_depth_to_meters


def test_gemini305_dynamic_depth_scale_and_range_mask() -> None:
    # 0.2 mm/unit raw uint16 depth (Gemini 305 high-precision close-range mode)
    raw = np.array([[200, 1750, 7000]], dtype=np.uint16)  # 0.04m (too close), 0.35m (valid), 1.40m (too far)
    depth_m = convert_raw_depth_to_meters(raw, depth_scale_m_per_unit=0.0002, valid_min_m=0.07, valid_max_m=1.20)
    assert depth_m.dtype == np.float32
    assert depth_m[0, 0] == 0.0
    assert float(depth_m[0, 1]) == pytest.approx(0.35, abs=1e-5)
    assert depth_m[0, 2] == 0.0


def test_sensor_daemon_multicam_and_tactile_shm_roundtrip() -> None:
    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    from rebot_contracts.grippers import sync_gripper
    prof.assembly.end_effector = "tactile_gripper_v13"
    sync_gripper(prof)
    # Downscale resolution in test for speed while preserving multi-cam topology
    for c in prof.cameras:
        c.width, c.height = 160, 120
        c.fps = 30 if c.cam_id == "wrist_rgbd" else 20

    tag = uuid.uuid4().hex[:8]
    shm_prefix = f"rebot_s_{tag}"
    mock_tac = MockTactileDriver(prof.primary_robot().robot_id)
    mock_tac.set_contact_force(65.0)

    daemon = ReBotSensorDaemon(prof, force_mock=True, shm_prefix=shm_prefix, tactile_driver=mock_tac)
    daemon.start()
    try:
        time.sleep(0.20)
        assert "wrist_rgbd" in daemon.active_cameras
        assert "overhead_rgb" in daemon.active_cameras

        with ShmCameraRingBuffer("wrist_rgbd", width=160, height=120, create=False, prefix=f"{shm_prefix}_cam") as cr:
            out = cr.read_latest()
            assert out is not None
            rgb, depth_m, meta = out
            assert rgb.shape == (120, 160, 3) and rgb.dtype == np.uint8
            assert depth_m is not None and depth_m.dtype == np.float32
            assert float(depth_m[60, 80]) == pytest.approx(0.35, abs=1e-4)
            assert meta.depth_valid_min_m == pytest.approx(0.07)

        with ShmCameraRingBuffer("overhead_rgb", width=160, height=120, create=False, prefix=f"{shm_prefix}_cam") as oring:
            out2 = oring.read_latest()
            assert out2 is not None
            _, d2, meta2 = out2
            assert d2 is None and meta2.has_depth is False

        # Mismatched reader geometry must raise ValueError instead of decoding garbage bytes
        with pytest.raises(ValueError):
            with ShmCameraRingBuffer("overhead_rgb", width=80, height=60, create=False, prefix=f"{shm_prefix}_cam") as bad_ring:
                bad_ring.read_latest()

        with ShmTactileChannel(prof.primary_robot().robot_id, create=False, prefix=f"{shm_prefix}_tactile") as tr:
            # Apply contact force after tare
            mock_tac.set_contact_force(120.0)
            time.sleep(0.08)
            tf = tr.read()
            assert tf is not None
            assert tf.total_force_adc > 200.0
            assert tf.peak_cell_adc > 40.0
            from rebot_contracts.grippers import sync_gripper
            for jaw in ("rigid_gripper_official", "soft_gripper_tpu", "tactile_gripper_v13"):
                prof.assembly.end_effector=jaw
                capability=sync_gripper(prof)
                daemon.reconfigure_tactile()
                if not capability.tactile:
                    assert daemon.tactile_driver is daemon._tactile_thread is None
                    assert tr.read().sensor_ok is False and tr.read().total_force_adc == 0
                    assert not daemon._verified_pair
                else:
                    time.sleep(.12)
                    assert daemon._tactile_thread.is_alive() and tr.read().sensor_ok
    finally:
        daemon.stop()


def test_sen0705_fc04_protocol_and_row_reversal() -> None:
    import struct
    from rebot_sensor_daemon.tactile.sen0705_rs485 import (
        FC_READ_INPUT_REGISTERS,
        INPUTREG_GETDATAS,
        SEN0705TactileDriver,
        _crc16_modbus,
    )

    drv = SEN0705TactileDriver(port="/dev/nonexistent_test")
    assert drv.start_reg == INPUTREG_GETDATAS == 0x0007

    # Build valid FC 0x04 response where row 0..3 have distinct values 100, 200, 300, 400
    regs = [100] * 8 + [200] * 8 + [300] * 8 + [400] * 8
    body = struct.pack(">BBB32H", 1, FC_READ_INPUT_REGISTERS, 64, *regs)
    resp = body + struct.pack("<H", _crc16_modbus(body))

    class _FakeSer:
        is_open = True

        def __init__(self, data: bytes) -> None:
            self._buf = bytearray(data)
            self.written: list[bytes] = []

        def reset_input_buffer(self) -> None:
            pass

        def write(self, b: bytes) -> int:
            self.written.append(b)
            return len(b)

        def flush(self) -> None:
            pass

        def read(self, n: int) -> bytes:
            out = bytes(self._buf[:n])
            del self._buf[:n]
            return out

    fake = _FakeSer(resp)
    drv._ser = fake
    mat = drv._read_slave_32(1)
    assert mat is not None and mat.shape == (4, 8)
    # Request must use FC 0x04 and start_reg 0x0007
    assert fake.written[0][1] == FC_READ_INPUT_REGISTERS
    assert struct.unpack(">H", fake.written[0][2:4])[0] == INPUTREG_GETDATAS
    # Official DFRobot row reversal puts highest register block in row 0
    assert float(mat[0, 0]) == 400.0
    assert float(mat[3, 0]) == 100.0


def test_uvc_dynamic_device_resolution_avoids_rgbd_hijack(monkeypatch: pytest.MonkeyPatch) -> None:
    from rebot_contracts import CameraConfig
    from rebot_sensor_daemon.camera_discovery import DetectedUsbCamera
    from rebot_sensor_daemon.cameras import uvc as uvc_mod

    fake_cams = [
        DetectedUsbCamera(
            hardware_id="usb:2bc5:0670:4-2",
            device="/dev/video0",
            video_nodes=["/dev/video0", "/dev/video2"],
            product_name="Orbbec Gemini",
            serial="AY6B95F002P",
            usb_port="4-2",
            kind="rgbd",
            has_depth=True,
        ),
        DetectedUsbCamera(
            hardware_id="usb:2bdf:0296:3-4",
            device="/dev/video6",
            video_nodes=["/dev/video6"],
            product_name="1080P USB Camera",
            serial="DC474C08_P090101_SN0002",
            usb_port="3-4",
            kind="uvc",
            has_depth=False,
        ),
    ]
    monkeypatch.setattr(uvc_mod, "scan_usb_cameras", lambda: fake_cams)

    # Stale device=/dev/video0 must resolve by serial/usb_port to /dev/video6
    cfg = CameraConfig(
        cam_id="side_rgb",
        mount_slot="side",
        role="eye_to_hand",
        driver="uvc",
        serial="DC474C08_P090101_SN0002",
        usb_port="3-4",
        device="/dev/video0",
    )
    assert uvc_mod.resolve_uvc_device_path(cfg) == "/dev/video6"

    # Unmatched camera pointing to RGB-D /dev/video0 must raise rather than hijack Orbbec
    bad_cfg = CameraConfig(
        cam_id="unknown_rgb",
        mount_slot="custom",
        role="eye_to_hand",
        driver="uvc",
        device="/dev/video0",
    )
    with pytest.raises(RuntimeError, match="RGB-D"):
        uvc_mod.resolve_uvc_device_path(bad_cfg)


def test_sen0705_ch343p_discovery_skips_cameras_and_voice_and_generates_mm_ignore_udev(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pathlib import Path
    from rebot_sensor_daemon.tactile import sen0705_rs485 as tac_mod

    # Simulate no /dev/tactile_* symlinks present, with 2 USB cameras on ttyACM0/1, Yahboom voice on ttyUSB0, and 2 CH343P on ttyACM2/3
    orig_exists = Path.exists

    def _fake_exists(self: Path) -> bool:
        if str(self) in ("/dev/tactile_left", "/dev/tactile_right"):
            return False
        return orig_exists(self)

    monkeypatch.setattr(Path, "exists", _fake_exists)
    fake_ports = [
        {"device": "/dev/ttyACM0", "realpath": "/dev/ttyACM0", "vid": 0x2BDF, "pid": 0x0296, "chip": None, "serial": "CAM1", "location": "3-4:1.5", "description": "1080P USB Camera", "by_id": None, "by_path": None, "is_tactile_candidate": False, "is_voice": False, "is_camera": True},
        {"device": "/dev/ttyACM1", "realpath": "/dev/ttyACM1", "vid": 0x2BDF, "pid": 0x0289, "chip": None, "serial": "CAM2", "location": "3-3.4:1.4", "description": "1080P USB Camera", "by_id": None, "by_path": None, "is_tactile_candidate": False, "is_voice": False, "is_camera": True},
        {"device": "/dev/ttyUSB0", "realpath": "/dev/ttyUSB0", "vid": 0x1A86, "pid": 0x7522, "chip": None, "serial": None, "location": "3-2:1.0", "description": "USB Serial", "by_id": None, "by_path": None, "is_tactile_candidate": False, "is_voice": True, "is_camera": False},
        {"device": "/dev/ttyACM3", "realpath": "/dev/ttyACM3", "vid": 0x1A86, "pid": 0x55D3, "chip": "CH343P", "serial": "5CE5028172", "location": "3-7.4.2:1.0", "description": "USB Single Serial", "by_id": None, "by_path": None, "is_tactile_candidate": True, "is_voice": False, "is_camera": False},
        {"device": "/dev/ttyACM2", "realpath": "/dev/ttyACM2", "vid": 0x1A86, "pid": 0x55D3, "chip": "CH343P", "serial": "5CE5027223", "location": "3-7.4.4:1.0", "description": "USB Single Serial", "by_id": None, "by_path": None, "is_tactile_candidate": True, "is_voice": False, "is_camera": False},
    ]
    monkeypatch.setattr(tac_mod, "inspect_tactile_serial_ports", lambda: fake_ports)

    assert tac_mod.identify_tactile_adapter(0x1A86, 0x55D3) == "CH343P"
    assert tac_mod.identify_tactile_adapter(0x1A86, 0x7522) is None
    lp, rp = tac_mod.discover_sen0705_ports()
    # Deterministic sort by serial puts 5CE5027223 (/dev/ttyACM2) first and 5CE5028172 (/dev/ttyACM3) second
    assert (lp, rp) == ("/dev/ttyACM2", "/dev/ttyACM3")

    rules = tac_mod.generate_tactile_udev_rules(fake_ports[4], fake_ports[3])
    assert 'ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d3", ATTRS{serial}=="5CE5027223"' in rules
    assert 'ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="55d3", ATTRS{serial}=="5CE5028172"' in rules
    assert 'ENV{ID_MM_DEVICE_IGNORE}="1"' in rules
    assert 'ENV{ID_MM_PORT_IGNORE}="1"' in rules
    assert 'SYMLINK+="tactile_left"' in rules
    assert 'SYMLINK+="tactile_right"' in rules


def test_tactile_reconnect_log_throttled_and_optional_camera_info(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    from rebot_sensor_daemon import daemon as daemon_mod

    hub = get_hub_root()
    prof = load_profile(hub / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml")
    # Keep only optional overhead_rgb so we exercise optional camera skip without real USB hardware
    opt_cam = [c for c in prof.cameras if not c.required][0]
    prof.cameras = [opt_cam]

    logged: list[tuple[str, str, str, str]] = []

    def _capture_log(component: str, event: str, *, level: str = "INFO", summary: str = "", **kwargs: object) -> None:
        logged.append((component, event, level, summary))

    monkeypatch.setattr(daemon_mod, "log_hub_event", _capture_log)

    tag = uuid.uuid4().hex[:8]
    mock_tac = MockTactileDriver(prof.primary_robot().robot_id)
    d = ReBotSensorDaemon(prof, force_mock=True, shm_prefix=f"rebot_s_{tag}", tactile_driver=mock_tac)
    monkeypatch.setattr(
        daemon_mod,
        "create_camera_driver",
        lambda _cfg, **_kw: (_ for _ in ()).throw(RuntimeError("not plugged")),
    )
    d.start()
    try:
        assert opt_cam.cam_id in d.skipped_optional_cameras
        opt_events = [e for e in logged if e[1] == "camera_optional_skipped"]
        assert len(opt_events) == 1
        assert opt_events[0][2] == "INFO"
        assert not [e for e in logged if e[1] == "camera_open_failed"]
    finally:
        d.stop()

    # Now verify _tactile_loop logs tactile_reconnect_failed at most once across repeated failures and recovers once
    logged.clear()
    d2 = ReBotSensorDaemon(prof, force_mock=False, shm_prefix=f"rebot_t_{tag}")
    d2._tactile_opened = False
    d2._tactile_retry_interval_s = 0.01

    class _FlakyTactile:
        is_healthy = False
        active_ports = {"left": "/dev/ttyACM2", "right": "/dev/ttyACM3"}
        resolved_ports = {"left": "/dev/ttyACM2", "right": "/dev/ttyACM3"}
        adapter_chips = {"left": "CH343P", "right": "CH343P"}

        def __init__(self) -> None:
            self.attempts = 0

        def open(self) -> None:
            self.attempts += 1
            if self.attempts < 4:
                raise OSError("device disconnected")
            self.is_healthy = True

        def tare(self, samples: int = 5) -> None:
            pass

        def read_raw_arrays(self) -> tuple[np.ndarray, np.ndarray]:
            d2._stop_evt.set()
            return np.zeros((4, 8), dtype=np.float32), np.zeros((4, 8), dtype=np.float32)

    class _FakeChan:
        def write(self, _frame: object) -> None:
            pass

    flaky = _FlakyTactile()
    timer = threading.Timer(2.0, d2._stop_evt.set)
    timer.start()
    try:
        d2._tactile_loop(flaky, _FakeChan())  # type: ignore[arg-type]
    finally:
        timer.cancel()

    assert flaky.attempts >= 4
    fail_logs = [e for e in logged if e[1] == "tactile_reconnect_failed"]
    ok_logs = [e for e in logged if e[1] == "tactile_reconnected"]
    assert len(fail_logs) == 1 and fail_logs[0][2] == "WARNING"
    assert len(ok_logs) == 1 and ok_logs[0][2] == "INFO"


def test_v13_tactile_restore_and_single_frame_glitch_tolerance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path
    import yaml
    from rebot_contracts import load_profile, v13
    from rebot_sensor_daemon.tactile.sen0705_rs485 import SEN0705TactileDriver

    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    profile = load_profile(Path("configs/profiles/b601_rs_workstation.yaml"))
    robot = profile.primary_robot()
    robot.calibration_status.tactile_stale = False
    calib_dir = tmp_path / "calibrations" / robot.robot_id
    calib_dir.mkdir(parents=True, exist_ok=True)
    raw_l = np.full((4, 8), 12.5, dtype=np.float32)
    raw_r = np.full((4, 8), 7.25, dtype=np.float32)
    (calib_dir / "tactile_l1_l6_latest.yaml").write_text(
        yaml.safe_dump(
            {
                "robot_id": robot.robot_id,
                "model": "V13.1",
                "report_sha256": v13.DIGEST,
                "serials": list(v13.SERIALS),
                "gains": list(v13.GAINS),
                "baseline_left_4x8": np.zeros((4, 8)).tolist(),
                "baseline_right_4x8": np.zeros((4, 8)).tolist(),
                "raw_baseline_left_4x8": raw_l.tolist(),
                "raw_baseline_right_4x8": raw_r.tolist(),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    daemon = ReBotSensorDaemon(profile, force_mock=False)
    driver = SEN0705TactileDriver(left_port="/dev/nonexistent_l", right_port="/dev/nonexistent_r")
    driver.require_v13 = True
    assert daemon._restore_persisted_tactile_calibration(driver, strict=True) is True
    assert daemon._verified_pair is True
    assert daemon._pair_stage == "done"
    assert not robot.calibration_status.tactile_stale
    assert np.allclose(driver._baseline_l, raw_l)
    assert np.allclose(driver._baseline_r, raw_r)

    # Simulate single-frame partial read glitch followed by normal frame, then disconnect + reconnect.
    frames_out: list[object] = []
    reads = [(True, True), (True, False), (True, True), (False, False)]
    idx = {"i": 0}
    pressure = np.zeros((4, 8), dtype=np.float32)
    driver._ser_left = object()
    driver._ser_right = object()
    driver._has_ever_read = True
    reopened = {"count": 0}

    def fake_open() -> None:
        reopened["count"] += 1
        driver._ser_left = object()
        driver._ser_right = object()
        driver._consecutive_failures = 0

    def fake_read() -> tuple[np.ndarray, np.ndarray]:
        i = idx["i"]
        idx["i"] += 1
        if i >= len(reads):
            daemon._stop_evt.set()
            return pressure, pressure
        drv_ok, pair_ok = reads[i]
        driver.last_pair_complete = pair_ok
        driver._consecutive_failures = 0 if drv_ok else driver._max_consecutive_failures
        return pressure, pressure

    monkeypatch.setattr(driver, "open", fake_open)
    monkeypatch.setattr(driver, "read_raw_arrays", fake_read)

    class _CaptureChan:
        def write(self, frame: object) -> None:
            frames_out.append(frame)

    daemon._tactile_opened = True
    daemon._tactile_retry_interval_s = 0.01
    daemon._tactile_loop(driver, _CaptureChan())  # type: ignore[arg-type]

    assert frames_out[0].sensor_ok is True and frames_out[0].v13_verified is True  # type: ignore[attr-defined]
    assert frames_out[1].sensor_ok is False and frames_out[1].v13_verified is False  # type: ignore[attr-defined]
    assert frames_out[2].sensor_ok is True and frames_out[2].v13_verified is True  # type: ignore[attr-defined]
    assert daemon._verified_pair is True
    assert not robot.calibration_status.tactile_stale
    assert reopened["count"] == 1

    # Reconnect after a real disconnect restores verified state & baselines.
    daemon._stop_evt.clear()
    driver._consecutive_failures = driver._max_consecutive_failures
    driver._baseline_l.fill(0.0)
    driver._baseline_r.fill(0.0)
    idx["i"] = 0

    def fake_read_once() -> tuple[np.ndarray, np.ndarray]:
        driver.last_pair_complete = True
        driver._consecutive_failures = 0
        daemon._stop_evt.set()
        return pressure, pressure

    monkeypatch.setattr(driver, "read_raw_arrays", fake_read_once)
    daemon._tactile_opened = True
    daemon._tactile_loop(driver, _CaptureChan())  # type: ignore[arg-type]
    assert reopened["count"] == 2
    assert daemon._verified_pair is True
    assert not robot.calibration_status.tactile_stale
    assert np.allclose(driver._baseline_l, raw_l)
    assert np.allclose(driver._baseline_r, raw_r)
