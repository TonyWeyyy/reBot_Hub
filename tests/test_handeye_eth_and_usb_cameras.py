"""Tests for Eye-to-Hand (ETH) calibration, USB camera discovery/binding, and v1.0 app version."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from rebot_calib_plugins import load_saved_handeye_summary, solve_handeye_eye_to_hand, solve_handeye_rigid
from rebot_contracts import get_hub_root
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_sensor_daemon import recommend_slot_assignments, scan_usb_cameras


def test_solve_handeye_eye_to_hand_recovers_exact_se3(tmp_path: Path) -> None:
    # Known rigid external camera -> base SE(3) transform (90 deg yaw + pitch + translation)
    theta = np.deg2rad(90.0)
    R_true = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    t_true = np.array([0.82, -0.15, 0.54], dtype=np.float64)
    pts_cam = np.array(
        [
            [0.10, 0.05, 0.45],
            [-0.12, 0.08, 0.52],
            [0.04, -0.14, 0.61],
            [0.15, 0.12, 0.68],
            [-0.08, -0.09, 0.49],
        ],
        dtype=np.float64,
    )
    pts_base = (R_true @ pts_cam.T).T + t_true

    res = solve_handeye_eye_to_hand(pts_cam, pts_base, cam_id="front_rgb", save_dir=tmp_path)
    assert res.calibrated is True
    assert res.mode == "eye_to_hand"
    assert res.transform_name == "T_cam2base"
    assert res.t_cam2base_4x4 is not None
    assert res.residual_pos_rmse_m < 1e-9
    assert np.allclose(res.t_cam2base_4x4[:3, :3], R_true, atol=1e-7)
    assert np.allclose(res.t_cam2base_4x4[:3, 3], t_true, atol=1e-7)
    assert res.snapshot_path is not None and res.snapshot_path.is_file()

    saved = yaml.safe_load((tmp_path / "front_rgb_latest.yaml").read_text(encoding="utf-8"))
    assert saved["mode"] == "eye_to_hand"
    assert saved["transform_name"] == "T_cam2base"
    assert "t_cam2base_4x4" in saved

    # Verify EIH remains unaffected and summary reads both
    eih = solve_handeye_rigid(pts_cam, pts_cam + np.array([0.06, -0.01, 0.08]), cam_id="wrist_rgbd", save_dir=tmp_path)
    assert eih.mode == "eye_in_hand"
    assert eih.transform_name == "T_cam2tcp"
    summary = load_saved_handeye_summary(tmp_path)
    assert summary["front_rgb"]["mode"] == "eye_to_hand"
    assert summary["wrist_rgbd"]["mode"] == "eye_in_hand"


def test_scan_usb_cameras_groups_multistream_and_skips_metadata(tmp_path: Path) -> None:
    sysfs = tmp_path / "video4linux"
    usb_root = tmp_path / "usb_devices"
    sysfs.mkdir()

    def _mk_usb_dev(port: str, vid: str, pid: str, prod: str, serial: str, interfaces: list[tuple[str, int, str]]) -> None:
        u = usb_root / port
        u.mkdir(parents=True, exist_ok=True)
        (u / "idVendor").write_text(vid, encoding="utf-8")
        (u / "idProduct").write_text(pid, encoding="utf-8")
        (u / "product").write_text(prod, encoding="utf-8")
        (u / "serial").write_text(serial, encoding="utf-8")
        for iface_name, idx, vnode in interfaces:
            iface_dir = u / iface_name
            iface_dir.mkdir(exist_ok=True)
            vdir = sysfs / vnode
            vdir.mkdir()
            (vdir / "index").write_text(str(idx), encoding="utf-8")
            (vdir / "name").write_text(prod, encoding="utf-8")
            (vdir / "device").symlink_to(iface_dir)

    # Multi-stream Orbbec RGB-D (video0/2/4 capture + video1/3 metadata -> must collapse into 1 device)
    _mk_usb_dev(
        "4-2",
        "2bc5",
        "0670",
        "Orbbec(R) Gemini(TM)",
        "AY6B95F002P",
        [
            ("4-2:1.0", 0, "video0"),
            ("4-2:1.0", 1, "video1"),
            ("4-2:1.2", 0, "video2"),
            ("4-2:1.2", 1, "video3"),
            ("4-2:1.4", 0, "video4"),
        ],
    )
    # Two distinct 1080P UVC cameras
    _mk_usb_dev(
        "3-3.4",
        "2bdf",
        "0289",
        "1080P USB Camera",
        "SN_FRONT_01",
        [("3-3.4:1.0", 0, "video6"), ("3-3.4:1.0", 1, "video7")],
    )
    _mk_usb_dev(
        "3-4",
        "2bdf",
        "0296",
        "1080P USB Camera",
        "SN_SIDE_02",
        [("3-4:1.0", 0, "video8"), ("3-4:1.0", 1, "video9")],
    )

    cams = scan_usb_cameras(sysfs_root=sysfs, probe_v4l2_caps=False)
    assert len(cams) == 3
    assert cams[0].has_depth is True
    assert cams[0].product_name == "Orbbec Gemini 2"
    assert cams[0].recommended_driver == "orbbec_gemini2"
    assert cams[0].video_nodes == ["/dev/video0", "/dev/video2", "/dev/video4"]
    assert cams[1].device == "/dev/video6" and cams[1].recommended_driver == "uvc"
    assert cams[2].device == "/dev/video8" and cams[2].recommended_driver == "uvc"

    rec = recommend_slot_assignments(cams)
    assert rec["wrist"] == cams[0].hardware_id
    assert rec["front"] == cams[1].hardware_id
    assert rec["side"] == cams[2].hardware_id

    # Companion check: Gemini 305 PID 0840 maps to orbbec_gemini305 / Orbbec Gemini 305
    sysfs_305 = tmp_path / "video4linux_305"
    usb_305 = tmp_path / "usb_305"
    sysfs_305.mkdir()
    u305 = usb_305 / "4-3"
    u305.mkdir(parents=True, exist_ok=True)
    (u305 / "idVendor").write_text("2bc5", encoding="utf-8")
    (u305 / "idProduct").write_text("0840", encoding="utf-8")
    (u305 / "product").write_text("Orbbec(R) Gemini(TM)", encoding="utf-8")
    (u305 / "serial").write_text("SN305TEST", encoding="utf-8")
    iface305 = u305 / "4-3:1.0"
    iface305.mkdir()
    v305 = sysfs_305 / "video0"
    v305.mkdir()
    (v305 / "index").write_text("0", encoding="utf-8")
    (v305 / "name").write_text("Orbbec Gemini", encoding="utf-8")
    (v305 / "device").symlink_to(iface305)
    cams_305 = scan_usb_cameras(sysfs_root=sysfs_305, probe_v4l2_caps=False)
    assert len(cams_305) == 1
    assert cams_305[0].product_name == "Orbbec Gemini 305"
    assert cams_305[0].recommended_driver == "orbbec_gemini305"


def test_gateway_eth_calibration_usb_camera_assign_and_v1_version(tmp_path: Path) -> None:
    profile = get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"
    ctx = ReBotGatewayContext(
        profile,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        recordings_dir=tmp_path / "rec",
        datasets_root=tmp_path / "datasets",
        rl_checkpoints_root=tmp_path / "rl",
        generated_plugins_dir=tmp_path / "plugins",
        shm_prefix="rebot_test_eth_cam",
        socket_path=tmp_path / "rt.sock",
    )
    ctx.start()
    try:
        app = create_gateway_app(ctx)
        client = TestClient(app)

        # 1. Version 3.0.0 exposed consistently
        h = client.get("/api/health").json()
        assert h["version"] == "3.0.0"
        st = client.get("/api/state").json()
        assert st["app_version"] == h["version"]

        # 2. Eye-to-Hand capture, solve (T_cam2base), and clear
        cap = client.post(
            "/api/mobile/companion/calib_sample",
            json={"label": "eth_pose_1", "cam_id": "front_rgb", "mode": "eye_to_hand"},
        )
        assert cap.status_code == 200
        assert cap.json()["companion"]["calib_sample_counts_by_mode"]["eye_to_hand"] == 1

        solve_eth = client.post(
            "/api/calib/handeye/solve",
            json={"mode": "eye_to_hand", "cam_id": "front_rgb", "auto_sample_if_insufficient": True},
        )
        assert solve_eth.status_code == 200
        body = solve_eth.json()
        assert body["ok"] is True
        assert body["mode"] == "eye_to_hand"
        assert body["cam_id"] == "front_rgb"
        assert body["transform_name"] == "T_cam2base"
        assert body["t_cam2base_4x4"] is not None
        assert body["residual_pos_rmse_m"] < 0.01

        clr = client.post("/api/calib/handeye/clear", json={"mode": "eye_to_hand"})
        assert clr.status_code == 200
        assert clr.json()["handeye_samples_by_mode"]["eye_to_hand"] == 0

        # 3. USB Camera scan & slot binding (wrist / front / side)
        scan = client.get("/api/hardware/cameras/scan")
        assert scan.status_code == 200
        scan_body = scan.json()
        assert "wrist" in scan_body["assignments"]
        assert "front" in scan_body["assignments"]
        assert "side" in scan_body["assignments"]

        detected = scan_body["detected"]
        if len(detected) >= 1:
            # Duplicate physical camera across two slots must be rejected with 400
            dup = client.post(
                "/api/hardware/cameras/assign",
                json={"wrist": detected[0]["hardware_id"], "front": detected[0]["hardware_id"], "side": "none"},
            )
            assert dup.status_code == 400

        # Valid assignment (using recommended real hardware if plugged in, else mock/none)
        rec = scan_body["recommended"]
        ok_assign = client.post("/api/hardware/cameras/assign", json=rec)
        assert ok_assign.status_code == 200
        assigned = ok_assign.json()
        assert assigned["ok"] is True
        assert assigned["assignments"]["wrist"]["hardware_id"] == rec["wrist"]
        assert assigned["assignments"]["front"]["hardware_id"] == rec["front"]
        assert assigned["assignments"]["side"]["hardware_id"] == rec["side"]
    finally:
        ctx.stop()


def test_real_mode_camera_startup_unbound_preview_shm_and_smart_handeye_stale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil
    from rebot_sensor_daemon.camera_discovery import DetectedUsbCamera
    from rebot_gateway import app as gw_app
    from rebot_sensor_daemon import daemon as daemon_mod

    src_prof = get_hub_root() / "configs" / "profiles" / "b601_rs_gemini2_soft_tactile.yaml"
    prof_copy = tmp_path / "test_profile.yaml"
    shutil.copy2(src_prof, prof_copy)

    fake_cams = [
        DetectedUsbCamera(
            hardware_id="usb:2bc5:0670:4-2",
            device="/dev/video2",
            video_nodes=["/dev/video2"],
            product_name="Orbbec Gemini 2",
            vendor_id="2bc5",
            product_id="0670",
            serial="AY6B95F002P",
            usb_port="4-2",
            kind="rgbd",
            has_depth=True,
            recommended_driver="orbbec_gemini2",
            display_label="Orbbec Gemini 2 [RGB-D · /dev/video2 · USB 4-2 · SN:AY6B95F002P]",
        ),
        DetectedUsbCamera(
            hardware_id="usb:2bdf:0289:3-3.4",
            device="/dev/video8",
            video_nodes=["/dev/video8"],
            product_name="1080P USB Camera",
            vendor_id="2bdf",
            product_id="0289",
            serial="44434000_P030102_SN0002",
            usb_port="3-3.4",
            kind="uvc",
            has_depth=False,
            recommended_driver="uvc",
            display_label="1080P USB Camera [UVC · /dev/video8 · USB 3-3.4 · SN:44434000…0002]",
        ),
        DetectedUsbCamera(
            hardware_id="usb:2bdf:0296:3-4",
            device="/dev/video6",
            video_nodes=["/dev/video6"],
            product_name="1080P USB Camera",
            vendor_id="2bdf",
            product_id="0296",
            serial="DC474C08_P090101_SN0002",
            usb_port="3-4",
            kind="uvc",
            has_depth=False,
            recommended_driver="uvc",
            display_label="1080P USB Camera [UVC · /dev/video6 · USB 3-4 · SN:DC474C08…0002]",
        ),
    ]

    import time
    class _FakeCamDriver:
        def __init__(self, cfg, **_kwargs) -> None:
            self.cfg = cfg
            self._hw: dict[str, object] = {}

        def open(self) -> None:
            if not self.cfg.serial and self.cfg.mount_slot == "overhead":
                raise RuntimeError("overhead_rgb not plugged")
            cam = next((c for c in fake_cams if c.serial == self.cfg.serial), fake_cams[0])
            self._hw = {
                "detected_model": cam.product_name,
                "detected_driver": cam.recommended_driver,
                "vendor_id": cam.vendor_id,
                "product_id": cam.product_id,
                "serial": cam.serial,
                "usb_port": cam.usb_port,
                "device": cam.device,
                "has_depth": cam.has_depth,
                "is_mock": False,
            }

        def hardware_info(self) -> dict[str, object]:
            return dict(self._hw)

        def read_frame(self):
            from rebot_sensor_daemon.cameras.base import CapturedFrame
            rgb = np.zeros((self.cfg.height, self.cfg.width, 3), dtype=np.uint8)
            rgb[:, :, 1] = 180
            depth = np.full((self.cfg.height, self.cfg.width), 0.35, dtype=np.float32) if self.cfg.role == "eye_in_hand" else None
            return CapturedFrame(rgb=rgb, depth_m=depth, fx=400.0, fy=400.0, cx=320.0, cy=240.0, monotonic_ns=time.monotonic_ns())

        def close(self) -> None:
            pass

    scan_calls: list[dict[str, object]] = []

    def _recording_scan(**kw: object) -> list[object]:
        scan_calls.append(dict(kw))
        return list(fake_cams)

    monkeypatch.setattr(gw_app, "scan_usb_cameras", _recording_scan)
    monkeypatch.setattr(daemon_mod, "scan_usb_cameras", lambda **_kw: [])
    monkeypatch.setattr(daemon_mod, "create_camera_driver", lambda cfg, **_kw: _FakeCamDriver(cfg))

    ctx = ReBotGatewayContext(
        prof_copy,
        backend="mock",
        mock_sensors=False,
        embedded=True,
        persist_profile_changes=True,
        recordings_dir=tmp_path / "rec",
        datasets_root=tmp_path / "datasets",
        rl_checkpoints_root=tmp_path / "rl",
        generated_plugins_dir=tmp_path / "plugins",
        shm_prefix="rebot_test_unbound",
        socket_path=tmp_path / "rt.sock",
    )
    # This test intentionally starts with a matching physical calibration. Isolate it from the host.
    from rebot_contracts.camera_binding import bind_handeye
    from types import SimpleNamespace
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path / "assets"))
    from rebot_contracts import get_assets_root
    root = get_assets_root()
    root.mkdir(exist_ok=True)
    src = Path(ctx.profile.primary_robot().assets.urdf).parents[2]
    (root / "robot_assets").mkdir()
    for name in ("urdf", "mjcf"):
        (root / "robot_assets" / name).symlink_to(src / name)
    solved = tmp_path / "calib.yaml"
    solved.write_text(yaml.safe_dump(dict(cam_id="wrist_rgbd", mode="eye_in_hand",
        camera_serial="AY6B95F002P", t_cam2tcp_4x4=np.eye(4).tolist())))
    assert bind_handeye(ctx.profile, SimpleNamespace(cam_id="wrist_rgbd", calibrated=True,
        saved_to_shared=True, snapshot_path=solved))
    # Force non-mock sensor mode on embedded daemon with fake driver, skipping heavy ML/voice background threads
    ctx.bridge.mock_sensors = False
    monkeypatch.setattr(ctx.world_watcher, "start", lambda: None)
    monkeypatch.setattr(ctx.voice, "start", lambda: None)
    ctx.start()
    try:
        app = create_gateway_app(ctx)
        client = TestClient(app)

        # 1. On startup in real mode, wrist_rgbd opened, while front_rgb / side_rgb remain unbound!
        #    And /api/state MUST NOT trigger /dev/video* USB scans automatically.
        assert ctx.bridge.active_camera_ids() == ["wrist_rgbd"]
        state0 = client.get("/api/state").json()
        assert len(scan_calls) == 0
        cams0 = {c["cam_id"]: c for c in state0["cameras"]}
        assert cams0["wrist_rgbd"]["awaiting_selection"] is False
        assert cams0["front_rgb"]["awaiting_selection"] is True
        assert cams0["side_rgb"]["awaiting_selection"] is True

        scan = client.get("/api/hardware/cameras/scan").json()
        assert len(scan_calls) == 1
        assert set(scan["awaiting_manual_slots"]) == {"front", "side"}
        assert scan["assignments"]["front"]["hardware_id"] == "none"
        assert scan["assignments"]["front"]["awaiting_selection"] is True
        assert scan["assignments"]["side"]["hardware_id"] == "none"
        assert scan["assignments"]["wrist"]["hardware_id"] == "usb:2bc5:0670:4-2"

        # 2. Re-selecting the exact same physical front & side cameras does NOT falsely trigger handeye_stale
        ctx.profile.primary_robot().calibration_status.handeye_stale = False
        res1 = client.post(
            "/api/hardware/cameras/assign",
            json={
                "wrist": "usb:2bc5:0670:4-2",
                "front": "usb:2bdf:0289:3-3.4",
                "side": "usb:2bdf:0296:3-4",
            },
        )
        assert res1.status_code == 200
        b1 = res1.json()
        assert b1["changed_slots"] == []
        assert b1["calibration_status"]["handeye_stale"] is False
        assert b1["awaiting_manual_slots"] == []
        assert set(b1["active_camera_ids"]) == {"wrist_rgbd", "front_rgb", "side_rgb"}

        # Persisted YAML must NEVER hardcode /dev/video* or front/side usb_port
        persisted_yaml = yaml.safe_load(prof_copy.read_text(encoding="utf-8"))
        for cam_entry in persisted_yaml["cameras"]:
            assert cam_entry["device"] == ""
            if cam_entry["mount_slot"] in ("front", "side"):
                assert cam_entry["usb_port"] == ""
                assert cam_entry["manual_bind_on_startup"] is True

        # /api/state after binding MUST still perform zero USB scans and clear awaiting_selection
        before_state_calls = len(scan_calls)
        state1 = client.get("/api/state").json()
        assert len(scan_calls) == before_state_calls
        assert all(not c.get("awaiting_selection") for c in state1["cameras"])

        # 3. Previewing active drifted node (/dev/video6) must read directly from SHM (200 JPEG, never 503!)
        #    and use lightweight sysfs allowlist lookup (probe_v4l2_caps=False).
        import time
        time.sleep(0.15)
        before_preview_calls = len(scan_calls)
        prev_side = client.get("/api/hardware/cameras/preview", params={"device": "/dev/video6"})
        assert prev_side.status_code == 200
        assert prev_side.headers["content-type"] == "image/jpeg"
        assert len(scan_calls) == before_preview_calls + 1
        assert scan_calls[-1].get("probe_v4l2_caps") is False

        # 4. Swapping Front and Side cameras DOES change physical identity -> marks handeye_stale=True
        res2 = client.post(
            "/api/hardware/cameras/assign",
            json={
                "wrist": "usb:2bc5:0670:4-2",
                "front": "usb:2bdf:0296:3-4",
                "side": "usb:2bdf:0289:3-3.4",
            },
        )
        assert res2.status_code == 200
        b2 = res2.json()
        assert set(b2["changed_slots"]) == {"front", "side"}
        assert b2["calibration_status"]["handeye_stale"] is True
    finally:
        ctx.stop()
