"""Offline, temporary assembly assets. No device connections or writes to workstation profiles."""
import shutil
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest
from fastapi.testclient import TestClient

from rebot_contracts import get_assets_root, get_hub_root, load_profile
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_grasp_plugins import ChainedPinocchioIK
from rebot_sensor_daemon.camera_discovery import _classify_camera
from rebot_sensor_daemon.cameras import create_camera_driver
from rebot_sensor_daemon.cameras.realsense import RealSenseCameraDriver
from rebot_urdf_studio import wrist, build_and_sync_profile, list_components


@pytest.fixture
def hardware(tmp_path, monkeypatch):
    real = get_assets_root() / "robot_assets"
    dest = tmp_path / "assets/robot_assets"
    dest.mkdir(parents=True)
    for key in ("urdf", "mjcf"):
        (dest / key).symlink_to(real / key)
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(dest.parent))
    file = tmp_path / "robot.yaml"
    shutil.copyfile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml", file)
    return file


def test_wrist_previews_distinguish_grippers():
    previews = get_hub_root() / "apps/web/public/wrist"
    grippers = list_components("end_effector")
    for mount, spec in wrist.MOUNTS.items():
        for driver in spec.drivers:
            images = set()
            for gripper in grippers:
                prefix = "" if gripper.component_id == "tactile_gripper_v13" else gripper.component_id + "-"
                image = (previews / f"{prefix}{mount}-{driver}.png").read_bytes()
                assert image.startswith(b"\x89PNG\r\n\x1a\n")
                images.add(image)
            assert len(images) == len(grippers), (mount, driver)


def test_all_21_combinations_and_jaw_kinematics(hardware):
    hashes = set()
    for gripper in list_components("end_effector"):
        for mount, driver in [(k,d) for k,m in wrist.MOUNTS.items() for d in m.drivers]:
            p = load_profile(hardware)
            p.assembly.end_effector = gripper.component_id
            p.assembly.wrist_mount = mount
            p.assembly.camera_model = driver
            p.assembly.wrist_xyz_m = p.assembly.wrist_rpy_rad = p.assembly.wrist_mass_kg = None
            p.assembly.custom_attachments = []
            # Legacy input must be normalized even when copied from a tactile workstation.
            p.assembly.tactile_pads = "sen0705_tactile_pads"
            result = build_and_sync_profile(p)
            assert result.parity.passed
            hashes.add(result.assembled.assembly_hash)
            if gripper.component_id != "tactile_gripper_v13":
                assert p.assembly.tactile_pads == "none" and not p.primary_robot().end_effector.tactile_sensor
                assert "tactile" not in result.recommended_calibrations
                assert "attach_sen0705" not in result.assembled.urdf_path.read_text()
                assert "attach_sen0705" not in result.mjcf_path.read_text()
            assert p.cameras[0].driver == driver
            model = mujoco.MjModel.from_xml_path(str(result.mjcf_path))
            from rebot_contracts.workspace import RightWall
            wall = RightWall.from_robot(p.primary_robot())
            assert wall.asset_pair_ok and np.isfinite(wall.clearances(p.primary_robot().home_joints_rad)).all()
            assert "right_wall_340mm" not in [model.geom(i).name for i in range(model.ngeom)]
            assert model.body(f"attach_{mount}").mass[0] + model.body("attach_wrist_camera").mass[0] == pytest.approx(result.assembled.total_payload_mass_kg)
            assert all(not (model.geom(i).name or "").startswith("d405_") for i in range(model.ngeom))
            data = mujoco.MjData(model)
            for gap in (0, 0.025, 0.05):
                data.qpos[6:] = gap
                mujoco.mj_forward(model, data)
                assert not data.ncon
                if gripper.component_id == "tactile_gripper_v13":
                    a, b = (data.site(f"site_{side}_tactile_pad").xpos for side in ("left", "right"))
                    assert np.linalg.norm(a-b) == pytest.approx(2*gap + 0.0011468, abs=2e-6)
            from rebot_sensor_daemon.daemon import _nominal_wrist_pose
            tcp = data.body("gripper_end")
            cam = data.site("site_cam_color_optical")
            nominal = _nominal_wrist_pose(p)
            R = tcp.xmat.reshape(3,3).T
            np.testing.assert_allclose(nominal[:3, 3], R @ (cam.xpos - tcp.xpos), atol=2e-5)
            np.testing.assert_allclose(nominal[:3, :3], R @ cam.xmat.reshape(3,3), atol=2e-5)
            xml = ET.parse(result.assembled.urdf_path)
            assert xml.find("link[@name='attach_V13_Assembly_Reference']") is None
            if gripper.component_id == "tactile_gripper_v13":
                for side in ("left", "right"):
                    link = xml.find(f"link[@name='gripper_{side}']")
                    assert len(link.findall("visual/geometry/mesh")) == 5
                    assert len(link.findall("collision/geometry/mesh")) == 5
                assert xml.find("link[@name='attach_sen0705_tactile_pads']") is None
    assert len(hashes) == 21


@pytest.mark.parametrize("split", [False, True])
def test_mujoco_install_interlock_and_rollback(hardware, tmp_path, split, monkeypatch):
    ctx = ReBotGatewayContext(hardware, backend="mujoco", mock_sensors=True, embedded=True,
        split_rt_process=split, socket_path=tmp_path/"rt.sock", shm_prefix=f"asm_{uuid.uuid4().hex[:6]}",
        persist_profile_changes=True, recordings_dir=tmp_path/"mcap", datasets_root=tmp_path/"ds",
        rl_checkpoints_root=tmp_path/"rl", generated_plugins_dir=tmp_path/"gen")
    ctx.bridge.start()
    try:
        client = TestClient(create_gateway_app(ctx))
        url = "/api/urdf/assemble"
        initial = hardware.read_bytes()
        assert client.post(url, json={"end_effector":"bad"}).status_code == 400
        assert client.post(url, json={"wrist_mount":"gemini305_case_v3", "camera_model":"realsense_d405"}).status_code == 400
        assert hardware.read_bytes() == initial
        req = dict(end_effector="tactile_gripper_v13", camera_model="realsense_d435i",
                   wrist_mass_kg=0.128, wrist_xyz_m=[0.05, -0.01, 0.10], v13_finger_mass_kg=0.048)
        res = client.post(url, json=req)
        assert res.status_code == 200, res.text
        out = res.json()
        assert out["l0_dynamics_reloaded"] and out["profile_persisted"]
        p = load_profile(hardware)
        assert p.cameras[0].driver == "realsense_d435i"
        assert p.primary_robot().mit_v15.gravity_payload_mass_kg == 0.128
        assert ctx.engine.profile.primary_robot().assets.compiled_hash == out["assembly_hash"]
        assert ctx.bridge.sensor_daemon.profile.cameras[0].driver == p.cameras[0].driver
        manifest = client.get("/api/urdf/meshes").json()
        assert manifest["assembly_hash"] == out["assembly_hash"]
        assert client.get("/api/state").json()["assembly_hash"] == out["assembly_hash"]
        assert any(v["filename"] == "v13_tip.stl" for v in manifest["links"]["gripper_right"])
        if not split:
            rt = ctx.bridge.rt_daemon
            assert rt.dyn.asset_hash == out["assembly_hash"]
            assert rt.backend.mjcf_path == Path(out["mjcf_path"])
        ctx.bridge.enable_motors()
        assert client.post(url, json={"wrist_mount":"d405_mount_30deg"}).status_code == 409
        ctx.bridge.disable_motors()
        monkeypatch.setattr(ctx, "persist_profile", lambda:False)
        assert client.post(url, json={"end_effector":"rigid_gripper_official"}).status_code == 409
        assert ctx.profile.primary_robot().assets.compiled_hash == out["assembly_hash"]
        if not split:
            assert rt.dyn.asset_hash == out["assembly_hash"] and not rt._assembly_busy
    finally:
        ctx.bridge.stop()


def test_realsense_native_dispatch_and_pid(hardware):
    cam = load_profile(hardware).cameras[0]
    for pid, model in [("0b3a","d435i"), ("0b5b","d405")]:
        cam.driver = f"realsense_{model}"
        assert _classify_camera("8086", pid, "RealSense") == ("rgbd", True, cam.driver)
        assert isinstance(create_camera_driver(cam), RealSenseCameraDriver)


def test_collision_path_and_prior_false_positive(hardware):
    p = load_profile(hardware)
    p.assembly.end_effector = "tactile_gripper_v13"
    build_and_sync_profile(p)
    ik = ChainedPinocchioIK(p)
    pose = [.786, 1.569, 1.481, -1.405, .32, 1.322]
    assert ik.segment_clear(pose, pose)
    assert ik.segment_clear([-.289, 1.494, 1.967, -.822, 0, 0], [.18, .52, .64, .02, .42, -.05])
    rng = np.random.default_rng(7)
    for _ in range(500):
        q = rng.uniform(ik.q_min, ik.q_max)
        if not ik.segment_clear(q, q):
            assert ik.last_collision and not ik.segment_clear(pose, q)
            break
    else:
        pytest.fail("No collision detected across known B601 folded configurations")


def test_handeye_requires_same_physical_assembly(hardware, tmp_path):
    from types import SimpleNamespace
    import json
    from rebot_contracts import ExecutionMode
    from rebot_contracts.camera_binding import bind_handeye, bound_handeye
    from rebot_core import PluginRegistry
    from rebot_sensor_daemon import ReBotSensorDaemon

    p = load_profile(hardware)
    cam = p.cameras[0]
    cam.serial = "fixture-42"
    raw = dict(cam_id=cam.cam_id, camera_serial=cam.serial, mode=cam.role,
               grade="A", data_source="real_aruco_3d", t_cam2tcp_4x4=np.eye(4).tolist())
    snap = tmp_path / "sample.yaml"
    res = SimpleNamespace(cam_id=cam.cam_id, calibrated=True, saved_to_shared=True, snapshot_path=snap)
    snap.write_text(json.dumps(dict(raw, is_simulated=True)))
    assert not bind_handeye(p, res)
    snap.write_text(json.dumps(raw))
    assert bind_handeye(p, res)
    assert bound_handeye(p, cam) == raw
    sd = ReBotSensorDaemon(p, force_mock=True)
    assert not np.allclose(sd._load_t_cam2tcp(cam), np.eye(4))
    p.primary_robot().calibration_status.handeye_stale = False
    reg = PluginRegistry()
    reg.discover_builtin_plugins()
    pick = reg.get("grasp.execute_pick")
    for obj, key, value in [(cam, "serial", "another"), (cam, "driver", "realsense_d405"),
                            (p.assembly, "wrist_mount", "d405_mount_30deg"),
                            (p.primary_robot().assets, "compiled_hash", "other")]:
        previous = getattr(obj, key)
        setattr(obj, key, value)
        assert bound_handeye(p, cam) is None
        assert "handeye" in reg.check_calibration_prerequisites(pick, p, ExecutionMode.REAL_AUTO, backend_name="real")
        setattr(obj, key, previous)


def test_real_sense_rgbd_units_and_serial(hardware, monkeypatch):
    import sys
    from unittest.mock import MagicMock

    cam = load_profile(hardware).cameras[0]
    cam.driver, cam.serial, cam.width, cam.height, cam.fps = "realsense_d405", "selected", 2, 1, 30
    sdk = MagicMock()
    monkeypatch.setitem(sys.modules, "pyrealsense2", sdk)
    device = MagicMock()
    device.get_info.side_effect = lambda key: "Intel RealSense D405" if key == sdk.camera_info.name else "selected"
    sdk.context.return_value.query_devices.return_value = [device]
    frames = sdk.align.return_value.process.return_value
    color = frames.get_color_frame.return_value
    color.get_data.return_value = np.zeros((1, 2, 3), np.uint8)
    depth = frames.get_depth_frame.return_value
    depth.get_units.return_value = .0001
    depth.get_data.return_value = np.array([[2500, 65535]], np.uint16)
    driver = RealSenseCameraDriver(cam)
    driver.open()
    sdk.config.return_value.enable_device.assert_called_once_with("selected")
    frame = driver.read_frame()
    np.testing.assert_allclose(frame.depth_m, [[.25, 0]])
    driver.close()
    sdk.pipeline.return_value.stop.assert_called_once()
    cam.serial = "absent"
    with pytest.raises(RuntimeError):
        driver.open()


@pytest.mark.parametrize("arrived", [True, False])
def test_impedance_workflow_requires_home(hardware, arrived):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from rebot_agent import SkillLoader
    from rebot_contracts import ControlMode, ExecutionMode
    from rebot_core import BeliefStore, HubRuntimeBridge, HybridTaskGraphEngine, PluginRegistry, VramSlotManager

    registry = PluginRegistry()
    registry.discover_builtin_plugins()
    bridge = Mock(spec=HubRuntimeBridge)
    bridge.backend_name = "mock"
    bridge.get_safety_status.return_value = SimpleNamespace(active_mode=ControlMode.HOLD_GRAVITY,
        estop_latched=False, m6_fault_latched=False, motors_enabled=True)
    bridge.move_to_home_smooth.return_value = {"ok": arrived}
    bridge.set_cartesian_impedance.return_value = {"ok": True, "active": True}
    workflow = SkillLoader().load_workflow("cartesian_impedance").model_copy(
        update={"execution_mode": ExecutionMode.SIM_RUN})
    engine = HybridTaskGraphEngine(registry, bridge, BeliefStore(), load_profile(hardware), VramSlotManager(probe_gpu=False))
    result = engine.run_sync(workflow, timeout_s=5)
    bridge.move_to_home_smooth.assert_called_once()
    assert (result["status"] == "succeeded") == arrived
    assert bridge.set_cartesian_impedance.called == arrived


def test_physical_v13_prerequisites_and_partial_frame(hardware, monkeypatch):
    from types import SimpleNamespace
    import time
    from rebot_contracts import ExecutionMode, TactileFrame
    from rebot_core import PluginRegistry
    from rebot_grasp_plugins.tactile_pick_place import _v13_tactile_ready
    from rebot_sensor_daemon.tactile import SEN0705TactileDriver

    p = load_profile(hardware)
    p.assembly.end_effector = "tactile_gripper_v13"
    p.assembly.tactile_pads = "sen0705_tactile_pads"
    registry = PluginRegistry()
    registry.discover_builtin_plugins()
    pick = registry.get("grasp.execute_pick")
    status = p.primary_robot().calibration_status
    status.gravity_stale = status.gripper_stale = status.tactile_stale = True
    required = registry.check_calibration_prerequisites(pick, p, ExecutionMode.REAL_AUTO, backend_name="real")
    assert {"gravity", "gripper", "tactile", "handeye"}.issubset(required)
    assert not registry.check_calibration_prerequisites(pick, p, ExecutionMode.SIM_RUN)

    driver = SEN0705TactileDriver(port="/dev/nonexistent_test")
    driver._ser = SimpleNamespace(is_open=True)
    pressure = np.ones((4, 8), dtype=np.float32)
    monkeypatch.setattr(driver, "_read_pair_raw", lambda: (pressure, pressure))
    driver.read_raw_arrays()
    assert driver.last_pair_complete
    monkeypatch.setattr(driver, "_read_pair_raw", lambda: (pressure, None))
    driver.read_raw_arrays()
    assert not driver.last_pair_complete
    assert not _v13_tactile_ready(TactileFrame(sensor_ok=False))
    assert not _v13_tactile_ready(TactileFrame(monotonic_ns=time.monotonic_ns() - 300_000_000))
    assert _v13_tactile_ready(TactileFrame())


def test_wrist_catalog_preview_migration_and_calibration_scoping(hardware, tmp_path):
    from rebot_calib_plugins.plugin_entry import _build_pinocchio_model
    from rebot_calib_plugins.two_stage_sysid import import_param_id_npz
    from rebot_contracts import AssemblySpec
    from rebot_urdf_studio.registry import CAMERAS, WRIST_CAMERAS

    for key, (driver, _) in WRIST_CAMERAS.items():
        assert wrist.resolve_camera(AssemblySpec(wrist_mount=key)) == driver
    ctx = ReBotGatewayContext(hardware, backend="mock", mock_sensors=True, embedded=True,
        socket_path=tmp_path/"preview.sock", shm_prefix=f"mount_{uuid.uuid4().hex[:6]}",
        recordings_dir=tmp_path/"mcap", datasets_root=tmp_path/"ds", rl_checkpoints_root=tmp_path/"rl",
        generated_plugins_dir=tmp_path/"gen")
    api = TestClient(create_gateway_app(ctx))
    info = api.get("/api/urdf/components").json()
    assert len(info["mount_models"]) == len(info["camera_models"]) == 4
    rows = 0
    for k, m in wrist.MOUNTS.items():
        for driver in CAMERAS:
            resp = api.post("/api/urdf/wrist_preview",json={"wrist_mount": k, "camera_model": driver})
            if driver not in m.drivers:
                assert resp.status_code == 400
                continue
            w = resp.json()["wrist"]
            assert w["mass_kg"] == pytest.approx((m.cad["volume_cm3"]*1.1 + CAMERAS[driver][1])/1000)
            assert np.linalg.eigvalsh(w["inertia_kg_m2"]).min() > 0
            rows += 1
    assert rows == 7 and info == api.get("/api/urdf/components").json()

    p = ctx.profile.model_copy(deep=True)
    a = p.assembly
    a.camera_model = None  # pre-upgrade V1
    before = build_and_sync_profile(p, save_snapshot=False)
    r = p.primary_robot()
    serial = p.cameras[0].serial
    status = r.calibration_status
    status.tactile_stale = status.gripper_stale = status.mit_gains_stale = False
    status.gravity_stale = status.handeye_stale = False
    status.gravity_verified_digest = "previous"
    r.mit_v15.dynamics_identified_enable = True
    r.mit_v15.gravity_static_base_hash = r.mit_v15.dynamics_pi_phys_hash = before.assembled.assembly_hash
    wrist.select_pair(a, "orbbec_gemini2", "d435i_mount")
    a.camera_mass_kg, a.mount_mass_kg = .101, .072
    after = build_and_sync_profile(p, save_snapshot=False)
    assert after.assembled.total_payload_mass_kg == pytest.approx(.173)
    assert a.mass_sources == ("实测","实测")
    assert after.assembled.assembly_hash != before.assembled.assembly_hash
    assert p.cameras[0].serial == serial
    assert status.gravity_stale and status.handeye_stale and status.mit_gains_stale
    assert not (status.tactile_stale or status.gripper_stale or status.gravity_verified_digest)
    cfg = r.mit_v15
    assert not (cfg.dynamics_identified_enable or cfg.dynamics_pi_phys_hash or cfg.gravity_static_base_hash)
    dyn = _build_pinocchio_model(r)
    assert dyn.effective_extra_payload_mass_kg == 0
    np.savez(tmp_path/"other.npz",compiled_hash=before.assembled.assembly_hash)
    with pytest.raises(ValueError, match="装配版本"):
        import_param_id_npz(tmp_path/"other.npz",dyn,force_override=True)
    wrist.select_pair(a, "orbbec_gemini2", None)
    assert a.wrist_mount == "d435i_mount" and a.mount_mass_kg == .072
    a.wrist_xyz_m = (0.,0.,.05)
    with pytest.raises(ValueError, match="干涉"):
        build_and_sync_profile(p, save_snapshot=False)
    assert r.assets.compiled_hash == after.assembled.assembly_hash
    wrist.select_pair(a, None, "none")
    bare = build_and_sync_profile(p, save_snapshot=False)
    assert bare.assembled.total_payload_mass_kg == 0
    assert not any(c.mount_slot == "wrist" for c in p.cameras)


def test_camera_rebind_joins_without_holding_capture_lock(hardware, monkeypatch):
    """Force a capture to finish just after stop, as in the Gemini 2 SDK log."""
    import threading
    from rebot_sensor_daemon import ReBotSensorDaemon
    from rebot_sensor_daemon.cameras import MockCameraDriver

    p = load_profile(hardware)
    p.cameras = p.cameras[:1]
    p.primary_robot().end_effector.tactile_sensor = None
    daemon = ReBotSensorDaemon(p, force_mock=True, shm_prefix=f"joins_{uuid.uuid4().hex[:6]}")
    entered = threading.Event()
    events = []

    class ExclusiveCamera(MockCameraDriver):
        def open(self):
            if events and events[-1] != "closed":
                raise RuntimeError("uvc_stream_open_ctrl failed!")
            events.append("opened")
            super().open()

        def read_frame(self):
            entered.set()
            daemon._cam_stop_evt.wait(5)
            # Mode/stats updates take this same lock on the capture thread.
            daemon.get_camera_hardware_info()
            return None

        def close(self):
            events.append("closed")
            super().close()

    monkeypatch.setattr("rebot_sensor_daemon.daemon.create_camera_driver",
                        lambda cfg, **kw: ExclusiveCamera(cfg))
    daemon.start()
    try:
        assert entered.wait(2)
        result = daemon.rebind_cameras(p.cameras)
        assert result["active_cameras"] == ["wrist_rgbd"], result
        assert events == ["opened", "closed", "opened"]
    finally:
        daemon.stop()
    assert events[-1] == "closed"


def test_camera_timeout_defers_release_and_blocks_duplicate_open(hardware, monkeypatch):
    import threading
    from rebot_sensor_daemon import ReBotSensorDaemon
    from rebot_sensor_daemon.cameras import MockCameraDriver

    p = load_profile(hardware)
    p.cameras = p.cameras[:1]
    p.primary_robot().end_effector.tactile_sensor = None
    daemon = ReBotSensorDaemon(p, force_mock=True, shm_prefix=f"slow_{uuid.uuid4().hex[:6]}")
    daemon._cam_join_timeout_s = 0.05
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    opens = []

    class SlowCamera(MockCameraDriver):
        def open(self):
            opens.append(self)
            super().open()

        def read_frame(self):
            entered.set()
            release.wait(5)
            return None

        def close(self):
            super().close()
            closed.set()

    monkeypatch.setattr("rebot_sensor_daemon.daemon.create_camera_driver",
                        lambda cfg, **kw: SlowCamera(cfg))
    daemon.start()
    try:
        assert entered.wait(2)
        result = daemon.rebind_cameras(p.cameras)
        assert not result["ok"] and "尚未退出" in result["error"]
        assert not closed.is_set() and len(opens) == 1
        assert not daemon.active_cameras
        release.set()
        assert closed.wait(2)
        assert daemon.rebind_cameras(p.cameras)["ok"]
        assert len(opens) == 2
    finally:
        release.set()
        daemon.stop()


def test_assembly_reuses_stream_and_rolls_back_failed_device(hardware, tmp_path, monkeypatch):
    """Non-mock sensor path, with all USB I/O replaced by an exclusive in-memory driver."""
    import time
    from rebot_sensor_daemon.cameras import MockCameraDriver
    from rebot_sensor_daemon.daemon import _nominal_wrist_pose

    events = []

    class Camera(MockCameraDriver):
        def open(self):
            events.append(("open", self.cfg.driver))
            if self.cfg.driver == "realsense_d435i":
                raise RuntimeError("uvc_stream_open_ctrl failed!")
            super().open()

        def close(self):
            events.append(("close", self.cfg.driver))
            super().close()

    monkeypatch.setattr("rebot_sensor_daemon.daemon.create_camera_driver",
                        lambda cfg, **kw: Camera(cfg))
    ctx = ReBotGatewayContext(hardware, backend="mujoco", mock_sensors=False,
        split_rt_process=False, socket_path=tmp_path/"rt.sock", shm_prefix=f"flow_{uuid.uuid4().hex[:6]}",
        persist_profile_changes=True, recordings_dir=tmp_path/"mcap", datasets_root=tmp_path/"ds",
        rl_checkpoints_root=tmp_path/"rl", generated_plugins_dir=tmp_path/"gen")
    ctx.profile.cameras = ctx.profile.cameras[:1]
    ctx.profile.primary_robot().end_effector.tactile_sensor = None
    ctx.bridge.start()

    def next_meta(after=0):
        until = time.monotonic() + 3
        while time.monotonic() < until:
            meta = ctx.bridge.read_camera_meta()
            if meta and meta.monotonic_ns > after:
                return meta
            time.sleep(.01)
        pytest.fail("No fresh wrist frame")

    try:
        api = TestClient(create_gateway_app(ctx))
        daemon = ctx.bridge.sensor_daemon
        url = "/api/urdf/assemble"
        meta = next_meta()
        first_pose = daemon._t_cam2tcp_cache["wrist_rgbd"]
        for mount in ("d435i_mount", "gemini2_v1_mount", "d435i_mount"):
            result = api.post(url, json={"camera_model":"orbbec_gemini2", "wrist_mount": mount})
            assert result.status_code == 200, result.text
            meta = next_meta(meta.monotonic_ns)
            np.testing.assert_allclose(daemon._t_cam2tcp_cache["wrist_rgbd"], _nominal_wrist_pose(ctx.profile))
        assert not np.allclose(daemon._t_cam2tcp_cache["wrist_rgbd"], first_pose)
        assert events == [("open", "orbbec_gemini2")]
        committed = hardware.read_bytes()
        old_hash = ctx.profile.primary_robot().assets.compiled_hash
        failure = api.post(url, json={"camera_model":"realsense_d435i", "wrist_mount":"d435i_mount"})
        assert failure.status_code == 409
        detail = failure.json()["detail"]
        assert "wrist_rgbd" in detail and "uvc_stream_open_ctrl" in detail and "已恢复原装配" in detail
        assert events[-2:] == [("close", "realsense_d435i"), ("open", "orbbec_gemini2")]
        assert hardware.read_bytes() == committed
        assert ctx.bridge.rt_daemon.dyn.asset_hash == old_hash
        assert not ctx.bridge.rt_daemon._assembly_busy
        assert next_meta(meta.monotonic_ns).has_depth
    finally:
        ctx.bridge.stop()
