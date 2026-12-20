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
from rebot_urdf_studio import WRIST_CAMERAS, build_and_sync_profile, list_components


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


def test_all_12_combinations_and_jaw_kinematics(hardware):
    hashes = set()
    for gripper in list_components("end_effector"):
        for mount, (driver, _) in WRIST_CAMERAS.items():
            p = load_profile(hardware)
            p.assembly.end_effector = gripper.component_id
            p.assembly.wrist_mount = mount
            p.assembly.wrist_xyz_m = p.assembly.wrist_rpy_rad = p.assembly.wrist_mass_kg = None
            p.assembly.custom_attachments = []
            p.assembly.tactile_pads = "sen0705_tactile_pads"
            result = build_and_sync_profile(p)
            assert result.parity.passed
            hashes.add(result.assembled.assembly_hash)
            assert p.cameras[0].driver == driver
            model = mujoco.MjModel.from_xml_path(str(result.mjcf_path))
            from rebot_contracts.workspace import RightWall
            wall = RightWall.from_robot(p.primary_robot())
            assert wall.asset_pair_ok and np.isfinite(wall.clearances(p.primary_robot().home_joints_rad)).all()
            assert model.geom("right_wall_340mm").rgba[3] == 0
            assert model.body(f"attach_{mount}").mass[0] == pytest.approx(result.assembled.total_payload_mass_kg)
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
    assert len(hashes) == 12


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
