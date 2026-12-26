"""Comprehensive automated verification for Stages A, B, C, and D full-stack upgrades."""

from __future__ import annotations

import json
import shutil
import socket
import time
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient

from rebot_contracts import CameraFrameMeta, ControlMode, ExecutionMode, get_hub_root, load_profile
from rebot_core import BeliefStore, HubRuntimeBridge, PluginExecutionContext, PluginRegistry, VramSlotManager
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_rl import ActionSpaceMode, DomainRandomizationConfig, ReBotRLEnv
from rebot_rt_daemon.backends.real_rs import RealB601RSBackend
from rebot_sensor_daemon.daemon import ReBotSensorDaemon


DEFAULT_PROFILE = get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


def _make_gateway_ctx(tmp_path: Path, *, persist_profile_changes: bool = False, auth_enforced: bool = False, src_profile=DEFAULT_PROFILE):
    prof_path = tmp_path / "profile_copy.yaml"
    shutil.copy2(src_profile, prof_path)
    uid = uuid.uuid4().hex[:8]
    ctx = ReBotGatewayContext(
        prof_path,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        port=18190,
        recordings_dir=tmp_path / "mcap",
        datasets_root=tmp_path / "datasets",
        rl_checkpoints_root=tmp_path / "rl_ckpts",
        generated_plugins_dir=tmp_path / "gen_plugins",
        shm_prefix=f"rebot_t_{uid}",
        socket_path=tmp_path / f"rt_{uid}.sock",
        split_rt_process=False,
        persist_profile_changes=persist_profile_changes,
        auth_enforced=auth_enforced,
    )
    return ctx, prof_path


# ── STAGE A1: Real-Hardware Safety, True Hand-Eye Chain, Real-Sensor Honesty & Split RT ──

def test_stage_a1_real_rs_viscous_braking_before_disable() -> None:
    """Elevated arm MUST execute viscous braking damping steps before releasing motor torque."""
    profile = load_profile(DEFAULT_PROFILE)
    backend = RealB601RSBackend(profile.primary_robot())
    fake_motor = MagicMock()
    backend._motors = [fake_motor] * 6
    backend._last_q = np.array([0.0, 0.55, 0.40, 0.0, 0.0, 0.0], dtype=np.float64)
    backend._enabled = True

    backend.disable(force=False)

    assert not backend._enabled
    assert fake_motor.send_mit.call_count >= 12
    assert fake_motor.disable.call_count == 6
    # Verify damping kd > 0 was sent before disable()
    last_args = fake_motor.send_mit.call_args_list[-1].args
    assert float(last_args[3]) > 0.0


def test_stage_a1_sensor_daemon_true_handeye_chain(tmp_path: Path) -> None:
    """_read_live_t_cam2base must compose T_tcp2base @ T_cam2tcp rather than returning a static matrix."""
    profile = load_profile(DEFAULT_PROFILE)
    cam_cfg = profile.cameras[0]
    sd = ReBotSensorDaemon(profile, force_mock=True, shm_prefix=f"rebot_he_{uuid.uuid4().hex[:6]}")
    sd._t_cam2tcp_cache[cam_cfg.cam_id] = np.array(
        [
            [1.0, 0.0, 0.0, 0.06],
            [0.0, 1.0, 0.0, -0.01],
            [0.0, 0.0, 1.0, 0.08],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    fake_reader = MagicMock()
    # Ry(pi): quat wxyz = (0, 0, 1, 0), TCP pos = (0.28, 0.0, 0.30)
    fake_reader.read.return_value = MagicMock(monotonic_ns=time.monotonic_ns(),tcp_pos_m=(0.28, 0.0, 0.30), tcp_quat_wxyz=(0.0, 0.0, 1.0, 0.0))
    sd._shm_state_reader = fake_reader

    flat16 = sd._read_live_t_cam2base(cam_cfg)
    t_cam2base = np.asarray(flat16, dtype=np.float64).reshape(4, 4)
    # Under Ry(pi), x_offset=+0.06 flips to -0.06 and z_offset=+0.08 flips to -0.08
    assert np.isclose(t_cam2base[0, 3], 0.28 - 0.06, atol=1e-4)
    assert np.isclose(t_cam2base[1, 3], -0.01, atol=1e-4)
    assert np.isclose(t_cam2base[2, 3], 0.30 - 0.08, atol=1e-4)


def test_stage_a1_real_sensors_never_hallucinate_objects() -> None:
    """When mock_sensors=False and the table is blank, detector_3d must return 0 objects."""
    profile = load_profile(DEFAULT_PROFILE)
    belief = BeliefStore(robot_id=profile.primary_robot().robot_id)
    vram = VramSlotManager()
    reg = PluginRegistry()
    reg.discover_builtin_plugins()

    class _BlankRealBridge:
        mock_sensors = False

        def read_camera(self, cam_id: str):
            rgb = np.full((240, 320, 3), 210, dtype=np.uint8)  # uniform gray empty table
            depth = np.full((240, 320), 600, dtype=np.uint16)
            meta = CameraFrameMeta(
                cam_id=cam_id,
                role="eye_in_hand",
                width=320,
                height=240,
                fx=300.0,
                fy=300.0,
                cx=160.0,
                cy=120.0,
                has_depth=True,
                t_cam2base_flat16=np.eye(4).flatten().tolist(),
            )
            return rgb, depth, meta

    pctx = PluginExecutionContext(
        bridge=_BlankRealBridge(),  # type: ignore[arg-type]
        belief=belief,
        profile=profile,
        vram=vram,
        execution_mode=ExecutionMode.SIM_RUN,
    )
    res = reg.execute_plugin("perception.detect_scene", pctx, {"cam_id": "wrist_rgbd"})
    assert res.ok
    assert res.data["objects"] == []


def test_stage_a1_split_rt_process_isolation(tmp_path: Path) -> None:
    """HubRuntimeBridge(split_rt_process=True) spawns isolated .envs/rt child process over POSIX SHM + UDS."""
    profile_path = DEFAULT_PROFILE
    profile = load_profile(profile_path)
    belief = BeliefStore(robot_id=profile.primary_robot().robot_id)
    uid = uuid.uuid4().hex[:8]
    bridge = HubRuntimeBridge(
        profile,
        belief,
        backend="mock",
        mock_sensors=True,
        embedded=True,
        shm_prefix=f"rebot_iso_{uid}",
        socket_path=tmp_path / f"iso_{uid}.sock",
        profile_path=profile_path,
        split_rt_process=True,
    )
    try:
        bridge.start()
        assert bridge._rt_proc is not None and bridge._rt_proc.poll() is None
        time.sleep(0.25)
        st = bridge.read_joint_state()
        assert st is not None and len(st.q_act_rad) == 6
        reloaded = bridge.reload_dynamics(profile.primary_robot().assets.urdf)
        assert reloaded.get("ok") is True
        ft_on = bridge.set_free_teach(True, holder="pytest_iso")
        assert ft_on.active_mode == ControlMode.FREE_TEACH
        ft_off = bridge.set_free_teach(False)
        assert ft_off.active_mode != ControlMode.FREE_TEACH
    finally:
        bridge.stop()
        assert bridge._rt_proc is None


# ── STAGE A2: Calibration Persistence, Hot-Reload & Android Mic Permissions ──

def test_stage_a2_calib_persistence_and_android_v12(tmp_path: Path) -> None:
    from rebot_contracts.grippers import sync_gripper
    import yaml
    prof = load_profile(DEFAULT_PROFILE)
    prof.assembly.end_effector = "tactile_gripper_v13"
    sync_gripper(prof)
    prof.primary_robot().calibration_status.tactile_stale = True
    tactile = tmp_path / "v13.yaml"
    tactile.write_text(yaml.safe_dump(prof.model_dump(mode="json")))
    ctx, prof_path = _make_gateway_ctx(tmp_path, persist_profile_changes=True, src_profile=tactile)
    ctx.start()
    try:
        app = create_gateway_app(ctx)
        client = TestClient(app)

        r_tac = client.post("/api/calib/tactile")
        assert r_tac.status_code == 200
        assert r_tac.json()["profile_persisted"] is False  # simulated V13 cannot certify a physical pair

        r_grav = client.post("/api/calib/gravity")
        assert r_grav.status_code == 200
        assert r_grav.json()["profile_persisted"] is True

        r_he = client.post("/api/calib/handeye/solve", json={"auto_sample_if_insufficient": True})
        assert r_he.status_code == 200
        assert r_he.json()["profile_persisted"] is True

        # Reload profile from disk and confirm stale flags were persisted as False
        reloaded = load_profile(prof_path)
        cs = reloaded.primary_robot().calibration_status
        assert cs.tactile_stale is True
        assert cs.gravity_stale is False
        assert cs.handeye_stale is False
    finally:
        ctx.stop()

    # Verify Android APK v1.2.0 manifest, WebView permission bridge, and signed APK artifact
    hub = get_hub_root()
    main_java = (hub / "apps/mobile-capacitor/android/app/src/main/java/ai/rebot/hub/mobile/MainActivity.java").read_text()
    assert "onPermissionRequest" in main_java
    assert "RECORD_AUDIO" in main_java
    assert "CAMERA" in main_java
    gradle = (hub / "apps/mobile-capacitor/android/app/build.gradle").read_text()
    assert 'versionName "1.2.0"' in gradle
    apk = hub / "apps/mobile-capacitor/releases/ReBot-Mobile.apk"
    assert apk.is_file() and apk.stat().st_size > 2_000_000


# ── STAGE B1 & B2: Kinesthetic FREE_TEACH & Physical Teleop Hardware Runner ──

def test_stage_b1_b2_free_teach_and_teleop_hardware(tmp_path: Path) -> None:
    ctx, _ = _make_gateway_ctx(tmp_path)
    ctx.start()
    try:
        app = create_gateway_app(ctx)
        client = TestClient(app)

        # Start FREE_TEACH, capture frames + waypoint, save Canonical Episode with video, and replay 1:1
        r1 = client.post("/api/teach/start", json={"task_name": "pytest_drag_cup", "fps": 20.0})
        assert r1.status_code == 200 and r1.json()["free_teach"]["active"] is True
        time.sleep(0.35)
        r_wp = client.post("/api/teach/waypoint", json={"label": "above_cup"})
        assert r_wp.status_code == 200 and r_wp.json()["waypoint_count"] == 1
        time.sleep(0.25)
        r_stop = client.post("/api/teach/stop")
        assert r_stop.status_code == 200
        body = r_stop.json()
        assert body["ok"] is True
        eid = body["episode"]["episode_id"]
        assert body["episode"]["frame_count"] >= 4
        assert body["video_frames"] >= 1

        # Replay 1:1 Dry-Run & Sim-Run
        r_dry = client.post("/api/teach/replay", json={"episode_id": eid, "execution_mode": "REAL_DRY_RUN"})
        assert r_dry.status_code == 200 and r_dry.json()["ok"] is True and r_dry.json()["dry_run"] is True
        r_sim = client.post("/api/teach/replay", json={"episode_id": eid, "execution_mode": "SIM_RUN"})
        assert r_sim.status_code == 200 and r_sim.json()["ok"] is True

        # Teleop hardware probe + palm vision stream start/stop
        r_hw = client.get("/api/teleop/hardware")
        assert r_hw.status_code == 200
        assert "palm_camera_ready" in r_hw.json()["hardware"]

        r_st = client.post("/api/teleop/stream/start", json={"device_id": "palm_vision_v15"})
        assert r_st.status_code == 200 and r_st.json()["ok"] is True
        time.sleep(0.1)
        r_sp = client.post("/api/teleop/stream/stop")
        assert r_sp.status_code == 200 and r_sp.json()["hardware"]["active_stream_device"] is None
    finally:
        ctx.stop()


# ── STAGE C1 & C2: RGB-D MP4 LeRobot Export, Worker Provision, Real MuJoCo RL & Open-Vocab VLM 3D ──

def test_stage_c1_c2_mp4_export_worker_mujoco_rl_and_open_vocab(tmp_path: Path) -> None:
    ctx, _ = _make_gateway_ctx(tmp_path)
    ctx.start()
    try:
        app = create_gateway_app(ctx)
        client = TestClient(app)

        # Synthesize demo episode with video track & export LeRobot v2.1 + v3.0
        r_demo = client.post("/api/mlops/canonical/demo", json={"task_name": "pick_blue_cup", "num_steps": 24})
        assert r_demo.status_code == 200

        for ver in ("v2.1", "v3.0", "vNext"):
            r_exp = client.post(
                "/api/mlops/export",
                json={"version": ver, "tactile_mode": "summary_vector", "demogen_factor": 1},
            )
            assert r_exp.status_code == 200
            rep = r_exp.json()["report"]
            assert rep["ok"] is True
            assert "observation.images.wrist_rgbd" in rep["feature_keys"]
            assert rep["video_files_exported"] >= 1
            ds_dir = Path(rep["dataset_dir"])
            mp4s = list(ds_dir.rglob("*.mp4"))
            assert len(mp4s) >= 1 and mp4s[0].stat().st_size > 100

        # Worker dry-run provisioner
        r_prov = client.post("/api/workers/lerobot_v3/provision", json={"dry_run": True})
        assert r_prov.status_code == 200 and r_prov.json()["ok"] is True

        # Stage C2: Open-vocab 3D VLM detector plugin (direct deterministic bounding-box + HSV fallback)
        pctx = PluginExecutionContext(
            bridge=ctx.bridge,
            belief=ctx.belief,
            profile=ctx.profile,
            vram=ctx.vram,
            execution_mode=ExecutionMode.SIM_RUN,
        )
        res_ov = ctx.registry.execute_plugin(
            "perception.detect_open_vocab",
            pctx,
            {"prompt": "blue coffee cup", "cam_id": "wrist_rgbd"},
        )
        assert res_ov.ok
        assert len(res_ov.data["objects"]) >= 1
        obj0 = res_ov.data["objects"][0]
        assert len(obj0["position_base_m"]) == 3
        assert obj0["position_base_m"][0] > 0.05
    finally:
        ctx.stop()

    # Stage C2: Real MuJoCo physics inside ReBotRLEnv
    env = ReBotRLEnv(
        action_mode=ActionSpaceMode.RESIDUAL_OSC,
        dr_config=DomainRandomizationConfig(tier_name="T2_medium", mass_scale=1.15, friction_scale=0.85),
    )
    obs, info = env.reset(seed=42)
    assert info["physics_backend"] == "mujoco"
    assert obs.shape == (31,)
    for _ in range(10):
        obs, rew, term, trunc, step_info = env.step(np.zeros(7, dtype=np.float64))
        assert step_info["physics_backend"] == "mujoco"
        assert np.all(np.isfinite(obs))
        if term or trunc:
            break


# ── STAGE D: Real STL CAD Meshes, LAN Token Auth (E-STOP Exempt!), & LAN Discovery ──

def test_stage_d_stl_meshes_lan_auth_and_discovery(tmp_path: Path) -> None:
    ctx, _ = _make_gateway_ctx(tmp_path, auth_enforced=False)
    ctx.start()
    try:
        app = create_gateway_app(ctx)
        client = TestClient(app)

        # 1. Real B601-RS CAD STL manifest & binary STL file serving
        r_mesh = client.get("/api/urdf/meshes")
        assert r_mesh.status_code == 200
        manifest = r_mesh.json()
        assert manifest["ok"] is True
        assert manifest["mesh_count"] >= 20
        assert any(j["name"] == "joint1" for j in manifest["joints"])
        first_vis = next(iter(manifest["links"].values()))[0]
        r_stl = client.get(first_vis["url"])
        assert r_stl.status_code == 200
        assert len(r_stl.content) > 10_000
        assert client.get("/api/urdf/mesh_file/../../etc/passwd").status_code == 404

        # 2. LAN Discovery HTTP + UDP responder
        r_disc = client.get("/api/network/discover")
        assert r_disc.status_code == 200
        disc = r_disc.json()
        assert disc["ok"] is True and disc["service"] == "rebot_hub"

        if ctx.discovery.bound_port:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.settimeout(1.0)
                s.sendto(b"REBOT_DISCOVER", ("127.0.0.1", ctx.discovery.bound_port))
                data, _ = s.recvfrom(4096)
                parsed = json.loads(data.decode("utf-8"))
                assert parsed["service"] == "rebot_hub"

        # 3. LAN Bearer Token Auth: reject unauthorized remote POST, allow Bearer token, ALWAYS allow E-STOP!
        assert client.post("/api/security/auth", json={"auth_enforced": True}).status_code == 403
        origin = f"http://127.0.0.1:{ctx.port}"
        local = TestClient(app, base_url=origin, client=("127.0.0.1", 1700), headers={"Origin":origin})
        r_on = local.post("/api/security/auth", json={"auth_enforced": True})
        assert r_on.status_code == 200 and r_on.json()["auth_enforced"] is True

        # Simulated remote client without token -> 401 on normal motion POST
        r_unauth = client.post("/api/robot/enable", headers={"X-ReBot-Simulate-Remote": "1"})
        assert r_unauth.status_code == 401

        # Simulated remote client WITH Bearer pairing token -> 200 OK
        r_auth = client.post(
            "/api/robot/enable",
            headers={
                "X-ReBot-Simulate-Remote": "1",
                "Authorization": f"Bearer {ctx.pairing_token}",
            },
        )
        assert r_auth.status_code == 200

        # Safety invariant: Simulated remote client WITHOUT token calling /api/robot/estop -> ALWAYS 200 OK!
        r_estop = client.post("/api/robot/estop", headers={"X-ReBot-Simulate-Remote": "1"})
        assert r_estop.status_code == 200 and r_estop.json()["safety"]["estop_latched"] is True
    finally:
        ctx.stop()
