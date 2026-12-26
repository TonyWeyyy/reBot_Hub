"""Offline integration of v2.1. No device access, live SHM names, or field sign-off."""

import base64
import json
import threading
import time
from types import SimpleNamespace as NS
from uuid import uuid4

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from rebot_contracts import CameraFrameMeta, JointState, load_profile, get_hub_root, ExecutionMode
from rebot_contracts.shm import ShmCameraRingBuffer
from rebot_core import BeliefStore, EskfTrackerSession, SkillWorkspaceConfigStore, PluginRegistry
from rebot_core.dynamic_scene import DynamicSettings, frame_geometry, scene_config
from rebot_core.field_release import field_ready
from rebot_core.foundationpose_client import FoundationPoseClient
from rebot_gateway.video_renderer import MultiStreamVideoRenderer
from rebot_force_plugins import contact
from rebot_grasp_plugins.dynamic_pick import configured, scene_snapshot


@pytest.fixture
def profile():
    return load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")


def camera(seq=1):
    meta = CameraFrameMeta(seq=seq, t_cam2base_flat16=[1, 0, 0, 0.3, 0, -1, 0, 0, 0, 0, -1, 0.45, 0, 0, 0, 1])
    rgb = np.full((480, 848, 3), 255, np.uint8)
    rgb[165:315, 349:499] = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(0), 0, 150)[
        :, :, None
    ]
    return rgb, np.full((480, 848), 0.40, np.float32), meta


def test_camera_shm_to_shared_hud(profile):
    ring = ShmCameraRingBuffer("wrist_rgbd", create=True, prefix="test_v21_" + uuid4().hex)
    belief = BeliefStore(robot_id=profile.primary_robot().robot_id)
    bridge = NS(
        read_camera=lambda *a, **kw: ring.read_latest(),
        mock_sensors=True,
        backend_name="mock",
        read_joint_state=JointState,
        read_tactile=lambda: None,
        profile=profile,
    )
    session = EskfTrackerSession(registry=None, belief=belief, bridge=bridge, profile=profile, vram=None)
    session.configure({"backend": "aruco"})
    session._active = True
    try:
        frame = camera()
        ring.write(*frame)
        status = session.step_once()
        assert not status["last_error"], status
        assert status["tracks"][0]["position_m"] == pytest.approx([0.3, 0, 0.05], abs=0.002)
        assert status["frame_seq"] == 1
        assert session.step_once()["tick_count"] == 1
        # Stream got a later frame. Overlay must still contain only the processed image.
        rgb, depth, meta = camera(2)
        rgb.fill(0)
        ring.write(rgb, depth, meta)
        video = MultiStreamVideoRenderer(bridge, belief)
        video.set_eskf_overlay_getter(session.get_overlay_snapshot)
        jpg = video.get_camera_jpeg("wrist_rgbd")
        decoded = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        assert decoded.mean() > 90 and np.count_nonzero(np.ptp(decoded, axis=2) > 40) > 200
        status = session.step_once()
        assert status["tracks"][0]["coasting"]
        session._overlay_snapshot["ts_mono"] -= 1.0
        assert session.get_overlay_snapshot() is None
        meta.seq = 3
        meta.t_cam2base_flat16 = np.eye(4).flatten().tolist()
        ring.write(rgb, depth, meta)
        invalid = session.step_once()
        assert not invalid["tracks"] and invalid["last_error"]
        assert session.get_overlay_snapshot() is None
    finally:
        session.stop()
        if session._scene:
            session._scene.close()
        ring.unlink()
        ring.close()


def test_foundation_protocol(monkeypatch):
    client = FoundationPoseClient()
    calls = []
    pose = np.eye(4)
    pose[2, 3] = 0.4

    def post(path, body, **kw):
        calls.append(path)
        if path != "/reset":
            assert body["mesh_name"] == "toy"
            assert ("mask_png_b64" in body) == (path == "/register")
            depth = cv2.imdecode(np.frombuffer(base64.b64decode(body["depth_png_b64"]), np.uint8), -1)
            assert depth.dtype == np.uint16 and depth[0, 0] == 400 and body["rgb_jpeg_b64"]
        return {"ok": True, "pose_4x4": pose.tolist()}

    monkeypatch.setattr(client, "_post_json", post)
    rgb, depth, meta = camera()
    for mode in ("register", "track"):
        args = dict(rgb_u8=rgb, depth_m=depth, K=frame_geometry(meta)[0], mesh_path="toy.obj")
        out = client.register_or_track(mode=mode, mask_u8=depth > 0 if mode == "register" else None, **args)
        np.testing.assert_allclose(out, pose)
    assert client.reset() and calls == ["/register", "/track_one", "/reset"]
    for response in [None, {"ok": False}, {"ok": True, "pose_4x4": [0] * 16}]:
        monkeypatch.setattr(client, "_post_json", lambda *a, **k: response)
        assert client.register_or_track(**args) is None


def test_persistent_settings_and_field_gate(monkeypatch, tmp_path, profile):
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    store = SkillWorkspaceConfigStore(tmp_path / "ws.json")
    settings = DynamicSettings(target="toy", container="box")
    store.save_task_settings("dynamic_grasp", settings.model_dump(mode="json"))
    assert configured(SkillWorkspaceConfigStore(tmp_path / "ws.json")) == settings
    with pytest.raises(ValueError):
        configured(store, {"container": "toy"})
    for bad in [{"speed": float("nan")}, {"margin": -0.1}, {"target_uv": [1.2, 2]}]:
        with pytest.raises(ValidationError):
            DynamicSettings(**bad)
    for task in ("patrol", "place", "wipe", "dynamic"):
        assert not field_ready(profile, task)
    reg = PluginRegistry()
    reg.discover_builtin_plugins()
    assert any(m.id == "grasp.dynamic_6d_cbf" and m.requires_lease for m in reg.list_manifests())


@pytest.mark.parametrize("fault", ["stale", "lost", "obstructed", "missing_place", "no_grasp", "occluded", "reacquired"])
def test_intercept_interlocks(fault):
    data = dict(
        track=7,
        ts=time.monotonic(),
        measured=True,
        obs=NS(near_lens_occluded=False, corridor_clear=True),
        place=object(),
        plan=object(),
    )
    sess = NS(
        _active=True,
        _dynamic=True,
        _scene_key=1,
        _generation=1,
        _last_error="",
        _scene=NS(last=data, track_id=7, grasp=NS(status_text="waiting")),
    )
    assert scene_snapshot(sess)[1] is data
    if fault == "reacquired":
        sess._scene.track_id += 1
    if fault == "stale":
        data["ts"] -= 1
    if fault == "lost":
        data["measured"] = False
    if fault == "obstructed":
        data["obs"].corridor_clear = False
    if fault == "occluded":
        data["obs"].near_lens_occluded = True
    if fault == "missing_place":
        data["place"] = None
    if fault == "no_grasp":
        data["plan"] = None
    with pytest.raises(ValueError):
        scene_snapshot(sess)


def test_selection_coverage_and_tool_contact():
    rgb, z, meta = camera()
    area = contact.select_surface((rgb, z, meta), [0.3, 0.2, 0.7, 0.8])
    assert area[:3] == pytest.approx([0.3, 0, 0.05], abs=0.002)
    z[200:212, 350:400] = 0.25
    with pytest.raises(ValueError):
        contact.select_surface((rgb, z, meta), [0.3, 0.2, 0.7, 0.8])
    path = np.asarray(contact.raster(area[:3], area[3:], 0.04, 2))
    assert np.all(abs(path[:, :2] - area[:2]) <= np.array(area[3:]) - 0.0249)
    assert max(np.diff(np.unique(path[:, 1]))) <= 0.03001
    J = contact.contact_jacobian(np.eye(6), 0.065)
    f = contact.estimate_force(J, J.T @ [1.0, 0.1, 3.0])
    np.testing.assert_allclose(f, [1, 0.1, 3], atol=0.001)
    assert contact.release_allowed([(2, 0.2, 0, 0)] * 5)
    for bad in [(0, 0, 0, 0), (2, 3, 0, 0), (2, 0, 0.02, 0), (2, 0, 0, 0.03)]:
        assert not contact.release_allowed([(2, 0, 0, 0)] * 4 + [bad])


def test_no_support_never_opens(profile):
    released = []
    st = JointState(tcp_pos_m=(0.2, 0, 0.06), tcp_quat_wxyz=(1, 0, 0, 0))

    def feedback():
        st.seq += 1
        return st

    bridge = NS(
        robot_id="test",
        backend_name="mock",
        read_joint_state=feedback,
        read_tactile=lambda: NS(
            sensor_ok=True,
            slip_detected=False,
            monotonic_ns=time.monotonic_ns(),
            left_force_adc=150,
            right_force_adc=150,
        ),
        acquire_motion_lease=lambda *a: NS(lease_id="test"),
        release_motion_lease=lambda *a: None,
        gripper_force_release=lambda: released.append(True),
        stream_joint_trajectory=lambda *a, **kw: dict(ok=True, arrived=True),
        send_rt_command=lambda cmd: None,
    )
    ctx = NS(bridge=bridge, profile=profile, cancel_event=threading.Event(), belief=NS(held_object="toy"))
    path = [
        (phase, np.asarray(st.tcp_pos_m), np.zeros(6), [1, 0, 0, 0])
        for phase in ("approach", "search", "lift")
    ]
    ik = NS(dyn=NS(fk_and_jacobian=lambda q: (None, np.eye(3), np.eye(6))))
    with pytest.raises(ValueError, match="承托"):
        contact._execute_contact(ctx, "place", contact.ContactSettings(), path, ik, {}, {})
    assert not released and ctx.belief.held_object == "toy"


@pytest.mark.parametrize("fault", ["none", "side", "stuck", "exit_failed"])
def test_place_feedback(profile, fault, monkeypatch):
    monkeypatch.setattr(contact.time, "sleep", lambda delay: None)
    st = JointState(tcp_pos_m=(0.2, 0, 0.060), tcp_quat_wxyz=(1, 0, 0, 0))
    outputs = []
    dropped = []
    releases = []
    ee = profile.primary_robot().end_effector

    def feedback():
        st.seq += 1
        if outputs and not releases:
            st.tau_ext_gmo_nm = [0, 3, 0, 0, 0, 0] if fault == "side" else [0, 0, 1.5, 0, 0, 0]
        else:
            st.tau_ext_gmo_nm = [0] * 6
        return st

    def touch():
        return NS(
            seq=st.seq,
            sensor_ok=True,
            slip_detected=False,
            monotonic_ns=time.monotonic_ns(),
            left_force_adc=150,
            right_force_adc=150,
            total_force_adc=0 if releases and fault != "stuck" else 300,
        )

    def release():
        releases.append(len(outputs))
        st.gripper_deg = ee.open_deg
        return {"ok": fault != "exit_failed"}

    bridge = NS(
        robot_id="test",
        backend_name="mock",
        read_joint_state=feedback,
        read_tactile=touch,
        acquire_motion_lease=lambda *a: NS(lease_id="test"),
        release_motion_lease=lambda *a: None,
        gripper_force_release=release,
        stream_joint_trajectory=lambda *a, **kw: dict(ok=True, arrived=True),
        send_rt_command=outputs.append,
    )
    ctx = NS(
        bridge=bridge,
        profile=profile,
        cancel_event=threading.Event(),
        belief=NS(set_held_object=dropped.append),
    )
    path = [
        (phase, np.array([0.2, 0, z]), np.zeros(6), [1, 0, 0, 0])
        for phase, z in [
            ("approach", 0.06),
            ("search", 0.058),
            ("search", 0.052),
            ("lift", 0.057),
            ("lift", 0.065),
        ]
    ]
    ik = NS(dyn=NS(fk_and_jacobian=lambda q: (None, np.eye(3), np.eye(6))))
    data = {}

    def execute():
        contact._execute_contact(ctx, "place", contact.ContactSettings(), path, ik, data, {})

    if fault == "none":
        execute()
        assert data["released"] and dropped == [None] and len(releases) == 1
        assert min(cmd.tcp_pos_des_m[2] for cmd in outputs[releases[0] :]) > 0.057
    else:
        with pytest.raises(
            ValueError, match={"stuck": "未确认释放", "side": "侧碰", "exit_failed": "退出保压"}[fault]
        ):
            execute()
        assert not dropped and (fault != "side" or not releases)


@pytest.mark.parametrize("blocked", [False, True])
def test_inspection_each_view(profile, tmp_path, monkeypatch, blocked):
    from rebot_perception_plugins import detector_3d

    st = JointState()
    shots = []

    def detect(ctx, args):
        if "_capture" in args:
            shots.append(args["_capture"][2].seq)
        return NS(ok=True)

    monkeypatch.setattr(detector_3d, "detect_scene_objects", detect)
    monkeypatch.setattr(detector_3d, "update_obstacle_field", lambda *a: NS(ok=True))
    monkeypatch.setattr(contact, "get_assets_root", lambda: tmp_path)

    def stream(knots, **kw):
        st.q_act_rad = knots[-1]
        if blocked and shots:
            st.tau_ext_gmo_nm = [3, 0, 0, 0, 0, 0]
        kw["on_progress"](1, 1)
        return dict(ok=True, arrived=True)

    def read(*a, **kw):
        return np.zeros((10, 10, 3), np.uint8), None, NS(seq=len(shots) + 1, monotonic_ns=time.monotonic_ns())

    ctx = NS(
        profile=profile,
        belief=NS(detected_objects=[]),
        cancel_event=threading.Event(),
        bridge=NS(
            backend_name="mock", read_joint_state=lambda: st, read_camera=read, stream_joint_trajectory=stream
        ),
    )
    path = [("inspect", None, np.ones(6) * v, None) for v in [0.01, 0.02, 0.03]]
    data = dict(waypoints_visited=0, contact_detected=False)

    def execute():
        contact._patrol(ctx, contact.ContactSettings(), path, data, 2.5)

    if blocked:
        with pytest.raises(ValueError, match="中断"):
            execute()
        assert ctx.cancel_event.is_set() and data["resume_index"] == 1 and shots == [1]
    else:
        execute()
        assert shots == [1, 2, 3]
    assert len(json.loads(next(tmp_path.rglob("report.json")).read_text())["views"]) == len(shots)
    assert len(list(tmp_path.rglob("*.jpg"))) == len(shots)


def test_archive(profile, tmp_path, monkeypatch):
    from rebot_calib_plugins import plugin_entry
    from pathlib import Path

    monkeypatch.setattr(plugin_entry, "get_assets_root", lambda: tmp_path)
    dest = plugin_entry._archive_motion(
        NS(profile=profile), "gravity", "abc", traj=np.ones((3, 6)), speed=0.18
    )
    payload = json.loads(Path(dest).read_text())
    assert len(payload["traj"]) == 3 and payload["assembly"] == profile.primary_robot().assets.compiled_hash


def test_arm_model_six_stage_preview(profile):
    from rebot_grasp_plugins.dynamic_pick import preview
    from rebot_grasp_plugins.ik_solver import ChainedPinocchioIK
    from rebot_core.dynamic_cbf.avoidance import ObstacleAvoidanceModule

    robot = profile.primary_robot()
    settings = DynamicSettings(backend="aruco", placement="fixed", place_xyz=(0.26, 0.04, 0.10))
    cfg, kin = scene_config(robot, settings, "")
    for lo, hi in [
        (cfg.place.workspace_min_m, cfg.place.workspace_max_m),
        (cfg.path_planner.workspace_min_m, cfg.path_planner.workspace_max_m),
        (cfg.anygrasp.base_workspace_min_m, cfg.anygrasp.base_workspace_max_m),
    ]:
        assert lo[1] == robot.safety_shield.workspace_min_m[1]
        assert hi[1] == robot.safety_shield.workspace_max_m[1]
    assert cfg.obstacle_field.workspace_min_m[1] < cfg.intercept.target_workspace_min_m[1]
    ik = ChainedPinocchioIK(profile)
    ok, q, _ = ik.solve([0.26, 0, 0.16], [0.70710678, 0, 0.70710678, 0], q_seed=ik.q_home)
    assert ok
    q = np.array(q) + robot.joint_offset_rad
    pre = kin.get_ee_pose(q)
    grasp = pre.copy()
    grasp[2, 3] -= 0.06
    drop = grasp.copy()
    drop[1, 3] += 0.04
    via = drop.copy()
    via[2, 3] += 0.06
    snap = dict(
        seq=5,
        q=q,
        ts=time.monotonic(),
        obs=NS(near_lens_occluded=False, corridor_clear=True),
        measured=True,
        place=NS(T_place=drop, T_pre_place=via),
        plan=object(),
        pre=pre,
        grasp=grasp,
        track=1,
        extents=np.full(3, 0.035),
    )
    scene = NS(
        last=snap,
        robot=robot,
        settings=settings,
        track_id=1,
        paths=NS(get_grasp_obstacle_points=lambda: np.empty((0, 3))),
    )
    belief = BeliefStore(robot_id=robot.robot_id)
    session = NS(
        profile=profile,
        _scene=scene,
        _dynamic=True,
        _active=True,
        _scene_key=2,
        _generation=2,
        _last_error="",
        _lock=threading.Lock(),
        _frame_lock=threading.Lock(),
        belief=belief,
        fp_client=FoundationPoseClient(),
    )
    result = preview(session)
    from rebot_grasp_plugins.dynamic_pick import run_dynamic

    session._executing = False
    session._motion_stop = threading.Event()
    snap["ts"] = time.monotonic()
    store = NS(snapshot=lambda: {"dynamic_grasp": settings.model_dump()})
    ctx = NS(
        eskf_session=session,
        skill_config_store=store,
        cancel_event=threading.Event(),
        execution_mode=ExecutionMode.REAL_DRY_RUN,
    )
    graph = run_dynamic(ctx, {"max_speed_rad_s": 0.3, "cbf_enabled": True, "tactile_guard": True})
    assert graph.ok and not session._executing, graph.summary
    assert len(result["phases"]) == 6
    np.testing.assert_allclose(result["tcp"][-1], via[:3, 3])
    guard = ObstacleAvoidanceModule.from_config(cfg, kin)
    rgb, z, meta = camera()
    K, T = frame_geometry(meta)
    obs = guard.update_from_depth((z * 1000).astype(np.uint16), K, T, q, time.monotonic(), T_ee=pre)
    guard.set_observation(obs.obs_query)
    safe = guard.compute_safe_velocity(q, grasp, dq_prev=np.zeros(6), dt_step=0.01, max_vel_rad_s=0.18)
    assert safe.num_constraints > 0 and safe.solver_ok and np.max(abs(safe.dq_safe)) <= 0.181


def test_v21_api_and_agent(tmp_path, monkeypatch):
    from rebot_gateway import ReBotGatewayContext, create_gateway_app
    from fastapi.testclient import TestClient

    ctx = ReBotGatewayContext(
        get_hub_root() / "configs/profiles/b601_rs_workstation.yaml",
        backend="mock",
        embedded=True,
        mock_sensors=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        datasets_root=tmp_path / "datasets",
        rl_checkpoints_root=tmp_path / "rl",
        generated_plugins_dir=tmp_path / "plugins",
        shm_prefix="test" + uuid4().hex[:8],
        socket_path=tmp_path / "rt.sock",
        persist_profile_changes=False,
    )
    store = SkillWorkspaceConfigStore(tmp_path / "workspace.json")
    ctx.skill_config_store = store
    ctx.llm_router.keys_file = tmp_path / "keys.json"
    ctx.start()
    try:
        with TestClient(create_gateway_app(ctx)) as api:
            assert not api.get("/api/dynamic-grasp/status").json()["field_ready"]
            assert api.post(
                "/api/dynamic-grasp/config", json={"target": "玩具", "container": "盒子"}
            ).is_success
            assert api.get("/api/dynamic-grasp/status").json()["config"]["target"] == "玩具"
            assert api.post("/api/dynamic-grasp/config", json={"speed": -1}).status_code == 422
            assert api.post("/api/dynamic-grasp/preflight").status_code == 409
            assert api.post("/api/dynamic-grasp/replan").status_code == 409
            assert api.post("/api/dynamic-grasp/stop").is_success
            monkeypatch.setattr(ctx.bridge, "read_camera", lambda *a, **k: camera())
            res = api.post("/api/skills/contact/wipe", json={"uv": [0.3, 0.3, 0.7, 0.7], "confirmed": True})
            assert res.is_success, res.text
            assert res.json()["settings"]["mode"] == "region" and not res.json()["settings"]["confirmed"]
            assert api.post("/api/skills/contact/patrol", json={"mode": "point"}).status_code == 422
            proposal = api.post(
                "/api/agent/chat", json={"message": "动态抓放", "execution_mode": "REAL_DRY_RUN"}
            )
            assert proposal.is_success, proposal.text
            assert proposal.json()["proposed_graph"]["nodes"][0]["plugin"] == "grasp.dynamic_6d_cbf"
    finally:
        ctx.stop()


@pytest.mark.parametrize("failure", ["none", "slip", "loss"])
def test_wipe_force_loop(profile, failure, monkeypatch):
    from rebot_contracts import TactileFrame

    monkeypatch.setattr(contact.time, "sleep", lambda t: None)
    outputs = []
    st = JointState(tcp_pos_m=(0.2, 0, 0.06), tcp_quat_wxyz=(1, 0, 0, 0))

    def read():
        st.seq += 1
        fz = 0 if not outputs or (failure == "loss" and len(outputs) > 12) else 1.55
        st.tau_ext_gmo_nm = [0, 0, fz, 0, 0, 0]
        return st

    def tactile():
        return TactileFrame(
            sensor_ok=True,
            seq=st.seq,
            slip_detected=failure == "slip" and len(outputs) > 12,
            left_force_adc=200,
            right_force_adc=200,
            total_force_adc=400,
        )

    def send(cmd):
        outputs.append(cmd)
        st.tcp_pos_m = cmd.tcp_pos_des_m

    ctx = NS(
        profile=profile,
        belief=NS(),
        cancel_event=threading.Event(),
        bridge=NS(
            backend_name="mock",
            robot_id="test",
            read_joint_state=read,
            read_tactile=tactile,
            send_rt_command=send,
            acquire_motion_lease=lambda *a: NS(lease_id="test"),
            release_motion_lease=lambda *a: None,
            stream_joint_trajectory=lambda *a, **kw: dict(ok=True, arrived=True),
        ),
    )
    ik = NS(dyn=NS(fk_and_jacobian=lambda q: (None, np.eye(3), np.eye(6))))
    path = [
        (phase, np.array([x, 0, z]), np.zeros(6), [1, 0, 0, 0])
        for phase, x, z in [
            ("approach", 0.2, 0.06),
            ("search", 0.2, 0.052),
            ("wipe", 0.225, 0.06),
            ("lift", 0.225, 0.065),
        ]
    ]
    data = {}

    def execute():
        contact._execute_contact(ctx, "wipe", contact.ContactSettings(normal_force_n=1.8), path, ik, data, {})

    if failure != "none":
        with pytest.raises(ValueError, match="滑移" if failure == "slip" else "失去接触"):
            execute()
    else:
        execute()
        pressures = [-p.osc_force_des_n[2] for p in outputs]
        assert pressures[0] == 0 and max(pressures) > 0 and pressures[-1] == 0
        assert data["cycles_completed"] == 1 and not data["released"]


def test_intercept_filtered_packet_and_cancellation(profile, monkeypatch):
    """Drive a single command through the planner adapter and QP, using a recording bridge."""
    from rebot_core.dynamic_cbf.avoidance import ObstacleAvoidanceModule
    from rebot_core.dynamic_cbf.planning import InterceptPlanner, InterceptState
    from rebot_grasp_plugins.dynamic_pick import _intercept
    from rebot_contracts import TactileFrame

    robot = profile.primary_robot()
    settings = DynamicSettings(backend="aruco", placement="fixed", place_xyz=(0.26, 0, 0.12))
    cfg, kin = scene_config(robot, settings, "")
    q = np.array(robot.home_joints_rad) + robot.joint_offset_rad
    pre = kin.get_ee_pose(q)
    guard = ObstacleAvoidanceModule.from_config(cfg, kin)
    rgb, z, meta = camera()
    K, T = frame_geometry(meta)
    obs = guard.update_from_depth((z * 1000).astype(np.uint16), K, T, q, time.monotonic(), T_ee=pre)
    obs.obs_query.per_cp_obstacles = {}
    obs.obs_query.obstacle_points_base = np.empty((0, 3))
    obs.obs_query.obstacle_velocities_base = np.empty((0, 3))
    obs.corridor_clear = True
    obs.near_lens_occluded = False
    snap = dict(
        seq=5,
        q=q,
        ts=time.monotonic(),
        obs=obs,
        ekf=object(),
        measured=True,
        place=NS(T_place=pre),
        plan=NS(gripper_open_rad=3.5),
        pre=pre,
        grasp=pre,
        track=1,
        extents=np.full(3, 0.04),
    )
    scene = NS(last=snap, robot=robot, settings=settings, track_id=1, cfg=cfg)
    session = NS(
        _scene=scene,
        _dynamic=True,
        _active=True,
        _scene_key=2,
        _generation=2,
        _last_error="",
        _motion_stop=threading.Event(),
    )
    monkeypatch.setattr(
        InterceptPlanner,
        "step",
        lambda *a, **kw: NS(
            state=InterceptState.TRACK_APPROACH, T_des=pre, v_ff=np.zeros(3), omega_ff=np.zeros(3)
        ),
    )
    packets = []
    releases = []

    def send(packet):
        packets.append(packet)
        session._motion_stop.set()

    bridge = NS(
        robot_id=robot.robot_id,
        backend_name="mock",
        read_tactile=TactileFrame,
        read_joint_state=lambda: JointState(q_act_rad=robot.home_joints_rad, motors_enabled=True),
        send_rt_command=send,
        acquire_motion_lease=lambda *a: NS(lease_id="test"),
        release_motion_lease=releases.append,
    )
    ctx = NS(profile=profile, bridge=bridge, cancel_event=threading.Event(), belief=NS(held_object=None))
    with pytest.raises(ValueError, match="操作取消"):
        _intercept(ctx, session, settings, scene, snap)
    assert len(packets) == 1 and releases == ["test"] and packets[0].cbf_enabled
    assert (
        session._control_stats["constraints"] > 0
        and np.max(np.abs(packets[0].dq_des_rad_s)) <= settings.speed
    )
