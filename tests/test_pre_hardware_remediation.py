"""Pre-real-hardware regression tests covering Stages 1-4 safety, perception, calibration, and security fixes."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from rebot_agent.skill_loader import SkillLoader
from rebot_calib_plugins.handeye_eih import (
    _rot_to_quat_wxyz,
    detect_aruco_marker_pose,
    solve_handeye_eih_axxb,
)
from rebot_contracts import (
    CameraConfig,
    CameraFrameMeta,
    DetectedObject,
    ExecutionMode,
    HybridTaskGraphSpec,
    PluginManifest,
    RiskTier,
    TaskNodeSpec,
    get_hub_root,
    load_profile,
)
from rebot_core.belief_store import BeliefStore
from rebot_core.kinesthetic_teach import KinestheticTeachManager
from rebot_core.mcap_recorder import MCAPBlackboxReplayer
from rebot_core.plugin_registry import (
    CallablePlugin,
    PluginExecutionContext,
    PluginRegistry,
    PluginResult,
)
from rebot_core.task_graph import HybridTaskGraphEngine
from rebot_core.vram_manager import VramSlotManager
from rebot_gateway.app import ReBotGatewayContext, create_gateway_app
from rebot_gateway.urdf_meshes import resolve_active_urdf_candidates
from rebot_sensor_daemon.daemon import ReBotSensorDaemon
from rebot_sensor_daemon.tactile.sen0705_rs485 import SEN0705TactileDriver
from rebot_voice.safety_reflex import SafetyKeywordInterceptor, VoiceSafetyAction

DEFAULT_PROFILE_PATH = get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


def test_real_backend_blocks_sim_run_in_plugin_registry_and_teach_replay() -> None:
    profile = load_profile(DEFAULT_PROFILE_PATH)
    belief = BeliefStore(profile.primary_robot().robot_id)
    vram = VramSlotManager()

    class _FakeRealBridge:
        backend_name = "real"
        mock_sensors = False

        def get_safety(self) -> Any:
            return belief.get_safety()

    reg = PluginRegistry()
    seen_modes: list[ExecutionMode] = []

    def _handler(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
        seen_modes.append(ctx.execution_mode)
        return PluginResult(ok=True, summary="ok")

    reg.register(
        CallablePlugin(
            PluginManifest(
                id="test.motion",
                version="1.0",
                domain="control",
                archetype="sync_tool",
                description="Test motion plugin",
                inputs=[],
                outputs=[],
                risk_tier=RiskTier.L2_REAL_MOTION,
                requires_lease=False,
            ),
            _handler,
        )
    )

    out = reg.execute_plugin(
        "test.motion",
        PluginExecutionContext(
            bridge=_FakeRealBridge(),
            belief=belief,
            profile=profile,
            vram=vram,
            execution_mode=ExecutionMode.SIM_RUN,
        ),
        {},
        allow_stale_calibration=True,
    )
    assert out.ok is True
    assert seen_modes == [ExecutionMode.REAL_DRY_RUN]

    # KinestheticTeachManager.replay_episode must also refuse SIM_RUN on real backend
    class _StubMLOps:
        def load_episode(self, episode_id: str | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            return (
                {"episode_id": "ep_test"},
                [{"q_act_rad": [0.0] * 6, "gripper_deg": 200.0, "ts": 0.0}],
            )

    teach = KinestheticTeachManager(
        bridge=_FakeRealBridge(),
        belief=belief,
        mlops=_StubMLOps(),
    )
    res = teach.replay_episode(episode_id="ep_test", execution_mode=ExecutionMode.SIM_RUN)
    assert res["ok"] is False
    assert res["error"] == "sim_run_forbidden_on_real_backend"


def test_real_opencv_aruco_detection_and_axxb_handeye_recovery(tmp_path: Path) -> None:
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_px = cv2.aruco.generateImageMarker(aruco_dict, 0, 200)
    board_img = np.full((280, 280), 255, dtype=np.uint8)
    board_img[40:240, 40:240] = marker_px
    board_rgb = cv2.cvtColor(board_img, cv2.COLOR_GRAY2RGB)

    w, h = 640, 480
    fx = fy = 600.0
    cx, cy = 320.0, 240.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    marker_size = 0.06
    quiet_scale = 280.0 / 200.0
    half_b = (marker_size * quiet_scale) / 2.0
    src_pts = np.array([[0, 0], [279, 0], [279, 279], [0, 279]], dtype=np.float32)
    obj_corners = np.array(
        [[-half_b, half_b, 0.0], [half_b, half_b, 0.0], [half_b, -half_b, 0.0], [-half_b, -half_b, 0.0]],
        dtype=np.float64,
    )

    def _rot_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
        cx_, sx_ = math.cos(rx), math.sin(rx)
        cy_, sy_ = math.cos(ry), math.sin(ry)
        cz_, sz_ = math.cos(rz), math.sin(rz)
        Rx = np.array([[1, 0, 0], [0, cx_, -sx_], [0, sx_, cx_]])
        Ry = np.array([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]])
        Rz = np.array([[cz_, -sz_, 0], [sz_, cz_, 0], [0, 0, 1]])
        return Rz @ Ry @ Rx

    T_cam2tcp_gt = np.eye(4, dtype=np.float64)
    T_cam2tcp_gt[:3, :3] = _rot_xyz(0.12, -0.08, 0.05)
    T_cam2tcp_gt[:3, 3] = np.array([0.045, -0.02, 0.065])

    T_board2base_gt = np.eye(4, dtype=np.float64)
    # Board lies face-up on tabletop (+Z_board = +Z_base, facing toward the overhead camera)
    T_board2base_gt[:3, 3] = np.array([0.36, 0.02, 0.04])

    # Generate 6 diverse non-coplanar camera viewpoints looking directly at the static board,
    # then derive exact TCP pose T_tcp2base = T_cam2base @ inv(T_cam2tcp_gt)
    cam_specs = [
        ([0.28, -0.09, 0.34], 0.0),
        ([0.44, -0.07, 0.36], 0.35),
        ([0.35, 0.11, 0.32], -0.40),
        ([0.27, 0.08, 0.38], 0.60),
        ([0.46, 0.06, 0.31], -0.65),
        ([0.36, -0.01, 0.41], 0.90),
    ]

    meta = CameraFrameMeta(
        cam_id="wrist_rgbd",
        width=w,
        height=h,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        has_depth=True,
    )

    T_cam2tcp_inv = np.linalg.inv(T_cam2tcp_gt)
    samples: list[dict[str, Any]] = []
    for cam_pos, roll in cam_specs:
        cpos = np.array(cam_pos, dtype=np.float64)
        z_ax = T_board2base_gt[:3, 3] - cpos
        z_ax = z_ax / np.linalg.norm(z_ax)
        up_ref = np.array([math.cos(roll), math.sin(roll), 0.0], dtype=np.float64)
        x_ax = np.cross(up_ref, z_ax)
        x_ax = x_ax / np.linalg.norm(x_ax)
        y_ax = np.cross(z_ax, x_ax)
        R_c2b = np.column_stack([x_ax, y_ax, z_ax])

        T_c2b = np.eye(4, dtype=np.float64)
        T_c2b[:3, :3] = R_c2b
        T_c2b[:3, 3] = cpos
        T_t2b = T_c2b @ T_cam2tcp_inv

        T_b2c = np.linalg.inv(T_c2b) @ T_board2base_gt
        rvec, _ = cv2.Rodrigues(T_b2c[:3, :3])
        tvec = T_b2c[:3, 3].reshape(3, 1)
        proj, _ = cv2.projectPoints(obj_corners, rvec, tvec, K, None)
        dst_pts = proj.reshape(4, 2).astype(np.float32)

        canvas = np.full((h, w, 3), 180, dtype=np.uint8)
        H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(board_rgb, H_mat, (w, h), borderValue=(180, 180, 180))
        mask = cv2.warpPerspective(np.full((280, 280), 255, dtype=np.uint8), H_mat, (w, h))
        canvas[mask > 127] = warped[mask > 127]

        det = detect_aruco_marker_pose(canvas, None, meta, marker_size_m=marker_size)
        assert det is not None and det["detected"] is True
        assert det["marker_id"] == 0
        samples.append(
            {
                "tcp_pos_m": T_t2b[:3, 3].tolist(),
                "tcp_quat_wxyz": _rot_to_quat_wxyz(T_t2b[:3, :3]),
                "marker_cam_xyz": det["marker_cam_xyz"],
                "marker_cam_quat_wxyz": det["marker_cam_quat_wxyz"],
                "marker_detected": True,
            }
        )

    import yaml

    res = solve_handeye_eih_axxb(
        samples,
        cam_id="wrist_rgbd",
        save_dir=tmp_path,
        data_source="real_aruco_3d",
    )
    assert res.calibrated is True
    assert res.residual_pos_rmse_m < 0.005
    T_est = np.asarray(res.t_cam2tcp_4x4, dtype=np.float64)
    # Pure monocular 640x480 6-view PnP AX=XB recovers translation within < 20 mm and rotation within < 3 deg
    assert np.linalg.norm(T_est[:3, 3] - T_cam2tcp_gt[:3, 3]) < 0.020
    rot_err_rad = math.acos(max(-1.0, min(1.0, (float(np.trace(T_est[:3, :3].T @ T_cam2tcp_gt[:3, :3])) - 1.0) / 2.0)))
    assert rot_err_rad < math.radians(3.0)
    saved = yaml.safe_load((tmp_path / "wrist_rgbd_latest.yaml").read_text(encoding="utf-8"))
    assert saved["data_source"] == "real_aruco_3d"
    assert saved["is_simulated"] is False


def test_task_graph_rapid_start_async_does_not_deadlock() -> None:
    profile = load_profile(DEFAULT_PROFILE_PATH)
    belief = BeliefStore(profile.primary_robot().robot_id)
    vram = VramSlotManager()
    reg = PluginRegistry()

    def _slow_noop(ctx: PluginExecutionContext, params: dict[str, Any]) -> PluginResult:
        time.sleep(0.03)
        return PluginResult(ok=True, summary="noop")

    reg.register(
        CallablePlugin(
            PluginManifest(
                id="test.noop",
                version="1.0",
                domain="control",
                archetype="sync_tool",
                description="Noop",
                inputs=[],
                outputs=[],
                risk_tier=RiskTier.L0_READONLY,
                requires_lease=False,
            ),
            _slow_noop,
        )
    )

    class _DummyBridge:
        backend_name = "mock"
        mock_sensors = True

        def get_safety(self) -> Any:
            return belief.get_safety()

    engine = HybridTaskGraphEngine(
        registry=reg,
        bridge=_DummyBridge(),
        belief=belief,
        profile=profile,
        vram=vram,
    )
    g = HybridTaskGraphSpec(
        graph_id="rapid_test",
        nodes=[TaskNodeSpec(id="n1", kind="action", plugin="test.noop", params={})],
    )
    t0 = time.monotonic()
    first = engine.start_async(g)
    for _ in range(3):
        with pytest.raises(ValueError, match="尚未结束"):
            engine.start_async(g)
        assert engine.snapshot()["run_id"] == first
    deadline = time.monotonic() + 3.0
    while engine.snapshot().get("status") == "running" and time.monotonic() < deadline:
        time.sleep(0.02)
    assert engine.snapshot().get("status") != "running"
    assert time.monotonic() - t0 < 3.0


def test_negation_and_question_gating_in_skills_and_voice_reflex() -> None:
    interceptor = SafetyKeywordInterceptor()
    assert interceptor.match("不要回零") is None
    assert interceptor.match("怎么安全归位？") is None
    assert interceptor.match("把红色方块归位到托盘里") is None
    hit_estop = interceptor.match("别动立刻急停")
    assert hit_estop is not None and hit_estop.action == VoiceSafetyAction.ESTOP

    skills = SkillLoader()
    assert skills.match_habit_skill("不要抓蓝色杯子") is None
    assert skills.match_habit_skill("怎么抓取这个杯子？") is None
    assert skills.match_habit_skill("什么是恒力擦拭") is None
    pos = skills.match_habit_skill("抓取蓝色杯子放到托盘")
    assert pos is not None and pos.name == "pick_and_place_tactile"


def test_mcap_path_traversal_rejected(tmp_path: Path) -> None:
    replayer = MCAPBlackboxReplayer(recordings_dir=tmp_path)
    with pytest.raises((FileNotFoundError, ValueError)):
        replayer._resolve_file("../../etc/passwd")
    with pytest.raises((FileNotFoundError, ValueError)):
        replayer._resolve_file("/etc/passwd")


def test_belief_store_object_lookup_no_wrong_fallback() -> None:
    belief = BeliefStore("b601_rs_primary")
    belief.update_detections(
        [
            DetectedObject(
                obj_id=1,
                label="blue_cup",
                color_tag="blue",
                confidence=0.95,
                bbox_xyxy=[10, 10, 80, 80],
                position_base_m=[0.35, 0.0, 0.05],
                size_3d_m=[0.07, 0.07, 0.09],
                fragility_hint="fragile",
            )
        ]
    )
    assert belief.get_object_by_id_or_label("missing_green_tray") is None
    assert belief.get_object_by_id_or_label("blue_cup") is not None
    assert belief.get_object_by_id_or_label("") is not None


def test_sensor_daemon_live_rebind_cameras_mock() -> None:
    profile = load_profile(DEFAULT_PROFILE_PATH)
    daemon = ReBotSensorDaemon(profile=profile, force_mock=True)
    daemon.start()
    try:
        new_cams = [
            CameraConfig(cam_id="wrist_rgbd", mount_slot="wrist", role="eye_in_hand", driver="mock"),
            CameraConfig(cam_id="side_rgb", mount_slot="side", role="eye_to_hand", driver="mock"),
        ]
        res = daemon.rebind_cameras(new_cams)
        assert res["ok"] is True
        assert set(daemon.active_cameras) == {"wrist_rgbd", "side_rgb"}
    finally:
        daemon.stop()


def test_sen0705_health_tracking_and_modbus_exception_handling() -> None:
    drv = SEN0705TactileDriver(port="/dev/nonexistent_tty_for_test")

    class _FakeExcSerial:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def reset_input_buffer(self) -> None:
            pass

        def write(self, data: bytes) -> int:
            return len(data)

        def read(self, n: int) -> bytes:
            return self._payload[:n]

    drv._ser = _FakeExcSerial(bytes([0x01, 0x83, 0x02, 0xC0, 0xF1]))
    assert drv._read_slave_32(1) is None

    for _ in range(5):
        drv.read_raw_arrays()
    assert drv.is_healthy is False


def test_real_sensor_gateway_refuses_synthetic_handeye_and_offline_tactile() -> None:
    ctx = ReBotGatewayContext(profile_path=DEFAULT_PROFILE_PATH, backend="mock", mock_sensors=True)
    ctx.start()
    try:
        ctx.bridge.mock_sensors = False
        app = create_gateway_app(ctx)
        client = TestClient(app)

        r_he = client.post(
            "/api/calib/handeye/solve",
            json={"mode": "eye_in_hand", "cam_id": "wrist_rgbd", "auto_sample_if_insufficient": True},
        )
        assert r_he.status_code == 400

        tf = ctx.belief.tactile.model_copy(update={"sensor_ok": False})
        ctx.belief.update_tactile(tf)
        # Also force bridge tactile read to return offline so /api/calib/tactile sees sensor_ok=False
        ctx.bridge.read_tactile = lambda: tf  # type: ignore[method-assign]
        r_tac = client.post("/api/calib/tactile")
        assert r_tac.status_code == 409
        assert "不支持" in r_tac.json()["detail"]
        # Re-run the offline check for a jaw that actually has pads.
        from rebot_contracts.grippers import sync_gripper
        ctx.profile.assembly.end_effector = "tactile_gripper_v13"
        sync_gripper(ctx.profile)
        assert client.post("/api/calib/tactile").status_code == 400

        r_clr = client.post("/api/agent/clear")
        assert r_clr.status_code == 200 and r_clr.json()["ok"] is True

        r_st = client.get("/api/state")
        assert r_st.status_code == 200
        body = r_st.json()
        assert body["mock_sensors"] is False
        assert isinstance(body["cameras"], list)
    finally:
        ctx.stop()


def test_urdf_compiled_hash_prefix_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import rebot_gateway.urdf_meshes as um

    monkeypatch.setattr(um, "get_assets_root", lambda: tmp_path)
    profile = load_profile(DEFAULT_PROFILE_PATH)
    profile.primary_robot().assets.compiled_hash = "abc12345"
    target = tmp_path / "robot_assets" / "compiled" / "b601_rs_abc12345" / "robot_assembled.urdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("<robot name='test'/>", encoding="utf-8")

    cands = resolve_active_urdf_candidates(profile)
    assert cands and cands[0] == target


def test_chat_autonomous_calibration_skills_and_execution() -> None:
    ctx = ReBotGatewayContext(profile_path=DEFAULT_PROFILE_PATH, backend="mock", mock_sensors=True)
    ctx.start()
    try:
        app = create_gateway_app(ctx)
        client = TestClient(app)

        # 1. Gravity & friction SysID via Chat NLU
        r_grav = client.post(
            "/api/agent/chat",
            json={"message": "帮我自动做重力辨识和摩擦力辨识", "execution_mode": "SIM_RUN"},
        )
        assert r_grav.status_code == 200
        g_body = r_grav.json()
        assert g_body["matched_skill"] == "auto_gravity_friction_calib"
        g_plugins = [n["plugin"] for n in g_body["proposed_graph"]["nodes"]]
        assert "calibration.auto_gravity_friction" in g_plugins

        # Approve and run autonomous gravity/friction sweep in mock mode
        r_app = client.post(
            "/api/agent/approve",
            json={"graph_id": g_body["proposed_graph"]["graph_id"], "execution_mode": "SIM_RUN"},
        )
        assert r_app.status_code == 200
        # Bound the whole 80-stop simulation, independently of the per-command watchdog.
        deadline = time.monotonic() + 30.0
        while ctx.engine.snapshot().get("status") == "running" and time.monotonic() < deadline:
            time.sleep(0.05)
        snap = ctx.engine.snapshot()
        assert snap["status"] == "succeeded", f"Unexpected gravity calib graph state: {snap}"

        # 2. Eye-in-Hand auto hand-eye via Chat NLU
        r_eih = client.post(
            "/api/agent/chat",
            json={"message": "自动手眼标定", "execution_mode": "REAL_DRY_RUN"},
        )
        assert r_eih.status_code == 200
        eih_body = r_eih.json()
        assert eih_body["matched_skill"] == "auto_handeye_calibration"
        he_node = next(n for n in eih_body["proposed_graph"]["nodes"] if n["plugin"] == "calibration.auto_handeye")
        assert he_node["params"]["mode"] == "eye_in_hand"
        assert he_node["params"]["cam_id"] == "wrist_rgbd"

        # 3. Eye-to-Hand + side camera + custom 50mm marker size via Chat NLU
        r_eth = client.post(
            "/api/agent/chat",
            json={"message": "自动做眼在手外手眼标定，侧视相机，标定板 50mm", "execution_mode": "REAL_DRY_RUN"},
        )
        assert r_eth.status_code == 200
        eth_body = r_eth.json()
        assert eth_body["matched_skill"] == "auto_handeye_calibration"
        eth_node = next(n for n in eth_body["proposed_graph"]["nodes"] if n["plugin"] == "calibration.auto_handeye")
        assert eth_node["params"]["mode"] == "eye_to_hand"
        assert eth_node["params"]["cam_id"] == "side_rgb"
        assert abs(float(eth_node["params"]["marker_size_m"]) - 0.05) < 1e-6

        # 4. Tactile zero calibration via Chat NLU
        r_tac = client.post(
            "/api/agent/chat",
            json={"message": "执行触觉归零标定", "execution_mode": "SIM_RUN"},
        )
        assert r_tac.status_code == 200
        assert r_tac.json()["reflex_action"] == "unsupported_hardware"
        assert r_tac.json()["proposed_graph"] is None
    finally:
        ctx.stop()

