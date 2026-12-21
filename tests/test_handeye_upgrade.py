"""End-to-end tests for upgraded EIH/ETH AX=XB hand-eye calibration, 6-dim evaluation, shared storage, live overlay & 3-stage Agent."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from rebot_calib_plugins.handeye_eih import (
    _make_se3,
    _rot_to_quat_wxyz,
    detect_aruco_marker_pose,
    draw_aruco_calibration_overlay,
    evaluate_handeye_result,
    get_shared_handeye_dir,
    load_handeye_registry,
    load_saved_handeye_summary,
    load_shared_handeye,
    solve_handeye_eih_axxb,
    solve_handeye_eth_axxb,
)
from rebot_contracts import CameraFrameMeta, get_hub_root
from rebot_gateway import ReBotGatewayContext, create_gateway_app


DEFAULT_PROFILE_PATH = get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


def _euler_zyx(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _generate_eth_samples(
    n: int = 8,
    *,
    noise_m: float = 0.0,
    outlier_idx: int | None = None,
) -> tuple[list[dict], np.ndarray]:
    """Generate exact synthetic Eye-to-Hand AX=XB samples with a non-zero board-to-TCP offset."""
    R_c2b_true = _euler_zyx(0.35, -0.42, 1.48)
    t_c2b_true = np.array([0.82, -0.14, 0.54], dtype=np.float64)
    T_c2b_true = _make_se3(R_c2b_true, t_c2b_true)

    # Arbitrary rigid offset of ArUco board mounted on the gripper (NOT at TCP origin!)
    R_brd2tcp = _euler_zyx(0.22, -0.15, 0.35)
    t_brd2tcp = np.array([0.045, -0.032, 0.078], dtype=np.float64)
    T_brd2tcp = _make_se3(R_brd2tcp, t_brd2tcp)

    rng = np.random.default_rng(101)
    samples: list[dict] = []
    for i in range(n):
        R_g2b = _euler_zyx(
            0.38 * np.sin(i * 0.9),
            0.42 * np.cos(i * 1.15),
            0.55 * np.sin(i * 0.7 + 0.4),
        )
        t_g2b = np.array(
            [
                0.28 + 0.08 * np.cos(i * 0.8),
                0.10 * np.sin(i * 1.1),
                0.22 + 0.05 * ((i % 3) - 1),
            ],
            dtype=np.float64,
        )
        T_g2b = _make_se3(R_g2b, t_g2b)
        # T_board2base = T_g2b @ T_brd2tcp = T_c2b @ T_board2cam => T_board2cam = inv(T_c2b) @ T_g2b @ T_brd2tcp
        T_t2c = np.linalg.inv(T_c2b_true) @ T_g2b @ T_brd2tcp
        pos_c = T_t2c[:3, 3].copy()
        if noise_m > 0.0:
            pos_c += rng.normal(0.0, noise_m, size=3)
        if outlier_idx is not None and (i + 1) == outlier_idx:
            pos_c += np.array([0.08, -0.06, 0.05], dtype=np.float64)

        samples.append(
            {
                "sample_idx": i + 1,
                "tcp_pos_m": t_g2b.tolist(),
                "tcp_quat_wxyz": list(_rot_to_quat_wxyz(R_g2b)),
                "marker_cam_xyz": pos_c.tolist(),
                "marker_cam_quat_wxyz": list(_rot_to_quat_wxyz(T_t2c[:3, :3])),
            }
        )
    return samples, T_c2b_true


def test_eth_axxb_recovers_static_cam2base_with_nonzero_board_offset(tmp_path: Path) -> None:
    samples, T_c2b_true = _generate_eth_samples(8, noise_m=0.0)
    res = solve_handeye_eth_axxb(
        samples,
        cam_id="front_rgb",
        save_dir=tmp_path / "handeye",
        camera_model="Front USB",
        camera_serial="SN_FRONT_001",
    )
    assert res.mode == "eye_to_hand"
    assert res.calibrated is True
    assert res.grade == "EXCELLENT"
    assert res.residual_pos_rmse_m < 1e-4
    assert res.residual_rot_rmse_deg < 0.1
    assert res.t_cam2base_4x4 is not None
    assert np.allclose(res.t_cam2base_4x4[:3, 3], T_c2b_true[:3, 3], atol=1e-3)
    assert np.allclose(res.t_cam2base_4x4[:3, :3], T_c2b_true[:3, :3], atol=1e-3)
    assert res.t_board2tcp_4x4 is not None
    assert np.allclose(res.t_board2tcp_4x4[:3, 3], [0.045, -0.032, 0.078], atol=1e-3)


def test_six_dim_evaluation_outlier_and_fail_overwrite_protection(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path / "assets"))

    # 1. First perform a clean EXCELLENT calibration for eye_in_hand wrist_rgbd
    R_c2g_true = _euler_zyx(0.15, -0.25, 0.12)
    t_c2g_true = np.array([0.055, -0.012, 0.088], dtype=np.float64)
    T_c2g_true = _make_se3(R_c2g_true, t_c2g_true)
    T_board2base = _make_se3(_euler_zyx(0.0, 0.0, 0.2), np.array([0.38, 0.02, 0.01]))

    eih_samples = []
    for i in range(7):
        R_g2b = _euler_zyx(0.35 * np.sin(i * 0.9), 0.32 * np.cos(i * 1.1), 0.45 * np.sin(i * 0.7))
        t_g2b = np.array([0.28 + 0.04 * np.cos(i), 0.06 * np.sin(i), 0.25 + 0.03 * (i % 3)])
        T_g2b = _make_se3(R_g2b, t_g2b)
        T_t2c = np.linalg.inv(T_c2g_true) @ np.linalg.inv(T_g2b) @ T_board2base
        eih_samples.append(
            {
                "sample_idx": i + 1,
                "tcp_pos_m": t_g2b.tolist(),
                "tcp_quat_wxyz": list(_rot_to_quat_wxyz(R_g2b)),
                "marker_cam_xyz": T_t2c[:3, 3].tolist(),
                "marker_cam_quat_wxyz": list(_rot_to_quat_wxyz(T_t2c[:3, :3])),
            }
        )

    good_res = solve_handeye_eih_axxb(
        eih_samples,
        cam_id="wrist_rgbd",
        camera_model="Orbbec Gemini 2",
        camera_serial="AY_TEST_01",
    )
    assert good_res.grade == "EXCELLENT"
    assert good_res.saved_to_shared is True

    shared_root = get_shared_handeye_dir()
    eih_latest_json = shared_root / "eye_in_hand" / "wrist_rgbd_latest.json"
    reg_json = shared_root / "registry.json"
    legacy_yaml = tmp_path / "assets" / "calibrations" / "cameras" / "wrist_rgbd_latest.yaml"
    assert eih_latest_json.is_file()
    assert reg_json.is_file()
    assert legacy_yaml.is_file()

    # Check cross-project lookup by mode+cam_id and by serial
    loaded_by_cam = load_shared_handeye(mode="eye_in_hand", cam_id="wrist_rgbd")
    loaded_by_ser = load_shared_handeye(mode="eye_in_hand", serial="AY_TEST_01")
    assert loaded_by_cam is not None and loaded_by_ser is not None
    assert loaded_by_cam["grade"] == "EXCELLENT"
    assert "T_tcp_camera" in loaded_by_cam

    # 2. Now inject a huge outlier so the calibration grades FAIL -> must NOT overwrite valid shared latest!
    bad_samples = [dict(s) for s in eih_samples]
    bad_samples[3] = {
        **bad_samples[3],
        "marker_cam_xyz": [
            bad_samples[3]["marker_cam_xyz"][0] + 0.14,
            bad_samples[3]["marker_cam_xyz"][1] - 0.11,
            bad_samples[3]["marker_cam_xyz"][2] + 0.09,
        ],
    }
    bad_res = solve_handeye_eih_axxb(bad_samples, cam_id="wrist_rgbd", camera_serial="AY_TEST_01")
    assert bad_res.grade == "FAIL"
    assert bad_res.saved_to_shared is False
    assert bad_res.protected_existing is True
    assert bad_res.evaluation is not None
    assert bad_res.evaluation["worst_sample_idx"] == 4

    # Verify shared file still contains EXCELLENT result (protected!)
    still_good = json.loads(eih_latest_json.read_text(encoding="utf-8"))
    assert still_good["grade"] == "EXCELLENT"

    # 3. Also verify ETH evaluation & separate storage does not clobber EIH
    eth_samples, _ = _generate_eth_samples(7, outlier_idx=5)
    eth_bad = solve_handeye_eth_axxb(eth_samples, cam_id="front_rgb")
    assert eth_bad.evaluation is not None
    assert eth_bad.evaluation["worst_sample_idx"] == 5

    eth_clean = [s for s in eth_samples if s["sample_idx"] != 5]
    eth_good = solve_handeye_eth_axxb(eth_clean, cam_id="front_rgb")
    assert eth_good.grade in ("EXCELLENT", "GOOD")
    assert eth_good.saved_to_shared is True

    reg = load_handeye_registry()
    assert "wrist_rgbd" in reg["by_mode"]["eye_in_hand"]
    assert "front_rgb" in reg["by_mode"]["eye_to_hand"]
    summary = load_saved_handeye_summary()
    assert summary["wrist_rgbd"]["grade"] == "EXCELLENT"
    assert summary["front_rgb"]["grade"] in ("EXCELLENT", "GOOD")

    # 4. Direct check of low-rotation-span evaluation warning
    eval_low = evaluate_handeye_result(
        mode="eye_in_hand",
        transform_4x4=T_c2g_true,
        per_sample_pos_err_m=[0.001, 0.001, 0.001, 0.001],
        per_sample_rot_err_deg=[0.2, 0.2, 0.2, 0.2],
        tcp_rotations=[np.eye(3) for _ in range(4)],
    )
    assert eval_low.grade in ("GOOD", "ACCEPTABLE")
    assert any("旋转跨度" in r for r in eval_low.recommendations)


def test_aruco_live_overlay_and_gateway_handeye_session_apis(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path / "assets"))
    meta = CameraFrameMeta(
        cam_id="wrist_rgbd",
        width=320,
        height=240,
        fx=320.0,
        fy=320.0,
        cx=160.0,
        cy=120.0,
    )
    marker_img = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 2, 100)
    bgr = np.full((240, 320, 3), 245, dtype=np.uint8)
    bgr[70:170, 110:210] = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    det = detect_aruco_marker_pose(rgb, None, meta, marker_size_m=0.05, dict_name="DICT_4X4_50")
    assert det is not None and det["detected"] is True
    assert det["sharpness"] > 0.0
    annotated = draw_aruco_calibration_overlay(bgr, det, meta, sample_count=2, valid_count=2)
    assert annotated.shape == bgr.shape

    ctx = ReBotGatewayContext(profile_path=DEFAULT_PROFILE_PATH, backend="mock", mock_sensors=True)
    ctx.start()
    try:
        client = TestClient(create_gateway_app(ctx))

        # 3-stage conversational flow via Agent Chat API
        r1 = client.post("/api/agent/chat", json={"message": "我要做摄像头手眼标定", "execution_mode": "SIM_RUN"})
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["reflex_action"] == "calib_handeye_confirm_camera"
        assert b1["approval_card"]["card_id"].startswith("wizard_he_cam_")

        r2 = client.post("/api/agent/chat", json={"message": "确认使用 wrist_rgbd", "execution_mode": "SIM_RUN"})
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["reflex_action"] == "calib_handeye_confirm_mode"
        assert b2["approval_card"]["card_id"].startswith("wizard_he_mode_")

        r3 = client.post("/api/agent/chat", json={"message": "眼在手上", "execution_mode": "SIM_RUN"})
        assert r3.status_code == 200
        b3 = r3.json()
        assert b3["reflex_action"] == "calib_handeye_wizard"
        assert "40 cm" in b3["reply"] or "40cm" in b3["reply"]
        # Zero hallucinated keyboard shortcuts or fake button names
        for forbidden in ("Ctrl+S", "Esc", "重拍当前帧", "开始标定"):
            assert forbidden not in b3["reply"]

        # Verify Gateway handeye_session APIs & pure gravity-comp drag reuse
        st_res = client.get("/api/state").json()
        assert st_res["handeye_session"]["active"] is True
        assert st_res["handeye_session"]["stage"] == "calibrate"

        drag_on = client.post("/api/calib/handeye/drag/enter")
        assert drag_on.status_code == 200 and drag_on.json()["handeye_session"]["drag_active"] is True

        for i in range(5):
            cap = client.post(
                "/api/mobile/companion/calib_sample",
                json={"cam_id": "wrist_rgbd", "mode": "eye_in_hand", "label": f"p{i+1}"},
            )
            assert cap.status_code == 200

        # Delete sample #2 via single-sample delete endpoint
        del_res = client.post("/api/calib/handeye/sample/delete", json={"sample_idx": 2, "mode": "eye_in_hand", "cam_id": "wrist_rgbd"})
        assert del_res.status_code == 200 and del_res.json()["removed"] is True
        assert del_res.json()["handeye_session"]["sample_count"] == 4

        drag_off = client.post("/api/calib/handeye/drag/exit")
        assert drag_off.status_code == 200 and drag_off.json()["handeye_session"]["drag_active"] is False

        # Live annotated snapshot endpoint
        snap_jpg = client.get("/snapshot/camera/wrist_rgbd.jpg?overlay=handeye")
        assert snap_jpg.status_code == 200 and snap_jpg.headers["content-type"] == "image/jpeg"

        # Solve & inspect registry
        solve_res = client.post("/api/calib/handeye/solve", json={"mode": "eye_in_hand", "cam_id": "wrist_rgbd"})
        assert solve_res.status_code == 200
        s_body = solve_res.json()
        assert s_body["ok"] is True
        assert s_body["grade"] in ("EXCELLENT", "GOOD", "ACCEPTABLE")
        assert "evaluation" in s_body

        reg_res = client.get("/api/calib/handeye/registry")
        assert reg_res.status_code == 200
        assert "wrist_rgbd" in reg_res.json()["registry"]["by_mode"]["eye_in_hand"]
    finally:
        ctx.stop()


def test_auto_handeye_start_cancel_fk_guard_and_failure_cleanup(tmp_path: Path, monkeypatch) -> None:
    import time
    import yaml
    from scipy.spatial.transform import Rotation
    from rebot_calib_plugins.plugin_entry import (
        _build_pinocchio_model,
        _clamp_safe_q,
        _fk_check_handeye_pose,
        _run_auto_handeye_plugin,
    )
    from rebot_contracts import ExecutionMode, HardwareProfile, SafetyStatus
    from rebot_core import PluginExecutionContext

    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path / "assets"))

    # 1. Pinocchio FK safety check & B601-RS EIH/ETH pose envelope validation
    prof = HardwareProfile.model_validate(
        yaml.safe_load(DEFAULT_PROFILE_PATH.read_text(encoding="utf-8"))
    )
    robot = prof.primary_robot()
    dyn = _build_pinocchio_model(robot)
    min_tcp_z = float(robot.safety_shield.table_z_m) + float(robot.safety_shield.table_clearance_m) + 0.04
    max_radius = max(0.35, float(robot.safety_shield.workspace_max_radius_m) - 0.01)
    min_manip = max(0.002, float(robot.safety_shield.manipulability_threshold))

    # Table-collision pose must be rejected
    assert (
        _fk_check_handeye_pose(
            dyn,
            np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
            min_tcp_z_m=min_tcp_z,
            max_radius_m=max_radius,
            min_manipulability=min_manip,
        )
        is False
    )

    q_eih_anchor = np.array([0.0, 0.72, 0.90, -0.96, 0.0, 0.0], dtype=np.float64)
    eih_offsets = [
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
        [0.24, 0.04, -0.02, -0.04, 0.26, 0.42],
        [-0.24, 0.04, -0.02, -0.04, -0.26, -0.42],
        [0.00, -0.14, 0.10, -0.14, 0.00, 0.55],
        [0.00, 0.16, -0.10, 0.14, 0.00, -0.55],
        [0.28, -0.08, 0.08, -0.10, 0.30, -0.38],
        [-0.28, -0.08, 0.08, -0.10, -0.30, 0.38],
        [0.20, 0.14, -0.08, 0.08, 0.22, 0.60],
        [-0.20, 0.14, -0.08, 0.08, -0.22, -0.60],
        [-0.14, -0.06, 0.06, -0.06, -0.16, 0.25],
    ]
    eih_rots = []
    for off in eih_offsets:
        q = _clamp_safe_q(q_eih_anchor + np.asarray(off, dtype=np.float64))
        assert _fk_check_handeye_pose(
            dyn, q, min_tcp_z_m=min_tcp_z, max_radius_m=max_radius, min_manipulability=min_manip
        )
        pos, r_tcp, _ = dyn.fk_and_jacobian(q)
        assert float(pos[2]) >= 0.12
        assert float(np.hypot(pos[0], pos[1])) <= 0.39
        eih_rots.append(r_tcp)
    rot_span_deg = max(
        float(np.degrees(Rotation.from_matrix(eih_rots[i].T @ eih_rots[j]).magnitude()))
        for i in range(len(eih_rots))
        for j in range(i + 1, len(eih_rots))
    )
    assert rot_span_deg >= 60.0

    # 2. Gateway API: auto_start -> background graph runs cleanly -> cancel -> real HW motor guard -> failure cleanup
    ctx = ReBotGatewayContext(profile_path=DEFAULT_PROFILE_PATH, backend="mock", mock_sensors=True)
    ctx.start()
    try:
        client = TestClient(create_gateway_app(ctx))

        # 2a. Start auto hand-eye via HTTP endpoint
        r_start = client.post(
            "/api/calib/handeye/auto_start",
            json={
                "mode": "eye_in_hand",
                "cam_id": "wrist_rgbd",
                "num_poses": 5,
                "execution_mode": "SIM_RUN",
                "clear_existing": True,
            },
        )
        assert r_start.status_code == 200
        body = r_start.json()
        assert body["ok"] is True
        assert str(body.get("run_id", "")).startswith("run_")

        # Wait briefly for background mock task graph to complete
        deadline = time.monotonic() + 12.0
        final_sess = {}
        while time.monotonic() < deadline:
            st = client.get("/api/state").json()
            final_sess = st["handeye_session"]
            if not final_sess["auto_running"] and final_sess.get("last_result"):
                break
            time.sleep(0.1)
        assert final_sess["auto_running"] is False
        assert final_sess["last_result"] is not None
        assert final_sess["last_result"]["calibrated"] is True
        assert (final_sess.get("auto_progress") or {}).get("status") == "succeeded"

        # 2b. Synchronous 400 guard when real HW motors are not enabled (must keep auto_running == False)
        orig_backend = ctx.bridge.backend_name
        orig_safety_fn = ctx.bridge.get_safety_status
        try:
            ctx.bridge.backend_name = "real"
            ctx.bridge.get_safety_status = lambda: SafetyStatus(
                estop_latched=False,
                m6_fault_latched=False,
                motors_enabled=False,
            )
            r_blocked = client.post(
                "/api/calib/handeye/auto_start",
                json={"mode": "eye_in_hand", "cam_id": "wrist_rgbd", "execution_mode": "REAL_AUTO"},
            )
            assert r_blocked.status_code == 400
            assert "尚未使能" in r_blocked.json()["detail"]
            assert ctx.get_handeye_session()["auto_running"] is False
        finally:
            ctx.bridge.backend_name = orig_backend
            ctx.bridge.get_safety_status = orig_safety_fn

        # 2c. Cancel endpoint cleanly resets auto_running & sets cancelled status
        r_cancel = client.post("/api/calib/handeye/auto_cancel")
        assert r_cancel.status_code == 200
        c_body = r_cancel.json()
        assert c_body["ok"] is True
        assert c_body["handeye_session"]["auto_running"] is False
        assert c_body["handeye_session"]["auto_progress"]["status"] == "cancelled"

        # 2d. Failure path in _run_auto_handeye_plugin (insufficient ArUco in real camera mode) resets auto_running
        orig_mock = ctx.bridge.mock_sensors
        orig_read_cam = ctx.bridge.read_camera
        try:
            ctx.bridge.mock_sensors = False
            ctx.bridge.read_camera = lambda *a, **kw: None
            with ctx._handeye_lock:
                ctx._handeye_session["auto_running"] = True
            plugin_ctx = PluginExecutionContext(
                bridge=ctx.bridge,
                belief=ctx.belief,
                profile=ctx.profile,
                vram=ctx.vram,
                execution_mode=ExecutionMode.SIM_RUN,
            )
            fail_res = _run_auto_handeye_plugin(
                plugin_ctx,
                {"mode": "eye_in_hand", "cam_id": "wrist_rgbd", "num_poses": 4},
            )
            assert fail_res.ok is False
            assert fail_res.error == "insufficient_aruco_detections"
            sess_after_fail = ctx.get_handeye_session()
            assert sess_after_fail["auto_running"] is False
            assert (sess_after_fail.get("auto_progress") or {}).get("status") == "failed"
        finally:
            ctx.bridge.mock_sensors = orig_mock
            ctx.bridge.read_camera = orig_read_cam
    finally:
        ctx.stop()


def test_handeye_gravity_stale_gates_drag_auto_wizard_and_react_graph(tmp_path: Path, monkeypatch) -> None:
    """Strict V13 safety order: gravity_stale blocks drag/auto with HTTP 400, wizard stays accurate, ReAct clears stale graph."""
    from types import SimpleNamespace
    from rebot_agent.react_engine import EmbodiedReActEngine
    from rebot_contracts import ExecutionMode

    monkeypatch.setenv("REBOT_ASSETS_ROOT", str(tmp_path))
    ctx = ReBotGatewayContext(profile_path=DEFAULT_PROFILE_PATH, backend="mock", mock_sensors=True)
    ctx.start()
    try:
        client = TestClient(create_gateway_app(ctx))
        orig_backend = ctx.bridge.backend_name
        orig_safety_fn = ctx.bridge.get_safety_status
        orig_grav_stale = ctx.profile.primary_robot().calibration_status.gravity_stale
        orig_enter = ctx.enter_handeye_drag
        try:
            # 1. RuntimeError from L0/enter_handeye_drag -> HTTP 400 (never 500)
            def _boom() -> dict:
                raise RuntimeError("当前装配重力补偿待复核，仅允许受保护的重力验证")

            ctx.enter_handeye_drag = _boom  # type: ignore[method-assign]
            r_rt = client.post("/api/calib/handeye/drag/enter")
            assert r_rt.status_code == 400
            assert "重力补偿待复核" in r_rt.json()["detail"]
            ctx.enter_handeye_drag = orig_enter  # type: ignore[method-assign]

            # 2. On real backend with gravity_stale=True: drag/enter and REAL_AUTO auto_start -> 400, REAL_DRY_RUN -> 200
            ctx.bridge.backend_name = "real"
            ctx.profile.primary_robot().calibration_status.gravity_stale = True

            def _real_stale_sf():
                sf = orig_safety_fn()
                return sf.model_copy(
                    update={"motors_enabled": True, "estop_latched": False, "m6_fault_latched": False, "gravity_stale": True}
                )

            ctx.bridge.get_safety_status = _real_stale_sf  # type: ignore[method-assign]

            sess = ctx.get_handeye_session()
            assert sess["gravity_stale"] is True
            assert sess["assembly_bound"] is False

            r_drag = client.post("/api/calib/handeye/drag/enter")
            assert r_drag.status_code == 400
            assert "gravity_stale=True" in r_drag.json()["detail"]

            r_auto = client.post(
                "/api/calib/handeye/auto_start",
                json={"mode": "eye_in_hand", "cam_id": "wrist_rgbd", "execution_mode": "REAL_AUTO"},
            )
            assert r_auto.status_code == 400
            assert "gravity_stale=True" in r_auto.json()["detail"]

            r_dry = client.post(
                "/api/calib/handeye/auto_start",
                json={"mode": "eye_in_hand", "cam_id": "wrist_rgbd", "execution_mode": "REAL_DRY_RUN"},
            )
            assert r_dry.status_code == 200

            # 3. Hand-eye wizard with unbound shared calibration must NOT claim "可直接复用，无需重复标定"
            import rebot_calib_plugins as _rcp

            monkeypatch.setattr(
                _rcp,
                "load_shared_handeye",
                lambda mode, cam_id: {
                    "calibrated": True,
                    "grade": "ACCEPTABLE",
                    "residual_pos_rmse_m": 0.00304,
                    "timestamp_utc": "20261215T073632Z",
                },
            )
            w_res = ctx.agent.tool_registry.execute(
                "open_calibration_wizard",
                {"wizard_type": "hand_eye", "stage": "calibrate", "cam_id": "wrist_rgbd", "mode": "eye_in_hand"},
                execution_mode=ExecutionMode.REAL_AUTO,
            )
            assert w_res.ok is True
            det_reply = str(w_res.data.get("deterministic_reply") or "")
            assert "可直接复用" not in det_reply
            assert "未绑定当前装配" in det_reply
            assert "gravity_stale=True" in det_reply
            assert "40 cm" in det_reply
            assert any(f.get("name") == "重力门禁" for f in (w_res.card.fields if w_res.card else []))

            # 4. ReAct clears stale last_graph when a later deterministic wizard card has proposed_graph=None
            import time

            engine = EmbodiedReActEngine(ctx.agent, ctx.agent.tool_registry, max_steps=3)
            orig_llm = ctx.agent.llm_router.chat_with_tools_stream
            try:
                ctx.agent.llm_router.chat_with_tools_stream = lambda **kw: SimpleNamespace(  # type: ignore[method-assign]
                    backend_used="mock",
                    failover_reason="",
                    thinking="",
                    error="",
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            id="tc1",
                            name="open_calibration_wizard",
                            arguments={"wizard_type": "gravity_friction"},
                            raw_arguments="",
                        ),
                        SimpleNamespace(
                            id="tc2",
                            name="open_calibration_wizard",
                            arguments={"wizard_type": "hand_eye"},
                            raw_arguments="",
                        ),
                    ],
                )
                turn = engine.run(
                    "重新规划",
                    turn_id="turn_replan_test",
                    execution_mode=ExecutionMode.REAL_AUTO,
                    t0=time.perf_counter(),
                )
                assert turn.proposed_graph is None
                assert turn.matched_skill == ""
                assert turn.approval_card is not None and turn.approval_card.card_id.startswith("wizard_he_")
            finally:
                ctx.agent.llm_router.chat_with_tools_stream = orig_llm  # type: ignore[method-assign]
        finally:
            ctx.enter_handeye_drag = orig_enter  # type: ignore[method-assign]
            ctx.bridge.backend_name = orig_backend
            ctx.bridge.get_safety_status = orig_safety_fn
            ctx.profile.primary_robot().calibration_status.gravity_stale = orig_grav_stale
    finally:
        ctx.stop()
