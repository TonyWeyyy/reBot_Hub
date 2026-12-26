"""Regression tests for v2.15 FoundationPose 6D overhaul & Visual Grasp advanced params redesign."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HUB_ROOT = Path(__file__).resolve().parents[1]


def _make_meta(T_cam2base: np.ndarray, *, width: int = 320, height: int = 240, fx: float = 300.0):
    return SimpleNamespace(
        fx=fx,
        fy=fx,
        cx=width * 0.5,
        cy=height * 0.5,
        width=width,
        height=height,
        t_cam2base_flat16=T_cam2base.reshape(16).tolist(),
        seq=1,
        monotonic_ns=time.monotonic_ns(),
    )


def _synth_box_view(
    box_center_base: np.ndarray,
    box_size_m: tuple[float, float, float],
    T_cam2base: np.ndarray,
    *,
    width: int = 320,
    height: int = 240,
    fx: float = 300.0,
):
    """Synthesize RGB + metric depth + exact foreground mask for a box placed on a z=0 table."""
    K = np.array([[fx, 0.0, width * 0.5], [0.0, fx, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    rgb = np.full((height, width, 3), 180, dtype=np.uint8)
    depth = np.full((height, width), 0.60, dtype=np.float32)
    mask = np.zeros((height, width), dtype=np.uint8)

    # Create dense surface points of the box in base frame
    hx, hy, hz = [0.5 * s for s in box_size_m]
    lin = np.linspace(-1.0, 1.0, 15)
    faces = []
    for a in lin:
        for b in lin:
            faces.append([a * hx, b * hy, hz])
            faces.append([a * hx, b * hy, -hz])
            faces.append([hx, a * hy, b * hz])
            faces.append([-hx, a * hy, b * hz])
            faces.append([a * hx, hy, b * hz])
            faces.append([a * hx, -hy, b * hz])
    pts_base = np.asarray(faces, dtype=np.float64) + box_center_base.reshape(1, 3)
    pts_cam = (pts_base - T_cam2base[:3, 3]) @ T_cam2base[:3, :3]
    valid = pts_cam[:, 2] > 0.08
    pts_cam = pts_cam[valid]
    us = np.rint(K[0, 0] * pts_cam[:, 0] / pts_cam[:, 2] + K[0, 2]).astype(np.int32)
    vs = np.rint(K[1, 1] * pts_cam[:, 1] / pts_cam[:, 2] + K[1, 2]).astype(np.int32)
    for u, v, z in zip(us, vs, pts_cam[:, 2]):
        if 0 <= u < width and 0 <= v < height:
            if z < depth[v, u]:
                depth[v, u] = float(z)
                rgb[v, u] = (220, 80, 60)
                mask[v, u] = 255
    return rgb, depth, mask, _make_meta(T_cam2base, width=width, height=height, fx=fx)


def test_mesh_scanner_capture_gates_delete_and_fast_build(tmp_path: Path):
    from rebot_core.object_mesh_scanner import ObjectMeshScanner

    scanner = ObjectMeshScanner(output_dir=tmp_path)
    box_center = np.array([0.35, 0.0, 0.04], dtype=np.float64)
    # Camera above and slightly behind looking down
    T1 = np.array(
        [
            [0.0, 1.0, 0.0, 0.35],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.38],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rgb1, d1, m1, meta1 = _synth_box_view(box_center, (0.06, 0.06, 0.08), T1)
    r1 = scanner.capture_frame(rgb1, d1, meta1, target_label="box", mask_u8=m1, table_z_m=0.0)
    assert r1["ok"] is True
    assert r1["captured_views"] == 1
    assert r1["view_id"] == 1
    assert r1["thumb_jpeg_b64"]
    assert max(r1["extents_cm"]) <= 30.0

    # View 2 shifted slightly (valid, consistent center)
    T2 = T1.copy()
    T2[:3, 3] = [0.38, 0.04, 0.38]
    rgb2, d2, m2, meta2 = _synth_box_view(box_center, (0.06, 0.06, 0.08), T2)
    r2 = scanner.capture_frame(rgb2, d2, meta2, target_label="box", mask_u8=m2, table_z_m=0.0)
    assert r2["ok"] is True
    assert r2["captured_views"] == 2
    assert r2["view_id"] == 2

    # Drifted view (>10 cm away from anchor center) must be rejected immediately
    bad_center = np.array([0.35, 0.22, 0.04], dtype=np.float64)
    T_bad = T1.copy()
    T_bad[:3, 3] = [0.35, 0.22, 0.38]
    rgb_b, d_b, m_b, meta_b = _synth_box_view(bad_center, (0.06, 0.06, 0.08), T_bad)
    with pytest.raises(ValueError, match="偏离首帧"):
        scanner.capture_frame(rgb_b, d_b, meta_b, target_label="box", mask_u8=m_b, table_z_m=0.0)

    # Oversized mask (>45% frame area) must be rejected immediately
    m_big = np.full_like(m1, 255)
    with pytest.raises(ValueError, match="分割掩码面积过大"):
        scanner.capture_frame(rgb1, d1, meta1, target_label="box", mask_u8=m_big, table_z_m=0.0)

    # Oversized 3D view (>30 cm extent) must be rejected immediately in capture_frame
    rgb_o, d_o, m_o, meta_o = _synth_box_view(box_center, (0.38, 0.12, 0.08), T1)
    # Monkeypatch extractor momentarily to return an unclipped 36 cm tabletop-merged cloud
    import rebot_core.object_mesh_scanner as oms
    orig_extract = oms._extract_object_cloud_base
    wide_pts = np.column_stack(
        [
            np.linspace(-0.19, 0.19, 120) + box_center[0],
            np.zeros(120) + box_center[1],
            np.full(120, 0.04),
        ]
    )
    wide_cols = np.full_like(wide_pts, 0.5)
    oms._extract_object_cloud_base = lambda *a, **kw: (wide_pts, wide_cols)
    try:
        with pytest.raises(ValueError, match="异常偏大"):
            scanner.capture_frame(rgb_o, d_o, meta_o, target_label="box", mask_u8=m_o, table_z_m=0.0)
    finally:
        oms._extract_object_cloud_base = orig_extract

    # Build must finish fast (<2.5s) and include preview_jpeg_b64
    t0 = time.perf_counter()
    built = scanner.build_mesh("fast_box", mode="multiview", table_z_m=0.0)
    elapsed_s = time.perf_counter() - t0
    assert built["ok"] is True
    assert elapsed_s < 2.5
    assert built["preview_jpeg_b64"]
    assert Path(built["obj_path"]).is_file()

    # Delete a single view cleanly
    del_res = scanner.delete_view(r2["view_id"])
    assert del_res["removed"] == 1
    assert del_res["status"]["captured_views"] == 1


def test_mesh_scanner_primitive_and_import_mm_scaling(tmp_path: Path):
    import open3d as o3d
    from rebot_core.object_mesh_scanner import ObjectMeshScanner

    scanner = ObjectMeshScanner(output_dir=tmp_path)

    # Parametric primitives
    b = scanner.build_primitive("demo_box", shape="box", length_cm=6.0, width_cm=5.0, height_cm=8.0)
    assert b["ok"] is True
    assert b["preview_jpeg_b64"]
    assert abs(b["extents_cm"][0] - 6.0) < 0.2
    assert abs(b["extents_cm"][2] - 8.0) < 0.2

    c = scanner.build_primitive("demo_cyl", shape="cylinder", diameter_cm=6.0, height_cm=10.0)
    assert c["ok"] is True and c["shape"] == "cylinder"

    s = scanner.build_primitive("demo_sph", shape="sphere", diameter_cm=7.0)
    assert s["ok"] is True and s["shape"] == "sphere"

    # Import millimeter STL (60 x 40 x 80 mm -> auto-detected as mm -> 6 x 4 x 8 cm)
    mm_mesh = o3d.geometry.TriangleMesh.create_box(width=60.0, height=40.0, depth=80.0)
    mm_mesh.compute_vertex_normals()
    stl_path = tmp_path / "src_mm_part.stl"
    o3d.io.write_triangle_mesh(str(stl_path), mm_mesh)

    imp = scanner.import_mesh(
        "imported_part",
        "src_mm_part.stl",
        file_bytes=stl_path.read_bytes(),
        unit="auto",
    )
    assert imp["ok"] is True
    assert imp["detected_unit"] == "mm"
    assert imp["preview_jpeg_b64"]
    assert abs(imp["extents_cm"][0] - 6.0) < 0.2
    assert abs(imp["extents_cm"][1] - 4.0) < 0.2
    assert abs(imp["extents_cm"][2] - 8.0) < 0.2


def test_foundationpose_client_logs_to_file_not_devnull(tmp_path: Path, monkeypatch):
    from rebot_core import foundationpose_client as fpc

    fake_log_dir = tmp_path / "session_log"
    fake_log_dir.mkdir()
    monkeypatch.setattr(
        "rebot_contracts.hub_logging.get_active_log_session_dir",
        lambda: fake_log_dir,
    )
    captured: dict = {}

    class DummyProc:
        def poll(self):
            return 0  # exited immediately

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, stdout=None, stderr=None, text=None):
        captured["stdout"] = stdout
        captured["stderr"] = stderr
        if stdout is not None and hasattr(stdout, "write"):
            stdout.write("simulated crash line\n")
            stdout.flush()
        return DummyProc()

    monkeypatch.setattr(fpc.subprocess, "Popen", fake_popen)
    client = fpc.FoundationPoseClient(base_url="http://127.0.0.1:59999")
    res = client.start_server(wait_s=1.0)
    assert res["ok"] is False
    assert captured["stdout"] is not fpc.subprocess.DEVNULL
    assert "simulated crash line" in res["error"]
    assert (fake_log_dir / "foundationpose.log").is_file()


def test_foundationpose_server_depth_consistency_and_drift():
    server_path = HUB_ROOT / "workers" / "foundationpose" / "scripts" / "foundationpose_server.py"
    spec = importlib.util.spec_from_file_location("fp_server_mod", server_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["fp_server_mod"] = mod
    spec.loader.exec_module(mod)

    eng = mod.FoundationPoseEngine(fp_root=HUB_ROOT, mesh_paths={}, mock_mode=True)
    # Build a synthetic front surface patch at z=0.40m in camera frame
    pts = np.array(
        [[x, y, -0.02] for x in np.linspace(-0.03, 0.03, 8) for y in np.linspace(-0.03, 0.03, 8)],
        dtype=np.float64,
    )
    K = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pose_raw = np.eye(4, dtype=np.float64)
    pose_raw[2, 3] = 0.42  # front patch lands at z=0.40m
    depth_match = np.full((240, 320), 0.40, dtype=np.float32)
    conf_ok, inlier_ok, cnt_ok = eng._compute_depth_consistency(pts, pose_raw, K, depth_match)
    assert cnt_ok >= 20
    assert inlier_ok > 0.9
    assert conf_ok > 0.85

    depth_bad = np.full((240, 320), 0.90, dtype=np.float32)
    conf_bad, inlier_bad, cnt_bad = eng._compute_depth_consistency(pts, pose_raw, K, depth_bad)
    assert cnt_bad >= 20
    assert inlier_bad < 0.05
    assert conf_bad < 0.30


def test_fp_client_tracker_skips_mask_detector_and_accepts_2d_mask_on_register():
    from rebot_core.dynamic_cbf.perception.trackers import (
        FoundationPoseClientTracker,
        TrackResult,
    )

    calls = {"det": 0, "routes": []}

    class DummyDet:
        def __init__(self):
            self._container_class_set = set()

        def track(self, color_bgr, depth_mm, T_cam2base, T_prior_obj2base=None):
            calls["det"] += 1
            m = np.zeros(depth_mm.shape[:2], dtype=np.uint8)
            m[80:140, 120:180] = 255
            # Simulate ICP failure while returning a clean 2D mask
            return TrackResult(success=False, mask_u8=m, label="cup", source="yoloe_icp")

        def reset(self):
            pass

    def fake_transport(route, payload):
        calls["routes"].append(route)
        T = np.eye(4, dtype=np.float64)
        T[2, 3] = 0.40
        return {
            "ok": True,
            "T_obj2cam": T.tolist(),
            "confidence": 0.82,
            "extents": [0.06, 0.06, 0.08],
        }

    K = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    tr = FoundationPoseClientTracker(
        K=K,
        yoloe_verify_interval=8,
        mask_detector=DummyDet(),
        transport_fn=fake_transport,
    )
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    depth_mm = np.full((240, 320), 400, dtype=np.uint16)
    T_c2b = np.eye(4, dtype=np.float64)

    # Frame 1: /register succeeds using the 2D mask even though ICP failed
    r1 = tr.track(rgb, depth_mm, T_c2b)
    assert r1.success is True
    assert r1.was_register is True
    assert calls["det"] == 1
    assert calls["routes"] == ["register"]

    # Frames 2..4: steady-state /track_one must NOT invoke DummyDet
    for _ in range(3):
        ri = tr.track(rgb, depth_mm, T_c2b)
        assert ri.success is True
        assert ri.was_register is False
    assert calls["det"] == 1
    assert calls["routes"] == ["register", "track_one", "track_one", "track_one"]

    # force_reregister triggers /register on next frame
    tr.force_reregister()
    r5 = tr.track(rgb, depth_mm, T_c2b)
    assert r5.success is True and r5.was_register is True
    assert calls["routes"][-1] == "register"


def test_vg_config_reset_advanced_and_thin_clearance(tmp_path: Path):
    from rebot_core.vision_grasp_config import VisionGraspConfigStore

    store = VisionGraspConfigStore(config_path=tmp_path / "vg.json")
    store.update(
        {
            "workspace_max_radius_m": 0.36,
            "grasp_xyz_offset_m": [0.012, -0.008, 0.005],
            "place_xyz_offset_m": [0.015, 0.010, 0.004],
            "grasp_depth_bias_m": 0.009,
            "table_clearance_m": 0.003,
            "cbf_enabled": False,
        }
    )
    snap = store.snapshot()
    assert snap["workspace_max_radius_m"] == 0.36
    assert snap["grasp_xyz_offset_m"] == [0.012, -0.008, 0.005]
    assert snap["place_xyz_offset_m"] == [0.015, 0.01, 0.004]
    assert snap["table_clearance_m"] == 0.003
    assert snap["cbf_enabled"] is False

    reset_snap = store.update({"reset_advanced": True})
    assert reset_snap["workspace_max_radius_m"] == 0.42
    assert reset_snap["grasp_xyz_offset_m"] == [0.0, 0.0, 0.0]
    assert reset_snap["place_xyz_offset_m"] == [0.0, 0.0, 0.0]
    assert reset_snap["grasp_depth_bias_m"] == 0.0
    assert reset_snap["table_clearance_m"] == 0.010
    assert reset_snap["cbf_enabled"] is True


def test_place_xyz_offset_and_table_clearance_applied_in_place_and_rehearsal(tmp_path: Path):
    from rebot_contracts import ControlMode, ExecutionMode, GraspCandidate
    from rebot_contracts.profile import load_profile
    from rebot_core import BeliefStore, PluginExecutionContext
    from rebot_core.vision_grasp_config import VisionGraspConfigStore
    from rebot_grasp_plugins.tactile_pick_place import execute_container_place
    from rebot_grasp_plugins.twin_rehearsal import build_twin_grasp_rehearsal

    profile = load_profile(HUB_ROOT / "configs/profiles/b601_rs_workstation.yaml")
    belief = BeliefStore()
    store = VisionGraspConfigStore(config_path=tmp_path / "vg.json")
    store.update(
        {
            "action_mode": "pick_and_place",
            "place_xyz_offset_m": [0.02, -0.01, 0.015],
            "table_clearance_m": 0.003,
        }
    )

    st = SimpleNamespace(
        q_act_rad=[0.0, 0.7, 1.1, -1.0, 0.0, 0.0],
        gripper_deg=110.0,
        tcp_quat_wxyz=[0.0, 0.0, 1.0, 0.0],
        tcp_pos_m=[0.30, 0.0, 0.15],
        active_mode=0,
        m6_fault_latched=False,
        estop_latched=False,
    )
    bridge = SimpleNamespace(
        mock_sensors=True,
        backend_name="sim",
        read_joint_state=lambda: st,
    )
    ctx = PluginExecutionContext(
        bridge=bridge,
        belief=belief,
        profile=profile,
        vram=None,
        execution_mode=ExecutionMode.REAL_DRY_RUN,
        vision_config_store=store,
    )

    # Dry-run place verifies offset is applied to reported place_pos_m
    res = execute_container_place(ctx, {"place_pos_m": [0.25, -0.10, 0.06], "return_to_observe": False})
    assert res.ok is True, res.summary
    assert np.allclose(res.data["place_pos_m"], [0.27, -0.11, 0.075], atol=1e-4)

    # Twin rehearsal verifies identical place_xyz_offset_m is applied
    cand = GraspCandidate(
        grasp_id="g_test",
        planner_layer="obb",
        pregrasp_pos_m=(0.3604, 0.0045, 0.1509),
        grasp_pos_m=(0.4039, 0.0073, 0.0839),
        retreat_pos_m=(0.4039, 0.0073, 0.1839),
        quat_wxyz=(0.60363, 0.63852, 0.34216, -0.33294),
        width_m=0.04,
        depth_m=0.02,
        score=0.95,
        recommended_force_tier="L4_standard",
    )
    belief.update_grasps([cand], cand, target_obj_id=1, target_label="box")
    reh = build_twin_grasp_rehearsal(
        ctx,
        {
            "action_mode": "pick_and_place",
            "place_pos_m": [0.25, -0.10, 0.06],
            "return_to_observe": False,
        },
    )
    assert reh["ok"] is True, reh
    plan = reh["rehearsal"]
    assert np.allclose(plan["place_pos_m"], [0.27, -0.11, 0.075], atol=1e-4)
