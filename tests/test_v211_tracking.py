"""RGB-D replay and viewer tests. No live bridge, controller, or camera."""

from concurrent.futures import ThreadPoolExecutor
import threading
import time
from types import SimpleNamespace as NS
from uuid import uuid4

import cv2
import numpy as np
import pytest

from rebot_contracts import JointState, get_hub_root, load_profile
from rebot_contracts.shm import ShmCameraRingBuffer
from rebot_core import BeliefStore, EskfTrackerSession
from rebot_core.dynamic_cbf.perception.se3_ekf import SE3EKF
from rebot_core.dynamic_cbf.perception.trackers import (
    FoundationPoseClientTracker,
    TrackResult,
    YoloEICPTracker,
)
from rebot_core.dynamic_scene import DynamicScene, DynamicSettings, frame_geometry
from rebot_core.tracking_hud import TrackingHud
from rebot_gateway.video_renderer import MultiStreamVideoRenderer
from test_v21_upgrade import camera


def exposure(seq, ms=0, shift=0):
    rgb, depth, meta = camera(seq)
    meta.monotonic_ns = 10_000_000_000 + ms * 1_000_000
    return np.roll(rgb, shift, axis=1), depth, meta


def sample_for(frm):
    rgb, _, meta = frm
    K, T = frame_geometry(meta)
    ts = meta.monotonic_ns * 1e-9
    pose = np.eye(4)
    pose[:3, 3] = [0.30, 0, 0.05]
    ekf = SE3EKF()
    ekf.initialize(pose, ts - 0.5)
    for n in range(1, 11):
        ekf.update(pose, timestamp=ts - 0.5 + n * 0.05)
    mask = np.zeros(rgb.shape[:2], np.uint8)
    mask[165:315, 349:499] = 255
    res = TrackResult(True, mask_u8=mask, label="toy")
    return dict(
        track=1,
        ts=ts,
        seq=meta.seq,
        ekf=ekf,
        measured=True,
        mask=mask,
        res=res,
        gray=cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
        K=K,
        T=T,
        extents=np.array([0.06, 0.04, 0.05]),
        source="testing",
        label="toy",
        conf=0.9,
        hits=1,
        count=1,
        phase="",
        ee_z=0.3,
        dq=0,
        clearance=0.08,
        grasp_status="",
        dynamic=False,
        obstacles=np.empty((0, 3)),
        boxes=[],
    )


def test_short_misses_reproject_and_expire(monkeypatch):
    from rebot_core import tracking_hud

    seen = {}
    original = tracking_hud.render_preview_frame

    def capture(*args, **kw):
        seen.clear()
        seen.update(kw)
        return original(*args, **kw)

    monkeypatch.setattr(tracking_hud, "render_preview_frame", capture)
    hud = TrackingHud(DynamicSettings(display_mode="simple", layers=["pose", "masks"]))
    frm = exposure(1)
    sample = sample_for(frm)
    assert hud.render(frm, sample, None, 30)["tracking_state"] == "locked"
    assert seen["obb_extents_m"] is not None
    for ms in (100, 180, 299, 300):
        moved = exposure(ms, ms, 10)
        out = hud.render(moved, sample, None, 10, error="推理延迟")
        assert out["tracking_state"] == "predicting"
        assert out["target_box"][0] == pytest.approx(359, abs=1)
        assert "mask_u8" in seen and "T_tgt_base" in seen
        assert out["display_target"]["coasting"]
    assert sample["ekf"].last_update_time == pytest.approx(10.0)
    for ms in (301, 400, 801, 1500):
        out = hud.render(exposure(ms, ms), sample, None, 30)
        if ms == 301:
            assert out["tracking_state"] == "reacquiring"
        if ms > 800:
            assert out["tracking_state"] == "lost"
        assert out["target_box"] is None and out["display_target"] is None
        assert not {"mask_u8", "T_tgt_base", "obb_extents_m"}.intersection(seen)


def test_geometry_compensation_dimensions_and_feedback(monkeypatch):
    from rebot_core import tracking_hud

    seen = {}

    def capture(img, *args, **kw):
        seen.update(kw)
        return img

    monkeypatch.setattr(tracking_hud, "render_preview_frame", capture)
    hud = TrackingHud(DynamicSettings())
    frm = exposure(1)
    sample = sample_for(frm)
    sample["extents"] = None
    hud.render(frm, sample, None, 30)
    assert seen["obb_extents_m"] is None and "T_tgt_base" in seen
    moved = exposure(2, 120)
    moved[0].fill(0)  # no flow or depth, compensate at new camera pose
    moved[1].fill(0)
    moved[2].t_cam2base_flat16 = list(moved[2].t_cam2base_flat16)
    moved[2].t_cam2base_flat16[3] += 0.02
    seen.clear()
    out = hud.render(moved, sample, None, 30)
    assert out["target_box"][0] == pytest.approx(349 - moved[2].fx * 0.02 / 0.4, abs=1)
    assert "mask_u8" not in seen
    out = hud.render(moved, sample, None, 30, blocked="反馈异常")
    assert out["loss_reason"] == "反馈异常" and out["display_target"] is None


def test_same_label_does_not_steal_lock():
    rgb, z, meta = exposure(1)
    K, T = frame_geometry(meta)
    detections = []
    near = sample_for((rgb, z, meta))["mask"]
    far = np.roll(near, 220, axis=1)
    icp = NS(
        stride=4,
        depth_min_m=0.1,
        depth_max_m=0.9,
        workspace_min_m=None,
        track=lambda *a, **kw: TrackResult(True, source="icp"),
        reset=lambda: None,
    )
    tracker = YoloEICPTracker(K, ["toy"], icp, conf=0.25, detector_fn=lambda _: detections)

    def run(prior=None):
        return tracker.track(rgb, (z * 1000).astype(np.uint16), T, prior)

    detections.append(("toy", 0.19, near))
    assert not run().success
    detections[:] = [("toy", 0.60, near)]
    assert run().success
    prior = np.eye(4)
    prior[:3, 3] = [0.3, 0, 0.05]
    detections[:] = [("toy", 0.96, far), ("toy", 0.18, near)]
    assert run(prior).mask_u8 is near
    detections.pop()
    assert not run(prior).success
    detections[:] = [("toy", 0.6, near), ("toy", 0.61, np.roll(near, 2, axis=1))]
    assert not run(prior).success
    tracker.reset()
    tracker._reacquire = ("toy", prior[:3, 3])
    detections[:] = [("toy", 0.97, far)]
    assert not run().success


def test_fp_semantic_frames_and_timeout():
    rgb, z, meta = exposure(1)
    K, T = frame_geometry(meta)
    pose = np.eye(4)
    pose[2, 3] = 0.40
    masks = []
    routes = []

    def detect(*a, **kw):
        mask = np.roll(sample_for((rgb, z, meta))["mask"], len(masks), axis=1)
        masks.append(mask)
        return TrackResult(True, T_obj2base=T @ pose, mask_u8=mask, label="toy")

    def transport(route, body):
        routes.append(route)
        if len(routes) == 3:
            raise TimeoutError("server timeout")
        return dict(ok=True, T_obj2cam=pose.tolist())

    fp = FoundationPoseClientTracker(K, mask_detector=NS(track=detect), transport_fn=transport, yoloe_verify_interval=1)
    for i in range(3):
        result = fp.track(rgb, (z * 1000).astype(np.uint16), T)
        assert result.mask_u8 is masks[i]
        assert result.success == (i < 2)
    assert "timeout" in result.failure_reason
    assert routes == ["register", "track_one", "track_one"]


def test_random_dropouts_and_recovery():
    hud = TrackingHud(DynamicSettings(layers=["pose", "masks"]))
    rng = np.random.default_rng(123)
    last = None
    for i in range(45):
        f = exposure(i, 33 * i)
        s = sample_for(f)
        if i and rng.random() < 0.35:
            s.update(measured=False, mask=None, res=TrackResult(False), ekf=None)
        else:
            last = s["ts"]
        result = hud.render(f, s, None, 30.0)
        assert result["tracking_state"] == ("locked" if s["measured"] else "predicting")
        assert result["last_measured_ts"] == last
        assert result["target_box"] is not None


def test_latest_only_slow_model_shared_stream(monkeypatch):
    profile = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    ring = ShmCameraRingBuffer("wrist_rgbd", create=True, prefix="v211_" + uuid4().hex)
    bridge = NS(
        backend_name="mock",
        mock_sensors=True,
        profile=profile,
        read_camera=lambda *a, **kw: ring.read_latest(**kw),
        read_joint_state=JointState,
        read_tactile=lambda: None,
    )
    belief = BeliefStore(robot_id=profile.primary_robot().robot_id)
    session = EskfTrackerSession(bridge=bridge, profile=profile, registry=None, vram=None, belief=belief)
    renderer = MultiStreamVideoRenderer(bridge, belief)
    renderer.set_eskf_overlay_getter(session.get_overlay_snapshot)
    started, release = threading.Event(), threading.Event()
    original = DynamicScene.update
    calls = []

    def slow(self, frm, *args, **kw):
        calls.append(frm[2].seq)
        if len(calls) == 1:
            started.set()
            release.wait(4)
        return original(self, frm, *args, **kw)

    encodes = []
    encode = renderer._encode_jpeg

    def counted(bgr, **kw):
        encodes.append(1)
        return encode(bgr, **kw)

    monkeypatch.setattr(renderer, "_encode_jpeg", counted)
    monkeypatch.setattr(DynamicScene, "update", slow)

    def wait_for(predicate):
        until = time.monotonic() + 2.0
        while time.monotonic() < until:
            if predicate():
                return
            time.sleep(0.003)
        pytest.fail(str(session.status_dict()))

    def write(i):
        frame = camera(i)
        ring.write(*frame)
        wait_for(lambda: session.status_dict()["frame_seq"] == i)

    try:
        ring.write(*camera(1))
        session.start(dict(backend="aruco"))
        assert started.wait(3)
        gen = session._generation
        session.configure_display("debug", ["pose", "masks", "depth"])
        assert session._generation == gen
        for i in range(2, 11):
            write(i)
            time.sleep(0.035)
        assert calls == [1]
        with ThreadPoolExecutor(6) as pool:
            results = list(
                pool.map(
                    lambda i: renderer.get_camera_jpeg("wrist_rgbd") if i % 2 else renderer.get_jpeg("rgb"),
                    range(6),
                )
            )
        assert len(encodes) == 1 and len(set(results)) == 1
        stats = renderer.tracking_stats("wrist_rgbd")
        assert stats["jpeg_latency_ms"] >= stats["encode_ms"] >= 0
        assert renderer.tracking_stats("front_rgb")["jpeg_fps"] == 0
        assert cv2.imdecode(np.frombuffer(results[0], np.uint8), cv2.IMREAD_COLOR).shape == (480, 848, 3)
        release.set()
        wait_for(lambda: len(calls) >= 2)
        assert calls[1] == 10
        for seq in range(11, 24):
            write(seq)
            if session.status_dict()["tracking_state"] == "locked":
                break
            time.sleep(0.032)
        assert session.status_dict()["tracking_state"] == "locked"
        wait_for(lambda: "相机" in session.status_dict()["last_error"])
        assert session.get_overlay_snapshot().get("display_target") is None
        assert not session.status_dict()["tracks"]
    finally:
        release.set()
        session.stop()
        ring.unlink()
        ring.close()
    assert session.get_overlay_snapshot() is None


def test_mjpeg_routes_share_frame_and_never_send_duplicates(tmp_path, monkeypatch):
    import asyncio
    from fastapi.testclient import TestClient
    from rebot_gateway import ReBotGatewayContext, create_gateway_app

    ctx = ReBotGatewayContext(
        get_hub_root() / "configs/profiles/b601_rs_workstation.yaml",
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix="video_" + uuid4().hex[:8],
        socket_path=tmp_path / "rt.sock",
        persist_profile_changes=False,
    )
    app = create_gateway_app(ctx)
    frames = [camera(i) for i in (1, 2)]
    current = 0

    def overlay(cam_id):
        img, _, meta = frames[current]
        return dict(seq=meta.seq, ts_mono=meta.monotonic_ns * 1e-9, rendered_bgr=img)

    calls = []

    def encode(*args, **kw):
        calls.append(current)
        return b"jpg" + str(current).encode()

    ctx.video.set_eskf_overlay_getter(overlay)
    monkeypatch.setattr(ctx.video, "_encode_jpeg", encode)

    async def disconnected():
        return False

    async def check_streams():
        nonlocal current
        request = NS(is_disconnected=disconnected)
        routes = {r.path: r.endpoint for r in app.routes if r.path.startswith("/stream/")}
        monitor = await routes["/stream/{name}"]("rgb", request)
        card = await routes["/stream/camera/{cam_id}"]("wrist_rgbd", request, None)
        clients = [monitor.body_iterator, card.body_iterator]
        for index in (0, 1):
            pending = [asyncio.create_task(anext(it)) for it in clients]
            if index:
                await asyncio.sleep(0.02)
                assert not any(task.done() for task in pending)
                current = index
            packets = await asyncio.wait_for(asyncio.gather(*pending), 1)
            assert packets[0] == packets[1] and packets[0].endswith(f"jpg{index}\r\n".encode())
        assert calls == [0, 1]
        for it in clients:
            await it.aclose()

    try:
        asyncio.run(check_streams())
        with TestClient(app) as api:
            initial = api.get("/api/tracking/eskf/status").json()["eskf_tracking"]
            assert initial["display_mode"] == "simple" and not initial["running"]
            assert (
                api.post("/api/tracking/eskf/display", json=dict(display_mode="raw", layers=[])).status_code
                == 422
            )
            updated = api.post(
                "/api/tracking/eskf/display", json=dict(display_mode="debug", layers=["pose"])
            ).json()["eskf_tracking"]
            assert updated["layers"] == ["pose"] and not updated["running"]
            assert {
                "tracking_state",
                "last_measured_ts",
                "tracking_fps",
                "output_fps",
                "camera_fps",
            } <= updated.keys()
    finally:
        ctx.stop()


def test_2d_survives_missing_roi_depth_and_icp_exceptions(monkeypatch):
    rgb, z, meta = exposure(1)
    K, T = frame_geometry(meta)
    near = sample_for((rgb, z, meta))["mask"]

    def fail(*a, **kw):
        raise RuntimeError("ICP injection")

    icp = NS(stride=4, depth_min_m=0.1, depth_max_m=0.9, workspace_min_m=None, track=fail)
    yolo = YoloEICPTracker(K, ["toy"], icp, conf=0.25, detector_fn=lambda bgr: [("toy", 0.55, near)])
    for depth in (np.zeros_like(z), z):
        res = yolo.track(rgb, (depth * 1000).astype(np.uint16), T)
        assert not res.success and res.mask_u8 is near
        assert res.T_obj2base is None and res.failure_reason
    from rebot_core import tracking_hud

    layers = {}

    def record(img, *args, **kw):
        layers.clear()
        layers.update(kw)
        return img

    monkeypatch.setattr(tracking_hud, "render_preview_frame", record)
    hud = TrackingHud(DynamicSettings())
    s = sample_for((rgb, z, meta))
    s.update(res=res, measured=False, ekf=None)
    first = hud.render((rgb, z, meta), s, None, 30)
    assert not first["display_target"] and "mask_u8" in layers
    missed = dict(s, seq=2, ts=10.1, res=TrackResult(False), mask=None)
    hud.render(exposure(3, 150, 8), missed, None, 30)
    assert "T_tgt_base" not in layers and layers["all_detections"][0][2][0] == pytest.approx(357, abs=1)
    hud.render(exposure(4, 301), missed, None, 30)
    assert not layers.get("all_detections") and "mask_u8" not in layers


def test_moving_rgbd_real_icp_with_detector_dropouts(monkeypatch):
    """Deterministic masks, real Open3D and SE(3) updates, simulated camera geometry."""
    from rebot_perception_plugins import yoloe_detector

    profile = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    cfg = DynamicSettings(backend="yoloe_icp", target="toy", display_mode="simple", layers=["pose", "masks"])
    hud = TrackingHud(cfg)
    scene = DynamicScene(profile, cfg, exposure(1)[2], "http://localhost:5055")
    thresholds = []

    def detect(bgr, classes, threshold, **kw):
        thresholds.append(threshold)
        if 6 <= i <= 9:
            return []
        return [dict(label="toy", mask=mask, confidence=0.8)]

    monkeypatch.setattr(yoloe_detector, "get_yoloe_detector", lambda: NS(predict=detect))
    centers = []
    try:
        for i in range(16):
            rgb, z, meta = exposure(i + 1, i * 33)
            rgb.fill(245)
            z.fill(0.45)
            mask = np.zeros(z.shape, bool)
            mask[190:290, 370 + i : 470 + i] = True
            yy, xx = np.nonzero(mask)
            rgb[mask] = [170, 15, 70]
            z[mask] = 0.39 + 0.02 * ((xx - 420 - i) ** 2 + (yy - 240) ** 2) / 5000
            frm = (rgb, z, meta)
            tracks, rich, sample = scene.update(frm, JointState(), None, 30, defer_hud=True)
            ov = hud.render(frm, sample, None, 30)
            if 6 <= i <= 9:
                assert not scene.last["measured"] and ov["tracking_state"] == "predicting"
                assert rich[0]["coasting"] and tracks[0].confidence == 0
            else:
                assert ov["tracking_state"] == "locked", ov["loss_reason"]
                assert ov["target_box"][0] == 370 + i
            assert hud.size is not None and ov["target_box"] is not None
            centers.append(ov["display_target"]["position_m"][0])
        assert centers[-1] > centers[0] + 0.002
        assert thresholds[0] == 0.25 and thresholds[1] == 0.18
    finally:
        scene.close()


def test_hud_rejects_a_single_axis_flip_without_changing_measurement():
    hud = TrackingHud(DynamicSettings())
    a = sample_for(exposure(1))
    hud.render(exposure(1), a, None, 30)
    frame = exposure(2, 33)
    flipped = sample_for(frame)
    pose = flipped["ekf"].get_state().T
    pose[:3, :3] = np.diag([-1.0, -1.0, 1.0])
    flipped["ekf"].initialize(pose, flipped["ts"])
    status = hud.render(frame, flipped, None, 30)
    assert abs(status["display_target"]["rpy_deg"][2]) < 12
    assert flipped["ekf"].get_state().R[0, 0] == pytest.approx(-1.0)


def test_one_minute_display_with_intermittent_inference():
    """30 FPS display, inference every fourth frame with one extra miss every 2 s."""
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        hud = TrackingHud(DynamicSettings(display_mode="simple", layers=["pose", "masks"]))
        states = set()
        for n in range(1800):
            frame = exposure(n + 1, round(1000 * n / 30))
            if n == 0 or (n % 4 == 0 and n % 60 != 0):
                sample = sample_for(frame)
            out = hud.render(frame, sample, None, 30)
            states.add(out["tracking_state"])
            assert out["pose_jump_mm"] < 1
        assert states == {"locked", "predicting"}
        assert out["box_visibility_pct"] >= 99
        assert out["relock_count"] == 0
        assert hud.render(exposure(2000, 62000), sample, None, 30)["tracking_state"] == "lost"
    finally:
        cv2.setNumThreads(threads)
