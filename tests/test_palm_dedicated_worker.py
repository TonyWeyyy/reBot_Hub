"""Tests for zero-compromise dedicated palm-tracking worker, exclusive camera handover,
native Orbbec driver fidelity, and gateway throttling cooperation.
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from rebot_contracts import (
    CameraConfig,
    ControlMode,
    get_hub_root,
    load_profile,
)
from rebot_core import BeliefStore, HubRuntimeBridge
from rebot_gateway import ReBotGatewayContext, create_gateway_app
from rebot_sensor_daemon import ReBotSensorDaemon
from rebot_teleop_plugins.v14_core import native_orbbec_camera as noc_mod
from rebot_teleop_plugins.v14_core.native_orbbec_camera import NativeOrbbecPalmCamera


def _profile_path() -> Path:
    return get_hub_root() / "configs" / "profiles" / "b601_rs_gemini305_soft_tactile.yaml"


def test_sensor_daemon_exclusive_camera_release_and_restore(tmp_path: Path) -> None:
    prof = load_profile(_profile_path())
    # Use two mock cameras so we prove ONLY wrist_rgbd is stopped & restored
    prof.cameras = [
        CameraConfig(
            cam_id="wrist_rgbd",
            driver="mock",
            role="eye_in_hand",
            mount_slot="wrist",
            width=320,
            height=240,
            fps=30,
            required=True,
        ),
        CameraConfig(
            cam_id="front_rgb",
            driver="mock",
            role="eye_to_hand",
            mount_slot="front",
            width=320,
            height=240,
            fps=30,
            required=False,
        ),
    ]
    sd = ReBotSensorDaemon(prof, force_mock=True, shm_prefix=f"t_excl_{uuid.uuid4().hex[:6]}")
    sd.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if (
                sd.cam_rings["wrist_rgbd"].read_latest_meta() is not None
                and sd.cam_rings["front_rgb"].read_latest_meta() is not None
            ):
                break
            time.sleep(0.02)

        assert "wrist_rgbd" in sd.active_cameras
        assert "front_rgb" in sd.active_cameras
        front_seq_before = sd.cam_rings["front_rgb"].read_latest_meta().seq

        released = sd.release_camera_exclusive("wrist_rgbd", timeout_s=2.0)
        assert released is not None and released.cam_id == "wrist_rgbd"
        assert sd.is_camera_exclusively_released("wrist_rgbd") is True
        assert "wrist_rgbd" not in sd.active_cameras
        assert "wrist_rgbd" not in sd._cam_drivers
        # Unrelated camera keeps streaming uninterrupted
        time.sleep(0.15)
        assert "front_rgb" in sd.active_cameras
        assert sd.cam_rings["front_rgb"].read_latest_meta().seq > front_seq_before

        # Restore wrist_rgbd cleanly
        ok = sd.restore_camera_exclusive("wrist_rgbd")
        assert ok is True
        assert sd.is_camera_exclusively_released("wrist_rgbd") is False
        assert "wrist_rgbd" in sd.active_cameras
        prev_wrist_seq = sd.cam_rings["wrist_rgbd"].read_latest_meta().seq
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            m = sd.cam_rings["wrist_rgbd"].read_latest_meta()
            if m is not None and m.seq > prev_wrist_seq:
                break
            time.sleep(0.02)
        assert sd.cam_rings["wrist_rgbd"].read_latest_meta().seq > prev_wrist_seq
    finally:
        sd.stop()


def test_dedicated_palm_worker_end_to_end_shm_and_handback(tmp_path: Path, monkeypatch: Any) -> None:
    """Runs the real `palm_worker.run_worker` logic in a real subprocess with stub camera & detector,
    talking over real POSIX SHM to a mock ReBotRTDaemon.
    """
    wrapper = tmp_path / "stub_worker.py"
    wrapper.write_text(
        '''
import json, sys, time
from types import SimpleNamespace
import numpy as np
from rebot_teleop_plugins.palm_worker import run_worker

class _StubCam:
    def __init__(self, cam_cfg):
        self.width = 1280
        self.height = 720
        self.fps = 60
        self.fx = 600.0
        self.fy = 600.0
        self.cx = 640.0
        self.cy = 360.0
        self.depth_min_m = 0.15
        self.depth_max_m = 1.50
        self.depth_scale = 0.001
        self.depth_new = True
        self.camera_resolution = "1280x720@60"
        self.exposure_mode = "manual_6.0ms(60u)"
        self._color = np.full((720, 1280, 3), 100, dtype=np.uint8)
        self._depth = np.full((400, 640), 480, dtype=np.uint16)

    def get_frames(self, latest_only=True):
        time.sleep(1.0 / 60.0)
        return self._color, self._depth, 0.001, time.monotonic()

    def stop(self):
        pass

class _StubDet:
    def __init__(self, cfg):
        self.backend = "gpu_stub"
        self._n = 0

    def detect(self, color_bgr):
        self._n += 1
        lms = [SimpleNamespace(x=0.68, y=0.38, z=0.0) for _ in range(21)]
        lms[4] = SimpleNamespace(x=0.64, y=0.38, z=0.0)
        lms[8] = SimpleNamespace(x=0.72, y=0.38, z=0.0)
        return int(1280 * 0.68), int(720 * 0.38), lms

    def close(self):
        pass

startup = json.loads(sys.stdin.readline())
startup["headless"] = True
raise SystemExit(run_worker(startup, camera_factory=_StubCam, detector_factory=_StubDet))
''',
        encoding="utf-8",
    )

    prof = load_profile(_profile_path())
    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_ded_{tag}",
        socket_path=tmp_path / f"rt_ded_{tag}.sock",
    )
    ctx.start()
    try:
        deadline = time.monotonic() + 2.0
        while ctx.bridge.read_camera("wrist_rgbd") is None and time.monotonic() < deadline:
            time.sleep(0.02)

        # Track exclusive release & restore calls on the bridge while using real stub subprocess
        handback = {"released": 0, "restored": 0}
        orig_release = ctx.bridge.release_camera_exclusive
        orig_restore = ctx.bridge.restore_camera_exclusive

        def _spy_release(cam_id: str, timeout_s: float = 3.0) -> Any:
            handback["released"] += 1
            return orig_release(cam_id, timeout_s=timeout_s)

        def _spy_restore(cam_id: str) -> bool:
            handback["restored"] += 1
            return orig_restore(cam_id)

        monkeypatch.setattr(ctx.bridge, "release_camera_exclusive", _spy_release)
        monkeypatch.setattr(ctx.bridge, "restore_camera_exclusive", _spy_restore)
        monkeypatch.setattr(ctx.bridge, "mock_sensors", False)
        monkeypatch.setenv("DISPLAY", ":1")
        monkeypatch.setenv("REBOT_PALM_DEDICATED_WORKER", "1")
        # Force profile wrist camera driver to orbbec_gemini2 for routing decision
        wrist_cfg = next(c for c in ctx.profile.cameras if c.cam_id == "wrist_rgbd")
        monkeypatch.setattr(wrist_cfg, "driver", "orbbec_gemini2")

        ctx.palm_v14._worker_cmd_override = [sys.executable, str(wrapper)]

        q_start = np.asarray(ctx.bridge.read_joint_state().q_act_rad[:6], dtype=np.float64)
        res = ctx.palm_v14.start(
            cam_id="wrist_rgbd",
            distance_m=0.35,
            enable_gripper=True,
            move_to_home=False,
            virtual_preview=False,
            start_following=False,
        )
        assert res["ok"] is True, res
        assert handback["released"] == 1
        st0 = ctx.palm_v14.status_dict()
        assert st0["dedicated_window"] is True
        assert st0["camera_resolution"] == "1280x720@60"
        assert st0["exposure_mode"] == "manual_6.0ms(60u)"
        assert st0["following"] is False
        assert ctx.palm_v14.dedicated_window_active is True

        # Switch speed & toggle follow ON
        ctx.palm_v14.set_speed("high")
        t_res = ctx.palm_v14.set_following(True)
        assert t_res["following"] is True

        t_end = time.monotonic() + 3.0
        while time.monotonic() < t_end:
            st_live = ctx.palm_v14.status_dict()
            if st_live["servo_ticks"] >= 35 and st_live["visible"] and st_live["vision_fps"] > 0.0:
                break
            time.sleep(0.05)

        st_live = ctx.palm_v14.status_dict()
        assert st_live["active"] is True
        assert st_live["visible"] is True
        assert st_live["servo_ticks"] >= 20
        assert st_live["vision_fps"] > 0.0
        assert ctx.bridge.get_safety_status().watchdog_tripped is False
        q_moved = np.asarray(ctx.bridge.read_joint_state().q_act_rad[:6], dtype=np.float64)
        assert float(np.max(np.abs(q_moved - q_start))) > 1e-3

        # Non-blocking instant stop/estop returns < 0.25s and restores wrist_rgbd in background
        t_estop0 = time.monotonic()
        ctx.palm_v14.on_estop(reason="estop_test")
        dt_estop = time.monotonic() - t_estop0
        assert dt_estop < 0.25, f"on_estop blocked for {dt_estop:.3f}s"
        assert ctx.palm_v14.dedicated_window_active is False

        t_restore = time.monotonic() + 4.0
        while handback["restored"] < 1 and time.monotonic() < t_restore:
            time.sleep(0.05)
        assert handback["restored"] >= 1
        assert ctx.bridge.is_camera_exclusively_released("wrist_rgbd") is False
    finally:
        ctx.stop()


def test_native_orbbec_camera_exposure_and_mode_restore(monkeypatch: Any) -> None:
    """Tests Gemini 2 Binned Sparse Default switch/restore + 6ms exposure calibration & AE fallback."""

    class _FakeMode:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeProfile:
        def __init__(self, w: int, h: int, fps: int, fmt: str) -> None:
            self._w, self._h, self._fps, self._fmt = w, h, fps, fmt
        def get_width(self) -> int: return self._w
        def get_height(self) -> int: return self._h
        def get_fps(self) -> int: return self._fps
        def get_format(self) -> str: return self._fmt
        def as_video_stream_profile(self) -> Any: return self

    class _FakeProfileList:
        def __init__(self, items: list[_FakeProfile]) -> None:
            self._items = items
        def get_count(self) -> int: return len(self._items)
        def get_stream_profile_by_index(self, i: int) -> _FakeProfile: return self._items[i]
        def get_video_stream_profile(self, w: int, h: int, fmt: str, fps: int) -> _FakeProfile:
            for p in self._items:
                if (p._w, p._h, p._fmt, p._fps) == (w, h, fmt, fps):
                    return p
            raise RuntimeError("not found")
        def get_default_video_stream_profile(self) -> _FakeProfile:
            return self._items[0]

    class _FakeFrame:
        def __init__(self, data: np.ndarray, fmt: str, w: int, h: int, idx: int) -> None:
            self._data, self._fmt, self._w, self._h, self._idx = data, fmt, w, h, idx
        def get_format(self) -> str: return self._fmt
        def get_data(self) -> np.ndarray: return self._data
        def get_width(self) -> int: return self._w
        def get_height(self) -> int: return self._h
        def get_index(self) -> int: return self._idx
        def get_timestamp(self) -> int: return self._idx * 16
        def get_depth_scale(self) -> float: return 1.0

    class _FakeFrameSet:
        def __init__(self, idx: int, brightness: int, w: int, h: int, dw: int, dh: int) -> None:
            self._c = _FakeFrame(np.full((h, w, 3), brightness, dtype=np.uint8), "RGB", w, h, idx)
            self._d = _FakeFrame(np.full((dh, dw), 500, dtype=np.uint16), "Y14", dw, dh, idx)
        def get_color_frame(self) -> _FakeFrame: return self._c
        def get_depth_frame(self) -> _FakeFrame: return self._d

    def _make_fake_sdk(dev_name: str, *, dark_manual: bool = False):
        state = {"mode": _FakeMode("Unbinned Dense Default"), "ae": True, "exp": 100, "prio": 1, "idx": 0}
        modes = [_FakeMode("Unbinned Dense Default"), _FakeMode("Binned Sparse Default")]
        is_g2 = "Gemini 2" in dev_name
        cw, ch, dw, dh = (1280, 720, 640, 400) if is_g2 else (848, 480, 848, 480)

        class _FakeDev:
            def get_device_info(self): return SimpleNamespace(get_name=lambda: dev_name)
            def get_depth_work_mode(self): return state["mode"]
            def get_depth_work_mode_list(self):
                return SimpleNamespace(get_count=lambda: len(modes), get_depth_work_mode_by_index=lambda i: modes[i])
            def set_depth_work_mode(self, m): state["mode"] = m
            def is_property_supported(self, *a): return True
            def get_int_property(self, pid): return state["prio"] if "PRIO" in pid else state["exp"]
            def set_int_property(self, pid, val):
                if "PRIO" in pid:
                    state["prio"] = val
                else:
                    state["exp"] = val
            def get_bool_property(self, pid): return state["ae"]
            def set_bool_property(self, pid, val): state["ae"] = val

        dev = _FakeDev()

        class _FakePipeline:
            def __init__(self, d=None): pass
            def get_device(self): return dev
            def get_stream_profile_list(self, sensor):
                if sensor == "COLOR":
                    return _FakeProfileList([_FakeProfile(cw, ch, 60, "RGB")])
                return _FakeProfileList([_FakeProfile(dw, dh, 60, "Y14")])
            def get_d2c_depth_profile_list(self, cp, am):
                return _FakeProfileList([_FakeProfile(dw, dh, 60, "Y14")])
            def enable_frame_sync(self): pass
            def start(self, cfg): pass
            def stop(self): pass
            def get_camera_param(self):
                return SimpleNamespace(
                    rgb_intrinsic=SimpleNamespace(fx=600.0, fy=600.0, cx=cw / 2, cy=ch / 2),
                    rgb_distortion=SimpleNamespace(k1=0, k2=0, p1=0, p2=0, k3=0),
                )
            def wait_for_frames(self, timeout_ms):
                if timeout_ms == 0:
                    return None
                state["idx"] += 1
                bri = 100 if state["ae"] else (5 if dark_manual else (80 if state["exp"] == 600 else 10))
                return _FakeFrameSet(state["idx"], bri, cw, ch, dw, dh)

        class _FakeConfig:
            def enable_stream(self, p): pass
            def set_align_mode(self, m): pass

        return state, _FakePipeline, _FakeConfig

    monkeypatch.setattr(noc_mod, "OBFormat", SimpleNamespace(MJPG="MJPG", RGB="RGB", BGR="BGR", YUYV="YUYV", UYVY="UYVY", Y16="Y16", Y14="Y14"))
    monkeypatch.setattr(noc_mod, "OBSensorType", SimpleNamespace(COLOR_SENSOR="COLOR", DEPTH_SENSOR="DEPTH"))
    monkeypatch.setattr(noc_mod, "OBAlignMode", SimpleNamespace(HW_MODE="HW", SW_MODE="SW"))
    monkeypatch.setattr(noc_mod, "OBPropertyID", SimpleNamespace(
        OB_PROP_COLOR_AUTO_EXPOSURE_PRIORITY_INT="PRIO",
        OB_PROP_COLOR_AUTO_EXPOSURE_BOOL="AE",
        OB_PROP_COLOR_EXPOSURE_INT="EXP",
    ))
    monkeypatch.setattr(noc_mod, "OBPermissionType", SimpleNamespace(PERMISSION_READ_WRITE="RW"))

    # 1. Gemini 2: switches to BS mode, selects 1280x720@60, hits manual 600u scale, restores mode & AE on stop()
    st_g2, PipeG2, CfgG2 = _make_fake_sdk("Orbbec Gemini 2", dark_manual=False)
    monkeypatch.setattr(noc_mod, "Pipeline", PipeG2)
    monkeypatch.setattr(noc_mod, "Config", CfgG2)
    cam2 = NativeOrbbecPalmCamera(driver_hint="orbbec_gemini2", fps=60, color_exposure_ms=6.0)
    assert cam2.is_gemini2 is True
    assert cam2.width == 1280 and cam2.height == 720 and cam2.fps == 60
    assert (cam2.depth_min_m, cam2.depth_max_m) == (0.15, 1.50)
    assert st_g2["mode"].name == "Binned Sparse Default"
    assert cam2.exposure_mode == "manual_6.0ms(600u)"
    bgr, depth_raw, scale, _ = cam2.get_frames(latest_only=True)
    assert bgr is not None and bgr.shape == (720, 1280, 3)
    assert depth_raw is not None and depth_raw.dtype == np.uint16 and depth_raw.shape == (400, 640)
    assert scale == pytest.approx(0.001)
    cam2.stop()
    assert st_g2["mode"].name == "Unbinned Dense Default"
    assert st_g2["ae"] is True
    assert st_g2["prio"] == 1

    # 2. Gemini 305: keeps 848x480@60, depth [0.07, 1.20], falls back to AE when manual is too dark
    st_305, Pipe305, Cfg305 = _make_fake_sdk("Orbbec Gemini 305", dark_manual=True)
    monkeypatch.setattr(noc_mod, "Pipeline", Pipe305)
    monkeypatch.setattr(noc_mod, "Config", Cfg305)
    cam305 = NativeOrbbecPalmCamera(driver_hint="orbbec_gemini305", width=848, height=480, fps=60, color_exposure_ms=6.0)
    assert cam305.is_gemini2 is False
    assert cam305.width == 848 and cam305.height == 480 and cam305.fps == 60
    assert (cam305.depth_min_m, cam305.depth_max_m) == (0.07, 1.20)
    assert cam305.exposure_mode == "auto_fallback"
    assert st_305["ae"] is True
    cam305.stop()


def test_gateway_skips_mjpeg_and_returns_placeholder_in_dedicated_mode(tmp_path: Path) -> None:
    tag = uuid.uuid4().hex[:6]
    ctx = ReBotGatewayContext(
        _profile_path(),
        backend="mock",
        mock_sensors=True,
        embedded=True,
        enable_evdev=False,
        recordings_dir=tmp_path / "mcap",
        shm_prefix=f"t_gw_{tag}",
        socket_path=tmp_path / f"rt_gw_{tag}.sock",
    )
    ctx.start()
    try:
        create_gateway_app(ctx)
        assert ctx.video.is_palm_dedicated_active() is False
        ctx.palm_v14._active = True
        ctx.palm_v14._dedicated_window = True
        assert ctx.video.is_palm_dedicated_active() is True
        jpg = ctx.video.get_palm_dedicated_placeholder_jpeg()
        assert jpg and jpg.startswith(b"\xff\xd8")
        # render_once skips rgb/depth/pointcloud cleanly when dedicated window is active
        # Wait briefly for any in-flight background renderer tick started before flag flip to complete
        with ctx.video._render_lock:
            ctx.video._jpegs.pop("rgb", None)
        ctx.video.render_once()
        assert "rgb" not in ctx.video._jpegs
        assert "tactile" in ctx.video._jpegs
    finally:
        ctx.palm_v14._active = False
        ctx.palm_v14._dedicated_window = False
        ctx.stop()
