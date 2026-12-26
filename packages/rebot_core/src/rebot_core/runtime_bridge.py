"""HubRuntimeBridge & ControlLeaseManager connecting L2/L3 cleanly to L0 RT and L1 Sensor daemons."""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
from rebot_contracts import (
    CameraFrameMeta,
    ControlMode,
    HardwareProfile,
    JointState,
    LeaseInfo,
    ObstacleField,
    RTCommandPacket,
    SafetyStatus,
    ShmCameraRingBuffer,
    ShmCommandChannel,
    ShmStateChannel,
    ShmTactileChannel,
    ShmWorldChannel,
    TactileFrame,
    get_active_log_session_dir,
    get_hub_root,
    log_hub_event,
)
from rebot_contracts.can_maintenance import owner_socket
from rebot_rt_daemon.daemon import RTDaemonClient, ReBotRTDaemon
from rebot_sensor_daemon import ReBotSensorDaemon

from .belief_store import BeliefStore


class ControlLeaseManager:
    """Arbitrates exclusive motion ownership across Web, Desktop, Mobile, Agent, and Teleop."""

    def __init__(self, robot_id: str = "b601_rs_primary", timeout_s: float = 3.0) -> None:
        self.robot_id = robot_id
        self.timeout_s = float(timeout_s)
        self._lock = threading.RLock()
        self._lease = LeaseInfo(robot_id=robot_id)

    def current(self) -> LeaseInfo:
        with self._lock:
            self._expire_if_stale()
            return self._lease.model_copy()

    def _expire_if_stale(self) -> None:
        if self._lease.lease_id:
            age_s = (time.monotonic_ns() - self._lease.last_heartbeat_ns) * 1e-9
            if age_s > self.timeout_s:
                self._lease = LeaseInfo(robot_id=self.robot_id)

    def acquire(
        self,
        holder: str,
        mode: ControlMode,
        *,
        lease_id: str | None = None,
        force: bool = False,
    ) -> LeaseInfo:
        with self._lock:
            self._expire_if_stale()
            if self._lease.lease_id and self._lease.holder != holder and not force:
                raise RuntimeError(f"Control lease already held by '{self._lease.holder}'")
            now_ns = time.monotonic_ns()
            self._lease = LeaseInfo(
                lease_id=lease_id or uuid.uuid4().hex[:16],
                holder=holder,
                robot_id=self.robot_id,
                mode=mode,
                acquired_ns=now_ns,
                last_heartbeat_ns=now_ns,
            )
            return self._lease.model_copy()

    def heartbeat(self, lease_id: str) -> LeaseInfo:
        with self._lock:
            if not self._lease.lease_id or self._lease.lease_id != lease_id:
                raise RuntimeError("Invalid or expired control lease")
            self._lease.last_heartbeat_ns = time.monotonic_ns()
            return self._lease.model_copy()

    def release(self, lease_id: str | None = None) -> LeaseInfo:
        with self._lock:
            if lease_id is None or self._lease.lease_id == lease_id:
                self._lease = LeaseInfo(robot_id=self.robot_id)
            return self._lease.model_copy()

    def revoke_all(self) -> None:
        with self._lock:
            self._lease = LeaseInfo(robot_id=self.robot_id)


class HubRuntimeBridge:
    """Unified L2 bridge owning or attaching to L0 ReBotRTDaemon + L1 ReBotSensorDaemon."""

    def __init__(
        self,
        profile: HardwareProfile,
        belief: BeliefStore,
        *,
        backend: str = "mock",
        mock_sensors: bool = True,
        embedded: bool = True,
        enable_evdev: bool = False,
        shm_prefix: str = "rebot_shm",
        socket_path: str | Path | None = None,
        profile_path: str | Path | None = None,
        split_rt_process: bool | None = None,
    ) -> None:
        self.profile = profile
        self.profile_path = Path(profile_path).resolve() if profile_path is not None else None
        self.belief = belief
        self.robot_id = profile.primary_robot().robot_id
        self.backend_name = backend
        self.mock_sensors = bool(mock_sensors)
        self.embedded = bool(embedded)
        self._enable_evdev = bool(enable_evdev)
        self.dynamic_preflight = None
        self._shm_prefix = shm_prefix
        if socket_path is not None:
            self._socket_path = Path(socket_path)
        elif self.embedded and backend != "real":
            self._socket_path = Path(
                f"/tmp/rebot_hub/rt_{self.robot_id}_{backend}_{os.getpid()}_{uuid.uuid4().hex[:6]}.sock"
            )
        else:
            self._socket_path = Path(f"/tmp/rebot_hub/rt_{self.robot_id}.sock")
        if self.embedded and backend != "real" and shm_prefix == "rebot_shm":
            self._shm_prefix = f"rb_{backend[:3]}_{os.getpid()}_{uuid.uuid4().hex[:4]}"
        rt_py = get_hub_root() / ".envs" / "rt" / "bin" / "python"
        if split_rt_process is None:
            self.split_rt_process = bool(backend == "real" and embedded and self.profile_path is not None and rt_py.is_file())
        else:
            self.split_rt_process = bool(split_rt_process and self.profile_path is not None and rt_py.is_file())

        self.leases = ControlLeaseManager(robot_id=self.robot_id)
        self.rt_daemon: ReBotRTDaemon | None = None
        self._rt_proc: subprocess.Popen[bytes] | None = None
        self._rt_log_fh: Any = None
        self.sensor_daemon: ReBotSensorDaemon | None = None
        self._rpc_client: RTDaemonClient | None = None

        self._shm_state: ShmStateChannel | None = None
        self._shm_cmd: ShmCommandChannel | None = None
        self._shm_tactile: ShmTactileChannel | None = None
        self._shm_world: ShmWorldChannel | None = None
        self._cam_rings: dict[str, ShmCameraRingBuffer] = {}

        self._stop_evt = threading.Event()
        self._sync_thread: threading.Thread | None = None
        self._tcp_pivot_lease_id: str | None = None
        self._tcp_pivot_hb_lock = threading.Lock()
        self._tcp_pivot_hb_stop: threading.Event | None = None
        self._tcp_pivot_hb_thread: threading.Thread | None = None
        self._hb_seq = 0
        self._cmd_lock = threading.Lock()
        self._maintenance = threading.local()
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        if self.embedded:
            # Recheck model inputs before loading either dynamics backend.
            prof = self.profile
            assets = prof.primary_robot().assets
            compiled = None
            manifest_stale = False
            urdf_p = Path(assets.urdf)
            mjcf_p = Path(assets.mjcf)
            if urdf_p.is_file() and mjcf_p.is_file():
                try:
                    import json as _json
                    mf = _json.loads(urdf_p.with_name("threejs_manifest.json").read_text())
                    if (mf.get("assembly_hash") != assets.compiled_hash or
                            mf.get("assembly") != prof.assembly.model_dump(mode="json")):
                        manifest_stale = True
                except (OSError, ValueError):
                    manifest_stale = True
            else:
                manifest_stale = True
            need_rebuild = (
                manifest_stale
                or (prof.assembly.wrist_mount != "none" and not prof.assembly.camera_model)
            )
            if need_rebuild:
                from rebot_urdf_studio import build_and_sync_profile

                res = build_and_sync_profile(prof)
                compiled = res.profile_snapshot_path
                prof.primary_robot().assets.urdf = str(res.assembled.urdf_path)
                prof.primary_robot().assets.mjcf = str(res.mjcf_path)

            if self.split_rt_process and self.profile_path is not None:
                # Hard process isolation: launch zero-AI L0 RT daemon inside .envs/rt/bin/python
                rt_py = get_hub_root() / ".envs" / "rt" / "bin" / "python"
                cmd = [
                    str(rt_py),
                    "-m",
                    "rebot_rt_daemon.daemon",
                    "--profile",
                    str(compiled or self.profile_path),
                    "--backend",
                    self.backend_name,
                    "--socket",
                    str(self._socket_path),
                    "--shm-prefix",
                    self._shm_prefix,
                ]
                if not self._enable_evdev:
                    cmd.append("--no-evdev")
                session_dir = get_active_log_session_dir()
                rt_out: Any = None
                if session_dir is not None:
                    try:
                        self._rt_log_fh = (session_dir / "rt_daemon.log").open("a", encoding="utf-8")
                        rt_out = self._rt_log_fh
                    except OSError:
                        self._rt_log_fh = None
                log_hub_event(
                    "runtime_bridge",
                    "spawn_rt_process",
                    level="INFO",
                    summary=f"Spawning isolated .envs/rt daemon ({self.backend_name})",
                    data={"cmd": cmd},
                )
                self._rt_proc = subprocess.Popen(
                    cmd,
                    cwd=str(get_hub_root()),
                    stdout=rt_out,
                    stderr=subprocess.STDOUT if rt_out is not None else None,
                )
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if self._rt_proc.poll() is not None:
                        raise RuntimeError(f"Isolated .envs/rt daemon exited early (rc={self._rt_proc.returncode})")
                    if self._socket_path.exists():
                        try:
                            self._shm_state = ShmStateChannel(
                                self.robot_id, create=False, prefix=f"{self._shm_prefix}_state"
                            )
                            self._shm_cmd = ShmCommandChannel(
                                self.robot_id, create=False, prefix=f"{self._shm_prefix}_cmd"
                            )
                            self._shm_world = ShmWorldChannel(f"{self._shm_prefix}_world", create=False)
                            self._rpc_client = RTDaemonClient(self._socket_path)
                            break
                        except FileNotFoundError:
                            for ch_name in ("_shm_state", "_shm_cmd", "_shm_world"):
                                ch_obj = getattr(self, ch_name, None)
                                if ch_obj is not None:
                                    ch_obj.close()
                                    setattr(self, ch_name, None)
                    time.sleep(0.05)
                if self._rpc_client is None:
                    try:
                        if self._rt_proc.poll() is None:
                            self._rt_proc.terminate()
                            self._rt_proc.wait(timeout=2.0)
                    except Exception:
                        try:
                            self._rt_proc.kill()
                        except Exception:
                            pass
                    self._rt_proc = None
                    raise RuntimeError("Timed out waiting for isolated .envs/rt daemon socket & SHM")
            else:
                self.rt_daemon = ReBotRTDaemon(
                    prof,
                    backend_override=self.backend_name,
                    socket_path=self._socket_path,
                    shm_prefix=self._shm_prefix,
                    enable_keyboard_evdev=self._enable_evdev,
                )
                self.rt_daemon.start()

            try:
                self.sensor_daemon = ReBotSensorDaemon(
                    prof,
                    force_mock=self.mock_sensors,
                    shm_prefix=self._shm_prefix,
                )
                self.sensor_daemon.background_cameras = self.backend_name == "real" and not self.mock_sensors
                self.sensor_daemon.start()
            except Exception:
                self.stop()
                raise
        else:
            self._rpc_client = RTDaemonClient(self._socket_path)
            self._shm_state = ShmStateChannel(self.robot_id, create=False, prefix=f"{self._shm_prefix}_state")
            self._shm_cmd = ShmCommandChannel(self.robot_id, create=False, prefix=f"{self._shm_prefix}_cmd")
            try:
                self._shm_tactile = ShmTactileChannel(self.robot_id, create=False, prefix=f"{self._shm_prefix}_tactile")
            except FileNotFoundError:
                self._shm_tactile = None
            try:
                self._shm_world = ShmWorldChannel(f"{self._shm_prefix}_world", create=False)
            except FileNotFoundError:
                self._shm_world = None
            for cam in self.profile.cameras:
                try:
                    self._cam_rings[cam.cam_id] = ShmCameraRingBuffer(
                        cam.cam_id, width=cam.width, height=cam.height, create=False, prefix=f"{self._shm_prefix}_cam"
                    )
                except FileNotFoundError:
                    pass

        self._stop_evt.clear()
        self._sync_thread = threading.Thread(target=self._sync_belief_loop, daemon=True, name="rebot-belief-sync")
        self._sync_thread.start()
        self._started = True

    def stop(self) -> None:
        self._stop_tcp_pivot_heartbeat()
        self._stop_evt.set()
        if self._sync_thread is not None:
            self._sync_thread.join(timeout=1.5)
            self._sync_thread = None
        if self.sensor_daemon is not None:
            self.sensor_daemon.stop()
            self.sensor_daemon = None
        if self.rt_daemon is not None:
            self.rt_daemon.stop()
            self.rt_daemon = None
        if self._rt_proc is not None:
            try:
                if self._rt_proc.poll() is None:
                    self._rt_proc.send_signal(signal.SIGTERM)
                    # Allow up to 15.0s for full drop-proof smoothstep safe-homing before SIGKILL
                    self._rt_proc.wait(timeout=15.0)
            except Exception:
                try:
                    self._rt_proc.kill()
                    self._rt_proc.wait(timeout=1.5)
                except Exception:
                    pass
            self._rt_proc = None
        if self._rt_log_fh is not None:
            try:
                self._rt_log_fh.flush()
                self._rt_log_fh.close()
            except Exception:
                pass
            self._rt_log_fh = None
        for ch in (self._shm_state, self._shm_cmd, self._shm_tactile, self._shm_world, *self._cam_rings.values()):
            if ch is not None:
                ch.close()
        self._shm_state = None
        self._shm_cmd = None
        self._shm_tactile = None
        self._shm_world = None
        self._rpc_client = None
        self._cam_rings.clear()
        if self.embedded:
            try:
                self._socket_path.unlink(missing_ok=True)
            except Exception:
                pass
        self._started = False

    def _sync_belief_loop(self) -> None:
        while not self._stop_evt.is_set():
            if self._rt_proc is not None and self._rt_proc.poll() is not None:
                # L0 RT subprocess died unexpectedly -> surface DISCONNECTED + E-Stop immediately
                self.belief.update_safety(
                    SafetyStatus(
                        robot_id=self.robot_id,
                        active_mode=ControlMode.DISCONNECTED,
                        motors_enabled=False,
                        estop_latched=True,
                        rt_connected=False, can_error="实时服务进程已退出，请重启 Hub",
                        estop_source=f"rt_process_exited_rc_{self._rt_proc.returncode}",
                    )
                )
            else:
                st = self.read_joint_state()
                if st is not None:
                    self.belief.update_joint_state(st)
                    if self.sensor_daemon and self.sensor_daemon.background_cameras:
                        self.sensor_daemon.sample_joints(st)
                try:
                    self.belief.update_safety(self.get_safety_status())
                except Exception:
                    if self.backend_name == "real":
                        self.belief.update_safety(
                            SafetyStatus(
                                robot_id=self.robot_id,
                                active_mode=ControlMode.DISCONNECTED,
                                motors_enabled=False,
                                estop_latched=True,
                                rt_connected=False, can_error="实时服务状态不可用",
                                estop_source="rt_rpc_unreachable",
                            )
                        )
            tf = self.read_tactile()
            if tf is not None:
                self.belief.update_tactile(tf)
            # Zero-copy header-only camera meta sync (eliminates 200-500 MB/s RGB+Depth memcpy at 25 Hz)
            for cam_id in self.active_camera_ids():
                try:
                    meta = self.read_camera_meta(cam_id)
                except Exception:
                    continue
                if meta is not None:
                    self.belief.update_camera_meta(meta)
            self._stop_evt.wait(timeout=0.04)  # 25 Hz hot sync

    # ── Telemetry & Sensor Readers ────────────────────────────────────────
    def active_camera_ids(self) -> list[str]:
        if self.sensor_daemon is not None:
            return list(self.sensor_daemon.active_cameras)
        return list(self._cam_rings.keys())

    def get_camera_hardware_info(self) -> dict[str, dict[str, Any]]:
        if self.sensor_daemon is not None and hasattr(self.sensor_daemon, "get_camera_hardware_info"):
            try:
                return dict(self.sensor_daemon.get_camera_hardware_info())
            except Exception:
                return {}
        return {}

    def read_joint_state(self) -> JointState | None:
        if self.rt_daemon is not None and self.rt_daemon.shm_state is not None:
            return self.rt_daemon.shm_state.read()
        if self._shm_state is not None:
            return self._shm_state.read()
        return None

    def read_tactile(self) -> TactileFrame | None:
        if not self.profile.primary_robot().end_effector.tactile_sensor:
            return TactileFrame(sensor_ok=False)
        if self.sensor_daemon is not None and self.sensor_daemon.shm_tactile is not None:
            return self.sensor_daemon.shm_tactile.read()
        if self.rt_daemon is not None and self.rt_daemon.shm_tactile is not None:
            return self.rt_daemon.shm_tactile.read()
        if self._shm_tactile is not None:
            return self._shm_tactile.read()
        return None

    def read_camera(
        self, cam_id: str = "wrist_rgbd", *, max_age_s: float | None = None, include_depth: bool = True
    ) -> tuple[np.ndarray, np.ndarray | None, CameraFrameMeta] | None:
        if self.sensor_daemon is not None:
            if cam_id in self.sensor_daemon.camera_warming or self.sensor_daemon.camera_switching(cam_id):
                return None
            ring = self.sensor_daemon.cam_rings.get(cam_id)
            if ring is not None:
                try:
                    return ring.read_latest(max_age_s=max_age_s, include_depth=include_depth)
                except (TypeError, ValueError, BufferError):
                    return None
        ring = self._cam_rings.get(cam_id)
        if ring is not None:
            try:
                return ring.read_latest(max_age_s=max_age_s, include_depth=include_depth)
            except (TypeError, ValueError, BufferError):
                return None
        return None

    @property
    def shm_prefix(self) -> str:
        return self._shm_prefix

    def bump_hb_seq(self, min_next: int) -> int:
        with self._cmd_lock:
            target = max(self._hb_seq + 1, int(min_next))
            self._hb_seq = target
            return target

    def release_camera_exclusive(self, cam_id: str, timeout_s: float = 3.0) -> Any:
        if self.sensor_daemon is not None and hasattr(self.sensor_daemon, "release_camera_exclusive"):
            return self.sensor_daemon.release_camera_exclusive(cam_id, timeout_s=timeout_s)
        return None

    def restore_camera_exclusive(self, cam_id: str) -> bool:
        if self.sensor_daemon is not None and hasattr(self.sensor_daemon, "restore_camera_exclusive"):
            return bool(self.sensor_daemon.restore_camera_exclusive(cam_id))
        return True

    def is_camera_exclusively_released(self, cam_id: str) -> bool:
        if self.sensor_daemon is not None and hasattr(self.sensor_daemon, "is_camera_exclusively_released"):
            return bool(self.sensor_daemon.is_camera_exclusively_released(cam_id))
        return False

    def wait_for_camera_frame(self, cam_id: str, last_seq: int, timeout_s: float = 0.015) -> int:
        if self.sensor_daemon is not None and hasattr(self.sensor_daemon, "wait_for_camera_frame"):
            return int(self.sensor_daemon.wait_for_camera_frame(cam_id, last_seq, timeout_s=timeout_s))
        return 0

    def read_camera_fused(
        self,
        cam_id: str = "wrist_rgbd",
        *,
        frames: int = 3,
        require_all: bool = False,
        timeout_s: float = 0.25,
        max_age_s: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, CameraFrameMeta] | None:
        """Capture `frames` RGB-D samples and return non-zero pixel-wise median depth (rebot_grasp parity)."""
        if int(frames) <= 1 or self.mock_sensors:
            return self.read_camera(cam_id, max_age_s=max_age_s)
        first = self.read_camera(cam_id, max_age_s=max_age_s)
        if first is None:
            return None
        latest_rgb, first_depth, latest_meta = first
        if first_depth is None:
            return first

        depths: list[np.ndarray] = [np.asarray(first_depth, dtype=np.float32)]
        last_seq = int(getattr(latest_meta, "seq", 0))
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        while len(depths) < int(frames) and time.monotonic() < deadline:
            time.sleep(0.015)
            nxt = self.read_camera(cam_id, max_age_s=max_age_s)
            if nxt is None:
                continue
            rgb_n, depth_n, meta_n = nxt
            seq_n = int(getattr(meta_n, "seq", 0))
            if seq_n == last_seq:
                continue
            if require_all and (seq_n < last_seq or meta_n.monotonic_ns <= latest_meta.monotonic_ns
                or not np.allclose(meta_n.t_cam2base_flat16, latest_meta.t_cam2base_flat16,atol=.004,rtol=0)
                or depth_n is None or depth_n.shape != depths[0].shape):
                return None
            last_seq = seq_n
            latest_rgb, latest_meta = rgb_n, meta_n
            if depth_n is not None and depth_n.shape == depths[0].shape:
                depths.append(np.asarray(depth_n, dtype=np.float32))

        if require_all and len(depths) < frames:
            return None
        if len(depths) == 1:
            return latest_rgb, depths[0], latest_meta

        stack = np.stack(depths, axis=0)
        valid = np.isfinite(stack) & (stack > 0.0)
        masked = np.where(valid, stack, np.nan)
        with np.errstate(all="ignore"):
            fused = np.nanmedian(masked, axis=0)
        fused = np.where(np.isfinite(fused), fused, 0.0).astype(np.float32)
        return latest_rgb, fused, latest_meta

    def camera_unavailable_reason(self, cam_id="wrist_rgbd", *, depth=True):
        """Read published status only. Never open a USB driver on an operator request."""
        sd = self.sensor_daemon
        if not getattr(sd, "background_cameras", False):
            return ""
        if cam_id in sd.camera_errors:
            return f"{cam_id} 相机故障，{sd.camera_errors[cam_id]}"
        if cam_id in sd.camera_starting or cam_id in sd.camera_warming:
            return f"{cam_id} 相机正在初始化，请等待有效图像"
        meta = self.read_camera_meta(cam_id, max_age_s=.25) if cam_id in sd.active_cameras else None
        if meta is None or (depth and not meta.has_depth):
            return f"{cam_id} 缺少有效{'深度' if depth else ''}图像，请检查连接与相机分配"
        return ""

    def plugin_camera_issue(self, plugin, params):
        if plugin not in {"grasp.plan_candidates", "grasp.execute_pick", "grasp.dynamic_6d_cbf",
                          "perception.detect_scene", "perception.detect_open_vocab", "perception.track_6d_eskf",
                          "visual_servo.palm_follow_v14"}:
            return ""
        cam_id = (params or {}).get("cam_id") or "wrist_rgbd"
        return self.camera_unavailable_reason(cam_id, depth=plugin != "perception.detect_open_vocab")

    def read_camera_meta(self, cam_id: str = "wrist_rgbd", *, max_age_s: float | None = None) -> CameraFrameMeta | None:
        if self.sensor_daemon is not None:
            if cam_id in self.sensor_daemon.camera_warming or self.sensor_daemon.camera_switching(cam_id):
                return None
            ring = self.sensor_daemon.cam_rings.get(cam_id)
            if ring is not None:
                try:
                    return ring.read_latest_meta(max_age_s=max_age_s)
                except (TypeError, ValueError, BufferError):
                    return None
        ring = self._cam_rings.get(cam_id)
        if ring is not None:
            try:
                return ring.read_latest_meta(max_age_s=max_age_s)
            except (TypeError, ValueError, BufferError):
                return None
        return None

    def rebind_cameras(self, cameras: list[Any], *, skip_manual_bind: bool = False,
                       reuse_unchanged: bool = False) -> dict[str, Any]:
        """Hot-rebind live camera drivers & SHM rings in ReBotSensorDaemon without gateway restart."""
        if self.sensor_daemon is not None and hasattr(self.sensor_daemon, "rebind_cameras"):
            res = self.sensor_daemon.rebind_cameras(cameras, skip_manual_bind=skip_manual_bind,
                                                     reuse_unchanged=reuse_unchanged)
            # Even a retained stream may now have a different camera-to-TCP transform.
            with self.belief._lock:
                self.belief.camera_metas.clear()
            return res
        return {"ok": False, "error": "sensor_daemon_not_embedded"}

    def is_rt_connected(self) -> bool:
        if self.rt_daemon is not None:
            return bool(self._started)
        if self._rpc_client is not None:
            if self._rt_proc is not None and self._rt_proc.poll() is not None:
                return False
            return Path(self._rpc_client.socket_path).exists() and self._socket_path.exists()
        return False

    def _rpc_status(self, payload: dict[str, Any]) -> SafetyStatus:
        assert self._rpc_client is not None
        try:
            resp = self._rpc_client.call(payload)
        except TimeoutError as exc:
            raise RuntimeError(f"实时服务响应超时（{payload['op']}），请刷新确认实际状态") from exc
        except (OSError, ValueError) as exc:
            if self._rt_proc is not None and self._rt_proc.poll() is not None:
                raise RuntimeError("实时服务进程已退出，请重启 Hub") from exc
            raise RuntimeError(f"实时服务通信断开（{self._socket_path} 不可达），请检查服务") from exc
        if not resp.get("ok"):
            raise RuntimeError(str(resp.get("error", f"RT RPC '{payload.get('op')}' failed")))
        return SafetyStatus.model_validate(resp["status"])

    def write_obstacles(self, field: ObstacleField) -> None:
        if self.rt_daemon is not None and self.rt_daemon.shm_world is not None:
            self.rt_daemon.shm_world.write_obstacles(field)
        elif self._shm_world is not None:
            self._shm_world.write_obstacles(field)
        self.belief.update_obstacles(field)

    # ── Control Plane RPC wrappers ────────────────────────────────────────
    def get_safety_status(self) -> SafetyStatus:
        if self.rt_daemon is not None:
            return self.rt_daemon.get_safety_status()
        try:
            return self.live_safety_status()
        except (RuntimeError, ValueError) as exc:
            if self.backend_name == "real":
                return SafetyStatus(robot_id=self.robot_id, rt_connected=False, can_error=str(exc),
                                    active_mode=ControlMode.DISCONNECTED, estop_latched=True,
                                    estop_source="rt_rpc_unreachable")
            return SafetyStatus(robot_id=self.robot_id, rt_connected=False)

    def commission_right_wall(self, record: dict) -> SafetyStatus:
        if self.backend_name != "real":
            raise RuntimeError("仅真机版可提交现场验收")
        if self.rt_daemon is not None:
            status = self.rt_daemon.commission_right_wall(record)
        elif self._rpc_client is not None:
            status = self._rpc_status({"op": "commission_right_wall", "record": record})
        else:
            raise RuntimeError("实时服务未连接")
        if not status.right_wall_verified or status.right_wall_signature != record["signature"]:
            raise RuntimeError("实时服务未确认当前装配的验收记录，请刷新核对")
        self.belief.update_safety(status)
        return status

    def start_right_wall_brake_probe(self, stroke_rad: float = 0.24, speed_rad_s: float = 0.45) -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.start_right_wall_brake_probe(stroke_rad=stroke_rad, speed_rad_s=speed_rad_s)
        if self._rpc_client is not None:
            try:
                return self._rpc_client.call({
                    "op": "start_right_wall_brake_probe",
                    "stroke_rad": float(stroke_rad),
                    "speed_rad_s": float(speed_rad_s),
                })
            except (OSError, TimeoutError, ValueError, RuntimeError) as exc:
                return {"ok": False, "error": f"实时服务通讯失败: {exc}"}
        return {"ok": False, "error": "实时服务未连接"}

    def get_right_wall_brake_probe(self) -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.get_right_wall_brake_probe()
        if self._rpc_client is not None:
            try:
                return self._rpc_client.call({"op": "get_right_wall_brake_probe"})
            except (OSError, TimeoutError, ValueError, RuntimeError) as exc:
                return {"ok": False, "active": False, "done": False, "aborted": False, "reason": f"rpc_error: {exc}"}
        return {"ok": False, "active": False, "done": False, "aborted": False, "reason": "disconnected"}

    def stop_right_wall_brake_probe(self, reason: str = "stopped_by_caller") -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.stop_right_wall_brake_probe(reason)
        if self._rpc_client is not None:
            try:
                return self._rpc_client.call({"op": "stop_right_wall_brake_probe", "reason": str(reason)})
            except (OSError, TimeoutError, ValueError, RuntimeError) as exc:
                return {"ok": False, "active": False, "done": False, "aborted": False, "reason": f"rpc_error: {exc}"}
        return {"ok": False, "active": False, "done": False, "aborted": False, "reason": "disconnected"}

    def enable_motors(self) -> SafetyStatus:
        if self.rt_daemon is not None:
            st = self.rt_daemon.enable_motors()
        elif self._rpc_client is not None:
            st = self._rpc_status({"op": "enable"})
        else:
            raise RuntimeError("实时服务未连接")
        self.belief.update_safety(st)
        return st

    def disable_motors(self, *, confirm_viscous_disable: bool = False) -> SafetyStatus:
        self._stop_tcp_pivot_heartbeat()
        self.leases.revoke_all()
        if self.rt_daemon is not None:
            st = self.rt_daemon.disable_motors(confirm_viscous_disable=confirm_viscous_disable)
        elif self._rpc_client is not None:
            st = self._rpc_status({"op": "disable", "confirm_viscous_disable": bool(confirm_viscous_disable)})
        else:
            st = self.get_safety_status()
        self.belief.update_safety(st)
        return st

    def safe_home(self, disable_on_done: bool = False) -> SafetyStatus:
        self._stop_tcp_pivot_heartbeat()
        self.leases.revoke_all()
        if self.rt_daemon is not None:
            st = self.rt_daemon.request_safe_home(disable_on_done=disable_on_done)
        elif self._rpc_client is not None:
            st = self._rpc_status({"op": "safe_home", "disable_on_done": disable_on_done})
        else:
            st = self.get_safety_status()
        self.belief.update_safety(st)
        return st

    def live_safety_status(self) -> SafetyStatus:
        """Never substitute the default disabled status when deciding CAN ownership."""
        if self.rt_daemon is not None:
            return self.rt_daemon.get_safety_status()
        if self._rpc_client is None:
            raise RuntimeError("实时服务未连接")
        return self._rpc_status({"op": "status"})

    def _bus_request(self, op: str, **args: Any) -> SafetyStatus:
        if self.rt_daemon is not None:
            return getattr(self.rt_daemon, op)(**args)
        if self._rpc_client is None:
            raise RuntimeError("实时服务未连接")
        return self._rpc_status({"op": op, **args})

    def release_bus(self, *, setup: bool = False) -> SafetyStatus:
        if getattr(self._maintenance, "owner", None):
            raise RuntimeError("当前操作已持有 CAN 维护权")
        operation = uuid.uuid4().hex
        owner = owner_socket(operation)
        self._maintenance.owner = (operation, owner)
        try:
            st = self._bus_request("release_bus", operation=operation, setup=setup)
            if not st.bus_released or st.can_operation_id != operation or st.motors_enabled:
                raise RuntimeError("未确认 CAN 总线释放，已取消操作")
            self.belief.update_safety(st)
            return st
        except BaseException as exc:
            # Never start a scan/write after losing the acknowledgement.
            # If even status is unavailable, closing owner wakes the L0 reaper.
            try:
                if isinstance(exc.__cause__, (OSError, ValueError)):
                    current = self.live_safety_status()
                    if current.can_operation_id == operation:
                        self.reacquire_bus(failed_setup=setup)
            finally:
                owner.close()
                self._maintenance.owner = None
            raise

    def reacquire_bus(self, *, failed_setup: bool = False, expected_ifindex: int | None = None) -> SafetyStatus:
        active = getattr(self._maintenance, "owner", None)
        if not active:
            raise RuntimeError("当前操作没有 CAN 维护权")
        operation, owner = active
        try:
            try:
                st = self._bus_request("reacquire_bus", operation=operation, failed_setup=failed_setup,
                                       expected_ifindex=expected_ifindex)
            except RuntimeError as exc:
                if not isinstance(exc.__cause__, (OSError, ValueError)):
                    raise
                st = self.live_safety_status()
                if st.can_last_operation_id != operation or st.bus_released:
                    raise
            if st.bus_released or st.can_last_operation_id != operation:
                raise RuntimeError("实时服务未确认本次总线接管")
            self.belief.update_safety(st)
            if st.can_error and not failed_setup:
                raise RuntimeError(st.can_error)
            return st
        finally:
            owner.close()
            self._maintenance.owner = None

    def get_motor_telemetry_snapshot(self) -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.get_motor_telemetry_snapshot()
        if self._rpc_client is not None:
            return self._rpc_client.call({"op": "motor_telemetry"})
        return {"ok": False, "error": "no_rt_backend"}

    def get_calibration_runtime(self) -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.get_calibration_runtime()
        if self._rpc_client is not None:
            return self._rpc_client.call({"op": "get_calibration_runtime"})
        return {"ok": False, "error": "no_rt_backend"}

    def set_mit_gains(self, kp: list[float], kd_near: list[float], kd_far: list[float]) -> dict[str, Any]:
        if self.rt_daemon is not None:
            self.rt_daemon.set_mit_gains(kp, kd_near, kd_far)
            return {"ok": True}
        if self._rpc_client is not None:
            return self._rpc_client.call({"op": "set_mit_gains", "kp": kp, "kd_near": kd_near, "kd_far": kd_far})
        return {"ok": False, "error": "no_rt_backend"}

    def start_gravity_trim_probe(
        self,
        q_target: list[float],
        direction: int = 1,
        *,
        creep_speed_rad_s: float = 0.055,
        settle_timeout_s: float = 1.2,
        capture_s: float = 0.35,
        max_dev_rad: float = 0.09,
        kp_probe: list[float] | None = None,
        kd_probe: list[float] | None = None,
        expected_safety_epoch: int | None = None,
    ) -> dict[str, Any]:
        qt = [float(x) for x in q_target[:6]]
        if self.rt_daemon is not None:
            return self.rt_daemon.start_gravity_trim_probe(
                qt,
                int(direction),
                creep_speed_rad_s=float(creep_speed_rad_s),
                settle_timeout_s=float(settle_timeout_s),
                capture_s=float(capture_s),
                max_dev_rad=float(max_dev_rad),
                kp_probe=kp_probe,
                kd_probe=kd_probe,
                expected_safety_epoch=expected_safety_epoch,
            )
        if self._rpc_client is not None:
            payload: dict[str, Any] = {
                "op": "start_gravity_trim_probe",
                "q_target": qt,
                "direction": int(direction),
                "creep_speed_rad_s": float(creep_speed_rad_s),
                "settle_timeout_s": float(settle_timeout_s),
                "capture_s": float(capture_s),
                "max_dev_rad": float(max_dev_rad),
                "expected_safety_epoch": expected_safety_epoch,
            }
            if kp_probe is not None:
                payload["kp_probe"] = [float(x) for x in kp_probe[:6]]
            if kd_probe is not None:
                payload["kd_probe"] = [float(x) for x in kd_probe[:6]]
            return self._rpc_client.call(payload)
        return {"ok": False, "error": "no_rt_backend"}

    def get_gravity_trim_probe(self) -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.get_gravity_trim_probe()
        if self._rpc_client is not None:
            return self._rpc_client.call({"op": "get_gravity_trim_probe"})
        return {"ok": False, "active": False, "done": False, "error": "no_rt_backend"}

    def stop_gravity_trim_probe(self, reason: str = "stopped_by_caller") -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.stop_gravity_trim_probe(reason)
        if self._rpc_client is not None:
            return self._rpc_client.call({"op": "stop_gravity_trim_probe", "reason": str(reason)})
        return {"ok": False, "active": False, "done": False, "error": "no_rt_backend"}

    def set_deadman_required(self, required: bool) -> SafetyStatus:
        if self.rt_daemon is not None:
            with self.rt_daemon._state_lock:
                self.rt_daemon._deadman_required = bool(required)
            st = self.rt_daemon.get_safety_status()
        elif self._rpc_client is not None:
            st = self._rpc_status({"op": "set_deadman_required", "required": bool(required)})
        else:
            st = self.get_safety_status()
        self.belief.update_safety(st)
        return st

    def set_cbf_config(
        self,
        *,
        enabled: bool | None = None,
        safety_margin_m: float | None = None,
        alpha_gain: float | None = None,
    ) -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.set_cbf_config(
                enabled=enabled,
                safety_margin_m=safety_margin_m,
                alpha_gain=alpha_gain,
            )
        if self._rpc_client is not None:
            return self._rpc_client.call(
                {
                    "op": "set_cbf_config",
                    "enabled": enabled,
                    "safety_margin_m": safety_margin_m,
                    "alpha_gain": alpha_gain,
                }
            )
        return {"ok": False, "error": "no_rt_backend"}

    def set_tactile_config(
        self,
        *,
        enabled: bool | None = None,
        force_tier: str | None = None,
        **options,
    ) -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.set_tactile_config(enabled=enabled, force_tier=force_tier, **options)
        if self._rpc_client is not None:
            return self._rpc_client.call(
                {"op": "set_tactile_config", "enabled": enabled, "force_tier": force_tier, "options": options}
            )
        return {"ok": False, "error": "no_rt_backend"}

    def reload_tactile_calibration(self, version):
        if self.rt_daemon:
            return self.rt_daemon.reload_tactile_calibration(version)
        if self._rpc_client:
            return self._rpc_client.call(dict(op="reload_tactile_calibration", version=version))
        return {"ok": False}

    def capture_payload_baseline(self, session_id):
        return self._payload_capture(session_id, True)

    def estimate_and_apply_gravity_ff(self, session_id):
        return self._payload_capture(session_id, False)

    def _payload_capture(self, session_id, baseline):
        if self.rt_daemon is not None:
            return self.rt_daemon.payload_capture(session_id, baseline)
        if self._rpc_client:
            return self._rpc_client.call(
                dict(
                    op="capture_payload_baseline" if baseline else "estimate_and_apply_gravity_ff",
                    session_id=session_id,
                )
            )
        return {"ok": False, "error": "no_rt_backend"}

    def get_tactile_guard_status(self) -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.get_tactile_guard_status()
        if self._rpc_client is not None:
            return self._rpc_client.call({"op": "get_tactile_guard_status"}, timeout_s=0.04)
        return {"ok": False}

    def tare_tactile(self, *, preserve_verified: bool = True) -> dict[str, Any]:
        """Request sensor-owner thread tare without invalidating V13.1 pair verification."""
        sd = getattr(self, "sensor_daemon", None)
        if sd is None or not hasattr(sd, "request_tare"):
            return {"ok": False, "error": "no_sensor_daemon"}
        try:
            sd.request_tare(preserve_verified=preserve_verified)
            return {"ok": True}
        except TypeError:
            try:
                if preserve_verified:
                    return {"ok": False, "error": "preserve_verified_unsupported"}
                sd.request_tare()
                return {"ok": True}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def set_gripper_range(self, closed_deg: float, open_deg: float) -> dict[str, Any]:
        c_deg = float(closed_deg)
        o_deg = float(open_deg)
        if self.rt_daemon is not None:
            return self.rt_daemon.set_gripper_range(c_deg, o_deg)
        if self._rpc_client is not None:
            return self._rpc_client.call({"op": "set_gripper_range", "closed_deg": c_deg, "open_deg": o_deg})
        return {"ok": False, "error": "no_rt_backend"}

    def gripper_force_close(
        self,
        *,
        force_tier: str = "L4_standard",
        timeout_s: float = 4.5,
        close_torque_nm: float | None = None,
        hold_torque_nm: float | None = None,
        post_contact_close_rad: float | None = None,
    ) -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.gripper_force_close(
                force_tier=force_tier,
                timeout_s=timeout_s,
                close_torque_nm=close_torque_nm,
                hold_torque_nm=hold_torque_nm,
                post_contact_close_rad=post_contact_close_rad,
            )
        if self._rpc_client is not None:
            return self._rpc_client.call(
                {
                    "op": "gripper_force_close",
                    "force_tier": str(force_tier),
                    "timeout_s": float(timeout_s),
                    "close_torque_nm": close_torque_nm,
                    "hold_torque_nm": hold_torque_nm,
                    "post_contact_close_rad": post_contact_close_rad,
                }
            )
        return {"ok": False, "error": "no_rt_backend"}

    def gripper_force_status(self) -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.gripper_force_status()
        if self._rpc_client is not None:
            return self._rpc_client.call({"op": "gripper_force_status"})
        return {"ok": False, "active": False, "is_holding": False, "error": "no_rt_backend"}

    def gripper_force_release(self) -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.gripper_force_release()
        if self._rpc_client is not None:
            return self._rpc_client.call({"op": "gripper_force_release"})
        return {"ok": False, "error": "no_rt_backend"}

    def set_gripper_target(self, target_deg: float) -> dict[str, Any]:
        val = float(target_deg)
        if self.rt_daemon is not None:
            return self.rt_daemon.set_gripper_target(val)
        if self._rpc_client is not None:
            return self._rpc_client.call({"op": "set_gripper_target", "target_deg": val})
        return {"ok": False, "error": "no_rt_backend"}

    def assembly_update(self, action: str, profile: HardwareProfile | None = None):
        if self.rt_daemon is not None:
            result = self.rt_daemon.assembly_update(action, profile)
        elif self._rpc_client is not None:
            result = self._rpc_client.call({"op": "assembly_update", "action": action,
                "profile": profile.model_dump(mode="json") if profile else None}, timeout_s=15)
        else:
            raise RuntimeError("RT daemon unavailable")
        if not result.get("ok") or (profile and result.get("assembly_hash") != profile.primary_robot().assets.compiled_hash):
            raise RuntimeError(result.get("error") or "RT model hash mismatch")

    def reload_dynamics(
        self,
        urdf_path: str | Path,
        *,
        extra_payload_mass_kg: float | None = None,
        extra_payload_com_link6_m: list[float] | tuple[float, float, float] | None = None,
    ) -> dict[str, Any]:
        """Hot-reload L0 Pinocchio gravity/dynamics model in-process or over isolated .envs/rt RPC."""
        if self.rt_daemon is not None:
            return self.rt_daemon.reload_dynamics(
                urdf_path,
                extra_payload_mass_kg=extra_payload_mass_kg,
                extra_payload_com_link6_m=extra_payload_com_link6_m,
            )
        if self._rpc_client is not None:
            return self._rpc_client.call(
                {
                    "op": "reload_dynamics",
                    "urdf_path": str(urdf_path),
                    "extra_payload_mass_kg": extra_payload_mass_kg,
                    "extra_payload_com_link6_m": list(extra_payload_com_link6_m) if extra_payload_com_link6_m is not None else None,
                }
            )
        return {"ok": False, "error": "no_rt_backend"}

    def set_gravity_scale(
        self,
        gravity_ff_scale: list[float],
        *,
        gravity_ff_bias_nm: list[float] | None = None,
        gravity_payload_delta_inertial: list[float] | None = None,
        gravity_static_delta: list[float] | None = None,
        gravity_static_delta_hash: str | None = None,
        gravity_model_mode: str | None = None,
        gravity_static_base_cols: list[int] | None = None,
        gravity_static_base_params: list[float] | None = None,
        gravity_static_base_offset_nm: list[float] | None = None,
        gravity_static_base_hash: str | None = None,
        gravity_stale: bool | None = None,
        gravity_verified_digest: str | None = None,
        expected_safety_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Hot-reload calibrated gravity_ff_scale, bounded bias, payload delta, static delta, and static_base_v2 into L0 RT daemon."""
        svals = [float(x) for x in gravity_static_delta] if gravity_static_delta is not None else None
        vals = [float(x) for x in gravity_ff_scale[:6]]
        bvals = [float(x) for x in gravity_ff_bias_nm[:6]] if gravity_ff_bias_nm is not None else None
        pvals = [float(x) for x in gravity_payload_delta_inertial[:4]] if gravity_payload_delta_inertial is not None else None
        sb_cols = [int(x) for x in gravity_static_base_cols] if gravity_static_base_cols is not None else None
        sb_params = [float(x) for x in gravity_static_base_params] if gravity_static_base_params is not None else None
        sb_off = [float(x) for x in gravity_static_base_offset_nm[:6]] if gravity_static_base_offset_nm is not None else None
        if self.rt_daemon is not None:
            return self.rt_daemon.set_gravity_scale(
                vals,
                gravity_ff_bias_nm=bvals,
                gravity_payload_delta_inertial=pvals,
                gravity_static_delta=svals,
                gravity_static_delta_hash=gravity_static_delta_hash,
                gravity_model_mode=gravity_model_mode,
                gravity_static_base_cols=sb_cols,
                gravity_static_base_params=sb_params,
                gravity_static_base_offset_nm=sb_off,
                gravity_static_base_hash=gravity_static_base_hash,
                gravity_stale=gravity_stale,
                gravity_verified_digest=gravity_verified_digest,
                expected_safety_epoch=expected_safety_epoch,
            )
        if self._rpc_client is not None:
            payload: dict[str, Any] = {
                "op": "set_gravity_scale",
                "gravity_ff_scale": vals,
                "gravity_stale": gravity_stale,
                "expected_safety_epoch": expected_safety_epoch,
            }
            if bvals is not None:
                payload["gravity_ff_bias_nm"] = bvals
            if pvals is not None:
                payload["gravity_payload_delta_inertial"] = pvals
            if svals is not None:
                payload["gravity_static_delta"] = svals
                payload["gravity_static_delta_hash"] = str(gravity_static_delta_hash or "")
            if gravity_model_mode is not None:
                payload["gravity_model_mode"] = str(gravity_model_mode)
            if sb_cols is not None:
                payload["gravity_static_base_cols"] = sb_cols
            if sb_params is not None:
                payload["gravity_static_base_params"] = sb_params
            if sb_off is not None:
                payload["gravity_static_base_offset_nm"] = sb_off
            if gravity_static_base_hash is not None:
                payload["gravity_static_base_hash"] = str(gravity_static_base_hash)
            if gravity_verified_digest is not None:
                payload["gravity_verified_digest"] = str(gravity_verified_digest)
            return self._rpc_client.call(payload)
        return {"ok": False, "error": "no_rt_backend"}

    def set_dynamics_model(self, **kwargs: Any) -> dict[str, Any]:
        """Hot-reload two-stage static_base_v2 + Stage-2 SDP inertias/friction and runtime FF toggles into L0 RT daemon."""
        if self.rt_daemon is not None:
            return self.rt_daemon.set_dynamics_model(**kwargs)
        if self._rpc_client is not None:
            payload = {"op": "set_dynamics_model"}
            payload.update(kwargs)
            return self._rpc_client.call(payload)
        return {"ok": False, "error": "no_rt_backend"}

    def reload_handeye(self, cam_id: str | None = None) -> None:
        if self.sensor_daemon is not None:
            self.sensor_daemon.reload_handeye(cam_id)

    def set_free_teach(self, active: bool, *, holder: str = "kinesthetic_teach", require_enabled: bool = False,
                       expected_safety_epoch: int | None = None) -> SafetyStatus:
        """Enter or exit L0 zero-stiffness gravity-compensated FREE_TEACH mode."""
        if active:
            st_cur = self.get_safety_status()
            if not st_cur.motors_enabled:
                if require_enabled:
                    raise RuntimeError("电机已失能，禁止自动使能")
                self.enable_motors()
            lease = self.acquire_motion_lease(holder, ControlMode.FREE_TEACH, auto_enable_in_sim=True,
                                              expected_safety_epoch=expected_safety_epoch)
            self._free_teach_lease_id = lease.lease_id
            st = self.get_safety_status()
        else:
            ft_lid = getattr(self, "_free_teach_lease_id", None)
            # A missing ID must never mean "release whichever controller is active".
            st = self.release_motion_lease(ft_lid) if ft_lid else self.get_safety_status()
            self._free_teach_lease_id = None
        self.belief.update_safety(st)
        return st

    def set_cartesian_impedance(
        self,
        active: bool,
        *,
        config: dict[str, Any] | None = None,
        holder: str = "cartesian_impedance",
    ) -> dict[str, Any]:
        """Enter or exit L0 6-DoF Cartesian impedance / damped-gravity mode."""
        if active:
            st_cur = self.get_safety_status()
            if not st_cur.motors_enabled:
                self.enable_motors()
            if config:
                self.update_cartesian_impedance(config, recenter=False)
            lease = self.acquire_motion_lease(holder, ControlMode.CARTESIAN_IMPEDANCE, auto_enable_in_sim=True)
            self._cart_imp_lease_id = lease.lease_id
            try:
                if config:
                    self.update_cartesian_impedance(config, recenter=False)
            except Exception:
                self._cart_imp_lease_id = None
                self.release_motion_lease(lease.lease_id)
                raise
            st = self.get_safety_status()
        else:
            imp_lid = getattr(self, "_cart_imp_lease_id", None)
            self._cart_imp_lease_id = None
            st = self.release_motion_lease(imp_lid)
        self.belief.update_safety(st)
        return self.get_cartesian_impedance_status()

    def update_cartesian_impedance(
        self,
        config: dict[str, Any],
        *,
        recenter: bool = False,
    ) -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.set_cartesian_impedance_config(config, recenter=bool(recenter))
        if self._rpc_client is not None:
            return self._rpc_client.call(
                {
                    "op": "set_cartesian_impedance_config",
                    "config": dict(config),
                    "recenter": bool(recenter),
                }
            )
        return {"ok": False, "error": "no_rt_backend"}

    def recenter_cartesian_impedance(self) -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.recenter_cartesian_impedance()
        if self._rpc_client is not None:
            return self._rpc_client.call({"op": "recenter_cartesian_impedance"})
        return {"ok": False, "error": "no_rt_backend"}

    def get_cartesian_impedance_status(self) -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.get_cartesian_impedance_status()
        if self._rpc_client is not None:
            try:
                return self._rpc_client.call({"op": "get_cartesian_impedance_status"})
            except (OSError, TimeoutError, ValueError):
                pass
        return {"ok": False, "active": False, "error": "no_rt_backend"}

    def _start_tcp_pivot_heartbeat(self, lease_id: str) -> None:
        self._stop_tcp_pivot_heartbeat()
        if not lease_id:
            return
        stop_evt = threading.Event()

        def _hb_loop() -> None:
            started_mono = time.monotonic()
            while not stop_evt.is_set() and not self._stop_evt.is_set():
                if (time.monotonic() - started_mono) >= 0.6:
                    try:
                        js = self.read_joint_state()
                    except Exception:
                        js = None
                    if js is not None and js.active_mode != ControlMode.TCP_PIVOT:
                        break
                try:
                    self.send_rt_command(
                        RTCommandPacket(
                            robot_id=self.robot_id,
                            lease_id=lease_id,
                            mode=ControlMode.TCP_PIVOT,
                            armed=True,
                        )
                    )
                except Exception:
                    pass
                stop_evt.wait(timeout=0.20)

        t = threading.Thread(target=_hb_loop, daemon=True, name="rebot-tcp-pivot-hb")
        with self._tcp_pivot_hb_lock:
            self._tcp_pivot_hb_stop = stop_evt
            self._tcp_pivot_hb_thread = t
        t.start()

    def _stop_tcp_pivot_heartbeat(self) -> None:
        with self._tcp_pivot_hb_lock:
            stop_evt = self._tcp_pivot_hb_stop
            t = self._tcp_pivot_hb_thread
            self._tcp_pivot_hb_stop = None
            self._tcp_pivot_hb_thread = None
        if stop_evt is not None:
            stop_evt.set()
        if t is not None and t is not threading.current_thread():
            t.join(timeout=0.5)

    def set_tcp_pivot(
        self,
        active: bool,
        *,
        config: dict[str, Any] | None = None,
        holder: str = "tcp_pivot",
    ) -> dict[str, Any]:
        """Enter or exit L0 200 Hz closed-loop fixed-TCP multi-pose mode."""
        if active:
            st_cur = self.get_safety_status()
            if not st_cur.motors_enabled:
                self.enable_motors()
            if config:
                self.update_tcp_pivot(config, recenter=False)
            lease = self.acquire_motion_lease(holder, ControlMode.TCP_PIVOT, auto_enable_in_sim=True)
            self._tcp_pivot_lease_id = lease.lease_id
            self._start_tcp_pivot_heartbeat(lease.lease_id)
            try:
                if config:
                    self.update_tcp_pivot(config, recenter=False)
            except Exception:
                self._stop_tcp_pivot_heartbeat()
                self._tcp_pivot_lease_id = None
                self.release_motion_lease(lease.lease_id)
                raise
            st = self.get_safety_status()
        else:
            self._stop_tcp_pivot_heartbeat()
            piv_lid = getattr(self, "_tcp_pivot_lease_id", None)
            self._tcp_pivot_lease_id = None
            st = self.release_motion_lease(piv_lid)
        self.belief.update_safety(st)
        return self.get_tcp_pivot_status()

    def update_tcp_pivot(
        self,
        config: dict[str, Any],
        *,
        recenter: bool = False,
    ) -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.set_tcp_pivot_config(config, recenter=bool(recenter))
        if self._rpc_client is not None:
            return self._rpc_client.call(
                {
                    "op": "set_tcp_pivot_config",
                    "config": dict(config),
                    "recenter": bool(recenter),
                }
            )
        return {"ok": False, "error": "no_rt_backend"}

    def recenter_tcp_pivot(self) -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.recenter_tcp_pivot()
        if self._rpc_client is not None:
            return self._rpc_client.call({"op": "recenter_tcp_pivot"})
        return {"ok": False, "error": "no_rt_backend"}

    def toggle_tcp_pivot_pause(self, running: bool | None = None) -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.toggle_tcp_pivot_pause(running=running)
        if self._rpc_client is not None:
            return self._rpc_client.call({"op": "toggle_tcp_pivot_pause", "running": running})
        return {"ok": False, "error": "no_rt_backend"}

    def stop_tcp_pivot(self, *, return_to_anchor: bool = True) -> dict[str, Any]:
        self._tcp_pivot_lease_id = None
        if not return_to_anchor:
            self._stop_tcp_pivot_heartbeat()
        if self.rt_daemon is not None:
            return self.rt_daemon.stop_tcp_pivot(return_to_anchor=bool(return_to_anchor))
        if self._rpc_client is not None:
            return self._rpc_client.call({"op": "stop_tcp_pivot", "return_to_anchor": bool(return_to_anchor)})
        return {"ok": False, "error": "no_rt_backend"}

    def get_tcp_pivot_status(self) -> dict[str, Any]:
        if self.rt_daemon is not None:
            return self.rt_daemon.get_tcp_pivot_status()
        if self._rpc_client is not None:
            try:
                return self._rpc_client.call({"op": "get_tcp_pivot_status"})
            except (OSError, TimeoutError, ValueError):
                pass
        return {"ok": False, "active": False, "error": "no_rt_backend"}

    def trigger_estop(self, source: str = "hub") -> SafetyStatus:
        self._stop_tcp_pivot_heartbeat()
        self.leases.revoke_all()
        if self.rt_daemon is not None:
            st = self.rt_daemon.trigger_estop(source=source)
        elif self._rpc_client is not None:
            st = self._rpc_status({"op": "estop", "source": source})
        else:
            st = self.get_safety_status()
        self.belief.update_safety(st)
        return st

    def clear_estop(self) -> SafetyStatus:
        if self.rt_daemon is not None:
            st = self.rt_daemon.clear_estop()
        elif self._rpc_client is not None:
            st = self._rpc_status({"op": "clear_estop"})
        else:
            st = self.get_safety_status()
        if st.rt_connected and not st.estop_latched and not st.m6_fault_latched and not st.active_lease.lease_id:
            self.leases.revoke_all()
            self.dynamic_preflight = None
        self.belief.update_safety(st)
        return st

    def acquire_motion_lease(
        self,
        holder: str,
        mode: ControlMode,
        *,
        auto_enable_in_sim: bool = True,
        expected_safety_epoch: int | None = None,
    ) -> LeaseInfo:
        from rebot_contracts.workspace import motion_scope, MotionSafetyScope
        st = self.get_safety_status()
        # Some simulated plugins release their stream before the simulated plant settles.
        # Never queue a deferred operator command on physical hardware.
        if self.backend_name in ("mock", "mujoco") and motion_scope(holder) == MotionSafetyScope.NORMAL:
            deadline = time.monotonic() + 2.
            while (st.motion_safety_scope != "normal" and not st.active_lease.lease_id
                   and st.active_mode == ControlMode.HOLD_GRAVITY and time.monotonic() < deadline):
                time.sleep(.01)
                st = self.get_safety_status()
        if not st.motors_enabled and auto_enable_in_sim and self.backend_name in ("mock", "mujoco"):
            self.enable_motors()
        if self.rt_daemon is not None:
            try:
                lease = self.rt_daemon.acquire_lease(holder, mode, motion_scope(holder),
                                                      expected_safety_epoch=expected_safety_epoch)
            except RuntimeError as exc:
                msg = str(exc)
                if "Lease currently held by " in msg:
                    raise RuntimeError(f"{msg}（运动租约正在被占用，请先退出对应控制模式再试）") from exc
                raise
            self.leases.acquire(holder, mode, lease_id=lease.lease_id, force=True)
            return lease
        if self._rpc_client is not None:
            resp = self._rpc_client.call({"op": "acquire_lease", "holder": holder, "mode": int(mode),
                                          "scope": motion_scope(holder).value,
                                          "expected_safety_epoch": expected_safety_epoch})
            if not resp.get("ok"):
                err_msg = str(resp.get("error", "acquire_lease failed"))
                if "Lease currently held by " in err_msg:
                    err_msg = f"{err_msg}（运动租约正在被占用，请先退出对应控制模式再试）"
                raise RuntimeError(err_msg)
            lease = LeaseInfo.model_validate(resp["lease"])
            self.leases.acquire(holder, mode, lease_id=lease.lease_id, force=True)
            return lease
        return self.leases.acquire(holder, mode)

    def release_motion_lease(self, lease_id: str | None = None) -> SafetyStatus:
        self.leases.release(lease_id)
        if self.rt_daemon is not None:
            return self.rt_daemon.release_lease(lease_id)
        if self._rpc_client is not None:
            return self._rpc_status({"op": "release_lease", "lease_id": lease_id})
        return self.get_safety_status()

    def send_rt_command(self, cmd: RTCommandPacket) -> None:
        with self._cmd_lock:
            if cmd.lease_id:
                try:
                    self.leases.heartbeat(cmd.lease_id)
                except Exception:
                    pass
            self._hb_seq += 1
            cmd.heartbeat_seq = self._hb_seq
            cmd.monotonic_ns = time.monotonic_ns()
            if self.rt_daemon is not None and self.rt_daemon.shm_cmd is not None:
                self.rt_daemon.shm_cmd.write(cmd)
            elif self._shm_cmd is not None:
                self._shm_cmd.write(cmd)

    def home_joints_rad(self) -> list[float]:
        """Return the profile HOME joint pose (6 joints, rad) with a safe built-in fallback."""
        robot = self.profile.primary_robot()
        return [float(v) for v in (robot.home_joints_rad or [0.0, 0.35, 0.37, 0.0, 0.0, 0.0])[:6]]

    def move_to_home_smooth(
        self,
        *,
        holder: str = "move_to_home",
        max_speed_rad_s: float = 0.30,
        skip_tol_rad: float = 0.02,
        arrival_tol_rad: float = 0.06,
        dt_s: float = 0.02,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Drive the arm to the profile HOME pose along a cosine-eased joint path.

        Waypoints are time-parameterised at ``dt_s`` so every step stays below the
        speed cap (one substep per waypoint): the arm accelerates and decelerates
        smoothly with zero velocity at both ends instead of jumping to constant speed.
        Skips motion when already within ``skip_tol_rad`` and requires physical arrival
        before releasing the TRAJ_TRACK lease (the daemon then falls back to HOLD_GRAVITY).
        ``arrival_tol_rad`` is deliberately loose (~3.4 deg): callers such as Cartesian
        impedance capture the equilibrium from the measured pose, so HOME only has to be
        reached approximately while residual MIT tracking offsets must not block startup.
        """
        q_home = np.asarray(self.home_joints_rad(), dtype=np.float64)
        base: dict[str, Any] = {"home_joints_rad": [round(float(v), 5) for v in q_home], "moved": False}
        js = self.read_joint_state()
        if js is None:
            return {**base, "ok": False, "arrived": False, "error": "joint_state_unavailable"}
        q_cur = np.asarray(js.q_act_rad[:6], dtype=np.float64)
        max_disp = float(np.max(np.abs(q_home - q_cur)))
        base["start_err_rad"] = round(max_disp, 4)
        if max_disp <= skip_tol_rad:
            return {**base, "ok": True, "arrived": True, "final_joint_err_rad": round(max_disp, 4)}

        speed_cap = max(0.05, min(float(max_speed_rad_s), 0.60))
        v_peak = 0.95 * speed_cap
        duration_s = max(0.8, float(np.pi) * max_disp / (2.0 * v_peak))
        n_steps = int(np.ceil(duration_s / dt_s))
        s = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, n_steps + 1) / n_steps)
        waypoints = [[float(v) for v in (q_cur + si * (q_home - q_cur))] for si in s]
        res = self.stream_joint_trajectory(
            waypoints,
            gripper_deg=float(js.gripper_deg),
            holder=holder,
            mode=ControlMode.TRAJ_TRACK,
            max_speed_rad_s=speed_cap,
            dt_s=dt_s,
            cancel_event=cancel_event,
            wait_for_arrival=True,
            arrival_tol_rad=arrival_tol_rad,
            wait_in_mock=True,
            require_arrival=True,
            check_gripper_arrival=False,
        )
        return {**base, **res, "moved": True, "duration_s": round(duration_s, 2)}

    def stream_joint_trajectory(
        self,
        q_waypoints: list[list[float]],
        *,
        gripper_deg: float | list[float] = 285.2,
        holder: str = "task_graph",
        mode: ControlMode = ControlMode.TRAJ_TRACK,
        max_speed_rad_s: float = 0.45,
        cbf_enabled: bool = False,
        tactile_guard_enabled: bool = False,
        tactile_force_tier: str = "",
        exempt_center_m: tuple[float, float, float] | None = None,
        dt_s: float = 0.02,
        dry_run: bool = False,
        cancel_event: threading.Event | None = None,
        pause_event: threading.Event | None = None,
        on_progress: Callable[[int, int], None] | None = None,
        waypoint_intervals_s: list[float] | None = None,
        wait_for_arrival: bool = True,
        arrival_tol_rad: float = 0.05,
        wait_in_mock: bool = False,
        require_arrival: bool = False,
        check_gripper_arrival: bool = True,
        send_vel_ff: bool = False,
        validate_stop_preview: bool = False,
        expected_safety_epoch: int | None = None,
        require_settled: bool = False,
        record_out: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Stream smooth joint waypoints to L0 paced by physical speed limits and wait for convergence before releasing lease."""
        if not q_waypoints:
            return {"ok": True, "steps": 0, "dry_run": dry_run, "arrived": True, "final_joint_err_rad": 0.0}
        if any(len(row) != 6 for row in q_waypoints):
            raise ValueError("每个轨迹点必须包含六个关节角")
        q_waypoints_snap = [[float(v) for v in row] for row in q_waypoints]
        if not np.isfinite(q_waypoints_snap).all() or not np.isfinite([max_speed_rad_s, dt_s]).all() or dt_s <= 0:
            raise ValueError("轨迹包含无效关节角、速度或周期")
        if isinstance(gripper_deg, list) and len(gripper_deg) != len(q_waypoints_snap):
            raise ValueError("夹爪序列必须与轨迹等长")
        if not np.isfinite(gripper_deg).all():
            raise ValueError("夹爪角度无效")

        def safety_abort(steps):
            status = self.get_safety_status()
            return {"ok": False, "steps": steps, "arrived": False, "error": "estop_or_m6_latched",
                    "safety": {"reason": status.estop_source or status.m6_reason,
                               "details": status.right_guard_details}}

        def epoch_changed(js_state: JointState | None = None):
            if expected_safety_epoch is None:
                return False
            if js_state is not None and js_state.safety_fault_epoch > 0:
                return js_state.safety_fault_epoch != expected_safety_epoch
            return self.get_safety_status().safety_fault_epoch != expected_safety_epoch

        def epoch_abort(steps):
            status = self.get_safety_status()
            if status.estop_latched or status.m6_fault_latched:
                return safety_abort(steps)
            return {"ok": False, "steps": steps, "arrived": False, "error": "safety_epoch_changed"}

        start = self.read_joint_state()
        if self.backend_name == "real" and not dry_run and (start is None or not start.motors_enabled
                or not 0 <= time.monotonic_ns() - start.monotonic_ns <= 100_000_000):
            return {"ok": False, "arrived": False, "steps": 0, "error": "缺少实测起点"}
        self.belief.set_shadow_trajectory(q_waypoints_snap)
        if dry_run:
            return {"ok": True, "steps": len(q_waypoints_snap), "dry_run": True, "arrived": True, "final_joint_err_rad": 0.0}

        speed_cap = max(0.05, min(float(max_speed_rad_s), 1.0))
        if cancel_event is not None and cancel_event.is_set():
            return {"ok": False, "steps": 0, "arrived": False, "error": "cancelled"}

        dynamic = holder == "dynamic_sdp_sysid"
        is_fast_mock = self.backend_name == "mock" and not wait_in_mock and not dynamic
        use_isolated_dynamic_streamer = (
            dynamic
            and self.rt_daemon is None
            and self._shm_cmd is not None
            and self._shm_state is not None
            and not is_fast_mock
            and pause_event is None
            and on_progress is None
            and waypoint_intervals_s is None
            and not isinstance(gripper_deg, list)
        )
        if use_isolated_dynamic_streamer:
            if abs(dt_s - 0.02) > 1e-9:
                return {"ok": False, "error": "dynamic_period_invalid", "steps": 0, "arrived": False}
            return self._stream_dynamic_isolated(
                q_waypoints_snap,
                gripper_deg=float(gripper_deg),
                holder=holder,
                mode=mode,
                speed_cap=speed_cap,
                dt_s=dt_s,
                protected=False,
                send_vel_ff=send_vel_ff,
                wait_for_arrival=wait_for_arrival,
                arrival_tol_rad=arrival_tol_rad,
                require_arrival=require_arrival,
                check_gripper_arrival=check_gripper_arrival,
                expected_safety_epoch=expected_safety_epoch,
                cancel_event=cancel_event,
                record_out=record_out,
                safety_abort=safety_abort,
                epoch_abort=epoch_abort,
            )

        lease = self.acquire_motion_lease(holder, mode, expected_safety_epoch=expected_safety_epoch)
        executed = 0
        arrived = False
        last_joint_err = float("inf")
        last_grip_err = float("inf")
        try:
            # Expand sparse waypoints to respect real max_speed_rad_s on real/mujoco backends
            # while keeping mock tests fast and deterministic unless wait_in_mock=True is requested
            grip_seq = isinstance(gripper_deg, list)
            def _read_joint_state_checked(attempts: int = 3, sleep_s: float = 0.003) -> JointState | None:
                js_res = None
                for i in range(max(1, int(attempts))):
                    js_res = self.read_joint_state()
                    if js_res is not None and (expected_safety_epoch is None or js_res.safety_fault_epoch > 0):
                        return js_res
                    if i + 1 < attempts and sleep_s > 0.0:
                        time.sleep(sleep_s)
                return None

            st0 = self.read_joint_state() if is_fast_mock else _read_joint_state_checked()
            if self.backend_name == "real" and (st0 is None or not st0.motors_enabled
                    or not 0 <= time.monotonic_ns() - st0.monotonic_ns <= 100_000_000):
                return {"ok": False, "steps": 0, "arrived": False, "error": "missing_joint_state"}
            q_prev = np.asarray(st0.q_act_rad, dtype=np.float64) if st0 is not None else np.asarray(q_waypoints_snap[0][:6], dtype=np.float64)
            grip_prev = float(st0.gripper_deg) if st0 is not None else float(gripper_deg[0] if grip_seq else gripper_deg)
            last_q = q_waypoints_snap[-1][:6]
            last_g = float(gripper_deg[-1] if grip_seq else gripper_deg)
            last_lease_check_mono = time.monotonic()

            def _check_lease_lost(steps: int, js_state: JointState | None, *, force: bool = False) -> dict[str, Any] | None:
                nonlocal last_lease_check_mono
                if is_fast_mock:
                    return None
                now_lc = time.monotonic()
                if (
                    not force
                    and js_state is not None
                    and js_state.active_mode == mode
                    and js_state.motors_enabled
                    and not js_state.estop_latched
                    and not js_state.m6_fault_latched
                    and (
                        expected_safety_epoch is None
                        or (js_state.safety_fault_epoch > 0 and js_state.safety_fault_epoch == expected_safety_epoch)
                    )
                ):
                    return None
                need_check = (
                    force
                    or (js_state is not None and js_state.active_mode != mode and steps >= 2)
                    or (now_lc - last_lease_check_mono) >= 0.25
                )
                if not need_check:
                    return None
                last_lease_check_mono = now_lc
                st_lease = self.get_safety_status()
                if st_lease.estop_latched or st_lease.m6_fault_latched:
                    return safety_abort(steps)
                if st_lease.active_lease.lease_id != lease.lease_id:
                    if getattr(st_lease, "watchdog_tripped", False):
                        return {"ok": False, "steps": steps, "arrived": False, "error": "watchdog_tripped"}
                    return {"ok": False, "steps": steps, "arrived": False, "error": "lease_lost"}
                return None

            def hold_while_paused():
                # Freeze a single measured pose. Following new measurements
                # on every heartbeat lets the target drift with the arm.
                hold_cmd = None
                while pause_event is not None and pause_event.is_set():
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    measured = self.read_joint_state() if is_fast_mock else _read_joint_state_checked()
                    if epoch_changed(measured):
                        return epoch_abort(executed)
                    if measured is None or (self.backend_name == "real" and (
                        not measured.motors_enabled
                        or not 0 <= time.monotonic_ns() - measured.monotonic_ns <= 100_000_000
                    )):
                        return {"ok": False, "steps": executed, "arrived": False, "error": "missing_joint_state"}
                    if measured.estop_latched or measured.m6_fault_latched:
                        return safety_abort(executed)
                    if self.get_safety_status().active_lease.lease_id != lease.lease_id:
                        return {"ok": False, "steps": executed, "arrived": False, "error": "lease_lost"}
                    if hold_cmd is None:
                        hold_cmd = RTCommandPacket(
                            robot_id=self.robot_id, lease_id=lease.lease_id, mode=mode,
                            q_des_rad=list(measured.q_act_rad[:6]), dq_des_rad_s=[0.0] * 6,
                            gripper_deg=float(measured.gripper_deg), max_speed_rad_s=speed_cap,
                            cbf_enabled=bool(cbf_enabled), tactile_guard_enabled=bool(tactile_guard_enabled),
                            tactile_force_tier=str(tactile_force_tier), exempt_grasp_center_m=exempt_center_m,
                            armed=True,
                        )
                    self.send_rt_command(hold_cmd)
                    if cancel_event is None:
                        time.sleep(dt_s)
                    elif cancel_event.wait(dt_s):
                        break
                return None

            next_send = time.monotonic()
            for idx, q in enumerate(q_waypoints_snap):
                if tactile_guard_enabled and tactile_force_tier=="auto" and self.backend_name=="real":
                    guard=self.get_tactile_guard_status()
                    if not guard.get("session_id") or guard.get("phase")!="HOLDING":
                        return {"ok":False,"steps":executed,"arrived":False,"error":"tactile_hold_lost"}
                if cancel_event is not None and cancel_event.is_set():
                    break
                if waypoint_intervals_s is not None:
                    lease_err = _check_lease_lost(executed, None, force=True)
                    if lease_err is not None:
                        return lease_err
                q_arr = np.asarray(q[:6], dtype=np.float64)
                g_cur = float(gripper_deg[min(idx, len(gripper_deg) - 1)] if grip_seq else gripper_deg)
                seg_disp = float(np.max(np.abs(q_arr - q_prev)))
                substeps = 1 if is_fast_mock else max(1, int(np.ceil(seg_disp / max(speed_cap * dt_s, 1e-4))))
                if dynamic:
                    if abs(dt_s - .02) > 1e-9 or waypoint_intervals_s is not None:
                        return {"ok": False, "error": "dynamic_period_invalid", "steps": executed}
                    if idx == 0:
                        # A reference begins at rest. Never derive an initial velocity
                        # from the difference between sensed and commanded positions.
                        if seg_disp > .06:
                            return {"ok": False, "error": "dynamic_start_mismatch", "steps": 0}
                        q_prev = q_arr
                    elif seg_disp > speed_cap * dt_s + 1e-8:
                        return {"ok": False, "error": "dynamic_speed_limit", "steps": executed}
                    substeps = 1
                period = dt_s
                if waypoint_intervals_s is not None:
                    duration = max(0.005, waypoint_intervals_s[idx], seg_disp / speed_cap,
                                   abs(g_cur - grip_prev) / 360.0)
                    substeps = max(1, int(np.ceil(duration / dt_s)))
                    period = duration / substeps
                # Never truncate interpolation: that would violate the commanded speed.
                dq_sub = (
                    np.clip((q_arr - q_prev) / max(substeps * period, 1e-3), -speed_cap, speed_cap)
                    if send_vel_ff
                    else np.zeros(6, dtype=np.float64)
                )
                for s_i in range(1, substeps + 1):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    js_chk = self.read_joint_state() if is_fast_mock else _read_joint_state_checked()
                    if epoch_changed(js_chk):
                        return epoch_abort(executed)
                    alpha = s_i / float(substeps)
                    q_interp = (1.0 - alpha) * q_prev + alpha * q_arr
                    if pause_event is not None and pause_event.is_set():
                        failure = hold_while_paused()
                        if failure:
                            return failure
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    if waypoint_intervals_s is not None and self.backend_name == "real" and (
                        js_chk is None or not js_chk.motors_enabled
                        or not 0 <= time.monotonic_ns() - js_chk.monotonic_ns <= 100_000_000
                    ):
                        return {"ok": False, "steps": executed, "arrived": False, "error": "missing_joint_state"}
                    if js_chk is not None:
                        if js_chk.estop_latched or js_chk.m6_fault_latched:
                            return safety_abort(executed)
                    else:
                        st = self.get_safety_status()
                        if st.estop_latched or st.m6_fault_latched:
                            return safety_abort(executed)
                    lease_err = _check_lease_lost(executed, js_chk)
                    if lease_err is not None:
                        return lease_err
                    cmd = RTCommandPacket(
                        robot_id=self.robot_id,
                        lease_id=lease.lease_id,
                        mode=mode,
                        q_des_rad=[float(v) for v in q_interp],
                        dq_des_rad_s=[float(v) for v in dq_sub],
                        gripper_deg=grip_prev + alpha * (g_cur - grip_prev) if waypoint_intervals_s is not None else g_cur,
                        max_speed_rad_s=speed_cap,
                        cbf_enabled=bool(cbf_enabled),
                        tactile_guard_enabled=bool(tactile_guard_enabled),
                        tactile_force_tier=str(tactile_force_tier),
                        exempt_grasp_center_m=exempt_center_m,
                        armed=True,
                    )
                    self.send_rt_command(cmd)
                    executed += 1
                    delay = period
                    if dynamic:
                        # Monotonic cadence without compressing a missed period into a burst.
                        sent = cmd.monotonic_ns * 1e-9
                        next_send = max(next_send + period, sent + .95 * period)
                        delay = max(0., next_send - time.monotonic())
                    if cancel_event is None:
                        time.sleep(delay)
                    elif cancel_event.wait(delay):
                        break
                if cancel_event is not None and cancel_event.is_set():
                    break
                grip_prev = g_cur
                q_prev = q_arr
                last_q = [float(v) for v in q_arr]
                last_g = g_cur
                if on_progress is not None:
                    try:
                        on_progress(idx + 1, len(q_waypoints_snap))
                    except Exception:
                        pass

            # Hold lease streaming final target until physical arm settles near goal (prevents premature lease drop!)
            if wait_for_arrival and not is_fast_mock and (cancel_event is None or not cancel_event.is_set()):
                wait_start = time.monotonic()
                base_wait_s = min(6.0, max(2.0, 2.5 / speed_cap))
                max_wait_s = base_wait_s
                initial_joint_err: float | None = None
                best_joint_err = float("inf")
                best_grip_err = float("inf")
                last_progress_mono = wait_start
                last_grip_progress_mono = wait_start
                goal_arr = np.asarray(last_q, dtype=np.float64)
                # Jog endpoints are immediately eligible to become calibration data.
                # A 4° transit tolerance can record the moving jaw before the stop.
                calibrating_grip = holder == "calib_gripper_jog"
                jog_sample = None
                while True:
                    now_wait = time.monotonic()
                    if now_wait >= wait_start + base_wait_s:
                        if now_wait >= wait_start + max_wait_s:
                            break
                        if (now_wait - last_progress_mono) > 3.0:
                            break
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    if pause_event is not None and pause_event.is_set():
                        paused_at = time.monotonic()
                        failure = hold_while_paused()
                        if failure:
                            return failure
                        paused_dur = time.monotonic() - paused_at
                        wait_start += paused_dur
                        last_progress_mono += paused_dur
                        last_grip_progress_mono += paused_dur
                        next_send = time.monotonic()
                        continue
                    js = _read_joint_state_checked()
                    if epoch_changed(js):
                        return epoch_abort(executed)
                    if js is not None:
                        if js.estop_latched or js.m6_fault_latched:
                            return safety_abort(executed)
                    else:
                        st_saf = self.get_safety_status()
                        if st_saf.estop_latched or st_saf.m6_fault_latched:
                            return safety_abort(executed)
                    lease_err = _check_lease_lost(executed, js)
                    if lease_err is not None:
                        return lease_err
                    if self.backend_name == "real" and (js is None or not js.motors_enabled
                            or not 0 <= time.monotonic_ns() - js.monotonic_ns <= 100_000_000):
                        return {"ok": False, "steps": executed, "arrived": False, "error":"missing_joint_state"}
                    if js is not None:
                        last_joint_err = float(np.max(np.abs(np.asarray(js.q_act_rad, dtype=np.float64) - goal_arr)))
                        last_grip_err = abs(float(js.gripper_deg) - last_g)
                        now_prog = time.monotonic()
                        if initial_joint_err is None:
                            initial_joint_err = last_joint_err
                            max_wait_s = min(25.0, max(base_wait_s, initial_joint_err / 0.025 + 4.0))
                            best_joint_err = last_joint_err
                            best_grip_err = last_grip_err
                            last_progress_mono = now_prog
                            last_grip_progress_mono = now_prog
                        else:
                            if last_joint_err < best_joint_err - 0.008:
                                best_joint_err = last_joint_err
                                last_progress_mono = now_prog
                            if last_grip_err < best_grip_err - 0.35:
                                best_grip_err = last_grip_err
                                last_grip_progress_mono = now_prog
                        settled = (not dynamic and not require_settled) or (
                            float(np.max(np.abs(np.asarray(js.q_cmd_rad) - goal_arr))) <= 0.004
                            and float(np.max(np.abs(js.dq_act_rad_s))) < 0.30
                        )
                        grip_ready = last_grip_err <= 4.0
                        if calibrating_grip:
                            grip_ready = False
                            if last_grip_err > 1.0 or not np.isfinite(last_grip_err):
                                jog_sample = None
                            elif (jog_sample is None or js.monotonic_ns < jog_sample[0]
                                  or abs(js.gripper_deg - jog_sample[1]) > .5):
                                jog_sample = (js.monotonic_ns, js.gripper_deg)
                            else:
                                grip_ready = js.monotonic_ns - jog_sample[0] >= 50_000_000
                        if settled and last_joint_err <= arrival_tol_rad and (not check_gripper_arrival or grip_ready):
                            arrived = True
                            break
                        if (
                            holder == "calib_gripper_jog"
                            and last_joint_err <= arrival_tol_rad
                            and (now_prog - last_grip_progress_mono) >= 0.45
                        ):
                            break
                    cmd = RTCommandPacket(
                        robot_id=self.robot_id,
                        lease_id=lease.lease_id,
                        mode=mode,
                        q_des_rad=last_q,
                        gripper_deg=last_g,
                        max_speed_rad_s=speed_cap,
                        cbf_enabled=bool(cbf_enabled),
                        tactile_guard_enabled=bool(tactile_guard_enabled),
                        tactile_force_tier=str(tactile_force_tier),
                        exempt_grasp_center_m=exempt_center_m,
                        armed=True,
                    )
                    self.send_rt_command(cmd)
                    if dynamic:
                        sent = cmd.monotonic_ns * 1e-9
                        next_send = max(next_send + dt_s, sent + 0.95 * dt_s)
                        time.sleep(max(0.0, next_send - time.monotonic()))
                    else:
                        time.sleep(min(dt_s, 0.015))

            if cancel_event is not None and cancel_event.is_set():
                return {"ok": False, "steps": executed, "arrived": False, "error": "cancelled"}
            if (
                wait_for_arrival
                and not is_fast_mock
                and require_arrival
                and not arrived
                and (cancel_event is None or not cancel_event.is_set())
            ):
                return {
                    "ok": False,
                    "steps": executed,
                    "dry_run": False,
                    "arrived": False,
                    "final_joint_err_rad": round(last_joint_err, 4) if np.isfinite(last_joint_err) else None,
                    "final_gripper_err_deg": round(last_grip_err, 2) if np.isfinite(last_grip_err) else None,
                    "error": (
                        f"trajectory_not_arrived(joint_err={last_joint_err:.3f}rad,"
                        f"grip_err={last_grip_err:.1f}deg)"
                    ),
                }

            return {
                "ok": True,
                "steps": executed,
                "dry_run": False,
                "arrived": True if is_fast_mock else arrived,
                "final_joint_err_rad": 0.0 if is_fast_mock else (round(last_joint_err, 4) if np.isfinite(last_joint_err) else 0.0),
            }
        finally:
            self.release_motion_lease(lease.lease_id)

    def _stream_dynamic_isolated(
        self,
        q_waypoints_snap: list[list[float]],
        *,
        gripper_deg: float,
        holder: str,
        mode: ControlMode,
        speed_cap: float,
        dt_s: float,
        protected: bool,
        send_vel_ff: bool,
        wait_for_arrival: bool,
        arrival_tol_rad: float,
        require_arrival: bool,
        check_gripper_arrival: bool,
        expected_safety_epoch: int | None,
        cancel_event: threading.Event | None,
        record_out: dict[str, Any] | None,
        safety_abort: Callable[[int], dict[str, Any]],
        epoch_abort: Callable[[int], dict[str, Any]],
    ) -> dict[str, Any]:
        """Run Stage-2 50 Hz SHM streaming inside an isolated zero-GIL helper subprocess.

        The helper is booted and attached to POSIX SHM *before* acquiring the motion lease,
        eliminating startup latency against L0's 200 ms watchdog and isolating the 50 Hz loop
        from Hub FastAPI / camera / video-rendering / GC pauses.
        """
        with tempfile.TemporaryDirectory(prefix="rebot_dyn_stream_") as td:
            wp_path = Path(td) / "waypoints.npy"
            rec_path = Path(td) / "recording.npz" if record_out is not None else None
            np.save(wp_path, np.asarray(q_waypoints_snap, dtype=np.float64), allow_pickle=False)

            streamer_script = str(Path(__file__).resolve().with_name("dynamic_streamer.py"))
            proc = subprocess.Popen(
                [sys.executable, streamer_script],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            lease: LeaseInfo | None = None
            raw_res: dict[str, Any] | None = None
            reader_th: threading.Thread | None = None
            try:
                assert proc.stdin is not None and proc.stdout is not None
                init_payload = {
                    "robot_id": self.robot_id,
                    "shm_prefix": self._shm_prefix,
                    "waypoints_path": str(wp_path),
                    "gripper_deg": float(gripper_deg),
                    "mode": int(mode),
                    "max_speed_rad_s": float(speed_cap),
                    "dt_s": float(dt_s),
                    "send_vel_ff": bool(send_vel_ff),
                    "wait_for_arrival": bool(wait_for_arrival),
                    "arrival_tol_rad": float(arrival_tol_rad),
                    "require_arrival": bool(require_arrival),
                    "check_gripper_arrival": bool(check_gripper_arrival),
                    "is_real": self.backend_name == "real",
                    "record_path": str(rec_path) if rec_path is not None else "",
                    "hold_until_released": True,
                }
                proc.stdin.write(json.dumps(init_payload, separators=(",", ":")) + "\n")
                proc.stdin.flush()

                # Wait for ready handshake with bounded timeout before taking lease.
                ready_line = ""
                ready_err: list[BaseException] = []

                def _read_ready() -> None:
                    nonlocal ready_line
                    try:
                        assert proc.stdout is not None
                        ready_line = proc.stdout.readline()
                    except BaseException as exc:
                        ready_err.append(exc)

                rth = threading.Thread(target=_read_ready, daemon=True)
                rth.start()
                rth.join(timeout=5.0)
                if rth.is_alive() or ready_err or not ready_line:
                    stderr_txt = ""
                    try:
                        if proc.poll() is not None and proc.stderr is not None:
                            stderr_txt = proc.stderr.read().strip()[:240]
                    except Exception:
                        pass
                    return {
                        "ok": False,
                        "steps": 0,
                        "arrived": False,
                        "error": f"dynamic_streamer_boot_failed:{stderr_txt or 'timeout'}",
                    }
                ready_msg = json.loads(ready_line)
                if not ready_msg.get("ready"):
                    return {
                        "ok": False,
                        "steps": 0,
                        "arrived": False,
                        "error": str(ready_msg.get("error") or "dynamic_streamer_not_ready"),
                    }
                if cancel_event is not None and cancel_event.is_set():
                    proc.stdin.write(json.dumps({"abort": True}) + "\n")
                    proc.stdin.flush()
                    return {"ok": False, "steps": 0, "arrived": False, "error": "cancelled"}

                st0 = self.read_joint_state()
                if self.backend_name == "real" and (
                    st0 is None
                    or not st0.motors_enabled
                    or not (0 <= time.monotonic_ns() - st0.monotonic_ns <= 100_000_000)
                ):
                    proc.stdin.write(json.dumps({"abort": True}) + "\n")
                    proc.stdin.flush()
                    return {"ok": False, "steps": 0, "arrived": False, "error": "missing_joint_state"}
                lease = self.acquire_motion_lease(holder, mode, expected_safety_epoch=expected_safety_epoch)

                with self._cmd_lock:
                    start_hb_seq = int(self._hb_seq)
                go_payload = {
                    "lease_id": lease.lease_id,
                    "start_hb_seq": start_hb_seq,
                    "expected_safety_epoch": expected_safety_epoch,
                }
                proc.stdin.write(json.dumps(go_payload, separators=(",", ":")) + "\n")
                proc.stdin.flush()

                line_q: queue.Queue[str | None] = queue.Queue()

                def _read_stdout_lines() -> None:
                    try:
                        assert proc.stdout is not None
                        for raw_line in proc.stdout:
                            txt = raw_line.strip()
                            if txt:
                                line_q.put(txt)
                    except Exception:
                        pass
                    finally:
                        line_q.put(None)

                reader_th = threading.Thread(target=_read_stdout_lines, name="dyn-stream-stdout", daemon=True)
                reader_th.start()

                cancel_sent = False
                while True:
                    try:
                        line = line_q.get(timeout=0.01)
                    except queue.Empty:
                        if not cancel_sent and cancel_event is not None and cancel_event.is_set():
                            cancel_sent = True
                            try:
                                proc.stdin.write("C\n")
                                proc.stdin.flush()
                            except OSError:
                                pass
                        if proc.poll() is not None and not reader_th.is_alive():
                            break
                        continue
                    if line is None:
                        break
                    try:
                        msg = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if msg.get("holding"):
                        hold_hb = int(msg.get("last_hb_seq") or 0)
                        if hold_hb > 0:
                            self.bump_hb_seq(hold_hb + 1)
                        # Release lease IMMEDIATELY while subprocess continues 50 Hz hold packets.
                        if lease is not None:
                            self.release_motion_lease(lease.lease_id)
                            lease = None
                        try:
                            proc.stdin.write("R\n")
                            proc.stdin.flush()
                        except (BrokenPipeError, OSError):
                            pass
                        continue
                    if "ok" in msg:
                        raw_res = msg
                        if lease is not None:
                            self.release_motion_lease(lease.lease_id)
                            lease = None
                        break

                if raw_res is None:
                    err_txt = (proc.stderr.read() if proc.stderr is not None else "").strip()[:240]
                    raw_res = {
                        "ok": False,
                        "steps": 0,
                        "arrived": False,
                        "error": f"dynamic_streamer_exited_rc_{proc.returncode}:{err_txt}",
                    }
            finally:
                if proc.poll() is None:
                    try:
                        if raw_res is not None:
                            proc.wait(timeout=2.0)
                        else:
                            proc.terminate()
                            proc.wait(timeout=1.0)
                    except Exception:
                        try:
                            proc.kill()
                            proc.wait(timeout=1.0)
                        except Exception:
                            pass
                if reader_th is not None:
                    reader_th.join(timeout=1.0)
                for stream in (proc.stdin, proc.stdout, proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                if raw_res is not None:
                    last_hb = int(raw_res.get("last_hb_seq") or 0)
                    if last_hb > 0:
                        self.bump_hb_seq(last_hb + 1)
                if lease is not None:
                    self.release_motion_lease(lease.lease_id)

            assert raw_res is not None
            steps = int(raw_res.get("steps") or 0)
            err = str(raw_res.get("error") or "")
            if record_out is not None:
                record_out["send_gap_max_ms"] = float(raw_res.get("send_gap_max_ms") or 0.0)
                record_out["send_gap_p99_ms"] = float(raw_res.get("send_gap_p99_ms") or 0.0)
                record_out["recorded_samples"] = int(raw_res.get("recorded_samples") or 0)
                if rec_path is not None and rec_path.exists():
                    with np.load(rec_path, allow_pickle=False) as npz_data:
                        record_out["time"] = np.asarray(npz_data["time"], dtype=np.float64)
                        record_out["q"] = np.asarray(npz_data["q"], dtype=np.float64)
                        record_out["dq"] = np.asarray(npz_data["dq"], dtype=np.float64)
                        record_out["tau"] = np.asarray(npz_data["tau"], dtype=np.float64)
                    record_out["source"] = "isolated_shm_streamer"

            if not raw_res.get("ok"):
                if err == "estop_or_m6_latched":
                    return safety_abort(steps)
                if err == "safety_epoch_changed":
                    return epoch_abort(steps)
                if err == "mode_changed":
                    st_lease = self.get_safety_status()
                    if st_lease.estop_latched or st_lease.m6_fault_latched:
                        return safety_abort(steps)
                    if getattr(st_lease, "watchdog_tripped", False):
                        return {"ok": False, "steps": steps, "arrived": False, "error": "watchdog_tripped"}
                    return {"ok": False, "steps": steps, "arrived": False, "error": "lease_lost"}
                return {
                    "ok": False,
                    "steps": steps,
                    "dry_run": False,
                    "arrived": False,
                    "final_joint_err_rad": raw_res.get("final_joint_err_rad"),
                    "final_gripper_err_deg": raw_res.get("final_gripper_err_deg"),
                    "error": err or "dynamic_streamer_failed",
                    "send_gap_max_ms": raw_res.get("send_gap_max_ms"),
                    "send_gap_p99_ms": raw_res.get("send_gap_p99_ms"),
                }

            return {
                "ok": True,
                "steps": steps,
                "dry_run": False,
                "arrived": bool(raw_res.get("arrived")),
                "final_joint_err_rad": raw_res.get("final_joint_err_rad") or 0.0,
                "send_gap_max_ms": raw_res.get("send_gap_max_ms"),
                "send_gap_p99_ms": raw_res.get("send_gap_p99_ms"),
            }
