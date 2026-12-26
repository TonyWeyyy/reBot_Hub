"""Zero-stiffness gravity-compensated FREE_TEACH kinesthetic teaching, named paths, and 1:1 replay."""

from __future__ import annotations

import threading
from functools import wraps
import time
import uuid
from pathlib import Path
from typing import Any, Literal

import numpy as np
from rebot_contracts import ControlMode, ExecutionMode, load_teach_config

from .belief_store import BeliefStore
from .runtime_bridge import HubRuntimeBridge
from .teach_keyboard import TeachEvdevKeyListener, TeachKeyAction
from .teach_path_store import (
    TaughtPathFile,
    TaughtPathFrame,
    TaughtPathMeta,
    TeachPathStore,
    sanitize_path_name,
)

TeachSessionState = Literal["idle", "armed", "recording", "paused", "naming", "replaying", "replay_paused"]

HOTKEY_DEBOUNCE_S = 0.30


def _session_action(fn):
    """Serialize UI, API and evdev transitions without blocking the emergency stop."""
    @wraps(fn)
    def wrapped(self, *args, **kwargs):
        if not self._action_lock.acquire(blocking=False):
            raise RuntimeError("示教操作正在进行，请稍后重试")
        try:
            return fn(self, *args, **kwargs)
        finally:
            self._action_lock.release()
    return wrapped


class KinestheticTeachManager:
    """Orchestrates interactive drag-teaching (armed/recording/paused/naming/replaying) and legacy FREE_TEACH."""

    def __init__(
        self,
        bridge: HubRuntimeBridge,
        belief: BeliefStore,
        mlops: Any,
        *,
        paths_dir: Path | str | None = None,
        enable_evdev: bool | None = None,
        teach_config: dict[str, Any] | None = None,
        device_paths: list[str] | None = None,
    ) -> None:
        self.bridge = bridge
        self.belief = belief
        self.mlops = mlops

        cfg = dict(load_teach_config())
        if teach_config:
            cfg.update(teach_config)
        self._cfg = cfg
        resolved_dir = Path(paths_dir).expanduser().resolve() if paths_dir is not None else Path(str(cfg["paths_dir"])).expanduser().resolve()
        self.path_store = TeachPathStore(resolved_dir)
        self._default_enable_evdev = bool(cfg.get("enable_evdev", True) if enable_evdev is None else enable_evdev)
        self._gripper_dwell_s = max(0.2, min(2.0, float(cfg.get("gripper_dwell_s", 0.6))))
        self._sync_canonical_store = bool(cfg.get("sync_canonical_store", True))

        self._key_listener = TeachEvdevKeyListener(
            toggle_key=str(cfg.get("toggle_key", "KEY_SPACE")),
            finish_key=str(cfg.get("finish_key", "KEY_ENTER")),
            gripper_key=str(cfg.get("gripper_key", "KEY_G")),
            device_paths=device_paths,
        )

        self._lock = threading.RLock()
        self._action_lock = threading.RLock()
        self._session_id = ""
        self._lease_id = ""
        self._generation = 0
        self._safety_epoch = 0
        self._replay_done = threading.Event()
        self._replay_done.set()
        self._last_input_error = ""
        self._state: TeachSessionState = "idle"
        self._active = False  # legacy flag: True during recording/paused interactive or legacy start()
        self._legacy_mode = False
        self._task = "free_teach_demo"
        self._fps = float(cfg.get("default_fps", 20.0))
        self._started_ts = 0.0
        self._seg_started_mono = 0.0
        self._active_elapsed_s = 0.0
        self._segment_id = 0
        self._pending_event = ""
        self._gripper_events = 0
        self._last_guard_reason = ""
        self._last_hotkey_mono: dict[str, float] = {}
        self._inflight_hotkey: dict[str, float] = {}
        self._last_saved_path_name = ""
        self._last_episode_id = ""
        self._last_evdev_error = ""

        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._dwell_stop_evt = threading.Event()
        self._dwell_thread: threading.Thread | None = None

        self._frames: list[Any] = []
        self._path_frames: list[TaughtPathFrame] = []
        self._rgb_frames: list[np.ndarray] = []
        self._waypoints: list[dict[str, Any]] = []

        # Replay runtime state
        self._replay_cancel_evt = threading.Event()
        self._replay_pause_evt = threading.Event()
        self._replay_thread: threading.Thread | None = None
        self._replay_path_name = ""
        self._replay_step = 0
        self._replay_total = 0
        self._replay_error = ""
        self._last_replay_result: dict[str, Any] = {}

    @property
    def generation(self) -> int:
        return self._generation

    def _allow_hotkey(self, action: str, window_s: float = HOTKEY_DEBOUNCE_S) -> bool:
        now = time.monotonic()
        with self._lock:
            prev = self._last_hotkey_mono.get(action, -1e9)
            if now - prev < window_s:
                return False
            self._last_hotkey_mono[action] = now
            return True

    def _try_claim_hotkey(self, action: str, window_s: float = HOTKEY_DEBOUNCE_S) -> bool:
        now = time.monotonic()
        with self._lock:
            prev = self._last_hotkey_mono.get(action, -1e9)
            if now - prev < window_s:
                return False
            self._last_hotkey_mono[action] = now
            self._inflight_hotkey[action] = now
            return True

    def _release_hotkey(self, action: str) -> None:
        with self._lock:
            self._inflight_hotkey.pop(action, None)

    def _is_hotkey_debounced_or_inflight(self, action: str, window_s: float = HOTKEY_DEBOUNCE_S) -> bool:
        now = time.monotonic()
        with self._lock:
            if action in self._inflight_hotkey and (now - self._inflight_hotkey[action]) < 2.0:
                return True
            prev = self._last_hotkey_mono.get(action, -1e9)
            return (now - prev) < window_s

    def _get_ee_limits(self) -> tuple[float, float]:
        try:
            ee = self.bridge.profile.primary_robot().end_effector
            c_deg = float(ee.closed_deg)
            o_deg = float(ee.open_deg)
            if c_deg <= o_deg:
                return c_deg, o_deg
            return o_deg, c_deg
        except Exception:
            return 0.0, 285.2

    def _on_evdev_action(self, action: TeachKeyAction, source: str) -> None:
        try:
            if action == "toggle":
                self.toggle_drag_pause(source=source)
            elif action == "gripper":
                self.toggle_gripper(source=source)
            elif action == "finish":
                self.finish_session(source=source)
            elif action == "replay_toggle_pause":
                self.toggle_replay_pause(source=source)
            elif action == "replay_stop":
                self.stop_replay(source=source)
        except Exception as exc:
            self._last_input_error = str(exc)

    def _sample_single_frame(self, t_rel_s: float, *, segment_id: int = 0, event: str = "") -> tuple[TaughtPathFrame | None, Any | None, np.ndarray | None]:
        from rebot_mlops.canonical_store import CanonicalEpisodeFrame

        st = self.bridge.read_joint_state()
        if self.bridge.backend_name == "real":
            if st is None or not 0 <= time.monotonic_ns() - st.monotonic_ns <= 100_000_000:
                raise RuntimeError("示教关节反馈缺失或过期")
        elif st is None:
            st = self.belief.joint_state
        if st is None:
            return None, None, None
        tac = self.bridge.read_tactile() or self.belief.tactile
        cam = self.bridge.read_camera("wrist_rgbd")

        flat64 = [0.0] * 64
        summary5 = [0.0] * 5
        if tac is not None:
            left = tac.left_4x8 or [[0.0] * 8 for _ in range(4)]
            right = tac.right_4x8 or [[0.0] * 8 for _ in range(4)]
            flat = [float(v) for row in left for v in row] + [float(v) for row in right for v in row]
            flat64 = (flat + [0.0] * 64)[:64]
            summary5 = [
                float(tac.total_force_adc),
                float(tac.left_force_adc),
                float(tac.right_force_adc),
                float(tac.peak_cell_adc),
                1.0 if tac.slip_detected else 0.0,
            ]
        g_deg = float(st.gripper_deg)
        q6 = [round(float(x), 5) for x in st.q_act_rad[:6]]
        tcp3 = [round(float(x), 4) for x in st.tcp_pos_m[:3]]
        c_frame = CanonicalEpisodeFrame(
            t_rel_s=round(float(t_rel_s), 4),
            q_act_rad=q6,
            q_cmd_rad=list(q6),
            tcp_pos_m=tcp3,
            gripper_deg=round(g_deg, 2),
            tactile_flat64=flat64,
            tactile_summary5=summary5,
        )
        p_frame = TaughtPathFrame(
            t_rel_s=round(float(t_rel_s), 4),
            q_act_rad=q6,
            tcp_pos_m=tcp3,
            gripper_deg=round(g_deg, 2),
            segment_id=int(segment_id),
            event=str(event or ""),
        )
        rgb_img: np.ndarray | None = None
        if cam is not None:
            raw_img = cam[0]
            if getattr(raw_img, "ndim", 0) == 3 and raw_img.shape[1] > 480:
                try:
                    import cv2

                    new_h = max(1, int(round(raw_img.shape[0] * (480.0 / raw_img.shape[1]))))
                    rgb_img = cv2.resize(raw_img, (480, new_h))
                except Exception:
                    rgb_img = raw_img.copy()
            elif hasattr(raw_img, "copy"):
                rgb_img = raw_img.copy()
        return p_frame, c_frame, rgb_img

    def _join_record_thread(self, timeout_s: float = 1.5) -> None:
        with self._lock:
            self._stop_evt.set()
            t = self._thread
            self._thread = None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=timeout_s)

    def _join_dwell_thread(self, timeout_s: float = 2.5) -> None:
        with self._lock:
            t = self._dwell_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=timeout_s)
            if t.is_alive():
                raise RuntimeError("夹爪采样尚未结束")

    def _stop_evdev(self) -> None:
        self._key_listener.stop()

    def _start_record_thread(self) -> None:
        with self._lock:
            self._stop_evt = threading.Event()
            t = threading.Thread(target=self._record_loop, daemon=True, name="rebot-free-teach")
            self._thread = t
            t.start()

    def _record_loop(self) -> None:
        with self._lock:
            fps = self._fps
            seg_start = self._seg_started_mono
            base_elapsed = self._active_elapsed_s
            is_legacy = self._legacy_mode
            stop = self._stop_evt
        period = 1.0 / max(5.0, fps)
        loop_t0 = time.monotonic()
        last_rpc_chk_mono = 0.0

        while not stop.is_set():
            tick_start = time.monotonic()
            # SHM-first safety & mode check during interactive drag recording (avoids 20 Hz blocking RPC)
            if not is_legacy:
                try:
                    st_js = self.bridge.read_joint_state()
                    need_rpc = (tick_start - last_rpc_chk_mono) >= 0.5
                    if st_js is not None:
                        if st_js.estop_latched or st_js.m6_fault_latched:
                            self.on_estop()
                            return
                        if st_js.safety_fault_epoch > 0 and st_js.safety_fault_epoch != self._safety_epoch:
                            self.on_estop()
                            return
                        if st_js.active_mode != ControlMode.FREE_TEACH:
                            need_rpc = True
                    else:
                        need_rpc = True
                    if need_rpc:
                        last_rpc_chk_mono = tick_start
                        sf = self.bridge.get_safety_status()
                        if sf.estop_latched or sf.m6_fault_latched:
                            self.on_estop()
                            return
                        if sf.active_mode != ControlMode.FREE_TEACH or sf.active_lease.lease_id != self._lease_id:
                            guard_reason = str(getattr(sf, "free_teach_guard_reason", "") or "") or "rt_auto_locked"
                            with self._lock:
                                if not stop.is_set() and self._state == "recording":
                                    self._active_elapsed_s = base_elapsed + max(0.0, time.monotonic() - seg_start)
                                    self._state = "paused"
                                    self._active = True
                                    self._last_guard_reason = guard_reason
                                    stop.set()
                            return
                except Exception:
                    pass

            try:
                now_mono = time.monotonic()
                t_rel = (now_mono - loop_t0) if is_legacy else (base_elapsed + max(0.0, now_mono - seg_start))
                with self._lock:
                    seg_id = self._segment_id
                    evt = self._pending_event
                    self._pending_event = ""
                p_frame, c_frame, rgb_img = self._sample_single_frame(t_rel, segment_id=seg_id, event=evt)
                if p_frame is not None and c_frame is not None:
                    with self._lock:
                        if stop.is_set():
                            return
                        self._frames.append(c_frame)
                        self._path_frames.append(p_frame)
                        if rgb_img is not None and len(self._rgb_frames) < 300:
                            self._rgb_frames.append(rgb_img)
                elif evt:
                    with self._lock:
                        if not self._pending_event:
                            self._pending_event = evt
            except Exception as exc:
                self._last_input_error = f"示教采样失败：{exc}"
            rem = period - (time.monotonic() - tick_start)
            if rem > 0:
                stop.wait(timeout=rem)

    def _record_paused_gripper_dwell(self, action_label: str, dwell_s: float) -> None:
        with self._lock:
            fps = self._fps
            seg_id = max(1, self._segment_id)
            base_elapsed = self._active_elapsed_s
        steps = max(4, int(round(dwell_s * max(5.0, fps))))
        dt = dwell_s / float(steps)
        t0 = time.monotonic()
        try:
            for i in range(1, steps + 1):
                if self._dwell_stop_evt.wait(max(0.0, t0 + i * dt - time.monotonic())):
                    break
                # Only record feedback. A blocked gripper must never be recorded as moving.
                t_rel = base_elapsed + (i * dt)
                evt = action_label if i == 1 else ""
                p_frame, c_frame, rgb_img = self._sample_single_frame(
                    t_rel,
                    segment_id=seg_id,
                    event=evt,
                )
                if p_frame is not None and c_frame is not None:
                    with self._lock:
                        self._frames.append(c_frame)
                        self._path_frames.append(p_frame)
                        if rgb_img is not None and len(self._rgb_frames) < 300:
                            self._rgb_frames.append(rgb_img)
                        self._active_elapsed_s = max(self._active_elapsed_s, t_rel)
        except Exception as exc:
            self._last_input_error = f"夹爪采样失败：{exc}"
        finally:
            with self._lock:
                self._dwell_thread = None

    # ── New Interactive Session API ─────────────────────────────────────────

    @_session_action
    def open_session(self, *, fps: float | None = None, enable_evdev: bool | None = None) -> dict[str, Any]:
        """Open an interactive drag-teaching session in ``armed`` (locked HOLD_GRAVITY) state."""
        with self._lock:
            generation = self._generation
            if self._state == "naming":
                raise RuntimeError("请先保存或放弃当前示教草稿")
            if self._legacy_mode:
                raise RuntimeError("请先结束旧版示教或标定")
            if not self._replay_done.is_set() or self._state in ("replaying", "replay_paused"):
                raise RuntimeError("当前正在回放示教路径，请先停止回放后再开始示教")
            if self._state in ("armed", "recording", "paused"):
                return self.status_dict()

        sf = self.bridge.get_safety_status()
        if sf.estop_latched or sf.m6_fault_latched:
            raise RuntimeError("急停或 M6 安全监督已锁存，请先解除后再开启拖动示教")
        if not sf.motors_enabled:
            if self.bridge.backend_name == "real":
                raise RuntimeError("实机 48V 电机未使能，请先使能电机再进入拖动示教")
            self.bridge.enable_motors()
            sf = self.bridge.get_safety_status()

        if sf.active_mode == ControlMode.FREE_TEACH:
            raise RuntimeError("机械臂正由其他拖动控制器使用，请先退出该控制器")
        if sf.active_mode != ControlMode.HOLD_GRAVITY:
            raise RuntimeError(f"机械臂当前处于 {sf.active_mode.name}，请先结束当前控制")

        use_fps = max(5.0, min(50.0, float(fps if fps is not None else self._cfg.get("default_fps", 20.0))))
        use_evdev = self._default_enable_evdev if enable_evdev is None else bool(enable_evdev)

        self._join_record_thread()
        self._join_dwell_thread()
        with self._lock:
            if generation != self._generation:
                raise RuntimeError("示教已中断")
            self._generation += 1
            self._session_id = uuid.uuid4().hex
            self._safety_epoch = sf.safety_fault_epoch
            self._last_input_error = ""
            self._lease_id = ""
            self._state = "armed"
            self._active = True
            self._legacy_mode = False
            self._task = "interactive_teach"
            self._fps = use_fps
            self._started_ts = time.time()
            self._seg_started_mono = 0.0
            self._active_elapsed_s = 0.0
            self._segment_id = 0
            self._pending_event = ""
            self._gripper_events = 0
            self._last_guard_reason = ""
            self._last_evdev_error = ""
            self._last_saved_path_name = ""
            self._frames = []
            self._path_frames = []
            self._rgb_frames = []
            self._waypoints = []
            self._last_hotkey_mono.clear()
            self._dwell_stop_evt.clear()

        if use_evdev:
            ev_res = self._key_listener.start(self._on_evdev_action, mode="teach")
            with self._lock:
                self._last_evdev_error = str(ev_res.get("error") or "")
        return self.status_dict()

    def _check_ownership(self, *, holding=False):
        sf = self.bridge.get_safety_status()
        if sf.estop_latched or sf.m6_fault_latched or sf.safety_fault_epoch != self._safety_epoch:
            self.on_estop()
            raise RuntimeError("急停或 M6 已锁存")
        if not sf.motors_enabled:
            raise RuntimeError("电机已失能，请先重新确认使能")
        if sf.active_mode == ControlMode.HOLD_GRAVITY and not sf.active_lease.lease_id:
            return sf
        if (not holding and sf.active_mode == ControlMode.FREE_TEACH and self._lease_id
                and sf.active_lease.lease_id == self._lease_id):
            return sf
        raise RuntimeError("示教未持有当前控制租约，请检查机械臂控制模式")

    def _hold(self):
        """Never publish paused/naming until L0 acknowledges the owned lease release."""
        try:
            sf = self._check_ownership()
            if sf.active_mode == ControlMode.FREE_TEACH:
                self.bridge.release_motion_lease(self._lease_id)
                self._check_ownership(holding=True)
            self._lease_id = ""
        except Exception as exc:
            self._last_input_error = f"无法确认保位：{exc}"
            raise RuntimeError(self._last_input_error) from exc
        with self._lock:
            if self._state == "recording":
                self._active_elapsed_s += max(0.0, time.monotonic() - self._seg_started_mono)
                self._state = "paused"
                self._stop_evt.set()
        self._join_record_thread()

    def toggle_drag_pause(self, *, source: str = "api") -> dict[str, Any]:
        # Debounce/dedup BEFORE acquiring non-blocking _action_lock so concurrent evdev+web_ui Space presses return 200 cleanly.
        if self._is_hotkey_debounced_or_inflight("toggle"):
            return {"ok": True, "debounced": True, "source": source, "free_teach": self.status_dict()}
        if not self._action_lock.acquire(blocking=False):
            if self._is_hotkey_debounced_or_inflight("toggle"):
                return {"ok": True, "debounced": True, "source": source, "free_teach": self.status_dict()}
            raise RuntimeError("示教操作正在进行，请稍后重试")
        try:
            if not self._try_claim_hotkey("toggle"):
                return {"ok": True, "debounced": True, "source": source, "free_teach": self.status_dict()}
            try:
                cur = self._state
                if self._legacy_mode or cur not in ("armed", "recording", "paused"):
                    raise RuntimeError(f"当前状态 '{cur}' 不支持切换拖动/暂停")
                if cur == "recording":
                    self._hold()
                    transition = "recording->paused"
                else:
                    self._join_dwell_thread()
                    self._check_ownership(holding=True)
                    if self._state != cur:
                        raise RuntimeError("示教已中断")
                    lease = self.bridge.acquire_motion_lease("kinesthetic_teach", ControlMode.FREE_TEACH,
                                                             auto_enable_in_sim=False)
                    with self._lock:
                        if self._state != cur:
                            self.bridge.release_motion_lease(lease.lease_id)
                            raise RuntimeError("示教已中断")
                        self._lease_id = lease.lease_id
                        self._state = "recording"
                        self._segment_id += 1
                        self._pending_event = "start" if cur == "armed" else "resume"
                        self._seg_started_mono = time.monotonic()
                        self._last_guard_reason = ""
                        self._start_record_thread()
                    transition = f"{cur}->recording"
                self._last_input_error = ""
                return {"ok": True, "source": source, "transition": transition, "free_teach": self.status_dict()}
            finally:
                self._release_hotkey("toggle")
        finally:
            self._action_lock.release()

    def toggle_gripper(self, *, source: str = "api") -> dict[str, Any]:
        """Handle G key: toggle gripper open/close in armed/recording/paused (records 0.6s in-place dwell when paused)."""
        if self._is_hotkey_debounced_or_inflight("gripper"):
            return {"ok": True, "debounced": True, "source": source, "free_teach": self.status_dict()}
        if not self._action_lock.acquire(blocking=False):
            if self._is_hotkey_debounced_or_inflight("gripper"):
                return {"ok": True, "debounced": True, "source": source, "free_teach": self.status_dict()}
            raise RuntimeError("示教操作正在进行，请稍后重试")
        try:
            if not self._try_claim_hotkey("gripper"):
                return {"ok": True, "debounced": True, "source": source, "free_teach": self.status_dict()}
            try:
                with self._lock:
                    cur_state = self._state
                if self._legacy_mode or cur_state not in ("armed", "recording", "paused"):
                    raise RuntimeError(f"当前状态 '{cur_state}' 不支持按键控制夹爪")

                self._join_dwell_thread()
                self._check_ownership(holding=cur_state != "recording")
                if cur_state != self._state:
                    raise RuntimeError("示教已中断")
                closed_deg, open_deg = self._get_ee_limits()
                st = self.bridge.read_joint_state() or self.belief.joint_state
                if st is None:
                    raise RuntimeError("缺少夹爪反馈")
                cur_deg = float(st.gripper_deg)
                mid = 0.5 * (closed_deg + open_deg)
                if cur_deg > mid:
                    target_deg = closed_deg
                    action_label = "gripper_close"
                else:
                    target_deg = open_deg
                    action_label = "gripper_open"

                g_res = self.bridge.set_gripper_target(target_deg)
                if not g_res.get("ok", True):
                    return {"ok": False, "error": str(g_res.get("error") or "gripper_target_failed"), "free_teach": self.status_dict()}

                with self._lock:
                    self._last_input_error = ""
                    if cur_state != "armed":
                        self._gripper_events += 1
                    if cur_state == "recording":
                        self._pending_event = action_label

                if cur_state == "paused":
                    self._join_dwell_thread()
                    with self._lock:
                        self._dwell_stop_evt.clear()
                        dt = threading.Thread(
                            target=self._record_paused_gripper_dwell,
                            args=(action_label, self._gripper_dwell_s),
                            daemon=True,
                            name="rebot-teach-grip-dwell",
                        )
                        self._dwell_thread = dt
                        dt.start()

                return {
                    "ok": True,
                    "source": source,
                    "action": action_label,
                    "target_deg": round(target_deg, 2),
                    "previous_deg": round(cur_deg, 2),
                    "free_teach": self.status_dict(),
                }
            finally:
                self._release_hotkey("gripper")
        finally:
            self._action_lock.release()

    def finish_session(self, *, source: str = "api") -> dict[str, Any]:
        """Handle Enter key: stop evdev hotkeys, lock arm in HOLD_GRAVITY, and enter naming state."""
        if self._is_hotkey_debounced_or_inflight("finish"):
            return {"ok": True, "debounced": True, "source": source, "free_teach": self.status_dict()}
        if not self._action_lock.acquire(blocking=False):
            if self._is_hotkey_debounced_or_inflight("finish"):
                return {"ok": True, "debounced": True, "source": source, "free_teach": self.status_dict()}
            raise RuntimeError("示教操作正在进行，请稍后重试")
        try:
            if not self._try_claim_hotkey("finish"):
                return {"ok": True, "debounced": True, "source": source, "free_teach": self.status_dict()}
            try:
                if self._state == "naming":
                    return {"ok": True, "needs_name": True, "free_teach": self.status_dict()}
                if self._legacy_mode or self._state not in ("armed", "recording", "paused"):
                    raise RuntimeError(f"当前状态 '{self._state}' 无法结束示教")
                self._hold()
                self._stop_evdev()
                self._join_dwell_thread()
                with self._lock:
                    if self._state not in ("armed", "paused"):
                        raise RuntimeError("示教已中断")
                    n_frames = len(self._path_frames)
                    dur_s = round(self._active_elapsed_s, 2)
                    g_cnt = self._gripper_events
                    self._active = False
                    if n_frames == 0:
                        self._state = "idle"
                        return {
                            "ok": False,
                            "error": "no_frames_recorded",
                            "detail": "尚未录制任何拖动轨迹帧（需先按 Space 开始拖动）",
                            "free_teach": self.status_dict(),
                        }
                    self._state = "naming"
                return {
                    "ok": True,
                    "source": source,
                    "needs_name": True,
                    "frame_count": n_frames,
                    "duration_s": dur_s,
                    "gripper_events": g_cnt,
                    "paths_dir": str(self.path_store.root_dir),
                    "free_teach": self.status_dict(),
                }
            finally:
                self._release_hotkey("finish")
        finally:
            self._action_lock.release()

    @_session_action
    def save_named_path(self, name: str, *, overwrite: bool = False, description: str = "") -> dict[str, Any]:
        """Save the completed draft path to ``teach_paths/<name>.json`` (keeps draft on duplicate conflict)."""
        with self._lock:
            if self._state != "naming":
                raise RuntimeError(f"当前状态 '{self._state}' 没有等待命名的示教路径")
            if not self._path_frames:
                self._state = "idle"
                raise RuntimeError("没有可保存的示教轨迹帧")
            path_frames = list(self._path_frames)
            c_frames = list(self._frames)
            rgb_frames = list(self._rgb_frames)
            waypoints = list(self._waypoints)
            fps = self._fps
            g_cnt = self._gripper_events

        clean_name = sanitize_path_name(name)
        if self.path_store.exists(clean_name) and not overwrite:
            existing_meta = self.path_store.load_path(clean_name).meta.model_dump(mode="json")
            return {
                "ok": False,
                "error": "name_exists",
                "name": clean_name,
                "existing": existing_meta,
                "free_teach": self.status_dict(),
            }

        canonical_ep_id = ""
        canonical_warning = ""
        if self._sync_canonical_store and self.mlops is not None and hasattr(self.mlops, "store") and c_frames:
            try:
                from rebot_mlops.canonical_store import CanonicalEpisodeMeta

                for idx in range(len(c_frames) - 1):
                    c_frames[idx].q_cmd_rad = list(c_frames[idx + 1].q_act_rad)
                eid = f"ep_teach_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
                c_meta = CanonicalEpisodeMeta(
                    episode_id=eid,
                    task=clean_name,
                    profile_id=self.bridge.profile.profile_id,
                    fps=fps,
                    has_tactile=True,
                    has_video=bool(rgb_frames),
                    outcome="success",
                    annotations=[{"kind": "teach_waypoint", **wp} for wp in waypoints],
                )
                saved_ep = self.mlops.store.save_episode(c_meta, c_frames, rgb_frames=rgb_frames)
                canonical_ep_id = saved_ep.episode_id
            except Exception as exc:
                canonical_ep_id = ""
                canonical_warning = str(exc)

        meta = TaughtPathMeta(
            name=clean_name,
            filename=f"{clean_name}.json",
            description=str(description or "").strip(),
            profile_id=self.bridge.profile.profile_id,
            fps=fps,
            assembly_hash=self.bridge.profile.primary_robot().assets.compiled_hash or "",
            gripper_toggle_count=g_cnt,
            canonical_episode_id=canonical_ep_id,
        )
        saved_meta, file_path = self.path_store.save_path(
            TaughtPathFile(meta=meta, frames=path_frames, waypoints=waypoints),
            overwrite=overwrite,
        )
        with self._lock:
            self._state = "idle"
            self._active = False
            self._last_saved_path_name = saved_meta.name
            if canonical_ep_id:
                self._last_episode_id = canonical_ep_id
            self._frames = []
            self._path_frames = []
            self._rgb_frames = []
            self._waypoints = []
            self._active_elapsed_s = 0.0
            self._segment_id = 0
            self._gripper_events = 0
            self._last_guard_reason = ""
        return {
            "ok": True,
            "path": saved_meta.model_dump(mode="json"),
            "file_path": str(file_path),
            "canonical_episode_id": canonical_ep_id,
            "canonical_warning": canonical_warning,
            "free_teach": self.status_dict(),
        }

    @_session_action
    def discard_session(self) -> dict[str, Any]:
        if self._legacy_mode or self._state not in ("armed", "recording", "paused", "naming"):
            raise RuntimeError("没有可放弃的交互式示教")
        if self._state == "recording" or self._lease_id:
            self._hold()
        self._stop_evdev()
        self._dwell_stop_evt.set()
        self._join_record_thread()
        self._join_dwell_thread()
        with self._lock:
            self._state = "idle"
            self._active = False
            self._legacy_mode = False
            self._frames = []
            self._path_frames = []
            self._rgb_frames = []
            self._waypoints = []
            self._active_elapsed_s = 0.0
            self._segment_id = 0
            self._gripper_events = 0
            self._last_guard_reason = ""
        return {"ok": True, "free_teach": self.status_dict()}

    def shutdown(self) -> None:
        """Stop readers and stream before the bridge unmaps its shared memory."""
        self._stop_evdev()
        self._dwell_stop_evt.set()
        self._replay_cancel_evt.set()
        with self._action_lock:
            self._replay_done.wait()
            self._generation += 1
            try:
                if self._legacy_mode:
                    self.stop_and_save()
                elif self._state == "recording":
                    self._hold()
            finally:
                self._join_record_thread()
                self._join_dwell_thread()

    def on_estop(self) -> None:
        """Signal workers first. An already frozen draft remains safe to save."""
        with self._lock:
            self._generation += 1
            self._dwell_stop_evt.set()
            self._replay_cancel_evt.set()
            self._replay_pause_evt.clear()
            self._stop_evt.set()
            self._active = False
            self._legacy_mode = False
            if self._state != "naming":
                self._state = "idle"
            self._lease_id = ""
            if not self._replay_done.is_set():
                self._replay_error = "estop_latched"
            self._last_guard_reason = "estop_latched"
        self._key_listener.stop(wait=False)

    # ── Named Path Listing, Safety Preview & Event-Preserving Replay ───────

    def list_named_paths(self) -> list[dict[str, Any]]:
        return [m.model_dump(mode="json") for m in self.path_store.list_paths()]

    def delete_named_path(self, name: str) -> dict[str, Any]:
        deleted = self.path_store.delete_path(name)
        return {
            "ok": deleted,
            "name": name,
            "paths_dir": str(self.path_store.root_dir),
            "error": "" if deleted else "not_found",
        }

    def rename_named_path(
        self,
        old_name: str,
        new_name: str,
        *,
        overwrite: bool = False,
        description: str | None = None,
    ) -> dict[str, Any]:
        """Rename a saved named teach path safely without losing frames or colliding with active replay."""
        old_clean = sanitize_path_name(old_name)
        new_clean = sanitize_path_name(new_name)
        with self._lock:
            if (
                self._state in ("replaying", "replay_paused")
                and self._replay_path_name in (old_clean, new_clean)
            ):
                raise RuntimeError("正在回放该示教路径，请先停止回放后再重命名")
        try:
            meta, fpath = self.path_store.rename_path(
                old_clean,
                new_clean,
                overwrite=overwrite,
                description=description,
            )
        except FileNotFoundError:
            return {
                "ok": False,
                "error": "not_found",
                "detail": f"未找到示教路径「{old_clean}」",
                "paths_dir": str(self.path_store.root_dir),
            }
        except FileExistsError:
            return {
                "ok": False,
                "error": "name_exists",
                "name": new_clean,
                "detail": f"示教路径「{new_clean}」已存在，请更换名称或确认覆盖。",
                "paths_dir": str(self.path_store.root_dir),
            }
        with self._lock:
            if self._last_saved_path_name == old_clean:
                self._last_saved_path_name = meta.name
        return {
            "ok": True,
            "old_name": old_clean,
            "name": meta.name,
            "file_path": str(fpath),
            "paths_dir": str(self.path_store.root_dir),
            "meta": meta.model_dump(mode="json"),
        }

    @staticmethod
    def _resample_for_replay(
        frames: list[TaughtPathFrame],
        *,
        target_dt_s: float = 0.05,
        joint_delta_rad: float = 0.03,
        gripper_delta_deg: float = 3.0,
    ) -> tuple[list[list[float]], list[float], list[list[float]], list[float]]:
        """Event-preserving resampling that NEVER drops gripper toggles or pause boundaries."""
        if not frames:
            return [], [], [], []
        kept: list[TaughtPathFrame] = [frames[0]]
        last_kept = frames[0]
        last_q = np.asarray(last_kept.q_act_rad[:6], dtype=np.float64)
        for i in range(1, len(frames) - 1):
            fr = frames[i]
            cur_q = np.asarray(fr.q_act_rad[:6], dtype=np.float64)
            is_event = bool(fr.event)
            seg_changed = int(fr.segment_id) != int(last_kept.segment_id)
            grip_changed = abs(float(fr.gripper_deg) - float(last_kept.gripper_deg)) >= gripper_delta_deg
            dt_ok = (float(fr.t_rel_s) - float(last_kept.t_rel_s)) >= target_dt_s
            dq_ok = float(np.max(np.abs(cur_q - last_q))) >= joint_delta_rad
            if is_event or seg_changed or grip_changed or dt_ok or dq_ok:
                kept.append(fr)
                last_kept = fr
                last_q = cur_q
        if len(frames) > 1:
            kept.append(frames[-1])
        waypoints = [list(f.q_act_rad[:6]) for f in kept]
        grip_profile = [float(f.gripper_deg) for f in kept]
        tcp_pts = [list(f.tcp_pos_m[:3]) for f in kept]
        t_pts = [float(f.t_rel_s) for f in kept]
        return waypoints, grip_profile, tcp_pts, t_pts

    def _replay_model(self):
        try:
            from rebot_grasp_plugins.ik_solver import ChainedPinocchioIK
            return ChainedPinocchioIK(self.bridge.profile), ""
        except Exception as exc:
            return None, str(exc)

    def _validate_motion(self, checker, start, waypoints, grips):
        closed, opened = self._get_ee_limits()
        if min(grips) < closed - 1 or max(grips) > opened + 1:
            raise ValueError("夹爪反馈超出当前标定范围")
        q = np.asarray(waypoints)
        if not np.all(np.isfinite(q)) or np.any(q < checker.dyn.q_min - .01) or np.any(q > checker.dyn.q_max + .01):
            raise ValueError("轨迹超出当前模型关节范围")
        for point in waypoints:
            if not checker.path_collision_free(start, point):
                raise ValueError(f"回放路径自碰撞 {checker.last_collision}")
            start = point

    def _load_replay(self, name: str) -> TaughtPathFile:
        path = self.path_store.load_path(name)
        robot = self.bridge.profile.primary_robot()
        if not path.frames:
            raise ValueError("路径中没有轨迹帧")
        if path.meta.profile_id and path.meta.profile_id != self.bridge.profile.profile_id:
            raise ValueError("示教路径与当前机器人配置不匹配")
        if path.meta.assembly_hash and path.meta.assembly_hash != robot.assets.compiled_hash:
            raise ValueError("示教后机械臂装配已改变，请重新示教")
        return path

    def inspect_replay_plan(self, name_or_query: str, *, speed_scale: float = 1.0) -> dict[str, Any]:
        matches = self.path_store.find_paths(name_or_query)
        if not matches:
            return {
                "ok": False,
                "error": "not_found",
                "query": name_or_query,
                "paths_dir": str(self.path_store.root_dir),
                "candidates": [m.name for m in self.path_store.list_paths()[:10]],
            }
        if len(matches) > 1:
            return {
                "ok": False,
                "error": "ambiguous",
                "query": name_or_query,
                "candidates": [m.model_dump(mode="json") for m in matches[:10]],
            }

        try:
            pfile = self._load_replay(matches[0].name)
        except (ValueError, OSError) as exc:
            return {"ok": False, "error": "invalid_path", "detail": str(exc)}
        meta = pfile.meta
        waypoints, grip_profile, tcp_pts, _t_pts = self._resample_for_replay(pfile.frames)
        st = self.bridge.read_joint_state() or self.belief.joint_state
        start_delta_deg = 0.0
        q_now = None
        if st is not None and waypoints:
            q_now = np.asarray(st.q_act_rad[:6], dtype=np.float64)
            q_start = np.asarray(waypoints[0][:6], dtype=np.float64)
            start_delta_deg = round(float(np.max(np.abs(q_start - q_now)) * 180.0 / np.pi), 2)

        min_clear_mm: float | None = None
        rw, rw_init_err = self._replay_model()
        rw_ok = rw is not None and bool(waypoints) and q_now is not None
        rw_error = "" if rw_ok else (rw_init_err or "缺少路径或当前关节状态")
        if rw_ok:
            try:
                if q_now is not None:
                    self._validate_motion(rw, q_now, waypoints, grip_profile)
            except Exception as exc:
                rw_ok = False
                rw_error = str(exc)

        scale = max(0.25, min(1.5, float(speed_scale)))
        return {
            "ok": True,
            "path": meta.model_dump(mode="json"),
            "revision": pfile.revision(),
            "file_path": str(self.path_store.path_for(meta.name)),
            "waypoints_count": len(waypoints),
            "start_delta_deg": start_delta_deg,
            "speed_scale": round(scale, 2),
            "est_duration_s": round(float(meta.duration_s) / max(0.25, scale), 2),
            "path_ok": rw_ok,
            "right_wall_ok": rw_ok,  # legacy clients
            "right_wall_error": rw_error,
            "min_clearance_mm": min_clear_mm,
            "tcp_preview": tcp_pts[:: max(1, len(tcp_pts) // 30)],
        }

    def replay_named_path(
        self,
        name: str,
        *,
        execution_mode: ExecutionMode = ExecutionMode.SIM_RUN,
        speed_scale: float = 1.0,
        background: bool = False,
        expected_revision: str | None = None,
        enable_evdev: bool | None = None,
    ) -> dict[str, Any]:
        if self.bridge.backend_name == "real" and execution_mode == ExecutionMode.SIM_RUN:
            return {
                "ok": False,
                "error": "sim_run_forbidden_on_real_backend",
                "detail": "真机后端禁止 SIM_RUN 模式回放示教路径，请切换为 REAL_DRY_RUN 预览或 REAL_STEP / REAL_AUTO",
            }
        with self._lock:
            generation = self._generation
            if self._state in ("armed", "recording", "paused", "naming"):
                return {
                    "ok": False,
                    "error": f"teach_session_active:{self._state}",
                    "detail": f"当前示教会话处于 {self._state} 状态，请先保存或放弃后再回放",
                }
            if self._state in ("replaying", "replay_paused"):
                return {"ok": False, "error": "replay_already_running", "detail": "已有示教路径正在回放中"}

        matches = self.path_store.find_paths(name)
        if not matches:
            return {"ok": False, "error": "not_found", "detail": f"未找到示教路径 '{name}'"}
        if len(matches) > 1:
            return {
                "ok": False,
                "error": "ambiguous",
                "detail": f"匹配到多条路径：{[m.name for m in matches[:6]]}",
                "candidates": [m.name for m in matches[:10]],
            }
        try:
            pfile = self._load_replay(matches[0].name)
        except (ValueError, OSError) as exc:
            return {"ok": False, "error": "invalid_path", "detail": str(exc)}
        meta = pfile.meta
        if expected_revision is not None and (meta.name != name or pfile.revision() != expected_revision):
            return {"ok": False, "error": "path_changed", "detail": "路径已更改，请重新预检并确认"}
        return self._play_frames(pfile, execution_mode, speed_scale, background, enable_evdev, generation)

    def _play_frames(self, pfile, execution_mode, speed_scale, background, enable_evdev, generation):
        meta = pfile.meta
        waypoints, grip_profile, tcp_pts, t_pts = self._resample_for_replay(pfile.frames)
        if not waypoints:
            return {"ok": False, "error": f"path_empty:{meta.name}"}

        dry_run = execution_mode == ExecutionMode.REAL_DRY_RUN
        scale = max(0.25, min(1.5, float(speed_scale)))
        spd = max(0.15, min(0.50, 0.35 * scale))
        dt_s = 0.02
        intervals = [dt_s] + [(b - a) / scale for a, b in zip(t_pts, t_pts[1:])]
        rw, wall_error = self._replay_model()
        if rw is None:
            return {"ok": False, "error": "model_unavailable", "detail": wall_error}
        st = self.bridge.read_joint_state()
        if st is None and self.bridge.backend_name != "real":
            st = self.belief.joint_state
        if st is None:
            return {"ok": False, "error": "missing_joint_state"}
        q_now = np.asarray(st.q_act_rad[:6], dtype=np.float64)

        if not np.isfinite(q_now).all() or not np.isfinite(st.gripper_deg):
            return {"ok": False, "error": "invalid_joint_state"}
        # Check actual joint and gripper limits, feedback and self-collision.
        try:
            if self.bridge.backend_name == "real" and not dry_run:
                if not st.motors_enabled or not 0 <= time.monotonic_ns() - st.monotonic_ns <= 100_000_000:
                    raise ValueError("实机关节状态过期或电机未使能")
            self._validate_motion(rw, q_now, waypoints, grip_profile)
        except Exception as exc:
            return {"ok": False, "error": f"path_invalid: {exc}", "detail": str(exc)}

        # The maximum derivative of (1 - cos(pi*u))/2 is pi/2.
        first = np.asarray(waypoints[0], dtype=float)
        g0 = float(st.gripper_deg)
        delta_g = grip_profile[0] - g0
        lead_s = np.pi / 2 * max(np.max(np.abs(first - q_now)) / (0.75 * spd), abs(delta_g) / 360.)
        steps = int(np.ceil(lead_s / dt_s))
        if steps > 1:
            fractions = 0.5 * (1. - np.cos(np.pi * np.arange(1, steps) / steps))
            waypoints = (q_now + fractions[:, None] * (first - q_now)).tolist() + waypoints
            grip_profile = (g0 + fractions * delta_g).tolist() + grip_profile
            intervals = [dt_s] * len(fractions) + intervals

        if dry_run:
            self.belief.set_shadow_trajectory(waypoints, tcp_pts)
            return {
                "ok": True,
                "name": meta.name,
                "waypoints_replayed": len(waypoints),
                "dry_run": True,
                "speed_scale": round(scale, 2),
                "free_teach": self.status_dict(),
            }

        use_evdev = self._default_enable_evdev if enable_evdev is None else bool(enable_evdev)
        with self._action_lock, self._lock:
            if generation != self._generation or self._state != "idle" or not self._replay_done.is_set():
                return {"ok": False, "error": "session_changed", "detail": "预检期间控制状态发生变化，请重新确认"}
            self._generation += 1
            self._replay_done.clear()
            self._state = "replaying"
            self._replay_cancel_evt.clear()
            self._replay_pause_evt.clear()
            self._replay_path_name = meta.name
            self._replay_step = 0
            self._replay_total = len(waypoints)
            self._replay_error = ""
            self._last_hotkey_mono.clear()

        def _on_progress(step: int, total: int) -> None:
            with self._lock:
                self._replay_step = step
                self._replay_total = total

        def _run_stream() -> dict[str, Any]:
            res: dict[str, Any] = {"ok": False, "error": "replay_aborted"}
            try:
                if use_evdev and not self._replay_cancel_evt.is_set():
                    self._key_listener.start(self._on_evdev_action, mode="replay")
                res = self.bridge.stream_joint_trajectory(
                    waypoints,
                    gripper_deg=grip_profile,
                    holder="teach_replay",
                    mode=ControlMode.TRAJ_TRACK,
                    max_speed_rad_s=spd,
                    dt_s=dt_s,
                    dry_run=False,
                    cancel_event=self._replay_cancel_evt,
                    pause_event=self._replay_pause_evt,
                    on_progress=_on_progress,
                    waypoint_intervals_s=intervals,
                    require_arrival=True,
                )
            except Exception as exc:
                res = {"ok": False, "error": str(exc)}
            finally:
                self._stop_evdev()
                with self._lock:
                    self._last_replay_result = dict(res)
                    if self._replay_error != "estop_latched":
                        self._replay_error = "" if res.get("ok") else str(res.get("error") or "")
                    self._replay_pause_evt.clear()
                    if self._state in ("replaying", "replay_paused"):
                        self._state = "idle"
                    self._replay_thread = None
                    self._replay_done.set()
            if background:
                return res
            return {
                "ok": bool(res.get("ok", False)),
                "name": meta.name,
                "waypoints_replayed": len(waypoints),
                "dry_run": False,
                "speed_scale": round(scale, 2),
                **res,
                "free_teach": self.status_dict(),
            }

        if background:
            t = threading.Thread(target=_run_stream, daemon=True, name="rebot-teach-replay")
            with self._lock:
                self._replay_thread = t
            t.start()
            return {
                "ok": True,
                "started": True,
                "background": True,
                "name": meta.name,
                "waypoints_replayed": len(waypoints),
                "dry_run": False,
                "speed_scale": round(scale, 2),
                "free_teach": self.status_dict(),
            }
        with self._lock:
            self._replay_thread = threading.current_thread()
        return _run_stream()

    def toggle_replay_pause(self, *, source: str = "api") -> dict[str, Any]:
        if not self._allow_hotkey("replay_toggle_pause"):
            return {"ok": True, "debounced": True, "source": source, "free_teach": self.status_dict()}
        with self._lock:
            if self._state == "replaying":
                self._replay_pause_evt.set()
                self._state = "replay_paused"
                return {"ok": True, "paused": True, "source": source, "free_teach": self.status_dict()}
            if self._state == "replay_paused":
                from rebot_contracts.authorization import motion_approval
                if self.bridge.backend_name == "real" and not motion_approval.get():
                    return {"ok": False, "error": "local_confirmation_required", "paused": True}
                self._replay_pause_evt.clear()
                self._state = "replaying"
                return {"ok": True, "paused": False, "source": source, "free_teach": self.status_dict()}
        return {"ok": False, "error": "not_replaying", "free_teach": self.status_dict()}

    def stop_replay(self, *, source: str = "api") -> dict[str, Any]:
        with self._lock:
            if self._replay_done.is_set():
                return {"ok": False, "error": "not_replaying", "stopped": False, "free_teach": self.status_dict()}
            self._replay_cancel_evt.set()
            self._replay_pause_evt.clear()
        stopped = self._replay_done.wait(1.5)
        return {"ok": stopped, "source": source, "stopped": stopped, "free_teach": self.status_dict()}

    # ── Legacy Backward-Compatible API (MLRLStudio, HOME wizard, unit tests) ─

    @_session_action
    def start(self, *, task: str = "free_teach_demo", fps: float = 20.0) -> dict[str, Any]:
        with self._lock:
            if self._legacy_mode and self._state == "recording":
                return self.status_dict()
            if self._state != "idle" or not self._replay_done.is_set():
                raise RuntimeError("请先结束当前示教或回放")
        if self.bridge.backend_name == "real":
            sf = self.bridge.get_safety_status()
            if sf.estop_latched or sf.m6_fault_latched:
                raise RuntimeError("急停或 M6 安全监督已锁存，请先解除后再开启示教")
            robot = self.bridge.profile.primary_robot()
            if bool(getattr(robot.calibration_status, "gravity_stale", False)):
                raise RuntimeError("当前装配重力补偿待复核（gravity_stale=True），暂禁实机自由拖动示教")
            if sf.active_mode not in (ControlMode.HOLD_GRAVITY, ControlMode.FREE_TEACH):
                raise RuntimeError(f"机械臂当前处于 {sf.active_mode.name}，请先结束当前控制再开启示教")
        self.bridge.set_free_teach(True, holder="kinesthetic_teach", require_enabled=self.bridge.backend_name == "real")
        self._generation += 1
        with self._lock:
            self._active = True
            self._legacy_mode = True
            self._state = "recording"
            self._task = task.strip() or "free_teach_demo"
            self._fps = max(5.0, min(50.0, float(fps)))
            self._started_ts = time.time()
            self._seg_started_mono = time.monotonic()
            self._active_elapsed_s = 0.0
            self._segment_id = 1
            self._pending_event = ""
            self._gripper_events = 0
            self._last_guard_reason = ""
            self._frames = []
            self._path_frames = []
            self._rgb_frames = []
            self._waypoints = []
        self._start_record_thread()
        return self.status_dict()

    def mark_waypoint(self, label: str = "keyframe") -> dict[str, Any]:
        st = self.bridge.read_joint_state() or self.belief.joint_state
        with self._lock:
            t_rel = round(
                self._active_elapsed_s + max(0.0, time.monotonic() - self._seg_started_mono)
                if self._state == "recording"
                else self._active_elapsed_s,
                3,
            )
            self._pending_event = "waypoint"
        entry = {
            "label": label,
            "t_rel_s": t_rel,
            "q_act_rad": [round(float(x), 5) for x in st.q_act_rad[:6]] if st else [0.0] * 6,
            "tcp_pos_m": [round(float(x), 4) for x in st.tcp_pos_m[:3]] if st else [0.0, 0.0, 0.0],
        }
        with self._lock:
            self._waypoints.append(entry)
        return {"ok": True, "waypoint": entry, "waypoint_count": len(self._waypoints)}

    @_session_action
    def stop_and_save(self) -> dict[str, Any]:
        from rebot_mlops.canonical_store import CanonicalEpisodeMeta

        if not self._legacy_mode:
            raise RuntimeError("没有正在录制的旧版示教")
        self._stop_evdev()
        with self._lock:
            was_active = self._active
            self._active = False
            self._legacy_mode = False
            self._state = "idle"
        self._join_record_thread()
        self._join_dwell_thread()

        free_teach_exit_error = ""
        if was_active:
            try:
                self.bridge.set_free_teach(False)
            except Exception as exc:
                free_teach_exit_error = str(exc)

        with self._lock:
            frames = list(self._frames)
            rgb_frames = list(self._rgb_frames)
            waypoints = list(self._waypoints)
            task = self._task
            fps = self._fps

        if not frames:
            return {
                "ok": False,
                "error": "no_frames_recorded",
                "free_teach_exit_error": free_teach_exit_error,
                "status": self.status_dict(),
            }

        for idx in range(len(frames) - 1):
            frames[idx].q_cmd_rad = list(frames[idx + 1].q_act_rad)

        eid = f"ep_teach_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
        meta = CanonicalEpisodeMeta(
            episode_id=eid,
            task=task,
            profile_id=self.bridge.profile.profile_id,
            fps=fps,
            has_tactile=True,
            has_video=bool(rgb_frames),
            outcome="success",
            annotations=[{"kind": "teach_waypoint", **wp} for wp in waypoints],
        )
        saved = self.mlops.store.save_episode(meta, frames, rgb_frames=rgb_frames)
        with self._lock:
            self._last_episode_id = saved.episode_id
        return {
            "ok": True,
            "episode": saved.model_dump(mode="json"),
            "waypoint_count": len(waypoints),
            "video_frames": len(rgb_frames),
            "free_teach_exit_error": free_teach_exit_error,
            "status": self.status_dict(),
        }

    @_session_action
    def replay_episode(
        self,
        episode_id: str | None = None,
        *,
        execution_mode: ExecutionMode = ExecutionMode.SIM_RUN,
        speed_scale: float = 1.0,
    ) -> dict[str, Any]:
        if self.bridge.backend_name == "real" and execution_mode == ExecutionMode.SIM_RUN:
            return {
                "ok": False,
                "error": "sim_run_forbidden_on_real_backend",
                "detail": "真机后端禁止 SIM_RUN 模式回放示教轨迹，请切换为 REAL_DRY_RUN 预览或 REAL_STEP / REAL_AUTO",
            }
        if self._state != "idle" or not self._replay_done.is_set():
            return {"ok": False, "error": "teach_session_active"}
        generation = self._generation
        eid = episode_id or self._last_episode_id
        if not eid:
            eps = self.mlops.store.list_episodes()
            if not eps:
                return {"ok": False, "error": "no_episodes_available"}
            eid = eps[0].episode_id
        frames = self.mlops.store.load_frames(eid)
        if not frames:
            return {"ok": False, "error": f"episode_empty:{eid}"}

        path = TaughtPathFile(
            meta=TaughtPathMeta(name=eid, filename=f"{eid}.json"),
            frames=[TaughtPathFrame(t_rel_s=f.t_rel_s, q_act_rad=f.q_act_rad[:6],
                                    tcp_pos_m=f.tcp_pos_m[:3], gripper_deg=f.gripper_deg)
                    for f in frames],
        )
        result = self._play_frames(path, execution_mode, speed_scale, False, None, generation)
        return {**result, "episode_id": eid}

    def status_dict(self) -> dict[str, Any]:
        free_teach_active = False
        guard_reason = ""
        try:
            sf = self.bridge.get_safety_status()
            free_teach_active = bool(sf.active_mode == ControlMode.FREE_TEACH)
            guard_reason = str(getattr(sf, "free_teach_guard_reason", "") or "")
            if (sf.estop_latched or sf.m6_fault_latched or
                    (not self._legacy_mode and self._state in ("armed", "paused", "recording")
                     and sf.safety_fault_epoch != self._safety_epoch)) and self._state not in ("idle", "naming"):
                self.on_estop()
        except Exception:
            pass
        closed_deg, open_deg = self._get_ee_limits()
        st_js = self.bridge.read_joint_state() or self.belief.joint_state
        g_deg = round(float(st_js.gripper_deg), 2) if st_js is not None else round(open_deg, 2)
        g_open = bool(g_deg >= 0.5 * (closed_deg + open_deg))
        saved_count = self.path_store.count_paths()
        with self._lock:
            state = self._state
            if state == "recording":
                dur_s = round(self._active_elapsed_s + max(0.0, time.monotonic() - self._seg_started_mono), 2)
            elif state in ("paused", "naming"):
                dur_s = round(self._active_elapsed_s, 2)
            else:
                dur_s = 0.0
            eff_guard = self._last_guard_reason or guard_reason
            progress = round(self._replay_step / max(1, self._replay_total), 3) if self._replay_total > 0 else 0.0
            return {
                # Legacy keys preserved 100%
                "active": self._active,
                "free_teach_active": free_teach_active,
                "guard_reason": eff_guard,
                "task": self._task,
                "fps": self._fps,
                "frames_recorded": len(self._path_frames) if self._path_frames else len(self._frames),
                "video_frames_recorded": len(self._rgb_frames),
                "waypoint_count": len(self._waypoints),
                "last_episode_id": self._last_episode_id,
                "duration_s": dur_s,
                # Interactive drag-teach & named-path keys
                "state": state,
                "session_id": self._session_id,
                "legacy_mode": self._legacy_mode,
                "input_error": self._last_input_error,
                "armed": state == "armed",
                "paused": state == "paused",
                "naming": state == "naming",
                "replaying": state == "replaying",
                "replay_paused": state == "replay_paused",
                "segment_count": max(0, self._segment_id),
                "gripper_deg": g_deg,
                "gripper_open": g_open,
                "gripper_events": self._gripper_events,
                "evdev_active": self._key_listener.active and self._key_listener.device_count > 0,
                "evdev_devices": self._key_listener.active_devices,
                "evdev_error": self._last_evdev_error or self._key_listener.last_error,
                "paths_dir": str(self.path_store.root_dir),
                "saved_paths_count": saved_count,
                "last_saved_path_name": self._last_saved_path_name,
                "replay_path_name": self._replay_path_name,
                "replay_progress": progress,
                "replay_step": self._replay_step,
                "replay_total": self._replay_total,
                "replay_error": self._replay_error,
                "keys": {
                    "toggle": str(self._cfg.get("toggle_key", "KEY_SPACE")),
                    "finish": str(self._cfg.get("finish_key", "KEY_ENTER")),
                    "gripper": str(self._cfg.get("gripper_key", "KEY_G")),
                },
            }
