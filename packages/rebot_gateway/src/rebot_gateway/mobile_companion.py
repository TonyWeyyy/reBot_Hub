"""Phase 2 Mobile Companion backend: QR SVG pairing, >300ms disconnect/lock watchdog, and arm-side companion store."""

from __future__ import annotations

import io
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from rebot_core import BeliefStore, HubRuntimeBridge, HybridTaskGraphEngine, MCAPBlackboxRecorder


def generate_pairing_qr_svg(content: str) -> str:
    """Render a crisp, scannable inline SVG QR code via pure-Python `segno`."""
    try:
        import segno

        qr = segno.make(content, error="m")
        buf = io.BytesIO()
        qr.save(buf, kind="svg", scale=5, border=2, dark="#0f172a", light="#ffffff", xmldecl=False)
        return buf.getvalue().decode("utf-8")
    except Exception:
        return ""


@dataclass
class MobileSessionState:
    client_id: str
    device_name: str = "mobile"
    paired_ts: float = field(default_factory=time.time)
    last_heartbeat_ns: int = field(default_factory=time.monotonic_ns)
    armed: bool = False
    screen_locked: bool = False
    rtt_ms: float = 0.0
    battery_pct: int | None = None


class MobileSafetyWatchdog:
    """Monitors armed mobile companions; triggers L0 safe-stop on >300ms disconnect or screen lock."""

    def __init__(
        self,
        bridge: HubRuntimeBridge,
        engine: HybridTaskGraphEngine,
        *,
        timeout_ms: float = 300.0,
        on_estop: Any = None,
    ) -> None:
        self.bridge = bridge
        self.engine = engine
        self.timeout_ms = max(100.0, float(timeout_ms))
        self._on_estop = on_estop
        self._lock = threading.RLock()
        self._sessions: dict[str, MobileSessionState] = {}
        self._trip_count = 0
        self._last_trip_reason = ""
        self._last_trip_ts: float | None = None
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._watch_loop, daemon=True, name="rebot-mobile-watchdog")
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def register_session(self, client_id: str, device_name: str = "mobile") -> dict[str, Any]:
        with self._lock:
            sess = self._sessions.get(client_id)
            if sess is None:
                sess = MobileSessionState(client_id=client_id, device_name=device_name)
                self._sessions[client_id] = sess
            else:
                sess.device_name = device_name
                sess.last_heartbeat_ns = time.monotonic_ns()
            return self.status_dict()

    def heartbeat(
        self,
        *,
        client_id: str,
        armed: bool = False,
        screen_locked: bool = False,
        page_hidden: bool = False,
        rtt_ms: float = 0.0,
        battery_pct: int | None = None,
        device_name: str = "mobile",
    ) -> dict[str, Any]:
        tripped = False
        trip_reason = ""
        with self._lock:
            sess = self._sessions.get(client_id)
            if sess is None:
                sess = MobileSessionState(client_id=client_id, device_name=device_name)
                self._sessions[client_id] = sess
            was_armed = sess.armed
            sess.last_heartbeat_ns = time.monotonic_ns()
            sess.rtt_ms = float(rtt_ms)
            sess.battery_pct = battery_pct
            sess.screen_locked = bool(screen_locked or page_hidden)

            # Screen lock or app background while armed (or just armed) -> instant L0 safe-stop
            if (was_armed or armed) and sess.screen_locked:
                sess.armed = False
                tripped = True
                trip_reason = f"mobile_screen_locked:{client_id}"
                self._trip_count += 1
                self._last_trip_reason = trip_reason
                self._last_trip_ts = time.time()
            else:
                sess.armed = bool(armed)

        if tripped:
            self._trip_l0(trip_reason)

        out = self.status_dict()
        out["tripped"] = tripped
        out["trip_reason"] = trip_reason
        return out

    def _trip_l0(self, reason: str) -> None:
        self.engine.cancel()
        if callable(self._on_estop):
            try:
                self._on_estop()
            except Exception:
                pass
        self.bridge.trigger_estop(source=reason)

    def _watch_loop(self) -> None:
        timeout_ns = int(self.timeout_ms * 1e6)
        while not self._stop_evt.is_set():
            now_ns = time.monotonic_ns()
            tripped_reasons: list[str] = []
            with self._lock:
                for cid, sess in self._sessions.items():
                    if not sess.armed:
                        continue
                    age_ns = now_ns - sess.last_heartbeat_ns
                    if age_ns > timeout_ns:
                        sess.armed = False
                        reason = f"mobile_disconnect_{int(self.timeout_ms)}ms:{cid}"
                        self._trip_count += 1
                        self._last_trip_reason = reason
                        self._last_trip_ts = time.time()
                        tripped_reasons.append(reason)
            for reason in tripped_reasons:
                self._trip_l0(reason)
            self._stop_evt.wait(timeout=0.02)  # 50 Hz watchdog

    def status_dict(self) -> dict[str, Any]:
        now_ns = time.monotonic_ns()
        with self._lock:
            active_sessions = []
            for sess in self._sessions.values():
                age_ms = round((now_ns - sess.last_heartbeat_ns) / 1e6, 1)
                active_sessions.append(
                    {
                        "client_id": sess.client_id,
                        "device_name": sess.device_name,
                        "armed": sess.armed,
                        "screen_locked": sess.screen_locked,
                        "age_ms": age_ms,
                        "online": age_ms < 5000.0,
                        "rtt_ms": round(sess.rtt_ms, 1),
                        "battery_pct": sess.battery_pct,
                    }
                )
            return {
                "timeout_ms": self.timeout_ms,
                "armed_count": sum(1 for s in self._sessions.values() if s.armed),
                "online_count": sum(1 for s in active_sessions if s["online"]),
                "trip_count": self._trip_count,
                "last_trip_reason": self._last_trip_reason,
                "last_trip_ts": self._last_trip_ts,
                "sessions": active_sessions,
            }


class ArmSideCompanionStore:
    """Stores arm-side calibration samples, episode/RL annotations, and latest mirrored approval card."""

    def __init__(self, belief: BeliefStore, recorder: MCAPBlackboxRecorder) -> None:
        self.belief = belief
        self.recorder = recorder
        self._lock = threading.RLock()
        self._calib_samples: deque[dict[str, Any]] = deque(maxlen=64)
        self._annotations: deque[dict[str, Any]] = deque(maxlen=100)
        self._mirrored_card: dict[str, Any] | None = None
        self._teleop_6d_enabled: bool = False

    def set_mirrored_card(self, card_dict: dict[str, Any] | None) -> None:
        with self._lock:
            self._mirrored_card = card_dict

    def clear_mirrored_card(self) -> None:
        with self._lock:
            self._mirrored_card = None

    def capture_calib_sample(
        self,
        *,
        label: str = "handeye_pose",
        cam_id: str = "wrist_rgbd",
        mode: str = "eye_in_hand",
        marker_info: dict[str, Any] | None = None,
        source: str = "manual",
        q_act_rad: list[float] | None = None,
        tcp_pos_m: list[float] | None = None,
        tcp_quat_wxyz: list[float] | None = None,
    ) -> dict[str, Any]:
        js = self.belief.joint_state
        norm_mode = "eye_to_hand" if mode == "eye_to_hand" else "eye_in_hand"
        with self._lock:
            next_idx = max((int(s.get("sample_idx") or 0) for s in self._calib_samples), default=0) + 1
            sample: dict[str, Any] = {
                "sample_idx": next_idx,
                "ts": round(time.time(), 3),
                "label": label,
                "cam_id": cam_id,
                "mode": norm_mode,
                "source": source,
                "q_act_rad": [round(float(x), 5) for x in (q_act_rad if q_act_rad is not None else js.q_act_rad)],
                "tcp_pos_m": [round(float(x), 5) for x in (tcp_pos_m if tcp_pos_m is not None else js.tcp_pos_m)],
                "tcp_quat_wxyz": [round(float(x), 5) for x in (tcp_quat_wxyz if tcp_quat_wxyz is not None else js.tcp_quat_wxyz)],
                "marker_detected": bool(marker_info and marker_info.get("detected")),
            }
            if marker_info and marker_info.get("detected"):
                sample["intrinsics"] = marker_info.get("intrinsics")
                sample["marker_id"] = int(marker_info.get("marker_id", -1))
                sample["marker_cam_xyz"] = list(marker_info["marker_cam_xyz"])
                if "marker_cam_quat_wxyz" in marker_info:
                    sample["marker_cam_quat_wxyz"] = list(marker_info["marker_cam_quat_wxyz"])
                sample["depth_refined"] = bool(marker_info.get("depth_refined", False))
                sample["sharpness"] = float(marker_info.get("sharpness", 0.0))
                sample["area_ratio"] = float(marker_info.get("area_ratio", 0.0))
                sample["marker_size_m"] = float(marker_info.get("marker_size_m", 0.05))
                sample["dict_name"] = str(marker_info.get("dict_name", "DICT_4X4_50"))
            self._calib_samples.append(sample)
        if self.recorder.is_recording:
            self.recorder.record_event("calib_sample", sample)
        return sample

    def delete_calib_sample(
        self,
        sample_idx: int,
        *,
        mode: str | None = None,
        cam_id: str | None = None,
    ) -> bool:
        with self._lock:
            kept: list[dict[str, Any]] = []
            removed = False
            for s in self._calib_samples:
                match_idx = int(s.get("sample_idx") or -1) == int(sample_idx)
                match_mode = (not mode) or (s.get("mode", "eye_in_hand") == mode)
                match_cam = (not cam_id) or (s.get("cam_id") == cam_id)
                if match_idx and match_mode and match_cam and not removed:
                    removed = True
                    continue
                kept.append(s)
            if removed:
                self._calib_samples.clear()
                self._calib_samples.extend(kept)
            return removed

    def get_calib_samples(self, *, mode: str | None = None, cam_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._calib_samples)
        if mode:
            items = [s for s in items if s.get("mode", "eye_in_hand") == mode]
        if cam_id:
            items = [s for s in items if s.get("cam_id") == cam_id]
        return items

    def clear_calib_samples(self, *, mode: str | None = None, cam_id: str | None = None) -> int:
        with self._lock:
            if not mode and not cam_id:
                removed = len(self._calib_samples)
                self._calib_samples.clear()
                return removed
            kept = []
            for s in self._calib_samples:
                match_mode = (not mode) or (s.get("mode", "eye_in_hand") == mode)
                match_cam = (not cam_id) or (s.get("cam_id") == cam_id)
                if not (match_mode and match_cam):
                    kept.append(s)
            removed = len(self._calib_samples) - len(kept)
            self._calib_samples.clear()
            self._calib_samples.extend(kept)
            return removed

    def add_annotation(
        self,
        *,
        outcome: str,
        note: str = "",
        tags: list[str] | None = None,
        source: str = "mobile_companion",
    ) -> dict[str, Any]:
        js = self.belief.joint_state
        tac = self.belief.tactile
        entry = {
            "id": f"ann_{int(time.time() * 1000)}",
            "ts": round(time.time(), 3),
            "outcome": outcome,
            "note": note.strip(),
            "tags": list(tags or []),
            "source": source,
            "file_id": self.recorder.active_path.name if self.recorder.is_recording and self.recorder.active_path else "",
            "tcp_pos_m": [round(float(x), 4) for x in js.tcp_pos_m],
            "tactile_total_adc": round(float(tac.total_force_adc), 1),
        }
        with self._lock:
            self._annotations.appendleft(entry)
        if self.recorder.is_recording:
            self.recorder.record_event("episode_annotation", entry)
        return entry

    def set_teleop_6d_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._teleop_6d_enabled = bool(enabled)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            eih_count = sum(1 for s in self._calib_samples if s.get("mode", "eye_in_hand") == "eye_in_hand")
            eth_count = sum(1 for s in self._calib_samples if s.get("mode") == "eye_to_hand")
            by_cam: dict[str, int] = {}
            aruco_by_cam: dict[str, int] = {}
            for s in self._calib_samples:
                cid = str(s.get("cam_id") or "wrist_rgbd")
                by_cam[cid] = by_cam.get(cid, 0) + 1
                if s.get("marker_detected"):
                    aruco_by_cam[cid] = aruco_by_cam.get(cid, 0) + 1
            return {
                "calib_sample_count": len(self._calib_samples),
                "calib_sample_counts_by_mode": {
                    "eye_in_hand": eih_count,
                    "eye_to_hand": eth_count,
                },
                "calib_sample_counts_by_cam": by_cam,
                "aruco_detected_counts_by_cam": aruco_by_cam,
                "calib_samples": [
                    {
                        "sample_idx": s.get("sample_idx"),
                        "ts": s.get("ts"),
                        "label": s.get("label"),
                        "cam_id": s.get("cam_id"),
                        "mode": s.get("mode", "eye_in_hand"),
                        "source": s.get("source", "manual"),
                        "marker_detected": bool(s.get("marker_detected", False)),
                        "marker_id": s.get("marker_id"),
                        "marker_cam_xyz": s.get("marker_cam_xyz"),
                        "depth_refined": bool(s.get("depth_refined", False)),
                        "sharpness": s.get("sharpness"),
                    }
                    for s in list(self._calib_samples)[-32:]
                ],
                "recent_calib_samples": list(self._calib_samples)[-5:],
                "annotation_count": len(self._annotations),
                "recent_annotations": list(self._annotations)[:10],
                "mirrored_card": self._mirrored_card,
                "teleop_6d_enabled": self._teleop_6d_enabled,
            }
