"""MCAP blackbox telemetry/event recorder and timeline replayer."""

from __future__ import annotations

import base64
import json
import threading
import time
from pathlib import Path
from typing import Any

from mcap.reader import make_reader
from mcap.writer import Writer
from rebot_contracts import HardwareProfile, get_assets_root

from .belief_store import BeliefStore


class MCAPBlackboxRecorder:
    """Records synchronized robot state, tactile, safety, belief, graph events, and camera snapshots to .mcap."""

    def __init__(
        self,
        belief: BeliefStore,
        profile: HardwareProfile,
        *,
        output_dir: Path | None = None,
        sample_hz: float = 15.0,
        camera_frame_getter: Any | None = None,
        camera_fps: float = 4.0,
    ) -> None:
        self.belief = belief
        self.profile = profile
        self.output_dir = Path(output_dir or (get_assets_root() / "recordings"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sample_hz = max(1.0, float(sample_hz))
        self._camera_frame_getter = camera_frame_getter
        self._camera_fps = max(0.5, float(camera_fps))

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._fh: Any = None
        self._writer: Writer | None = None
        self._channels: dict[str, int] = {}
        self.active_path: Path | None = None
        self._started_ns: int = 0
        self._msg_count: int = 0

    @property
    def is_recording(self) -> bool:
        return self._writer is not None and not self._stop_evt.is_set()

    def _ensure_channel(self, topic: str) -> int:
        assert self._writer is not None
        if topic not in self._channels:
            schema_id = self._writer.register_schema(
                name=f"rebot.{topic.strip('/').replace('/', '.')}",
                encoding="jsonschema",
                data=b'{"type":"object"}',
            )
            self._channels[topic] = self._writer.register_channel(
                schema_id=schema_id,
                topic=topic,
                message_encoding="json",
            )
        return self._channels[topic]

    def _write_json(self, topic: str, payload: dict[str, Any], ts_ns: int | None = None) -> None:
        with self._lock:
            if self._writer is None:
                return
            ch = self._ensure_channel(topic)
            now = int(ts_ns or time.time_ns())
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._writer.add_message(channel_id=ch, log_time=now, publish_time=now, data=raw)
            self._msg_count += 1

    def start(self, tag: str = "session") -> Path:
        if self.is_recording and self.active_path is not None:
            return self.active_path
        ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        clean_tag = "".join(c if c.isalnum() or c in "-_" else "_" for c in tag)[:32] or "session"
        path = self.output_dir / f"rebot_{ts}_{clean_tag}.mcap"
        self._fh = path.open("wb")
        self._writer = Writer(self._fh)
        self._writer.start(profile="rebot_hub_v1", library="rebot_core")
        self._channels.clear()
        self._started_ns = time.time_ns()
        self._msg_count = 0
        self.active_path = path

        # Persist full HardwareProfile metadata at t=0
        self._write_json("/meta/profile", self.profile.model_dump(mode="json"), ts_ns=self._started_ns)

        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True, name="rebot-mcap-rec")
        self._thread.start()
        return path

    def record_graph_event(self, event: dict[str, Any]) -> None:
        if self.is_recording:
            self._write_json("/graph/event", event)

    def record_event(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.is_recording:
            clean = "".join(c if c.isalnum() or c in "_-" else "_" for c in event_type) or "misc"
            self._write_json(f"/companion/{clean}", payload)

    def _sample_loop(self) -> None:
        period = 1.0 / self.sample_hz
        cam_period = 1.0 / self._camera_fps
        last_cam = 0.0
        while not self._stop_evt.is_set():
            t0 = time.perf_counter()
            now_ns = time.time_ns()
            snap = self.belief.snapshot_dict()
            self._write_json("/robot/joint_state", snap["joint_state"], ts_ns=now_ns)
            self._write_json("/robot/tactile", snap["tactile"], ts_ns=now_ns)
            self._write_json("/robot/safety", snap["safety"], ts_ns=now_ns)
            self._write_json(
                "/world/belief",
                {
                    "detected_objects": snap["detected_objects"],
                    "held_object": snap["held_object"],
                    "shadow_trajectory": snap["shadow_trajectory"],
                    "active_graph": snap["active_graph"],
                },
                ts_ns=now_ns,
            )
            if self._camera_frame_getter is not None and (t0 - last_cam) >= cam_period:
                last_cam = t0
                try:
                    jpeg_bytes = self._camera_frame_getter("rgb")
                    if jpeg_bytes:
                        self._write_json(
                            "/camera/rgb/jpeg",
                            {"jpeg_b64": base64.b64encode(jpeg_bytes).decode("ascii")},
                            ts_ns=now_ns,
                        )
                except Exception:
                    pass
            rem = period - (time.perf_counter() - t0)
            if rem > 0.0:
                self._stop_evt.wait(timeout=rem)

    def stop(self) -> dict[str, Any]:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        path = self.active_path
        count = self._msg_count
        with self._lock:
            if self._writer is not None:
                try:
                    self._writer.finish()
                finally:
                    self._writer = None
            if self._fh is not None:
                try:
                    self._fh.close()
                finally:
                    self._fh = None
        return {
            "path": str(path) if path else "",
            "file_id": path.name if path else "",
            "message_count": count,
        }


class MCAPBlackboxReplayer:
    """Reads recorded ReBot Hub .mcap files for timeline scrubbing and post-mortem replay."""

    def __init__(self, recordings_dir: Path | None = None) -> None:
        self.recordings_dir = Path(recordings_dir or (get_assets_root() / "recordings"))
        self.recordings_dir.mkdir(parents=True, exist_ok=True)

    def list_recordings(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for p in sorted(self.recordings_dir.glob("*.mcap"), key=lambda x: x.stat().st_mtime, reverse=True):
            st = p.stat()
            items.append(
                {
                    "file_id": p.name,
                    "path": str(p),
                    "size_bytes": st.st_size,
                    "modified_ts": st.st_mtime,
                }
            )
        return items

    def _resolve_file(self, file_id_or_path: str | Path) -> Path:
        base_dir = self.recordings_dir.resolve()
        if isinstance(file_id_or_path, Path):
            p = file_id_or_path.resolve()
            if p.is_file():
                return p
        raw = str(file_id_or_path).strip()
        if not raw or ".." in Path(raw).parts or "/" in raw or "\\" in raw:
            raise FileNotFoundError(f"Invalid MCAP file_id: {file_id_or_path}")
        cand = (base_dir / raw).resolve()
        if not cand.is_relative_to(base_dir) or not cand.is_file():
            raise FileNotFoundError(f"MCAP recording not found: {file_id_or_path}")
        return cand

    def read_timeline(self, file_id_or_path: str | Path) -> dict[str, Any]:
        path = self._resolve_file(file_id_or_path)
        start_ns: int | None = None
        end_ns: int = 0
        topics: dict[str, int] = {}
        events: list[dict[str, Any]] = []
        profile_id = ""
        with path.open("rb") as fh:
            reader = make_reader(fh)
            for _schema, channel, message in reader.iter_messages():
                if start_ns is None:
                    start_ns = message.log_time
                end_ns = max(end_ns, message.log_time)
                topics[channel.topic] = topics.get(channel.topic, 0) + 1
                if channel.topic == "/meta/profile":
                    payload = json.loads(message.data.decode("utf-8"))
                    profile_id = str(payload.get("profile_id", ""))
                elif channel.topic == "/graph/event":
                    ev = json.loads(message.data.decode("utf-8"))
                    ev["t_rel_s"] = round((message.log_time - (start_ns or message.log_time)) * 1e-9, 3)
                    events.append(ev)
        duration_s = max(0.0, ((end_ns - start_ns) * 1e-9) if start_ns is not None else 0.0)
        return {
            "file_id": path.name,
            "path": str(path),
            "profile_id": profile_id,
            "duration_s": round(duration_s, 3),
            "topics": topics,
            "total_messages": sum(topics.values()),
            "events": events,
        }

    def get_frame_at(self, file_id_or_path: str | Path, t_rel_s: float) -> dict[str, Any]:
        """Return reconstructed state snapshot at relative timestamp ``t_rel_s``."""
        path = self._resolve_file(file_id_or_path)
        t_target = max(0.0, float(t_rel_s))
        start_ns: int | None = None
        state: dict[str, Any] = {
            "t_rel_s": t_target,
            "joint_state": None,
            "tactile": None,
            "safety": None,
            "world_belief": None,
            "camera_rgb_b64": None,
            "events_so_far": [],
        }
        with path.open("rb") as fh:
            reader = make_reader(fh)
            for _schema, channel, message in reader.iter_messages():
                if start_ns is None:
                    start_ns = message.log_time
                rel = (message.log_time - start_ns) * 1e-9
                if rel > t_target + 1e-6:
                    break
                data = json.loads(message.data.decode("utf-8"))
                if channel.topic == "/robot/joint_state":
                    state["joint_state"] = data
                elif channel.topic == "/robot/tactile":
                    state["tactile"] = data
                elif channel.topic == "/robot/safety":
                    state["safety"] = data
                elif channel.topic == "/world/belief":
                    state["world_belief"] = data
                elif channel.topic == "/camera/rgb/jpeg":
                    state["camera_rgb_b64"] = data.get("jpeg_b64")
                elif channel.topic == "/graph/event":
                    data["t_rel_s"] = round(rel, 3)
                    state["events_so_far"].append(data)
        return state
