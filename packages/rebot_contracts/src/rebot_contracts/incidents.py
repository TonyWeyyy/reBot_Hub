"""Automatic incident capture with pre/post fault windows, coalescing, and gzip timelines.

Pure Python stdlib so `.envs/rt` remains strictly zero-AI.
Layout inside `<hub_log>/<session_id>/incidents/<incident_id>/`:
  - `summary.json`      Human/agent-readable metadata, triggers, completeness flags, linked artifacts
  - `timeline.jsonl.gz` Compressed pure-numeric pre-5s / post-3s control, tactile & vision samples
"""

from __future__ import annotations

from datetime import datetime
import gzip
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable

from .hub_logging import (
    _sanitize_value,
    get_active_log_session_dir,
    get_log_context,
    log_hub_event,
    register_artifact,
    sanitize_text,
    write_text_atomic,
)

DEFAULT_PRE_S = 5.0
DEFAULT_POST_S = 3.0
DEFAULT_COALESCE_S = 3.0
MAX_WINDOW_S = 15.0

_INC_SEQ_LOCK = threading.Lock()
_INC_SEQ = 0


def _allocate_incident_id() -> str:
    global _INC_SEQ
    with _INC_SEQ_LOCK:
        _INC_SEQ += 1
        seq = _INC_SEQ
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"INC-{ts}_{os.getpid()}_{seq:03d}"


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


class IncidentManager:
    """Thread-safe incident window manager with fault coalescing and async gzip flush."""

    def __init__(
        self,
        *,
        pre_s: float = DEFAULT_PRE_S,
        post_s: float = DEFAULT_POST_S,
        coalesce_s: float = DEFAULT_COALESCE_S,
        max_window_s: float = MAX_WINDOW_S,
        session_dir_getter: Callable[[], Path | None] | None = None,
        sample_provider: Callable[[int, int], list[dict[str, Any]]] | None = None,
        marker_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.pre_s = max(0.5, float(pre_s))
        self.post_s = max(0.5, float(post_s))
        self.coalesce_s = max(0.2, float(coalesce_s))
        self.max_window_s = max(self.pre_s + self.post_s, float(max_window_s))
        self._session_dir_getter = session_dir_getter or get_active_log_session_dir
        self._sample_provider = sample_provider
        self._marker_callback = marker_callback
        self._lock = threading.RLock()
        self._active: dict[str, Any] | None = None
        self._timer: threading.Timer | None = None
        self._recent_ids: list[str] = []

    def set_marker_callback(self, cb: Callable[[dict[str, Any]], None] | None) -> None:
        with self._lock:
            self._marker_callback = cb

    def set_sample_provider(self, cb: Callable[[int, int], list[dict[str, Any]]] | None) -> None:
        with self._lock:
            self._sample_provider = cb

    def active_incident_id(self) -> str:
        with self._lock:
            return str(self._active["incident_id"]) if self._active else ""

    def trigger_incident(
        self,
        reason_code: str,
        subsystem: str,
        summary: str,
        *,
        severity: str = "ERROR",
        details: dict[str, Any] | None = None,
        pre_samples: list[dict[str, Any]] | None = None,
        diag_ctx: dict[str, Any] | None = None,
        post_s: float | None = None,
        flush_now: bool = False,
        session_dir: Path | None = None,
    ) -> str:
        """Open a new incident window or coalesce into the active nearby window (<= coalesce_s)."""
        now_ns = time.monotonic_ns()
        now_ts = time.time()
        now_iso = datetime.now().isoformat(timespec="milliseconds")
        ctx = dict(get_log_context())
        if diag_ctx:
            for k, v in diag_ctx.items():
                if v not in (None, ""):
                    ctx[k] = str(v)[:160]
        safe_details = _sanitize_value(details) if details else {}
        trigger_entry = {
            "ts": round(now_ts, 4),
            "iso": now_iso,
            "monotonic_ns": now_ns,
            "reason_code": str(reason_code),
            "subsystem": str(subsystem),
            "severity": str(severity).upper(),
            "summary": sanitize_text(str(summary), max_len=600),
            "trace_id": ctx.get("trace_id", ""),
            "op_id": ctx.get("op_id", ""),
            "run_id": ctx.get("run_id", ""),
            "node_id": ctx.get("node_id", ""),
            "plugin_id": ctx.get("plugin_id", ""),
            "details": safe_details,
        }

        target_post_s = self.post_s if post_s is None else max(0.0, float(post_s))
        pre_ns = int(self.pre_s * 1e9)
        post_ns = int(target_post_s * 1e9)
        max_ns = int(self.max_window_s * 1e9)
        coalesce_ns = int(self.coalesce_s * 1e9)

        marker_cb = None
        marker_payload: dict[str, Any] | None = None
        to_flush: dict[str, Any] | None = None

        with self._lock:
            sdir = session_dir or self._session_dir_getter()
            if self._active is not None:
                last_ns = int(self._active["last_trigger_ns"])
                window_start = int(self._active["window_start_ns"])
                can_coalesce = (
                    (now_ns - last_ns) <= coalesce_ns
                    and (now_ns - window_start) < max_ns
                    and (sdir is None or self._active["session_dir"] == sdir)
                )
                if can_coalesce:
                    self._active["triggers"].append(trigger_entry)
                    self._active["last_trigger_ns"] = now_ns
                    new_end = min(window_start + max_ns, now_ns + post_ns)
                    self._active["window_end_ns"] = max(int(self._active["window_end_ns"]), new_end)
                    if self._sev_rank(trigger_entry["severity"]) > self._sev_rank(self._active["severity"]):
                        self._active["severity"] = trigger_entry["severity"]
                    if pre_samples:
                        self._active["extra_samples"].extend(pre_samples)
                    inc_id = str(self._active["incident_id"])
                    if flush_now:
                        to_flush = self._pop_active_locked()
                    else:
                        self._reschedule_timer_locked(max(0.1, (int(self._active["window_end_ns"]) - now_ns) * 1e-9))
                else:
                    # Close previous window before starting new one
                    to_flush = self._pop_active_locked()
                    inc_id = self._open_active_locked(sdir, trigger_entry, now_ns, pre_ns, post_ns, ctx, pre_samples)
                    if flush_now:
                        old_to_flush = to_flush
                        to_flush = self._pop_active_locked()
                        if old_to_flush is not None:
                            threading.Thread(target=self._write_bundle, args=(old_to_flush, "superseded_by_new_incident"), daemon=True, name="rebot-inc-flush").start()
            else:
                inc_id = self._open_active_locked(sdir, trigger_entry, now_ns, pre_ns, post_ns, ctx, pre_samples)
                if flush_now:
                    to_flush = self._pop_active_locked()

            marker_cb = self._marker_callback
            marker_payload = {
                "incident_id": inc_id,
                "reason_code": trigger_entry["reason_code"],
                "subsystem": trigger_entry["subsystem"],
                "severity": trigger_entry["severity"],
                "summary": trigger_entry["summary"],
                "trace_id": trigger_entry["trace_id"],
                "op_id": trigger_entry["op_id"],
                "run_id": trigger_entry["run_id"],
                "monotonic_ns": now_ns,
                "ts": trigger_entry["ts"],
            }

        if marker_cb is not None and marker_payload is not None:
            try:
                marker_cb(marker_payload)
            except Exception:
                pass

        log_hub_event(
            subsystem,
            "incident_triggered",
            level=severity if severity in ("WARNING", "ERROR", "CRITICAL") else "ERROR",
            summary=f"[{inc_id}] {summary}",
            reason_code=reason_code,
            incident_id=inc_id,
            trace_id=trigger_entry["trace_id"],
            op_id=trigger_entry["op_id"],
            run_id=trigger_entry["run_id"],
            data={"reason_code": reason_code, "details": safe_details},
        )

        if to_flush is not None:
            if flush_now:
                self._write_bundle(to_flush, "")
            else:
                threading.Thread(
                    target=self._write_bundle,
                    args=(to_flush, ""),
                    daemon=True,
                    name="rebot-inc-flush",
                ).start()
        return inc_id

    @staticmethod
    def _sev_rank(sev: str) -> int:
        return {"INFO": 1, "WARNING": 2, "ERROR": 3, "CRITICAL": 4}.get(str(sev).upper(), 2)

    def _open_active_locked(
        self,
        sdir: Path | None,
        trigger_entry: dict[str, Any],
        now_ns: int,
        pre_ns: int,
        post_ns: int,
        ctx: dict[str, str],
        pre_samples: list[dict[str, Any]] | None,
    ) -> str:
        inc_id = _allocate_incident_id()
        self._active = {
            "incident_id": inc_id,
            "session_dir": sdir,
            "primary_reason": trigger_entry["reason_code"],
            "primary_subsystem": trigger_entry["subsystem"],
            "severity": trigger_entry["severity"],
            "first_trigger_ns": now_ns,
            "last_trigger_ns": now_ns,
            "window_start_ns": now_ns - pre_ns,
            "window_end_ns": now_ns + post_ns,
            "pre_s": self.pre_s,
            "post_s": round(post_ns * 1e-9, 2),
            "triggers": [trigger_entry],
            "diag_ctx": ctx,
            "extra_samples": list(pre_samples or []),
            "linked_artifacts": [],
        }
        self._recent_ids.append(inc_id)
        del self._recent_ids[:-50]
        if post_ns > 0:
            self._reschedule_timer_locked(max(0.05, post_ns * 1e-9))
        return inc_id

    def _reschedule_timer_locked(self, delay_s: float) -> None:
        if self._timer is not None:
            try:
                self._timer.cancel()
            except Exception:
                pass
        t = threading.Timer(delay_s, self._on_timer)
        t.daemon = True
        t.name = "rebot-inc-timer"
        self._timer = t
        t.start()

    def _pop_active_locked(self) -> dict[str, Any] | None:
        if self._timer is not None:
            try:
                self._timer.cancel()
            except Exception:
                pass
            self._timer = None
        bundle = self._active
        self._active = None
        return bundle

    def _on_timer(self) -> None:
        with self._lock:
            if self._active is None:
                return
            rem_s = (int(self._active["window_end_ns"]) - time.monotonic_ns()) * 1e-9
            if rem_s > 0.05:
                self._reschedule_timer_locked(rem_s)
                return
            bundle = self._pop_active_locked()
        if bundle is not None:
            self._write_bundle(bundle, "")

    def link_artifact(self, incident_id: str, path: str | Path, kind: str) -> None:
        with self._lock:
            if self._active is not None and self._active["incident_id"] == incident_id:
                self._active["linked_artifacts"].append({"kind": kind, "path": str(path), "name": Path(path).name})
                return
        # If already flushed, patch summary.json directly
        sdir = self._session_dir_getter()
        if sdir is None:
            return
        sp = sdir / "incidents" / incident_id / "summary.json"
        if not sp.is_file():
            return
        try:
            doc = json.loads(sp.read_text(encoding="utf-8"))
            arts = list(doc.get("linked_artifacts") or [])
            arts.append({"kind": kind, "path": str(path), "name": Path(path).name})
            doc["linked_artifacts"] = arts
            write_text_atomic(sp, json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
        except Exception:
            pass

    def flush_pending(self, exit_reason: str = "shutdown") -> bool:
        """Synchronously flush any open incident window (e.g. on process exit or disconnect)."""
        with self._lock:
            bundle = self._pop_active_locked()
        if bundle is None:
            return False
        self._write_bundle(bundle, exit_reason)
        return True

    def append_samples(self, samples: list[dict[str, Any]]) -> None:
        if not samples:
            return
        with self._lock:
            if self._active is not None:
                # Cap in-memory extra samples to keep memory strictly bounded
                if len(self._active["extra_samples"]) < 4000:
                    self._active["extra_samples"].extend(samples[: 4000 - len(self._active["extra_samples"])])

    def _write_bundle(self, bundle: dict[str, Any], exit_reason: str) -> None:
        sdir: Path | None = bundle.get("session_dir") or self._session_dir_getter()
        if sdir is None:
            return
        inc_id = str(bundle["incident_id"])
        inc_dir = sdir / "incidents" / inc_id
        try:
            inc_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            return

        w_start = int(bundle["window_start_ns"])
        w_end = int(bundle["window_end_ns"])
        first_ns = int(bundle["first_trigger_ns"])
        now_ns = time.monotonic_ns()

        samples: list[dict[str, Any]] = []
        if self._sample_provider is not None:
            try:
                provided = self._sample_provider(w_start, max(w_end, now_ns))
                if provided:
                    samples.extend(provided)
            except Exception:
                pass
        extra = bundle.get("extra_samples") or []
        if extra:
            samples.extend(extra)

        # Deduplicate & sort by (monotonic_ns, stream)
        seen: set[tuple[Any, Any]] = set()
        deduped: list[dict[str, Any]] = []
        for s in samples:
            if not isinstance(s, dict):
                continue
            m_ns = int(s.get("monotonic_ns") or s.get("mono_ns") or 0)
            if m_ns and (m_ns < w_start - 100_000_000 or m_ns > w_end + 100_000_000):
                continue
            key = (m_ns, s.get("stream", s.get("seq", "")))
            if key in seen and m_ns != 0:
                continue
            seen.add(key)
            deduped.append(s)
        deduped.sort(key=lambda r: int(r.get("monotonic_ns") or r.get("mono_ns") or 0))

        # Assess window completeness truthfully (never fabricate missing samples)
        incomplete = False
        missing_notes: list[str] = []
        actual_pre_s = 0.0
        actual_post_s = 0.0
        valid_ns = [int(r.get("monotonic_ns") or r.get("mono_ns") or 0) for r in deduped if (r.get("monotonic_ns") or r.get("mono_ns"))]
        if valid_ns:
            actual_pre_s = round(max(0.0, (first_ns - min(valid_ns)) * 1e-9), 2)
            actual_post_s = round(max(0.0, (max(valid_ns) - int(bundle["last_trigger_ns"])) * 1e-9), 2)
        else:
            incomplete = True
            missing_notes.append("无高频环形缓冲采样帧")

        target_post_s = float(bundle.get("post_s", self.post_s))
        if exit_reason:
            if now_ns < w_end - 250_000_000:
                incomplete = True
                missing_notes.append(f"窗口因 {exit_reason} 提前结束（故障后仅覆盖 {actual_post_s:.2f}s / 目标 {target_post_s:.2f}s）")
        if valid_ns and target_post_s >= 1.0 and actual_post_s < target_post_s * 0.5:
            incomplete = True
            missing_notes.append(f"故障后样本不足（{actual_post_s:.2f}s / {target_post_s:.2f}s）")
        if valid_ns and self.pre_s >= 2.0 and actual_pre_s < self.pre_s * 0.5:
            incomplete = True
            missing_notes.append(f"故障前样本不足（{actual_pre_s:.2f}s / {self.pre_s:.2f}s）")

        stream_counts: dict[str, int] = {}
        for row in deduped:
            st = str(row.get("stream") or "unknown")
            stream_counts[st] = stream_counts.get(st, 0) + 1

        tl_path = inc_dir / "timeline.jsonl.gz"
        try:
            with gzip.open(tl_path, "wt", encoding="utf-8", compresslevel=6) as gz:
                for row in deduped:
                    gz.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
        except OSError:
            incomplete = True
            missing_notes.append("timeline.jsonl.gz 写入失败")

        triggers = list(bundle["triggers"])
        summary_doc = {
            "schema_version": 2,
            "incident_id": inc_id,
            "session_id": sdir.name,
            "primary_reason": bundle["primary_reason"],
            "primary_subsystem": bundle["primary_subsystem"],
            "severity": bundle["severity"],
            "coalesced_count": len(triggers),
            "first_trigger_iso": triggers[0]["iso"],
            "first_trigger_ts": triggers[0]["ts"],
            "first_trigger_monotonic_ns": first_ns,
            "last_trigger_monotonic_ns": int(bundle["last_trigger_ns"]),
            "window_start_ns": w_start,
            "window_end_ns": w_end,
            "pre_s": self.pre_s,
            "post_s": target_post_s,
            "actual_pre_s": actual_pre_s,
            "actual_post_s": actual_post_s,
            "incomplete": incomplete,
            "missing_range_note": "；".join(missing_notes),
            "exit_reason": exit_reason,
            "sample_counts": stream_counts,
            "total_samples": len(deduped),
            "triggers": triggers,
            "diag_ctx": bundle.get("diag_ctx") or {},
            "linked_artifacts": list(bundle.get("linked_artifacts") or []),
            "timeline_file": tl_path.name,
            "timeline_bytes": tl_path.stat().st_size if tl_path.is_file() else 0,
        }
        sum_path = inc_dir / "summary.json"
        try:
            write_text_atomic(sum_path, json.dumps(summary_doc, ensure_ascii=False, indent=2, default=_json_default) + "\n")
        except OSError:
            return

        register_artifact(
            "incident",
            inc_dir,
            session_dir=sdir,
            incident_id=inc_id,
            reason_code=bundle["primary_reason"],
            severity=bundle["severity"],
            incomplete=incomplete,
            sample_count=len(deduped),
        )
