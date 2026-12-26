"""Unified file & structured JSONL diagnostic logging under `<hub_root>/hub_log/`.

Pure stdlib implementation so `.envs/rt` remains strictly zero-AI while sharing the exact
same session directory (`REBOT_LOG_SESSION_DIR`) across Desktop Qt6, Gateway, L1 Sensor,
L2 Core/Plugins, L3 Agent/Voice, and isolated `.envs/rt` subprocesses.

Key v2 capabilities:
- Asynchronous non-blocking dual-queue writer (`normal_q` + `priority_q`) so RT control
  threads and hot paths NEVER perform sync JSON serialization, flock, or disk I/O.
- Multi-process safe `fcntl.flock` writes, size-based rotation (20 MB × 3 backups), and
  atomic `.meta.lock` + `os.replace()` updates for `session_meta.json`, `session_summary.json`,
  `artifacts.json`, and `diagnosis.md`.
- End-to-end context propagation (`log_session_id`, `trace_id`, `op_id`, `request_id`,
  `run_id`, `node_id`, `plugin_id`, `incident_id`, `reason_code`, `source`).
- Managed-session retention (`.rebot_managed` / `managed: true`, 30 sessions, 2 GB cap)
  that strictly protects active sessions, manual archives, calibrations, and standalone MCAPs.
- Low-disk graceful degradation and unclean-shutdown detection on next startup.
- Comprehensive key + text/URL/traceback secret redaction.
"""

from __future__ import annotations

import atexit
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
import fcntl
import hashlib
import json
import logging
import logging.handlers
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Iterator
import uuid

from .env_guard import get_assets_root, get_hub_root

ENV_LOG_ROOT = "REBOT_HUB_LOG_DIR"
ENV_SESSION_DIR = "REBOT_LOG_SESSION_DIR"
ENV_LOG_LEVEL = "REBOT_LOG_LEVEL"
ENV_KEEP_SESSIONS = "REBOT_LOG_KEEP_SESSIONS"
ENV_MAX_TOTAL_BYTES = "REBOT_LOG_MAX_BYTES"
ENV_MAX_FILE_BYTES = "REBOT_LOG_MAX_FILE_BYTES"
ENV_BACKUP_COUNT = "REBOT_LOG_BACKUP_COUNT"
ENV_LOW_DISK_BYTES = "REBOT_LOG_LOW_DISK_BYTES"
ENV_MAX_AGE_DAYS = "REBOT_LOG_MAX_AGE_DAYS"
ENV_RETENTION_INTERVAL_MIN = "REBOT_LOG_RETENTION_INTERVAL_MIN"

SCHEMA_VERSION = 2
MANAGED_MARKER = ".rebot_managed"
PINNED_MARKER = ".rebot_pinned"
RETENTION_POLICY_FILE = ".retention_policy.json"
RETENTION_STATE_FILE = ".retention_state.json"
RETENTION_LOCK_FILE = ".retention.lock"
_LEGACY_TIMESTAMP_RE = re.compile(r"^\d{8}_\d{6}_")
_ROTATED_SHARD_RE = re.compile(
    r"^(health\.jsonl|events\.jsonl|operations\.jsonl|hub\.log|rt_daemon\.log|desktop_qt\.log|foundationpose\.log)\.(\d+)$"
)
DEFAULT_RETENTION_POLICY: dict[str, Any] = {
    "enabled": True,
    "max_age_days": 14,
    "keep_sessions": 30,
    "max_total_mb": 2048,
    "check_interval_minutes": 30,
    "include_legacy_timestamped": True,
    "clean_safety_events": False,
    "active_session_cap_ratio": 0.6,
}
ALLOWED_LOG_FILES = frozenset({
    "hub.log",
    "errors.log",
    "events.jsonl",
    "health.jsonl",
    "operations.jsonl",
    "desktop_qt.log",
    "rt_daemon.log",
    "foundationpose.log",
    "session_meta.json",
    "session_summary.json",
    "diagnosis.md",
    "artifacts.json",
})

_SECRET_KEY_TOKENS = (
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "passwd",
    "authorization",
    "bearer",
    "cookie",
    "x-rebot-approval",
    "x-rebot-token",
    "approval_id_secret",
    "credential",
    "private_key",
)

_SECRET_TEXT_PATTERNS = (
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-~+/=]{8,}"), r"\1***REDACTED***"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"), "sk-***REDACTED***"),
    (re.compile(r"(?i)\b(api[_-]?key|token|access_token|secret|password|passwd|x-rebot-token|x-rebot-approval)\s*([=:])\s*([^\s&;,\"'}\]]{4,})"), r"\1\2***REDACTED***"),
    (re.compile(r"(?i)(authorization[\"']?\s*[:=]\s*[\"']?)([^\"'\r\n]{6,})"), r"\1***REDACTED***"),
    (re.compile(r"(?i)(/home/[^/\s]+/\.ssh/[^\s\"']+|~/\.ssh/[^\s\"']+)"), "***REDACTED_PATH***"),
)

_DEFAULT_MAX_BYTES = 20 * 1024 * 1024  # 20 MB per file
_DEFAULT_BACKUP_COUNT = 3
_DEFAULT_KEEP_SESSIONS = 30
_DEFAULT_MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB
_DEFAULT_LOW_DISK_BYTES = 512 * 1024 * 1024  # 512 MB

_NORMAL_QUEUE_MAX = 4096
_PRIORITY_QUEUE_MAX = 2048

_CTX_FIELDS = (
    "log_session_id",
    "trace_id",
    "op_id",
    "request_id",
    "run_id",
    "node_id",
    "plugin_id",
    "incident_id",
    "reason_code",
    "source",
)

_LOCK = threading.RLock()
_OP_COUNTER_LOCK = threading.Lock()
_OP_COUNTER = 0
_ACTIVE_SESSION_DIR: Path | None = None
_IS_RT_COMPONENT: bool = False
_FORCE_ASYNC_MODE: bool | None = None
_ATTACHED_HANDLERS: list[tuple[logging.Logger, logging.Handler]] = []


def set_async_logging_mode(enabled: bool | None) -> None:
    """Explicitly force pure non-blocking async enqueue (`True`), flushed enqueue (`False`), or auto (`None`)."""
    global _FORCE_ASYNC_MODE
    _FORCE_ASYNC_MODE = enabled


def _should_use_pure_async(sync: bool | None) -> bool:
    if sync is True:
        return False
    if sync is False:
        return True
    if _FORCE_ASYNC_MODE is not None:
        return bool(_FORCE_ASYNC_MODE)
    if os.environ.get("REBOT_LOG_FORCE_ASYNC", "").strip() == "1":
        return True
    if _IS_RT_COMPONENT:
        return True
    tname = threading.current_thread().name
    return tname.startswith("rebot-rt") or tname.startswith("rebot-sensor")
_HOOKS_INSTALLED = False
_ATEXIT_REGISTERED = False
_ORIG_SYS_EXCEPTHOOK = sys.excepthook
_ORIG_THREAD_EXCEPTHOOK = getattr(threading, "excepthook", None)

# Keep backward-compatible `current_run_id` ContextVar synchronized with unified context.
current_run_id: ContextVar[str] = ContextVar("rebot_run_id", default="")
_CURRENT_LOG_CTX: ContextVar[dict[str, str] | None] = ContextVar("rebot_log_ctx", default=None)

_PRIORITY_LEVELS = frozenset({"WARNING", "ERROR", "CRITICAL"})


def _get_max_file_bytes() -> int:
    try:
        v = int(os.environ.get(ENV_MAX_FILE_BYTES, str(_DEFAULT_MAX_BYTES)))
        return max(4096, v)
    except ValueError:
        return _DEFAULT_MAX_BYTES


def _get_backup_count() -> int:
    try:
        v = int(os.environ.get(ENV_BACKUP_COUNT, str(_DEFAULT_BACKUP_COUNT)))
        return max(1, min(10, v))
    except ValueError:
        return _DEFAULT_BACKUP_COUNT


def _get_low_disk_bytes() -> int:
    try:
        v = int(os.environ.get(ENV_LOW_DISK_BYTES, str(_DEFAULT_LOW_DISK_BYTES)))
        return max(0, v)
    except ValueError:
        return _DEFAULT_LOW_DISK_BYTES


# ── Unified End-to-End Context & Timing ───────────────────────────────────


def new_trace_id(prefix: str = "tr") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def allocate_op_id(prefix: str = "OP") -> str:
    """Return a short, human-readable operation ID (e.g. `OP-0001`)."""
    global _OP_COUNTER
    with _OP_COUNTER_LOCK:
        _OP_COUNTER += 1
        n = _OP_COUNTER
    return f"{prefix}-{n:04d}"


def get_log_context() -> dict[str, str]:
    """Return active non-empty diagnostic context fields for the current thread/task."""
    base = dict(_CURRENT_LOG_CTX.get() or {})
    rid = current_run_id.get()
    if rid and not base.get("run_id"):
        base["run_id"] = rid
    sdir = get_active_log_session_dir()
    if sdir is not None and not base.get("log_session_id"):
        base["log_session_id"] = sdir.name
    return {k: str(v) for k, v in base.items() if k in _CTX_FIELDS and v}


def capture_log_context() -> dict[str, str]:
    """Capture current context dict for explicit propagation to worker threads or RPC."""
    return get_log_context()


@contextmanager
def bind_log_context(ctx: dict[str, Any] | None) -> Iterator[dict[str, str]]:
    """Bind a captured context dictionary (e.g. across threads or RT RPC boundaries)."""
    if not ctx:
        yield get_log_context()
        return
    clean = {k: str(v) for k, v in ctx.items() if k in _CTX_FIELDS and v not in (None, "")}
    with log_context(**clean) as merged:
        yield merged


@contextmanager
def log_context(**kwargs: Any) -> Iterator[dict[str, str]]:
    """Temporarily merge diagnostic context fields into the current execution context."""
    cur = dict(_CURRENT_LOG_CTX.get() or {})
    rid_cur = current_run_id.get()
    if rid_cur and "run_id" not in cur:
        cur["run_id"] = rid_cur
    for k, v in kwargs.items():
        if k not in _CTX_FIELDS:
            continue
        if v is None or v == "":
            cur.pop(k, None)
        else:
            cur[k] = str(v)[:160]
    tok_ctx = _CURRENT_LOG_CTX.set(cur)
    tok_rid = None
    if "run_id" in kwargs:
        tok_rid = current_run_id.set(str(kwargs["run_id"] or ""))
    try:
        yield dict(cur)
    finally:
        _CURRENT_LOG_CTX.reset(tok_ctx)
        if tok_rid is not None:
            current_run_id.reset(tok_rid)


class PhaseTimer:
    """Lightweight named phase timer for breaking down slow operations (>500 ms)."""

    def __init__(self) -> None:
        self._t_start = time.perf_counter()
        self._last = self._t_start
        self.phases_ms: dict[str, float] = {}
        self._lock = threading.Lock()

    def mark(self, name: str, elapsed_ms: float | None = None) -> float:
        now = time.perf_counter()
        ms = float(elapsed_ms) if elapsed_ms is not None else (now - self._last) * 1000.0
        self._last = now
        val = round(max(0.0, ms), 2)
        with self._lock:
            self.phases_ms[name] = round(self.phases_ms.get(name, 0.0) + val, 2)
        return val

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.mark(name, (time.perf_counter() - t0) * 1000.0)
            self._last = time.perf_counter()

    def total_ms(self) -> float:
        return round((time.perf_counter() - self._t_start) * 1000.0, 2)

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            return dict(self.phases_ms)


# ── Paths, Sanitization & Redaction ───────────────────────────────────────


def get_hub_log_root(log_root: str | Path | None = None) -> Path:
    """Return `<hub_root>/hub_log` (or explicit / `REBOT_HUB_LOG_DIR` override)."""
    if log_root is not None:
        return Path(log_root).expanduser().resolve()
    env_dir = os.environ.get(ENV_LOG_ROOT, "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (get_hub_root() / "hub_log").resolve()


def get_active_log_session_dir() -> Path | None:
    """Return active session folder in `hub_log/`, or None if file logging is not initialized."""
    with _LOCK:
        if _ACTIVE_SESSION_DIR is not None:
            return _ACTIVE_SESSION_DIR
    env_s = os.environ.get(ENV_SESSION_DIR, "").strip()
    if env_s:
        p = Path(env_s)
        if p.is_dir():
            return p
    return None


def resolve_session_dir(session: str = "latest", log_root: str | Path | None = None) -> Path:
    """Resolve `latest` or an explicit session ID safely inside `hub_log`."""
    root = get_hub_log_root(log_root)
    if session == "latest":
        cand = root / "latest"
        if cand.exists():
            resolved = cand.resolve()
            if resolved.is_dir():
                return resolved
        sessions = list_log_sessions(limit=1, log_root=root)
        if not sessions:
            raise FileNotFoundError("No hub_log sessions found")
        return Path(sessions[0]["path"]).resolve()
    safe_id = Path(str(session).strip()).name
    if not safe_id or safe_id in (".", ".."):
        raise FileNotFoundError(f"Invalid session ID: {session}")
    session_dir = (root / safe_id).resolve()
    if session_dir.parent != root or not session_dir.is_dir():
        raise FileNotFoundError(f"Log session not found: {session}")
    return session_dir


def sanitize_text(text: str, *, max_len: int = 1500) -> str:
    """Redact credentials, tokens, Bearer headers, and sensitive paths from free text."""
    if not isinstance(text, str):
        text = str(text)
    out = text
    for pat, repl in _SECRET_TEXT_PATTERNS:
        out = pat.sub(repl, out)
    if len(out) > max_len:
        out = out[:max_len] + f"...<truncated {len(out)} chars>"
    return out


def _sanitize_value(val: Any, *, depth: int = 0) -> Any:
    if depth > 5:
        return sanitize_text(str(val), max_len=300)
    if val is None or isinstance(val, (bool, int)):
        return val
    if isinstance(val, float):
        if val != val or val in (float("inf"), float("-inf")):
            return None
        return val
    if isinstance(val, str):
        return sanitize_text(val, max_len=1500)
    if isinstance(val, bytes):
        return f"<bytes len={len(val)}>"
    if isinstance(val, Path):
        return sanitize_text(str(val), max_len=400)
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        for idx, (k, v) in enumerate(val.items()):
            if idx >= 48:
                out["__truncated_keys__"] = len(val) - 48
                break
            ks = str(k)
            kl = ks.lower()
            if any(tok in kl for tok in _SECRET_KEY_TOKENS):
                out[ks] = "***REDACTED***" if v else ""
            else:
                out[ks] = _sanitize_value(v, depth=depth + 1)
        return out
    if isinstance(val, (list, tuple, set)):
        seq = list(val)
        clipped = [_sanitize_value(x, depth=depth + 1) for x in seq[:32]]
        if len(seq) > 32:
            clipped.append(f"...<{len(seq) - 32} more>")
        return clipped
    return sanitize_text(str(val), max_len=400)


# ── Multi-Process Safe File Locking, Rotation & Atomic JSON ───────────────


@contextmanager
def _file_lock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+b")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        except OSError:
            pass
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            fh.close()
        except OSError:
            pass


def _rotate_if_needed(target: Path, incoming_bytes: int, max_bytes: int, backup_count: int) -> None:
    try:
        if not target.is_file():
            return
        sz = target.stat().st_size
        if sz + incoming_bytes <= max_bytes:
            return
        for idx in range(backup_count, 0, -1):
            src = target if idx == 1 else target.with_name(f"{target.name}.{idx - 1}")
            dst = target.with_name(f"{target.name}.{idx}")
            if src.exists():
                if dst.exists():
                    try:
                        dst.unlink()
                    except OSError:
                        pass
                try:
                    os.replace(src, dst)
                except OSError:
                    pass
    except OSError:
        pass


def append_locked_lines(target: Path, lines: list[str], *, rotate: bool = True) -> None:
    """Append one or more lines to `target` with inter-process flock and optional rotation."""
    if not lines:
        return
    blob = "".join(lines).encode("utf-8", errors="replace")
    lock_path = target.parent / f".{target.name}.lock"
    with _file_lock(lock_path):
        if rotate:
            _rotate_if_needed(target, len(blob), _get_max_file_bytes(), _get_backup_count())
        with target.open("ab") as fh:
            fh.write(blob)
            fh.flush()


def write_text_atomic(target: Path, content: str) -> None:
    """Atomically write UTF-8 text via temp file + os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def update_json_atomic(target: Path, updater: Any) -> dict[str, Any]:
    """Read-modify-write a JSON object safely across processes."""
    lock_path = target.parent / ".meta.lock"
    with _file_lock(lock_path):
        data: dict[str, Any] = {}
        if target.is_file():
            try:
                loaded = json.loads(target.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                data = {}
        updated = updater(data)
        if updated is None:
            updated = data
        write_text_atomic(target, json.dumps(updated, ensure_ascii=False, indent=2) + "\n")
        return updated


class _LockedRotatingFileHandler(logging.Handler):
    """Multi-process safe rotating log handler using inter-process flock."""

    def __init__(self, target: Path, *, max_bytes: int | None = None, backup_count: int | None = None) -> None:
        super().__init__()
        self.target = Path(target)
        self.max_bytes = max_bytes
        self.backup_count = backup_count

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = sanitize_text(self.format(record), max_len=6000) + "\n"
            blob = msg.encode("utf-8", errors="replace")
            max_b = self.max_bytes if self.max_bytes is not None else _get_max_file_bytes()
            bak = self.backup_count if self.backup_count is not None else _get_backup_count()
            lock_path = self.target.parent / f".{self.target.name}.lock"
            with _file_lock(lock_path):
                _rotate_if_needed(self.target, len(blob), max_b, bak)
                with self.target.open("ab") as fh:
                    fh.write(blob)
        except Exception:
            self.handleError(record)


# ── Asynchronous Non-Blocking Dual-Queue Writer ───────────────────────────


class _AsyncLogWriter:
    """Bounded dual-queue background writer keeping RT threads 100% free of disk I/O."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._priority_q: deque[tuple[Path, str]] = deque(maxlen=_PRIORITY_QUEUE_MAX)
        self._normal_q: deque[tuple[Path, str]] = deque(maxlen=_NORMAL_QUEUE_MAX)
        self._dropped_normal = 0
        self._dropped_priority = 0
        self._last_drop_report_mono = 0.0
        self._last_disk_check_mono = 0.0
        self._disk_degrade_level = 0  # 0=normal, 1=skip health, 2=priority only
        self._write_errors = 0
        self._last_write_error = ""
        self._stop = False
        self._thread: threading.Thread | None = None
        self._flush_gen = 0
        self._done_gen = 0

    def ensure_started(self) -> None:
        with self._cond:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop = False
            self._thread = threading.Thread(target=self._run, name="rebot-log-writer", daemon=True)
            self._thread.start()

    def disk_degrade_level(self) -> int:
        return self._disk_degrade_level

    def stats(self) -> dict[str, Any]:
        with self._cond:
            return {
                "normal_depth": len(self._normal_q),
                "priority_depth": len(self._priority_q),
                "dropped_normal": self._dropped_normal,
                "dropped_priority": self._dropped_priority,
                "disk_degrade_level": self._disk_degrade_level,
                "write_errors": self._write_errors,
                "last_write_error": self._last_write_error,
            }

    def enqueue(self, target: Path, line: str, *, priority: bool = False) -> bool:
        """Non-blocking enqueue. Safe to invoke from 200 Hz RT control loop."""
        self.ensure_started()
        with self._cond:
            if priority:
                if len(self._priority_q) >= _PRIORITY_QUEUE_MAX:
                    self._dropped_priority += 1
                    try:
                        self._priority_q.popleft()
                    except IndexError:
                        pass
                self._priority_q.append((target, line))
            else:
                if len(self._normal_q) >= _NORMAL_QUEUE_MAX:
                    self._dropped_normal += 1
                    return False
                self._normal_q.append((target, line))
            self._cond.notify()
            return True

    def enqueue_raw_event(self, payload: dict[str, Any], *, session_dir: Path, priority: bool = False,
                          also_text_log: tuple[str, str, str] | None = None) -> bool:
        """Enqueue a raw dict so even JSON serialization happens on the background thread."""
        self.ensure_started()
        item = ("__RAW_EVENT__", (session_dir, payload, also_text_log))
        with self._cond:
            if priority:
                if len(self._priority_q) >= _PRIORITY_QUEUE_MAX:
                    self._dropped_priority += 1
                    try:
                        self._priority_q.popleft()
                    except IndexError:
                        pass
                self._priority_q.append(item)  # type: ignore[arg-type]
            else:
                if len(self._normal_q) >= _NORMAL_QUEUE_MAX:
                    self._dropped_normal += 1
                    return False
                self._normal_q.append(item)  # type: ignore[arg-type]
            self._cond.notify()
            return True

    def flush(self, timeout_s: float = 2.0) -> bool:
        self.ensure_started()
        deadline = time.monotonic() + max(0.05, timeout_s)
        with self._cond:
            self._flush_gen += 1
            target_gen = self._flush_gen
            self._cond.notify_all()
            while self._done_gen < target_gen:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._cond.wait(timeout=rem)
            return True

    def _check_disk_space(self, session_dir: Path) -> None:
        now = time.monotonic()
        if (now - self._last_disk_check_mono) < 30.0:
            return
        self._last_disk_check_mono = now
        threshold = _get_low_disk_bytes()
        if threshold <= 0:
            self._disk_degrade_level = 0
            return
        try:
            free = shutil.disk_usage(session_dir).free
        except OSError:
            return
        prev = self._disk_degrade_level
        if free < max(64 * 1024 * 1024, threshold // 4):
            self._disk_degrade_level = 2
        elif free < threshold:
            self._disk_degrade_level = 1
        else:
            self._disk_degrade_level = 0
        if self._disk_degrade_level != prev:
            notice = json.dumps(
                {
                    "ts": round(time.time(), 4),
                    "iso": datetime.now().isoformat(timespec="milliseconds"),
                    "monotonic_ns": time.monotonic_ns(),
                    "pid": os.getpid(),
                    "thread": "rebot-log-writer",
                    "level": "WARNING" if self._disk_degrade_level > 0 else "INFO",
                    "subsystem": "hub_logging",
                    "event": "disk_degrade_changed",
                    "summary": f"Disk degrade level {prev} -> {self._disk_degrade_level} (free_mb={round(free / (1024 * 1024), 1)})",
                    "log_session_id": session_dir.name,
                    "data": {"prev_level": prev, "level": self._disk_degrade_level, "free_bytes": free},
                },
                ensure_ascii=False,
            ) + "\n"
            try:
                append_locked_lines(session_dir / "events.jsonl", [notice])
                append_locked_lines(session_dir / "errors.log", [f"{datetime.now().isoformat(timespec='milliseconds')} | WARNING | hub_logging | disk_degrade={self._disk_degrade_level} free_mb={free / 1048576:.1f}\n"])
            except OSError:
                pass

    def _materialize_raw(self, raw_info: tuple[Path, dict[str, Any], tuple[str, str, str] | None]) -> list[tuple[Path, str]]:
        session_dir, payload, text_info = raw_info
        out: list[tuple[Path, str]] = []
        safe_payload = dict(payload)
        if "data" in safe_payload and safe_payload["data"]:
            safe_payload["data"] = _sanitize_value(safe_payload["data"])
        if "summary" in safe_payload:
            safe_payload["summary"] = sanitize_text(str(safe_payload["summary"]), max_len=1200)
        if "traceback" in safe_payload and safe_payload["traceback"]:
            safe_payload["traceback"] = sanitize_text(str(safe_payload["traceback"]), max_len=4000)
        if not safe_payload.get("data"):
            safe_payload.pop("data", None)
        ev_line = json.dumps(safe_payload, ensure_ascii=False, default=str) + "\n"
        out.append((session_dir / "events.jsonl", ev_line))
        if text_info is not None:
            log_file, lvl_name, header_line = text_info
            compact = ""
            if safe_payload.get("data"):
                try:
                    compact = json.dumps(safe_payload["data"], ensure_ascii=False, separators=(",", ":"), default=str)
                    if len(compact) > 600:
                        compact = compact[:600] + "..."
                except Exception:
                    compact = ""
            full_line = f"{header_line}{(' ' + compact) if compact else ''}\n"
            if safe_payload.get("traceback"):
                full_line += safe_payload["traceback"].rstrip() + "\n"
            out.append((session_dir / log_file, full_line))
            if lvl_name in _PRIORITY_LEVELS:
                out.append((session_dir / "errors.log", full_line))
        return out

    def _run(self) -> None:
        while True:
            batch: list[tuple[Any, Any]] = []
            gen_seen = 0
            with self._cond:
                while not self._priority_q and not self._normal_q and self._done_gen >= self._flush_gen and not self._stop:
                    self._cond.wait(timeout=0.1)
                gen_seen = self._flush_gen
                while self._priority_q and len(batch) < 256:
                    batch.append(self._priority_q.popleft())
                while self._normal_q and len(batch) < 512:
                    batch.append(self._normal_q.popleft())
                d_norm = self._dropped_normal
                d_prio = self._dropped_priority
                should_stop = self._stop and not self._priority_q and not self._normal_q

            grouped: dict[Path, list[str]] = {}
            sample_dir: Path | None = None
            for target, payload in batch:
                if target == "__RAW_EVENT__":
                    try:
                        sdir = payload[0]
                        sample_dir = sdir
                        for pth, ln in self._materialize_raw(payload):
                            grouped.setdefault(pth, []).append(ln)
                    except Exception as exc:
                        self._write_errors += 1
                        self._last_write_error = f"{type(exc).__name__}: {exc}"
                else:
                    sample_dir = target.parent
                    if self._disk_degrade_level >= 1 and target.name == "health.jsonl":
                        continue
                    grouped.setdefault(target, []).append(payload)

            if sample_dir is not None:
                self._check_disk_space(sample_dir)

            # Periodic self-diagnostic drop counter notice
            now_m = time.monotonic()
            if (d_norm > 0 or d_prio > 0) and (now_m - self._last_drop_report_mono) >= 15.0:
                sdir = sample_dir or get_active_log_session_dir()
                if sdir is not None:
                    self._last_drop_report_mono = now_m
                    rec = {
                        "ts": round(time.time(), 4),
                        "iso": datetime.now().isoformat(timespec="milliseconds"),
                        "monotonic_ns": time.monotonic_ns(),
                        "pid": os.getpid(),
                        "thread": "rebot-log-writer",
                        "level": "WARNING",
                        "subsystem": "hub_logging",
                        "event": "log_queue_dropped",
                        "summary": f"Log queue overflow: dropped_normal={d_norm}, dropped_priority={d_prio}",
                        "log_session_id": sdir.name,
                        "data": {"dropped_normal": d_norm, "dropped_priority": d_prio},
                    }
                    grouped.setdefault(sdir / "events.jsonl", []).append(json.dumps(rec, ensure_ascii=False) + "\n")

            for pth, lines in grouped.items():
                try:
                    append_locked_lines(pth, lines, rotate=True)
                except OSError as exc:
                    self._write_errors += 1
                    self._last_write_error = f"{type(exc).__name__}: {exc}"
                    if exc.errno == 28:  # ENOSPC
                        self._disk_degrade_level = 2

            with self._cond:
                if gen_seen > self._done_gen and not self._priority_q and not self._normal_q:
                    self._done_gen = gen_seen
                    self._cond.notify_all()
                elif gen_seen > self._done_gen:
                    self._cond.notify_all()
                if should_stop:
                    self._done_gen = max(self._done_gen, self._flush_gen)
                    self._cond.notify_all()
                    return


_WRITER = _AsyncLogWriter()


def get_logging_writer_stats() -> dict[str, Any]:
    """Return runtime health counters for the async logging writer."""
    return _WRITER.stats()


def flush_hub_logging(timeout_s: float = 2.0) -> bool:
    """Drain queued async log records to disk."""
    return _WRITER.flush(timeout_s=timeout_s)


# ── Session Lifecycle, Git/Env Fingerprint & Managed Retention ────────────


def _update_latest_symlink(root: Path, session_dir: Path) -> None:
    latest = root / "latest"
    tmp_link = root / f".latest.tmp.{os.getpid()}"
    try:
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        try:
            rel = os.path.relpath(session_dir, root)
        except ValueError:
            rel = str(session_dir)
        tmp_link.symlink_to(rel)
        os.replace(tmp_link, latest)
    except OSError:
        try:
            if tmp_link.exists() or tmp_link.is_symlink():
                tmp_link.unlink()
        except OSError:
            pass


def _read_session_meta(d: Path) -> dict[str, Any]:
    mp = d / "session_meta.json"
    if not mp.is_file():
        return {}
    try:
        loaded = json.loads(mp.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def _is_managed_session(d: Path) -> bool:
    """Return True ONLY for sessions created and managed by ReBot Hub."""
    if (d / MANAGED_MARKER).is_file():
        return True
    meta = _read_session_meta(d)
    return bool(meta.get("managed") is True)


def _is_legacy_timestamped_session(d: Path) -> bool:
    """Return True for legacy auto-created `YYYYMMDD_HHMMSS_*` sessions without v2 marker."""
    return (not _is_managed_session(d)) and bool(_LEGACY_TIMESTAMP_RE.match(d.name))


def _is_pinned_session(d: Path, meta: dict[str, Any] | None = None) -> bool:
    """Return True if the user starred/pinned this session to protect it from cleanup."""
    if (d / PINNED_MARKER).is_file():
        return True
    m = meta if meta is not None else _read_session_meta(d)
    return bool(m.get("pinned") is True)


def _session_kind(d: Path, meta: dict[str, Any] | None = None) -> str:
    if (d / MANAGED_MARKER).is_file() or bool((meta if meta is not None else _read_session_meta(d)).get("managed") is True):
        return "managed"
    if _LEGACY_TIMESTAMP_RE.match(d.name):
        return "legacy"
    return "manual_archive"


def _dir_size_bytes(d: Path) -> int:
    total = 0
    try:
        for p in d.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def _is_session_process_alive(meta: dict[str, Any]) -> bool:
    if meta.get("clean_shutdown") is True:
        return False
    procs = meta.get("processes") or []
    for p in procs:
        if isinstance(p, dict):
            try:
                pid = int(p.get("pid") or 0)
            except (TypeError, ValueError):
                pid = 0
            if pid > 0 and _pid_alive(pid):
                return True
    return False


def _parse_iso_epoch(raw: Any) -> float | None:
    if not raw or not isinstance(raw, str):
        return None
    txt = raw.strip()
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(txt).timestamp()
    except ValueError:
        return None


def _session_ref_epoch(d: Path, meta: dict[str, Any] | None = None) -> float:
    m = meta if meta is not None else _read_session_meta(d)
    created_ts_val: float | None = None
    if m.get("created_ts") is not None:
        try:
            created_ts_val = float(m["created_ts"])
        except (TypeError, ValueError):
            created_ts_val = None
    if created_ts_val is None:
        created_ts_val = _parse_iso_epoch(m.get("created_at"))

    ended_ts_val: float | None = None
    if m.get("ended_ts") is not None:
        try:
            ended_ts_val = float(m["ended_ts"])
        except (TypeError, ValueError):
            ended_ts_val = None
    if ended_ts_val is None:
        ended_ts_val = _parse_iso_epoch(m.get("ended_at"))

    meta_ts: float | None = None
    if ended_ts_val is not None and created_ts_val is not None:
        meta_ts = max(ended_ts_val, created_ts_val)
    elif ended_ts_val is not None:
        meta_ts = ended_ts_val
    else:
        meta_ts = created_ts_val

    name_ts: float | None = None
    if _LEGACY_TIMESTAMP_RE.match(d.name):
        try:
            name_ts = datetime.strptime(d.name[:15], "%Y%m%d_%H%M%S").timestamp()
        except ValueError:
            name_ts = None

    try:
        mtime = d.stat().st_mtime
    except OSError:
        mtime = time.time()

    ref = meta_ts if meta_ts is not None else (name_ts if name_ts is not None else mtime)
    if mtime < ref - 60.0:
        return mtime
    return ref


def _coerce_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    return default


def _clamp_int(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(val)))
    except (TypeError, ValueError):
        return default


def _clamp_float(val: Any, default: float, lo: float, hi: float) -> float:
    try:
        f = float(val)
        if f != f or f in (float("inf"), float("-inf")):
            return default
        return round(max(lo, min(hi, f)), 3)
    except (TypeError, ValueError):
        return default


def _normalize_retention_policy(raw: dict[str, Any], *, base: dict[str, Any] | None = None) -> dict[str, Any]:
    merged = dict(DEFAULT_RETENTION_POLICY)
    if base:
        merged.update(base)
    out: dict[str, Any] = {
        "enabled": _coerce_bool(raw.get("enabled", merged["enabled"]), bool(merged["enabled"])),
        "max_age_days": _clamp_int(raw.get("max_age_days", merged["max_age_days"]), int(merged["max_age_days"]), 0, 3650),
        "keep_sessions": _clamp_int(raw.get("keep_sessions", merged["keep_sessions"]), int(merged["keep_sessions"]), 0, 500),
        "max_total_mb": _clamp_int(raw.get("max_total_mb", merged["max_total_mb"]), int(merged["max_total_mb"]), 0, 1048576),
        "check_interval_minutes": _clamp_int(
            raw.get("check_interval_minutes", merged["check_interval_minutes"]),
            int(merged["check_interval_minutes"]),
            5,
            1440,
        ),
        "include_legacy_timestamped": _coerce_bool(
            raw.get("include_legacy_timestamped", merged["include_legacy_timestamped"]),
            bool(merged["include_legacy_timestamped"]),
        ),
        "clean_safety_events": _coerce_bool(
            raw.get("clean_safety_events", merged["clean_safety_events"]),
            bool(merged["clean_safety_events"]),
        ),
        "active_session_cap_ratio": _clamp_float(
            raw.get("active_session_cap_ratio", merged["active_session_cap_ratio"]),
            float(merged["active_session_cap_ratio"]),
            0.2,
            0.95,
        ),
    }
    if raw.get("updated_at"):
        out["updated_at"] = str(raw["updated_at"])
    elif merged.get("updated_at"):
        out["updated_at"] = str(merged["updated_at"])
    return out


def _read_persisted_retention_policy_raw(root: Path) -> dict[str, Any]:
    p = root / RETENTION_POLICY_FILE
    if not p.is_file():
        return {}
    try:
        loaded = json.loads(p.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def _resolve_max_total_bytes(policy: dict[str, Any], root: Path, *, override: int | None = None) -> int:
    if override is not None:
        return max(0, int(override))
    persisted = _read_persisted_retention_policy_raw(root)
    if "max_total_mb" not in persisted:
        env_raw = os.environ.get(ENV_MAX_TOTAL_BYTES, "").strip()
        if env_raw:
            try:
                return max(0, int(env_raw))
            except ValueError:
                pass
    mb = _clamp_int(policy.get("max_total_mb", DEFAULT_RETENTION_POLICY["max_total_mb"]), 2048, 0, 1048576)
    return mb * 1024 * 1024


def load_retention_policy(*, log_root: str | Path | None = None) -> dict[str, Any]:
    """Load effective retention policy (persisted file > env defaults > built-in defaults).

    Never creates `.retention_policy.json` on read.
    """
    root = get_hub_log_root(log_root)
    persisted = _read_persisted_retention_policy_raw(root)
    base = dict(DEFAULT_RETENTION_POLICY)
    if "keep_sessions" not in persisted:
        env_keep = os.environ.get(ENV_KEEP_SESSIONS, "").strip()
        if env_keep:
            base["keep_sessions"] = _clamp_int(env_keep, int(DEFAULT_RETENTION_POLICY["keep_sessions"]), 0, 500)
    if "max_total_mb" not in persisted:
        env_bytes = os.environ.get(ENV_MAX_TOTAL_BYTES, "").strip()
        if env_bytes:
            try:
                eb = max(0, int(env_bytes))
                base["max_total_mb"] = 0 if eb == 0 else max(1, (eb + 1024 * 1024 - 1) // (1024 * 1024))
            except ValueError:
                pass
    if "max_age_days" not in persisted:
        env_days = os.environ.get(ENV_MAX_AGE_DAYS, "").strip()
        if env_days:
            base["max_age_days"] = _clamp_int(env_days, int(DEFAULT_RETENTION_POLICY["max_age_days"]), 0, 3650)
    if "check_interval_minutes" not in persisted:
        env_iv = os.environ.get(ENV_RETENTION_INTERVAL_MIN, "").strip()
        if env_iv:
            base["check_interval_minutes"] = _clamp_int(
                env_iv,
                int(DEFAULT_RETENTION_POLICY["check_interval_minutes"]),
                5,
                1440,
            )
    return _normalize_retention_policy(persisted, base=base)


def save_retention_policy(
    patch: dict[str, Any] | None = None,
    *,
    log_root: str | Path | None = None,
    reset: bool = False,
) -> dict[str, Any]:
    """Persist retention policy atomically to `<hub_log>/.retention_policy.json`."""
    root = get_hub_log_root(log_root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / RETENTION_POLICY_FILE
    safe_patch = dict(patch or {})

    def _upd(cur: dict[str, Any]) -> dict[str, Any]:
        base = dict(DEFAULT_RETENTION_POLICY) if reset else _normalize_retention_policy(cur, base=DEFAULT_RETENTION_POLICY)
        nxt = _normalize_retention_policy(safe_patch, base=base)
        nxt["updated_at"] = datetime.now().isoformat(timespec="seconds")
        return nxt

    return update_json_atomic(target, _upd)


def _load_retention_state(root: Path) -> dict[str, Any]:
    p = root / RETENTION_STATE_FILE
    if not p.is_file():
        return {}
    try:
        loaded = json.loads(p.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except Exception:
        return {}


def _save_retention_state(root: Path, state: dict[str, Any]) -> None:
    try:
        update_json_atomic(root / RETENTION_STATE_FILE, lambda _cur: dict(state))
    except OSError:
        pass


def _resolve_latest_dir(root: Path) -> Path | None:
    latest = root / "latest"
    if latest.exists():
        try:
            r = latest.resolve()
            if r.is_dir() and r.parent == root:
                return r
        except OSError:
            pass
    return None


def _inspect_session_entry(
    d: Path,
    *,
    active_resolved: Path | None,
    latest_resolved: Path | None,
    now_ts: float,
) -> dict[str, Any]:
    meta = _read_session_meta(d)
    kind = _session_kind(d, meta)
    pinned = _is_pinned_session(d, meta)
    resolved = d.resolve()
    is_current_active = active_resolved is not None and resolved == active_resolved
    is_alive = is_current_active or _is_session_process_alive(meta)
    is_latest = latest_resolved is not None and resolved == latest_resolved
    ref_ts = _session_ref_epoch(d, meta)
    age_days = round(max(0.0, (now_ts - ref_ts) / 86400.0), 2)
    size_bytes = _dir_size_bytes(d)
    deletable = (kind != "manual_archive") and (not is_alive) and (not pinned)
    return {
        "session_id": d.name,
        "path": d,
        "meta": meta,
        "kind": kind,
        "managed": kind == "managed",
        "pinned": pinned,
        "is_active": is_alive,
        "is_current_active": is_current_active,
        "is_latest": is_latest,
        "deletable": deletable,
        "size_bytes": size_bytes,
        "ref_ts": ref_ts,
        "age_days": age_days,
    }


def _repoint_latest_symlink(root: Path) -> None:
    latest = root / "latest"
    if latest.is_symlink():
        try:
            target = latest.resolve()
            if target.is_dir() and target.parent == root:
                return
        except OSError:
            pass
    elif latest.exists():
        return
    try:
        candidates = [
            p for p in root.iterdir()
            if p.is_dir() and not p.is_symlink() and not p.name.startswith(".") and _session_kind(p) != "manual_archive"
        ]
    except OSError:
        candidates = []
    if not candidates:
        if latest.is_symlink():
            try:
                latest.unlink()
            except OSError:
                pass
        return
    candidates.sort(key=lambda p: (_session_ref_epoch(p), p.name), reverse=True)
    _update_latest_symlink(root, candidates[0])


def _plan_active_session_shard_prune(active_dir: Path, cap_bytes: int) -> tuple[list[dict[str, Any]], int]:
    """Plan recycling of rotated backup shards inside the active session if it exceeds cap_bytes.

    Strictly preserves live unnumbered files, `errors.log*`, dot-files, and `incidents/`.
    """
    if cap_bytes <= 0 or not active_dir.is_dir():
        return [], 0
    cur_size = _dir_size_bytes(active_dir)
    if cur_size <= cap_bytes:
        return [], 0
    cands: list[tuple[int, int, float, str, Path, int]] = []
    try:
        for p in active_dir.iterdir():
            if not p.is_file() or p.is_symlink():
                continue
            m = _ROTATED_SHARD_RE.match(p.name)
            if not m:
                continue
            base_name, num_str = m.group(1), m.group(2)
            try:
                st = p.stat()
            except OSError:
                continue
            grp = 0 if base_name == "health.jsonl" else 1
            cands.append((grp, -int(num_str), st.st_mtime, p.name, p, st.st_size))
    except OSError:
        return [], 0
    cands.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    picked: list[dict[str, Any]] = []
    freed = 0
    for _grp, _neg_num, _mtime, name, path, sz in cands:
        if cur_size - freed <= cap_bytes:
            break
        picked.append({
            "path": str(path),
            "name": name,
            "session_id": active_dir.name,
            "size_bytes": sz,
            "reason": "active_session_cap",
        })
        freed += sz
    return picked, freed


def _plan_safety_events_prune(assets_root: Path, max_age_days: int, now_ts: float) -> tuple[list[dict[str, Any]], int]:
    """Plan opt-in age-based cleanup for files strictly inside `<assets_root>/safety_events/`."""
    if max_age_days <= 0:
        return [], 0
    se_dir = (assets_root / "safety_events").resolve()
    if not se_dir.is_dir():
        return [], 0
    cutoff = now_ts - max_age_days * 86400.0
    picked: list[dict[str, Any]] = []
    freed = 0
    try:
        for p in sorted(se_dir.rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            if p.suffix.lower() == ".mcap":
                continue
            try:
                resolved = p.resolve()
                resolved.relative_to(se_dir)
                st = p.stat()
            except (OSError, ValueError):
                continue
            if st.st_mtime < cutoff:
                picked.append({
                    "path": str(p),
                    "name": str(p.relative_to(se_dir)),
                    "size_bytes": st.st_size,
                    "age_days": round(max(0.0, (now_ts - st.st_mtime) / 86400.0), 2),
                    "reason": "safety_events_max_age_days",
                })
                freed += st.st_size
    except OSError:
        return [], 0
    return picked, freed


def _list_session_dirs(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    try:
        return [p for p in root.iterdir() if p.is_dir() and not p.is_symlink() and not p.name.startswith(".")]
    except OSError:
        return []


def set_session_pinned(
    session_id: str,
    pinned: bool,
    *,
    log_root: str | Path | None = None,
) -> dict[str, Any]:
    """Pin or unpin a managed/legacy session to protect it from auto and manual cleanup."""
    root = get_hub_log_root(log_root)
    sdir = resolve_session_dir(session_id, log_root=root)
    kind = _session_kind(sdir)
    if kind == "manual_archive":
        raise ValueError("手工归档目录已永久受保护，无需修改星标")
    marker = sdir / PINNED_MARKER
    if pinned:
        marker.write_text(f"pinned_at={datetime.now().isoformat(timespec='seconds')}\n", encoding="utf-8")
    else:
        if marker.exists():
            try:
                marker.unlink()
            except OSError:
                pass
    mp = sdir / "session_meta.json"
    if mp.is_file():
        try:
            update_json_atomic(
                mp,
                lambda m: {**m, "pinned": bool(pinned), "updated_at": datetime.now().isoformat(timespec="seconds")},
            )
        except OSError:
            pass
    log_hub_event(
        "hub_logging",
        "session_pin_changed",
        level="INFO",
        summary=f"Session {sdir.name} pinned={bool(pinned)}",
        data={"session_id": sdir.name, "pinned": bool(pinned)},
    )
    return {"ok": True, "session_id": sdir.name, "pinned": bool(pinned)}


def evaluate_cleanup_plan(
    *,
    policy: dict[str, Any] | None = None,
    log_root: str | Path | None = None,
    assets_root: str | Path | None = None,
    protect_dirs: set[Path] | None = None,
    max_total_bytes_override: int | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Pure read-only dry-run planner for scheduled and manual policy-based log cleanup."""
    root = get_hub_log_root(log_root)
    eff_assets = Path(assets_root).expanduser().resolve() if assets_root is not None else get_assets_root()
    base_pol = load_retention_policy(log_root=root)
    eff_pol = _normalize_retention_policy(policy, base=base_pol) if policy is not None else base_pol
    max_total_bytes = _resolve_max_total_bytes(eff_pol, root, override=max_total_bytes_override)
    if policy is not None and "max_total_mb" in policy and max_total_bytes_override is None:
        max_total_bytes = int(eff_pol["max_total_mb"]) * 1024 * 1024
    ts_now = float(now_ts) if now_ts is not None else time.time()

    active_env = get_active_log_session_dir()
    active_resolved = active_env.resolve() if (active_env is not None and active_env.is_dir()) else None
    latest_resolved = _resolve_latest_dir(root)
    protected = {p.resolve() for p in (protect_dirs or set())}
    if active_resolved is not None:
        protected.add(active_resolved)
    if latest_resolved is not None:
        protected.add(latest_resolved)

    entries = [
        _inspect_session_entry(d, active_resolved=active_resolved, latest_resolved=latest_resolved, now_ts=ts_now)
        for d in _list_session_dirs(root)
    ]
    entries.sort(key=lambda e: (e["ref_ts"], e["session_id"]), reverse=True)

    include_legacy = bool(eff_pol["include_legacy_timestamped"])
    in_scope = [e for e in entries if e["kind"] == "managed" or (include_legacy and e["kind"] == "legacy")]

    def _eligible(e: dict[str, Any]) -> bool:
        return (not e["is_active"]) and (not e["is_latest"]) and (not e["pinned"]) and (e["path"].resolve() not in protected)

    marked: dict[str, dict[str, Any]] = {}
    max_age_days = int(eff_pol["max_age_days"])
    keep_sessions = int(eff_pol["keep_sessions"])

    # Pass 1: age-based expiry
    if max_age_days > 0:
        for e in in_scope:
            if _eligible(e) and (ts_now - e["ref_ts"]) >= max_age_days * 86400.0:
                marked[e["session_id"]] = {
                    "session_id": e["session_id"],
                    "kind": e["kind"],
                    "size_bytes": e["size_bytes"],
                    "age_days": e["age_days"],
                    "reason": "max_age_days",
                }

    # Pass 2: session count cap (preserving existing semantics for protected dirs)
    remaining = [e for e in in_scope if e["session_id"] not in marked]
    if keep_sessions > 0:
        for idx, e in enumerate(remaining):
            if idx >= keep_sessions and _eligible(e):
                marked[e["session_id"]] = {
                    "session_id": e["session_id"],
                    "kind": e["kind"],
                    "size_bytes": e["size_bytes"],
                    "age_days": e["age_days"],
                    "reason": "keep_sessions",
                }

    # Pass 3: total bytes budget (oldest first)
    remaining2 = [e for e in in_scope if e["session_id"] not in marked]
    if max_total_bytes > 0:
        total_b = sum(e["size_bytes"] for e in remaining2)
        for e in reversed(remaining2):
            if total_b <= max_total_bytes:
                break
            if not _eligible(e):
                continue
            marked[e["session_id"]] = {
                "session_id": e["session_id"],
                "kind": e["kind"],
                "size_bytes": e["size_bytes"],
                "age_days": e["age_days"],
                "reason": "max_total_mb",
            }
            total_b -= e["size_bytes"]

    # Pass 4: active session rotated-shard recycling cap
    active_shards: list[dict[str, Any]] = []
    active_shards_freed = 0
    cap_ratio = float(eff_pol["active_session_cap_ratio"])
    if max_total_bytes > 0 and cap_ratio > 0 and active_resolved is not None and active_resolved.parent == root:
        cap_b = int(max_total_bytes * cap_ratio)
        active_shards, active_shards_freed = _plan_active_session_shard_prune(active_resolved, cap_b)

    # Pass 5: opt-in safety_events cleanup
    safety_files: list[dict[str, Any]] = []
    safety_freed = 0
    if bool(eff_pol["clean_safety_events"]) and max_age_days > 0:
        safety_files, safety_freed = _plan_safety_events_prune(eff_assets, max_age_days, ts_now)

    sessions_to_delete = list(marked.values())
    total_freed = sum(s["size_bytes"] for s in sessions_to_delete) + active_shards_freed + safety_freed
    return {
        "ok": True,
        "dry_run": True,
        "policy": eff_pol,
        "quota_bytes": max_total_bytes,
        "sessions_to_delete": sessions_to_delete,
        "active_shards_to_delete": active_shards,
        "safety_files_to_delete": safety_files,
        "total_freed_bytes": total_freed,
        "protected_counts": {
            "active": sum(1 for e in entries if e["is_active"]),
            "pinned": sum(1 for e in entries if e["pinned"]),
            "manual_archive": sum(1 for e in entries if e["kind"] == "manual_archive"),
            "latest": sum(1 for e in entries if e["is_latest"]),
        },
    }


def run_log_cleanup(
    *,
    policy: dict[str, Any] | None = None,
    dry_run: bool = False,
    trigger: str = "manual",
    log_root: str | Path | None = None,
    assets_root: str | Path | None = None,
    protect_dirs: set[Path] | None = None,
    max_total_bytes_override: int | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Execute (or dry-run) retention policy cleanup safely under `.retention.lock`."""
    root = get_hub_log_root(log_root)
    if dry_run:
        return evaluate_cleanup_plan(
            policy=policy,
            log_root=root,
            assets_root=assets_root,
            protect_dirs=protect_dirs,
            max_total_bytes_override=max_total_bytes_override,
            now_ts=now_ts,
        )
    root.mkdir(parents=True, exist_ok=True)
    with _file_lock(root / RETENTION_LOCK_FILE):
        plan = evaluate_cleanup_plan(
            policy=policy,
            log_root=root,
            assets_root=assets_root,
            protect_dirs=protect_dirs,
            max_total_bytes_override=max_total_bytes_override,
            now_ts=now_ts,
        )
        removed_sessions: list[str] = []
        removed_shards: list[str] = []
        removed_safety: list[str] = []
        freed_bytes = 0

        for item in plan["sessions_to_delete"]:
            sid = str(item["session_id"])
            target = (root / sid).resolve()
            if target.parent == root and target.is_dir():
                sz = int(item.get("size_bytes") or 0)
                shutil.rmtree(target, ignore_errors=True)
                if not target.exists():
                    removed_sessions.append(sid)
                    freed_bytes += sz

        for shard in plan["active_shards_to_delete"]:
            sp = Path(str(shard["path"]))
            try:
                if sp.is_file() and _ROTATED_SHARD_RE.match(sp.name) and sp.resolve().parent.parent == root:
                    sz = sp.stat().st_size
                    sp.unlink()
                    removed_shards.append(f"{sp.parent.name}/{sp.name}")
                    freed_bytes += sz
            except OSError:
                pass

        eff_assets = Path(assets_root).expanduser().resolve() if assets_root is not None else get_assets_root()
        se_root = (eff_assets / "safety_events").resolve()
        for sf in plan["safety_files_to_delete"]:
            sp = Path(str(sf["path"]))
            try:
                resolved = sp.resolve()
                resolved.relative_to(se_root)
                if sp.is_file() and sp.suffix.lower() != ".mcap":
                    sz = sp.stat().st_size
                    sp.unlink()
                    removed_safety.append(str(sf["name"]))
                    freed_bytes += sz
            except (OSError, ValueError):
                pass

        if removed_sessions:
            _repoint_latest_symlink(root)

        sweep_info = {
            "ts": round(time.time(), 4),
            "iso": datetime.now().isoformat(timespec="seconds"),
            "trigger": str(trigger),
            "removed_sessions": removed_sessions,
            "removed_shards": removed_shards,
            "removed_safety_files": removed_safety,
            "freed_bytes": freed_bytes,
        }
        _save_retention_state(root, sweep_info)

    if removed_sessions or removed_shards or removed_safety:
        log_hub_event(
            "hub_logging",
            "log_retention_sweep",
            level="INFO",
            summary=(
                f"Retention sweep ({trigger}): sessions={len(removed_sessions)} "
                f"shards={len(removed_shards)} safety_files={len(removed_safety)} "
                f"freed={round(freed_bytes / (1024 * 1024), 2)} MB"
            ),
            data=sweep_info,
        )

    return {
        "ok": True,
        "dry_run": False,
        "policy": plan["policy"],
        "sessions_to_delete": plan["sessions_to_delete"],
        "active_shards_to_delete": plan["active_shards_to_delete"],
        "safety_files_to_delete": plan["safety_files_to_delete"],
        "total_freed_bytes": freed_bytes,
        "removed_sessions": removed_sessions,
        "removed_shards": removed_shards,
        "removed_safety_files": removed_safety,
        "freed_bytes": freed_bytes,
        "last_sweep": sweep_info,
    }


def delete_log_sessions(
    session_ids: list[str] | None = None,
    *,
    delete_all_closed: bool = False,
    log_root: str | Path | None = None,
) -> dict[str, Any]:
    """Manually delete specific sessions or all closed/unpinned managed+legacy sessions."""
    root = get_hub_log_root(log_root)
    if not root.is_dir():
        return {"ok": True, "deleted": [], "skipped": [], "freed_bytes": 0}
    ts_now = time.time()
    active_env = get_active_log_session_dir()
    active_resolved = active_env.resolve() if (active_env is not None and active_env.is_dir()) else None
    latest_resolved = _resolve_latest_dir(root)

    deleted: list[str] = []
    skipped: list[dict[str, str]] = []
    freed_bytes = 0

    with _file_lock(root / RETENTION_LOCK_FILE):
        targets: list[tuple[str, Path]] = []
        if delete_all_closed:
            for d in _list_session_dirs(root):
                targets.append((d.name, d))
        else:
            seen: set[str] = set()
            for raw_id in (session_ids or []):
                sid = str(raw_id).strip()
                if not sid or sid in seen:
                    continue
                seen.add(sid)
                sdir = resolve_session_dir(sid, log_root=root)
                targets.append((sdir.name, sdir))

        for sid, d in targets:
            entry = _inspect_session_entry(d, active_resolved=active_resolved, latest_resolved=latest_resolved, now_ts=ts_now)
            if entry["kind"] == "manual_archive":
                if not delete_all_closed:
                    skipped.append({"session_id": sid, "reason": "手工归档目录受永久保护，禁止删除"})
                continue
            if entry["is_active"]:
                skipped.append({"session_id": sid, "reason": "会话正在运行中，禁止删除"})
                continue
            if entry["pinned"]:
                skipped.append({"session_id": sid, "reason": "会话已星标固定，请先取消固定后再删除"})
                continue
            target = d.resolve()
            if target.parent != root or not target.is_dir():
                skipped.append({"session_id": sid, "reason": "目录路径越界或不存在"})
                continue
            sz = int(entry["size_bytes"])
            shutil.rmtree(target, ignore_errors=True)
            if not target.exists():
                deleted.append(sid)
                freed_bytes += sz
            else:
                skipped.append({"session_id": sid, "reason": "删除失败（文件被占用或权限不足）"})

        if deleted:
            _repoint_latest_symlink(root)

    if deleted:
        log_hub_event(
            "hub_logging",
            "log_sessions_deleted",
            level="INFO",
            summary=f"Deleted {len(deleted)} log session(s), freed {round(freed_bytes / (1024 * 1024), 2)} MB",
            data={"deleted": deleted, "skipped": skipped, "freed_bytes": freed_bytes, "delete_all_closed": delete_all_closed},
        )
    return {"ok": True, "deleted": deleted, "skipped": skipped, "freed_bytes": freed_bytes}


def get_log_storage_stats(
    *,
    log_root: str | Path | None = None,
    assets_root: str | Path | None = None,
) -> dict[str, Any]:
    """Return real-time storage breakdown, quota usage, and last sweep info for `hub_log/`."""
    root = get_hub_log_root(log_root)
    eff_assets = Path(assets_root).expanduser().resolve() if assets_root is not None else get_assets_root()
    policy = load_retention_policy(log_root=root)
    quota_bytes = _resolve_max_total_bytes(policy, root)
    ts_now = time.time()
    active_env = get_active_log_session_dir()
    active_resolved = active_env.resolve() if (active_env is not None and active_env.is_dir()) else None
    latest_resolved = _resolve_latest_dir(root)

    total_b = managed_b = legacy_b = manual_b = active_b = 0
    managed_n = legacy_n = manual_n = pinned_n = deletable_n = 0
    active_sid = ""
    for d in _list_session_dirs(root):
        e = _inspect_session_entry(d, active_resolved=active_resolved, latest_resolved=latest_resolved, now_ts=ts_now)
        sz = int(e["size_bytes"])
        total_b += sz
        if e["kind"] == "managed":
            managed_b += sz
            managed_n += 1
        elif e["kind"] == "legacy":
            legacy_b += sz
            legacy_n += 1
        else:
            manual_b += sz
            manual_n += 1
        if e["pinned"]:
            pinned_n += 1
        if e["deletable"]:
            deletable_n += 1
        if e["is_current_active"]:
            active_b = sz
            active_sid = e["session_id"]

    se_bytes = 0
    se_dir = eff_assets / "safety_events"
    if se_dir.is_dir():
        se_bytes = _dir_size_bytes(se_dir)

    disk_free = disk_total = 0
    try:
        probe = root if root.exists() else root.parent
        du = shutil.disk_usage(probe)
        disk_free, disk_total = int(du.free), int(du.total)
    except OSError:
        pass

    usage_pct = round(min(999.0, (100.0 * total_b / quota_bytes)), 1) if quota_bytes > 0 else 0.0
    return {
        "hub_log_root": str(root),
        "total_bytes": total_b,
        "managed_bytes": managed_b,
        "legacy_bytes": legacy_b,
        "manual_archive_bytes": manual_b,
        "active_session_bytes": active_b,
        "safety_events_bytes": se_bytes,
        "session_count": managed_n + legacy_n + manual_n,
        "managed_count": managed_n,
        "legacy_count": legacy_n,
        "manual_archive_count": manual_n,
        "pinned_count": pinned_n,
        "deletable_count": deletable_n,
        "active_session_id": active_sid,
        "quota_bytes": quota_bytes,
        "usage_pct": usage_pct,
        "disk_free_bytes": disk_free,
        "disk_total_bytes": disk_total,
        "last_sweep": _load_retention_state(root) or None,
    }


def _prune_old_sessions(
    root: Path,
    keep: int,
    *,
    max_total_bytes: int | None = None,
    protect_dirs: set[Path] | None = None,
) -> list[str]:
    """Compatibility wrapper delegating to `run_log_cleanup`."""
    if keep <= 0 and not max_total_bytes:
        return []
    res = run_log_cleanup(
        policy={"keep_sessions": keep, "max_age_days": 0, "include_legacy_timestamped": False, "clean_safety_events": False},
        dry_run=False,
        trigger="startup",
        log_root=root,
        protect_dirs=protect_dirs,
        max_total_bytes_override=max_total_bytes,
    )
    return list(res.get("removed_sessions") or [])


def _collect_git_fingerprint() -> dict[str, Any]:
    root = get_hub_root()
    out: dict[str, Any] = {"commit": "unknown", "branch": "unknown", "dirty": False, "dirty_files_count": 0, "dirty_fingerprint": ""}
    try:
        r_head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=0.8, check=False,
        )
        if r_head.returncode == 0 and r_head.stdout.strip():
            out["commit"] = r_head.stdout.strip()
        r_br = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=0.8, check=False,
        )
        if r_br.returncode == 0 and r_br.stdout.strip():
            out["branch"] = r_br.stdout.strip()
        r_st = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True, text=True, timeout=0.8, check=False,
        )
        if r_st.returncode == 0:
            lines = [ln for ln in r_st.stdout.splitlines() if ln.strip()]
            out["dirty"] = bool(lines)
            out["dirty_files_count"] = len(lines)
            if lines:
                out["dirty_fingerprint"] = hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()[:12]
    except Exception:
        pass
    return out


def _detect_unclean_previous_sessions(root: Path, current_dir: Path) -> None:
    """Detect previous managed session that exited without clean_shutdown and backfill diagnosis."""
    try:
        candidates = sorted(
            (
                p for p in root.iterdir()
                if p.is_dir() and not p.is_symlink() and not p.name.startswith(".")
                and p.resolve() != current_dir.resolve() and _is_managed_session(p)
            ),
            key=lambda p: p.name,
            reverse=True,
        )
    except OSError:
        return
    for prev in candidates[:3]:
        mp = prev / "session_meta.json"
        if not mp.is_file():
            continue
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if meta.get("clean_shutdown") is True or meta.get("unclean_shutdown") is True:
            continue
        procs = meta.get("processes") or []
        if any(_pid_alive(int(p.get("pid") or 0)) for p in procs if isinstance(p, dict)):
            continue
        try:
            def _mark_unclean(m: dict[str, Any]) -> dict[str, Any]:
                m["unclean_shutdown"] = True
                m["unclean_detected_at"] = datetime.now().isoformat(timespec="seconds")
                m["unclean_note"] = "上次运行未记录正常退出，可能因崩溃、强杀或断电中断"
                return m
            update_json_atomic(mp, _mark_unclean)
        except Exception:
            pass

        def _backfill(target_dir: Path = prev) -> None:
            try:
                from .diagnosis_engine import write_session_reports
                write_session_reports(target_dir)
            except Exception:
                pass

        threading.Thread(target=_backfill, name="rebot-log-backfill", daemon=True).start()


def mark_session_clean_shutdown(exit_reason: str = "normal_exit", *, session_dir: Path | None = None) -> None:
    """Atomically mark the active session as cleanly shut down and write final reports."""
    sdir = session_dir or get_active_log_session_dir()
    if sdir is None or not sdir.is_dir():
        return
    flush_hub_logging(timeout_s=1.5)
    now_iso = datetime.now().isoformat(timespec="seconds")
    now_ts = round(time.time(), 4)
    try:
        def _upd(m: dict[str, Any]) -> dict[str, Any]:
            m["clean_shutdown"] = True
            m["ended_at"] = now_iso
            m["ended_ts"] = now_ts
            m["exit_reason"] = str(exit_reason)[:160]
            return m
        update_json_atomic(sdir / "session_meta.json", _upd)
    except OSError:
        pass
    try:
        from .diagnosis_engine import write_session_reports
        write_session_reports(sdir)
    except Exception:
        pass


def register_artifact(
    kind: str,
    path: str | Path,
    *,
    session_dir: Path | None = None,
    **meta: Any,
) -> dict[str, Any] | None:
    """Atomically register an external or session artifact (CSV, MCAP, safety_event, incident) in `artifacts.json`."""
    sdir = session_dir or get_active_log_session_dir()
    if sdir is None or not sdir.is_dir():
        return None
    p = Path(path)
    try:
        size_b = p.stat().st_size if p.is_file() else 0
    except OSError:
        size_b = 0
    ctx = get_log_context()
    entry: dict[str, Any] = {
        "artifact_id": f"{kind}_{hashlib.sha1(str(p).encode('utf-8')).hexdigest()[:10]}",
        "kind": str(kind),
        "name": p.name,
        "path": str(p),
        "size_bytes": size_b,
        "ts": round(time.time(), 4),
        "iso": datetime.now().isoformat(timespec="milliseconds"),
        **{k: ctx[k] for k in ("trace_id", "op_id", "run_id", "incident_id") if k in ctx},
        **(_sanitize_value(meta) if meta else {}),
    }
    art_path = sdir / "artifacts.json"
    try:
        def _upd(doc: dict[str, Any]) -> dict[str, Any]:
            items = list(doc.get("artifacts") or [])
            by_key = {str(it.get("path")): i for i, it in enumerate(items) if isinstance(it, dict)}
            if str(p) in by_key:
                items[by_key[str(p)]] = {**items[by_key[str(p)]], **entry}
            else:
                items.append(entry)
            doc["schema_version"] = SCHEMA_VERSION
            doc["session_id"] = sdir.name
            doc["updated_at"] = datetime.now().isoformat(timespec="seconds")
            doc["artifacts"] = items[-500:]
            return doc
        update_json_atomic(art_path, _upd)
        return entry
    except OSError:
        return None


def update_session_meta(patch: dict[str, Any], *, session_dir: Path | None = None) -> None:
    """Safely merge metadata (versions, calibration hashes, devices, etc.) into `session_meta.json`."""
    sdir = session_dir or get_active_log_session_dir()
    if sdir is None or not sdir.is_dir():
        return
    safe_patch = _sanitize_value(patch)
    try:
        def _upd(m: dict[str, Any]) -> dict[str, Any]:
            for k, v in safe_patch.items():
                if isinstance(v, dict) and isinstance(m.get(k), dict):
                    m[k] = {**m[k], **v}
                else:
                    m[k] = v
            m["updated_at"] = datetime.now().isoformat(timespec="seconds")
            return m
        update_json_atomic(sdir / "session_meta.json", _upd)
    except OSError:
        pass


def _parse_level(level_name: str | None) -> int:
    raw = (level_name or os.environ.get(ENV_LOG_LEVEL, "INFO")).strip().upper()
    return getattr(logging, raw, logging.INFO)


def _install_exception_hooks() -> None:
    global _HOOKS_INSTALLED, _ATEXIT_REGISTERED
    if not _ATEXIT_REGISTERED:
        _ATEXIT_REGISTERED = True
        atexit.register(lambda: flush_hub_logging(timeout_s=1.0))
    if _HOOKS_INSTALLED:
        return
    _HOOKS_INSTALLED = True

    def _sys_hook(exc_type: type[BaseException], exc_value: BaseException, exc_tb: Any) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            _ORIG_SYS_EXCEPTHOOK(exc_type, exc_value, exc_tb)
            return
        tb_str = sanitize_text("".join(traceback.format_exception(exc_type, exc_value, exc_tb)), max_len=4000)
        try:
            log_hub_event(
                "uncaught",
                "main_thread_exception",
                level="CRITICAL",
                summary=f"{exc_type.__name__}: {exc_value}",
                reason_code=f"uncaught_{exc_type.__name__}",
                data={"traceback": tb_str[-3000:]},
                sync=True,
            )
        except Exception:
            pass
        _ORIG_SYS_EXCEPTHOOK(exc_type, exc_value, exc_tb)

    sys.excepthook = _sys_hook

    if hasattr(threading, "excepthook"):

        def _thread_hook(args: Any) -> None:
            if issubclass(args.exc_type, SystemExit):
                return
            tb_str = sanitize_text("".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)), max_len=4000)
            tname = getattr(args.thread, "name", "unknown")
            try:
                log_hub_event(
                    "uncaught",
                    "thread_exception",
                    level="ERROR",
                    summary=f"[{tname}] {args.exc_type.__name__}: {args.exc_value}",
                    reason_code=f"thread_exc_{args.exc_type.__name__}",
                    data={"thread": tname, "traceback": tb_str[-3000:]},
                )
            except Exception:
                pass
            if _ORIG_THREAD_EXCEPTHOOK is not None:
                _ORIG_THREAD_EXCEPTHOOK(args)

        threading.excepthook = _thread_hook


def _detach_handlers_locked() -> None:
    for lgr, h in _ATTACHED_HANDLERS:
        try:
            lgr.removeHandler(h)
        except Exception:
            pass
        try:
            h.flush()
            h.close()
        except Exception:
            pass
    _ATTACHED_HANDLERS.clear()


def init_hub_logging(
    *,
    component: str = "hub",
    backend: str = "",
    profile: str = "",
    extra_meta: dict[str, Any] | None = None,
    log_root: str | Path | None = None,
    attach_uvicorn: bool = True,
    force_new_session: bool = False,
    level: str | None = None,
) -> Path:
    """Initialize (or join) a session directory in `hub_log/` with structured v2 logs."""
    global _ACTIVE_SESSION_DIR, _IS_RT_COMPONENT
    with _LOCK:
        _IS_RT_COMPONENT = (component == "rt_daemon")
        root = get_hub_log_root(log_root)
        root.mkdir(parents=True, exist_ok=True)

        session_dir: Path | None = None
        if not force_new_session:
            env_s = os.environ.get(ENV_SESSION_DIR, "").strip()
            if env_s:
                cand = Path(env_s).expanduser().resolve()
                if log_root is None or cand.parent == root:
                    cand.mkdir(parents=True, exist_ok=True)
                    session_dir = cand

        created_new = False
        if session_dir is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            parts = [ts, "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in (component or "hub")).strip("_")]
            if backend:
                parts.append("".join(c if c.isalnum() or c in ("-", "_") else "_" for c in backend).strip("_"))
            base_name = "_".join(p for p in parts if p)
            session_dir = root / base_name
            suffix = 1
            while session_dir.exists():
                session_dir = root / f"{base_name}_{suffix}"
                suffix += 1
            session_dir.mkdir(parents=True, exist_ok=True)
            (session_dir / "incidents").mkdir(exist_ok=True)
            try:
                (session_dir / MANAGED_MARKER).write_text("managed_by=rebot_hub\n", encoding="utf-8")
                now_ts_seed = round(time.time(), 4)
                update_json_atomic(
                    session_dir / "session_meta.json",
                    lambda m: {
                        **m,
                        "schema_version": SCHEMA_VERSION,
                        "session_id": session_dir.name,
                        "created_at": datetime.now().isoformat(timespec="seconds"),
                        "created_ts": now_ts_seed,
                        "managed": True,
                        "clean_shutdown": False,
                    },
                )
            except OSError:
                pass
            created_new = True
            _update_latest_symlink(root, session_dir)
            startup_pol = load_retention_policy(log_root=root)
            if startup_pol.get("enabled", True):
                run_log_cleanup(
                    dry_run=False,
                    trigger="startup",
                    log_root=root,
                    protect_dirs={session_dir},
                )
            _detect_unclean_previous_sessions(root, session_dir)
        else:
            (session_dir / "incidents").mkdir(exist_ok=True)

        # Already wired to this exact session directory in this process
        if _ACTIVE_SESSION_DIR == session_dir and _ATTACHED_HANDLERS:
            return session_dir

        _detach_handlers_locked()
        _ACTIVE_SESSION_DIR = session_dir
        os.environ[ENV_SESSION_DIR] = str(session_dir)

        git_info = _collect_git_fingerprint() if created_new else None

        # Atomically write or enrich session_meta.json
        meta_path = session_dir / "session_meta.json"
        safe_extra = _sanitize_value(extra_meta) if extra_meta else {}

        def _update_meta(meta: dict[str, Any]) -> dict[str, Any]:
            procs = list(meta.get("processes", []))
            procs.append(
                {
                    "component": component,
                    "pid": os.getpid(),
                    "started_at": datetime.now().isoformat(timespec="seconds"),
                    "python": sys.executable,
                    "argv": [sanitize_text(str(a), max_len=240) for a in sys.argv[:16]],
                    "backend": backend,
                    "profile": profile,
                    **safe_extra,
                }
            )
            meta.setdefault("schema_version", SCHEMA_VERSION)
            meta.setdefault("session_id", session_dir.name)
            meta.setdefault("created_at", datetime.now().isoformat(timespec="seconds"))
            meta.setdefault("created_ts", round(time.time(), 4))
            meta.setdefault("hostname", platform.node())
            meta.setdefault("platform", platform.platform())
            if created_new:
                meta["managed"] = True
                meta.setdefault("clean_shutdown", False)
            if git_info is not None:
                meta["git"] = git_info
            if backend:
                meta["backend"] = backend
            if profile:
                meta["profile"] = profile
            meta["processes"] = procs
            meta["updated_at"] = datetime.now().isoformat(timespec="seconds")
            return meta

        try:
            update_json_atomic(meta_path, _update_meta)
        except OSError:
            pass

        # Ensure expected session files exist immediately
        for fname in ("errors.log", "events.jsonl", "health.jsonl", "operations.jsonl"):
            try:
                (session_dir / fname).touch(exist_ok=True)
            except OSError:
                pass
        art_path = session_dir / "artifacts.json"
        if not art_path.is_file():
            try:
                write_text_atomic(
                    art_path,
                    json.dumps(
                        {"schema_version": SCHEMA_VERSION, "session_id": session_dir.name, "artifacts": []},
                        ensure_ascii=False,
                        indent=2,
                    ) + "\n",
                )
            except OSError:
                pass

        fmt = logging.Formatter(
            fmt="%(asctime)s.%(msecs)03d | %(levelname)-7s | pid=%(process)d | %(threadName)-18s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        lvl = _parse_level(level)

        main_log_name = "rt_daemon.log" if component == "rt_daemon" else "hub.log"
        hub_handler = _LockedRotatingFileHandler(session_dir / main_log_name)
        hub_handler.setLevel(lvl)
        hub_handler.setFormatter(fmt)

        err_handler = _LockedRotatingFileHandler(session_dir / "errors.log")
        err_handler.setLevel(logging.WARNING)
        err_handler.setFormatter(fmt)

        target_names = ["rebot"]
        if attach_uvicorn:
            target_names.extend(["uvicorn", "uvicorn.error", "fastapi"])

        for lname in target_names:
            lgr = logging.getLogger(lname)
            if lgr.level == logging.NOTSET or lgr.level > lvl:
                lgr.setLevel(lvl)
            lgr.addHandler(hub_handler)
            lgr.addHandler(err_handler)
            _ATTACHED_HANDLERS.append((lgr, hub_handler))
            _ATTACHED_HANDLERS.append((lgr, err_handler))
            if lname == "rebot":
                lgr.propagate = False

        _install_exception_hooks()
        _WRITER.ensure_started()

        log_hub_event(
            component,
            "session_initialized" if created_new else "process_attached",
            level="INFO",
            summary=f"Hub logging active at {session_dir} (component={component}, backend={backend or '-'}, profile={profile or '-'})",
            data={
                "session_dir": str(session_dir),
                "component": component,
                "backend": backend,
                "profile": profile,
                "pid": os.getpid(),
                "schema_version": SCHEMA_VERSION,
                **(extra_meta or {}),
            },
        )
        flush_hub_logging(timeout_s=0.5)
        return session_dir


def shutdown_hub_logging() -> None:
    """Flush async queue and close all active file handlers cleanly."""
    global _ACTIVE_SESSION_DIR
    flush_hub_logging(timeout_s=2.0)
    with _LOCK:
        _detach_handlers_locked()
        _ACTIVE_SESSION_DIR = None


def get_hub_logger(name: str) -> logging.Logger:
    """Return a scoped logger under the `rebot.*` hierarchy."""
    clean = name.strip().lstrip(".")
    full = clean if clean.startswith("rebot.") or clean == "rebot" else f"rebot.{clean}"
    return logging.getLogger(full)


def _format_plain_line(lvl_name: str, subsystem: str, event: str, summary: str, ctx: dict[str, str]) -> str:
    now_dt = datetime.now()
    ts_str = now_dt.strftime("%Y-%m-%d %H:%M:%S") + f".{now_dt.microsecond // 1000:03d}"
    clean_sub = subsystem if subsystem.startswith("rebot.") or subsystem == "rebot" else f"rebot.{subsystem}"
    tags = []
    if ctx.get("op_id"):
        tags.append(ctx["op_id"])
    if ctx.get("trace_id"):
        tags.append(ctx["trace_id"])
    if ctx.get("run_id"):
        tags.append(f"run={ctx['run_id']}")
    if ctx.get("incident_id"):
        tags.append(ctx["incident_id"])
    tag_str = f" [{' '.join(tags)}]" if tags else ""
    safe_sum = sanitize_text(str(summary), max_len=1200) if summary else ""
    return (
        f"{ts_str} | {lvl_name:<7s} | pid={os.getpid()} | {threading.current_thread().name:<18s} | "
        f"{clean_sub} | [{event}]{tag_str}" + (f" {safe_sum}" if safe_sum else "")
    )


def log_hub_event(
    subsystem: str,
    event: str,
    *,
    level: str = "INFO",
    summary: str = "",
    data: dict[str, Any] | None = None,
    exc: BaseException | None = None,
    reason_code: str = "",
    duration_ms: float | None = None,
    incident_id: str = "",
    source: str = "",
    trace_id: str = "",
    op_id: str = "",
    request_id: str = "",
    run_id: str = "",
    node_id: str = "",
    plugin_id: str = "",
    sync: bool | None = None,
) -> None:
    """Record a human-readable log entry AND structured JSONL event into `events.jsonl`.

    Pure non-blocking enqueue on RT/sensor threads, `rt_daemon`, or when `sync=False` /
    `set_async_logging_mode(True)`. Non-RT callers with `sync=None` flush through the
    single background writer so immediate readers always observe the written event.
    """
    lvl_name = (level or "INFO").strip().upper()
    if lvl_name == "WARN":
        lvl_name = "WARNING"
    priority = lvl_name in _PRIORITY_LEVELS or bool(incident_id) or event in (
        "estop_latched",
        "watchdog_tripped",
        "can_recovery_failed",
        "pick_object_slipped",
        "pick_contact_unconfirmed",
        "v13_contact_lost",
        "tactile_calib_failed",
        "control_session_released",
    )

    session_dir = get_active_log_session_dir()
    if session_dir is None:
        return

    # Disk degrade level 2 suppresses routine non-priority INFO/DEBUG events
    if _WRITER.disk_degrade_level() >= 2 and not priority:
        return

    ctx = get_log_context()
    for k, v in (
        ("trace_id", trace_id),
        ("op_id", op_id),
        ("request_id", request_id),
        ("run_id", run_id),
        ("node_id", node_id),
        ("plugin_id", plugin_id),
        ("incident_id", incident_id),
        ("reason_code", reason_code),
        ("source", source),
    ):
        if v:
            ctx[k] = str(v)[:160]

    # Backward-compatible: keep run_id in data if present
    raw_data = dict(data) if data else {}
    if ctx.get("run_id") and "run_id" not in raw_data:
        raw_data["run_id"] = ctx["run_id"]
    if reason_code and "reason_code" not in raw_data:
        raw_data["reason_code"] = reason_code

    tb_text = ""
    if exc is not None:
        tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))

    now_dt = datetime.now()
    rec: dict[str, Any] = {
        "ts": round(time.time(), 4),
        "iso": now_dt.isoformat(timespec="milliseconds"),
        "monotonic_ns": time.monotonic_ns(),
        "pid": os.getpid(),
        "thread": threading.current_thread().name,
        "level": lvl_name,
        "subsystem": subsystem,
        "event": event,
        "summary": str(summary)[:1200],
        "log_session_id": session_dir.name,
    }
    for f in ("trace_id", "op_id", "request_id", "run_id", "node_id", "plugin_id", "incident_id", "reason_code", "source"):
        if ctx.get(f):
            rec[f] = ctx[f]
    if duration_ms is not None:
        rec["duration_ms"] = round(float(duration_ms), 2)
    if raw_data:
        rec["data"] = raw_data
    if tb_text:
        rec["traceback"] = tb_text[-4000:]

    main_log_name = "rt_daemon.log" if subsystem.startswith("rt_daemon") else "hub.log"
    header = _format_plain_line(lvl_name, subsystem, event, str(summary), ctx)

    if sync is True:
        for pth, ln in _WRITER._materialize_raw((session_dir, rec, (main_log_name, lvl_name, header))):
            try:
                append_locked_lines(pth, [ln], rotate=True)
            except OSError:
                pass
        return

    _WRITER.enqueue_raw_event(rec, session_dir=session_dir, priority=priority, also_text_log=(main_log_name, lvl_name, header))
    if not _should_use_pure_async(sync):
        _WRITER.flush(timeout_s=0.5)


def log_operation(
    action: str,
    *,
    status: str = "succeeded",
    subsystem: str = "gateway.http",
    source: str = "",
    http_status: int | None = None,
    reason_code: str = "",
    summary: str = "",
    duration_ms: float | None = None,
    params: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
    phase_timings_ms: dict[str, float] | None = None,
    op_id: str = "",
    trace_id: str = "",
    request_id: str = "",
    run_id: str = "",
    incident_id: str = "",
) -> dict[str, Any] | None:
    """Record a structured user/system operation lifecycle record into `operations.jsonl`."""
    session_dir = get_active_log_session_dir()
    if session_dir is None:
        return None
    ctx = get_log_context()
    rec: dict[str, Any] = {
        "ts": round(time.time(), 4),
        "iso": datetime.now().isoformat(timespec="milliseconds"),
        "monotonic_ns": time.monotonic_ns(),
        "log_session_id": session_dir.name,
        "op_id": op_id or ctx.get("op_id") or allocate_op_id(),
        "trace_id": trace_id or ctx.get("trace_id") or new_trace_id(),
        "request_id": request_id or ctx.get("request_id") or "",
        "run_id": run_id or ctx.get("run_id") or "",
        "incident_id": incident_id or ctx.get("incident_id") or "",
        "source": source or ctx.get("source") or "unknown",
        "subsystem": subsystem,
        "action": str(action)[:200],
        "status": str(status),
        "http_status": http_status,
        "reason_code": reason_code or ctx.get("reason_code") or "",
        "duration_ms": round(float(duration_ms), 2) if duration_ms is not None else None,
        "summary": sanitize_text(str(summary), max_len=600),
    }
    if params:
        rec["params"] = _sanitize_value(params)
    if result:
        rec["result"] = _sanitize_value(result)
    if phase_timings_ms:
        rec["phase_timings_ms"] = {str(k): round(float(v), 2) for k, v in phase_timings_ms.items()}
    # Drop empty optional string fields for compactness
    compact = {k: v for k, v in rec.items() if v not in ("", None) or k in ("http_status", "duration_ms")}
    line = json.dumps(compact, ensure_ascii=False, default=str) + "\n"
    _WRITER.enqueue(session_dir / "operations.jsonl", line, priority=(status in ("failed", "rejected", "error")))
    return compact


def log_health_sample(
    kind: str,
    metrics: dict[str, Any],
    *,
    subsystem: str = "system",
) -> None:
    """Append a periodic health/resource snapshot to `health.jsonl` (non-blocking)."""
    session_dir = get_active_log_session_dir()
    if session_dir is None or _WRITER.disk_degrade_level() >= 1:
        return
    rec = {
        "ts": round(time.time(), 4),
        "iso": datetime.now().isoformat(timespec="milliseconds"),
        "monotonic_ns": time.monotonic_ns(),
        "pid": os.getpid(),
        "log_session_id": session_dir.name,
        "subsystem": subsystem,
        "kind": str(kind),
        "metrics": _sanitize_value(metrics),
    }
    _WRITER.enqueue(session_dir / "health.jsonl", json.dumps(rec, ensure_ascii=False, default=str) + "\n", priority=False)


# ── Listing & Tail Reading ────────────────────────────────────────────────


def list_log_sessions(*, limit: int = 20, log_root: str | Path | None = None) -> list[dict[str, Any]]:
    """List recent sessions under `hub_log/`, newest active/run sessions first, manual archives last."""
    flush_hub_logging(timeout_s=0.5)
    root = get_hub_log_root(log_root)
    if not root.is_dir():
        return []
    ts_now = time.time()
    active_env = get_active_log_session_dir()
    active_resolved = active_env.resolve() if (active_env is not None and active_env.is_dir()) else None
    latest_resolved = _resolve_latest_dir(root)

    inspected = [
        _inspect_session_entry(p, active_resolved=active_resolved, latest_resolved=latest_resolved, now_ts=ts_now)
        for p in _list_session_dirs(root)
    ]
    inspected.sort(
        key=lambda e: (
            1 if e["is_current_active"] else 0,
            1 if e["is_latest"] else 0,
            1 if e["kind"] != "manual_archive" else 0,
            e["ref_ts"],
            e["session_id"],
        ),
        reverse=True,
    )
    out: list[dict[str, Any]] = []
    for e in inspected[: max(1, limit)]:
        d: Path = e["path"]
        meta: dict[str, Any] = e["meta"]
        err_lines = 0
        ep = d / "errors.log"
        if ep.is_file():
            try:
                err_lines = sum(1 for ln in ep.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())
            except OSError:
                pass
        files = {
            f.name: f.stat().st_size
            for f in sorted(d.iterdir())
            if f.is_file() and not f.name.startswith(".")
        }
        inc_dir = d / "incidents"
        incident_count = 0
        if inc_dir.is_dir():
            try:
                incident_count = sum(1 for x in inc_dir.iterdir() if x.is_dir())
            except OSError:
                pass
        out.append(
            {
                "session_id": d.name,
                "path": str(d),
                "created_at": meta.get("created_at", ""),
                "ended_at": meta.get("ended_at", ""),
                "backend": meta.get("backend", ""),
                "profile": meta.get("profile", ""),
                "managed": bool(e["managed"]),
                "kind": e["kind"],
                "pinned": bool(e["pinned"]),
                "is_active": bool(e["is_active"]),
                "is_latest": bool(e["is_latest"]),
                "deletable": bool(e["deletable"]),
                "size_bytes": int(e["size_bytes"]),
                "age_days": float(e["age_days"]),
                "clean_shutdown": meta.get("clean_shutdown"),
                "unclean_shutdown": bool(meta.get("unclean_shutdown", False)),
                "error_lines": err_lines,
                "incident_count": incident_count,
                "files": files,
            }
        )
    return out


def read_log_tail(
    *,
    filename: str = "hub.log",
    lines: int = 120,
    session: str = "latest",
    log_root: str | Path | None = None,
) -> dict[str, Any]:
    """Read the last N lines of a log file from `latest` or a specific session ID."""
    flush_hub_logging(timeout_s=0.5)
    if filename not in ALLOWED_LOG_FILES:
        raise ValueError(f"Unsupported log file '{filename}'. Choose from {sorted(ALLOWED_LOG_FILES)}")
    try:
        session_dir = resolve_session_dir(session, log_root=log_root)
    except FileNotFoundError:
        if session == "latest":
            return {"ok": False, "error": "No hub_log sessions found", "session_id": "", "file": filename, "lines": []}
        raise

    target = session_dir / filename
    if not target.is_file():
        return {
            "ok": True,
            "session_id": session_dir.name,
            "path": str(target),
            "file": filename,
            "total_lines": 0,
            "lines": [],
        }
    raw_lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    n = max(1, min(2000, int(lines)))
    return {
        "ok": True,
        "session_id": session_dir.name,
        "path": str(target),
        "file": filename,
        "total_lines": len(raw_lines),
        "lines": raw_lines[-n:],
    }
