"""Unified file & structured JSONL diagnostic logging under `<hub_root>/hub_log/`.

Pure stdlib implementation so `.envs/rt` remains strictly zero-AI while sharing the exact
same session directory (`REBOT_LOG_SESSION_DIR`) across Desktop Qt6, Gateway, L1 Sensor,
L2 Core/Plugins, L3 Agent/Voice, and isolated `.envs/rt` subprocesses.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import platform
import shutil
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from .env_guard import get_hub_root

ENV_LOG_ROOT = "REBOT_HUB_LOG_DIR"
ENV_SESSION_DIR = "REBOT_LOG_SESSION_DIR"
ENV_LOG_LEVEL = "REBOT_LOG_LEVEL"
ENV_KEEP_SESSIONS = "REBOT_LOG_KEEP_SESSIONS"

_SECRET_KEY_TOKENS = ("api_key", "apikey", "token", "secret", "password", "authorization", "bearer")
_DEFAULT_MAX_BYTES = 20 * 1024 * 1024  # 20 MB per file
_DEFAULT_BACKUP_COUNT = 3
_DEFAULT_KEEP_SESSIONS = 30

_LOCK = threading.RLock()
_ACTIVE_SESSION_DIR: Path | None = None
_ATTACHED_HANDLERS: list[tuple[logging.Logger, logging.Handler]] = []
_HOOKS_INSTALLED = False
_ORIG_SYS_EXCEPTHOOK = sys.excepthook
_ORIG_THREAD_EXCEPTHOOK = getattr(threading, "excepthook", None)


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


def _sanitize_value(val: Any, *, depth: int = 0) -> Any:
    if depth > 4:
        return str(val)[:300]
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, str):
        return val if len(val) <= 1500 else (val[:1500] + f"...<truncated {len(val)} chars>")
    if isinstance(val, bytes):
        return f"<bytes len={len(val)}>"
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        for idx, (k, v) in enumerate(val.items()):
            if idx >= 40:
                out["__truncated_keys__"] = len(val) - 40
                break
            ks = str(k)
            if any(tok in ks.lower() for tok in _SECRET_KEY_TOKENS):
                out[ks] = "***REDACTED***" if v else ""
            else:
                out[ks] = _sanitize_value(v, depth=depth + 1)
        return out
    if isinstance(val, (list, tuple, set)):
        seq = list(val)
        clipped = [_sanitize_value(x, depth=depth + 1) for x in seq[:24]]
        if len(seq) > 24:
            clipped.append(f"...<{len(seq) - 24} more>")
        return clipped
    return str(val)[:400]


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


def _prune_old_sessions(root: Path, keep: int) -> None:
    if keep <= 0:
        return
    try:
        dirs = sorted(
            (p for p in root.iterdir() if p.is_dir() and not p.is_symlink() and not p.name.startswith(".")),
            key=lambda p: p.name,
            reverse=True,
        )
        for old in dirs[keep:]:
            shutil.rmtree(old, ignore_errors=True)
    except OSError:
        pass


def _parse_level(level_name: str | None) -> int:
    raw = (level_name or os.environ.get(ENV_LOG_LEVEL, "INFO")).strip().upper()
    return getattr(logging, raw, logging.INFO)


def _install_exception_hooks() -> None:
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return
    _HOOKS_INSTALLED = True

    def _sys_hook(exc_type: type[BaseException], exc_value: BaseException, exc_tb: Any) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            _ORIG_SYS_EXCEPTHOOK(exc_type, exc_value, exc_tb)
            return
        tb_str = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        try:
            get_hub_logger("uncaught").critical("Uncaught main-thread exception:\n%s", tb_str.rstrip())
            log_hub_event(
                "uncaught",
                "main_thread_exception",
                level="CRITICAL",
                summary=f"{exc_type.__name__}: {exc_value}",
                data={"traceback": tb_str[-3000:]},
            )
        except Exception:
            pass
        _ORIG_SYS_EXCEPTHOOK(exc_type, exc_value, exc_tb)

    sys.excepthook = _sys_hook

    if hasattr(threading, "excepthook"):

        def _thread_hook(args: Any) -> None:
            if issubclass(args.exc_type, SystemExit):
                return
            tb_str = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
            tname = getattr(args.thread, "name", "unknown")
            try:
                get_hub_logger("uncaught").error("Uncaught thread exception [%s]:\n%s", tname, tb_str.rstrip())
                log_hub_event(
                    "uncaught",
                    "thread_exception",
                    level="ERROR",
                    summary=f"[{tname}] {args.exc_type.__name__}: {args.exc_value}",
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
    """Initialize (or join) a session directory in `hub_log/` with `hub.log`, `errors.log`, and `events.jsonl`."""
    global _ACTIVE_SESSION_DIR
    with _LOCK:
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
            created_new = True
            _update_latest_symlink(root, session_dir)
            try:
                keep = int(os.environ.get(ENV_KEEP_SESSIONS, str(_DEFAULT_KEEP_SESSIONS)))
            except ValueError:
                keep = _DEFAULT_KEEP_SESSIONS
            _prune_old_sessions(root, keep)

        # Already wired to this exact session directory in this process
        if _ACTIVE_SESSION_DIR == session_dir and _ATTACHED_HANDLERS:
            return session_dir

        _detach_handlers_locked()
        _ACTIVE_SESSION_DIR = session_dir
        os.environ[ENV_SESSION_DIR] = str(session_dir)

        # Write or enrich session_meta.json
        meta_path = session_dir / "session_meta.json"
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        procs = list(meta.get("processes", []))
        procs.append(
            {
                "component": component,
                "pid": os.getpid(),
                "started_at": datetime.now().isoformat(timespec="seconds"),
                "python": sys.executable,
                "argv": sys.argv[:16],
                "backend": backend,
                "profile": profile,
                **(_sanitize_value(extra_meta) if extra_meta else {}),
            }
        )
        meta.setdefault("session_id", session_dir.name)
        meta.setdefault("created_at", datetime.now().isoformat(timespec="seconds"))
        meta.setdefault("hostname", platform.node())
        meta.setdefault("platform", platform.platform())
        if backend:
            meta["backend"] = backend
        if profile:
            meta["profile"] = profile
        meta["processes"] = procs
        try:
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass

        # Ensure errors.log & events.jsonl exist immediately so users see every expected file
        (session_dir / "errors.log").touch(exist_ok=True)
        (session_dir / "events.jsonl").touch(exist_ok=True)

        fmt = logging.Formatter(
            fmt="%(asctime)s.%(msecs)03d | %(levelname)-7s | pid=%(process)d | %(threadName)-18s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        lvl = _parse_level(level)

        main_log_name = "rt_daemon.log" if component == "rt_daemon" else "hub.log"
        hub_handler = logging.handlers.RotatingFileHandler(
            session_dir / main_log_name,
            maxBytes=_DEFAULT_MAX_BYTES,
            backupCount=_DEFAULT_BACKUP_COUNT,
            encoding="utf-8",
        )
        hub_handler.setLevel(lvl)
        hub_handler.setFormatter(fmt)

        err_handler = logging.handlers.RotatingFileHandler(
            session_dir / "errors.log",
            maxBytes=_DEFAULT_MAX_BYTES,
            backupCount=_DEFAULT_BACKUP_COUNT,
            encoding="utf-8",
        )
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
                **(extra_meta or {}),
            },
        )
        return session_dir


def shutdown_hub_logging() -> None:
    """Flush and close all active file handlers cleanly."""
    global _ACTIVE_SESSION_DIR
    with _LOCK:
        _detach_handlers_locked()
        _ACTIVE_SESSION_DIR = None


def get_hub_logger(name: str) -> logging.Logger:
    """Return a scoped logger under the `rebot.*` hierarchy."""
    clean = name.strip().lstrip(".")
    full = clean if clean.startswith("rebot.") or clean == "rebot" else f"rebot.{clean}"
    return logging.getLogger(full)


def log_hub_event(
    subsystem: str,
    event: str,
    *,
    level: str = "INFO",
    summary: str = "",
    data: dict[str, Any] | None = None,
    exc: BaseException | None = None,
) -> None:
    """Record a human-readable log entry AND append a structured JSONL event into `events.jsonl`."""
    lvl_name = (level or "INFO").strip().upper()
    if lvl_name == "WARN":
        lvl_name = "WARNING"
    lvl_num = getattr(logging, lvl_name, logging.INFO)
    safe_data = _sanitize_value(data) if data else {}
    tb_text = ""
    if exc is not None:
        tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))

    lgr = get_hub_logger(subsystem)
    msg_parts = [f"[{event}]"]
    if summary:
        msg_parts.append(str(summary))
    if safe_data:
        try:
            compact = json.dumps(safe_data, ensure_ascii=False, separators=(",", ":"))
            if len(compact) > 600:
                compact = compact[:600] + "..."
            msg_parts.append(compact)
        except Exception:
            pass
    msg = " ".join(msg_parts)
    if tb_text:
        lgr.log(lvl_num, "%s\n%s", msg, tb_text.rstrip())
    else:
        lgr.log(lvl_num, "%s", msg)

    session_dir = get_active_log_session_dir()
    if session_dir is None:
        return
    rec: dict[str, Any] = {
        "ts": round(time.time(), 4),
        "iso": datetime.now().isoformat(timespec="milliseconds"),
        "pid": os.getpid(),
        "thread": threading.current_thread().name,
        "level": lvl_name,
        "subsystem": subsystem,
        "event": event,
        "summary": str(summary)[:1200],
    }
    if safe_data:
        rec["data"] = safe_data
    if tb_text:
        rec["traceback"] = tb_text[-4000:]
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    ev_path = session_dir / "events.jsonl"
    try:
        import fcntl
        with _LOCK:
            with ev_path.open("a", encoding="utf-8") as fh:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                    fh.write(line)
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def list_log_sessions(*, limit: int = 20, log_root: str | Path | None = None) -> list[dict[str, Any]]:
    """List recent sessions under `hub_log/`, newest first, with file sizes and error line counts."""
    root = get_hub_log_root(log_root)
    if not root.is_dir():
        return []
    dirs = sorted(
        (p for p in root.iterdir() if p.is_dir() and not p.is_symlink() and not p.name.startswith(".")),
        key=lambda p: p.name,
        reverse=True,
    )
    out: list[dict[str, Any]] = []
    for d in dirs[: max(1, limit)]:
        meta: dict[str, Any] = {}
        mp = d / "session_meta.json"
        if mp.is_file():
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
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
            if f.is_file()
        }
        out.append(
            {
                "session_id": d.name,
                "path": str(d),
                "created_at": meta.get("created_at", ""),
                "backend": meta.get("backend", ""),
                "profile": meta.get("profile", ""),
                "error_lines": err_lines,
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
    root = get_hub_log_root(log_root)
    allowed_files = {"hub.log", "errors.log", "events.jsonl", "desktop_qt.log", "rt_daemon.log", "session_meta.json"}
    if filename not in allowed_files:
        raise ValueError(f"Unsupported log file '{filename}'. Choose from {sorted(allowed_files)}")
    if session == "latest":
        cand = root / "latest"
        if cand.exists():
            session_dir = cand.resolve()
        else:
            sessions = list_log_sessions(limit=1, log_root=root)
            if not sessions:
                return {"ok": False, "error": "No hub_log sessions found", "session_id": "", "file": filename, "lines": []}
            session_dir = Path(sessions[0]["path"])
    else:
        safe_id = Path(session).name
        session_dir = (root / safe_id).resolve()
        if session_dir.parent != root or not session_dir.is_dir():
            raise FileNotFoundError(f"Log session not found: {session}")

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
