"""Environment sanitization and external asset path resolution."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml

DEFAULT_ASSETS_ROOT = "/home/tony/wey/rebot_assets"
_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def sanitize_ros_env() -> dict[str, list[str]]:
    """Strip /opt/ros entries from PYTHONPATH, LD_LIBRARY_PATH, and sys.path.

    Prevents ABI segfaults when importing PyPI ``pin`` (Pinocchio) on hosts that
    have ROS 2 sourced in interactive shells.
    """
    removed: dict[str, list[str]] = {"PYTHONPATH": [], "LD_LIBRARY_PATH": [], "sys.path": []}
    for env_key in ("PYTHONPATH", "LD_LIBRARY_PATH"):
        raw = os.environ.get(env_key, "")
        if not raw:
            continue
        kept: list[str] = []
        for entry in raw.split(":"):
            if not entry:
                continue
            if "/opt/ros" in entry:
                removed[env_key].append(entry)
            else:
                kept.append(entry)
        os.environ[env_key] = ":".join(kept)

    clean_sys_path: list[str] = []
    for entry in sys.path:
        if "/opt/ros" in entry:
            removed["sys.path"].append(entry)
        else:
            clean_sys_path.append(entry)
    sys.path[:] = clean_sys_path
    return removed


def get_assets_root() -> Path:
    """Return the configured REBOT_ASSETS_ROOT path."""
    return Path(os.environ.get("REBOT_ASSETS_ROOT", DEFAULT_ASSETS_ROOT)).expanduser().resolve()


def get_hub_root() -> Path:
    """Return the rebot_hub workspace root directory."""
    env_root = os.environ.get("REBOT_HUB_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    # packages/rebot_contracts/src/rebot_contracts/env_guard.py -> 5 parents up
    return Path(__file__).resolve().parents[4]


def expand_vars(value: str, extra_vars: dict[str, str] | None = None) -> str:
    """Expand ``${VAR}`` and ``${VAR:-default}`` tokens in a string."""
    merged = dict(os.environ)
    merged.setdefault("REBOT_ASSETS_ROOT", str(get_assets_root()))
    merged.setdefault("REBOT_HUB_ROOT", str(get_hub_root()))
    if extra_vars:
        merged.update(extra_vars)

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1)
        default = match.group(2)
        val = merged.get(name)
        if val is not None and val != "":
            return val
        return default if default is not None else match.group(0)

    out = value
    for _ in range(3):
        nxt = _ENV_VAR_PATTERN.sub(_replace, out)
        if nxt == out:
            break
        out = nxt
    return out


def _expand_tree(obj: Any, extra_vars: dict[str, str] | None = None) -> Any:
    if isinstance(obj, str):
        return expand_vars(obj, extra_vars)
    if isinstance(obj, list):
        return [_expand_tree(item, extra_vars) for item in obj]
    if isinstance(obj, dict):
        return {k: _expand_tree(v, extra_vars) for k, v in obj.items()}
    return obj


def load_yaml_expanded(path: str | Path, extra_vars: dict[str, str] | None = None) -> dict[str, Any]:
    """Load a YAML file and recursively expand environment variables."""
    p = Path(path).expanduser().resolve()
    with open(p, encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"YAML top-level must be a mapping: {p}")
    local_vars = dict(extra_vars or {})
    if isinstance(raw.get("assets_root"), str):
        local_vars["assets_root"] = expand_vars(raw["assets_root"], local_vars)
    return _expand_tree(raw, local_vars)


def resolve_asset_path(raw_path: str | Path) -> Path:
    """Expand variables and resolve an asset path."""
    return Path(expand_vars(str(raw_path))).expanduser().resolve()


DEFAULT_TEACH_CONFIG: dict[str, Any] = {
    "paths_dir": "${REBOT_ASSETS_ROOT:-/home/tony/wey/rebot_assets}/teach_paths",
    "enable_evdev": True,
    "default_fps": 20.0,
    "toggle_key": "KEY_SPACE",
    "finish_key": "KEY_ENTER",
    "gripper_key": "KEY_G",
    "gripper_dwell_s": 0.6,
    "sync_canonical_store": True,
}


def load_teach_config() -> dict[str, Any]:
    """Load and expand the ``teach`` section from ``configs/hub.yaml`` with safe defaults."""
    cfg = dict(DEFAULT_TEACH_CONFIG)
    cfg_path = get_hub_root() / "configs" / "hub.yaml"
    if cfg_path.is_file():
        try:
            raw = load_yaml_expanded(cfg_path)
            section = raw.get("teach")
            if isinstance(section, dict):
                cfg.update(section)
        except Exception:
            pass
    cfg["paths_dir"] = expand_vars(str(cfg.get("paths_dir") or DEFAULT_TEACH_CONFIG["paths_dir"]))
    cfg["enable_evdev"] = bool(cfg.get("enable_evdev", True))
    try:
        cfg["default_fps"] = max(5.0, min(50.0, float(cfg.get("default_fps", 20.0))))
    except Exception:
        cfg["default_fps"] = 20.0
    try:
        cfg["gripper_dwell_s"] = max(0.2, min(2.0, float(cfg.get("gripper_dwell_s", 0.6))))
    except Exception:
        cfg["gripper_dwell_s"] = 0.6
    cfg["sync_canonical_store"] = bool(cfg.get("sync_canonical_store", True))
    return cfg


def get_teach_paths_dir() -> Path:
    """Return the configured fixed directory for named drag-teaching paths."""
    cfg = load_teach_config()
    raw_dir = cfg.get("paths_dir")
    if raw_dir:
        return Path(str(raw_dir)).expanduser().resolve()
    return (get_assets_root() / "teach_paths").resolve()
