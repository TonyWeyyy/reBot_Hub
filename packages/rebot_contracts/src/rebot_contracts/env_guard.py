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
