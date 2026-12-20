"""Isolated subprocess worker discovery and health inspection (.envs/workers/*)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel
from rebot_contracts import get_hub_root


class WorkerSpecStatus(BaseModel):
    name: str
    label: str
    role: str
    python_version: str
    env_dir: str
    manifest: str
    vram_mb: int
    installed: bool
    manifest_exists: bool
    install_command: str
    notes: str = ""


class WorkerManager:
    """Reads configs/workers.yaml and reports readiness of isolated .envs/workers/* sandboxes."""

    def __init__(self, hub_root: Path | None = None, config_path: Path | None = None) -> None:
        self.hub_root = Path(hub_root) if hub_root is not None else get_hub_root()
        self.config_path = Path(config_path) if config_path is not None else (self.hub_root / "configs" / "workers.yaml")

    def list_workers(self) -> list[WorkerSpecStatus]:
        if not self.config_path.exists():
            return []
        raw = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
        out: list[WorkerSpecStatus] = []
        for item in raw.get("workers", []):
            name = str(item["name"])
            env_rel = str(item.get("env_dir", f".envs/workers/{name}"))
            man_rel = str(item.get("manifest", f"workers/{name}/pyproject.toml"))
            py_ver = str(item.get("python_version", "3.10"))
            env_py = self.hub_root / env_rel / "bin" / "python"
            man_path = self.hub_root / man_rel
            out.append(
                WorkerSpecStatus(
                    name=name,
                    label=str(item.get("label", name)),
                    role=str(item.get("role", "worker")),
                    python_version=py_ver,
                    env_dir=env_rel,
                    manifest=man_rel,
                    vram_mb=int(item.get("vram_mb", 0)),
                    installed=env_py.exists(),
                    manifest_exists=man_path.exists(),
                    install_command=f"uv venv {env_rel} --python {py_ver} && uv pip install --python {env_rel}/bin/python -e workers/{name}",
                    notes=str(item.get("notes", "")),
                )
            )
        return out

    def get_worker(self, name: str) -> WorkerSpecStatus | None:
        for w in self.list_workers():
            if w.name == name:
                return w
        return None

    def summary(self) -> dict[str, Any]:
        workers = self.list_workers()
        return {
            "total": len(workers),
            "installed_count": sum(1 for w in workers if w.installed),
            "manifest_ready_count": sum(1 for w in workers if w.manifest_exists),
            "workers": [w.model_dump(mode="json") for w in workers],
        }

    def provision_worker(self, name: str, *, dry_run: bool = False) -> dict[str, Any]:
        """Validate or provision an isolated .envs/workers/<name> sandbox via uv."""
        import shutil
        import subprocess

        spec = self.get_worker(name)
        if spec is None:
            raise KeyError(f"Unknown worker: {name}")
        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "worker": spec.model_dump(mode="json"),
                "command": spec.install_command,
            }
        uv_bin = shutil.which("uv")
        if not uv_bin:
            raise RuntimeError("uv binary not found in PATH")
        env_path = self.hub_root / spec.env_dir
        subprocess.run([uv_bin, "venv", str(env_path), "--python", spec.python_version, "--allow-existing"], check=True)
        return {
            "ok": True,
            "dry_run": False,
            "worker": self.get_worker(name).model_dump(mode="json"),  # type: ignore[union-attr]
            "command": spec.install_command,
        }
