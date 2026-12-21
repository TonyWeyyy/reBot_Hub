"""Safe URDF visual mesh manifest extractor for Three.js STLLoader CAD Digital Twin."""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from rebot_contracts import HardwareProfile, get_assets_root


def _parse_floats(raw: str | None, default: list[float]) -> list[float]:
    if not raw:
        return list(default)
    parts = raw.strip().split()
    if len(parts) != len(default):
        return list(default)
    try:
        return [float(x) for x in parts]
    except ValueError:
        return list(default)


def resolve_active_urdf_candidates(profile: HardwareProfile) -> list[Path]:
    """Return candidate URDF paths in priority order (compiled assembled URDF with absolute STL paths first)."""
    robot = profile.primary_robot()
    path = Path(robot.assets.urdf)
    candidates = []
    if robot.assets.compiled_hash:
        exact = get_assets_root() / "robot_assets/compiled" / f"b601_rs_{robot.assets.compiled_hash}/robot_assembled.urdf"
        if exact.is_file() and exact not in candidates:
            candidates.append(exact)
    if path.is_file() and path not in candidates and (
        not robot.assets.compiled_hash or path.parent.name == f"b601_rs_{robot.assets.compiled_hash}"
    ):
        candidates.append(path)
    return candidates


def _parse_single_urdf(profile: HardwareProfile, urdf_path: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    """Parse one URDF file into a Three.js kinematic tree + STL URL manifest and safe file allowlist."""
    root = ET.parse(urdf_path).getroot()
    materials: dict[str, list[float]] = {}
    for mat in root.findall("material"):
        name = mat.get("name") or ""
        col = mat.find("color")
        if name and col is not None:
            materials[name] = _parse_floats(col.get("rgba"), [0.75, 0.78, 0.82, 1.0])

    allowlist: dict[str, Path] = {}
    links: dict[str, list[dict[str, Any]]] = {}
    seen_paths: set[Path] = set()
    total_bytes = 0

    for link in root.findall("link"):
        lname = link.get("name") or ""
        visuals: list[dict[str, Any]] = []
        for vis in link.findall("visual"):
            mesh_el = vis.find(".//mesh")
            if mesh_el is None:
                box = vis.find("geometry/box")
                if box is not None:
                    origin = vis.find("origin")
                    color = vis.find("material/color")
                    visuals.append(dict(mesh_id="", filename="", url="", material_name="box",
                        box_size_m=_parse_floats(box.get("size"), [0.01]*3),
                        xyz=_parse_floats(origin.get("xyz") if origin is not None else None, [0.0]*3),
                        rpy=_parse_floats(origin.get("rpy") if origin is not None else None, [0.0]*3),
                        scale=[1.0]*3, rgba=_parse_floats(color.get("rgba") if color is not None else None, [0.2,0.2,0.2,1.0])))
                continue
            fn_raw = mesh_el.get("filename") or ""
            if fn_raw.startswith("file://"):
                fn_raw = fn_raw[7:]
            mesh_path = Path(fn_raw)
            if not mesh_path.is_absolute():
                mesh_path = (urdf_path.parent / mesh_path).resolve()
            if not mesh_path.is_file() or mesh_path.suffix.lower() != ".stl":
                continue

            digest = hashlib.sha1((profile.primary_robot().assets.compiled_hash + str(mesh_path)).encode("utf-8")).hexdigest()[:10]
            mesh_id = f"{digest}_{mesh_path.name}"
            allowlist[mesh_id] = mesh_path
            if mesh_path not in seen_paths:
                seen_paths.add(mesh_path)
                total_bytes += mesh_path.stat().st_size

            orig = vis.find("origin")
            xyz = _parse_floats(orig.get("xyz") if orig is not None else None, [0.0, 0.0, 0.0])
            rpy = _parse_floats(orig.get("rpy") if orig is not None else None, [0.0, 0.0, 0.0])
            scale = _parse_floats(mesh_el.get("scale"), [1.0, 1.0, 1.0])

            mat_el = vis.find("material")
            mat_name = mat_el.get("name") if mat_el is not None else ""
            rgba = materials.get(mat_name or "", [0.75, 0.78, 0.82, 1.0])
            if mat_el is not None and mat_el.find("color") is not None:
                rgba = _parse_floats(mat_el.find("color").get("rgba"), rgba)

            visuals.append(
                {
                    "mesh_id": mesh_id,
                    "filename": mesh_path.name,
                    "url": f"/api/urdf/mesh_file/{mesh_id}",
                    "xyz": xyz,
                    "rpy": rpy,
                    "scale": scale,
                    "material_name": mat_name or "default",
                    "rgba": rgba,
                }
            )
        if visuals:
            links[lname] = visuals

    joints: list[dict[str, Any]] = []
    child_links: set[str] = set()
    parent_links: set[str] = set()
    for j in root.findall("joint"):
        par = j.find("parent")
        ch = j.find("child")
        if par is None or ch is None:
            continue
        p_link = par.get("link") or ""
        c_link = ch.get("link") or ""
        parent_links.add(p_link)
        child_links.add(c_link)
        orig = j.find("origin")
        ax = j.find("axis")
        lim = j.find("limit")
        joints.append(
            {
                "name": j.get("name") or "",
                "type": j.get("type") or "fixed",
                "parent": p_link,
                "child": c_link,
                "xyz": _parse_floats(orig.get("xyz") if orig is not None else None, [0.0, 0.0, 0.0]),
                "rpy": _parse_floats(orig.get("rpy") if orig is not None else None, [0.0, 0.0, 0.0]),
                "axis": _parse_floats(ax.get("xyz") if ax is not None else None, [0.0, 0.0, 1.0]),
                "lower": float(lim.get("lower")) if lim is not None and lim.get("lower") else -3.14,
                "upper": float(lim.get("upper")) if lim is not None and lim.get("upper") else 3.14,
            }
        )

    roots = sorted(parent_links - child_links)
    root_link = "base_link" if "base_link" in roots else (roots[0] if roots else "base_link")

    from rebot_urdf_studio.wrist import summary
    wrist = summary(profile.assembly)
    manifest = {
        "wrist_com_m": wrist["com_m"] if wrist else None,
        "ok": len(allowlist) > 0,
        "urdf_path": str(urdf_path),
        "profile_id": profile.profile_id,
        "assembly_hash": profile.primary_robot().assets.compiled_hash,
        "gripper_open_deg": profile.primary_robot().end_effector.open_deg,
        "gripper_closed_deg": profile.primary_robot().end_effector.closed_deg,
        "root_link": root_link,
        "joints": joints,
        "links": links,
        "mesh_count": len(allowlist),
        "total_size_kb": round(total_bytes / 1024.0, 1),
    }
    return manifest, allowlist


def extract_urdf_mesh_manifest(
    profile: HardwareProfile,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Return the first candidate URDF manifest that resolves real STL visual meshes."""
    for cand in resolve_active_urdf_candidates(profile):
        try:
            manifest, allowlist = _parse_single_urdf(profile, cand)
            if allowlist:
                return manifest, allowlist
        except Exception:
            continue
    return (
        {
            "ok": False,
            "urdf_path": "",
            "profile_id": profile.profile_id,
            "root_link": "base_link",
            "joints": [],
            "links": {},
            "mesh_count": 0,
            "total_size_kb": 0.0,
        },
        {},
    )
