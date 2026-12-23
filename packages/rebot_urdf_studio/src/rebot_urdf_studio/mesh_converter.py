"""CAD/mesh converter (.stl/.3mf/.obj/.ply/.step/.stp -> SI meter STL + convex hull collision + inertia)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

SUPPORTED_CAD_EXTENSIONS: tuple[str, ...] = (".stl", ".3mf", ".obj", ".ply", ".step", ".stp")


@dataclass(frozen=True)
class MeshAnalysis:
    visual_stl: Path
    collision_hull_stl: Path
    scale_applied: float
    extents_m: tuple[float, float, float]
    center_of_mass_m: tuple[float, float, float]
    estimated_inertia_diag: tuple[float, float, float]
    hull_vertices: int
    source_format: str = ""
    converter_engine: str = "trimesh"
    inertia_source: str = "box"
    products: tuple[float, float, float] = (0., 0., 0.)


def _coerce_trimesh(loaded: object, src: Path) -> trimesh.Trimesh:
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise ValueError(f"No triangle mesh found in {src}")
        return trimesh.util.concatenate(geoms)
    if isinstance(loaded, trimesh.Trimesh):
        return loaded.copy()
    raise ValueError(f"Unsupported geometry loaded from {src}: {type(loaded)}")


def _convert_step_with_cascadio(src: Path) -> trimesh.Trimesh:
    import cascadio  # noqa: F401

    loaded = trimesh.load(str(src), force="mesh")
    mesh = _coerce_trimesh(loaded, src)
    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        raise ValueError(f"cascadio produced empty mesh for {src}")
    return mesh


def _convert_step_with_freecad(src: Path) -> trimesh.Trimesh:
    freecad_bin = shutil.which("freecadcmd") or shutil.which("FreeCADCmd")
    if not freecad_bin:
        raise RuntimeError("freecadcmd is not installed for STEP fallback conversion")

    with tempfile.NamedTemporaryFile(suffix=".stl", delete=False) as tmp:
        tmp_stl = Path(tmp.name)

    script = (
        "import os, Part, MeshPart\n"
        "shape = Part.read(os.environ['REBOT_STEP_IN'])\n"
        "if shape.isNull():\n"
        "    raise RuntimeError('Empty STEP geometry')\n"
        "mesh = MeshPart.meshFromShape(Shape=shape, LinearDeflection=0.2, AngularDeflection=0.5, Relative=False)\n"
        "if mesh.CountFacets == 0:\n"
        "    raise RuntimeError('Tessellated STEP mesh has 0 facets')\n"
        "mesh.write(os.environ['REBOT_STL_OUT'])\n"
    )
    env = os.environ.copy()
    env["REBOT_STEP_IN"] = str(src)
    env["REBOT_STL_OUT"] = str(tmp_stl)
    try:
        proc = subprocess.run(
            [freecad_bin, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        if proc.returncode != 0 or not tmp_stl.is_file() or tmp_stl.stat().st_size == 0:
            err_detail = (proc.stderr or proc.stdout or "").strip()[-400:]
            raise RuntimeError(f"freecadcmd exited with code {proc.returncode}: {err_detail}")
        loaded = trimesh.load(str(tmp_stl), force="mesh")
        return _coerce_trimesh(loaded, src)
    finally:
        tmp_stl.unlink(missing_ok=True)


def convert_cad_to_stl(
    input_path: str | Path,
    out_dir: str | Path,
    name: str,
    mass_kg: float = 0.05,
    auto_mm_to_m: bool = True,
    unit: str = "auto",
) -> MeshAnalysis:
    """Convert a .stl/.3mf/.obj/.ply/.step/.stp CAD file into normalized SI-meter visual & convex collision STLs.

    For STEP/STP files, tries trimesh+cascadio first and automatically falls back to freecadcmd (OpenCASCADE).
    Automatically normalizes millimeter-scale CAD exports to SI meters so MuJoCo and Pinocchio never receive
    1000x oversized attachments.
    """
    src = Path(input_path).expanduser().resolve()
    dst_dir = Path(out_dir).expanduser().resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)

    suffix = src.suffix.lower()
    if suffix not in SUPPORTED_CAD_EXTENSIONS:
        raise ValueError(f"Unsupported CAD format '{suffix}'. Supported: {', '.join(SUPPORTED_CAD_EXTENSIONS)}")

    engine = "trimesh"
    if suffix in (".step", ".stp"):
        cascadio_err: Exception | None = None
        try:
            mesh = _convert_step_with_cascadio(src)
            engine = "cascadio"
        except Exception as exc:
            cascadio_err = exc
            try:
                mesh = _convert_step_with_freecad(src)
                engine = "freecadcmd"
            except Exception as fc_exc:
                raise ValueError(
                    f"Failed to convert STEP file '{src.name}': cascadio={cascadio_err}; freecadcmd={fc_exc}"
                ) from fc_exc
    else:
        loaded = trimesh.load(str(src), force="mesh")
        mesh = _coerce_trimesh(loaded, src)

    scale = 1.0
    if unit != "auto":
        scale = {"mm": .001, "cm": .01, "m": 1.}[unit]
        mesh.apply_scale(scale)
    elif auto_mm_to_m:
        # FreeCAD Part.read() always converts STEP coordinates into millimeters internally.
        if engine == "freecadcmd" or float(np.max(mesh.extents)) > 2.0:
            scale = 0.001
            mesh.apply_scale(scale)

    if not np.isfinite(mesh.vertices).all() or mesh.extents.max() <= 0:
        raise ValueError("无效的网格尺寸")
    visual_stl = dst_dir / f"{name}_visual.stl"
    collision_stl = dst_dir / f"{name}_collision_hull.stl"
    mesh.export(str(visual_stl))

    hull = mesh.convex_hull
    hull.export(str(collision_stl))

    extents = tuple(float(x) for x in mesh.extents)
    com = tuple(float(x) for x in mesh.center_mass) if mesh.is_watertight else tuple(float(x) for x in mesh.centroid)

    # Box-bounded physical inertia estimate scaled to declared mass_kg
    m = max(float(mass_kg), 1e-4)
    lx, ly, lz = (max(e, 0.005) for e in extents)
    ixx = m * (ly * ly + lz * lz) / 12.0
    iyy = m * (lx * lx + lz * lz) / 12.0
    izz = m * (lx * lx + ly * ly) / 12.0

    source, products = "box", (0., 0., 0.)
    if mesh.is_volume:
        tensor = mesh.moment_inertia * (m / mesh.volume)
        if np.isfinite(tensor).all() and np.linalg.eigvalsh(tensor).min() > 0:
            ixx, iyy, izz = tensor.diagonal()
            products = tuple(float(tensor[i,j]) for i,j in [(0,1),(0,2),(1,2)])
            source = "volume"

    return MeshAnalysis(
        inertia_source=source, products=products,
        visual_stl=visual_stl,
        collision_hull_stl=collision_stl,
        scale_applied=scale,
        extents_m=extents,
        center_of_mass_m=com,
        estimated_inertia_diag=(float(ixx), float(iyy), float(izz)),
        hull_vertices=int(len(hull.vertices)),
        source_format=suffix,
        converter_engine=engine,
    )
