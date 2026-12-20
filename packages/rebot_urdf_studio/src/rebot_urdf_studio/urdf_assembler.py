"""Declarative B601-RS URDF assembler supporting hardware swaps and custom CAD mounts."""

from __future__ import annotations

import hashlib
import json
import os
from uuid import uuid4
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from scipy.spatial.transform import Rotation
from .fingers import install_v13, MESH_ROOT
from pathlib import Path
from typing import Any

import numpy as np

from rebot_contracts import AssemblySpec, get_assets_root

from .mesh_converter import convert_cad_to_stl
from .registry import ComponentSpec, get_component


def atomic_write(path: Path, data: bytes, validate=None) -> None:
    temp = path.with_name(f".{uuid4().hex}.{path.name}")
    try:
        temp.write_bytes(data)
        if validate:
            validate(str(temp))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


@dataclass(frozen=True)
class AssembledModel:
    assembly_hash: str
    output_dir: Path
    urdf_path: Path
    threejs_manifest_path: Path
    total_payload_mass_kg: float
    payload_com_link6_m: tuple[float, float, float]
    attached_components: list[ComponentSpec]
    affected_calibrations: tuple[str, ...]


def _add_fixed_attachment(root: ET.Element, spec: ComponentSpec, mesh_stl: Path | None = None) -> None:
    """Attach a rigid link + fixed joint (and optional child semantic frames) to URDF."""
    link_name = f"attach_{spec.component_id}"
    joint_name = f"j_attach_{spec.component_id}"

    link = ET.SubElement(root, "link", {"name": link_name})
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(
        inertial,
        "origin",
        {"xyz": f"{spec.com_xyz_m[0]:.6f} {spec.com_xyz_m[1]:.6f} {spec.com_xyz_m[2]:.6f}", "rpy": "0 0 0"},
    )
    ET.SubElement(inertial, "mass", {"value": f"{max(spec.mass_kg, 1e-6):.6f}"})
    ixx, iyy, izz = spec.diag_inertia
    ET.SubElement(
        inertial,
        "inertia",
        {
            "ixx": f"{ixx:.8e}",
            "ixy": "0",
            "ixz": "0",
            "iyy": f"{iyy:.8e}",
            "iyz": "0",
            "izz": f"{izz:.8e}",
        },
    )

    vis = ET.SubElement(link, "visual")
    ET.SubElement(vis, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    vgeom = ET.SubElement(vis, "geometry")
    if mesh_stl is not None:
        ET.SubElement(vgeom, "mesh", {"filename": str(mesh_stl.resolve())})
    else:
        sx, sy, sz = spec.box_size_m
        ET.SubElement(vgeom, "box", {"size": f"{sx:.5f} {sy:.5f} {sz:.5f}"})
    if spec.category == "wrist_mount":
        collision = ET.SubElement(link, "collision")
        box_el = vgeom.find("box")
        if box_el is not None and box_el.get("size"):
            ET.SubElement(ET.SubElement(collision, "geometry"), "box", size=box_el.get("size"))
        elif mesh_stl is not None:
            ET.SubElement(ET.SubElement(collision, "geometry"), "mesh", {"filename": str(mesh_stl.resolve())})
    mat = ET.SubElement(vis, "material", {"name": f"mat_{spec.component_id}"})
    ET.SubElement(mat, "color", {"rgba": " ".join(f"{c:.3f}" for c in spec.rgba)})

    joint = ET.SubElement(root, "joint", {"name": joint_name, "type": "fixed"})
    ET.SubElement(
        joint,
        "origin",
        {
            "xyz": f"{spec.mount_xyz_m[0]:.6f} {spec.mount_xyz_m[1]:.6f} {spec.mount_xyz_m[2]:.6f}",
            "rpy": f"{spec.mount_rpy_rad[0]:.6f} {spec.mount_rpy_rad[1]:.6f} {spec.mount_rpy_rad[2]:.6f}",
        },
    )
    ET.SubElement(joint, "parent", {"link": spec.parent_link})
    ET.SubElement(joint, "child", {"link": link_name})

    for frame_name, (f_xyz, f_rpy) in spec.extra_frames.items():
        ET.SubElement(root, "link", {"name": frame_name})
        fjoint = ET.SubElement(root, "joint", {"name": f"j_{frame_name}", "type": "fixed"})
        ET.SubElement(
            fjoint,
            "origin",
            {
                "xyz": f"{f_xyz[0]:.6f} {f_xyz[1]:.6f} {f_xyz[2]:.6f}",
                "rpy": f"{f_rpy[0]:.6f} {f_rpy[1]:.6f} {f_rpy[2]:.6f}",
            },
        )
        ET.SubElement(fjoint, "parent", {"link": link_name})
        ET.SubElement(fjoint, "child", {"link": frame_name})


def _rewrite_mesh_paths_absolute(root: ET.Element, template_urdf_path: Path) -> list[str]:
    """Resolve relative URDF mesh filenames to absolute paths for standalone compiled URDF."""
    base_dir = template_urdf_path.resolve().parent
    mesh_files: list[str] = []
    for mesh_el in root.findall(".//mesh"):
        fn = mesh_el.attrib.get("filename", "")
        if not fn:
            continue
        if not os.path.isabs(fn):
            resolved = (base_dir / fn).resolve()
            mesh_el.attrib["filename"] = str(resolved)
            mesh_files.append(str(resolved))
        else:
            mesh_files.append(fn)
    return sorted(set(mesh_files))


def assemble_urdf(
    assembly: AssemblySpec,
    output_base_dir: str | Path | None = None,
) -> AssembledModel:
    """Assemble a versioned URDF from modular B601-RS components + optional custom CAD files."""
    assets_root = get_assets_root()
    ee_spec = get_component(assembly.end_effector)
    wrist_spec = get_component(assembly.wrist_mount) if assembly.wrist_mount else get_component("none")
    tactile_spec = get_component(assembly.tactile_pads) if assembly.tactile_pads else None

    if (get_component(assembly.arm_base).category != "arm_base" or ee_spec.category != "end_effector"
            or wrist_spec.category != "wrist_mount" or
            (tactile_spec and tactile_spec.component_id != "none" and tactile_spec.category != "tactile_pads")):
        raise ValueError("Invalid hardware component category")
    if wrist_spec.component_id != "none":
        eff_wrist_mass = assembly.wrist_mass_kg if assembly.wrist_mass_kg is not None else wrist_spec.mass_kg
        wrist_spec = replace(wrist_spec,
            mount_xyz_m=assembly.wrist_xyz_m or wrist_spec.mount_xyz_m,
            mount_rpy_rad=assembly.wrist_rpy_rad or wrist_spec.mount_rpy_rad,
            mass_kg=eff_wrist_mass,
            diag_inertia=tuple(i * eff_wrist_mass / wrist_spec.mass_kg
                               for i in wrist_spec.diag_inertia))
    is_v13 = ee_spec.component_id == "tactile_gripper_v13"
    if ee_spec.urdf_template_key == "urdf_soft_gemini305":
        template_urdf = assets_root / "robot_assets" / "urdf" / "ReBot_Arm_RS_soft_gemini305.urdf"
    else:
        template_urdf = assets_root / "robot_assets" / "urdf" / "ReBot_Arm_RS_rigid.urdf"
    if not template_urdf.exists():
        raise FileNotFoundError(f"Base URDF template missing: {template_urdf}")

    # Version the compiler and its model inputs so replacement CAD cannot reuse stale calibration.
    digest = hashlib.sha256(b"b601-assembly-v8")
    digest.update(json.dumps(assembly.model_dump(mode="json"), sort_keys=True, allow_nan=False).encode())
    digest.update(repr((ee_spec, wrist_spec, tactile_spec)).encode())
    sources = [template_urdf, assets_root / "robot_assets/mjcf/rs_arm_base.xml"]
    if is_v13:
        sources.extend(sorted(MESH_ROOT.glob("*.stl")))
    sources.extend(Path(a["mesh_path"]) for a in assembly.custom_attachments if a.get("mesh_path"))
    for path in sources:
        digest.update(path.read_bytes())
    assembly_hash = digest.hexdigest()[:12]

    out_root = Path(output_base_dir) if output_base_dir else (assets_root / "robot_assets" / "compiled")
    out_dir = out_root / f"b601_rs_{assembly_hash}"
    out_dir.mkdir(parents=True, exist_ok=True)

    tree = ET.parse(template_urdf)
    root = tree.getroot()
    # Both jaws share the same actuator and 50 mm travel in the MJCF.
    root.find("joint[@name='gripper_joint2']/limit").set("upper", "0.05")
    _rewrite_mesh_paths_absolute(root, template_urdf)
    if is_v13:
        install_v13(root, assembly.v13_finger_mass_kg, assembly.tactile_pads == "sen0705_tactile_pads")
        tactile_spec = None
    mesh_files = _rewrite_mesh_paths_absolute(root, template_urdf)

    attached: list[ComponentSpec] = []
    affected: set[str] = set(ee_spec.affects_calibrations)

    if wrist_spec.component_id != "none" and wrist_spec.mass_kg > 0.0:
        _add_fixed_attachment(root, wrist_spec)
        attached.append(wrist_spec)
        affected.update(wrist_spec.affects_calibrations)

    if tactile_spec is not None and tactile_spec.component_id != "none" and tactile_spec.mass_kg > 0.0:
        _add_fixed_attachment(root, tactile_spec)
        attached.append(tactile_spec)
        affected.update(tactile_spec.affects_calibrations)

    # Custom user CAD attachments (.stl / .3mf / .obj)
    custom_mesh_dir = out_dir / "custom_meshes"
    for idx, item in enumerate(assembly.custom_attachments):
        cid = str(item.get("id", f"custom_{idx}"))
        if not cid or not all(c.isalnum() or c in "_-" for c in cid):
            raise ValueError("Invalid attachment id")
        mass_kg = float(item.get("mass_kg", 0.05))
        parent = str(item.get("parent_link", "link6"))
        mount_xyz = tuple(float(x) for x in item.get("mount_xyz_m", [0.0, 0.0, 0.05]))
        mount_rpy = tuple(float(x) for x in item.get("mount_rpy_rad", [0.0, 0.0, 0.0]))
        mesh_path = item.get("mesh_path")
        visual_stl: Path | None = None
        diag_inertia = (2.0e-5, 2.0e-5, 2.0e-5)
        com = (0.0, 0.0, 0.0)
        extents = (0.04, 0.04, 0.04)
        if mesh_path:
            analysis = convert_cad_to_stl(mesh_path, custom_mesh_dir, cid, mass_kg=mass_kg)
            visual_stl = analysis.visual_stl
            diag_inertia = analysis.estimated_inertia_diag
            com = analysis.center_of_mass_m
            extents = analysis.extents_m
            mesh_files.append(str(visual_stl))

        c_spec = ComponentSpec(
            component_id=cid,
            category="custom",
            display_name=str(item.get("name", cid)),
            parent_link=parent,
            mount_xyz_m=mount_xyz,
            mount_rpy_rad=mount_rpy,
            mass_kg=mass_kg,
            com_xyz_m=com,
            diag_inertia=diag_inertia,
            box_size_m=extents,
            affects_calibrations=("gravity", "mit_gains"),
        )
        _add_fixed_attachment(root, c_spec, mesh_stl=visual_stl)
        attached.append(c_spec)
        affected.update(c_spec.affects_calibrations)

    # Compute composite wrist payload mass & CoM in link6 frame
    total_mass = 0.0
    weighted_com = np.zeros(3, dtype=np.float64)
    for comp in attached:
        if comp.parent_link == "link6" and comp.mass_kg > 0.0:
            pos = np.asarray(comp.mount_xyz_m, dtype=np.float64) + Rotation.from_euler("xyz", comp.mount_rpy_rad).apply(comp.com_xyz_m)
            weighted_com += comp.mass_kg * pos
            total_mass += comp.mass_kg
    payload_com = tuple((weighted_com / total_mass).tolist()) if total_mass > 1e-6 else (0.0, 0.0, 0.0)

    ET.indent(tree, space="  ")
    urdf_out = out_dir / "robot_assembled.urdf"
    atomic_write(urdf_out, ET.tostring(root, encoding="utf-8", xml_declaration=True))

    threejs_manifest = out_dir / "threejs_manifest.json"
    atomic_write(threejs_manifest,
        json.dumps(
            {
                "assembly_hash": assembly_hash,
                "assembly": assembly.model_dump(mode="json"),
                "urdf_path": str(urdf_out),
                "mesh_files": mesh_files,
                "components": [ee_spec.component_id] + [c.component_id for c in attached],
                "payload_mass_kg": round(total_mass, 5),
                "payload_com_link6_m": [round(x, 5) for x in payload_com],
            },
            indent=2,
        ).encode("utf-8"),
    )

    return AssembledModel(
        assembly_hash=assembly_hash,
        output_dir=out_dir,
        urdf_path=urdf_out,
        threejs_manifest_path=threejs_manifest,
        total_payload_mass_kg=float(total_mass),
        payload_com_link6_m=(float(payload_com[0]), float(payload_com[1]), float(payload_com[2])),
        attached_components=attached,
        affected_calibrations=tuple(sorted(affected)),
    )
