"""Compile a parity-aligned MuJoCo MJCF model using mujoco.MjSpec from an assembled URDF."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from rebot_contracts import get_assets_root

from .registry import CAD
from .urdf_assembler import AssembledModel, atomic_write


def _rpy_to_quat_wxyz(rpy: tuple[float, float, float]) -> tuple[float, float, float, float]:
    r, p, y = rpy
    cr, sr = math.cos(r * 0.5), math.sin(r * 0.5)
    cp, sp = math.cos(p * 0.5), math.sin(p * 0.5)
    cy, sy = math.cos(y * 0.5), math.sin(y * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y_q = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return (w, x, y_q, z)


def _parse_urdf_link_inertials_and_joints(urdf_path: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    root = ET.parse(urdf_path).getroot()
    inertials: dict[str, dict] = {}
    for link in root.findall("link"):
        name = link.attrib["name"]
        inert = link.find("inertial")
        if inert is None:
            continue
        mass_el = inert.find("mass")
        orig_el = inert.find("origin")
        i_el = inert.find("inertia")
        if mass_el is None or i_el is None:
            continue
        xyz = [float(v) for v in orig_el.attrib.get("xyz", "0 0 0").split()] if orig_el is not None else [0.0, 0.0, 0.0]
        inertials[name] = {
            "mass": float(mass_el.attrib["value"]),
            "ipos": xyz,
            "fullinertia": [
                float(i_el.attrib.get("ixx", "1e-5")),
                float(i_el.attrib.get("iyy", "1e-5")),
                float(i_el.attrib.get("izz", "1e-5")),
                float(i_el.attrib.get("ixy", "0")),
                float(i_el.attrib.get("ixz", "0")),
                float(i_el.attrib.get("iyz", "0")),
            ],
        }

    joints: dict[str, dict] = {}
    for j in root.findall("joint"):
        name = j.attrib["name"]
        lim = j.find("limit")
        orig = j.find("origin")
        joints[name] = {
            "type": j.attrib["type"],
            "lower": float(lim.attrib["lower"]) if lim is not None and "lower" in lim.attrib else None,
            "upper": float(lim.attrib["upper"]) if lim is not None and "upper" in lim.attrib else None,
            "xyz": [float(v) for v in orig.attrib.get("xyz", "0 0 0").split()] if orig is not None else [0.0, 0.0, 0.0],
            "rpy": [float(v) for v in orig.attrib.get("rpy", "0 0 0").split()] if orig is not None else [0.0, 0.0, 0.0],
        }
    return inertials, joints


def compile_mjcf_from_urdf(
    assembled: AssembledModel,
    base_mjcf_path: str | Path | None = None,
) -> Path:
    """Compile a MuJoCo MJCF synchronized to the assembled URDF via ``mujoco.MjSpec``.

    Synchronizes exact link inertials, joint limits, gripper finger masses, and all
    attached wrist/tactile/custom components so Pinocchio (URDF) and MuJoCo (MJCF)
    match kinematics and gravity torques to sub-millimeter / sub-centi-Nm precision.
    """
    assets_root = get_assets_root()
    src_mjcf = Path(base_mjcf_path) if base_mjcf_path else (assets_root / "robot_assets" / "mjcf" / "rs_arm_base.xml")
    if not src_mjcf.exists():
        raise FileNotFoundError(f"Base MuJoCo MJCF missing: {src_mjcf}")

    # Create local symlink to meshes dir inside assembled.output_dir so compiled model.xml uses relative meshdir="meshes"
    meshes_src = (src_mjcf.resolve().parent / "meshes").resolve()
    meshes_dst = assembled.output_dir / "meshes"
    try:
        meshes_dst.symlink_to(meshes_src)
    except FileExistsError:
        if meshes_dst.resolve() != meshes_src:
            raise ValueError(f"Unexpected existing mesh directory: {meshes_dst}")

    spec = mujoco.MjSpec.from_file(str(src_mjcf.resolve()))
    spec.modelname = f"rebot_b601_rs_{assembled.assembly_hash}"
    spec.meshdir = "meshes"

    urdf_inertials, urdf_joints = _parse_urdf_link_inertials_and_joints(assembled.urdf_path)

    # 1. Synchronize every base body's exact mass, CoM, and full inertia from URDF
    for body_name in (
        "base_link",
        "link1",
        "link2",
        "link3",
        "link4",
        "link5",
        "link6",
        "gripper_end",
        "gripper_left",
        "gripper_right",
    ):
        body = spec.body(body_name)
        if body is None or body_name not in urdf_inertials:
            continue
        info = urdf_inertials[body_name]
        body.mass = info["mass"]
        body.ipos = info["ipos"]
        # Assign symmetric inertia tensor eigenvalues/frame and clear fullinertia to avoid dual-spec error
        fi = info["fullinertia"]
        mat = np.array(
            [
                [fi[0], fi[3], fi[4]],
                [fi[3], fi[1], fi[5]],
                [fi[4], fi[5], fi[2]],
            ],
            dtype=np.float64,
        )
        eigvals, eigvecs = np.linalg.eigh(mat)
        if np.linalg.det(eigvecs) < 0:
            eigvecs[:, 0] = -eigvecs[:, 0]
        eigvals = np.maximum(eigvals, 1e-8)
        body.fullinertia = [np.nan] * 6
        body.inertia = eigvals.tolist()
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, eigvecs.flatten())
        body.iquat = quat.tolist()

    # 2. Synchronize joint1..joint6 limits from URDF
    for jname in ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"):
        mj_joint = spec.joint(jname)
        if mj_joint is not None and jname in urdf_joints:
            lo = urdf_joints[jname]["lower"]
            hi = urdf_joints[jname]["upper"]
            if lo is not None and hi is not None:
                mj_joint.range = [lo, hi]

    # 3. Attach modular components (cameras, mounts, tactile pads, custom payloads) with identical mass/pose
    for comp in assembled.attached_components:
        parent_body = spec.body(comp.parent_link)
        if parent_body is None:
            raise ValueError(f"找不到父连杆 {comp.parent_link}")
        child = parent_body.add_body(
            name=f"attach_{comp.component_id}",
            pos=list(comp.mount_xyz_m),
            quat=list(_rpy_to_quat_wxyz(comp.mount_rpy_rad)),
            mass=max(comp.mass_kg, 1e-6),
            ipos=list(comp.com_xyz_m),
            inertia=[max(v, 1e-8) for v in comp.diag_inertia],
        )
        if comp.mesh_name:
            xy,xz,yz = comp.products
            tensor = np.diag(comp.diag_inertia)+np.array([[0,xy,xz],[xy,0,yz],[xz,yz,0]])
            vals, axes = np.linalg.eigh(tensor)
            if np.linalg.det(axes) < 0:
                axes[:,0] *= -1
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, axes.flatten())
            child.inertia, child.iquat = vals.tolist(), quat.tolist()
            for collision in (False, True):
                mesh = comp.mesh_name + ("_hull" if collision else "")
                source = CAD / (mesh + ".stl")
                if comp.category == "custom":
                    mesh = "custom_" + mesh
                    suffix = "_collision_hull.stl" if collision else "_visual.stl"
                    source = assembled.output_dir / "custom_meshes" / (comp.component_id + suffix)
                spec.add_mesh(name=mesh, file=str(source.resolve()))
                child.add_geom(name=f"geom_{comp.component_id}_" + ("collision" if collision else "visual"),
                               type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh,
                               rgba=[0,0,0,0] if collision else list(comp.rgba), group=3 if collision else 2,
                               contype=int(collision), conaffinity=int(collision), mass=0., density=0.)
        else:
            half = [max(s * 0.5, 0.002) for s in comp.box_size_m]
            child.add_geom(
                name=f"geom_{comp.component_id}_visual",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=list(comp.com_xyz_m) if comp.category != "wrist_mount" else [0.0, 0.0, 0.0],
                size=half,
                rgba=list(comp.rgba),
                group=2,
                contype=int(comp.category == "wrist_mount" or comp.category == "custom"),
                conaffinity=int(comp.category == "wrist_mount" or comp.category == "custom"),
                mass=0.0,
                density=0.0,
            )
        for frame_name, (f_xyz, f_rpy) in comp.extra_frames.items():
            child.add_site(
                name=f"site_{frame_name}",
                pos=list(f_xyz),
                quat=list(_rpy_to_quat_wxyz(f_rpy)),
                size=[0.008, 0.008, 0.008],
                rgba=[0.1, 0.85, 0.95, 0.4],
                group=4,
            )

    # Ensure welded base_link <-> link1 convex-hull overlap never locks joint1 in MuJoCo
    existing_excl = {(e.bodyname1, e.bodyname2) for e in getattr(spec, "excludes", [])}
    if ("base_link", "link1") not in existing_excl and ("link1", "base_link") not in existing_excl:
        spec.add_exclude(bodyname1="base_link", bodyname2="link1")

    # Zero out gripper_coupler tiny dummy mass so gravity parity matches URDF (which has no coupler body)
    coupler = spec.body("gripper_coupler")
    if coupler is not None:
        coupler.mass = 1e-6
        coupler.inertia = [1e-9, 1e-9, 1e-9]

    # Verify MjSpec compiles cleanly into MjModel before emitting XML
    xml_text = _sync_visual_geometry(spec.to_xml(), assembled)
    mjcf_out = assembled.output_dir / "model.xml"
    atomic_write(mjcf_out, xml_text.encode("utf-8"), mujoco.MjModel.from_xml_path)
    return mjcf_out


def _sync_visual_geometry(xml: str, assembled: AssembledModel) -> str:
    """Replace the base scene's hard-coded D405 and rigid fingers with selected geometry."""
    root = ET.fromstring(xml)
    # Visual only. A collision geom here would apply artificial torques.
    ET.SubElement(root.find("worldbody"), "geom", name="right_wall_340mm",
                  type="box", pos="0 -0.340 0.45", size="0.85 0.0005 0.45",
                  contype="0", conaffinity="0", group="2", rgba="0.96 0.12 0.14 0")
    source = ET.parse(assembled.urdf_path)
    assets = root.find("asset")
    palm = root.find(".//body[@name='gripper_end']")
    for geom in palm.findall("geom"):
        if geom.get("name", "").startswith("d405_"):
            palm.remove(geom)
    for mesh in list(assets.findall("mesh")):
        if mesh.get("name", "").startswith("d405_"):
            assets.remove(mesh)

    names = {}
    for side in ("left", "right"):
        link = source.find(f"link[@name='gripper_{side}']")
        body = palm.find(f"body[@name='gripper_{side}']")
        visuals = link.findall("visual")
        if not any("v13_" in v.get("name", "") or "soft_gripper" in m.get("filename", "")
                   for v in visuals for m in v.findall("geometry/mesh")):
            continue
        for geom in body.findall("geom"):
            if geom.get("mesh") == f"pla_{side}" or any(x in geom.get("name", "") for x in
                                                         ("_front_", "_mid_", "_rear_")):
                body.remove(geom)
        # Synchronize V13 finger inertial properties from URDF into MJCF.
        urdf_inertial = link.find("inertial")
        if urdf_inertial is not None:
            mj_inertial = body.find("inertial")
            mass_el = urdf_inertial.find("mass")
            orig_el = urdf_inertial.find("origin")
            in_el = urdf_inertial.find("inertia")
            if mj_inertial is None:
                mj_inertial = ET.SubElement(body, "inertial")
            if mass_el is not None and mass_el.get("value"):
                mj_inertial.set("mass", mass_el.get("value"))
            if orig_el is not None and orig_el.get("xyz"):
                mj_inertial.set("pos", orig_el.get("xyz"))
            if in_el is not None:
                ixx = in_el.get("ixx", "0")
                iyy = in_el.get("iyy", "0")
                izz = in_el.get("izz", "0")
                ixy = in_el.get("ixy", "0")
                ixz = in_el.get("ixz", "0")
                iyz = in_el.get("iyz", "0")
                for conflict_attr in ("diaginertia", "quat", "axisangle", "xyaxes", "zaxis", "euler"):
                    mj_inertial.attrib.pop(conflict_attr, None)
                mj_inertial.set("fullinertia", f"{ixx} {iyy} {izz} {ixy} {ixz} {iyz}")
        for v in visuals:
            geom = v.find("geometry")
            mesh = geom.find("mesh")
            orig = v.find("origin")
            xyz = orig.get("xyz", "0 0 0")
            quat = _rpy_to_quat_wxyz(tuple(map(float, orig.get("rpy", "0 0 0").split())))
            attrs = dict(pos=xyz, quat=" ".join(map(str, quat)), mass="0")
            if mesh is not None:
                filename = mesh.get("filename")
                if filename.endswith(f"cnc_{side}.STL"):
                    continue
                if filename not in names:
                    names[filename] = "finger_" + Path(filename).stem
                    ET.SubElement(assets, "mesh", name=names[filename], file=filename)
                attrs.update(type="mesh", mesh=names[filename])
            else:
                size = geom.find("box").get("size").split()
                attrs.update(type="box", size=" ".join(str(float(s)/2) for s in size))
            color = v.find("material/color")
            rgba = color.get("rgba") if color is not None else "0.16 0.17 0.19 1"
            ET.SubElement(body, "geom", **attrs, **{"group":"1", "contype":"0", "conaffinity":"0", "rgba":rgba})
            if mesh is not None:
                ET.SubElement(body, "geom", **attrs, group="3", rgba="0 0 0 0", condim="6", friction="1.2 0.1 0.02")
            else:
                ET.SubElement(body, "site", name="site_" + v.get("name"), pos=xyz,
                              quat=attrs["quat"], size="0.001", group="4")
    _split_arm_collision(root, assembled.output_dir / "meshes")
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")


@lru_cache(maxsize=8)
def _local_hulls(path: Path, stamp: int):
    """Each triangle belongs to one hull with all three vertices, including long triangles."""
    import trimesh
    from scipy.spatial import ConvexHull
    mesh = trimesh.load(path, process=False)
    cell_width = 0.035
    if path.stem == "link5":
        # Long triangles can bridge the wrist recess and collide with link3
        # despite ~4.75 mm measured mesh clearance at the observation pose.
        mesh = mesh.subdivide_to_size(0.015)
        cell_width = 0.023
    triangles = mesh.triangles
    cells = np.floor((triangles.mean(axis=1) - triangles.min(axis=(0, 1))) / cell_width).astype(int)
    keys, ids = np.unique(cells, axis=0, return_inverse=True)
    chunks = []
    for idx in range(len(keys)):
        xyz = triangles[ids.ravel() == idx].reshape(-1, 3)
        if np.linalg.matrix_rank(xyz - xyz[0], tol=1e-6) < 3:
            # Give planar patches a thin conservative envelope.
            xyz = trimesh.bounds.corners([xyz.min(axis=0)-1e-5, xyz.max(axis=0)+1e-5])
        hull = ConvexHull(xyz)
        chunks.append(" ".join(f"{v:.9g}" for v in xyz[hull.vertices].ravel()))
    return chunks


def _split_arm_collision(root, directory):
    assets = root.find("asset")
    for name in ("link2", "link3", "link5"):
        body = root.find(f".//body[@name='{name}']")
        geom = body.find(f"geom[@mesh='{name}']")
        if geom is None:
            continue
        source = directory / assets.find(f"mesh[@name='{name}']").get("file")
        body.remove(geom)
        for idx, vertices in enumerate(_local_hulls(source.resolve(), source.stat().st_mtime_ns)):
            part = f"{name}_hull_{idx}"
            ET.SubElement(assets, "mesh", name=part, vertex=vertices, inertia="shell")
            ET.SubElement(body, "geom", {**geom.attrib, "mesh": part, "mass": "0"})
