"""V13.1 assembly-local meshes in metres. The right module is rotated, not mirrored."""
import math
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

PARTS = {"body": "0.13 0.145 0.155", "tip": "0.18 0.20 0.22",
         "retainer": "0.90 0.52 0.12", "cap": "0.725 0.835 0.118"}
MESH_ROOT = Path(__file__).parent / "v13"


def _vec(values):
    return " ".join(f"{v:.12g}" for v in values)


def install_v13(root: ET.Element, finger_mass: float, pads: bool) -> None:
    parts = {name: trimesh.load(MESH_ROOT / f"v13_{name}.stl") for name in PARTS}
    volume = sum(m.volume for m in parts.values())
    for side, sign in (("left", 1), ("right", -1)):
        link = root.find(f"link[@name='gripper_{side}']")
        for node in link.findall("visual") + link.findall("collision"):
            if not node.find("geometry/mesh").get("filename").endswith(f"cnc_{side}.STL"):
                link.remove(node)
        if link.find("collision") is None:
            collision = ET.SubElement(link, "collision", name=f"cnc_{side}_collision")
            for child in link.find("visual"):
                if child.tag in ("origin", "geometry"):
                    collision.append(deepcopy(child))
        slider = trimesh.load(link.find("visual/geometry/mesh").get("filename"))
        # Estimate the Al slider from its CAD volume. The per-finger override includes
        # all electronics, pads and fasteners, so never add their mass a second time.
        solids = [(slider, slider.volume * 2700)]
        yaw = 0 if sign == 1 else math.pi
        for name, color in PARTS.items():
            mesh = parts[name].copy()
            mesh.apply_transform(np.diag([sign, sign, 1, 1]))
            solids.append((mesh, finger_mass * mesh.volume / volume))
            for tag in ("visual", "collision"):
                node = ET.SubElement(link, tag, name=f"v13_{side}_{name}_{tag}")
                ET.SubElement(node, "origin", xyz="0 0 0", rpy=f"0 0 {yaw}")
                ET.SubElement(ET.SubElement(node, "geometry"), "mesh",
                              filename=str(MESH_ROOT / f"v13_{name}.stl"))
                if tag == "visual":
                    mat = ET.SubElement(node, "material", name=f"v13_{side}_{name}")
                    ET.SubElement(mat, "color", rgba=color + " 1")
        mass = sum(m for _, m in solids)
        center = sum(g.center_mass * m for g, m in solids) / mass
        inertia = np.zeros((3, 3))
        for g, m in solids:
            d = g.center_mass - center
            inertia += m * (g.moment_inertia / g.volume + (d @ d) * np.eye(3) - np.outer(d, d))
        link.find("inertial/mass").set("value", str(mass))
        link.find("inertial/origin").set("xyz", _vec(center))
        for i, j in zip(*np.triu_indices(3)):
            link.find("inertial/inertia").set("i" + "xyz"[i] + "xyz"[j], str(inertia[i, j]))
        if pads:
            # 23 x 12 mm SEN0705 registration marks at Y=-65 and -42 mm.
            name = f"{side}_tactile_pad"
            xyz = _vec([0, -0.0535 * sign, 0.0005])
            vis = ET.SubElement(link, "visual", name=name)
            ET.SubElement(vis, "origin", xyz=xyz, rpy=f"0 0 {yaw}")
            ET.SubElement(ET.SubElement(vis, "geometry"), "box", size="0.012 0.023 0.0003")
            ET.SubElement(ET.SubElement(vis, "material", name=name), "color", rgba="0.85 0.55 0.1 1")
            ET.SubElement(root, "link", name=name)
            joint = ET.SubElement(root, "joint", name="j_" + name, type="fixed")
            ET.SubElement(joint, "parent", link=link.get("name"))
            ET.SubElement(joint, "child", link=name)
            ET.SubElement(joint, "origin", xyz=xyz, rpy=f"0 0 {yaw}")
