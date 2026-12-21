"""Rigid wrist geometry. All transforms are parent-from-child in SI units."""

import math
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from .registry import CAMERAS, MOUNTS, WRIST_CAMERAS, ComponentSpec, get_component


def resolve_camera(asm):
    if asm.wrist_mount == "none" and asm.camera_model is None:
        return None
    mount = MOUNTS.get(asm.wrist_mount)
    if not mount:
        raise ValueError("缺少兼容的腕部相机支架")
    driver = asm.camera_model or WRIST_CAMERAS[asm.wrist_mount][0]
    if driver not in mount.drivers:
        raise ValueError("相机型号与支架不匹配")
    return driver


def select_pair(asm, driver, mount):
    """Old clients can still specify either preset or camera alone."""
    if driver:
        if driver not in CAMERAS:
            raise ValueError("未知腕部相机")
        if not mount:
            mount = (
                asm.wrist_mount
                if asm.wrist_mount in MOUNTS and driver in MOUNTS[asm.wrist_mount].drivers
                else next(k for k, v in WRIST_CAMERAS.items() if v[0] == driver)
            )
    elif mount in MOUNTS:
        old = resolve_camera(asm)
        driver = old if old in MOUNTS[mount].drivers else WRIST_CAMERAS[mount][0]
    if (asm.wrist_mount, resolve_camera(asm)) != (mount, driver):
        asm.wrist_mass_kg = asm.mount_mass_kg = asm.camera_mass_kg = None
        asm.wrist_xyz_m = asm.wrist_rpy_rad = None
    asm.wrist_mount, asm.camera_model = mount, driver
    resolve_camera(asm)


def components(asm):
    driver = resolve_camera(asm)
    if not driver:
        return []
    key = asm.wrist_mount
    mount, part = MOUNTS[key], get_component(key)
    label, grams, dims = CAMERAS[driver]
    m, c = asm.mount_mass_kg or part.mass_kg, asm.camera_mass_kg or grams * 0.001
    if asm.wrist_mass_kg is not None:
        if asm.mount_mass_kg or asm.camera_mass_kg or asm.wrist_mass_kg < 0.002:
            raise ValueError("组合总重与分件实测重量不能同时指定，组合总重至少为 2 g")
        m = asm.wrist_mass_kg * (m / (m + c))
        c = asm.wrist_mass_kg - m
    scale = m / part.mass_kg
    bracket = replace(
        part,
        mass_kg=m,
        mount_xyz_m=asm.wrist_xyz_m or part.mount_xyz_m,
        mount_rpy_rad=asm.wrist_rpy_rad or part.mount_rpy_rad,
        diag_inertia=tuple(v * scale for v in part.diag_inertia),
        products=tuple(v * scale for v in part.products),
    )
    size = np.asarray(dims) * 0.001
    # +Z optical axis, +Y down. The camera sits against the inclined back plane.
    rot = Rotation.from_euler("x", mount.angle, degrees=True) * Rotation.from_euler("z", math.pi)
    xyz = np.asarray(mount.seat_mm) * 0.001 + rot.apply([0, 0, size[2] / 2])
    camera = ComponentSpec(
        "wrist_camera",
        "wrist_mount",
        label,
        "attach_" + key,
        mount_xyz_m=tuple(xyz),
        mount_rpy_rad=tuple(rot.as_euler("xyz")),
        mass_kg=c,
        box_size_m=tuple(size),
        rgba=(0.1, 0.12, 0.14, 1.0),
        diag_inertia=tuple(c / 12 * (size @ size - size**2)),
        extra_frames={
            f"cam_{channel}_optical": ((0.0, 0.0, size[2] / 2), (0.0, 0.0, 0.0))
            for channel in ("color", "depth")
        },
    )
    return [bracket, camera]


def composite(parts):
    poses = {"link6": (np.eye(3), np.zeros(3))}
    weighted = np.zeros(3)
    mass = 0.0
    inertia = np.zeros((3, 3))

    def shift(x):
        return x @ x * np.eye(3) - np.outer(x, x)

    for p in parts:
        if p.parent_link not in poses:
            continue  # e.g. moving fingers are accounted for in the full model
        parent, origin = poses[p.parent_link]
        r = parent @ Rotation.from_euler("xyz", p.mount_rpy_rad).as_matrix()
        t = origin + parent @ p.mount_xyz_m
        poses["attach_" + p.component_id] = r, t
        pos = t + r @ p.com_xyz_m
        mass += p.mass_kg
        weighted += p.mass_kg * pos
        xy, xz, yz = p.products
        tensor = np.diag(p.diag_inertia) + np.array([[0, xy, xz], [xy, 0, yz], [xz, yz, 0]])
        inertia += r @ tensor @ r.T + p.mass_kg * shift(pos)
    center = weighted / mass if mass else weighted
    return mass, tuple(center), (inertia - mass * shift(center)).tolist()


def summary(asm):
    parts = components(asm)
    if not parts:
        return None
    m, c = parts
    mass, com, tensor = composite(parts)
    return dict(
        mount=m.display_name,
        camera=c.display_name,
        mass_kg=mass,
        com_m=com,
        inertia_kg_m2=tensor,
        camera_mass_kg=c.mass_kg,
        mount_mass_kg=m.mass_kg,
        camera_source=asm.mass_sources[1],
        mount_source=asm.mass_sources[0],
        optical_source="机身前表面中心估算，需手眼标定",
        cad=MOUNTS[asm.wrist_mount].cad,
    )


def wrist_gaps_mm(path):
    """CAD-to-robot clearance, excluding the camera's own seat, at 0/25/50 mm jaw travel."""
    import coal
    import pinocchio as pin

    model = pin.buildModelFromUrdf(str(path))
    vis = pin.buildGeomFromUrdf(model, str(path), pin.GeometryType.VISUAL)
    data, gd = model.createData(), vis.createData()
    parts = list(vis.geometryObjects)
    prefixes = tuple("attach_" + k + "_" for k in (*MOUNTS, "wrist_camera"))
    if sum(p.name.startswith(prefixes) for p in parts) != 2:
        raise ValueError("相机或支架外形不完整，无法验证间隙")
    out = []
    for mm in [0, 25, 50]:
        q = np.zeros(model.nq)
        for joint in ("gripper_joint1", "gripper_joint2"):
            q[model.joints[model.getJointId(joint)].idx_q] = mm * 0.001
        pin.updateGeometryPlacements(model, data, vis, gd, q)
        nearest = {}
        for i, a in enumerate(parts):
            if not a.name.startswith(prefixes):
                continue
            for j, b in enumerate(parts):
                if not b.name.startswith(("link6_", "gripper_")):
                    continue
                key = "palm" if b.name.startswith(("link6_", "gripper_end_")) else "jaws"
                dist = coal.distance(
                    a.geometry,
                    coal.Transform3s(gd.oMg[i].rotation, gd.oMg[i].translation),
                    b.geometry,
                    coal.Transform3s(gd.oMg[j].rotation, gd.oMg[j].translation),
                    coal.DistanceRequest(),
                    coal.DistanceResult(),
                )
                nearest[key] = min(
                    nearest.get(key, (1e9, "")), (round(dist * 1000, 5), a.name + " / " + b.name)
                )
        if set(nearest) != {"palm", "jaws"}:
            raise ValueError("夹爪外形不完整，无法验证间隙")
        out.append(nearest)
    return out
