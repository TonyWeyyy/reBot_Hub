"""Orthographic engineering previews from the actual URDF visual geometry (offline)."""

import json
from pathlib import Path

import numpy as np
import open3d as o3d
import pinocchio as pin
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "apps/web/public/wrist"
OUT.mkdir(exist_ok=True)
W, H = 1200, 900


def unit(v):
    return np.array(v) / np.linalg.norm(v)


def render(row):
    path = row["directory"] + "/robot_assembled.urdf"
    model = pin.buildModelFromUrdf(path)
    vis = pin.buildGeomFromUrdf(model, path, pin.GeometryType.VISUAL)
    data, gd = model.createData(), vis.createData()
    q = np.zeros(model.nq)
    q[-2:] = 0.013
    pin.framesForwardKinematics(model, data, q)
    pin.updateGeometryPlacements(model, data, vis, gd, q)
    base = data.oMf[model.getFrameId("link6")].inverse()
    scene = o3d.t.geometry.RaycastingScene()
    palette = []
    # Exclude optional attachments such as the generic tactile pad placeholder.
    preview_parts = ("link6_", "gripper_", f"attach_{row['mount']}_", "attach_wrist_camera_")
    for i, part in enumerate(vis.geometryObjects):
        if not part.name.startswith(preview_parts):
            continue
        transform = (base * gd.oMg[i]).homogeneous
        if part.meshPath == "BOX":
            mesh = trimesh.creation.box(extents=part.geometry.halfSide * 2)
        else:
            mesh = trimesh.load(part.meshPath)
            mesh.vertices *= part.meshScale
        mesh.apply_transform(transform)
        scene.add_triangles(
            o3d.core.Tensor(np.asarray(mesh.vertices, "float32")),
            o3d.core.Tensor(np.asarray(mesh.faces, "uint32")),
        )
        name = Path(part.meshPath).stem
        color = [76, 85, 96]
        if "cnc" in name:
            color = [191, 199, 206]
        if "green" in name or "cap" in name:
            color = [178, 199, 55]
        if name == "v13_tip":
            color = [42, 46, 51]
        if part.name.startswith("attach_"):
            color = [42, 57, 75] if "camera" in part.name else [38, 142, 205]
        palette.append(color)
    view = unit([0.35, -0.92, 0.56])
    horizontal = unit(np.cross(view, [1, 0, 0]))
    up = np.cross(horizontal, view)
    y, x = np.mgrid[:H, :W]
    span = 0.282 if row["mount"] in ("d435i_mount", "d405_mount_30deg") else 0.258
    center = 0.057 if span > 0.26 else 0.04
    origins = (
        [center, 0, 0.091]
        + view * 0.38
        + (span / W) * ((x - W / 2)[..., None] * horizontal - (y - H / 2)[..., None] * up)
    )

    def rays(start, direction):
        return o3d.core.Tensor(
            np.concatenate([start, np.broadcast_to(direction, start.shape)], axis=-1).astype("float32")
        )

    hit = scene.cast_rays(rays(origins, -view), nthreads=4)
    mask = hit["t_hit"].isfinite().numpy()
    normal = hit["primitive_normals"].numpy()[mask]
    normal[(normal @ view) < 0] *= -1
    pos = origins[mask] - hit["t_hit"].numpy()[mask, None] * view
    light = unit([1, -0.6, 0.05])
    shadow = scene.test_occlusions(rays(pos + normal * 0.00002, light), nthreads=4).numpy()
    shade = 0.60 + 0.15 * (normal @ view) + 0.48 * np.maximum(0, normal @ light) * (1 - 0.76 * shadow)
    rgb = np.full((H, W, 3), 245, dtype="uint8")
    rgb[mask] = np.clip(np.array(palette)[hit["geometry_ids"].numpy()[mask]] * shade[:, None], 0, 255)
    # Keep the original V13 filenames linked from the hardware documentation.
    prefix = "" if row["end_effector"] == "tactile_gripper_v13" else row["end_effector"] + "-"
    filename = f"{prefix}{row['mount']}-{row['camera'] or 'none'}.png"
    Image.fromarray(rgb).resize((800, 600), Image.Resampling.LANCZOS).save(OUT / filename)


if __name__ == "__main__":
    for row in json.loads((ROOT / "docs/wrist_catalog.json").read_text()):
        render(row)
