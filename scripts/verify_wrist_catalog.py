"""Offline release checks. Generates 21 assemblies + 3 without a wrist camera."""

import json
from dataclasses import asdict

import mujoco
from rebot_contracts import get_hub_root, load_profile
from rebot_contracts.workspace import RightWall
from rebot_gateway.urdf_meshes import extract_urdf_mesh_manifest
from rebot_urdf_studio import build_and_sync_profile, list_components, wrist


def verify(ee, mount, driver):
    profile = load_profile(get_hub_root() / "configs/profiles/b601_rs_workstation.yaml")
    from rebot_contracts import AssemblySpec
    asm = profile.assembly = AssemblySpec()
    asm.end_effector = ee
    wrist.select_pair(asm, driver, mount)
    r = build_and_sync_profile(profile, save_snapshot=False)
    manifest, files = extract_urdf_mesh_manifest(profile)
    assert manifest["assembly_hash"] == r.assembled.assembly_hash
    wall = RightWall.from_robot(profile.primary_robot())
    assert wall.asset_pair_ok
    if driver:
        assert "attach_wrist_camera" in wall.names and "attach_" + mount in wall.names
        assert manifest["links"]["attach_" + mount][0]["mesh_id"] in files
        assert manifest["links"]["attach_wrist_camera"][0]["box_size_m"]
    m = wall.m
    d = mujoco.MjData(m)
    for gap in [0, 0.025, 0.05]:
        d.qpos[6:] = gap
        mujoco.mj_forward(m, d)
        assert not d.ncon, [(m.geom(c.geom1).name, m.geom(c.geom2).name) for c in d.contact]
    clearance = wrist.wrist_gaps_mm(r.assembled.urdf_path) if driver else []
    print(ee, mount, driver, [min(x[0] for x in a.values()) for a in clearance], flush=True)
    return dict(
        end_effector=ee,
        mount=mount,
        camera=driver,
        hash=r.assembled.assembly_hash,
        directory=str(r.assembled.output_dir),
        parity=asdict(r.parity),
        wrist=wrist.summary(asm),
        gaps_mm=clearance,
    )


if __name__ == "__main__":
    combinations = [(k, d) for k, v in wrist.MOUNTS.items() for d in v.drivers] + [("none", None)]
    rows = [verify(ee.component_id, k, d) for ee in list_components("end_effector") for k, d in combinations]
    assert len(set(r["hash"] for r in rows)) == 24
    report = get_hub_root() / "docs/wrist_catalog.json"
    report.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    assert all(v[0] > 0 for r in rows for a in r["gaps_mm"] for v in a.values())
