"""Rebuild the versioned, metre-based wrist assets with FreeCAD and the Hub Python."""

import hashlib
import json
import os
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1] / "packages/rebot_urdf_studio/src/rebot_urdf_studio/mounts"
STEP = """
import sys, json, FreeCAD, Part
s, = Part.read(sys.argv[1]).Solids
assert s.isValid()
v, f = s.tessellate(0.035)
print(json.dumps([list(map(list,v)),f,s.Volume,list(s.CenterOfMass),list(s.MatrixOfInertia.A)]))
"""


def main():
    for path in sorted((ROOT / "source").iterdir()):
        if path.suffix.lower() == ".step":
            out = subprocess.check_output(
                ["/usr/bin/python3", "-c", STEP, str(path)],
                env=dict(os.environ, PYTHONPATH="/usr/lib/freecad-python3/lib"),
            )
            v, f, volume, com, inertia = json.loads(out)
            mesh = trimesh.Trimesh(v, f)
            tensor = np.array(inertia).reshape(4, 4)[:3, :3] / volume
            name = path.stem
        else:
            with zipfile.ZipFile(path) as z:
                data = ET.fromstring(z.read("3D/3dmodel.model"))
            assert data.get("unit", "millimeter") == "millimeter"
            mesh = trimesh.Trimesh(
                [[float(e.get(k)) for k in "xyz"] for e in data.findall(".//{*}vertex")],
                [[int(e.get(k)) for k in ("v1", "v2", "v3")] for e in data.findall(".//{*}triangle")],
            )
            volume, com, tensor = mesh.volume, mesh.center_mass, mesh.moment_inertia / mesh.volume
            name = "Gemini305_case_v3"
        mesh.apply_scale(0.001)
        stl = ROOT / (name + ".stl")
        mesh.export(stl)
        mesh = trimesh.load(stl)
        mesh.convex_hull.export(ROOT / (name + "_hull.stl"))
        print(name, volume, com, mesh.is_volume, mesh.volume * 1e9)
        assert mesh.is_volume and abs(mesh.volume * 1e9 / volume - 1) < 0.005
        meta = dict(
            source=path.name,
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            stl_sha256=hashlib.sha256(stl.read_bytes()).hexdigest(),
            volume_cm3=volume / 1000,
            com_m=(np.array(com) * 0.001).tolist(),
            tensor_m2=(tensor * 1e-6).tolist(),
            bounds_m=mesh.bounds.tolist(),
        )
        stl.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
