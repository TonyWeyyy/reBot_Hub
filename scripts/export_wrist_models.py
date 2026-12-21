"""Export portable assembled models with relative mesh paths and verify each copy."""

import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import pinocchio as pin

from rebot_urdf_studio import verify_urdf_mjcf_parity


def export():
    root = Path(__file__).resolve().parents[1]
    catalog = json.loads((root / "docs/wrist_catalog.json").read_text())
    with TemporaryDirectory() as temp:
        dest = Path(temp)
        meshes = dest / "meshes"
        meshes.mkdir()

        @lru_cache(None)
        def copy_mesh(path):
            name = hashlib.sha256(path.read_bytes()).hexdigest()[:12] + "_" + path.name
            shutil.copyfile(path, meshes / name)
            return name

        for row in catalog:
            src = Path(row["directory"])
            row["directory"] = row["hash"]
            target = dest / row["hash"]
            target.mkdir()
            meta = json.loads((src / "threejs_manifest.json").read_text())
            meta["urdf_path"] = "robot_assembled.urdf"
            urdf = ET.parse(src / meta["urdf_path"])
            for mesh in urdf.iter("mesh"):
                mesh.set("filename", "../meshes/" + copy_mesh(Path(mesh.get("filename"))))
            meta["mesh_files"] = sorted({m.get("filename") for m in urdf.iter("mesh")})
            urdf.write(target / meta["urdf_path"], encoding="utf-8", xml_declaration=True)
            xml = ET.parse(src / "model.xml")
            compiler = xml.find("compiler")
            base = src / compiler.get("meshdir", "")
            compiler.set("meshdir", "../meshes")
            for mesh in xml.findall("asset/mesh[@file]"):
                mesh.set("file", copy_mesh(base / mesh.get("file")))
            xml.write(target / "model.xml", encoding="utf-8")
            (target / "threejs_manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
            assert verify_urdf_mjcf_parity(target / meta["urdf_path"], target / "model.xml").passed
            path = str(target / meta["urdf_path"])
            model = pin.buildModelFromUrdf(path)
            for kind in (pin.GeometryType.VISUAL, pin.GeometryType.COLLISION):
                geom = pin.buildGeomFromUrdf(model, path, kind, package_dirs=[str(target)])
                assert geom.ngeoms > 0
        (dest / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2))
        (dest / "README.txt").write_text(
            "B601-RS · Offline reference only. Calibration and physical fit require verification.\n"
            "Extract all folders together. catalog.json maps each assembly to its model folder.\n"
            "Pinocchio buildGeomFromUrdf requires package_dirs=[str(Path(urdf_path).parent)].\n"
            + "\n".join(f"{r['hash']}   {r['end_effector']}   {r['camera']}   {r['mount']}" for r in catalog)
        )
        shutil.copytree(root / "apps/web/public/wrist", dest / "previews")
        shutil.make_archive(str(root / "docs/B601-RS-wrist-models"), "zip", temp)


if __name__ == "__main__":
    export()
