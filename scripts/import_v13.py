"""Rebuild the four metric, slider-local meshes with FreeCAD's Python interpreter."""
import sys
from pathlib import Path
import FreeCAD
import Part
import MeshPart

source = Path(sys.argv[1])
out = Path(__file__).resolve().parents[1] / "packages/rebot_urdf_studio/src/rebot_urdf_studio/v13"
out.mkdir(exist_ok=True)
assembly = Part.read(str(source / "V13_Assembly_Reference.step"))
assert assembly.isValid() and len(assembly.Solids) == 4
for i, name in enumerate(("body", "tip", "retainer", "cap"), 1):
    # Print STEP files are reoriented. Use them to identify the corresponding solid by volume.
    printed = Part.read(str(next(source.glob(f"V13_{i:02}_*.step"))))
    solid, = [s for s in assembly.Solids if abs(s.Volume - printed.Volume) < 0.01]
    mesh = MeshPart.meshFromShape(Shape=solid, LinearDeflection=0.05, AngularDeflection=0.18)
    mesh.transform(FreeCAD.Matrix(0.001,0,0,0, 0,0.001,0,0, 0,0,0.001,0, 0,0,0,1))
    mesh.write(str(out / f"v13_{name}.stl"))
    print(name, mesh.BoundBox)
