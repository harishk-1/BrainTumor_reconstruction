"""NEXERA 3D: load case -> measure -> meshes -> export GLB/JSON -> desktop viewer.

Usage:
    python app.py                       # build, export to ./output, open viewer
    python app.py --no-view             # build + export only
    python app.py --case BRATS_002 --modality t1gd
"""
import argparse
import time

from src.export import export_all
from src.loader import load_case
from src.measurements import measure_labels
from src.reconstruction import build_meshes

p = argparse.ArgumentParser()
p.add_argument("--root", default="MSD/Task01_BrainTumour")
p.add_argument("--case", default="BRATS_001")
p.add_argument("--modality", default="FLAIR")
p.add_argument("--out", default="output")
p.add_argument("--no-view", action="store_true")
p.add_argument("--screenshot", default=None, help="save a PNG and exit (offscreen)")
a = p.parse_args()

t = time.time()
case = load_case(a.root, a.case, a.modality)
meas = measure_labels(case.mask, case.labels, case.spacing, case.affine)
print(f"loaded + measured ({time.time() - t:.1f}s) | whole tumor {meas['whole_tumor']['volume_cm3']:.2f} cm3")

meshes, styles = build_meshes(case)
for name, m in meshes.items():
    print(f"  {name}: {len(m.faces):,} triangles, watertight={m.is_watertight}, "
          f"volume={m.volume / 1000:.2f} cm3")
print(f"meshes built ({time.time() - t:.1f}s)")

out = export_all(meshes, styles, meas, case, a.out)
print(f"exported to {out.resolve()}")

if not a.no_view:
    from src.visualization import show
    show(meshes, styles, meas, case, off_screen=bool(a.screenshot), screenshot=a.screenshot)
