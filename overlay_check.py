import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from src.loader import load_case

root = sys.argv[1] if len(sys.argv) > 1 else "MSD/Task01_BrainTumour"
case_id = sys.argv[2] if len(sys.argv) > 2 else "BRATS_001"
modality = sys.argv[3] if len(sys.argv) > 3 else "FLAIR"

c = load_case(root, case_id, modality)
cx, cy, cz = (int(round(v)) for v in np.argwhere(c.mask > 0).mean(axis=0))
sx, sy, sz = c.spacing

# labels 0..3 -> transparent, edema, non-enhancing, enhancing
cmap = ListedColormap(["none", "gold", "dodgerblue", "red"])

# (title, image slice, mask slice, aspect, xlabel, ylabel); arrays are RAS-indexed (x, y, z)
views = [
    (f"Axial  z={cz}", c.image[:, :, cz], c.mask[:, :, cz], sy / sx, "x (Right →)", "y (Anterior →)"),
    (f"Coronal  y={cy}", c.image[:, cy, :], c.mask[:, cy, :], sz / sx, "x (Right →)", "z (Superior →)"),
    (f"Sagittal  x={cx}", c.image[cx, :, :], c.mask[cx, :, :], sz / sy, "y (Anterior →)", "z (Superior →)"),
]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, (title, img, msk, aspect, xl, yl) in zip(axes, views):
    ax.imshow(img.T, cmap="gray", origin="lower", aspect=aspect)
    ax.imshow(msk.T, cmap=cmap, vmin=0, vmax=3, alpha=0.55, origin="lower",
              aspect=aspect, interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
fig.suptitle(f"{c.case_id} | {c.modality} | gold=edema, blue=non-enhancing, red=enhancing")
plt.tight_layout()

plt.show()
