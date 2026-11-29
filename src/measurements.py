"""Geometric measurements computed from a segmentation mask (never estimated visually).

World coordinates follow the NIfTI affine (nibabel convention: RAS+, millimetres).
"""
import numpy as np
from nibabel.affines import apply_affine
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist


def measure_region(region, spacing, affine):
    """region: boolean 3D array. Returns a dict of measurements, or None if empty."""
    region = np.asarray(region, dtype=bool)
    idx = np.argwhere(region)
    if idx.size == 0:
        return None

    spacing = np.asarray(spacing, dtype=float)
    count = int(idx.shape[0])
    vol_mm3 = count * float(np.prod(spacing))

    vmin, vmax = idx.min(axis=0), idx.max(axis=0)
    # Axis-aligned extent along the voxel axes (depends on scan orientation;
    # a geometric extent, not a clinical dimension).
    extent_mm = (vmax - vmin + 1) * spacing

    centroid_vox = idx.mean(axis=0)
    centroid_world = apply_affine(affine, centroid_vox)

    return {
        "voxel_count": count,
        "volume_mm3": vol_mm3,
        "volume_cm3": vol_mm3 / 1000.0,
        "bbox_voxel_min": vmin.tolist(),
        "bbox_voxel_max": vmax.tolist(),
        "extent_mm": extent_mm.tolist(),
        "centroid_voxel": centroid_vox.tolist(),
        "centroid_world_mm": centroid_world.tolist(),   # RAS+ frame
        "max_diameter_mm": _max_diameter_mm(idx, affine),
    }


def _max_diameter_mm(idx, affine):
    """Largest point-to-point distance (voxel centres, mm) via convex hull vertices."""
    pts = apply_affine(affine, idx)
    if len(pts) < 4:
        return float(pdist(pts).max()) if len(pts) > 1 else 0.0
    try:
        pts = pts[ConvexHull(pts).vertices]
    except Exception:           # degenerate (flat/collinear) region
        pass
    return float(pdist(pts).max())


def measure_labels(mask, labels, spacing, affine):
    """Whole tumor (any label > 0) plus each label separately.

    labels: {int: name}, taken from dataset.json.
    """
    out = {"whole_tumor": measure_region(mask > 0, spacing, affine)}
    for value, name in labels.items():
        out[name] = measure_region(mask == value, spacing, affine)
    return out
