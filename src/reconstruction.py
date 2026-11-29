"""Segmentation masks -> smooth, decimated triangle meshes in world space (mm).

World frame = the NIfTI affine's frame (RAS+). Meshes keep real millimetre scale.
"""
import re

import numpy as np
import trimesh
from nibabel.affines import apply_affine
from scipy import ndimage as ndi
from skimage import measure
from trimesh.visual import ColorVisuals

# (colour 0-255, alpha) per display layer; labels take colours by label value.
BRAIN_BASE_RGB = (228, 206, 200)          # soft pink-grey, shaded per vertex in 'detailed' mode
BRAIN_STYLE = (BRAIN_BASE_RGB, 0.22)
LABEL_PALETTE = [
    ((255, 215, 0), 0.30),     # label 1 (edema in MSD)
    ((30, 144, 255), 0.70),    # label 2 (non-enhancing)
    ((255, 0, 0), 0.55),       # label 3 (enhancing) - semi-transparent so the inner core stays visible
    ((160, 32, 240), 0.80),
]

# Brain surface quality presets. 'detailed' keeps gyri/sulci; 'smooth' is the light, headset-friendly shell.
BRAIN_DETAIL = {
    "smooth":   dict(smooth_mm=2.0, taubin_iters=15, faces=80_000),
    "detailed": dict(smooth_mm=0.8, taubin_iters=10, faces=180_000),
}


def largest_component(mask):
    lab, n = ndi.label(mask)
    if n <= 1:
        return np.asarray(mask, bool)
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    return lab == counts.argmax()


def brain_mask(image, threshold=0.0):
    """Outer brain mask for skull-stripped data (background == 0): largest blob, holes filled."""
    m = np.asarray(image) > threshold
    m = ndi.binary_closing(m, structure=ndi.generate_binary_structure(3, 1), iterations=2)
    m = largest_component(m)
    return ndi.binary_fill_holes(m)


def carve_sulci(outer, image, spacing, frac=0.45, max_depth_mm=14.0):
    """Re-open the sulci: remove dark (CSF-like) voxels within max_depth_mm of the outer surface.

    Works on sequences where CSF is dark (FLAIR, T1). Only a thin shell is carved, so ventricles
    and other deep dark regions stay filled (no internal tunnels). Falls back to `outer` if the
    threshold would remove an implausible amount of tissue (e.g. a sequence where CSF is bright).
    """
    vals = image[outer]
    vals = vals[vals > 0]
    if vals.size == 0:
        return outer
    thr = frac * float(np.median(vals))
    depth = ndi.distance_transform_edt(outer, sampling=spacing)
    tissue = outer & ~((image < thr) & (depth <= max_depth_mm))
    if tissue.sum() < 0.75 * outer.sum():
        return outer
    return ndi.binary_fill_holes(largest_component(tissue))


def mask_to_mesh(mask, spacing, affine, smooth_mm=1.0, taubin_iters=15,
                 max_faces=None, min_voxels=10, keep_largest=False):
    """Binary mask -> trimesh in world mm, or None if the region is empty/too small.

    1. Gaussian-smooth the mask (sigma given in mm, converted per axis) to remove stair-steps
    2. Marching Cubes at level 0.5
    3. Voxel index -> world coordinates via the affine (this applies spacing + orientation)
    4. Taubin smoothing, optional removal of floating fragments, then quadric decimation
    """
    mask = np.asarray(mask, bool)
    if mask.sum() < min_voxels:
        return None

    sigma = [smooth_mm / s for s in spacing]
    padded = np.pad(mask, 1).astype(np.float32)            # pad so surfaces close at the borders
    vol = ndi.gaussian_filter(padded, sigma) if smooth_mm > 0 else padded
    if vol.max() <= 0.5:                                    # smoothed away (tiny/thin region)
        return None

    verts, faces, _, _ = measure.marching_cubes(vol, level=0.5)
    verts = apply_affine(affine, verts - 1.0)               # undo the 1-voxel pad

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if mesh.volume < 0:     # make normals point outward whatever the affine's handedness
        mesh.invert()
    if keep_largest:
        parts = mesh.split(only_watertight=False)
        if len(parts) > 1:
            mesh = max(parts, key=lambda p: len(p.faces))
    if taubin_iters:
        trimesh.smoothing.filter_taubin(mesh, iterations=taubin_iters)
    if max_faces and len(mesh.faces) > max_faces:
        mesh = mesh.simplify_quadric_decimation(face_count=int(max_faces))
    return mesh


def sulcal_depth_mm(mesh, mask, spacing, affine, close_mm=8.0):
    """Depth of every mesh vertex below the 'filled' brain hull, in mm (0 = gyral crown).

    The hull is a morphological closing of the mask with radius close_mm (done with distance
    transforms, so it is fast), which bridges sulci up to ~2*close_mm wide. A vertex's depth is its
    distance to the hull boundary.
    """
    pad = int(np.ceil(close_mm / min(spacing))) + 2
    m = np.pad(np.asarray(mask, bool), pad)
    dilated = ndi.distance_transform_edt(~m, sampling=spacing) <= close_mm
    hull = (ndi.distance_transform_edt(dilated, sampling=spacing) > close_mm) | m
    field = ndi.distance_transform_edt(hull, sampling=spacing)
    vox = apply_affine(np.linalg.inv(affine), mesh.vertices) + pad
    return ndi.map_coordinates(field, vox.T, order=1, mode="nearest")


def sulcal_shading(mesh, mask, spacing, affine, base_rgb=BRAIN_BASE_RGB,
                   close_mm=8.0, full_depth_mm=5.0, dark=0.55):
    """Per-vertex RGBA: gyral crowns keep the base colour, sulci darken with depth (to `dark`).

    Depth is physical (mm), not normalised per mesh, so flat or stair-stepped areas stay evenly
    coloured instead of turning into speckle.
    """
    depth = sulcal_depth_mm(mesh, mask, spacing, affine, close_mm)
    t = np.clip(depth / full_depth_mm, 0.0, 1.0)
    t = t * t * (3 - 2 * t)                                  # smoothstep
    shade = 1.0 - (1.0 - dark) * t
    rgb = np.clip(np.asarray(base_rgb, float)[None, :] * shade[:, None], 0, 255).astype(np.uint8)
    return np.concatenate([rgb, np.full((len(rgb), 1), 255, np.uint8)], axis=1)


def _slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def build_meshes(case, label_faces=30_000, brain_detail="detailed", brain_faces=None):
    """Returns (meshes, styles): dicts keyed by 'brain' and 'tumor_<label>'.

    styles[name] = ((r, g, b), alpha). Empty labels are skipped.
    brain_detail: 'smooth' (fast, light) or 'detailed' (sulci + shading, ~180k triangles).
    """
    if brain_detail not in BRAIN_DETAIL:
        raise ValueError(f"brain_detail must be one of {list(BRAIN_DETAIL)}")
    cfg = BRAIN_DETAIL[brain_detail]
    meshes, styles = {}, {}

    src = case.surface_image if case.surface_image is not None else case.image
    outer = brain_mask(src)
    bmask = carve_sulci(outer, src, case.spacing) if brain_detail == "detailed" else outer
    brain = mask_to_mesh(bmask, case.spacing, case.affine, smooth_mm=cfg["smooth_mm"],
                         taubin_iters=cfg["taubin_iters"], max_faces=brain_faces or cfg["faces"],
                         keep_largest=True)
    if brain is not None:
        if brain_detail == "detailed":
            brain.visual = ColorVisuals(brain, vertex_colors=sulcal_shading(brain, bmask, case.spacing, case.affine))
        meshes["brain"], styles["brain"] = brain, BRAIN_STYLE

    for value, name in sorted(case.labels.items()):
        m = mask_to_mesh(case.mask == value, case.spacing, case.affine,
                         smooth_mm=1.0, max_faces=label_faces)
        if m is not None:
            key = f"tumor_{_slug(name)}"
            meshes[key] = m
            styles[key] = LABEL_PALETTE[(value - 1) % len(LABEL_PALETTE)]   # colour follows the label value
    return meshes, styles
