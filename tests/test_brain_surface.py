import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.export import export_all
from src.loader import Case
from src.reconstruction import brain_mask, build_meshes, carve_sulci, mask_to_mesh

SHAPE = (100, 100, 80)
X, Y, Z = np.mgrid[:100, :100, :80]
R2 = (X - 50) ** 2 / 40**2 + (Y - 50) ** 2 / 40**2 + (Z - 40) ** 2 / 32**2     # normalised radius^2
BRAIN = R2 <= 1.0
GROOVE = (np.abs(X - 50) <= 1) & (Y > 50) & (R2 >= 0.5625) & BRAIN            # 3 voxels wide, ~10 mm deep


def _case(image):
    return Case(case_id="phantom", modality="FLAIR", image=image, mask=np.zeros(SHAPE, np.uint8),
                affine=np.eye(4), spacing=(1.0, 1.0, 1.0), orientation=("R", "A", "S"),
                labels={}, has_mask=False)


def _grooved_image():
    img = np.where(BRAIN, 1.0, 0.0).astype(np.float32)
    img[GROOVE] = 0.05                      # dark CSF-like sulcus, still > 0 so the outer mask contains it
    return img


@pytest.fixture(scope="module")
def meshes():
    case = _case(_grooved_image())
    smooth, _ = build_meshes(case, brain_detail="smooth")
    detailed, _ = build_meshes(case, brain_detail="detailed")
    plain, _ = build_meshes(_case(np.where(BRAIN, 1.0, 0.0).astype(np.float32)), brain_detail="detailed")
    return smooth["brain"], detailed["brain"], plain["brain"]


def test_detailed_surface_keeps_sulci(meshes):
    _, detailed, plain = meshes          # same settings, only difference: the grooves in the image
    assert plain.volume - detailed.volume > 0.7 * GROOVE.sum()      # groove volume removed
    assert detailed.area > plain.area * 1.04                        # slit walls add surface = folds present
    assert detailed.is_watertight and detailed.body_count == 1


def test_detailed_has_shading_darker_in_sulcus(meshes):
    smooth, detailed, _ = meshes
    assert smooth.visual.kind != "vertex"                           # smooth mode stays uniform
    assert detailed.visual.kind == "vertex"
    lum = detailed.visual.vertex_colors[:, :3].astype(float).mean(axis=1)
    v = detailed.vertices
    in_groove = (np.abs(v[:, 0] - 50) <= 2) & (v[:, 1] > 50)
    far = np.abs(v[:, 0] - 50) > 12
    assert in_groove.sum() > 20
    print('groove', lum[in_groove].mean(), 'far', lum[far].mean(), 'far std', lum[far].std())
    assert lum[in_groove].mean() < lum[far].mean() - 10
    assert lum[far].std() < 12                                      # flat areas stay clean (no speckle)


def test_carve_falls_back_when_threshold_removes_too_much():
    # 59% bright core, 41% dark shell thinner than the carve depth -> carving would remove >25% of tissue
    img = np.where(R2 <= 0.84**2, 1.0, 0.05).astype(np.float32) * BRAIN
    outer = brain_mask(img)
    out = carve_sulci(outer, img, (1, 1, 1))
    assert np.array_equal(out, outer)


def test_carve_keeps_deep_dark_regions_filled():
    img = np.where(BRAIN, 1.0, 0.0).astype(np.float32)
    img[(np.abs(X - 50) <= 4) & (np.abs(Y - 50) <= 4) & (np.abs(Z - 40) <= 4)] = 0.05   # deep 'ventricle'
    outer = brain_mask(img)
    out = carve_sulci(outer, img, (1, 1, 1))
    assert out[50, 50, 40]                       # still filled: no internal cavity / tunnel


def test_keep_largest_removes_floaters():
    m = np.zeros((60, 60, 60), bool)
    m[10:40, 10:40, 10:40] = True
    m[50:54, 50:54, 50:54] = True                 # small separate blob
    aff = np.eye(4)
    assert mask_to_mesh(m, (1, 1, 1), aff, keep_largest=False).body_count == 2
    assert mask_to_mesh(m, (1, 1, 1), aff, keep_largest=True).body_count == 1


class _Case:
    case_id, modality, labels = "T", "FLAIR", {1: "edema"}


def test_glb_has_normals_and_brain_vertex_colors(meshes, tmp_path):
    _, detailed, _ = meshes
    tumor = trimesh.creation.icosphere(radius=6)
    tumor.apply_translation([55, 55, 40])
    export_all({"brain": detailed, "tumor_edema": tumor},
               {"brain": ((228, 206, 200), 0.22), "tumor_edema": ((255, 215, 0), 0.3)},
               {"whole_tumor": None}, _Case, tmp_path)
    blob = (tmp_path / "scene.glb").read_bytes()
    n = struct.unpack("<I", blob[12:16])[0]
    j = json.loads(blob[20:20 + n])
    attrs = {m["name"]: set(m["primitives"][0]["attributes"]) for m in j["meshes"]}
    assert all("NORMAL" in a for a in attrs.values())      # smooth shading in the viewer
    assert "COLOR_0" in attrs["brain"] and "COLOR_0" not in attrs["tumor_edema"]
