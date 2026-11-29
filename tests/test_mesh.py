import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.export import RAS_TO_GLTF, export_all, to_gltf_frame
from src.reconstruction import brain_mask, mask_to_mesh

SPACING = (0.5, 0.5, 2.0)
R = 20.0
CENTER = np.array([30.0, 30.0, 30.0])


def _sphere(shape=(120, 120, 30)):
    ii, jj, kk = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    pts = np.stack([ii, jj, kk], -1) * np.array(SPACING)
    return np.linalg.norm(pts - CENTER, axis=-1) <= R


def test_sphere_mesh_is_round_and_in_mm():
    mesh = mask_to_mesh(_sphere(), SPACING, np.diag([*SPACING, 1.0]))
    assert mesh.is_watertight
    assert mesh.volume == pytest.approx(4 / 3 * np.pi * R**3, rel=0.04)
    assert np.allclose(mesh.bounds.mean(axis=0), CENTER, atol=1.0)
    assert np.allclose(mesh.extents, [40, 40, 40], atol=3.0)      # round in mm despite 4x anisotropy


def test_mirrored_affine_keeps_positive_volume():
    aff = np.diag([-SPACING[0], SPACING[1], SPACING[2], 1.0])
    aff[0, 3] = 100.0
    mesh = mask_to_mesh(_sphere(), SPACING, aff)
    assert mesh.volume > 0
    assert mesh.volume == pytest.approx(4 / 3 * np.pi * R**3, rel=0.04)


def test_tiny_region_returns_none():
    m = np.zeros((10, 10, 10), bool)
    m[5, 5, 5] = True
    assert mask_to_mesh(m, (1, 1, 1), np.eye(4)) is None


def test_decimation_respects_budget():
    mesh = mask_to_mesh(_sphere(), SPACING, np.diag([*SPACING, 1.0]), max_faces=2000)
    assert len(mesh.faces) <= 2100
    assert mesh.volume == pytest.approx(4 / 3 * np.pi * R**3, rel=0.05)


def test_brain_mask_keeps_largest_component_and_fills_holes():
    img = np.zeros((40, 40, 40), np.float32)
    img[8:32, 8:32, 8:32] = 1.0
    img[18:22, 18:22, 18:22] = 0.0          # internal hole
    img[1:3, 1:3, 1:3] = 1.0                # stray island
    m = brain_mask(img)
    assert m[20, 20, 20] and not m[2, 2, 2]


def test_gltf_frame_is_rotation_not_mirror():
    assert np.linalg.det(RAS_TO_GLTF) == pytest.approx(1.0)
    mesh = mask_to_mesh(_sphere(), SPACING, np.diag([*SPACING, 1.0]))
    g = to_gltf_frame(mesh, CENTER)
    assert g.volume > 0
    assert g.volume == pytest.approx(mesh.volume * 1e-9, rel=1e-6)   # mm^3 -> m^3
    assert np.allclose(g.extents, 0.040, atol=0.003)


def test_anterior_maps_to_plus_z_and_superior_to_plus_y():
    ras = np.array([[0.0, 10.0, 0.0], [0.0, 0.0, 10.0], [10.0, 0.0, 0.0]])  # A, S, R
    out = ras @ RAS_TO_GLTF.T
    assert np.allclose(out[0], [0, 0, 10])      # anterior -> +Z (toward viewer)
    assert np.allclose(out[1], [0, 10, 0])      # superior -> +Y (up)
    assert np.allclose(out[2], [-10, 0, 0])     # right -> -X


class _Case:
    case_id, modality, labels = "T", "FLAIR", {1: "edema"}


def test_export_roundtrip(tmp_path):
    aff = np.diag([*SPACING, 1.0])
    brain = mask_to_mesh(_sphere(), SPACING, aff, max_faces=3000)
    tumor = trimesh.creation.icosphere(radius=5).copy()
    tumor.apply_translation(CENTER)
    export_all({"brain": brain, "tumor_edema": tumor},
               {"brain": ((200, 200, 205), 0.15), "tumor_edema": ((255, 215, 0), 0.3)},
               {"whole_tumor": {"volume_cm3": np.float64(1.0)}}, _Case, tmp_path)
    for f in ["brain.glb", "tumor_edema.glb", "scene.glb", "measurements.json"]:
        assert (tmp_path / f).exists()
    scene = trimesh.load(tmp_path / "scene.glb")
    assert set(scene.geometry) == {"brain", "tumor_edema"}
    assert np.allclose(scene.bounds.mean(axis=0), 0.0, atol=0.003)    # centred at brain origin, metres
