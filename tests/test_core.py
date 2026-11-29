import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.loader import load_case
from src.measurements import measure_labels, measure_region


def test_sphere_anisotropic_spacing():
    """Sphere of radius 20 mm on a 0.5 x 0.5 x 2.0 mm grid."""
    spacing = (0.5, 0.5, 2.0)
    shape = (120, 120, 30)
    affine = np.diag([*spacing, 1.0])
    center_mm, r = np.array([30.0, 30.0, 30.0]), 20.0

    ii, jj, kk = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    pts = np.stack([ii, jj, kk], -1) * np.array(spacing)
    mask = np.linalg.norm(pts - center_mm, axis=-1) <= r

    m = measure_region(mask, spacing, affine)
    assert m["volume_mm3"] == pytest.approx(4 / 3 * np.pi * r**3, rel=0.03)
    assert np.allclose(m["centroid_world_mm"], center_mm, atol=0.5)
    assert np.allclose(m["extent_mm"], [40, 40, 40], atol=3.0)
    assert m["max_diameter_mm"] == pytest.approx(40.0, abs=3.0)


def test_empty_region_returns_none():
    assert measure_region(np.zeros((4, 4, 4), bool), (1, 1, 1), np.eye(4)) is None


def test_measure_labels_keys():
    mask = np.zeros((10, 10, 10), np.uint8)
    mask[2:5, 2:5, 2:5] = 1
    mask[6:8, 6:8, 6:8] = 3
    out = measure_labels(mask, {1: "edema", 2: "non-enhancing tumor", 3: "enhancing tumour"},
                         (1, 1, 1), np.eye(4))
    assert out["whole_tumor"]["voxel_count"] == 27 + 8
    assert out["edema"]["voxel_count"] == 27
    assert out["non-enhancing tumor"] is None


def _fake_dataset(root, mask_affine=None):
    (root / "imagesTr").mkdir(parents=True)
    (root / "labelsTr").mkdir()
    (root / "dataset.json").write_text(json.dumps({
        "modality": {"0": "FLAIR", "1": "T1w", "2": "t1gd", "3": "T2w"},
        "labels": {"0": "background", "1": "edema", "2": "non-enhancing tumor", "3": "enhancing tumour"},
    }))
    img = np.random.rand(8, 8, 4, 4).astype(np.float32)
    msk = np.zeros((8, 8, 4), np.uint8)
    msk[2:4, 2:4, 1:3] = 2
    nib.save(nib.Nifti1Image(img, np.eye(4)), root / "imagesTr" / "BRATS_001.nii.gz")
    nib.save(nib.Nifti1Image(msk, np.eye(4) if mask_affine is None else mask_affine),
             root / "labelsTr" / "BRATS_001.nii.gz")


def test_loader_ok(tmp_path):
    _fake_dataset(tmp_path)
    case = load_case(tmp_path, "BRATS_001", "t1gd")
    assert case.image.shape == case.mask.shape == (8, 8, 4)
    assert case.orientation == ("R", "A", "S")
    assert case.labels[2] == "non-enhancing tumor"


def test_loader_rejects_misaligned_affine(tmp_path):
    bad = np.eye(4)
    bad[0, 3] = 5.0
    _fake_dataset(tmp_path, mask_affine=bad)
    with pytest.raises(ValueError, match="affines differ"):
        load_case(tmp_path)


def test_loader_rejects_unknown_modality(tmp_path):
    _fake_dataset(tmp_path)
    with pytest.raises(ValueError, match="Unknown modality"):
        load_case(tmp_path, modality="DWI")
