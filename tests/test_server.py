import io
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server
from src.loader import load_from_files

client = TestClient(server.app)


def _nifti_bytes(arr, tmp_path, name, affine=None):
    path = tmp_path / name
    nib.save(nib.Nifti1Image(arr, np.eye(4) if affine is None else affine), path)
    return path


def _volumes():
    X, Y, Z = np.mgrid[:60, :60, :40]
    brain = ((X - 30) ** 2 / 24**2 + (Y - 30) ** 2 / 26**2 + (Z - 20) ** 2 / 16**2) <= 1
    img = np.stack([brain * (0.5 + np.random.rand(60, 60, 40)) for _ in range(4)], -1).astype("f4")
    mask = np.zeros((60, 60, 40), "u1")
    d2 = (X - 36) ** 2 + (Y - 32) ** 2 + (Z - 20) ** 2
    mask[d2 <= 49] = 1
    mask[d2 <= 16] = 3
    return img, mask


def _post(img_path, mask_path=None, **form):
    files = {"image": (img_path.name, open(img_path, "rb"))}
    if mask_path:
        files["mask"] = (mask_path.name, open(mask_path, "rb"))
    return client.post("/api/reconstruct", files=files, data=form)


def test_full_reconstruction(tmp_path):
    img, mask = _volumes()
    r = _post(_nifti_bytes(img, tmp_path, "BRATS_007.nii.gz"),
              _nifti_bytes(mask, tmp_path, "BRATS_007_mask.nii.gz"), modality="t1gd")
    assert r.status_code == 200, r.text
    data = r.json()
    info = data["info"]
    assert info["case_id"] == "BRATS_007"
    assert info["display_modality"] == "t1gd"
    assert set(info["styles"]) == {"brain", "tumor_edema", "tumor_enhancing_tumour"}
    assert info["measurements"]["whole_tumor"]["voxel_count"] == int((mask > 0).sum())
    assert any("identity" in n for n in info["notes"])

    glb = client.get(data["scene_url"])
    assert glb.status_code == 200
    scene = trimesh.load(io.BytesIO(glb.content), file_type="glb")
    assert set(scene.geometry) == set(info["styles"])


def test_image_only_upload(tmp_path):
    img, _ = _volumes()
    r = _post(_nifti_bytes(img[..., 0], tmp_path, "single.nii"))      # plain 3D, no mask
    assert r.status_code == 200, r.text
    info = r.json()["info"]
    assert list(info["styles"]) == ["brain"]
    assert info["measurements"]["whole_tumor"] is None
    assert any("No mask" in n for n in info["notes"])


def test_rejects_wrong_extension(tmp_path):
    p = tmp_path / "scan.png"
    p.write_bytes(b"not nifti")
    assert _post(p).status_code == 400


def test_rejects_corrupt_nifti(tmp_path):
    p = tmp_path / "bad.nii.gz"
    p.write_bytes(b"garbage")
    assert _post(p).status_code in (422, 500)


def test_rejects_misaligned_mask(tmp_path):
    img, mask = _volumes()
    bad = np.eye(4)
    bad[0, 3] = 7
    r = _post(_nifti_bytes(img, tmp_path, "a.nii.gz"), _nifti_bytes(mask, tmp_path, "m.nii.gz", bad))
    assert r.status_code == 422 and "affines differ" in r.json()["detail"]


def test_rejects_bad_modality(tmp_path):
    img, _ = _volumes()
    r = _post(_nifti_bytes(img, tmp_path, "a.nii.gz"), modality="DWI")
    assert r.status_code == 422 and "Unknown modality" in r.json()["detail"]


def test_unknown_job_404():
    assert client.get("/api/jobs/doesnotexist/scene.glb").status_code == 404
    assert client.get("/api/jobs/../../etc/passwd").status_code in (404, 422)


def test_loader_modality_by_index_and_label_names(tmp_path):
    img, mask = _volumes()
    c = load_from_files(_nifti_bytes(img, tmp_path, "a.nii.gz"), _nifti_bytes(mask, tmp_path, "m.nii.gz"),
                        modality="2", labels={"3": "core"})
    assert c.modality == "t1gd"
    assert c.labels == {1: "edema", 3: "core"}


def test_brain_detail_option(tmp_path):
    img, mask = _volumes()
    a, m = _nifti_bytes(img, tmp_path, "a.nii.gz"), _nifti_bytes(mask, tmp_path, "m.nii.gz")
    r = _post(a, m, brain_detail="smooth")
    assert r.status_code == 200 and r.json()["info"]["brain_detail"] == "smooth"
    r = _post(a, m)                                    # default
    assert r.status_code == 200 and r.json()["info"]["brain_detail"] == "detailed"
    assert _post(a, m, brain_detail="ultra").status_code == 400
