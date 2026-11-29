import io
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server
from src.export import export_all, make_ar_glb
from test_server import _nifti_bytes, _post, _volumes, client

REMOTE = {"x-forwarded-for": "203.0.113.9"}          # what a tunnel (cloudflared / ngrok) adds


def _glb_json(blob):
    n = struct.unpack("<I", blob[12:16])[0]
    return json.loads(blob[20:20 + n])


@pytest.fixture()
def job(tmp_path):
    img, mask = _volumes()
    r = _post(_nifti_bytes(img, tmp_path, "PATIENT_Jane_Doe_007.nii.gz"),
              _nifti_bytes(mask, tmp_path, "m.nii.gz"))
    assert r.status_code == 200, r.text
    return r.json()["job_id"]


@pytest.fixture()
def share(job):
    r = client.post(f"/api/jobs/{job}/share", data={"ttl_hours": "2"})
    assert r.status_code == 200, r.text
    return r.json()


def test_share_flow_and_no_identifier_leak(share):
    token = share["token"]
    assert len(token) >= 20 and share["path"] == f"/s/{token}"

    page = client.get(f"/s/{token}")
    assert page.status_code == 200 and "<model-viewer" in page.text and "noindex" in page.text
    assert page.headers["cache-control"] == "no-store"

    info = client.get(f"/s/{token}/info.json")
    assert info.status_code == 200
    body = json.dumps(info.json()) + page.text
    assert "Jane" not in body and "PATIENT" not in body and "case_id" not in body      # file name never published
    assert "whole_tumor" in info.json()["measurements"]

    glb = client.get(f"/s/{token}/model.glb")
    assert glb.status_code == 200 and glb.headers["content-type"] == "model/gltf-binary"
    j = _glb_json(glb.content)
    names = {m.get("name") for m in j["materials"]}
    assert {"brain", "tumor_edema"} <= names                       # layers addressable by material name
    assert all("COLOR_0" not in p["attributes"] for m in j["meshes"] for p in m["primitives"])
    assert set(trimesh.load(io.BytesIO(glb.content), file_type="glb").geometry) == set(info.json()["styles"])


def test_vendor_script_served():
    r = client.get("/vendor/model-viewer.min.js")
    assert r.status_code == 200 and len(r.content) > 500_000


def test_tunnel_exposes_only_share_routes(share):
    t = share["token"]
    assert client.get("/api/health", headers=REMOTE).status_code == 404
    assert client.get("/api/config", headers=REMOTE).status_code == 404
    assert client.get("/", headers=REMOTE).status_code == 404
    assert client.post("/api/reconstruct", headers=REMOTE).status_code == 404
    assert client.post(f"/api/jobs/{'a' * 12}/share", headers=REMOTE).status_code == 404
    assert client.delete(f"/api/shares/{t}", headers=REMOTE).status_code == 404       # remote can't revoke
    assert client.get(f"/s/{t}", headers=REMOTE).status_code == 200
    assert client.get(f"/s/{t}/model.glb", headers=REMOTE).status_code == 200
    assert client.get("/vendor/model-viewer.min.js", headers=REMOTE).status_code == 200
    assert client.get("/api/health").status_code == 200                                 # local owner unaffected


def test_expired_link_is_gone_and_deleted(share):
    t = share["token"]
    meta_path = server.SHARES / t / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["expires"] = time.time() - 5
    meta_path.write_text(json.dumps(meta))
    page = client.get(f"/s/{t}")
    assert page.status_code == 404 and "expired" in page.text
    assert client.get(f"/s/{t}/model.glb").status_code == 404
    assert not (server.SHARES / t).exists()


def test_revoke(share):
    t = share["token"]
    assert client.delete(f"/api/shares/{t}").status_code == 200
    assert client.get(f"/s/{t}").status_code == 404
    assert client.delete("/api/shares/not-a-token").status_code == 404


def test_bad_inputs(job):
    assert client.post(f"/api/jobs/{job}/share", data={"ttl_hours": "0"}).status_code == 400
    assert client.post(f"/api/jobs/{job}/share", data={"ttl_hours": "999"}).status_code == 400
    assert client.post(f"/api/jobs/{'0' * 12}/share").status_code == 404
    assert client.post("/api/jobs/zzzz/share").status_code == 404
    for bad in ("short", "../../etc/passwd", "a" * 100):
        assert client.get(f"/s/{bad}").status_code == 404


def test_config_shape():
    c = client.get("/api/config").json()
    assert set(c) == {"public_url", "lan_ip", "port"}


def test_tokens_are_unique(job):
    toks = {client.post(f"/api/jobs/{job}/share").json()["token"] for _ in range(5)}
    assert len(toks) == 5


class _Case:
    case_id, modality, labels = "T", "FLAIR", {1: "edema"}


def test_make_ar_glb_decimates_brain_and_strips_vertex_colors(tmp_path):
    brain = trimesh.creation.icosphere(subdivisions=5, radius=70.0)            # ~20k faces, mm
    brain.visual = trimesh.visual.ColorVisuals(brain, vertex_colors=np.full((len(brain.vertices), 4), 200, np.uint8))
    tumor = trimesh.creation.icosphere(radius=8.0)
    tumor.apply_translation([20, 10, 5])
    styles = {"brain": ((228, 206, 200), 0.22), "tumor_edema": ((255, 215, 0), 0.3)}
    export_all({"brain": brain, "tumor_edema": tumor}, styles, {"whole_tumor": None}, _Case, tmp_path)
    info = json.loads((tmp_path / "measurements.json").read_text())

    tris = make_ar_glb(tmp_path / "scene.glb", info, tmp_path / "ar.glb", brain_faces=3000)
    assert tris["brain"] <= 3100 and tris["tumor_edema"] == len(tumor.faces)
    j = _glb_json((tmp_path / "ar.glb").read_bytes())
    assert all("COLOR_0" not in p["attributes"] and "NORMAL" in p["attributes"]
               for m in j["meshes"] for p in m["primitives"])
    alphas = {m["name"]: m["pbrMetallicRoughness"]["baseColorFactor"][3] for m in j["materials"]}
    assert alphas["brain"] == pytest.approx(0.30, abs=0.01)                    # fixed see-through brain in AR
