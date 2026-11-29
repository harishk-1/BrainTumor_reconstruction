"""NEXERA 3D web API: upload NIfTI image (+ optional mask) -> reconstruct -> GLB + measurements.

Run:  uvicorn server:app --port 8000
If web/dist exists (npm run build), the same server also serves the viewer at http://localhost:8000
"""
import json
import os
import re
import secrets
import shutil
import socket
import tempfile
import time
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from src.export import export_all, make_ar_glb
from src.loader import load_from_files
from src.measurements import measure_labels
from src.reconstruction import build_meshes

JOBS = Path(tempfile.gettempdir()) / "nexera_jobs"
MAX_BYTES = 600 * 1024 * 1024          # per uploaded file
KEEP_JOBS = 10
JOB_ID = re.compile(r"^[0-9a-f]{12}$")

SHARES = Path(tempfile.gettempdir()) / "nexera_shares"
ASSETS = Path(__file__).parent / "share_assets"
TOKEN = re.compile(r"^[A-Za-z0-9_-]{20,64}$")
MAX_SHARES = 50
GONE = "This link has expired or was revoked."

app = FastAPI(title="NEXERA 3D")

# ---- public-exposure guard -------------------------------------------------------------------
# When NEXERA_PUBLIC=1 (or any truthy value) the full app is available through a tunnel
# (cloudflared/ngrok).  Otherwise only the share viewer routes are served to remote clients.
LOCAL_CLIENTS = {"127.0.0.1", "::1", "localhost", "testclient"}
PROXY_HEADERS = ("cf-connecting-ip", "cf-ray", "x-forwarded-for", "x-forwarded-host", "x-real-ip", "forwarded")
PUBLIC_PREFIXES = ("/s/", "/vendor/", "/assets/")
FULL_PUBLIC = os.getenv("NEXERA_PUBLIC", "").strip() not in ("", "0", "false", "no")


def _is_remote(request: Request) -> bool:
    ip = request.client.host if request.client else ""
    return ip not in LOCAL_CLIENTS or any(h in request.headers for h in PROXY_HEADERS)


@app.middleware("http")
async def public_guard(request: Request, call_next):
    if _is_remote(request) and not FULL_PUBLIC and not request.url.path.startswith(PUBLIC_PREFIXES):
        return PlainTextResponse("Not found", status_code=404)
    return await call_next(request)


def _save_upload(upload: UploadFile, folder: Path, stem: str) -> Path:
    name = (upload.filename or "").lower()
    if name.endswith(".nii.gz"):
        suffix = ".nii.gz"
    elif name.endswith(".nii"):
        suffix = ".nii"
    else:
        raise HTTPException(400, f"'{upload.filename}': only .nii and .nii.gz files are supported")
    path = folder / f"{stem}{suffix}"
    size = 0
    with open(path, "wb") as f:
        while chunk := upload.file.read(1 << 20):
            size += len(chunk)
            if size > MAX_BYTES:
                raise HTTPException(413, f"'{upload.filename}' is larger than {MAX_BYTES // 2**20} MB")
            f.write(chunk)
    return path


def _prune():
    dirs = sorted((p for p in JOBS.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in dirs[KEEP_JOBS:]:
        shutil.rmtree(old, ignore_errors=True)


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/reconstruct")
def reconstruct(
    image: UploadFile = File(...),
    mask: Optional[UploadFile] = File(None),
    modality: str = Form("FLAIR"),
    labels: str = Form(""),
    brain_detail: str = Form("detailed"),
):
    """image: 3D/4D NIfTI (e.g. MSD imagesTr/BRATS_001.nii.gz); mask: optional labelsTr file.

    modality: channel name (FLAIR, T1w, t1gd, T2w for 4-channel MSD data) or channel index.
    labels:   optional JSON like {"1": "edema", "2": "core"} to rename labels.
    brain_detail: "detailed" (sulci + shading, ~180k triangles) or "smooth" (light shell, ~80k).
    """
    if brain_detail not in ("smooth", "detailed"):
        raise HTTPException(400, "brain_detail must be 'smooth' or 'detailed'")
    JOBS.mkdir(parents=True, exist_ok=True)
    job = uuid.uuid4().hex[:12]
    folder = JOBS / job
    folder.mkdir()
    try:
        img_path = _save_upload(image, folder, "image")
        mask_path = _save_upload(mask, folder, "mask") if (mask is not None and mask.filename) else None
        label_map = None
        if labels.strip():
            try:
                label_map = {int(k): str(v) for k, v in json.loads(labels).items()}
            except (ValueError, AttributeError) as e:
                raise HTTPException(400, f"'labels' must be a JSON object like {{\"1\": \"edema\"}}: {e}")

        case_id = (image.filename or "case").replace(".nii.gz", "").replace(".nii", "")
        case = load_from_files(img_path, mask_path, modality, label_map, case_id)

        meas = (measure_labels(case.mask, case.labels, case.spacing, case.affine)
                if case.has_mask else {"whole_tumor": None})
        meshes, styles = build_meshes(case, brain_detail=brain_detail)
        if "brain" not in meshes:
            raise ValueError("No brain surface could be extracted (image empty, or not skull-stripped/zero background).")

        notes = []
        if np.allclose(case.affine, np.eye(4)):
            notes.append("Header affine is the identity: coordinates are voxel-space and left/right "
                         "orientation is nominal (not verifiable from the header).")
        if not case.has_mask:
            notes.append("No mask uploaded: showing the brain surface only, no measurements.")
        elif meas.get("whole_tumor") is None:
            notes.append("The mask is empty (no labelled voxels).")

        export_all(meshes, styles, meas, case, folder / "out", notes=notes)

        # Preserve the mask in out/ for preview-image generation (overlay).
        if mask_path and mask_path.exists():
            import shutil as _sh
            dest = folder / "out" / ("mask" + "".join(mask_path.suffixes))
            _sh.copy2(mask_path, dest)

    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    except ValueError as e:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(422, str(e))
    except Exception as e:                      # unreadable/corrupt NIfTI, etc.
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(500, f"Reconstruction failed: {type(e).__name__}: {e}")

    # Keep image.* for slice viewing; only delete mask if desired, or keep both
    for raw in folder.glob("mask.*"):
        raw.unlink(missing_ok=True)
    _prune()

    info = json.loads((folder / "out" / "measurements.json").read_text())
    info["brain_detail"] = brain_detail
    return {"job_id": job, "scene_url": f"/api/jobs/{job}/scene.glb", "info": info}


@app.get("/api/jobs/{job_id}/scene.glb")
def scene(job_id: str):
    if not JOB_ID.match(job_id):
        raise HTTPException(404)
    path = JOBS / job_id / "out" / "scene.glb"
    if not path.exists():
        raise HTTPException(404, "job not found (results are kept only for the most recent jobs)")
    return FileResponse(path, media_type="model/gltf-binary", headers={"Cache-Control": "no-store"})



# ---- AR / phone sharing ------------------------------------------------------------------------
def _lan_ip() -> Optional[str]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("10.255.255.255", 1))          # no packet is sent; just picks the outgoing interface
        return sock.getsockname()[0]
    except OSError:
        return None
    finally:
        sock.close()


def _read_share(token: str):
    """Returns (folder, meta) or raises 404. Expired shares are deleted on access."""
    if not TOKEN.match(token):
        raise HTTPException(404, GONE)
    folder = SHARES / token
    meta_path = folder / "meta.json"
    if not meta_path.exists():
        raise HTTPException(404, GONE)
    meta = json.loads(meta_path.read_text())
    if time.time() > meta["expires"]:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(404, GONE)
    return folder, meta


def _prune_shares():
    if not SHARES.exists():
        return
    now, live = time.time(), []
    for d in SHARES.iterdir():
        try:
            meta = json.loads((d / "meta.json").read_text())
        except (OSError, ValueError):
            shutil.rmtree(d, ignore_errors=True)
            continue
        if now > meta["expires"]:
            shutil.rmtree(d, ignore_errors=True)
        else:
            live.append((meta["created"], d))
    for _, d in sorted(live)[:-MAX_SHARES]:
        shutil.rmtree(d, ignore_errors=True)


@app.get("/api/config")
def config(request: Request):
    server = request.scope.get("server") or (None, 8000)
    return {"public_url": os.getenv("NEXERA_PUBLIC_URL", "").rstrip("/"),
            "lan_ip": _lan_ip(), "port": server[1]}


@app.post("/api/jobs/{job_id}/share")
def create_share(job_id: str, ttl_hours: int = Form(24)):
    """Create an unguessable, expiring link to a phone-AR version of a reconstructed job."""
    if not JOB_ID.match(job_id):
        raise HTTPException(404)
    if not 1 <= ttl_hours <= 168:
        raise HTTPException(400, "ttl_hours must be between 1 and 168")
    out = JOBS / job_id / "out"
    if not (out / "scene.glb").exists():
        raise HTTPException(404, "job not found (results are kept only for the most recent jobs)")
    info = json.loads((out / "measurements.json").read_text())

    SHARES.mkdir(parents=True, exist_ok=True)
    _prune_shares()
    token = secrets.token_urlsafe(16)
    folder = SHARES / token
    folder.mkdir()
    try:
        tris = make_ar_glb(out / "scene.glb", info, folder / "model.glb")
        
        # Ensure the preview is generated, then copy it to the share folder
        _build_previews(job_id)
        import shutil as _sh
        for view in ("axial", "coronal"):
            if (out / f"preview_{view}.png").exists():
                _sh.copy2(out / f"preview_{view}.png", folder / f"preview_{view}.png")
            
    except Exception as e:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(500, f"Could not build the AR model: {type(e).__name__}: {e}")

    now = time.time()
    expires = now + ttl_hours * 3600
    # Public info deliberately omits case_id / file names (could contain patient identifiers).
    public = {"disclaimer": info["disclaimer"], "styles": info["styles"],
              "measurements": info["measurements"], "notes": info.get("notes", []),
              "expires_at": expires}
    (folder / "info.json").write_text(json.dumps(public))
    (folder / "meta.json").write_text(json.dumps({"created": now, "expires": expires, "job": job_id}))
    return {"token": token, "path": f"/s/{token}", "expires_at": expires, "ttl_hours": ttl_hours,
            "model_bytes": (folder / "model.glb").stat().st_size, "triangles": tris}


@app.delete("/api/shares/{token}")
def revoke_share(token: str):
    if not TOKEN.match(token):
        raise HTTPException(404)
    shutil.rmtree(SHARES / token, ignore_errors=True)
    return {"ok": True}


@app.get("/s/{token}")
def share_page(token: str):
    try:
        _read_share(token)
    except HTTPException:
        return HTMLResponse(f"<meta name=viewport content='width=device-width'><body style='font-family:sans-serif;"
                            f"padding:2rem'><h3>{GONE}</h3>", status_code=404)
    DIST = Path(__file__).parent / "web" / "dist"
    if (DIST / "index.html").exists():
        return FileResponse(DIST / "index.html", media_type="text/html",
                            headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
                                     "X-Content-Type-Options": "nosniff"})
    return FileResponse(ASSETS / "viewer.html", media_type="text/html",
                        headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
                                 "X-Content-Type-Options": "nosniff"})


@app.get("/s/{token}/model.glb")
def share_model(token: str):
    folder, _ = _read_share(token)
    return FileResponse(folder / "model.glb", media_type="model/gltf-binary",
                        headers={"Cache-Control": "private, max-age=300", "X-Content-Type-Options": "nosniff"})


@app.get("/s/{token}/info.json")
def share_info(token: str):
    folder, _ = _read_share(token)
    return JSONResponse(json.loads((folder / "info.json").read_text()), headers={"Cache-Control": "no-store"})


@app.get("/s/{token}/preview_{view}.png")
def share_preview(token: str, view: str):
    if view not in ("axial", "coronal"):
        raise HTTPException(404)
    folder, _ = _read_share(token)
    if not (folder / f"preview_{view}.png").exists():
        raise HTTPException(404, "Preview not available for this share")
    return FileResponse(folder / f"preview_{view}.png", media_type="image/png",
                        headers={"Cache-Control": "public, max-age=3600"})


@app.get("/vendor/model-viewer.min.js")
def vendor_model_viewer():
    return FileResponse(ASSETS / "model-viewer.min.js", media_type="text/javascript",
                        headers={"Cache-Control": "public, max-age=86400"})


DIST = Path(__file__).parent / "web" / "dist"

# ---- MRI slice previews -----------------------------------------------------------------------
import io
import nibabel as nib
from PIL import Image
from fastapi.responses import StreamingResponse


# Colours for mask label overlays (matches LABEL_PALETTE in reconstruction.py).
_OVERLAY_COLORS = {
    1: (255, 215, 0,  160),   # edema          – yellow
    2: (30,  144, 255, 180),  # non-enhancing  – blue
    3: (255, 0,   0,  180),   # enhancing      – red
    4: (160, 32,  240, 180),  # label 4        – purple
}
_FALLBACK_COLOR = (0, 255, 128, 160)


def _composite_slice(mri_vol: np.ndarray,
                     mask_vol: np.ndarray,
                     axis: int,
                     idx: int,
                     vmax: float) -> Image.Image:
    """Extract one slice along `axis` at `idx`, return a composited PIL RGBA Image.

    The slice is taken from the raw array. The caller is responsible for choosing
    `axis` / `idx` that correspond to the desired anatomical plane (having already
    mapped anatomical planes to array axes via the affine).
    """
    slices = [slice(None)] * 3
    slices[axis] = idx
    mri_sl = mri_vol[tuple(slices)]    # shape depends on axis
    mask_sl = mask_vol[tuple(slices)]

    # Always orient so rows = second remaining axis, cols = first, matching numpy default.
    # np.rot90 keeps the image upright when the array is I/J/K-ordered.
    mri_sl  = np.rot90(mri_sl,  k=1)
    mask_sl = np.rot90(mask_sl, k=1)

    # Normalise MRI intensity to uint8
    mri_u8  = np.clip(mri_sl / max(vmax, 1e-6) * 255, 0, 255).astype(np.uint8)

    # Build RGBA base from greyscale MRI
    h, w = mri_u8.shape
    base = np.stack([mri_u8, mri_u8, mri_u8, np.full((h, w), 255, np.uint8)], axis=-1)
    out  = Image.fromarray(base, "RGBA")

    # Composite each label as a semi-transparent colour layer
    labels = np.unique(mask_sl)
    for lab in labels:
        if lab == 0:
            continue
        color = _OVERLAY_COLORS.get(int(lab), _FALLBACK_COLOR)
        layer = np.zeros((h, w, 4), np.uint8)
        sel   = mask_sl == lab
        layer[sel] = color
        out = Image.alpha_composite(out, Image.fromarray(layer, "RGBA"))

    return out.convert("RGB")


def _add_label(img: Image.Image, text: str) -> Image.Image:
    """Burn a small text label into the top-left corner of the image (no external font needed)."""
    from PIL import ImageDraw
    draw = ImageDraw.Draw(img)
    # Dark background band for readability
    draw.rectangle([0, 0, img.width, 16], fill=(8, 15, 28))
    draw.text((4, 2), text, fill=(0, 210, 255))
    return img


def _build_previews(job_id: str) -> dict:
    """Generate and cache axial and coronal composite PNGs.

    Returns {"axial": url, "coronal": url} or raises HTTPException.
    """
    folder = JOBS / job_id
    out    = folder / "out"
    cache  = out / "slice_previews.json"

    if cache.exists():
        return json.loads(cache.read_text())

    img_path = next(folder.glob("image.*"), None)
    if img_path is None:
        raise HTTPException(404, "Source image not found for this job")

    mask_path = next(out.glob("mask.*"), None)
    
    # Load case using existing logic to ensure exact same arrays as reconstruction
    from src.loader import load_from_files
    try:
        c = load_from_files(img_path, mask_path)
    except Exception as e:
        print(f"Error loading files for preview: {e}")
        raise HTTPException(500, f"Error loading files: {e}")

    if not c.has_mask:
        # Default to center if no mask
        cx, cy, cz = [s // 2 for s in c.image.shape]
    else:
        # Find centroid of mask (any non-zero label)
        coords = np.argwhere(c.mask > 0)
        if len(coords) > 0:
            cx, cy, cz = (int(round(v)) for v in coords.mean(axis=0))
        else:
            cx, cy, cz = [s // 2 for s in c.image.shape]

    vmax = float(np.percentile(c.image, 99))
    if vmax == 0: vmax = 1.0

    def composite(mri_sl, mask_sl):
        # Match overlay_check.py: img.T and origin="lower" means transpose then flip vertically.
        # But PIL Image.fromarray expects (height, width, channels) where row 0 is top.
        # If we transpose (img.T), the first dimension becomes Y (height), second is X (width).
        # To match origin="lower", we must flip the image vertically.
        mri_t = mri_sl.T[::-1, :]
        mask_t = mask_sl.T[::-1, :]

        mri_u8 = np.clip(mri_t / vmax * 255, 0, 255).astype(np.uint8)
        h, w = mri_u8.shape
        base = np.stack([mri_u8, mri_u8, mri_u8, np.full((h, w), 255, np.uint8)], axis=-1)
        out_img = Image.fromarray(base, "RGBA")

        labels = np.unique(mask_t)
        for lab in labels:
            if lab == 0: continue
            color = _OVERLAY_COLORS.get(int(lab), _FALLBACK_COLOR)
            layer = np.zeros((h, w, 4), np.uint8)
            layer[mask_t == lab] = color
            out_img = Image.alpha_composite(out_img, Image.fromarray(layer, "RGBA"))
        return out_img.convert("RGB")

    views = {
        "axial": composite(c.image[:, :, cz], c.mask[:, :, cz]),
        "coronal": composite(c.image[:, cy, :], c.mask[:, cy, :])
    }

    urls = {}
    for view_name, img_pil in views.items():
        _add_label(img_pil, f"{view_name.upper()} MRI \xb7 TUMOR MASK OVERLAY")
        png_path = out / f"preview_{view_name}.png"
        img_pil.save(str(png_path))
        urls[view_name] = f"/api/jobs/{job_id}/preview/preview_{view_name}.png"
        print(f"Generated {png_path}")
        
    cache.write_text(json.dumps(urls))
    return urls


@app.get("/api/jobs/{job_id}/previews")
def get_previews(job_id: str):
    """Return {axial} PNG URL for the static slice panel."""
    if not JOB_ID.match(job_id):
        raise HTTPException(404)
    return _build_previews(job_id)


@app.get("/api/jobs/{job_id}/preview/{filename}")
def get_preview_file(job_id: str, filename: str):
    """Serve a cached preview PNG."""
    if not JOB_ID.match(job_id):
        raise HTTPException(404)
    if not filename.endswith(".png") or "/" in filename:
        raise HTTPException(404)
    path = JOBS / job_id / "out" / filename
    if not path.exists():
        raise HTTPException(404, "Preview not yet generated; call /previews first")
    return FileResponse(str(path), media_type="image/png",
                        headers={"Cache-Control": "public, max-age=3600"})


# ---- Interactive MRI slicing -------------------------------------------------------------------
# These endpoints serve individual slices and coordinate metadata for the interactive
# MRI-to-3D navigation feature. The NIfTI volume stays on the PC; the frontend receives
# only lightweight PNGs and JSON metadata.

# In-memory cache keyed by job_id for loaded volumes (avoids re-reading NIfTI per slice).
_SLICE_CACHE = {}
_SLICE_CACHE_MAX = 4


def _get_slice_data(job_id: str):
    """Load and cache the MRI + mask arrays plus metadata for a job."""
    if job_id in _SLICE_CACHE:
        return _SLICE_CACHE[job_id]

    folder = JOBS / job_id
    if not folder.exists():
        raise HTTPException(404, "Job not found")

    img_path = next(folder.glob("image.*"), None)
    if img_path is None:
        raise HTTPException(404, "Source image not found for this job")
    mask_path = next((folder / "out").glob("mask.*"), None)

    from src.loader import load_from_files
    c = load_from_files(img_path, mask_path)

    info_path = folder / "out" / "measurements.json"
    if not info_path.exists():
        raise HTTPException(404, "Measurements not found")
    info = json.loads(info_path.read_text())

    vmax = float(np.percentile(c.image, 99))
    if vmax == 0:
        vmax = 1.0

    data = {
        "case": c,
        "vmax": vmax,
        "info": info,
    }

    # Evict oldest if cache full
    if len(_SLICE_CACHE) >= _SLICE_CACHE_MAX:
        oldest = next(iter(_SLICE_CACHE))
        del _SLICE_CACHE[oldest]

    _SLICE_CACHE[job_id] = data
    return data


@app.get("/api/jobs/{job_id}/slice_metadata")
def slice_metadata(job_id: str):
    """Return metadata needed for interactive slice navigation and coordinate transforms.

    Includes: volume shape, affine, spacing, orientation, glb_origin_ras_mm,
    RAS_TO_GLTF matrix, and initial slice indices (mask centroid or volume centre).
    """
    if not JOB_ID.match(job_id):
        raise HTTPException(404)

    data = _get_slice_data(job_id)
    c = data["case"]
    info = data["info"]

    # Determine initial slice position (mask centroid or volume centre)
    if c.has_mask:
        coords = np.argwhere(c.mask > 0)
        if len(coords) > 0:
            cx, cy, cz = (int(round(v)) for v in coords.mean(axis=0))
        else:
            cx, cy, cz = [s // 2 for s in c.image.shape]
    else:
        cx, cy, cz = [s // 2 for s in c.image.shape]

    return {
        "shape": list(c.image.shape),
        "affine": c.affine.tolist(),
        "spacing": list(c.spacing),
        "orientation": list(c.orientation),
        "glb_origin_ras_mm": info.get("glb_origin_ras_mm", [0, 0, 0]),
        "ras_to_gltf": [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],
        "has_mask": c.has_mask,
        "initial_slices": {
            "axial": cz,
            "coronal": cy,
        },
        "slice_ranges": {
            "axial": [0, c.image.shape[2] - 1],
            "coronal": [0, c.image.shape[1] - 1],
        },
    }


def _render_slice(c, axis: int, idx: int, vmax: float):
    """Render a single MRI slice with mask overlay as an RGB PIL Image.

    axis: 1 for coronal (y-slice), 2 for axial (z-slice).
    Uses the same orientation logic as _build_previews (transpose + vertical flip).
    """
    slices_sel = [slice(None)] * 3
    slices_sel[axis] = idx
    mri_sl = c.image[tuple(slices_sel)]
    mask_sl = c.mask[tuple(slices_sel)]

    # Same orientation as _build_previews: transpose then flip vertically
    mri_t = mri_sl.T[::-1, :]
    mask_t = mask_sl.T[::-1, :]

    mri_u8 = np.clip(mri_t / max(vmax, 1e-6) * 255, 0, 255).astype(np.uint8)
    h, w = mri_u8.shape
    base = np.stack([mri_u8, mri_u8, mri_u8, np.full((h, w), 255, np.uint8)], axis=-1)
    out_img = Image.fromarray(base, "RGBA")

    if c.has_mask:
        labels = np.unique(mask_t)
        for lab in labels:
            if lab == 0:
                continue
            color = _OVERLAY_COLORS.get(int(lab), _FALLBACK_COLOR)
            layer = np.zeros((h, w, 4), np.uint8)
            layer[mask_t == lab] = color
            out_img = Image.alpha_composite(out_img, Image.fromarray(layer, "RGBA"))

    return out_img.convert("RGB")


@app.get("/api/jobs/{job_id}/slice/{view}/{index}")
def get_slice(job_id: str, view: str, index: int):
    """Serve a single MRI slice as PNG. view = 'axial' | 'coronal'. index = slice index."""
    if not JOB_ID.match(job_id):
        raise HTTPException(404)
    if view not in ("axial", "coronal"):
        raise HTTPException(400, "view must be 'axial' or 'coronal'")

    data = _get_slice_data(job_id)
    c = data["case"]
    vmax = data["vmax"]

    axis = 2 if view == "axial" else 1
    max_idx = c.image.shape[axis] - 1
    if index < 0 or index > max_idx:
        raise HTTPException(400, f"Index {index} out of range [0, {max_idx}]")

    # Check for cached PNG on disk
    cache_dir = JOBS / job_id / "out" / "slices"
    cache_dir.mkdir(exist_ok=True)
    cache_file = cache_dir / f"{view}_{index}.png"

    if cache_file.exists():
        return FileResponse(str(cache_file), media_type="image/png",
                            headers={"Cache-Control": "public, max-age=300"})

    img = _render_slice(c, axis, index, vmax)
    img.save(str(cache_file))
    return FileResponse(str(cache_file), media_type="image/png",
                        headers={"Cache-Control": "public, max-age=300"})


if DIST.exists():
    app.mount('/', StaticFiles(directory=DIST, html=True), name='web')

