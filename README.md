# NEXERA 3D

Reconstruct a brain MRI (MSD Task01_BrainTumour NIfTI) + its existing tumor mask in 3D, with
measurements, desktop viewing, and a WebXR (VR/AR) viewer. No ML. The tumor mask is dataset-provided.
Research/demo only; not a medical device.

## Run the web app (two terminals, from this folder)
    pip install -r requirements.txt
    uvicorn server:app --port 8000          # terminal 1: reconstruction API

    cd web && npm install && npm run dev    # terminal 2: viewer at http://localhost:5173

Upload `imagesTr/BRATS_xxx.nii.gz` and (optionally) `labelsTr/BRATS_xxx.nii.gz`, press Reconstruct.
Image only -> brain surface, no measurements. 3D or 4D NIfTI both work.

## In VR
Aim at the brain, hold trigger (or pinch) and move: rotate. Use both hands apart/together: scale.
The floating panel has layer toggles, brain opacity, spin and Reset model.

## Brain surface
Upload form option: Detailed (sulci carved from the FLAIR channel + sulcal-depth shading, ~180k triangles)
or Smooth (~80k). Use Smooth if the headset stutters.

## Share to a phone (AR) with a QR code
After reconstructing, open "Share to phone (AR)" in the sidebar and press "Create AR link + QR".
A phone cannot reach localhost, so you need a public HTTPS address (free Cloudflare quick tunnel):

    winget install Cloudflare.cloudflared               # once
    uvicorn server:app --port 8000                      # terminal 1
    cloudflared tunnel --url http://localhost:8000      # terminal 2 -> prints https://xxxx.trycloudflare.com

Paste that address into the panel, then scan the QR with the phone camera. The page shows the 3D model
(drag / pinch, per-layer toggles, measurements) and a "View in your space (AR)" button:
Android = Scene Viewer or WebXR (Chrome + ARCore), iPhone = AR Quick Look (Safari).
Links are unguessable, expire (1 h - 7 days), can be revoked, and never contain the uploaded file name.
Through a tunnel (or from another machine) ONLY /s/<token> and /vendor routes are served; the upload API
and the web app stay local to your PC. The link stops working when you close the tunnel or the server.
`NEXERA_PUBLIC_URL=https://...` pre-fills the public address. "Same Wi-Fi" mode needs
`uvicorn server:app --host 0.0.0.0 --port 8000` and gives a 3D view only (AR needs HTTPS).
model-viewer (Apache-2.0, share_assets/) is bundled so phones need no CDN.

## Headset on the same Wi-Fi
    cd web && npm run dev:https             # then open https://<PC-IP>:5173 in the headset browser
(accept the self-signed certificate warning; allow the PC firewall on ports 5173 and 8000)

## Single-server build
    cd web && npm run build                 # then just: uvicorn server:app --port 8000 -> http://localhost:8000

## Desktop-only tools
    python app.py            # PyVista viewer + GLB export for one MSD case
    python overlay_check.py  # tri-planar slice overlay (alignment check)
    python -m pytest -q
