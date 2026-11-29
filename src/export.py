"""Export meshes + measurements for the WebXR viewer.

glTF is right-handed, Y-up, metres. Our meshes are RAS+ millimetres.
Mapping (viewer faces the patient's face, Y up):

    gltf_x = -R  (patient's left appears on the viewer's right)
    gltf_y =  S  (superior = up)
    gltf_z =  A  (anterior points toward the viewer)

This matrix has determinant +1, so the mesh is rotated, never mirrored.
All meshes share ONE origin (the brain centroid) so their relative positions are preserved.
"""
import json
from pathlib import Path

import numpy as np
import trimesh

RAS_TO_GLTF = np.array([[-1, 0, 0],
                        [0, 0, 1],
                        [0, 1, 0]], dtype=float)

DISCLAIMER = ("Research/demo visualization of a dataset-provided (pre-existing) segmentation. "
              "Not a medical device; not for diagnosis or clinical decisions.")


def to_gltf_frame(mesh, origin_mm):
    m = mesh.copy()
    m.vertices = ((m.vertices - origin_mm) @ RAS_TO_GLTF.T) * 0.001
    return m


def _srgb_to_linear(c):
    c = c / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _styled(mesh, rgb, alpha, name=None, keep_vertex_colors=True):
    mesh.vertex_normals                      # force smooth normals into the GLB (otherwise: flat shading)
    if keep_vertex_colors and mesh.visual.kind == "vertex":   # shaded brain: keep COLOR_0
        return mesh
    r, g, b = (_srgb_to_linear(c) for c in rgb)      # glTF baseColorFactor is LINEAR, our colours are sRGB
    mat = trimesh.visual.material.PBRMaterial(
        name=name, baseColorFactor=[r, g, b, alpha], alphaMode="BLEND" if alpha < 1 else "OPAQUE",
        doubleSided=True, metallicFactor=0.0, roughnessFactor=0.8)
    mesh.visual = trimesh.visual.TextureVisuals(material=mat)
    return mesh


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def export_all(meshes, styles, measurements, case, out_dir, notes=None):
    """Writes <name>.glb per mesh, scene.glb (all nodes named) and measurements.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ref = meshes.get("brain") or next(iter(meshes.values()))
    origin = ref.bounds.mean(axis=0)            # bounding-box centre of the brain, RAS mm

    scene = trimesh.Scene()
    for name, mesh in meshes.items():
        g = _styled(to_gltf_frame(mesh, origin), *styles[name])
        g.export(out / f"{name}.glb")
        scene.add_geometry(g, node_name=name, geom_name=name)
    scene.export(out / "scene.glb")

    info = {
        "case_id": case.case_id,
        "display_modality": case.modality,
        "disclaimer": DISCLAIMER,
        "world_frame": "RAS+ (x=Right, y=Anterior, z=Superior), millimetres, from the NIfTI affine",
        "glb_frame": "glTF: right-handed, Y-up, metres; x=-R, y=S, z=A; origin = brain bounding-box centre",
        "glb_origin_ras_mm": origin.tolist(),
        "labels": {str(k): v for k, v in case.labels.items()},
        "styles": {k: {"rgb": list(s[0]), "alpha": s[1]} for k, s in styles.items()},
        "triangles": {k: int(len(m.faces)) for k, m in meshes.items()},
        "notes": notes or [],
        "measurements": measurements,
    }
    (out / "measurements.json").write_text(json.dumps(_jsonable(info), indent=2))
    return out


def make_ar_glb(scene_glb, info, out_path, brain_alpha=0.30, brain_faces=100_000):
    """Phone-AR variant of scene.glb (already metres / Y-up / centred).

    * plain named PBR materials only (no vertex colours): Quick Look / Scene Viewer / WebXR all
      understand them, and the web page can address each layer by material name
    * brain decimated to <= brain_faces triangles to keep the download small
    * brain given a fixed see-through alpha so the tumor is visible inside
    Returns {layer: triangles}.
    """
    src = trimesh.load(scene_glb, force="scene")
    out = trimesh.Scene()
    tris = {}
    for name, geom in src.geometry.items():
        mesh = trimesh.Trimesh(vertices=geom.vertices.copy(), faces=geom.faces.copy(), process=False)
        if name == "brain" and len(mesh.faces) > brain_faces:
            mesh = mesh.simplify_quadric_decimation(face_count=int(brain_faces))
        style = info["styles"][name]
        alpha = brain_alpha if name == "brain" else style["alpha"]
        _styled(mesh, style["rgb"], alpha, name=name, keep_vertex_colors=False)
        out.add_geometry(mesh, node_name=name, geom_name=name)
        tris[name] = int(len(mesh.faces))
    out.export(out_path)
    return tris
