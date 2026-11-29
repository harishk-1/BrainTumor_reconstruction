"""Desktop 3D viewer (PyVista). Brain shell + tumor layers in the same RAS mm frame."""
import numpy as np
import pyvista as pv


def _fmt(m):
    if not m:
        return "n/a"
    ex = m["extent_mm"]
    return f"{m['volume_cm3']:.2f} cm3, extent {ex[0]:.0f}x{ex[1]:.0f}x{ex[2]:.0f} mm"


def show(meshes, styles, measurements, case, off_screen=False, screenshot=None):
    pl = pv.Plotter(off_screen=off_screen, window_size=(1400, 900))
    pl.set_background("black")
    pl.enable_depth_peeling(number_of_peels=8)          # correct see-through ordering

    actors = {}
    for name, mesh in meshes.items():
        (r, g, b), alpha = styles[name]
        poly = pv.wrap(mesh)
        if mesh.visual.kind == "vertex":                    # shaded brain surface (sulcal depth)
            poly.point_data["RGB"] = np.asarray(mesh.visual.vertex_colors)[:, :3]
            actors[name] = pl.add_mesh(poly, scalars="RGB", rgb=True, opacity=alpha,
                                       smooth_shading=True, name=name)
        else:
            actors[name] = pl.add_mesh(poly, color=(r / 255, g / 255, b / 255),
                                       opacity=alpha, smooth_shading=True, name=name)

    ref = meshes.get("brain") or next(iter(meshes.values()))
    c = ref.bounds.mean(axis=0)

    def reset_view():
        # Look at the patient from the front (anterior), superior up.
        pl.camera_position = [(c[0], c[1] + 550, c[2]), tuple(c), (0, 0, 1)]
        pl.render()

    reset_view()
    pl.add_key_event("v", reset_view)

    # --- measurements (all computed from the mask voxels) ---
    lines = [f"NEXERA 3D - {case.case_id} ({case.modality})",
             f"Whole tumor: {_fmt(measurements['whole_tumor'])}"]
    cen = measurements["whole_tumor"]["centroid_world_mm"]
    lines.append(f"Centroid (RAS mm): {cen[0]:.1f}, {cen[1]:.1f}, {cen[2]:.1f}")
    lines.append(f"Max diameter: {measurements['whole_tumor']['max_diameter_mm']:.1f} mm")
    for _, name in sorted(case.labels.items()):
        lines.append(f"  {name}: {measurements[name]['volume_cm3']:.2f} cm3" if measurements.get(name) else f"  {name}: none")
    lines += ["", "Research/demo only. Segmentation is dataset-provided.", "Keys: V = reset view"]
    pl.add_text("\n".join(lines), position="upper_left", font_size=9, color="white")

    # --- sliders ---
    def opacity_slider(name, title, y):
        def cb(v, a=actors[name]):
            a.GetProperty().SetOpacity(v)
        pl.add_slider_widget(cb, [0, 1], value=styles[name][1], title=title,
                             pointa=(0.72, y), pointb=(0.97, y), style="modern", fmt="%.2f",
                             title_height=0.015, slider_width=0.02, tube_width=0.005)

    y = 0.92
    if "brain" in actors:
        opacity_slider("brain", "Brain opacity", y)
        y -= 0.09
    tumor_names = [n for n in actors if n != "brain"]
    for n in tumor_names:
        opacity_slider(n, n.replace("tumor_", "").replace("_", " ") + " opacity", y)
        y -= 0.09

    # --- visibility toggles ---
    ty = 20
    for n in actors:
        def vis(state, a=actors[n]):
            a.SetVisibility(bool(state))
        pl.add_checkbox_button_widget(vis, value=True, position=(10, ty), size=28,
                                      color_on=tuple(v / 255 for v in styles[n][0]),
                                      color_off="grey", border_size=2)
        pl.add_text(n.replace("tumor_", "").replace("_", " "), position=(46, ty + 2),
                    font_size=9, color="white")
        ty += 40

    if screenshot:
        pl.show(screenshot=screenshot, auto_close=True)
    else:
        pl.show()
