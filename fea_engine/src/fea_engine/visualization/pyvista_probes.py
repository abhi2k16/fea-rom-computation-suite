# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
pyvista_probes.py -- sample a field along a line, and extract iso-surfaces, with PyVista (optional dependency,
``pip install fea_engine[viz]``).

- ``sample_over_line(mesh, field, point_a, point_b)``   points, arc length and sampled values; no window
- ``plot_over_line``                                    the sampled curve (matplotlib)
- ``contour_field`` / ``plot_isosurface``               iso-surfaces of a 3-D field (iso-lines on a 2-D mesh)

``field``, ``U``, ``scale`` and ``formulation`` are as in ``plot_field``. A line through a linear field recovers
that field (checked in tests/test_pyvista_model.py); an iso-surface of ``x`` on a box is the cross-section plane.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np

from .pyvista_plot import (_auto_scale, _bar, _finish, _make_plotter, _mesh_form, _resolve_field, _set_view,
                           displacement_vectors, to_pyvista)

__all__ = ["contour_field", "plot_isosurface", "plot_over_line", "sample_over_line"]


def _point3(p):
    p = np.asarray(p, dtype=float).ravel()
    out = np.zeros(3)
    out[: min(p.size, 3)] = p[:3]
    return tuple(out)


def _attach(mesh, field, U, scale, component, formulation):
    mesh, formulation = _mesh_form(mesh, formulation)
    grid = to_pyvista(mesh, formulation=formulation)
    assoc, values, title = _resolve_field(grid, mesh, field, U, component, formulation=formulation)
    heading = title
    if U is not None and scale:
        s = _auto_scale(mesh, U, formulation=formulation) if scale == "auto" else float(scale)
        grid.point_data["_u"] = displacement_vectors(mesh, U, formulation=formulation)
        grid = grid.warp_by_vector("_u", factor=s)
        heading += f"  (deformation x{s:.3g})"
    (grid.point_data if assoc == "point" else grid.cell_data)[title] = np.asarray(values, dtype=float)
    if assoc == "cell":
        grid = grid.cell_data_to_point_data()
    return mesh, formulation, grid, title, heading


def sample_over_line(mesh, field, point_a, point_b, n_samples=200, U=None, scale=0.0, component=None,
                     formulation=None):
    """Sample ``field`` along the segment ``point_a`` -> ``point_b``.

    Returns a dict: ``points`` ``(n, 3)``, ``distance`` arc length from ``point_a``, ``values`` the sampled
    scalars, ``length`` the segment length, ``title`` the field name. ``n_samples`` is the number of points
    (PyVista's ``resolution`` is ``n_samples - 1``). Points outside the mesh, in a hole for example, have the
    value NaN."""
    if n_samples < 2:
        raise ValueError("n_samples must be >= 2")
    a, b = np.asarray(_point3(point_a), dtype=float), np.asarray(_point3(point_b), dtype=float)
    length = float(np.linalg.norm(b - a))
    if length == 0.0:
        raise ValueError("point_a and point_b must be distinct")
    mesh, formulation, grid, name, heading = _attach(mesh, field, U, scale, component, formulation)
    sampled = grid.sample_over_line(tuple(a), tuple(b), resolution=int(n_samples) - 1)
    values = np.array(sampled[name], dtype=float).reshape(-1)
    if "vtkValidPointMask" in sampled.point_data:                       # VTK writes 0 for points outside the mesh
        values[np.asarray(sampled.point_data["vtkValidPointMask"]) == 0] = np.nan
    points = np.asarray(sampled.points, dtype=float)
    dist = np.linalg.norm(points - a, axis=1)
    return {"points": points, "distance": dist, "values": values, "length": length, "title": name,
            "heading": heading}


def plot_over_line(mesh, field, point_a, point_b, n_samples=200, U=None, scale=0.0, component=None,
                   formulation=None, ax=None, xlabel="distance", ylabel=None, title=None, screenshot=None,
                   show=True):
    """Matplotlib plot of ``sample_over_line``. ``screenshot`` saves a PNG. Returns ``(fig, ax, data)``.

    Needs matplotlib (``pip install fea_engine[plot]``). The 3-D mesh is not drawn; use ``plot_field`` and overlay
    the segment if you want the path in space."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("plot_over_line needs matplotlib: pip install matplotlib (or fea_engine[plot]).") from exc
    data = sample_over_line(mesh, field, point_a, point_b, n_samples=n_samples, U=U, scale=scale,
                            component=component, formulation=formulation)
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(7.5, 4.0))
    else:
        fig = ax.figure
    ax.plot(data["distance"], data["values"], color="C0", lw=1.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel or data["title"])
    ax.set_title(title or data["heading"])
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if screenshot is not None:
        fig.savefig(str(screenshot), dpi=120)
    if show and created:
        plt.show()
    elif not show and created:
        plt.close(fig)
    return fig, ax, data


def contour_field(mesh, field, values, U=None, scale=0.0, component=None, formulation=None):
    """Iso-surfaces (3-D) or iso-lines (2-D) of ``field`` at ``values`` (a number or a sequence).

    Returns a ``pyvista.PolyData``. Cell fields are averaged to nodes first (VTK contours on point data)."""
    mesh, formulation, grid, name, heading = _attach(mesh, field, U, scale, component, formulation)
    levels = np.atleast_1d(np.asarray(values, dtype=float)).ravel()
    if levels.size == 0:
        raise ValueError("values must contain at least one iso-level")
    out = grid.contour(isosurfaces=levels.tolist(), scalars=name)
    out.field_data["heading"] = np.array([heading])
    out.field_data["scalars"] = np.array([name])
    return out


def plot_isosurface(mesh, field, values, U=None, scale=0.0, component=None, cmap="turbo", clim=None,
                    show_mesh=True, title=None, window_size=(900, 650), screenshot=None, show=True,
                    off_screen=None, formulation=None):
    """Plot iso-surfaces of ``field`` (see ``contour_field``), with the mesh outline for context.

    Colour limits default to the field range on the whole mesh. Returns the ``pyvista.Plotter``."""
    mesh, formulation, grid, name, heading = _attach(mesh, field, U, scale, component, formulation)
    levels = np.atleast_1d(np.asarray(values, dtype=float)).ravel()
    if levels.size == 0:
        raise ValueError("values must contain at least one iso-level")
    iso = grid.contour(isosurfaces=levels.tolist(), scalars=name)
    if clim is None:
        arr = np.asarray(grid.point_data[name])
        clim = (float(arr.min()), float(arr.max()))
    pl = _make_plotter(window_size, screenshot, off_screen)
    if show_mesh:
        pl.add_mesh(grid, style="wireframe", color="lightgray", opacity=0.2, line_width=1)
        pl.add_mesh(grid.outline(), color="gray", line_width=1)
    if iso.n_cells:
        pl.add_mesh(iso, scalars=name, cmap=cmap, clim=clim, scalar_bar_args=_bar(name))
    pl.add_text(title or f"{heading}: iso {np.round(levels, 4).tolist()}", font_size=10)
    _set_view(pl, mesh, formulation)
    return _finish(pl, screenshot, show)
