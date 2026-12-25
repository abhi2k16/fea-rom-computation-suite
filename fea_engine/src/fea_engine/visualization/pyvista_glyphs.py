# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
pyvista_glyphs.py -- loads, supports and reactions on an FE model with PyVista (optional dependency,
``pip install fea_engine[viz]``).

These overlays read ``FESystem.F``, ``FESystem.fixed_dofs`` and ``FESystem.reactions(U)`` and map translational
DOFs the same way ``displacement_vectors`` does. Rotational DOFs are not drawn as arrows.

- ``nodal_force_vectors(sys)`` / ``nodal_reaction_vectors(sys, U)``   ``(n_nodes, 3)`` arrays, no rendering
- ``constrained_node_ids(sys)``                                      nodes with any constrained DOF
- ``plot_vectors``                                                   arrows at nodes
- ``plot_loads`` / ``plot_supports`` / ``plot_reactions``            one overlay each
- ``plot_model``                                                     mesh (optionally deformed and coloured) plus
                                                                     supports, loads and optional reactions

Arrow length is 12 % of the model diagonal for the largest vector (same idea as ``scale="auto"`` on a deformed
shape). Pass ``scale=`` to override. ``plotter=`` adds to an existing window so a field plot and the BCs share a
scene.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np

from .pyvista_plot import (_finish, _make_plotter, _mesh_form, _points3, _pv, _set_view, displacement_vectors,
                           plot_deformed, plot_field, plot_mesh)

__all__ = ["constrained_node_ids", "nodal_force_vectors", "nodal_reaction_vectors", "plot_loads", "plot_model",
           "plot_reactions", "plot_supports", "plot_vectors"]


def _require_system(sys, who):
    if not (hasattr(sys, "F") and hasattr(sys, "fixed_dofs") and hasattr(sys, "mesh")):
        raise TypeError(f"{who} needs an FESystem (mesh, loads and constraints)")
    return sys


def _formulation(sys):
    elem = getattr(sys, "elem", None)
    if isinstance(elem, dict) and elem:
        return next(iter(elem.values()))
    return elem


def constrained_node_ids(sys):
    """Sorted node ids that have at least one constrained DOF."""
    sys = _require_system(sys, "constrained_node_ids")
    npn = int(sys.npn)
    if not sys.fixed_dofs:
        return np.zeros(0, dtype=int)
    return np.unique(np.fromiter((int(d) // npn for d in sys.fixed_dofs), dtype=int, count=len(sys.fixed_dofs)))


def nodal_force_vectors(sys):
    """Translational part of ``sys.F`` as an ``(n_nodes, 3)`` array."""
    sys = _require_system(sys, "nodal_force_vectors")
    return displacement_vectors(sys.mesh, np.asarray(sys.F, dtype=float), formulation=_formulation(sys))


def nodal_reaction_vectors(sys, U=None):
    """Translational support reactions as an ``(n_nodes, 3)`` array (zero at free nodes)."""
    sys = _require_system(sys, "nodal_reaction_vectors")
    R = sys.reactions(U)
    return displacement_vectors(sys.mesh, np.asarray(R, dtype=float), formulation=_formulation(sys))


def _bbox_diag(mesh):
    pts = np.asarray(mesh.nodes, dtype=float)
    if pts.ndim == 1:
        pts = pts[:, None]
    return float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))


def _vector_scale(mesh, vectors, scale, fraction=0.12):
    mag = float(np.linalg.norm(np.asarray(vectors, dtype=float), axis=1).max()) if len(vectors) else 0.0
    if scale == "auto":
        if mag == 0.0:
            return 1.0
        return fraction * _bbox_diag(mesh) / mag
    return float(scale)


def plot_vectors(mesh, vectors, nodes=None, scale="auto", color="crimson", label=None, plotter=None,
                 window_size=(900, 650), screenshot=None, show=True, off_screen=None, formulation=None):
    """Arrows at ``nodes`` (default: every node whose vector is nonzero) on ``mesh``. ``vectors`` is ``(n_nodes, 3)``
    or ``(len(nodes), 3)``. Returns the ``pyvista.Plotter``."""
    mesh, formulation = _mesh_form(mesh, formulation)
    vec = np.asarray(vectors, dtype=float)
    if vec.ndim != 2 or vec.shape[1] != 3:
        raise ValueError("vectors must have shape (n, 3)")
    pts = _points3(mesh.nodes)
    if nodes is None:
        if vec.shape[0] != len(pts):
            raise ValueError(f"vectors has {vec.shape[0]} rows, expected {len(pts)} (one per node)")
        mag = np.linalg.norm(vec, axis=1)
        nodes = np.nonzero(mag > 1e-14 * (mag.max() if mag.max() > 0 else 1.0))[0]
        starts, arrows = pts[nodes], vec[nodes]
    else:
        nodes = np.asarray(nodes, dtype=int)
        if vec.shape[0] == len(pts):
            starts, arrows = pts[nodes], vec[nodes]
        elif vec.shape[0] == len(nodes):
            starts, arrows = pts[nodes], vec
        else:
            raise ValueError("vectors must match the node count or the selection length")
    pl = _make_plotter(window_size, screenshot, off_screen, plotter)
    if starts.shape[0]:
        s = _vector_scale(mesh, arrows, scale)
        pl.add_arrows(starts, arrows, mag=s, color=color, label=label)
    _set_view(pl, mesh, formulation)
    return _finish(pl, screenshot, show)


def plot_supports(sys, color="black", point_size=12, label="supports", plotter=None, window_size=(900, 650),
                  screenshot=None, show=True, off_screen=None):
    """Constrained nodes as spheres. Returns the ``pyvista.Plotter``."""
    sys = _require_system(sys, "plot_supports")
    mesh, form = sys.mesh, _formulation(sys)
    ids = constrained_node_ids(sys)
    pl = _make_plotter(window_size, screenshot, off_screen, plotter)
    if ids.size:
        pv = _pv()
        cloud = pv.PolyData(_points3(mesh.nodes)[ids])
        pl.add_mesh(cloud, color=color, point_size=point_size, render_points_as_spheres=True, label=label)
    _set_view(pl, mesh, form)
    return _finish(pl, screenshot, show)


def plot_loads(sys, scale="auto", color="crimson", label="loads", plotter=None, window_size=(900, 650),
               screenshot=None, show=True, off_screen=None):
    """Applied translational loads as arrows. Returns the ``pyvista.Plotter``."""
    sys = _require_system(sys, "plot_loads")
    return plot_vectors(sys.mesh, nodal_force_vectors(sys), scale=scale, color=color, label=label, plotter=plotter,
                        window_size=window_size, screenshot=screenshot, show=show, off_screen=off_screen,
                        formulation=_formulation(sys))


def plot_reactions(sys, U=None, scale="auto", color="seagreen", label="reactions", plotter=None,
                   window_size=(900, 650), screenshot=None, show=True, off_screen=None):
    """Translational support reactions as arrows. Returns the ``pyvista.Plotter``."""
    sys = _require_system(sys, "plot_reactions")
    return plot_vectors(sys.mesh, nodal_reaction_vectors(sys, U), scale=scale, color=color, label=label,
                        plotter=plotter, window_size=window_size, screenshot=screenshot, show=show,
                        off_screen=off_screen, formulation=_formulation(sys))


def plot_model(sys, U=None, field=None, scale=0.0, show_loads=True, show_supports=True, show_reactions=False,
               load_scale="auto", cmap="turbo", show_edges=True, title=None, window_size=(900, 650),
               screenshot=None, show=True, off_screen=None, component=None):
    """Mesh (optionally deformed and coloured by ``field``) with supports, loads and optional reactions.

    ``scale`` warps the mesh by the displacement ``U`` (``"auto"`` or a number); load arrows use ``load_scale``.
    ``field`` is anything ``plot_field`` accepts. Returns the ``pyvista.Plotter``."""
    sys = _require_system(sys, "plot_model")
    form = _formulation(sys)
    pl = _make_plotter(window_size, screenshot, off_screen, None)
    if U is not None and scale:
        plot_deformed(sys, U, scale=scale, field=field if field is not None else "displacement",
                      component=component, show_undeformed=True, cmap=cmap, show_edges=show_edges, title=None,
                      window_size=window_size, screenshot=None, show=False, off_screen=True, plotter=pl,
                      formulation=form)
    elif field is not None:
        plot_field(sys, field, U=U, component=component, scale=0.0, cmap=cmap, show_edges=show_edges, title=None,
                   window_size=window_size, screenshot=None, show=False, off_screen=True, plotter=pl,
                   formulation=form)
    else:
        plot_mesh(sys, show_edges=show_edges, title=None, window_size=window_size, screenshot=None, show=False,
                  off_screen=True, plotter=pl, formulation=form)
    if show_supports:
        plot_supports(sys, plotter=pl, screenshot=None, show=False, off_screen=True)
    if show_loads:
        plot_loads(sys, scale=load_scale, plotter=pl, screenshot=None, show=False, off_screen=True)
    if show_reactions:
        plot_reactions(sys, U=U, scale=load_scale, plotter=pl, screenshot=None, show=False, off_screen=True)
    try:
        pl.add_legend(bcolor="white")
    except Exception:
        pass
    pl.add_text(title or "model: supports and loads", font_size=10)
    return _finish(pl, screenshot, show)
