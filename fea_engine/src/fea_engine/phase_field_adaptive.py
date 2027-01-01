# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Crack-path adaptive refinement for phase-field fracture on Tri3 meshes
(item 234).

The phase-field length ``ell`` must be resolved by the mesh (``h <~ ell/3`` for
Tri3) wherever the crack runs, but the crack path is not known in advance.
Here Rivara longest-edge bisection (``adaptivity.refine_triangle_mesh_longest_edge``,
conforming, no hanging nodes) refines elements that are

- larger than ``h_target`` and carry damage (``max nodal d > d_threshold``; by default 0.3 for AT2, where slight damage
  appears in all loaded parts, and 0.05 for the other models), or
- larger than ``h_target`` and within ``radius`` of the crack front (nodes with
  ``d > d_front``) or of user seed points (the notch tip).

Each load step is solved, the damage field is checked, and if elements ahead of
the front are marked the mesh is refined, the *committed* state (U, d, history
field H) is transferred to the new mesh (nodal fields at the new mid-edge nodes
by linear interpolation of the parent edge, H by parent inheritance) and the
same load step is solved again, so a sudden crack run is never computed on a mesh
that was too coarse for it.

References (methods in this module are adopted from)
----------------------------------------------------
- Rivara (1984) IJNME 20:745 (longest-edge bisection; via ``adaptivity.py``).
- Heister, Wheeler & Wick (2015) CMAME 290:466 (adaptive phase-field fracture,
  refinement driven by the damage field).
- Artina, Fornasier, Micheletti & Perotto (2015) Math. Models Methods Appl. Sci.
  25:... (anisotropic adaptive phase-field).
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.spatial import cKDTree

from .adaptivity import refine_triangle_mesh_longest_edge
from .mesh import Mesh
from .phase_field import PhaseFieldFE

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["quads_to_tris", "element_size", "mark_for_damage", "refine_model",
           "run_adaptive"]


def quads_to_tris(nodes, elements):
    """Split Quad4 cells into two Tri3 each (alternating diagonal)."""
    tris = []
    for k, (a, b, c, d) in enumerate(np.asarray(elements, int)):
        if k % 2 == 0:
            tris += [[a, b, c], [a, c, d]]
        else:
            tris += [[a, b, d], [b, c, d]]
    return np.asarray(nodes, float), np.array(tris, dtype=int)


def element_size(model):
    """Longest edge of every element."""
    X = model.nodes[model.elems]
    e = np.stack([np.linalg.norm(X[:, i] - X[:, (i + 1) % model.npe], axis=1)
                  for i in range(model.npe)], axis=1)
    return e.max(axis=1)


def mark_for_damage(model, h_target, d_threshold=None, d_front=0.5, radius=None,
                    seeds=()):
    """Boolean mask of elements to refine (see module docstring)."""
    radius = 3.0 * model.ell if radius is None else radius
    if d_threshold is None:
        d_threshold = 0.3 if model.model == "AT2" else 0.05
    big = element_size(model) > h_target
    dmax = model.d[model.elems].max(axis=1)
    mark = dmax > d_threshold
    cen = model.nodes[model.elems].mean(axis=1)
    pts = [model.nodes[model.d > d_front]] + [np.atleast_2d(np.asarray(s, float)) for s in seeds]
    pts = np.vstack([p for p in pts if len(p)]) if any(len(p) for p in pts) else np.zeros((0, 2))
    if len(pts):
        dist, _ = cKDTree(pts).query(cen)
        mark |= dist < radius
    return mark & big


def _interp_new_nodes(new_nodes, new_elems, n_old, old_vals, tol=1e-12):
    """Values at nodes >= n_old as the mean of the two endpoints of the
    parent edge (processed in index order, so a midpoint of a midpoint works)."""
    vals = np.concatenate([old_vals, np.zeros((len(new_nodes) - n_old,) + old_vals.shape[1:])])
    inc = {}
    for e in new_elems:
        for v in e:
            if v >= n_old:
                inc.setdefault(int(v), set()).update(int(w) for w in e if w != v)
    for m in range(n_old, len(new_nodes)):
        nb = sorted(inc[m])
        x = new_nodes[m]
        found = False
        for i, a in enumerate(nb):
            for b in nb[i + 1:]:
                if a < m and b < m and np.allclose(0.5 * (new_nodes[a] + new_nodes[b]), x, atol=tol * 10):
                    if np.allclose(new_nodes[a], new_nodes[b], atol=tol):
                        continue              # coincident (slit) duplicates are not an edge
                    vals[m] = 0.5 * (vals[a] + vals[b]); found = True; break
            if found:
                break
        if not found:                         # fall back: nearest old node
            vals[m] = vals[int(np.argmin(np.linalg.norm(new_nodes[:n_old] - x, axis=1)))]
    return vals


def refine_model(model, marked):
    """Refine ``model`` where ``marked`` and transfer the committed state.
    Returns ``(new_model, n_new_elements)``."""
    mesh = Mesh(model.nodes.copy(), model.elems.copy(), dim=2)
    new_mesh, rec = refine_triangle_mesh_longest_edge(mesh, np.asarray(marked, bool))
    nodes, elems = new_mesh.nodes, np.asarray(new_mesh.elements, int)
    n_old = model.nn
    new = model.rebuilt(nodes, elems)
    U = _interp_new_nodes(nodes, elems, n_old, model.U.reshape(-1, 2)).ravel()
    new.U = U
    new.d = _interp_new_nodes(nodes, elems, n_old, model.d)
    new.d_prev = _interp_new_nodes(nodes, elems, n_old, model.d_prev)
    if hasattr(model, "d_pre"):                           # a crack from initialize_crack() must not heal
        new.d_pre = _interp_new_nodes(nodes, elems, n_old, model.d_pre)
    new.H = model.H[rec.parent_element].copy()
    return new, len(elems)


def _coarse_area(model, h_target):
    """Area of the elements that are larger than ``h_target``."""
    return float(model.detw.sum(axis=1)[element_size(model) > h_target].sum())


def run_adaptive(model, bc_fn, amplitudes, h_target, solver="staggered", seeds=(),
                 d_threshold=None, d_front=0.5, radius=None, max_passes=8,
                 initial_passes=6, **step_kw):
    """Displacement-controlled run with solution-driven refinement.

    ``bc_fn(nodes) -> (fixed_dofs, fixed_vals, load_dofs, pattern)`` rebuilds the
    boundary conditions on each new mesh (the dofs change when nodes are added).
    Returns ``(model, history)`` with ``amp, force, elastic, fracture, n_elements,
    refinements`` and the final (refined) model.  A ``RuntimeWarning`` is given once if more than half of the area that
    was coarse at the start has been refined: a uniform fine mesh is then faster.
    """
    hist = {k: [] for k in ("amp", "force", "elastic", "fracture", "n_elements", "iters")}
    hist["refinements"] = 0
    kw = dict(d_threshold=d_threshold, d_front=d_front, radius=radius, seeds=seeds)
    # initial refinement around the seeds (notch tip)
    for _ in range(initial_passes):
        mk = mark_for_damage(model, h_target, **kw)
        if not mk.any():
            break
        model, _ = refine_model(model, mk)
        hist["refinements"] += 1
    coarse, warned = _coarse_area(model, h_target), False
    for amp in amplitudes:
        for _ in range(max_passes):
            fixed, fv, load, pat = bc_fn(model.nodes)
            pd = np.concatenate([fixed, load])
            info = model.step(pd, np.concatenate([fv, amp * pat]), solver=solver,
                              commit=False, **step_kw)
            if not info["converged"]:
                raise RuntimeError(f"load step amp={amp:g} did not converge")
            trial = model.rebuilt(model.nodes, model.elems)
            trial.d = info["d"]
            mk = mark_for_damage(trial, h_target, **kw)
            if not mk.any():
                break
            model, _ = refine_model(model, mk)               # refine, restore committed state, redo
            hist["refinements"] += 1
            if not warned and _coarse_area(model, h_target) < 0.5 * coarse:
                warned = True
                warnings.warn("more than half of the coarse mesh has been refined; raise d_threshold or reduce radius, or use a "
                              "uniform mesh", RuntimeWarning, stacklevel=2)
        model.step(pd, np.concatenate([fv, amp * pat]), solver=solver, commit=True, **step_kw)
        f = model.assemble_u(model.U, model.d, want_K=False)
        hist["amp"].append(amp)
        hist["force"].append(float(f[load] @ pat))
        hist["elastic"].append(model.elastic_energy(model.U, model.d))
        hist["fracture"].append(model.fracture_energy(model.d))
        hist["n_elements"].append(len(model.elems))
        hist["iters"].append(info["iterations"])
    return model, {k: (np.array(v) if isinstance(v, list) else v) for k, v in hist.items()}
