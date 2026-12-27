# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
mesh_optimization.py -- refine a triangle mesh until a quality or
ZZ1 (relative energy) criterion is met.

This is a thin loop around the existing Rivara longest-edge bisection
in adaptivity.py. The difference from adaptive_refine_solve() is the
criterion: here it is any callable

    criterion(mesh) -> (converged: bool, error_e: ndarray)

so a mesh can be improved from element quality alone (no solve) or
from a ZZ1 energy-error indicator after a plane-stress solve. Higher
error_e is refined first (fixed-fraction marking).

Scope: Tri3 only. There is no CAD remesh -- new nodes are edge
midpoints of the current triangulation, or lie on a given boundary
(``boundary=arc_boundary(...)``). ``swap_edges`` improves the shape
without new elements and should come before quality refinement. Quality and ZZ1 are original
implementations for this package (Zienkiewicz & Zhu 1987 for the
recovery idea; the aspect-ratio formula is the standard 4*sqrt(3)*A /
(a^2+b^2+c^2) equilateral-normalized measure).

References (methods in this module are adopted from):
  - O. C. Zienkiewicz, J. Z. Zhu (1987), "A simple error estimator
    and adaptive procedure for practical engineering analysis",
    Int. J. Numer. Meth. Engng 24(2)
  - M.-C. Rivara (1984), "Algorithms for refining triangular grids
    suitable for adaptive and multigrid techniques",
    Int. J. Numer. Meth. Engng 20(4)
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np

from .adaptivity import (
    refine_triangle_mesh_longest_edge,
    zz_recovery_estimator,
)


def split_quads_to_tri3(mesh, diagonal="first"):
    """Return a Tri3 Mesh. Quad4 cells are split on the (0, 2) diagonal
    (``diagonal="first"``) or each on its shorter one (``"short"``);
    a mesh that is already triangles is copied."""
    if diagonal not in ("first", "short"):
        raise ValueError("split_quads_to_tri3: diagonal must be 'first' or 'short'")
    from .mesh import Mesh
    nodes = np.asarray(mesh.nodes, float).copy()
    elems = np.asarray(mesh.elements, int)
    if elems.ndim != 2:
        raise ValueError("split_quads_to_tri3: elements must be a 2-D array")
    if elems.shape[1] == 3:
        return Mesh(nodes, elems.copy(), dim=2)
    if elems.shape[1] != 4:
        raise ValueError(
            f"split_quads_to_tri3: expected 3 or 4 nodes per element, "
            f"got {elems.shape[1]}"
        )
    tris = np.empty((2 * len(elems), 3), dtype=int)
    tris[0::2] = elems[:, [0, 1, 2]]
    tris[1::2] = elems[:, [0, 2, 3]]
    if diagonal == "short":
        x = nodes[elems]
        k = np.flatnonzero(np.linalg.norm(x[:, 1] - x[:, 3], axis=1) < (1 - 1e-12) * np.linalg.norm(x[:, 0] - x[:, 2], axis=1))
        tris[2 * k], tris[2 * k + 1] = elems[k][:, [0, 1, 3]], elems[k][:, [1, 2, 3]]
    return Mesh(nodes, tris, dim=2)


def signed_element_areas(mesh):
    """Signed area of every triangle (positive for CCW). Shape (n_elements,)."""
    x = np.asarray(mesh.nodes, float)[np.asarray(mesh.elements, int)]
    if x.shape[1] != 3:
        raise ValueError("signed_element_areas: triangles only")
    return 0.5 * (
        (x[:, 1, 0] - x[:, 0, 0]) * (x[:, 2, 1] - x[:, 0, 1])
        - (x[:, 2, 0] - x[:, 0, 0]) * (x[:, 1, 1] - x[:, 0, 1])
    )


def element_areas(mesh):
    """Positive area of every triangle. Shape (n_elements,)."""
    return np.abs(signed_element_areas(mesh))


def element_quality(mesh, criteria="aspect"):
    """Per-element triangle quality in [0, 1]. Equilateral is 1.

    criteria
      ``aspect`` -- 4 * sqrt(3) * area / (a^2 + b^2 + c^2)
      ``radius`` -- 2 r / R  (inradius over circumradius, same peak)
      ``angle``  -- min corner angle / 60 degrees (clipped to 1)

    Inverted (non-positive signed area) elements score 0.
    """
    elems = np.asarray(mesh.elements, int)
    if elems.shape[1] != 3:
        raise ValueError("element_quality: triangles only")
    x = np.asarray(mesh.nodes, float)[elems]
    a = np.linalg.norm(x[:, 1] - x[:, 0], axis=1)
    b = np.linalg.norm(x[:, 2] - x[:, 1], axis=1)
    c = np.linalg.norm(x[:, 0] - x[:, 2], axis=1)
    signed = signed_element_areas(mesh)
    area = np.abs(signed)
    q = np.zeros(len(elems))
    valid = signed > 0.0
    if criteria == "aspect":
        denom = a * a + b * b + c * c
        ok = valid & (denom > 0.0)
        q[ok] = 4.0 * np.sqrt(3.0) * area[ok] / denom[ok]
    elif criteria == "radius":
        # r = A/s, R = abc/(4A) => 2r/R = 8 A^2 / (abc s); equilateral is 1.
        s = 0.5 * (a + b + c)
        prod = a * b * c
        ok = valid & (prod > 0.0) & (s > 0.0)
        q[ok] = 8.0 * area[ok] ** 2 / (prod[ok] * s[ok])
    elif criteria == "angle":
        from .mesh import min_angles
        ang = min_angles(mesh.nodes, elems)
        q[valid] = np.clip(ang[valid] / 60.0, 0.0, 1.0)
    else:
        raise ValueError(
            f"element_quality: unknown criteria={criteria!r} "
            "(use 'aspect', 'radius', or 'angle')"
        )
    return np.clip(q, 0.0, 1.0)


def swap_edges(mesh, groups=None, max_pass=50):
    """Better triangles from the same nodes: swap the common edge of two triangles for the other diagonal of their quadrilateral
    whenever the worse of the two triangles becomes better (mean ratio of ``element_quality``).

    No node moves and the number of triangles stays.  ``groups`` (one label per element, for example the material) keeps edges between
    different groups; the labels stay valid for the returned mesh.  Returns ``(mesh, number of swaps)``.
    """
    from .mesh import Mesh
    X, T = np.asarray(mesh.nodes, float), np.asarray(mesh.elements, int).copy()
    if T.shape[1] != 3:
        raise ValueError("swap_edges: triangles only")
    g = np.zeros(len(T), int) if groups is None else np.unique(np.asarray(groups), return_inverse=True)[1]

    def q(a, b, c):
        u, v, w = X[b] - X[a], X[c] - X[a], X[c] - X[b]
        return 2 * np.sqrt(3.0) * (u[0] * v[1] - u[1] * v[0]) / (u @ u + v @ v + w @ w)

    count = 0
    for _ in range(max_pass):
        owner, touched, swaps = {}, set(), 0
        for t, tri in enumerate(T):
            for i in range(3):
                owner.setdefault(frozenset((int(tri[i]), int(tri[(i + 1) % 3]))), []).append((t, i))
        for pair in owner.values():
            if len(pair) != 2:
                continue
            (s, i), (t, j) = pair
            if s in touched or t in touched or g[s] != g[t]:
                continue
            a, b, c, d = (int(v) for v in (T[s, i], T[s, (i + 1) % 3], T[s, (i + 2) % 3], T[t, (j + 2) % 3]))
            if min(q(a, d, c), q(d, b, c)) > min(q(a, b, c), q(b, a, d)) + 1e-12:
                T[s], T[t] = (a, d, c), (d, b, c)
                touched.update((s, t))
                swaps += 1
        count += swaps
        if not swaps:
            break
    return Mesh(X.copy(), T, dim=2), count


def quality_criterion(mesh, criteria="aspect", quality=0.8, ratio=0.6):
    """Quality stopping rule for optimize_mesh.

    Converged when at least ``ratio`` of elements have quality >=
    ``quality``. The per-element indicator is max(0, quality - q_e)
    so poor elements are marked first.

    Returns (converged, error_e).
    """
    q = element_quality(mesh, criteria=criteria)
    frac = float(np.mean(q >= quality)) if len(q) else 1.0
    err = np.clip(quality - q, 0.0, None)
    return frac >= ratio, err


def make_quality_criterion(criteria="aspect", quality=0.8, ratio=0.6):
    """criterion(mesh) factory wrapping quality_criterion()."""

    def criterion(mesh):
        return quality_criterion(
            mesh, criteria=criteria, quality=quality, ratio=ratio
        )

    return criterion


def zz1_error(mesh, elem_formulation, D, U, thickness=1.0):
    """Relative energy error of raw vs nodally recovered stress (ZZ1).

    Let W_e = (thickness * area_e / 2) * sigma_h : D^{-1} : sigma_h
    and W*_e the same with the element-averaged recovered stress
    sigma* (area-weighted nodal recovery from zz_recovery_estimator).
    Then

        global_err = |sum W_e - sum W*_e| / sum W_e
        error_e    = |W*_e - W_e| / sum W_e

    Returns (global_err, error_e). Uniform stress gives both ~ 0.

    global_err is a relative *energy*, close to the square of the relative
    error in the energy norm: 0.05 means an error of about 22 %. See
    ``make_zz_criterion`` for the classical estimate of the error itself.
    """
    _, sigma_h, sigma_star = zz_recovery_estimator(
        mesh, elem_formulation, D, U
    )
    Dinv = np.linalg.inv(np.asarray(D, float))
    areas = element_areas(mesh)
    sigs = sigma_star[np.asarray(mesh.elements, int)].mean(axis=1)
    W_e = 0.5 * thickness * areas * np.einsum(
        "ei,ij,ej->e", sigma_h, Dinv, sigma_h
    )
    Ws_e = 0.5 * thickness * areas * np.einsum(
        "ei,ij,ej->e", sigs, Dinv, sigs
    )
    W = float(np.sum(W_e))
    n = len(W_e)
    if W <= 0.0:
        return 0.0, np.zeros(n)
    global_err = abs(W - float(np.sum(Ws_e))) / W
    return float(global_err), np.abs(Ws_e - W_e) / W


def make_zz1_criterion(setup_fn, D, elem_formulation=None, thickness=1.0,
                       threshold=0.05, verbose=False):
    """criterion(mesh) that solves plane stress then applies zz1_error.

    setup_fn(fesystem, mesh) must apply BCs and loads on every mesh
    (node ids change after refinement). Converged when the global
    ZZ1 error is strictly below ``threshold``.
    """
    from .elements import Tri3PlaneStress
    from .solver import FESystem

    if elem_formulation is None:
        elem_formulation = Tri3PlaneStress()

    def criterion(mesh):
        fs = FESystem(
            mesh, elem_formulation, thickness=thickness, sparse=False
        )
        fs.assemble_stiffness(D)
        setup_fn(fs, mesh)
        U = fs.solve_static()
        err, err_e = zz1_error(
            mesh, elem_formulation, D, U, thickness=thickness
        )
        if verbose:
            print(
                f"  ZZ1 relative energy error = {100.0 * err:.4f} %  "
                f"(n_elements={len(mesh.elements)})"
            )
        return bool(err < threshold), err_e

    return criterion


def zz_relative_error(mesh, elem_formulation, D, U):
    """Classical estimate of Zienkiewicz and Zhu: relative error in the energy norm, and the error of each element.

    ``eta = |e*| / sqrt(|u_h|^2 + |e*|^2)`` with ``|e*|^2 = sum eta_e^2`` from ``adaptivity.zz_recovery_estimator``.
    Returns ``(eta, eta_e)``."""
    eta_e, s, _ = zz_recovery_estimator(mesh, elem_formulation, D, U)
    u2 = float(np.sum(element_areas(mesh) * np.einsum("ei,ij,ej->e", s, np.linalg.inv(np.asarray(D, float)), s)))
    e2 = float(np.sum(eta_e ** 2))
    return (np.sqrt(e2 / (u2 + e2)) if u2 + e2 > 0 else 0.0), eta_e


def make_zz_criterion(setup_fn, D, elem_formulation=None, thickness=1.0, threshold=0.05):
    """criterion(mesh) for ``optimize_mesh``: solve, then the classical estimate of ``zz_relative_error``.

    ``threshold`` is a relative error in the energy norm, 0.05 = 5 %.  ``setup_fn(system, mesh)`` applies supports and loads on every mesh.
    The system is assembled and solved with sparse matrices."""
    from .elements import Tri3PlaneStress
    from .solver import FESystem
    el = Tri3PlaneStress() if elem_formulation is None else elem_formulation

    def criterion(mesh):
        fs = FESystem(mesh, el, thickness=thickness, sparse=True)
        fs.assemble_stiffness(D)
        setup_fn(fs, mesh)
        eta, eta_e = zz_relative_error(mesh, el, D, fs.solve_static())
        return bool(eta < threshold), eta_e

    return criterion


def perturb_interior_nodes(mesh, amplitude=0.25, rng=None):
    """Move interior nodes by a random fraction of the mean edge length.

    Boundary nodes stay put. Used to manufacture a poor-quality mesh
    for the quality-driven example. ``rng`` is a seed or Generator.
    """
    from .mesh import Mesh
    rng = np.random.default_rng(rng)
    nodes = np.asarray(mesh.nodes, float).copy()
    boundary = mesh.compute_boundary_mask(store_as=None)
    interior = np.where(~boundary)[0]
    elems = np.asarray(mesh.elements, int)
    if interior.size == 0:
        return Mesh(nodes, elems.copy(), dim=int(mesh.dim))
    x = nodes[elems]
    h = float(np.mean(np.linalg.norm(x[:, 1] - x[:, 0], axis=1)))
    shift = amplitude * h * rng.uniform(
        -1.0, 1.0, size=(interior.size, nodes.shape[1])
    )
    nodes[interior] += shift
    return Mesh(nodes, elems.copy(), dim=int(mesh.dim))


def optimize_mesh(mesh, criterion, *, max_iter=20, fraction=0.3,
                  min_marked=1, verbose=False, boundary=None):
    """Refine until criterion(mesh)[0] is True, or ``max_iter`` is reached.

    criterion(mesh) -> (converged, error_e) with error_e shaped
    (n_elements,). Among elements with positive error_e, the worst
    ``fraction`` by count are bisected (Rivara). Zero-error elements
    are never marked. Stops early if fewer than ``min_marked``
    elements have positive error. ``boundary`` places new nodes of a
    curved outline, see ``adaptivity.arc_boundary``.

    Returns (mesh, history) where history is a list of dicts, one per
    evaluated mesh (including the initial one): iteration, mesh,
    error_e, converged, n_elements, n_nodes.
    """
    history = []
    current = mesh
    for it in range(max_iter + 1):
        done, err = criterion(current)
        err = np.asarray(err, float).reshape(-1)
        if err.shape[0] != len(current.elements):
            raise ValueError(
                "optimize_mesh: criterion error_e length "
                f"{err.shape[0]} != n_elements {len(current.elements)}"
            )
        history.append({
            "iteration": it,
            "mesh": current,
            "error_e": err.copy(),
            "converged": bool(done),
            "n_elements": len(current.elements),
            "n_nodes": len(current.nodes),
        })
        if verbose:
            print(
                f"  iter {it}: n_elements={len(current.elements)}  "
                f"converged={bool(done)}  "
                f"max error_e={float(np.max(err)) if err.size else 0.0:.4e}"
            )
        if done or it == max_iter:
            break
        if err.size == 0 or float(np.max(err)) <= 0.0:
            break
        # Only elements with positive error are eligible. A fixed
        # fraction of the *whole* mesh would keep splitting already-good
        # triangles and explode the element count.
        n_pos = int(np.count_nonzero(err > 0.0))
        if n_pos < min_marked:
            break
        n_mark = max(min_marked, int(np.ceil(fraction * n_pos)))
        n_mark = min(n_mark, n_pos)
        order = np.argsort(err)[::-1]
        marked = np.zeros(len(err), dtype=bool)
        marked[order[:n_mark]] = True
        current, _ = refine_triangle_mesh_longest_edge(current, marked, boundary=boundary)
    return current, history
