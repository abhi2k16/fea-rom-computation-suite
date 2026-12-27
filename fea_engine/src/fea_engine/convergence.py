# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
convergence.py -- small helpers for mesh-convergence studies.

    from fea_engine import convergence as cv

    study = cv.run_study(lambda n: tip_deflection(n), resolutions=[8, 16, 32], exact=1.0)
    study.orders          # pairwise observed orders, e.g. [1.93, 1.98]
    study.order           # least-squares order over all points
    print(study)          # table of h, value, error, order

``resolutions`` are the mesh parameters you vary (elements per side); ``h`` defaults to ``1 / resolution``.
Without ``exact`` the error of each level is measured against the finest one (the finest level then has no
error and is left out of the order fit) -- good enough to see a rate, but a known solution is better.

Without any known solution, ``three_mesh_estimate`` finds order and limit from three meshes.  It cannot tell whether the limit is right.

A known solution can be made (method of manufactured solutions): choose a displacement field, compute the body force that belongs to
it, solve with this load and compare.

    force = lambda x: cv.manufactured_body_force(u, D, x)       # u(x) -> (n, dim) displacements, D = elasticity matrix
    system.F[:] = cv.body_load(mesh, element, force)            # then fix the boundary nodes at u and solve

References (methods in this module are adopted from)
----------------------------------------------------
- P. J. Roache (2002), Code verification by the method of manufactured solutions, Journal of Fluids Engineering 124, 4-10.
- K. Salari, P. Knupp (2000), Code verification by the method of manufactured solutions, Sandia report SAND2000-1444.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq


def pairwise_orders(h, errors):
    """Observed order between consecutive levels: ``log(e_i / e_{i+1}) / log(h_i / h_{i+1})``."""
    h = np.asarray(h, dtype=float)
    e = np.abs(np.asarray(errors, dtype=float))
    if h.shape != e.shape or h.ndim != 1 or len(h) < 2:
        raise ValueError("pairwise_orders needs two equal-length 1-D sequences with at least 2 entries.")
    if np.any(h <= 0) or np.any(e <= 0):
        raise ValueError("h and errors must be positive (an exactly zero error has no order).")
    return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])


def observed_order(h, errors):
    """Least-squares slope of ``log(error)`` against ``log(h)``."""
    h = np.asarray(h, dtype=float)
    e = np.abs(np.asarray(errors, dtype=float))
    if h.shape != e.shape or h.ndim != 1 or len(h) < 2:
        raise ValueError("observed_order needs two equal-length 1-D sequences with at least 2 entries.")
    if np.any(h <= 0) or np.any(e <= 0):
        raise ValueError("h and errors must be positive (an exactly zero error has no order).")
    return float(np.polyfit(np.log(h), np.log(e), 1)[0])


def richardson(h1, u1, h2, u2, order):
    """Extrapolate to ``h -> 0`` from two levels assuming ``u(h) = u0 + c h^order``."""
    r = (h1 / h2) ** order
    if r == 1.0:
        raise ValueError("richardson needs two different mesh sizes.")
    return (r * u2 - u1) / (r - 1.0)


def three_mesh_estimate(h, values):
    """Order and limit from the values on three meshes, without a known solution.

    Assumes ``u(h) = u0 + c h^p`` and returns ``(p, u0)``.  Raises ``ValueError`` if the values do not approach a limit from one side
    with shrinking steps; such meshes are too coarse, or the quantity has no limit.
    """
    h, v = np.asarray(h, dtype=float), np.asarray(values, dtype=float)
    if h.shape != (3,) or v.shape != (3,) or np.any(h <= 0) or len(set(h)) < 3:
        raise ValueError("three_mesh_estimate needs three different positive mesh sizes and three values.")
    o = np.argsort(-h)
    h, v = h[o], v[o]
    a, b = v[0] - v[1], v[1] - v[2]
    limit = np.log(h[0] / h[1]) / np.log(h[1] / h[2])                            # ratio of the steps as p -> 0
    if a * b <= 0 or a / b <= limit * (1 + 1e-9):
        raise ValueError("the values do not approach a limit steadily; no order can be estimated.")
    f = lambda p: np.log((h[0] ** p - h[1] ** p) / (h[1] ** p - h[2] ** p)) - np.log(a / b)
    hi = 1.0
    while f(hi) < 0:
        hi *= 2
    p = float(brentq(f, 1e-9, hi, xtol=1e-12))
    return p, float(richardson(h[1], v[1], h[2], v[2], p))


def manufactured_body_force(u, D, x, step=1e-2):
    """Body force ``b = -div(D eps(u))`` that makes the chosen displacement ``u`` an exact solution, at the points ``x`` (n, dim).

    ``u`` maps points (n, dim) to displacements (n, dim); ``D`` is the constant elasticity matrix, 3 x 3 (xx, yy, xy) or 6 x 6
    (xx, yy, zz, xy, yz, zx) with engineering shear strains.  Second derivatives come from central differences of sixth order;
    ``step`` should be about a hundredth of the length over which ``u`` changes.
    """
    x, D = np.atleast_2d(np.asarray(x, dtype=float)), np.asarray(D, dtype=float)
    d = x.shape[1]
    pairs = {2: ((0, 0), (1, 1), (0, 1)), 3: ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))}.get(d)
    if pairs is None or D.shape != (len(pairs),) * 2:
        raise ValueError("points (n, 2) with D 3 x 3 or points (n, 3) with D 6 x 6 expected.")
    shift, weight = np.array([-3, -2, -1, 1, 2, 3]), np.array([-1, 9, -45, 45, -9, 1]) / 60.0
    e = np.eye(d) * step
    H = np.zeros((d, d, len(x), d))                                              # H[i, j, :, a] = d2 u_a / dx_i dx_j
    for i in range(d):
        for j in range(i, d):
            if i == j:
                w2 = np.array([2, -27, 270, -490, 270, -27, 2]) / 180.0
                H[i, i] = sum(w * u(x + s * e[i]) for w, s in zip(w2, range(-3, 4))) / step ** 2
            else:
                H[i, j] = H[j, i] = sum(wa * wb * u(x + sa * e[i] + sb * e[j]) for wa, sa in zip(weight, shift)
                                        for wb, sb in zip(weight, shift)) / step ** 2
    b = np.zeros_like(x)
    for k, (i, j) in enumerate(pairs):                                          # stress component k acts on the faces i and j
        for face, comp in {(i, j), (j, i)}:
            for m, (p, q) in enumerate(pairs):
                b[:, comp] -= D[k, m] * (H[face, p][:, p] if p == q else H[face, p][:, q] + H[face, q][:, p])
    return b


def body_load(mesh, element, force, thickness=1.0, order=None):
    """Consistent nodal forces (n_nodes * dim,) of a body force per volume; ``force`` maps points (n, dim) to forces (n, dim).

    For quadrilaterals and bricks with displacement unknowns.  ``order`` = Gauss points per direction, by default one more than the
    element uses for its stiffness, so that the error of the load does not hide the error of the element.
    """
    from .elements.base import gauss_product
    el, X, E = element, np.asarray(mesh.nodes, dtype=float), np.asarray(mesh.elements)
    d = el.dim
    if (d, el.n_nodes) not in ((2, 4), (2, 8), (3, 8), (3, 20)) or el.dofs_per_node != d:
        raise ValueError("body_load supports 4- and 8-node quadrilaterals and 8- and 20-node bricks with displacement unknowns.")
    F, C = np.zeros((len(X), d)), X[E][:, :, :d]
    for point, w in zip(*gauss_product(order or el.gauss_order + 1, d)):
        N, dN = el.shape_and_derivs(point)
        det = np.linalg.det(np.einsum("ia,eaj->eij", dN, C))
        q = np.asarray(force(np.einsum("a,eaj->ej", N, C))) * (w * det * (thickness if d == 2 else 1.0))[:, None]
        for a in range(el.n_nodes):
            np.add.at(F, E[:, a], N[a] * q)
    return F.ravel()


@dataclass
class ConvergenceStudy:
    resolutions: np.ndarray
    h: np.ndarray
    values: np.ndarray
    errors: np.ndarray
    orders: np.ndarray = field(default=None)
    order: float = float("nan")
    reference: float = float("nan")

    def __str__(self):
        rows = ["  n        h          value          error      order"]
        for i, (n, h, v, e) in enumerate(zip(self.resolutions, self.h, self.values, self.errors)):
            o = "" if i == 0 or self.orders is None or i - 1 >= len(self.orders) else f"{self.orders[i - 1]:7.2f}"
            rows.append(f"{n:>3}  {h:10.4g}  {v:14.8g}  {e:12.4e}  {o}")
        rows.append(f"fitted order {self.order:.3f}")
        return "\n".join(rows)


def run_study(fn, resolutions, exact=None, h_of=None):
    """Evaluate ``fn(resolution)`` on each resolution and return a :class:`ConvergenceStudy`."""
    res = np.asarray(list(resolutions))
    if len(res) < 2:
        raise ValueError("run_study needs at least two resolutions.")
    if np.any(np.diff(res) == 0):
        raise ValueError("resolutions must be distinct.")
    h = np.array([h_of(r) if h_of else 1.0 / r for r in res], dtype=float)
    vals = np.array([float(fn(r)) for r in res])
    if exact is None:
        ref = vals[np.argmin(h)]
        err = np.abs(vals - ref)
        keep = err > 0
    else:
        ref = float(exact)
        err = np.abs(vals - ref)
        keep = err > 0
    if keep.sum() >= 2:
        order = observed_order(h[keep], err[keep])
        orders = pairwise_orders(h[keep], err[keep])
    else:
        order, orders = float("nan"), np.array([])
    return ConvergenceStudy(res, h, vals, err, orders, order, ref)
