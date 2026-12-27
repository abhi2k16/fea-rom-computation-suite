# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch02_window.py -- the model problem of Chapter 2 (meshes), version 4: skin around a fuselage window with rounded corners.

A quarter of a flat square is computed.  x along the fuselage, y around it.  Sizes of the window from Atkinson, Winkworth and Norris (1962),
size of the square our own.  Stresses relative to the hoop stress away from the window; units mm.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl

from fea_engine import D_plane_stress, FESystem, Material, Quad4PlaneStress, Quad8PlaneStress
from fea_engine.adaptivity import arc_boundary, fixed_fraction_marking, refine_triangle_mesh_longest_edge
from fea_engine.grading import geometric_partition, graded_partition
from fea_engine.mesh import Mesh
from fea_engine.mesh_optimization import split_quads_to_tri3

INCH = 25.4
A, B, R, W = 8.3 * INCH, 7.0 * INCH, 3.0 * INCH, 600.0                          # half width, half height, corner radius of the window; half square
HOOP, AXIAL = 1.0, 0.5
C = np.array([A - R, B - R])                                                    # centre of the corner arc
D = np.asarray(D_plane_stress(Material(E=1.0, nu=0.3, rho=1.0)))
DI = np.linalg.inv(D)


def outline(t):
    """Points of the window edge, t = 0 on the x axis to 1 on the y axis; one third each for side, corner and top, so that a mesh with
    3k elements has nodes where the arc begins and ends."""
    t = 3 * np.asarray(t, float); X = np.zeros((len(t), 2)); i, k = t <= 1, t > 2; j = ~i & ~k; p = np.pi / 2 * (t[j] - 1)
    X[i] = np.c_[np.full(i.sum(), A), t[i] * (B - R)]; X[j] = C + R * np.c_[np.cos(p), np.sin(p)]; X[k] = np.c_[(3 - t[k]) * (A - R), np.full(k.sum(), B)]; return X


def quads(nr, nt, law=("power", 1.0), quadratic=False, straight=False):
    """nr elements from the window to the outer edge, nt (a multiple of 6) around the quarter window.  ``straight``: midside nodes on the chords."""
    if nt % 6:
        raise ValueError("nt must be a multiple of 6")
    q = 2 if quadratic else 1; t = np.linspace(0, 1, q * nt + 1); I = outline(t); k = q * (nt // 2)
    if straight:
        I[1::2] = (I[:-1:2] + I[2::2]) / 2
    O = np.r_[np.c_[np.full(k + 1, W), np.linspace(0, W, k + 1)], np.c_[np.linspace(W, 0, q * nt - k + 1)[1:], np.full(q * nt - k, W)]]
    rad = graded_partition(0, 1, nr, law[1]) if law[0] == "power" else geometric_partition(0, 1, nr, law[1]); s = np.interp(np.arange(q * nr + 1) / q, np.arange(nr + 1), rad)
    X = (I[None] * (1 - s)[:, None, None] + O[None] * s[:, None, None]).reshape(-1, 2); X[np.abs(X) < 1e-9] = 0; idx = np.arange(len(X)).reshape(q * nr + 1, -1); loc = [(0, 0), (1, 0), (1, 1), (0, 1)] + ([(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)] if quadratic else [])
    i, j = [v.ravel() for v in np.meshgrid(np.arange(nr), np.arange(nt), indexing="ij")]; E = np.stack([idx[(q * (i + u)).astype(int), (q * (j + v)).astype(int)] for u, v in loc], 1); used, back = np.unique(E, return_inverse=True)
    return Mesh(X[used], back.reshape(E.shape), 2)


def triangles(nr, nt, law=("power", 1.0)):
    return split_quads_to_tri3(quads(nr, nt, law), "short")


def supports(X):
    return np.r_[2 * np.flatnonzero(X[:, 0] < 1e-7), 2 * np.flatnonzero(X[:, 1] < 1e-7) + 1]


def pull(X, quadratic=False):
    """Nodal forces of the uniform tension on the two outer edges."""
    F = np.zeros(X.size)
    for ax, t in ((0, AXIAL), (1, HOOP)):
        n = np.flatnonzero(X[:, ax] > W - 1e-7); n = n[np.argsort(X[n, 1 - ax])]; y = X[n, 1 - ax]
        if quadratic:
            for i in range(0, len(n) - 2, 2):
                F[2 * n[i:i + 3] + ax] += t * np.array([1, 4, 1]) / 6 * (y[i + 2] - y[i])
        else:
            h = np.diff(y); np.add.at(F, 2 * n[:-1] + ax, t * h / 2); np.add.at(F, 2 * n[1:] + ax, t * h / 2)
    return F


def mises(s):
    return np.sqrt(s[..., 0] ** 2 - s[..., 0] * s[..., 1] + s[..., 1] ** 2 + 3 * s[..., 2] ** 2)


def solve_quads(mesh, quadratic=False):
    """Peak von Mises stress at the corner nodes of the first ring of elements, work of the load, place of the peak, displacements."""
    el = Quad8PlaneStress() if quadratic else Quad4PlaneStress(); X, E = mesh.nodes, mesh.elements; s = FESystem(mesh, el, sparse=True); s.assemble_stiffness(D); K = s.K.tocsr(); F = pull(X, quadratic); f = np.setdiff1d(np.arange(X.size), supports(X)); u = np.zeros(X.size); u[f] = sl.spsolve(K[f][:, f].tocsc(), F[f]); peak, at = 0.0, None
    ring = np.flatnonzero(np.isclose(distance(X[E[:, 0]]), 0, atol=1e-6) & np.isclose(distance(X[E[:, 3]]), 0, atol=1e-6))
    for e in ring:
        d = np.stack([2 * E[e], 2 * E[e] + 1], -1).ravel()
        for c, k in (((-1, -1), 0), ((-1, 1), 3)):
            v = float(mises(D @ el.B_matrix(c, X[E[e]])[0] @ u[d]))
            if v > peak:
                peak, at = v, X[E[e, k]]
    return peak, float(F @ u), at, u


def distance(X):
    """Distance of points from the window edge (zero on it)."""
    v = X - C; corner = (v > 0).all(axis=1); return np.where(corner, np.abs(np.hypot(*v.T) - R), np.where(v[:, 1] <= 0, np.abs(X[:, 0] - A), np.abs(X[:, 1] - B)))


def t3(X, E):
    x = X[E]; b = x[:, [1, 2, 0], 1] - x[:, [2, 0, 1], 1]; c = x[:, [2, 0, 1], 0] - x[:, [1, 2, 0], 0]; area = 0.5 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]); G = np.zeros((len(E), 3, 6)); G[:, 0, 0::2] = b; G[:, 1, 1::2] = c; G[:, 2, 0::2] = c; G[:, 2, 1::2] = b; return area, G / (2 * area[:, None, None])


def solve_triangles(mesh, F=None, fixed=None, D=D):
    """Element stresses, work of the load, displacements; vectorised, same result as the elements of the package."""
    X, E = mesh.nodes, mesh.elements; area, G = t3(X, E); F = pull(X) if F is None else F; fixed = supports(X) if fixed is None else fixed; K = np.einsum("eki,kl,elj,e->eij", G, D, G, area); d = np.stack([2 * E, 2 * E + 1], -1).reshape(-1, 6); K = sp.csr_matrix((K.ravel(), (np.repeat(d, 6, 1).ravel(), np.tile(d, (1, 6)).ravel())), (X.size,) * 2); f = np.setdiff1d(np.arange(X.size), fixed); u = np.zeros(X.size); u[f] = sl.spsolve(K[f][:, f].tocsc(), F[f]); return np.einsum("ij,ejk,ek->ei", D, G, u[d]), float(F @ u), u


def estimate(mesh, s, Di=DI):
    """Classical estimate: relative error in the energy norm and squared error of each element (as fea_engine.adaptivity.zz_recovery_estimator);
    third value: the energy difference of mesh_optimization.zz1_error."""
    X, E = mesh.nodes, mesh.elements; area = t3(X, E)[0]; w = np.zeros(len(X)); S = np.zeros((len(X), 3))
    for i in range(3):
        np.add.at(w, E[:, i], area); np.add.at(S, E[:, i], area[:, None] * s)
    m = (S / w[:, None])[E].mean(axis=1); q = lambda a: np.einsum("ei,ij,ej,e->e", a, Di, a, area); e2, u2 = q(m - s), q(s).sum(); return float(np.sqrt(e2.sum() / (u2 + e2.sum()))), e2, float(abs(q(m).sum() - u2) / u2)


def refine(first, passes, on_arc, limit, fraction=0.25):
    """Solve, estimate, refine; ``on_arc``: new nodes on the true corner."""
    m, out = first, []
    for _ in range(passes + 1):
        s, work, u = solve_triangles(m); eta, e2, _ = estimate(m, s); v = mises(s); k = int(np.argmax(v)); out.append(dict(mesh=m, s=s, dofs=m.nodes.size, peak=float(v[k]), work=work, eta=eta, at=m.nodes[m.elements[k]].mean(axis=0).tolist()))
        if m.nodes.size > limit:
            break
        m, _ = refine_triangle_mesh_longest_edge(m, fixed_fraction_marking(np.sqrt(e2), fraction), boundary=arc_boundary([(C, R)]) if on_arc else None)
    return out
