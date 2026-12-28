# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch06_leaf.py -- the two parts of Chapter 7 (computing time, file ch06 since version 3), version 4.

Leaf spring of a landing gear, 20-node bricks, large deflection; solid block under a pressed area, 8-node bricks, small deformation.  Units mm, N,
MPa.  ``analyse`` runs a load-controlled Newton solution of the leaf and measures where the time goes.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import time

import numpy as np

import fea_engine.nonlinear_solver as nls
from fea_engine import D_solid3d, FESystem, Material
from fea_engine.elements import Hex20SolidTL, Hex8Solid3D
from fea_engine.mesh import Mesh, box_mesh

LENGTH, WIDTH, THICK, ANGLE, LOAD = 900.0, 100.0, 16.0, 50.0, 6000.0
STEEL = np.asarray(D_solid3d(Material(E=190e3, nu=0.29, rho=7.8e-9)))
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
CORNERS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]


def leaf_mesh(nl, nw, nt, thick=THICK):
    """Curved leaf, clamped at x = 0, with nl x nw x nt elements; also the nodes of the loaded end."""
    q = [2 * nl, 2 * nw, 2 * nt]; I = np.stack(np.meshgrid(*[np.arange(k + 1) for k in q], indexing="ij"), -1).reshape(-1, 3); number = lambda a: np.ravel_multi_index(a.T, [k + 1 for k in q])
    loc = np.array([[2 * v for v in c] for c in CORNERS] + [[CORNERS[a][k] + CORNERS[b][k] for k in range(3)] for a, b in EDGES]); first = 2 * np.stack(np.meshgrid(*[np.arange(k) for k in (nl, nw, nt)], indexing="ij"), -1).reshape(-1, 3); E = np.stack([number(first + v) for v in loc], 1)
    s = I / np.array(q); R = LENGTH / np.radians(ANGLE); a = s[:, 0] * np.radians(ANGLE); r = R + (s[:, 2] - 0.5) * thick; X = np.c_[r * np.sin(a), (s[:, 1] - 0.5) * WIDTH, r * np.cos(a) - R]; used, back = np.unique(E, return_inverse=True); return Mesh(X[used], back.reshape(E.shape), 3), np.flatnonzero(s[used, 0] > 1 - 1e-12)


def leaf(size, thick=THICK, load=LOAD, sparse=True):
    mesh, tip = leaf_mesh(*size, thick); s = FESystem(mesh, Hex20SolidTL(), sparse=sparse); s.fix_dofs(np.flatnonzero(mesh.nodes[:, 0] < 1e-6), [0, 1, 2]); s.add_nodal_force(tip, 2, load); return s, tip


def analyse(size, batched, sparse, order=False, steps=5, **case):
    """Newton solution; seconds for forces, tangents, factorization with solution, and in total, and the displacement of the loaded end."""
    s, tip = leaf(size, sparse=sparse, **case); s.batched = batched; t = dict(force=0.0, tangent=0.0, solve=0.0); n = dict(force=0, tangent=0, solve=0)
    def timed(name, fn):
        def go(*a, **k):
            t0 = time.perf_counter(); out = fn(*a, **k); t[name] += time.perf_counter() - t0; n[name] += 1; return out
        return go
    s.assemble_internal_force = timed("force", s.assemble_internal_force); s.assemble_tangent_stiffness = timed("tangent", s.assemble_tangent_stiffness); keep = nls._factor_free
    def factor(*a, **k):
        t0 = time.perf_counter(); go = keep(*a, **k); t["solve"] += time.perf_counter() - t0; n["solve"] += 1; return timed("solve", go)
    nls._factor_free = factor; t0 = time.perf_counter()
    try:
        kw = dict(lu_ordering=s.equation_ordering()) if order else {}; U = np.asarray(nls.solve_nonlinear_static(s, STEEL, n_steps=steps, tol=1e-7, max_iter=30, sparse_tangent=sparse, **kw)[1])
    finally:
        nls._factor_free = keep
    total = time.perf_counter() - t0; u = (U[-1] if U.ndim == 2 else U).reshape(-1, 3); return dict(t, total=total, count=n["tangent"], unknowns=len(s.free_dofs), elements=len(s.mesh.elements), tip=u[tip].mean(axis=0).tolist()), u, s


def case(job):
    """Deflection of the end for one design; used by a pool of processes."""
    thick, load = job; r, _, _ = analyse((20, 3, 1), True, True, thick=thick, load=load); return r["tip"][2]


def block(n, side=100.0):
    """Cube of n^3 bricks standing on a fixed base and pressed on a quarter of its top."""
    m = box_mesh(side, side, side, n, n, n); X = m.nodes; s = FESystem(m, Hex8Solid3D(), sparse=True); s.assemble_stiffness(STEEL, vectorized=True); s.fix_dofs(np.flatnonzero(X[:, 2] < 1e-9), [0, 1, 2]); top = np.flatnonzero((X[:, 2] > side - 1e-9) & (X[:, 0] <= side / 2 + 1e-9) & (X[:, 1] <= side / 2 + 1e-9)); s.add_nodal_force(top, 2, -50e3); return s
