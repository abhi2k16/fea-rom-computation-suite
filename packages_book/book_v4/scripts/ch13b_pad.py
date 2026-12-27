# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch13b_pad.py -- the model problem of Chapter 18 (reduced contact, file ch13b since version 3): a rigid roller pressed into an elastic pad.

Class Pad: plane strain, four-node elements, bottom fixed, every free node of the top may touch the roller.  Class Block: the same in three
dimensions, a ball on a block of eight-node bricks.  Both give K, B, the obstacle c for a position and a depth, and the full solution.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl

from fea_engine import D_plane_strain, FESystem, Material, elements as el
from fea_engine.contact_solvers import solve_contact_newton, solve_contact_static_sparse
from fea_engine.material import D_solid3d
from fea_engine.mesh import box_mesh, rectangle_mesh

E, NU, RAD = 10.0, 0.3, 20.0                                                    # N/mm2, -, mm (radius of roller and ball)
L, H = 120.0, 30.0                                                              # mm


class _Contact:
    def _finish(self, f, top, normal, dim):
        f.assemble_stiffness(self.D); self.sys, self.free = f, np.asarray(f.free_dofs); K = sp.csr_matrix(f.K)[self.free][:, self.free]; self.K = sp.csc_matrix((K + K.T) / 2); self.n, self.m = len(self.free), len(top); self.top = top; pos = np.searchsorted(self.free, dim * top + normal); self.B = sp.csr_matrix((-np.ones(self.m), (np.arange(self.m), pos)), (self.m, self.n)); self.f = np.zeros(self.n); self._lu = None

    @property
    def lu(self):
        if self._lu is None:
            self._lu = sl.splu(self.K)
        return self._lu

    def solve(self, *p):
        t = time.perf_counter(); r = solve_contact_static_sparse(self.K, self.f, self.B, self.c(*p)); self.t = time.perf_counter() - t; return r.u, r.lam

    def static_modes(self, W=None):
        """Displacements caused by the force vectors W on the contact nodes (by unit forces if W is None)."""
        F = self.B.T.toarray() if W is None else np.asarray(self.B.T @ W); return self.lu.solve(F)


class Pad(_Contact):
    def __init__(self, nx=120, ny=30):
        m = self.mesh = rectangle_mesh(L, H, nx, ny); X = m.nodes; self.D = D_plane_strain(Material(E=E, nu=NU)); f = FESystem(m, el.Quad4PlaneStress(), thickness=1.0, sparse=True); f.fix_dofs(np.flatnonzero(X[:, 1] < 1e-9), [0, 1]); top = np.flatnonzero(X[:, 1] > H - 1e-9); top = top[np.argsort(X[top, 0])]; self.x = X[top, 0]; self._finish(f, top, 1, 2)

    def c(self, x0, d):
        """The top must lie at least c below its rest position: a parabola for the roller."""
        return np.maximum(d - (self.x - x0) ** 2 / (2 * RAD), -5.0)


class Block(_Contact):
    def __init__(self, n=40, nz=8, side=60.0, h=20.0):
        m = self.mesh = box_mesh(side, side, h, n, n, nz); X = m.nodes; f = FESystem(m, el.Hex8Solid3D(), sparse=True); self.D = D_solid3d(Material(E=E, nu=NU)); f.fix_dofs(np.flatnonzero(X[:, 2] < 1e-9), [0, 1, 2]); top = np.flatnonzero(X[:, 2] > h - 1e-9); self.xy = X[top, :2]; self._finish(f, top, 2, 3)

    def c(self, x0, y0, d):
        return np.maximum(d - ((self.xy - (x0, y0)) ** 2).sum(axis=1) / (2 * RAD), -5.0)


class PadTL(Pad):
    """The same pad with large displacements (total-Lagrangian elements, linear law between Green strain and second Piola-Kirchhoff stress)."""

    def __init__(self, nx=120, ny=30):
        super().__init__(nx, ny); self.g = FESystem(self.mesh, el.Quad4PlaneStressTL(), thickness=1.0, sparse=True); self.g.batched = True; self.N = 2 * len(self.mesh.nodes); self.dofs = np.stack([2 * self.mesh.elements, 2 * self.mesh.elements + 1], -1).reshape(-1, 8)

    def lift(self, u):
        z = np.zeros((self.N,) + np.shape(u)[1:]); z[self.free] = u; return z

    def force(self, u):
        return np.asarray(self.g.assemble_internal_force(self.lift(u), self.D, thickness=1.0))[self.free]

    def tangent(self, u):
        return sp.csc_matrix(sp.csr_matrix(self.g.assemble_tangent_stiffness(self.lift(u), self.D, sparse=True, thickness=1.0))[self.free][:, self.free])

    def ef(self, e, u):
        return self.g.element_forces_local(e, u, self.D, vectorized=True, thickness=1.0)

    def et(self, e, u):
        return self.g.element_tangents_local(e, u, self.D, vectorized=True, thickness=1.0)

    def solve_tl(self, x0, d, steps=(0.34, 0.67, 1.0)):
        u, t = np.zeros(self.n), time.perf_counter()
        for s in steps:
            r = solve_contact_newton(self.force, self.tangent, self.B, self.c(x0, d * s), u, tol=1e-9); u = r.u
            if not r.converged:
                raise RuntimeError("no convergence at %s" % ((x0, d, s),))
        self.t = time.perf_counter() - t; return u, r.lam
