# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch10_panel.py -- the model problem of Chapter 14 (frequency-domain reduction, file ch10 since version 3): a panel with a damping layer.

Aluminium panel 400 x 300 x 2 mm, clamped along its edges; on it a polymer layer of 0.2 mm and an aluminium sheet of 0.5 mm.  20-node bricks, one
layer of elements in each material.  The polymer follows a fractional Zener law, 3M ISD112 at 27 degrees Celsius, parameters of Galucio, Deue and
Ohayon (2004) as quoted by later papers.  The clamped edges are shaken with 1 g, or a unit force acts at one point.  N, mm, t, s.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "fea_engine" / "tests"))

import hex_meshes as HM
from fea_engine import D_solid3d, FESystem, Hex20Solid3D, Material
from fea_engine.mesh import Mesh, box_mesh
from rom_engine.frequency import sparse_factor

A, B, T = 400.0, 300.0, (2.0, 0.2, 0.5)
E0, EI, ALPHA, TAU, NU, RHO = 1.5, 69.9495, 0.7915, 1.4052e-5, 0.49, 1.6e-9
G_ACC = 9810.0
F_LO, F_HI = 20.0, 1000.0


def modulus(w):
    """Complex Young's modulus of the polymer (MPa) at the angular frequency w."""
    z = (1j * w * TAU) ** ALPHA; return (E0 + EI * z) / (1 + z)


def theta(w):
    return np.array([1.0, modulus(w), -w * w])


class Panel:
    def __init__(self, nx=20, ny=16):
        m = box_mesh(A, B, 3.0, nx, ny, 3); m.nodes[:, 2] = np.interp(m.nodes[:, 2], [0, 1, 2, 3], np.r_[0, np.cumsum(T)]); m = self.mesh = HM.hex20_from_hex8(m); X = m.nodes; z = X[m.elements].mean(axis=1)[:, 2]
        self.layer = np.searchsorted(np.cumsum(T), z); K, M = [], []
        for k in range(3):
            mat = Material(E=1.0, nu=NU, rho=RHO) if k == 1 else Material(E=70e3, nu=0.33, rho=2.7e-9); s = FESystem(Mesh(X, m.elements[self.layer == k], 3), Hex20Solid3D(), sparse=True); s.assemble_stiffness(D_solid3d(mat)); s.assemble_mass(mat.rho * np.eye(3)); K.append(sp.csr_matrix(s.K)); M.append(sp.csr_matrix(s.M))
        edge = (X[:, 0] < 1e-6) | (X[:, 0] > A - 1e-6) | (X[:, 1] < 1e-6) | (X[:, 1] > B - 1e-6); self.free = f = np.setdiff1d(np.arange(3 * len(X)), (3 * np.flatnonzero(edge)[:, None] + np.arange(3)).ravel()); cut = lambda Q: Q[f][:, f].tocsr()
        self.Ke, self.Kv, self.M = cut(K[0] + K[2]), cut(K[1]), cut(M[0] + M[1] + M[2]); self.parts, self.n = [self.Ke, self.Kv, self.M], len(f)
        self.K0 = (self.Ke + modulus(2 * np.pi * F_LO).real * self.Kv).tocsr()                          # softest state of the polymer in the band
        up = np.zeros(3 * len(X)); up[2::3] = G_ACC; self.shake = -(self.M @ up[f]); self.push = self.unit(0.3 * A, 0.375 * B); self.centre = self.unit(A / 2, B / 2)

    def node(self, x, y, z=0.0):
        return int(np.argmin(((self.mesh.nodes - [x, y, z]) ** 2).sum(axis=1)))

    def unit(self, x, y):
        b = np.zeros(self.n); b[np.searchsorted(self.free, 3 * self.node(x, y) + 2)] = 1.0; return b

    def matrix(self, w):
        return (self.Ke + modulus(w) * self.Kv - w * w * self.M).tocsc()

    def modes(self, k, K=None):
        """The k lowest modes of (K, M); K-orthonormal is not enforced, M-orthonormal is.  Angular frequencies and shapes."""
        K = self.K0 if K is None else K; lu = sparse_factor(K); lam, P = sl.eigsh(K.tocsc(), k, self.M.tocsc(), sigma=0, OPinv=sl.LinearOperator(K.shape, lu.solve)); o = np.argsort(lam); return np.sqrt(lam[o]), P[:, o]

    def solve(self, w, F):
        return sparse_factor(self.matrix(w)).solve(np.asarray(F, complex))

    def full(self, x):
        u = np.zeros(3 * len(self.mesh.nodes), x.dtype); u[self.free] = x; return u.reshape(-1, 3)


if __name__ == "__main__":                                                                             # mesh check and time of one frequency
    for q in ((10, 8), (16, 12), (20, 16), (24, 18)):
        p = Panel(*q); w, _ = p.modes(16); t = time.perf_counter(); x = p.solve(2 * np.pi * 180, p.shake); print(q, p.n, "one frequency %.2f s" % (time.perf_counter() - t), (w / 2 / np.pi).round(1), "centre at 180 Hz %.5f" % abs(p.centre @ x), flush=True)
