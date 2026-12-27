# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch11_wing.py -- the model problem of Chapter 15 (substructuring, file ch11 since version 3): wing, pylon and engine.

A solid aluminium wing as in wind-tunnel models: 800 mm span, chord 250 mm at the root and 120 mm at the tip, 12 mm thick, swept.  A pylon under it
carries a block that stands for the engine.  20-node bricks; the meshes match at the two interfaces.  N, mm, t, s.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sl

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "fea_engine" / "tests"))

import hex_meshes as HM
from fea_engine import D_solid3d, FESystem, Hex20Solid3D, Material
from fea_engine.mesh import Mesh
from rom_engine.cms import couple, craig_bampton, free_interface_cms
from rom_engine.frequency import sparse_factor

NAMES = ("wing", "pylon", "engine")
RHO = (2.7e-9, 2.7e-9, 4.0e-9)
SPAN, ROOT, TIP, THICK, SWEEP = 800.0, 250.0, 120.0, 12.0, 60.0


class Assembly:
    """parts[k] = (K, M, interface positions); interface DOFs of the assembly: wing-pylon first, then pylon-engine."""

    def __init__(self, k=1):
        x = np.linspace(0, 1, 12 * k + 1); y = np.unique(np.r_[np.linspace(0, 240, 6 * k + 1), np.linspace(240, 280, 2 * k + 1), np.linspace(280, SPAN, 13 * k + 1)].round(9)); z = np.r_[np.linspace(-110, -60, 2 * k + 1)[:-1], np.linspace(-60, -40, k + 1)[:-1], np.linspace(-40, 0, 2 * k + 1)[:-1], np.linspace(0, THICK, 2 * k + 1)]
        nx, ny, nz = len(x) - 1, len(y) - 1, len(z) - 1; nid = lambda i, j, l: (l * (ny + 1) + j) * (nx + 1) + i; el, part = [], []
        for l in range(nz):
            for j in range(ny):
                for i in range(nx):
                    ym, zm = (y[j] + y[j + 1]) / 2, (z[l] + z[l + 1]) / 2
                    p = 0 if zm > 0 else 1 if zm > -40 and 240 < ym < 280 and 3 * k <= i < 9 * k else 2 if zm < -40 and 200 < ym < 340 and i < 8 * k else None
                    if p is not None:
                        el.append([nid(i, j, l), nid(i + 1, j, l), nid(i + 1, j + 1, l), nid(i, j + 1, l), nid(i, j, l + 1), nid(i + 1, j, l + 1), nid(i + 1, j + 1, l + 1), nid(i, j + 1, l + 1)]); part.append(p)
        X = np.array([[a, b, c] for c in z for b in y for a in x]); X[:, 0] = SWEEP * X[:, 1] / SPAN + X[:, 0] * (ROOT - (ROOT - TIP) * X[:, 1] / SPAN)
        el = np.array(el); self.part = np.array(part); use = np.unique(el); new = np.full(len(X), -1); new[use] = np.arange(len(use)); self.mesh = HM.hex20_from_hex8(Mesh(X[use], new[el], 3)); self.X = self.mesh.nodes
        clamp = np.flatnonzero(self.X[:, 1] < 1e-9); held = (3 * clamp[:, None] + np.arange(3)).ravel(); self.big = [self.matrices(p) for p in range(3)]
        self.dofs = [np.setdiff1d((3 * np.unique(self.mesh.elements[self.part == p])[:, None] + np.arange(3)).ravel(), held) for p in range(3)]; self.cut = [np.intersect1d(self.dofs[0], self.dofs[1]), np.intersect1d(self.dofs[1], self.dofs[2])]
        self.gamma = np.r_[self.cut[0], self.cut[1]]; self.nb = len(self.gamma); a, b = len(self.cut[0]), self.nb; self.maps = [np.arange(a), np.arange(b), np.arange(a, b)]; self.free = np.unique(np.concatenate(self.dofs)); self.n = len(self.free)
        self.parts = [self.arrays(p) for p in range(3)]

    def matrices(self, p, mass=1.0):
        s = FESystem(Mesh(self.X, self.mesh.elements[self.part == p], 3), Hex20Solid3D(), sparse=True); s.assemble_stiffness(D_solid3d(Material(E=70e3, nu=0.33, rho=RHO[p]))); s.assemble_mass(mass * RHO[p] * np.eye(3)); return sp.csr_matrix(s.K), sp.csr_matrix(s.M)

    def arrays(self, p, mass=1.0):
        K, M = self.big[p]; d = self.dofs[p]; return K[d][:, d].tocsr(), mass * M[d][:, d].tocsr(), np.searchsorted(d, self.gamma[self.maps[p]])

    def full(self, k=16, engine=1.0):
        """Frequencies (Hz), shapes on the free DOFs, matrices, seconds."""
        f = self.free; K = sum(q[0] for q in self.big)[f][:, f].tocsc(); M = (self.big[0][1] + self.big[1][1] + engine * self.big[2][1])[f][:, f].tocsc(); t = time.perf_counter(); lu = sparse_factor(K); w, P = sl.eigsh(K, k, M, sigma=0, OPinv=sl.LinearOperator(K.shape, lu.solve)); o = np.argsort(w); return np.sqrt(w[o]) / 2 / np.pi, P[:, o], K, M, time.perf_counter() - t

    def reduce(self, p, n, how="cb", mass=1.0):
        K, M, b = self.arrays(p, mass) if mass != 1.0 else self.parts[p]; return craig_bampton(K, M, b, n) if how == "cb" else free_interface_cms(K, M, b, n, how, "interface")

    def join(self, models):
        return couple(models, self.maps)

    def on_nodes(self, model, x):
        """Displacement of all nodes for a vector of the reduced assembly."""
        u = np.zeros(3 * len(self.X))
        for p in range(3):
            u[self.dofs[p]] = model.expand(p, x)
        return u.reshape(-1, 3)

    def rigid(self):
        """Six rigid motions of each interface, (nb, 12)."""
        S = np.zeros((self.nb, 12)); at = 0
        for q, d in enumerate(self.cut):
            x = self.X[d // 3] - self.X[d // 3].mean(axis=0); r = np.arange(at, at + len(d)); at += len(d)
            for k in range(3):
                e = np.eye(3)[k]; S[r, 6 * q + k] = d % 3 == k; S[r, 6 * q + 3 + k] = np.cross(e, x)[np.arange(len(d)), d % 3]
        return S


def truncate(model, n):
    """The Craig-Bampton model with only its first n modes."""
    from dataclasses import replace
    k = model.n_interface + n; return replace(model, T=model.T[:, :k], K=model.K[:k, :k], M=model.M[:k, :k], omega_fixed=model.omega_fixed[:n], n_modes=n)


if __name__ == "__main__":
    for k in (1, 2):
        a = Assembly(k); f, _, _, _, t = a.full(12); print(k, a.n, a.nb, np.bincount(a.part), f.round(1), "%.1f s" % t, flush=True)
