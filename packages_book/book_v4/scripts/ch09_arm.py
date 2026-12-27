# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch09_arm.py -- the model problem of Chapter 13 (systems-and-control reduction, file ch09 since version 3): a positioning arm.

Aluminium arm, 300 mm long, 12 mm thick, width 40 mm at the clamped pivot and 20 mm at the tip, 20-node bricks.  An actuator pushes vertically at
75 mm from the pivot on the centre line; a sensor reads the vertical displacement of one corner of the tip.  Rayleigh damping.  N, mm, t, s.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "./fea_engine/tests".replace("./", "")))

import hex_meshes as HM
from fea_engine import D_solid3d, FESystem, Hex20Solid3D, Material
from fea_engine.mesh import box_mesh

LEN, WIDE, THICK, X_ACT, ZETA = 300.0, 40.0, 12.0, 75.0, 0.005


class Arm:
    def __init__(self, nx=40, ny=6, nz=2):
        m = box_mesh(LEN, WIDE, THICK, nx, ny, nz); m.nodes[:, 1] = WIDE / 2 + (m.nodes[:, 1] - WIDE / 2) * (1 - 0.5 * m.nodes[:, 0] / LEN); m = self.mesh = HM.hex20_from_hex8(m); X = m.nodes; s = FESystem(m, Hex20Solid3D(), sparse=True); s.assemble_stiffness(D_solid3d(Material(E=70e3, nu=0.33))); s.assemble_mass(2.7e-9 * np.eye(3)); s.fix_dofs(np.flatnonzero(X[:, 0] < 1e-9), [0, 1, 2]); f = self.free = np.asarray(s.free_dofs); cut = lambda A: (lambda B: sp.csc_matrix((B + B.T) / 2))(sp.csr_matrix(A)[f][:, f]); self.K, self.M = cut(s.K), cut(s.M); self.n = len(f); near = lambda p: int(np.argmin(((X - p) ** 2).sum(axis=1))); self.nodes = near((X_ACT, 20, 12)), near((LEN, 30, 12)); self.b, self.c = (self._unit(i) for i in self.nodes); self.lu = sl.splu(self.K)
        t = time.perf_counter(); lam, V = sl.eigsh(self.K, 80, self.M, sigma=0, OPinv=sl.LinearOperator(self.K.shape, self.lu.solve)); self.t_modes = time.perf_counter() - t; o = np.argsort(lam); self.lam, self.V = lam[o], V[:, o]; self.w1 = float(np.sqrt(self.lam[0])); w = self.w1, 10 * self.w1; self.alpha, self.beta = 2 * ZETA * w[0] * w[1] / (w[0] + w[1]), 2 * ZETA / (w[0] + w[1]); self.C = self.alpha * self.M + self.beta * self.K

    def _unit(self, node):
        b = np.zeros(self.n); b[np.searchsorted(self.free, 3 * node + 2)] = 1.0; return b

    def full(self, om, b=None, c=None):
        """Frequency response of the full model, one sparse factorization per frequency."""
        b, c = self.b if b is None else b, self.c if c is None else c; return np.array([c @ sl.splu((self.K - w * w * self.M + 1j * w * self.C).tocsc()).solve(b.astype(complex)) for w in om])

    def modal(self, k, b=None, c=None):
        """Mass, damping, stiffness, force and sensor in the first k modes (or in the modes listed in k), time in units of 1 / w1."""
        b, c = self.b if b is None else b, self.c if c is None else c; V = self.V[:, k] if np.ndim(k) else self.V[:, :k]; l = (self.lam[k] if np.ndim(k) else self.lam[:k]) / self.w1 ** 2; a, be = self.alpha / self.w1, self.beta * self.w1; return np.eye(len(l)), np.diag(a + be * l), np.diag(l), V.T @ b / self.w1 ** 2, V.T @ c

    def static(self, b=None, c=None):
        return float((self.c if c is None else c) @ self.lu.solve(self.b if b is None else b))
