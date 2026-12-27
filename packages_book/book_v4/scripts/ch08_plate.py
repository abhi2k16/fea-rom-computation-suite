# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch08_plate.py -- the model problem of Chapter 12 (projection, file ch08 since version 3): an aluminium plate with a hole and a repaired region.

The plate is 200 mm square and 2 mm thick, the hole has a radius of 20 mm.  Up to 50 mm from the centre the thickness of the left and of the right half
is t1 and t2 times that of the plate: below 1 for corrosion, above 1 for a bonded patch.  The plate is pulled with 1 N/mm2 in the direction phi.
K = K0 + t1 K1 + t2 K2 and f = a F0 + b F1 + c F2.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl

from fea_engine import D_plane_stress, Material, elements as el
from fea_engine.mesh import hole_in_rectangle_mesh
from rom_engine.sampling import optimal_lhs

R_HOLE, R_PATCH, THICK, T_LO, T_HI = 20.0, 50.0, 2.0, 0.2, 5.0


class Plate:
    def __init__(self, nr=40, nt=96):
        m = self.mesh = hole_in_rectangle_mesh(200.0, 200.0, (100.0, 100.0), R_HOLE, nr, nt); X = self.X = m.nodes - 100.0; E = self.E = m.elements; n = self.N = 2 * len(X); c = X[E].mean(axis=1); rad = np.hypot(*c.T); self.region = np.where(rad > R_PATCH, 0, np.where(c[:, 0] < 0, 1, 2)); D = D_plane_stress(Material(E=70e3, nu=0.3)); q = el.Quad4PlaneStress(); d = np.stack([2 * E, 2 * E + 1], -1).reshape(len(E), 8); ke = np.array([q.stiffness(m.nodes[e], D, thickness=THICK) for e in E]); corner = lambda sx, sy: np.argmin(-sx * X[:, 0] - sy * X[:, 1]); a, b = corner(-1, -1), corner(1, -1); self.free = np.setdiff1d(np.arange(n), [2 * a, 2 * a + 1, 2 * b + 1]); self.n = len(self.free); K = []
        for i in range(3):
            k = self.region == i; K.append(sp.csr_matrix((ke[k].ravel(), (np.repeat(d[k], 8, 1).ravel(), np.tile(d[k], (1, 8)).ravel())), (n, n))[self.free][:, self.free].tocsc())
        self.K = K; self.F = self._loads()[self.free]; ring = np.argsort(rad, kind="stable")[:4 * nt]; self.ring = ring[np.argsort(np.arctan2(c[ring, 1], c[ring, 0]))]; self.angle = np.degrees(np.arctan2(c[self.ring, 1], c[self.ring, 0])); self.Bs = self.strain_rows(self.ring, D); self.dofs = d; self.D = D

    def strain_rows(self, elements, D):
        """Stress of the plate material (3 components) in the middle of the elements per unit element displacement."""
        out = []
        for e in elements:
            g = np.array([[-1, 1, 1, -1], [-1, -1, 1, 1]]) / 4.0; dN = np.linalg.solve(g @ self.X[self.E[e]], g); b = np.zeros((3, 8)); b[0, ::2] = b[2, 1::2] = dN[0]; b[1, 1::2] = b[2, ::2] = dN[1]; out.append(D @ b)
        return np.array(out)

    def _loads(self):
        X = self.X; F = np.zeros((self.N, 3))
        def edge(on, ax):
            e = np.flatnonzero(on); e = e[np.argsort(X[e, ax])]; w = np.zeros(len(X)); h = np.diff(X[e, ax]) / 2; np.add.at(w, e[:-1], h); np.add.at(w, e[1:], h); return THICK * w
        r, l, t, b = (edge(X[:, 0] > 99.999, 1), edge(X[:, 0] < -99.999, 1), edge(X[:, 1] > 99.999, 0), edge(X[:, 1] < -99.999, 0)); F[0::2, 0] = r - l; F[1::2, 1] = t - b; F[1::2, 2] = r - l; F[0::2, 2] = t - b; return F

    @staticmethod
    def theta(mu):
        return np.array([1.0, mu[0], mu[1]])

    @staticmethod
    def load(mu):
        """Edge stresses sx, sy, sxy of a unit pull in the direction phi."""
        return np.array([1 + np.cos(2 * mu[2]), 1 - np.cos(2 * mu[2]), np.sin(2 * mu[2])]) / 2

    def stiffness(self, mu):
        return sum(t * k for t, k in zip(self.theta(mu), self.K))

    def solve(self, mu):
        t = time.perf_counter(); u = sl.spsolve(self.stiffness(mu), self.F @ self.load(mu)); self.t = time.perf_counter() - t; return u

    def lift(self, u):
        z = np.zeros((self.N,) + np.shape(u)[1:]); z[self.free] = u; return z

    def stress(self, u, B=None, elements=None):
        """Von Mises stress in the plate material, in the elements next to the hole (default)."""
        B, elements = (self.Bs, self.ring) if B is None else (B, elements); s = np.einsum("eij,ej->ei", B, self.lift(u)[self.dofs[elements]]); return np.sqrt(s[:, 0] ** 2 + s[:, 1] ** 2 - s[:, 0] * s[:, 1] + 3 * s[:, 2] ** 2)


def cases(n, seed, kind="lhs"):
    """n parameter sets (t1, t2, phi); the thicknesses are spread evenly on a logarithmic scale."""
    r = np.random.default_rng(seed); z = optimal_lhs(n, 3, rng=r) if kind == "lhs" else r.uniform(size=(n, 3)); return np.c_[T_LO * (T_HI / T_LO) ** z[:, :2], np.pi * z[:, 2]]


class Reduced:
    """Reduced model with an error bound that needs no full solution."""

    def __init__(self, P, V, lu=None):
        self.P, self.V = P, V; self.r = V.shape[1]; self.Kr = [V.T @ (k @ V) for k in P.K]; self.Fr = V.T @ P.F
        if lu is not None:
            C = np.hstack([P.F] + [-(k @ V) for k in P.K]); G = C.T @ lu.solve(C); w, Q = np.linalg.eigh((G + G.T) / 2); self.R = (Q * np.sqrt(np.maximum(w, 0))).T

    def solve(self, mu):
        return np.linalg.solve(sum(t * k for t, k in zip(self.P.theta(mu), self.Kr)), self.Fr @ self.P.load(mu))

    def bound(self, mu, q):
        """Upper bound of the energy norm of the error."""
        t = self.P.theta(mu); return np.linalg.norm(self.R @ np.concatenate([self.P.load(mu)] + [s * q for s in t])) / np.sqrt(t.min())

    def energy(self, mu, q):
        return np.sqrt(q @ self.Fr @ self.P.load(mu))
