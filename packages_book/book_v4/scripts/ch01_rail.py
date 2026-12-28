# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch01_rail.py -- the four parts that Chapter 1 adds to the package from outside: an element, a material, a load and a solution method.

The model problem is a rail on a bed that can only push, with a place where the bed has settled.  Units N, m, kg, s.
Each part between the marks "# [name]" and "# [end]" is printed in the chapter as it stands.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
# [material]
import numpy as np

class Ballast:
    """Pressure (N/m) of a bed that cannot pull; it touches the rail after the settlement `gap`."""
    def __init__(self, k, gap=0.0):
        self.k, self.gap = k, gap
    def response(self, u):                                   # u: deflection, positive upwards
        depth = -u - self.gap
        return (self.k * depth, self.k) if depth > 0 else (0.0, 0.0)
# [end]


class Winkler(Ballast):
    """Bed that also pulls: the linear textbook case, for comparison with formulas."""
    def response(self, u):
        return -self.k * u, self.k


def hermite(s, L):
    """Deflection of a beam element at s in 0..1, from the deflections and rotations of its two nodes."""
    return np.array([1 - 3 * s**2 + 2 * s**3, L * (s - 2 * s**2 + s**3), 3 * s**2 - 2 * s**3, L * (s**3 - s**2)])


# [element]
from fea_engine.elements import Element, ELEMENT_REGISTRY, gauss_legendre

class Bed(Element):
    """Supports a beam element from below; the material says how it answers a deflection."""
    n_nodes, dofs_per_node, dim, gauss_order = 2, 2, 1, 4
    dof_names = ("uy", "rz")

    def _sum(self, X, term):                                 # integral over the length of the element
        L = X[1, 0] - X[0, 0]; s, w = gauss_legendre(self.gauss_order)
        return sum(term(hermite((1 + si) / 2, L)) * wi * L / 2 for si, wi in zip(s, w))

    def internal_force(self, X, u, mat, **kw):
        return self._sum(X, lambda H: -mat.response(H @ u)[0] * H)

    def tangent_stiffness(self, X, u, mat, **kw):
        return self._sum(X, lambda H: mat.response(H @ u)[1] * np.outer(H, H))

    def stiffness(self, X, mat, **kw):                       # linear solvers: contact everywhere
        return self._sum(X, lambda H: mat.k * np.outer(H, H))

    def mass(self, X, rho, **kw):
        return np.zeros((4, 4))

ELEMENT_REGISTRY["bed"] = Bed
# [end]


# [load]
class MovingWheels:
    """Forces P that run along a beam; `x0` are their places at time 0."""
    def __init__(self, x_nodes, P, speed, x0):
        self.x, self.P, self.v, self.x0 = x_nodes, P, speed, np.atleast_1d(x0)

    def force_at(self, t, n_dof, npn):
        F = np.zeros(n_dof)
        for x in self.x0 + self.v * t:
            e = min(np.searchsorted(self.x, x, side="right") - 1, len(self.x) - 2)
            L = self.x[e + 1] - self.x[e]
            F[npn * e:npn * e + 4] -= self.P * hermite((x - self.x[e]) / L, L)
        return F
# [end]


# [method]
from scipy.sparse.linalg import spsolve

def pass_over(system, mat, loads, tol=1e-9, max_iter=50):
    """Equilibrium for a sequence of loads; each solution is the first guess for the next."""
    u, free, out, rounds = np.zeros(system.n_dof), system.free_dofs, [], []
    for F in loads:
        for it in range(max_iter):
            r = (F - system.assemble_internal_force(u, mat))[free]
            if np.linalg.norm(r) <= tol * np.linalg.norm(F):
                break
            K = system.assemble_tangent_stiffness(u, mat, sparse=True)[free][:, free]
            u[free] += spsolve(K.tocsc(), r)
        else:
            raise RuntimeError("no equilibrium found")
        out.append(u.copy()); rounds.append(it)
    return np.array(out), rounds
# [end]

EI, K_BED, MASS, WHEEL, G = 6.4e6, 30.0e6, 310.0, 125.0e3, 9.81               # one rail with its half of the sleepers
LENGTH, VOID, GAP, AXLES = 36.0, (17.1, 18.9), 2.0e-3, 2.5
BETA = (K_BED / (4 * EI)) ** 0.25


def model(h=0.15, length=LENGTH, void=VOID, gap=GAP, sparse=True):
    """Rail and bed as two or three blocks on the same nodes."""
    from fea_engine import FESystem
    from fea_engine.elements import Beam2DEulerBernoulli
    from fea_engine.mesh import MultiBlockMesh
    n = int(round(length / h)); x = np.linspace(0, length, n + 1); c = np.c_[np.arange(n), np.arange(1, n + 1)]
    mid = (x[:-1] + x[1:]) / 2; s = (mid > void[0]) & (mid < void[1]) if void else np.zeros(n, bool)
    blocks, el, mat, rho = {"rail": c, "bed": c[~s]}, {"rail": Beam2DEulerBernoulli(), "bed": Bed()}, {"rail": EI, "bed": Ballast(K_BED)}, {"rail": MASS, "bed": 0.0}
    if s.any():
        blocks["settled"], el["settled"], mat["settled"], rho["settled"] = c[s], el["bed"], Ballast(K_BED, gap), 0.0
    S = FESystem(MultiBlockMesh(nodes=x[:, None], blocks=blocks, dim=1), el, sparse=sparse)
    return S, mat, rho, x


def weight(S, x):
    """Consistent load of the own weight."""
    F = np.zeros(S.n_dof); q = MASS * G
    for e, L in enumerate(np.diff(x)):
        F[2 * e:2 * e + 4] -= q * np.array([L / 2, L**2 / 12, L / 2, -L**2 / 12])
    return F
