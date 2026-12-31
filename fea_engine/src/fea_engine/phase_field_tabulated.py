# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Phase-field fracture for a material given as a stiffness ``D(d)``, on Quad4 meshes in the plane.

Total energy (AT2, no tension-compression split)::

    Psi(u, d) = int 0.5 eps . D(d) . eps + Gc / (2 l) (d^2 + l^2 |grad d|^2)  dV

``D(d)`` is any anisotropic degradation, for example the homogenized stiffness of a unit cell with a damaged
matrix (``rom_engine.DegradedStiffnessTable``).  It is passed as a callable ``table(d, derivative)`` returning
``d.shape + (3, 3)`` for ``(xx, yy, xy)`` with engineering shear.  Solution is by alternate minimisation: a
linear displacement solve, then one bound-constrained Newton step for the damage, ``d`` not below the last
converged step.

With a tensor ``A`` (for example ``fibre_tensor(angle, ratio)``) the gradient term is ``l^2 grad d . A . grad d`` and
the surface energy of a crack with unit normal ``n`` is ``Gc sqrt(n.A.n)``.

References (methods in this module are adopted from)
----------------------------------------------------
- Bourdin, Francfort & Marigo (2000) J. Mech. Phys. Solids 48:797 (alternate minimisation).
- Liu & Yuan (2023) Int. J. Solids Struct. 285:112530 (damage driven by the homogenized stiffness).
- Teichtmeister, Kienle, Aldakheel & Keip (2017) Int. J. Non-Linear Mech. 97:1 (structural tensor ``A``).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from . import _sparse_direct
from .phase_field import solve_bounded_spd

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["TabulatedPhaseFieldFE"]


class TabulatedPhaseFieldFE:
    """``nodes`` (N, 2), ``elements`` (E, 4) counter-clockwise, ``table(d, derivative)``, ``Gc``, ``ell``,
    optional symmetric positive definite ``A`` (2, 2), default identity.

    State: ``U`` (2N,), ``d`` (N,), both of the last :meth:`step`."""

    def __init__(self, nodes, elements, table, Gc, ell, thickness=1.0, A=None):
        self.nodes, self.elements = np.asarray(nodes, float), np.asarray(elements, int)
        if self.nodes.ndim != 2 or self.nodes.shape[1] != 2 or self.elements.ndim != 2 or self.elements.shape[1] != 4:
            raise ValueError("nodes must be (N, 2) and elements (E, 4)")
        if Gc <= 0 or ell <= 0 or thickness <= 0:
            raise ValueError("Gc, ell and thickness must be positive")
        self.table, self.Gc, self.ell = table, float(Gc), float(ell)
        self.A = np.eye(2) if A is None else np.asarray(A, float)
        if self.A.shape != (2, 2) or not np.allclose(self.A, self.A.T) or np.linalg.eigvalsh(self.A)[0] <= 0:
            raise ValueError("A must be a symmetric positive definite (2, 2) tensor")
        self.nn, self.ne = len(self.nodes), len(self.elements)
        self.d = np.zeros(self.nn)
        self.U = np.zeros(2 * self.nn)
        self._operators(float(thickness))

    def _operators(self, t):
        g = 1.0 / np.sqrt(3.0)
        sx, sy = np.array([-1.0, 1, 1, -1]), np.array([-1.0, -1, 1, 1])
        xy = self.nodes[self.elements]
        self.N = np.empty((4, 4))
        G = np.empty((self.ne, 4, 2, 4))
        self.w = np.empty((self.ne, 4))
        for q, (xi, eta) in enumerate(zip(sx * g, sy * g)):
            self.N[q] = 0.25 * (1 + sx * xi) * (1 + sy * eta)
            dn = 0.25 * np.array([sx * (1 + sy * eta), sy * (1 + sx * xi)])
            J = np.einsum("ik,ekj->eij", dn, xy)
            det = np.linalg.det(J)
            if (det <= 0).any():
                raise ValueError("element with a non-positive Jacobian")
            G[:, q] = np.linalg.solve(J, np.broadcast_to(dn, (self.ne, 2, 4)))
            self.w[:, q] = det * t
        self.B = np.zeros((self.ne, 4, 3, 8))
        self.B[:, :, 0, 0::2] = G[:, :, 0]
        self.B[:, :, 1, 1::2] = G[:, :, 1]
        self.B[:, :, 2, 0::2] = G[:, :, 1]
        self.B[:, :, 2, 1::2] = G[:, :, 0]
        self.dofs = (2 * self.elements[:, :, None] + np.arange(2)).reshape(self.ne, 8)
        self._ku = (np.repeat(self.dofs, 8, axis=1).ravel(), np.tile(self.dofs, (1, 8)).ravel())
        self._kd = (np.repeat(self.elements, 4, axis=1).ravel(), np.tile(self.elements, (1, 4)).ravel())
        self.grad = np.einsum("eqka,kl,eqlb,eq->eab", G, self.A, G, self.w, optimize=True)

    def stiffness(self, d=None):
        """Sparse displacement stiffness at the nodal damage ``d``."""
        d = self.d if d is None else d
        D = self.table(d[self.elements] @ self.N.T, 0)
        ke = np.einsum("eqia,eqij,eqjb,eq->eab", self.B, D, self.B, self.w, optimize=True)
        return sp.csr_matrix((ke.ravel(), self._ku), shape=(2 * self.nn, 2 * self.nn))

    def _solve_u(self, dofs, values, free):
        K = self.stiffness()
        U = np.zeros(2 * self.nn)
        U[dofs] = values
        U[free] = _sparse_direct.solve(K[free][:, free], -(K @ U)[free])
        self.U = U
        return K @ U

    def _solve_d(self, lower):
        eps = np.einsum("eqia,ea->eqi", self.B, self.U[self.dofs])
        d_gp = self.d[self.elements] @ self.N.T
        d1 = 0.5 * np.einsum("eqi,eqij,eqj->eq", eps, self.table(d_gp, 1), eps)
        d2 = 0.5 * np.einsum("eqi,eqij,eqj->eq", eps, self.table(d_gp, 2), eps)
        a, b = self.Gc / self.ell, self.Gc * self.ell
        r = (np.einsum("eq,qa,eq->ea", d1 + a * d_gp, self.N, self.w)
             + b * np.einsum("eab,eb->ea", self.grad, self.d[self.elements]))
        H = np.einsum("eq,qa,qb,eq->eab", np.maximum(d2, 0.0) + a, self.N, self.N, self.w, optimize=True) + b * self.grad
        A = sp.csr_matrix((H.ravel(), self._kd), shape=(self.nn, self.nn))
        rhs = A @ self.d - np.bincount(self.elements.ravel(), r.ravel(), self.nn)
        x, _ = solve_bounded_spd(A, rhs, lower, x0=self.d, solve=_sparse_direct.solve)
        return np.clip(x, 0.0, 1.0)

    def step(self, dofs, values, tol=2e-3, max_iter=300):
        """Advance to the prescribed displacements ``U[dofs] = values``.

        Returns ``(f, n_iter, change)``: the internal force vector (reactions at ``dofs``), the number of
        alternations and the last largest change of ``d``.  ``change >= tol`` means not converged; the state is
        kept, so calling again with the same values continues the iteration."""
        dofs = np.asarray(dofs, int)
        free = np.setdiff1d(np.arange(2 * self.nn), dofs)
        lower = self.d.copy()
        change, it = np.inf, 0
        for it in range(1, max_iter + 1):
            self._solve_u(dofs, values, free)
            new = self._solve_d(lower)
            change = float(np.abs(new - self.d).max())
            self.d = new
            if change < tol:
                break
        return self._solve_u(dofs, values, free), it, change
