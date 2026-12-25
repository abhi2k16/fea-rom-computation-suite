# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Phase-field fracture in 3-D solids.  In progress (roadmap items 250-255): so far the elastic part with a given damage field.

``PhaseFieldFE3D`` holds a solid of 8-node bricks or 4-node tetrahedra, small strain.  With damage ``d`` (0 = sound, 1 = broken) the
stiffness is multiplied by ``g = (1 - d)^2 + k``.  It assembles in blocks of elements and solves with conjugate gradients, because a
direct solver runs out of memory in 3-D at some ten thousand elements.  The matrix is stored in blocks of 3 x 3; supports are kept by
projection, so no reduced matrix is built.  The preconditioner inverts the 3 x 3 block of every node.

Component order: ``xx, yy, zz, xy, yz, zx`` with engineering shear strains, as in ``Hex8Solid3D``.  Brick nodes: bottom face
counter-clockwise seen from above, then the top face.

References (methods in this module are adopted from)
----------------------------------------------------
- Bourdin, Francfort & Marigo (2000) J. Mech. Phys. Solids 48:797 (degraded elastic energy).
- Hughes (2000) The Finite Element Method, Dover (elements).
- Hestenes & Stiefel (1952) J. Res. Natl. Bur. Stand. 49:409 (conjugate gradients); Saad (2003) Iterative Methods for Sparse Linear
  Systems, SIAM (block Jacobi preconditioner).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .iterative_solvers import preconditioned_cg

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["PhaseFieldFE3D"]

_CHUNK = 4096                                                                   # elements treated at once


def _rule(npe):
    """Shape functions ``(q, n)``, their derivatives ``(q, 3, n)`` and weights of the reference element."""
    if npe == 4:
        return np.full((1, 4), 0.25), np.array([[[-1.0, 1, 0, 0], [-1, 0, 1, 0], [-1, 0, 0, 1]]]), np.array([1 / 6])
    s = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
    f = 1 + s[:, None, :] * s[None] / np.sqrt(3)                                   # (q, n, 3), points at s / sqrt(3)
    return f.prod(axis=2) / 8, np.stack([s[:, k] * f[..., (k + 1) % 3] * f[..., (k + 2) % 3] / 8 for k in range(3)], axis=1), np.ones(8)


class PhaseFieldFE3D:
    """``nodes (N, 3)``, ``elements (E, 8 | 4)``; ``E, nu`` or ``C`` (6x6 stiffness, any elastic symmetry); ``k``: share of the
    stiffness that is never lost.  Plies of different direction: ``C (m, 6, 6)`` and ``phase (E,)``, the number of the stiffness of each
    element.

    ``solve_u`` finds the displacements for a given damage field.  ``U`` has three entries per node: ``U[3 * node + direction]``."""

    def __init__(self, nodes, elements, E=None, nu=None, C=None, k=1e-6, phase=None):
        self.nodes, self.elems = np.asarray(nodes, float), np.asarray(elements, int)
        if self.nodes.ndim != 2 or self.nodes.shape[1] != 3 or self.elems.ndim != 2 or self.elems.shape[1] not in (4, 8):
            raise ValueError("needs nodes (N, 3) and elements with 8 (brick) or 4 (tetrahedron) nodes")
        if (C is None) == (E is None or nu is None):
            raise ValueError("give either E and nu, or C")
        if C is None:
            l, m = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
            C = np.diag([2 * m] * 3 + [m] * 3)
            C[:3, :3] += l
        self.C, self.phase = np.array(C, float), None if phase is None else np.asarray(phase, int)
        many = self.C.reshape(-1, 6, 6) if self.C.shape[-2:] == (6, 6) else np.zeros((1, 1, 1))
        if many.shape[1] != 6 or not np.allclose(many, many.transpose(0, 2, 1)) or np.linalg.eigvalsh(many).min() <= 0:
            raise ValueError("C must be a symmetric positive definite 6x6 matrix")
        if (self.C.ndim == 3) != (phase is not None) or (phase is not None and (self.phase.shape != (len(self.elems),)
                                                                                 or not 0 <= self.phase.min() <= self.phase.max() < len(many))):
            raise ValueError("several stiffnesses (m, 6, 6) need the number of one of them for every element: phase (E,)")
        if not 0 <= k < 1:
            raise ValueError("k must be between 0 and 1")
        self.k, self.nn, (self.ne, self.npe) = float(k), len(self.nodes), self.elems.shape
        self.Nq, dN, wq = _rule(self.npe)
        self.ng = len(wq)
        self.G, self.detw = np.empty((self.ne, self.ng, 3, self.npe)), np.empty((self.ne, self.ng))
        for c in self._chunks():
            J = np.einsum("qkn,enj->eqkj", dN, self.nodes[self.elems[c]])
            det = np.linalg.det(J)
            if (det <= 0).any():
                raise ValueError("an element is turned inside out or flat (check the node order)")
            self.G[c], self.detw[c] = np.linalg.solve(J, np.broadcast_to(dN, J.shape[:2] + dN.shape[1:])), det * wq
        n = self.npe
        pair = (np.repeat(self.elems, n, axis=1) * self.nn + np.tile(self.elems, (1, n))).ravel()     # node pairs, row-wise
        code, slot = np.unique(pair, return_inverse=True)
        self._slot = slot.reshape(self.ne, -1).astype(np.int32)
        self._col = (code % self.nn).astype(np.int32)
        self._row = np.r_[0, np.cumsum(np.bincount(code // self.nn, minlength=self.nn))].astype(np.int32)
        self._diag = np.searchsorted(code, np.arange(self.nn) * (self.nn + 1))
        self._diag[~np.isin(np.arange(self.nn) * (self.nn + 1), code)] = -1
        if (self._diag < 0).any():
            raise ValueError("%d nodes belong to no element" % (self._diag < 0).sum())
        self.U, self.d, self.iterations = np.zeros(3 * self.nn), np.zeros(self.nn), 0

    def _chunks(self):
        return [slice(a, min(a + _CHUNK, self.ne)) for a in range(0, self.ne, _CHUNK)]

    def _Cc(self, c):
        """Stiffness of the elements ``c``, ready to multiply arrays ``(e, q, 6, ...)``."""
        return self.C if self.phase is None else self.C[self.phase[c]][:, None]

    def _B(self, c):
        """Strain operator of the elements ``c``: ``(e, q, 6, 3 n)``."""
        G = self.G[c]
        B = np.zeros(G.shape[:2] + (6, 3 * self.npe))
        for row, col, k in ((0, 0, 0), (1, 1, 1), (2, 2, 2), (3, 0, 1), (3, 1, 0), (4, 1, 2), (4, 2, 1), (5, 0, 2), (5, 2, 0)):
            B[:, :, row, col::3] = G[:, :, k]
        return B

    def _ue(self, U, c):
        return U.reshape(-1, 3)[self.elems[c]].reshape(-1, 3 * self.npe)

    def _degradation(self, d, c):
        return (1 - d[self.elems[c]] @ self.Nq.T) ** 2 + self.k

    def strain(self, U):
        """Strain at all Gauss points ``(E, q, 6)``."""
        return np.concatenate([np.einsum("eqia,ea->eqi", self._B(c), self._ue(U, c), optimize=True) for c in self._chunks()])

    def assemble_u(self, U, d=None, want_K=True):
        """Internal forces and, unless ``want_K=False``, the stiffness (sparse, 3 x 3 blocks) at ``U`` and damage ``d``."""
        d = self.d if d is None else np.asarray(d, float)
        n, f = self.npe, np.zeros(3 * self.nn)
        data = np.zeros((9, len(self._col))) if want_K else None
        for c in self._chunks():
            B = self._B(c)
            e = len(B)
            w = self._degradation(d, c) * self.detw[c]
            B = B.reshape(e, -1, 3 * n)                                           # Gauss points and components in one axis
            S = (self._Cc(c) @ B.reshape(e, self.ng, 6, 3 * n) * w[:, :, None, None]).reshape(e, -1, 3 * n)
            sig = np.einsum("eia,ea->ei", S, self._ue(U, c))                       # stress times volume
            fe = np.einsum("eia,ei->ea", B, sig).reshape(-1, 3)
            nodes = self.elems[c].ravel()
            for j in range(3):
                f[j::3] += np.bincount(nodes, fe[:, j], self.nn)
            if want_K:
                K = np.matmul(B.transpose(0, 2, 1), S).reshape(e, n, 3, n, 3)
                slot = self._slot[c].ravel()
                for j in range(9):
                    data[j] += np.bincount(slot, K[:, :, j // 3, :, j % 3].ravel(), len(self._col))
        if not want_K:
            return f
        return f, sp.bsr_matrix((data.T.reshape(-1, 3, 3).copy(), self._col, self._row), shape=(3 * self.nn,) * 2)

    def elastic_energy(self, U, d=None):
        d = self.d if d is None else np.asarray(d, float)
        total = 0.0
        for c in self._chunks():
            e = np.einsum("eqia,ea->eqi", self._B(c), self._ue(U, c), optimize=True)
            total += 0.5 * float(np.einsum("eq,eqi,eqi->", self._degradation(d, c) * self.detw[c], (self._Cc(c) @ e[..., None])[..., 0], e, optimize=True))
        return total

    def _linear(self, K, b, free, x0=None, tol=1e-8, maxiter=None):
        """Solve ``K x = b`` for the unknowns ``free`` (mask); the others stay 0.  Returns ``(x, iterations)``."""
        F = free.reshape(-1, 3)
        D = K.data[self._diag] * F[:, :, None] * F[:, None, :] + np.eye(3) * ~F[:, :, None]
        D = np.linalg.inv(D)

        def precondition(r):
            return np.where(free, np.einsum("nij,nj->ni", D, r.reshape(-1, 3)).ravel(), 0.0)

        class Projected:
            def __matmul__(self, v):
                return np.where(free, K @ v, 0.0)
        return preconditioned_cg(Projected(), np.where(free, b, 0.0), M=precondition, x0=None if x0 is None else np.where(free, x0, 0.0),
                                 tol=tol, maxiter=maxiter or max(2000, 20 * int(np.sqrt(3 * self.nn))))

    def solve_u(self, pdofs, pvals, force=None, d=None, tol=1e-8, maxiter=None, commit=True):
        """Displacements for the prescribed values ``pvals`` of the unknowns ``pdofs``, nodal ``force`` and damage ``d``.

        Starts from the last solution.  ``tol``: residual relative to the load (applied forces and those of the prescribed values).  Returns
        ``(U, reaction)``: ``reaction`` = internal minus applied force.  ``iterations`` holds the number of CG steps."""
        free = np.ones(3 * self.nn, bool)
        free[np.asarray(pdofs, int)] = False
        F = np.zeros(3 * self.nn) if force is None else np.asarray(force, float)
        lift = np.zeros(3 * self.nn)
        lift[np.asarray(pdofs, int)] = pvals
        _, K = self.assemble_u(self.U, d)
        b = F - K @ lift
        x0 = np.where(free, self.U, 0.0)
        old = float(self.U[~free] @ lift[~free]) / max(float(self.U[~free] @ self.U[~free]), 1e-300)
        if self.U.any() and force is None and old > 0:                              # proportional loading: scale the last solution
            x0 = old * x0
        x, self.iterations = self._linear(K, b, free, x0, tol, maxiter)
        U = lift + x
        if commit:
            self.U = U
            if d is not None:
                self.d = np.array(d, float)
        return U, K @ U - F
