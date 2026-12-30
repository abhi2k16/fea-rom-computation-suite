# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Phase-field fracture in 3-D solids: cracks that start, grow and turn without a given path.  Roadmap items 250-255.

``PhaseFieldFE3D`` holds a solid of 8-node bricks or 4-node tetrahedra, small strain.  With damage ``d`` (0 = sound, 1 = broken) it finds
the smallest energy, alternating between displacements and damage, under the condition that damage does not heal::

    int g(d) psi+(eps) + psi-(eps) + Gc / c_w (w(d) / ell + ell grad d . A . grad d) dV,    g = (1 - d)^2 + k

``AT2``: w = d^2, c_w = 2, damage from the first load on.  ``AT1``: w = d, c_w = 8/3, elastic up to ``psi = 3 Gc / (16 ell)``.  ``split`` says which part ``psi+`` of the
elastic energy a crack releases: ``"none"`` = all of it, so material also cracks under compression; ``"amor"`` = expansion and change of
shape (isotropic material); ``"he"`` = the tensile part for any elastic symmetry, the choice for plies.  With a split, closed cracks
carry pressure.  ``A``: cracks with unit normal ``n`` cost ``Gc sqrt(n . A . n)`` per area, see ``fibre_tensor``.  Same formulation and names as the 2-D ``PhaseFieldFE``.  Use at least two elements per ``ell`` where the crack runs.

It assembles in blocks of elements and solves with conjugate gradients, because a
direct solver runs out of memory in 3-D at some ten thousand elements.  The matrix is stored in blocks of 3 x 3; supports are kept by
projection, so no reduced matrix is built.  The preconditioner inverts the 3 x 3 block of every node.

Component order: ``xx, yy, zz, xy, yz, zx`` with engineering shear strains, as in ``Hex8Solid3D``.  Brick nodes: bottom face
counter-clockwise seen from above, then the top face.

References (methods in this module are adopted from)
----------------------------------------------------
- Bourdin, Francfort & Marigo (2000) J. Mech. Phys. Solids 48:797 (energy, alternating minimization).
- Pham, Amor, Marigo & Maurini (2011) Int. J. Damage Mech. 20:618 (AT1).
- Amor, Marigo & Maurini (2009) J. Mech. Phys. Solids 57:1209 (split into expansion and the rest).
- He & Shao (2019) J. Appl. Mech. 86:041005 (split for any elastic symmetry).
- Teichtmeister, Kienle, Aldakheel & Keip (2017) Int. J. Non-Linear Mech. 97:1 (tensor ``A``).
- Miehe, Hofacker & Welschinger (2010) Comput. Methods Appl. Mech. Engrg. 199:2765 (history field).
- Hintermueller, Ito & Kunisch (2002) SIAM J. Optim. 13:865 (active set for the bounds, in ``phase_field.py``).
- Hughes (2000) The Finite Element Method, Dover (elements).
- Hestenes & Stiefel (1952) J. Res. Natl. Bur. Stand. 49:409 (conjugate gradients); Saad (2003) Iterative Methods for Sparse Linear
  Systems, SIAM (block Jacobi preconditioner).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .iterative_solvers import preconditioned_cg
from .phase_field import solve_bounded_spd

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["PhaseFieldFE3D", "shifted_nodes"]

_CHUNK = 4096                                                                   # elements treated at once


def _rule(npe):
    """Shape functions ``(q, n)``, their derivatives ``(q, 3, n)`` and weights of the reference element."""
    if npe == 4:
        return np.full((1, 4), 0.25), np.array([[[-1.0, 1, 0, 0], [-1, 0, 1, 0], [-1, 0, 0, 1]]]), np.array([1 / 6])
    s = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
    f = 1 + s[:, None, :] * s[None] / np.sqrt(3)                                   # (q, n, 3), points at s / sqrt(3)
    return f.prod(axis=2) / 8, np.stack([s[:, k] * f[..., (k + 1) % 3] * f[..., (k + 2) % 3] / 8 for k in range(3)], axis=1), np.ones(8)


def shifted_nodes(nodes, elements, share=0.3, keep=None, seed=0):
    """Copy of ``nodes`` with the inner ones moved at random, by up to ``share`` of their shortest edge in every direction.

    Flat planes of a regular mesh hold back a crack that wants to turn by a small angle; this removes them.  Nodes on the surface stay, and
    those in ``keep`` (numbers or mask), for example at a notch."""
    x, el = np.array(nodes, float), np.asarray(elements, int)
    if el.shape[1] not in (4, 8) or not 0 <= share < 0.5:
        raise ValueError("needs bricks or tetrahedra and a share between 0 and 0.5")
    faces = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]] if el.shape[1] == 8 else [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]
    f = el[:, faces].reshape(-1, len(faces[0]))
    _, first, count = np.unique(np.sort(f, axis=1), axis=0, return_index=True, return_counts=True)
    move = np.ones(len(x), bool)
    move[f[first[count == 1]].ravel()] = False                                      # faces of one element only: the surface
    if keep is not None:
        move[np.asarray(keep)] = False
    edge = np.full(len(x), np.inf)
    for a, b in zip(f.T, np.roll(f, -1, axis=1).T):
        length = np.linalg.norm(x[a] - x[b], axis=1)
        np.minimum.at(edge, a, length)
        np.minimum.at(edge, b, length)
    x[move] += share * edge[move, None] * np.random.default_rng(seed).uniform(-1, 1, (int(move.sum()), 3))
    return x


class _Projected:
    """The matrix ``K`` restricted to the unknowns ``free``."""

    def __init__(self, K, free):
        self.K, self.free = K, free

    def __matmul__(self, v):
        return np.where(self.free, self.K @ v, 0.0)


class PhaseFieldFE3D:
    """``nodes (N, 3)``, ``elements (E, 8 | 4)``; ``E, nu`` or ``C`` (6x6 stiffness, any elastic symmetry); ``k``: share of the
    stiffness that is never lost.  Plies of different direction: ``C (m, 6, 6)`` and ``phase (E,)``, the number of the stiffness of each
    element.

    For cracks that grow: ``Gc`` (one value or one per element), ``ell``, ``model`` (``"AT2"``, ``"AT1"``) and ``irreversibility``:
    ``"history"`` (largest energy so far drives the damage) or ``"bound"`` (damage itself may not decrease).  ``step`` advances one load
    step; ``run_displacement_control`` of ``phase_field.py`` drives a whole analysis.

    ``split``: ``"none"``, ``"amor"`` or ``"he"``.  ``A``: 3x3 tensor of the direction-dependent toughness, or ``(m, 3, 3)`` with ``phase``.

    ``solve_u`` finds the displacements for a given damage field.  ``U`` has three entries per node: ``U[3 * node + direction]``."""

    def __init__(self, nodes, elements, E=None, nu=None, C=None, k=1e-6, phase=None, Gc=None, ell=None, model="AT2",
                 irreversibility="history", split="none", A=None):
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
        self.split = split
        if split not in ("none", "amor", "he"):
            raise ValueError("split must be 'none', 'amor' or 'he'")
        if split == "amor" and E is None:
            raise ValueError("split='amor' is for isotropic material (E and nu); use split='he'")
        if split == "amor":
            self._bulk, self._mu = E / (3 * (1 - 2 * nu)), E / (2 * (1 + nu))
        if split == "he":                                                            # root of the stiffness, engineering -> orthonormal
            v = np.r_[np.ones(3), np.full(3, np.sqrt(2.0))]
            w, Q = np.linalg.eigh(many * np.outer(v, v))
            self._R = ((Q * np.sqrt(w)[:, None, :]) @ Q.transpose(0, 2, 1) / v).reshape(self.C.shape)
        self.A = None if A is None else np.array(A, float)
        if self.A is not None and (self.A.shape[-2:] != (3, 3) or self.A.ndim not in (2, 3) or not np.allclose(self.A, np.swapaxes(self.A, -1, -2))
                                   or np.linalg.eigvalsh(self.A).min() <= 0 or (self.A.ndim == 3 and (phase is None or len(self.A) != len(many)))):
            raise ValueError("A must be a symmetric positive definite 3x3 tensor, or one per stiffness together with phase")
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
        wide = self.elems.astype(np.int64)                                            # nn^2 overflows the 32-bit default integer of Windows
        pair = (np.repeat(wide, n, axis=1) * self.nn + np.tile(wide, (1, n))).ravel()  # node pairs, row-wise
        code, slot = np.unique(pair, return_inverse=True)
        self._slot = slot.reshape(self.ne, -1).astype(np.int32)
        self._col = (code % self.nn).astype(np.int32)
        self._row = np.r_[0, np.cumsum(np.bincount(code // self.nn, minlength=self.nn))].astype(np.int32)
        own = np.arange(self.nn, dtype=np.int64) * (self.nn + 1)
        self._diag = np.searchsorted(code, own)
        self._diag[~np.isin(own, code)] = -1
        if (self._diag < 0).any():
            raise ValueError("%d nodes belong to no element" % (self._diag < 0).sum())
        self.U, self.d, self.iterations = np.zeros(3 * self.nn), np.zeros(self.nn), 0
        self.model, self.irrev, self.ell, self.Gc = model.upper(), irreversibility, ell, None
        if self.model not in ("AT1", "AT2") or irreversibility not in ("history", "bound"):
            raise ValueError("model must be 'AT1' or 'AT2', irreversibility 'history' or 'bound'")
        if (Gc is None) != (ell is None):
            raise ValueError("cracks need both Gc and ell")
        if Gc is not None:
            self.Gc = np.broadcast_to(np.asarray(Gc, float), (self.ne,)).copy()
            if self.Gc.min() <= 0 or ell <= 0:
                raise ValueError("Gc and ell must be positive")
            self.d_prev, self.H = np.zeros(self.nn), np.zeros((self.ne, self.ng))
            self._edge = None                                                         # extra energy 0.5 * _edge * d^2 per node
            self._pre = np.zeros(self.nn)                                             # cracks from the start never heal
            self._NN = np.einsum("qa,qb->qab", self.Nq, self.Nq).reshape(self.ng, -1)
            lap = np.zeros(len(self._col))
            for c in self._chunks():
                w = (0.75 if self.model == "AT1" else 1.0) * ell * self.Gc[c][:, None] * self.detw[c]
                G = self.G[c].reshape(-1, 3 * self.ng, self.npe)
                Ke = np.matmul((self._flux(self.G[c], c) * w[..., None, None]).reshape(G.shape).transpose(0, 2, 1), G)
                lap += np.bincount(self._slot[c].ravel(), Ke.ravel(), len(self._col))
            self._lap = lap

    def _chunks(self):
        return [slice(a, min(a + _CHUNK, self.ne)) for a in range(0, self.ne, _CHUNK)]

    def _Cc(self, c):
        """Stiffness of the elements ``c``, ready to multiply arrays ``(e, q, 6, ...)``."""
        return self.C if self.phase is None else self.C[self.phase[c]][:, None]

    def _flux(self, g, c):
        """``A g`` for gradients ``(e, q, 3, ...)``."""
        return g if self.A is None else (self.A if self.A.ndim == 2 else self.A[self.phase[c]][:, None]) @ g

    def _strain(self, U, c):
        return np.einsum("eqia,ea->eqi", self._B(c), self._ue(U, c), optimize=True)

    def _split(self, e, c, tangent=True):
        """Tensile energy, its stress and tangent for strains ``e (elements, q, 6)``: ``(psi+, sig+, C+)``."""
        if self.split == "none":
            s = (self._Cc(c) @ e[..., None])[..., 0]
            return 0.5 * (e * s).sum(axis=-1), s, None
        if self.split == "amor":
            K, mu, one = self._bulk, self._mu, np.array([1.0, 1, 1, 0, 0, 0])
            Q = np.diag([1, 1, 1, 0.5, 0.5, 0.5]) - np.outer(one, one) / 3
            tr = e[..., :3].sum(axis=-1)
            q, up = e @ Q, np.maximum(tr, 0.0)
            C = K * (tr > 0)[..., None, None] * np.outer(one, one) + 2 * mu * Q if tangent else None
            return 0.5 * K * up ** 2 + mu * (e * q).sum(axis=-1), K * up[..., None] * one + 2 * mu * q, C
        R = self._R if self.phase is None else self._R[self.phase[c]][:, None]
        x, h = (R @ e[..., None])[..., 0], np.sqrt(0.5)                              # root of C times strain, orthonormal components
        T = np.empty(e.shape[:-1] + (3, 3))
        for j, (a, b) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))):
            T[..., a, b] = T[..., b, a] = x[..., j] * (1.0 if j < 3 else h)
        w, V = np.linalg.eigh(T)
        p = np.maximum(w, 0.0)
        kelvin = lambda M: np.stack([M[..., 0, 0], M[..., 1, 1], M[..., 2, 2], M[..., 0, 1] / h, M[..., 1, 2] / h, M[..., 2, 0] / h], axis=-1)
        plus = kelvin((V * p[..., None, :]) @ np.swapaxes(V, -1, -2))
        sig = (np.swapaxes(R, -1, -2) @ plus[..., None])[..., 0]
        C = None
        if tangent:                                                              # derivative of the tensile part, in its eigen-directions
            N, share = [], []
            for a in range(3):
                for b in range(a, 3):
                    O = V[..., :, a, None] * V[..., None, :, b]
                    N.append(kelvin(O if a == b else h * (O + np.swapaxes(O, -1, -2))))
                    gap = w[..., b] - w[..., a]
                    near = gap <= 1e-12 * (np.abs(w).max(axis=-1) + 1e-300)
                    share.append((w[..., a] > 0).astype(float) if a == b else np.where(near, (w[..., a] > 0), (p[..., b] - p[..., a]) / np.where(near, 1.0, gap)))
            N, share = np.stack(N, axis=-2) @ R, np.stack(share, axis=-1)
            C = np.swapaxes(N, -1, -2) @ (share[..., None] * N)
        return 0.5 * (p * p).sum(axis=-1), sig, C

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
        return np.concatenate([self._strain(U, c) for c in self._chunks()])

    def assemble_u(self, U, d=None, want_K=True):
        """Internal forces and, unless ``want_K=False``, the stiffness (sparse, 3 x 3 blocks) at ``U`` and damage ``d``."""
        d = self.d if d is None else np.asarray(d, float)
        n, f = self.npe, np.zeros(3 * self.nn)
        data = np.zeros((9, len(self._col))) if want_K else None
        for c in self._chunks():
            B = self._B(c)
            e = len(B)
            g, w = self._degradation(d, c), self.detw[c]
            if self.split == "none":
                S = (self._Cc(c) @ B * (g * w)[:, :, None, None]).reshape(e, -1, 3 * n)
                sig = np.einsum("eia,ea->ei", S, self._ue(U, c))                   # stress times volume
            else:
                eps = np.einsum("eqia,ea->eqi", B, self._ue(U, c), optimize=True)
                _, plus, Cp = self._split(eps, c, want_K)                          # C = g C+ + C-, C- = C0 - C+
                sig = (((self._Cc(c) @ eps[..., None])[..., 0] + (g - 1)[..., None] * plus) * w[..., None]).reshape(e, -1)
                if want_K:
                    S = ((self._Cc(c) + (g - 1)[..., None, None] * Cp) @ B * w[:, :, None, None]).reshape(e, -1, 3 * n)
            B = B.reshape(e, -1, 3 * n)                                           # Gauss points and components in one axis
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

    def _energies(self, U):
        """Whole and tensile energy density at the Gauss points, each ``(E, q)``."""
        whole, plus = np.empty((self.ne, self.ng)), np.empty((self.ne, self.ng))
        for c in self._chunks():
            e = self._strain(U, c)
            whole[c], plus[c] = 0.5 * (e * (self._Cc(c) @ e[..., None])[..., 0]).sum(axis=-1), self._split(e, c, False)[0]
        return whole, plus

    def _stored(self, whole, plus, d):
        g = (1 - d[self.elems] @ self.Nq.T) ** 2 + self.k
        return float(((whole + (g - 1) * plus) * self.detw).sum())

    def elastic_energy(self, U, d=None):
        return self._stored(*self._energies(U), self.d if d is None else np.asarray(d, float))

    def _linear(self, K, b, free, x0=None, tol=1e-8, maxiter=None):
        """Solve ``K x = b`` for the unknowns ``free`` (mask); the others stay 0.  Returns ``(x, iterations)``."""
        F = free.reshape(-1, 3)
        D = K.data[self._diag] * F[:, :, None] * F[:, None, :] + np.eye(3) * ~F[:, :, None]
        D = np.linalg.inv(D)

        def precondition(r):
            return np.where(free, np.einsum("nij,nj->ni", D, r.reshape(-1, 3)).ravel(), 0.0)

        return preconditioned_cg(_Projected(K, free), np.where(free, b, 0.0), M=precondition, x0=None if x0 is None else np.where(free, x0, 0.0),
                                 tol=tol, maxiter=maxiter or max(2000, 20 * int(np.sqrt(3 * self.nn))))

    def solve_u(self, pdofs, pvals, force=None, d=None, tol=1e-8, maxiter=None, commit=True):
        """Displacements for the prescribed values ``pvals`` of the unknowns ``pdofs``, nodal ``force`` and damage ``d``.

        Starts from the last solution.  ``tol``: residual relative to the load (applied forces and those of the prescribed values).  Returns
        ``(U, reaction)``: ``reaction`` = internal minus applied force.  ``iterations`` holds the number of CG steps.  With an energy split
        the problem is nonlinear (cracks open and close): Newton iterations, ``newton`` holds their number."""
        free = np.ones(3 * self.nn, bool)
        free[np.asarray(pdofs, int)] = False
        F = np.zeros(3 * self.nn) if force is None else np.asarray(force, float)
        lift = np.zeros(3 * self.nn)
        lift[np.asarray(pdofs, int)] = pvals
        if self.split != "none":
            U, R = self._newton_u(free, lift, F, self.d if d is None else np.asarray(d, float), tol, maxiter)
            if commit:
                self.U, self.d = U, self.d if d is None else np.array(d, float)
            return U, R
        self.newton = 1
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

    def _newton_u(self, free, lift, F, d, tol, maxiter, max_newton=60):
        """The energy is convex in the displacements: Newton steps, shortened by a search along the step where they overshoot."""
        U = np.where(free, self.U, lift)
        self.iterations, self.newton = 0, 0
        for it in range(max_newton):
            f, K = self.assemble_u(U, d)
            r = np.where(free, F - f, 0.0)
            if it == 0:                                                             # size of the load, as in the linear case
                ref = max(np.linalg.norm(F), np.linalg.norm((K @ lift)[free]), 1e-300)
                goal = tol * ref
            size = np.linalg.norm(r)
            if size <= goal * (1e-3 if it == 0 else 1.0):
                return U, f - F
            dx, n = self._linear(K, r, free, None, min(0.01, max(0.5 * goal / size, 1e-12)), maxiter)
            self.iterations, self.newton = self.iterations + n, it + 1
            del K
            step, slope0, new = 1.0, float(r @ dx), self.assemble_u(U + dx, d, False)
            if float((F - new) @ dx) < -0.5 * slope0:                                  # overshoot: the energy rises at the end of the step
                lo, hi = 0.0, 1.0
                for _ in range(20):
                    step = 0.5 * (lo + hi)
                    new = self.assemble_u(U + step * dx, d, False)
                    slope = float((F - new) @ dx)
                    if abs(slope) <= 0.2 * slope0:
                        break
                    lo, hi = (step, hi) if slope > 0 else (lo, step)
            U = U + step * dx
            if np.linalg.norm((F - new)[free]) <= goal:
                return U, new - F
        raise RuntimeError("no equilibrium after %d Newton iterations" % max_newton)

    # ------------------------------------------------------------------------------------------------------------- damage
    def _need_crack(self):
        if self.Gc is None:
            raise ValueError("give Gc and ell to let cracks grow")

    def psi_plus(self, U):
        """Energy density that drives the damage, at the Gauss points ``(E, q)``.  With ``split="none"`` the whole elastic energy."""
        return self._energies(U)[1]

    def _density(self, d):
        """Crack area per volume at the Gauss points."""
        out = np.empty((self.ne, self.ng))
        for c in self._chunks():
            de = d[self.elems[c]]
            v, g = de @ self.Nq.T, np.einsum("eqkn,en->eqk", self.G[c], de, optimize=True)
            out[c] = ((v ** 2 if self.model == "AT2" else v) / self.ell + self.ell * (g * self._flux(g[..., None], c)[..., 0]).sum(axis=2)) / (2.0 if self.model == "AT2" else 8 / 3)
        return out

    def crack_surface(self, d=None):
        """Crack area from the damage field; with ``A`` each part counts ``sqrt(n . A . n)`` times."""
        self._need_crack()
        return float((self._density(self.d if d is None else d) * self.detw).sum())

    def fracture_energy(self, d=None):
        self._need_crack()
        d = self.d if d is None else d
        extra = 0.0 if self._edge is None else 0.5 * float(self._edge @ (d * d))
        return float(((self._density(d) * self.detw).sum(axis=1) * self.Gc).sum()) + extra

    def total_energy(self, U, d):
        return self.elastic_energy(U, d) + self.fracture_energy(d)

    def damage_system(self, H):
        """Matrix and right side of the damage equation for the driving energy ``H (E, q)``."""
        g = self.Gc[:, None] / self.ell
        react, src = (2 * H + g, 2 * H) if self.model == "AT2" else (2 * H, 2 * H - 3 * g / 8)
        data, b = self._lap.copy(), np.zeros(self.nn)
        if self._edge is not None:
            data[self._diag] += self._edge
        for c in self._chunks():
            data += np.bincount(self._slot[c].ravel(), ((react[c] * self.detw[c]) @ self._NN).ravel(), len(self._col))
            b += np.bincount(self.elems[c].ravel(), ((src[c] * self.detw[c]) @ self.Nq).ravel(), self.nn)
        return sp.csr_matrix((data, self._col, self._row), shape=(self.nn, self.nn)), b

    def solve_damage(self, H, lb=None, d0=None, fixed=None, fixed_vals=None, tol=1e-10):
        """Damage for the driving energy ``H``, not below ``lb``.  Returns ``(d, iterations of the active set)``."""
        self._need_crack()
        A, b = self.damage_system(H)

        def solve(A, r):
            m = 1.0 / A.diagonal()
            return preconditioned_cg(A, r, M=lambda v: m * v, tol=tol, maxiter=5000)[0]
        d, it = solve_bounded_spd(A, b, np.zeros(self.nn) if lb is None else lb, x0=self.d if d0 is None else d0, fixed=fixed,
                                  fixed_vals=fixed_vals, solve=solve)
        return np.minimum(d, 1.0), it

    def initialize_crack(self, nodes):
        """Crack from the start: damage 1 at the given nodes (numbers or mask) with its natural profile around.  Returns the crack area."""
        nodes = np.flatnonzero(nodes) if np.asarray(nodes).dtype == bool else np.asarray(nodes, int)
        if not len(nodes):
            raise ValueError("no nodes given")
        self.d, _ = self.solve_damage(np.zeros((self.ne, self.ng)), d0=np.zeros(self.nn), fixed=nodes, fixed_vals=np.ones(len(nodes)))
        self.d = np.clip(self.d, 0.0, 1.0)
        self.d_prev, self._pre = self.d.copy(), self.d.copy()
        return self.crack_surface()

    def step(self, pdofs, pvals, solver="staggered", tol_energy=1e-6, tol_d=1e-4, tol_res=1e-6, max_iter=None, commit=True):
        """One load step with the values ``pvals`` for the unknowns ``pdofs``, alternating between displacements and damage until the energy
        changes by less than ``tol_energy`` (relative) and the damage by less than ``tol_d``.  ``tol_res``: tolerance of the iterative
        solver.  Returns a dict as ``PhaseFieldFE.step``: ``converged, iterations, elastic, fracture, energy, reaction, cg``, and ``U, d`` if
        the state is not committed."""
        self._need_crack()
        if solver != "staggered":
            raise NotImplementedError("3-D: only solver='staggered'")
        d, before, last, cg = self.d.copy(), self.U, None, 0
        lb = np.maximum(self._pre, self.d_prev) if self.irrev == "bound" else self._pre
        info = {"converged": False}
        for it in range(1, (max_iter or 500) + 1):
            try:
                self.U, _ = self.solve_u(pdofs, pvals, d=d, tol=tol_res, commit=False)          # self.U: start of the next solution
            except RuntimeError as why:
                info["reason"] = str(why)
                break
            U, cg = self.U, cg + self.iterations
            whole, psi = self._energies(U)
            new, _ = self.solve_damage(np.maximum(self.H, psi) if self.irrev == "history" else psi, lb, d)
            change, d = float(np.abs(new - d).max()), new
            elastic, fracture = self._stored(whole, psi, d), self.fracture_energy(d)
            total = elastic + fracture
            if (it == 1 and change < 1e-13) or (last is not None and abs(total - last) <= tol_energy * max(abs(total), 1e-300) and change <= tol_d):
                info = {"converged": True, "elastic": elastic, "fracture": fracture, "energy": total,
                        "reaction": self.assemble_u(U, d, want_K=False)}
                break
            last = total
        self.U = before
        info |= {"iterations": it, "cg": cg, "U": U, "d": d}
        if info["converged"] and commit:
            self.commit_step(info)
            del info["U"], info["d"]
        return info

    def commit_step(self, info):
        """Accept a state returned by ``step(..., commit=False)``."""
        self.U, self.d = info["U"], info["d"]
        self.H = np.maximum(self.H, self.psi_plus(self.U))
        self.d_prev = self.d.copy()
