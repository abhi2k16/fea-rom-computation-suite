# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Delamination in 3-D solids: cohesive interface between bricks or tetrahedra, with opening and two sliding directions.

- ``split_interface`` cuts a mesh open along the faces between two groups of elements.
- ``CohesiveLaw3D``: bilinear law with mixed-mode toughness; same formulas as ``BilinearCohesiveLaw`` in 2-D, for many points at once.
- ``DelaminationFE3D``: elastic solid (small strain) with such an interface, load steps with prescribed displacements.

The interface is evaluated at the nodes of its faces, the usual choice for stiff interfaces.  Faces that are cracked from the start stay
in the model with full damage: they carry no tension, but cannot pass through each other.

Bricks have incompatible modes, otherwise thin arms and plates would be far too stiff in bending unless the elements are much shorter
than the arm is thick.  The bulk is linear, so its stiffness is assembled once.  Every Newton step is solved iteratively.  Up to ``direct_limit`` unknowns, an
LU factorization of the uncracked body serves as preconditioner, often for the whole analysis; above that, the 3 x 3 node blocks.

References (methods in this module are adopted from)
----------------------------------------------------
- Camanho & Davila (2002) NASA/TM-2002-211737 (bilinear mixed-mode law, elements).
- Benzeggagh & Kenane (1996) Compos. Sci. Technol. 56:439 (mixed-mode toughness).
- Schellekens & de Borst (1993) Int. J. Numer. Meth. Engng 36:43 (integration at the nodes).
- Taylor, Beresford & Wilson (1976) Int. J. Numer. Meth. Engng 10:1211 (incompatible modes that pass the patch test).
- Gao & Bower (2004) Model. Simul. Mater. Sci. Eng. 12:453 (viscosity against sudden jumps).
- Paige & Saunders (1975) SIAM J. Numer. Anal. 12:617 (MINRES, for softening).
"""
from __future__ import annotations

from copy import copy

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, minres

from . import _sparse_direct
from .iterative_solvers import preconditioned_cg
from .phase_field_3d import PhaseFieldFE3D, _rule

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["CohesiveLaw3D", "DelaminationFE3D", "split_interface"]

_FACES = {8: [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]],            # seen from outside, counter-clockwise
          4: [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]}


def split_interface(nodes, elements, above, region=None):
    """Cut the mesh open between the elements marked in ``above`` (mask) and the others.

    ``region(x)``: optional, tells for face centres ``x (F, 3)`` which faces to cut.  A node at the edge of the cut keeps both sides
    together if an uncut face between the two groups touches it.  Returns ``(nodes, elements, minus, plus)``: the last two are the
    paired face nodes on the lower and upper side; the normal of ``minus`` points to the upper side."""
    x, el, above = np.asarray(nodes, float), np.array(elements, int), np.asarray(above, bool)
    if el.shape[1] not in _FACES or above.shape != (len(el),):
        raise ValueError("needs bricks or tetrahedra and one entry of `above` per element")
    F = np.array(_FACES[el.shape[1]])
    lower, upper = el[~above][:, F].reshape(-1, F.shape[1]), el[above][:, F].reshape(-1, F.shape[1])
    keys = np.vstack([np.sort(lower, axis=1), np.sort(upper, axis=1)])
    _, code = np.unique(keys, axis=0, return_inverse=True)
    code = np.ravel(code)
    minus = lower[np.isin(code[:len(lower)], code[len(lower):])]
    if not len(minus):
        raise ValueError("the two groups of elements share no face")
    cut = np.ones(len(minus), bool) if region is None else np.asarray(region(x[minus].mean(axis=1)), bool)
    if not cut.any():
        raise ValueError("no face lies in the region")
    double = np.setdiff1d(minus[cut], minus[~cut])
    new = np.arange(len(x))
    new[double] = len(x) + np.arange(len(double))
    el[above] = new[el[above]]
    return np.vstack([x, x[double]]), el, minus[cut], new[minus[cut]]


class CohesiveLaw3D:
    """``K``: stiffness before damage (stress per length).  ``t_n, t_s``: strength in opening and sliding.  ``G_Ic, G_IIc``: toughness in
    opening and sliding, the same for both sliding directions.  ``eta``: exponent of the mixed-mode law
    ``G_c = G_Ic + (G_IIc - G_Ic) (G_II / G)^eta``.  ``viscosity``: relaxation time of the damage over the step length, 0 = none;
    keep it far below ``t_n^2 / (2 K G_Ic)``, otherwise a broken interface still carries load.
    ``residual``: share of the stiffness kept by a broken interface."""

    def __init__(self, K, t_n, t_s, G_Ic, G_IIc, eta=2.0, viscosity=0.0, residual=1e-8):
        if min(K, t_n, t_s, G_Ic, G_IIc, eta) <= 0 or viscosity < 0 or not 0 <= residual < 1:
            raise ValueError("stiffness, strengths, toughnesses and eta must be positive")
        if t_n ** 2 / (2 * K) >= G_Ic or t_s ** 2 / (2 * K) >= G_IIc:
            raise ValueError("strength^2 / (2 K) must be smaller than the toughness")
        self.K, self.t_n, self.t_s, self.G_Ic, self.G_IIc, self.eta = (float(v) for v in (K, t_n, t_s, G_Ic, G_IIc, eta))
        self.viscosity, self.residual = float(viscosity), float(residual)

    def virgin(self, n):
        """State: largest separation, damage, damage in the stress, traction, separation, dissipated energy per area."""
        return np.zeros(n), np.zeros(n), np.zeros(n), np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n)

    def update(self, delta, state):
        """``delta (n, 3)``: opening and two slidings.  Returns traction, tangent ``(n, 3, 3)`` and new state."""
        old, D0, V0, T0, last, G0 = state
        K, n = self.K, len(delta)
        up = np.where(delta[:, 0] > 0, 1.0, 0.0)
        p = delta * np.c_[up, np.ones(n), np.ones(n)]                              # the part that damages
        m = np.sqrt((p * p).sum(axis=1))
        far = m > old
        big = np.maximum(old, m)
        safe = np.maximum(m, 1e-100)
        B = np.where(m > 0, (p[:, 1] ** 2 + p[:, 2] ** 2) / safe ** 2, 0.0)            # share of sliding
        dm = p / safe[:, None]
        dB = np.where((m > 0)[:, None], 2 * (p * np.array([0.0, 1, 1]) - B[:, None] * p) / (safe ** 2)[:, None], 0.0)
        a, b = (K / self.t_n) ** 2, (K / self.t_s) ** 2
        q = (1 - B) * a + B * b
        d0, dd0 = q ** -0.5, -0.5 * q ** -1.5 * (b - a)
        Gc = self.G_Ic + (self.G_IIc - self.G_Ic) * B ** self.eta
        dGc = (self.G_IIc - self.G_Ic) * self.eta * np.where(B > 0, np.maximum(B, 1e-300) ** (self.eta - 1), 0.0 if self.eta > 1 else 1.0)
        df = 2 * Gc / (K * d0)
        ddf = 2 * dGc / (K * d0) - df / d0 * dd0
        soft = (big > d0) & (big < df)
        s = np.maximum(big, 1e-100)
        D = np.where(big >= df, 1.0, np.where(soft, df * (s - d0) / (s * (df - d0)), 0.0))
        grow = soft & (D > D0)
        D = np.maximum(D, D0)
        w = 1.0 / (s * (df - d0))
        D_s = np.where(grow & far, df * d0 * w / s, 0.0)                            # derivatives of D
        D_B = np.where(grow, df * s * w * w * ((s - df) * dd0) - (s - d0) * d0 * s * w * w * ddf, 0.0)
        full = D > 1 - self.residual
        D_s, D_B = np.where(full, 0.0, D_s), np.where(full, 0.0, D_B)
        D = np.minimum(D, 1 - self.residual)
        r = 1.0 / (1.0 + self.viscosity)
        V = r * D + (1 - r) * V0
        T = (1 - V)[:, None] * K * p
        T[:, 0] += K * np.minimum(delta[:, 0], 0.0)                                 # contact
        C = np.zeros((n, 3, 3))
        C[:, 1, 1] = C[:, 2, 2] = (1 - V) * K
        C[:, 0, 0] = np.where(up > 0, (1 - V) * K, K)
        C -= K * r * p[:, :, None] * (D_s[:, None] * dm + D_B[:, None] * dB)[:, None, :]
        G = G0 + 0.5 * ((T0 + T) * (delta - last)).sum(axis=1) - 0.5 * (T * delta).sum(axis=1) + 0.5 * (T0 * last).sum(axis=1)
        return T, C, (big, D, V, T, delta.copy(), G)


def _brick_stiffness(solid):
    """Stiffness of 8-node bricks with incompatible modes (three bubbles ``1 - xi^2`` per direction, eliminated in every element)."""
    n, data = 8, np.zeros((9, len(solid._col)))
    _, dN, wq = _rule(8)
    s = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]) / np.sqrt(3)
    bubble = np.stack([np.diag(-2 * p) for p in s])                                 # derivatives (q, direction, mode)
    centre = np.stack([np.sqrt(3) * s[:, k] / 8 for k in range(3)])
    for c in solid._chunks():
        J0 = np.einsum("kn,enj->ekj", centre, solid.nodes[solid.elems[c]])
        scale = np.linalg.det(J0)[:, None] / (solid.detw[c] / wq)
        g = np.einsum("ekj,qjm->eqkm", np.linalg.inv(J0), bubble) * scale[..., None, None]
        B, e = solid._B(c), len(g)
        A = np.zeros((e, 8, 6, 9))
        for row, col, k in ((0, 0, 0), (1, 1, 1), (2, 2, 2), (3, 0, 1), (3, 1, 0), (4, 1, 2), (4, 2, 1), (5, 0, 2), (5, 2, 0)):
            A[:, :, row, col::3] = g[:, :, k]
        F = np.concatenate([B, A], axis=3)
        K = np.matmul(F.reshape(e, -1, 33).transpose(0, 2, 1), (solid._Cc(c) @ F * solid.detw[c][:, :, None, None]).reshape(e, -1, 33))
        K = K[:, :24, :24] - K[:, :24, 24:] @ np.linalg.solve(K[:, 24:, 24:], K[:, 24:, :24])
        K = K.reshape(e, n, 3, n, 3)
        for j in range(9):
            data[j] += np.bincount(solid._slot[c].ravel(), K[:, :, j // 3, :, j % 3].ravel(), len(solid._col))
    return sp.bsr_matrix((data.T.reshape(-1, 3, 3).copy(), solid._col, solid._row), shape=(3 * solid.nn,) * 2)


class DelaminationFE3D:
    """Elastic solid with a cohesive interface.

    ``nodes, elements, minus, plus`` from :func:`split_interface`; ``E, nu`` or ``C`` (and ``phase``) as in ``PhaseFieldFE3D``.
    ``cracked``: mask of the faces that are open from the start.  ``incompatible=False``: plain bricks.  After each step: ``U``, ``reaction`` (nodal forces, three per node),
    ``damage (F, corners)``, ``traction`` and ``separation`` (opening, two slidings), ``iterations``."""

    def __init__(self, nodes, elements, minus, plus, law, E=None, nu=None, C=None, phase=None, cracked=None, direct_limit=60000, incompatible=True):
        self.solid, self.law = PhaseFieldFE3D(nodes, elements, E, nu, C, k=0.0, phase=phase), law
        self.nodes, self.minus, self.plus = self.solid.nodes, np.asarray(minus, int), np.asarray(plus, int)
        self.n = 3 * len(self.nodes)
        (nf, m), x = self.minus.shape, 0.5 * (self.nodes[self.minus] + self.nodes[self.plus])
        if m not in (3, 4) or self.minus.shape != self.plus.shape:
            raise ValueError("minus and plus must be paired faces with 3 or 4 nodes")
        a, b = np.roll(x, -1, axis=1) - x, np.roll(x, 1, axis=1) - x                    # the two edges at every corner
        normal = np.cross(a, b)
        size = np.linalg.norm(normal, axis=2)
        if (size <= 0).any():
            raise ValueError("an interface face has no area")
        self.weight = (size / (4.0 if m == 4 else 6.0)).ravel()
        nn = (normal / size[..., None]).reshape(-1, 3)
        t = a.reshape(-1, 3)
        t = t / np.linalg.norm(t, axis=1)[:, None]
        self.frame = np.stack([nn, t, np.cross(nn, t)], axis=1)                         # rows: normal, two directions in the face
        M = nf * m
        rows = np.repeat(np.arange(3 * M), 6)
        cols = np.hstack([np.repeat(3 * i.ravel(), 3)[:, None] + np.arange(3) for i in (self.minus, self.plus)]).ravel()
        R = self.frame.reshape(-1, 3)
        self.J = sp.csr_matrix((np.hstack([-R, R]).ravel(), (rows, cols)), shape=(3 * M, self.n))
        self.JT = self.J.T.tocsr()
        self.K = (_brick_stiffness(self.solid) if incompatible and self.solid.npe == 8 else self.solid.assemble_u(np.zeros(self.n))[1]).tocsr()
        self.state = law.virgin(M)
        if cracked is not None:
            c = np.repeat(np.asarray(cracked, bool), m)
            far = 4 * max(law.G_Ic / law.t_n, law.G_IIc / law.t_s)
            self.state = (np.where(c, far, 0.0), np.where(c, 1 - law.residual, 0.0), np.where(c, 1 - law.residual, 0.0)) + self.state[3:]
        self.initial = self.state[5].copy()
        self.U, self.reaction, self.iterations = np.zeros(self.n), np.zeros(self.n), 0
        self.direct_limit, self._lu, self._free, self.newton, self.factorizations, self.jumped = direct_limit, None, None, 0, 0, 0

    @property
    def damage(self):
        return self.state[1].reshape(self.minus.shape)

    @property
    def traction(self):
        return self.state[3].reshape(self.minus.shape + (3,))

    @property
    def separation(self):
        return self.state[4].reshape(self.minus.shape + (3,))

    def dissipated(self):
        """Energy lost in the interface so far."""
        return float(self.state[5] @ self.weight)

    def cracked_area(self, limit=0.99):
        return float(self.weight[self.state[1] >= limit].sum())

    def _interface(self, C):
        M = len(C)
        r = np.arange(3 * M).reshape(M, 3)
        S = 0.5 * (C + C.transpose(0, 2, 1)) * self.weight[:, None, None]
        D = sp.csr_matrix((S.ravel(), (np.repeat(r, 3, axis=1).ravel(), np.tile(r, (1, 3)).ravel())), shape=(3 * M, 3 * M))
        return self.JT @ D @ self.J

    def _solve(self, C, b, free, tol):
        """Newton correction.  The matrix is symmetrized; conjugate gradients, or MINRES if softening makes it indefinite."""
        A = (self.K + self._interface(C)).tocsr()[free][:, free]
        n = A.shape[0]
        for attempt in range(2):
            if n <= self.direct_limit:
                if self._lu is None or attempt:
                    P = A
                    if attempt or not self._fresh:                                    # softening parts replaced by their secant
                        V = self.state[2]
                        safe = np.zeros_like(C)
                        safe[:, [0, 1, 2], [0, 1, 2]] = ((1 - V) * self.law.K)[:, None]
                        safe[:, 0, 0] = np.where(self.state[4][:, 0] < 0, self.law.K, safe[:, 0, 0])
                        P = (self.K + self._interface(safe)).tocsr()[free][:, free]
                    self._lu, self.factorizations = _sparse_direct.factor(P), self.factorizations + 1
                M, limit = self._lu.solve, 60 if attempt == 0 else 2000
            else:
                d = 1.0 / np.maximum(A.diagonal(), 1e-12 * A.diagonal().max())
                M, limit = (lambda r: d * r), 20000
            try:
                x, it = preconditioned_cg(A, b, M=M, tol=tol, maxiter=limit)
                self.iterations += it
                return x
            except (np.linalg.LinAlgError, RuntimeError):                               # indefinite, or preconditioner out of date
                count = [0]
                x, info = minres(A, b, M=LinearOperator((n, n), matvec=M), rtol=0.1 * tol, maxiter=limit,
                                 callback=lambda _x: count.__setitem__(0, count[0] + 1))
                self.iterations += count[0]
                if info == 0 and np.linalg.norm(A @ x - b) <= 100 * tol * np.linalg.norm(b):
                    return x
                if n > self.direct_limit:
                    break
        return x if np.isfinite(x).all() else None

    def _newton(self, U, free, tol, max_iter, search=False):
        """Newton iterations with full steps, or with a line search on the size of the residual (slower, sometimes more robust)."""
        def residual(U):
            T, C, new = self.law.update((self.J @ U).reshape(-1, 3), self.state)
            fi = self.JT @ (T * self.weight[:, None]).ravel()
            f = self.K @ U + fi
            return f, C, new, np.abs(self.K).dot(np.abs(U)).max() * 1e-14
        f, C, new, floor = residual(U)
        size = np.linalg.norm(f[free])
        for it in range(max_iter):
            ref = max(np.linalg.norm(f[~free]), np.linalg.norm(self.JT @ (new[3] * self.weight[:, None]).ravel()))
            if size <= max(tol * ref, floor):
                self.newton += it
                return U, f, new
            dx = self._solve(C, -f[free], free, 1e-3)
            if dx is None:
                return None
            best = None
            for cut in (1.0, 0.5, 0.25, 0.125) if search else (1.0,):
                V = U.copy()
                V[free] += cut * dx
                trial = residual(V)
                s = np.linalg.norm(trial[0][free])
                if best is None or s < best[0]:
                    best = (s, V, trial)
                if s < (1 - 0.3 * cut) * size:
                    break
            size, U, (f, C, new, floor) = best
        return None

    def _jump(self, U, free, tol, max_iter, viscosity=0.2, holds=300):
        """Pass a sudden crack jump: large viscosity, held at the same displacements until it has died out.
        The viscosity works like the inverse of a time step: it is raised when an iteration fails and lowered again afterwards."""
        law, before = self.law, (self.U, self.reaction, self.state)
        self.law = copy(law)
        self.law.viscosity = viscosity
        try:
            for _ in range(holds):
                out = self._newton(U, free, tol, max_iter)
                if out is None:
                    if self.law.viscosity > 1e4:
                        return None
                    self.law.viscosity *= 5
                    continue
                self.law.viscosity = max(viscosity, 0.6 * self.law.viscosity)
                self.U, self.reaction, self.state = out
                U = out[0].copy()
                if self.law.viscosity <= viscosity and np.abs(self.state[1] - self.state[2]).max() < 1e-5:
                    self.law = law
                    return self._newton(U, free, tol, max_iter)
            return None
        finally:
            self.law, (self.U, self.reaction, self.state) = law, before

    def step(self, pdofs, pvals, tol=1e-6, max_iter=25, cutbacks=6, jumps=True):
        """Move the unknowns ``pdofs`` to the total values ``pvals``.  Without convergence the step is halved, ``cutbacks`` times at
        most.  If two halvings do not help, the crack probably jumps (a whole front breaks at once): with ``jumps`` the jump is passed with
        temporary viscosity and counted in ``jumped``; the energy it sets free is lost.  Returns ``U``."""
        pdofs = np.asarray(pdofs, int)
        free = np.ones(self.n, bool)
        free[pdofs] = False
        if self._free is None or not np.array_equal(free, self._free):
            self._free, self._lu = free, None
        self.iterations, self.newton = 0, 0
        start, goal = self.U[pdofs].copy(), np.broadcast_to(np.asarray(pvals, float), pdofs.shape)
        done, part, cuts, dU = 0.0, 1.0, 0, None
        while done < 1 - 1e-12:
            a = min(1.0, done + part)
            self._fresh = not (self.state[1] > 0).any()
            for guess, search in (((dU, False),) if dU is not None else ()) + ((None, False),) + (() if jumps else ((None, True),)):
                U = self.U.copy() if guess is None else self.U + guess * (a - done)      # continue as before, or start from the last state
                U[pdofs] = start + a * (goal - start)
                out = self._newton(U, free, tol, max_iter, search)
                if out is not None:
                    break
            if out is None and cuts >= min(cutbacks, 2) and jumps:
                U = self.U.copy()
                U[pdofs] = start + a * (goal - start)
                out = self._jump(U, free, tol, max_iter)
                self.jumped += out is not None
                part, cuts = 1.0, 0 if out is not None else cuts
            if out is None:
                part, cuts = 0.5 * part, cuts + 1
                if cuts > cutbacks:
                    raise RuntimeError("no equilibrium found; use smaller steps, a finer mesh at the crack front or some viscosity")
                continue
            dU = (out[0] - self.U) / (a - done)
            self.U, self.reaction, self.state = out
            done = a
        return self.U
