# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
condensed_delamination.py -- a delamination whose elastic arms are reduced and whose interface is kept.

The arms are linear.  Their only task is to answer the interface: with ``d`` the separations of all node pairs of the interface, ``q`` the
forces that hold them together and ``v`` the prescribed load displacement,

    d = d0 v - F q ,        F = J K^-1 J^T ,      d0 = separation of the free arms for v = 1.

``F`` and ``d0`` are computed once (one factorisation, one solve per interface unknown).  They do not know the law of the interface.

Online the node pairs fall into four groups.  Broken and open ones carry no force and are dropped.  Broken and closed ones are springs against
overlap, intact ones far from the front are springs in all directions; both are linear and are eliminated by a Cholesky factorisation.  Only the pairs
near the front, the *window*, enter Newton's method.  After every step all pairs outside the window are checked: an intact one must stay below its
strength, a broken one must not open or close.  If a check fails the pair joins the window and the step is repeated.  So the result is that of the full model up to the tolerance of the solver, without training.

``CondensedDelamination(model, fixed, moved, shape)`` takes a ``fea_engine.DelaminationFE3D`` before its first step.  ``PodDelamination`` is the
trained alternative: Galerkin projection of the arms on POD modes, all interface points evaluated.

References (methods in this module are adopted from)
----------------------------------------------------
- Guyan (1965) AIAA J. 3:380 (static condensation).
- Woodbury identity / compliance form of contact problems, as in ``rom_engine.contact_dual_basis``.
- Selvaraj & Hallett (2024) (reduced arms, full cohesive zone; adaptive POD, see ``rom_engine.adaptive_rom``).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import time
from copy import copy

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree


def rows3(k):
    return (3 * np.asarray(k)[:, None] + np.arange(3)).ravel()


class _Driver:
    """Load steps with halving and with temporary viscosity for jumps, as ``DelaminationFE3D.step`` does.  Subclasses give ``_window``,
    ``_solve(guess, v)`` and ``_accept``."""

    def _setup(self, model, fixed, moved, shape):
        f = model
        self.law, self.weight, self.state = f.law, f.weight, tuple(np.array(a) for a in f.state)
        pair, first, node = np.unique(np.stack([f.minus.ravel(), f.plus.ravel()], 1), axis=0, return_index=True, return_inverse=True)
        self.node, self.m, self.xy = np.ravel(node), len(pair), f.nodes[pair[:, 0]]
        self.J = f.J.tocsr()[rows3(first)]
        self.free = np.ones(f.n, bool)
        self.free[np.r_[fixed, moved]] = False
        self.v, self.d = 0.0, np.zeros((self.m, 3))
        self.newton = self.windows = self.repeats = self.jumped = self.largest = 0
        K, g = f.K.tocsc(), np.zeros(f.n)
        g[moved] = shape
        Kf = K[self.free]
        self.lu = splu(Kf[:, self.free].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        self.u0 = g.copy()
        self.u0[self.free] = -self.lu.solve(np.asarray(Kf @ g))
        self.d0, self.stiff0 = np.asarray(self.J @ self.u0), float(g @ (K @ self.u0))
        self.Jf, self.Kff = self.J[:, self.free].tocsc(), Kf[:, self.free]

    def step(self, v1, cutbacks=6):
        """Move the load to ``v1``; returns the force that belongs to ``v`` (work = force x change of v)."""
        v0, done, part, cuts, rate = self.v, 0.0, 1.0, 0, None
        while done < 1 - 1e-12:
            a = min(1.0, done + part)
            v = v0 + a * (v1 - v0)
            out = self._attempt(v, None if rate is None else rate * (a - done), cuts >= 2)
            if out is None:
                part, cuts = 0.5 * part, cuts + 1
                if cuts > cutbacks:
                    raise RuntimeError("no equilibrium found at v = %g" % v)
                continue
            if out[-1]:
                part, cuts = 1.0, 0
            rate = (out[0] - self.d) / (a - done)
            self.d, self.v, done = out[0], v, a
        return self.force

    def _through_jump(self, solve, points, viscosity=0.2, holds=300):
        """Hold the load, slow the damage down, and wait until it rests."""
        law, keep = self.law, tuple(a[points].copy() for a in self.state)
        self.law = copy(law)
        self.law.viscosity, guess = viscosity, None
        try:
            for _ in range(holds):
                o = solve(guess)
                if o is None:
                    if self.law.viscosity > 1e4:
                        return None
                    self.law.viscosity *= 5
                    continue
                self.law.viscosity, guess = max(viscosity, 0.6 * self.law.viscosity), o[0]
                for a, b in zip(self.state, o[1]):
                    a[points] = b
                if self.law.viscosity <= viscosity and np.abs(o[1][1] - o[1][2]).max() < 1e-5:
                    self.law = law
                    return solve(guess)
            return None
        finally:
            self.law = law
            for a, b in zip(self.state, keep):
                a[points] = b

    @property
    def broken(self):
        """Corners of the interface faces that carry nothing any more (order as in ``DelaminationFE3D``, flattened)."""
        return self.state[1] >= 1 - max(1e-9, 2 * self.law.residual)

    def cracked_area(self):
        return float(self.weight[self.broken].sum())


class CondensedDelamination(_Driver):
    """``ahead``: how far the window reaches beyond the damaged pairs (length unit of the mesh); None = all unbroken pairs, no elimination."""

    def __init__(self, model, fixed, moved, shape, ahead=2.0):
        t = time.perf_counter()
        self._setup(model, fixed, moved, shape)
        F = np.asarray(self.Jf @ self.lu.solve(self.Jf.T.toarray()))
        self.F, self.ahead, self._groups = 0.5 * (F + F.T), ahead, None
        self.w_node = np.bincount(self.node, self.weight, self.m)
        self.offline = time.perf_counter() - t

    def restart(self, model):
        """Same arms, another interface: takes law and initial cracks of ``model`` and keeps the compliance."""
        o = copy(self)
        o.law, o.state, o.v, o.d, o._groups = model.law, tuple(np.array(a) for a in model.state), 0.0, np.zeros((self.m, 3)), None
        o.newton = o.windows = o.repeats = o.jumped = o.largest = 0
        return o

    def _choose(self):
        over = self.broken & (self.state[2] >= 1 - 1e-9)
        gone, hurt = np.ones(self.m, bool), np.zeros(self.m, bool)
        np.logical_and.at(gone, self.node, over)
        np.logical_or.at(hurt, self.node, (self.state[1] > 0) & ~over)
        near = np.ones(self.m, bool)
        if self.ahead is not None and (gone | hurt).any():
            near = cKDTree(self.xy[gone | hurt]).query(self.xy)[0] <= self.ahead
        return gone, hurt | (~gone & near), gone & (self.d[:, 0] < 0)

    def _condense(self, gone, window, closed):
        A, rest = rows3(np.flatnonzero(window)), ~gone & ~window
        spring = np.repeat(rest, 3)
        spring[::3] |= closed                                                       # contact: only against overlap
        I, F = np.flatnonzero(spring), self.F
        self._groups, self.A, self.I, self.rest = (gone, window, closed), A, I, rest
        self.Fw, self.dw, self.Y = F[np.ix_(A, A)], self.d0[A], None
        if len(I):
            S = F[np.ix_(I, I)]
            S[np.diag_indices(len(I))] += 1.0 / (self.w_node[I // 3] * self.law.K)       # springs in line with the arms
            G = F[np.ix_(I, A)]
            self.Y = sla.cho_solve(sla.cho_factor(S, lower=True, overwrite_a=True, check_finite=False), np.c_[G, self.d0[I]], check_finite=False)
            self.Fw, self.dw = self.Fw - G.T @ self.Y[:, :-1], self.dw - G.T @ self.Y[:, -1]
        at = np.full(self.m, -1)
        at[window] = np.arange(window.sum())
        self.points = np.flatnonzero(window[self.node])
        self.where = at[self.node[self.points]]
        c = len(self.points)
        self.gather = sp.csr_matrix((np.ones(3 * c), (rows3(self.where), np.arange(3 * c))), shape=(len(A), 3 * c))
        self.windows, self.largest = self.windows + 1, max(self.largest, len(A))

    def _newton(self, d, v, tol=1e-6, max_iter=25):
        old, w, n = tuple(a[self.points] for a in self.state), self.weight[self.points], len(self.A)

        def residual(d):
            T, C, new = self.law.update(d.reshape(-1, 3)[self.where], old)
            q = self.gather @ (T * w[:, None]).ravel()
            Fq = self.Fw @ q
            return d - self.dw * v + Fq, C, new, q, np.linalg.norm(Fq)
        R, C, new, q, size = residual(d)
        for it in range(max_iter):
            if np.linalg.norm(R) <= tol * max(size, 1e-14):
                self.newton += it
                return d, new, q
            B = np.zeros((n // 3, 3, 3))
            np.add.at(B, self.where, C * w[:, None, None])
            M = np.einsum("ikb,kbc->ikc", self.Fw.reshape(n, -1, 3), B, optimize=True).reshape(n, n)
            M[np.diag_indices(n)] += 1.0
            d = d - np.linalg.solve(M, R)
            R, C, new, q, size = residual(d)
            if not np.isfinite(size):
                return None
        return None

    def _attempt(self, v, guess, may_jump):
        groups, jumped = self._choose(), False
        for again in range(20):
            if self._groups is None or any((a != b).any() for a, b in zip(groups, self._groups)):
                self._condense(*groups)
            start, out = self.d.ravel()[self.A], None
            for g in ((start + guess.ravel()[self.A],) if guess is not None else ()) + (start,):
                out = out or self._newton(g.copy(), v)
            if out is None and may_jump:
                out = self._through_jump(lambda g: self._newton(start.copy() if g is None else g, v), self.points)
                self.jumped, jumped = self.jumped + (out is not None), out is not None
            if out is None:
                return None
            q = np.zeros(3 * self.m)
            q[self.A] = out[2]
            if len(self.I):
                q[self.I] = self.Y[:, -1] * v - self.Y[:, :-1] @ out[2]
            d = (self.d0 * v - self.F @ q).reshape(-1, 3)
            pull = np.sqrt(np.maximum(d[:, 0], 0) ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2)
            gone, window, closed = groups
            late = (self.rest & (pull > min(self.law.t_n, self.law.t_s) / self.law.K)) | (gone & (closed != (d[:, 0] < 0)))
            if not late.any():
                break
            self.repeats += 1
            groups = (gone & ~late, window | late, closed & ~late)
        for a, b in zip(self.state, out[1]):
            a[self.points] = b
        c = np.flatnonzero(self.rest[self.node])                                    # history of the springs
        s = d[self.node[c]]
        self.state[0][c], self.state[3][c], self.state[4][c] = np.maximum(self.state[0][c], pull[self.node[c]]), self.law.K * s, s
        self.q, self.force = q, self.stiff0 * v + float(self.d0 @ q)
        return d, jumped

    def displacement(self):
        """Displacements of the whole body in the present state."""
        u = self.u0 * self.v
        u[self.free] -= self.lu.solve(np.asarray(self.Jf.T @ self.q))
        return u


class PodDelamination(_Driver):
    """Arms projected on POD modes of the free displacements ``snapshots`` (columns, whole body) at the load values ``loads``."""

    def __init__(self, model, fixed, moved, shape, snapshots, loads, modes):
        t = time.perf_counter()
        self._setup(model, fixed, moved, shape)
        X = snapshots[self.free] - np.outer(self.u0[self.free], loads)                  # what the interface forces do
        U, self.singular, _ = np.linalg.svd(X, full_matrices=False)
        self.modes = min(modes, int((self.singular > 1e-10 * self.singular[0]).sum()))
        self.Phi = U[:, :self.modes]
        self.Kr, self.B = self.Phi.T @ (self.Kff @ self.Phi), np.asarray(self.Jf @ self.Phi)
        self.Bc = self.B.reshape(self.m, 3, -1)[self.node]                             # separation of every corner
        self.a = np.zeros(self.modes)
        self.offline = time.perf_counter() - t

    def _newton(self, a, v, tol=1e-6, max_iter=25):
        def residual(a):
            T, C, new = self.law.update((self.d0 * v).reshape(-1, 3)[self.node] + self.Bc @ a, self.state)
            t = np.einsum("cir,ci,c->r", self.Bc, T, self.weight, optimize=True)
            return self.Kr @ a + t, C, new, T, np.linalg.norm(t)
        R, C, new, T, size = residual(a)
        for it in range(max_iter):
            if np.linalg.norm(R) <= tol * max(size, 1e-14):
                self.newton += it
                return a, new, T
            CB = np.einsum("cij,cjr->cir", C * self.weight[:, None, None], self.Bc, optimize=True)
            a = a - np.linalg.solve(self.Kr + np.tensordot(self.Bc, CB, axes=([0, 1], [0, 1])), R)
            R, C, new, T, size = residual(a)
            if not np.isfinite(size):
                return None
        return None

    def _attempt(self, v, guess, may_jump):
        out, jumped, everything = self._newton(self.a.copy(), v), False, slice(None)
        if out is None and may_jump:
            out = self._through_jump(lambda g: self._newton(self.a.copy() if g is None else g, v), everything)
            self.jumped, jumped = self.jumped + (out is not None), out is not None
        if out is None:
            return None
        self.a, self.state = out[0], tuple(np.array(b) for b in out[1])
        q = np.zeros((self.m, 3))
        np.add.at(q, self.node, out[2] * self.weight[:, None])
        self.force = self.stiff0 * v + float(self.d0 @ q.ravel())
        return (self.d0 * v + self.B @ self.a).reshape(-1, 3), jumped
