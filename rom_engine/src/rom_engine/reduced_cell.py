# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Reduced model of a periodic unit cell with plasticity: POD of the fluctuation and empirical cubature.

The full cell (``fea_engine.ViscoplasticCell``) solves for the displacement fluctuation at every node.  Here the fluctuation
is a combination of a few modes taken from full runs, and the stresses are computed at a few integration points with new positive
weights.  The history variables exist at those points only, so the online cost does not depend on the size of the mesh.

The unknowns are ``x = (q, E)``: mode amplitudes and the macroscopic strain.  At point ``p`` the strain is ``E + B_p q``, and with
``A_p = [B_p, I]`` both the equilibrium of the modes and the macroscopic stress are sums of ``A_p^T sigma_p``::

    sum_p w_p A_p^T sigma_p = (0, V S)        (S: the macroscopic stress, prescribed where E is free)

so one cubature rule covers both.  Elastic phases are linear in ``x`` and are integrated exactly, once.

The class duck-types the cell (``BT, w, volume, materials, at, time``); ``rom_engine`` does not import ``fea_engine``.

The model is only as good as its training runs: check it on load paths that were not used.

References (methods in this module are adopted from)
----------------------------------------------------
- Hernandez, Caicedo & Ferrer (2017) Comput. Methods Appl. Mech. Engrg. 313:687 (empirical cubature).
- Lange, Huetter & Kiefer (2024) Comput. Methods Appl. Mech. Engrg. 418:116522 (POD and cubature for unit cells).
"""
from __future__ import annotations

import numpy as np

from .cubature import cubature_weights

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["ReducedCell", "ReducedCellMaterial", "cell_snapshots"]


def cell_snapshots(cell, times, strain=None, stress=None):
    """Run a full cell and keep what training needs: ``(fluctuations (n, steps), stresses (steps, points, 6))``.

    ``strain`` and ``stress`` as in ``ViscoplasticCell.run``."""
    w, s = [], []
    for t in times:
        cell.step(max(t - cell.time, 0.0), strain(t) if callable(strain) else strain, stress(t) if callable(stress) else stress)
        w.append(cell.fluctuation.copy())
        s.append(cell.sig.copy())
    return np.array(w).T, np.array(s)


def _stress_modes(S, points, weights, most):
    """POD modes of the stresses at ``points``, times their singular values: ``(k, len(points), 6)`` with ``k <= most``."""
    X = S[:, points].reshape(len(S), -1)
    root = np.sqrt(np.repeat(weights, 6))
    C = np.zeros((len(S), len(S)))
    for a in range(0, X.shape[1], 20000):                                      # in blocks: no second copy of the snapshots
        Y = X[:, a:a + 20000] * root[a:a + 20000]
        C += Y @ Y.T
    ev, U = np.linalg.eigh(C)
    ev, U = ev[::-1], U[:, ::-1]
    k = min(max(1, int((ev > 1e-10 * ev[0]).sum())), most)                     # singular values above 1e-5 of the largest
    return (U[:, :k].T @ X).reshape(k, len(points), 6)


class ReducedCell:
    """Reduced unit cell with the ``step`` / ``run`` / ``tangent`` interface of the full one.

    ``cell``: a new ``ViscoplasticCell`` (not yet loaded).  ``fluctuations (n, ns)`` and ``stresses (ns, points, 6)``: training
    states, for example from :func:`cell_snapshots` of several load paths, joined.  ``n_modes``: number of displacement modes
    (all independent ones if omitted).  ``n_points``: about how many integration points of the inelastic phases to keep (all if
    omitted).  ``stress_modes``: the cubature is trained on at most this many POD modes of the training stresses, which keeps
    its matrix small.  Thermal strains and plane stress are not supported.

    After each step: ``strain``, ``stress`` (macroscopic), ``time``, ``q``; ``points`` and ``weights`` of the rule and
    ``info`` from the training."""

    def __init__(self, cell, fluctuations, stresses, n_modes=None, n_points=None, stress_modes=40):
        W, S = np.asarray(fluctuations, float), np.asarray(stresses, float)
        npts = len(cell.w)
        if W.ndim != 2 or W.shape[0] != cell.BT.shape[1] or S.shape != (W.shape[1], npts, 6):
            raise ValueError("fluctuations must be (unknowns, states) and stresses (states, points, 6) of this cell")
        if cell.nc != 6:
            raise ValueError("only cells with six strain components")
        root = np.sqrt(np.repeat(cell.w, 6))
        X = np.asarray(cell.BT @ W) * root[:, None]                            # weighted strain fluctuations
        # method of snapshots, through a QR so that small singular values stay accurate
        R = np.linalg.qr(X, mode="r")
        _, s, Vt = np.linalg.svd(R)
        rank = int((s > 1e-9 * s[0]).sum()) if len(s) and s[0] > 0 else 0
        r = rank if n_modes is None else min(int(n_modes), rank)
        if r < 1:
            raise ValueError("no fluctuation in the training states")
        combine = Vt[:r].T / s[:r]
        self.modes = W @ combine                                               # fluctuation unknowns of each mode
        B = (X @ combine / root[:, None]).reshape(npts, 6, r)
        self.n_modes, self.singular_values, self.volume = r, s, cell.volume
        A = np.concatenate([B, np.broadcast_to(np.eye(6), (npts, 6, 6))], axis=2)

        self.materials, at, self.K_linear = [], [], np.zeros((r + 6, r + 6))
        for mat, i in zip(cell.materials, cell.at):
            if hasattr(mat, "update"):
                self.materials.append(mat)
                at.append(np.asarray(i))
            else:                                                              # elastic: exact and constant
                self.K_linear += np.einsum("pia,ij,pjb,p->ab", A[i], mat, A[i], cell.w[i], optimize=True)
        if not at:
            raise ValueError("the cell has no inelastic phase")
        candidates = np.concatenate(at)
        full = cell.w[candidates]
        if n_points is None:
            weights, self.info = full, {"n_selected": len(candidates)}
        else:
            if n_points < 2:
                raise ValueError("n_points must be at least 2")
            scale = np.r_[np.ones(r), np.full(6, 1 / np.sqrt(cell.volume))]      # modes are about 1/sqrt(V)
            stresses_m = _stress_modes(S, candidates, cell.w[candidates], int(stress_modes))
            G = np.empty((len(stresses_m) * (r + 6), len(candidates)))
            for k, sig in enumerate(stresses_m):
                G[k * (r + 6):(k + 1) * (r + 6)] = (np.einsum("pia,pi->ap", A[candidates], sig) * scale[:, None])
            weights, self.info = cubature_weights(G, weights=full, n_modes=int(n_points) - 1, tol=1e-10)
            self.info["stress_modes"] = len(stresses_m)
        keep = weights > 0
        self.points, self.weights = candidates[keep], weights[keep]
        self.n_points = len(self.points)
        # the points of each material, as positions in the reduced set
        start, self.groups, order = 0, [], []
        for i in at:
            local = np.flatnonzero(keep[start:start + len(i)])
            self.groups.append(slice(len(order), len(order) + len(local)))
            order += list(local + start)
            start += len(i)
        self.A = A[self.points]
        self.reset()

    def reset(self):
        """Back to the unloaded, undeformed state, keeping the modes and the rule."""
        self.state = [m.virgin(g.stop - g.start) for m, g in zip(self.materials, self.groups)]
        self.q, self.strain, self.stress, self.time = np.zeros(self.n_modes), np.zeros(6), np.zeros(6), 0.0
        self._K = None

    def _evaluate(self, x, dt):
        """Internal forces (r + 6), tangent, the size of the terms and the trial state for the unknowns ``x``."""
        eps = self.A @ x
        sig, T, state = np.empty_like(eps), np.empty((len(eps), 6, 6)), []
        for mat, g, s in zip(self.materials, self.groups, self.state):
            sig[g], T[g], new = mat.update(eps[g], s, dt)
            state.append(new)
        ws = sig * self.weights[:, None]
        linear = self.K_linear @ x
        f = np.einsum("pia,pi->a", self.A, ws) + linear
        size = np.linalg.norm(np.einsum("pia,pi->a", np.abs(self.A), np.abs(ws))) + np.linalg.norm(linear)
        AT = self.A.reshape(-1, self.A.shape[2])
        K = AT.T @ ((T * self.weights[:, None, None]) @ self.A).reshape(AT.shape) + self.K_linear
        return f, K, size, state

    def step(self, dt, strain=None, stress=None, tol=1e-9, max_iter=25, cutbacks=8):
        """Advance by ``dt``.  Per component give the macroscopic ``strain`` or, where ``strain`` is ``nan``, the ``stress``
        (0 by default).  Returns ``(strain, stress)``."""
        if dt < 0:
            raise ValueError("the time step must not be negative")
        E1 = np.full(6, np.nan) if strain is None else np.array(strain, float)
        free = np.isnan(E1)
        S1 = np.zeros(6) if stress is None else np.asarray(stress, float)
        r = self.n_modes
        unknown = np.r_[np.arange(r), r + np.flatnonzero(free)]
        E0, S0, done, part, cuts = self.strain, self.stress, 0.0, 1.0, 0
        while done < 1 - 1e-12:
            a = min(1.0, done + part)
            E = np.where(free, self.strain, E0 + a * (np.where(free, 0.0, E1) - E0))
            target = np.r_[np.zeros(r), self.volume * np.where(free, S0 + a * (S1 - S0), 0.0)]
            x = self._newton((a - done) * dt, np.r_[self.q, E], target, unknown, tol, max_iter)
            if x is None:
                part, cuts = 0.5 * part, cuts + 1
                if cuts > cutbacks:
                    raise RuntimeError("the reduced cell did not converge after time %g" % self.time)
                continue
            self.time, done = self.time + (a - done) * dt, a
        return self.strain, self.stress

    def _newton(self, dt, x, target, unknown, tol, max_iter):
        x = x.copy()
        previous = np.r_[self.q, self.strain]
        if self._K is None:                                                    # elastic tangent: a step without plastic flow
            self._K = self._evaluate(previous, 0.0)[1]
        K = self._K
        try:
            jump = x - previous                                                # prescribed strain increment
            if np.any(jump):
                f = self._evaluate(previous, dt)[0] - target + K @ jump
            else:
                f = self._evaluate(x, dt)[0] - target
            x[unknown] -= np.linalg.solve(K[np.ix_(unknown, unknown)], f[unknown])
            last = None
            for _ in range(max_iter):
                f, K, size, state = self._evaluate(x, dt)
                res = np.linalg.norm((f - target)[unknown])
                if not np.isfinite(res):
                    return None
                if res <= tol * max(size, np.linalg.norm(target), 1e-300) or size == 0:
                    self.q, self.strain = x[:self.n_modes], x[self.n_modes:]
                    self.stress, self.state, self._K = f[self.n_modes:] / self.volume, state, K
                    return x
                if last is not None and res > last[0] and last[2] > 1 / 64:       # step back along the last direction
                    step = 0.5 * last[2]
                    x = last[1].copy()
                    x[unknown] += step * last[3]
                    last = (last[0], last[1], step, last[3])
                    continue
                d = -np.linalg.solve(K[np.ix_(unknown, unknown)], (f - target)[unknown])
                last = (res, x.copy(), 1.0, d)
                x[unknown] += d
        except (FloatingPointError, np.linalg.LinAlgError):
            pass
        return None

    def run(self, times, strain=None, stress=None, **options):
        """Step through ``times``; returns the histories ``(strain, stress)``, one row per time."""
        def at(v, t):
            return v(t) if callable(v) else v
        out = [tuple(v.copy() for v in self.step(max(t - self.time, 0.0), at(strain, t), at(stress, t), **options)) for t in times]
        return np.array([o[0] for o in out]), np.array([o[1] for o in out])

    def tangent(self):
        """Macroscopic tangent ``d stress / d strain`` (6x6) of the last step."""
        K = self._K if self._K is not None else self._evaluate(np.r_[self.q, self.strain], 0.0)[1]
        r = self.n_modes
        return (K[r:, r:] - K[r:, :r] @ np.linalg.solve(K[:r, :r], K[:r, r:])) / self.volume

    def fluctuation(self):
        """Displacement fluctuation of the full cell for the present state."""
        return self.modes @ self.q


class ReducedCellMaterial:
    """A :class:`ReducedCell` as the material of a finite element model (two scales, "FE2").

    It has the ``C`` / ``virgin`` / ``update`` of the materials of ``fea_engine.ViscoplasticStructure``: every integration point
    of the structure carries its own mode amplitudes and history, and all points are solved together::

        structure = ViscoplasticStructure(mesh, [ReducedCellMaterial(rom)], fixed, kind="plane strain", quad_order=2)

    The macroscopic strain is prescribed in all six components, so the reduced cell must have been trained on the strain
    states that occur in the structure.  ``structure.p`` is the mean accumulated plastic strain of the inelastic phases of the
    cell.  ``tol``, ``max_iter``: Newton iterations of the cells; ``block``: cells solved together (limits memory)."""

    def __init__(self, cell, tol=1e-9, max_iter=30, block=256):
        self.cell, self.tol, self.max_iter, self.block = cell, tol, max_iter, int(block)
        r, V = cell.n_modes, cell.volume
        A = cell.A
        T = np.empty((len(A), 6, 6))
        for mat, g in zip(cell.materials, cell.groups):
            T[g] = mat.C
        AT = A.reshape(-1, r + 6)
        K = AT.T @ ((T * cell.weights[:, None, None]) @ A).reshape(AT.shape) + cell.K_linear
        self._dqdE = -np.linalg.solve(K[:r, :r], K[:r, r:])
        C = (K[r:, r:] + K[r:, :r] @ self._dqdE) / V
        self.C = 0.5 * (C + C.T)
        self._p_weight = cell.weights / cell.weights.sum()

    def virgin(self, N):
        """State of ``N`` points: ``(q, mean plastic strain, histories, strain, d q / d strain)``."""
        c = self.cell
        histories = [m.virgin(N * (g.stop - g.start)) for m, g in zip(c.materials, c.groups)]
        return (np.zeros((N, c.n_modes)), np.zeros(N), histories, np.zeros((N, 6)), np.tile(self._dqdE, (N, 1, 1)))

    def update(self, eps, state, dt):
        """``(sigma (N, 6), tangent (N, 6, 6), new state)`` for the strains ``eps (N, 6)``; ``state`` is not changed."""
        eps = np.asarray(eps, float)
        out = [self._solve(eps[a:a + self.block], self._take(state, a, len(eps[a:a + self.block])), dt)
               for a in range(0, len(eps), self.block)]
        sig, T = np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
        histories = [tuple(np.concatenate([o[2][2][k][j] for o in out]) for j in range(len(out[0][2][2][k])))
                     for k in range(len(self.cell.materials))]
        new = (np.concatenate([o[2][0] for o in out]), np.concatenate([o[2][1] for o in out]), histories, eps.copy(),
               np.concatenate([o[2][4] for o in out]))
        return sig, T, new

    def _take(self, state, start, n):
        """The state of the points ``start ... start + n - 1``."""
        q, p, histories, strain, dqdE = state
        sizes = [g.stop - g.start for g in self.cell.groups]
        part = [tuple(h[start * m:(start + n) * m] for h in hist) for hist, m in zip(histories, sizes)]
        return q[start:start + n], p[start:start + n], part, strain[start:start + n], dqdE[start:start + n]

    def _solve(self, eps, state, dt):
        c, r = self.cell, self.cell.n_modes
        A, w, m = c.A, c.weights, len(c.A)
        AT, absA = A.reshape(6 * m, r + 6).T, np.abs(A)
        q_old, _, histories, strain_old, dqdE_old = state
        N = len(eps)
        q = q_old + np.einsum("nij,nj->ni", dqdE_old, eps - strain_old)         # predictor
        sig, T = np.empty((N, 6)), np.empty((N, 6, 6))
        dqdE, p = np.empty((N, r, 6)), np.empty(N)
        new = [tuple(np.empty_like(h) for h in hist) for hist in histories]
        active, last = np.arange(N), None
        for _ in range(self.max_iter):
            n = len(active)
            x = np.concatenate([q[active], eps[active]], axis=1)
            e = np.einsum("mij,nj->nmi", A, x)
            s, D = np.empty_like(e), np.empty((n, m, 6, 6))
            trial, plastic = [], np.zeros((n, m))
            for mat, g, hist in zip(c.materials, c.groups, histories):
                k = g.stop - g.start
                rows = (active[:, None] * k + np.arange(k)).ravel()
                s_g, D_g, h_g = mat.update(e[:, g].reshape(-1, 6), tuple(h[rows] for h in hist), dt)
                s[:, g], D[:, g] = s_g.reshape(n, k, 6), D_g.reshape(n, k, 6, 6)
                trial.append((rows, k, h_g))
                plastic[:, g] = h_g[1].reshape(n, k)
            ws = s * w[None, :, None]
            linear = x @ c.K_linear.T
            f = np.einsum("mia,nmi->na", A, ws, optimize=True) + linear
            size = np.linalg.norm(np.einsum("mia,nmi->na", absA, np.abs(ws), optimize=True) + np.abs(linear), axis=1)
            res = np.linalg.norm(f[:, :r], axis=1)
            if not np.isfinite(res).all():
                raise FloatingPointError("a reduced cell did not converge")
            DA = np.matmul(D * w[None, :, None, None], A[None]).reshape(n, 6 * m, r + 6)
            K = np.matmul(AT[None], DA) + c.K_linear
            done = res <= self.tol * np.maximum(size, 1e-300)
            done |= size == 0
            i = active[done]
            if len(i):
                Kd = K[done]
                dqdE[i] = -np.linalg.solve(Kd[:, :r, :r], Kd[:, :r, r:])
                T[i] = (Kd[:, r:, r:] + Kd[:, r:, :r] @ dqdE[i]) / c.volume
                sig[i] = f[done, r:] / c.volume
                p[i] = plastic[done] @ self._p_weight
                for (rows, k, h_g), target in zip(trial, new):
                    keep = np.repeat(done, k)
                    for t, h in zip(target, h_g):
                        t[rows[keep]] = h[keep]
            if done.all():
                return sig, T, (q, p, new, eps.copy(), dqdE)
            go = ~done
            d = -np.linalg.solve(K[go][:, :r, :r], f[go, :r, None])[:, :, 0]
            index = active[go]
            if last is not None:                                               # step back where the residual grew
                before = last[0][np.searchsorted(active_before, index)]
                worse = res[go] > before
                half = 0.5 * last[1][np.searchsorted(active_before, index)]
                back = worse & (np.linalg.norm(half, axis=1) > 1e-14)
                d[back] = -half[back]                                          # q - half the last step
                res_keep = np.where(back, before, res[go])
                step = np.where(back[:, None], half, d)
            else:
                res_keep, step = res[go], d
            q[index] += d
            last, active_before, active = (res_keep, step), index, index
        raise FloatingPointError("a reduced cell did not converge")
