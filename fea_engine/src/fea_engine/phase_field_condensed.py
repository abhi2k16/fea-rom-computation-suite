# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Fast solver for :class:`SharpInterfaceFE`: elastic arms condensed onto the interface.

Outside the interface layer both fields are linear (elastic arms, linear phase-field equation), so all those
nodes are eliminated once by static condensation (Guyan condensation, exact for a static linear part).  Only the
interface nodes, the crack faces (contact) and the loaded nodes remain, in small dense systems.

Each step is a Newton iteration on ``(u, phi)`` of the interface.  After every update of ``phi`` the
displacements are solved again exactly, so the line search only has to judge the phase-field residual.  That
stays robust when the crack snaps from element to element, where the coupled line search of
``SharpInterfaceFE.step`` stalls.  Nodes held at a bound of ``0 <= phi <= 1`` are left out of the residual.

The equations, tolerances and history are those of ``SharpInterfaceFE``; the model state is updated in place.

References (methods in this module are adopted from)
----------------------------------------------------
- Guyan (1965) AIAA J. 3:380 (static condensation).
- Qin & Feng (2026) arXiv:2604.10623 (the interface model).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"


class _Condensed:
    """``K_RR - K_RI K_II^-1 K_IR`` with recovery of the eliminated unknowns; ``Kg`` = columns of known loads."""

    def __init__(self, K, I, R, g):
        K = K.tocsc()
        self.I, self.KIR = I, K[I][:, R]
        self.lu = splu(K[I][:, I].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        S = K[R][:, R].toarray()
        for i in range(0, len(R), 200):
            S[:, i:i + 200] -= self.KIR.T @ self.lu.solve(self.KIR[:, i:i + 200].toarray())
        self.S = 0.5 * (S + S.T)
        self.g_I = self.lu.solve(g[I])
        self.g = g[R] - self.KIR.T @ self.g_I

    def recover(self, xR, factor=1.0):
        return -self.lu.solve(self.KIR @ xR) - factor * self.g_I


def solve_elastic_contact(fe, dofs, values, tol=1e-10, max_iter=200):
    """``(U, f)`` of an undamaged linear elastic ``PhaseFieldFE`` with frictionless contact and ``U[dofs] = values``;
    ``f`` = internal force.  One sparse factorisation; the contact iterations involve the crack faces only."""
    n, zero, contact = 2 * fe.nn, np.zeros(fe.nn), fe._contact
    fe._contact = None
    try:
        K = fe.assemble_u(np.zeros(n), zero)[1].tocsr()
    finally:
        fe._contact = contact
    free = np.ones(n, bool)
    free[dofs] = False
    keep = np.zeros(n, bool)
    if contact is not None:
        keep[np.r_[contact[0], contact[1]]] = True
    keep &= free
    U = np.zeros(n)
    U[dofs] = values
    I, R = np.flatnonzero(free & ~keep), np.flatnonzero(keep)
    c = _Condensed(K, I, R, np.asarray(K @ U).ravel())
    u = np.zeros(len(R))

    def residual(v, tangent=True):
        U[R] = v
        _, fc, Kc = fe._contact_terms(U, tangent)
        return c.S @ v + c.g + fc[R], fc, Kc
    if contact is not None:
        for _ in range(max_iter):
            f, fc, Kc = residual(u)
            if np.linalg.norm(f) <= tol * np.linalg.norm(c.g):
                break
            du = np.linalg.solve(c.S + Kc[R][:, R].toarray(), -f)
            s0, lo, hi, al = abs(f @ du), 0.0, 1.0, 1.0
            for _ls in range(25):
                sl = residual(u + al * du, False)[0] @ du
                if sl <= 0.1 * s0 and (al == 1.0 or sl >= -0.1 * s0):
                    break
                lo, hi = (lo, al) if sl > 0 else (al, hi)
                al = 0.5 * (lo + hi)
            u = u + al * du
        else:
            raise RuntimeError("elastic contact solve did not converge")
    U[R] = u
    U[I] = c.recover(u)
    return U, np.asarray(K @ U).ravel() + (fc if contact is not None else 0.0)


class _UpdatedInverse:
    """Solves ``(S + P) x = b`` for a fixed dense ``S`` and a sparse symmetric ``P`` that changes in a few rows only.

    Keeps a dense inverse for one ``P`` and corrects it for the changed rows (Woodbury identity); the inverse is
    renewed when too many rows have changed.  While a crack grows, only the rows near its tip change much; changes
    below ``drop`` are left out of the inverse and recovered in :meth:`solve` by iterating on the exact residual."""

    drop = 1e-5

    def __init__(self, S, limit=0.25):
        self.S, self.n, self.max_rows, self.P0 = S, len(S), max(20, int(limit * len(S))), None

    def set(self, P):
        self.P = P = P.tocsr()
        if self.P0 is not None:
            D = (P - self.P0).tocoo()
            big = np.abs(D.data) > self.drop * self.scale
            J = np.unique(np.r_[D.row[big], D.col[big]])
            if len(J) <= self.max_rows:
                D.data[~big] = 0.0
                self.J, M = J, D.tocsr()[J][:, J].toarray()
                self.HJ = self.H[:, J]
                self.W = np.linalg.solve(np.eye(len(J)) + M @ self.HJ[J], M)
                return self
        return self._renew()

    def _renew(self):
        P = self.P
        K = self.S.copy()
        Q = P.tocoo()
        K[Q.row, Q.col] += Q.data
        self.H, self.P0 = np.linalg.inv(K), P
        self.scale = max(np.abs(P.data).max(initial=0.0), 1e-300)
        self.J, self.HJ, self.W = np.zeros(0, int), self.H[:, :0], np.zeros((0, 0))
        return self

    def _apply(self, b):
        y = self.H @ b
        return y - self.HJ @ (self.W @ y[self.J])

    def solve(self, b):
        for _ in range(2):
            x, last = self._apply(b), np.inf
            for _k in range(12):
                dx = self._apply(b - self.S @ x - self.P @ x)
                size = np.abs(dx).max()
                if not size < 0.5 * last:                                # rounding level reached, or no convergence
                    break
                x, last = x + dx, size
                if size <= 1e-11 * np.abs(x).max():
                    return x
            if last <= 1e-7 * np.abs(x).max():
                return x
            self._renew()
        return x

    def sandwich(self, A, B):
        """``A (S + P)^-1 B`` for sparse ``A`` and ``B``."""
        AH, HB = A @ self.H, (B.T @ self.H.T).T
        return (B.T @ AH.T).T - (A @ self.HJ) @ (self.W @ HB[self.J])


class CondensedSolver:
    """``step(amp)`` for a ``SharpInterfaceFE`` model ``m``.

    Either ``load``/``pattern`` prescribe ``U[load] = amp * pattern`` (dofs in both ``fixed`` and ``load`` follow
    ``load``), or, without them, the model must carry a load constraint (``m.constrain``) and ``amp`` is its
    ``delta``.  Position-dependent toughness and the B-K law are supported."""

    def __init__(self, m, fixed, load=None, pattern=None):
        if load is None and m._b is None:
            raise ValueError("give load and pattern, or define a load constraint with m.constrain(...)")
        self.m, self.prescribed = m, load is not None
        n2 = 2 * m.nn
        n = np.unique(m.elems[m.layer])
        self.uD = np.zeros(n2)
        dof = np.asarray(fixed, int)
        if self.prescribed:
            self.uD[np.asarray(load, int)] = pattern
            dof = np.unique(np.r_[dof, np.asarray(load, int)])
        free = np.ones(n2, bool)
        free[dof] = False
        keep = np.zeros(n2, bool)
        keep[np.r_[2 * n, 2 * n + 1]] = True
        if m._b is not None:
            keep[m._b != 0] = True
        if m._dead is not None:
            keep[m._dead != 0] = True
        if m.fe._contact is not None:
            keep[np.r_[m.fe._contact[0], m.fe._contact[1]]] = True
        keep &= free
        self.R = np.flatnonzero(keep)
        gu = np.asarray(m.K0 @ self.uD).ravel()
        cu = self.cu = _Condensed(m.K0, np.flatnonzero(free & ~keep), self.R, gu)
        self.S, self.gu = cu.S, cu.g
        self.kdd = float(self.uD @ gu - gu[cu.I] @ cu.g_I)               # stiffness of the prescribed motion
        pk, pf = np.zeros(m.nn, bool), np.zeros(m.nn, bool)
        pk[n], pf[m._pf] = True, True
        self.Q = np.flatnonzero(pk & pf)
        self.phi0 = np.where(pf, 0.0, m.phi)                             # phi = 1 on existing crack faces
        cp = self.cp = _Condensed(m.Kp, np.flatnonzero(pf & ~pk), self.Q, np.asarray(m.Kp @ self.phi0).ravel())
        self.Sp, self.gp = cp.S, cp.g
        self.BR, self.NQ = m.B[:, self.R].tocsr(), m.N[:, self.Q].tocsr()
        self.eD, self.n0 = m.B @ self.uD, m.N @ self.phi0
        self.w3 = np.repeat(m.wq, 3)
        if m._b is not None:
            self.b = m._b[self.R]
            self.S = self.S + m._kb * np.outer(self.b, self.b)
        self._inv = _UpdatedInverse(self.S)
        k = 3 * len(m.iq)
        i, q = np.arange(k).reshape(-1, 3), np.arange(len(m.iq))
        self._ij = (np.repeat(i, 3, axis=1).ravel(), np.tile(i, (1, 3)).ravel()), i.ravel(), np.repeat(q, 3), k, len(q)

    # ------------------------------------------------------------------ residual and tangents
    def _eval(self, u, ph, amp, tangent=True):
        m = self.m
        out = m._law((self.BR @ u + (amp * self.eD if self.prescribed else 0.0)).reshape(-1, 3), self.NQ @ ph + self.n0, m.w, tangent)
        f = self.S @ u + self.BR.T @ (out[1].ravel() * self.w3) + (amp * self.gu if self.prescribed else 0.0)
        if m._b is not None:
            f = f - m._kb * m.delta * self.b
        if m._dead is not None:
            f = f - m._dead[self.R]
        r = self.Sp @ ph + self.gp - self.NQ.T @ (out[2] * m.wq)
        Kc = None
        if m.fe._contact is not None:
            U = amp * self.uD if self.prescribed else np.zeros(2 * m.nn)
            U[self.R] = u
            _, fc, Kc = m.fe._contact_terms(U, tangent)
            f = f + fc[self.R]
            Kc = Kc[self.R][:, self.R] if tangent else None
        return f, r, out, Kc

    def _tangent(self, out, Kc):
        """Displacement tangent at the current state, ready to solve with."""
        ij, _i, _q, k, _n = self._ij
        D = sp.csr_matrix(((out[4] * self.m.wq[:, None, None]).ravel(), ij), shape=(k, k))
        P = self.BR.T @ D @ self.BR
        return self._inv.set(P if Kc is None else P + Kc)

    def _solve_u(self, u, ph, amp):
        """Displacement at fixed ``phi``: convex, Newton with a line search on the directional derivative."""
        m = self.m
        for _ in range(60):
            f, _r, out, Kc = self._eval(u, ph, amp)
            if m._b is not None:
                ref = max(abs(m._kb * (m.delta - self.b @ u)), m._f_floor)
                tol = 1e-12 * m._kb * abs(m.delta) + 1e-9 * ref
            else:
                tol = 1e-9 * max(abs(self.gu @ u + amp * self.kdd) / max(np.abs(self.uD).max(), 1e-300), m._f_floor)
            if np.abs(f).max() <= tol:
                break
            du = self._tangent(out, Kc).solve(-f)
            s0, lo, hi, al = abs(f @ du), 0.0, 1.0, 1.0
            for _ls in range(15):
                sl = self._eval(u + al * du, ph, amp, False)[0] @ du
                if sl <= 0.1 * s0 and (al == 1.0 or sl >= -0.1 * s0):
                    break
                lo, hi = (lo, al) if sl > 0 else (al, hi)
                al = 0.5 * (lo + hi)
            u = u + al * du
            if np.abs(al * du).max() < 1e-13:
                break
        return u

    @staticmethod
    def _held(ph, r):
        """Nodes at a bound of 0 <= phi <= 1 whose residual pushes them against it (converged by definition)."""
        return ((ph <= 0.0) & (r > 0)) | ((ph >= 1.0) & (r < 0))

    def _newton(self, u, ph, amp, tol, max_iter, visc=0.0):
        m, ph0, V = self.m, ph.copy(), visc * self.m._visc[self.Q]
        u = self._solve_u(u, ph, amp)
        for it in range(max_iter + 1):
            f, r, out, Kc = self._eval(u, ph, amp)
            r = r + V * (ph - ph0)
            act = self._held(ph, r)
            r = np.where(act, 0.0, r)
            ps = max(np.abs(self.Sp @ ph).max(), 1e-6)
            r0 = np.linalg.norm(r) / ps
            if r0 <= tol * np.sqrt(len(r)):
                return True, u, ph, it, out
            if it == max_iter:
                break
            _ij, i, q, k, n = self._ij
            up = sp.csr_matrix(((out[5] * m.wq[:, None]).ravel(), (i, q)), shape=(k, n))
            pu = sp.csr_matrix(((out[6] * m.wq[:, None]).ravel(), (q, i)), shape=(n, k))
            Kup, Kpu = (self.BR.T @ up @ self.NQ).tocsr(), -(self.NQ.T @ pu @ self.BR).tocsr()
            Kpp = self.Sp - (self.NQ.T @ sp.diags(out[7] * m.wq) @ self.NQ).toarray() + np.diag(V)
            F = self._tangent(out, Kc)
            y = F.solve(-f)
            fr = ~act
            dp = np.zeros_like(ph)
            dp[fr] = np.linalg.solve((Kpp - F.sandwich(Kpu, Kup))[np.ix_(fr, fr)], (-r - Kpu @ y)[fr])
            du = y - F.solve(Kup @ dp)
            al, best = min(1.0, 0.3 / max(np.abs(dp).max(), 1e-12)), None
            for _ in range(8):
                pn = np.clip(ph + al * dp, 0.0, 1.0)
                un = self._solve_u(u + al * du, pn, amp)
                rv = self._eval(un, pn, amp, False)[1] + V * (pn - ph0)
                rn = np.linalg.norm(np.where(self._held(pn, rv), 0.0, rv)) / ps
                if best is None or rn < best[0]:
                    best = (rn, un, pn)
                if rn < (1 - 0.1 * al) * r0:
                    break
                al *= 0.5
            if best[0] > 0.999 * r0:
                break                                                   # stagnation, see _advance
            u, ph = best[1], best[2]
        return False, u, ph, it, None

    def _advance(self, u, ph, amp, tol, max_iter, max_damped=150):
        """Newton; if it stagnates (the crack jumps), follow the damped phase-field equation from the start of
        the step and lower the damping until the undamped Newton converges.  The result has no damping."""
        ok, u1, p1, its, out = self._newton(u, ph, amp, tol, max_iter)
        if ok:
            return ok, u1, p1, its, 0, out
        ua, pa, v = u, ph, 10.0
        for n in range(1, max_damped + 1):
            good, ub, pb, k, _o = self._newton(ua, pa, amp, 100 * tol, 15, visc=v)
            its += k
            if not good:
                v *= 4.0
                if v > 1e6:
                    break
                continue
            moved = np.abs(pb - pa).max()
            ua, pa, v = ub, pb, 0.4 * v
            if moved < 0.02 or v < 0.05:
                ok, u1, p1, k, out = self._newton(ua, pa, amp, tol, max_iter)
                its += k
                if ok:
                    return True, u1, p1, its, n, out
                v = max(v, 0.05)
        return False, u, ph, its, n, None

    # ------------------------------------------------------------------ one step
    def step(self, amp, tol=1e-7, max_iter=60, mix_tol=0.002, max_mix=12, max_damped=150):
        """Advance to ``amp``.  Returns ``converged, iterations, damped, load, elastic`` (``load`` is work-conjugate to
        ``amp``).  An unconverged step leaves the model unchanged.  ``max_damped`` limits the damped solves; a small
        value gives up early, which is faster if the caller can cut the step."""
        m = self.m
        old, start = getattr(m, "delta", 0.0), m.mix.copy()
        if not self.prescribed:
            m.delta = float(amp)
        u, ph, its, damped, bk = m.U[self.R].copy(), m.phi[self.Q].copy(), 0, 0, m.GII is not None and m.eta is not None
        for k in range(max_mix if bk else 1):
            ok, u, ph, it, n, out = self._advance(u, ph, amp, tol, max_iter, max_damped)
            its, damped = its + it, damped + n
            if not ok:
                break
            U = np.zeros(2 * m.nn)
            U[self.R] = u
            if self.prescribed:
                U += amp * self.uD
            if not bk:
                break
            new, lam = m._local_mix(U, out[0]), m.lam.copy()
            m._set_mix(new if k < 3 else 0.5 * (new + m.mix))
            hit = out[0] > 0
            err = np.abs(m.lam - lam)[hit] / lam[hit] if hit.any() else np.zeros(1)
            if err.max() <= mix_tol:
                break
        else:
            ok = float(np.mean(err)) <= 5 * mix_tol
        if not ok:
            m.delta = old
            m._set_mix(start)
            return {"converged": False, "iterations": its, "damped": damped, "reason": "no convergence"}
        m._last, m._work = m._local_work(U, out[0])
        if not bk:
            m.mix = m._local_mix(U, out[0])
        lin = 0.5 * float(u @ (self.cu.S @ u)) + amp * float(self.gu @ u) + 0.5 * amp ** 2 * self.kdd if self.prescribed \
            else 0.5 * float(u @ (self.cu.S @ u))
        U[self.cu.I] = self.cu.recover(u, amp if self.prescribed else 0.0)
        p = self.phi0.copy()
        p[self.Q] = ph
        p[self.cp.I] = self.cp.recover(ph)
        m.U, m.phi, m.w = U, p, out[0]
        load = float(self.gu @ u + amp * self.kdd) if self.prescribed else float(m.load_value())
        return {"converged": True, "iterations": its, "damped": damped, "load": load, "elastic": lin + float(np.sum(out[3] * m.wq))}
