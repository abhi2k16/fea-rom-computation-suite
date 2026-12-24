# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Sharp-diffusive phase-field model for a weak interface (Omega^2 / p-model).

Two fields share the work that a single damage field does in AT1/AT2:

- ``w`` (omega >= 0, one value per Gauss point) degrades the stiffness, and only in the
  one-element-thick interface layer.  ``w = 0`` intact, ``w -> inf`` broken.
- ``phi`` in [0, 1] is the phase field.  It spreads over ``ell`` into the arms and carries the fracture
  energy, but it does *not* soften the arms.

Energy (p-model, ``xi = (1 - phi)^p``)::

    Gc / (2 ell) (phi^2 + ell^2 |grad phi|^2) + Gc / ell xi^2 w
      + 1/2 eps:C:eps - (1 - g1) <s_n>^2 / (2 E') - (1 - g2) tau^2 / (2 mu),   g_i = 1 / (1 + c_i w)

    c1 = 2 E' G_int / (ell sigma_c^2) ,   c2 = 2 mu G_int / (ell tau_c^2)

An interfacial source term replaces ``G_int`` by the toughness of the arms in the ``w`` term of the
``phi`` equation, which makes the interface toughness independent of the arms.  In the limit of a thin
layer the interface obeys the cohesive law ::

    sigma_eff / sigma_c = (1 - phi)^p ,   jump_eff / (2 G_int / sigma_c) = phi (1 - phi)^(1 - p) / p

whose area is ``G_int``, with ``sigma_eff^2 = <s_n>^2 + (sigma_c / tau_c)^2 tau^2``.

Differences from the paper: the crack normal is fixed to the interface normal (y) instead of being
optimised, the arms are elastic (no bulk cracking), ``w`` is condensed at the Gauss points, and
``(u, phi)`` are solved together by Newton's method instead of a staggered scheme.
With ``G_IIc`` the toughness depends
on the mode ratio (linear or B-K law; not in the paper); otherwise one ``G_int`` serves both modes.

References (methods in this module are adopted from)
----------------------------------------------------
- Qin & Feng (2026) arXiv:2604.10623 (interfacial source term, unified model).
- Feng & Hai (2025); Feng & Li (2023, 2026), as cited there (Omega^2 model, directional split).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .phase_field import PhaseFieldFE
from .phase_field_delamination import _bcs, _window_grid, _fill

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"


def cohesive_law(phi, sigma_c, G, p=1.5):
    """``(jump, traction)`` of the p-model for phase-field values ``phi``."""
    phi = np.asarray(phi, float)
    return 2.0 * G / sigma_c * phi * (1 - phi) ** (1 - p) / p, sigma_c * (1 - phi) ** p


def bk_toughness(mix, G_Ic, G_IIc, eta=2.0):
    """Benzeggagh-Kenane toughness ``G_Ic + (G_IIc - G_Ic) mix^eta`` for ``mix = G_II / G``."""
    return G_Ic + (G_IIc - G_Ic) * np.clip(mix, 0.0, 1.0) ** eta


def mixed_toughness(mix, G_Ic, G_IIc=None, eta=None):
    """Toughness at ``mix = G_II / G``: linear law ``G_I/G_Ic + G_II/G_IIc = 1`` or, with ``eta``, B-K."""
    mix = np.clip(np.asarray(mix, float), 0.0, 1.0)
    if G_IIc is None:
        return np.broadcast_to(np.asarray(G_Ic, float), mix.shape).copy() if np.ndim(G_Ic) else np.full(mix.shape, float(G_Ic))
    if eta is None:
        return 1.0 / ((1.0 - mix) / G_Ic + mix / G_IIc)
    return bk_toughness(mix, G_Ic, G_IIc, eta)


class SharpInterfaceFE:
    """Elastic arms joined by a one-element interface layer (plane strain, Quad4).

    ``interface``: boolean mask of the interface elements (layer normal = y).
    ``G_arm`` only scales the phase-field equation in the arms.
    ``G_IIc``: separate mode II toughness (``G_int`` is then ``G_Ic``).  The opening scales with ``G_Ic`` and the
    sliding with ``G_IIc``, which gives ``G_I/G_Ic + G_II/G_IIc = 1`` exactly, with constant parameters.
    ``eta`` switches to the B-K law: both scales are multiplied by ``lam = G_BK(mix) / G_linear(mix)``, where
    ``mix`` is the share of shear in the work done so far at that point, iterated until it agrees with the step.
    ``C``: optional 3x3 plane-strain stiffness of the arms (orthotropic, see ``phase_field_specimens``); it
    replaces ``E`` and ``nu``.
    State: ``U``, ``phi`` (nodes), ``w``, ``mix``, ``lam`` (interface Gauss points)."""

    def __init__(self, nodes, elements, interface, E, nu, G_int, sigma_c, tau_c, ell, G_arm=None, p=1.5,
                 assumed_shear=True, G_IIc=None, eta=None, C=None):
        if p < 1:
            raise ValueError("p must be at least 1")
        self.fe = PhaseFieldFE(nodes, elements, E, nu, G_int, ell, model="AT2", split="none", k=0.0)
        if assumed_shear:
            self.fe.use_assumed_shear()
        fe = self.fe
        if C is not None:
            fe.C = np.asarray(C, float)
        self.nodes, self.elems, self.nn = fe.nodes, fe.elems, fe.nn
        self.G, self.Garm, self.ell, self.p = float(G_int), float(10 * max(G_int, G_IIc or 0.0) if G_arm is None else G_arm), float(ell), float(p)
        self.sc, self.tc = float(sigma_c), float(tau_c)
        self.mu, self.nup = float(fe.C[2, 2]), float(fe.C[0, 1] / fe.C[1, 1])
        self.En = float(fe.C[1, 1])                   # E' of the paper in plane strain: E(1-nu)/((1+nu)(1-2nu))
        self.GII, self.eta = None if G_IIc is None else float(G_IIc), None if eta is None else float(eta)
        self.layer = np.asarray(interface, bool)
        q = np.arange(fe.ne * fe.ng).reshape(fe.ne, fe.ng)
        self.iq = q[self.layer].ravel()
        self.B = fe._opB[(3 * self.iq[:, None] + np.arange(3)).ravel()]
        self.N = fe._opN[self.iq]
        self.wq = fe.detw.ravel()[self.iq]
        self._f_floor = 1e-3 * min(self.sc, self.tc) * float(np.sqrt(4 * self.wq.max()))     # after separation f -> 0
        # constant parts (scaled by 1/G_arm in the phase-field equation)
        self._f0, self.K0 = fe.assemble_u(np.zeros(2 * self.nn), np.zeros(self.nn))
        gx = np.where(self.layer, self.G, self.Garm)[:, None] / self.Garm * np.ones((1, fe.ng))
        Ke = fe._Ke_d(gx / ell, gx * ell)
        self.Kp = sp.coo_matrix((Ke.ravel(), (fe._Id, fe._Jd)), shape=(self.nn,) * 2).tocsr()
        self.U, self.phi, self.w = np.zeros(2 * self.nn), np.zeros(self.nn), np.zeros(len(self.iq))
        self._set_mix(np.zeros(len(self.iq)))
        self._work = np.zeros((2, len(self.iq)))                         # normal / shear work (relative units)
        self._last = np.zeros((4, len(self.iq)))                         # traction and jump of the last step
        self._pf = np.arange(self.nn)                                    # free phase-field nodes
        self._b = None                                                   # optional load constraint, see constrain()
        self._dead = None                                                # optional constant nodal forces, see set_dead_load()
        self._visc = np.bincount(fe.elems.ravel(), np.repeat(fe.detw.sum(axis=1) / fe.npe, fe.npe), self.nn) / ell

    def set_toughness(self, G_Ic, G_IIc=None):
        """Toughness as a function of position: arrays (one value per interface Gauss point, at
        ``x = N @ nodes[:, 0]``) or scalars.  Use it for a resistance curve along the crack path."""
        n = len(self.iq)
        self.G = np.broadcast_to(np.asarray(G_Ic, float), (n,)).copy()
        self.GII = None if G_IIc is None else np.broadcast_to(np.asarray(G_IIc, float), (n,)).copy()
        self._set_mix(self.mix)

    def constrain(self, dofs, coef, stiffness):
        """Load through ``coef . U[dofs] = delta`` (set ``self.delta``), for example a lever.  The constraint is a
        spring of the given (large) stiffness; :meth:`load_value` returns its force, the applied load."""
        self._b = np.zeros(2 * self.nn)
        self._b[dofs] = coef
        s = sp.csr_matrix(self._b)
        self._Kb, self._kb, self.delta = stiffness * (s.T @ s).tocsr(), stiffness, 0.0

    def set_dead_load(self, dofs, forces):
        """Constant nodal forces (for example a weight) that act in every step, in addition to the test load."""
        self._dead = np.zeros(2 * self.nn)
        self._dead[dofs] = forces

    def load_value(self, U=None):
        return self._kb * (self.delta - self._b @ (self.U if U is None else U))

    def _set_mix(self, mix):
        self.mix = mix
        two = self.G if self.GII is None else self.GII
        self.lam = np.ones(len(mix)) if self.GII is None or self.eta is None else \
            bk_toughness(mix, self.G, two, self.eta) / mixed_toughness(mix, self.G, two)
        self.c1 = 2 * self.En * self.G * self.lam / (self.ell * self.sc ** 2)
        self.c2 = 2 * self.mu * two * self.lam / (self.ell * self.tc ** 2)

    def _local_work(self, U, w):
        """``(state, work)``: tractions and jumps (per layer thickness) and the accumulated work of each mode."""
        sb = (self.B @ U).reshape(-1, 3) @ self.fe.C.T
        g1, g2, n = 1 / (1 + self.c1 * w), 1 / (1 + self.c2 * w), np.maximum(sb[:, 1], 0.0)
        st = np.array([g1 * n, g2 * sb[:, 2], (1 - g1) * n / self.En, (1 - g2) * sb[:, 2] / self.mu])
        return st, self._work + 0.5 * (st[:2] + self._last[:2]) * (st[2:] - self._last[2:])

    def _local_mix(self, U, w):
        """Share of shear work; before damage starts, the ratio at which it would start."""
        st, W = self._local_work(U, w)                                  # W: up to a common factor
        n2, t2 = self.G * (st[0] / self.sc) ** 2, (self.G if self.GII is None else self.GII) * (st[1] / self.tc) ** 2
        W = np.maximum(W, 0.0)
        tot, q = W.sum(axis=0), n2 + t2
        m0 = np.where(q > 0, t2 / np.where(q > 0, q, 1.0), 0.0)
        return np.where((w > 0) & (tot > 0), W[1] / np.where(tot > 0, tot, 1.0), m0)

    def set_crack(self, nodes):
        """Fix ``phi = 1`` on the faces of an existing crack and relax the phase field around it."""
        mask = np.ones(self.nn, bool)
        mask[nodes] = False
        self._pf = np.flatnonzero(mask)
        self.phi = np.zeros(self.nn)
        self.phi[nodes] = 1.0
        rhs = -(self.Kp @ self.phi)[self._pf]
        self.phi[self._pf] = splu(self.Kp[self._pf][:, self._pf].tocsc()).solve(rhs)

    # ------------------------------------------------------------------ interface law
    def _law(self, eps, ph, wold, tangent=True):
        """Stress correction, phase-field source and tangents at the interface Gauss points."""
        C, c1, c2, p = self.fe.C, self.c1, self.c2, self.p
        sb = eps @ C.T
        sn, tau = np.maximum(sb[:, 1], 0.0), sb[:, 2]
        Y1, Y2 = sn ** 2 / (2 * self.En), tau ** 2 / (2 * self.mu)
        z = np.clip(1.0 - ph, 1e-7, None)
        R = z ** (2 * p)                          # (s_n / sigma_c)^2 + (tau / tau_c)^2 = xi^2 on loading
        A1, A2 = (sn / self.sc) ** 2, (tau / self.tc) ** 2
        w = wold.copy()
        f = A1 / (1 + c1 * w) ** 2 + A2 / (1 + c2 * w) ** 2 - R
        load = f > 0
        for _ in range(80):                       # f is convex and decreasing in w: Newton from the left is monotone
            df = -2 * (c1 * A1 / (1 + c1 * w) ** 3 + c2 * A2 / (1 + c2 * w) ** 3)
            dw = np.where(load, -f / np.where(load, df, 1.0), 0.0)
            w = w + dw
            f = A1 / (1 + c1 * w) ** 2 + A2 / (1 + c2 * w) ** 2 - R
            if np.all(np.abs(dw) <= 1e-13 * (1 + w)):
                break
        g1, g2 = 1 / (1 + c1 * w), 1 / (1 + c2 * w)
        ds = np.stack([-(1 - g1) * self.nup * sn, -(1 - g1) * sn, -(1 - g2) * tau], axis=1)
        src = 2 * p / self.ell * z ** (2 * p - 1) * w
        en = -(1 - g1) * Y1 - (1 - g2) * Y2
        if not tangent:
            return w, ds, src, en
        on = (sb[:, 1] > 0).astype(float)
        dsn, dta = on[:, None] * C[1], np.broadcast_to(C[2], eps.shape)
        dF = 2 * (g1 ** 2 * sn / self.sc ** 2)[:, None] * dsn + 2 * (g2 ** 2 * tau / self.tc ** 2)[:, None] * dta
        Fw = -2 * (c1 * A1 * g1 ** 3 + c2 * A2 * g2 ** 3)
        Fp = 2 * p * z ** (2 * p - 1)
        inv = np.where(load, -1.0 / np.where(load, Fw, 1.0), 0.0)
        we, wp = inv[:, None] * dF, inv * Fp
        sw = np.stack([-c1 * g1 ** 2 * self.nup * sn, -c1 * g1 ** 2 * sn, -c2 * g2 ** 2 * tau], axis=1)
        D = sw[:, :, None] * we[:, None, :]
        D[:, 0] -= ((1 - g1) * self.nup)[:, None] * dsn
        D[:, 1] -= (1 - g1)[:, None] * dsn
        D[:, 2] -= (1 - g2)[:, None] * dta
        a = 2 * p / self.ell
        src_w = a * z ** (2 * p - 1)
        src_p = -a * (2 * p - 1) * z ** (2 * p - 2) * w + src_w * wp
        return w, ds, src, en, D, sw * wp[:, None], src_w[:, None] * we, src_p

    def _residual(self, U, ph, tangent=True):
        n3 = 3 * len(self.iq)
        out = self._law((self.B @ U).reshape(-1, 3), self.N @ ph, self.w, tangent)
        w, ds, src = out[:3]
        w3 = np.repeat(self.wq, 3)
        f = self.K0 @ U + self.B.T @ (ds.ravel() * w3)
        r = self.Kp @ ph - self.N.T @ (src * self.wq)
        contact = self.fe._contact is not None
        if contact:
            _, fc, Kc = self.fe._contact_terms(U, tangent)
            f = f + fc
        if self._b is not None:
            f = f - self.load_value(U) * self._b
        if self._dead is not None:
            f = f - self._dead
        if not tangent:
            return f, r, out
        D, dsp, sre, srp = out[4:]
        i = np.arange(n3).reshape(-1, 3)
        q = np.arange(len(self.iq))
        Dm = sp.csr_matrix(((D * self.wq[:, None, None]).ravel(),
                            (np.repeat(i, 3, axis=1).ravel(), np.tile(i, (1, 3)).ravel())), shape=(n3, n3))
        Kuu = self.K0 + self.B.T @ Dm @ self.B
        if contact:
            Kuu = Kuu + Kc
        if self._b is not None:
            Kuu = Kuu + self._Kb
        up = sp.csr_matrix(((dsp * self.wq[:, None]).ravel(), (i.ravel(), np.repeat(q, 3))), shape=(n3, len(q)))
        pu = sp.csr_matrix(((sre * self.wq[:, None]).ravel(), (np.repeat(q, 3), i.ravel())), shape=(len(q), n3))
        Kup = self.B.T @ up @ self.N
        Kpu = -(self.N.T @ pu @ self.B)
        Kpp = self.Kp - self.N.T @ sp.diags(srp * self.wq) @ self.N
        return f, r, out, Kuu, Kup, Kpu, Kpp

    def _newton(self, U, ph, free, tol, max_iter, du0=None, visc=0.0):
        """Coupled Newton with residual line search.  ``du0``: prescribed increment still to be applied;
        ``visc``: damping ``visc * M (phi - phi_start)`` of the phase-field equation."""
        nu, pf, ph0 = len(free), self._pf, ph.copy()
        V = visc * self._visc

        def merit(f, r, fs, ps):
            return float(np.sqrt(np.sum((f[free] / fs) ** 2) + np.sum((r[pf] / ps) ** 2)))
        for it in range(max_iter + 1):
            f, r, out, Kuu, Kup, Kpu, Kpp = self._residual(U, ph)
            r = r + V * (ph - ph0)
            fs, ps = max(np.abs(f).max(), self._f_floor), max(np.abs((self.Kp @ ph)[pf]).max(), 1e-6)
            m0 = merit(f, r, fs, ps)
            if du0 is None and m0 <= tol * np.sqrt(len(f)):
                return True, U, ph, it, f, out
            if it == max_iter or not np.isfinite(m0):
                break
            ru, rp = f[free], r[pf]
            if du0 is not None:
                ru, rp = ru + (Kuu @ du0)[free], rp + (Kpu @ du0)[pf]
            K = sp.bmat([[Kuu[free][:, free], Kup[free][:, pf]], [Kpu[pf][:, free], (Kpp + sp.diags(V))[pf][:, pf]]], format="csc")
            x = splu(K).solve(-np.r_[ru, rp])
            if not np.all(np.isfinite(x)):
                break
            dU, dp = np.zeros_like(U), np.zeros_like(ph)
            dU[free], dp[pf] = x[:nu], x[nu:]
            if du0 is not None:
                U, ph, du0 = U + du0 + dU, np.clip(ph + dp, 0.0, 1.0), None
                continue
            al, best = 1.0, None
            for _ in range(8):
                Un, pn = U + al * dU, np.clip(ph + al * dp, 0.0, 1.0)
                fn, rn, _o = self._residual(Un, pn, tangent=False)
                mn = merit(fn, rn + V * (pn - ph0), fs, ps)
                if best is None or mn < best[0]:
                    best = (mn, Un, pn)
                if mn < (1 - 0.1 * al) * m0:
                    break
                al *= 0.5
            if best[0] > 0.98 * m0 and it > 3:
                break                                              # stagnation
            U, ph = best[1], best[2]
        return False, U, ph, it, None, None

    def _solve_u(self, U, ph, free, tol=1e-6, max_iter=80):
        """Displacement at fixed phase field: convex, Newton with a derivative line search (settles the contact)."""
        for _ in range(max_iter):
            f, r, out, Kuu, *_k = self._residual(U, ph)
            g = f[free]
            if np.linalg.norm(g) <= tol * np.linalg.norm(f) + 1e-14:
                break
            dU = splu(Kuu[free][:, free].tocsc()).solve(-g)
            s0, lo, hi, al = abs(float(g @ dU)), 0.0, 1.0, 1.0
            for _ls in range(20):
                Un = U.copy()
                Un[free] += al * dU
                sl = float(self._residual(Un, ph, False)[0][free] @ dU)
                if sl <= 0.1 * s0 and (al == 1.0 or sl >= -0.1 * s0):
                    break
                lo, hi = (lo, al) if sl > 0 else (al, hi)
                al = 0.5 * (lo + hi)
            U = Un
        return U

    def step(self, pdofs, pvals, tol=1e-7, max_iter=40, max_damped=200, commit=True, mix_tol=0.002, max_mix=12):
        """One load step, see :meth:`_step`.  With the B-K law the step is repeated with the
        updated local mode ratio until ``lam`` changes by less than ``mix_tol`` (relative) at the active points."""
        if self.p == 1:
            raise ValueError("p = 1 (linear softening) breaks at a finite opening and needs the condensed solver")
        if self.GII is None or self.eta is None:
            info = self._step(pdofs, pvals, tol, max_iter, max_damped, commit)
            if info["converged"] and commit:
                self._last, self._work = self._local_work(info["U"], info["w"])
                self.mix = self._local_mix(info["U"], info["w"])
            return info
        start = self.mix.copy()
        U0, p0 = self.U, self.phi
        its = damped = 0
        ok = False
        for k in range(max_mix):
            info = self._step(pdofs, pvals, tol, max_iter, max_damped, False)
            its += info["iterations"]
            damped += info["damped"]
            if not info["converged"]:
                break
            new = self._local_mix(info["U"], info["w"])
            old = self.lam.copy()
            hit = info["w"] > 0
            # start the repeat from the converged state, which is close
            self.U, self.phi = info["U"], info["phi"]
            self._set_mix(new if k < 3 else 0.5 * (new + self.mix))
            err = np.abs(self.lam - old)[hit] / old[hit] if hit.any() else np.zeros(1)
            if err.max() <= mix_tol:
                ok = True
                break
        self.U, self.phi = U0, p0
        info = dict(info, iterations=its, damped=damped, mix_iterations=k + 1, mix_error=float(err.max()) if info["converged"] else None)
        # an unconverged mode ratio is accepted if only a few points still move
        info["converged"] = info["converged"] and (ok or float(np.mean(err)) <= 5 * mix_tol)
        if not info["converged"]:
            self._set_mix(start)
        elif commit:
            self._last, self._work = self._local_work(info["U"], info["w"])
            self.U, self.phi, self.w = info["U"], info["phi"], info["w"]
        return info

    def _step(self, pdofs, pvals, tol, max_iter, max_damped, commit):
        """One load step (prescribed displacements ``pvals`` on ``pdofs``).

        Coupled Newton first.  If it fails or jumps (the cohesive zone snaps open), the step is relaxed
        with a damped phase-field equation whose damping is reduced until the undamped Newton converges.
        ``info["damped"]`` counts the damped solves; the converged state has no damping."""
        pdofs = np.asarray(pdofs, int)
        free = self.fe._free(pdofs)
        du0 = np.zeros_like(self.U)
        du0[pdofs] = np.asarray(pvals, float) - self.U[pdofs]
        start, d0 = self.U, du0
        if self.fe._contact is not None:
            scale = float(np.dot(self.U[pdofs], pvals) / max(np.dot(self.U[pdofs], self.U[pdofs]), 1e-300)) if np.any(self.U) else 1.0
            start = self.U * scale                                 # proportional loading: scaled state is a good guess
            start[pdofs] = pvals
            start, d0 = self._solve_u(start, self.phi, free), None
        ok, U, ph, it, f, out = self._newton(start, self.phi, free, tol, max_iter, d0)
        n, v, d = 0, 10.0, d0
        if not ok:
            Ua, pa = start, self.phi
            while n < max_damped:
                n += 1
                good, Ub, pb, k, f, out = self._newton(Ua, pa, free, 100 * tol, 15, d, visc=v)
                it += k
                if not good:
                    v *= 4.0
                    if v > 1e6:
                        break
                    continue
                moved = np.abs(pb - pa).max()
                Ua, pa, d = Ub, pb, None
                v *= 0.4
                if moved < 0.02 or v < 0.05:
                    ok, U, ph, k, f, out = self._newton(Ua, pa, free, tol, max_iter)
                    it += k
                    if ok:
                        break
                    v = max(v, 0.05)
            if not ok:
                return {"converged": False, "iterations": it, "damped": n, "reason": "no convergence"}
        w, en = out[0], out[3]
        info = {"converged": True, "iterations": it, "damped": n, "reaction": f,
                "elastic": float(0.5 * U @ (self.K0 @ U) + np.sum(en * self.wq)), "U": U, "phi": ph, "w": w}
        if commit:
            self.U, self.phi, self.w = U, ph, w
        return info

    def jump(self, height):
        """Crack part of the opening and sliding ``(x, dn, dt)`` of the layer (thickness ``height``), at Gauss points."""
        sb = (self.B @ self.U).reshape(-1, 3) @ self.fe.C.T
        x = self.N @ self.nodes[:, 0]
        g1, g2 = 1 / (1 + self.c1 * self.w), 1 / (1 + self.c2 * self.w)
        return x, height * (1 - g1) * np.maximum(sb[:, 1], 0) / self.En, height * (1 - g2) * sb[:, 2] / self.mu


# ---------------------------------------------------------------------------- DCB / ENF / MMB
def _sharp_mesh(kind, L, h, xc, ell, ell_over_h, window, a):
    """Two arms of thickness ``h`` joined by a layer of thickness ``ell/ell_over_h`` for ``x > a``."""
    xs, _, t = _window_grid(kind, L, max(h, 2.5 * ell), xc, ell, int(ell_over_h), window)
    n = int(round(min(2 * ell, 0.8 * h) / t))
    yf = t * np.arange(n + 1)
    yp = np.r_[yf, yf[-1] + np.cumsum(_fill(h - yf[-1], t, 1.3, h / 4))]
    yp[-1] = h
    ys = np.r_[-(yp[::-1] + t / 2), yp + t / 2]
    nx, ny = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    nodes = np.c_[X.ravel(), Y.ravel()]
    idx = np.arange(nx * ny).reshape(nx, ny)
    el = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], axis=-1).reshape(-1, 4)
    cen = nodes[el].mean(axis=1)
    layer = np.abs(cen[:, 1]) < t / 4
    keep = ~(layer & (cen[:, 0] < a))
    j = len(yp) - 1
    crack = np.flatnonzero(xs < a - 1e-9)
    return nodes, el[keep], layer[keep], xs, t, (idx[crack, j + 1], idx[crack, j], xs[crack])


def _contact_on(fe, faces, a, E, h):
    up, lo, x = faces
    seg = np.diff(np.r_[x, a])
    fe.set_contact(up, lo, 0.5 * (seg + np.r_[0.0, seg[:-1]]), 10.0 * E / h, smooth=1e-5)


def build_sharp_delamination(kind="dcb", L=30.0, h=1.5, a0=15.0, ell=0.33, ell_over_h=12, window=(1.5, 6.0),
                             E=135.0, nu=0.0, G_int=2.8e-4, sigma_c=0.1, tau_c=None, G_arm=None, p=1.5, ratio=1.0, precrack_phi=True,
                             G_IIc=None, eta=None):
    """``(model, fixed, load, pattern, info)`` for a DCB, ENF or displacement-ratio MMB specimen.

    Same geometry and loading as ``phase_field_delamination.build_delamination`` (point loads; ``L`` is the
    half span for ENF/MMB; frictionless contact of the crack faces for ENF/MMB).  ``precrack_phi`` sets
    ``phi = 1`` on the faces of the initial crack; without it the phase field leaks into the arms behind the
    tip and the first ``ell`` of growth is too tough."""
    nodes, el, layer, xs, t, faces = _sharp_mesh(kind, L, h, a0, ell, ell_over_h, window, a0)
    m = SharpInterfaceFE(nodes, el, layer, E, nu, G_int, sigma_c, sigma_c if tau_c is None else tau_c, ell, G_arm, p,
                         G_IIc=G_IIc, eta=eta)
    if kind != "dcb":
        _contact_on(m.fe, faces, a0, E, h)
    if precrack_phi:
        m.set_crack(np.r_[faces[0], faces[1]])
    fixed, load, pat, _ = _bcs(kind, nodes, L, h + t / 2, 0.0, ratio)
    return m, fixed, load, pat, {"kind": kind, "a0": a0, "dy": t, "ell": ell, "ne": len(el), "xs": xs}


def sharp_lefm_table(kind="dcb", L=30.0, h=1.5, a0=15.0, ell=0.33, ell_over_h=12, window=(1.5, 6.0), E=135.0, nu=0.0,
                     G_int=2.8e-4, ratio=1.0, spacing=0.4, G_IIc=None, eta=None, **_):
    """Elastic stiffness against crack length on the same mesh: ``a, K, dK`` plus ``amp_c, force_c`` at ``a0``.

    ``mix`` is G_II/G for each ``a`` (superposition of the pure DCB and ENF stiffness for the MMB) and ``Gc``
    the toughness at that mode ratio (:func:`mixed_toughness`)."""
    base = dict(L=L, h=h, a0=a0, ell=ell, ell_over_h=ell_over_h, window=window, E=E, nu=nu, G_int=G_int, spacing=spacing)
    _, _, _, xs, t, _ = _sharp_mesh(kind, L, h, a0, ell, ell_over_h, window, a0)
    n = max(1, int(round(spacing / t)))
    lo, hi = int(window[0] / t / n), int(window[1] / t / n)
    a = a0 + t * n * np.arange(-lo, hi + 1)
    K, Fm, Fo = [], [], []
    for ai in a:
        nodes, el, layer, _, _, faces = _sharp_mesh(kind, L, h, a0, ell, ell_over_h, window, ai)
        fe = PhaseFieldFE(nodes, el, E, nu, G_int, ell, model="AT2", split="none", k=0.0)
        fe.use_assumed_shear()
        if kind != "dcb":
            _contact_on(fe, faces, ai, E, h)
        fixed, load, pat, _ = _bcs(kind, nodes, L, h + t / 2, 0.0, ratio)
        pd = np.r_[fixed, load]
        U = np.zeros(2 * fe.nn)
        U[pd] = np.r_[np.zeros(len(fixed)), pat]
        U, _, ok = fe._newton_u(U, np.zeros(fe.nn), pd, fe._free(pd), 1e-7, 100)
        if not ok:
            raise RuntimeError("elastic contact solve did not converge")
        fl = fe.assemble_u(U, np.zeros(fe.nn), want_K=False)[load]
        K.append(float(fl @ pat))
        if kind == "mmb":
            Fm.append(float(fl[0]))
            Fo.append(float(fl[1]))
    K = np.array(K)
    c = np.polynomial.Polynomial.fit(a, K, min(5, len(a) - 1))
    dK = c.deriv()(a)
    mix = np.full(len(a), 1.0 if kind == "enf" else 0.0)
    if kind == "mmb":
        # opening pair = mouth force minus a quarter of the mid-span load (support reaction on the lower arm)
        I, II = sharp_lefm_table("dcb", **base), sharp_lefm_table("enf", **base)
        PI, PII = np.maximum(np.array(Fo) + 0.25 * np.array(Fm), 0.0), np.array(Fm)
        GI = -0.5 * (2 * PI / I["K"]) ** 2 * I["dK"]
        GII = -0.5 * (PII / II["K"]) ** 2 * II["dK"]
        mix = GII / (GI + GII)
    Gc = mixed_toughness(mix, G_int, G_IIc, eta)
    amp = float(np.sqrt(-2 * np.interp(a0, a, Gc) / c.deriv()(a0)))
    return {"a": a, "K": K, "dK": dK, "mix": mix, "Gc": Gc, "amp_c": amp, "force_c": float(c(a0)) * amp}


def run_sharp_delamination(kind="dcb", amps=None, front=0.9, tol=1e-7, max_cutbacks=3, callback=None, solver="condensed", **kw):
    """Run one specimen through ``amps`` (multiples of the LEFM critical amplitude).

    ``solver``: ``"condensed"`` (elastic arms eliminated, much faster) or ``"full"`` (``SharpInterfaceFE.step``);
    both solve the same equations.

    Returns ``(curves, model, table)``; ``curves`` has ``amp`` and ``force`` (relative to LEFM), ``front`` (last
    x with phi > ``front`` in the layer), ``work`` (external work), ``elastic`` and ``G_ratio`` (toughness from
    the load curve by the compliance method, relative to the toughness at the mode ratio ``mix`` = G_II/G there)."""
    tab = sharp_lefm_table(kind, **kw)
    m, fixed, load, pat, info = build_sharp_delamination(kind, **kw)
    amps = np.r_[0.5, 0.7, np.arange(0.8, 1.601, 0.04)] if amps is None else np.asarray(amps, float)
    if solver not in ("condensed", "full"):
        raise ValueError("solver must be 'condensed' or 'full'")
    if solver == "condensed":
        from .phase_field_condensed import CondensedSolver
        fast = CondensedSolver(m, fixed, load, pat)
    pd = np.r_[fixed, load]
    xq = m.N @ m.nodes[:, 0]
    cur, Fold, W = 0.0, 0.0, 0.0
    out = {k: [] for k in ("amp", "force", "front", "work", "elastic", "iterations", "damped")}
    failed = False
    for target in amps:
        todo = [(target - cur, 0)]
        while todo:
            inc, depth = todo.pop()
            if solver == "condensed":
                r = fast.step((cur + inc) * tab["amp_c"], tol=tol)
            else:
                r = m.step(pd, np.r_[np.zeros(len(fixed)), (cur + inc) * tab["amp_c"] * pat], tol=tol)
            if not r["converged"]:
                if depth >= max_cutbacks:
                    failed = True
                    break
                todo += [(inc / 2, depth + 1)] * 2
                continue
            F = r["load"] if solver == "condensed" else float(r["reaction"][load] @ pat)
            W += 0.5 * (F + Fold) * inc * tab["amp_c"]
            cur, Fold = cur + inc, F
            on = (m.N @ m.phi) > front
            for k, v in (("amp", cur), ("force", F / tab["force_c"]), ("front", float(xq[on].max()) if on.any() else kw.get("a0", 15.0)),
                         ("work", W), ("elastic", r["elastic"]), ("iterations", r["iterations"]), ("damped", r["damped"])):
                out[k].append(v)
            if callback:
                callback(m, {k: v[-1] for k, v in out.items()})
        if failed:
            break
    out = {k: np.array(v) for k, v in out.items()}
    Km = out["force"] * tab["force_c"] / (out["amp"] * tab["amp_c"])
    ae = np.interp(-Km, -tab["K"], tab["a"], left=np.nan, right=np.nan)
    out["a_eff"] = ae
    out["G_ratio"] = -0.5 * (out["amp"] * tab["amp_c"]) ** 2 * np.interp(ae, tab["a"], tab["dK"]) / np.interp(ae, tab["a"], tab["Gc"])
    out["mix"] = np.interp(ae, tab["a"], tab["mix"])
    out["failed"] = failed
    return out, m, tab
