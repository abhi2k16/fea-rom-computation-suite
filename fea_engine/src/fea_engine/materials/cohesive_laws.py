# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
cohesive_laws.py -- traction-separation laws for zero-thickness cohesive interface elements (item 150).

Every law maps the local separation vector ``delta = (delta_t, delta_n)`` (tangential, normal; normal positive in
opening) and the last committed state to the traction ``T = (T_t, T_n)``:

    traction(delta, state) -> (T, state_trial)      # state_trial is NOT committed; the element commits it
    tangent(delta, state)  -> (2, 2) array dT/d delta (consistent with traction() at fixed committed state)
    init_state()           -> dict (fresh, undamaged)
    dissipated_increment   -> see ``energy`` helpers below

Laws provided
  * ``BilinearCohesiveLaw``  -- mixed-mode linear-softening damage law (Camanho-Davila style). Onset by the quadratic
    or maximum-stress criterion; propagation by the power law or Benzeggagh-Kenane (B-K) criterion; damage
    ``D = d_f (d_max - d_0) / (d_max (d_f - d_0))``; irreversible (D never decreases); compression is a penalty
    spring with the same stiffness (no damage in closure).
  * ``ExponentialCohesiveLaw`` -- Xu-Needleman-type exponential law written for decoupled modes with a single
    effective separation (smooth, no penalty stiffness needed in the softening branch).
  * ``ExtrinsicCohesiveLaw`` -- linear softening for interfaces inserted during a run: traction at zero opening equals
    the bulk traction at insertion (``interface_insertion.AdaptiveInterfaceInserter``).
  * ``UserCohesiveLaw`` -- wraps a user callable ``f(delta, state) -> (T, state)``; the tangent is a central
    difference.

The tangent of the built-in laws is a central difference of ``traction`` at the frozen committed state. This is
exact to about 1e-7 relative away from the kinks (onset, full failure, unloading switch) and keeps Newton's
convergence on the smooth branches; the kinks are where a softening interface is hard for any Newton solver
(see item 228).

``energy_check(law, mode)`` integrates the single-mode response and returns the dissipated energy per unit area,
which must equal ``G_c`` of that mode.

References (methods in this module are adopted from):
  - P. P. Camanho, C. G. Davila (2002), "Mixed-mode decohesion finite elements for the simulation of delamination
    in composite materials", NASA/TM-2002-211737
  - M. L. Benzeggagh, M. Kenane (1996), "Measurement of mixed-mode delamination fracture toughness of
    unidirectional glass/epoxy composites with mixed-mode bending apparatus", Compos. Sci. Technol. 56:439-449
  - X.-P. Xu, A. Needleman (1994), "Numerical simulations of fast crack growth in brittle solids", J. Mech. Phys.
    Solids 42:1397-1434
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np


def _fd_tangent(fun, delta, h=None):
    """Central-difference Jacobian of fun(delta)->(2,) at delta (2,)."""
    delta = np.asarray(delta, dtype=float)
    K = np.zeros((2, 2))
    for j in range(2):
        hj = h if h is not None else 1e-7 * max(1.0, abs(delta[j]))
        dp = delta.copy(); dp[j] += hj
        dm = delta.copy(); dm[j] -= hj
        K[:, j] = (fun(dp) - fun(dm)) / (2.0 * hj)
    return K


class CohesiveLaw:
    """Base class: subclasses implement ``traction``; ``tangent`` defaults to a central difference."""
    penalty_stiffness = 0.0     # elastic (undamaged) stiffness, used for the critical time step

    def init_state(self):
        raise NotImplementedError

    def traction(self, delta, state):
        raise NotImplementedError

    def tangent(self, delta, state):
        return _fd_tangent(lambda d: self.traction(d, state)[0], delta)

    def damage(self, state):
        return float(state.get("D", 0.0))


class BilinearCohesiveLaw(CohesiveLaw):
    """Mixed-mode bilinear (linear softening) damage law.

    Parameters
    ----------
    K : initial (penalty) stiffness, traction per unit separation (same for both modes and for closure)
    t_n, t_s : normal and shear strengths
    G_Ic, G_IIc : mode I and mode II fracture energies per unit area
    onset : "quadratic" (default) or "max_stress"
    propagation : "bk" (Benzeggagh-Kenane, default) or "power"
    eta : B-K exponent; alpha : power-law exponent (both default 1 / 1)
    residual_stiffness : fraction of K kept in the opening direction after complete failure (default 0). A small
        value such as 1e-6 keeps the tangent non-singular for a free block behind the crack front (item 228) at
        the price of a tiny spurious traction ``residual_stiffness * K * delta``.
    viscosity : viscous regularisation (item 228): the damage used in the traction relaxes toward the rate-
        independent damage by ``Dv_new = r D + (1 - r) Dv_old`` with ``r = 1/(1 + viscosity)`` per committed step
        (viscosity = mu / dt of the Gao-Bower model). 0 disables. It keeps the tangent positive near the onset
        and trades a small shift of the peak load and of the dissipation (which converges back as ``Dv`` relaxes).
    smoothing : C1 rounding of the damage onset (0 disables; try 0.3-1): removes the tangent jump at the onset that
        makes Newton cycle in softening interfaces, rate independent (item 228).
    irreversibility_smoothing : width ``eps`` of a C1 smooth maximum (in units of the pure-normal onset separation) for
        the loading/unloading switch inside the equilibrium iterations; the committed state keeps the sharp
        maximum, so there is no creep. Removes the tangent jump between the stiff unloading branch and the
        softening branch that the committed opening sits on at the start of every step (item 228).
    closure_width : width ``w`` of a C1 smoothing of the unilateral closure kink at ``delta_n = 0`` (0 = the sharp
        switch). Damaged points keep a penalty in compression (``K D p(dn)``, ``p`` the ramp); without it the
        tangent jumps from ~0 to K when a failed point closes and Newton can cycle (item 228).
    tangent_mode : "consistent" (default; central difference of the traction, quadratic Newton convergence on the
        smooth branches), "secant" (the positive secant stiffness ``(1-D) K`` of the trial state: robust, linear
        convergence, never negative, so Newton cannot jump back and forth over the softening onset) or "adaptive"
        (consistent unless it is not positive definite, then secant), or "clipped" (the symmetric part of the
        consistent tangent with its eigenvalues raised to at least ``tangent_floor * K``: a positive-definite
        modified Newton matrix that cannot cycle over the softening onset while the bulk stiffness dominates the
        softening slope; item 228). The secant mode is not a contraction in softening and is kept for comparison.
    The state also tracks the dissipated energy per unit area ``G`` (work minus recoverable energy, trapezoid rule
    per increment), used by ``cohesive_dissipated_energy``.
    """

    def __init__(self, K, t_n, t_s, G_Ic, G_IIc, onset="quadratic", propagation="bk", eta=1.0, alpha=1.0,
                 viscosity=0.0, residual_stiffness=0.0, tangent_mode="consistent", tangent_floor=0.01, smoothing=0.0, closure_width=0.0, irreversibility_smoothing=0.0):
        if min(K, t_n, t_s, G_Ic, G_IIc) <= 0.0:
            raise ValueError("BilinearCohesiveLaw: K, strengths and fracture energies must be positive")
        if onset not in ("quadratic", "max_stress"):
            raise ValueError("onset must be 'quadratic' or 'max_stress'")
        if propagation not in ("bk", "power"):
            raise ValueError("propagation must be 'bk' or 'power'")
        self.K = float(K); self.t_n = float(t_n); self.t_s = float(t_s)
        self.G_Ic = float(G_Ic); self.G_IIc = float(G_IIc)
        self.onset = onset; self.propagation = propagation
        self.eta = float(eta); self.alpha = float(alpha)
        self.viscosity = float(viscosity)
        if not 0.0 <= residual_stiffness < 1.0:
            raise ValueError("residual_stiffness must lie in [0, 1)")
        self.residual_stiffness = float(residual_stiffness)
        if tangent_mode not in ("consistent", "secant", "adaptive", "clipped"):
            raise ValueError("tangent_mode must be 'consistent', 'secant', 'adaptive' or 'clipped'")
        if not 0.0 <= smoothing < 1.0:
            raise ValueError("smoothing must lie in [0, 1)")
        self.smoothing = float(smoothing)
        if closure_width < 0.0:
            raise ValueError("closure_width must be non-negative")
        self.closure_width = float(closure_width)
        if irreversibility_smoothing < 0.0:
            raise ValueError("irreversibility_smoothing must be non-negative")
        self.irr_eps = float(irreversibility_smoothing) * self.t_n / self.K
        self.tangent_mode = tangent_mode
        self.tangent_floor = float(tangent_floor)
        self.penalty_stiffness = self.K
        self.d_n0 = self.t_n / self.K
        self.d_s0 = self.t_s / self.K
        if self.d_n0 * self.K * self.d_n0 / 2.0 >= self.G_Ic or self.d_s0 * self.K * self.d_s0 / 2.0 >= self.G_IIc:
            raise ValueError("BilinearCohesiveLaw: strength^2/(2K) must be below the fracture energy "
                             "(snap-back at the interface; reduce the strength or K)")

    def init_state(self):
        return {"d_max": 0.0, "D": 0.0, "Dv": 0.0, "G": 0.0, "T": np.zeros(2), "delta": np.zeros(2)}

    # ---- mode-dependent separations -------------------------------------------------------------------------
    def _onset_sep(self, beta):
        """Mixed-mode onset effective separation d0 for mode ratio beta = |ds| / <dn>."""
        dn0, ds0 = self.d_n0, self.d_s0
        if np.isinf(beta):
            return ds0
        if self.onset == "quadratic":
            return dn0 * ds0 * np.sqrt((1.0 + beta ** 2) / (ds0 ** 2 + (beta * dn0) ** 2))
        # max stress: first of the two stresses to reach its strength
        if beta == 0.0:
            return dn0
        d_from_n = dn0 * np.sqrt(1.0 + beta ** 2)
        d_from_s = ds0 * np.sqrt(1.0 + beta ** 2) / beta
        return min(d_from_n, d_from_s)

    def _final_sep(self, beta, d0):
        """Mixed-mode failure separation df."""
        GI, GII = self.G_Ic, self.G_IIc
        if np.isinf(beta):
            return 2.0 * GII / (self.K * d0)
        b2 = beta ** 2
        if self.propagation == "bk":
            Gc = GI + (GII - GI) * (b2 / (1.0 + b2)) ** self.eta
            return 2.0 * Gc / (self.K * d0)
        a = self.alpha
        return 2.0 * (1.0 + b2) / (self.K * d0) * ((1.0 / GI) ** a + (b2 / GII) ** a) ** (-1.0 / a)

    def _closure(self, x):
        """C1 unilateral closure ramp: 0 for x >= 0, -x^2/(2w) on (-w, 0), x + w/2 below (w = closure_width)."""
        w = self.closure_width
        if x >= 0.0:
            return 0.0
        if x > -w:
            return -x * x / (2.0 * w)
        return x + 0.5 * w

    def _smooth_damage(self, d_max, d0, df, D_lin):
        """C1 rounding of the damage onset (item 228): a quadratic ``D = alpha (d - d_a)^2`` on
        ``[d_a, d_b]``, ``d_b = d0 (1 + smoothing)``, joined with continuous value and slope to the linear-softening
        damage and starting from zero damage and slope at ``d_a``. The traction-separation curve then has a
        continuous tangent at the onset, so Newton cannot cycle over the kink; the peak traction drops by a few
        per cent of the strength (O(smoothing^2)) and the dissipated energy by a fraction of ``d0 / df``."""
        d_b = d0 * (1.0 + self.smoothing)
        if d_max >= d_b:
            return D_lin
        Db = df * (d_b - d0) / (d_b * (df - d0))
        dDb = df * d0 / (d_b ** 2 * (df - d0))
        d_a = d_b - 2.0 * Db / dDb
        if d_max <= d_a:
            return 0.0
        alpha = Db / (d_b - d_a) ** 2
        return alpha * (d_max - d_a) ** 2

    def _beta(self, ds, dn):
        dn_pos = max(dn, 0.0)
        if dn_pos <= 0.0:
            return np.inf if abs(ds) > 0.0 else 0.0
        return abs(ds) / dn_pos

    supports_commit = True

    def traction(self, delta, state, commit=False):
        ds, dn = float(delta[0]), float(delta[1])
        dn_pos = max(dn, 0.0)
        d_m = np.hypot(ds, dn_pos)
        d_max_old = state["d_max"]
        d_max = max(d_max_old, d_m)
        d_track = d_max
        if self.irr_eps > 0.0 and not commit and d_max_old > 0.0:
            # smooth maximum (C1 loading/unloading switch): d_max_old + g(d_m - d_max_old),
            # g(x) = (x + sqrt(x^2 + eps^2)) / 2; the committed state keeps the sharp maximum
            x = d_m - d_max_old
            d_max = d_max_old + 0.5 * (x + np.sqrt(x * x + self.irr_eps ** 2))
        D_old = state["D"]
        D = D_old
        if d_max > 0.0:
            beta = self._beta(ds, dn)
            if beta == 0.0 and d_m == 0.0:
                beta = 0.0
            d0 = self._onset_sep(beta)
            df = self._final_sep(beta, d0)
            if d_max >= df:
                D = 1.0
            elif d_max > d0:
                D = df * (d_max - d0) / (d_max * (df - d0))
            if self.smoothing > 0.0 and d_max < df:
                D = self._smooth_damage(d_max, d0, df, D)
            D = max(D, D_old)
        D = min(D, 1.0 - self.residual_stiffness)
        # viscous (Duvaut-Lions / Gao-Bower) regularisation per committed step: Dv relaxes toward D with the factor
        # r = 1/(1 + viscosity); viscosity = 0 gives Dv = D (rate independent)
        r = 1.0 / (1.0 + self.viscosity)
        Dv = D if self.viscosity == 0.0 else r * D + (1.0 - r) * state["Dv"]
        Tt = (1.0 - Dv) * self.K * ds
        if self.closure_width > 0.0:
            Tn = (1.0 - Dv) * self.K * dn + Dv * self.K * self._closure(dn)
        else:
            Tn = (1.0 - Dv) * self.K * dn if dn > 0.0 else self.K * dn
        T = np.array([Tt, Tn])
        dl = np.array([ds, dn])
        # dissipated energy: work increment minus change of recoverable (secant) energy
        work = 0.5 * float((state["T"] + T) @ (dl - state["delta"]))
        rec = 0.5 * float(T @ dl) - 0.5 * float(state["T"] @ state["delta"])
        new = {"d_max": d_track if commit else d_max, "D": D, "Dv": Dv, "G": state["G"] + (work - rec), "T": T, "delta": dl}
        return T, new



    def tangent(self, delta, state):
        T, new = self.traction(delta, state)
        if self.tangent_mode != "consistent":
            D = new["Dv"]
            Ks = np.array([[(1.0 - D) * self.K, 0.0],
                           [0.0, (1.0 - D) * self.K if float(delta[1]) > 0.0 else self.K]])
            if self.tangent_mode == "secant":
                return Ks
        Kc = _fd_tangent(lambda d: self.traction(d, state)[0], delta)
        if self.tangent_mode == "clipped":
            sym = 0.5 * (Kc + Kc.T)
            w, V = np.linalg.eigh(sym)
            return (V * np.maximum(w, self.tangent_floor * self.K)) @ V.T
        if self.tangent_mode == "adaptive":
            sym = 0.5 * (Kc + Kc.T)
            if np.linalg.eigvalsh(sym)[0] <= 0.0:
                return Ks
        return Kc


class ExponentialCohesiveLaw(CohesiveLaw):
    """Decoupled exponential law (Xu-Needleman / Camacho-Ortiz style, irreversible).

    Effective separation ``d = sqrt(<dn>^2 + beta^2 ds^2)``; loading branch ``T = t_max (d/d_c) exp(1 - d/d_c)``
    in the direction of the separation (normal T and shear T_t scaled by beta^2); unloading is linear to the
    origin with the secant stiffness at ``d_max``. Closure uses a penalty spring ``K_c``. ``G_c = e * t_max * d_c``
    (area under the loading curve of mode I).
    """

    def __init__(self, t_max, d_c, beta=1.0, K_c=None):
        if t_max <= 0.0 or d_c <= 0.0 or beta <= 0.0:
            raise ValueError("ExponentialCohesiveLaw: t_max, d_c and beta must be positive")
        self.t_max = float(t_max); self.d_c = float(d_c); self.beta = float(beta)
        self.K_init = np.e * self.t_max / self.d_c   # slope at the origin of t_max (d/d_c) exp(1 - d/d_c)
        self.penalty_stiffness = float(K_c) if K_c is not None else self.K_init
        self.G_c = np.e * self.t_max * self.d_c

    def init_state(self):
        return {"d_max": 0.0, "D": 0.0}

    def _t_eff(self, d):
        return self.t_max * (d / self.d_c) * np.exp(1.0 - d / self.d_c)

    def traction(self, delta, state):
        ds, dn = float(delta[0]), float(delta[1])
        dn_pos = max(dn, 0.0)
        d = np.sqrt(dn_pos ** 2 + (self.beta * ds) ** 2)
        d_max = max(state["d_max"], d)
        # secant stiffness per unit effective separation; on the loading branch d == d_max
        k_sec = self._t_eff(d_max) / d_max if d_max > 0.0 else self.K_init
        Te = k_sec * d
        if d > 0.0:
            Tn = Te * dn_pos / d
            Tt = Te * self.beta ** 2 * ds / d
        else:
            Tn = Tt = 0.0
        if dn < 0.0:
            Tn = self.penalty_stiffness * dn
        D = 1.0 - k_sec / self.K_init
        return np.array([Tt, Tn]), {"d_max": d_max, "D": max(state["D"], D)}


class ExtrinsicCohesiveLaw(CohesiveLaw):
    """Linear-softening law for interfaces INSERTED during a run (item 151, part 2): there is no initial elastic
    branch, the traction at zero opening equals the bulk traction at insertion (no force jump).

    ``t_n``, ``t_s``: normal and shear strengths (the insertion criterion), ``G_c``: fracture energy per area,
    ``K_pen``: compressive penalty stiffness. Effective opening ``d = sqrt(<dn>^2 + beta^2 ds^2)`` with
    ``beta = t_s / t_n``; effective traction ``T_eff = t_n (1 - d_max / d_c)``, ``d_c = 2 G_c / t_n``; the traction vector
    is ``T_eff (beta^2 ds, <dn>) / d`` once the opening exceeds ``blend * d_c`` and ``T_eff * V0`` (``V0`` the
    direction of the insertion traction, scaled to the criterion ``beta_crit = 1``) at zero opening, blended linearly
    in between. Unloading is secant to the origin; the state ``G`` accumulates the dissipated energy.
    Create the state of a new interface with ``state_from_traction(T_n, T_s)``."""
    supports_commit = False

    def __init__(self, t_n, t_s, G_c, K_pen, blend=0.02):
        if min(t_n, t_s, G_c, K_pen) <= 0.0:
            raise ValueError("ExtrinsicCohesiveLaw: strengths, G_c and K_pen must be positive")
        self.t_n, self.t_s, self.G_c = float(t_n), float(t_s), float(G_c)
        self.K_pen = float(K_pen)
        self.beta = self.t_s / self.t_n            # shear weight: shear strength = beta * normal strength
        self.d_c = 2.0 * self.G_c / self.t_n
        self.blend = float(blend)
        self.penalty_stiffness = self.K_pen

    def init_state(self):
        return self.state_from_traction(self.t_n, 0.0)

    def state_from_traction(self, T_n, T_s):
        """State of an interface inserted where the bulk traction is (``T_n``, ``T_s``)."""
        crit = np.hypot(max(T_n, 0.0) / self.t_n, T_s / self.t_s)      # insertion criterion beta_crit
        if crit <= 0.0:
            v0 = np.array([0.0, 1.0])
        else:
            v0 = np.array([T_s / crit, max(T_n, 0.0) / crit]) / self.t_n    # criterion-1 traction / t_n
        return {"d_max": 0.0, "G": 0.0, "T": self.t_n * v0.copy(), "delta": np.zeros(2), "V0": v0}

    def traction(self, delta, state):
        ds, dn = float(delta[0]), float(delta[1])
        dnp = max(dn, 0.0)
        d = np.hypot(dnp, self.beta * ds)
        d_max = max(state["d_max"], d)
        T_max = self.t_n * (1.0 - d_max / self.d_c) if d_max < self.d_c else 0.0
        T_eff = T_max if d >= d_max - 1e-300 else (T_max * d / d_max if d_max > 0.0 else T_max)
        w = min(1.0, d / (self.blend * self.d_c)) if self.blend > 0.0 else 1.0
        if d > 0.0:
            Vd = np.array([self.beta ** 2 * ds, dnp]) / d            # sqrt(Vn^2 + Vs^2 / beta^2) = 1
        else:
            Vd = state["V0"]
        V = (1.0 - w) * state["V0"] + w * Vd
        Tv = T_eff * V
        T = np.array([Tv[0], Tv[1]])
        if dn < 0.0:
            T[1] = self.K_pen * dn
        dl = np.array([ds, dn])
        work = 0.5 * float((state["T"] + T) @ (dl - state["delta"]))
        rec = 0.5 * float(T @ dl) - 0.5 * float(state["T"] @ state["delta"])
        return T, {"d_max": d_max, "G": state["G"] + (work - rec), "T": T, "delta": dl, "V0": state["V0"]}


class UserCohesiveLaw(CohesiveLaw):
    """Wrap ``fun(delta, state) -> (T, state)`` (state is a dict, ``init`` its initial value)."""

    def __init__(self, fun, init=None, penalty_stiffness=1.0):
        self._fun = fun
        self._init = {} if init is None else dict(init)
        self.penalty_stiffness = float(penalty_stiffness)

    def init_state(self):
        return dict(self._init)

    def traction(self, delta, state):
        T, st = self._fun(np.asarray(delta, dtype=float), dict(state))
        return np.asarray(T, dtype=float), st


def energy_check(law, mode="I", n_steps=4000, d_end=None):
    """Dissipated energy per unit area of a monotonic single-mode loading to complete failure: the area under the
    traction-separation curve (mode "I" normal opening, "II" shear). Equals ``G_c`` of the mode for the
    built-in laws. Returns ``(area, curve)`` with ``curve`` of shape (n_steps+1, 3) = (separation, T, 0)."""
    state = law.init_state()
    if d_end is None:
        base = getattr(law, "d_c", None)
        if base is not None:
            d_end = 12.0 * base
        else:
            Gc = law.G_Ic if mode == "I" else law.G_IIc
            tmax = law.t_n if mode == "I" else law.t_s
            d_end = 1.05 * 2.0 * Gc / tmax
    area = 0.0
    prev_d, prev_T = 0.0, 0.0
    curve = [(0.0, 0.0)]
    for d in np.linspace(0.0, d_end, n_steps + 1)[1:]:
        delta = np.array([0.0, d]) if mode == "I" else np.array([d, 0.0])
        T, state = (law.traction(delta, state, commit=True) if getattr(law, "supports_commit", False)
                    else law.traction(delta, state))
        Tk = T[1] if mode == "I" else T[0]
        area += 0.5 * (prev_T + Tk) * (d - prev_d)
        prev_d, prev_T = d, Tk
        curve.append((d, Tk))
    return area, np.array(curve)
