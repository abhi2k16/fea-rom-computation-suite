# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Effective interface toughness for AT2 and AT1 phase-field models (modes I and II).

A diffuse phase-field crack on a weak interface band of half-width ``b`` leaks
into the tougher bulk and carries a history of tensile strain energy, so its
apparent toughness differs from the nominal band value.  The remedy is to give
the band a pre-computed effective toughness ``Gc_eff`` such that the energy
dissipated by the diffuse crack equals the true interface toughness
``G_int`` (energy-dissipation balance).

Convention here: ``d`` = damage (0 intact, 1 broken); the papers use ``s = 1 - d``.
1-D damage equation across the crack, symmetric about the centreline x = 0::

    (Gc(x) s')' * ell = 2 s H(x) - Gc(x) (1 - s)/ell ,   s(0) = 0, s(inf) = 1

with ``Gc(x) = Gc_eff`` for ``|x| <= b`` and ``G_bulk`` beyond, and ``H`` the
history function.  ``H`` is either 0 (``method="none"``, closed forms
Hansen-Doerr 2019 / Yoshioka et al.) or the smeared Williams approximation
(``method="williams"``, Fear, Wang & Harvey 2025, eq. 37)::

    H(x) = G_int (11 - 5 nu) / (32 pi max(|x|, x_cut) s(x))

(with ``E' = E`` and ``K^2 = E G_int``, plane strain).  Dissipation balance (eq. 40)::

    G_int = 2 [ Gc_eff int_0^b S dx + G_bulk int_b^X S dx ],
    S = ((1 - s)^2 / ell + ell s'^2) / 2 .

Mode II (``method="mode2"``, Fear & Harvey 2026, maximum energy envelope).  A point at
height ``x`` sees the whole near-tip field sweep past, so its history is the maximum over
the polar angle, ``H(x) = G_int max_t[sin(t) Sigma(t)] / (4 pi x s)`` (eqs. 33-37).  With the
volumetric/deviatoric split the two sides of the crack differ: the full energy drives damage where
``tr(eps) > 0`` and only the deviatoric part where ``tr(eps) < 0``.  Since s(0) = 0 the halves
decouple and the balance is the sum of two half-profiles.  The method assumes the crack stays on the
interface; in the paper it kinks for ``2 b / ell`` of about 2.5 and above (depending on the toughness ratio).

AT1 (``model="AT1"``; derived here by the same argument, not in the papers).  The surface energy is
``3/8 Gc (d/ell + ell d'^2)`` and the damage has compact support, so the 1-D problem is the obstacle problem ::

    (3/4) ell (Gc d')' - (3/8) Gc/ell + 2 G_int A / x = 0  where 0 < d < 1 ,  0 <= d <= 1,  d(0) = 1

with the same history ``H = G_int A / (x s)``; the balance uses the AT1 surface energy.

References (methods in this module are adopted from)
----------------------------------------------------
- Hansen-Doerr, de Borst, Hennig & Kaestner (2019) CMAME 346:25 (eq. 42 form).
- Yoshioka, Mollaali, Kolditz et al. (analytic non-uniform-toughness profile).
- Fear, Wang & Harvey (2025) Eng. Fract. Mech. 328:111546 (history-aware
  effective toughness; Williams-field approximation, this module's ``williams``).
- Fear & Harvey (2026) Theor. Appl. Fract. Mech. 145:105666 (mode II, ``mode2``).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"


def effective_toughness_closed_form(G_int, G_bulk, ell, b):
    """Hansen-Doerr form (no strain-energy history, uniform profile): eq. (42)."""
    q = np.exp(-2.0 * b / ell)
    return (G_int - G_bulk * q) / (1.0 - q)


def mode2_history_coefficients(nu=0.0, plane="strain"):
    """``(A_tension, A_compression)`` with ``H(x) = G_int A / (x s(x))`` for a mode-II crack.

    ``plane="strain"``: Amor split of ``PhaseFieldFE`` (3-D bulk modulus, eps_zz = 0).
    ``plane="stress"``: expressions of the paper (eqs. 38-39, in-plane volumetric part)."""
    t = np.linspace(0.0, np.pi, 20001)
    if plane == "stress":
        q = np.sin(t / 2) ** 2
        tot = 1 - 2 * q + 3 * q ** 2 + nu - 4 * nu * q + 3 * nu * q ** 2
        dev = (1 + nu) * (3 * np.cos(2 * t) + 5) / 4
    elif plane == "strain":
        # K_II = 1, r = 1/(2 pi): stresses f(t); E = 1; K^2 = E' G with E' = E/(1 - nu^2)
        a, c = np.sin(t / 2), np.cos(t / 2)
        sx = -a * (2 + c * np.cos(1.5 * t))
        sy = a * c * np.cos(1.5 * t)
        txy = c * (1 - a * np.sin(1.5 * t))
        ex = ((1 - nu ** 2) * sx - nu * (1 + nu) * sy)
        ey = ((1 - nu ** 2) * sy - nu * (1 + nu) * sx)
        mu = 0.5 / (1 + nu)
        exy = txy / (2 * mu)
        tr = ex + ey
        kap = 1.0 / (3 * (1 - 2 * nu))
        dv = mu * (ex ** 2 + ey ** 2 + 2 * exy ** 2 - tr ** 2 / 3)
        # U = K^2/(2 pi r) * density, and U = K^2 Sigma / (4 pi E r): Sigma = 2 E density; K^2 = E' G
        f = 2.0 / (1 - nu ** 2)
        dev, tot = f * dv, f * (dv + 0.5 * kap * tr ** 2)
    else:
        raise ValueError("plane must be 'strain' or 'stress'")
    return tuple(float(np.max(np.sin(t) * S)) / (4 * np.pi) for S in (tot, dev))


def mixed_mode_history_coefficients(mode_mix, nu=0.0):
    """``(A_strong, A_weak)`` of ``H = G_int A / (x s)`` on the two sides of a mixed-mode crack.

    ``mode_mix = G_II / G``.  Maximum energy envelope of the full Williams field (K_I, K_II and their
    cross term) with the Amor split, plane strain.  The strong side is the tensile-shear side."""
    p = float(mode_mix)
    if not 0.0 <= p <= 1.0:
        raise ValueError("mode_mix = G_II / G must lie in [0, 1]")
    k1, k2 = np.sqrt(1.0 - p), np.sqrt(p)
    mu, kap = 0.5 / (1 + nu), 1.0 / (3 * (1 - 2 * nu))
    out = []
    for sign in (1.0, -1.0):
        t = sign * np.linspace(0.0, np.pi, 20001)
        a, c, s3, c3 = np.sin(t / 2), np.cos(t / 2), np.sin(1.5 * t), np.cos(1.5 * t)
        sx = k1 * c * (1 - a * s3) - k2 * a * (2 + c * c3)
        sy = k1 * c * (1 + a * s3) + k2 * a * c * c3
        exy = (k1 * a * c * c3 + k2 * c * (1 - a * s3)) / (2 * mu)
        ex = (1 - nu ** 2) * sx - nu * (1 + nu) * sy
        ey = (1 - nu ** 2) * sy - nu * (1 + nu) * sx
        tr = ex + ey
        dens = mu * (ex ** 2 + ey ** 2 + 2 * exy ** 2 - tr ** 2 / 3) + 0.5 * kap * np.maximum(tr, 0.0) ** 2
        out.append(float(np.max(np.abs(np.sin(t)) * dens)) / (2 * np.pi * (1 - nu ** 2)))
    return max(out), min(out)


def _profile(G_eff, G_int, G_bulk, ell, b, nu, method, x_cut, X, n0=600, coef=None, x0=0.0):
    """Damage profile s(x) on [0, X] (finite volumes) and dissipated energy ``2 int Gc S dx``.

    For ``method='williams'`` the source ``2 s H = 2 G_int (11 - 5 nu)/(32 pi max(x, x_cut))``
    does not depend on s (eq. 37 divides H by s), so the equation is *linear*::

        ell (Gc s')' - Gc s / ell = 2 A / x - Gc / ell,    A = G_int (11 - 5 nu) / (32 pi)

    and ``method='none'`` has A = 0.  Solved on a non-uniform grid that contains x = b.
    """
    from scipy.linalg import solve_banded
    x = np.r_[np.linspace(0.0, 4 * max(b, ell), n0), np.geomspace(4 * max(b, ell), X, n0)[1:], b]
    x = np.sort(np.r_[x0, x[(x <= X) & (x > x0)]])        # broken strip [0, x0]: s = 0
    x = x[np.r_[True, np.diff(x) > 1e-9 * X]]
    n = len(x)
    h = np.diff(x)
    mid = 0.5 * (x[:-1] + x[1:])
    gseg = np.where(mid <= b, G_eff, G_bulk)             # toughness on each segment
    A = G_int * coef if coef is not None else 0.0 if method == "none" else G_int * (11.0 - 5.0 * nu) / (32.0 * np.pi)
    # node dual-cell integrals
    V = np.zeros(n)
    V[:-1] += 0.5 * h * gseg
    V[1:] += 0.5 * h * gseg
    w = np.zeros(n)
    w[:-1] += 0.5 * h
    w[1:] += 0.5 * h
    src = 2.0 * A * w / np.maximum(x, x_cut)             # integral of 2 A / x over the dual cell
    cf = gseg / h                                        # flux coefficient on each segment
    ab = np.zeros((3, n))
    rhs = np.zeros(n)
    # interior nodes: ell (cf[i] (s[i+1]-s[i]) - cf[i-1] (s[i]-s[i-1])) - V s / ell = src - V/ell
    ab[1, 1:-1] = -ell * (cf[1:] + cf[:-1]) - V[1:-1] / ell
    ab[0, 2:] = ell * cf[1:]                             # super-diagonal (coefficient of s[i+1])
    ab[2, :-2] = ell * cf[:-1]                           # sub-diagonal (coefficient of s[i-1])
    rhs[1:-1] = src[1:-1] - V[1:-1] / ell
    ab[1, 0] = 1.0; rhs[0] = 0.0                         # s(0) = 0
    ab[1, -1] = 1.0; rhs[-1] = 1.0                       # s(X) = 1
    s = solve_banded((1, 1), ab, rhs)
    sp_ = np.diff(s) / h
    sm = 0.5 * (s[:-1] + s[1:])
    S = 0.5 * ((1.0 - sm) ** 2 / ell + ell * sp_ ** 2)    # per segment (midpoint rule)
    E = 2.0 * float(np.sum(gseg * S * h))
    return x, s, E + G_eff * x0 / ell                      # strip: 2 * Gc * x0 * S(s = 0), S = 1 / (2 ell)


def _half_dissipation_at1(G_eff, G_int, G_bulk, ell, b, coef, x_cut, X, x0=0.0, n0=4000):
    """``(x, d, E)``: AT1 damage profile on one side of the crack and its dissipation ``int Gc S dx``.

    With the flux ``q = (3/4) ell Gc d'`` the equation is ``q' = f(x)`` and ``q = 0`` at the damage
    edge ``x2`` (d = d' = 0), so ``d`` follows by two quadratures and ``x2`` from ``max d = 1``.
    If the maximum is not at ``x0``, d = 1 between ``x0`` and the maximum."""
    x = np.unique(np.r_[x0, np.linspace(0.0, X, n0), np.geomspace(1e-4 * ell, X, n0), b, x_cut])
    x = x[x >= x0]
    h = np.diff(x)
    g = np.where(0.5 * (x[:-1] + x[1:]) <= b, G_eff, G_bulk)
    phi = 0.375 / ell * (G_eff * np.minimum(x, b) + G_bulk * np.maximum(x - b, 0.0)) \
        - 2.0 * G_int * coef * (np.minimum(x, x_cut) / x_cut + np.log(np.maximum(x, x_cut) / x_cut))
    k = h / (0.75 * ell * g)
    R = np.r_[0.0, np.cumsum(k)]
    P = np.r_[0.0, np.cumsum(0.5 * (phi[:-1] + phi[1:]) * k)]
    i_min = int(np.argmin(phi))                       # the edge lies where q' > 0

    def profile(x2):
        f2, r2, p2 = (np.interp(x2, x, v) for v in (phi, R, P))
        return np.where(x <= x2, f2 * (r2 - R) - (p2 - P), 0.0)

    x2 = brentq(lambda z: float(np.max(profile(z))) - 1.0, x[i_min], X, xtol=1e-10 * ell)
    d = profile(x2)
    top = int(np.argmax(d))
    d[:top] = 1.0
    dm = 0.5 * (d[:-1] + d[1:])
    E = float(np.sum(g * 0.375 * (dm / ell + ell * (np.diff(d) / h) ** 2) * h)) + 0.375 * G_eff * x0 / ell
    return x, d, E


def effective_toughness(G_int, G_bulk, ell, b, nu=0.0, method="williams", x_cut=None, X=None, plane="strain", strip=0.0, model="AT2", offset=0.0, mode_mix=None):
    """Effective band toughness ``Gc_eff`` (same units as ``G_int``).

    ``method``: ``"closed"`` (eq. 42), ``"none"`` (numerical profile, zero history,
    equals the closed form), ``"williams"`` (mode I, history from the smeared sharp-crack
    field) or ``"mode2"`` (mode II, maximum energy envelope; ``plane`` selects the split) or
    ``"mixed"`` (any ``mode_mix = G_II / G``, full near-tip field, plane strain).
    ``strip`` (williams, mode2): width of the fully broken strip on one side (mode II: the tensile side),
    which the mesh forces to the node spacing: one element row for linear elements, Delta/2 for
    quadratic ones (paper).
    ``offset``: distance of the crack from the band centre, towards the side with the strip (mixed-mode cracks
    drift by one element row: ``offset = h``).  The two sides then have band widths ``b - offset`` and ``b + offset``.  ``x_cut`` is the cutoff of the 1/|x| history singularity (default
    ``ell/5``, i.e. the element size at h = ell/5).  Returns ``Gc_eff``.
    """
    if model not in ("AT1", "AT2"):
        raise ValueError("model must be AT1 or AT2")
    if method == "closed" and model == "AT1":
        raise ValueError("the closed form is for AT2")
    if method == "closed":
        return float(effective_toughness_closed_form(G_int, G_bulk, ell, b))
    x_cut = 0.2 * ell if x_cut is None else float(x_cut)
    X = max(12.0 * ell, 3.0 * b) if X is None else float(X)
    gb = G_bulk / G_int                   # work with G_int = 1 (the balance is linear in G)

    if method == "mode2":
        A2 = mode2_history_coefficients(nu, plane)
    elif method == "williams":
        A2 = ((11.0 - 5.0 * nu) / (32.0 * np.pi),) * 2
    elif method == "mixed":
        if mode_mix is None:
            raise ValueError("method='mixed' needs mode_mix = G_II / G")
        A2 = mixed_mode_history_coefficients(mode_mix, nu)
    elif method not in ("none", "williams"):
        raise ValueError("method must be closed, none, williams, mode2 or mixed")

    if offset and method == "closed" or not 0.0 <= offset < b - strip + 1e-12:
        raise ValueError("offset needs 0 <= offset <= b - strip")
    sides = (b - offset, b + offset)

    def balance(ge):
        if model == "AT1":
            co = (0.0, 0.0) if method == "none" else A2
            return sum(_half_dissipation_at1(ge, 1.0, gb, ell, bs, a, x_cut, X, x0=x0)[2]
                       for a, x0, bs in zip(co, (strip, 0.0), sides)) - 1.0
        if method != "none":
            return sum(0.5 * _profile(ge, 1.0, gb, ell, bs, nu, method, x_cut, X, coef=a, x0=x0)[2]
                       for a, x0, bs in zip(A2, (strip, 0.0), sides)) - 1.0
        return sum(0.5 * _profile(ge, 1.0, gb, ell, bs, nu, method, x_cut, X)[2] for bs in sides) - 1.0

    lo, hi = 0.15, 2.0
    f_lo, f_hi = balance(lo), balance(hi)
    if f_lo * f_hi > 0:
        raise RuntimeError("effective toughness not bracketed: balance(lo)=%g balance(hi)=%g" % (f_lo, f_hi))
    return float(brentq(balance, lo, hi, xtol=1e-6)) * G_int
