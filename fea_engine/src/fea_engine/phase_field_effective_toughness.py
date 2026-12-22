# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Effective interface toughness for the AT2 phase-field model (mode I).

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

References (methods in this module are adopted from)
----------------------------------------------------
- Hansen-Doerr, de Borst, Hennig & Kaestner (2019) CMAME 346:25 (eq. 42 form).
- Yoshioka, Mollaali, Kolditz et al. (analytic non-uniform-toughness profile).
- Fear, Wang & Harvey (2025) Eng. Fract. Mech. 328:111546 (history-aware
  effective toughness; Williams-field approximation, this module's ``williams``).
- Fear & Harvey (2026) Theor. Appl. Fract. Mech. 145:105666 (mode II: not implemented here).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"


def effective_toughness_closed_form(G_int, G_bulk, ell, b):
    """Hansen-Doerr form (no strain-energy history, uniform profile): eq. (42)."""
    q = np.exp(-2.0 * b / ell)
    return (G_int - G_bulk * q) / (1.0 - q)


def _profile(G_eff, G_int, G_bulk, ell, b, nu, method, x_cut, X, n0=600):
    """Damage profile s(x) on [0, X] (finite volumes) and dissipated energy ``2 int Gc S dx``.

    For ``method='williams'`` the source ``2 s H = 2 G_int (11 - 5 nu)/(32 pi max(x, x_cut))``
    does not depend on s (eq. 37 divides H by s), so the equation is *linear*::

        ell (Gc s')' - Gc s / ell = 2 A / x - Gc / ell,    A = G_int (11 - 5 nu) / (32 pi)

    and ``method='none'`` has A = 0.  Solved on a non-uniform grid that contains x = b.
    """
    from scipy.linalg import solve_banded
    x = np.r_[np.linspace(0.0, 4 * max(b, ell), n0), np.geomspace(4 * max(b, ell), X, n0)[1:], b]
    x = np.sort(x[x <= X])
    x = x[np.r_[True, np.diff(x) > 1e-9 * X]]
    n = len(x)
    h = np.diff(x)
    mid = 0.5 * (x[:-1] + x[1:])
    gseg = np.where(mid <= b, G_eff, G_bulk)             # toughness on each segment
    A = 0.0 if method == "none" else G_int * (11.0 - 5.0 * nu) / (32.0 * np.pi)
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
    return x, s, E


def effective_toughness(G_int, G_bulk, ell, b, nu=0.0, method="williams", x_cut=None, X=None):
    """Effective band toughness ``Gc_eff`` (same units as ``G_int``).

    ``method``: ``"closed"`` (eq. 42), ``"none"`` (numerical profile, zero history,
    equals the closed form) or ``"williams"`` (history from the smeared sharp-crack
    field).  ``x_cut`` is the cutoff of the 1/|x| history singularity (default
    ``ell/5``, i.e. the element size at h = ell/5).  Returns ``Gc_eff``.
    """
    if method == "closed":
        return float(effective_toughness_closed_form(G_int, G_bulk, ell, b))
    x_cut = 0.2 * ell if x_cut is None else float(x_cut)
    X = max(12.0 * ell, 3.0 * b) if X is None else float(X)
    gb = G_bulk / G_int                   # work with G_int = 1 (the balance is linear in G)

    def balance(ge):
        return _profile(ge, 1.0, gb, ell, b, nu, method, x_cut, X)[2] - 1.0

    lo, hi = 0.15, 2.0
    f_lo, f_hi = balance(lo), balance(hi)
    if f_lo * f_hi > 0:
        raise RuntimeError("effective toughness not bracketed: balance(lo)=%g balance(hi)=%g" % (f_lo, f_hi))
    return float(brentq(balance, lo, hi, xtol=1e-6)) * G_int
