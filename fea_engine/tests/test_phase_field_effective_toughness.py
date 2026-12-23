# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
import numpy as np
import pytest

from fea_engine.phase_field_effective_toughness import (effective_toughness,
                                                        effective_toughness_closed_form)


def _yoshioka(G_int, G_bulk, ell, b):
    """Analytic non-uniform-toughness profile (Yoshioka et al.; Fear et al. 2025 eq. 43), fixed point."""
    Ge = G_int
    for _ in range(200):
        e, em = np.exp(b / ell), np.exp(-b / ell)
        den = (G_bulk + Ge) * e - (G_bulk - Ge) * em
        a1, a2 = (G_bulk + Ge) * e / den, 2 * Ge * e / den
        Gn = (G_int - G_bulk * a2 ** 2 * np.exp(-2 * b / ell)) / (
            a1 ** 2 * (1 - np.exp(-2 * b / ell)) - (1 - a1) ** 2 * (1 - np.exp(2 * b / ell)))
        if abs(Gn - Ge) < 1e-13:
            break
        Ge = Gn
    return Gn


def test_numerical_profile_without_history_reproduces_the_analytic_effective_toughness():
    for b_over_l in (1.0, 2.0, 3.0):
        ell, b = 0.2, b_over_l * 0.2
        num = effective_toughness(1.0, 10.0, ell, b, method="none")
        assert abs(num - _yoshioka(1.0, 10.0, ell, b)) < 2e-3


def test_homogeneous_limit_and_scale_invariance():
    # equal toughness everywhere: no bulk interference
    assert abs(effective_toughness(1.0, 1.0, 0.3, 0.9, method="none") - 1.0) < 2e-3
    # dimensionless in G and independent of ell at fixed b/ell
    a = effective_toughness(2.8e-4, 2.8e-3, 0.24, 0.72, method="williams")
    b = effective_toughness(2.8e-4, 2.8e-3, 0.12, 0.36, method="williams")
    assert abs(a / b - 1.0) < 2e-3


def test_history_lowers_the_effective_toughness_and_thin_bands_need_more():
    wide = effective_toughness(1.0, 10.0, 0.2, 0.6, method="williams")
    no_hist = effective_toughness(1.0, 10.0, 0.2, 0.6, method="none")
    thin = effective_toughness(1.0, 10.0, 0.2, 0.2, method="williams")
    assert wide < no_hist < 1.0
    assert thin < wide
    # the Hansen-Doerr closed form goes negative for a band of one length scale
    assert effective_toughness_closed_form(1.0, 10.0, 0.2, 0.2) < 0


@pytest.mark.parametrize("ell,ratio,paper,tol", [(40.0, 10.0, 452.9, 0.02), (60.0, 10.0, 376.0, 0.02), (100.0, 10.0, 261.4, 0.02),
                                                 (60.0, 4.0, 395.3, 0.04), (100.0, 4.0, 285.5, 0.04)])
def test_mode2_envelope_reproduces_fear_harvey_2026_table_7(ell, ratio, paper, tol):
    half = 50.0 / 12.0 / 2.0                                  # quadratic elements of size b/12: Delta/2
    g = effective_toughness(562.0, 562.0 * ratio, ell, 50.0, nu=0.3, method="mode2", plane="stress", x_cut=half, strip=half)
    assert g == pytest.approx(paper, rel=tol)


def test_mode2_deviatoric_coefficient_at_the_paper_angle_and_strip_lowers_the_band_value():
    from fea_engine.phase_field_effective_toughness import mode2_history_coefficients
    t = np.linspace(0, np.pi, 20001)
    dev = 1.3 * np.max(np.sin(t) * (3 * np.cos(2 * t) + 5) / 4) / (4 * np.pi)
    assert mode2_history_coefficients(0.3, "stress")[1] == pytest.approx(dev, rel=1e-6)
    for m in ("williams", "mode2"):
        assert effective_toughness(1.0, 10.0, 1.0, 1.0, method=m, strip=0.2) < effective_toughness(1.0, 10.0, 1.0, 1.0, method=m)


def test_at1_profile_and_band_toughness():
    from fea_engine.phase_field_effective_toughness import _half_dissipation_at1
    # homogeneous, no history: d = (1 - x / 2 ell)^2 and half the toughness on each side
    x, d, E = _half_dissipation_at1(1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.2, 12.0)
    assert np.abs(d - np.clip(1 - x / 2, 0, 1) ** 2).max() < 1e-5 and E == pytest.approx(0.5, abs=1e-5)
    # compact support: a band of half-width >= 2 ell does not feel the bulk
    assert effective_toughness(1.0, 10.0, 1.0, 2.5, method="none", model="AT1") == pytest.approx(1.0, abs=1e-4)
    # with history: against direct minimisation of the discrete energy with 0 <= d <= 1
    from scipy.optimize import minimize
    h, ge, A = 0.03, 0.7, 0.109
    xg = np.arange(0, 3 + h / 2, h); n = len(xg)
    G = np.where(xg[:-1] + h / 2 <= 0.99, ge, 10.0)
    w = np.full(n, h); w[[0, -1]] /= 2
    src = 2 * A * w / np.maximum(xg, 0.2)

    def f(v):
        g = np.zeros(n); g[:-1] += 0.1875 * G * h; g[1:] += 0.1875 * G * h
        t = 0.75 * G * np.diff(v) / h; g[1:] += t; g[:-1] -= t
        e = np.sum(G * 0.375 * (0.5 * (v[1:] + v[:-1]) + np.diff(v) ** 2 / h ** 2) * h) - src @ v
        return e, g - src
    r = minimize(f, np.clip(1 - xg / 2, 0, 1) ** 2, jac=True, bounds=[(1, 1)] + [(0, 1)] * (n - 1), method="L-BFGS-B",
                 options=dict(maxiter=20000, maxfun=50000, ftol=1e-15, gtol=1e-10))
    x, d, E = _half_dissipation_at1(ge, 1.0, 10.0, 1.0, 0.99, A, 0.2, 12.0)
    assert np.abs(np.interp(xg, x, d) - r.x).max() < 5e-3
    with pytest.raises(ValueError):
        effective_toughness(1.0, 10.0, 1.0, 1.0, method="closed", model="AT1")


@pytest.mark.parametrize("model", ["AT2", "AT1"])
@pytest.mark.parametrize("method", ["williams", "mode2"])
def test_offcentre_crack_needs_a_lower_band_toughness(method, model):
    kw = dict(method=method, strip=0.2, model=model)
    centred = effective_toughness(1.0, 50.0, 1.0, 1.0, **kw)
    assert effective_toughness(1.0, 50.0, 1.0, 1.0, offset=0.0, **kw) == centred
    shifted = effective_toughness(1.0, 50.0, 1.0, 1.0, offset=0.2, **kw)
    assert 0.8 * centred < shifted < centred
    with pytest.raises(ValueError):
        effective_toughness(1.0, 50.0, 1.0, 1.0, offset=0.9, **kw)


def test_mixed_mode_envelope_limits_and_weak_dependence_on_the_mode_ratio():
    from fea_engine.phase_field_effective_toughness import mixed_mode_history_coefficients, mode2_history_coefficients
    for nu in (0.0, 0.3):
        assert mixed_mode_history_coefficients(1.0, nu) == pytest.approx(mode2_history_coefficients(nu), rel=1e-6)
        a, b = mixed_mode_history_coefficients(0.0, nu)
        assert a == pytest.approx(b, rel=1e-6)                       # pure mode I is symmetric
    a, b = mixed_mode_history_coefficients(0.5)
    assert a > 2 * b                                                 # strongly one-sided in mixed mode ...
    kw = dict(strip=0.2)
    g = [effective_toughness(1.0, 50.0, 1.0, 1.0, method="mixed", mode_mix=p, **kw) for p in (0.0, 0.2, 0.5, 0.8, 1.0)]
    assert max(g) / min(g) < 1.02                                    # ... but the band value hardly changes
    with pytest.raises(ValueError):
        effective_toughness(1.0, 50.0, 1.0, 1.0, method="mixed")
