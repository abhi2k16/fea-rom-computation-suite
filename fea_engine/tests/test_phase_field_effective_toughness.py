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
