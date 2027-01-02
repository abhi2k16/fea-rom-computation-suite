# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Stable tearing with a resistance curve: closed solutions of a wide plate, and the measured failure loads."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
from pathlib import Path

import numpy as np
import pytest

from fea_engine.fracture_assessment import (FailureDiagram, k_centre_crack, tearing_instability, tearing_modulus, tearing_modulus_yielded, yield_centre_crack)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "cracked_parts"))
from stable_tearing import fit, instability  # noqa: E402
from measured_failure_loads import read  # noqa: E402


def wide(a):
    return np.sqrt(np.pi * a)


@pytest.mark.parametrize("n", [0.1, 0.25, 0.35])
@pytest.mark.parametrize("a", [5.0, 40.0])
def test_wide_plate_power_law(n, a):
    """K = s sqrt(pi a) touches C da**n at da = 2 n a / (1 - 2 n)."""
    C = 300.0
    r = tearing_instability(wide, a, lambda x: C * x ** n, 20 * a)
    da = 2 * n * a / (1 - 2 * n)
    assert r.reached and r.initiation_load == 0
    assert r.crack_extension == pytest.approx(da, rel=1e-4)
    assert r.load == pytest.approx(C * da ** n / wide(a + da), rel=1e-9)
    assert r.K_resistance == pytest.approx(C * da ** n, rel=1e-4)


def test_apparent_toughness_scales_with_crack_length():
    res = lambda x: 300.0 * x ** 0.2
    K = [tearing_instability(wide, a, res, 20 * a).load * wide(a) for a in (10.0, 80.0)]
    assert K[1] / K[0] == pytest.approx(8 ** 0.2, rel=1e-6)


def test_tangent_in_a_finite_plate():
    k = lambda a: k_centre_crack(1.0, a, 200.0)
    res = lambda x: 500.0 + 200.0 * x ** 0.4
    r = tearing_instability(k, 30.0, res, 50.0)
    x, h = r.crack_extension, 1e-5
    assert r.load * k(30 + x) == pytest.approx(res(x), rel=1e-9)
    assert r.load * (k(30 + x + h) - k(30 + x - h)) / (2 * h) == pytest.approx((res(x + h) - res(x - h)) / (2 * h), rel=1e-3)
    assert r.initiation_load == pytest.approx(500.0 / k(30.0))


def test_constant_resistance_gives_brittle_fracture():
    d = FailureDiagram(500.0, 580.0, E=70000.0)
    k, y = (lambda a: k_centre_crack(1.0, a, 300.0)), (lambda a: yield_centre_crack(500.0, a, 300.0))
    r = tearing_instability(k, 20.0, lambda x: 2000.0, 10.0, d, y)
    assert r.crack_extension == 0 and r.load == r.initiation_load
    assert r.load == pytest.approx(float(d.failure_load(k, y, 20.0, 2000.0)))
    assert r.load < 2000.0 / k(20.0)                                        # the diagram takes something off


def test_curve_too_short():
    with pytest.warns(RuntimeWarning, match="lower bound"):
        r = tearing_instability(wide, 10.0, lambda x: 300 * x ** 0.3, 2.0)
    assert not r.reached and r.crack_extension == 2.0
    with pytest.raises(ValueError):
        tearing_instability(wide, 10.0, lambda x: 1.0, 2.0, diagram=FailureDiagram(500, 580, E=7e4))


def test_tearing_modulus():
    res = lambda x: 300.0 * x ** 0.5                                        # dK**2/da = 300**2
    assert tearing_modulus(res, 3.0, 500.0) == pytest.approx(0.36, rel=1e-6)
    assert tearing_modulus(res, 3.0, 500.0, nu=0.3) == pytest.approx(0.36 * 0.91, rel=1e-6)
    assert tearing_modulus_yielded(600.0, 200.0) == 6.0


def test_curve_fitted_to_two_measured_tests():
    group = read()["7075-T6", 5.1]
    a, stress = group[2], group[3]
    i, j = a.argmin(), a.argmax()
    C, n = fit(group, i, j)
    p = np.array([instability(group, q, C, n).load for q in a])
    assert p[[i, j]] == pytest.approx(stress[[i, j]], rel=1e-3)
    assert 0.9 < (p / stress).min() and (p / stress).max() < 1.1
