# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Fatigue crack growth (crack_growth.py)."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest

from fea_engine.crack_growth import GrowthLaw, closure_ratio, fatigue_life
from fea_engine.fracture_assessment import FailureDiagram, k_centre_crack, k_from_stress, yield_centre_crack

ROOT = np.sqrt(1000)
STEEL = GrowthLaw(5.01e-12, 3.1, units="m")                                                            # BS 4360, Janssen et al., Eq. 9.11
WIDE = lambda a: k_centre_crack(100.0, a)


def closed_form(C, m, stress, a0, a1):
    return (a1 ** (1 - m / 2) - a0 ** (1 - m / 2)) / (C * (stress * np.sqrt(np.pi)) ** m * (1 - m / 2))


def test_wide_plate_of_bs4360():
    g = fatigue_life(STEEL, WIDE, 5.0, 25.0)
    exact = closed_form(5.01e-12, 3.1, 100.0, 0.005, 0.025)                                            # in metres
    assert exact == pytest.approx(420428, abs=1) and g.life == pytest.approx(exact, rel=1e-6) and g.end == "length"
    assert g.a[0] == 5.0 and g.a[-1] == 25.0 and np.all(np.diff(g.cycles) > 0)
    assert closed_form(5.01e-12, 3.1, 100.0, 0.005, g.length_at(2e5) / 1000) == pytest.approx(2e5, rel=1e-3)


@pytest.mark.parametrize("kind", ["paris", "forman", "general", "mcevily"])
def test_units_of_the_constant(kind):
    """The same law in metres and in millimetres gives the same growth."""
    extra = dict(m=3.1, kind=kind, n=(1.5, 2.0, 0.5))
    metres = GrowthLaw(1e-11, units="same", threshold=3.0, K_c=60.0, **extra)
    inside = dict(threshold=3.0 * ROOT, K_c=60.0 * ROOT, **extra)
    for dK, R in ((5.0, 0.0), (20.0, 0.3)):
        v = metres.rate(dK, R) * 1000
        assert GrowthLaw(1e-11, units="m", **inside).rate(dK * ROOT, R) == pytest.approx(v, rel=1e-12)
        assert GrowthLaw(1e-8, units="mm", **inside).rate(dK * ROOT, R) == pytest.approx(v, rel=1e-12)
    with pytest.raises(ValueError, match="units"):
        GrowthLaw(1e-11, 3.1)


def test_laws_by_hand():
    K = dict(units="same", threshold=5.0, K_c=100.0)
    assert GrowthLaw(1e-9, 3.0, **K).rate(20.0, 0.5) == pytest.approx(8e-6)
    assert GrowthLaw(1e-9, 3.0, "forman", units="same", K_c=100.0).rate(20.0, 0.5) == pytest.approx(8e-6 / 30)
    assert GrowthLaw(1e-9, 3.0, "general", n=(2.0, 1.0, 0.5), **K).rate(20.0, 0.5) == pytest.approx(8e-6 * (0.9375 / 0.6) ** 0.5)
    assert GrowthLaw(1e-9, kind="mcevily", **K).rate(20.0, 0.5) == pytest.approx(1e-9 * 225 * (1 + 20 / 60))
    for kind in ("paris", "general", "mcevily"):
        law = GrowthLaw(1e-9, 3.0, kind, **K)
        assert list(law.rate([0.0, 4.0, 5.0], 0.0)) == [0, 0, 0] and np.isinf(law.rate(50.0, 0.5)) and 0 < law.rate(49.9, 0.5) < np.inf
    assert np.isinf(GrowthLaw(1e-9, 3.0, "forman", units="same", K_c=100.0).rate(120.0))


def test_closure():
    assert closure_ratio(0.0, "elber") == 0.5 and closure_ratio(1.0) == pytest.approx(1.0) and closure_ratio(-1.0) == pytest.approx(0.3)
    with pytest.warns(RuntimeWarning, match="outside"):
        closure_ratio(0.9, "elber")
    law = GrowthLaw(1e-9, 3.0, units="same", closure="schijve", R_data=0.0)
    assert law.rate(10.0, 0.0) == pytest.approx(1e-6) and law.rate(10.0, 0.5) == pytest.approx(1e-6 * (0.75 / 0.55) ** 3)
    assert GrowthLaw(1e-9, 3.0, units="same", closure="schijve").rate(10.0, 0.0) == pytest.approx(1e-6 * 0.55 ** 3)
    N = [fatigue_life(GrowthLaw(5.01e-12, 3.1, units="m", closure="elber", R_data=0.0), WIDE, 5, 25, R=r).life for r in (0.0, 0.5)]
    assert N[0] == pytest.approx(420428, rel=1e-5) and N[1] == pytest.approx(N[0] * (0.5 / 0.7) ** 3.1)


def test_threshold():
    law = GrowthLaw(5.01e-12, 3.1, units="m", threshold=5 * ROOT)
    g = fatigue_life(law, lambda a: k_centre_crack(30.0, a), 5.0, 25.0)
    assert g.life == np.inf and g.end == "threshold" and g.length_at(1e9) == 5.0
    stop = fatigue_life(law, lambda a: 2000.0 / np.sqrt(a), 5.0, 1000.0)                                # K falls while the crack grows
    assert stop.end == "threshold" and stop.life == np.inf and stop.a[-1] == pytest.approx((2000 / (5 * ROOT)) ** 2)
    assert 5 < stop.length_at(1e5) < stop.a[-1]
    near = GrowthLaw(5.01e-12, 3.1, "general", units="m", threshold=k_centre_crack(100.0, 4.999))        # just above the threshold
    assert fatigue_life(STEEL, WIDE, 5, 25).life < fatigue_life(near, WIDE, 5, 25).life < np.inf


def test_end_at_k_c():
    law = GrowthLaw(5.01e-12, 3.1, units="m", K_c=50 * ROOT)
    g = fatigue_life(law, lambda a: k_centre_crack(100.0, a), 5.0, 200.0, R=0.5)
    assert g.end == "K_c" and k_centre_crack(200.0, g.a[-1]) == pytest.approx(50 * ROOT) and g.life < np.inf
    assert fatigue_life(law, lambda a: k_centre_crack(500.0, a), 5.0, 20.0, R=0.5).life == 0.0


@pytest.mark.parametrize("law", [STEEL, GrowthLaw(1e-8, 3.1, "forman", units="mm", K_c=60 * ROOT),
                                 GrowthLaw(5e-12, 3.1, "general", units="m", threshold=6 * ROOT, K_c=60 * ROOT, n=(1, 1, 1))])
def test_life_does_not_depend_on_the_steps(law):
    k = lambda a: k_centre_crack(100.0, a, 120.0)
    N = [fatigue_life(law, k, 5.0, 40.0, R=0.1, steps=n).life for n in (3, 50, 400)]
    assert N == pytest.approx([N[2]] * 3, rel=1e-6)
    a = np.linspace(5, 40, 400001)                                                                      # independent: fine midpoint rule
    mid = 0.5 * (a[1:] + a[:-1])
    assert np.sum(np.diff(a) / law.rate(k(mid), 0.1)) == pytest.approx(N[2], rel=1e-5)


def test_table_instead_of_formula():
    a = np.linspace(5, 40, 8)
    k = lambda a: k_centre_crack(100.0, a, 120.0)
    assert fatigue_life(STEEL, (a, k(a)), 5, 40).life == pytest.approx(fatigue_life(STEEL, k, 5, 40).life, rel=1e-3)
    for bad in ((a, -a), (a[::-1], a), (a[1:], a[1:]), (a[:-1], a[:-1])):
        with pytest.raises(ValueError):
            fatigue_life(STEEL, bad, 5, 40)


def test_to_the_critical_crack_and_residual_stress():
    W, T = 200.0, 60 * ROOT
    k, y = (lambda a: k_centre_crack(1.0, a, W)), (lambda a: yield_centre_crack(417.0, a, W))
    res = lambda a: k_from_stress(lambda x: 100 * np.exp(-(x / 20) ** 2), a)
    d = FailureDiagram(417.0, 496.0, 71e3)
    last, last_res = (d.critical_crack(100.0, k, y, T, 2.0, 90.0, k_secondary=s) for s in (None, res))
    law = GrowthLaw(1e-11, 3.0, units="m", closure="schijve", R_data=0.0)
    rk = lambda a: res(a) / (100 * k(a) + res(a))                                                        # K_min = 0 from the load
    plain = fatigue_life(law, lambda a: 100 * k(a), 2.0, last)
    weld = fatigue_life(law, lambda a: 100 * k(a), 2.0, last_res, R=rk)
    assert last_res < last and weld.life < 0.7 * plain.life


def test_wrong_input():
    for bad in (dict(C=-1.0), dict(C=1.0, kind="x"), dict(C=1.0, kind="forman"), dict(C=1.0, closure="x"), dict(C=1.0, R_data=0.1), dict(C=1.0, threshold=-1)):
        with pytest.raises(ValueError):
            GrowthLaw(units="same", **bad)
    with pytest.raises(ValueError):
        STEEL.rate(1.0, 1.0)
    for a in ((0, 1), (2, 1)):
        with pytest.raises(ValueError):
            fatigue_life(STEEL, WIDE, *a)
    with pytest.raises(ValueError):
        fatigue_life(STEEL, WIDE, 5, 25).length_at(1e9)
