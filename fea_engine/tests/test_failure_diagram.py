# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Failure assessment diagram (fracture_assessment.py), options 1 and 2, and the yield loads of cracked sections."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest

from fea_engine import fracture_assessment as fa

W, T = 203.2, 60 * np.sqrt(1000)                                                                       # 7075-T7351 sheet, 8 in wide
ALU = dict(yield_strength=417.0, ultimate_strength=496.0, E=71e3)
STEEL = dict(yield_strength=350.0, ultimate_strength=500.0, E=207e3)
K1 = lambda a: fa.k_centre_crack(1.0, a, W)
Y1 = lambda a: fa.yield_centre_crack(417.0, a, W)


def ramberg_osgood(E, s0, n):
    return lambda s: s / E + 0.002 * (s / s0) ** n


def test_curves_of_option_1():
    assert fa.FailureDiagram(350, 500, version="R6").limit(1.0) == pytest.approx(0.572, abs=5e-4)
    assert fa.FailureDiagram(300, 450, 207e3).limit(1.0) == pytest.approx(0.559, abs=5e-4)                   # mu = 0.6 for yield strengths up to E / 600
    assert fa.FailureDiagram(**ALU).limit(1.0) == pytest.approx(0.727, abs=5e-4)
    d = fa.FailureDiagram(**ALU)
    assert d.limit(0.0) == 1.0 and d.L_max == pytest.approx((417 + 496) / 2 / 417)
    assert d.limit(d.L_max) > 0.5 and d.limit(d.L_max + 1e-6) == 0.0
    assert fa.FailureDiagram(**STEEL, plateau=True).L_max == 1.0
    assert np.all(np.diff(d.limit(np.linspace(0, 1.3, 200))) <= 0)


def test_k_alone_is_unsafe():
    d = fa.FailureDiagram(**ALU)
    assert T / K1(10.16) == pytest.approx(334, abs=0.6) and Y1(10.16) == pytest.approx(375, abs=0.5)
    assert d.failure_load(K1, Y1, [10.16, 2.032], T) == pytest.approx([287, 447], abs=0.6)
    assert np.all(d.failure_load(K1, Y1, [2.0, 10.0, 40.0], T) < np.minimum(T / K1(np.array([2.0, 10.0, 40.0])), 1.1 * Y1(np.array([2.0, 10.0, 40.0]))))


@pytest.mark.parametrize("K, load", [(600.0, 50.0), (900.0, 200.0), (20.0, 300.0), (2500.0, 500.0), (900.0, 0.0), (0.0, 200.0)])
@pytest.mark.parametrize("kind", ["BS7910", "R6", "curve", "plateau"])
def test_reserve_factors_reach_the_curve(K, load, kind):
    extra = {"curve": dict(curve=ramberg_osgood(207e3, 350.0, 12)), "plateau": dict(plateau=True)}.get(kind, dict(version=kind))
    d = fa.FailureDiagram(**STEEL, **extra)
    p = d.assess(K, load, 350.0, 1500.0)
    s = p.load_factor
    assert p.safe == (s > 1) == (p.L_r <= d.L_max and p.K_r < p.limit)
    edge = d.assess(s * K, min(s * load, d.L_max * 350.0), 350.0, 1500.0)
    if p.mode == "collapse":
        assert edge.L_r == pytest.approx(d.L_max) and edge.K_r <= edge.limit + 1e-9
    else:
        assert edge.K_r == pytest.approx(edge.limit, rel=1e-8)
    if K and p.toughness_factor:
        assert d.assess(K, load, 350.0, 1500.0 / p.toughness_factor).load_factor == pytest.approx(1.0, rel=1e-8)


def test_mode_and_no_load():
    d = fa.FailureDiagram(**STEEL)
    assert [d.assess(K, 200.0, 350.0, 1500.0).mode for K in (10.0, 900.0, 9000.0)] == ["collapse", "both", "fracture"]
    assert d.assess(0.0, 0.0, 350.0, 1500.0).load_factor == np.inf


def test_option_2():
    linear = fa.FailureDiagram(**STEEL, curve=lambda s: s / 207e3)
    assert linear.limit(1e-4) == pytest.approx(1.0) and linear.limit(0.0) == 1.0
    L = np.linspace(0, 1, 50)
    assert np.allclose(linear.limit(L), (1 + 0.5 * L ** 2) ** -0.5)
    law = ramberg_osgood(207e3, 350.0, 12)
    s = np.linspace(0, 430, 2000)
    assert np.allclose(fa.FailureDiagram(**STEEL, curve=(law(s), s)).limit(L), fa.FailureDiagram(**STEEL, curve=law).limit(L), atol=1e-4)
    assert fa.FailureDiagram(**STEEL, curve=law).limit(1.0) == pytest.approx((207e3 * law(350.0) / 350 + 350 / (2 * 207e3 * law(350.0))) ** -0.5)


def test_option_1_against_the_strip_of_dugdale():
    """Wide plate, no hardening: J = yield * opening gives the curve exactly.  Option 1 follows it closely and is at most 2% above."""
    L, a, E, s = np.linspace(0.05, 0.9, 30), 10.0, 207e3, 350.0
    exact = np.sqrt(fa.g_from_k(E, 0.3, fa.k_centre_crack(L * s, a), plane_strain=False) / (s * fa.crack_opening_wide_plate(L * s, a, E, s)))
    for v in ("BS7910", "R6"):
        f = fa.FailureDiagram(**STEEL, version=v).limit(L)
        assert np.all(f <= exact * 1.02) and np.all(f >= exact * 0.9)


def test_option_1_is_not_always_cautious():
    """Typical metals: at most 2% above option 2 up to L_r = 1.  Strong hardening (austenitic steel, exponent 5): several percent above."""
    L = np.linspace(0.01, 1, 100)
    for s0, su, E, n, most in ((417, 496, 71e3, 20, 1.02), (345, 480, 73e3, 9, 1.02), (350, 500, 207e3, 12, 1.02), (250, 580, 195e3, 5, 1.12)):
        for v in ("BS7910", "R6"):
            r = (fa.FailureDiagram(s0, su, E, v).limit(L) / fa.FailureDiagram(s0, su, E, curve=ramberg_osgood(E, s0, n)).limit(L)).max()
            assert r < most and (n > 5 or r > 1.05)


def test_critical_crack():
    d = fa.FailureDiagram(**ALU)
    a = d.critical_crack(287.0, K1, Y1, T, 0.5, 60.0)
    assert a == pytest.approx(10.16, abs=0.05) and d.failure_load(K1, Y1, a, T) == pytest.approx(287.0, rel=1e-9)
    assert d.critical_crack(10.0, K1, Y1, T, 0.5, 60.0) == np.inf
    with pytest.raises(ValueError, match="shortest"):
        d.critical_crack(450.0, K1, Y1, T, 5.0, 60.0)


def test_yield_loads():
    for r in (0.0, 0.1, 0.5, 0.9):                                                                      # edge crack: force and moment of the section in balance
        n = fa.yield_edge_crack(1.0, r * 10, 10.0) * 10                                                 # force per thickness
        b = 10 * (1 - r)
        assert n * r * 10 / 2 == pytest.approx((b ** 2 - n ** 2) / 4, abs=1e-12)
    assert fa.yield_double_edge_crack(400.0, 10.0, 100.0) == pytest.approx(320.0)
    assert fa.yield_bend_specimen(400.0, 10.0, 40.0, 20.0) * 160.0 / 4 == pytest.approx(400 * 10 * 20 ** 2 / 4)     # P S / 4 = plastic moment
    assert fa.yield_surface_crack(400.0, 0.0, 5.0, 10.0) == 400.0
    assert fa.yield_surface_crack(400.0, 5.0, 10.0, 10.0) == pytest.approx(300.0)
    assert fa.yield_surface_crack(400.0, 5.0, 10.0, 10.0, W=25.0) == pytest.approx(240.0)
    with pytest.raises(ValueError):
        fa.yield_centre_crack(400.0, 50.0, 100.0)


def test_wrong_input():
    for bad in (dict(yield_strength=400, ultimate_strength=300, E=1e5), dict(yield_strength=300, ultimate_strength=400), dict(**STEEL, version="x"),
                dict(**STEEL, curve=([0, 0.001, 0.01], [0, 200, 200])), dict(**STEEL, curve=([0, 0.001], [0, 200]))):
        with pytest.raises(ValueError):
            fa.FailureDiagram(**bad)
    d = fa.FailureDiagram(**STEEL)
    for args in ((-1, 1, 1, 1), (1, 1, 0, 1), (1, 1, 1, 0)):
        with pytest.raises(ValueError):
            d.assess(*args)
    with pytest.raises(ValueError):
        d.limit(-0.1)


def test_picture():
    plt = pytest.importorskip("matplotlib.pyplot")
    d = fa.FailureDiagram(**STEEL)
    ax = d.plot([d.assess(900, 200, 350, 1500), d.assess(2000, 200, 350, 1500)], ax=plt.figure().subplots())
    assert len(ax.lines) == 5
    plt.close("all")
