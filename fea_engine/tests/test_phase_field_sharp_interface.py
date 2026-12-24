# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
import numpy as np
import pytest

from fea_engine.phase_field_sharp_interface import (SharpInterfaceFE, build_sharp_delamination, cohesive_law,
                                                    run_sharp_delamination, sharp_lefm_table)

G, ELL = 2.8e-4, 0.33


def _bar(mode, sigma_c=0.2, tau_c=0.15, nu=0.0, G_arm=2.8e-3, E=13500.0, n=5):
    """Stiff bar with one interface layer, pulled (I) or sheared (II) through the softening branch."""
    t = ELL / n
    k = 12 * n
    ys = np.r_[-t / 2 - t * np.arange(k, -1, -1), t / 2 + t * np.arange(k + 1)]
    ny = len(ys)
    X = np.array([[x, y] for y in ys for x in (0.0, t)])
    el = np.array([[2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2] for j in range(ny - 1)])
    m = SharpInterfaceFE(X, el, np.abs(X[el].mean(1)[:, 1]) < t / 4, E, nu, G, sigma_c, tau_c, ELL, G_arm)
    lat, c = (0, 1) if mode == "I" else (1, 0)
    fixed = np.r_[2 * np.arange(2 * ny) + lat, 2 * np.array([0, 1]) + c]
    top = 2 * np.array([2 * ny - 2, 2 * ny - 1]) + c
    s = sigma_c if mode == "I" else tau_c
    stiff = (m.fe.C[1, 1] if mode == "I" else m.mu) / (ys[-1] - ys[0])
    phi = np.linspace(0, 0.9999, 100001)
    dj, tt = cohesive_law(phi, s, G)
    J, T = [], []
    for q in np.r_[0.02, np.linspace(0.1, 3, 25)] * 2 * G / s:
        d = q + np.interp(q, dj, tt) / stiff
        r = m.step(np.r_[fixed, top], np.r_[np.zeros(len(fixed)), d, d])
        assert r["converged"]
        T.append(r["reaction"][top].sum() / t)
        J.append(d - T[-1] / stiff)
    return np.array(J), np.array(T), np.interp(J, dj, tt), s


def test_cohesive_law_area_is_the_toughness():
    d, t = cohesive_law(np.linspace(0, 1 - 1e-7, 2000001), 0.1, G)
    assert np.sum(0.5 * (t[1:] + t[:-1]) * np.diff(d)) == pytest.approx(G, rel=1e-3)


@pytest.mark.parametrize("mode,nu,G_arm", [("I", 0.0, 2.8e-3), ("I", 0.0, 2.8e-2), ("I", 0.3, 2.8e-3), ("II", 0.0, 2.8e-3)])
def test_bar_follows_the_cohesive_law_independently_of_the_arm_toughness(mode, nu, G_arm):
    _, T, th, s = _bar(mode, nu=nu, G_arm=G_arm)
    assert np.abs(T - th).max() < 0.01 * s


def test_tangent_of_the_interface_law():
    m, *_ = build_sharp_delamination("dcb", ell=0.5, window=(1.0, 1.0), nu=0.3, tau_c=0.07)
    rng = np.random.default_rng(1)
    n = len(m.iq)
    eps = np.abs(rng.standard_normal((n, 3))) * 5e-3
    ph = rng.uniform(0.05, 0.8, n)
    w0 = np.zeros(n)
    w, ds, src, en, D, dsp, sre, srp = m._law(eps, ph, w0)
    assert np.any(w > 0)
    h = 1e-7
    for k in range(3):
        de = np.zeros(3); de[k] = h * 5e-3
        a, b = m._law(eps + de, ph, w0, False), m._law(eps - de, ph, w0, False)
        assert np.allclose((a[1] - b[1]) / (2 * de[k]), D[:, :, k], atol=1e-4 * np.abs(D).max())
        assert np.allclose((a[2] - b[2]) / (2 * de[k]), sre[:, k], atol=1e-4 * np.abs(sre).max())
    a, b = m._law(eps, ph + h, w0, False), m._law(eps, ph - h, w0, False)
    assert np.allclose((a[1] - b[1]) / (2 * h), dsp, atol=1e-4 * np.abs(dsp).max())
    assert np.allclose((a[2] - b[2]) / (2 * h), srp, atol=1e-4 * np.abs(srp).max())


def test_reference_table_matches_beam_theory():
    from fea_engine.delamination import enf_critical_load
    t = sharp_lefm_table("enf", L=50.0, a0=37.0, ell=0.5, window=(1.5, 4.0))
    assert t["force_c"] / enf_critical_load(G, 37.0, 135.0, 1.5) == pytest.approx(1.0, abs=0.03)


def test_condensed_elastic_contact_matches_the_full_newton_solve():
    from fea_engine.phase_field import PhaseFieldFE
    from fea_engine.phase_field_condensed import solve_elastic_contact
    from fea_engine.phase_field_delamination import _bcs
    from fea_engine.phase_field_sharp_interface import _contact_on, _sharp_mesh
    nodes, el, _layer, _xs, t, faces = _sharp_mesh("enf", 50.0, 1.5, 37.0, 0.5, 5, (1.5, 4.0), 37.0)
    fe = PhaseFieldFE(nodes, el, 135.0, 0.0, G, 0.5, model="AT2", split="none", k=0.0)
    fe.use_assumed_shear()
    _contact_on(fe, faces, 37.0, 135.0, 1.5)
    fixed, load, pat, _ = _bcs("enf", nodes, 50.0, 1.5 + t / 2, 0.0, 1.0)
    pd, d = np.r_[fixed, load], np.zeros(fe.nn)
    U = np.zeros(2 * fe.nn)
    U[load] = pat
    U1, _, ok = fe._newton_u(U.copy(), d, pd, fe._free(pd), 1e-9, 100)
    U2, f2 = solve_elastic_contact(fe, pd, U[pd])
    assert ok and np.abs(U1 - U2).max() < 1e-6 * np.abs(U1).max()
    assert f2[load] @ pat == pytest.approx(fe.assemble_u(U1, d, want_K=False)[load] @ pat, rel=1e-6)


def test_dcb_load_curve_and_dissipation_match_the_interface_toughness():
    c, m, tab = run_sharp_delamination("dcb", amps=[0.5, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5], ell=0.5, sigma_c=0.1, window=(1.5, 5.0))
    assert not c["failed"]
    q = c["front"] > 15.4
    assert q.sum() >= 2
    assert np.all(np.abs(c["G_ratio"][q] - 1) < 0.12)
    d = (c["work"] - c["elastic"])[q] / G
    assert (d[-1] - d[0]) / (c["front"][q][-1] - c["front"][q][0]) == pytest.approx(1.0, abs=0.06)


def test_argument_checks():
    with pytest.raises(ValueError):
        build_sharp_delamination("dcb", p=0.9)


def test_mixed_toughness_laws():
    from fea_engine.phase_field_sharp_interface import bk_toughness, mixed_toughness
    for eta in (None, 2.0):
        assert mixed_toughness(0.0, 1.0, 3.0, eta) == pytest.approx(1.0)
        assert mixed_toughness(1.0, 1.0, 3.0, eta) == pytest.approx(3.0)
    g = mixed_toughness(0.4, 1.0, 3.0)
    assert 0.6 * g / 1.0 + 0.4 * g / 3.0 == pytest.approx(1.0)
    assert bk_toughness(0.5, 1.0, 3.0, 2.0) == pytest.approx(1.5)


@pytest.mark.parametrize("eta", [None, 2.0])
@pytest.mark.parametrize("angle", [0.0, 30.0, 60.0, 90.0])
def test_mixed_mode_bar_dissipates_the_toughness_at_its_mode_ratio(angle, eta):
    """Open and slide the interface along a straight path; work done = Gc(shear share of the work)."""
    from fea_engine.phase_field_sharp_interface import mixed_toughness
    GII, n, k = 7.9e-4, 5, 60
    t = ELL / n
    ys = np.r_[-t / 2 - t * np.arange(k, -1, -1), t / 2 + t * np.arange(k + 1)]
    ny = len(ys)
    X = np.array([[x, y] for y in ys for x in (0.0, t)])
    el = np.array([[2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2] for j in range(ny - 1)])
    m = SharpInterfaceFE(X, el, np.abs(X[el].mean(1)[:, 1]) < t / 4, 135e3, 0.0, G, 0.1, 0.1, ELL, G_IIc=GII, eta=eta)
    # rigid arms: every node is prescribed except the two (stress-free) top ones, so only the layer deforms
    low, upp = np.arange(2 * (k + 1)), np.arange(2 * (k + 1), 2 * ny - 2)
    pd = np.r_[2 * low, 2 * low + 1, 2 * upp, 2 * upp + 1]
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    W, last, share = np.zeros(2), np.zeros(4), 0.0
    for q in np.geomspace(1e-7, 0.4, 160):
        d = q * np.array([s, c])
        r = m.step(pd, np.r_[np.zeros(2 * len(low)), np.full(len(upp), d[0]), np.full(len(upp), d[1])])
        assert r["converged"]
        T = np.array([r["reaction"][2 * upp].sum(), r["reaction"][2 * upp + 1].sum()]) / t
        W += 0.5 * (T + last[:2]) * (d - last[2:])
        last = np.r_[T, d]
    share = W[0] / W.sum()
    assert W.sum() == pytest.approx(float(mixed_toughness(share, G, GII, eta)), rel=0.03)


@pytest.mark.parametrize("eta", [None, 2.0])
@pytest.mark.parametrize("angle", [0.0, 45.0, 90.0])
def test_linear_softening_breaks_completely_and_dissipates_the_toughness(angle, eta):
    """p = 1 with the condensed solver: exact linear law, zero load beyond the final opening."""
    from fea_engine.phase_field_condensed import CondensedSolver
    from fea_engine.phase_field_sharp_interface import mixed_toughness
    GII, n, k = 7.9e-4, 5, 40
    t = ELL / n
    ys = np.r_[-t / 2 - t * np.arange(k, -1, -1), t / 2 + t * np.arange(k + 1)]
    ny = len(ys)
    X = np.array([[x, y] for y in ys for x in (0.0, t)])
    el = np.array([[2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2] for j in range(ny - 1)])
    m = SharpInterfaceFE(X, el, np.abs(X[el].mean(1)[:, 1]) < t / 4, 135e3, 0.0, G, 0.1, 0.1, ELL, G_IIc=GII, eta=eta, p=1.0)
    low, upp = np.arange(2 * k), np.arange(2 * k + 4, 2 * ny)             # rigid arms, only the layer deforms
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    fixed = np.r_[2 * low, 2 * low + 1]
    solver = CondensedSolver(m, fixed, np.r_[2 * upp, 2 * upp + 1], np.r_[np.full(len(upp), s), np.full(len(upp), c)])
    W, last, q0 = 0.0, 0.0, 0.0
    for q in np.r_[np.geomspace(1e-6, 0.03, 80), 0.05]:
        r = solver.step(q)
        assert r["converged"]
        W += 0.5 * (r["load"] + last) * (q - q0) / t
        last, q0 = r["load"], q
        if angle == 0.0:
            d, T = cohesive_law(np.linspace(0, 1, 101), 0.1, G, 1.0)
            assert r["load"] / t == pytest.approx(np.interp(q, d, T, right=0.0), abs=1.5e-3)
    assert W == pytest.approx(float(mixed_toughness(m.mix.mean(), G, GII, eta)), rel=0.02)
    assert abs(last) / t < 1e-6
    with pytest.raises(ValueError):
        m.step(fixed, np.zeros(len(fixed)))
