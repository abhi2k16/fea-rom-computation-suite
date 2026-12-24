# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
import numpy as np
import pytest

from fea_engine.phase_field_condensed import CondensedSolver
from fea_engine.phase_field_sharp_interface import build_sharp_delamination
from fea_engine.phase_field_specimens import (DelaminationSpecimen, RCurve, beam_onset, crack_length_correction, dcb_toughness,
                                              orthotropic_plane_strain)

MAT = dict(E11=122700.0, E33=10100.0, G13=5500.0, nu12=0.25, nu13=0.25, nu23=0.45, G_Ic=0.969, G_IIc=1.719, sigma_c=80.0, tau_c=100.0,
           width=25.4, arm_thickness=1.56, length=102.0, half_span=51.0)
FAST = dict(ell=0.5, window=(1.5, 3.0))


@pytest.mark.parametrize("kind,L,a0,amp,extra", [("dcb", 30.0, 15.0, [0.12, 0.2, 0.25, 0.28, 0.3], {}),
                                                 ("mmb", 50.0, 37.0, [0.5, 0.9, 1.0, 1.06], {}),
                                                 ("mmb", 50.0, 37.0, [0.5, 0.9, 1.05, 1.15], dict(G_IIc=7.9e-4, eta=2.0))])
def test_condensed_solver_matches_the_full_solver(kind, L, a0, amp, extra):
    kw = dict(L=L, a0=a0, ell=0.5, ell_over_h=5, window=(1.5, 4.0), sigma_c=0.1, **extra)
    a, fx, ld, pt, _ = build_sharp_delamination(kind, **kw)
    b = build_sharp_delamination(kind, **kw)[0]
    fast = CondensedSolver(b, fx, ld, pt)
    for q in amp:
        ra = a.step(np.r_[fx, ld], np.r_[np.zeros(len(fx)), q * pt])
        rb = fast.step(q)
        assert ra["converged"] and rb["converged"]
        assert rb["load"] == pytest.approx(ra["reaction"][ld] @ pt, rel=1e-4)
        assert rb["elastic"] == pytest.approx(ra["elastic"], rel=1e-4)
    assert (a.w > 0).any()
    assert np.abs(a.U - b.U).max() < 1e-3 * np.abs(a.U).max() and np.abs(a.phi - b.phi).max() < 1e-2


def test_isotropic_limit_of_the_orthotropic_stiffness():
    E, nu = 100.0, 0.3
    f = E / ((1 + nu) * (1 - 2 * nu))
    G = E / (2 * (1 + nu))
    assert np.allclose(orthotropic_plane_strain(E, E, G, nu, nu, nu), [[f * (1 - nu), f * nu, 0], [f * nu, f * (1 - nu), 0], [0, 0, G]])


def test_dcb_and_enf_stiffness_against_corrected_beam_theory():
    E, h, b, L = (MAT[k] for k in ("E11", "arm_thickness", "width", "half_span"))
    chi = crack_length_correction(E, MAT["E33"], MAT["G13"])
    a = 32.9
    assert DelaminationSpecimen("dcb", MAT, a, **FAST).elastic_stiffness() == pytest.approx(E * b * h ** 3 / (8 * (a + chi * h) ** 3), rel=0.05)
    a = 39.3
    C = (3 * (a + 0.42 * chi * h) ** 3 + 2 * L ** 3) / (8 * E * b * h ** 3) + 3 * L / (20 * MAT["G13"] * b * h)
    assert DelaminationSpecimen("enf", MAT, a, **FAST).elastic_stiffness() == pytest.approx(1 / C, rel=0.05)


def test_lever_energy_release_rate_by_compliance():
    c, a, d = 44.4, 34.1, 0.3
    k = [DelaminationSpecimen("mmb", MAT, a, c=c, crack=x, **FAST).elastic_stiffness() for x in (a - d, a + d)]
    P, mix = beam_onset("mmb", MAT, a, c=c, Gc=1.0)
    assert P ** 2 / (2 * MAT["width"]) * (1 / k[1] - 1 / k[0]) / (2 * d) == pytest.approx(1.0, rel=0.05)
    assert mix == pytest.approx(0.5, abs=0.05)


def test_lever_transfers_the_statically_correct_forces():
    c, L = 44.4, MAT["half_span"]
    s = DelaminationSpecimen("mmb", MAT, 34.1, c=c, **FAST)
    assert s.solver.step(0.5)["converged"]
    m = s.m
    P, b, m._b = m.load_value(), m._b, None
    f = m._residual(m.U, m.phi, False)[0]                         # nodal forces of the specimen alone
    n = np.flatnonzero(b)
    assert sorted(f[n] / P) == pytest.approx(sorted([-(1 + c / L), c / L]), rel=1e-5)
    left, right = f[s.fixed[0]], f[s.fixed[1]]
    assert left + right == pytest.approx(P, rel=1e-5)
    assert right * 2 * L == pytest.approx(P * (L + c), rel=1e-5)


def test_lever_weight_loads_the_specimen_but_is_not_part_of_the_test_load():
    c, cg, W, L = 42.2, 19.8, 200.0, MAT["half_span"]                 # exaggerated weight
    s = DelaminationSpecimen("mmb", MAT, 34.1, c=c, lever_weight=(W, cg), **FAST)
    assert s.offset > 0 and abs(s._elastic_load(s.offset)) < 1e-3
    r = s.run([0.5], stop_drop=0.0)
    m, P = s.m, r["P"][-1]
    b, dead, m._b, m._dead = m._b, m._dead, None, None
    f = m._residual(m.U, m.phi, False)[0] * s.width                   # nodal forces of the specimen alone
    n = np.flatnonzero(b)
    want = [-(P * (1 + c / L) + W * (1 + cg / L)), P * c / L + W * cg / L]
    assert sorted(f[n]) == pytest.approx(sorted(want), rel=1e-4)
    left, right = f[s.fixed[0]], f[s.fixed[1]]
    assert left + right == pytest.approx(P + W, rel=1e-4)
    # beam theory: with the weight the crack starts at a lower test load; without weight nothing changes
    light, heavy = beam_onset("mmb", MAT, 34.1, c), beam_onset("mmb", MAT, 34.1, c, lever_weight=(8.23, cg))
    assert heavy[0] < light[0] and beam_onset("mmb", MAT, 34.1, c, lever_weight=(0.0, cg))[0] == pytest.approx(light[0])


def test_mmb_without_lever_arm_is_an_enf_test():
    a = DelaminationSpecimen("mmb", MAT, 39.3, c=0.0, **FAST).elastic_stiffness()
    assert a == pytest.approx(DelaminationSpecimen("enf", MAT, 39.3, **FAST).elastic_stiffness(), rel=1e-6)


def test_tangent_solver_with_eliminated_rows_is_exact():
    import scipy.sparse as sp
    from fea_engine.phase_field_condensed import _TangentSolver
    rng, n = np.random.default_rng(0), 60
    A = rng.standard_normal((n, n))
    S, x = A @ A.T + n * np.eye(n), np.linspace(0, 30, n)
    t = _TangentSolver(S, x, 2.0)
    for rows in ([], [3, 4, 5], [4, 6], [30, 31], list(range(n))):              # none, first, within the reserve, renewed, all
        P, C = np.zeros((n, n)), np.zeros((n, 4))
        P[np.ix_(rows, rows)] = -0.3 * S[np.ix_(rows, rows)]
        C[rows, 1] = 1.0
        b = rng.standard_normal(n)
        t.set(sp.csr_matrix(P))
        assert np.allclose(t.solve(b), np.linalg.solve(S + P, b), rtol=1e-9)
        assert np.allclose(t.coupling(sp.csr_matrix(C.T), sp.csr_matrix(C)), C.T @ np.linalg.solve(S + P, C), atol=1e-12)


def test_as4_peek_enf_peak_load_regression():
    """Example ``examples/delamination_validation``: predicted 653.5 N on the default mesh, measured 733.96 N (NASA/TM-2002-211737)."""
    s = DelaminationSpecimen("enf", MAT, 39.3, window=(1.5, 5.0))
    r = s.run(np.arange(3.0, 3.95, 0.1), stop_drop=0.97)
    assert r["P"].max() == pytest.approx(653.5, rel=0.004)
    assert r["P"].argmax() < len(r["P"]) - 1


def test_rcurve_fit_and_dcb_data_reduction():
    r = RCurve(0.15, 0.3, 8.0)
    da = np.linspace(0, 35, 40)
    f = RCurve.fit(da, r(da))
    assert (f.G0, f.G1, f.length) == pytest.approx((0.15, 0.3, 8.0), rel=1e-3)
    assert r.scaled(2.0)(5.0) == pytest.approx(2 * r(5.0))
    E, h, b, shift, a = 136e3, 1.52, 20.0, 3.0, np.linspace(50, 80, 9)
    P = np.full(9, 30.0)
    G, s = dcb_toughness(P, 8 * P * (a + shift) ** 3 / (E * b * h ** 3), a, b)
    assert s == pytest.approx(shift, rel=1e-6)
    assert np.allclose(G, 12 * P ** 2 * (a + shift) ** 2 / (b ** 2 * h ** 3 * E))


def test_rising_toughness_lies_between_the_constant_limits():
    kw = dict(ell=0.5, ell_over_h=5, window=(1.5, 6.5))
    d = np.r_[2.0, np.arange(3.5, 6.6, 0.3)]
    P = {}
    for name, g in (("low", 0.5), ("high", 1.0), ("rise", RCurve(0.5, 1.0, 1.0))):
        s = DelaminationSpecimen("dcb", dict(MAT, G_Ic=g), 32.9, **kw)
        r = s.run(d, stop_drop=0.0)
        P[name] = r
    end = min(v["front"].max() for v in P.values())
    def at(v, a):
        i = int(np.argmax(v["front"] > 33.0))
        return np.interp(a, v["front"][i:], v["P"][i:])
    assert end > 35.5
    assert at(P["low"], 33.5) < at(P["rise"], 33.5) < at(P["high"], 33.5)
    assert at(P["rise"], end) > 0.9 * at(P["high"], end)
    assert P["rise"]["P"].max() < P["high"]["P"].max()
