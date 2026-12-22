# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
import numpy as np
import pytest

from fea_engine import PhaseFieldFE
from fea_engine.phase_field_delamination import (build_delamination, lefm_reference,
                                                 run_delamination)


def test_elementwise_toughness_energy_and_validation():
    from fea_engine.fracture import slit_rectangle_mesh
    nodes, el, _ = slit_rectangle_mesh(0, 1, 0, 1, 4, 4, (0, 0.5))
    Gc = np.where(np.arange(len(el)) % 2 == 0, 1.0, 3.0)
    m = PhaseFieldFE(nodes, el, 1.0, 0.0, Gc, 0.2)
    ms = PhaseFieldFE(nodes, el, 1.0, 0.0, 1.0, 0.2)
    m.d[:] = 1.0
    ms.d[:] = 1.0
    assert 1.0 < m.fracture_energy(m.d) / ms.fracture_energy(ms.d) < 3.0
    with pytest.raises(ValueError):
        PhaseFieldFE(nodes, el, 1.0, 0.0, np.ones(3), 0.2)
    # PF-CZM accepts an element-wise Gc: uniform a1, strength ~ sqrt(Gc)
    mc = PhaseFieldFE(nodes, el, 1.0, 0.0, Gc, 0.2, model="PFCZM", ft=0.1)
    mc1 = PhaseFieldFE(nodes, el, 1.0, 0.0, Gc.min(), 0.2, model="PFCZM", ft=0.1)
    assert mc.a1 == mc1.a1


@pytest.mark.parametrize("kind,tol", [("dcb", 0.08), ("enf", 0.08)])
def test_lefm_reference_matches_beam_theory(kind, tol):
    l = lefm_reference(kind, dy_div=4)
    # FE force_c counts both arm nodes in DCB
    fc = l["force_c"] / (2.0 if kind == "dcb" else 1.0)
    assert abs(fc / l["beam_force_c"] - 1.0) < tol


def test_mmb_mode_ratio_increases_with_lower_opening_ratio():
    a = lefm_reference("mmb", dy_div=4, ratio=3.0)["mode_ratio_GII_over_G"]
    b = lefm_reference("mmb", dy_div=4, ratio=0.3)["mode_ratio_GII_over_G"]
    assert b > a


def test_dcb_phase_field_onset_near_lefm():
    rec, c, m = run_delamination("dcb", L=30.0, a0=15.0, dy_div=3, n_steps=8, n_fine=14)
    r = rec.results
    assert not r["failed"]
    assert 0.85 < r["peak_amp_over_lefm"] < 1.15
    assert 0.6 < r["peak_force_over_lefm"] < 1.1
    assert r["final_crack_length"] >= r["a0"]
    assert rec.h_over_ell <= 0.6


def test_builder_rejects_off_grid_crack():
    with pytest.raises(ValueError):
        build_delamination("quux")


def test_graded_mesh_is_smaller_and_reference_consistent():
    base = dict(L=30.0, a0=15.0, band=3, mouth_patch=3.0)
    uni = build_delamination("dcb", dy_div=8, **base)
    gr = build_delamination("dcb", dy_div=8, grade=1.4, aspect=4.0, grade_x=2.0, **base)
    assert gr[0].ne < 0.4 * uni[0].ne
    assert abs(gr[4]["a0"] - 15.0) < 1e-9            # tip stays on the grid line
    assert gr[4]["ell"] < uni[4]["ell"]
    fu = lefm_reference("dcb", dy_div=8, **base)["force_c"]
    fg = lefm_reference("dcb", dy_div=8, grade=1.4, aspect=4.0, grade_x=2.0, **base)["force_c"]
    assert abs(fg / fu - 1.0) < 0.12


def test_phase_field_precrack_is_persistent_and_has_density_length():
    kw = dict(L=30.0, a0=15.0, dy_div=6, grade=1.4, aspect=4.0, grade_x=1.8, band=3,
              ell_over_dy=5.0, split="amor", mouth_patch=3.0)
    m, fx, ld, pt, info, rec = build_delamination("dcb", precrack="phase", **kw)
    assert abs(m.gamma0 / 15.0 - 1.0) < 0.15           # crack-density length ~ crack length
    assert m.d.max() == 1.0 and "phase-field" in rec.precrack
    d0 = m.d.copy()
    pd = np.r_[fx, ld]
    info_s = m.step(pd, np.r_[np.zeros(len(fx)), 1e-4 * pt])
    assert info_s["converged"]
    assert np.all(m.d >= d0 - 1e-8)                    # the pre-crack cannot heal
    with pytest.raises(ValueError):
        build_delamination("dcb", precrack="nope")


def test_mixed_mode_driving_force_weights_shear_by_GIIc_ratio():
    kw = dict(L=30.0, a0=15.0, dy_div=3, split="amor", band=3)
    m1 = build_delamination("dcb", **kw)[0]
    m2 = build_delamination("dcb", GIIc_ratio=2.0, **kw)[0]
    shear = np.array([[0.0, 0.0, 2e-3]])
    hydro = np.array([[1e-3, 1e-3, 0.0]])
    assert np.allclose(m2.driving_force(shear), 0.5 * m1.driving_force(shear))   # pure mode II / ratio
    kap = m1.lam + 2 * m1.mu / 3                                                 # plane strain keeps a deviatoric part
    psi_I = 0.5 * kap * (2e-3) ** 2
    assert np.allclose(m2.driving_force(hydro), psi_I + (m1.driving_force(hydro) - psi_I) / 2.0)
    with pytest.raises(NotImplementedError):
        m2.step(np.array([0]), np.array([0.0]), solver="bfgs")
    with pytest.raises(ValueError):
        build_delamination("dcb", GIIc_ratio=-1.0, **kw)


def test_protect_width_raises_toughness_near_load_nodes_outside_the_interface_band():
    kw = dict(dy_div=4, aspect=1.0, ell_over_dy=1.0, patch=3.0)
    m0 = build_delamination("enf", **kw)[0]
    m1 = build_delamination("enf", protect_width=6.0, **kw)[0]
    ratio = m1.Gq[:, 0] / m0.Gq[:, 0]
    assert ratio.max() == pytest.approx(100.0) and ratio.min() == pytest.approx(1.0)
    cen = m1.nodes[m1.elems].mean(axis=1)
    assert np.all(ratio[np.abs(cen[:, 1]) < 1e-9 + 0.0] <= 100.0)


@pytest.mark.parametrize("a0", [30.0, 37.0, 40.0])
def test_enf_reference_with_contact_matches_beam_theory_on_a_graded_mesh(a0):
    kw = dict(dy_div=8, grade=1.5, aspect=5.0, grade_x=2.2, patch=0.0, a0=a0)
    l = lefm_reference("enf", **kw)
    assert l["force_c"] / l["beam_force_c"] == pytest.approx(1.0, abs=0.03)
    # without contact the lower arm carries all the shear: G is 7/3 times larger, F_c is sqrt(3/7) = 0.655 of the ENF value
    n = lefm_reference("enf", contact=False, **kw)
    assert n["force_c"] / n["beam_force_c"] == pytest.approx(np.sqrt(3 / 7), abs=0.05)


def test_slit_contact_prevents_interpenetration_and_has_a_consistent_tangent():
    kw = dict(dy_div=4, grade=1.5, aspect=4.0, grade_x=2.0, patch=0.0, a0=36.0, split="amor")
    gaps = []
    for c in (False, True):
        m, fx, ld, pt, info, _ = build_delamination("enf", contact=c, **kw)
        r = m.step(np.r_[fx, ld], np.r_[np.zeros(len(fx)), 0.1 * pt])
        assert r["converged"]
        iu, il, _k = build_delamination("enf", contact=True, **kw)[0]._contact
        gaps.append(float((m.U[il] - m.U[iu]).max()))
    assert gaps[0] > 0.03 and gaps[1] < 1e-4
    rng = np.random.default_rng(0)
    U = 1e-3 * rng.standard_normal(2 * m.nn); v = rng.standard_normal(2 * m.nn); e = 1e-9
    _, f, K = m._contact_terms(U)
    fd = (m._contact_terms(U + e * v)[1] - m._contact_terms(U - e * v)[1]) / (2 * e)
    assert np.allclose(K @ v, fd, atol=1e-4 * np.abs(fd).max())
    dE = (m._contact_terms(U + e * v)[0] - m._contact_terms(U - e * v)[0]) / (2 * e)
    assert dE == pytest.approx(f @ v, rel=1e-4)


@pytest.mark.parametrize("kind,a0,L", [("dcb", 15.0, 30.0), ("enf", 37.0, 50.0)])
def test_window_mesh_resolves_the_growth_zone_and_gives_a_mesh_independent_reference(kind, a0, L):
    kw = dict(a0=a0, L=L, window=(1.5, 4.0), ell_over_dy=5, band=1)
    m, *_, info, _r = build_delamination(kind, ell=0.5, **kw)
    x = np.unique(np.round(m.nodes[:, 0], 9))
    inside = x[(x >= a0 - 1.5 - 1e-9) & (x <= a0 + 4.0 + 1e-9)]
    assert np.allclose(np.diff(inside), 0.1) and info["ell"] == 0.5 and info["a0"] == pytest.approx(a0)
    if kind == "enf":
        assert np.any(np.abs(x - L) < 1e-9)
    f = [lefm_reference(kind, ell=e, **kw)["force_c"] for e in (0.5, 0.25)]
    assert f[1] == pytest.approx(f[0], rel=5e-3)
    with pytest.raises(ValueError):
        build_delamination(kind, window=(1.5, 4.0), a0=a0, L=L)


def test_mmb_mode_partition_adds_up_to_the_total():
    l = lefm_reference("mmb", ell=0.5, window=(1.5, 4.0), ell_over_dy=5, a0=37.0, ratio=1.0)
    assert abs(l["G_cross"]) < 0.02 * 2.8e-4 and l["GI"] > 0 and l["GII"] > 0


def test_row_bias_selects_the_lower_energy_single_row_crack():
    kw = dict(L=30.0, a0=15.0, ell=0.5, window=(1.5, 4.0), ell_over_dy=5, band=1, split="amor", irreversibility="bound")
    c = lefm_reference("dcb", **{k: v for k, v in kw.items()})["amp_c"]
    E, rows = [], []
    for bias in (0.0, 0.01):
        m, fx, ld, pt, info, _ = build_delamination("dcb", row_bias=bias, **kw)
        for a in (0.7, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4):
            r = m.step(np.r_[fx, ld], np.r_[np.zeros(len(fx)), a * c * pt], solver="monolithic", tol_res=1e-6, max_iter=200)
            assert r["converged"]
        E.append(r["energy"])
        x = m.nodes[np.argmin(abs(m.nodes[:, 0] - 15.4)), 0]
        rows.append(int(np.sum((abs(m.nodes[:, 0] - x) < 1e-9) & (m.d > 0.95))))
    assert E[1] < E[0] and rows == [3, 2]
