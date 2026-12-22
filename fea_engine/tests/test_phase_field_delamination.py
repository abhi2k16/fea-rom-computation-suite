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
