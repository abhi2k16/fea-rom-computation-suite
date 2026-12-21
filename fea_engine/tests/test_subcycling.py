# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
test_subcycling.py -- mixed-time explicit integration (item 153) on a strip of Quad4 elements with a coarse part
(h = 1) and a fine part (h = 0.25); E = rho = 1 so the wave speed is 1 and the critical steps are about h.
Oracles: m = 1 equals the ordinary explicit driver; m = 4 against the all-fast run (dt / 4 everywhere); energy drift of
a free wave; cost counts.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest

from fea_engine import FESystem, Material, MultiBlockMesh
from fea_engine import nonlinear_solver as nls
from fea_engine.elements import Quad4PlaneStressTL
from fea_engine.loads import LoadPattern, TimeHistoryLoad
from fea_engine.material import D_plane_stress
from fea_engine.subcycling import solve_transient_explicit_subcycled, element_masks

XS = np.concatenate([np.arange(0.0, 10.0, 1.0), np.arange(10.0, 12.01, 0.25)])


def strip():
    nodes = np.array([[x, y] for y in (0.0, 1.0) for x in XS])
    n = len(XS)
    el = np.array([[i, i + 1, n + i + 1, n + i] for i in range(n - 1)])
    fes = FESystem(MultiBlockMesh(nodes=nodes, blocks={"q": el}, dim=2), {"q": Quad4PlaneStressTL()}, sparse=False)
    fes.fix_dofs(list(range(2 * n)), [1])                      # uniaxial
    fes.fix_dofs([0, n], [0])
    fes.assemble_mass({"q": np.eye(2)})
    fes.assemble_lumped_mass({"q": np.eye(2)})
    D = D_plane_stress(Material(E=1.0, nu=0.0))
    fast = np.flatnonzero(nodes[:, 0] >= 10.0 - 1e-9)
    return fes, {"q": D}, fast, n


def pulse(n, scale=1e-3):
    p = LoadPattern(node_ids=np.array([n - 1, 2 * n - 1]), dof_index=0)
    return TimeHistoryLoad(pattern=p, time_fn=lambda t: scale * np.sin(np.pi * t / 6.0) ** 2 if t < 6.0 else 0.0)


def test_m_equal_one_matches_the_ordinary_explicit_driver():
    fes, mat, fast, n = strip()
    load = pulse(n)
    t, U, info = solve_transient_explicit_subcycled(fes, mat, load, 20.0, 0.2, 1, fast)
    fes2, mat2, _, _ = strip()
    t2, U2 = nls.solve_transient_explicit_nonlinear(fes2, mat2, load, 20.0, 0.2)
    assert np.abs(U - U2).max() < 1e-12 * max(1.0, np.abs(U2).max())


def test_subcycled_run_matches_the_all_fast_run_and_costs_less():
    fes, mat, fast, n = strip()
    load = pulse(n)
    t, U, info = solve_transient_explicit_subcycled(fes, mat, load, 40.0, 0.8, 4, fast)
    fes2, mat2, _, _ = strip()
    t2, U2 = nls.solve_transient_explicit_nonlinear(fes2, mat2, load, 40.0, 0.2)
    ref = U2[::4]
    err = np.linalg.norm(U - ref) / np.linalg.norm(ref)
    assert err < 0.08                                           # measured 0.055 (constant interface force over the slow step)
    assert info["n_fast_elements"] == 8 + 1                     # fine elements plus the coarse element touching node x=10
    assert info["element_evaluations"] == 50 * (18 + 3 * 9)       # one full evaluation + (m-1) fast-subset evaluations per slow step
    assert info["element_evaluations"] < 0.65 * info["single_step_evaluations"]
    assert info["fast_dt"] == pytest.approx(0.2) and info["slow_dt"] == 0.8


def test_energy_drift_of_a_free_wave_is_bounded_for_m_2_and_4():
    for m, dt in ((2, 0.4), (4, 0.8)):
        fes, mat, fast, n = strip()
        K = fes.assemble_tangent_stiffness(np.zeros(fes.n_dof), mat)
        M = np.diag(fes.M_lumped)
        free = np.asarray(fes.free_dofs)
        u0 = np.zeros(fes.n_dof)
        x = np.repeat(np.tile(XS, 2), 2)[::2] if False else None
        for i, xx in enumerate(np.tile(XS, 2)):
            u0[2 * i] = np.exp(-((xx - 6.0) / 1.0) ** 2) * 1e-2
        u0[fes.fixed_dofs_array] = 0.0
        load = TimeHistoryLoad(pattern=LoadPattern(node_ids=np.array([0]), dof_index=0), time_fn=lambda t: 0.0)
        t, U, info = solve_transient_explicit_subcycled(fes, mat, load, 200.0, dt, m, fast, u0=u0)
        E = []
        for k in range(1, len(t) - 1):
            v = (U[k + 1] - U[k - 1]) / (2 * dt)
            E.append(0.5 * U[k][free] @ K[np.ix_(free, free)] @ U[k][free] + 0.5 * np.sum(M[free] * v[free] ** 2))
        E = np.array(E)
        assert np.all(np.isfinite(E))
        assert E.max() < 1.25 * E[:5].max()                      # no growth beyond the oscillation of the discrete energy


def test_validation_and_masks():
    fes, mat, fast, n = strip()
    load = pulse(n)
    with pytest.raises(ValueError):
        solve_transient_explicit_subcycled(fes, mat, load, 1.0, 0.2, 0, fast)
    with pytest.raises(ValueError):
        solve_transient_explicit_subcycled(fes, mat, load, 1.0, 0.2, 2, np.arange(0))
    masks = element_masks(fes, fast)
    assert masks["q"].sum() == 9 and masks["q"][-9:].all()
