# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Phase field with one damage field per constituent: closed form, reduction to PhaseFieldFE, energy balance, bridging, plies of different direction."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest

from fea_engine import Constituent, MultiPhaseFieldFE, PhaseFieldFE, mixture_response, remaining_stiffness
from fea_engine.phase_field import run_displacement_control
from fea_engine.phase_field_anisotropic import fibre_tensor, orthotropic_stiffness


def grid(x, y):
    X, Y = np.meshgrid(x, y, indexing="ij")
    i = (np.arange(len(x) - 1)[:, None] * len(y) + np.arange(len(y) - 1)).ravel()
    return np.c_[X.ravel(), Y.ravel()], np.c_[i, i + len(y), i + len(y) + 1, i + 1]


def plate(n=20, a0=0.3, h=0.02):
    """Notched square plate and the unknowns for pulling its top edge."""
    y = np.r_[np.linspace(0, 0.4, 5)[:-1], np.linspace(0.4, 0.6, round(0.2 / h) + 1), np.linspace(0.6, 1, 5)[1:]]
    nodes, elems = grid(np.linspace(0, 1, n + 1), y)
    b, t = np.flatnonzero(nodes[:, 1] < 1e-9), np.flatnonzero(nodes[:, 1] > 1 - 1e-9)
    return nodes, elems, np.r_[2 * b, 2 * b + 1, 2 * t, 2 * t + 1], lambda u: np.r_[np.zeros(2 * len(b) + len(t)), np.full(len(t), u)], t


@pytest.mark.parametrize("model", ["AT1", "AT2"])
def test_uniform_bar_follows_the_closed_form(model):
    nodes, elems = grid(np.linspace(0, 1, 3), np.linspace(0, 1, 2))
    m = MultiPhaseFieldFE(nodes, elems, [Constituent(0.6, 0.05, 0.1, E=30e3, nu=0.0, split="none", model=model),
                                         Constituent(0.4, 0.5, 0.1, E=3e3, nu=0.0, split="none", model=model)], k=0.0)
    top, pd = np.flatnonzero(nodes[:, 1] > 0.5), np.arange(12)
    for e in np.linspace(0.001, 0.08, 15):
        pv = np.zeros(12); pv[2 * top + 1] = e
        q = m.step(pd, pv, tol_d=1e-11, tol_energy=1e-13)
        sig, d = mixture_response(e, [(0.6, 30e3, 0.05, 0.1, model), (0.4, 3e3, 0.5, 0.1, model)])
        assert q["reaction"][2 * top + 1].sum() == pytest.approx(float(sig), rel=1e-7, abs=1e-9)
        assert np.allclose(m.d, d[:, None] if d.ndim == 1 else d, atol=1e-8)


def test_equal_constituents_are_one_material():
    nodes, elems, pd, pv, t = plate()
    one = PhaseFieldFE(nodes, elems, 30e3, 0.3, 0.05, 0.04, split="he")
    two = MultiPhaseFieldFE(nodes, elems, [Constituent(0.3, 0.05, 0.04, E=30e3, nu=0.3), Constituent(0.7, 0.05, 0.04, E=30e3, nu=0.3)])
    one.initialize_crack((0, 0.5), (0.3, 0.5)); two.initialize_crack((0, 0.5), (0.3, 0.5))
    for u in (0.0005, 0.001, 0.0014):
        a, b = one.step(pd, pv(u), tol_d=1e-7, tol_energy=1e-11), two.step(pd, pv(u), tol_d=1e-7, tol_energy=1e-11, relax=1.0)
        assert a["converged"] and b["converged"]
        assert b["reaction"][2 * t + 1].sum() == pytest.approx(a["reaction"][2 * t + 1].sum(), rel=1e-5)
        assert np.allclose(two.d, one.d, atol=1e-4)
    assert two.fracture_energy()[1] / two.fracture_energy()[0] == pytest.approx(7 / 3, rel=1e-9)


def test_fibres_bridge_the_cracked_matrix_and_energy_balances():
    nodes, elems, pd, pv, t = plate()
    m = MultiPhaseFieldFE(nodes, elems, [Constituent(0.6, 0.05, 0.04, E=30e3, nu=0.3, name="matrix"), Constituent(0.4, 0.5, 0.04, E=3e3, nu=0.3, name="fibres")])
    m.initialize_crack((0, 0.5), (0.3, 0.5))
    E0, work, last, old, bridged = m.fracture_energy().sum(), 0.0, 0.0, 0.0, []
    for u in np.r_[0.0005, np.arange(0.001, 0.0061, 0.00025)]:
        q = m.step(pd, pv(u))
        assert q["converged"]
        F = q["reaction"][2 * t + 1].sum()
        work += 0.5 * (F + last) * (u - old); last, old = F, u
        bridged.append(-np.diff(m.crack_front())[0])
    assert max(bridged) > 0.5 and F > 5.0                                    # matrix broken far ahead of the fibres, still loaded
    assert q["energy"] - E0 == pytest.approx(work, rel=0.05)
    assert m.fracture_energy().sum() == pytest.approx(q["fracture"])
    assert m.elastic_energy().sum() == pytest.approx(q["elastic"])


def test_relaxation_gives_the_same_state_before_a_jump():
    nodes, elems, pd, pv, t = plate()
    d = []
    for relax in (1.0, 1.5):
        m = MultiPhaseFieldFE(nodes, elems, [Constituent(0.6, 0.05, 0.04, E=30e3, nu=0.3), Constituent(0.4, 0.5, 0.04, E=3e3, nu=0.3)])
        m.initialize_crack((0, 0.5), (0.3, 0.5)); m.step(pd, pv(0.001), relax=relax, tol_d=1e-7, tol_energy=1e-11); d.append(m.d)
    assert np.allclose(*d, atol=1e-4)


def test_an_interrupted_step_can_go_on():
    nodes, elems, pd, pv, t = plate()
    F = []
    for limit in (2000, 5):
        m = MultiPhaseFieldFE(nodes, elems, [Constituent(0.6, 0.05, 0.04, E=30e3, nu=0.3), Constituent(0.4, 0.5, 0.04, E=3e3, nu=0.3)])
        m.initialize_crack((0, 0.5), (0.3, 0.5)); q, calls = None, 0
        while q is None or not q["converged"]:
            assert q is None or np.all(m.U == 0)                             # nothing accepted before the end
            q = m.step(pd, pv(0.001), max_iter=limit, start=q); calls += 1
        F.append(q["reaction"][2 * t + 1].sum())
    assert calls > 1 and F[1] == pytest.approx(F[0], rel=1e-3)


def test_regions_give_every_ply_its_direction():
    nodes, elems = grid(np.linspace(0, 1, 5), np.linspace(0, 1, 5))
    C = [orthotropic_stiffness(40e3, 9e3, 9e3, 4e3, 0.28, 0.28, 0.4, angle=a) for a in (0, 60)]
    A = np.array([fibre_tensor(a, 3.0) for a in (0, 60)])
    region = (nodes[elems, 0].mean(axis=1) > 0.5).astype(int)
    both = MultiPhaseFieldFE(nodes, elems, [Constituent(1.0, 0.1, 0.2, C=C, A=A)], region=region)
    rng = np.random.default_rng(1); U, d = 1e-3 * rng.standard_normal(50), rng.random(25)
    f, fr, H = both.assemble_u(U, [d])[0], both.fracture_energy([d])[0], both.models[0].psi_plus(U)
    f2, fr2 = np.zeros(50), 0.0
    for r in (0, 1):                                                         # the same from two models, each with its own elements
        q = PhaseFieldFE(nodes, elems[region == r], 1.0, 0.3, 0.1, 0.2, C=C[r], A=A[r], split="he")
        f2 += q.assemble_u(U, d, want_K=False); fr2 += q.fracture_energy(d)
        assert np.allclose(H[region == r], q.psi_plus(U))
    assert np.allclose(f, f2) and fr == pytest.approx(fr2)
    K = both.assemble_u(U, [d])[1].toarray(); v = rng.standard_normal(50)    # tangent against differences
    num = (both.assemble_u(U + 1e-9 * v, [d], False) - both.assemble_u(U - 1e-9 * v, [d], False)) / 2e-9
    assert np.allclose(K @ v, num, rtol=1e-4, atol=1e-4 * np.abs(num).max())


def test_remaining_stiffness_gives_the_ply():
    C = orthotropic_stiffness(45e3, 12e3, 12e3, 5e3, 0.28, 0.28, 0.4)
    rest = remaining_stiffness(C, [(0.4, 3e3, 0.35)])
    lam, mu = 3e3 * 0.35 / (1.35 * 0.3), 3e3 / 2.7
    Cm = np.diag([2 * mu] * 3 + [mu]); Cm[:3, :3] += lam
    assert np.allclose(0.4 * Cm + 0.6 * rest, C)
    nodes, elems = grid(np.linspace(0, 1, 2), np.linspace(0, 1, 2))
    m = MultiPhaseFieldFE(nodes, elems, [Constituent(0.4, 0.1, 0.1, E=3e3, nu=0.35), Constituent(0.6, 0.1, 0.1, C=rest)], k=0.0)
    U = np.zeros(8); U[2 * np.flatnonzero(nodes[:, 1] > 0.5) + 1] = 1e-3
    assert m.elastic_energy(U, np.zeros((2, 4))).sum() == pytest.approx(0.5 * C[1, 1] * 1e-6)
    with pytest.raises(ValueError, match="positive definite"):
        remaining_stiffness(C, [(0.5, 60e3, 0.3)])


def test_runs_with_the_load_driver_and_checks_its_input():
    nodes, elems, pd, pv, t = plate()
    c = [Constituent(0.5, 0.05, 0.04, E=30e3, nu=0.3), Constituent(0.5, 0.5, 0.04, E=3e3, nu=0.3)]
    m = MultiPhaseFieldFE(nodes, elems, c)
    fixed = pd[:-len(t)]
    out = run_displacement_control(m, fixed, 2 * t + 1, np.ones(len(t)), [0.0002, 0.0004])
    assert not out["failed"] and out["force"][1] == pytest.approx(2 * out["force"][0], rel=0.05)
    assert np.isnan(m.crack_front()).all()
    with pytest.raises(ValueError, match="add up to 1"):
        MultiPhaseFieldFE(nodes, elems, c[:1])
    with pytest.raises(ValueError, match="E and nu"):
        MultiPhaseFieldFE(nodes, elems, [Constituent(1.0, 0.1, 0.1)])
    with pytest.raises(ValueError, match="one matrix for each"):
        MultiPhaseFieldFE(nodes, elems, [Constituent(1.0, 0.1, 0.1, C=[np.eye(4)])], region=np.arange(len(elems)) % 2)
    with pytest.raises(ValueError, match="relax"):
        m.step(pd, pv(0.0), relax=2.0)
