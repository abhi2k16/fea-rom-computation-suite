# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Residual and thermal stress in the failure assessment diagram (fracture_assessment.py)."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fea_engine import D_plane_stress, FESystem, Material, crack_tip_rings, fracture_parameters, slit_rectangle_mesh, to_quadratic_mesh
from fea_engine import fracture_assessment as fa
from fea_engine.elements import Quad8PlaneStress
from fea_engine.fracture import crack_face_pressure_load
from fea_engine.mesh import Mesh

D = fa.FailureDiagram(350.0, 500.0, 207e3)
T = 3000.0


def test_shift_of_r6():
    assert fa.secondary_shift([0.0, 1.0, 4.0], 0.5) == pytest.approx([0.0, 0.093, 0.188], abs=5e-4)
    assert fa.secondary_shift(1.0, [0.0, 0.8, 0.925, 1.05, 1.2]) == pytest.approx(0.09303 * np.array([1, 1, 0.5, 0, 0]))
    with pytest.raises(ValueError):
        fa.secondary_shift(-1.0, 0.5)


def test_point_with_residual_stress():
    p, q = D.assess(900.0, 175.0, 350.0, T, K_secondary=600.0), D.assess(900.0, 175.0, 350.0, T)
    chi = 600 / 900 * 0.5
    assert p.chi == pytest.approx(chi) and p.rho == pytest.approx(0.1 * chi ** 0.714 - 0.007 * chi ** 2 + 3e-5 * chi ** 5)
    assert p.K_r == pytest.approx(0.3 + 0.2 + p.rho) and p.L_r == q.L_r and p.limit == q.limit
    assert p.load_factor < q.load_factor and p.toughness_factor < q.toughness_factor
    assert D.assess(900.0, 175.0, 350.0, T, K_secondary=-600.0) == q                                     # closing stress is not counted
    assert D.assess(450.0, 87.5, 350.0, T, K_secondary=600.0).chi == pytest.approx(chi)                  # does not depend on the load


@pytest.mark.parametrize("K, load, Ks", [(900.0, 175.0, 600.0), (900.0, 300.0, 1500.0), (200.0, 300.0, 400.0), (2500.0, 100.0, 300.0)])
def test_reserves_reach_the_curve(K, load, Ks):
    p = D.assess(K, load, 350.0, T, Ks)
    s = p.load_factor
    edge = D.assess(s * K, min(s * load, D.L_max * 350.0), 350.0, T, Ks)
    if p.mode == "collapse":
        assert edge.L_r == pytest.approx(D.L_max) and edge.K_r <= edge.limit
    else:
        assert edge.K_r == pytest.approx(edge.limit, rel=1e-7)
    for v in np.linspace(0.01, 0.999, 40):                                                                 # no earlier failure on the way
        e = D.assess(v * s * K, v * s * load, 350.0, T, Ks)
        assert e.K_r < e.limit
    assert D.assess(K, load, 350.0, T / p.toughness_factor, Ks).load_factor == pytest.approx(1.0, rel=1e-6)


def test_residual_stress_matters_less_near_collapse():
    """Same K_secondary: large loss of load for a brittle part, none for a tough one."""
    loss = [1 - D.assess(1000.0, 100.0, 350.0, t, 1000.0).load_factor / D.assess(1000.0, 100.0, 350.0, t).load_factor for t in (2000.0, 30000.0)]
    assert loss[0] > 0.4 and loss[1] == pytest.approx(0.0, abs=1e-9)


def test_range_and_limits():
    with pytest.warns(RuntimeWarning, match="above 4"):
        D.assess(50.0, 175.0, 350.0, T, 500.0)
    with pytest.warns(RuntimeWarning, match="without load"):
        p = D.assess(0.0, 0.0, 350.0, T, 500.0)
    assert p.load_factor == np.inf and p.rho == 0
    with pytest.warns(RuntimeWarning, match="without load"):
        assert D.assess(0.0, 0.0, 350.0, T, 1.1 * T).load_factor == 0.0
    p = D.assess(900.0, 175.0, 350.0, T, 1.1 * T)
    assert p.load_factor == 0.0 and not p.safe and p.toughness_factor < 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        D.assess(900.0, 175.0, 350.0, T, 600.0)


def test_crack_length_with_residual_stress():
    k, y, ks = (lambda a: fa.k_centre_crack(1.0, a, 400.0)), (lambda a: fa.yield_centre_crack(350.0, a, 400.0)), (lambda a: fa.k_from_stress(lambda x: 150 * np.exp(-(x / 20) ** 2), a))
    with_, without = D.failure_load(k, y, [5.0, 15.0], T, ks), D.failure_load(k, y, [5.0, 15.0], T)
    assert np.all(with_ < without)
    a = D.critical_crack(150.0, k, y, T, 1.0, 100.0, k_secondary=ks)
    assert D.failure_load(k, y, a, T, ks) == pytest.approx(150.0, rel=1e-8) and a < D.critical_crack(150.0, k, y, T, 1.0, 100.0)


def test_k_from_simple_stress():
    a = np.array([3.0, 8.0])
    u = np.sqrt(np.pi * a)
    assert fa.k_from_stress(lambda x: 2 + 0 * x, a) == pytest.approx(2 * u)
    assert fa.k_from_stress(lambda x: x, a) == pytest.approx(a / 2 * u)
    assert fa.k_from_stress(lambda x: x ** 2, a) == pytest.approx(a ** 2 / 2 * u)
    assert fa.k_from_stress(lambda x: 1 + 0 * x, a, "edge") == pytest.approx(1.1215 * u, rel=2e-3)
    assert fa.k_from_stress(lambda x: 1 - x / 8.0, 8.0, "edge") == pytest.approx(0.439 * u[1], rel=5e-3)
    with pytest.raises(ValueError):
        fa.k_from_stress(lambda x: x, 1.0, "corner")


def _solve(x, e, f):
    s = FESystem(Mesh(nodes=x, elements=e, dim=2), Quad8PlaneStress(), thickness=1.0, sparse=True)
    s.assemble_stiffness(D_plane_stress(Material(E=70e3, nu=0.33, rho=1.0)), thickness=1.0)
    n, m = (np.argmin(np.hypot(x[:, 0] - c, x[:, 1] - x[:, 1].min())) for c in (x[:, 0].min(), x[:, 0].max()))
    free = np.setdiff1d(np.arange(2 * len(x)), [2 * n, 2 * n + 1, 2 * m + 1])
    U = np.zeros(2 * len(x))
    U[free] = spla.spsolve(sp.csc_matrix(s.K)[free][:, free], f[free])
    return U


def test_weld_against_a_finite_element_model():
    """Long plate with shrinkage strain along a strip: K from the strain in the model and K from the stress of the plate without crack."""
    E, W, a = 70e3, 200.0, 10.0
    strain = lambda x: -150 / E * np.exp(-(x / 20) ** 2)
    x, e, tips = slit_rectangle_mesh(-W / 2, W / 2, -2 * W, 2 * W, 80, 80, (-a, a))
    x, e = to_quadratic_mesh(x, e)
    C, el, f, eps = D_plane_stress(Material(E=E, nu=0.33, rho=1.0)), Quad8PlaneStress(), np.zeros(2 * len(x)), np.zeros((len(x), 3))
    eps[:, 1] = strain(x[:, 0])
    g, w = np.polynomial.legendre.leggauss(3)
    for c in e:
        for p, wp in zip(g, w):
            for q, wq in zip(g, w):
                B, J = el.B_matrix((p, q), x[c])
                np.add.at(f, np.stack([2 * c, 2 * c + 1], 1).ravel(), B.T @ C @ (el.shape_and_derivs((p, q))[0] @ eps[c]) * J * wp * wq)
    K = fracture_parameters(x, e, _solve(x, e, f), np.array(max(tips)), E=E, nu=0.33, r_inner=5.0, r_outer=10.0, initial_strain=eps).K_I
    mean = strain(np.linspace(-W / 2, W / 2, 4001)).mean()
    assert fa.k_from_stress(lambda t: -E * (strain(t) - mean), a) == pytest.approx(K, rel=0.025)


def test_edge_crack_against_a_finite_element_model():
    """Stress that fades away from the edge, applied to the faces of an edge crack."""
    a, stress = 10.0, lambda t: 100 * np.exp(-(t / 6.0) ** 2)
    x, e, tips = slit_rectangle_mesh(0, 400, -300, 300, 80, 60, (0, a))                              # the plate must be wide: 2.7% more at 200
    x, e, _ = crack_tip_rings(x, e, tips[0], radius=6.0)
    x, e = to_quadratic_mesh(x, e)
    tip, face = np.array(tips[0]), lambda x1: stress(a + np.asarray(x1))
    U = _solve(x, e, crack_face_pressure_load(x, e, tip, face))
    K = fracture_parameters(x, e, U, tip, E=70e3, nu=0.33, r_inner=2.0, r_outer=5.0, face_pressure=face).K_I
    assert fa.k_from_stress(stress, a, "edge") == pytest.approx(K, rel=0.02)
