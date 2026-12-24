# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Anisotropic phase-field fracture: orthotropic stiffness, structural tensor and He-Shao split."""
import numpy as np
import pytest
from scipy.linalg import sqrtm

from fea_engine.phase_field import PhaseFieldFE
from fea_engine.phase_field_anisotropic import fibre_tensor, kink_angle, orthotropic_stiffness, surface_energy

PLY = (120.0, 10.0, 10.0, 5.0, 0.25, 0.25, 0.45)
ONE = (np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]), np.array([[0, 1, 2, 3]]))


def _grid(n, m=None, lx=1.0, ly=1.0, noise=0.0):
    m = n if m is None else m
    X, Y = np.meshgrid(np.linspace(0, lx, n + 1), np.linspace(0, ly, m + 1), indexing="ij")
    el = [[i * (m + 1) + j, (i + 1) * (m + 1) + j, (i + 1) * (m + 1) + j + 1, i * (m + 1) + j + 1] for i in range(n) for j in range(m)]
    x = np.c_[X.ravel(), Y.ravel()]
    return x + noise * np.random.default_rng(0).standard_normal(x.shape), np.array(el)


def _reference_split(C, strain):
    """The same split written with a 3x3 tensor and numerical eigenvectors."""
    v = np.array([1, 1, 1, np.sqrt(2)])
    R = np.real(sqrtm(C * np.outer(v, v)))
    y = R @ np.array([strain[0], strain[1], 0.0, strain[2] / np.sqrt(2)])
    s = y[3] / np.sqrt(2)
    w, Q = np.linalg.eigh(np.array([[y[0], s, 0], [s, y[1], 0], [0, 0, y[2]]]))
    P = (Q * np.maximum(w, 0)) @ Q.T
    p = np.array([P[0, 0], P[1, 1], P[2, 2], np.sqrt(2) * P[0, 1]])
    sig = R @ p
    return 0.5 * p @ p, np.array([sig[0], sig[1], sig[3] / np.sqrt(2)])


@pytest.mark.parametrize("angle", [0, 35, -50, 90])
def test_split_adds_up_has_exact_tangents_and_matches_a_separate_implementation(angle):
    C = orthotropic_stiffness(*PLY, angle)
    m = PhaseFieldFE(*ONE, 1, 0.3, 1e-3, 0.1, split="he", C=C)
    eps = 1e-3 * np.random.default_rng(1).standard_normal((60, 3))
    pp, pm, sp, sm, Cp, Cm = m.split_state(eps)
    assert np.allclose(sp + sm, eps @ m.C) and np.allclose(Cp + Cm, m.C)
    assert np.allclose(pp + pm, 0.5 * np.einsum("ni,ij,nj->n", eps, m.C, eps)) and (pp >= 0).all()
    assert np.allclose(np.einsum("nij,nj->ni", Cp, eps), sp)
    ref = [_reference_split(C, e) for e in eps]
    assert np.allclose(pp, [r[0] for r in ref]) and np.allclose(sp, [r[1] for r in ref])
    h = 1e-9
    fd = np.stack([(m.split_state(eps + h * e)[2] - m.split_state(eps - h * e)[2]) / (2 * h) for e in np.eye(3)], axis=2)
    assert np.abs(fd - Cp).max() < 1e-6 * PLY[0]
    same = m.split_state(np.array([[1e-3, 1e-3, 0.0], [-1e-3, -1e-3, 0.0], [0.0, 0.0, 0.0]]))
    assert all(np.isfinite(a).all() for a in same)


def test_stiffness_rotation_plane_stress_and_the_isotropic_limit():
    E, nu = 210.0, 0.3
    C = orthotropic_stiffness(E, E, E, E / (2 * (1 + nu)), nu, nu, nu, 27)
    for plane in ("strain", "stress"):
        a = PhaseFieldFE(*ONE, E, nu, 1e-3, 0.1, split="none", plane=plane)
        b = PhaseFieldFE(*ONE, 1, 0, 1e-3, 0.1, split="none", plane=plane, C=C)
        assert np.allclose(a.C, b.C)
    ply = PhaseFieldFE(*ONE, 1, 0, 1e-3, 0.1, split="he", plane="stress", C=orthotropic_stiffness(*PLY, 90))
    S = np.linalg.inv(ply.C)
    assert 1 / S[1, 1] == pytest.approx(PLY[0]) and 1 / S[0, 0] == pytest.approx(PLY[1]) and 1 / S[2, 2] == pytest.approx(PLY[3])
    # rotating material and strain together leaves the split energy unchanged
    t = np.radians(40)
    e = np.array([[1e-3, 4e-4], [4e-4, -7e-4]])
    Q = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    r = Q @ e @ Q.T
    p = [PhaseFieldFE(*ONE, 1, 0, 1e-3, 0.1, split="he", C=orthotropic_stiffness(*PLY, a)).split_state(
        np.array([[x[0, 0], x[1, 1], 2 * x[0, 1]]]))[0][0] for a, x in ((10, e), (50, r))]
    assert p[0] == pytest.approx(p[1])


@pytest.mark.parametrize("model", ["AT1", "AT2"])
def test_gradient_and_hessian_match_finite_differences(model):
    nodes, el = _grid(3, noise=0.03)
    m = PhaseFieldFE(nodes, el, 1, 0, 2.7e-3, 0.2, model=model, split="he", C=orthotropic_stiffness(*PLY, 30), A=fibre_tensor(30, 2.5))
    rng = np.random.default_rng(2)
    U, d = 0.02 * rng.standard_normal(2 * m.nn), 0.3 * rng.random(m.nn)
    Ru, Rd, Kuu, Kud, Kdd = m._assemble_full(U, d)
    du, dd, h = rng.standard_normal(len(U)), rng.standard_normal(len(d)), 1e-7
    E = (m.total_energy(U + h * du, d + h * dd) - m.total_energy(U - h * du, d - h * dd)) / (2 * h)
    assert E == pytest.approx(Ru @ du + Rd @ dd, rel=1e-6)
    p, q = m._assemble_full(U + h * du, d + h * dd, False)[:2], m._assemble_full(U - h * du, d - h * dd, False)[:2]
    fu, fd = (p[0] - q[0]) / (2 * h), (p[1] - q[1]) / (2 * h)
    assert np.allclose(fu, Kuu @ du + Kud @ dd, atol=1e-5 * abs(fu).max())
    assert np.allclose(fd, Kud.T @ du + Kdd @ dd, atol=1e-5 * abs(fd).max())
    A, b = m.damage_system(m.psi_plus(U))                                 # the staggered system is the same gradient
    m.k = 0.0
    assert np.allclose(A @ d - b, m._assemble_full(U, d, False)[1], atol=1e-9 * abs(b).max())


@pytest.mark.parametrize("angle", [0, 30, 60, 90])
def test_cost_of_a_straight_crack_depends_on_the_fibre_direction(angle):
    A, size = fibre_tensor(angle, 3.0), []
    for height in (1.0, 2.0):                                             # the difference removes the effect of the free edges
        nodes, el = _grid(100, int(50 * height), 2.0, height)
        m = PhaseFieldFE(nodes, el, 1, 0.3, 1.0, 0.1, model="AT2", split="none", A=A)
        size.append(m.initialize_crack((1.0, 0.0), (1.0, height)))         # vertical crack, normal along x
        assert m.fracture_energy(m.d) == pytest.approx(size[-1])
    assert size[1] - size[0] == pytest.approx(surface_energy(90, A), rel=0.01)


def test_surface_energy_and_kink_direction():
    A = fibre_tensor(20, 3.0)
    assert surface_energy(20, A, 2.0) == pytest.approx(2.0) and surface_energy(110, A, 2.0) == pytest.approx(6.0)
    assert kink_angle(0.0, np.eye(2)) == pytest.approx((0.0, 1.0), abs=0.02)
    assert kink_angle(0.0, fibre_tensor(0, 3.0))[0] == pytest.approx(0.0, abs=0.02)
    a = [kink_angle(0.0, fibre_tensor(40, q))[0] for q in (1.5, 3.0, 20.0)]
    assert 0 < a[0] < a[1] < a[2] < 40.0 and a[2] > 38.0
    assert kink_angle(0.0, fibre_tensor(-40, 3.0))[0] == pytest.approx(-a[1])


def test_options_are_checked_and_survive_a_remesh():
    C, A = orthotropic_stiffness(*PLY), fibre_tensor(0, 2.0)
    with pytest.raises(ValueError):
        PhaseFieldFE(*ONE, 1, 0.3, 1e-3, 0.1, split="spectral", C=C)
    with pytest.raises(ValueError):
        PhaseFieldFE(*ONE, 1, 0.3, 1e-3, 0.1, split="none", model="PFCZM", ft=1.0, C=C)
    with pytest.raises(ValueError):
        PhaseFieldFE(*ONE, 1, 0.3, 1e-3, 0.1, split="none", A=np.diag([1.0, -1.0]))
    with pytest.raises(ValueError):
        PhaseFieldFE(*ONE, 1, 0.3, 1e-3, 0.1, split="none", C=-C)
    with pytest.raises(ValueError):
        orthotropic_stiffness(10, 10, 10, 5, 0.9, 0.9, 0.9)
    m = PhaseFieldFE(*ONE, 1, 0.3, 1e-3, 0.1, split="he", C=C, A=A).rebuilt(*ONE)
    assert np.allclose(m.A, A) and np.allclose(m.C, C[np.ix_([0, 1, 3], [0, 1, 3])])
