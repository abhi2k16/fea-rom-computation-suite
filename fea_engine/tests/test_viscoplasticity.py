# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Viscoplasticity: rate-independent limit against the J2 return maps of ``material.py``, exact solutions, tangents."""
import numpy as np
import pytest

from fea_engine.elements.base import gauss_product
from fea_engine.elements.solids import Quad8PlaneStress
from fea_engine.homogenization import UnitCell, fibre_cell_mesh, orthotropic_solid
from fea_engine.material import (Material, PlasticMaterialJ2, PlasticMaterialJ2Kinematic, j2_radial_return_3d,
                                 j2_radial_return_3d_kinematic, j2_radial_return_plane_stress)
from fea_engine.mesh import box_mesh, rectangle_mesh
from fea_engine.viscoplasticity import ViscoplasticCell, ViscoplasticMaterial, ViscoplasticStructure

NAN5 = [np.nan] * 5


def point(material):
    """One element of uniform stress."""
    return ViscoplasticCell(rectangle_mesh(1, 1, 1, 1), material)


def path(steps=4, N=25, size=2e-3):
    return np.cumsum(size * np.random.default_rng(0).standard_normal((steps, N, 6)), axis=0)


def test_without_viscosity_it_is_the_existing_plasticity_with_isotropic_hardening():
    m, ref = ViscoplasticMaterial(200, 0.3, 0.25, H=2.0), PlasticMaterialJ2(200, 0.3, 0.25, 2.0)
    state, old = m.virgin(25), [(np.zeros(6), 0.0)] * 25
    for eps in path():
        sig, T, state = m.update(eps, state, 0.0)
        r = [j2_radial_return_3d(e, *o, ref) for e, o in zip(eps, old)]
        old = [(x[2], x[3]) for x in r]
        assert np.allclose(sig, [x[0] for x in r], atol=1e-12) and np.allclose(T, [x[1] for x in r], atol=1e-10)
    assert (state[1] > 0).all()


def test_without_viscosity_it_is_the_existing_plasticity_with_back_stress():
    ref = PlasticMaterialJ2Kinematic(200, 0.3, 0.25, 2.0, C_kin=20.0, gamma_AF=100.0)
    m = ViscoplasticMaterial(200, 0.3, 0.25, H=2.0, kinematic=((20.0, 100.0 * np.sqrt(1.5)),))      # that one counts |d_eps_p|, not dp
    state, old = m.virgin(25), [(np.zeros(6), 0.0, np.zeros(6))] * 25
    for eps in path():
        sig, _, state = m.update(eps, state, 1.0)
        r = [j2_radial_return_3d_kinematic(e, *o, ref) for e, o in zip(eps, old)]
        old = [x[2:5] for x in r]
        assert np.allclose(sig, [x[0] for x in r], atol=1e-9)


@pytest.mark.parametrize("m", [ViscoplasticMaterial(200, 0.3, 0.2, H=1, Q=0.1, b=50, K=0.3, n=5, kinematic=((20.0, 100.0), (5.0, 0.0))),
                               ViscoplasticMaterial(200, 0.3, 0.2, Q=0.1, b=50, kinematic=((20.0, 100.0), (5.0, 3.0))),
                               ViscoplasticMaterial.norton(200, 0.3, 1e-3, 4.0)])
def test_consistent_tangent(m):
    old = state = m.virgin(25)
    for eps in path():
        old, (_, T, state) = state, m.update(eps, state, 0.7)
    h = 1e-8
    fd = np.stack([(m.update(eps + h * d, old, 0.7)[0] - m.update(eps - h * d, old, 0.7)[0]) / (2 * h) for d in np.eye(6)], axis=2)
    assert np.abs(fd - T).max() < 1e-6 * 200


@pytest.mark.parametrize("rate", [1e-6, 1e-3, 1.0])
def test_flow_stress_grows_with_the_strain_rate(rate):
    c = point(ViscoplasticMaterial(3.35, 0.35, 0.03, Q=0.02, b=100, K=0.1, n=5))
    _, S = c.run(np.linspace(0, 0.2 / rate, 41), strain=lambda t: np.r_[rate * t, NAN5])
    assert S[-1, 0] == pytest.approx(0.05 + 0.1 * rate ** 0.2, rel=1e-6) and np.allclose(S[:, 1:], 0, atol=1e-10)


def test_norton_relaxation_and_first_order_accuracy():
    E, A, n, err = 10.0, 0.1, 4.0, []
    for N in (40, 80, 160):
        c = point(ViscoplasticMaterial.norton(E, 0.3, A, n))
        c.step(0.0, strain=[0.1] + NAN5)
        assert c.stress[0] == pytest.approx(1.0)                              # a sudden change is elastic
        t = np.geomspace(1e-2, 30, N)
        _, S = c.run(t, strain=[0.1] + NAN5)
        err.append(np.abs(S[:, 0] - (1 + (n - 1) * A * E * t) ** (1 / (1 - n))).max())
    assert err[2] < 0.01 and err[0] / err[1] == pytest.approx(2, rel=0.15) and err[1] / err[2] == pytest.approx(2, rel=0.15)


def test_cyclic_loading_settles_on_the_known_stress_amplitude():
    """One Armstrong-Frederick back-stress: stable amplitude sigma_y + (C / gamma) tanh(gamma * plastic amplitude)."""
    E, sy, C, g, a = 200.0, 0.2, 40.0, 200.0, 0.01
    c = point(ViscoplasticMaterial(E, 0.3, sy, kinematic=((C, g),)))
    t = np.linspace(0, 4, 4 * 400 + 1)
    _, S = c.run(t, strain=lambda t: np.r_[a * (1 - 4 * abs((t + 0.75) % 1 - 0.5)), NAN5])
    top = S[-401:, 0].max()
    ap = a - top / E
    assert top == pytest.approx(sy + C / g * np.tanh(g * ap), rel=3e-3) and S[-401:, 0].min() == pytest.approx(-top, rel=3e-3)


def test_plane_stress_matches_the_existing_return_map():
    ref = PlasticMaterialJ2(200, 0.3, 0.25, 5.0)
    s = ViscoplasticStructure(rectangle_mesh(1, 1, 1, 1), ViscoplasticMaterial(200, 0.3, 0.25, H=5.0), np.arange(8), kind="plane stress")
    old, x = (np.zeros(6), 0.0, 0.0), s.nodes
    for exx, eyy, gxy in ((2e-3, 1e-3, 5e-4), (3e-3, -1e-3, 2e-3), (1e-3, -2e-3, -1e-3)):
        s.step(1.0, displacement=np.c_[exx * x[:, 0] + gxy * x[:, 1], eyy * x[:, 1]].ravel())
        r = j2_radial_return_plane_stress(np.array([exx, eyy, gxy]), *old, ref)
        old = (r[2], r[3], r[4])
        assert np.allclose(s.sig[:, [0, 1, 3]], r[0], atol=1e-8) and np.allclose(s.sig[:, 2], 0, atol=1e-9)
    assert s.p.min() > 0


def cylinder(a, b, nr, nt):
    """Quarter ring of Quad8 elements; nodal forces of a unit inner pressure and the symmetry supports."""
    r, th = a * (b / a) ** np.linspace(0, 1, 2 * nr + 1), np.linspace(0, np.pi / 2, 2 * nt + 1)
    idx, x = {}, []
    for i in range(2 * nr + 1):
        for j in range(2 * nt + 1):
            if not (i % 2 and j % 2):
                idx[i, j] = len(x)
                x.append([r[i] * np.cos(th[j]), r[i] * np.sin(th[j])])
    x = np.array(x)
    el = np.array([[idx[i + p, j + q] for p, q in ((0, 0), (2, 0), (2, 2), (0, 2), (1, 0), (2, 1), (1, 2), (0, 1))]
                   for i in range(0, 2 * nr, 2) for j in range(0, 2 * nt, 2)])
    f = np.zeros(x.size)
    for j in range(0, 2 * nt, 2):
        k = [idx[0, j + q] for q in range(3)]
        for g, w in zip((-np.sqrt(0.6), 0, np.sqrt(0.6)), (5 / 9, 8 / 9, 5 / 9)):
            t = np.array([g - 0.5, -2 * g, g + 0.5]) @ x[k]
            f[np.c_[2 * np.array(k), 2 * np.array(k) + 1]] += w * np.outer([g * (g - 1) / 2, 1 - g * g, g * (g + 1) / 2], [t[1], -t[0]])
    if f.sum() < 0:
        f = -f
    return (x, el), f, np.r_[2 * np.flatnonzero(x[:, 0] < 1e-9), 2 * np.flatnonzero(x[:, 1] < 1e-9) + 1]


def test_thick_cylinder_reaches_the_steady_creep_stresses():
    a, b, n, p = 1.0, 2.0, 5.0, 0.5
    mesh, f, fixed = cylinder(a, b, 6, 4)
    s = ViscoplasticStructure(mesh, ViscoplasticMaterial.norton(200, 0.3, 1e-2, n), fixed, quad_order=2)
    s.run(np.r_[0, np.geomspace(1e-6, 1e2, 40)], force=p * f)
    N = np.array([Quad8PlaneStress().shape_and_derivs(q)[0] for q in gauss_product(2, 2)[0]])
    x = np.einsum("qn,end->eqd", N, mesh[0][mesh[1]]).reshape(-1, 2)
    r = np.hypot(*x.T)
    c, z = x[:, 0] / r, x[:, 1] / r
    radial = s.sig[:, 0] * c * c + s.sig[:, 1] * z * z + 2 * s.sig[:, 3] * c * z
    hoop = s.sig[:, 0] + s.sig[:, 1] - radial
    D = (b / a) ** (2 / n) - 1
    assert np.allclose(radial, -p * ((b / r) ** (2 / n) - 1) / D, atol=5e-4 * p)
    assert np.allclose(hoop, p * (1 + (2 / n - 1) * (b / r) ** (2 / n)) / D, atol=5e-4 * p)
    assert np.allclose(s.sig[:, 2], 0.5 * (radial + hoop), atol=5e-4 * p)


def test_thick_cylinder_collapses_at_the_limit_pressure():
    mesh, f, fixed = cylinder(1.0, 2.0, 5, 3)
    s = ViscoplasticStructure(mesh, ViscoplasticMaterial(200, 0.3, 0.2), fixed, quad_order=2)
    limit = 2 * 0.2 / np.sqrt(3) * np.log(2.0)
    for g in (0.7, 0.95, 0.99):
        s.step(1.0, force=g * limit * f)
    assert np.linalg.norm(s.reaction[s.free]) < 1e-6 * np.linalg.norm(f) * limit
    with pytest.raises(RuntimeError, match="plastic limit"):
        s.step(1.0, force=1.02 * limit * f)


def test_unit_cells():
    fibre = orthotropic_solid(229, 18.4, 18.4, 16.6, 16.6, 7.02, 0.239, 0.239, 0.311, "z")
    epoxy = ViscoplasticMaterial(3.35, 0.35, 0.04, Q=0.04, b=60.0, K=0.06, n=8)
    mesh, phase = fibre_cell_mesh(0.5, "hexagonal", h=0.45)
    end = []
    for rate in (1e-5, 1e-1):
        c = ViscoplasticCell(mesh, [epoxy, fibre], phase)
        E, S = c.run(np.linspace(0, 0.015 / rate, 9), strain=lambda t: np.r_[rate * t, NAN5])
        S0 = np.linalg.inv(UnitCell(mesh, [Material(3.35, 0.35), fibre], phase).solve())
        assert S[1, 0] / E[1, 0] == pytest.approx(1 / S0[0, 0], rel=5e-3)
        end.append(S[-1, 0])
    assert end[1] > 1.05 * end[0]
    two, three = (ViscoplasticCell(m, epoxy).run(np.linspace(0, 30, 5), strain=lambda t: np.r_[1e-3 * t, NAN5])[1][-1, 0]
                  for m in (rectangle_mesh(1, 1, 2, 2), box_mesh(1, 1, 1, 2, 2, 2)))
    assert two == pytest.approx(three)


def test_input_checks():
    for bad in (dict(sigma_y=0.0), dict(sigma_y=-1.0), dict(sigma_y=1.0, n=0.0), dict(sigma_y=1.0, kinematic=((1.0, -1.0),))):
        with pytest.raises(ValueError):
            ViscoplasticMaterial(200, 0.3, **bad)
    with pytest.raises(ValueError):
        point(ViscoplasticMaterial(200, 0.3, 0.2)).step(-1.0)
