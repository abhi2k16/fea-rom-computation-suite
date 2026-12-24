# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Stress-activated relaxation: exact steady flow, linear limit, tangent, pressure, use in structures and unit cells."""
import numpy as np
import pytest

from fea_engine.glassy_polymer import GlassyPolymerMaterial
from fea_engine.homogenization import fibre_cell_mesh
from fea_engine.material import Material
from fea_engine.mesh import box_mesh, rectangle_mesh
from fea_engine.viscoelasticity import ViscoelasticCell
from fea_engine.viscoplasticity import ViscoplasticCell, ViscoplasticStructure

NAN5 = [np.nan] * 5
EPOXY = GlassyPolymerMaterial.from_decades(3000.0, 0.38, 0.05, 0.05, 4.0)


def pull(material, component, rate, end, steps=60):
    c = ViscoplasticCell(rectangle_mesh(1, 1, 1, 1), material)
    return c.run(np.linspace(0, end / rate, steps + 1), strain=lambda t: np.where(np.arange(6) == component, rate * t, np.nan))[1][:, component]


@pytest.mark.parametrize("rate", [1e-5, 1e-3])
def test_steady_flow_is_the_exact_eyring_stress(rate):
    m, tau = GlassyPolymerMaterial(3000.0, 0.38, [(1.0, 1e8)], 2.0, 0.13), 1e8
    assert pull(m, 0, rate, 0.1)[-1] == pytest.approx(2.0 * np.arcsinh(3 * m.G * tau * rate / 2.0), rel=1e-8)
    k = np.sqrt(3) / (1 + np.sqrt(3) * 0.13)                                      # driving stress / shear stress
    assert pull(m, 3, rate, 0.1)[-1] == pytest.approx(2.0 / k * np.arcsinh(m.G * tau * rate * k / 2.0), rel=1e-8)


def test_it_is_linear_viscoelastic_at_low_stress():
    a, b = ViscoplasticCell(rectangle_mesh(1, 1, 1, 1), EPOXY), ViscoelasticCell(rectangle_mesh(1, 1, 1, 1), EPOXY.linear())
    for t in np.r_[0, np.geomspace(0.1, 1e4, 12)]:
        x = a.step(t - a.time, strain=[1e-5] + NAN5)[1][0]
        assert x == pytest.approx(b.step(t - b.time, strain=[1e-5] + NAN5)[1][0, 0], rel=1e-6)


def test_consistent_tangent_and_shift_equation():
    state, eps = EPOXY.virgin(25), np.zeros((25, 6))
    for d in 6e-3 * np.random.default_rng(0).standard_normal((5, 25, 6)):
        eps, old = eps + d, state
        sig, T, state = EPOXY.update(eps, old, 3.0)
    h = 1e-8
    fd = np.stack([(EPOXY.update(eps + h * e, old, 3.0)[0] - EPOXY.update(eps - h * e, old, 3.0)[0]) / (2 * h) for e in np.eye(6)], axis=2)
    assert np.abs(fd - T).max() < 1e-6 * EPOXY.E
    x = np.maximum(EPOXY.driving_stress(sig), 0) / EPOXY.sigma_0
    assert np.allclose(np.exp(-state[1]) * np.sinh(np.maximum(x, 1e-9)), x, rtol=1e-6) and state[1].max() > 5


def test_tension_is_weaker_than_compression_and_shear_ratio_follows_alpha():
    c = [ViscoplasticCell(rectangle_mesh(1, 1, 1, 1), EPOXY).run(np.linspace(0, 100, 61), strain=lambda t: [s * 1e-3 * t] + NAN5)[1][-1, 0] for s in (1, -1)]
    assert -c[1] > 1.3 * c[0] > 0
    sig = np.array([[1.0, 0, 0, 0, 0, 0], [0, 0, 0, 1.0, 0, 0]])
    s = EPOXY.driving_stress(sig)
    assert s[0] == pytest.approx(1.0) and s[1] == pytest.approx(np.sqrt(3) / (1 + np.sqrt(3) * 0.13))


def test_creep_speeds_up_with_stress_and_recovers():
    c = ViscoplasticCell(rectangle_mesh(1, 1, 1, 1), EPOXY)
    growth = []
    for s in (5.0, 40.0):
        c = ViscoplasticCell(rectangle_mesh(1, 1, 1, 1), EPOXY)
        c.step(0.0, stress=[s] + 5 * [0.0])
        e0 = c.strain[0]
        for t in np.geomspace(1, 1000, 25):
            c.step(t - c.time, stress=[s] + 5 * [0.0])
        growth.append(c.strain[0] / e0 - 1)
    assert growth[1] > 1.5 * growth[0] > 0
    left = [c.step(dt)[0][0] for dt in (0.0, 1e3, 1e5, 1e7)]
    assert all(a > b for a, b in zip(left, left[1:])) and left[-1] > 0


def test_structures_and_unit_cells_accept_it():
    mesh = box_mesh(2, 1, 1, 2, 1, 1)
    x = mesh.nodes
    fixed = np.concatenate([3 * np.flatnonzero(x[:, a] < 1e-9) + a for a in range(3)])
    end = 3 * np.flatnonzero(x[:, 0] > 2 - 1e-9)
    s = ViscoplasticStructure(mesh, EPOXY, np.r_[fixed, end])
    for t in (10.0, 20.0, 30.0):
        s.step(10.0, displacement=np.where(np.isin(s.fixed, end), 2e-3 * t, 0.0))
    c = ViscoplasticCell(rectangle_mesh(1, 1, 1, 1), EPOXY)
    S = c.run([10.0, 20.0, 30.0], strain=lambda t: [1e-3 * t] + NAN5)[1]
    assert s.sig[:, 0] == pytest.approx(S[-1, 0], rel=1e-7)
    cell, phase = fibre_cell_mesh(0.5, "hexagonal", h=0.5)
    ply = ViscoplasticCell(cell, [EPOXY, Material(80e3, 0.2)], phase)
    out = ply.run(np.linspace(0, 10, 6), strain=lambda t: [1e-3 * t] + NAN5)[1]
    assert (np.diff(out[:, 0]) > 0).all() and out[-1, 0] > 1.5 * c.strain[0]


def test_input_checks():
    for bad in ([(0.7, 1.0), (0.5, 2.0)], [(-0.1, 1.0)], [(0.5, 0.0)]):
        with pytest.raises(ValueError):
            GlassyPolymerMaterial(3000.0, 0.38, bad, 4.0)
