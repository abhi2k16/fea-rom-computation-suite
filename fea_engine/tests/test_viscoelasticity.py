# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Linear viscoelasticity: closed forms, order of accuracy, energy balance, correspondence principle for composites."""
import numpy as np
import pytest

from fea_engine.homogenization import fibre_cell_mesh, laminate_stiffness, orthotropic_solid
from fea_engine.material import Material
from fea_engine.mesh import box_mesh, rectangle_mesh
from fea_engine.viscoelasticity import MaxwellMaterial, ViscoelasticCell, ViscoelasticStructure, fit_prony

E, NU, G_FRAC, TAU = 3.5, 0.35, 0.5, 10.0
G0, K0 = E / (2 * (1 + NU)), E / (3 * (1 - 2 * NU))
CARBON = orthotropic_solid(230, 15, 12, 14, 11, 5, 0.2, 0.25, 0.3, "z")


def creep(t):
    """Uniaxial creep compliance if only the shear modulus relaxes, with one time constant."""
    Gi = G0 * (1 - G_FRAC)
    return (1 / Gi - (1 / Gi - 1 / G0) * np.exp(-np.maximum(t, 0) * Gi / (G0 * TAU))) / 3 * (np.asarray(t) >= 0) + (np.asarray(t) >= 0) / (9 * K0)


def bar(mesh, material, **kw):
    """Bar along x pulled by unit total force on its end; returns model, force vector and an end degree of freedom."""
    x, d = mesh.nodes, mesh.dim
    fixed = np.concatenate([d * np.flatnonzero(x[:, a] < 1e-9) + a for a in range(d)])
    end = np.flatnonzero(x[:, 0] > x[:, 0].max() - 1e-9)
    w = np.prod([np.where((x[end, a] < 1e-9) | (x[end, a] > x[:, a].max() - 1e-9), 0.5, 1.0) for a in range(1, d)], axis=0)
    s = ViscoelasticStructure(mesh, material, fixed, **kw)
    f = np.zeros(x.size)
    f[d * end] = w / w.sum()
    return s, f, d * end[0]


@pytest.mark.parametrize("mesh,kind", [(rectangle_mesh(2, 1, 3, 2), "plane stress"), (box_mesh(2, 1, 1, 2, 1, 1), "")])
def test_creep_and_recovery_match_the_closed_form(mesh, kind):
    s, f, i = bar(mesh, MaxwellMaterial.isotropic(E, NU, [(G_FRAC, 0, TAU)]), kind=kind)
    t = np.linspace(0, 30, 121)
    u = s.run(t, force=f)[:, i] / 2
    assert u[0] == pytest.approx(1 / E) and np.allclose(u, creep(t), rtol=5e-5)
    assert np.allclose(s.element_stress(), [1, 0, 0, 0, 0, 0], atol=1e-10)
    r = s.run(np.linspace(30, 60, 121)) [:, i] / 2                               # sudden unloading, then recovery
    assert np.allclose(r, creep(np.linspace(30, 60, 121)) - creep(np.linspace(0, 30, 121)), atol=5e-5 / E)


def test_error_falls_with_the_square_of_the_step_and_energy_is_balanced():
    m, err = MaxwellMaterial.isotropic(E, NU, [(G_FRAC, 0, TAU)]), []
    for n in (10, 20, 40):
        s, f, i = bar(rectangle_mesh(1, 1, 1, 1), m, kind="plane stress")
        u = s.run(np.linspace(0, 20, n + 1), force=f)[:, i]
        err.append(abs(u[-1] - creep(20.0)))
        work = 0.5 * u[0] + (u[-1] - u[0])                                      # sudden load, then constant load
        assert (s.history.stored() + s.history.dissipated)[0] == pytest.approx(work, rel=20 / n ** 2 * 0.02)
        assert s.history.dissipated[0] > 0
    assert err[0] / err[1] == pytest.approx(4, rel=0.1) and err[1] / err[2] == pytest.approx(4, rel=0.1)


def test_relaxation_is_exact_for_any_step_and_ramp_matches_the_integral():
    m = MaxwellMaterial(CARBON, [(0.3 * CARBON, 2.0), (np.diag([0, 0, 0, 4.0, 0, 1.0]), 30.0)])
    c = ViscoelasticCell(rectangle_mesh(1, 1, 2, 2), m)
    t = np.array([0.0, 0.7, 5.0, 90.0])
    assert np.allclose(c.relaxation(t), m.relaxation(t))
    a = c.reset().step(3.0, strain=np.ones(6) * 3.0)[1][:, 0]                       # strain rate 1 for 3 time units
    exact = 3 * m.C_inf + sum(C * tau * (1 - np.exp(-3 / tau)) for C, tau in m.branches)
    assert np.allclose(a, exact @ np.ones(6))


def test_mixed_control_reproduces_uniaxial_creep():
    c = ViscoelasticCell(rectangle_mesh(1, 1, 1, 1), MaxwellMaterial.isotropic(E, NU, [(G_FRAC, 0, TAU)]))
    t = np.linspace(0, 20, 81)
    assert np.allclose(c.creep(t)[:, 1, 1], creep(t), rtol=5e-5)
    c.reset()
    e, s = c.step(0.0, strain=[1e-2] + 5 * [np.nan])
    assert s[0, 0] == pytest.approx(E * 1e-2) and np.allclose(s[1:], 0, atol=1e-12) and e[1, 0] == pytest.approx(-NU * 1e-2)


def carson(cell, s):
    """``s`` times the Laplace transform of the relaxation computed by time stepping (exact for piecewise linear data)."""
    t = np.r_[0, np.geomspace(1e-2, 2e3, 250)]
    C, e = cell.relaxation(t), np.exp(-s * t)[:, None, None]
    h = np.diff(t)[:, None, None]
    slope = (C[1:] - C[:-1]) / h
    return C[0] * e[0] - 0 * e[0] + ((slope * (e[:-1] - e[1:])).sum(axis=0)) / s


@pytest.mark.parametrize("s", [0.02, 0.5])
def test_composites_satisfy_the_correspondence_principle(s):
    epoxy = MaxwellMaterial.isotropic(E, NU, [(0.3, 0.05, 5.0), (0.3, 0.1, 60.0)])
    r = rectangle_mesh(1, 1, 10, 1)
    layers = ViscoelasticCell(r, [epoxy, CARBON], (r.nodes[r.elements].mean(axis=1)[:, 0] < 0.3).astype(int))
    exact = laminate_stiffness([0.7, 0.3], [epoxy.carson(s), CARBON], "x")
    assert np.allclose(layers.carson(s), exact) and np.allclose(carson(layers, s), exact, atol=2e-5 * exact[0, 0])
    mesh, phase = fibre_cell_mesh(0.5, "square", h=0.45)
    ply = ViscoelasticCell(mesh, [epoxy, CARBON], phase)
    ref = ply.carson(s)
    assert (np.abs(carson(ply, s) - ref) / np.sqrt(np.outer(np.diag(ref), np.diag(ref)))).max() < 5e-5


def test_two_materials_and_prescribed_displacement():
    """Two layers in parallel, pulled at constant displacement: only the viscoelastic one relaxes."""
    mesh = rectangle_mesh(1, 1, 2, 2)
    x = mesh.nodes
    m = MaxwellMaterial.isotropic(E, 0.0, [(G_FRAC, G_FRAC, TAU)])                   # Poisson ratio 0 stays 0
    left, right = np.flatnonzero(x[:, 0] < 1e-9), np.flatnonzero(x[:, 0] > 1 - 1e-9)
    fixed = np.r_[2 * left, 2 * right, 2 * np.flatnonzero(x[:, 1] < 1e-9) + 1]
    s = ViscoelasticStructure(mesh, [m, Material(10.0, 0.0)], fixed, phase=(x[mesh.elements].mean(axis=1)[:, 1] > 0.5).astype(int), thickness=2.0)
    value = np.where(np.isin(s.fixed, 2 * right), 0.01, 0.0)
    for t in (0.0, 4.0, 25.0):
        s.step(t - s.time, displacement=value)
        F = s.reaction[2 * right].sum()
        assert F == pytest.approx(0.01 * 2 * 0.5 * (10 + E * (1 - G_FRAC + G_FRAC * np.exp(-t / TAU))))


def test_material_helpers():
    m = MaxwellMaterial.isotropic(E, NU, [(0.3, 0.0, 1.0), (0.2, 0.1, 100.0)])
    assert np.allclose(m.relaxation(0.0), m.C0) and np.allclose(m.relaxation(1e9), m.C_inf)
    assert np.allclose(m.carson(1e12), m.C0) and np.allclose(m.shifted(10.0).relaxation(50.0), m.relaxation(5.0))
    loss = m.carson(1j * 1.0).imag
    assert loss[3, 3] > 0 and loss[3, 3] == pytest.approx(G0 * (0.3 * 0.5 + 0.2 * 100 / (1 + 1e4)))
    t = np.geomspace(0.01, 1e4, 60)
    M0, terms = fit_prony(t, m.relaxation(t)[:, 3, 3])
    fit = M0 * (1 - sum(f for f, _ in terms) + sum(f * np.exp(-t / tau) for f, tau in terms))
    assert M0 == pytest.approx(G0, rel=1e-3) and np.allclose(fit, m.relaxation(t)[:, 3, 3], rtol=1e-3)
    with pytest.raises(ValueError):
        MaxwellMaterial.isotropic(E, NU, [(0.6, 0, 1.0), (0.5, 0, 2.0)])
    with pytest.raises(ValueError):
        MaxwellMaterial(CARBON, [(CARBON, -1.0)])
