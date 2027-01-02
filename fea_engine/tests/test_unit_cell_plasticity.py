# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Periodic unit cell with plasticity: hardening from a table or a function, and the macroscopic tangent (roadmap item 276)."""
import numpy as np
import pytest

from fea_engine import UnitCell, ViscoplasticCell, ViscoplasticMaterial, fibre_cell_mesh
from fea_engine.material import Material
from fea_engine.mesh import rectangle_mesh

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

TABLE = [(0.0, 0.5), (0.04, 0.7), (1.0, 2.62)]                               # Eq. 47 of Liu, Bessa & Liu (2016)
FIBRE = Material(E=500.0, nu=0.19)


def power_law(p):                                                            # Eq. 48 of the same article
    p = np.maximum(p, 1e-12)
    return 0.1 + 0.3 * p ** 0.4, 0.12 * p ** -0.6


def uniaxial(material, strain, steps=8):
    cell = ViscoplasticCell(rectangle_mesh(1, 1, 1, 1), material)
    e, s = cell.run(np.linspace(0, 1, steps + 1)[1:], strain=lambda t: [t * strain] + 5 * [np.nan])
    return cell, e, s


def plastic_cell(**kw):
    mesh, phase = fibre_cell_mesh(0.3, "square", h=0.35)
    return ViscoplasticCell(mesh, [ViscoplasticMaterial(E=100.0, nu=0.3, **kw), FIBRE], phase)


@pytest.mark.parametrize("curve", [TABLE, power_law], ids=["table", "function"])
def test_uniaxial_stress_lies_on_the_curve(curve):
    mat = ViscoplasticMaterial(E=100.0, nu=0.3, curve=curve)
    for strain in (0.02, 0.1):
        cell, e, s = uniaxial(mat, strain)
        p = cell.p.max()
        assert p > 0
        assert s[-1, 0] == pytest.approx(mat.yield_stress(p), rel=1e-8)
        assert e[-1, 0] == pytest.approx(s[-1, 0] / 100.0 + p, rel=1e-6)      # elastic plus plastic strain


def test_table_equals_linear_hardening():
    a = uniaxial(ViscoplasticMaterial(E=100.0, nu=0.3, sigma_y=0.5, H=5.0), 0.03)[2]
    b = uniaxial(ViscoplasticMaterial(E=100.0, nu=0.3, curve=[(0, 0.5), (10, 50.5)]), 0.03)[2]
    assert np.allclose(a, b, rtol=1e-8, atol=1e-10)


def test_slope_of_the_table():
    mat = ViscoplasticMaterial(E=100.0, nu=0.3, curve=TABLE)
    assert np.allclose(mat.hardening_slope(np.array([0.0, 0.02, 0.04, 0.5, 2.0])), [5, 5, 2, 2, 0])
    assert mat.yield_stress(5.0) == pytest.approx(2.62)


@pytest.mark.parametrize("bad", [[(0.1, 1), (0.2, 2)], [(0, 1), (0, 2)], [(0, 1), (1, 0.5)], [(0, 0), (1, 1)], [1, 2, 3]])
def test_wrong_tables_are_refused(bad):
    with pytest.raises(ValueError):
        ViscoplasticMaterial(E=100.0, nu=0.3, curve=bad)


def test_curve_and_sigma_y_together_are_refused():
    with pytest.raises(ValueError):
        ViscoplasticMaterial(E=100.0, nu=0.3, sigma_y=1.0, curve=TABLE)


def test_elastic_cell_agrees_with_UnitCell():
    mesh, phase = fibre_cell_mesh(0.3, "square", h=0.35)
    matrix = Material(E=100.0, nu=0.3)
    ref = UnitCell(mesh, [matrix, FIBRE], phase).solve()
    cell = plastic_cell(sigma_y=1e9)
    assert np.allclose(cell.tangent(), ref, rtol=1e-9, atol=1e-7)              # before any step
    e = np.array([1.0, -0.4, 0.2, 0.7, 0.3, -0.5]) * 1e-3
    _, s = cell.step(1.0, strain=e)
    assert np.allclose(s, ref @ e, rtol=1e-8, atol=1e-9)
    assert np.allclose(cell.tangent(), ref, rtol=1e-9, atol=1e-7)


@pytest.mark.parametrize("kw", [dict(curve=TABLE), dict(curve=power_law), dict(sigma_y=0.5, kinematic=((20.0, 10.0),))],
                         ids=["table", "function", "kinematic"])
def test_tangent_agrees_with_finite_differences(kw):
    first = np.array([0.012, -0.004, 0.0, 0.006, 0.0, 0.0])
    second = np.array([0.018, -0.005, 0.001, 0.011, 0.002, -0.001])

    def run(e):
        cell = plastic_cell(**kw)
        cell.step(1.0, strain=first, tol=1e-12)
        s = cell.step(1.0, strain=e, tol=1e-12)[1].copy()
        return cell, s
    cell, _ = run(second)
    assert cell.p.max() > 0.005
    C = cell.tangent()
    h = 1e-6
    fd = np.column_stack([(run(second + h * d)[1] - run(second - h * d)[1]) / (2 * h) for d in np.eye(6)])
    assert np.abs(C - fd).max() < 1e-4 * np.abs(C).max()
