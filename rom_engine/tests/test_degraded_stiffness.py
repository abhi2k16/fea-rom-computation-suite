# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Tabulated C(d) of a periodic cell: direct UnitCell solves, homogeneous limit, derivatives."""
import numpy as np
import pytest

pytest.importorskip("fea_engine")

from fea_engine.homogenization import UnitCell, fibre_cell_mesh, orthotropic_solid
from fea_engine.material import Material
from fea_engine.mesh import rectangle_mesh
from rom_engine.degraded_stiffness import DegradedStiffnessTable

EPOXY = Material(5.0, 0.2)
CARBON = orthotropic_solid(230.0, 15.0, 15.0, 15.0, 15.0, 5.7, 0.2, 0.2, 0.3, axis="z")


def _fibre_cell(matrix=EPOXY):
    mesh, phase = fibre_cell_mesh(0.6, "hexagonal", h=0.3, radius=1.0, quadratic=False)
    cell = UnitCell(mesh, [matrix, CARBON], phase, kind="full")
    cell.solve("periodic")
    return cell


def test_matches_direct_homogenization():
    cell = _fibre_cell()
    table = DegradedStiffnessTable.from_cell(cell)
    np.testing.assert_allclose(table(0.0), cell.C_eff, atol=1e-10 * np.abs(cell.C_eff).max())
    for d in (0.3, 0.7):
        g = (1.0 - d) ** 2 * (1.0 - 1e-6) + 1e-6
        direct = _fibre_cell(Material(5.0 * g, 0.2)).C_eff
        np.testing.assert_allclose(table(d), direct, atol=2e-3 * np.abs(direct).max())


def test_full_damage_releases_the_transverse_stiffness_but_not_the_fibre():
    table = DegradedStiffnessTable.from_cell(_fibre_cell())
    E = lambda C, i: 1.0 / np.linalg.inv(C)[i, i]
    assert E(table(1.0), 0) < 1e-3 * E(table(0.0), 0)
    assert E(table(1.0), 2) > 0.95 * 0.6 * 230.0


def test_homogeneous_cell_and_derivatives():
    cell = UnitCell(rectangle_mesh(1, 1, 2, 2), EPOXY)
    cell.solve()
    table = DegradedStiffnessTable.from_cell(cell, k=1e-6)
    d = np.array([0.1, 0.5, 0.9])
    g = (1.0 - d) ** 2 * (1.0 - 1e-6) + 1e-6
    C0 = table(0.0)
    np.testing.assert_allclose(table(d), g[:, None, None] * C0, atol=1e-6 * np.abs(C0).max())
    np.testing.assert_allclose(table(d, 1), (-2 * (1 - d))[:, None, None] * C0, atol=2e-3 * np.abs(C0).max())


def test_map_and_bad_input():
    table = DegradedStiffnessTable(np.linspace(0, 1, 5), np.ones((5, 2, 2)))
    np.testing.assert_allclose(table.map(lambda C: 2 * C)(0.4), 2.0)
    with pytest.raises(ValueError):
        DegradedStiffnessTable(np.array([0.0, 0.3, 1.0]), np.ones((3, 2, 2)))
    with pytest.raises(ValueError):
        DegradedStiffnessTable.from_cell(_fibre_cell(), damaged_phases=(5,))
