# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Reduced-order homogenization with a matrix phase field: elastic limit, homogeneous AT1/AT2, a fibre cell.

Uses a real ``fea_engine.UnitCell`` as the periodic operator source; ``rom_engine.roh_phase_field`` does not
import ``fea_engine``."""
import numpy as np
import pytest

pytest.importorskip("fea_engine")

from fea_engine.homogenization import UnitCell, fibre_cell_mesh, orthotropic_solid
from fea_engine.material import D_solid3d, Material
from fea_engine.mesh import rectangle_mesh
from fea_engine.phase_field import analytic_homogeneous_response
from rom_engine.roh_phase_field import ROHPhaseFieldCell, ReducedOrderHomogenization, split_matrix_partitions

EPOXY = Material(3.5, 0.35)
CARBON = orthotropic_solid(230.0, 15.0, 15.0, 15.0, 15.0, 5.7, 0.2, 0.2, 0.3, axis="z")
GC, ELL = 1e-4, 0.05


def _solved(mesh, phases, phase=None):
    cell = UnitCell(mesh, phases, phase)
    cell.solve()
    return cell


def _homogeneous():
    return ROHPhaseFieldCell.from_cell(_solved(rectangle_mesh(1, 1, 2, 2), EPOXY), GC, ELL, model="AT2")


def test_library_does_not_import_fea_engine():
    import rom_engine.roh_phase_field as mod
    src = open(mod.__file__, encoding="utf-8").read()
    assert "from fea_engine" not in src and "import fea_engine" not in src


def test_elastic_stiffness_matches_the_unit_cell():
    mesh, phase = fibre_cell_mesh(0.5, "square", h=0.35, quadratic=False)
    cell = _solved(mesh, [EPOXY, CARBON], phase)
    roh = ReducedOrderHomogenization(cell)
    assert roh.C_eff == pytest.approx(cell.C_eff, rel=1e-9, abs=1e-9 * np.abs(cell.C_eff).max())
    assert np.einsum("a,aij->ij", roh.c, roh.A) == pytest.approx(np.eye(6), abs=2e-8)


def test_partition_volumes_add_up_and_do_not_mix_phases():
    mesh, phase = fibre_cell_mesh(0.45, "square", h=0.3, quadratic=False)
    part = split_matrix_partitions(mesh, phase, n_matrix=4, seed=1)
    assert part.min() == 0 and len(np.unique(part[phase == 0])) == 4
    assert np.unique(part[phase == 1]).size == 1
    cell = _solved(mesh, [EPOXY, CARBON], phase)
    roh = ReducedOrderHomogenization(cell, part)
    assert roh.c.sum() == pytest.approx(1.0)
    assert roh.C_eff == pytest.approx(cell.C_eff, rel=1e-8, abs=1e-8 * np.abs(cell.C_eff).max())


@pytest.mark.parametrize("model", ["AT2", "AT1"])
def test_homogeneous_cell_follows_the_closed_form(model):
    pfm = _homogeneous()
    pfm.model = model
    Ep = D_solid3d(EPOXY)[0, 0]
    e = np.linspace(0, 0.04, 9)
    for ei in e:
        E = np.zeros(6)
        E[0] = ei
        _, sig = pfm.step(E)
        s, d = analytic_homogeneous_response(ei, Ep, GC, ELL, model)
        assert sig[0] == pytest.approx(s, rel=2e-6, abs=1e-12)
        assert pfm.damage[0] == pytest.approx(d, rel=2e-6, abs=1e-12)


def test_unloading_does_not_heal():
    pfm = _homogeneous()
    E = np.zeros(6)
    E[0] = 0.03
    pfm.step(E)
    d, sig = pfm.damage[0], pfm.stress[0]
    E[0] = 0.01
    pfm.step(E)
    assert pfm.damage[0] == pytest.approx(d)
    assert pfm.stress[0] == pytest.approx(sig * (0.01 / 0.03), rel=1e-8)


def test_small_strain_fibre_cell_is_elastic():
    mesh, phase = fibre_cell_mesh(0.5, "square", h=0.35, quadratic=False)
    pfm = ROHPhaseFieldCell.from_cell(_solved(mesh, [EPOXY, CARBON], phase), GC, ELL, model="AT1")
    E = np.zeros(6)
    E[0] = 1e-6
    _, sig = pfm.step(E)
    assert sig == pytest.approx(pfm.roh.C_eff @ E, rel=1e-6, abs=1e-12)
    assert pfm.damage.max() == pytest.approx(0.0, abs=1e-12)


def test_transverse_tension_damages_the_matrix_not_the_fibre():
    mesh, phase = fibre_cell_mesh(0.5, "square", h=0.35, quadratic=False)
    pfm = ROHPhaseFieldCell.from_cell(_solved(mesh, [EPOXY, CARBON], phase), GC, ELL, model="AT1")
    E = np.full(6, np.nan)
    E[0], E[3], E[4], E[5] = 0.04, 0.0, 0.0, 0.0
    pfm.step(E, stress=np.zeros(6))
    assert pfm.damage[pfm.damaging].min() > 0.2
    assert pfm.damage[~pfm.damaging].max() == pytest.approx(0.0)
    assert pfm.tangent[0, 0] < 0.7 * pfm.roh.C_eff[0, 0]
    assert pfm.tangent[2, 2] > 0.9 * pfm.roh.C_eff[2, 2]


def test_amor_split_does_not_damage_in_hydrostatic_compression():
    pfm = _homogeneous()
    pfm.split = "amor"
    pfm.step(np.array([-0.04, -0.04, -0.04, 0, 0, 0]))
    assert pfm.damage.max() == pytest.approx(0.0, abs=1e-12)
    pfm.step(np.array([0.04, 0, 0, 0, 0, 0]))
    assert pfm.damage[0] > 0.5


def test_tangent_matches_a_strain_increment_at_fixed_damage():
    pfm = _homogeneous()
    E = np.zeros(6)
    E[0] = 0.012
    pfm.step(E)
    K = pfm.tangent.copy()
    dE = 1e-8 * np.array([1.0, -0.3, -0.3, 0, 0, 0])
    _, _, sig, _ = pfm._at_damage(E + dE, pfm.damage)
    assert sig - pfm.stress == pytest.approx(K @ dE, rel=1e-6, abs=1e-12)


def test_fields_recover_the_macro_stress():
    mesh, phase = fibre_cell_mesh(0.4, "square", h=0.4, quadratic=False)
    pfm = ROHPhaseFieldCell.from_cell(_solved(mesh, [EPOXY, CARBON], phase), GC, ELL, model="AT2")
    E = np.zeros(6)
    E[0] = 0.02
    pfm.step(E)
    loc = pfm.fields()
    vol = pfm.roh.cell.w.sum(axis=1)
    mean = (vol[:, None] * loc["stress"]).sum(axis=0) / pfm.roh.volume
    assert mean == pytest.approx(pfm.stress, rel=1e-6, abs=1e-10)
    assert loc["damage"].shape == (len(phase),)
