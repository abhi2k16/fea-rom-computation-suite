# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Fibre bond that opens, slides and rubs: law, tangent, limits of a perfect and of a lost bond."""
import numpy as np
import pytest

from fea_engine.bonded_cell import Bond, BondedCell, split_phases
from fea_engine.homogenization import UnitCell, fibre_cell_mesh
from fea_engine.material import Material
from fea_engine.viscoplasticity import ViscoplasticCell

EPOXY, GLASS = Material(3000.0, 0.35), Material(80e3, 0.2)


def virgin(n):
    return np.zeros(n), np.zeros((n, 2))


@pytest.mark.parametrize("direction,peak,area", [([1, 0, 0], 50, 5.0), ([0, 1, 0], 60, 6.0), ([0, 0, 1], 60, 6.0)])
def test_strength_and_toughness(direction, peak, area):
    x = np.linspace(0, 0.3, 60001)
    t = Bond(50, 60, 5, 1e5).update(x[:, None] * np.array(direction, float), virgin(len(x)), 0.0)[0] @ direction
    assert t.max() == pytest.approx(peak, rel=1e-3) and np.trapezoid(t, x) == pytest.approx(area, rel=1e-3)


def test_unloading_goes_to_the_origin_and_contact_is_not_damaged():
    b = Bond(50, 60, 5, 1e5)
    t1, _, s = b.update(np.array([[0.05, 0, 0]]), virgin(1), 0.0)
    t2 = b.update(np.array([[0.025, 0, 0]]), s, 0.0)[0]
    assert t2[0, 0] == pytest.approx(0.5 * t1[0, 0]) and t1[0, 0] < 50
    assert b.update(np.array([[-1e-3, 0, 0]]), s, 0.0)[0][0, 0] == pytest.approx(-100.0)


def test_friction_on_a_broken_closed_bond():
    b = Bond(50, 60, 5, 1e5, friction=0.4)
    broken = b.update(np.array([[1.0, 0, 0]]), virgin(1), 0.0)[2]
    pressed = b.update(np.array([[-1e-3, 0, 0]]), broken, 0.0)[2]                   # pressure 100
    t, _, s = b.update(np.array([[-1e-3, 0.03, 0.04]]), pressed, 0.0)
    assert np.hypot(*t[0, 1:]) == pytest.approx(40.0, rel=2e-3)
    back = b.update(np.array([[-1e-3, -0.03, -0.04]]), s, 0.0)[0]
    assert back[0, 1:] == pytest.approx(-t[0, 1:], rel=1e-2)


@pytest.mark.parametrize("bond", [Bond(50, 60, 5, 1e5), Bond(50, 60, 5, 1e5, friction=0.4, viscosity=0.05)])
def test_consistent_tangent(bond):
    r = np.random.default_rng(0)
    state = r.uniform(0, 150, 300) * (r.random(300) > 0.3), r.uniform(-0.02, 0.02, (300, 2))
    d = r.uniform(-1, 1, (300, 3)) * [0.03, 0.05, 0.05]
    d[::3] *= 0.01
    h, T = 1e-9, bond.update(d, state, 0.5)[1]
    fd = np.stack([(bond.update(d + h * e, state, 0.5)[0] - bond.update(d - h * e, state, 0.5)[0]) / (2 * h) for e in np.eye(3)], axis=2)
    assert np.quantile(np.abs(fd - T).max(axis=(1, 2)), 0.99) < 1e-6 * bond.K        # a kink may fall inside the difference


@pytest.mark.parametrize("packing", ["square", "hexagonal"])
def test_a_very_strong_bond_is_a_perfect_bond(packing):
    mesh, phase = fibre_cell_mesh(0.5, packing, h=1.2, radius=3.5)
    nodes, el, side, edges = split_phases(mesh, phase)
    assert len(nodes) > len(mesh.nodes) and len(edges) > 8 and set(side) == {0, 1}
    a, b = ViscoplasticCell(mesh, [EPOXY, GLASS], phase), BondedCell(mesh, [EPOXY, GLASS], phase, Bond(1e4, 1e4, 1e6, 1e8))
    for s in 10 * np.eye(6)[[0, 1, 3, 4, 5]]:
        a.step(1.0, stress=s)
        b.step(1.0, stress=s)
        assert np.allclose(a.strain, b.strain, atol=1e-4 * np.abs(a.strain).max())
    assert b.damage.max() == 0


def test_a_lost_bond_is_a_hole_in_axial_shear():
    mesh, phase = fibre_cell_mesh(0.5, "hexagonal", h=1.2, radius=3.5)
    hole, _ = fibre_cell_mesh(0.5, "hexagonal", h=1.2, radius=3.5, hole=True)
    c = BondedCell(mesh, [EPOXY, GLASS], phase, Bond(1.0, 1.0, 0.001, 1e4))
    for e in (5e-4, 2e-3, 1e-2):
        c.step(1.0, strain=[np.nan] * 4 + [e, np.nan])
    assert c.stress[4] / 1e-2 == pytest.approx(1 / np.linalg.inv(UnitCell(hole, EPOXY).solve())[4, 4], rel=1e-3)


def test_input_checks():
    for bad in ((0, 1, 1, 1e5), (50, 50, 0.001, 1e5)):
        with pytest.raises(ValueError):
            Bond(*bad)


def test_random_fibre_cell_and_thermal_cooling():
    mesh, phase = fibre_cell_mesh(0.55, "random", h=1.2, radius=3.5, n_fibres=6, seed=0)
    c = BondedCell(mesh, [EPOXY, GLASS], phase, Bond(50, 100, 5, 1e5))
    # Uniform isotropic thermal strain: zero stress everywhere, exact macroscopic strain
    e_uni = -2e-3
    c.step(1.0, stress=np.zeros(6), thermal=[e_uni, e_uni])
    assert c.strain[:3] == pytest.approx([e_uni, e_uni, e_uni], abs=1e-7)
    assert np.abs(c.stress).max() < 1e-6
    assert np.abs(c.sig).max() < 1e-5
    # Differential cooling (matrix shrinks more than fibre): zero macroscopic stress, residual matrix tension
    c2 = BondedCell(mesh, [EPOXY, GLASS], phase, Bond(50, 100, 5, 1e5))
    c2.step(1.0, stress=np.zeros(6), thermal=[-6e-3, -1e-3])
    assert np.abs(c2.stress).max() < 1e-5
    assert -6e-3 < c2.strain[0] < -1e-3
    assert c2.element_stress()[phase == 0, 0].mean() > 1.0
    assert c2.damage.max() == 0


@pytest.mark.parametrize("n,fraction", [(4, 0.5), (8, 0.61), (12, 0.61), (20, 0.4)])
def test_random_cells_are_periodic_and_keep_the_gap(n, fraction):
    from fea_engine.homogenization import _random_centres
    for seed in range(8):
        box, c = _random_centres(n, fraction, 3.5, 0.42, seed)
        d = c[:, None] - c
        d -= box * np.round(d / box)
        assert (np.linalg.norm(d, axis=2) + 99 * np.eye(n)).min() > 7.42 - 1e-6
        mesh, phase = fibre_cell_mesh(fraction, "random", h=1.4, radius=3.5, n_fibres=n, seed=seed)
        cell = BondedCell(mesh, [EPOXY, GLASS], phase, Bond(50, 100, 5, 1e5))               # fails if opposite sides do not match
        assert UnitCell(mesh, [EPOXY, GLASS], phase).fractions[1] == pytest.approx(fraction, abs=1e-9)
        assert mesh.check_angles(verbose=False) > 11                                     # smoothed; 6 before
        assert cell.bond_weight.sum() == pytest.approx(n * 7 * np.pi, rel=0.01)              # whole fibre outlines are bonded


def test_thermal_strain_of_a_bonded_layer_stack_matches_the_closed_form():
    """Two phases, no Poisson effect: stress along the fibres from equal strain and zero total force."""
    mesh, phase = fibre_cell_mesh(0.5, "hexagonal", h=1.2, radius=3.5)
    c = ViscoplasticCell(mesh, [Material(3000.0, 0.0), Material(80e3, 0.0)], phase)
    c.step(1.0, thermal=[np.array([0, 0, -6e-3, 0, 0, 0]), np.array([0, 0, 1e-4, 0, 0, 0])])
    e = 0.5 * (3000 * -6e-3 + 80e3 * 1e-4) / (0.5 * 83e3)
    assert c.strain[2] == pytest.approx(e, rel=1e-6)
    assert np.allclose(c.element_stress()[phase == 0, 2], 3000 * (e + 6e-3), rtol=1e-6)
    before = c.strain.copy()
    c.step(1.0)                                                                # thermal strain is kept if not given again
    assert np.allclose(c.strain, before)
