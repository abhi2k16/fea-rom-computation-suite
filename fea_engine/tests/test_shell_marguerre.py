# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Verification of the Marguerre shallow-shell element and its MITC4 shear."""

import numpy as np

from fea_engine import (
    D_mindlin_plate, D_plane_stress, ELEMENT_REGISTRY, FESystem, Material,
    Quad4Marguerre, Quad4MindlinPlate, Quad4PlaneStress,
)
from fea_engine.mesh import Mesh, rectangle_mesh


THICKNESS = 0.000787
MATERIAL = Material(E=204.8e9, nu=0.3, rho=7870.0)
MEMBRANE = THICKNESS * D_plane_stress(MATERIAL)
BENDING, SHEAR = D_mindlin_plate(MATERIAL, THICKNESS)
CONSTITUTIVE = MEMBRANE, BENDING, SHEAR


def test_curved_force_is_energy_gradient_and_tangent_is_consistent():
    element = Quad4Marguerre()
    coords = np.array([[0, 0, 0], [0.021, 0.001, 0.001],
                       [0.022, 0.019, 0.002], [-0.001, 0.020, 0.001]])
    scale = np.tile([1e-6, 1e-6, 2e-4, 1e-2, 1e-2], 4)
    state = np.random.default_rng(0).standard_normal(20) * scale
    force = element.internal_force(coords, state, CONSTITUTIVE)
    tangent = element.tangent_stiffness(coords, state, CONSTITUTIVE)
    force_fd = np.empty_like(force)
    tangent_fd = np.empty_like(tangent)
    for j, step in enumerate(1e-6 * scale):
        perturbation = np.zeros(20)
        perturbation[j] = step
        plus, minus = state + perturbation, state - perturbation
        force_fd[j] = (element.strain_energy(coords, plus, CONSTITUTIVE)
                       - element.strain_energy(coords, minus, CONSTITUTIVE)) / (2 * step)
        tangent_fd[:, j] = (element.internal_force(coords, plus, CONSTITUTIVE)
                            - element.internal_force(coords, minus, CONSTITUTIVE)) / (2 * step)
    assert np.max(np.abs(tangent - tangent_fd)) < 1e-7 * np.max(np.abs(tangent))
    assert np.max(np.abs(force - force_fd)) < 1e-7 * np.max(np.abs(force))
    np.testing.assert_allclose(tangent, tangent.T, atol=1e-12 * np.max(np.abs(tangent)))
    np.testing.assert_array_equal(element.internal_force(coords, np.zeros(20), CONSTITUTIVE), 0)
    translation = np.tile([3e-4, -2e-4, 5e-4, 0, 0], 4)
    np.testing.assert_allclose(
        element.internal_force(coords, state + translation, CONSTITUTIVE),
        force, atol=1e-12 * np.max(np.abs(force)),
    )


def test_flat_linear_limit_and_surface_strain():
    element = Quad4Marguerre()
    xy = 0.02 * np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    membrane_dofs = [5 * node + component for node in range(4) for component in (0, 1)]
    plate_dofs = [5 * node + component for node in range(4) for component in (2, 3, 4)]
    k = element.stiffness(xy, (MEMBRANE, BENDING, 0 * SHEAR))
    membrane_ref = Quad4PlaneStress().stiffness(xy, D_plane_stress(MATERIAL), thickness=THICKNESS)
    bending_ref = Quad4MindlinPlate().stiffness(xy, (BENDING, 0 * SHEAR))
    np.testing.assert_allclose(k[np.ix_(membrane_dofs, membrane_dofs)], membrane_ref, atol=1e-7)
    np.testing.assert_allclose(k[np.ix_(plate_dofs, plate_dofs)], bending_ref, atol=1e-12)
    np.testing.assert_array_equal(k[np.ix_(membrane_dofs, plate_dofs)], 0)
    membrane_strain, curvature = 1e-4, 0.1
    state = np.zeros(20)
    state[0::5] = membrane_strain * xy[:, 0]
    state[3::5] = curvature * xy[:, 0]
    for _, top, bottom, _ in element.surface_strain_points(xy, state, THICKNESS):
        np.testing.assert_allclose(top, [membrane_strain - THICKNESS * curvature / 2, 0, 0], atol=1e-14)
        np.testing.assert_allclose(bottom, [membrane_strain + THICKNESS * curvature / 2, 0, 0], atol=1e-14)


def test_curved_membrane_patch_and_mass_through_fesystem():
    plate = rectangle_mesh(0.03, 0.03, 3, 3)
    xy = plate.nodes
    x = xy[:, 0] / 0.03
    coords = np.column_stack((xy, 4 * THICKNESS * x * (1 - x)))
    element = ELEMENT_REGISTRY["quad4_marguerre"]()
    assert isinstance(element, Quad4Marguerre)
    system = FESystem(Mesh(coords, plate.elements, dim=3), element, thickness=THICKNESS)
    state = np.zeros(system.n_dof)
    state[0::5] = 1e-5 * x
    force = system.assemble_internal_force(state, CONSTITUTIVE).reshape(-1, 5)
    edge = np.isclose(xy, 0) | np.isclose(xy, 0.03)
    interior = ~edge.any(axis=1)
    expected = MEMBRANE[0, 0] * (1e-5 / 0.03) * (8 * THICKNESS / 0.03**2) * 0.01**2
    np.testing.assert_allclose(force[interior, :2], 0, atol=1e-8)
    np.testing.assert_allclose(force[interior, 2], expected, rtol=1e-12)
    density = MATERIAL.rho
    system.assemble_mass(np.diag([density * THICKNESS] * 3 + [density * THICKNESS**3 / 12] * 2))
    translation = np.tile([0, 0, 1, 0, 0], len(xy))
    np.testing.assert_allclose(translation @ system.M @ translation, density * THICKNESS * 0.03**2)


def test_mitc_shear_stabilizes_checkerboard_under_compression():
    element = Quad4Marguerre()
    xy = 0.02 * np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    checkerboard = np.zeros(20)
    checkerboard[2::5] = [1, -1, 1, -1]
    compressed = np.zeros(20)
    compressed[0::5] = -1e-3 * xy[:, 0]
    relaxed_tangent = element.stiffness(xy, CONSTITUTIVE)
    compressed_tangent = element.tangent_stiffness(xy, compressed, CONSTITUTIVE)
    mitc_resistance = checkerboard @ compressed_tangent @ checkerboard
    geometric_change = checkerboard @ (compressed_tangent - relaxed_tangent) @ checkerboard

    # Substitute the old one-point plate shear on the same checkerboard.
    # Its elastic resistance vanishes, so compression drives it unstable.
    old_plate = Quad4MindlinPlate().stiffness(xy, (BENDING, SHEAR))
    old_checkerboard = np.zeros(12)
    old_checkerboard[0::3] = checkerboard[2::5]
    old_resistance = old_checkerboard @ old_plate @ old_checkerboard + geometric_change
    assert geometric_change < 0
    assert old_resistance < 0 < mitc_resistance


def _curved_panel(n=6, length=0.05):
    plate = rectangle_mesh(length, length, n, n)
    xy = plate.nodes
    y = xy[:, 1] / length
    coords = np.column_stack((xy, 4 * THICKNESS * 4 * y * (1 - y)))
    return FESystem(Mesh(coords, plate.elements, dim=3), Quad4Marguerre(), thickness=THICKNESS), xy


def test_batched_kernels_match_the_element_loop():
    element = Quad4Marguerre()
    system, _ = _curved_panel()
    nodes = np.asarray(system.mesh.nodes)
    conn = np.asarray(system.mesh.elements)
    scale = np.tile([1e-6, 1e-6, 2e-4, 1e-2, 1e-2], 4)
    u = np.random.default_rng(1).standard_normal((len(conn), 20)) * scale
    f_batch = element.internal_force_batch(nodes[conn], u, CONSTITUTIVE)
    k_batch = element.tangent_stiffness_batch(nodes[conn], u, CONSTITUTIVE)
    for e in range(len(conn)):
        f = element.internal_force(nodes[conn[e]], u[e], CONSTITUTIVE)
        k = element.tangent_stiffness(nodes[conn[e]], u[e], CONSTITUTIVE)
        np.testing.assert_allclose(f_batch[e], f, atol=1e-12 * np.abs(f).max())
        np.testing.assert_allclose(k_batch[e], k, atol=1e-12 * np.abs(k).max())


def test_fesystem_batched_assembly_of_the_shallow_shell():
    system, xy = _curved_panel(n=8)
    u = np.random.default_rng(2).standard_normal(system.n_dof) * np.tile([1e-6, 1e-6, 3e-4, 1e-2, 1e-2], len(xy))
    f_loop = system.assemble_internal_force(u, CONSTITUTIVE, vectorized=False)
    f_batch = system.assemble_internal_force(u, CONSTITUTIVE, vectorized=True)
    assert set(system.last_assembly_modes.values()) == {"batched"}
    np.testing.assert_allclose(f_batch, f_loop, atol=1e-13 * np.abs(f_loop).max())
    dense = lambda K: K.toarray() if hasattr(K, "toarray") else np.asarray(K)
    k_loop = dense(system.assemble_tangent_stiffness(u, CONSTITUTIVE, vectorized=False))
    k_batch = dense(system.assemble_tangent_stiffness(u, CONSTITUTIVE, vectorized=True))
    np.testing.assert_allclose(k_batch, k_loop, atol=1e-13 * np.abs(k_loop).max())


def test_cubature_reconstructs_distorted_elements():
    el = Quad4Marguerre()
    xy = np.array([[0., 0., 0.], [1., 0., .03], [1.2, 1., .01], [0., 1., 0.]])
    coords = np.stack([xy, xy * [2, 1, 1]])
    u = np.random.default_rng(1).normal(size=(2, 20)) * .01
    weights, linear, forces, tangents = el.cubature_data(coords, CONSTITUTIVE)
    ids = np.arange(8)
    states = u.repeat(4, axis=0)
    f = (weights[:, None] * forces(ids, states)).reshape(2, 4, 20).sum(axis=1)
    k = (weights[:, None, None] * tangents(ids, states)).reshape(2, 4, 20, 20).sum(axis=1)
    for i in range(2):
        np.testing.assert_allclose(f[i] + linear[i] @ u[i], el.internal_force(coords[i], u[i], CONSTITUTIVE),
                                   rtol=1e-11, atol=1e-8)
        np.testing.assert_allclose(k[i] + linear[i], el.tangent_stiffness(coords[i], u[i], CONSTITUTIVE),
                                   rtol=1e-11, atol=1e-7)
