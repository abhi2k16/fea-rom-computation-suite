# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""test_membrane_condensation.py -- exact full-order membrane condensation on a clamped curved Marguerre panel."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest
from scipy.linalg import eigh

from rom_engine.exact_step import exact_cubic_step, heldout_error
from rom_engine.membrane_condensation import ExactMembraneCondensation


@pytest.fixture(scope="module")
def panel():
    from fea_engine import D_mindlin_plate, D_plane_stress, FESystem, Material, Quad4Marguerre
    from fea_engine.mesh import Mesh, rectangle_mesh
    h, L, n = 0.000787, 0.1, 8
    mat = Material(E=204.8e9, nu=0.3, rho=7870.0)
    D = (h * D_plane_stress(mat), *D_mindlin_plate(mat, h))
    plate = rectangle_mesh(L, L, n, n)
    xy = plate.nodes
    y = xy[:, 1] / L
    system = FESystem(Mesh(np.column_stack((xy, 4 * h * 4 * y * (1 - y))), plate.elements, dim=3), Quad4Marguerre(),
                      thickness=h)
    system.assemble_mass(np.diag([mat.rho * h] * 3 + [mat.rho * h ** 3 / 12] * 2))
    edge = (np.isclose(xy, 0) | np.isclose(xy, L)).any(axis=1)
    free = np.array([5 * a + c for a in np.where(~edge)[0] for c in range(5)])

    def embed(u):
        full = np.zeros(system.n_dof)
        full[free] = u
        return full

    f_int = lambda u: system.assemble_internal_force(embed(u), D, vectorized=True)[free]
    dense = lambda A: A.toarray() if hasattr(A, "toarray") else np.asarray(A)
    K = dense(system.assemble_tangent_stiffness(np.zeros(system.n_dof), D, vectorized=True))[np.ix_(free, free)]
    M = dense(system.M)[np.ix_(free, free)]
    w2, phi = eigh(K, M)
    return dict(K=K, M=M, f_int=f_int, inplane=(free % 5) < 2, phi=phi, w2=w2, h=h)


def test_inplane_field_is_in_equilibrium_after_one_solve(panel):
    c = ExactMembraneCondensation(panel["K"], panel["M"], panel["f_int"], panel["inplane"], panel["phi"][:, :6])
    eta = panel["h"] / np.abs(c.T).max() * np.array([2.0, -1.0, 0.5, 0.8, -0.3, 0.2])
    u = c.field(eta)
    f = panel["f_int"](u)
    assert np.linalg.norm(f[c.ia]) < 1e-9 * np.linalg.norm(f[c.it])
    assert c.n_inplane_solves == 1


def test_reduced_stiffness_is_the_linearised_condensed_force(panel):
    c = ExactMembraneCondensation(panel["K"], panel["M"], panel["f_int"], panel["inplane"], panel["phi"][:, :5])
    eps = 1e-9
    J = np.column_stack([(c.force(eps * e) - c.force(-eps * e)) / (2 * eps) for e in np.eye(c.size)])
    np.testing.assert_allclose(J, c.K_red, atol=1e-6 * np.abs(c.K_red).max())


def test_condensed_force_is_exactly_cubic(panel):
    c = ExactMembraneCondensation(panel["K"], panel["M"], panel["f_int"], panel["inplane"], panel["phi"][:, :5])
    scales = panel["h"] / np.abs(c.T).max(axis=0)
    model = exact_cubic_step(c.force, c.K_red, scales)
    assert heldout_error(model, c.force, c.K_red, scales, n_states=40) < 1e-9


def test_inplane_inertia_restores_the_linear_frequencies(panel):
    k = 8
    c = ExactMembraneCondensation(panel["K"], panel["M"], panel["f_int"], panel["inplane"], panel["phi"][:, :k])
    fe = np.sqrt(panel["w2"][:k]) / (2 * np.pi)
    err_with = np.abs(c.frequencies_hz(inertia=True) / fe - 1).max()
    err_without = np.abs(c.frequencies_hz(inertia=False) / fe - 1).max()
    assert err_with < 1e-3 and err_with < 0.2 * err_without


def test_iterated_slaving_agrees_for_an_affine_inplane_force(panel):
    one = ExactMembraneCondensation(panel["K"], panel["M"], panel["f_int"], panel["inplane"], panel["phi"][:, :4])
    many = ExactMembraneCondensation(panel["K"], panel["M"], panel["f_int"], panel["inplane"], panel["phi"][:, :4], max_iter=5)
    eta = panel["h"] / np.abs(one.T).max() * np.array([1.0, -0.5, 0.3, 0.2])
    np.testing.assert_allclose(many.field(eta), one.field(eta), atol=1e-12 * np.abs(one.field(eta)).max())
