# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Elements that name a node twice (quadrilaterals collapsed to triangles): all assembly paths must add every contribution."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest
import scipy.sparse as sp

from fea_engine import D_plane_stress, FESystem, Material
from fea_engine.damping import FieldDamping
from fea_engine.elements import Quad4PlaneStress, Quad4PlaneStressTL, Tri3PlaneStress
from fea_engine.mesh import Mesh, fillet_in_rectangle_mesh

D = D_plane_stress(Material(E=1.0, nu=0.3, rho=1.0))


def dense(A):
    return A.toarray() if sp.issparse(A) else np.asarray(A)


def reference(mesh, matrix):
    """Assembly entry by entry."""
    A = np.zeros((2 * len(mesh.nodes),) * 2)
    for c in np.asarray(mesh.elements):
        g, k = np.stack([2 * c, 2 * c + 1], axis=1).ravel(), matrix(mesh.nodes[c])
        for i, a in enumerate(g):
            for j, b in enumerate(g):
                A[a, b] += k[i, j]
    return A


@pytest.fixture(scope="module")
def plate():
    m = fillet_in_rectangle_mesh(4.0, 2.0, (4.0, 2.0), 1.0, 6, 3, 4)
    assert sum(len(set(e)) < 4 for e in np.asarray(m.elements).tolist()) == 8          # the centre of the rounded corner
    return m


@pytest.mark.parametrize("sparse", [False, True])
def test_matrices_of_a_plate_with_a_rounded_corner(plate, sparse):
    el = Quad4PlaneStress()
    K, M = reference(plate, lambda x: el.stiffness(x, D, 1.0)), reference(plate, lambda x: el.mass(x, np.eye(2), 1.0))
    for vectorized in (False, True):
        s = FESystem(plate, el, thickness=1.0, sparse=sparse)
        s.assemble_stiffness(D, thickness=1.0, vectorized=vectorized)
        assert np.allclose(dense(s.K), K, atol=1e-12)
    s.assemble_mass(np.eye(2))
    assert np.allclose(dense(s.M), M, atol=1e-12)
    assert np.allclose(dense(FieldDamping(0.5 * np.eye(2)).assemble(s)), 0.5 * M, atol=1e-12)
    u = np.random.default_rng(0).standard_normal(len(K))
    assert np.allclose(s.assemble_internal_force(u, D), K @ u, atol=1e-10)


def test_nonlinear_tangent(plate):
    u, el = 1e-2 * np.random.default_rng(1).standard_normal(2 * len(plate.nodes)), Quad4PlaneStressTL()
    s = FESystem(plate, el, thickness=1.0)
    loop, batch = s.assemble_tangent_stiffness(u, D), s.assemble_tangent_stiffness(u, D, vectorized=True)
    assert np.allclose(dense(loop), dense(batch), atol=1e-11)
    assert np.allclose(dense(s.assemble_tangent_stiffness(u, D, sparse=True)), dense(batch), atol=1e-11)
    assert np.allclose(s.assemble_internal_force(u, D), s.assemble_internal_force(u, D, vectorized=True), atol=1e-12)


def test_a_collapsed_quadrilateral_is_a_triangle():
    nodes, tri = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]), np.array([[0, 1, 2], [0, 2, 3]])
    a = FESystem(Mesh(nodes=nodes, elements=tri, dim=2), Tri3PlaneStress(), thickness=1.0)
    b = FESystem(Mesh(nodes=nodes, elements=tri[:, [0, 1, 2, 0]], dim=2), Quad4PlaneStress(), thickness=1.0)
    for s in (a, b):
        s.assemble_stiffness(D, thickness=1.0)
    assert np.allclose(dense(a.K), dense(b.K), atol=1e-12)
