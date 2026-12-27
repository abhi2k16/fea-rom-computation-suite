# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Stresses and reactions from stored products equal the recovery on the full mesh."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest
import scipy.sparse as sp

from rom_engine import StoredOutputs, von_mises_plane_stress


def test_functions_and_matrices_agree():
    r = np.random.default_rng(0); V, q = r.normal(size=(40, 5)), r.normal(size=5); A, B = r.normal(size=(2, 24, 40)); theta = lambda mu: (mu[0], mu[1] ** 2); mu = (0.7, 1.9)
    ref = 0.7 * A @ V @ q + 1.9 ** 2 * B @ V @ q
    assert np.allclose(StoredOutputs(V, [A, sp.csr_matrix(B)], theta)(mu, q), ref)
    s = StoredOutputs(V, [lambda u: (A @ u).reshape(8, 3), lambda u: (B @ u).reshape(8, 3)], theta)(mu, q)
    assert s.shape == (8, 3) and np.allclose(s.ravel(), ref)
    assert np.allclose(StoredOutputs(V, [A])(None, q), A @ V @ q)


def test_refuses_nonlinear_outputs_and_wrong_sizes():
    r = np.random.default_rng(1); V = r.normal(size=(12, 3))
    with pytest.raises(ValueError, match="not linear"):
        StoredOutputs(V, [lambda u: von_mises_plane_stress(u.reshape(4, 3))])
    with pytest.raises(ValueError, match="same shape"):
        StoredOutputs(V, [np.ones((2, 12)), np.ones((3, 12))])
    with pytest.raises(ValueError, match="one factor"):
        StoredOutputs(V, [np.ones((2, 12))], lambda mu: (1, 2))(0, np.ones(3))


def test_two_material_plate_with_package_recovery():
    fe = pytest.importorskip("fea_engine")
    from fea_engine.mesh import Mesh
    from fea_engine.recovery import stress
    n = 6; g = np.linspace(0, 1, n + 1); X = np.array([(x, y) for y in g for x in g]); i = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel(); E = np.c_[i, i + 1, i + n + 2, i + n + 1]
    s = fe.FESystem(Mesh(X, E, 2), fe.Quad4PlaneStress()); D = np.asarray(fe.D_plane_stress(fe.Material(E=1.0, nu=0.3, rho=1.0))); part = X[E].mean(axis=1)[:, 0] > 0.5
    field = lambda u, w: np.asarray(stress(s, u, D, at="elements")).reshape(len(E), 3) * w[:, None]
    r = np.random.default_rng(2); V, q, mu = r.normal(size=(s.n_dof, 4)), r.normal(size=4), (2.0, 5.0)
    out = StoredOutputs(V, [lambda u: field(u, ~part), lambda u: field(u, part)], lambda m: m)
    ref = field(V @ q, np.where(part, 5.0, 2.0)); assert np.allclose(out(mu, q), ref) and np.isclose(von_mises_plane_stress(out(mu, q)).max(), von_mises_plane_stress(ref).max())
