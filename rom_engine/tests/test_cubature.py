# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Moment exactness, validation API, and held-out nonlinear force tests."""
from functools import partial

import numpy as np
import pytest

from rom_engine import EmpiricalCubature, cubature_weights, hyper_reduction_curve


def test_nonuniform_polynomial_moments():
    x, W = np.polynomial.legendre.leggauss(23)
    G = x[None, :] ** np.arange(6)[:, None]
    w, info = cubature_weights(G, weights=W, tol=1e-13)
    assert info["n_modes"] == 5
    assert info["n_selected"] <= 6
    assert np.all(w >= 0)
    np.testing.assert_allclose(G @ w, [2, 0, 2/3, 0, .4, 0], atol=2e-14)


def test_full_rank_and_curve():
    G = np.random.default_rng(11).normal(size=(7, 40))
    W = np.linspace(.1, 2, 40)
    curve = hyper_reduction_curve(G, G @ W, [.8, 1e-12],
                                  solver=partial(cubature_weights, weights=W))
    assert curve["n_points"][-1] == 8
    assert curve["residual"][-1] < 1e-12
    for w in curve["weights"]:
        assert w.sum() == pytest.approx(W.sum())
        assert np.all(w >= 0)


def test_partitioned_svd_matches_dense_on_low_rank_data():
    rng = np.random.default_rng(127)
    G = rng.normal(size=(103, 6)) @ rng.normal(size=(6, 35))
    W = rng.uniform(.1, 2., 35)
    for p in (3, 6):
        dense, _ = cubature_weights(G, weights=W, n_modes=p)
        blocked, info = cubature_weights(G, weights=W, n_modes=p, block_size=9)
        assert info["n_modes"] == p
        np.testing.assert_allclose(blocked, dense, atol=1e-11)
    np.testing.assert_allclose(G @ blocked, G @ W, atol=1e-11)


def test_truncation_and_constant():
    G = np.random.default_rng(8).normal(size=(8, 30))
    for options, cap in [({"n_modes": 2}, 3), ({"max_points": 2}, 2)]:
        w, info = cubature_weights(G, **options)
        assert w.sum() == pytest.approx(30)
        assert info["n_selected"] <= cap
        assert info["residual"] > 0
    w, info = cubature_weights(np.zeros((2, 5)))
    assert info["n_selected"] == 1 and w.sum() == 5


@pytest.mark.parametrize("kwargs", [{"weights": [1, 0]}, {"b": [4]}, {"max_points": 0},
                                    {"n_modes": -1}, {"tol": -1}])
def test_bad_input(kwargs):
    with pytest.raises(ValueError):
        cubature_weights([[1, 2]], **kwargs)


def test_online_point_subset():
    V = np.arange(1., 11.)[:, None]
    dofs = np.arange(10)[:, None]
    calls = []

    def force(i, u):
        calls.append(i)
        return u**3

    model = EmpiricalCubature.fit(V, V @ [[.1, .2]], dofs, force,
                                  lambda i, u: np.diag(3*u**2), linear_stiffness=[[5]])
    calls.clear()
    q = np.array([.3])
    np.testing.assert_allclose(model.reduced_force(q), q**3 * (V**4).sum() + 5*q)
    np.testing.assert_allclose(model.reduced_tangent(q), [[3*.3**2 * (V**4).sum() + 5]])
    assert len(calls) == model.n_selected == 2


def test_panel_held_out():
    pytest.importorskip("fea_engine")
    from fea_engine import Quad4Marguerre
    from fea_engine.mesh import rectangle_mesh
    from rom_engine import ECSW

    mesh = rectangle_mesh(2., 1., 6, 4)
    x, y = mesh.nodes.T
    coords = np.column_stack((x + .03*x*y, y, .02*x*(2-x)))[mesh.elements]
    D = np.diag([2., 2., .8]), np.eye(3)*.01, np.eye(2)*.1
    el = Quad4Marguerre()
    W, K, f, k = el.cubature_data(coords, D)
    dofs = (5*mesh.elements[..., None] + np.arange(5)).reshape(-1, 20)
    rng = np.random.default_rng(42)
    V = np.linalg.qr(rng.normal(size=(5*len(x), 2)))[0]
    Ve = V[dofs]
    Kr = np.einsum("eia,eij,ejb->ab", Ve, K, Ve)
    S = V @ rng.normal(size=(2, 18)) * .1
    model = EmpiricalCubature.fit_batched(V, S, dofs.repeat(4, axis=0), f, k,
                                          weights=W, linear_stiffness=Kr, tol=1e-12)
    ecsw = ECSW.fit_batched(V, S, dofs, lambda ids, u: el.internal_force_batch(coords[ids], u, D),
                            tol=1e-11)
    assert model.n_selected < len(W)
    for q in rng.normal(size=(4, 2)) * .1:
        ref = np.einsum("eia,ei->a", Ve, el.internal_force_batch(coords, Ve @ q, D))
        tangent = np.einsum("eia,eij,ejb->ab", Ve, el.tangent_stiffness_batch(coords, Ve @ q, D), Ve)
        np.testing.assert_allclose(model.reduced_force(q), ref, atol=1e-11)
        np.testing.assert_allclose(ecsw.reduced_force(q), ref, atol=1e-9)
        np.testing.assert_allclose(model.reduced_tangent(q), tangent, atol=1e-10)


def test_incremental_qr_matches_refit_with_deletions():
    from pathlib import Path
    from runpy import run_path
    from rom_engine.cubature import _integrand_modes, _select_points

    reference = run_path(str(Path(__file__).parents[1] / "examples" / "cubature_qr_benchmark.py"))["reference"]
    rng = np.random.default_rng(164)
    drops = 0
    for _ in range(10):
        G = rng.normal(size=(64, 90))
        mass = np.exp(2*rng.normal(size=90))
        mass /= mass.sum()
        J = np.vstack((_integrand_modes(G, mass, None), np.sqrt(mass)))
        diagnostics = {}
        ids, alpha, steps = _select_points(J, 1e-12, len(J), diagnostics)
        old_ids, old_alpha, old_steps = reference(J, 1e-12, len(J))
        assert ids == old_ids and steps == old_steps
        np.testing.assert_allclose(alpha, old_alpha, atol=1e-12)
        assert diagnostics["qr_orthogonality"] < 1e-12
        assert diagnostics["min_relative_pivot"] > 0
        assert np.all(alpha > 0)
        drops += steps - len(ids)
    assert drops > 0


def test_qr_with_early_stop_and_repeated_integrands():
    rng = np.random.default_rng(7)
    G = np.repeat(rng.normal(size=(12, 34)), 2, axis=1)
    w, info = cubature_weights(G, max_points=8, tol=0)
    assert info["n_selected"] == 8
    assert w.sum() == pytest.approx(G.shape[1])
    assert info["qr_orthogonality"] < 1e-12
    assert info["moment_residual"] > 0
    w, info = cubature_weights(G, tol=0)
    np.testing.assert_allclose(G @ w, G.sum(axis=1), atol=1e-11)
