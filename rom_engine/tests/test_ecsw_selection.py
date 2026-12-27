# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""ECSW point-selection options (roadmap items 219 and 157)."""
import numpy as np
import pytest

from rom_engine import ECSW
from rom_engine.hyper_reduction import ecsw_weights


def _problem(rows=60, n=300, seed=0):
    rng = np.random.default_rng(seed)
    G = np.abs(rng.standard_normal((rows, n))) * rng.uniform(.5, 2, (1, n)) - .3 * rng.standard_normal((rows, n))
    return G, G.sum(1)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("method", ["lh", "greedy", "qr"])
def test_methods_meet_tolerance_with_nonnegative_weights(method, seed):
    G, b = _problem(seed=seed)
    w, info = ecsw_weights(G, b, tol=1e-3, method=method)
    assert w.min() >= 0 and info["residual"] <= 1e-3 * 1.0001
    assert np.linalg.norm(G @ w - b) / np.linalg.norm(b) == pytest.approx(info["residual"])
    assert info["n_selected"] == np.count_nonzero(w) and info["method"] == method and info["seconds"] >= 0


def test_default_is_unchanged_reference():
    G, b = _problem()
    w1, i1 = ecsw_weights(G, b, tol=1e-3)
    w2, i2 = ecsw_weights(G, b, tol=1e-3, method="lh")
    assert np.array_equal(w1, w2) and i1["iterations"] == i2["iterations"]


@pytest.mark.parametrize("method", ["qr", "greedy"])
def test_support_not_larger_than_reference_on_these_problems(method):
    for seed in range(3):
        G, b = _problem(200, 1000, seed)
        n_ref = ecsw_weights(G, b, tol=1e-3)[1]["n_selected"]
        n = ecsw_weights(G, b, tol=1e-3, method=method)[1]["n_selected"]
        assert n <= n_ref


@pytest.mark.parametrize("method", ["lh", "greedy"])
def test_warm_start_reaches_tolerance_and_same_weights_from_converged_start(method):
    G, b = _problem()
    w, _ = ecsw_weights(G, b, tol=1e-4, method=method)
    w2, i2 = ecsw_weights(G, b, tol=1e-4, method=method, w0=w)
    assert i2["iterations"] == 0
    np.testing.assert_allclose(w2, w, atol=1e-8 * w.max())
    # a warm start from a looser fit still ends below the tolerance
    w3, _ = ecsw_weights(G, b, tol=1e-2, method=method)
    w4, i4 = ecsw_weights(G, b, tol=1e-4, method=method, w0=w3)
    assert i4["residual"] <= 1e-4 * 1.0001 and w4.min() >= 0


def test_iteration_limit_and_cap():
    G, b = _problem()
    _, info = ecsw_weights(G, b, tol=1e-9, max_iterations=5)
    assert info["iterations"] == 5 and info["n_selected"] <= 5
    for m in ("lh", "greedy", "qr"):
        assert ecsw_weights(G, b, tol=1e-9, max_elements=7, method=m)[1]["n_selected"] <= 7


def test_snapshot_stride_fits_subset_but_reports_full_residual():
    r, snaps = 4, 30
    G, b = _problem(r * snaps, 200)
    w, info = ecsw_weights(G, b, tol=1e-3, snapshot_stride=3, block=r)
    assert info["residual"] == pytest.approx(np.linalg.norm(G @ w - b) / np.linalg.norm(b))
    with pytest.raises(ValueError):
        ecsw_weights(G, b, snapshot_stride=3)
    with pytest.raises(ValueError):
        ecsw_weights(G, b, snapshot_stride=3, block=7)


def test_bad_arguments_and_qr_dependent_columns_fall_back():
    G, b = _problem()
    with pytest.raises(ValueError):
        ecsw_weights(G, b, method="nope")
    with pytest.raises(ValueError):
        ecsw_weights(G, b, method="qr", w0=np.ones(G.shape[1]))
    Gd = np.hstack((G[:, :30], G[:, :30]))          # exactly repeated columns
    w, info = ecsw_weights(Gd, Gd.sum(1), tol=1e-6, method="qr")
    assert w.min() >= 0 and info["residual"] <= 1e-6 * 1.001


def test_panel_support_and_forces_by_method():
    pytest.importorskip("fea_engine")
    from fea_engine import Quad4Marguerre
    from fea_engine.mesh import rectangle_mesh

    mesh = rectangle_mesh(2., 1., 6, 4)
    x, y = mesh.nodes.T
    coords = np.column_stack((x + .03 * x * y, y, .02 * x * (2 - x)))[mesh.elements]
    D = np.diag([2., 2., .8]), np.eye(3) * .01, np.eye(2) * .1
    el = Quad4Marguerre()
    dofs = (5 * mesh.elements[..., None] + np.arange(5)).reshape(-1, 20)
    rng = np.random.default_rng(42)
    V = np.linalg.qr(rng.normal(size=(5 * len(x), 2)))[0]
    S = V @ rng.normal(size=(2, 18)) * .1
    fb = lambda ids, u: el.internal_force_batch(coords[ids], u, D)
    Ve = V[dofs]
    ref_n = None
    for method in ("lh", "greedy", "qr"):
        m = ECSW.fit_batched(V, S, dofs, fb, tol=1e-11, method=method, snapshot_stride=1)
        ref_n = m.n_selected if ref_n is None else ref_n
        assert m.n_selected <= ref_n
        for q in rng.normal(size=(3, 2)) * .1:
            ref = np.einsum("eia,ei->a", Ve, el.internal_force_batch(coords, Ve @ q, D))
            np.testing.assert_allclose(m.reduced_force(q), ref, atol=1e-9)


def _chain_problem():
    from contact_fixtures import NonlinearChainContact
    from rom_engine.hyper_reduction import ecsw_training_matrix
    m = NonlinearChainContact()
    X = np.array([m.solve(s, g)[0] for s in (0.5, 1, 1.5, 2, 2.5, 3) for g in (-0.08, -0.15, -0.25)]).T
    U = np.linalg.svd(X, full_matrices=False)[0][:, :8]
    return ecsw_training_matrix(U, U @ (U.T @ X), m.elem_dofs, m.elem_force)


def test_warns_when_tolerance_is_not_reached():
    G, b = _chain_problem()
    with pytest.warns(RuntimeWarning, match="above the requested tolerance"):
        _, info = ecsw_weights(G, b, tol=1e-12)
    assert not info["converged"] and info["residual"] > 1e-12


def test_no_warning_when_converged_or_limited_by_the_caller():
    import warnings
    G, b = _chain_problem()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ecsw_weights(G, b, tol=1e-6)[1]["converged"]
        assert not ecsw_weights(G, b, tol=1e-6, max_elements=3)[1]["converged"]
        assert not ecsw_weights(G, b, tol=1e-6, max_iterations=3)[1]["converged"]
        assert ecsw_weights(G, np.zeros(len(b)))[1]["converged"]


def test_required_elements_report_the_same():
    from rom_engine.contact_hyper_reduction import ecsw_weights_with_required
    G, b = _chain_problem()
    assert ecsw_weights_with_required(G, b, [0, 1], tol=1e-6)[1]["converged"]
    with pytest.warns(RuntimeWarning, match="ecsw_weights_with_required"):
        _, info = ecsw_weights_with_required(G, b, [0, 1], tol=1e-15)
    assert not info["converged"]
