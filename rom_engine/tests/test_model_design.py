# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
test_model_design.py -- validates the model-design tools of rom_engine.validation (roadmap item 169; Oliver et al.
2017, Section 5) against cases with known answers.

  1. apriori_projection_error: per-snapshot errors equal the direct computation, decrease with the basis size for a
     nested orthonormal basis, vanish at full rank; row-restricted errors; weighted and matrix inner products agree with
     PodBasis's own projection; refusals.
  2. time_integrated_error: a constant 10 % offset gives 0.1; non-uniform time grid; norm="rel_time" in validate_rom.
  3. hyper_reduction_curve: ECSW residual below each tolerance and point count non-decreasing as the tolerance falls;
     a custom solver with the same signature is accepted.
  4. convergence_study(timing=True) records a speed-up per size; plateau_size finds the start of the plateau;
     design_abacus chains mode count, point count and speed-up.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest

from rom_engine import (PodBasis, PartitionedPodBasis, apriori_projection_error, convergence_study, design_abacus,
                        hyper_reduction_curve, plateau_size, time_integrated_error, validate_rom)

RNG = np.random.default_rng(3)
N, S = 40, 25
X = RNG.standard_normal((N, 12)) @ np.diag(np.logspace(0, -5, 12)) @ RNG.standard_normal((12, S))


def test_apriori_matches_direct_and_is_monotone():
    pod = PodBasis().fit(X, n_modes=12)
    res = apriori_projection_error(X, pod, sizes=[1, 3, 6, 12])
    V = pod.V[:, :3]
    direct = np.linalg.norm(X - V @ (V.T @ X), axis=0) / np.linalg.norm(X, axis=0)
    assert np.allclose(res["per_snapshot"][1], direct, atol=1e-13)
    assert res["max"][1] == pytest.approx(direct.max())
    assert np.all(np.diff(res["per_snapshot"], axis=0) <= 1e-12)
    assert res["max"][-1] < 1e-10


def test_apriori_rows_and_inner_products():
    pod = PodBasis().fit(X, n_modes=6)
    rows = {"top": np.arange(10), "rest": np.arange(10, N)}
    res = apriori_projection_error(X, pod, sizes=[2, 6], rows=rows)
    V = pod.V[:, :2]
    E = X - V @ (V.T @ X)
    top = np.max(np.linalg.norm(E[:10], axis=0) / np.linalg.norm(X[:10], axis=0))
    assert res["by_rows"]["top"][0] == pytest.approx(top)
    # mass-weighted PodBasis: its own M is used, and equals passing M explicitly
    M = np.diag(RNG.uniform(0.5, 2.0, N))
    podm = PodBasis().fit(X, n_modes=6, M=M)
    a = apriori_projection_error(X, podm, sizes=[3])
    b = apriori_projection_error(X, podm.V, sizes=[3], M=M)
    assert a["max"] == pytest.approx(b["max"])
    E = X - podm.V[:, :3] @ podm.project(X)[:3]
    ref = np.sqrt(np.sum(E * (M @ E), axis=0) / np.sum(X * (M @ X), axis=0))
    assert np.allclose(a["per_snapshot"][0], ref, atol=1e-12)
    # a weight vector gives the same as the diagonal matrix
    c = apriori_projection_error(X, podm.V, sizes=[3], weights=np.diag(M))
    assert np.allclose(c["per_snapshot"], a["per_snapshot"], atol=1e-12)
    # PartitionedPodBasis: its weights are picked up
    pb = PartitionedPodBasis().fit(X, n_modes=6, weights=np.diag(M))
    d = apriori_projection_error(X, pb, sizes=[6])
    assert d["max"][0] < 1.0


def test_apriori_refusals():
    with pytest.raises(ValueError):
        apriori_projection_error(X, np.ones((N + 1, 3)))
    with pytest.raises(ValueError):
        apriori_projection_error(X, np.linalg.qr(X)[0][:, :3], sizes=[4])
    with pytest.raises(ValueError):
        apriori_projection_error(X, np.linalg.qr(X)[0][:, :3], weights=-np.ones(N))


def test_time_integrated_error():
    t = np.linspace(0.0, 2.0, 41)
    y = np.stack([np.sin(t) + 2.0, np.cos(t) + 2.0], axis=1)
    assert time_integrated_error(1.1 * y, y, t) == pytest.approx(0.1)
    tn = np.sort(np.concatenate([[0.0, 2.0], RNG.uniform(0, 2, 30)]))
    yn = np.ones((tn.size, 3))
    assert time_integrated_error(0.9 * yn, yn, tn) == pytest.approx(0.1)
    rep = validate_rom(lambda x: 1.05 * x, lambda x: x, [y, 2 * y], norm="rel_time", timing=False)
    assert rep.max == pytest.approx(0.05)
    with pytest.raises(ValueError):
        time_integrated_error(y, y, t[::-1])


def test_hyper_reduction_curve():
    G = RNG.uniform(0.0, 1.0, (60, 80)) @ np.diag(RNG.uniform(0.1, 1.0, 80))
    b = G @ np.ones(80)
    tols = [1e-1, 1e-2, 1e-3, 1e-4]
    cur = hyper_reduction_curve(G, b, tols)
    assert all(r <= t * (1 + 1e-9) for r, t in zip(cur["residual"], tols))
    assert all(np.diff(cur["n_points"]) >= 0)
    assert all(np.all(w >= 0) for w in cur["weights"])

    def all_points(G, b, tol):                                   # a trivial "solver" with the same signature
        return np.ones(G.shape[1]), {}

    full = hyper_reduction_curve(G, b, [1e-3], solver=all_points)
    assert full["n_points"] == [80] and full["residual"][0] < 1e-14


def test_timing_plateau_and_abacus():
    xs = [np.ones(5) * k for k in range(1, 4)]
    study = convergence_study(lambda n: (lambda x: x * (1 + 1.0 / n ** 2)), [1, 2, 4, 8], lambda x: x, xs,
                              timing=True)
    assert len(study["speedup"]) == 4 and all(s > 0 for s in study["speedup"])
    assert "speedup" not in convergence_study(lambda n: (lambda x: x), [1], lambda x: x, xs)

    pts = dict(sizes=[10, 20, 40, 80, 160, 320], max=[0.5, 0.2, 0.011, 0.0100, 0.0105, 0.0102],
               speedup=[400, 200, 100, 50, 25, 12])
    pl = plateau_size(pts)
    assert pl["size"] == 40 and pl["confirmed"]
    assert plateau_size(dict(sizes=[1, 2, 3], max=[3.0, 2.0, 1.0]))["confirmed"] is False

    modes = dict(sizes=[20, 40, 60, 80], max=[0.2, 0.05, 0.02, 0.009])
    ab = design_abacus(modes, {60: pts, 120: pts}, tol=0.025)
    assert ab["n_modes"] == 60 and ab["point_study_modes"] == 60
    assert ab["n_points"] == 40 and ab["speedup"] == 100 and ab["plateau"]["size"] == 40
    assert design_abacus(modes, {60: pts}, tol=1e-6)["n_modes"] is None
    assert design_abacus(modes, {40: pts}, tol=0.025)["point_study_modes"] is None
