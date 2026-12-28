# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Small algebraic checks for the panel timing example, no sibling data needed."""
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

example = run_path(str(Path(__file__).parents[1] / "examples" / "cubature_online.py"))


@pytest.mark.parametrize("order", ["C", "F"])
def test_point_force_batches_match_explicit_loop(order):
    rng = np.random.default_rng(31)
    r, m = 4, 7
    K = rng.normal(size=(r, r))
    i, j = np.triu_indices(r)
    q = rng.normal(size=(r, 5))
    d = {name: rng.normal(size=m) for name in ("gx", "gy")}
    d.update(w=rng.uniform(size=m), x=rng.normal(size=(m, r)), y=rng.normal(size=(m, r)),
             A=rng.normal(size=(3, m, r)),
             B=np.array(rng.normal(size=(3, m, len(i))), order=order))
    force = example["evaluator"]("direct", d, K)
    expected = K @ q
    for p in range(m):
        X, Y = d["x"][p], d["y"][p]
        for col, state in enumerate(q.T):
            quad = d["B"][:, p] @ (state[i]*state[j])
            total = quad + d["A"][:, p] @ state
            stress = lambda n: np.array([[n[0], n[2]], [n[2], n[1]]])
            grad = np.stack([X, Y])
            initial = [d["gx"][p], d["gy"][p]]
            expected[:, col] += d["w"][p]*grad.T @ (stress(quad) @ initial + stress(total) @ grad @ state)
    np.testing.assert_allclose(force(q), expected, atol=1.e-12)
    np.testing.assert_allclose(force(q[:, :1]), expected[:, :1], atol=1.e-12)


def test_polynomial_matches_monomial_order_and_integrates_free_oscillator():
    evaluate = example["evaluator"]
    q = np.array([[2., 3.], [5., 6.]])
    d = dict(F2=np.arange(6).reshape(2, 3), F3=np.arange(8).reshape(2, 4))
    x, y = q
    expected = q + d["F2"] @ [x*x, x*y, y*y] + d["F3"] @ [x**3, x*x*y, x*y*y, y**3]
    np.testing.assert_allclose(evaluate("cubic", d, np.eye(2))(q), expected)
    for f in d.values():
        f.fill(0)
    data = dict(q0=q, mass=np.eye(2), lam=np.ones(2), proj=np.eye(2), dt=.01,
                patch_linear=np.ones(2), patch_quad=np.zeros(3),
                refs=q.sum(axis=0)[:, None]*np.cos(.01*np.arange(101)))
    result = example["integrate"](data, evaluate("cubic", d, np.eye(2)), 100, [0, 1])
    assert max(result["error_pct"].values()) < 1e-7


def test_bundled_panel_inputs_from_unrelated_working_directory(tmp_path, monkeypatch):
    pytest.importorskip("fea_engine")
    module = Path(__file__).resolve().parents[1] / "examples" / "cubature_panel_model.py"
    monkeypatch.chdir(tmp_path)
    panel = run_path(str(module))
    with np.load(panel["DATA"] / "basis.npz", allow_pickle=False) as data:
        assert data["basis"].shape == (11045, 40)
        assert data["ranked"].shape == (6627, 16)
    states = panel["start_states"]()
    assert panel["release_energy"]() > 0
    for number in range(1, 17):
        key = f"R{number}"
        assert states[key].shape == (49*49*5,)
        reference = panel["reference"](key)
        assert reference.shape == (1281,)
        assert np.isfinite(reference).all()
        assert np.isfinite(panel["baseline_error"](key))
