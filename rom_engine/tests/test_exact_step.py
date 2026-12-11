# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""test_exact_step.py -- closed-form STEP identification of an exactly cubic reduced force."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest

from rom_engine.exact_step import exact_cubic_step, heldout_error
from nonlinear_beam_fixtures import synthetic_cubic_model


@pytest.fixture(scope="module")
def reduced():
    s = synthetic_cubic_model(n=12, seed=3)
    V = np.linalg.qr(np.random.default_rng(4).standard_normal((12, 5)))[0]
    K_r = V.T @ s["K0"] @ V
    force = lambda q: V.T @ s["f_int"](V @ q)
    return dict(V=V, K_r=K_r, force=force, scales=np.array([0.05, 0.08, 0.03, 0.1, 0.06]))


def test_identification_is_exact_for_a_cubic_force(reduced):
    model = exact_cubic_step(reduced["force"], reduced["K_r"], reduced["scales"])
    m = 5
    n_terms = m * (m + 1) // 2 + m * (m + 1) * (m + 2) // 6
    assert model.coeffs.shape == (n_terms, m)
    assert model.n_evaluations == n_terms
    assert heldout_error(model, reduced["force"], reduced["K_r"], reduced["scales"]) < 1e-10


def test_result_does_not_depend_on_the_probe_scales(reduced):
    a = exact_cubic_step(reduced["force"], reduced["K_r"], reduced["scales"])
    b = exact_cubic_step(reduced["force"], reduced["K_r"], 3.0 * reduced["scales"][::-1])
    np.testing.assert_allclose(a.coeffs, b.coeffs, rtol=1e-7, atol=1e-9 * np.abs(a.coeffs).max())


def test_jacobian_of_the_identified_model_matches_the_tangent(reduced):
    s = synthetic_cubic_model(n=12, seed=3)
    V = reduced["V"]
    model = exact_cubic_step(reduced["force"], reduced["K_r"], reduced["scales"])
    q = 0.5 * reduced["scales"]
    K_model = reduced["K_r"] + model.jacobian(q)
    np.testing.assert_allclose(K_model, V.T @ s["K_t"](V @ q) @ V, atol=1e-8 * np.abs(K_model).max())


def test_rejects_bad_scales(reduced):
    with pytest.raises(ValueError):
        exact_cubic_step(reduced["force"], reduced["K_r"], np.ones(4))
