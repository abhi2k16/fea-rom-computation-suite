# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""test_output_mode_selection.py -- output-oriented mode ranking and the library missed-signal measure."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest
from scipy.linalg import eigh

from rom_engine.output_mode_selection import (
    linear_output_gradient, missed_signal, output_contributions, rank_modes, select_basis_size,
)


@pytest.fixture(scope="module")
def chain():
    """Fixed-fixed spring-mass chain (n DOFs); output = strain-like difference u[k+1] - u[k] at a local spot."""
    n = 60
    K = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    M = np.eye(n) * (1.0 + 0.3 * np.sin(np.arange(n)))
    w2, phi = eigh(K, M)
    k = 41
    g = np.zeros(n); g[k + 1], g[k] = 1.0, -1.0
    loads = np.zeros((n, 12))
    for j in range(12):
        loads[5 * j: 5 * j + 3, j] = 1.0
    shapes = np.linalg.solve(K, loads)
    return dict(n=n, K=K, M=M, w2=w2, phi=phi, g=g, shapes=shapes, k=k)


def test_gradient_of_a_linear_plus_quadratic_output_is_exact(chain):
    n, k = chain["n"], chain["k"]
    J = lambda u: (u[k + 1] - u[k]) + 0.5 * (u[k + 1] - u[k]) ** 2 + 3.0 * u[k] * u[k + 1]
    np.testing.assert_allclose(linear_output_gradient(J, n), chain["g"], atol=1e-14)
    Jb = lambda U: (U[:, k + 1] - U[:, k]) + 0.5 * (U[:, k + 1] - U[:, k]) ** 2
    np.testing.assert_allclose(linear_output_gradient(Jb, n, dofs=[k, k + 1], batched=True), chain["g"], atol=1e-14)


def test_missed_signal_equals_the_long_window_rms_of_the_omitted_modes(chain):
    phi, M, g, u = chain["phi"], chain["M"], chain["g"], chain["shapes"][:, [8]]
    A = output_contributions(phi, M, g, u)
    keep = np.arange(20)
    w = np.sqrt(chain["w2"])
    t = np.linspace(0, 4000 * 2 * np.pi / w[0], 400001)
    sig = lambda idx: (A[idx, 0][:, None] * np.cos(np.outer(w[idx], t))).sum(axis=0)
    full, missed = sig(np.arange(len(w))), sig(np.arange(20, len(w)))
    ratio = 100 * np.sqrt(np.mean(missed ** 2) / np.mean(full ** 2))
    assert abs(missed_signal(A, keep)[0] - ratio) < 0.02 * ratio
    np.testing.assert_allclose(full[0], g @ u[:, 0], rtol=1e-10)      # all modes reproduce the static output


def test_ranked_modes_beat_the_lowest_modes_at_equal_size(chain):
    A = output_contributions(chain["phi"], chain["M"], chain["g"], chain["shapes"])
    order = rank_modes(A, 5)
    lowest = missed_signal(A, np.arange(15))
    ranked = missed_signal(A, np.r_[np.arange(5), order[:10]])
    assert np.median(ranked) < np.median(lowest)


def test_selection_returns_the_first_size_meeting_the_threshold(chain):
    A = output_contributions(chain["phi"], chain["M"], chain["g"], chain["shapes"])
    size, keep, table = select_basis_size(A, n_base=5, threshold=5.0, statistic=90, block=2)
    assert size is not None and len(keep) == size
    values = [r["value"] for r in table]
    assert values[-1] <= 5.0 and all(v > 5.0 for v in values[:-1])
    none, _, _ = select_basis_size(A, n_base=5, threshold=-1.0, statistic="max", block=5)
    assert none is None
    with pytest.raises(ValueError):
        select_basis_size(A, n_base=5, threshold=1.0, statistic="mean")
