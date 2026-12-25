# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Internal sparse solves: same answer as SciPy, and safe where diagonal pivots are not enough."""
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from fea_engine import _sparse_direct as sd

N = 20
T = sp.diags([-1, 2.1, -1], [-1, 0, 1], shape=(N, N))
GRID = sp.kron(T, sp.identity(N)) + sp.kron(sp.identity(N), T)
SKEW = sp.diags([0.3, -0.3], [-1, 1], shape=GRID.shape)
B = sp.random(30, N * N, 0.02, random_state=0) + sp.eye(30, N * N)
CASES = {"symmetric": GRID, "values not symmetric": GRID + SKEW, "zero diagonal block": sp.bmat([[GRID, B.T], [B, None]]),
         "indefinite": GRID - 1.7 * sp.identity(N * N), "tiny pivots": sp.csr_matrix([[1e-20, 1.0], [1.0, 1.0]])}


@pytest.mark.parametrize("name", CASES)
def test_same_solution_as_scipy(name):
    K = sp.csc_matrix(CASES[name])
    b = np.random.default_rng(0).normal(size=K.shape[0])
    ref = spsolve(K, b)
    assert sd.solve(CASES[name], b) == pytest.approx(ref, rel=1e-8, abs=1e-9 * abs(ref).max())
    assert sd.factor(CASES[name]).solve(b) == pytest.approx(ref, rel=1e-8, abs=1e-9 * abs(ref).max())


def test_a_singular_matrix_behaves_as_in_scipy():
    K = sp.csc_matrix(np.diag([1.0, 0.0, 2.0]))
    with pytest.warns(MatrixRankWarning):
        assert not np.isfinite(sd.solve(K, np.ones(3))).all()
    with pytest.raises(RuntimeError):
        sd.factor(K)
