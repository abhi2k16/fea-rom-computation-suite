# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Sparse input, independence of units and the undamped basis of krylov.py / soar.py."""
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from rom_engine.krylov import KrylovROM
from rom_engine.soar import SOARROM, soar_basis, undamped_krylov_basis
from rom_engine.state_space import to_state_space


def _chain(n=60, k=1.0e6, m=0.02, alpha=0.5, beta=1e-6):
    """Fixed-free chain of masses with Rayleigh damping, force and sensor at the free end (SI-like units)."""
    K = k * sp.diags([np.r_[2 * np.ones(n - 1), 1.0], -np.ones(n - 1), -np.ones(n - 1)], [0, 1, -1], format="csc")
    M = m * sp.identity(n, format="csc")
    b = np.zeros(n)
    b[-1] = 1.0
    w1 = np.sqrt(np.linalg.eigvals(np.linalg.solve(M.toarray(), K.toarray())).real.min())
    return M, alpha * M + beta * K, K, b, w1


def _full(M, C, K, b, om):
    M, C, K = (A.toarray() for A in (M, C, K))
    return np.array([b @ np.linalg.solve(-w * w * M + 1j * w * C + K, b) for w in om])


@pytest.mark.parametrize("two_sided", [False, True])
def test_krylov_rom_sparse_equals_dense(two_sided):
    M, C, K, b, w1 = _chain()
    om = np.linspace(0.1, 3, 25) * w1
    a = KrylovROM.from_MCK(M, K, b, b, C=C, k=6, two_sided=two_sided)
    d = KrylovROM.from_MCK(M.toarray(), K.toarray(), b, b, C=C.toarray(), k=6, two_sided=two_sided)
    assert sp.issparse(a.ss.A) and isinstance(a.A_r, np.ndarray)
    np.testing.assert_allclose(a.frequency_response(om), d.frequency_response(om), rtol=1e-6)


def test_explicit_state_space_refuses_sparse():
    M, C, K, b, _ = _chain()
    with pytest.raises(ValueError, match="form='E'"):
        to_state_space(M, K, C=C, B=b, Cout=b, form="A")


@pytest.mark.parametrize("basis", ["soar", "undamped"])
def test_soar_rom_sparse_equals_dense(basis):
    M, C, K, b, w1 = _chain()
    om = np.linspace(0.1, 3, 25) * w1
    a = SOARROM.from_MCK(M, K, b, b, C=C, k=3, basis=basis)
    d = SOARROM.from_MCK(M.toarray(), K.toarray(), b, b, C=C.toarray(), k=3, basis=basis)
    np.testing.assert_allclose(a.frequency_response(om), d.frequency_response(om), rtol=1e-6)


@pytest.mark.parametrize("force", [1.0, 1e-9, 1e9])
def test_soar_basis_does_not_depend_on_units(force):
    """The former absolute tolerance returned one vector for a stiff structure and a unit force."""
    M, C, K, b, w1 = _chain()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        V = soar_basis(M, K, force * b, 4, C=C)
    S = soar_basis(w1 ** 2 * M, K, b, 4, C=w1 * C)                             # time in units of 1 / w1
    assert V.shape[1] == S.shape[1] == 4
    assert np.linalg.svd(V[:, :3].T @ S[:, :3], compute_uv=False).min() > 1 - 1e-6


def test_undamped_basis_is_better_for_light_rayleigh_damping_and_passive():
    M, C, K, b, w1 = _chain()
    om = np.linspace(0.05, 3, 200) * w1
    H = _full(M, C, K, b, om)
    err = {q: np.max(abs(SOARROM.from_MCK(M, K, b, b, C=C, k=6, basis=q).frequency_response(om) - H)) for q in ("soar", "undamped")}
    assert err["undamped"] < 1e-3 * err["soar"]
    rom = SOARROM.from_MCK(M, K, b, b, C=C, k=6, basis="undamped")
    assert np.linalg.eigvalsh(rom.C_r).min() > 0 and np.min((1j * om * rom.frequency_response(om)).real) > 0


def test_fewer_vectors_than_requested_warns():
    M, K = np.eye(6), np.diag([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    b = np.array([1.0, 1.0, 0, 0, 0, 0])                                       # reaches two modes only
    with pytest.warns(RuntimeWarning, match="only 2 of the 4"):
        assert undamped_krylov_basis(M, K, b, 4).shape[1] == 2
    with pytest.warns(RuntimeWarning, match="only 2 of the 4"):
        assert soar_basis(M, K, b, 4).shape[1] == 2
    with pytest.raises(ValueError):
        SOARROM.from_MCK(M, K, b, b, k=2, basis="other")
