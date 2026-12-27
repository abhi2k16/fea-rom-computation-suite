# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Energy-norm residual and bound, real snapshot columns, sparse and frequency-dependent matrices in the greedy loop."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp

from rom_engine import EnergyErrorBound, FrequencyROM, build_pod_basis_from_frf_snapshots, greedy_train_frequency_basis, solve_frequencies


def chain(n=60):
    """Springs in series with polymer in every third one, fixed at one end; M, elastic part, polymer part for unit modulus."""
    def stiff(k):
        K = np.diag(k) + np.diag(np.r_[k[1:], 0]); return K - np.diag(k[1:], 1) - np.diag(k[1:], -1)
    soft = np.arange(n) % 3 == 1
    F = np.zeros(n); F[-1] = 1.0
    return np.diag(np.linspace(1, 2, n)), stiff(np.where(soft, 0.2, 1.0)) * 1e3, stiff(np.where(soft, 1.0, 0.0)) * 1e2, F


def polymer(w):
    z = (1j * w * 0.05) ** 0.8; return (1.0 + 20.0 * z) / (1.0 + z)


def setup(sparse=False):
    M, Ke, Kv, F = chain(); K = Ke + Kv                                       # polymer at its softest: modulus 1
    lam, P = la.eigh(K, M); om = np.linspace(0.2, 0.5 * (np.sqrt(lam[4]) + np.sqrt(lam[5])), 40)
    parts = [Ke, Kv, M]
    if sparse:
        parts = [sp.csr_matrix(A) for A in parts]
    return parts, (lambda w: np.array([1.0, polymer(w), -w * w])), K, F, lam, P, om


def error(parts, theta, K, F, model, w):
    x = solve_frequencies([w], parts, theta, F)[:, 0]; e = x - model.V @ model.solve(w); return np.sqrt((e.conj() @ (K @ e)).real)


@pytest.mark.parametrize("sparse", [False, True])
def test_bound_holds_and_is_sharp_for_frequency_dependent_stiffness(sparse):
    parts, theta, K, F, lam, P, om = setup(sparse)
    V = build_pod_basis_from_frf_snapshots(om[::13], None, None, F, real=True, components=parts, theta_func=theta).V
    assert not np.iscomplexobj(V)
    m = 8; est = EnergyErrorBound(parts, theta, V, F, sp.csr_matrix(K) if sparse else K, modes=P[:, :m], omega_next=np.sqrt(lam[m]))
    e = np.array([error(parts, theta, K, F, est, w) for w in om]); d = np.array([est.bound(w) for w in om]); big = e > 1e-9 * e.max()
    assert np.all(np.isfinite(d)) and np.all(d[big] >= e[big] * (1 - 1e-6))
    assert np.median(d[big] / e[big]) < 4.0


def test_bound_for_rayleigh_damping_and_wrong_use():
    M, Ke, Kv, F = chain(); K = Ke + Kv; lam, P = la.eigh(K, M); C = 0.05 * M + 1e-4 * K
    parts, theta = [M, C, K], lambda w: np.array([-w * w, 1j * w, 1.0]); om = np.linspace(0.2, np.sqrt(lam[3]), 50)
    V = build_pod_basis_from_frf_snapshots(om[[0, 25, 49]], M, K, F, C=C, real=True).V
    est = EnergyErrorBound(parts, theta, V, F, K, modes=P[:, :6], omega_next=np.sqrt(lam[6]))
    for w in om:
        e = error(parts, theta, K, F, est, w); assert np.isfinite(est.bound(w)) and est.bound(w) >= e * (1 - 1e-6) - 1e-12 * est.energy(w)
    assert est.bound(1.01 * np.sqrt(lam[6])) == np.inf
    with pytest.raises(ValueError):
        EnergyErrorBound(parts, theta, V, F, K).bound(1.0)
    with pytest.raises(ValueError):
        EnergyErrorBound(parts, theta, V * 1j, F, K)
    with pytest.raises(ValueError):
        EnergyErrorBound(parts, theta, V, F, K, modes=P[:, :2])


def test_real_columns_reproduce_the_snapshot():
    M, Ke, Kv, F = chain(); K = Ke + Kv; C = 0.05 * M + 1e-4 * K
    V = build_pod_basis_from_frf_snapshots([3.0], M, K, F, C=C, real=True).V
    x = solve_frequencies([3.0], [M, C, K], lambda w: np.array([-w * w, 1j * w, 1.0]), F)[:, 0]
    assert V.shape[1] == 2
    np.testing.assert_allclose(FrequencyROM.from_MCK(M, K, V, C=C).frequency_response([3.0], F)[0], x, rtol=1e-9)


def test_greedy_with_residual_indicator_reaches_its_tolerance():
    parts, theta, K, F, lam, P, om = setup(True); tol = 1e-4
    basis, history = greedy_train_frequency_basis(om, None, None, F, components=parts, theta_func=theta, K_ref=sp.csr_matrix(K), real=True,
                                                  indicator="residual", tol=tol, max_modes=20)
    assert history[-1][1] < tol and history[-1][2] == "residual"
    est = EnergyErrorBound(parts, theta, basis.V, F, K)
    assert max(error(parts, theta, K, F, est, w) / est.energy(w) for w in om) < 5 * tol
    with pytest.raises(ValueError):
        greedy_train_frequency_basis(om, None, None, F, components=parts, theta_func=theta)
    with pytest.raises(ValueError):
        greedy_train_frequency_basis(om, parts[2], K, F, indicator="other")


def test_sparse_and_dense_training_agree():
    M, Ke, Kv, F = chain(); K = Ke + Kv; om = np.linspace(0.2, 6, 40); r = (0.05, 1e-4)
    a, ha = greedy_train_frequency_basis(om, M, K, F, rayleigh=r, tol=1e-12, max_modes=6)
    b, hb = greedy_train_frequency_basis(om, sp.csr_matrix(M), sp.csr_matrix(K), F, rayleigh=r, tol=1e-12, max_modes=6)
    assert [h[0] for h in ha] == [h[0] for h in hb]
    xa, xb = (FrequencyROM.from_MCK(M, K, v.V, rayleigh=r).frequency_response(om, F) for v in (a, b)); np.testing.assert_allclose(xa, xb, rtol=1e-6)
