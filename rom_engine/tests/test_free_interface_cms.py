# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""test_free_interface_cms.py -- free-interface (Rubin, MacNeal) CMS and characteristic constraint modes."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest
from scipy.linalg import eigh

import scipy.sparse as sp

from rom_engine.cms import couple, craig_bampton, free_interface_cms, reduce_interface, reduced_frequencies


def chain(n=40, k=1.0e4, m=1.0):
    """Fixed-free spring-mass chain (non-singular K); interface = the free end and the middle node."""
    K = np.zeros((n, n))
    for i in range(n):
        K[i, i] += k
        if i + 1 < n:
            K[i + 1, i + 1] += k
            K[i, i + 1] = K[i + 1, i] = -k
    return K, m * np.eye(n)


def freqs(K, M, k):
    return np.sqrt(eigh(K, M, eigvals_only=True)[:k])


def test_free_interface_models_converge_and_rubin_is_at_least_as_good():
    K, M = chain()
    ref = freqs(K, M, 6)
    errs = {}
    for method in ("rubin", "macneal"):
        e = []
        for nm in (3, 6, 10):
            m = free_interface_cms(K, M, [39, 20], nm, method)
            f = reduced_frequencies(m.K, m.M, 3)[0]
            e.append(np.max(np.abs(f - ref[:3]) / ref[:3]))
        errs[method] = e
        assert e[-1] <= e[0] + 1e-12
    assert errs["rubin"][0] < 1e-2
    assert all(r <= mc * 1.0001 + 1e-12 for r, mc in zip(errs["rubin"], errs["macneal"]))


def test_all_free_interface_modes_reproduce_the_full_model():
    K, M = chain(12)
    m = free_interface_cms(K, M, [11], 12, "rubin")
    assert np.allclose(freqs(m.K, m.M, 5), freqs(K, M, 5), rtol=1e-8)


def test_free_interface_rejects_too_few_modes_and_unknown_method():
    K, M = chain(6)
    K[0, 0] -= 1.0e4                       # free-free chain: singular
    with pytest.raises(ValueError):
        free_interface_cms(K, M, [5], 0)
    K, M = chain(6)
    with pytest.raises(ValueError):
        free_interface_cms(K, M, [5], 3, "bogus")


def test_characteristic_constraint_modes_are_exact_when_all_kept_and_degrade_gracefully():
    K, M = chain(40)
    cb = craig_bampton(K, M, [39, 30, 20, 10], n_modes=8)
    ref = freqs(K, M, 4)
    full = reduce_interface(cb, 4)
    assert np.allclose(freqs(full.K, full.M, 4), freqs(cb.K, cb.M, 4), rtol=1e-9)
    errs = []
    for keep in (1, 2, 4):
        r = reduce_interface(cb, keep)
        errs.append(np.max(np.abs(freqs(r.K, r.M, 4) - ref) / ref))
    assert errs[2] <= errs[0] + 1e-12 and r.n_interface_kept == 4
    assert reduce_interface(cb, 2).K.shape == (2 + 8, 2 + 8)


def _ladder(n=20, k=1.0e4, kc=3.0e3):
    """Two parallel fixed-free chains joined by rungs: each cut section has two interface DOFs."""
    K1, M1 = chain(n, k)
    K = np.zeros((2 * n, 2 * n)); K[:n, :n] = K1; K[n:, n:] = K1
    for i in range(n):
        K[i, i] += kc; K[n + i, n + i] += kc; K[i, n + i] = K[n + i, i] = -kc
    return K, np.eye(2 * n)


def test_local_characteristic_constraint_modes_group_by_interface():
    """Roadmap item 177, local variant: each physical interface (two DOFs here) is reduced by its own
    constraint-mode eigenproblem, giving a block-diagonal transformation."""
    n = 20
    K, M = _ladder(n)
    bnd = [n // 2, n + n // 2, n - 1, 2 * n - 1]                       # two cut sections, two DOFs each
    cb = craig_bampton(K, M, bnd, n_modes=8)
    groups = [[0, 1], [2, 3]]
    ref = freqs(K, M, 4)
    full = reduce_interface(cb, 2, groups=groups)
    assert full.n_interface_kept == 4
    assert np.allclose(freqs(full.K, full.M, 4), freqs(cb.K, cb.M, 4), rtol=1e-9)    # keeping all is exact
    one = reduce_interface(cb, 1, groups=groups)
    assert one.n_interface_kept == 2 and one.K.shape == (2 + 8, 2 + 8)
    S = one.S[:4, :2]
    assert np.allclose(S[[2, 3], 0], 0) and np.allclose(S[[0, 1], 1], 0)             # block diagonal
    e1 = np.max(np.abs(freqs(one.K, one.M, 4) - ref) / ref)
    ef = np.max(np.abs(freqs(full.K, full.M, 4) - ref) / ref)
    assert ef <= e1 + 1e-12 and e1 < 0.2
    # per-group counts and validation
    assert reduce_interface(cb, [2, 1], groups=groups).n_interface_kept == 3
    with pytest.raises(ValueError):
        reduce_interface(cb, 1, groups=[[0, 1], [1, 2]])
    with pytest.raises(ValueError):
        reduce_interface(cb, [1], groups=groups)


def beam(n, L=1.0, EI=1.0, m=1.0):
    """Euler-Bernoulli beam of n elements without supports: stiffness and consistent mass."""
    h = L / n; N = 2 * (n + 1); K, M = np.zeros((N, N)), np.zeros((N, N))
    k = EI / h ** 3 * np.array([[12, 6 * h, -12, 6 * h], [6 * h, 4 * h * h, -6 * h, 2 * h * h], [-12, -6 * h, 12, -6 * h], [6 * h, 2 * h * h, -6 * h, 4 * h * h]])
    q = m * h / 420 * np.array([[156, 22 * h, 54, -13 * h], [22 * h, 4 * h * h, 13 * h, -3 * h * h], [54, 13 * h, 156, -22 * h], [-13 * h, -3 * h * h, -22 * h, 4 * h * h]])
    for e in range(n):
        d = np.arange(2 * e, 2 * e + 4); K[np.ix_(d, d)] += k; M[np.ix_(d, d)] += q
    return K, M


def two_halves(n=16):
    """Cantilever cut in the middle: a clamped half and a floating half; reference frequencies."""
    K, M = beam(2 * n, 2.0); ref = freqs(K[2:, 2:], M[2:, 2:], 4)
    k, q = beam(n)
    return ref, (k[2:, 2:], q[2:, 2:], [2 * n - 2, 2 * n - 1]), (k, q, [0, 1])


def coupled_error(ref, parts, reduce):
    cp = couple([reduce(*p) for p in parts], [[0, 1], [0, 1]]); return cp, np.max(np.abs(2 * np.pi * cp.solve_modal(4)[0] / ref - 1))


def test_free_interface_models_couple_also_with_a_floating_part():
    ref, *parts = two_halves()
    cb = coupled_error(ref, parts, lambda K, M, b: craig_bampton(K, M, b, 6))
    ru = coupled_error(ref, parts, lambda K, M, b: free_interface_cms(K, M, b, 6, "rubin", "interface"))
    mc = coupled_error(ref, parts, lambda K, M, b: free_interface_cms(K, M, b, 6, "macneal"))
    assert ru[0].n == cb[0].n == mc[0].n == 2 + 12
    assert ru[1] < 1e-5 < cb[1] < 1e-3 and mc[1] < 2e-3
    mixed = couple([craig_bampton(*parts[0], 6), free_interface_cms(*parts[1], 6, "rubin", "interface")], [[0, 1], [0, 1]])
    assert np.max(np.abs(2 * np.pi * mixed.solve_modal(4)[0] / ref - 1)) < 1e-3
    x = ru[0].solve_modal(1)[1][:, 0]; a, b = ru[0].expand(0, x), ru[0].expand(1, x)
    np.testing.assert_allclose(a[-2:], b[:2], rtol=1e-9)                        # both parts move together at the cut


def test_macneal_carries_a_static_force_at_the_interface_exactly():
    K, M = chain(); m = free_interface_cms(K, M, [39, 20], 3, "macneal"); f = np.zeros(40); f[39] = 1.0
    u = m.expand(np.linalg.solve(m.K, m.T.T @ f)); np.testing.assert_allclose(u, np.linalg.solve(K, f), rtol=1e-9)


def test_residual_coordinates_cannot_be_coupled_and_too_many_modes_are_refused():
    ref, a, b = two_halves(6)
    with pytest.raises(ValueError, match="coordinates"):
        couple([free_interface_cms(*a, 3), free_interface_cms(*b, 3)], [[0, 1], [0, 1]])
    with pytest.raises(ValueError):
        free_interface_cms(*a, len(a[0]), "rubin", "interface")
    with pytest.raises(ValueError):
        free_interface_cms(*b, 1)                                               # two rigid motions


def test_sparse_matrices_give_the_same_models():
    ref, a, b = two_halves(); s = lambda p: (sp.csr_matrix(p[0]), sp.csr_matrix(p[1]), p[2])
    for make in (lambda K, M, i: craig_bampton(K, M, i, 5), lambda K, M, i: free_interface_cms(K, M, i, 5, "rubin", "interface"),
                 lambda K, M, i: free_interface_cms(K, M, i, 5, "macneal")):
        f, g = (couple([make(*q(a)), make(*q(b))], [[0, 1], [0, 1]]).solve_modal(5)[0] for q in (lambda p: p, s))
        np.testing.assert_allclose(f, g, rtol=1e-7)
    with pytest.raises(ValueError):
        craig_bampton(*s(a))


def test_interface_of_an_assembly_can_be_reduced():
    ref, *parts = two_halves(); cp = couple([craig_bampton(*p, 6) for p in parts], [[0, 1], [0, 1]])
    np.testing.assert_allclose(cp.reduce_interface(2).solve_modal(4)[0], cp.solve_modal(4)[0], rtol=1e-9)
    r = cp.reduce_interface(1); assert r.n == cp.n - 1
    x = r.solve_modal(1)[1][:, 0]; np.testing.assert_allclose(r.expand(0, x)[-2:], r.expand(1, x)[:2], rtol=1e-9)
    with pytest.raises(ValueError):
        cp.reduce_interface()
