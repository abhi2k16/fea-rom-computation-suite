# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Batched reduced states in ECSW and EmpiricalCubature (roadmap item 218)."""
import numpy as np
import pytest

from rom_engine import ECSW, EmpiricalCubature

NE, ND, R = 12, 4, 3


def _setup(seed=0):
    rng = np.random.default_rng(seed)
    V = rng.standard_normal((NE * ND, R))
    dofs = np.arange(NE * ND).reshape(NE, ND)
    A = rng.standard_normal((NE, ND, ND))
    w = np.zeros(NE)
    w[[1, 4, 5, 9]] = rng.uniform(0.5, 2.0, 4)
    return V, dofs, A, w


def f1(A, e, u):
    return A[e] @ u + 0.3 * u ** 3


def k1(A, e, u):
    return A[e] + np.diag(0.9 * u ** 2)


def fbatch(A, ids, U):            # U (E, ndof)
    return np.einsum("eij,ej->ei", A[ids], U) + 0.3 * U ** 3


def kbatch(A, ids, U):
    return A[ids] + 0.9 * U[:, :, None] * np.eye(ND)[None] * U[:, None, :] / np.where(U == 0, 1, U)[:, None, :]


def kbatch_ok(A, ids, U):
    K = A[ids].copy()
    for i in range(ND):
        K[:, i, i] += 0.9 * U[:, i] ** 2
    return K


def fstate(A, ids, U):            # U (E, ndof, b)
    return np.einsum("eij,ejb->eib", A[ids], U) + 0.3 * U ** 3


def kstate(A, ids, U):
    K = np.repeat(A[ids][..., None], U.shape[2], axis=3)
    for i in range(ND):
        K[:, i, i, :] += 0.9 * U[:, i, :] ** 2
    return K


def _models():
    V, dofs, A, w = _setup()
    per = ECSW(V, dofs, lambda e, u: f1(A, e, u), w, lambda e, u: k1(A, e, u))
    bat = ECSW(V, dofs, None, w, elem_forces_fn=lambda i, U: fbatch(A, i, U),
               elem_tangents_fn=lambda i, U: kbatch_ok(A, i, U))
    st = ECSW(V, dofs, None, w, elem_forces_fn=lambda i, U: fstate(A, i, U),
              elem_tangents_fn=lambda i, U: kstate(A, i, U), state_batched=True)
    return V, dofs, A, w, [per, bat, st]


@pytest.mark.parametrize("which", [0, 1, 2])
@pytest.mark.parametrize("chunk", [None, 1, 3])
def test_batch_equals_loop(which, chunk):
    *_, models = _models()
    m = models[which]
    Q = np.random.default_rng(1).standard_normal((R, 7))
    F = m.reduced_force(Q, chunk=chunk)
    K = m.reduced_tangent(Q, chunk=chunk)
    assert F.shape == (R, 7) and K.shape == (7, R, R)
    for k in range(7):
        assert np.allclose(F[:, k], m.reduced_force(Q[:, k]), rtol=0, atol=1e-12)
        assert np.allclose(K[k], m.reduced_tangent(Q[:, k]), rtol=0, atol=1e-12)


def test_all_routes_agree_and_1d_shape_kept():
    *_, models = _models()
    q = np.random.default_rng(2).standard_normal(R)
    ref = models[0].reduced_force(q)
    for m in models:
        assert m.reduced_force(q).shape == (R,)
        assert np.allclose(m.reduced_force(q), ref, atol=1e-12)
        assert m.reduced_tangent(q).shape == (R, R)
        assert np.allclose(m.reduced_tangent(q), models[0].reduced_tangent(q), atol=1e-12)


def test_cubature_batch_with_linear_stiffness():
    V, dofs, A, w = _setup()
    Kl = np.random.default_rng(3).standard_normal((R, R))
    c = EmpiricalCubature(V, dofs, None, w, info={}, elem_forces_fn=lambda i, U: fstate(A, i, U),
                          elem_tangents_fn=lambda i, U: kstate(A, i, U), state_batched=True,
                          linear_stiffness=Kl)
    Q = np.random.default_rng(4).standard_normal((R, 5))
    F, K = c.reduced_force(Q, chunk=2), c.reduced_tangent(Q, chunk=2)
    for k in range(5):
        assert np.allclose(F[:, k], c.reduced_force(Q[:, k]), atol=1e-12)
        assert np.allclose(K[k], c.reduced_tangent(Q[:, k]), atol=1e-12)


def test_empty_selection_batch():
    V, dofs, A, _ = _setup()
    m = ECSW(V, dofs, None, np.zeros(NE), elem_forces_fn=lambda i, U: fstate(A, i, U),
             elem_tangents_fn=lambda i, U: kstate(A, i, U), state_batched=True)
    Q = np.ones((R, 3))
    assert not m.reduced_force(Q).any() and not m.reduced_tangent(Q).any()
