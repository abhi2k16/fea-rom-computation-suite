# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
cubature.py -- empirical cubature (Hernandez, Caicedo and Ferrer 2017, Section 4): a reduced integration rule with
few points and strictly positive weights that reproduces the reduced internal force integrated over the training
states, with the domain volume integrated exactly (roadmap Wave 19, item 164).

THE METHOD. The training matrix G (rows: reduced force components over the training states; columns: integration
points) holds force DENSITIES, without Gauss weights or Jacobian determinants; the full rule's weights W carry both
factors, so the full integral is G @ W. The weighted, mean-free integrand is compressed by an SVD (optionally
partitioned over blocks of rows, for tall low-rank G), the constant function is appended so that the volume is
integrated exactly, and points are added greedily by their normalised correlation with the residual of the moment
equations, with an unconstrained least-squares fit and a non-negative one only when a weight turns negative. A
point whose weight drops to zero is removed and may be selected again. The final weights are rescaled so the volume
is exact even after an early stop.

`EmpiricalCubature` has the fit / reduced_force / reduced_tangent interface of `hyper_reduction.ECSW`, with one DOF
map per integration point, so the two can be swapped and compared (`validation.hyper_reduction_curve`). Terms that
are integrated exactly elsewhere (for `Quad4Marguerre`, the linear bending and shear part) are passed as an already
projected `linear_stiffness` and excluded from the point callbacks.

LIMITS. Exactness for a polynomial integrand needs about as many points as the integrand has independent modes, and
that number grows quickly with the basis size; for large bases the rule must be truncated (`n_modes`, `tol`), and its
accuracy is then a property to measure, not a guarantee.

References (methods in this module are adopted from):
  - J. A. Hernandez, M. A. Caicedo, A. Ferrer (2017), "Dimensional hyper-reduction of nonlinear finite element
    models via empirical cubature", Comput. Methods Appl. Mech. Engrg. 313, 687-722
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
from operator import index

import numpy as np
from scipy.linalg import qr_delete, solve_triangular
from scipy.optimize import nnls

from .hyper_reduction import ECSW, ecsw_training_matrix, ecsw_training_matrix_batched


def _integrand_modes(G, mass, block_size):
    """Weighted partitioned SVD over snapshot rows, with a dense single-block default."""
    step = len(G) if block_size is None else index(block_size)
    if step < 1:
        raise ValueError("block_size must be positive")
    root = np.sqrt(mass)
    summary = None
    for start in range(0, len(G), step):
        block = G[start:start + step]
        # Remove an offset before centering to preserve small variations.
        X = block - block[:, :1]
        X -= (X @ mass)[:, None]
        X *= root
        if summary is not None:
            X = np.vstack((summary, X))
        _, s, modes = np.linalg.svd(X, full_matrices=False)
        rank = np.count_nonzero(s > np.finfo(float).eps * max(X.shape) * s[0])
        # diag(s) @ Vt has the same Gram matrix as all rows seen so far,
        # up to roundoff. Delay user-requested truncation until the last block.
        if start + step < len(G):
            summary = s[:rank, None] * modes[:rank]
    return modes[:rank]


def _select_points(J, tol, cap, diagnostics=None, rhs=None):
    """Greedy positive moment fit with a thin QR and warm active set.

    Minimises ||J a - rhs|| over a >= 0 until the absolute residual is below `tol`. The default rhs is the last
    coordinate vector (the cubature volume row); ECSW passes its own target."""
    rows, points = J.shape
    limit = min(rows, cap)
    Q = np.empty((rows, limit), order="F")
    R = np.zeros((limit, limit), order="F")
    if rhs is None:
        rhs = np.zeros(rows)
        rhs[-1] = 1.
    else:
        rhs = np.asarray(rhs, float)
    norms = np.linalg.norm(J, axis=0)
    eps = np.finfo(float).eps
    active = []
    alpha = np.empty(0)
    residual = rhs

    min_pivot = 1.

    def drop(j):
        # Givens rotations restore triangular form after deleting a column.
        n = len(active)
        if n > 1:
            q, r = qr_delete(Q[:, :n], R[:n, :n], j, which="col", check_finite=False)
            Q[:, :n-1], R[:n-1, :n-1] = q, r
        active.pop(j)

    for iteration in range(1, 5 * points + 1):
        score = (J.T @ residual) / norms
        score[active] = -np.inf
        j = int(np.argmax(score))
        n = len(active)
        # Twice-projected Gram-Schmidt keeps the thin Q orthogonal even
        # near the end of the rule. rhs is the last coordinate vector.
        basis = Q[:, :n]
        v = J[:, j].copy()
        h = basis.T @ v
        v -= basis @ h
        correction = basis.T @ v
        v -= basis @ correction
        pivot = np.linalg.norm(v)
        if pivot <= eps * rows * norms[j]:
            raise RuntimeError("cubature selection encountered a dependent column")
        min_pivot = min(min_pivot, pivot / norms[j])
        Q[:, n] = v / pivot
        R[:n, n] = h + correction
        R[n, :n] = 0.
        R[n, n] = pivot
        active.append(j)
        trial = active.copy()
        current = np.append(alpha, 0.)
        while True:
            size = len(active)
            alpha = solve_triangular(R[:size, :size], Q[:, :size].T @ rhs, check_finite=False)
            bad = np.flatnonzero(alpha <= 0)
            if not len(bad):
                break
            # Lawson-Hanson step to the first face of the positive orthant.
            denom = current[bad] - alpha[bad]
            ratios = np.divide(current[bad], denom, out=np.zeros_like(denom), where=denom > 0)
            i = np.argmin(ratios)
            current = np.delete(current + ratios[i] * (alpha - current), bad[i])
            drop(bad[i])

        residual = rhs - Q[:, :size] @ (Q[:, :size].T @ rhs)
        if len(trial) != size:
            # A previously dropped column may need to re-enter. Check
            # dual feasibility before accepting the warm-start solution.
            removed = list(set(trial).difference(active))
            if np.any(J[:, removed].T @ residual > 32 * eps * rows * norms[removed]):
                weights, _ = nnls(J[:, trial], rhs)
                active = [i for i, w in zip(trial, weights) if w > 0]
                alpha = weights[weights > 0]
                n = len(active)
                Q[:, :n], R[:n, :n] = np.linalg.qr(J[:, active], mode="reduced")
                residual = rhs - J[:, active] @ alpha
        if len(active) >= limit or np.linalg.norm(residual) <= max(tol, 10 * eps):
            if diagnostics is not None:
                n = len(active)
                gram = Q[:, :n].T @ Q[:, :n]
                gram.flat[::n+1] -= 1.
                diagnostics.update(qr_orthogonality=float(np.linalg.norm(gram, ord=np.inf)),
                                   min_relative_pivot=float(min_pivot))
            return active, alpha, iteration
    raise RuntimeError("cubature selection stalled")


def cubature_weights(G, b=None, tol=1e-6, *, weights=None, n_modes=None, max_points=None,
                     block_size=None):
    """Return physical weights and diagnostics for scalar or stacked vector integrands.

    G is (samples, points). b, if given, is the target integral and must equal G @ weights (default unit weights)
    to round-off; it is then used as the target of the reported training residual (a check that G and the weights
    describe the integral the caller means).
    tol controls the relative residual in the augmented orthogonal system.
    n_modes caps the weighted, mean-free SVD rank. block_size partitions
    the SVD by training rows (useful for tall low-rank G). The returned 'residual'
    measures the original training error after enforcing exact volume.
    qr_orthogonality is the final infinity norm of Q.T @ Q - I, and
    min_relative_pivot is the smallest added orthogonal component relative
    to its column norm (a dependence warning, not a condition number).
    """
    G = np.asarray(G, float)
    if G.ndim != 2 or not G.size or not np.isfinite(G).all():
        raise ValueError("G must be a finite nonempty matrix")
    m = G.shape[1]
    W = np.ones(m) if weights is None else np.asarray(weights, float)
    if W.shape != (m,) or not np.isfinite(W).all() or np.any(W <= 0):
        raise ValueError("expected one finite positive weight per point")
    cap = m if max_points is None else index(max_points)
    if cap < 1 or not np.isfinite(tol) or tol < 0:
        raise ValueError("max_points must be positive and tol finite and nonnegative")
    target = G @ W
    if b is not None:
        b = np.asarray(b, float)
        if b.shape != target.shape or not np.allclose(b, target, rtol=1e-10,
                                                      atol=1e-13 * (np.abs(G) @ W)):
            raise ValueError("b must equal G @ weights")
        target = b

    # Eqs. 51-58. Normalize the measure to unit mass so changing length
    # units does not change the relative scale of the constant row.
    volume = W.sum()
    root = np.sqrt(W / volume)
    modes = _integrand_modes(G, W / volume, block_size)
    rank = len(modes)
    if n_modes is not None:
        rank = min(rank, index(n_modes))
        if rank < 0:
            raise ValueError("n_modes must be nonnegative")
    J = np.vstack((modes[:rank], root))
    diagnostics = {}
    active, alpha, iteration = _select_points(J, tol, cap, diagnostics)
    rhs = np.zeros(rank + 1)
    rhs[-1] = 1.

    # With an early stop the least-squares volume equation is approximate.
    # Rescale even in this case so constants are integrated exactly.
    w = np.zeros(m)
    w[active] = root[active] * alpha
    w *= volume / w.sum()
    error = np.linalg.norm(G @ w - target)
    scale = np.linalg.norm(target)
    return w, dict(**diagnostics, n_selected=len(active), n_modes=rank, iterations=iteration,
                   residual=float(error / scale if scale else error),
                   moment_residual=float(np.linalg.norm(J @ (w / volume / root) - rhs)))


class EmpiricalCubature(ECSW):
    """ECSW-compatible projection with one DOF map per point (repeat as needed).

    Force and tangent callbacks return unweighted densities. Optional
    linear_stiffness is an already projected matrix for terms integrated
    exactly, excluded from both callbacks. 'elements' indexes points here.
    """

    def __init__(self, *args, linear_stiffness=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.linear_stiffness = None
        if linear_stiffness is not None:
            self.linear_stiffness = np.asarray(linear_stiffness, float)
            if self.linear_stiffness.shape != (self.V.shape[1],) * 2:
                raise ValueError("linear_stiffness must be a reduced square matrix")

    @classmethod
    def fit(cls, V, snapshots, point_dofs, point_force_fn, point_tangent_fn=None,
            tol=1e-6, max_points=None, *, weights=None, n_modes=None, linear_stiffness=None,
            block_size=None):
        G, _ = ecsw_training_matrix(V, snapshots, point_dofs, point_force_fn)
        w, info = cubature_weights(G, tol=tol, weights=weights, n_modes=n_modes,
                                   max_points=max_points, block_size=block_size)
        return cls(V, point_dofs, point_force_fn, w, point_tangent_fn, info,
                   linear_stiffness=linear_stiffness)

    @classmethod
    def fit_batched(cls, V, snapshots, point_dofs, point_forces_fn, point_tangents_fn=None,
                    tol=1e-6, max_points=None, *, weights=None, n_modes=None, linear_stiffness=None,
                    block_size=None):
        G, _ = ecsw_training_matrix_batched(V, snapshots, point_dofs, point_forces_fn)
        w, info = cubature_weights(G, tol=tol, weights=weights, n_modes=n_modes,
                                   max_points=max_points, block_size=block_size)
        return cls(V, point_dofs, None, w, info=info, elem_forces_fn=point_forces_fn,
                   elem_tangents_fn=point_tangents_fn, linear_stiffness=linear_stiffness)

    def reduced_force(self, q, chunk=None):
        q = np.asarray(q, float)
        f = super().reduced_force(q, chunk)
        return f if self.linear_stiffness is None else f + self.linear_stiffness @ q

    def reduced_tangent(self, q, chunk=None):
        K = super().reduced_tangent(q, chunk)
        return K if self.linear_stiffness is None else K + self.linear_stiffness
