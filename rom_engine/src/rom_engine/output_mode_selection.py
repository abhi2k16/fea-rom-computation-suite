# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""output_mode_selection.py -- output-oriented selection of vibration modes for a reduced basis, from static and linear
information only: rank candidate modes by how much a library of representative start (or load) shapes puts into a
prescribed OUTPUT, and choose the basis size by a library-only measure of the output signal the omitted modes carry.

WHY. A displacement- or energy-based choice of modes (the lowest k, or the k with the largest modal energy) can carry the
global motion well and still miss a LOCAL output, such as a strain over a small patch: strain weights short wavelengths
(a bending strain grows like n^2 for the n-th spatial harmonic), so modes with little energy can carry much of the output.
Static correction shapes (residual load-dependent Ritz vectors) are not a substitute: they represent the local start
shape but oscillate at Ritz frequencies that mix many true modes, so they carry its dynamics poorly.

THE MEASURE. For mass-normalised modes phi_i, an output with linear part J(u) ~ g . u, and a start shape u released from
rest, the linear output history is  sum_i s_i c_i cos(w_i t)  with  s_i = g . phi_i  and  c_i = phi_i^T M u.  A basis
keeping the modes S misses  e(t) = sum_{i not in S} s_i c_i cos(w_i t), whose long-window RMS relative to that of the full
signal is (distinct frequencies; the factor 1/2 cancels)
        m(u; S) = sqrt( sum_{i not in S} A_i^2 ) / sqrt( sum_i A_i^2 ),     A_i = s_i c_i.
Evaluated on a library of shapes u_l (e.g. linear static responses to unit loads on a grid of cells), A_il gives
  - a RANKING of candidate modes by  sqrt(sum_l A_il^2)  (their output contribution over the library), and
  - a STOPPING metric: add ranked modes in blocks until a chosen statistic (median, a percentile, the maximum) of m over
    the library falls below a threshold.
Shapes whose full output signal is tiny (far from the output) would get unstable relative values, so the denominator is
floored at `floor` times the library median, as a weak-output rule.
Everything needs one eigen-solve, one factorisation for the library and the exact output gradient (`linear_output_gradient`).

LIMITATIONS. The measure is LINEAR: it captures the span deficit of a basis (which part of a start shape's output the
basis cannot carry), not nonlinear coupling; modes beyond the computed set are not counted; the threshold is a modelling
choice to be calibrated on development cases and then fixed.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

import numpy as np


def linear_output_gradient(output_fn, n, dofs=None, batched=False):
    """Exact gradient at u = 0 of an output whose dependence on u is linear plus quadratic (e.g. a von Karman strain):
    central differences on unit vectors, g_k = (J(e_k) - J(-e_k)) / 2, which cancel the quadratic part exactly.

    output_fn : callable(u) -> float, or, with batched=True, callable(U (m, n)) -> (m,).
    n : number of DOFs.  dofs : indices where the gradient can be non-zero (default: all).
    """
    dofs = np.arange(n) if dofs is None else np.asarray(dofs)
    U = np.zeros((len(dofs), n))
    U[np.arange(len(dofs)), dofs] = 1.0
    if batched:
        vals = 0.5 * (np.asarray(output_fn(U)) - np.asarray(output_fn(-U)))
    else:
        vals = np.array([0.5 * (output_fn(u) - output_fn(-u)) for u in U])
    g = np.zeros(n)
    g[dofs] = vals
    return g


def output_contributions(phi, M, g, shapes):
    """A (n_modes, n_shapes): A_il = (g . phi_i)(phi_i^T M u_l) for mass-normalised modes phi (n, n_modes)."""
    shapes = np.asarray(shapes, float)
    if shapes.ndim == 1:
        shapes = shapes[:, None]
    return (np.asarray(g) @ phi)[:, None] * (phi.T @ np.asarray(M @ shapes))


def rank_modes(A, n_base):
    """Indices of modes n_base, n_base+1, ... ordered by decreasing sqrt(sum_l A_il^2) (stable for ties)."""
    score = np.sqrt((np.asarray(A)[n_base:] ** 2).sum(axis=1))
    return n_base + np.argsort(-score, kind="stable")


def missed_signal(A, keep, floor=0.1):
    """Per-shape missed output-signal measure in percent for the kept mode indices `keep` (see the module docstring)."""
    A = np.asarray(A)
    D = np.sqrt((A ** 2).sum(axis=0))
    D = np.maximum(D, floor * np.median(D))
    miss = np.setdiff1d(np.arange(A.shape[0]), np.asarray(keep))
    return 100 * np.sqrt((A[miss] ** 2).sum(axis=0)) / D


def select_basis_size(A_rank, n_base, threshold, statistic="median", block=4, A_metric=None, floor=0.1):
    """Smallest basis (the lowest n_base modes plus ranked modes in blocks) whose library statistic of `missed_signal`
    is at most `threshold` (percent).

    A_rank : contributions used for the ranking (all library shapes).  A_metric : contributions used for the stopping
    metric (a subset of shapes, e.g. one cell size; default A_rank).  statistic : "median", "max" or a percentile
    given as a number (e.g. 90).
    Returns (size or None, kept mode indices or None, table of {"size", "value"} per block).
    """
    A_metric = A_rank if A_metric is None else A_metric
    order = rank_modes(A_rank, n_base)
    stat = {"median": np.median, "max": np.max}.get(statistic) if isinstance(statistic, str) else \
        (lambda x: np.percentile(x, statistic))
    if stat is None:
        raise ValueError(f"unknown statistic {statistic!r}")
    table = []
    for k in range(0, len(order) + 1, block):
        keep = np.r_[np.arange(n_base), order[:k]]
        value = float(stat(missed_signal(A_metric, keep, floor)))
        table.append({"size": n_base + k, "value": value})
        if value <= threshold:
            return n_base + k, keep, table
    return None, None, table
