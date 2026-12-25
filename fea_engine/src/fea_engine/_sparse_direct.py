# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Sparse direct solves with an equation ordering for symmetric patterns (internal).

Measured against SuperLU's default ordering (one factorization and solve): 2-D displacement and damage systems 2 times faster, coupled
displacement-damage systems 3 to 6 times, unit cells with three displacements per node 3 to 15 times.  Contact systems with
multipliers: no gain.  3-D solids: between 2 times faster and 1.7 times slower.  So it is used in the 2-D phase-field and unit-cell solvers
only; ``solver.py`` and ``contact_solvers.py`` keep the default.

References (methods in this module are adopted from)
----------------------------------------------------
- Liu (1985) ACM Trans. Math. Softw. 11:141 (multiple minimum degree ordering).
- Demmel, Eisenstat, Gilbert, Li & Liu (1999) SIAM J. Matrix Anal. Appl. 20:720 (SuperLU).
- Oettli & Prager (1964) Numer. Math. 6:405 (backward error used as acceptance check).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import splu, spsolve

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"


def factor(K, pivot=0.01):
    """LU factors of ``K``, whose pattern (not necessarily the values) is symmetric.  A diagonal entry is used as pivot unless it is
    smaller than ``pivot`` times the largest in its column.  If this fails, the default ordering is tried."""
    K = K.tocsc()
    try:
        return splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=pivot, options=dict(SymmetricMode=True))
    except RuntimeError:                                                        # singular in this order
        return splu(K)


def solve(K, b):
    """Solution of one system.  Diagonal pivots only, which keeps the factors small; accepted if the backward error is at rounding level,
    otherwise solved again with ``spsolve``."""
    K = K.tocsc()
    try:
        x = splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)).solve(b)
        if np.isfinite(x).all() and np.abs(K @ x - b).max(initial=0.0) <= 1e-12 * (abs(K) @ np.abs(x) + np.abs(b)).max(initial=0.0):
            return x
    except RuntimeError:
        pass
    return spsolve(K, b)
