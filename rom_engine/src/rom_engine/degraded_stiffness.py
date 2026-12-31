# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Homogenized stiffness of a periodic unit cell as a tabulated function of one damage value.

All elements of the damaged phases share one damage ``d`` and their stiffness is multiplied by
``g(d) = (1-d)^2 (1 - k) + k``.  The cell is homogenized offline at a set of ``g`` values and interpolated, so
that online ``C(d)``, ``C'(d)`` and ``C''(d)`` are table lookups.  Because each node of the table is a full
periodic solve, the cell loses its stiffness at ``d = 1`` where the microstructure says it must.  Compare
:mod:`rom_engine.roh_phase_field`, whose piecewise-constant eigenstrain with one matrix partition keeps a
large part of the stiffness.

The model holds for a response that is linear in strain at fixed damage (no tension-compression split, other
phases elastic), with damage that is uniform over the cell.

The library does not import ``fea_engine``.  :meth:`DegradedStiffnessTable.from_cell` duck-types a periodic
unit cell through ``B``, ``w``, ``C``, ``phase``, ``nodes``, ``elements``, ``nc``, ``nu`` and ``_masters()``.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import PchipInterpolator
from scipy.sparse.linalg import splu

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["DegradedStiffnessTable"]


def _homogenize(cell, C_phase):
    """Effective stiffness of the periodic cell for the phase stiffnesses ``C_phase`` (n_phase, nc, nc)."""
    ne, nq = cell.w.shape
    nc, nn, nu = cell.nc, len(cell.nodes), cell.nu
    master = cell._masters()
    free = master == np.arange(nn)
    pos = np.cumsum(free) - 1
    T = sp.csr_matrix((np.ones(nn), (np.arange(nn), pos[master])), shape=(nn, int(free.sum())))
    T = sp.kron(T, sp.identity(nu), format="csc")[:, nu:]           # first node pinned
    BT = (cell.B @ T).tocsr()
    CW = C_phase[cell.phase][:, None] * cell.w[:, :, None, None]     # (ne, nq, nc, nc)
    idx = np.arange(ne * nq * nc).reshape(ne, nq, nc)
    D = sp.csr_matrix((CW.ravel(), (np.repeat(idx, nc, axis=2).ravel(), np.tile(idx, (1, 1, nc)).ravel())),
                      shape=(idx.size, idx.size))
    lu = splu((BT.T @ D @ BT).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
              options=dict(SymmetricMode=True))
    rhs = -np.asarray(BT.T @ CW.reshape(ne * nq * nc, nc))
    strain = np.asarray(BT @ lu.solve(rhs)).reshape(ne, nq, nc, nc) + np.eye(nc)
    C = np.einsum("eqij,eqjk->ik", CW, strain) / cell.volume
    return 0.5 * (C + C.T)


class DegradedStiffnessTable:
    """``C(d)`` on a uniform grid of ``d`` in [0, 1].

    ``d``: (n,) uniform grid from 0 to 1.  ``C``: (n, m, m) stiffness at those values.  ``dC`` and ``ddC`` are
    the derivatives with respect to ``d``."""

    def __init__(self, d, C):
        d, C = np.asarray(d, float), np.asarray(C, float)
        if d.ndim != 1 or len(d) < 3 or d[0] != 0.0 or d[-1] != 1.0 or not np.allclose(np.diff(d), d[1]):
            raise ValueError("d must be a uniform grid from 0 to 1")
        if C.ndim != 3 or C.shape[0] != len(d) or C.shape[1] != C.shape[2]:
            raise ValueError("C must have shape (len(d), m, m)")
        self.d, self.C = d, C
        self.dC = np.gradient(C, d, axis=0, edge_order=2)
        self.ddC = np.gradient(self.dC, d, axis=0, edge_order=2)

    @classmethod
    def from_cell(cls, cell, damaged_phases=(0,), k=1e-6, n_table=4001, g_nodes=None):
        """Homogenize ``cell`` at the ``g`` values ``g_nodes`` (default: 42 values, dense near ``k``)."""
        if not 0.0 < k < 1.0:
            raise ValueError("k must lie in (0, 1)")
        damaged = np.atleast_1d(damaged_phases).astype(int)
        phase = np.asarray(cell.phase, int)
        if not np.isin(damaged, phase).all():
            raise ValueError("damaged_phases contains a phase that the cell does not have")
        if g_nodes is None:
            g_nodes = np.r_[np.geomspace(k, max(1e-2, 2 * k), 9), np.linspace(max(1e-2, 2 * k), 1.0, 34)]
        g_nodes = np.unique(np.r_[k, g_nodes, 1.0])
        Cs = []
        for g in g_nodes:
            C_phase = np.array(cell.C, float)
            C_phase[damaged] *= g
            Cs.append(_homogenize(cell, C_phase))
        d = np.linspace(0.0, 1.0, int(n_table))
        g = (1.0 - d) ** 2 * (1.0 - k) + k
        return cls(d, PchipInterpolator(g_nodes, np.array(Cs), axis=0)(np.clip(g, g_nodes[0], 1.0)))

    def map(self, func):
        """New table with ``func`` applied to every stiffness (rotation, plane-stress condensation, units)."""
        return DegradedStiffnessTable(self.d, np.array([func(C) for C in self.C]))

    def __call__(self, d, derivative=0):
        """Linear interpolation of ``C``, ``C'`` or ``C''`` at ``d`` (any shape); returns ``d.shape + (m, m)``."""
        table = (self.C, self.dC, self.ddC)[derivative]
        s = np.clip(np.asarray(d, float), 0.0, 1.0) * (len(self.d) - 1)
        i = np.minimum(s.astype(int), len(self.d) - 2)
        f = (s - i)[..., None, None]
        return table[i] * (1.0 - f) + table[i + 1] * f
