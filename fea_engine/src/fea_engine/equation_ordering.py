# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
equation_ordering.py -- the order of the equations for sparse direct solution of stiffness matrices.

A sparse factorization creates entries that the matrix does not have (fill), and their number depends strongly on the order in which the
unknowns are eliminated.  No order is best for all bodies: nested dissection is good for compact ones, minimum degree for slender ones.
``choose_ordering`` tries several and keeps the one with the least work.  The trial is cheap, because it factors a small matrix with one row
per *node* instead of the stiffness matrix with d rows per node; the pattern of the fill is the same, the work d^3 times smaller.

    order = system.equation_ordering()                        # once per mesh and set of supports
    solve = order.factor(K_ff)                                # symmetric matrices; as often as needed
    u = solve(f)
    solve_nonlinear_static(system, mat, sparse_tangent=True, lu_ordering=order)

References (methods in this module are adopted from)
----------------------------------------------------
- A. George (1973), Nested dissection of a regular finite element mesh, SIAM J. Numer. Anal. 10(2), 345-363.
- J. W. H. Liu (1985), Modification of the minimum-degree algorithm by multiple elimination, ACM Trans. Math. Softw. 11, 141-153.
- J. W. Demmel et al. (1999), A supernodal approach to sparse partial pivoting, SIAM J. Matrix Anal. Appl. 20(3), 720-755 (SuperLU).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

_SYMMETRIC = dict(diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
METHODS = ("column", "minimum degree", "nested dissection")


def node_graph(K, node=None):
    """Matrix with one row per node and the pattern of ``K``; positive definite, for trial factorizations.

    ``node`` gives the node of every row of ``K`` (default: every row is its own node)."""
    K = K.tocoo()
    node = np.arange(K.shape[0]) if node is None else np.unique(np.asarray(node), return_inverse=True)[1]
    n = int(node.max()) + 1
    i, j = node[K.row], node[K.col]
    off = i != j
    G = sp.csr_matrix((np.ones(2 * off.sum()), (np.r_[i[off], j[off]], np.r_[j[off], i[off]])), (n, n))
    G.data[:] = 1.0
    return (sp.diags(np.asarray(G.sum(axis=1)).ravel() + 1.0) - G).tocsr()


def nested_dissection(G, points, leaf=60):
    """Order of the rows of ``G`` (one per node) by nested dissection: the nodes are halved across their longest direction or a
    coordinate axis, whichever cuts fewer connections; the nodes of one half that touch the other one are put last, and both halves are treated in the same way.  ``points`` are the node coordinates."""
    ptr, col, points = G.indptr, G.indices, np.asarray(points, dtype=float)
    label, counter = np.zeros(G.shape[0], dtype=int), 0
    done, stack = [], [np.arange(G.shape[0])]
    while stack:                                                               # the order is built from the end
        part = stack.pop()
        if len(part) <= leaf:
            done.append(part)
            continue
        length = ptr[part + 1] - ptr[part]
        start = np.repeat(ptr[part] - np.r_[0, np.cumsum(length)[:-1]], length)
        owner, other = np.repeat(np.arange(len(part)), length), col[start + np.arange(length.sum())]
        x = points[part] - points[part].mean(axis=0)
        directions = np.vstack([np.linalg.eigh(x.T @ x)[1][:, -1], np.eye(x.shape[1])])
        best = None
        for t in (x @ directions.T).T:
            half = t < np.median(t) + 1e-9 * np.ptp(t)
            if not half.any() or half.all():
                continue
            counter += 2
            label[part] = counter + half
            touching = np.zeros(len(part), dtype=bool)
            touching[owner[half[owner] & (label[other] == counter)]] = True
            cost = touching.sum() / min(half.sum(), len(part) - half.sum())        # small cut, similar halves
            if best is None or cost < best[0]:
                best = cost, half, touching
        if best is None:
            done.append(part)
            continue
        _, half, touching = best
        if touching.any():
            done.append(part[touching])
        stack += [q for q in (part[half & ~touching], part[~half]) if len(q)]
        label[part] = 0
    return np.concatenate(done[::-1])


class EquationOrdering:
    """An order of the equations with its cost.

    ``perm``: old index of every new row; ``name``: method; ``fill``: estimated entries of the factor L; ``work``: estimated multiplications;
    ``trials``: (fill, work) of every method that was tried."""

    def __init__(self, perm, name, fill, work, trials):
        self.perm, self.name, self.fill, self.work, self.trials = np.asarray(perm), name, fill, work, trials

    def __repr__(self):
        return f"EquationOrdering({self.name!r}, n={len(self.perm)}, fill={self.fill:.3g}, work={self.work:.3g})"

    def factor(self, K):
        """Factor a matrix with symmetric pattern and usable diagonal pivots; returns ``solve(b)`` for one or several right-hand sides.

        ``solve.pivots`` are the diagonal entries of U: all positive for a positive definite matrix."""
        p = self.perm
        if K.shape != (len(p),) * 2:
            raise ValueError(f"the ordering was made for {len(p)} equations, the matrix has {K.shape[0]}")
        lu = splu(K.tocsr()[p][:, p].tocsc(), permc_spec="NATURAL", **_SYMMETRIC)

        def solve(b):
            x = np.empty_like(np.asarray(b, dtype=float))
            x[p] = lu.solve(np.asarray(b, dtype=float)[p])
            return x
        solve.pivots, solve.entries = lu.U.diagonal(), lu.L.nnz
        return solve


def choose_ordering(K, node=None, points=None, methods=METHODS):
    """Try the ``methods`` on the node graph of ``K`` and return the :class:`EquationOrdering` with the least work.

    ``K``: sparse matrix of which only the pattern is used; ``node``: node of every row; ``points``: coordinates of the nodes in ascending
    order of their numbers in ``node``, needed for nested dissection (left out without them)."""
    node = np.arange(K.shape[0]) if node is None else np.asarray(node)
    number, inverse, d = np.unique(node, return_inverse=True, return_counts=True)
    G = node_graph(K, node)
    if points is not None and len(points) != len(number):
        raise ValueError("points needs one row per node that occurs in 'node'")
    best, trials = None, {}
    for name in methods:
        if name == "nested dissection":
            if points is None:
                continue
            p = nested_dissection(G, points)
        elif name in ("column", "minimum degree"):
            p = np.argsort(splu(G.tocsc(), permc_spec="COLAMD" if name == "column" else "MMD_AT_PLUS_A", **_SYMMETRIC).perm_c)
        else:
            raise ValueError(f"unknown method {name!r}; choose from {METHODS}")
        lu = splu(G[p][:, p].tocsc(), permc_spec="NATURAL", **_SYMMETRIC)
        c, m = np.diff(lu.L.indptr).astype(float), d.mean()
        fill, work = float(m * m * c.sum()), float(m ** 3 * (c * c).sum())
        trials[name] = (fill, work)
        if best is None or work < best[3]:
            best = (p, name, fill, work)
    if best is None:
        raise ValueError("no method left; nested dissection needs points")
    rank = np.empty(len(number), dtype=int)
    rank[best[0]] = np.arange(len(number))
    return EquationOrdering(np.argsort(rank[inverse], kind="stable"), best[1], best[2], best[3], trials)
