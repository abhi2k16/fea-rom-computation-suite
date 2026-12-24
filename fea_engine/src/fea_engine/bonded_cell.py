# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Unit cell of a composite whose fibres can come loose: ``ViscoplasticCell`` with a cohesive bond between the phases.

The bond carries a normal and two sliding tractions.  With the scaled separation
``lam = sqrt((<d_n> / dn0)^2 + (d_t / dt0)^2 + (d_z / dt0)^2)`` it is elastic up to ``lam = 1``, where the traction reaches the strength, and
then softens linearly to zero (bilinear law); unloading goes back to the origin.  The area under the curve is the toughness, ``G_n`` in
pure opening and ``G_s = G_n S / N * (dt0 / dn0)`` in pure sliding; both use the same ``lam`` at failure.  Closed faces press on each other
(penalty) and rub with a Coulomb friction coefficient on the broken part of the area.

A two-dimensional cell (cross-section, fibres along z) with three displacements per node.

References (methods in this module are adopted from)
----------------------------------------------------
- Tvergaard (1990) Mater. Sci. Eng. A 125:203 (one scaled separation for opening and sliding; debonding fibres).
- Alfano & Sacco (2006) Int. J. Numer. Meth. Engng 68:542 (friction on the damaged part of the area).
- Gao & Bower (2004) Model. Simul. Mater. Sci. Eng. 12:453 (small viscosity against sudden snapping).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .viscoplasticity import ViscoplasticCell

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["Bond", "BondedCell", "split_phases"]


@dataclass
class Bond:
    """``N, S``: strength in opening and sliding.  ``G``: toughness in opening (force per length, for example MPa um = J/m2 for lengths in
    um).  ``K``: elastic stiffness (stress per length), large against ``E / element size``.  ``friction``: coefficient on broken faces.
    ``viscosity``: extra traction ``viscosity * strength * d(lam / lam_f) / dt`` while damage grows, only to help convergence."""
    N: float
    S: float
    G: float
    K: float
    friction: float = 0.0
    viscosity: float = 0.0

    def __post_init__(self):
        if min(self.N, self.S, self.G, self.K) <= 0 or min(self.friction, self.viscosity) < 0:
            raise ValueError("strengths, toughness and stiffness must be positive")
        if self.lam_f <= 1:
            raise ValueError("the toughness is too small for this strength and stiffness (needs G > N^2 / (2 K))")

    @property
    def lam_f(self):
        return 2 * self.G * self.K / self.N ** 2

    def update(self, jump, state, dt):
        """``jump (M, 3)``: opening, in-plane and axial sliding.  ``state = (lam_max, slip (M, 2))``.  Returns traction, tangent, state."""
        M, lm0, slip0 = len(jump), state[0], state[1]
        k = np.array([self.K, self.S / self.N * self.K, self.S / self.N * self.K])        # dt0 = dn0: the same separation at the peak
        d0 = self.N / self.K
        on = np.c_[jump[:, 0] > 0, np.ones(M, bool), np.ones(M, bool)].astype(float)
        x = jump * on / d0
        lam = np.sqrt((x * x).sum(axis=1))
        lm = np.maximum(lm0, lam)
        grow = (lam > lm0) & (lam > 1)
        f = self.lam_f

        def secant(v):
            """traction / elastic traction at the largest separation v, and its derivative."""
            v = np.maximum(v, 1.0)
            soft = np.where(v < f, (f - v) / (f - 1), 0.0)
            return soft / v, np.where((v > 1) & (v < f), -f / ((f - 1) * v * v), 0.0)
        s, ds = secant(lm)
        s, ds = np.maximum(s, 1e-7), np.where(s < 1e-7, 0.0, ds)                      # a trace of stiffness keeps loose fibres in place
        t = s[:, None] * k * jump * on
        T = np.einsum("n,i,ni,ij->nij", s, k, on, np.eye(3))
        dlam = np.where(grow[:, None], x / np.maximum(lam, 1e-300)[:, None] / d0, 0.0)
        T += np.einsum("ni,nj->nij", (ds[:, None] * k * jump * on), dlam)
        if self.viscosity > 0 and dt > 0:
            c = self.viscosity / (f * dt) * np.where(grow & (lm < f), 1.0, 0.0)
            v = c * (lm - lm0)
            n = k / self.K * x / np.maximum(lam, 1e-300)[:, None]                      # direction of the traction
            t += self.N * v[:, None] * n
            T += self.N * c[:, None, None] * np.einsum("ni,nj->nij", n, dlam)
            dn = (np.einsum("i,ni,ij->nij", k / self.K, on, np.eye(3)) / d0 - np.einsum("ni,nj->nij", n, x) / np.maximum(lam, 1e-300)[:, None, None] / d0) / np.maximum(lam, 1e-300)[:, None, None]
            T += self.N * v[:, None, None] * dn
        closed = jump[:, 0] < 0                                                    # contact, undamaged penalty
        t[closed, 0] = self.K * jump[closed, 0]
        T[closed, 0, 0] = self.K
        slip = slip0.copy()
        if self.friction > 0:
            broken = 1 - s                                                     # share of the area that no longer carries bond traction
            i = np.flatnonzero(closed & (lm > 1))
            slip[~closed] = jump[~closed, 1:]                                   # open faces: contact restarts without memory
            if len(i):
                q = k[1] * (jump[i, 1:] - slip0[i])
                size, limit = np.linalg.norm(q, axis=1), -self.friction * self.K * jump[i, 0]
                go = size > limit
                m = q / np.maximum(size, 1e-300)[:, None]
                tau = np.where(go[:, None], limit[:, None] * m, q)
                b = broken[i]
                t[i, 1:] += b[:, None] * tau
                D = np.where(go, limit / np.maximum(size, 1e-300), 1.0)[:, None, None] * k[1] * (np.eye(2) - np.where(go, 1.0, 0.0)[:, None, None] * np.einsum("ni,nj->nij", m, m))
                T[np.ix_(i, [1, 2], [1, 2])] += b[:, None, None] * D
                T[np.ix_(i, [1, 2], [0])] += (b * np.where(go, -self.friction * self.K, 0.0))[:, None, None] * m[:, :, None]
                T[np.ix_(i, [1, 2])] += np.einsum("ni,nj->nij", tau, np.where(grow[i], -ds[i], 0.0)[:, None] * dlam[i])
                slip[i] = jump[i, 1:] - tau / k[1]
        return t, T, (lm, slip)


def split_phases(mesh, phase):
    """Give phase 1 its own nodes along the boundary with phase 0.

    Returns ``(nodes, elements, side, edges)``: ``side`` = phase of every node; ``edges`` = pairs of node lists (phase 0, phase 1), two
    corners and, for Tri6, the middle node; the normal ``(dy, -dx)`` of a list points from phase 1 to phase 0."""
    nodes, el, phase = np.asarray(mesh.nodes, float), np.array(mesh.elements), np.asarray(phase)
    if el.shape[1] not in (3, 6) or set(np.unique(phase)) != {0, 1}:
        raise ValueError("needs a mesh of Tri3 or Tri6 elements with the two phases 0 and 1")
    shared = np.intersect1d(el[phase == 0], el[phase == 1])
    new = np.arange(len(nodes))
    new[shared] = len(nodes) + np.arange(len(shared))
    side = np.zeros(len(nodes) + len(shared), int)
    side[el[phase == 1]] = 1
    side[shared] = 0
    side[len(nodes):] = 1
    owner = {}
    for e in np.flatnonzero(phase == 0):
        for a in range(3):
            i, j = el[e, a], el[e, (a + 1) % 3]
            owner[i, j] = el[e, 3 + a] if el.shape[1] == 6 else -1
    edges = []
    for e in np.flatnonzero(phase == 1):                                        # counter-clockwise: the outside is on the right
        for a in range(3):
            i, j = el[e, a], el[e, (a + 1) % 3]
            if (j, i) in owner:
                k = [i, j] + ([el[e, 3 + a]] if el.shape[1] == 6 else [])
                edges.append((k, new[k].tolist()))
    el[phase == 1] = new[el[phase == 1]]
    return np.vstack([nodes, nodes[shared]]), el, side, edges


class BondedCell(ViscoplasticCell):
    """Periodic cell as ``ViscoplasticCell`` with a :class:`Bond` between phase 0 (matrix) and phase 1 (fibres).

    ``mesh, phase`` from ``fibre_cell_mesh``.  After each step ``damage`` gives the broken share of the bond at every bond point and
    ``bond_stress`` its tractions."""

    def __init__(self, mesh, phases, phase, bond, quad_order=None):
        nodes, el, self.side, edges = split_phases(mesh, phase)
        self.bond = bond
        super().__init__((nodes, el), phases, phase, quad_order)
        rows, cols, vals, w, x = [], [], [], [], []
        rule = ((0, 1 / 6), (1, 1 / 6), (2, 4 / 6)) if len(edges[0][0]) == 3 else ((0, 0.5), (1, 0.5))        # points at the nodes
        for a, b in edges:
            d = nodes[a[1]] - nodes[a[0]]
            length = np.hypot(*d)
            n = np.array([d[1], -d[0]]) / length
            for k, weight in rule:
                r = 3 * len(w)
                for node, sign in ((a[k], 1.0), (b[k], -1.0)):
                    rows += [r, r, r + 1, r + 1, r + 2]
                    cols += [3 * node, 3 * node + 1, 3 * node, 3 * node + 1, 3 * node + 2]
                    vals += [sign * n[0], sign * n[1], -sign * n[1], sign * n[0], sign]
                w.append(weight * length)
                x.append(np.r_[nodes[a[k]], n])
        self.bond_weight, self.bond_points = np.array(w), np.array(x)
        J = sp.csr_matrix((vals, (rows, cols)), shape=(3 * len(w), 3 * len(nodes)))
        self.J = (J @ self._T).tocsr()
        self._bond = (np.zeros(len(w)), np.zeros((len(w), 2)))
        self.bond_stress = np.zeros((len(w), 3))

    def _periodic_masters(self, cell):
        """Opposite nodes are matched within each phase, because both phases have nodes at the same place."""
        x = (self.nodes - cell.lo) / cell.size
        tol = 1e-6
        y, out = np.where(x > 1 - tol, x - 1, x), np.zeros(len(x), int)
        for s in (0, 1):
            i = np.flatnonzero(self.side == s)
            d, j = cKDTree(x[i]).query(y[i])
            if d.max() > 10 * tol:
                raise ValueError("the nodes on opposite sides do not match")
            out[i] = i[j]
        return out

    @property
    def damage(self):
        v, f = np.maximum(self._bond[0], 1.0), self.bond.lam_f
        return np.clip(1 - (f - v) / ((f - 1) * v), 0, 1)

    def _bond_terms(self, x, dt):
        """Force, stiffness and trial state of the bond for the unknowns ``x`` (fluctuations first, then free strains)."""
        n = self.J.shape[1]
        jump = (self.J @ x[:n]).reshape(-1, 3)
        t, T, new = self.bond.update(jump, self._bond, dt)
        D = T * self.bond_weight[:, None, None]
        r = np.arange(D.shape[0] * 3).reshape(-1, 3)
        D = sp.csr_matrix((D.ravel(), (np.repeat(r, 3, axis=1).ravel(), np.tile(r, (1, 3)).ravel())), shape=(r.size, r.size))
        tw = t * self.bond_weight[:, None]
        f = np.zeros(len(x))
        f[:n] = self.J.T @ tw.ravel()
        a = np.zeros(len(x))
        a[:n] = abs(self.J).T @ np.abs(tw).ravel()
        K = sp.block_diag([self.J.T @ D @ self.J, sp.csc_matrix((len(x) - n,) * 2)], format="csc")
        return f, K, a, (new, t)

    def _accept_bond(self, new):
        self._bond, self.bond_stress = new
