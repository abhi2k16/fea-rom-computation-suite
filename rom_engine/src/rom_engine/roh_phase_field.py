# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Reduced-order homogenization of a unit cell whose matrix follows a phase-field law (ROH-PFM).

Fish's eigendeformation reduced-order homogenization (ROH) replaces the fine-scale displacement with a
uniform macroscopic strain ``E`` plus a piecewise-constant eigenstrain ``μ^α`` on a few partitions of the
cell.  The influence of each unit eigenstrain is computed once (offline).  Online, only the partition
averages are unknown.

This module puts an AT1/AT2 phase field on the *matrix* partitions (Liu & Yuan 2023): fibres stay elastic.
Damage is uniform inside a partition, so a crack path inside the matrix is not resolved -- extra matrix
partitions (``split_matrix_partitions``) are the reduced spatial resolution.  ``ell`` sets the homogeneous
strength of the matrix law, not a resolved process-zone width.

``u = E.x + w``, ``ε^α = A^α E + Σ_β D^{αβ} μ^β``, ``σ^α = C^α (ε^α - μ^α)``, ``σ̄ = Σ_α (V_α / V) σ^α``.
For isotropic degradation, ``μ^α = (1 - g(d^α)) ε_+^α`` with ``g = (1-d)^2 + k``.  The Laplacian of a
piecewise-constant damage is dropped; the local AT1/AT2 stationarity condition remains.

The library does not import ``fea_engine``.  Offline construction duck-types a periodic unit cell with the
operators of ``fea_engine.UnitCell`` (``B``, ``D``, ``K``, ``W``, ``w``, ``C``, ``phase``, …).  Tests and the
gallery use a real ``UnitCell`` as that object.

Component order: ``xx, yy, zz, xy, yz, zx`` (or ``xx, yy, xy`` in plane stress), engineering shear.

References (methods in this module are adopted from)
----------------------------------------------------
- Fish, Filonova & Yuan (2013) Int. J. Numer. Meth. Engng 93:575 (eigendeformation-based ROH).
- Liu & Yuan (2023) Comput. Mater. Sci. 228:112330 (phase field on the matrix of a fibrous cell).
- Bourdin, Francfort & Marigo (2000); Pham, Amor, Marigo & Maurini (2011) (AT2 / AT1).
- Amor, Marigo & Maurini (2009) (volumetric-deviatoric split, optional).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["ReducedOrderHomogenization", "ROHPhaseFieldCell", "split_matrix_partitions"]

_CELL_ATTRS = ("B", "D", "K", "nodes", "elements", "phase", "C", "w", "volume", "nc", "nu")


def split_matrix_partitions(mesh, phase, n_matrix=1, matrix=0, seed=0):
    """Element partition index: ``n_matrix`` groups of the matrix (k-means on centroids) and one group per other phase.

    ``n_matrix=1`` is one partition per phase.  Returns an array of length ``n_elements`` with compact labels ``0 …``.
    ``mesh`` is ``(nodes, elements)`` or an object with those attributes."""
    nodes, el = (mesh.nodes, mesh.elements) if hasattr(mesh, "nodes") else mesh
    phase = np.asarray(phase, int)
    if phase.shape != (len(el),):
        raise ValueError("phase needs one index per element")
    n_matrix = int(n_matrix)
    if n_matrix < 1:
        raise ValueError("n_matrix must be at least 1")
    part = np.empty(len(el), int)
    idx = np.flatnonzero(phase == matrix)
    if len(idx) == 0:
        raise ValueError("no matrix elements (phase == %d)" % matrix)
    n_matrix = min(n_matrix, len(idx))
    if n_matrix == 1:
        part[idx] = 0
    else:
        x = np.asarray(nodes, float)[el[idx]].mean(axis=1)
        rng = np.random.default_rng(seed)
        c = x[rng.choice(len(x), n_matrix, replace=False)].copy()
        lab = np.zeros(len(x), int)
        for _ in range(40):
            lab = np.linalg.norm(x[:, None] - c[None], axis=2).argmin(axis=1)
            for k in range(n_matrix):
                if (lab == k).any():
                    c[k] = x[lab == k].mean(axis=0)
        used, lab = np.unique(lab, return_inverse=True)
        part[idx] = lab
        n_matrix = len(used)
    next_id = n_matrix
    for p in np.unique(phase):
        if p == matrix:
            continue
        part[phase == p] = next_id
        next_id += 1
    return part


def _periodic_factor(cell):
    """``(T, lu)`` for the fluctuation of a periodic cell."""
    m = cell._masters()
    nn, nu = len(cell.nodes), cell.nu
    free = m == np.arange(nn)
    pos = np.cumsum(free) - 1
    T = sp.csr_matrix((np.ones(nn), (np.arange(nn), pos[m])), shape=(nn, int(free.sum())))
    T = sp.kron(T, sp.identity(nu), format="csc")[:, nu:]
    K = (T.T @ cell.K @ T).tocsc()
    lu = splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    return T, lu


def _element_mean(cell, gp):
    """Average a Gauss-point field ``(ne, nq, nc)`` over each element."""
    return np.einsum("eq,eqi->ei", cell.w, gp) / cell.w.sum(axis=1)[:, None]


class ReducedOrderHomogenization:
    """Offline ROH operators of a periodic unit cell.

    ``cell`` is any object with the operators of ``fea_engine.UnitCell`` (this module does not import it).
    ``partition``: one label per element (default: the cell's ``phase``).  Each partition must be a single
    phase.  After construction: ``A`` (n_part, nc, nc) elastic concentration, ``D`` (n_part, n_part, nc, nc)
    eigenstrain interaction, ``C_part``, volume fractions ``c``, and the elastic ``C_eff``."""

    def __init__(self, cell, partition=None, bc="periodic"):
        missing = [k for k in _CELL_ATTRS if not hasattr(cell, k)]
        if missing:
            raise TypeError("cell needs the periodic unit-cell operators %s (got none of %s)" % (_CELL_ATTRS, missing))
        if bc != "periodic":
            raise ValueError("ROH is implemented for periodic cells")
        if not hasattr(cell, "W"):
            cell.solve(bc)
        if not hasattr(cell, "_masters"):
            raise TypeError("cell needs _masters() for periodic reduction")
        part = cell.phase if partition is None else np.asarray(partition, int)
        if part.shape != (len(cell.elements),):
            raise ValueError("partition needs one label per element")
        labels, part = np.unique(part, return_inverse=True)
        n_part, nc, ne, nq = len(labels), cell.nc, *cell.w.shape
        for a in range(n_part):
            ph = cell.phase[part == a]
            if len(ph) and (ph != ph[0]).any():
                raise ValueError("partition %d mixes phases" % a)
        T, lu = _periodic_factor(cell)
        A_el = np.zeros((ne, nc, nc))
        I = np.eye(nc)
        for j in range(nc):
            A_el[:, :, j] = _element_mean(cell, (cell.B @ cell.W[:, j]).reshape(ne, nq, nc) + I[j])
        P_el = np.zeros((ne, n_part, nc, nc))
        mu = np.zeros((ne, nq, nc))
        for b in range(n_part):
            for k in range(nc):
                mu[:] = 0.0
                mu[part == b, :, k] = 1.0
                w = T @ lu.solve(T.T @ (cell.B.T @ (cell.D @ mu.ravel())))
                P_el[:, b, :, k] = _element_mean(cell, (cell.B @ w).reshape(ne, nq, nc))
        vol = cell.w.sum(axis=1)
        V = np.bincount(part, vol, n_part).astype(float)
        if (V <= 0).any():
            raise ValueError("a partition has no volume")
        A = np.zeros((n_part, nc, nc))
        D = np.zeros((n_part, n_part, nc, nc))
        C_part = np.zeros((n_part, nc, nc))
        phase_of = np.zeros(n_part, int)
        for a in range(n_part):
            m = part == a
            w = vol[m]
            A[a] = (w[:, None, None] * A_el[m]).sum(axis=0) / V[a]
            D[a] = (w[:, None, None, None] * P_el[m]).sum(axis=0) / V[a]
            phase_of[a] = int(cell.phase[m][0])
            C_part[a] = cell.C[phase_of[a]]
        self.cell, self.partition, self.n_part, self.nc = cell, part, n_part, nc
        self.A, self.D, self.C_part = A, D, C_part
        self.A_el, self.P_el = A_el, P_el
        self.V, self.volume, self.c = V, cell.volume, V / cell.volume
        C_eff = np.einsum("a,aij,ajk->ik", self.c, C_part, A)
        self.phase_of, self.C_eff = phase_of, 0.5 * (C_eff + C_eff.T)

    def _kappa_mu(self, a):
        """Bulk and shear modulus of an isotropic partition, or ``None``."""
        L, nc = self.C_part[a], self.nc
        if nc == 6:
            G, lam = L[3, 3], L[0, 1]
        else:
            return None
        if abs(L[0, 0] - (lam + 2 * G)) > 1e-8 * abs(L).max():
            return None
        return lam + 2 * G / 3, G


class ROHPhaseFieldCell:
    """Damaging periodic cell: matrix partitions follow AT1/AT2, the others stay elastic.

    ``roh``: :class:`ReducedOrderHomogenization`.  ``Gc, ell``: matrix toughness and length (same units as
    the cell's stiffness and size).  ``damage_phases``: phase indices that may break (default ``(0,)``, the
    matrix of ``fibre_cell_mesh``).  ``split``: ``"none"`` or ``"amor"`` (the latter needs a 6-component
    isotropic matrix).  ``k``: residual stiffness.

    After :meth:`step`: ``strain``, ``stress``, ``damage`` (per partition), ``tangent``, ``H``.  Mixed
    control: put ``nan`` in ``strain`` for a stress-driven component (0 unless ``stress`` is given)."""

    def __init__(self, roh, Gc, ell, model="AT2", damage_phases=(0,), k=1e-8, split="none"):
        if not isinstance(roh, ReducedOrderHomogenization):
            raise TypeError("roh must be a ReducedOrderHomogenization")
        model = model.upper()
        if model not in ("AT1", "AT2"):
            raise ValueError("model must be AT1 or AT2")
        if split not in ("none", "amor"):
            raise ValueError("split must be 'none' or 'amor'")
        if split == "amor" and roh.nc != 6:
            raise ValueError("split='amor' needs six strain components")
        self.roh, self.Gc, self.ell = roh, float(Gc), float(ell)
        if self.Gc <= 0 or self.ell <= 0:
            raise ValueError("Gc and ell must be positive")
        self.model, self.k, self.split = model, float(k), split
        self.damaging = np.isin(roh.phase_of, np.atleast_1d(damage_phases).astype(int))
        if split == "amor":
            for a in np.flatnonzero(self.damaging):
                if roh._kappa_mu(a) is None:
                    raise ValueError("split='amor' needs an isotropic damaging partition")
        n, nc = roh.n_part, roh.nc
        self.damage = np.zeros(n)
        self.H = np.zeros(n)
        self.strain = np.zeros(nc)
        self.stress = np.zeros(nc)
        self.eps = np.zeros((n, nc))
        self.mu = np.zeros((n, nc))
        self.tangent = roh.C_eff.copy()

    @classmethod
    def from_cell(cls, cell, Gc, ell, partition=None, n_matrix=1, matrix=0, seed=0, **opts):
        """Build the ROH operators from a periodic unit cell and this object.

        ``n_matrix`` splits the matrix if ``partition`` is omitted.  ``opts`` are constructor keywords."""
        if partition is None:
            partition = split_matrix_partitions(cell, cell.phase, n_matrix, matrix, seed)
        return cls(ReducedOrderHomogenization(cell, partition), Gc, ell, **opts)

    def copy(self):
        """Independent state, shared offline operators."""
        o = ROHPhaseFieldCell(self.roh, self.Gc, self.ell, self.model, tuple(np.unique(self.roh.phase_of[self.damaging])),
                              self.k, self.split)
        o.damaging = self.damaging.copy()
        o.damage, o.H = self.damage.copy(), self.H.copy()
        o.strain, o.stress = self.strain.copy(), self.stress.copy()
        o.eps, o.mu, o.tangent = self.eps.copy(), self.mu.copy(), self.tangent.copy()
        return o

    def reset(self):
        """Virgin state, operators kept."""
        self.damage[:] = self.H[:] = 0.0
        self.strain[:] = self.stress[:] = 0.0
        self.eps[:] = self.mu[:] = 0.0
        self.tangent = self.roh.C_eff.copy()

    def _proj(self, eps):
        n, nc = self.roh.n_part, self.roh.nc
        P = np.broadcast_to(np.eye(nc), (n, nc, nc)).copy()
        if self.split != "amor":
            return P
        Ivol = np.zeros((6, 6))
        Ivol[:3, :3] = 1.0 / 3.0
        for a in np.flatnonzero(self.damaging):
            if eps[a, :3].sum() < 0:
                P[a] = np.eye(6) - Ivol
        return P

    def _psi(self, eps):
        psi = np.einsum("ai,aij,aj->a", eps, self.roh.C_part, eps) * 0.5
        if self.split != "amor":
            return psi
        out = psi.copy()
        for a in np.flatnonzero(self.damaging):
            kappa, G = self.roh._kappa_mu(a)
            tr = eps[a, :3].sum()
            dev = eps[a].copy()
            dev[:3] -= tr / 3.0
            ee = dev[:3] @ dev[:3] + 0.5 * (dev[3:] @ dev[3:])
            out[a] = 0.5 * kappa * max(tr, 0.0) ** 2 + G * ee
        return out

    def _from_H(self, H):
        Gc, ell = self.Gc, self.ell
        if self.model == "AT2":
            return 2 * H / (Gc / ell + 2 * H + 1e-300)
        Hc = 3 * Gc / (16 * ell)
        return np.where(H > Hc, 1.0 - Hc / np.maximum(H, 1e-300), 0.0)

    def _linear(self, E, g, P):
        """Partition strains, eigenstrains, ``σ̄`` and ``dσ̄/dE`` at fixed ``g`` and projectors ``P``."""
        roh, n, nc = self.roh, self.roh.n_part, self.roh.nc
        fac = 1.0 - g
        M = np.eye(n * nc)
        for a in range(n):
            for b in range(n):
                if fac[b] == 0.0:
                    continue
                M[a * nc:(a + 1) * nc, b * nc:(b + 1) * nc] -= roh.D[a, b] @ (fac[b] * P[b])
        rhs = np.einsum("aij,j->ai", roh.A, E).ravel()
        eps = np.linalg.solve(M, rhs).reshape(n, nc)
        mu = np.einsum("a,aij,aj->ai", fac, P, eps)
        sig = np.einsum("aij,aj->ai", roh.C_part, eps - mu)
        sigbar = (roh.c[:, None] * sig).sum(axis=0)
        deps = np.linalg.solve(M, roh.A.reshape(n * nc, nc)).reshape(n, nc, nc)
        tang = np.zeros((nc, nc))
        for a in range(n):
            dmu = fac[a] * P[a] @ deps[a]
            tang += roh.c[a] * (roh.C_part[a] @ (deps[a] - dmu))
        return eps, mu, sigbar, 0.5 * (tang + tang.T)

    def _at_damage(self, E, damage):
        """Linear response at prescribed ``E`` and ``damage`` (history is not used)."""
        g = np.ones(self.roh.n_part)
        g[self.damaging] = (1.0 - damage[self.damaging]) ** 2 + self.k
        guess = np.einsum("aij,j->ai", self.roh.A, E)
        return self._linear(E, g, self._proj(guess))

    def _stagger(self, E, damage, H):
        """Damage iterations at prescribed ``E``.  Returns ``(eps, mu, σ̄, tangent, damage, H)``."""
        d, eps = damage.copy(), np.einsum("aij,j->ai", self.roh.A, E)
        for _ in range(40):
            g = np.ones(self.roh.n_part)
            g[self.damaging] = (1.0 - d[self.damaging]) ** 2 + self.k
            eps, mu, sigbar, tang = self._linear(E, g, self._proj(eps))
            d_new = d.copy()
            d_new[self.damaging] = self._from_H(np.maximum(H, self._psi(eps))[self.damaging])
            if np.max(np.abs(d_new - d)) <= 1e-12:
                d = d_new
                break
            d = d_new
        else:
            raise RuntimeError("damage iteration did not settle")
        return eps, mu, sigbar, tang, d, np.maximum(H, self._psi(eps))

    def step(self, strain=None, stress=None):
        """Advance to the given macroscopic ``strain`` (``nan`` = stress-driven).  Returns ``(strain, stress)``."""
        nc = self.roh.nc
        E = np.full(nc, np.nan) if strain is None else np.asarray(strain, float)
        S = np.zeros(nc) if stress is None else np.asarray(stress, float)
        if E.shape != (nc,) or S.shape != (nc,):
            raise ValueError("strain and stress need %d components" % nc)
        free = np.isnan(E)
        E = np.where(free, self.strain, E)
        d, H = self.damage.copy(), self.H.copy()
        sig = self.stress
        for _ in range(25):
            d0 = d.copy()
            if free.any():
                _, _, sig0, K = self._at_damage(np.where(free, 0.0, E), d)
                Kff = K[np.ix_(free, free)]
                rhs = S[free] - sig0[free]
                try:
                    E[free] = np.linalg.solve(Kff, rhs)
                except np.linalg.LinAlgError:
                    E[free] = np.linalg.lstsq(Kff, rhs, rcond=None)[0]
            eps, mu, sig, tang, d, Hn = self._stagger(E, d, H)
            if np.max(np.abs(d - d0)) <= 1e-12 and (not free.any() or np.max(np.abs(sig[free] - S[free])) <= 1e-8 * (np.abs(sig).max() + 1e-12)):
                H = Hn
                break
            H = Hn
        self.eps, self.mu, self.damage, self.H = eps, mu, d, H
        self.strain, self.stress, self.tangent = E.copy(), sig, tang
        return self.strain, self.stress

    def run(self, strains, stress=None):
        """``step`` through a sequence of macroscopic strains.  Returns ``(strain, stress)``, one row per entry."""
        out = [self.step(s, stress) for s in np.asarray(strains, float)]
        return np.array([o[0] for o in out]), np.array([o[1] for o in out])

    def element_damage(self):
        """Damage of each element (the value of its partition)."""
        return self.damage[self.roh.partition]

    def fields(self):
        """Local element averages from the stored influence functions: ``strain``, ``stress``, ``damage``, macros."""
        roh = self.roh
        eps = np.einsum("eij,j->ei", roh.A_el, self.strain) + np.einsum("ebij,bj->ei", roh.P_el, self.mu)
        sig = np.einsum("eij,ej->ei", roh.C_part[roh.partition], eps - self.mu[roh.partition])
        return {"strain": eps, "stress": sig, "damage": self.element_damage(),
                "macro_strain": self.strain.copy(), "macro_stress": self.stress.copy()}
