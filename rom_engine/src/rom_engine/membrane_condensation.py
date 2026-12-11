# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""membrane_condensation.py -- exact full-order static condensation of the in-plane (membrane) DOFs of a thin
structure against a reduced TRANSVERSE basis: the in-plane field is slaved to the transverse shape by solving the
full-order in-plane equilibrium, so no reduced coordinates are spent on membrane motion.

RELATION TO THE OTHER MEMBRANE TREATMENTS. `slow_fast.SlowFastROM` condenses REDUCED membrane coordinates (modal
derivatives or dual modes) against reduced bending coordinates; `membrane_expansion.MembraneBasis` recovers the membrane
field of an ICE ROM after the fact from a fitted quadratic map. Here the condensation is done on the FULL-ORDER
in-plane DOFs, so its accuracy does not depend on a membrane basis at all.

THE IDEA. Split the free DOFs into in-plane a and transverse t (w and section rotations), u = (a, t), and keep only a
transverse basis T: t = T eta. For a von Karman / Marguerre shallow shell the in-plane internal force is AFFINE in a
for fixed t, with the constant stiffness K_aa of the linear model:
        f_a(a, t) = K_aa a + f_a(0, t),
so in-plane equilibrium f_a = 0 is solved EXACTLY by one linear solve,
        a*(eta) = -K_aa^-1 f_a(0, T eta),
and the reduced restoring force F(eta) = T^T f_t(a*(eta), T eta) is the exactly condensed one (a cubic polynomial in
eta for those models; identify it with `exact_step.exact_cubic_step`). For a model whose in-plane force is not affine
in a (e.g. corotational), `max_iter > 1` iterates a <- a - K_aa^-1 f_a(a, t) (modified Newton with the constant K_aa).
Linearised: a = -Z eta with Z = K_aa^-1 K_at T, giving
        K_red = T^T (K_tt - K_ta K_aa^-1 K_at) T            (the Schur complement; exact linear condensation)
        M_red = T^T M_tt T + Z^T M_aa Z                      (kinetic energy of the linearly slaved in-plane field)
The second mass term restores the linear frequencies that static condensation alone raises slightly (the in-plane
field moves with the transverse motion and carries inertia).

INPUTS are plain arrays and callables on the free DOFs (no fea_engine objects): K, M (dense or scipy.sparse),
f_int(u) -> internal force, and the in-plane DOF selection. T is M_tt-orthonormalised in order (Gram-Schmidt), and
directions whose remaining M_tt-norm falls below `keep_tol` times their original norm are dropped.

LIMITATIONS. Exactness of the one-solve slaving needs the affine in-plane force above; in-plane inertia is included
only linearly (the quadratic part of the slaved field contributes no mass); the condensation assumes the in-plane
motion is quasi-static relative to the retained transverse motion (true for thin structures whose membrane frequencies
lie far above the retained band).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

import numpy as np
import scipy.sparse as sps
from scipy.sparse.linalg import splu


def _sub(A, rows, cols):
    if sps.issparse(A):
        return A.tocsr()[rows][:, cols]
    return np.asarray(A)[np.ix_(rows, cols)]


def _dense(A):
    return A.toarray() if sps.issparse(A) else np.asarray(A)


class ExactMembraneCondensation:
    """Exactly condensed transverse ROM of a thin structure (see the module docstring).

    Parameters
    ----------
    K, M : (n, n) linear stiffness (tangent at u = 0) and mass on the free DOFs.
    f_int : callable(u) -> (n,) internal force on the free DOFs.
    inplane : boolean mask (n,) or integer indices of the in-plane DOFs; all other DOFs are transverse.
    basis : (n, r) full free-DOF vectors (only their transverse rows are used) or (n_t, r) transverse vectors.
    keep_tol : relative M_tt-norm below which a basis direction is dropped as dependent.
    max_iter, tol : in-plane equilibrium iterations (1 = the exact one-solve slaving of an affine in-plane force).
    """

    def __init__(self, K, M, f_int, inplane, basis, keep_tol=1e-3, max_iter=1, tol=1e-10):
        n = K.shape[0]
        mask = np.zeros(n, bool)
        mask[np.asarray(inplane)] = True
        self.n, self.ia, self.it = n, np.where(mask)[0], np.where(~mask)[0]
        self.f_int, self.max_iter, self.tol = f_int, int(max_iter), float(tol)
        Kaa = _sub(K, self.ia, self.ia)
        self._lu = splu(sps.csc_matrix(Kaa))
        self.Kat = _sub(K, self.ia, self.it)
        self.Kta = _sub(K, self.it, self.ia)
        self.Ktt = _sub(K, self.it, self.it)
        self.Mtt = _sub(M, self.it, self.it)
        self.Maa = _sub(M, self.ia, self.ia)
        B = np.asarray(basis, float)
        B = B[self.it] if B.shape[0] == n else B
        T, kept = np.zeros((len(self.it), 0)), []
        for j in range(B.shape[1]):
            v = B[:, j].copy()
            nrm0 = np.sqrt(v @ (self.Mtt @ v))
            for _ in range(2):
                v -= T @ (T.T @ (self.Mtt @ v))
            nrm = np.sqrt(v @ (self.Mtt @ v))
            if nrm0 > 0 and nrm > keep_tol * nrm0:
                T = np.column_stack([T, v / nrm])
                kept.append(j)
        self.T, self.kept = T, kept
        KatT = np.asarray(self.Kat @ T)
        self.Z = self._lu.solve(KatT)
        K_red = T.T @ np.asarray(self.Ktt @ T) - KatT.T @ self.Z
        self.K_red = 0.5 * (K_red + K_red.T)
        self.M_inplane = self.Z.T @ np.asarray(self.Maa @ self.Z)
        M_red = T.T @ np.asarray(self.Mtt @ T) + self.M_inplane
        self.M_red = 0.5 * (M_red + M_red.T)
        self.n_inplane_solves = 0

    @property
    def size(self):
        return self.T.shape[1]

    def field(self, eta):
        """Full free-DOF field (a*(eta), T eta) with the in-plane part in equilibrium."""
        u = np.zeros(self.n)
        u[self.it] = self.T @ np.asarray(eta, float)
        for _ in range(self.max_iter):
            ra = self.f_int(u)[self.ia]
            self.n_inplane_solves += 1
            u[self.ia] -= self._lu.solve(ra)
            if self.max_iter > 1 and np.linalg.norm(self.f_int(u)[self.ia]) <= self.tol * max(np.linalg.norm(ra), 1e-300):
                break
        return u

    def linear_field(self, eta):
        """Linearly slaved field (a = -Z eta, T eta)."""
        u = np.zeros(self.n)
        u[self.it] = self.T @ np.asarray(eta, float)
        u[self.ia] = -self.Z @ np.asarray(eta, float)
        return u

    def force(self, eta):
        """Exactly condensed reduced restoring force T^T f_t(a*(eta), T eta) (linear part included)."""
        return self.T.T @ self.f_int(self.field(eta))[self.it]

    def project(self, u):
        """Reduced coordinates of a free-DOF state: the M_tt-orthogonal projection of its transverse part."""
        return self.T.T @ (self.Mtt @ np.asarray(u, float)[self.it])

    def frequencies_hz(self, inertia=True):
        """Linear natural frequencies of the condensed model (with or without the in-plane inertia term)."""
        from scipy.linalg import eigh
        M = self.M_red if inertia else self.M_red - self.M_inplane
        return np.sqrt(np.maximum(eigh(self.K_red, M, eigvals_only=True), 0.0)) / (2 * np.pi)
