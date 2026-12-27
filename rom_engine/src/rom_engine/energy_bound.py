# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
energy_bound.py -- residual and certified error bound of a frequency-domain reduced model in the energy norm.

    A(w) x = F,     A(w) = sum_q theta_q(w) A_q     (complex symmetric),     x_r = V q,  V^T A(w) V q = V^T F

The error e = x - x_r is measured by ||e||^2 = e^H K e with a symmetric positive definite stiffness K, and the residual
r = F - A x_r by the dual norm ||r||^2 = r^H K^-1 r.  In the Euclidean norm the stiffest deformation of the mesh dominates; in
the energy norm the residual is nearly equal to the error wherever the stiffness dominates over inertia.

The bound.  Let V be K-orthonormal and contain all modes of (K, M) with a frequency below ``omega_next``.  Take a subspace L of V
that also contains these modes, and split the error e = L a + h with h K-orthogonal to L.  Then h is also M-orthogonal to the modes,
so h^H M h <= ||h||^2 / omega_next^2, and

    Re h^H A(w) h >= alpha ||h||^2,     alpha = 1 - w^2 / omega_next^2.

With Z(w) the part of A L outside L (in K-orthonormal coordinates) and A_L = L^T A L, Galerkin orthogonality gives
a = -A_L^-1 Z^T h and

    ||h|| <= ||r|| / (alpha - kappa),   kappa = ||Z A_L^-1 Z^T||,     ||e|| <= ||h|| sqrt(1 + ||A_L^-1 Z^T||^2).

Every choice of L gives a bound; ``bound`` takes the smallest over a few sizes, the modes followed by the first columns of the basis.
Conditions: A(w) is complex symmetric; Re A(w) - (K - w^2 M) has no negative eigenvalue (true for A = K + i w C - w^2 M with real C, and
for a frequency-dependent stiffness that is nowhere softer than in K); alpha > kappa.  Otherwise the bound is infinite.
All matrices of size n are used once, offline; one query costs a few products of small matrices.

References (methods in this module are adopted from)
----------------------------------------------------
- K. Veroy, C. Prud'homme, D. V. Rovas, A. T. Patera (2003), A posteriori error bounds for reduced-basis approximation of parametrized
  noncoercive and nonlinear elliptic partial differential equations, AIAA paper 2003-3847 (dual norm of the residual, stability factor).
- A. Buhr, C. Engwer, M. Ohlberger, S. Rave (2014), A numerically stable a posteriori error estimator for reduced basis approximations of
  elliptic equations, arXiv:1407.8005 (orthonormal basis for the residual).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp


def energy_orthonormal(S, K, against=None, tol=1e-10):
    """Columns with the span of ``S`` that are orthonormal in the inner product of ``K`` (and K-orthogonal to the K-orthonormal
    columns ``against``).  Columns that are dependent up to ``tol`` of their size are dropped."""
    out = np.zeros((S.shape[0], 0)) if against is None else against
    skip = out.shape[1]
    size = np.sqrt(np.maximum(np.einsum("ij,ij->j", S, K @ S), 0.0))
    for j in np.flatnonzero(size > 0):
        v = S[:, j] / size[j]
        for _ in range(3):
            v = v - out @ (out.T @ (K @ v))
        d = np.sqrt(max(v @ (K @ v), 0.0))
        if d > tol:
            v = v / d
            v = v - out @ (out.T @ (K @ v))
            out = np.column_stack([out, v / np.sqrt(v @ (K @ v))])
    return out[:, skip:]


class EnergyErrorBound:
    """Reduced model of A(w) x = F with residual and error bound in the energy norm.

    Parameters
    ----------
    components, theta_func :
        A(w) = sum_q theta_q(w) A_q, dense or scipy sparse, symmetric (as for affine.AffineDecomposition).
    basis : (n, r) real array or fitted PodBasis
    F : (n,) real load vector
    K_ref : symmetric positive definite matrix of the energy norm
    modes : (n, m) array, optional
        All modes of (K_ref, M) below ``omega_next``.  They are added to the basis.  Without them only ``residual`` is available.
    omega_next : float, optional
        The first natural frequency of (K_ref, M) that is not among ``modes`` (rad/s).
    factor : optional
        Object with ``solve`` for K_ref, to be used again (attribute ``factor`` of an earlier instance).
    """

    def __init__(self, components, theta_func, basis, F, K_ref, modes=None, omega_next=None, factor=None):
        if (modes is None) != (omega_next is None):
            raise ValueError("give modes and omega_next together")
        from .frequency import sparse_factor
        V = np.asarray(getattr(basis, "V", basis))
        F = np.asarray(F)
        if np.iscomplexobj(V) or np.iscomplexobj(F):
            raise ValueError("basis and load must be real; see frequency.real_columns")
        K = K_ref.tocsr() if sp.issparse(K_ref) else np.asarray(K_ref, float)
        if factor is None:
            if sp.issparse(K):
                factor = sparse_factor(K)
            else:
                class factor:                                                 # noqa: N801  (a namespace with one function)
                    solve = staticmethod(lambda B, _c=la.cho_factor(K): la.cho_solve(_c, B))
        self.factor, self.theta_func, self.omega_next = factor, theta_func, omega_next
        self.V = energy_orthonormal(V if modes is None else np.column_stack([modes, V]), K)
        self.n_kept = 0 if modes is None else energy_orthonormal(np.asarray(modes), K).shape[1]
        r = self.V.shape[1]
        AV = [A @ self.V for A in components]
        self.reduced = [self.V.T @ B for B in AV]
        self.F_r = self.V.T @ F
        S = np.column_stack([F] + AV)
        Y = np.asarray(factor.solve(S))                                        # Riesz representatives K^-1 S
        Y = Y - self.V @ (self.V.T @ S)
        Q = energy_orthonormal(Y, K, against=self.V)
        R = Q.T @ S
        self.load_out, self.out = R[:, 0], [R[:, 1 + i * r:1 + (i + 1) * r] for i in range(len(AV))]

    def _parts(self, omega):
        theta = np.ravel(self.theta_func(omega))
        A = sum(t * B for t, B in zip(theta, self.reduced))
        Z = sum(t * B for t, B in zip(theta, self.out))
        return A, Z, np.linalg.solve(A, self.F_r)

    def solve(self, omega):
        """Coefficients q of the reduced solution V q."""
        return self._parts(omega)[2]

    def response(self, omegas, output):
        """Reduced response c^T x_r at each frequency; ``output`` = c (n,) or several rows (p, n)."""
        c = np.asarray(output) @ self.V
        return np.array([c @ self.solve(w) for w in np.atleast_1d(omegas)])

    def energy(self, omega):
        """Energy norm of the reduced solution."""
        return float(np.linalg.norm(self.solve(omega)))

    def residual(self, omega):
        """Dual norm of the residual: an estimate of the error, close to it where the stiffness dominates outside the basis."""
        A, Z, q = self._parts(omega)
        return float(np.linalg.norm(self.load_out - Z @ q))

    def bound(self, omega):
        """Upper bound of the energy norm of the error; ``inf`` where the conditions do not hold."""
        if self.omega_next is None:
            raise ValueError("a bound needs modes and omega_next")
        A, Z, q = self._parts(omega)
        alpha = 1.0 - (omega / self.omega_next) ** 2
        if alpha <= 0:
            return float("inf")
        m, r, best = self.n_kept, len(A), np.inf
        for l in np.unique(np.linspace(m, r, min(r - m, 7) + 1).astype(int)):
            Zl = np.vstack([A[l:, :l], Z[:, :l]])
            W = np.linalg.solve(A[:l, :l], Zl.T)
            kappa = np.linalg.norm(Zl @ W, 2)
            if kappa < alpha:
                best = min(best, np.sqrt(1.0 + np.linalg.norm(W, 2) ** 2) / (alpha - kappa))
        return float(best * np.linalg.norm(self.load_out - Z @ q)) if np.isfinite(best) else float("inf")
