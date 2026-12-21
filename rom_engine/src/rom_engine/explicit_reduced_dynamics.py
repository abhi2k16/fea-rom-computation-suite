# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
explicit_reduced_dynamics.py -- central-difference time stepping of a subdomain with a reduced acceleration (item 155).

For a subdomain with n DOFs, mass matrix M (diagonal vector or matrix), a basis Phi (n x m) and external / internal
forces f_ext, f_int, the reduced acceleration is

    a = Phi [Phi^T M Phi]^-1 Phi^T (f_ext - f_int),

where the small m x m matrix Phi^T M Phi is factored once and applied only through n x m and m x m products (never
an n x n product). Two ways to supply the internal force:

  * ``f_int(u)``: the exact internal force of the subdomain (``mode="full"``, state u in R^n);
  * ``f_int_reduced(q)``: the projected internal force Phi^T f_int, e.g. ``ECSW.reduced_force`` (``mode="reduced"``,
    state q in R^m, u = Phi q): no n-vector is formed per step.

``stable_step`` returns the central-difference stability limit 2 / omega_max of the reduced model, which is larger than
that of the full subdomain when the basis excludes its stiffest modes. ``step_operations`` counts the multiplications
per step: reduction can ADD work in an explicit analysis (the projection costs about 2 n m), so compare with the
element work saved before expecting a speed-up.

References (methods in this module are adopted from):
  - J. Selvaraj, S. R. Hallett (2024), explicit adaptive reduced-order modelling of delamination (reduced
    acceleration Phi [Phi^T M Phi]^-1 Phi^T (f_ext - f_int))
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import time
import numpy as np
import scipy.linalg as sla

__all__ = ["ReducedExplicitIntegrator", "stable_step", "step_operations"]


def _mass_apply(M, X):
    M = np.asarray(M) if not hasattr(M, "dot") else M
    if getattr(M, "ndim", 2) == 1:
        return M[:, None] * X if X.ndim == 2 else M * X
    return M @ X


class ReducedExplicitIntegrator:
    """Explicit central-difference integrator with reduced acceleration (see module docstring).

    Parameters: ``Phi`` (n, m) basis, ``M`` mass (n,) diagonal or (n, n), ``f_ext(t)`` external force callable
    (n-vector; or (m-vector Phi^T f_ext) with ``f_ext_reduced=True``), and one of ``f_int`` (mode "full") or
    ``f_int_reduced`` (mode "reduced")."""

    def __init__(self, Phi, M, f_ext, *, f_int=None, f_int_reduced=None, f_ext_reduced=False):
        if (f_int is None) == (f_int_reduced is None):
            raise ValueError("ReducedExplicitIntegrator: give exactly one of f_int and f_int_reduced")
        self.Phi = np.asarray(Phi, float)
        self.M = M
        self.f_ext = f_ext
        self.f_int = f_int
        self.f_int_reduced = f_int_reduced
        self.f_ext_reduced = bool(f_ext_reduced)
        self.mode = "full" if f_int is not None else "reduced"
        self.Mq = self.Phi.T @ _mass_apply(M, self.Phi)
        self._chol = sla.cho_factor(0.5 * (self.Mq + self.Mq.T))     # factored once

    def acceleration(self, x, t):
        """Acceleration of the state ``x`` (u in mode "full", q in mode "reduced") at time t."""
        if self.mode == "full":
            fe = self.f_ext(t)
            rhs = (np.asarray(fe) if self.f_ext_reduced else self.Phi.T @ fe) - self.Phi.T @ self.f_int(x)
            return self.Phi @ sla.cho_solve(self._chol, rhs)
        fe = self.f_ext(t)
        rhs = (np.asarray(fe) if self.f_ext_reduced else self.Phi.T @ fe) - self.f_int_reduced(x)
        return sla.cho_solve(self._chol, rhs)

    def to_reduced(self, u):
        """Mass-orthogonal coordinates q = (Phi^T M Phi)^-1 Phi^T M u of a subdomain vector."""
        return sla.cho_solve(self._chol, self.Phi.T @ _mass_apply(self.M, np.asarray(u, float)))

    def run(self, x0, v0, dt, n_steps, t0=0.0):
        """Central difference from ``x0``, ``v0``; returns ``(X, info)`` with X (n_steps+1, len(x0)) the state history
        (u or q) and ``info = {"seconds", "dt", "n_steps"}``. The state must lie in span(Phi) for the full mode to be
        consistent with the reduced one."""
        x = np.asarray(x0, float).copy()
        v = np.asarray(v0, float).copy()
        t_start = time.perf_counter()
        a = self.acceleration(x, t0)
        x_prev = x - dt * v + 0.5 * dt ** 2 * a
        X = np.zeros((n_steps + 1, len(x)))
        X[0] = x
        for k in range(n_steps):
            a = self.acceleration(x, t0 + k * dt)
            x_next = 2.0 * x - x_prev + dt ** 2 * a
            x_prev, x = x, x_next
            X[k + 1] = x
        return X, {"seconds": time.perf_counter() - t_start, "dt": dt, "n_steps": n_steps}


def stable_step(K, M, Phi=None):
    """Central-difference stability limit ``2 / omega_max`` with omega^2 the largest eigenvalue of M^-1 K, for the full
    subdomain (``Phi=None``) or the reduced model (K, M projected on ``Phi``)."""
    K = np.asarray(K, float)
    Md = np.diag(np.asarray(M, float)) if np.ndim(M) == 1 else np.asarray(M, float)
    if Phi is not None:
        Phi = np.asarray(Phi, float)
        K, Md = Phi.T @ K @ Phi, Phi.T @ Md @ Phi
    w = sla.eigh(0.5 * (K + K.T), 0.5 * (Md + Md.T), eigvals_only=True)
    return float(2.0 / np.sqrt(max(w[-1], 1e-300)))


def step_operations(n, m, element_ops, reduced=True):
    """Multiplications per time step. Full lumped step: ``element_ops`` (internal force) + ``n`` (division by the
    lumped mass) + ``3 n`` (update). Reduced step with an n-vector force: ``element_ops`` + ``2 n m`` (project the
    force and expand the acceleration) + ``m^2`` (triangular solves) + ``3 n``. With a projected force from
    hyper-reduction pass the hyper-reduced ``element_ops`` and ``n = m``-sized states are used by the caller
    (``mode="reduced"`` costs ``element_ops + m^2 + 3 m``)."""
    if not reduced:
        return {"element": element_ops, "projection": 0, "solve": n, "update": 3 * n,
                "total": element_ops + 4 * n}
    proj, solve, upd = 2 * n * m, m * m, 3 * n
    return {"element": element_ops, "projection": proj, "solve": solve, "update": upd,
            "total": element_ops + proj + solve + upd}
