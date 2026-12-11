# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""exact_step.py -- closed-form enforced-displacement (STEP) identification of an EXACTLY cubic reduced force, one force
evaluation per polynomial term and no least squares (after the original STEP of Muravyov and Rizzi 2003; see also Tiso,
Karamooz Mahdiabadi and Marconi 2021, Section 4.5.5.1).

WHEN TO USE IT. For a von Karman / Marguerre-type structure (or any model whose strain energy is a quartic polynomial
of the displacements), the reduced restoring force F(q) = V^T f_int(V q) -- or the exactly condensed transverse force of
`membrane_condensation.ExactMembraneCondensation` -- is a cubic polynomial in q. Its coefficients then follow EXACTLY
from F at a fixed set of enforced displacements, with no sampling design, no regression and no large design matrix.
`nonlinear_rom.EnforcedDisplacementROM` (sampled states + least squares) and `enhanced_enforced_displacement_rom`
(tangent probes + least squares) cover the general, not exactly cubic case; for an exactly cubic force this module is
cheaper (the number of evaluations equals the number of terms), uses O(m * terms) memory instead of a (samples x terms)
design matrix, and reproduces F to round-off.

THE FORMULAS. Work in scaled coordinates q = a * xi (a_i a typical amplitude of coordinate i) with the linear part
A' = K_r diag(a) known exactly. With e_i the unit vectors and P_i(s) = A'_i s + B_ii s^2 + C_iii s^3:
    singles  F(+e_i), F(-e_i):                     B_ii = (F+ + F-)/2,        C_iii = (F+ - F-)/2 - A'_i
    pairs    R(s, t) = F(s e_i + t e_j) - P_i(s) - P_j(t) at (+,+), (-,-), (+,-):
             B_ij = (R++ + R--)/2,   S = (R++ - R--)/2 = C_iij + C_ijj,   D = R+- + B_ij = C_ijj - C_iij
    triples  C_ijk = F(e_i + e_j + e_k) - P_i(1) - P_j(1) - P_k(1) - (pair parts of ij, ik, jk)
2m + 3 m(m-1)/2 + m(m-1)(m-2)/6 evaluations = the number of quadratic plus cubic terms. The result is returned as a
`nonlinear_rom.PolynomialModalROM` (coefficients of F_nl = F - K_r q in its monomial order), so it plugs into
everything that consumes that class.

LIMITATIONS. Exactness needs an exactly cubic force: for a general (e.g. corotational) model the identification is an
interpolation through these particular states and should be checked with `heldout_error`. Scaled amplitudes that are
too small lose digits to cancellation; amplitudes of the order of the expected response are appropriate.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

from itertools import combinations, combinations_with_replacement

import numpy as np

from .nonlinear_rom import PolynomialModalROM


def exact_cubic_step(force_fn, K_r, scales):
    """Identify the cubic reduced force F(q) = K_r q + F_nl(q) exactly from enforced displacements.

    Parameters
    ----------
    force_fn : callable(q) -> (m,) total reduced restoring force at reduced coordinates q (linear part included).
    K_r : (m, m) reduced linear stiffness, the exact linear part of force_fn.
    scales : (m,) positive probe amplitude of each coordinate (q_i = scales_i at a unit enforced displacement).

    Returns
    -------
    model : PolynomialModalROM with `coeffs` set (F_nl only); `model.n_evaluations` records the force evaluations.
    """
    K_r = np.asarray(K_r, float)
    a = np.asarray(scales, float)
    m = K_r.shape[0]
    if a.shape != (m,) or np.any(a <= 0):
        raise ValueError("scales must be a positive (m,) array")
    Ap = K_r * a[None, :]
    E = np.eye(m)
    count = [0]

    def F(xi):
        count[0] += 1
        return np.asarray(force_fn(a * xi), float)

    quad, cub = {}, {}
    for i in range(m):
        fp, fm = F(E[i]), F(-E[i])
        quad[(i, i)] = 0.5 * (fp + fm)
        cub[(i, i, i)] = 0.5 * (fp - fm) - Ap[:, i]
    single = lambda i, s: Ap[:, i] * s + quad[(i, i)] * s ** 2 + cub[(i, i, i)] * s ** 3
    for i, j in combinations(range(m), 2):
        R = lambda s, t: F(s * E[i] + t * E[j]) - single(i, s) - single(j, t)
        rpp, rmm, rpm = R(1, 1), R(-1, -1), R(1, -1)
        quad[(i, j)] = 0.5 * (rpp + rmm)
        S, D = 0.5 * (rpp - rmm), rpm + quad[(i, j)]
        cub[(i, j, j)], cub[(i, i, j)] = 0.5 * (S + D), 0.5 * (S - D)
    pair = lambda i, j: quad[(i, j)] + cub[(i, i, j)] + cub[(i, j, j)]
    for i, j, k in combinations(range(m), 3):
        cub[(i, j, k)] = (F(E[i] + E[j] + E[k]) - single(i, 1) - single(j, 1) - single(k, 1)
                          - pair(i, j) - pair(i, k) - pair(j, k))
    model = PolynomialModalROM(m)
    rows = [quad[t] / np.prod(a[list(t)]) for t in combinations_with_replacement(range(m), 2)]
    rows += [cub[t] / np.prod(a[list(t)]) for t in combinations_with_replacement(range(m), 3)]
    model.coeffs = np.array(rows)
    model.n_evaluations = count[0]
    return model


def heldout_error(model, force_fn, K_r, scales, n_states=100, seed=101):
    """Largest relative error ||K_r q + F_nl(q) - F(q)|| / ||F(q)|| over states q = scales * xi, xi uniform in [-1, 1]."""
    rng = np.random.default_rng(seed)
    a = np.asarray(scales, float)
    K_r = np.asarray(K_r, float)
    worst = 0.0
    for _ in range(n_states):
        q = a * (2 * rng.random(len(a)) - 1)
        f = np.asarray(force_fn(q), float)
        worst = max(worst, float(np.linalg.norm(K_r @ q + model.force(q) - f) / np.linalg.norm(f)))
    return worst
