# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
greedy.py -- weak-greedy reduced-basis training for
frequency.FrequencyROM: instead of training a POD-on-FRF-snapshots
basis from a fixed (e.g. uniform) grid of frequencies, ADAPTIVELY pick
which frequencies to full-order-solve at, spending that (expensive)
budget where the current basis is actually weak.

The algorithm (see the design notes in docs/ for the research background): start from a small seed set of
frequencies, then repeatedly (1) evaluate a CHEAP error indicator across every untried candidate frequency, (2)
full-order-solve ONLY at the worst-indicated one and add it to the training set, (3) rebuild the basis, (4) repeat
until the worst indicated error is small enough or a basis-size budget is reached. This concentrates expensive
full-order solves near resonances (where a frequency response is hardest to represent) instead of wasting them on
the flat regions of a uniform grid.

The error indicator: this iteration's FrequencyROM versus the PREVIOUS iteration's, both evaluated (cheaply --
reduced queries only, no full-order solve) at every untried candidate -- FrequencyROM.hierarchical_error_indicator().
This is the standard weak-greedy hierarchical construction (Hain et al.): the previous iteration's model is built
from less information (it predates the most recently selected snapshot), so "how much did the last real snapshot
change the prediction at this candidate" is a reasonable proxy for "how much would the NEXT snapshot change it",
under the usual (unverified, but standard) assumption that error decreases roughly monotonically as snapshots are
added. It is used INSTEAD OF a certified coercivity-bound estimator because the literature documents the
coercivity-bound approach as weak near resonance, precisely where this loop most needs a reliable signal. The first
iteration has no previous model to compare against, so it falls back to FrequencyROM.residual_norm() (the efficient
exact residual).

This module is deliberately NOT specific to any one FrequencyROM
construction detail beyond from_MCK()'s signature -- the greedy LOOP
itself (evaluate indicator, pick worst, solve, extend, repeat) is a
generic pattern that a future affine.py material-parameter greedy
trainer could reuse with a different error indicator and full-order
solver, not implemented here but noted as a natural generalization.

References (methods in this module are adopted from):
  - G. Rozza, D. B. P. Huynh, A. T. Patera (2008), "Reduced basis approximation and a posteriori error estimation for affinely parametrized elliptic coercive partial differential equations", Arch. Comput. Methods Eng. 15(3)
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np

from .energy_bound import EnergyErrorBound
from .frequency import FrequencyROM, _components, real_columns, solve_frequencies
from .pod import PodBasis


def greedy_train_frequency_basis(training_omegas, M, K, F, C=None, rayleigh=None,
                                  n_seed=3, tol=1e-4, max_modes=30, *,
                                  real=False, indicator="hierarchical", K_ref=None,
                                  components=None, theta_func=None):
    """Weak-greedy construction of a POD-on-FRF-snapshots basis for
    FrequencyROM.

    Parameters
    ----------
    training_omegas : array-like of float
        The CANDIDATE pool of frequencies (rad/s) the greedy loop is
        allowed to choose from -- typically a fine grid spanning the
        band of interest. Full-order solves only ever happen at
        frequencies actually SELECTED from this pool, never at every
        candidate (that's the whole point).
    M, K : ndarray (n_dof, n_dof)
        Mass and stiffness.
    F : ndarray (n_dof,)
        Load vector (matching FrequencyROM.frequency_response()'s
        fixed-load assumption).
    C : ndarray (n_dof, n_dof), optional
        Explicit damping matrix (general 3-term case).
    rayleigh : (alpha, beta) tuple, optional
        Proportional damping (2-term collapse). At most one of C /
        rayleigh should be given, matching FrequencyROM.from_MCK().
    n_seed : int
        Number of initial (evenly spaced through training_omegas)
        frequencies to seed the training set with, before the
        adaptive loop starts picking. The first ADAPTIVE selection
        (after the seed) always uses the residual-norm fallback (no
        "previous" model exists yet); every selection after that uses
        the hierarchical indicator.
    tol : float
        Stop once the worst indicator (relative to the current model's
        own response norm at that candidate) across all untried
        candidates falls below this.
    max_modes : int
        Hard cap on basis size regardless of tol -- a runaway-training
        safety limit.  With ``real=True`` it limits the number of full SOLVES, each of which brings two columns.
    real : bool
        True: train with the damping and use the real and the imaginary part of every solution as two real columns.
        False (as before): with ``rayleigh`` the training solves leave the damping out, with ``C`` they are complex.
    indicator : "hierarchical" or "residual"
        "residual": the residual of the current model, measured in the energy norm of ``K_ref`` and divided by the
        energy norm of the reduced solution.  Below the first frequency that the basis does not represent it is close to the
        relative error itself (see energy_bound.py), so ``tol`` then has a meaning.
    K_ref : matrix, optional
        Symmetric positive definite stiffness for the energy norm; default ``K``.  Needed with ``components``.
    components, theta_func :
        A(omega) = sum of theta_q(omega) * components[q], for stiffness or damping that depends on the frequency;
        M and K may be None then.

    Matrices may be dense or scipy sparse; sparse ones are factorised once per selected frequency.

    Returns
    -------
    (basis, history) : (PodBasis, list of (omega, indicator, method))
        basis is the final fitted PodBasis (built from every selected
        frequency, at full available rank up to max_modes). history
        records every SELECTED frequency in order, together with the
        indicator value that justified selecting it and which
        indicator ("hierarchical" or "residual_fallback") was used --
        kept so a caller can audit/plot which frequencies the loop
        actually chose (e.g. confirming they cluster near a resonance),
        the direct claim this module's test suite checks.
    """
    if indicator not in ("hierarchical", "residual"):
        raise ValueError("indicator must be 'hierarchical' or 'residual'")
    parts, theta = _components(M, K, C=C, rayleigh=rayleigh, components=components, theta_func=theta_func)
    train = (parts, theta) if real or rayleigh is None else _components(M, K)
    if K_ref is None:
        if K is None:
            raise ValueError("give K_ref together with components")
        K_ref = K
    F = np.asarray(F)
    training_omegas = np.asarray(training_omegas, dtype=float)
    if len(training_omegas) < n_seed + 1:
        raise ValueError("training_omegas needs more points than n_seed, so there's "
                          "something left for the greedy loop to choose from")
    solved = {}

    def _rom_from(omegas):
        for om in omegas:
            if om not in solved:
                x = solve_frequencies([om], *train, F)
                solved[om] = real_columns(x) if real else x
        S = np.hstack([solved[om] for om in omegas])
        basis = PodBasis().fit(S, n_modes=None if real else min(len(omegas), max_modes), energy_threshold=1 - 1e-15 if real else None)
        return basis, FrequencyROM(parts, theta, basis.V)

    def _residuals(basis):
        est = EnergyErrorBound(parts, theta, basis.V, F, K_ref, factor=_residuals.factor)
        _residuals.factor = est.factor
        return np.array([est.residual(om) / max(est.energy(om), 1e-300) for om in remaining])
    _residuals.factor = None

    seed_idx = np.linspace(0, len(training_omegas) - 1, n_seed).astype(int)
    selected = list(training_omegas[seed_idx])
    remaining = [om for i, om in enumerate(training_omegas) if i not in set(seed_idx)]

    basis, rom_curr = _rom_from(selected)
    rom_prev = None   # no earlier model yet -- first iteration falls back
    history = []

    while remaining and len(selected) < max_modes:
        if indicator == "residual":
            method = "residual"
            rel_indicators = _residuals(basis)
        elif rom_prev is None:
            method = "residual_fallback"
            F_norm = max(np.linalg.norm(F), 1e-30)
            rel_indicators = np.array([
                rom_curr.residual_norm(om, F) / F_norm for om in remaining
            ])
        else:
            method = "hierarchical"
            indicators = np.array([
                rom_curr.hierarchical_error_indicator(om, F, comparison_rom=rom_prev)
                for om in remaining
            ])
            scales = np.array([
                np.linalg.norm(rom_curr.frequency_response([om], F)[0])
                for om in remaining
            ])
            rel_indicators = indicators / np.maximum(scales, 1e-30)

        worst_local = int(np.argmax(rel_indicators))
        worst_omega = remaining[worst_local]
        worst_val = float(rel_indicators[worst_local])
        history.append((worst_omega, worst_val, method))

        if worst_val < tol:
            break

        selected.append(worst_omega)
        remaining.pop(worst_local)
        rom_prev = rom_curr
        basis, rom_curr = _rom_from(selected)

    return basis, history
