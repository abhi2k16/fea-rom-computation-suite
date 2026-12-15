# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
test_rom_diagnostics.py -- validates rom_engine.rom_diagnostics on a fixed-fixed chain of unit masses joined by
springs with a cubic stiffening term (force k*d + k3*d^3 per spring), whose reduced force is exactly cubic on any basis.

  1. The three components add up to the total error to round-off, and the mass-norm Pythagoras relation
     ||total||^2 = ||representability||^2 + ||in-span||^2 holds at every instant.
  2. A surrogate identified exactly (closed-form STEP of the projected force) gives a force component at round-off.
  3. On the complete basis the representability and dynamics components vanish (RK4 is invariant under the linear
     change of coordinates).
  4. A truncated basis with a perturbed surrogate gives positive representability and force components, and the
     telescoping identity also holds for a nonlinear output.
  5. model_returns="total", wrapping a bare force model, and the refusals (torch path, mismatched shapes).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import copy

import numpy as np
import pytest
from scipy.linalg import eigh

from rom_engine import (IntrusiveNonlinearROM, SurrogateForceROM, decompose_rom_error,
                        exact_cubic_step)

N, K_LIN, K_CUB = 10, 1.0, 50.0
DT, N_STEPS = 0.05, 400


def _diff_matrix(n):
    D = np.zeros((n + 1, n))
    for s in range(n + 1):
        if s < n:
            D[s, s] = 1.0
        if s > 0:
            D[s, s - 1] = -1.0
    return D


D = _diff_matrix(N)


def f_int(u):
    d = D @ u
    return D.T @ (K_LIN * d + K_CUB * d ** 3)


def tangent(u):
    d = D @ u
    return D.T @ np.diag(K_LIN + 3.0 * K_CUB * d ** 2) @ D


M = np.eye(N)
C = np.zeros((N, N))
K0 = tangent(np.zeros(N))
_, PHI = eigh(K0, M)                      # mass-normalised modes, ascending frequency


def zero_load(t):
    return np.zeros(N)


def _rom(V):
    return IntrusiveNonlinearROM(V, M, C, f_int, zero_load, tangent_fn=tangent)


U0 = 0.2 * PHI[:, 0] + 0.12 * PHI[:, 1] + 0.05 * PHI[:, 4]


@pytest.fixture(scope="module")
def reference():
    full = _rom(np.eye(N))
    _, q, _ = full.integrate_rk4(U0, np.zeros(N), DT, N_STEPS)
    return q                                # identity basis: q = u


@pytest.fixture(scope="module")
def truncated():
    V = PHI[:, :3]
    g = _rom(V)
    model = exact_cubic_step(g.reduced_internal_force, g.K_r, scales=0.1 * np.ones(3))
    return g, model


def test_identity_and_pythagoras(reference, truncated):
    g, model = truncated
    bad = copy.deepcopy(model)
    bad.coeffs = bad.coeffs * 1.3
    dec = decompose_rom_error(g, SurrogateForceROM(g, bad), reference, DT, integrator="rk4")
    assert dec.identity_residual < 1e-13
    assert dec.pythagoras_residual < 1e-12
    r = dec.relative_rms
    assert r["total"] ** 2 == pytest.approx(r["representability"] ** 2 + r["in_span"] ** 2, rel=1e-10)
    assert r["in_span"] <= r["dynamics"] + r["force"] + 1e-14


def test_exact_surrogate_has_no_force_error(reference, truncated):
    g, model = truncated
    dec = decompose_rom_error(g, SurrogateForceROM(g, model), reference, DT, integrator="rk4")
    assert dec.relative_rms["force"] < 1e-10
    assert dec.relative_rms["representability"] > 1e-3      # three modes cannot carry the cubic coupling


def test_complete_basis_has_no_representability_or_dynamics_error(reference):
    g = _rom(PHI)
    model = exact_cubic_step(g.reduced_internal_force, g.K_r, scales=0.1 * np.ones(N))
    dec = decompose_rom_error(g, model, reference, DT, integrator="rk4")
    assert dec.relative_rms["representability"] < 1e-12
    assert dec.relative_rms["dynamics"] < 1e-10
    assert dec.relative_rms["force"] < 1e-10


def test_truncated_perturbed_surrogate_and_outputs(reference, truncated):
    g, model = truncated
    bad = copy.deepcopy(model)
    bad.coeffs = bad.coeffs * 1.3
    out = lambda U: np.stack([U[:, 2] ** 2, (D @ U.T).T[:, 0]], axis=1)   # nonlinear and linear outputs
    dec = decompose_rom_error(g, bad, reference, DT, integrator="newton_newmark", output_fn=out)
    assert dec.relative_rms["force"] > 1e-3
    assert dec.relative_rms["representability"] > 1e-3
    assert dec.modal_rms["force"].shape == (3,)
    y = dec.outputs["histories"]
    assert np.max(np.abs((y["fe"] - y["surrogate"]) - (y["fe"] - y["projected"]) - (y["projected"] - y["galerkin"])
                         - (y["galerkin"] - y["surrogate"]))) < 1e-14
    hist = dec.component_history("force", reference)
    assert hist.shape == reference.shape
    assert np.allclose(hist, (dec.q_g - dec.q_s) @ g.V.T)
    assert "identity residual" in dec.summary()


def test_total_convention_matches_nonlinear_convention(reference, truncated):
    g, model = truncated

    class Total:
        def force(self, q):
            return g.K_r @ q + model.force(q)

        def jacobian(self, q):
            return g.K_r + model.jacobian(q)

    a = decompose_rom_error(g, SurrogateForceROM(g, model), reference, DT, integrator="newton_newmark")
    b = decompose_rom_error(g, SurrogateForceROM(g, Total(), model_returns="total"), reference, DT,
                            integrator="newton_newmark")
    assert np.allclose(a.q_s, b.q_s, atol=1e-12)


def test_finite_difference_jacobian_fallback(truncated):
    g, model = truncated

    class NoJac:
        def force(self, q):
            return model.force(q)

    s = SurrogateForceROM(g, NoJac())
    q = np.array([0.05, -0.03, 0.02])
    assert np.allclose(s.reduced_tangent(q), g.K_r + model.jacobian(q), atol=1e-7)


def test_refusals(reference, truncated):
    g, model = truncated
    s = SurrogateForceROM(g, model)
    with pytest.raises(NotImplementedError):
        s.integrate_rk4_torch(np.zeros(3), np.zeros(3), DT, 1)
    with pytest.raises(ValueError):
        decompose_rom_error(g, s, reference[:, :5], DT)
    with pytest.raises(ValueError):
        decompose_rom_error(g, SurrogateForceROM(_rom(PHI[:, :2]), model), reference, DT)
    with pytest.raises(TypeError):
        SurrogateForceROM(object(), model)
    with pytest.raises(ValueError):
        decompose_rom_error(g, s, reference, DT, norm="l1")
