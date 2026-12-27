# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Loewner fit for viscous damping, full displacement of modal models, operator inference with known modes."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest
from scipy.linalg import eigh

import test_operator_inference as toi
from fea_fixtures import clamped_clamped_nonlinear_beam_system
from rom_engine import LoewnerROM, MembraneBasis, full_displacement, static_remainder
from rom_engine.nonlinear_rom import AppliedLoadStrategy, PolynomialModalROM
from rom_engine.operator_inference import infer_contact_operators

F = np.array([10.0, 23.0, 24.0, 40.0])
Z = np.array([0.005, 0.01, 0.03, 0.08])


def response(f):
    w, wn = 2 * np.pi * np.asarray(f)[:, None], 2 * np.pi * F
    return np.sum(np.array([1.0, 0.6, -0.8, 2.0]) / (wn ** 2 - w ** 2 + 2j * Z * wn * w), axis=1)


def test_loewner_is_exact_for_viscous_damping_with_few_samples():
    f = np.random.default_rng(0).uniform(5, 45, 8)
    rom = LoewnerROM.fit_damped(2 * np.pi * f[:4], 2 * np.pi * f[4:], response(f[:4]), response(f[4:]), order=8)
    np.testing.assert_allclose(rom.f, F, rtol=1e-6)
    np.testing.assert_allclose(rom.eta, Z, rtol=1e-4)
    assert rom.singular_values[7] > 0
    with pytest.raises(ValueError):
        rom.reconstruct_mode_shapes(np.ones((2, 4)))


def test_loewner_uses_many_noisy_samples():
    f = np.linspace(5, 45, 160); x = response(f); rng = np.random.default_rng(1)
    x = x + 1e-3 * abs(x) * (rng.standard_normal(160) + 1j * rng.standard_normal(160))
    rom = LoewnerROM.fit_damped(2 * np.pi * f[::2], 2 * np.pi * f[1::2], x[::2], x[1::2], order=8)
    np.testing.assert_allclose(rom.f, F, rtol=2e-3)
    np.testing.assert_allclose(rom.eta, Z, atol=3e-3)
    with pytest.raises(ValueError):
        LoewnerROM.fit_damped([1.0, 2.0], [2.0, 3.0], [1, 1], [1, 1])


def test_static_remainder_and_stretching_improve_the_displacement():
    d = clamped_clamped_nonlinear_beam_system(n_elem=16, n_modes=3); V, M, free = d["V"], d["M_ff"], list(d["free_dofs"]); lam = (2 * np.pi * d["freq_hz"]) ** 2
    s = AppliedLoadStrategy((-3.0, 3.0), 0.01, 40, np.random.default_rng(0)); _, q, fnl, W = s.generate(V, M, d["freq_hz"], d["mode_shape_peaks"], d["fom_solver"], return_snapshots=True)
    ice, mem = PolynomialModalROM(3).fit(q, fnl), MembraneBasis().fit(V, q, W); f = np.zeros(len(V)); f[free.index(8 * 3 + 1)] = 1.0
    K = np.asarray(d["K"])[np.ix_(free, free)]; rem = static_remainder(np.linalg.solve(K, f), V, lam, V.T @ f); P = 5000.0; u = np.asarray(d["fom_solver"](P * f)); p, ok = ice.predict(F_ext=P * V.T @ f, Lambda=lam)
    err = lambda y: np.linalg.norm(y - u) / np.linalg.norm(u)
    assert ok and err(full_displacement(V, p, mem, rem, P)) < 0.2 * err(V @ p)
    np.testing.assert_allclose(full_displacement(V, np.array([p, 0 * p]), mem, rem, [P, 0.0])[0], full_displacement(V, p, mem, rem, P))


def test_known_modes_make_operator_inference_robust_to_noise():
    K, M = toi.system(); I = np.setdiff1d(np.arange(toi.N), toi.BND); Kii, Mii = K[np.ix_(I, I)], M[np.ix_(I, I)]; w2, P = eigh(Kii, Mii); Phi = P[:, :toi.R]; Psi = -np.linalg.solve(Kii, K[np.ix_(I, toi.BND)])
    U, A, G = toi.training_data(K, M, np.linalg.qr(Phi)[0]); A = A + 1e-2 * abs(A).max() * np.random.default_rng(1).standard_normal(A.shape); err = []
    for kw in ({}, dict(omega2=w2[:toi.R])):
        m = infer_contact_operators(U, A, G, toi.BND, Phi, Psi, **kw); ref = m.T.T @ K @ m.T; err.append(np.linalg.norm(m.K - ref) / np.linalg.norm(ref))
    assert err[1] < 0.3 * err[0] and m.info["spd"]
    np.testing.assert_allclose(m.K[2:, 2:], np.diag(w2[:toi.R]))
    with pytest.raises(ValueError):
        infer_contact_operators(U, A, G, toi.BND, Phi, Psi, omega2=w2[:3])
