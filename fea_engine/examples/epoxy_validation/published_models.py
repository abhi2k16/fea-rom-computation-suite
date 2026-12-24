# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Uniaxial models with the parameters published by Guedes & Morais (2025) for SR 1500 / SD 2503 epoxy, MPa and s.

They are used to rebuild the measured curves, which the paper shows only as figures.  The paper lists the error of every model
for every test, so for each test the model with the smallest error is taken.

References (methods in this module are adopted from)
----------------------------------------------------
- R. M. Guedes, J. L. Morais (2025) Materials 18:404, doi 10.3390/ma18020404, CC BY 4.0 (Tables 1-11, eqs. 1-14).
"""
import numpy as np

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"


def g0(s):
    return 5.6433e-3 * s + 0.93703


def g2(s):
    return 6.5884e-3 * s + 0.96047


def schapery_creep(t, stress, D0=3.543e-4, D1=2.570e-5, n=0.17):
    strain, step, mid = g0(stress) * D0 * stress, np.diff(g2(stress) * stress), 0.5 * (t[1:] + t[:-1])
    for i in range(1, len(t)):
        strain[i] += D1 * np.sum((t[i] - mid[:i]) ** n * step[:i])
    return strain


def schapery_relaxation(t, strain, D0=3.543e-4, D1=2.570e-5, n=0.17):
    s, f, mid = np.zeros(len(t)), np.zeros(len(t)), 0.5 * (t[1:] + t[:-1])
    for i in range(1, len(t)):
        old, c, x = D1 * np.sum((t[i] - mid[:i - 1]) ** n * np.diff(f[:i])), D1 * (t[i] - mid[i - 1]) ** n, s[i - 1]
        for _ in range(30):
            r = g0(x) * D0 * x + old + c * (g2(x) * x - f[i - 1]) - strain[i]
            x -= r / (D0 * (g0(x) + 5.6433e-3 * x) + c * (g2(x) + 6.5884e-3 * x))
        s[i], f[i] = x, g2(x) * x
    return s


# Table 10 prints the two pairs of constants under swapped symbols; -22952 and 2662 MPa belong to stress = a eps^2 + b eps.
_a, _b = -22952.0, 2662.0
_k, _tau = np.array([6.7199e-3, 1.4547e-3, 1.3459e-4, 5.5475e-5]), np.array([2.0, 20.0, 200.0, 2000.0])


def rabotnov(t, strain=None, stress=None):
    """Stress for a strain history or strain for a stress history."""
    F, s, x = np.zeros(4), np.zeros(len(t)), np.zeros(len(t))
    for i in range(1, len(t)):
        a = np.exp(-(t[i] - t[i - 1]) / _tau)
        c = 0.5 * _k * _tau * (1 - a)
        if stress is None:
            s[i] = (_a * strain[i] ** 2 + _b * strain[i] - (a * F).sum() - c.sum() * s[i - 1]) / (1 + c.sum())
        else:
            s[i] = stress[i]
        F = a * F + c * (s[i] + s[i - 1])
        x[i] = s[i] + F.sum()
    return s if stress is None else (-_b + np.sqrt(_b ** 2 + 4 * _a * x)) / (2 * _a)


def norton_bailey_steps(levels, dwell, t):
    """Strain hardening under increasing stress steps, times ``t`` after the start of each step."""
    A, m, n, E, X, out = 1.5909e-5, 0.08324, -0.83, 2772.0, 0.0, []
    for s in levels:
        c = (A * np.exp(m * s) / (n + 1)) ** (1 / (n + 1))
        out.append(s / E + (X + c * t) ** (n + 1))
        X += c * dwell
    return np.concatenate(out)
