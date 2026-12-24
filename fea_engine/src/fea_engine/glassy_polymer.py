# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Epoxy and other glassy polymers: relaxation that speeds up with stress and depends on pressure.

A generalised Maxwell material whose time constants all shrink by the same factor ``a`` (Eyring)::

    tau_i -> a tau_i,    a = x / sinh(x),    x = s_eff / sigma_0
    s_eff = sqrt(3) (sqrt(J2) + alpha I1) / (1 + sqrt(3) alpha)            (equal to the stress in uniaxial tension)

At low stress it is linear viscoelastic (``viscoelasticity.py``).  At high stress it flows, so that yielding, its dependence on
speed and creep all follow from one set of time constants.  Only the shape change relaxes; the volume change is elastic.  With
``alpha > 0`` tension speeds the relaxation up and compression slows it down.  Strain is recoverable if ``g_inf > 0``.

Use ``GlassyPolymerMaterial`` as a material of ``ViscoplasticStructure`` and ``ViscoplasticCell``.  There ``p`` holds ``-ln a``: 0 = as at
rest, 2.3 = ten times faster.  Small strains.

Each step solves one scalar equation per Gauss point for ``a`` at the end of the step (first-order accurate, stable, exact
tangent, not symmetric if ``alpha`` is not 0).

References (methods in this module are adopted from)
----------------------------------------------------
- Eyring (1936) J. Chem. Phys. 4:283 (stress-activated flow).
- Tervoort, Klompen & Govaert (1996) J. Rheol. 40:779 (several relaxation times with one stress-dependent factor).
- Govaert, Timmermans & Brekelmans (2000) J. Eng. Mater. Technol. 122:177 (glassy polymers, pressure dependence).
- Drucker & Prager (1952) Q. Appl. Math. 10:157 (combination of J2 and I1).
"""
from __future__ import annotations

import numpy as np

from .viscoelasticity import MaxwellMaterial
from .viscoplasticity import _DEV, _M, _W

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["GlassyPolymerMaterial"]


class GlassyPolymerMaterial:
    """``E, nu``: response to a sudden small load.  ``prony``: list of ``(g, tau)``, fractions of the shear modulus and time constants
    at rest.  ``sigma_0``: stress that speeds relaxation up by about ``e`` for each multiple.  ``alpha``: influence of pressure.
    ``a_T``: temperature shift, multiplies all times."""

    def __init__(self, E, nu, prony, sigma_0, alpha=0.0, a_T=1.0):
        self.E, self.nu, self.sigma_0, self.alpha = float(E), float(nu), float(sigma_0), float(alpha)
        self.g, self.tau = (np.array([p[i] for p in prony], float) for i in (0, 1))
        self.tau = self.tau * a_T
        if (self.g < 0).any() or self.g.sum() > 1 + 1e-12 or (self.tau <= 0).any() or sigma_0 <= 0 or alpha < 0:
            raise ValueError("fractions must be positive and add up to at most 1; times and sigma_0 positive; alpha not negative")
        self.G, self.K = self.E / (2 * (1 + self.nu)), self.E / (3 * (1 - 2 * self.nu))
        self.g_inf = max(1.0 - self.g.sum(), 0.0)

    @classmethod
    def from_decades(cls, E, nu, slope, g_inf, sigma_0, alpha=0.13, decades=range(-3, 17), a_T=1.0):
        """One time constant per decade (``10**d`` for ``d`` in ``decades``) with fractions proportional to ``exp(slope * i)`` that add
        up to ``1 - g_inf``.  Only ``E, slope, g_inf, sigma_0`` need to be fitted.  ``alpha = 0.13`` was found for two epoxies."""
        w = np.exp(slope * np.arange(len(decades)))
        return cls(E, nu, list(zip((1 - g_inf) * w / w.sum(), 10.0 ** np.array(decades, float))), sigma_0, alpha, a_T)

    @property
    def C(self):
        return MaxwellMaterial._iso(self.K, self.G)

    def linear(self):
        """The linear viscoelastic material it becomes at low stress (needs ``g_inf > 0``)."""
        return MaxwellMaterial.isotropic(self.E, self.nu, [(g, 0.0, t) for g, t in zip(self.g, self.tau)])

    def virgin(self, N):
        """State: total strain, ``-ln a``, stress-like strain of every branch."""
        return np.zeros((N, 6)), np.zeros(N), np.zeros((N, len(self.g), 6))

    def driving_stress(self, sig):
        J = np.sqrt(np.maximum(0.5 * (np.square(sig - (sig @ _M)[:, None] / 3 * _M) @ _W), 0.0))
        return np.sqrt(3) * (J + self.alpha * (sig @ _M)) / (1 + np.sqrt(3) * self.alpha)

    def _log_shift(self, s):
        """``ln a`` and its derivative with respect to the driving stress."""
        x = np.maximum(s, 0.0) / self.sigma_0
        small = x < 1e-3
        y = np.where(small, 1.0, x)
        ln = np.where(small, -x * x / 6, np.log(2 * y) - y - np.log1p(-np.exp(-2 * y)))
        return ln, np.where(small, -x / 3, 1 / y - 1 / np.tanh(y)) / self.sigma_0

    def update(self, eps, state, dt):
        """Implicit step: ``(sigma, tangent, new_state)`` for total strains ``eps (N, 6)``."""
        old, lam0, e0 = state
        N, press = len(eps), self.K * (eps @ _M)
        dev, d = eps @ _DEV, (eps - old) @ _DEV                                  # stress-like deviators

        def branches(lam):
            r = dt / self.tau * np.exp(np.minimum(lam, 700.0))[:, None]              # lam = -ln a
            E = np.exp(-r)
            tiny = r < 1e-6
            q = np.where(tiny, 1.0, r)
            c = np.where(tiny, 1 - r / 2, -np.expm1(-q) / q)
            dc = np.where(tiny, -0.5 * r, E - c)                                 # r * d c / d r
            e = E[:, :, None] * e0 + c[:, :, None] * d[:, None, :]
            de = -(r * E)[:, :, None] * e0 + dc[:, :, None] * d[:, None, :]          # d e / d lam
            return c, e, de

        def stress(lam):
            c, e, de = branches(lam)
            s = 2 * self.G * (self.g_inf * dev + np.einsum("i,nij->nj", self.g, e)) + press[:, None] * _M
            return s, 2 * self.G * np.einsum("i,nij->nj", self.g, de), c, e

        def flow(sig):
            t = sig - (sig @ _M)[:, None] / 3 * _M
            J = np.sqrt(np.maximum(0.5 * (t * t) @ _W, 1e-300))
            return np.sqrt(3) * (t * _W / (2 * J)[:, None] + self.alpha * _M) / (1 + np.sqrt(3) * self.alpha)
        lam, lo, hi = lam0.copy(), np.zeros(N), np.full(N, np.inf)
        for _ in range(100):                                                    # h(lam) = lam + ln a(stress(lam)) increases
            sig, ds, c, e = stress(lam)
            ln, dln = self._log_shift(self.driving_stress(sig))
            h = lam + ln
            slope = 1 + dln * np.einsum("nj,nj->n", flow(sig), ds)
            lo, hi = np.where(h < 0, lam, lo), np.where(h > 0, lam, hi)
            new = lam - h / np.maximum(slope, 1e-12)
            mid = np.where(np.isfinite(hi), 0.5 * (lo + np.where(np.isfinite(hi), hi, 0.0)), 2 * lam + 1)
            new = np.where((new >= lo) & (new <= hi), new, mid)
            done = np.abs(new - lam) <= 1e-12 * (1 + lam)
            lam = np.where(done, lam, new)
            if done.all():
                break
        sig, ds, c, e = stress(lam)
        _, dln = self._log_shift(self.driving_stress(sig))
        n = flow(sig)
        G = self.G * (self.g_inf + c @ self.g)
        T = 2 * G[:, None, None] * _DEV + self.K * np.outer(_M, _M)
        dlam = -dln[:, None] * np.einsum("ni,nij->nj", n, T) / (1 + dln * np.einsum("nj,nj->n", n, ds))[:, None]
        return sig, T + ds[:, :, None] * dlam[:, None, :], (np.array(eps), lam, e)
