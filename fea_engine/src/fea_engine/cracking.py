# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Material that softens and cracks: strength and toughness added to any material of ``viscoplasticity.py`` (crack band).

The stress of the undamaged material is limited by a strength that shrinks to zero while the material is being torn::

    sqrt(3 J2) + beta I1 <= (1 + beta) S(k),    beta = sqrt(3) alpha,    S = strength (1 - k / k_u)
    dk = (work done on the limited stress) / S                               (only while the limit is active)

``S`` is the strength in uniaxial tension.  ``k_u`` follows from the element size, so that the work after the peak, plus the elastic
energy stored at the peak, is ``toughness`` per crack area in opening and in sliding, whatever the mesh.  Pressure is always carried:
closed cracks can be pressed, and pressure adds sliding resistance.  Unloading goes to the state without elastic strain.

If the elements are much smaller than ``E toughness / strength^2`` the strength hardly drops over the usual strains and the material
behaves as if it flowed at constant stress.  In small cells the strength then matters and the toughness does not.

Limits: small strain; one damage variable for all directions; cracks follow the mesh to some extent.

References (methods in this module are adopted from)
----------------------------------------------------
- Bazant & Oh (1983) Mater. Struct. 16:155 (crack band: softening tied to the element size).
- Drucker & Prager (1952) Q. Appl. Math. 10:157 (strength that depends on pressure).
- Lemaitre & Chaboche (1990) Mechanics of Solid Materials, Cambridge University Press (damage acting on the undamaged stress).
- Melro, Camanho, Andrade Pires & Pinho (2013) Int. J. Solids Struct. 50:1897 (epoxy with softening between random fibres).
"""
from __future__ import annotations

from copy import copy

import numpy as np

from .homogenization import _stiffness
from .viscoplasticity import _M, _W

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["CrackingMaterial"]

_SMALLEST = 1e-3                                                                # share of the strength that is never lost


class CrackingMaterial:
    """``base``: ``GlassyPolymerMaterial``, ``ViscoplasticMaterial``, ``Material`` or 6x6 stiffness.  ``strength``: in uniaxial tension.
    ``toughness``: energy per crack area (MPa um = J/m2 for lengths in um).  ``alpha``: influence of pressure on the strength (0.13 for
    epoxies, 0 = none).  ``viscosity`` (time): extra strength ``viscosity * strength * dk / dt`` against sudden snapping.

    The element size is filled in by ``ViscoplasticStructure``, ``ViscoplasticCell`` and ``BondedCell``.  There ``p`` holds ``k``, the
    strain used for tearing."""

    def __init__(self, base, strength, toughness, alpha=0.13, viscosity=0.0):
        if min(strength, toughness) <= 0 or min(alpha, viscosity) < 0:
            raise ValueError("strength and toughness must be positive; alpha and viscosity not negative")
        self.base = base if hasattr(base, "update") else _stiffness(base)
        self.strength, self.toughness, self.alpha, self.viscosity = float(strength), float(toughness), float(alpha), float(viscosity)
        self.beta, self.k_u = np.sqrt(3) * self.alpha, None

    @property
    def C(self):
        return self.base.C if hasattr(self.base, "update") else self.base

    @property
    def nu(self):
        S = np.linalg.inv(self.C)
        return -S[0, 1] / S[0, 0]

    def sized(self, size):
        """Copy for points with the given element ``size`` (length)."""
        m, E = copy(self), 1 / np.linalg.inv(self.C)[0, 0]
        m.k_u = 2 * self.toughness / (self.strength * np.asarray(size, float)) - self.strength / E
        if np.min(m.k_u) <= 0:
            raise ValueError("elements too large for this toughness: they must be smaller than %.3g" % (2 * E * self.toughness / self.strength ** 2))
        return m

    def virgin(self, N):
        """State: that of the base material, ``k``, share of the stress still carried, distance to the limit, strain."""
        base = self.base.virgin(N) if hasattr(self.base, "update") else None
        return base, np.zeros(N), np.ones(N), np.full(N, -(1 + self.beta) * self.strength), np.zeros((N, 6))

    def update(self, eps, state, dt):
        """Implicit step: ``(sigma, tangent, new_state)`` for total strains ``eps (N, 6)``."""
        if self.k_u is None:
            raise ValueError("the element size is missing: use sized(size)")
        base, k0, r0, gap, old = state
        if base is None:
            sig, T, new = eps @ self.base, np.broadcast_to(self.base, (len(eps), 6, 6)), None
        else:
            sig, T, new = self.base.update(eps, base, dt)
        b, de, I1 = self.beta, eps - old, sig @ _M
        pull = (I1 > 0).astype(float)
        t = sig - I1[:, None] / 3 * _M
        J = np.sqrt(np.maximum(1.5 * (t * t) @ _W, 1e-300))
        dI = np.einsum("i,nij->nj", _M, T)
        X = t + (pull * I1 / 3)[:, None] * _M                                     # the part that tears; pressure is carried apart
        TX = T - ((1 - pull) / 3)[:, None, None] * _M[None, :, None] * dI[:, None, :]
        A = J + b * pull * I1
        dA = np.einsum("ni,nij->nj", 1.5 * t * _W / J[:, None], T) + (b * pull)[:, None] * dI
        push, dpush = -b * (1 - pull) * I1, -(b * (1 - pull))[:, None] * dI

        def limit(k):
            s = self.strength * (1 - k / self.k_u)
            low = s < _SMALLEST * self.strength
            return (1 + b) * np.where(low, _SMALLEST * self.strength, s), np.where(low, 0.0, -(1 + b) * self.strength / self.k_u)
        L0 = limit(k0)[0]
        over = r0 * A - L0 - push
        on = over > 0
        dover = r0[:, None] * dA - dpush
        A1 = np.where(on, A, 1.0)
        span = np.where(on, over - np.minimum(gap, 0.0), 1.0)
        part = np.where(on, over / span, 0.0)                                      # share of the step after the limit was reached
        dpart = (-np.minimum(gap, 0.0) / span ** 2)[:, None] * dover
        work = np.einsum("nj,nj->n", X, de)
        P = (1 + b) * work / A1
        dP = (1 + b) * ((np.einsum("ni,nij->nj", de, TX) + X) / A1[:, None] - (work / A1 ** 2)[:, None] * dA)
        tear = on & (P > 0)
        dk, ddk = np.where(tear, part * P, 0.0), np.where(tear[:, None], part[:, None] * dP + P[:, None] * dpart, 0.0)
        L, slope = limit(k0 + dk)
        if self.viscosity > 0 and dt > 0:
            c = (1 + b) * self.strength * self.viscosity / dt
            L, slope = L + c * dk, slope + c
        r = np.where(on, (L + push) / A1, r0)
        free = r >= r0
        r = np.where(free, r0, r)
        dr = np.where(free[:, None], 0.0, (slope[:, None] * ddk + dpush - r[:, None] * dA) / A1[:, None])
        k = k0 + dk
        out = r[:, None] * X + (sig - X)
        tangent = r[:, None, None] * TX + (T - TX) + X[:, :, None] * dr[:, None, :]
        return out, tangent, (new, k, r, r * A - limit(k)[0] - push, np.array(eps))
