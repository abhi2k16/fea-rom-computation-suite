# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Material input for anisotropic phase-field fracture: plies with in-plane fibres and direction-dependent toughness.

``PhaseFieldFE(..., C=orthotropic_stiffness(...), A=fibre_tensor(...), split="he")`` models a crack inside one ply.
Axes: 1 = fibre, 2 = in-plane transverse, 3 = z (thickness); ``angle`` in degrees from x to the fibre.

The surface energy of a crack with unit normal ``n`` is ``Gc sqrt(n.A.n)``.  This second-order form is always convex:
it favours one direction smoothly and has no forbidden directions, so a crack approaches the fibre direction as the
ratio grows but need not follow it exactly.

References (methods in this module are adopted from)
----------------------------------------------------
- Teichtmeister, Kienle, Aldakheel & Keip (2017) Int. J. Non-Linear Mech. 97:1 (structural tensor).
- He & Shao (2019) J. Appl. Mech. 86:041005 (energy split, in ``phase_field.py``).
- Cotterell & Rice (1980) Int. J. Fract. 16:155 (stress intensity factors of a small kink).
- Takei, Roman, Bico, Hamm & Melo (2013) Phys. Rev. Lett. 110:144301 (largest G / Gc for a direction-dependent toughness).
"""
from __future__ import annotations

import numpy as np

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["orthotropic_stiffness", "fibre_tensor", "surface_energy", "kink_angle"]


def orthotropic_stiffness(E1, E2, E3, G12, nu12, nu13, nu23, angle=0.0):
    """4x4 stiffness for ``(eps_xx, eps_yy, eps_zz, gamma_xy)`` of a ply with fibres at ``angle`` degrees in the plane.

    Use it for plane strain and plane stress; ``PhaseFieldFE`` condenses it as needed."""
    S = np.array([[1 / E1, -nu12 / E1, -nu13 / E1], [-nu12 / E1, 1 / E2, -nu23 / E2], [-nu13 / E1, -nu23 / E2, 1 / E3]])
    C = np.zeros((4, 4))
    C[:3, :3], C[3, 3] = np.linalg.inv(S), G12
    if np.linalg.eigvalsh(S)[0] <= 0 or G12 <= 0:
        raise ValueError("the elastic constants do not give a positive definite stiffness")
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    # strain components in the ply axes from those in x, y (engineering shear)
    T = np.array([[c * c, s * s, 0, c * s], [s * s, c * c, 0, -c * s], [0, 0, 1, 0], [-2 * c * s, 2 * c * s, 0, c * c - s * s]])
    return T.T @ C @ T


def fibre_tensor(angle, ratio):
    """Tensor ``A`` for which a crack along the fibres costs ``Gc`` and one across the fibres ``ratio * Gc``.

    ``angle``: degrees from x to the fibre in the plane (2x2 tensor), or a vector along the fibre in 3-D (3x3 tensor, for
    ``PhaseFieldFE3D``)."""
    if ratio <= 0:
        raise ValueError("ratio must be positive")
    if np.ndim(angle):
        f = np.asarray(angle, float) / np.linalg.norm(angle)
    else:
        f = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    return np.eye(len(f)) + (ratio ** 2 - 1.0) * np.outer(f, f)


def surface_energy(direction, A, Gc=1.0):
    """Energy per area of a straight crack running at ``direction`` degrees: ``Gc sqrt(n.A.n)``."""
    t = np.radians(np.asarray(direction, float))
    n = np.stack([-np.sin(t), np.cos(t)], axis=-1)
    return Gc * np.sqrt(np.einsum("...i,ij,...j->...", n, np.asarray(A, float), n))


def kink_angle(K_II_over_K_I, A, crack_angle=0.0):
    """``(direction, load factor)`` of a small kink, both from Griffith's criterion with direction-dependent toughness.

    The kink takes the direction that needs the least load, i.e. the largest ``G(kink) / Gc(direction)``.  Isotropic
    elasticity; ``G`` of the kink from the first-order formulas of Cotterell & Rice, accurate to a few per cent for kinks
    up to about 40 degrees.  The load factor is relative to straight growth of a mode I crack with toughness ``Gc``."""
    t = np.radians(np.linspace(-85.0, 85.0, 34001))
    c1, c3, s1, s3 = np.cos(t / 2), np.cos(1.5 * t), np.sin(t / 2), np.sin(1.5 * t)
    r = float(K_II_over_K_I)
    k1 = 0.25 * (3 * c1 + c3) - 0.75 * r * (s1 + s3)
    k2 = 0.25 * (s1 + s3) + 0.25 * r * (c1 + 3 * c3)
    G = np.where(k1 > 0, k1 ** 2 + k2 ** 2, 0.0) / surface_energy(crack_angle + np.degrees(t), A)
    i = int(np.argmax(G))
    return float(crack_angle + np.degrees(t[i])), float(1.0 / np.sqrt(G[i]))
