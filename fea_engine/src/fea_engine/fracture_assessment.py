# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Assessment of cracked parts: formulas for the stress intensity factor K of common cracks, yielding at the crack tip, a check whether
K may be used at all, and the failure assessment diagram, which judges fracture and plastic collapse together.

For teaching and research.  Not a replacement for BS 7910, R6 or API 579.

The K formulas serve two purposes: a quick answer without a mesh, and a check of ``fracture.fracture_parameters``.  Each one states its
range and its accuracy, and gives a ``RuntimeWarning`` outside that range.  All arguments may be arrays.  Linear elastic material, mode I
(opening).  Any consistent units; with MPa and mm, K is in MPa sqrt(mm), and 1 MPa sqrt(m) = 31.62 MPa sqrt(mm).

Lengths, the same in all functions:

- ``a``: crack length from the surface, or HALF the length of a crack with two tips; depth of a surface, corner or embedded crack
  (embedded: half of its height).
- ``c``: half the length of a surface or embedded crack, length of a corner crack, along the plate.
- ``W``: FULL width of the plate.  ``t``: full thickness.
- ``phi``: angle on the front of an elliptical crack in radians: 0 on the axis of ``c`` (at the surface), pi/2 on the axis of ``a`` (deepest point).

References (methods in this module are adopted from)
----------------------------------------------------
- Newman & Raju (1981) NASA TM-83200 (embedded, surface and corner cracks in tension).
- Janssen, Zuidema & Wanhill (2002) Fracture Mechanics, 2nd ed., VSSD, Delft, Section 2.8 (collection with accuracies: Brown, Feddersen, Tada;
  test specimens, loaded hole).
- Tada, Paris & Irwin, The Stress Analysis of Cracks Handbook (centre crack and double edge crack in a strip).
- Folias (1965) Int. J. Fract. Mech. 1:104 (bulging of an axial crack in a pipe).
- Irwin (1958), Dugdale (1960) J. Mech. Phys. Solids 8:100, as given by Janssen et al., Chapter 3 (plastic zone, crack opening).
- R6 revision 3, as given by Janssen et al., Section 8.4, and BS 7910:2019, as given by Wijnen et al. (2025) (assessment curves, options 1 and 2;
  the standards themselves were not read).
- Glinka & Shen (1991) Eng. Fract. Mech. 40:1135 (form of the weight function; its constants for the edge crack are checked against the known K of uniform
  and linear stress).
- ASTM E399 (size rule 2.5 (K / yield)^2; the standard itself was not read).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq, minimize_scalar

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["k_centre_crack", "k_edge_crack", "k_double_edge_crack", "k_embedded_crack", "k_surface_crack", "k_corner_crack", "k_penny_crack",
           "k_loaded_hole_cracks", "k_pipe_axial_crack", "k_compact_tension", "k_bend_specimen", "k_dcb", "g_from_k", "k_from_g",
           "plastic_zone", "plastic_zone_shape", "crack_opening", "crack_opening_wide_plate", "k_with_yielding", "check_validity", "Validity",
           "yield_centre_crack", "yield_double_edge_crack", "yield_edge_crack", "yield_surface_crack", "yield_bend_specimen",
           "FailureDiagram", "Assessment", "k_from_stress", "secondary_shift", "Instability", "tearing_instability", "tearing_modulus", "tearing_modulus_yielded"]


def _array(*x):
    x = [np.asarray(v, float) for v in x]
    if any(np.any(v < 0) for v in x):
        raise ValueError("lengths must not be negative")
    return x


def _range(ok, name, text):
    if not np.all(ok):
        warnings.warn(f"{name}: outside the verified range ({text}); the accuracy is unknown", RuntimeWarning, stacklevel=3)


def _below(ok, text):
    if not np.all(ok):
        raise ValueError(text)


# ------------------------------------------------------------------ cracks through the thickness
def k_centre_crack(stress, a, W=None, formula="tada"):
    """Crack of length ``2 a`` in the middle of a plate in tension.

    ``W=None``: very wide plate, ``stress sqrt(pi a)``.  ``formula``: ``"tada"`` (usually given as 0.1%, for any ``a / W``), ``"feddersen"`` (0.3% for
    ``a / W <= 0.35``) or ``"brown"`` (0.5% for ``a / W <= 0.35``).  Also for a crack under internal pressure ``stress``."""
    a, = _array(a)
    K = np.asarray(stress, float) * np.sqrt(np.pi * a)
    if W is None:
        return K
    r = a / np.asarray(W, float)
    _below(2 * r < 1, "the crack must be shorter than the width: 2 a < W")
    if formula == "tada":
        return K * (1 - 0.025 * (2 * r) ** 2 + 0.06 * (2 * r) ** 4) / np.sqrt(np.cos(np.pi * r))
    if formula not in ("feddersen", "brown"):
        raise ValueError("formula must be 'tada', 'feddersen' or 'brown'")
    _range(r <= 0.35, "k_centre_crack", "a / W <= 0.35")
    return K / np.sqrt(np.cos(np.pi * r)) if formula == "feddersen" else K * (1 + 0.256 * r - 1.152 * r ** 2 + 12.2 * r ** 3)


def k_edge_crack(stress, a, W=None):
    """Crack of length ``a`` at one edge of a plate in tension whose ends can rotate (Brown, 0.5% for ``a / W <= 0.6``).

    ``W=None``: small crack, ``1.122 stress sqrt(pi a)``.  If the ends are clamped against rotation, K is smaller."""
    a, = _array(a)
    K = np.asarray(stress, float) * np.sqrt(np.pi * a)
    if W is None:
        return 1.122 * K
    r = a / np.asarray(W, float)
    _below(r < 1, "the crack must be shorter than the width: a < W")
    _range(r <= 0.6, "k_edge_crack", "a / W <= 0.6")
    return K * (1.122 - 0.231 * r + 10.55 * r ** 2 - 21.71 * r ** 3 + 30.382 * r ** 4)


def k_double_edge_crack(stress, a, W=None, formula="tangent"):
    """Two cracks of length ``a``, one at each edge of a plate in tension.  ``W=None``: small cracks.

    ``formula="tangent"``: ``(1 + 0.122 cos(pi a / W)^4) sqrt(W / (pi a) tan(pi a / W))``, for any ``a / W``.  ``"polynomial"``: the form printed by Janssen et
    al. with an accuracy of 0.5%.  The two differ by up to 1.8%.  Finite element results of this package, extrapolated to fine meshes for ``a / W`` from 0.1
    to 0.4, agree with the first within 0.7%; for ``a / W`` up to 0.3 they lie 1 to 1.5% below the second."""
    a, = _array(a)
    K = np.asarray(stress, float) * np.sqrt(np.pi * a)
    if W is None:
        return 1.122 * K
    r = a / np.asarray(W, float)
    _below(2 * r < 1, "the cracks must not meet: 2 a < W")
    if formula == "polynomial":
        return K * (1.122 - 1.122 * r - 0.82 * r ** 2 + 3.768 * r ** 3 - 3.04 * r ** 4) / np.sqrt(1 - 2 * r)
    if formula != "tangent":
        raise ValueError("formula must be 'tangent' or 'polynomial'")
    x = np.pi * np.maximum(r, 1e-12)
    return K * (1 + 0.122 * np.cos(x) ** 4) * np.sqrt(np.tan(x) / x)


def k_loaded_hole_cracks(stress, a, line_load=0.0, W=None):
    """Two cracks that start at a hole with a pin in it; ``a`` from the centre of the hole to the tip.

    ``line_load``: force of the pin per thickness, balanced by ``stress`` at one end of the plate (``stress W = line_load``).  Only for cracks much longer than the
    radius of the hole."""
    a, = _array(a)
    shape = 1.0 if W is None else k_centre_crack(1.0, a, W) / np.sqrt(np.pi * a)
    return shape * (0.5 * np.asarray(stress, float) * np.sqrt(np.pi * a) + np.asarray(line_load, float) / (2 * np.sqrt(np.pi * a)))


def k_pipe_axial_crack(pressure, a, R, t):
    """Crack of length ``2 a`` through the wall along a thin pipe of mean radius ``R`` under internal pressure.

    Hoop stress ``pressure R / t`` times the factor of Folias for the bulging of the crack faces, ``sqrt(1 + 1.255 x - 0.0135 x^2)`` with
    ``x = a^2 / (R t)``.  (The collection of Janssen et al. prints 1.225, a misprint.)  The fit turns around at ``x = 46``; it is an
    approximation for thin walls, ``t <= R / 10``."""
    a, R, t = _array(a, R, t)
    x = a ** 2 / (R * t)
    _below(x < 46.0, "the crack is too long for this formula: a^2 / (R t) < 46")
    _range(t <= 0.1 * R, "k_pipe_axial_crack", "t <= R / 10")
    return np.asarray(pressure, float) * R / t * np.sqrt(1 + 1.255 * x - 0.0135 * x ** 2) * np.sqrt(np.pi * a)


# ------------------------------------------------------------------ elliptical cracks
def _ellipse(a, c, phi):
    """Square root of pi a / Q and the angular function of an elliptical crack."""
    r = a / c
    q = np.where(r <= 1, r, 1 / r)
    s, co = np.sin(phi) ** 2, np.cos(phi) ** 2
    return r, np.sqrt(np.pi * a / (1 + 1.464 * q ** 1.65)), np.where(r <= 1, r ** 2 * co + s, co + s / r ** 2) ** 0.25


def _width(c, W, depth):
    return 1.0 if W is None else 1 / np.sqrt(np.cos(np.pi * c / W * np.sqrt(depth)))


def _shape_ok(r, depth, c, W, name, width=0.25):
    _below(depth < 1, "the crack must be smaller than the thickness")
    _range((r >= 0.2) & (r <= 2) & (depth <= 0.8), name, "0.2 <= a / c <= 2 and depth up to 0.8 of the thickness")
    if W is not None:
        _below(2 * c < W, "the crack must be shorter than the width: 2 c < W")
        _range(c / W < width, name, f"c / W < {width}")


def k_penny_crack(stress, a):
    """Circular crack of radius ``a`` inside a large body, tension perpendicular to it: ``2 stress sqrt(a / pi)`` (exact)."""
    a, = _array(a)
    return 2 * np.asarray(stress, float) * np.sqrt(a / np.pi)


def k_embedded_crack(stress, a, c, t, phi=np.pi / 2, W=None):
    """Elliptical crack of height ``2 a`` and length ``2 c`` in the middle of a plate of thickness ``t`` in tension (Newman & Raju 1981).

    Within about 5% of their finite element results for ``0.2 <= a / c <= 2`` and ``2 a / t <= 0.8``.  The influence of the width is an estimate."""
    a, c, t, phi = np.broadcast_arrays(*_array(a, c, t), np.asarray(phi, float))
    d = 2 * a / t                                                                                  # the report uses half the thickness
    r, root, f = _ellipse(a, c, phi)
    _shape_ok(r, d, c, W, "k_embedded_crack")
    M = np.where(r <= 1, 1.0, np.sqrt(1 / r)) + 0.05 / (0.11 + r ** 1.5) * d ** 2 + 0.29 / (0.23 + r ** 1.5) * d ** 4
    g = 1 - d ** 4 * np.sqrt(2.6 - 2 * d) / (1 + 4 * r) * np.abs(np.cos(phi))
    return np.asarray(stress, float) * root * M * g * f * _width(c, W, d)


def k_surface_crack(stress, a, c, t, phi=np.pi / 2, W=None):
    """Half-elliptical surface crack of depth ``a`` and length ``2 c`` in a plate of thickness ``t`` in tension (Newman & Raju 1981).

    Within about 5% of their finite element results for ``0.2 <= a / c <= 2`` and ``a / t <= 0.8``.  The largest K of a shallow crack is at the
    deepest point, that of a half circle at the surface: evaluate both, ``phi=[0, pi/2]``.  Width: an estimate."""
    a, c, t, phi = np.broadcast_arrays(*_array(a, c, t), np.asarray(phi, float))
    d = a / t
    r, root, f = _ellipse(a, c, phi)
    _shape_ok(r, d, c, W, "k_surface_crack")
    q, s = 1 / r, 1 - np.sin(phi)
    M = np.where(r <= 1, 1.13 - 0.09 * r + (-0.54 + 0.89 / (0.2 + r)) * d ** 2 + (0.5 - 1 / (0.65 + r) + 14 * np.maximum(1 - r, 0) ** 24) * d ** 4,
                 np.sqrt(q) * (1 + 0.04 * q) + 0.2 * q ** 4 * d ** 2 - 0.11 * q ** 4 * d ** 4)
    g = 1 + (0.1 + 0.35 * np.where(r <= 1, 1.0, q) * d ** 2) * s ** 2
    return np.asarray(stress, float) * root * M * g * f * _width(c, W, d)


def k_corner_crack(stress, a, c, t, phi=np.pi / 2):
    """Quarter-elliptical crack at a corner, ``a`` into the thickness ``t`` and ``c`` along the plate, tension (Newman & Raju 1981).

    Within about 6% of their finite element results inside the body for ``0.2 <= a / c <= 2`` and ``a / t <= 0.8``.  Where the front meets a surface the
    formula is up to 7% higher; the authors expect the finite element values to be too low there.  Wide plates only."""
    a, c, t, phi = np.broadcast_arrays(*_array(a, c, t), np.asarray(phi, float))
    d = a / t
    r, root, f = _ellipse(a, c, phi)
    _shape_ok(r, d, c, None, "k_corner_crack")
    q = 1 / r
    M = np.where(r <= 1, 1.08 - 0.03 * r + (-0.44 + 1.06 / (0.3 + r)) * d ** 2 + (-0.5 + 0.25 * r + 14.8 * np.maximum(1 - r, 0) ** 15) * d ** 4,
                 np.sqrt(q) * (1.08 - 0.03 * q) + 0.375 * q ** 2 * d ** 2 - 0.25 * q ** 2 * d ** 4)
    u = np.where(r <= 1, d, c / t) ** 2
    g = (1 + (0.08 + 0.4 * u) * (1 - np.sin(phi)) ** 3) * (1 + (0.08 + 0.15 * u) * (1 - np.cos(phi)) ** 3)
    return np.asarray(stress, float) * root * M * g * f


# ------------------------------------------------------------------ test specimens
def k_compact_tension(P, B, W, a):
    """Compact tension specimen: load ``P``, thickness ``B``, width ``W`` from the load line, crack ``a`` from the load line.  For ``0.2 <= a / W < 1``."""
    B, W, a = _array(B, W, a)
    r = a / W
    _below(r < 1, "the crack must be shorter than the width: a < W")
    _range(r >= 0.2, "k_compact_tension", "0.2 <= a / W < 1")
    return np.asarray(P, float) / (B * np.sqrt(W)) * (2 + r) * (0.886 + 4.64 * r - 13.32 * r ** 2 + 14.72 * r ** 3 - 5.6 * r ** 4) / (1 - r) ** 1.5


def k_bend_specimen(P, B, W, a, S=None):
    """Single edge notched specimen in three-point bending: load ``P``, thickness ``B``, depth ``W``, crack ``a``, span ``S`` (default and range: ``4 W``)."""
    B, W, a = _array(B, W, a)
    S = 4 * W if S is None else np.asarray(S, float)
    r = a / W
    _below(r < 1, "the crack must be shorter than the depth: a < W")
    _range(np.isclose(S, 4 * W), "k_bend_specimen", "span S = 4 W")
    return np.asarray(P, float) * S / (B * W ** 1.5) * 3 * np.sqrt(r) * (1.99 - r * (1 - r) * (2.15 - 3.93 * r + 2.7 * r ** 2)) / (2 * (1 + 2 * r) * (1 - r) ** 1.5)


def k_dcb(P, B, h, a):
    """Double cantilever beam: load ``P``, width ``B``, height ``h`` of ONE arm, crack ``a``.  Beam theory in plane stress, ``2 sqrt(3) P a / (B h^1.5)``.

    Too small for short cracks, because the arms also bend beyond the tip: about 7% for ``a = 10 h`` in an isotropic material.  See ``delamination.py``."""
    B, h, a = _array(B, h, a)
    _range(a >= 10 * h, "k_dcb", "a >= 10 h")
    return 2 * np.sqrt(3) * np.asarray(P, float) * a / (B * h ** 1.5)


# ------------------------------------------------------------------ K and G
def g_from_k(E, nu, K_I, K_II=0.0, K_III=0.0, plane_strain=True):
    """Energy release rate ``(K_I^2 + K_II^2) / E' + (1 + nu) K_III^2 / E``, with ``E' = E / (1 - nu^2)`` in plane strain and ``E`` in plane stress."""
    Ep = E / (1 - nu ** 2) if plane_strain else E
    return (np.square(K_I) + np.square(K_II)) / Ep + (1 + nu) * np.square(K_III) / E


def k_from_g(E, nu, G, plane_strain=True):
    """``K_I = sqrt(E' G)`` in pure mode I; also gives the toughness ``K_Ic`` from ``G_c``."""
    G, = _array(G)
    return np.sqrt((E / (1 - nu ** 2) if plane_strain else E) * G)


# ------------------------------------------------------------------ yielding at the crack tip
def plastic_zone(K, yield_strength, model="irwin", plane_strain=False):
    """Length of the yielded zone ahead of the tip.

    ``"irwin"``: ``(K / yield)^2 / pi``, a third of it in plane strain.  The third is a compromise of Irwin between the surface of a plate (1)
    and its interior (1/9).  ``"dugdale"``: ``pi / 8 (K / yield)^2``, a thin strip, plane stress only."""
    x = (np.asarray(K, float) / yield_strength) ** 2
    if model == "irwin":
        return x / (3 * np.pi) if plane_strain else x / np.pi
    if model != "dugdale":
        raise ValueError("model must be 'irwin' or 'dugdale'")
    if plane_strain:
        raise ValueError("the strip of Dugdale is a model for plane stress")
    return np.pi / 8 * x


def plastic_zone_shape(theta, K_I, yield_strength, nu=0.3, plane_strain=False, K_II=0.0):
    """Distance from the tip at which the elastic near field reaches the yield strength (von Mises), for the angles ``theta`` in radians.

    Shows the shape, not the size: the stress that is cut off is not redistributed, which makes the zone ahead of the tip about twice as
    long (`plastic_zone`)."""
    t = np.asarray(theta, float)
    s, c, s3, c3 = np.sin(t / 2), np.cos(t / 2), np.sin(1.5 * t), np.cos(1.5 * t)
    xx = K_I * c * (1 - s * s3) - K_II * s * (2 + c * c3)
    yy = K_I * c * (1 + s * s3) + K_II * s * c * c3
    xy = K_I * s * c * c3 + K_II * c * (1 - s * s3)
    zz = nu * (xx + yy) if plane_strain else 0.0
    return (0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3 * xy ** 2) / (2 * np.pi * yield_strength ** 2)


def crack_opening(K, E, yield_strength, model="dugdale"):
    """Opening of the crack at its tip (CTOD) for small yielding in plane stress: ``K^2 / (E yield)``, with ``"irwin"`` 1.27 times as much."""
    d = np.square(np.asarray(K, float)) / (E * yield_strength)
    if model not in ("irwin", "dugdale"):
        raise ValueError("model must be 'irwin' or 'dugdale'")
    return d if model == "dugdale" else 4 / np.pi * d


def crack_opening_wide_plate(stress, a, E, yield_strength):
    """Opening at the tip of a crack of length ``2 a`` in a wide thin plate, strip of Dugdale: ``8 yield a / (pi E) ln sec(pi stress / (2 yield))``.

    Also for large zones, up to ``stress`` = yield strength, where it becomes infinite."""
    x = np.asarray(stress, float) / yield_strength
    _below(np.abs(x) < 1, "the stress must be below the yield strength")
    return -8 * yield_strength * np.asarray(a, float) / (np.pi * E) * np.log(np.cos(np.pi / 2 * x))


def k_with_yielding(k_of_a, a, yield_strength, plane_strain=False, tol=1e-9):
    """K for the crack length ``a + r``, where ``r``, half the zone of Irwin, depends on this K.

    ``k_of_a``: function of the crack length, for example ``lambda a: k_centre_crack(200, a, 100)``.  A first correction for moderate yielding;
    raises ``ValueError`` if no such K exists, because the part yields completely."""
    K = float(k_of_a(a))
    for _ in range(500):
        try:
            new = float(k_of_a(a + 0.5 * float(plastic_zone(K, yield_strength, plane_strain=plane_strain))))
        except ValueError:
            break
        if not np.isfinite(new) or new > 1e3 * abs(K) + 1e300:
            break
        if abs(new - K) <= tol * abs(new):
            return new
        K = new
    raise ValueError("no solution: the yielded zone grows without limit, K is not meaningful for this load")


@dataclass(frozen=True)
class Validity:
    """Result of `check_validity`.  ``needed``: length required by the size rule.  ``small_yielding``: crack and remaining width are long enough, so
    K describes the tip.  ``plane_strain``: the thickness is large enough for the toughness K_Ic (None: thickness not given).  ``zone``: yielded
    length in plane stress.  ``state``: "plane strain", "plane stress", "between" or "unknown", from zone and thickness.  ``problems``: texts."""
    needed: float
    small_yielding: bool
    plane_strain: object
    zone: float
    state: str
    problems: tuple

    @property
    def ok(self):
        return not self.problems


def check_validity(K, yield_strength, a, ligament=None, thickness=None, factor=2.5, warn=True):
    """May this K be used?  Compares crack length, remaining width and thickness with ``factor (K / yield)^2``.

    ``a``: crack length as in the K formulas.  ``ligament``: shortest distance from the tip to the next free edge.  A crack or ligament that is too short
    means that the material yields too much for K.  A thickness that is too small means only that the toughness of a thick specimen,
    K_Ic, is not the right one: a thin sheet is usually tougher, and its K_c has to be measured on that thickness.

    Gives a ``RuntimeWarning`` for every problem unless ``warn=False``.  The factor 2.5 is the one of toughness tests; it is strict for an
    assessment.  If the check fails, use the failure assessment diagram or an analysis with plasticity instead of K alone."""
    K, a = abs(float(K)), float(a)
    if yield_strength <= 0 or a < 0:
        raise ValueError("the yield strength must be positive and the crack length not negative")
    need, zone = factor * (K / yield_strength) ** 2, float(plastic_zone(K, yield_strength))
    problems = [f"{name} {v:.4g} is below the {need:.4g} needed: too much yielding for K alone"
                for name, v in (("crack length", a), ("remaining width", ligament)) if v is not None and v < need]
    small, thick = not problems, None if thickness is None else bool(thickness >= need)
    if thick is False:
        problems.append(f"thickness {float(thickness):.4g} is below the {need:.4g} needed for plane strain: K_Ic is not the right toughness")
    state = "unknown" if thickness is None else "plane stress" if zone >= thickness else "plane strain" if zone <= 0.1 * thickness else "between"
    if warn:
        for p in problems:
            warnings.warn(p, RuntimeWarning, stacklevel=2)
    return Validity(need, small, thick, zone, state, tuple(problems))


# ------------------------------------------------------------------ load at which the cracked section yields
def yield_centre_crack(yield_strength, a, W):
    """Stress on the full plate at which the section beside a centre crack of length ``2 a`` yields: ``yield (1 - 2 a / W)``.  Plane stress."""
    a, W = _array(a, W)
    _below(2 * a < W, "the crack must be shorter than the width: 2 a < W")
    return yield_strength * (1 - 2 * a / W)


def yield_double_edge_crack(yield_strength, a, W):
    """The same for two edge cracks of length ``a``, without the constraint between them, which would allow a little more."""
    return yield_centre_crack(yield_strength, a, W)


def yield_edge_crack(yield_strength, a, W):
    """The same for one edge crack of length ``a`` in a plate whose ends can rotate: ``yield (sqrt((1 - r)^2 + r^2) - r)``, ``r = a / W``.

    Tension and the bending caused by the one-sided crack, each part of the section at the yield strength (lower bound in plane stress)."""
    a, W = _array(a, W)
    _below(a < W, "the crack must be shorter than the width: a < W")
    r = a / W
    return yield_strength * (np.sqrt((1 - r) ** 2 + r ** 2) - r)


def yield_surface_crack(yield_strength, a, c, t, W=None):
    """The same for a surface crack of depth ``a`` and length ``2 c``: the crack as a rectangle in a strip ``2 (c + t)`` wide, at most ``W``.

    An estimate of local yielding around the crack, before the whole plate yields.  Bending is not included."""
    a, c, t = _array(a, c, t)
    _below(a < t, "the crack must be smaller than the thickness")
    strip = 2 * (c + t) if W is None else np.minimum(2 * (c + t), W)
    _below(2 * c <= strip, "the crack must be shorter than the width: 2 c <= W")
    return yield_strength * (1 - 2 * a * c / (t * strip))


def yield_bend_specimen(yield_strength, B, W, a, S=None):
    """Load at which a notched three-point bend specimen yields: ``yield B (W - a)^2 / S`` (lower bound in plane stress), span ``S`` = ``4 W`` by default."""
    B, W, a = _array(B, W, a)
    _below(a < W, "the crack must be shorter than the depth: a < W")
    return yield_strength * B * (W - a) ** 2 / (4 * W if S is None else S)


# ------------------------------------------------------------------ residual and thermal stress
@lru_cache(maxsize=1)
def _points():
    """Gauss points and weights on 0 to 1; computed once, because this takes much longer than their use."""
    z, w = np.polynomial.legendre.leggauss(200)
    return 0.5 * (1 + z), 0.5 * w


def k_from_stress(stress, a, crack="centre"):
    """K from a stress that varies along the crack, such as residual stress across a weld, in a WIDE plate.

    ``stress(x)``: stress perpendicular to the crack in the part WITHOUT the crack; takes and returns an array.  ``crack="centre"``: crack from ``-a`` to ``a``,
    result for the tip at ``+a`` (exact).  ``crack="edge"``: crack from the edge ``x = 0`` to ``x = a`` (weight function, about 0.5%).

    The crack must be short compared with the plate, and the stress must not be relaxed by yielding.  For a centre crack in a plate with a weld, finite
    element results agree within 1% up to ``2 a = 0.1 W``; for longer cracks this function is too LOW (by 2 to 4% at 0.2 W, 27% at 0.4 W).  For an edge crack it is
    within about 1% up to ``a = 0.025 W`` and 2 to 3% too low at 0.05 W.  For longer cracks and other shapes: a finite element model with the
    stress or the temperature, and ``fracture_parameters(initial_strain=...)``."""
    a, = _array(a)
    z, w = _points()

    def one(a):
        if crack == "centre":
            t = np.pi * (z - 0.5)                                                                  # x = a sin(t) removes the singularity
            return np.sqrt(a / np.pi) * np.pi * np.sum(w * (1 + np.sin(t)) * np.asarray(stress(a * np.sin(t)), float))
        m = 1 + 0.0719768 * z + 0.246984 * z ** 2 + 0.514465 * z ** 3                              # z^2 = 1 - x / a
        return 4 * np.sqrt(a / (2 * np.pi)) * np.sum(w * m * np.asarray(stress(a * (1 - z ** 2)), float))

    if crack not in ("centre", "edge"):
        raise ValueError("crack must be 'centre' or 'edge'")
    return np.array([one(v) for v in a.ravel()]).reshape(a.shape)[()]


def _shift(rho1, L):
    return rho1 * np.clip(4 * (1.05 - L), 0.0, 1.0)


def secondary_shift(chi, L_r):
    """Shift ``rho`` added to K_r for the interaction of load and secondary stress (R6 revision 3, Janssen et al., Eqs. 8.39 to 8.41).

    ``chi = K_secondary / K_primary * L_r``, which does not depend on the load.  Constant up to ``L_r = 0.8``, zero from 1.05.  Meant for ``chi <= 4``."""
    x, L = np.asarray(chi, float), np.asarray(L_r, float)
    if np.any(x < 0) or np.any(L < 0):
        raise ValueError("chi and L_r must not be negative")
    return (0.1 * x ** 0.714 - 0.007 * x ** 2 + 0.00003 * x ** 5) * np.clip(4 * (1.05 - L), 0.0, 1.0)


# ------------------------------------------------------------------ failure assessment diagram
@dataclass(frozen=True)
class Assessment:
    """Result of `FailureDiagram.assess`.  ``L_r``: load divided by the yield load.  ``K_r``: K divided by the toughness.  ``limit``: largest K_r allowed
    at this L_r (0 beyond the cut-off).  ``load_factor``: the load may be multiplied by this before the part fails.  ``toughness_factor``: toughness
    divided by the smallest toughness that would do (0 beyond the cut-off).  ``mode``: what ends the line of growing load: ``"collapse"`` at the
    cut-off, ``"fracture"`` for ``L_r`` below 0.3 at failure, otherwise ``"both"`` (the 0.3 only chooses the word).

    With residual or thermal stress K_r = (K + K_secondary) / toughness + rho.  ``secondary``: K_secondary / toughness; ``rho``: the shift at this load; ``chi``:
    size of the secondary stress relative to yielding.  ``load_factor`` is then the first failure while the load grows from zero, 0 if none is
    needed."""
    L_r: float
    K_r: float
    limit: float
    load_factor: float
    toughness_factor: float
    mode: str
    secondary: float = 0.0
    rho: float = 0.0
    chi: float = 0.0

    @property
    def safe(self):
        return self.load_factor > 1


@dataclass(frozen=True)
class FailureDiagram:
    """Failure assessment diagram of a material: a part is safe if its point (L_r, K_r) lies below the curve.

    ``L_r`` = load / load at which the cracked section yields; ``K_r`` = K / toughness.  Residual and thermal stress enters through ``K_secondary``.

    Option 1 (default) needs only the strengths.  ``version="BS7910"`` needs ``E`` as well; ``"R6"`` is the older curve of R6 revision 3.  The older
    one allows less near ``L_r = 1`` for materials with a high yield strength and low modulus, such as aluminium, and a little more around 0.6.
    Option 2 uses the stress-strain curve: ``curve`` = ``(strain, stress)``, true values and increasing stress up to the mean of yield and
    ultimate strength, or a function that gives the strain for a stress.

    Option 1 is not always the cautious choice: for strongly hardening metals (austenitic steel) it lies up to about 10% above option 2, and close to
    ``L_max`` it can also lie above.  Use option 2 there.

    ``plateau=True``: material with a yield plateau (many mild steels); the diagram then ends at ``L_r = 1``.  Otherwise it ends at the mean of yield
    and ultimate strength, divided by the yield strength (``L_max``)."""
    yield_strength: float
    ultimate_strength: float
    E: float = None
    version: str = "BS7910"
    curve: object = None
    plateau: bool = False

    def __post_init__(self):
        if not 0 < self.yield_strength <= self.ultimate_strength:
            raise ValueError("needed: 0 < yield strength <= ultimate strength")
        if self.version not in ("BS7910", "R6"):
            raise ValueError("version must be 'BS7910' or 'R6'")
        if self.E is None and (self.curve is not None or self.version == "BS7910"):
            raise ValueError("E is needed, except for version='R6' without a stress-strain curve")
        if self.E is not None and self.E <= 0:
            raise ValueError("E must be positive")
        if self.curve is not None and not callable(self.curve):
            e, s = (np.asarray(v, float) for v in self.curve)
            if e.ndim != 1 or e.shape != s.shape or np.any(np.diff(s) <= 0) or np.any(np.diff(e) < 0) or s[0] < 0 or e[0] < 0:
                raise ValueError("curve must be (strain, stress) with increasing stress; for a yield plateau use option 1 with plateau=True")
            if s[-1] < self.L_max * self.yield_strength * (1 - 1e-9):
                raise ValueError(f"the stress-strain curve must reach {self.L_max * self.yield_strength:.4g}, the end of the diagram")

    @property
    def L_max(self):
        """End of the diagram: plastic collapse."""
        return 1.0 if self.plateau else 0.5 * (1 + self.ultimate_strength / self.yield_strength)

    def limit(self, L_r):
        """Largest allowed K_r for the given ``L_r``; 0 beyond ``L_max``."""
        L = np.asarray(L_r, float)
        if np.any(L < 0):
            raise ValueError("L_r must not be negative")
        x = np.minimum(L, self.L_max)
        if self.curve is not None:
            s = x * self.yield_strength
            if callable(self.curve):
                strain = np.asarray(self.curve(s), float)
            else:
                e, t = (np.asarray(v, float) for v in self.curve)
                strain = np.interp(s, np.r_[0.0, t[t > 0]], np.r_[0.0, e[t > 0]])
            ratio = np.maximum(self.E * strain / np.where(s > 0, s, 1.0), 1.0)                     # E strain / stress, 1 while elastic
            f = (ratio + 0.5 * x ** 2 / ratio) ** -0.5
        elif self.version == "R6":
            f = (1 - 0.14 * x ** 2) * (0.3 + 0.7 * np.exp(-0.65 * x ** 6))
        else:
            f = (1 + 0.5 * x ** 2) ** -0.5 * (0.3 + 0.7 * np.exp(-min(0.001 * self.E / self.yield_strength, 0.6) * x ** 6))
        return np.where(L <= self.L_max, f, 0.0)[()]

    def _load_factor(self, L, K, Ks=0.0, rho1=0.0):
        """First multiple s of the load at which ``s K + Ks + rho(s L)`` meets the curve."""
        if L == 0 and K == 0:
            return np.inf if Ks < 1 else 0.0
        top = min(self.L_max / L if L > 0 else np.inf, 1 / K if K > 0 else np.inf)                 # the curve never exceeds 1
        gap = lambda s: self.limit(min(s * L, self.L_max)) - s * K - Ks - _shift(rho1, s * L)
        s = np.linspace(0.0, top, 401)
        if rho1 > 0:
            s = np.unique(np.r_[s, [v / L for v in (0.8, 1.05) if v / L < top]])                  # the corners of rho
        bad = np.flatnonzero(self.limit(np.minimum(s * L, self.L_max)) - s * K - Ks < 0 if rho1 == 0 else [gap(v) < 0 for v in s])
        if len(bad) == 0:
            return float(top)
        return 0.0 if bad[0] == 0 else float(brentq(gap, s[bad[0] - 1], s[bad[0]], xtol=1e-14 * top, rtol=1e-12))

    def assess(self, K, load, yield_load, toughness, K_secondary=0.0):
        """Point and reserve of a cracked part.

        ``K``: stress intensity factor at ``load``, from a formula or from ``fracture_parameters``.  ``yield_load``: load at which the cracked section yields, in the
        unit of ``load`` (force or stress), from ``yield_centre_crack`` and the like or from an analysis with plasticity.  ``toughness``: in the unit of
        K, for the thickness of the part.  ``K_secondary``: K of residual and thermal stress (`k_from_stress` or a finite element model), which does not grow
        with the load.  It adds to K_r together with the shift ``rho`` of R6 (`secondary_shift`).  A negative value (stress that closes the crack) is
        counted as 0.  Returns an `Assessment`.

        Warns if the shift is outside its range: ``chi > 4``, where it can be much too large (the safe side), and secondary stress without load, where it is
        not defined and is left out.  Both need an analysis with plasticity."""
        K, load, yield_load, toughness, Ks = float(K), float(load), float(yield_load), float(toughness), float(K_secondary)
        if K < 0 or load < 0:
            raise ValueError("K and load must not be negative (a closed crack is not covered)")
        if yield_load <= 0 or toughness <= 0:
            raise ValueError("yield load and toughness must be positive")
        L, chi, rho1, Ks = load / yield_load, 0.0, 0.0, max(Ks, 0.0)
        if Ks > 0 and (K == 0 or L == 0):
            warnings.warn("secondary stress without load: the shift rho is not defined and is left out; use an analysis with plasticity", RuntimeWarning, stacklevel=2)
        elif Ks > 0:
            chi = Ks * L / K
            rho1 = float(secondary_shift(chi, 0.0))
            if chi > 4:
                warnings.warn(f"chi = {chi:.3g} is above 4: high secondary stress, the result can be much too cautious", RuntimeWarning, stacklevel=2)
        rho, Kp, Ks = _shift(rho1, L), K / toughness, Ks / toughness
        Kr, f, s = Kp + Ks + rho, float(self.limit(L)), self._load_factor(L, Kp, Ks, rho1)
        mode = "collapse" if L > 0 and s * L >= self.L_max * (1 - 1e-9) else "fracture" if s * L < 0.3 or L == 0 else "both"
        need = max(f - rho, 0.0)
        return Assessment(L, Kr, f, s, need / (Kp + Ks) if Kp + Ks > 0 else np.inf if f > 0 else 0.0, mode, Ks, rho, chi)

    def failure_load(self, k_unit, yield_load, a, toughness, k_secondary=None):
        """Load at failure for the crack length(s) ``a``; 0 if the secondary stress alone is enough.

        ``k_unit(a)``: K for a load of 1; ``yield_load(a)``: load at which the section yields.  For example ``lambda a: k_centre_crack(1.0, a, W)`` and
        ``lambda a: yield_centre_crack(yield_strength, a, W)``.  ``k_secondary(a)``: K of residual and thermal stress."""
        x = np.asarray(a, float)
        ks = (lambda v: 0.0) if k_secondary is None else k_secondary
        return np.array([self.assess(k_unit(v), 1.0, yield_load(v), toughness, ks(v)).load_factor for v in x.ravel()]).reshape(x.shape)[()]

    def critical_crack(self, load, k_unit, yield_load, toughness, a_min, a_max, n=100, k_secondary=None):
        """Shortest crack between ``a_min`` and ``a_max`` that fails at ``load``; ``inf`` if none does.  Functions as in `failure_load`.

        ``n``: number of lengths tried before the root is refined.  Raises ``ValueError`` if already ``a_min`` fails."""
        if not 0 <= a_min < a_max:
            raise ValueError("needed: 0 <= a_min < a_max")
        gap = lambda a: self.failure_load(k_unit, yield_load, a, toughness, k_secondary) / load - 1
        if load <= 0:
            raise ValueError("the load must be positive")
        last = a_min
        for a in np.linspace(a_min, a_max, n + 1):
            if gap(a) <= 0:
                if a == a_min:
                    raise ValueError("the part fails already with the shortest crack, a_min")
                return float(brentq(gap, last, a, rtol=1e-12))
            last = a
        return np.inf

    def plot(self, points=(), ax=None, label=None):
        """Draw the curve and `Assessment` points with their lines of growing load; returns the axes.  Needs matplotlib."""
        if ax is None:
            import matplotlib.pyplot as plt
            ax = plt.subplots()[1]
        L = np.linspace(0, self.L_max, 300)
        line, = ax.plot(np.r_[L, self.L_max], np.r_[self.limit(L), 0.0], label=label)
        for p in [points] if isinstance(points, Assessment) else points:
            c = "tab:green" if p.safe else "tab:red"
            s = np.linspace(0, max(p.load_factor, 1.0) if np.isfinite(p.load_factor) else 1.0, 200)
            rho1 = float(secondary_shift(p.chi, 0.0))
            ax.plot(s * p.L_r, s * (p.K_r - p.secondary - p.rho) + p.secondary + _shift(rho1, s * p.L_r), ":", color="0.5", lw=1)
            ax.plot(p.L_r, p.K_r, "o" if p.safe else "X", color=c)
        ax.set(xlabel=r"$L_r$ = load / yield load", ylabel=r"$K_r$ = K / toughness", xlim=(0, None), ylim=(0, None))
        return ax


@dataclass
class Instability:
    """Result of `tearing_instability`."""
    load: float                # largest load that the cracked part can carry
    crack_extension: float     # stable growth of the crack at that load (per tip, as ``a``)
    K_resistance: float        # value of the resistance curve there
    initiation_load: float     # load at which the crack starts to grow
    reached: bool              # False: the load still rises at ``da_max``, so instability lies beyond the curve given


def tearing_instability(k_unit, a, resistance, da_max, diagram=None, yield_load=None, n=60):
    """Load and crack length at which stable tearing under load control ends.

    The crack grows as long as the resistance curve ``K_R = resistance(da)`` needs a higher load; the part fails at the largest value of

        load(da) = resistance(da) / k_unit(a + da),

    the point where the curve of the applied K touches the resistance curve (crack driving force diagram).  ``k_unit(a)``: K for a load of 1.
    ``resistance(da)``: toughness after the growth ``da``, not falling, in the unit of K, measured for the same material and thickness.  ``da_max``: largest
    growth for which the curve holds.

    With ``diagram`` (a `FailureDiagram`) and ``yield_load(a)`` the load for each ``da`` is taken from the diagram instead, which adds the effect of
    yielding of the cracked section (ductile tearing analysis of R6 and BS 7910).  ``initiation_load`` belongs to the same rule, at ``da = 0``.

    Not covered: displacement control (the crack can then stay stable longer), and growth described by J."""
    if a <= 0 or da_max <= 0:
        raise ValueError("crack length and da_max must be positive")
    if (diagram is None) != (yield_load is None):
        raise ValueError("give both diagram and yield_load, or neither")

    def load(da):
        K = float(resistance(da))
        if K <= 0:
            return 0.0
        if diagram is None:
            return K / float(k_unit(a + da))
        return float(diagram.failure_load(k_unit, yield_load, a + da, K))

    da = da_max * np.linspace(0.0, 1.0, n + 1) ** 2                                      # fine at the start, where resistance curves are steep
    q = np.array([load(v) for v in da])
    i = int(q.argmax())
    best, value = float(da[i]), float(q[i])
    if 0 < i < n:
        r = minimize_scalar(lambda v: -load(v), bounds=(da[i - 1], da[i + 1]), method="bounded", options={"xatol": 1e-10 * da_max})
        if -r.fun > value:
            best, value = float(r.x), float(-r.fun)
    if i == n:
        warnings.warn("the load still rises at da_max: instability is not reached, the load returned is a lower bound", RuntimeWarning, stacklevel=2)
    return Instability(value, best, float(resistance(best)), float(q[0]), i < n)


def tearing_modulus(resistance, da, flow_stress, nu=None, step=None):
    """Tearing modulus ``T = E / flow_stress**2 * dJ/da`` of a resistance curve given as K, with ``J = K**2 / E'``.

    ``nu=None``: plane stress; otherwise plane strain.  ``flow_stress``: usually the mean of yield and ultimate strength.  E drops out.  ``da`` > 0."""
    if da <= 0 or flow_stress <= 0:
        raise ValueError("da and flow stress must be positive")
    h = 1e-5 * da if step is None else step
    slope = (float(resistance(da + h)) ** 2 - float(resistance(da - h)) ** 2) / (2 * h)
    return slope / flow_stress ** 2 * (1.0 if nu is None else 1 - nu ** 2)


def tearing_modulus_yielded(length, width):
    """Applied tearing modulus ``2 length / width`` of a centre-cracked plate that has yielded across the whole cracked section, with its ends held.

    Ideal plasticity, plane stress.  Tearing is stable while the tearing modulus of the material is larger.  The elastic spring back of a long plate drives
    the crack, so a long plate is less stable than a short one."""
    if length <= 0 or width <= 0:
        raise ValueError("length and width must be positive")
    return 2.0 * length / width
