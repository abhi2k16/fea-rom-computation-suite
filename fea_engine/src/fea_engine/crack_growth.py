# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Fatigue crack growth: how many load cycles a crack needs from a first to a last length.

For teaching and research.  Not a replacement for BS 7910, R6 or API 579.  Measured lives of equal specimens scatter, often by a factor of two or more.

The range of K in a cycle, ``dK = K_max - K_min``, gives the growth per cycle, and the sum over the crack length gives the life.  Constant load range only:
no overloads, no order of load blocks.  Long cracks only: short ones can grow faster than these laws say.

Units: K and crack length in any consistent units, for example MPa sqrt(mm) and mm.  The constant C depends on the units, so every law must be told which
units its C has (``units``).

References (methods in this module are adopted from)
----------------------------------------------------
- Janssen, Zuidema & Wanhill (2002) Fracture Mechanics, 2nd ed., VSSD, Delft, Sections 9.2 to 9.5 (laws of Paris, Forman and McEvily, general form with threshold,
  crack closure after Elber and Schijve).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["GrowthLaw", "CrackGrowth", "fatigue_life", "closure_ratio"]

_ROOT = np.sqrt(1000.0)                                                                                # MPa sqrt(mm) in 1 MPa sqrt(m)


def closure_ratio(R, model="schijve"):
    """Share U of the range of K during which the crack is open, for the stress ratio ``R = K_min / K_max``.

    ``"elber"``: ``0.5 + 0.4 R`` for ``-0.1 <= R <= 0.7``.  ``"schijve"``: ``0.55 + 0.35 R + 0.1 R^2`` for ``-1 <= R <= 1``.  Both were found for aluminium
    2024-T3; for other metals they are an estimate."""
    R = np.asarray(R, float)
    if model == "elber":
        low, high, U = -0.1, 0.7, 0.5 + 0.4 * R
    elif model == "schijve":
        low, high, U = -1.0, 1.0, 0.55 + 0.35 * R + 0.1 * R ** 2
    else:
        raise ValueError("model must be 'elber' or 'schijve'")
    if np.any(R < low - 1e-12) or np.any(R > high + 1e-12):
        warnings.warn(f"closure_ratio: R is outside the range of this model ({low} to {high})", RuntimeWarning, stacklevel=2)
    return U[()]


@dataclass(frozen=True)
class GrowthLaw:
    """Growth per cycle of a fatigue crack.

    ``kind``:

    - ``"paris"``: ``C dK^m``; with ``threshold`` no growth below it, with ``K_c`` failure at ``K_max = K_c``.
    - ``"forman"``: ``C dK^m / ((1 - R) K_c - dK)``.  Its C is a different number from that of Paris.
    - ``"general"``: ``C dK^m ((1 - (threshold / dK)^n1) / (1 - (K_max / K_c)^n2))^n3`` with ``n = (n1, n2, n3)``.
    - ``"mcevily"``: ``C (dK - threshold)^2 (1 + dK / (K_c - K_max))``; ``m`` is not used.

    ``units``, units in which C was given (must be stated):

    - ``"same"``: those of K and crack length in the calculation.
    - ``"m"``: m per cycle and MPa sqrt(m), while the calculation uses mm and MPa sqrt(mm).
    - ``"mm"``: mm per cycle and MPa sqrt(m), while the calculation uses mm and MPa sqrt(mm).

    ``threshold`` and ``K_c`` are always in the units of K in the calculation.

    ``closure``: ``"elber"`` or ``"schijve"`` uses ``U(R) dK`` in place of ``dK`` for the growth (`closure_ratio`).  C and ``threshold`` then belong to
    this effective range.  If they were measured at a certain stress ratio without that correction, give it as ``R_data``; the ratio
    ``U(R) / U(R_data)`` is used then.  Without ``closure`` C holds only for the stress ratio at which it was measured."""
    C: float
    m: float = 2.0
    kind: str = "paris"
    units: str = None
    threshold: float = 0.0
    K_c: float = np.inf
    n: tuple = (1.0, 1.0, 1.0)
    closure: str = None
    R_data: float = None

    def __post_init__(self):
        if self.units not in ("same", "m", "mm"):
            raise ValueError("state the units of C: units='same', 'm' (m, MPa sqrt(m)) or 'mm' (mm, MPa sqrt(m))")
        if self.kind not in ("paris", "forman", "general", "mcevily"):
            raise ValueError("kind must be 'paris', 'forman', 'general' or 'mcevily'")
        if not self.C > 0 or self.threshold < 0 or not self.K_c > 0:
            raise ValueError("C and K_c must be positive, the threshold not negative")
        if self.kind == "forman" and not np.isfinite(self.K_c):
            raise ValueError("the law of Forman needs K_c")
        if self.closure not in (None, "elber", "schijve"):
            raise ValueError("closure must be None, 'elber' or 'schijve'")
        if self.R_data is not None and self.closure is None:
            raise ValueError("R_data is used only together with closure")

    @property
    def C_used(self):
        """C in the units of the calculation."""
        if self.units == "same":
            return self.C
        power = {"mcevily": 2.0, "forman": self.m - 1}.get(self.kind, self.m)
        return self.C * (1000.0 if self.units == "m" else 1.0) * _ROOT ** -power

    def effective(self, dK, R=0.0):
        """Range of K that drives the growth: ``dK`` itself, or its effective part if ``closure`` is set."""
        if self.closure is None:
            return np.asarray(dK, float)
        return np.asarray(dK, float) * closure_ratio(R, self.closure) / (1.0 if self.R_data is None else closure_ratio(self.R_data, self.closure))

    def rate(self, dK, R=0.0):
        """Growth per cycle; 0 at and below the threshold, infinite once ``K_max`` reaches ``K_c``."""
        dK, R = np.broadcast_arrays(np.asarray(dK, float), np.asarray(R, float))
        if np.any(dK < 0) or np.any(R >= 1):
            raise ValueError("needed: dK >= 0 and R = K_min / K_max < 1")
        top, e = dK / (1 - R), self.effective(dK, R)
        on, broken = (e > self.threshold) & (dK > 0), top >= self.K_c
        x, t, C = np.where(on, e, 1.0), np.where(on, top, 0.0), self.C_used
        left = np.where(broken, 1.0, self.K_c - t)
        if self.kind == "mcevily":
            v = C * (x - self.threshold) ** 2 * (1 + dK / left)
        else:
            v = C * x ** self.m
            if self.kind == "forman":
                v = v / ((1 - R) * left)
            elif self.kind == "general":
                n1, n2, n3 = self.n
                v = v * (np.maximum(1 - (self.threshold / x) ** n1, 0.0) / np.where(broken, 1.0, 1 - (t / self.K_c) ** n2)) ** n3
        return np.where(broken, np.inf, np.where(on, v, 0.0))[()]


@dataclass(frozen=True)
class CrackGrowth:
    """Result of `fatigue_life`.  ``a``, ``cycles``: crack length and number of cycles.  ``life``: cycles until the crack stops being calculated, ``inf`` if it does
    not get there.  ``end``: ``"length"`` (the last length was reached), ``"K_c"`` (K_max reached K_c before; ``a[-1]`` is that length) or ``"threshold"`` (the
    crack does not grow, or stops at ``a[-1]``)."""
    a: np.ndarray
    cycles: np.ndarray
    life: float
    end: str

    def length_at(self, cycles):
        """Crack length after the given number of cycles, for inspection plans.  Between 0 and the end of the curve."""
        n = np.asarray(cycles, float)
        if np.any(n < 0) or (self.end != "threshold" and np.any(n > self.life)):
            raise ValueError("the number of cycles must lie between 0 and the life")
        ok = np.isfinite(self.cycles)
        if ok.sum() < 2:
            return np.full(n.shape, self.a[0])[()]
        return np.interp(n, self.cycles[ok], self.a[ok])[()]


def fatigue_life(law, k_range, a_first, a_last, R=0.0, steps=200, rtol=1e-8):
    """Cycles for the growth of a crack from ``a_first`` to ``a_last`` under a constant load range.

    ``k_range``: range of K for a crack length, either a function, for example ``lambda a: k_centre_crack(stress_range, a, W)``, or a table ``(a, dK)``, for
    example from finite element models with several crack lengths; the table must cover the whole growth.  ``a_last``: for example from
    `fracture_assessment.FailureDiagram.critical_crack` at the largest load.  ``R``: stress ratio, a number or a function of the crack length; with
    residual stress ``R = (K_min + K_residual) / (K_max + K_residual)``.

    For ``R < 0`` the full range counts, although the crack is closed in part of it: the cautious choice, unless ``law.closure`` is set.

    ``steps``: points of the curve; they do not influence the accuracy, which is ``rtol``.  Returns a `CrackGrowth`."""
    a_first, a_last = float(a_first), float(a_last)
    if not 0 < a_first < a_last:
        raise ValueError("needed: 0 < a_first < a_last")
    if not callable(k_range):
        x, y = (np.asarray(v, float) for v in k_range)
        if x.ndim != 1 or x.shape != y.shape or len(x) < 2 or np.any(np.diff(x) <= 0) or x[0] <= 0 or np.any(y < 0):
            raise ValueError("the table must be (a, dK) with increasing a > 0 and dK >= 0")
        if x[0] > a_first * (1 + 1e-12) or x[-1] < a_last * (1 - 1e-12):
            raise ValueError("the table must cover a_first to a_last")
        shape = PchipInterpolator(x, y / np.sqrt(x))                                                 # smoother than K itself
        k_range = lambda a: shape(min(max(a, x[0]), x[-1])) * np.sqrt(a)
    ratio = R if callable(R) else lambda a: R
    span = np.geomspace(a_first, a_last, max(int(steps), 2) + 1)
    span[0], span[-1] = a_first, a_last

    def margins(a):
        d, r = float(k_range(a)), float(ratio(a))
        return float(law.effective(d, r)) - law.threshold, law.K_c - d / (1 - r)

    end, last = "length", a_last
    states = []
    for a in span:
        states.append(margins(a))
        if states[-1][0] <= 0 or states[-1][1] <= 0:
            break
    if states[-1][0] <= 0 or states[-1][1] <= 0:                                                       # locate the point where growth ends
        which = 0 if states[-1][0] <= 0 else 1
        end, k = ("threshold", "K_c")[which], len(states) - 1
        last = a_first if k == 0 else brentq(lambda a: margins(a)[which], span[k - 1], span[k], rtol=1e-13)
        if k == 0:
            return CrackGrowth(np.array([a_first]), np.zeros(1), np.inf if which == 0 else 0.0, end)
        span = np.r_[span[:k], last] if last > span[k - 1] else span[:k]

    def slowness(a):
        v = float(law.rate(float(k_range(a)), float(ratio(a))))
        return 1 / v if v > 0 else np.inf

    parts = []
    for k, (lo, hi) in enumerate(zip(span[:-1], span[1:])):
        if end == "threshold" and k == len(span) - 2:
            parts.append(np.inf)                                                                       # never reaches the length at which it stops
            break
        parts.append(quad(slowness, lo, hi, epsabs=0.0, epsrel=rtol, limit=200)[0])
    cycles = np.r_[0.0, np.cumsum(parts)]
    return CrackGrowth(span, cycles, float(cycles[-1]) if end != "threshold" else np.inf, end)
