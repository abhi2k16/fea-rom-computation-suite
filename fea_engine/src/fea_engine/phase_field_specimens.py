# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Delamination test specimens (DCB, ENF, lever-loaded MMB) with orthotropic arms, for comparison with experiments.

Uses the sharp-interface phase-field model and its condensed solver.  Axes: x = fibres (1), y = thickness (3),
plane strain across the width (2).  All tests are driven by the load-point displacement ``delta``:

- DCB: ``delta`` = opening of the arms; far end clamped.
- ENF: ``delta`` = mid-span deflection.
- MMB: rigid lever, load ``P`` at distance ``c`` beyond mid-span (``L`` = half span), so
  ``P_mid = P (1 + c/L)`` down, ``P_end = P c/L`` up and ``delta = (1 + c/L) v_mid + (c/L) u_end``.  The lever weight can be
  included (``lever_weight``); it loads the specimen but is not part of the measured load ``P``.  ``c = 0`` is an
  ENF test on the MMB apparatus.

``RCurve`` describes a toughness that rises with crack growth (fibre bridging, crack-surface waviness),
``G(da) = G0 + (G1 - G0) (1 - exp(-da / length))``.  It is applied as a function of position ahead of the
initial crack tip, which equals the growth as long as one crack grows from that tip.

References (methods in this module are adopted from)
----------------------------------------------------
- Reeder & Crews (1990) AIAA J. 28:1270 (MMB test).
- ASTM D5528 (modified beam theory), ASTM D6671 (crack-length correction, MMB energy release rates).
- Reeder (1992) NASA TM 104210, Appendix A (effect of the lever weight; weight and centre of gravity of the lever).
- Camanho & Davila (2002) NASA/TM-2002-211737 (AS4/PEEK validation set).
- Qin & Feng (2026) arXiv:2604.10623 (interface model).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .phase_field_condensed import CondensedSolver
from .phase_field_sharp_interface import SharpInterfaceFE, _contact_on, _sharp_mesh, mixed_toughness

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"


def orthotropic_plane_strain(E11, E33, G13, nu12, nu13, nu23):
    """3x3 stiffness for ``(eps_xx, eps_yy, gamma_xy)`` of a unidirectional ply (``E22 = E33``)."""
    S = np.array([[1 / E11, -nu12 / E11, -nu13 / E11],
                  [-nu12 / E11, 1 / E33, -nu23 / E33],
                  [-nu13 / E11, -nu23 / E33, 1 / E33]])           # order 1, 2, 3
    C3 = np.linalg.inv(S)
    C = np.zeros((3, 3))
    C[:2, :2] = C3[np.ix_([0, 2], [0, 2])]                         # eps_2 = 0
    C[2, 2] = G13
    return C


class RCurve:
    """Toughness rising from ``G0`` to ``G1`` over a growth of a few ``length``; call it with the growth."""

    def __init__(self, G0, G1, length):
        self.G0, self.G1, self.length = float(G0), float(G1), float(length)

    def __call__(self, da):
        return self.G0 + (self.G1 - self.G0) * (1.0 - np.exp(-np.maximum(da, 0.0) / self.length))

    def scaled(self, factor):
        return RCurve(self.G0 * factor, self.G1 * factor, self.length)

    def __repr__(self):
        return "RCurve(G0=%.4g, G1=%.4g, length=%.4g)" % (self.G0, self.G1, self.length)

    @classmethod
    def fit(cls, da, G):
        """Least-squares fit to measured growth and toughness."""
        from scipy.optimize import curve_fit
        da, G = np.asarray(da, float), np.asarray(G, float)
        p, _ = curve_fit(lambda x, a, b, c: cls(a, b, c)(x), da, G, p0=(G.min(), G.max(), max(da.max() / 5, 1e-3)),
                         bounds=([0, 0, 1e-3 * max(da.max(), 1e-3)], [np.inf, np.inf, 10 * max(da.max(), 1e-3)]))
        return cls(*p)


def dcb_toughness(P, delta, a, width):
    """``(G, shift)`` from DCB data by modified beam theory (ASTM D5528): ``G = 3 P delta / (2 b (a + shift))``."""
    P, delta, a = (np.asarray(v, float) for v in (P, delta, a))
    m, c = np.polyfit(a, np.cbrt(delta / P), 1)
    return 3 * P * delta / (2 * width * (a + c / m)), float(c / m)


def crack_length_correction(E11, E33, G13):
    """``chi`` of ASTM D6671: the crack acts longer by ``chi h`` (mode I) and ``0.42 chi h`` (mode II)."""
    g = 1.18 * np.sqrt(E11 * E33) / G13
    return float(np.sqrt(E11 / (11 * G13) * (3 - 2 * (g / (1 + g)) ** 2)))


def beam_onset(kind, mat, a, c=None, eta=None, Gc=None, lever_weight=None):
    """``(P, G_II/G)`` at crack onset from corrected beam theory, independent of the finite-element model.

    ``lever_weight = (weight, c_g)`` as in :class:`DelaminationSpecimen`."""
    E, h, b, L = (mat[k] for k in ("E11", "arm_thickness", "width", "half_span"))
    chi = crack_length_correction(E, mat["E33"], mat["G13"])
    def lever(x):                                     # mode I and mode II part of a unit load at distance x
        return (3 * x - L) / (4 * L), (x + L) / L
    pI, pII = {"dcb": (1.0, 0.0), "enf": (0.0, 1.0)}.get(kind) or lever(c)
    wI, wII = (0.0, 0.0) if lever_weight is None or kind != "mmb" else (lever_weight[0] * v for v in lever(lever_weight[1]))

    def energy(P):
        PI, PII = max(P * pI + wI, 0.0), P * pII + wII              # a closing mode I load is carried by contact
        return (12 * PI ** 2 * (a + chi * h) ** 2 / (b ** 2 * h ** 3 * E),
                9 * PII ** 2 * (a + 0.42 * chi * h) ** 2 / (16 * b ** 2 * h ** 3 * E))

    def excess(P):
        GI, GII = energy(P)
        G = GI + GII
        return G - (Gc if Gc is not None else float(mixed_toughness(GII / G, mat["G_Ic"], mat["G_IIc"], eta))) if G > 0 else -1.0
    hi = 1.0
    while excess(hi) < 0:
        hi *= 2.0
    P = brentq(excess, 0.0, hi, xtol=1e-9 * hi)
    GI, GII = energy(P)
    return float(P), float(GII / (GI + GII))


class DelaminationSpecimen:
    """One DCB, ENF or MMB specimen (loads are returned for the full width).

    ``mat``: dict with ``E11, E33, G13, nu12, nu13, nu23, G_Ic, G_IIc, sigma_c, tau_c, width, arm_thickness,
    half_span`` and, for the DCB, ``length``.  ``G_Ic`` and ``G_IIc`` may be numbers or functions of the crack
    growth such as :class:`RCurve`.  ``eta`` selects the B-K mixed-mode law (default: linear).
    ``window = (left, right)``: extent of the fine mesh around the initial tip; ``crack``: slit length if it
    differs from ``a0`` (elastic studies).  ``lever_weight = (weight, c_g)`` (MMB): weight of the lever and distance of
    its centre of gravity beyond mid-span; displacements are then counted from the state loaded by the weight alone.
    ``p``: shape of the softening law (> 1).  1.5 has a long tail; values near 1 are close to linear softening and give
    higher peak loads for the same strength and toughness."""

    def __init__(self, kind, mat, a0, c=None, ell=0.33, ell_over_h=12, window=(1.5, 10.0), eta=None, crack=None,
                 lever_weight=None, p=1.5):
        if kind not in ("dcb", "enf", "mmb"):
            raise ValueError("kind must be 'dcb', 'enf' or 'mmb'")
        if kind == "mmb" and c is None:
            raise ValueError("the MMB needs the lever length c")
        L, h = mat["half_span"], mat["arm_thickness"]
        self.kind, self.a0, self.width, self.ell, self.window = kind, a0, mat["width"], ell, window
        size = mat["length"] if kind == "dcb" else L
        tip = a0 if crack is None else crack
        nodes, el, layer, _xs, t, faces = _sharp_mesh(kind, size, h, a0, ell, ell_over_h, window, tip)
        G = [g if callable(g) else (lambda da, g=g: np.full(np.shape(da), float(g))) for g in (mat["G_Ic"], mat["G_IIc"])]
        ref = [float(np.max(g(np.array([0.0, 1e9])))) for g in G]
        C = orthotropic_plane_strain(*(mat[k] for k in ("E11", "E33", "G13", "nu12", "nu13", "nu23")))
        self.m = m = SharpInterfaceFE(nodes, el, layer, mat["E33"], 0.0, ref[0], mat["sigma_c"], mat["tau_c"], ell,
                                      p=p, G_IIc=ref[1], eta=eta, C=C)
        self.xq, self.h_el = m.N @ nodes[:, 0], t
        m.set_toughness(*(g(self.xq - a0) for g in G))
        m.set_crack(np.r_[faces[0], faces[1]])
        if kind != "dcb":
            _contact_on(m.fe, faces, tip, mat["E33"], h)
        H = h + t / 2

        def node(x, y):
            return int(np.flatnonzero((abs(nodes[:, 0] - x) < 1e-7) & (abs(nodes[:, 1] - y) < 1e-7))[0])
        top0, bot0 = node(0.0, H), node(0.0, -H)
        if kind == "dcb":
            far = np.flatnonzero(nodes[:, 0] > size - 1e-7)
            self.fixed = np.r_[2 * far, 2 * far + 1]
            dofs, coef = [2 * top0 + 1, 2 * bot0 + 1], [1.0, -1.0]
        else:
            r = node(2 * L, -H)
            self.fixed = np.array([2 * bot0 + 1, 2 * r + 1, 2 * r])
            dofs, coef = [2 * node(L, H) + 1], [-1.0]
            if kind == "mmb":
                dofs, coef = [dofs[0], 2 * top0 + 1], [-(1 + c / L), c / L]
        m.constrain(dofs, coef, 1e4 * mat["E33"])
        self.offset = 0.0
        if lever_weight is not None:
            if kind != "mmb":
                raise ValueError("lever_weight applies to the MMB only")
            W, cg = lever_weight[0] / self.width, lever_weight[1]
            m.set_dead_load([2 * node(L, H) + 1, 2 * top0 + 1], [-W * (1 + cg / L), W * cg / L])
        self.solver = CondensedSolver(m, self.fixed)
        if lever_weight is not None:
            self.offset = self._weight_displacement()
        self.curve = {"delta": [0.0], "P": [0.0], "front": [float(a0)]}
        self.stopped = None

    def _elastic_load(self, delta):
        s, m = self.solver, self.m
        m.delta, old = delta, m.delta
        u = s._solve_u(np.zeros(len(s.R)), np.zeros(len(s.Q)), delta)
        m.delta = old
        return m._kb * (delta - s.b @ u) * self.width

    def _weight_displacement(self):
        """Load-point displacement at which the test load is zero and only the lever weight acts."""
        hi = 1e-3
        while self._elastic_load(hi) < 0:
            hi *= 2.0
        return float(brentq(self._elastic_load, 0.0, hi, xtol=1e-9))

    def elastic_stiffness(self, delta=0.01):
        """Load per load-point displacement of the undamaged specimen (full width)."""
        return self._elastic_load(self.offset + delta) / delta

    def front(self, level=0.9):
        """Last position with ``phi > level``."""
        on = (self.m.N @ self.m.phi) > level
        return float(self.xq[on].max()) if on.any() else float(self.a0)

    def run(self, deltas, stop_drop=0.7, max_growth=None, cutbacks=4, callback=None):
        """Follow ``deltas``; returns arrays ``delta, P, front``.  Calling it again continues the test.

        Stops (reason in ``self.stopped``) when the load falls to ``stop_drop`` of the peak or the front comes
        within 1 of the end of the fine mesh (or exceeds ``max_growth``)."""
        out, limit = self.curve, self.a0 + (self.window[1] - 1.0 if max_growth is None else max_growth)
        self.stopped, cur = "end of schedule", out["delta"][-1]
        for target in deltas:
            if target <= cur + 1e-12:
                continue
            todo, first = [(target - cur, 0)], target - cur
            while todo:
                inc, k = todo.pop()
                r = self.solver.step(self.offset + cur + inc, max_damped=20)
                if not r["converged"] and k < cutbacks:
                    todo += [(inc / 2, k + 1)] * 2
                    continue
                if not r["converged"]:
                    # the crack snaps here: small steps stop at the snap, so step over it
                    for inc in (first, 1.5 * first, 2.0 * first):
                        r = self.solver.step(self.offset + cur + inc, max_damped=60)
                        if r["converged"]:
                            break
                    else:
                        self.stopped = "no convergence"
                        return self.result()
                    todo = []
                cur += inc
                P, f = r["load"] * self.width, self.front()
                out["delta"].append(cur)
                out["P"].append(P)
                out["front"].append(f)
                if callback:
                    callback(self, cur, P, f)
                if P < stop_drop * max(out["P"]) or f > limit:
                    self.stopped = "end of fine mesh" if f > limit else "load drop"
                    return self.result()
        return self.result()

    def result(self):
        return {k: np.array(v) for k, v in self.curve.items()}

    def work_mix(self):
        """Mean share of shear work on the newly broken interface (local ``G_II/G``)."""
        q = (self.xq > self.a0 + self.h_el) & ((self.m.N @ self.m.phi) > 0.9)
        return float(self.m.mix[q].mean()) if q.any() else float("nan")
