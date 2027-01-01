# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Phase-field fracture with one damage field per constituent: a cracked matrix held together by unbroken fibres.

``MultiPhaseFieldFE`` holds a 2-D solid whose constituents (matrix, fibres, ...) share the displacements at every point but
crack on their own.  With the volume fractions ``v_i`` the energy is the rule of mixtures::

    sum_i v_i int g(d_i) psi_i+(eps) + psi_i-(eps) + Gc_i / c_w (w(d_i) / ell_i + ell_i grad d_i . A_i . grad d_i) dV

Where the matrix is broken and the fibres are not, the fibres carry load across the crack.  This bridging, and the resistance that
rises while the bridged zone grows, are results and not input; compare ``RCurve``, which prescribes them.

Every constituent is a ``PhaseFieldFE`` with its stiffness and toughness multiplied by ``v_i``, so models (AT1, AT2), energy
splits, structural tensors and irreversibility are those of ``phase_field.py``.  ``C`` and ``A`` may differ between regions of the
mesh (plies of different direction).

Limits:

- All constituents have the same strain.  This is right along the fibres; across them it gives the upper bound of the stiffness.
  If the stiffness of the ply is known, use ``remaining_stiffness`` for the fibres: the sum is then the stiffness of the ply.
- Fibres do not slide or pull out.
- ``ell_i`` sets the strength of a constituent (AT2: ``sqrt(27/256 E Gc / ell)`` in tension) and with it when it starts to crack and how long the
  bridged zone gets.  It is a material parameter here and has to be calibrated.
- AT2 damages a constituent from the first load on.  Where one constituent bridges the crack of another, large parts of it are
  damaged a little, and the work to break it exceeds ``v_i Gc_i`` times the crack length.  AT1 has less of this.

References (methods in this module are adopted from)
----------------------------------------------------
- Singh & Pal (2021) Eng. Fract. Mech. 241:107348 (damage fields of matrix and inclusions, rule of mixtures for the energy).
- Bourdin, Francfort & Marigo (2000) J. Mech. Phys. Solids 48:797 (alternate minimization).
- Farrell & Maurini (2017) Int. J. Numer. Meth. Engng 109:648 (over-relaxation of the alternate minimization).
- He & Shao (2019) J. Appl. Mech. 86:041005 (energy split, in ``phase_field.py``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .phase_field import PhaseFieldFE, analytic_homogeneous_response

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["Constituent", "MultiPhaseFieldFE", "remaining_stiffness", "mixture_response"]


@dataclass
class Constituent:
    """One constituent of ``MultiPhaseFieldFE``.

    ``fraction``: volume fraction.  ``Gc, ell``: toughness and length scale of the constituent itself, not multiplied by the fraction.
    Stiffness: ``E, nu`` or ``C`` (3x3 or 4x4, see ``orthotropic_stiffness``).  ``A``: structural tensor, see ``fibre_tensor``.
    ``C`` and ``A`` may be lists with one matrix per region of the mesh.  ``split``: ``"none"``, ``"amor"`` (not with ``C``),
    ``"spectral"`` (not with ``C``) or ``"he"``.  ``model``: ``"AT1"`` or ``"AT2"``."""
    fraction: float
    Gc: float
    ell: float
    E: float = None
    nu: float = None
    C: object = None
    A: object = None
    model: str = "AT2"
    split: str = "he"
    name: str = ""


class _RegionModel(PhaseFieldFE):
    """``PhaseFieldFE`` with one stiffness and one structural tensor per region of the mesh."""

    def __init__(self, nodes, elements, C, A, region, **kw):
        self._parts = None
        self._tensor = None if A is None else np.array(A, float)[region]                          # (ne, 2, 2)
        if A is not None and (self._tensor.shape[1:] != (2, 2) or np.linalg.eigvalsh(self._tensor).min() <= 0
                              or not np.allclose(self._tensor, self._tensor.swapaxes(1, 2))):
            raise ValueError("A must hold symmetric positive definite 2x2 matrices")
        super().__init__(nodes, elements, 1.0, 0.3, C=C[0], **kw)
        parts = []
        for i, c in enumerate(C):
            self._set_stiffness(c)
            parts.append((np.flatnonzero(np.repeat(region == i, self.ng)), self.C, getattr(self, "_R", None)))
        self._parts = parts

    def _flux(self, g):
        return g if self._tensor is None else np.einsum("e...i,eij->e...j", g, self._tensor)

    def split_state(self, eps):
        out = None
        for where, self.C, self._R in self._parts:
            part = super().split_state(eps[where])
            if out is None:
                out = [np.zeros((len(eps),) + p.shape[1:]) for p in part]
            for o, p in zip(out, part):
                o[where] = p
        return tuple(out)


class MultiPhaseFieldFE:
    """Solid of several constituents, each with its own damage field (2-D, Tri3 or Quad4).

    ``constituents``: list of :class:`Constituent`; the fractions must add up to 1.  ``region``: one integer per element, needed if a
    constituent has lists for ``C`` or ``A``.  ``plane``: ``"strain"`` or ``"stress"``.  ``irreversibility``, ``k``, ``thickness``: as in
    ``PhaseFieldFE``.

    ``U``: displacements.  ``d``: damage, one row per constituent.  ``models``: the ``PhaseFieldFE`` of every constituent."""

    _newton_u, _free, _contact = PhaseFieldFE._newton_u, PhaseFieldFE._free, None

    def __init__(self, nodes, elements, constituents, region=None, plane="strain", irreversibility="history", k=1e-8, thickness=1.0):
        self.constituents = list(constituents)
        v = np.array([c.fraction for c in self.constituents], float)
        if len(v) == 0 or v.min() <= 0 or abs(v.sum() - 1.0) > 1e-9:
            raise ValueError("the volume fractions must be positive and add up to 1")
        self.nodes, self.elems = np.asarray(nodes, float), np.asarray(elements, int)
        self.nn = len(self.nodes)
        region = np.zeros(len(self.elems), int) if region is None else np.asarray(region, int)
        if region.shape != (len(self.elems),) or region.min() < 0:
            raise ValueError("region needs one number (0, 1, ...) per element")
        self.region, n_reg = region, int(region.max()) + 1
        self.models = []
        for c in self.constituents:
            if c.model.upper() not in ("AT1", "AT2") or c.split not in ("none", "amor", "spectral", "he"):
                raise ValueError("model must be AT1 or AT2, and split none, amor, spectral or he")
            kw = dict(Gc=c.fraction * c.Gc, ell=c.ell, model=c.model, split=c.split, plane=plane, irreversibility=irreversibility, k=k,
                      thickness=thickness)
            C_list, A_list = np.ndim(c.C) == 3 or isinstance(c.C, (list, tuple)), np.ndim(c.A) == 3
            if c.C is None and (c.E is None or c.nu is None):
                raise ValueError("a constituent needs E and nu, or C")
            for name, x, is_list in (("C", c.C, C_list), ("A", c.A, A_list)):
                if is_list and len(x) < n_reg:
                    raise ValueError(f"{name} needs one matrix for each of the {n_reg} regions")
            if not (C_list or A_list):
                E, nu = (1.0, 0.3) if c.C is not None else (c.fraction * c.E, c.nu)
                m = PhaseFieldFE(self.nodes, self.elems, E, nu, C=None if c.C is None else c.fraction * np.asarray(c.C, float), A=c.A, **kw)
            else:
                C = c.C if C_list else [_isotropic(c.E, c.nu) if c.C is None else c.C] * n_reg
                A = None if c.A is None else (c.A if A_list else [c.A] * n_reg)
                if c.split not in ("none", "he"):
                    raise ValueError("constituents with regions need split='none' or 'he'")
                m = _RegionModel(self.nodes, self.elems, [c.fraction * np.asarray(x, float) for x in C], A, region, **kw)
            self.models.append(m)
        self.irrev = irreversibility
        self.U = np.zeros(2 * self.nn)

    @property
    def d(self):
        return np.array([m.d for m in self.models])

    # ------------------------------------------------------------------ assembly and energies
    def assemble_u(self, U, d, want_K=True):
        """Internal forces and, unless ``want_K=False``, the tangent for the displacements ``U`` and the damage ``d`` (one row each)."""
        parts = [m.assemble_u(U, di, want_K) for m, di in zip(self.models, d)]
        return (sum(p[0] for p in parts), sum(p[1] for p in parts)) if want_K else sum(parts)

    def elastic_energy(self, U=None, d=None):
        """Elastic energy of every constituent."""
        U, d = self.U if U is None else U, self.d if d is None else d
        return np.array([m.elastic_energy(U, di) for m, di in zip(self.models, d)])

    def fracture_energy(self, d=None):
        """Energy spent on cracks in every constituent, the fraction included."""
        return np.array([m.fracture_energy(di) for m, di in zip(self.models, self.d if d is None else d)])

    def initialize_crack(self, p0, p1, which=None, tol=1e-9):
        """Crack along the segment ``p0 -> p1`` in all constituents, or in those listed in ``which``."""
        for i, m in enumerate(self.models):
            if which is None or i in np.atleast_1d(which):
                m.initialize_crack(p0, p1, tol)
        return self.crack_surface()

    def crack_surface(self):
        """Crack length from the crack density of every constituent; with a tensor ``A`` each part counts ``sqrt(n . A . n)`` times."""
        return np.array([m.crack_surface() for m in self.models])

    def crack_front(self, direction=(1.0, 0.0), level=0.95):
        """How far the crack of every constituent reaches in ``direction``: largest coordinate of a node with damage above ``level``
        (``nan`` without one).  The difference between two constituents is the length of the bridged zone."""
        s = self.nodes @ (np.asarray(direction, float) / np.linalg.norm(direction))
        return np.array([s[di > level].max() if np.any(di > level) else np.nan for di in self.d])

    # ------------------------------------------------------------------ load steps
    def step(self, pdofs, pvals, tol_energy=1e-6, tol_d=1e-4, tol_res=1e-8, max_iter=2000, relax=1.5, commit=True, solver="staggered",
             start=None):
        """One load step with the displacements ``pvals`` prescribed at ``pdofs``.

        Alternates between displacements and damage fields until the energy and the damage settle.  ``relax`` between 1 and 2
        enlarges every change of the damage, which saves iterations (1.5: about a third).  The equilibrium conditions are the same; at a load
        where a crack jumps, several states fulfil them and another one may be reached.  A running crack needs hundreds of alternations
        with small changes; a larger ``tol_d`` stops it half-way.  Returns a dict with ``converged``,
        ``iterations``, ``reaction`` (internal forces), ``elastic``, ``fracture`` (sums over the constituents) and ``energy``.
        If ``max_iter`` is not enough, ``converged`` is ``False`` and the dict holds the state reached; given as ``start`` in another call for the same
        load, the alternation goes on from there.  ``run_displacement_control`` can drive the model."""
        if solver != "staggered":
            raise ValueError("only solver='staggered' is available")
        if not 1.0 <= relax < 2.0:
            raise ValueError("relax must be in [1, 2)")
        pdofs = np.asarray(pdofs, int)
        U, d, free = self.U.copy(), [m.d.copy() for m in self.models], self._free(pdofs)
        if start is not None:
            U, d = start["U"].copy(), [di.copy() for di in start["d"]]
        U[pdofs] = np.asarray(pvals, float)
        lb, E_old, n_u = [m._lower_bound() for m in self.models], None, 0
        change = np.inf
        for it in range(1, max_iter + 1):
            tol_u = tol_res if change <= 10 * tol_d else max(tol_res, 1e-3)      # exact displacements are needed only near the end
            U, n, ok = self._newton_u(U, d, pdofs, free, tol_u, 40)
            n_u += n
            if not ok:
                return {"converged": False, "iterations": it, "newton_u": n_u, "reason": "displacements did not converge"}
            change = 0.0
            for i, m in enumerate(self.models):
                H = m.psi_plus(U)
                if self.irrev == "history":
                    H = np.maximum(m.H, H)
                new = m.solve_damage(H, lb=lb[i], d0=d[i])[0]
                change = max(change, float(np.abs(new - d[i]).max()))
                d[i] = new if relax == 1.0 else np.clip(d[i] + relax * (new - d[i]), lb[i], 1.0)
            el, fr = float(self.elastic_energy(U, d).sum()), float(self.fracture_energy(d).sum())
            E = el + fr
            if tol_u == tol_res and (change < 1e-13 or E_old is not None and change <= tol_d and abs(E - E_old) <= tol_energy * max(abs(E), 1e-300)):
                info = {"converged": True, "iterations": it, "newton_u": n_u, "elastic": el, "fracture": fr, "energy": E,
                        "reaction": self.assemble_u(U, d, want_K=False), "U": U, "d": np.array(d)}
                if commit:
                    self.commit_step(info)
                return info
            E_old = E
        return {"converged": False, "iterations": max_iter, "newton_u": n_u, "reason": "no convergence of the alternation",
                "U": U, "d": np.array(d)}

    def commit_step(self, info):
        """Accept the state returned by ``step(..., commit=False)``."""
        self.U = info["U"]
        for m, di in zip(self.models, info["d"]):
            m.commit_step({"U": self.U, "d": di})


def _isotropic(E, nu):
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    C = np.diag([2 * mu, 2 * mu, 2 * mu, mu])
    C[:3, :3] += lam
    return C


def remaining_stiffness(C, others):
    """Stiffness of the last constituent, so that the mixture has the stiffness ``C`` (4x4 or 3x3) of the ply.

    ``others``: list of ``(fraction, C_i)`` or ``(fraction, E_i, nu_i)`` for the remaining constituents.  Raises ``ValueError`` if what is
    left is not positive definite: the other constituents are then stiffer than the ply in some direction."""
    C = np.array(C, float)
    v = sum(o[0] for o in others)
    for o in others:
        Ci = _isotropic(*o[1:]) if len(o) == 3 else np.asarray(o[1], float)
        if Ci.shape != C.shape:
            raise ValueError("all stiffnesses must have the same shape; E and nu need a 4x4 stiffness C")
        C = C - o[0] * Ci
    if not 0 < v < 1 or np.linalg.eigvalsh(C)[0] <= 0:
        raise ValueError("the other constituents leave no positive definite stiffness")
    return C / (1.0 - v)


def mixture_response(eps, constituents):
    """Closed-form stress and damage of a uniformly strained bar, for comparison (energy without split).

    ``constituents``: list of ``(fraction, modulus, Gc, ell)`` or ``(fraction, modulus, Gc, ell, model)``; ``modulus`` is the stress per strain of the
    undamaged constituent in the loading considered.  Returns ``(sigma, d)``, with one row of ``d`` per constituent."""
    parts = [(c[0],) + tuple(analytic_homogeneous_response(eps, *c[1:])) for c in constituents]
    return sum(v * s for v, s, _ in parts), np.array([d for _, _, d in parts])
