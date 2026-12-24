# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Linear viscoelasticity (generalised Maxwell material) for structures and for unit cells of composites.

The stiffness relaxes with time as ``C(t) = C_inf + sum_i C_i exp(-t / tau_i)`` (a Prony series).  Small strains, no inertia.

Each step uses the recursive update of Taylor, Pister & Goudreau: with ``x = dt / tau_i`` the strain carried by branch ``i``
becomes ``exp(-x) e_i + (1 - exp(-x)) / x * d_eps``.  It is exact if the strain changes linearly within the step, stable for any
step and accepts ``dt = 0`` for a sudden load.  The problem stays linear: one factorisation per step size, no iterations.

- ``MaxwellMaterial``: the material (any elastic symmetry); ``fit_prony`` gets it from relaxation data.
- ``ViscoelasticStructure``: loads and supports, 3-D, plane strain or plane stress.
- ``ViscoelasticCell``: periodic unit cell; relaxation and creep of the composite from its constituents.

Component order: ``xx, yy, zz, xy, yz, zx`` with engineering shear strains, as in ``homogenization.py``.

References (methods in this module are adopted from)
----------------------------------------------------
- Taylor, Pister & Goudreau (1970) Int. J. Numer. Meth. Engng 2:45 (recursive update).
- Simo & Hughes (1998) Computational Inelasticity, Springer, ch. 10 (generalised Maxwell model).
- Hashin (1965) J. Appl. Mech. 32:630 (correspondence principle for viscoelastic composites, used for the checks).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.optimize import nnls
from scipy.sparse.linalg import splu

from .homogenization import UnitCell, _stiffness

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["MaxwellMaterial", "fit_prony", "ViscoelasticStructure", "ViscoelasticCell"]

_IN, _OUT = [0, 1, 3], [2, 4, 5]                                               # plane stress: in-plane and stress-free components


class MaxwellMaterial:
    """``C(t) = C_inf + sum_i C_i exp(-t / tau_i)``; every ``C_i`` symmetric and not negative (6x6)."""

    def __init__(self, C_inf, branches=()):
        self.C_inf = _stiffness(C_inf)
        self.branches = [(np.array(C, float), float(tau)) for C, tau in branches]
        for C, tau in self.branches:
            if C.shape != (6, 6) or not np.allclose(C, C.T) or np.linalg.eigvalsh(C)[0] < -1e-9 * np.abs(self.C_inf).max() or tau <= 0:
                raise ValueError("each branch needs a symmetric 6x6 matrix without negative eigenvalues and a positive time")

    @classmethod
    def isotropic(cls, E, nu, prony):
        """``E, nu``: response to a sudden load.  ``prony``: list of ``(g, k, tau)``, the fractions of the shear and bulk modulus
        that relax with time constant ``tau``.  ``k = 0`` (only shear relaxes) is the usual assumption for polymers."""
        G, K = E / (2 * (1 + nu)), E / (3 * (1 - 2 * nu))
        g, k = sum(p[0] for p in prony), sum(p[1] for p in prony)
        if g >= 1 or k >= 1 or min([0] + [min(p[:2]) for p in prony]) < 0:
            raise ValueError("fractions must be positive and add up to less than 1")
        return cls(cls._iso(K * (1 - k), G * (1 - g)), [(cls._iso(K * p[1], G * p[0]), p[2]) for p in prony])

    @staticmethod
    def _iso(K, G):
        m = np.array([1.0, 1, 1, 0, 0, 0])
        return K * np.outer(m, m) + 2 * G * (np.diag([1, 1, 1, 0.5, 0.5, 0.5]) - np.outer(m, m) / 3)

    @property
    def C0(self):
        """Stiffness for a sudden load."""
        return self.C_inf + sum((C for C, _ in self.branches), np.zeros((6, 6)))

    def relaxation(self, t):
        """``C(t)``; an array of times gives an array of matrices."""
        t = np.asarray(t, float)[..., None, None]
        return self.C_inf + sum((C * np.exp(-t / tau) for C, tau in self.branches), np.zeros((6, 6)))

    def carson(self, s):
        """``s`` times the Laplace transform of ``C(t)``: the stiffness that enters the correspondence principle.

        ``carson(1j * omega)`` is the complex stiffness at angular frequency ``omega`` (storage + i loss)."""
        return self.C_inf + sum((C * (s * tau / (1 + s * tau)) for C, tau in self.branches), np.zeros((6, 6)))

    def shifted(self, a_T):
        """The same material at another temperature: all times multiplied by the shift factor ``a_T`` (below 1 when hotter)."""
        return MaxwellMaterial(self.C_inf, [(C, tau * a_T) for C, tau in self.branches])


def fit_prony(t, modulus, taus=None):
    """Fit relaxation data: ``(M0, [(fraction, tau), ...])`` with ``M(t) = M0 (1 - sum f + sum f exp(-t / tau))``.

    ``taus``: time constants (default: one per decade of the data).  Non-negative least squares on the relative error."""
    t, y = np.asarray(t, float), np.asarray(modulus, float)
    if (t <= 0).any() or (y <= 0).any():
        raise ValueError("times and moduli must be positive")
    if taus is None:
        lo, hi = np.floor(np.log10(t.min())), np.ceil(np.log10(t.max()))
        taus = 10.0 ** np.arange(lo, hi + 1)
    taus = np.asarray(taus, float)
    A = np.c_[np.ones(len(t)), np.exp(-t[:, None] / taus)]
    c, _ = nnls(A / y[:, None], np.ones(len(t)))
    return float(c.sum()), [(float(v / c.sum()), float(tau)) for v, tau in zip(c[1:], taus) if v > 0]


# ---------------------------------------------------------------------------------------------- history at the Gauss points
class _History:
    """Strain, branch strains and stresses at all Gauss points for ``cases`` independent load histories."""

    def __init__(self, materials, point_phase, weights, plane_stress, cases):
        self.mat = [m if isinstance(m, MaxwellMaterial) else MaxwellMaterial(m) for m in materials]
        self.of, self.w, self.ps, n = point_phase, weights, plane_stress, len(point_phase)
        self.at = [np.flatnonzero(point_phase == p) for p in range(len(self.mat))]
        self.eps = np.zeros((n, 6, cases))
        self.e = [[np.zeros((len(i), 6, cases)) for _ in m.branches] for m, i in zip(self.mat, self.at)]
        self.sig = np.zeros_like(self.eps)
        self.dissipated = np.zeros(cases)

    @staticmethod
    def _factors(dt, tau):
        x = dt / tau
        return np.exp(-x), (1.0 if x < 1e-12 else -np.expm1(-x) / x)

    def moduli(self, dt):
        """Step stiffness of each material (3x3 in plane stress) and the full matrices."""
        full = [m.C_inf + sum((C * self._factors(dt, tau)[1] for C, tau in m.branches), np.zeros((6, 6))) for m in self.mat]
        if not self.ps:
            return full, full
        return [A[np.ix_(_IN, _IN)] - A[np.ix_(_IN, _OUT)] @ np.linalg.solve(A[np.ix_(_OUT, _OUT)], A[np.ix_(_OUT, _IN)]) for A in full], full

    def memory(self, dt):
        """Stress that does not depend on the new strain."""
        h = np.zeros_like(self.eps)
        for m, i, e in zip(self.mat, self.at, self.e):
            for (C, tau), ei in zip(m.branches, e):
                a, g = self._factors(dt, tau)
                h[i] += np.einsum("ij,njc->nic", C, a * ei - g * self.eps[i])
        return h

    def condensed(self, h, full):
        if not self.ps:
            return h
        out = np.zeros((len(h), 3, h.shape[2]))
        for A, i in zip(full, self.at):
            out[i] = h[i][:, _IN] - np.einsum("ij,njc->nic", A[np.ix_(_IN, _OUT)] @ np.linalg.inv(A[np.ix_(_OUT, _OUT)]), h[i][:, _OUT])
        return out

    def commit(self, dt, eps, h, full):
        """Accept the step; ``eps`` has 3 components in plane stress, else 6."""
        if self.ps:
            new = np.zeros_like(self.eps)
            new[:, _IN] = eps
            for A, i in zip(full, self.at):
                new[np.ix_(i, _OUT)] = -np.einsum("ij,njc->nic", np.linalg.inv(A[np.ix_(_OUT, _OUT)]),
                                                 np.einsum("ij,njc->nic", A[np.ix_(_OUT, _IN)], eps[i]) + h[i][:, _OUT])
            eps = new
        for m, A, i, e in zip(self.mat, full, self.at, self.e):
            self.sig[i] = np.einsum("ij,njc->nic", A, eps[i]) + h[i]
            d = eps[i] - self.eps[i]
            for k, (C, tau) in enumerate(m.branches):
                a, g = self._factors(dt, tau)
                if dt > 0:                                                     # work of the damper, exact for a linear strain path
                    x = dt / tau
                    b = d / x
                    c = e[k] - b
                    q = [np.einsum("n,nic,ij,njc->c", self.w[i], u, C, v, optimize=True) for u, v in ((c, c), (c, b), (b, b))]
                    self.dissipated += -0.5 * np.expm1(-2 * x) * q[0] - 2 * np.expm1(-x) * q[1] + x * q[2]
                e[k] = a * e[k] + g * d
        self.eps = eps

    def stored(self):
        """Recoverable energy of each load case."""
        W = np.zeros(self.eps.shape[2])
        for m, i, e in zip(self.mat, self.at, self.e):
            for C, v in [(m.C_inf, self.eps[i])] + [(C, v) for (C, _), v in zip(m.branches, e)]:
                W += 0.5 * np.einsum("n,nic,ij,njc->c", self.w[i], v, C, v, optimize=True)
        return W


def _block(mats, of, w):
    """Sparse block-diagonal matrix of ``w * mats[of]``."""
    nc = len(mats[0])
    D = np.asarray(mats)[of] * w[:, None, None]
    r = np.arange(len(of) * nc).reshape(-1, nc)
    return sp.csr_matrix((D.ravel(), (np.repeat(r, nc, axis=1).ravel(), np.tile(r, (1, nc)).ravel())), shape=(r.size, r.size))


class _Stepper:
    """Factorisations by step size, shared by the two models."""

    keep = 6

    def _setup(self, dt):
        key = float("%.12g" % dt)
        if dt < 0:
            raise ValueError("the time step must not be negative")
        if key not in self._cache:
            while len(self._cache) >= self.keep:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = self._build(dt)
        return self._cache[key]


# ---------------------------------------------------------------------------------------------- structures
class ViscoelasticStructure(_Stepper):
    """Quasi-static structure of one or more viscoelastic or elastic materials.

    ``mesh``: ``Mesh`` or ``(nodes, elements)``, element types as in ``UnitCell``.  ``materials``: list of ``MaxwellMaterial``,
    ``Material`` or 6x6 stiffness; ``phase``: index per element.  ``kind``: ``"plane strain"`` or ``"plane stress"`` in 2-D.
    ``fixed``: degrees of freedom that are prescribed (value 0 unless given in :meth:`step`); node ``n`` has degrees of freedom
    ``dim * n + direction``.  After each step: ``u``, ``reaction``, ``time``, ``history``."""

    def __init__(self, mesh, materials, fixed, phase=None, kind="plane strain", thickness=1.0):
        if isinstance(materials, MaxwellMaterial) or hasattr(materials, "nu") or getattr(materials, "ndim", 0) == 2:
            materials = [materials]
        mats = [m if isinstance(m, MaxwellMaterial) else MaxwellMaterial(m) for m in materials]
        dim = (mesh.nodes if hasattr(mesh, "nodes") else np.asarray(mesh[0])).shape[1]
        if dim == 2 and kind not in ("plane strain", "plane stress"):
            raise ValueError("kind must be 'plane strain' or 'plane stress'")
        ps = dim == 2 and kind == "plane stress"
        c = UnitCell(mesh, [m.C0 for m in mats], phase, "plane stress" if ps else "full")
        self.nodes, self.elements, self.dim, self.cell_shape = c.nodes, c.elements, dim, c.w.shape
        self.B = c.B if ps or dim == 3 else c.B.tocsc()[:, np.flatnonzero(np.arange(c.B.shape[1]) % 3 != 2)].tocsr()
        w = c.w.ravel() * (thickness if dim == 2 else 1.0)
        self.history = _History(mats, np.repeat(c.phase, c.w.shape[1]), w, ps, 1)
        self.nc, n = c.nc, self.B.shape[1]
        self.fixed = np.unique(np.asarray(fixed, int))
        self.free = np.setdiff1d(np.arange(n), self.fixed)
        self.u, self.reaction, self.time, self._cache = np.zeros(n), np.zeros(n), 0.0, {}

    def _build(self, dt):
        A, full = self.history.moduli(dt)
        K = (self.B.T @ _block(A, self.history.of, self.history.w) @ self.B).tocsr()[self.free]
        return splu(K[:, self.free].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)), \
            K[:, self.fixed], full

    def step(self, dt, force=None, displacement=None):
        """Advance by ``dt`` (0 for a sudden change) to the given total nodal ``force`` (all degrees of freedom) and
        ``displacement`` of the ``fixed`` ones (array in the order of ``self.fixed``, or one number for all).  Returns ``u``."""
        lu, Kp, full = self._setup(dt)
        H, up = self.history, np.zeros(len(self.fixed))
        if displacement is not None:
            up[:] = displacement
        h = H.memory(dt)
        g = self.B.T @ (H.condensed(h, full)[:, :, 0] * H.w[:, None]).ravel()
        f = np.zeros(self.B.shape[1]) if force is None else np.asarray(force, float)
        u = np.zeros(self.B.shape[1])
        u[self.fixed] = up
        u[self.free] = lu.solve(f[self.free] - g[self.free] - Kp @ up)
        H.commit(dt, (self.B @ u).reshape(-1, self.nc, 1), h, full)
        s = H.sig[:, _IN, 0] if H.ps else H.sig[:, :, 0]
        self.reaction = self.B.T @ (s * H.w[:, None]).ravel() - f
        self.u, self.time = u, self.time + dt
        return u

    def run(self, times, force=None, displacement=None):
        """Step through ``times`` (the first may equal the current time: sudden load).  ``force`` and ``displacement`` are constants
        or functions of time.  Returns the displacements, one row per time."""
        def at(v, t):
            return v(t) if callable(v) else v
        return np.array([self.step(t - self.time if t > self.time else 0.0, at(force, t), at(displacement, t)) for t in times])

    def element_stress(self):
        """Average stress (6 components) of each element."""
        w = self.history.w.reshape(self.cell_shape)
        return np.einsum("eq,eqi->ei", w, self.history.sig[:, :, 0].reshape(self.cell_shape + (6,))) / w.sum(axis=1)[:, None]


# ---------------------------------------------------------------------------------------------- unit cells
class ViscoelasticCell(_Stepper):
    """Periodic unit cell with viscoelastic and elastic phases (``mesh``, ``phase`` as in ``UnitCell``, kind ``"full"``)."""

    def __init__(self, mesh, phases, phase=None, cases=1):
        if isinstance(phases, MaxwellMaterial):
            phases = [phases]
        self.materials = [m if isinstance(m, MaxwellMaterial) else MaxwellMaterial(m) for m in phases]
        self.cell = c = UnitCell(mesh, [m.C0 for m in self.materials], phase)
        m = c._masters()
        free = m == np.arange(len(m))
        T = sp.csr_matrix((np.ones(len(m)), (np.arange(len(m)), (np.cumsum(free) - 1)[m])), shape=(len(m), int(free.sum())))
        self.BT = (c.B @ sp.kron(T, sp.identity(3), format="csc")[:, 3:]).tocsr()
        self.volume, self._cache = c.volume, {}
        self.reset(cases)

    def reset(self, cases=1):
        """Virgin material, time 0, ``cases`` load histories in parallel."""
        c = self.cell
        self.history = _History(self.materials, np.repeat(c.phase, c.w.shape[1]), c.w.ravel(), False, cases)
        self.strain, self.stress, self.time = np.zeros((6, cases)), np.zeros((6, cases)), 0.0
        return self

    def _build(self, dt):
        A, full = self.history.moduli(dt)
        D = _block(A, self.history.of, self.history.w)
        I = sp.csr_matrix(np.tile(np.eye(6), (len(self.history.of), 1)))
        lu = splu((self.BT.T @ D @ self.BT).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        F = (self.BT.T @ D @ I).toarray()
        W = -lu.solve(F)
        C = ((I.T @ D @ I).toarray() + F.T @ W) / self.volume
        return lu, W, 0.5 * (C + C.T), full

    def step(self, dt, strain=None, stress=None):
        """Advance by ``dt`` (0 for a sudden change).  Per component give either the macroscopic ``strain`` or ``stress``; entries
        that are ``nan`` in ``strain`` are stress-controlled (stress 0 unless given).  Shape ``(6,)`` or ``(6, cases)``.
        Returns ``(strain, stress)``."""
        lu, W, C, full = self._setup(dt)
        H, n = self.history, self.strain.shape[1]

        def table(v, fill):
            v = np.full((6, n), fill) if v is None else np.asarray(v, float)
            return np.broadcast_to(v[:, None] if v.ndim == 1 else v, (6, n))
        E, S = table(strain, np.nan).copy(), table(stress, 0.0)
        h = H.memory(dt)
        hw = h * H.w[:, None, None]
        wh = -lu.solve(self.BT.T @ hw.reshape(-1, n))
        mean = (hw.sum(axis=0) + W.T @ (self.BT.T @ hw.reshape(-1, n))) / self.volume     # macroscopic stress at zero strain
        for c in range(n):
            k = np.isnan(E[:, c])
            if k.any():
                E[k, c] = np.linalg.solve(C[np.ix_(k, k)], S[k, c] - mean[k, c] - C[np.ix_(k, ~k)] @ E[~k, c])
        H.commit(dt, (self.BT @ (W @ E + wh)).reshape(-1, 6, n) + E, h, full)
        self.strain, self.stress, self.time = E, C @ E + mean, self.time + dt
        return self.strain, self.stress

    def _unit_steps(self, times, which):
        t = np.asarray(times, float)
        if (t < 0).any() or (np.diff(t) <= 0).any():
            raise ValueError("times must increase and not be negative")
        self.reset(6)
        self.step(0.0, **{which: np.eye(6)})
        out = []
        for v in t:
            if v > self.time:
                self.step(v - self.time, **{which: np.eye(6)})
            out.append((self.strain if which == "stress" else self.stress).copy())
        return np.array(out)

    def relaxation(self, times):
        """Effective stiffness ``C(t)`` at ``times``: stress after a sudden, constant unit strain.  Array ``(len(times), 6, 6)``."""
        return self._unit_steps(times, "strain")

    def creep(self, times):
        """Effective compliance ``S(t)`` at ``times``: strain after a sudden, constant unit stress."""
        return self._unit_steps(times, "stress")

    def carson(self, s):
        """Effective stiffness in the transformed domain (correspondence principle): an elastic solve with ``material.carson(s)``.

        For real ``s > 0``.  Independent of the time stepping, used to check it."""
        c = self.cell
        return UnitCell((c.nodes, c.elements), [m.carson(s) for m in self.materials], c.phase).solve()

    def element_stress(self, case=0):
        """Average stress of each element for one load case."""
        w = self.cell.w
        return np.einsum("eq,eqi->ei", w, self.history.sig[:, :, case].reshape(w.shape + (6,))) / w.sum(axis=1)[:, None]
