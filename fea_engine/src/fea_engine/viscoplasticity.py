# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Rate-dependent plasticity (Lemaitre-Chaboche) for structures and for unit cells of composites.  Small strains, no inertia.

Plastic flow starts when the equivalent stress exceeds the yield stress; the overstress sets its speed::

    f = J(s - X) - sigma_y - H p - Q (1 - exp(-b p)),      dp/dt = <f / K>^n,      J(s) = sqrt(3/2 s:s)
    X = sum_k X_k,      dX_k = 2/3 C_k d_eps_p - gamma_k X_k dp        (Armstrong-Frederick back-stresses)

Special cases: ``K = 0`` is rate-independent plasticity; ``sigma_y = 0`` without hardening is Norton creep,
``dp/dt = (J / K)^n``.  The elastic part is isotropic.

Each step is implicit Euler (first-order accurate, stable): one scalar equation per Gauss point, exact consistent tangent, global
Newton iterations.  Steps that do not converge are halved; strains above ``max_strain`` (0.5) are refused.

- ``ViscoplasticMaterial``: the material.  ``ViscoplasticStructure``: loads and supports, 3-D, plane strain, plane stress.
- ``ViscoplasticCell``: periodic unit cell with viscoplastic and elastic phases.

Component order: ``xx, yy, zz, xy, yz, zx`` with engineering shear strains, as in ``homogenization.py``.

References (methods in this module are adopted from)
----------------------------------------------------
- Lemaitre & Chaboche (1990) Mechanics of Solid Materials, Cambridge University Press (model).
- Chaboche (1989) Int. J. Plasticity 5:247 (several back-stresses).
- Simo & Hughes (1998) Computational Inelasticity, Springer (return mapping, consistent tangent).
- Hill (1950) The Mathematical Theory of Plasticity; Odqvist (1974) Mathematical Theory of Creep and Creep Rupture (cylinder solutions
  used as checks).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from ._sparse_direct import factor as _factor
from .homogenization import UnitCell, _stiffness
from .viscoelasticity import MaxwellMaterial

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["ViscoplasticMaterial", "ViscoplasticStructure", "ViscoplasticCell"]

_M = np.array([1.0, 1, 1, 0, 0, 0])
_DEV = np.diag([1, 1, 1, 0.5, 0.5, 0.5]) - np.outer(_M, _M) / 3                   # stress-like deviator of an engineering strain
_W = np.array([1.0, 1, 1, 2, 2, 2])                                            # weights of a double contraction of stresses


@dataclass
class ViscoplasticMaterial:
    """``E, nu``: elastic.  ``sigma_y, H, Q, b``: yield stress and isotropic hardening ``H p + Q (1 - exp(-b p))``.

    ``K, n``: overstress ``K (dp/dt)^(1/n)``; ``K = 0`` gives rate-independent plasticity.  ``kinematic``: list of ``(C, gamma)``,
    one per back-stress; ``gamma = 0`` is linear kinematic hardening.

    ``curve``: any other isotropic hardening, instead of ``sigma_y, H, Q, b``.  Either a table of ``(p, yield stress)`` pairs that
    starts at ``p = 0``, linear in between and constant after the last pair, or a function ``p -> (yield stress, slope)`` for an
    array ``p``.  The yield stress must be positive and must not fall."""
    E: float
    nu: float
    sigma_y: float = 0.0
    H: float = 0.0
    Q: float = 0.0
    b: float = 0.0
    K: float = 0.0
    n: float = 1.0
    kinematic: tuple = ()
    curve: object = None

    def __post_init__(self):
        if min(self.sigma_y, self.H, self.Q, self.b, self.K) < 0 or self.n <= 0 or any(min(k) < 0 for k in self.kinematic):
            raise ValueError("the parameters must not be negative and n must be positive")
        if self.curve is None:
            if self.sigma_y == 0 and self.K == 0:
                raise ValueError("a material without yield stress needs a viscosity K > 0")
            return
        if self.sigma_y or self.H or self.Q or self.b:
            raise ValueError("give either a hardening curve or sigma_y, H, Q and b")
        if not callable(self.curve):
            t = np.array(self.curve, float)
            if (t.ndim != 2 or t.shape[1] != 2 or t[0, 0] != 0 or (np.diff(t[:, 0]) <= 0).any() or (np.diff(t[:, 1]) < 0).any()
                    or t[0, 1] <= 0):
                raise ValueError("a hardening table needs (p, yield stress) pairs: p increasing from 0, stresses positive and not falling")
        elif not self.yield_stress(0.0) > 0:
            raise ValueError("the yield stress of the curve must be positive at p = 0")

    @property
    def G(self):
        return self.E / (2 * (1 + self.nu))

    @property
    def C(self):
        return MaxwellMaterial._iso(self.E / (3 * (1 - 2 * self.nu)), self.G)

    def yield_stress(self, p):
        """Yield stress at the accumulated plastic strain ``p``."""
        if self.curve is None:
            return self.sigma_y + self.H * p + self.Q * -np.expm1(-self.b * p)
        if callable(self.curve):
            return self.curve(p)[0]
        t = np.array(self.curve, float)
        return np.interp(p, t[:, 0], t[:, 1])

    def plastic_work(self, p):
        """Work of the plastic strain per volume at the accumulated plastic strain ``p``: the integral of :meth:`yield_stress` from 0 to ``p``."""
        p = np.asarray(p, float)
        if self.curve is None:
            hard = p + np.expm1(-self.b * p) / self.b if self.b > 0 else 0.0
            return self.sigma_y * p + 0.5 * self.H * p ** 2 + self.Q * hard
        if callable(self.curve):
            x, w = np.polynomial.legendre.leggauss(32)
            q = 0.5 * p[..., None] * (x + 1)
            return 0.5 * p * (self.yield_stress(q) @ w)
        t = np.array(self.curve, float)
        area = np.r_[0.0, np.cumsum(0.5 * (t[1:, 1] + t[:-1, 1]) * np.diff(t[:, 0]))]
        i = np.clip(np.searchsorted(t[:, 0], p, side="right") - 1, 0, len(t) - 1)
        return area[i] + 0.5 * (t[i, 1] + self.yield_stress(p)) * (p - t[i, 0])

    def hardening_slope(self, p):
        """Derivative of :meth:`yield_stress` with respect to ``p``."""
        if self.curve is None:
            return self.H + self.Q * self.b * np.exp(-self.b * p)
        if callable(self.curve):
            return self.curve(p)[1]
        t = np.array(self.curve, float)
        slopes = np.r_[np.diff(t[:, 1]) / np.diff(t[:, 0]), 0.0]
        return slopes[np.clip(np.searchsorted(t[:, 0], p, side="right") - 1, 0, len(slopes) - 1)]

    @classmethod
    def norton(cls, E, nu, A, n):
        """Elastic material with creep rate ``A sigma^n`` in uniaxial tension."""
        return cls(E, nu, K=A ** (-1.0 / n), n=n)

    def update(self, eps, state, dt):
        """Implicit step at many points: ``eps (N, 6)`` total strain, ``state = (eps_p, p, X)`` with shapes ``(N, 6), (N,),
        (N, m, 6)``.  Returns ``(sigma, tangent, new_state)``; the old state is not changed."""
        ep, p0, X = state
        G, N = self.G, len(eps)
        el = eps - ep
        s_tr = 2 * G * el @ _DEV
        press = self.E / (3 * (1 - 2 * self.nu)) * (el @ _M)
        c, g = (np.array([k[i] for k in self.kinematic], float) for i in (0, 1))
        active = np.zeros(N, bool)

        def shifted(dp, i):
            a = 1 / (1 + g * dp[:, None])                                       # (N, m)
            Z = s_tr[i] - np.einsum("nk,nkj->nj", a, X[i])
            return a, Z, np.sqrt(1.5 * (Z * Z) @ _W)

        Zeq0 = shifted(np.zeros(N), slice(None))[2]
        f0 = Zeq0 - self.yield_stress(p0)
        if self.K == 0 or dt > 0:
            active = f0 > 1e-12 * np.maximum(self.sigma_y, Zeq0)
        dp, i = np.zeros(N), np.flatnonzero(active)

        def residual(d):
            """Consistency equation; decreasing in ``d``.  Returns value, derivative and the parts needed by the tangent."""
            a, Z, Zeq = shifted(d, i)
            dZ = np.einsum("nk,nkj->nj", g * a * a, X[i])                       # dZ / d(dp)
            h = 3 * G + a @ c
            r = Zeq - h * d - self.yield_stress(p0[i] + d)
            dr = 1.5 * (Z * dZ) @ _W / np.maximum(Zeq, 1e-300) - 3 * G - (a * a) @ c - self.hardening_slope(p0[i] + d)
            if self.K > 0:
                v = self.K * (np.maximum(d, 0) / dt) ** (1 / self.n)
                r = r - v
                dr = dr - v / (self.n * np.maximum(d, 1e-300))
            return r, dr, Z, Zeq, dZ
        if len(i):
            lo, hi = np.zeros(len(i)), np.maximum(f0[i], 0) / (3 * G)
            hi = hi + (np.einsum("nk,nkj->nj", np.ones((len(i), len(c))), np.abs(X[i])).max(axis=1) * 4 / (3 * G) if len(c) else 0.0)
            d = np.minimum(hi, dt * (f0[i] / self.K) ** self.n) if self.K > 0 else 0.5 * hi
            d = np.maximum(d, 1e-3 * hi) if self.K == 0 else np.clip(d, 1e-30, None)
            for _ in range(200):
                r, dr, *_x = residual(d)
                lo, hi = np.where(r > 0, d, lo), np.where(r > 0, hi, d)
                if self.K > 0:                                                  # Newton in log(d): the power law has infinite slope at 0
                    with np.errstate(over="ignore", under="ignore"):
                        new = d * np.exp(np.clip(-r / (dr * d), -50, 50))
                else:
                    new = d - r / dr
                out = ~((new > lo) & (new < hi))
                new = np.where(out, np.where(lo > 0, np.sqrt(np.maximum(lo, 1e-300) * hi) if self.K > 0 else 0.5 * (lo + hi), 0.5 * hi if self.K == 0 else 1e-3 * hi), new)
                done = np.abs(new - d) <= 1e-14 * np.maximum(d, new)
                d = np.where(done, d, new)
                if done.all():
                    break
            dp[i] = d
        sig = s_tr + press[:, None] * _M
        T = np.broadcast_to(self.C, (N, 6, 6)).copy()
        ep1, X1 = ep.copy(), X.copy()
        if len(i):
            r, dr, Z, Zeq, dZ = residual(dp[i])
            m = Z / Zeq[:, None]                                                # flow direction: d_eps_p = 1.5 dp m
            d = dp[i][:, None]
            sig[i] -= 3 * G * d * m
            ep1[i] += 1.5 * d * m * _W
            if len(c):
                a = 1 / (1 + g * d)
                X1[i] = a[:, :, None] * (X[i] + c[None, :, None] * d[:, :, None] * m[:, None, :])
            q = 1.5 * m * _W                                                    # d J(Z) = q . dZ
            ddp = -2 * G * (q @ _DEV) / dr[:, None]                              # d(dp) / d(eps)
            P = 2 * G * _DEV[None] + dZ[:, :, None] * ddp[:, None, :]             # dZ / d(eps), with the dependence on dp
            dm = (P - m[:, :, None] * np.einsum("nj,njk->nk", q, P)[:, None, :]) / Zeq[:, None, None]
            T[i] -= 3 * G * (m[:, :, None] * ddp[:, None, :] + d[:, :, None] * dm)
        return sig, T, (ep1, p0 + dp, X1)

    def virgin(self, N):
        return np.zeros((N, 6)), np.zeros(N), np.zeros((N, len(self.kinematic), 6))


# ---------------------------------------------------------------------------------------------- common solver
class _Model:
    """Newton solver for ``strain = G q + given``; the subclasses define ``G``, the given strain and the forces."""

    _bond_terms = None                                                        # extra forces, see bonded_cell.py
    max_strain = 0.5                                                           # larger strains are refused: the theory is for small ones

    def _materials(self, mesh, materials, phase, kind, quad_order):
        if hasattr(materials, "nu") or getattr(materials, "ndim", 0) == 2:
            materials = [materials]
        self.materials = [m if hasattr(m, "update") else _stiffness(m) for m in materials]
        C0 = [m.C if hasattr(m, "update") else m for m in self.materials]
        c = UnitCell(mesh, C0, phase, kind, quad_order)
        self.nodes, self.elements, self.shape = c.nodes, c.elements, c.w.shape
        of = np.repeat(c.phase, c.w.shape[1])
        self.at = [np.flatnonzero(of == k) for k in range(len(C0))]
        size = np.repeat(c.w.sum(axis=1) ** (1 / self.nodes.shape[1]), c.w.shape[1])          # element size, for materials that crack
        self.materials = [m.sized(size[i]) if hasattr(m, "sized") else m for m, i in zip(self.materials, self.at)]
        self.w, self.ps, self.nc, n = c.w.ravel(), kind == "plane stress", c.nc, len(of)
        self.eps, self.sig, self.time = np.zeros((n, 6)), np.zeros((n, 6)), 0.0
        self.p = np.zeros(n)
        self.state = [m.virgin(len(i)) if hasattr(m, "update") else None for m, i in zip(self.materials, self.at)]
        self.elastic = np.array([self._condense(C)[0] if self.ps else C for C in C0])[of]
        return c

    @staticmethod
    def _condense(T):
        """Tangent for zero stress through the thickness (in-plane components, isotropic materials or fibres in the plane)."""
        a, b = [0, 1, 3], [2, 4, 5]
        X = np.linalg.solve(T[..., b, :][..., b], T[..., b, :][..., a])
        return T[..., a, :][..., a] - T[..., a, :][..., b] @ X, X

    def _points(self, e, dt):
        """Stress, tangent and trial state for the strain ``e`` (3 components in plane stress)."""
        if self.ps:
            full = self.eps.copy()
            full[:, [0, 1, 3]] = e
        else:
            full = e
        for it in range(50 if self.ps else 1):
            sig, T, new = np.zeros_like(full), np.zeros((len(full), 6, 6)), []
            for m, i, s in zip(self.materials, self.at, self.state):
                if s is None:
                    sig[i], T[i] = full[i] @ m, m
                    new.append(None)
                else:
                    sig[i], T[i], t = m.update(full[i], s, dt)
                    new.append(t)
            if not self.ps:
                return sig, sig, T, full, new
            out = sig[:, [2, 4, 5]]
            if np.abs(out).max() <= 1e-10 * max(np.abs(sig).max(), 1e-300):
                break
            full = full.copy()
            full[:, [2, 4, 5]] -= np.linalg.solve(T[:, [2, 4, 5]][:, :, [2, 4, 5]], out[:, :, None])[:, :, 0]
        else:
            raise FloatingPointError("plane stress iteration")
        return sig[:, [0, 1, 3]], sig, self._condense(T)[0], full, new

    def _matrix(self, G, T):
        nc = self.nc
        D = T * self.w[:, None, None]
        r = np.arange(len(D) * nc).reshape(-1, nc)
        D = sp.csr_matrix((D.ravel(), (np.repeat(r, nc, axis=1).ravel(), np.tile(r, (1, nc)).ravel())), shape=(r.size, r.size))
        return (G.T @ D @ G).tocsc()

    def _advance(self, dt, G, given, f, q, tol, max_iter):
        """One implicit step.  Returns the new ``q`` or None."""
        old = self.eps[:, [0, 1, 3]] if self.ps else self.eps
        s_old = self.sig[:, [0, 1, 3]] if self.ps else self.sig
        absG = abs(G).T
        floor = np.linalg.norm(absG @ np.repeat(self.w * 1e-13 * np.abs(self.elastic).max(), self.nc)) / tol      # rounding, no load
        for start in (self._tangent, self.elastic):                                # predictor: last tangent, then elastic
            de = (given + (G @ q).reshape(-1, self.nc)) - old
            r = f - G.T @ ((s_old + np.einsum("nij,nj->ni", start, de)) * self.w[:, None]).ravel()
            K = self._matrix(G, start)
            if self._bond_terms is not None:
                fb, Kb, _, _ = self._bond_terms(q, dt)
                r, K = r - fb, K + Kb
            try:
                x = q + _factor(K).solve(r)
                last = None
                for it in range(max_iter):
                    s, sig, T, full, new = self._points(given + (G @ x).reshape(-1, self.nc), dt)
                    r = f - G.T @ (s * self.w[:, None]).ravel()
                    size, ref = np.linalg.norm(r), np.linalg.norm(absG @ np.abs(s * self.w[:, None]).ravel()) + np.linalg.norm(f)
                    if self._bond_terms is not None:
                        fb, Kb, a, trial = self._bond_terms(x, dt)
                        r = r - fb
                        size, ref = np.linalg.norm(r), ref + np.linalg.norm(a)
                    if not np.isfinite(size):
                        break
                    if size <= tol * max(ref, floor):
                        if np.abs(full).max() > self.max_strain:              # collapse, found as a far-away equilibrium
                            break
                        self.eps, self.sig, self.state, self._tangent, self.iterations = full, sig, new, T, it
                        if self._bond_terms is not None:
                            self._accept_bond(trial)
                        for i, t in zip(self.at, new):
                            if t is not None:
                                self.p[i] = t[1]
                        return x
                    if last is not None and size > last[0] and last[2] > 1 / 64:          # step back along the last direction
                        a = 0.5 * last[2]
                        x = last[1] + a * last[3]
                        last = (last[0], last[1], a, last[3])
                        continue
                    d = _factor(self._matrix(G, T) + Kb if self._bond_terms is not None else self._matrix(G, T)).solve(r)
                    last = (size, x, 1.0, d)
                    x = x + d
            except (RuntimeError, FloatingPointError, np.linalg.LinAlgError):
                pass
        return None

    def element_average(self, values):
        """Average over each element of a quantity at the Gauss points, for example ``self.sig`` or ``self.p``."""
        w = self.w.reshape(self.shape)
        v = np.asarray(values).reshape(self.shape + np.shape(values)[1:])
        return np.einsum("eq,eq...->e...", w, v) / w.sum(axis=1).reshape((-1,) + (1,) * (v.ndim - 2))

    def element_stress(self):
        """Average stress (6 components) of each element."""
        return self.element_average(self.sig)


class ViscoplasticStructure(_Model):
    """Quasi-static structure.  ``mesh, phase, kind, thickness, fixed`` as in ``ViscoelasticStructure``; ``materials``: list of
    ``ViscoplasticMaterial``, ``GlassyPolymerMaterial``, ``Material`` or 6x6 stiffness.

    Plastic flow keeps the volume, so linear elements lock in plane strain and 3-D: use Quad8 or Hex20 with ``quad_order=2``.
    After each step: ``u``, ``reaction``, ``time`` and at the Gauss points ``sig``, ``p`` (accumulated plastic strain)."""

    def __init__(self, mesh, materials, fixed, phase=None, kind="plane strain", thickness=1.0, quad_order=None):
        dim = (mesh.nodes if hasattr(mesh, "nodes") else np.asarray(mesh[0])).shape[1]
        if dim == 2 and kind not in ("plane strain", "plane stress"):
            raise ValueError("kind must be 'plane strain' or 'plane stress'")
        c = self._materials(mesh, materials, phase, "plane stress" if dim == 2 and kind == "plane stress" else "full", quad_order)
        B = c.B if self.ps or dim == 3 else c.B.tocsc()[:, np.flatnonzero(np.arange(c.B.shape[1]) % 3 != 2)]
        self.w = self.w * (thickness if dim == 2 else 1.0)
        self.B, n = B.tocsc(), B.shape[1]
        self.fixed = np.unique(np.asarray(fixed, int))
        self.free = np.setdiff1d(np.arange(n), self.fixed)
        self.G = self.B[:, self.free].tocsr()
        self.u, self.reaction, self._f, self._tangent = np.zeros(n), np.zeros(n), np.zeros(n), self.elastic

    def step(self, dt, force=None, displacement=None, tol=1e-9, max_iter=25, cutbacks=8):
        """Advance by ``dt`` to the given total ``force`` and ``displacement`` of the ``fixed`` degrees of freedom.

        ``dt = 0`` is a sudden change: elastic if ``K > 0``.  Without convergence the step is halved, with loads interpolated."""
        if dt < 0:
            raise ValueError("the time step must not be negative")
        f1 = np.zeros(len(self.u)) if force is None else np.asarray(force, float)
        up1 = np.zeros(len(self.fixed))
        if displacement is not None:
            up1[:] = displacement
        f0, up0, done, part, cuts = self._f, self.u[self.fixed].copy(), 0.0, 1.0, 0
        while done < 1 - 1e-12:
            a = min(1.0, done + part)
            f, up = f0 + a * (f1 - f0), up0 + a * (up1 - up0)
            given = (self.B[:, self.fixed] @ up).reshape(-1, self.nc)
            x = self._advance((a - done) * dt, self.G, given, f[self.free], self.u[self.free], tol, max_iter)
            if x is None:
                part, cuts = 0.5 * part, cuts + 1
                if cuts > cutbacks:
                    raise RuntimeError("no solution with strains below %g after time %g; the load may exceed the plastic limit, or creep went too far"
                                       % (self.max_strain, self.time))
                continue
            self.u = np.zeros(len(self.u))
            self.u[self.free], self.u[self.fixed] = x, up
            self.time, done = self.time + (a - done) * dt, a
        self._f = f1
        s = self.sig[:, [0, 1, 3]] if self.ps else self.sig
        self.reaction = self.B.T @ (s * self.w[:, None]).ravel() - f1
        return self.u

    def run(self, times, force=None, displacement=None, **options):
        """Step through ``times`` (a first entry equal to the current time is a sudden load); constants or functions of time.
        Returns the displacements, one row per time."""
        def at(v, t):
            return v(t) if callable(v) else v
        return np.array([self.step(max(t - self.time, 0.0), at(force, t), at(displacement, t), **options).copy() for t in times])


class ViscoplasticCell(_Model):
    """Periodic unit cell (``mesh, phase`` as in ``UnitCell``, kind ``"full"``) with viscoplastic and elastic phases."""

    def __init__(self, mesh, phases, phase=None, quad_order=None):
        c = self._materials(mesh, phases, phase, "full", quad_order)
        m = self._periodic_masters(c)
        free = m == np.arange(len(m))
        T = sp.csr_matrix((np.ones(len(m)), (np.arange(len(m)), (np.cumsum(free) - 1)[m])), shape=(len(m), int(free.sum())))
        self._T = sp.kron(T, sp.identity(3), format="csc")[:, 3:]
        self.BT = (c.B @ self._T).tocsr()
        self.one = sp.csc_matrix(np.tile(np.eye(6), (len(self.w), 1)))
        self.volume, self._tangent = c.volume, self.elastic
        self.fluctuation, self.strain, self.stress = np.zeros(self.BT.shape[1]), np.zeros(6), np.zeros(6)
        self._thermal = np.zeros((len(self.w), 6))

    @staticmethod
    def _periodic_masters(cell):
        return cell._masters()

    def _expand_thermal(self, thermal):
        if thermal is None:
            return self._thermal
        if isinstance(thermal, np.ndarray) and thermal.shape == (len(self.w), 6):
            return thermal
        if len(thermal) != len(self.at):
            raise ValueError("thermal must have one entry per phase (scalar or 6-vector), or shape (n_gp, 6)")
        out = np.zeros((len(self.w), 6))
        for i, v in zip(self.at, thermal):
            out[i] = [v, v, v, 0.0, 0.0, 0.0] if np.ndim(v) == 0 else np.asarray(v, float)
        return out

    def step(self, dt, strain=None, stress=None, thermal=None, tol=1e-9, max_iter=25, cutbacks=8):
        """Advance by ``dt``.  Per component give the macroscopic ``strain`` or, where ``strain`` is ``nan``, the ``stress`` (0 by
        default).  ``thermal``: per-phase thermal strain (scalar or 6-vector per phase); kept constant if omitted.
        Returns ``(strain, stress)``."""
        if dt < 0:
            raise ValueError("the time step must not be negative")
        E1 = np.full(6, np.nan) if strain is None else np.array(strain, float)
        k = np.isnan(E1)
        S1 = np.zeros(6) if stress is None else np.asarray(stress, float)
        th0, th1 = self._thermal.copy(), self._expand_thermal(thermal)
        E0, S0, done, part, cuts = self.strain, self.stress, 0.0, 1.0, 0
        G = sp.hstack([self.BT, self.one[:, np.flatnonzero(k)]], format="csr")
        nw = self.BT.shape[1]
        while done < 1 - 1e-12:
            a = min(1.0, done + part)
            E = np.where(k, 0.0, E0 + a * (np.where(k, 0.0, E1) - E0))
            th = th0 + a * (th1 - th0)
            f = np.r_[np.zeros(nw), self.volume * (S0 + a * (S1 - S0))[k]]
            x = self._advance((a - done) * dt, G, np.broadcast_to(E, self.sig.shape) - th, f, np.r_[self.fluctuation, self.strain[k]], tol, max_iter)
            if x is None:
                part, cuts = 0.5 * part, cuts + 1
                if cuts > cutbacks:
                    raise RuntimeError("no solution with strains below %g after time %g" % (self.max_strain, self.time))
                continue
            E[k] = x[nw:]
            self.fluctuation, self.strain, self._thermal = x[:nw], E, th
            self.stress = self.w @ self.sig / self.volume
            self.time, done = self.time + (a - done) * dt, a
        return self.strain, self.stress

    def tangent(self):
        """Macroscopic tangent ``d stress / d strain`` (6x6) of the last step, consistent with the implicit update: what a finite
        element model needs that uses this cell as its material.  The elastic stiffness before the first step.  If the last step
        was halved because it did not converge, it belongs to the last part of the step only."""
        T = self._tangent
        wT = T * self.w[:, None, None]
        A = wT.sum(axis=0)
        if self.BT.shape[1]:                                                   # minus the part taken up by the fluctuation
            D = wT.reshape(-1, 6)
            right = np.asarray(self.BT.T @ D)                                  # d(internal force) / d(macroscopic strain)
            left = np.asarray(self.BT.T @ np.swapaxes(wT, 1, 2).reshape(-1, 6)).T
            lu = _factor(self._matrix(self.BT, T))
            A = A - left @ np.column_stack([lu.solve(right[:, i]) for i in range(6)])
        return A / self.volume

    def run(self, times, strain=None, stress=None, **options):
        """Step through ``times``; ``strain`` and ``stress`` as in :meth:`step`, constants or functions of time.  Returns the
        histories ``(strain, stress)``, one row per time."""
        def at(v, t):
            return v(t) if callable(v) else v
        out = [tuple(v.copy() for v in self.step(max(t - self.time, 0.0), at(strain, t), at(stress, t), **options)) for t in times]
        return np.array([o[0] for o in out]), np.array([o[1] for o in out])
