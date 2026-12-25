# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Epoxy laws with automatic gradients (optional PyTorch): ``GlassyPolymerMaterial`` and ``CrackingMaterial`` for fitting to test data.

Side by side with ``glassy_polymer.py`` and ``cracking.py``, which are not changed.  Purpose: exact derivatives of a simulated test with
respect to the material parameters, not speed.  Importing this module and :func:`fit` work without torch.

- :func:`point_test`: one material point, one strain or stress component prescribed over time, all other stresses zero.  Parameters may
  be torch tensors with ``requires_grad=True``; the result can be differentiated.
- :func:`fit`: least-squares fit of any parameters to several tests, with bounds.

How it works: the NumPy material solves every step.  The same step is then written once more in torch operations, starting from that
solution, with one Newton correction whose matrix is held constant.  The correction is zero in value, but gives the exact derivative
of the implicit solution (implicit function theorem).  The formulas are written once for NumPy and torch.

Parameters (dict): ``E, slope, g_inf, sigma_0`` and optionally ``alpha`` (0.13), ``nu`` (0.35) as in ``GlassyPolymerMaterial.from_decades``;
with ``strength`` and ``toughness`` also those of ``CrackingMaterial`` (``crack_alpha``, 0.13).

At kinks (the strength is just reached) the derivative is that of one side.

References (methods in this module are adopted from)
----------------------------------------------------
- Those of ``glassy_polymer.py`` and ``cracking.py``.
- Krantz & Parks (2013) The Implicit Function Theorem, Springer (derivative of an implicit solution).
- Levenberg (1944); Branch, Coleman & Li (1999) SIAM J. Sci. Comput. 21:1 (least squares with bounds, through SciPy).
"""
from __future__ import annotations

import numpy as np

from .cracking import _SMALLEST, CrackingMaterial
from .glassy_polymer import GlassyPolymerMaterial
from .torch_sparse_solver import _HAS_TORCH, _require_torch
from .viscoplasticity import _DEV, _M, _W

if _HAS_TORCH:
    import torch

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["point_test", "fit"]

DEFAULTS = dict(alpha=0.13, nu=0.35, crack_alpha=0.13)
NAMES = ("E", "slope", "g_inf", "sigma_0", "alpha", "nu", "strength", "toughness", "crack_alpha")


class _NumpyOps:
    """The operations used below; ``const`` makes a constant array, ``stop`` takes the value without derivative."""
    exp, expm1, log, log1p, tanh, sqrt, einsum = np.exp, np.expm1, np.log, np.log1p, np.tanh, np.sqrt, np.einsum
    where = staticmethod(np.where)
    const = staticmethod(lambda a: np.asarray(a, float))
    stop = staticmethod(lambda a: np.asarray(a, float))


class _TorchOps:
    def __init__(self, device="cpu"):
        _require_torch()
        self.device = device
        self.exp, self.expm1, self.log, self.log1p, self.tanh, self.sqrt, self.einsum = \
            torch.exp, torch.expm1, torch.log, torch.log1p, torch.tanh, torch.sqrt, torch.einsum

    def const(self, a):
        return torch.as_tensor(a, dtype=torch.float64, device=self.device)

    def where(self, c, a, b):
        return torch.where(torch.as_tensor(c, device=self.device), self.const(a), self.const(b))

    @staticmethod
    def stop(a):
        return a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a, float)


# ----------------------------------------------------------------------------- one step of the laws, once for NumPy and torch
def _glassy(xp, p, m, eps, state, dt, lam):
    """Stress of one point after a step, for the known value ``lam`` of ``-ln a``; ``m``: constants of the NumPy material."""
    old, e0 = state
    G, K = p["E"] / (2 * (1 + p["nu"])), p["E"] / (3 * (1 - 2 * p["nu"]))
    dev, one, w = xp.const(_DEV), xp.const(_M), xp.const(_W)
    f = xp.exp(p["slope"] * xp.const(np.arange(len(m.tau))))
    g = (1 - p["g_inf"]) * f / xp.einsum("i->", f)
    s_all, d = xp.einsum("ij,j->i", dev, eps), xp.einsum("ij,j->i", dev, eps - old)
    volume = K * xp.einsum("i,i->", eps, one)
    rate = xp.const(dt / m.tau)

    def stress(lam):
        r = rate * xp.exp(lam)
        tiny = xp.stop(r) < 1e-6
        q = xp.where(tiny, 1.0, r)
        c = xp.where(tiny, 1 - r / 2, -xp.expm1(-q) / q)
        e = xp.einsum("i,ij->ij", xp.exp(-r), e0) + xp.einsum("i,j->ij", c, d)
        return 2 * G * (p["g_inf"] * s_all + xp.einsum("i,ij->j", g, e)) + volume * one, e

    def defect(lam):                                                            # zero at the solution: lam = -ln a(stress(lam))
        s = stress(lam)[0]
        I1 = xp.einsum("i,i->", s, one)
        t = s - I1 / 3 * one
        J = xp.sqrt(0.5 * xp.einsum("i,i,i->", t, t, w) + 1e-300)
        x = 3 ** 0.5 * (J + p["alpha"] * I1) / (1 + 3 ** 0.5 * p["alpha"]) / p["sigma_0"]
        v = float(xp.stop(x))
        if v <= 0:
            return lam + 0 * x
        return lam - x * x / 6 if v < 1e-3 else lam + xp.log(2 * x) - x - xp.log1p(-xp.exp(-2 * x))
    h = 1e-5
    slope = (float(xp.stop(defect(xp.const(lam + h)))) - float(xp.stop(defect(xp.const(lam - h))))) / (2 * h)
    lam = xp.const(lam) - defect(xp.const(lam)) / slope
    s, e = stress(lam)
    return s, (eps, e)


def _crack(xp, p, size, sig, eps, state):
    """Limited stress of one point from the stress ``sig`` of the undamaged material; as ``CrackingMaterial.update``."""
    k0, r0, gap, old = state
    one, w, val = xp.const(_M), xp.const(_W), lambda a: float(xp.stop(a))
    b = 3 ** 0.5 * p["crack_alpha"]
    k_u = 2 * p["toughness"] / (p["strength"] * size) - p["strength"] / p["E"]
    I1 = xp.einsum("i,i->", sig, one)
    pull = 1.0 if val(I1) > 0 else 0.0
    t = sig - I1 / 3 * one
    J = xp.sqrt(1.5 * xp.einsum("i,i,i->", t, t, w) + 1e-300)
    X = t + pull * I1 / 3 * one
    A, push = J + b * pull * I1, -b * (1 - pull) * I1

    def limit(k):
        s = p["strength"] * (1 - k / k_u)
        return (1 + b) * (s if val(s) >= _SMALLEST * val(p["strength"]) else _SMALLEST * p["strength"])
    over, k, r = r0 * A - limit(k0) - push, k0, r0
    if val(over) > 0:
        P = (1 + b) * xp.einsum("i,i->", X, eps - old) / A
        if val(P) > 0:
            k = k0 + P * (over / (over - gap) if val(gap) < 0 else 1.0)
        new = (limit(k) + push) / A
        r = new if val(new) < val(r0) else r0
    return r * X + (sig - X), (k, r, r * A - limit(k) - push, eps)


# ----------------------------------------------------------------------------------------------------- a test on one point
def _materials(xp, params, decades, a_T, size):
    unknown = set(params) - set(NAMES)
    if unknown or {"E", "slope", "g_inf", "sigma_0"} - set(params) or ("strength" in params) != ("toughness" in params):
        raise ValueError("parameters: E, slope, g_inf, sigma_0; optional %s (strength and toughness together)%s"
                         % (", ".join(NAMES[4:]), "; unknown: %s" % sorted(unknown) if unknown else ""))
    p = {**DEFAULTS, **params}
    v = {k: float(xp.stop(q)) for k, q in p.items()}
    glassy = GlassyPolymerMaterial.from_decades(v["E"], v["nu"], v["slope"], v["g_inf"], v["sigma_0"], v["alpha"], decades, a_T)
    m = glassy
    if "strength" in v:
        if size is None:
            raise ValueError("a material that cracks needs the element size")
        m = CrackingMaterial(glassy, v["strength"], v["toughness"], v["crack_alpha"]).sized(np.array([float(size)]))
    return p, glassy, m


def _solve(m, eps, state, dt, free, target, tol=1e-10, max_iter=60):
    """Strain with the stress ``target`` in the components ``free``, by Newton with step control.  Returns strain, tangent, new state."""
    scale = max(np.abs(np.diag(m.C)).max() * 1e-6, np.abs(target).max())
    sig, T, new = m.update(eps[None], state, dt)
    r = sig[0, free] - target
    for _ in range(max_iter):
        size = np.abs(r).max() if len(r) else 0.0
        if size <= tol * scale:
            return eps, T[0], new
        step = np.linalg.solve(T[0][np.ix_(free, free)], -r)
        for cut in range(12):
            trial = eps.copy()
            trial[free] += step * 0.5 ** cut
            sig, T2, new2 = m.update(trial[None], state, dt)
            r2 = sig[0, free] - target
            if np.isfinite(r2).all() and np.abs(r2).max() < size:
                break
        eps, T, new, r = trial, T2, new2, r2
    raise RuntimeError("no equilibrium in this step; use smaller time steps")


def _replay(xp, params, times, strain, stress, component, decades, a_T, size):
    if (strain is None) == (stress is None):
        raise ValueError("give either strain or stress")
    p, glassy, m = _materials(xp, params, decades, a_T, size)
    times, given = np.asarray(times, float), np.asarray(stress if strain is None else strain, float)
    if times.shape != given.shape or times[0] < 0 or (np.diff(times) < 0).any():
        raise ValueError("times must not decrease and need one prescribed value each")
    c = int(component)
    free = np.array([i for i in range(6) if strain is None or i != c])
    crack = m is not glassy
    b = 3 ** 0.5 * p["crack_alpha"]
    eps, state, now = np.zeros(6), m.virgin(1), 0.0
    zero = xp.const(0.0)
    graph = (xp.const(np.zeros(6)), xp.const(np.zeros((len(glassy.tau), 6))))
    damage = (zero, xp.const(1.0), -(1 + b) * p["strength"], xp.const(np.zeros(6))) if crack else None
    out = []

    def step(e, dt, lam):
        s, g = _glassy(xp, p, glassy, e, graph, dt, lam)
        return _crack(xp, p, float(size), s, e, damage) + (g,) if crack else (s, None, g)
    for t, y in zip(times, given):
        dt, now = t - now, t
        target = np.zeros(len(free))
        start = eps.copy()
        if strain is None:
            target[c] = y
        else:
            start[c] = y
        eps, T, state = _solve(m, start, state, dt, free, target)
        lam = float((state[0] if crack else state)[1][0])
        e = xp.const(eps)
        s = step(e, dt, lam)[0]
        inv = np.zeros((6, 6))
        inv[np.ix_(free, free)] = np.linalg.inv(T[np.ix_(free, free)])
        goal = np.zeros(6)
        goal[free] = target
        e = e - xp.einsum("ij,j->i", xp.const(inv), s - xp.const(goal))              # zero in value; carries the derivative
        s, damage, graph = step(e, dt, lam)
        out.append(e[c] if strain is None else s[c])
    return out


def point_test(params, times, strain=None, stress=None, component=0, decades=range(-3, 17), a_T=1.0, size=None, device="cpu"):
    """Stress over time for a prescribed ``strain`` in ``component`` (0 = xx ... 3 = xy ...), or strain for a prescribed ``stress``.

    One value per entry of ``times`` (first-order steps, as in the NumPy classes); the material is at rest before.  ``params``: see the
    module text, numbers or torch scalars.  ``size``: element size, for materials that crack.  Returns a float64 torch tensor."""
    xp = _TorchOps(device)
    return torch.stack(_replay(xp, {k: xp.const(v) for k, v in params.items()}, times, strain, stress, component, decades, a_T, size))


# ------------------------------------------------------------------------------------------------------------ fitting
def fit(tests, start, bounds=None, fixed=None, decades=range(-3, 17), gradients="difference", **options):
    """Least-squares fit.  ``start``: dict of the parameters to find; ``fixed``: dict of the others; ``bounds``: ``{name: (low, high)}``.

    ``tests``: list of dicts with the arguments ``times``, ``strain`` or ``stress`` (and ``component``, ``a_T``, ``size``) of
    :func:`point_test`, the measured ``data`` (one value per time, ``nan`` = no measurement) and optionally ``weight``.  Errors are relative
    to the largest measured value of each test, so stresses and strains can be combined; every test counts the same.

    ``gradients``: ``"difference"`` (no torch needed, one more simulation per parameter) or ``"torch"`` (exact).  With few parameters
    differences are faster: 18 s against 36 s for four parameters and three tests, same result.  ``options`` go to
    ``scipy.optimize.least_squares``.  Returns ``(params, result)``: all parameters, and the SciPy result (``fun``, ``jac``, ``nfev``)."""
    from scipy.optimize import least_squares
    if gradients not in ("torch", "difference"):
        raise ValueError("gradients must be 'torch' or 'difference'")
    names, fixed = list(start), dict(fixed or {})
    scale = np.array([abs(float(start[n])) or 1.0 for n in names])
    low, high = (np.array([(bounds or {}).get(n, (-np.inf, np.inf))[i] for n in names], float) / scale for i in (0, 1))
    if gradients == "torch":
        _require_torch()
    runs = []
    for t in tests:
        t = dict(t)
        y, weight = np.asarray(t.pop("data"), float), t.pop("weight", 1.0)
        use = np.isfinite(y)
        args = {**dict(strain=None, stress=None, component=0, a_T=1.0, size=None), **t, "decades": decades}
        if len(y) != len(args["times"]) or not use.any():
            raise ValueError("every test needs one data value per time and at least one measurement")
        runs.append((args, np.flatnonzero(use), y[use], weight / np.abs(y[use]).max() / use.sum() ** 0.5))

    def params(x):
        return {**fixed, **{n: v * s for n, v, s in zip(names, x, scale)}}

    def residual(x):
        return np.concatenate([w * (np.array(_replay(_NumpyOps, params(x), **a))[i] - y) for a, i, y, w in runs])

    def jacobian(x):
        rows = []
        for a, i, _, w in runs:
            q = [torch.tensor(v * s, dtype=torch.float64, requires_grad=True) for v, s in zip(x, scale)]
            y = point_test({**fixed, **dict(zip(names, q))}, **a)
            for j in i:
                g = torch.autograd.grad(y[int(j)], q, retain_graph=True, allow_unused=True)
                rows.append([0.0 if v is None else w * s * float(v) for v, s in zip(g, scale)])
        return np.array(rows)
    x0 = np.array([float(start[n]) for n in names]) / scale
    res = least_squares(residual, x0, jac=jacobian if gradients == "torch" else "2-point", bounds=(low, high),
                        **{**({} if gradients == "torch" else {"diff_step": 1e-5}), **options})
    return {k: float(v) for k, v in params(res.x).items()}, res
