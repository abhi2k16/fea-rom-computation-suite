# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
appB_derivatives.py -- numbers, figures, tables and listing output of Appendix B (derivatives of a computation).

    PYTHONPATH=fea_engine/src python packages_book/book_v4/scripts/appB_derivatives.py        (from the repository root; no PyTorch needed)

The example is the rail of Chapter 1 (ch01_rail.py): from the deflection under a passing wheel the stiffness of the bed is found.  The "measured"
values are made with the model and noise.  Long runs are kept in cache/appB_*.json.  Writes figures/appB_*_v4.pdf, tables/appB_*_v4.*,
tables/numbers_appB_v4.tex (prefix cdv).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.sparse.linalg import splu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "fea_engine" / "src"), str(ROOT / "fea_engine" / "tests")]
import palette as pal
import ch01_rail as R
from ch17_assets import BLUE, CACHE, FIG, GOLD, GREY, RED, TAB
from fea_engine import elements as elmod
from fea_engine.differentiable import AdditiveCorrection, _newton_equilibrium, adjoint_gradient, corrected_residual, corrected_tangent
from fea_engine.elements.nonlinear_solids import Tet4NeoHookean
from fea_engine.material import NeoHookeanMaterial
from fea_engine.mesh import Mesh
from fea_engine.solver import FESystem

N = {}


def num(k, v):
    N["cdv" + k] = str(v)


def sci(x, d=0):
    m, e = ("%.*e" % (d, x)).split("e"); return "$%s\\times10^{%d}$" % (m, int(e))


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", dpi=250); plt.close(fig)


def stored(name, run):
    f = CACHE / ("appB_%s.json" % name)
    if not f.exists():
        f.write_text(json.dumps(run()))
    return json.loads(f.read_text())


# ------------------------------------------------------------------------------------------------ a small tape
# [tape]
class Var:
    """A number that remembers how it was computed."""
    def __init__(self, value, parents=()):
        self.value, self.parents, self.grad = value, parents, 0.0
    def __add__(a, b):
        b = var(b); return Var(a.value + b.value, ((a, 1.0), (b, 1.0)))
    def __mul__(a, b):
        b = var(b); return Var(a.value * b.value, ((a, b.value), (b, a.value)))
    def __pow__(a, n):
        return Var(a.value ** n, ((a, n * a.value ** (n - 1)),))
    __radd__, __rmul__ = __add__, __mul__
    def __neg__(a): return a * -1.0
    def __sub__(a, b): return a + var(b) * -1.0
    def __rsub__(a, b): return var(b) + a * -1.0
    def __truediv__(a, b): return a * var(b) ** -1

def var(x):
    return x if isinstance(x, Var) else Var(float(x))

def backward(out):
    """Derivative of `out` with respect to every number it was computed from."""
    order, seen, todo = [], set(), [(out, False)]
    while todo:
        v, done = todo.pop()
        if done:
            order.append(v)
        elif id(v) not in seen:
            seen.add(id(v)); todo.append((v, True))
            todo += [(p, False) for p, _ in v.parents]
    for v in order:
        v.grad = 0.0
    out.grad = 1.0
    for v in reversed(order):
        for p, slope in v.parents:
            p.grad += slope * v.grad
# [end]


def det3(F):
    return F[0][0] * (F[1][1] * F[2][2] - F[1][2] * F[2][1]) - F[0][1] * (F[1][0] * F[2][2] - F[1][2] * F[2][0]) + F[0][2] * (F[1][0] * F[2][1] - F[1][1] * F[2][0])


def energy(u, dN, volume, mat):
    """Strain energy of a rubber tetrahedron, written once for numbers and for Var."""
    F = [[(1.0 if i == j else 0.0) + sum(u[3 * a + i] * float(dN[j, a]) for a in range(4)) for j in range(3)] for i in range(3)]
    J, I1 = det3(F), sum(F[i][j] * F[i][j] for i in range(3) for j in range(3))
    return volume * (0.5 * mat.mu * (I1 * J ** (-2.0 / 3.0) - 3.0) + 0.5 * mat.kappa * (J - 1.0) ** 2)


def rubber():
    X = np.array([[0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]); mat = NeoHookeanMaterial(E=1.0, nu=0.3); el = Tet4NeoHookean(); u = 0.15 * np.random.default_rng(1).standard_normal(12)
    _, dN, vol = el._deformation_gradient(X, u); f = el.internal_force(X, u, mat)
    q = [Var(v) for v in u]; W = energy(q, dN, vol, mat); backward(W); g = np.array([v.grad for v in q]); num("TapeForce", sci(abs(g - f).max() / abs(f).max()))
    seen = {id(W): W}; todo = [W]
    while todo:
        for p, _ in todo.pop().parents:
            if id(p) not in seen:
                seen[id(p)] = p; todo.append(p)
    num("TapeSize", len(seen))
    K = np.array([np.imag(el.internal_force(X, u.astype(complex) + 1j * 1e-30 * d, mat)) / 1e-30 for d in np.eye(12)]).T; top = abs(K).max(); hs = np.logspace(-13, -1, 25); force = lambda v: el.internal_force(X, v, mat); err = dict(one=[], two=[], cs=[])
    for h in hs:
        err["one"].append(abs(np.array([(force(u + h * d) - f) / h for d in np.eye(12)]).T - K).max() / top); err["two"].append(abs(np.array([(force(u + h * d) - force(u - h * d)) / 2 / h for d in np.eye(12)]).T - K).max() / top)
        err["cs"].append(max(abs(np.array([np.imag(el.internal_force(X, u.astype(complex) + 1j * h * d, mat)) / h for d in np.eye(12)]).T - K).max() / top, 1e-17))
    num("OneBest", sci(min(err["one"]))); num("TwoBest", sci(min(err["two"]))); num("TwoStep", sci(hs[int(np.argmin(err["two"]))])); num("TwoDefault", sci(abs(el.tangent_stiffness(X, u, mat) - K).max() / top)); num("Asym", sci(abs(K - K.T).max() / top))
    # the tangent from the tape: derivative of each force, itself a gradient of the energy written out by hand below
    def forces(q):
        F = [[(1.0 if i == j else 0.0) + sum(q[3 * a + i] * float(dN[j, a]) for a in range(4)) for j in range(3)] for i in range(3)]; J, I1 = det3(F), sum(F[i][j] * F[i][j] for i in range(3) for j in range(3))
        cof = [[F[(i + 1) % 3][(j + 1) % 3] * F[(i + 2) % 3][(j + 2) % 3] - F[(i + 1) % 3][(j + 2) % 3] * F[(i + 2) % 3][(j + 1) % 3] for j in range(3)] for i in range(3)]
        a, b = J ** (-2.0 / 3.0) * mat.mu, (J - 1.0) * mat.kappa - I1 * J ** (-5.0 / 3.0) * (mat.mu / 3.0); P = [[F[i][j] * a + cof[i][j] * b for j in range(3)] for i in range(3)]
        return [sum(P[i][j] * float(dN[j, n]) for j in range(3)) * vol for n in range(4) for i in range(3)]
    q = [Var(v) for v in u]; out = forces(q); T = []
    for r in out:
        backward(r); T.append([v.grad for v in q])
    num("TapeTangent", sci(abs(np.array(T) - K).max() / top)); return hs, err, abs(np.array(T) - K).max() / top


# ------------------------------------------------------------------------------------------------ the track
class Track:
    """Rail on a bed that only pushes, with one stiffness per sleeper bay; every element at once."""

    def __init__(self, bay=0.6, h=0.15, length=36.0):
        n = int(round(length / h)); self.x = np.linspace(0, length, n + 1); self.h = h; self.nd = 2 * (n + 1); s, w = np.polynomial.legendre.leggauss(4); rows, cols, val = [], [], []; self.weight = np.tile(w * h / 2, n)
        for e in range(n):
            for g, z in enumerate(s):
                rows += [4 * e + g] * 4; cols += list(range(2 * e, 2 * e + 4)); val += list(R.hermite((1 + z) / 2, h))
        self.H = sp.csr_matrix((val, (rows, cols)), shape=(4 * n, self.nd)); self.HT = self.H.T.tocsr(); self.m = int(round(length / bay)); self.bay = np.repeat(np.minimum((((self.x[:-1] + h / 2) / bay).astype(int)), self.m - 1), 4)
        S, _, _, _ = R.model(h=h, length=length, void=None); S.assemble_stiffness({"rail": R.EI, "bed": R.Ballast(0.0)}); self.K = sp.csc_matrix(S.K); self.q = R.weight(S, self.x); self.solves = 0

    def load(self, p):
        return self.q + R.MovingWheels(self.x, R.WHEEL, 0.0, p).force_at(0.0, self.nd, 2)

    def state(self, k, F, u):
        """Newton's method; returns the displacement and the factorised tangent."""
        kw = k[self.bay] * self.weight
        for _ in range(60):
            v = self.H @ u; on = v < 0; r = F - self.K @ u - self.HT @ (kw * on * v); A = splu((self.K + self.HT @ sp.diags(kw * on) @ self.H).tocsc()); self.solves += 1
            if np.linalg.norm(r) < 1e-9 * np.linalg.norm(F):
                return u, A, on
            u = u + A.solve(r)
        raise RuntimeError("no equilibrium")

    def deflection(self, k, places):
        u = np.zeros(self.nd) - 1e-6; out = []
        for p in places:
            F = self.load(p); u, _, _ = self.state(k, F, u); out.append(-(F - self.q) @ u / R.WHEEL)
        return np.array(out)

    def loss(self, k, places, data, noise, gradient=True):
        """Half the sum of squared deviations and its derivative with respect to all bays: one more solution per place."""
        u = np.zeros(self.nd) - 1e-6; L, g = 0.0, np.zeros(self.m)
        for p, d in zip(places, data):
            F = self.load(p); u, A, on = self.state(k, F, u); c = -(F - self.q) / R.WHEEL; e = (c @ u - d) / noise; L += 0.5 * e * e
            if gradient:
                lam = A.solve(-c * e / noise); g += np.bincount(self.bay, self.weight * on * (self.H @ u) * (self.H @ lam), minlength=self.m)
        return L, g


def truth(t):
    """Stiffness per bay: sound bed, a soft place, and a stiff one on a small bridge."""
    c = (np.arange(t.m) + 0.5) * 0.6; return 1e6 * np.where((c > 9) & (c < 12.6), 10.0, np.where((c > 21) & (c < 27), 70.0, 30.0))


def identify():
    t = Track(); k = truth(t); places = np.arange(3.0, 33.01, 0.3); noise = 0.02e-3; d = t.deflection(k, places) + noise * np.random.default_rng(3).standard_normal(len(places)); o = dict(places=places.tolist(), data=d.tolist(), k=k.tolist(), start=t.deflection(np.full(t.m, 30e6), places).tolist())
    B = sp.csr_matrix(R.Bed().internal_force(np.array([[0.0], [t.h]]), np.array([-1e-3, 2e-4, -2e-3, 1e-4]), R.Ballast(30e6))[None]).toarray()[0]; z = np.zeros(t.nd); z[:4] = [-1e-3, 2e-4, -2e-3, 1e-4]; o["same"] = float(abs((t.HT @ (30e6 * t.weight * (t.H @ z < 0) * (t.H @ z)))[:4] - B).max() / abs(B).max())
    D = np.diff(np.eye(t.m), axis=0)
    for alpha in (0.3, 1.0, 3.0, 10.0):
        hist = []

        def f(y):
            L, g = t.loss(1e6 * np.exp(y), places, d, noise); hist.append(L); s = D @ y; return L + 0.5 * alpha * s @ s, g * 1e6 * np.exp(y) + alpha * D.T @ s
        t0 = time.perf_counter(); r = minimize(f, np.full(t.m, np.log(30.0)), jac=True, method="L-BFGS-B", options=dict(maxiter=400, maxfun=500)); o["a%g" % alpha] = dict(k=(1e6 * np.exp(r.x)).tolist(), misfit=float(2 * t.loss(1e6 * np.exp(r.x), places, d, noise, False)[0] / len(places)), runs=len(hist), seconds=time.perf_counter() - t0, fit=t.deflection(1e6 * np.exp(r.x), places).tolist(), hist=hist)
        print(alpha, o["a%g" % alpha]["misfit"], len(hist), o["a%g" % alpha]["seconds"], flush=True)
    return o


def gradients():
    """Check of the gradient, and its cost against the number of parameters."""
    t = Track(); k = np.full(t.m, 30e6); places = np.arange(3.0, 33.01, 0.6); d = t.deflection(truth(t), places); L, g = t.loss(k, places, d, 2e-5); j = 18; o = dict(steps=[], err=[], cost=[])
    for e in np.logspace(-8, -1, 15):
        p, m = k.copy(), k.copy(); p[j] *= 1 + e; m[j] *= 1 - e; o["steps"].append(e); o["err"].append(abs((t.loss(p, places, d, 2e-5, False)[0] - t.loss(m, places, d, 2e-5, False)[0]) / (2 * e * k[j]) / g[j] - 1))
    F = t.load(18.0); u, A, on = t.state(k, F, np.zeros(t.nd) - 1e-6); K = (t.K + t.HT @ sp.diags(k[t.bay] * t.weight * on) @ t.H).toarray(); c = -(F - t.q) / R.WHEEL
    a = adjoint_gradient(K, c, lambda lam: np.bincount(t.bay, t.weight * on * (t.H @ u) * (t.H @ lam), minlength=t.m)); lam = A.solve(-c); b = np.bincount(t.bay, t.weight * on * (t.H @ u) * (t.H @ lam), minlength=t.m); o["package"] = float(abs(a - b).max() / abs(a).max())
    for bay in (12.0, 6.0, 3.0, 1.2, 0.6, 0.3):
        q = Track(bay=bay); kk = np.full(q.m, 30e6); best = lambda f: min((lambda s: (f(), time.perf_counter() - s)[1])(time.perf_counter()) for _ in range(3)); plain = best(lambda: q.loss(kk, places, d, 2e-5, False)); adj = best(lambda: q.loss(kk, places, d, 2e-5)); o["cost"].append([q.m, plain, adj])
    s = time.perf_counter(); q = Track(); b0 = q.loss(k, places, d, 2e-5, False)[0]; fd = []
    for i in range(q.m):
        p = k.copy(); p[i] *= 1 + 1e-6; fd.append((q.loss(p, places, d, 2e-5, False)[0] - b0) / (1e-6 * k[i]))
    o["fd_seconds"] = time.perf_counter() - s; o["fd_diff"] = float(abs(np.array(fd) - g).max() / abs(g).max()); return o


# ------------------------------------------------------------------------------------------------ correction term, epoxy
# [truss]
class Linear(AdditiveCorrection):                 # an additional force theta * A u
    def __init__(self, theta, A, slope=True):
        self.theta, self.A, self.slope = theta, A, slope
    def value(self, u):
        return self.theta * (self.A @ u)
    def jacobian(self, u):
        return self.theta * self.A if self.slope else 0 * self.A
# [end]


def truss():
    s = FESystem(Mesh(nodes=np.array([[-1.0, 0.0], [0.0, 0.6], [1.0, 0.0]]), elements=np.array([[0, 1], [1, 2]]), dim=2), elmod.TrussTL2D()); s.fix_dofs([0, 2], [0, 1]); s.add_nodal_force([1], 1, -2.0e6); return s, (210e9, 2e-4), s.F.copy()


def correction():
    out = []
    for slope in (True, False):
        s, mat, F = truss(); c = Linear(6.0e6, np.array([[1.0, 0.3], [0.3, 1.0]]), slope); u = np.zeros(s.n_dof); h = []
        for _ in range(40):
            r = corrected_residual(s, u, mat, c, F_ext=F)[0]; h.append(np.linalg.norm(r) / np.linalg.norm(F)); u[s.free_dofs] += np.linalg.solve(corrected_tangent(s, u, mat, c), r)
        out.append(h)
    n = [int(np.flatnonzero(np.array(h) < 1e-10)[0]) for h in out]; num("ItWith", n[0]); num("ItWithout", n[1])
    # explicit calibration: a constant force per unknown is the gap at the reference state
    s, mat, F = truss(); ref = _newton_equilibrium(s, (1.1 * 210e9, 2e-4), None, F.copy(), tol=1e-12)[1]; w = np.zeros(s.n_dof); w[s.free_dofs] = ref; gap = (F - s.assemble_internal_force(w, mat))[s.free_dofs]
    c = Linear(0.0, np.zeros((2, 2))); c.value = lambda u: gap; c.jacobian = lambda u: np.zeros((2, 2)); got = _newton_equilibrium(s, mat, c, F.copy(), tol=1e-12)[1]; num("GapErr", sci(abs(got - ref).max() / abs(ref).max()))
    s.F[:] = F2 = 0.5 * F; ref2 = _newton_equilibrium(s, (1.1 * 210e9, 2e-4), None, F2.copy(), tol=1e-12)[1]; got2 = _newton_equilibrium(s, mat, c, F2.copy(), tol=1e-12)[1]; plain2 = _newton_equilibrium(s, mat, None, F2.copy(), tol=1e-12)[1]
    num("GapHalf", "%.0f\\,\\%%" % (100 * np.linalg.norm(got2 - ref2) / np.linalg.norm(ref2))); num("PlainHalf", "%.0f\\,\\%%" % (100 * np.linalg.norm(plain2 - ref2) / np.linalg.norm(ref2))); return out


EPOXY = dict(E=3350.0, slope=0.2, g_inf=0.2, sigma_0=2.6); LABEL = dict(E="stiffness $E$", slope="spread of times", g_inf="part that stays", sigma_0="stress that speeds up")


def epoxy():
    """Derivative of a simulated test with respect to the parameters, through the formulas that the PyTorch version uses."""
    import fea_engine.polymer_laws_torch as pl
    from test_polymer_laws_torch import Dual, DualOps, full
    p = {**pl.DEFAULTS, **EPOXY}; o = {}
    for name, rate in (("fast", 1e-3), ("slow", 1e-7)):
        e = np.linspace(0.001, 0.04, 40); kw = full(dict(times=e / rate, strain=e)); y = np.array(pl._replay(pl._NumpyOps, p, **kw)); o[name] = dict(e=e.tolist(), y=y.tolist(), d={}, err={})
        for q in EPOXY:
            t0 = time.perf_counter(); d = np.array([float(x.d) for x in pl._replay(DualOps, {k: Dual(v, 1.0 if k == q else 0.0) for k, v in p.items()}, **kw)]); h = 1e-5 * p[q]
            ref = (np.array(pl._replay(pl._NumpyOps, {**p, q: p[q] + h}, **kw)) - np.array(pl._replay(pl._NumpyOps, {**p, q: p[q] - h}, **kw))) / 2 / h; o[name]["d"][q] = (p[q] * d).tolist(); o[name]["err"][q] = float(abs(d - ref).max() / abs(ref).max())
        print(name, y[-1], o[name]["err"], flush=True)
    return o


# ------------------------------------------------------------------------------------------------ figures and listings
def figures(tr, gr, tap, corr, ep):
    a0 = tr[BEST]; x = np.array(tr["places"]); m = len(tr["k"]); edge = np.arange(m + 1) * 0.6
    fig, ax = plt.subplots(2, 1, figsize=(9.8, 5.4), layout="constrained", sharex=True); a = ax[0]
    a.plot(x, 1e3 * np.array(tr["data"]), "o", ms=4, mfc="none", color="k", label="measured"); a.plot(x, 1e3 * np.array(tr["start"]), "--", color=GREY, lw=1.8, label="uniform bed"); a.plot(x, 1e3 * np.array(a0["fit"]), color=RED, lw=2, label="bed that was found"); a.set_ylabel("deflection under\nthe wheel (mm)"); a.legend(ncol=3, loc="upper right"); a.set_ylim(0.8, 5.6)
    a = ax[1]; a.stairs(1e-6 * np.array(tr["k"]), edge, color="k", lw=1.6, label="true"); a.stairs(1e-6 * np.array(a0["k"]), edge, color=RED, lw=2, label="found"); a.axhline(30, color=GREY, ls="--", lw=1.8, label="start"); a.axvspan(9, 12.6, color=pal.PLIES[90], alpha=0.35, lw=0); a.axvspan(21, 27, color=pal.PLIES[0], alpha=0.3, lw=0); a.set(xlabel="along the track (m)", ylabel="stiffness of the\nbed (MN/m$^2$)", xlim=(3, 33), ylim=(0, 95)); a.legend(ncol=3, loc="upper right"); a.text(10.8, 40, "soft", ha="center"); a.text(24, 12, "small bridge", ha="center")
    save(fig, "appB_track_v4.pdf")
    hs, err, tape = tap; fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.9), layout="constrained", width_ratios=[1.15, 1]); a = ax[0]; a.axis("off"); a.set(xlim=(0, 60), ylim=(0, 40))
    node = dict(x=(5, 30, "$x$\n2", pal.UPPER), y=(5, 8, "$y$\n3", pal.UPPER), a=(25, 20, "$a=xy$\n6", pal.LOWER), b=(25, 34, "$b=x^2$\n4", pal.LOWER), f=(48, 27, "$f=a+b$\n10", pal.PLATE))
    for p, q, s, c in (("x", "a", "3", (0, 1.6)), ("y", "a", "2", (0, -2.2)), ("x", "b", "4", (0, 1.8)), ("a", "f", "1", (0, -2.4)), ("b", "f", "1", (0, 2.2))):
        (x0, y0, *_), (x1, y1, *_) = node[p], node[q]; a.annotate("", (x1 - 5.4, y1), (x0 + 4.4, y0), arrowprops=dict(arrowstyle="-|>", color=pal.INK, lw=1.4)); a.text((x0 + x1) / 2 + c[0], (y0 + y1) / 2 + c[1], s, color=pal.RED, fontsize=12.5, weight="bold", ha="center", va="center")
    for x0, y0, s, c in node.values():
        a.add_patch(matplotlib.patches.FancyBboxPatch((x0 - 4, y0 - 3.4), 9 if x0 > 6 else 8, 6.8, boxstyle="round,pad=0.2,rounding_size=1.2", fc=c, ec=pal.INK)); a.text(x0 + (0.5 if x0 > 6 else 0), y0, s, ha="center", va="center", fontsize=11.5)
    a.text(29, 2.2, r"$\partial f/\partial x=1\cdot3+1\cdot4=7$,   $\partial f/\partial y=1\cdot2=2$", ha="center", color=pal.RED, fontsize=12)
    a = ax[1]; a.loglog(hs, err["one"], "s-", ms=4, color=GOLD, label="one-sided difference"); a.loglog(hs, err["two"], "o-", ms=4, color=RED, label="central difference"); a.loglog(hs, np.maximum(err["cs"], 1e-17), "^-", ms=4, color=BLUE, label="complex step"); a.axhline(tape, color="k", ls="--", lw=1.4, label="automatic, no step"); a.set(xlabel="step $h$", ylabel="error of the tangent", ylim=(1e-17, 10)); a.legend(fontsize=10, loc="upper center"); save(fig, "appB_ways_v4.pdf")
    c = np.array(gr["cost"]); fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.6), layout="constrained"); a = ax[0]; a.loglog(gr["steps"], gr["err"], "o-", color=RED, ms=4); a.set(xlabel="relative step of the difference", ylabel="deviation from the adjoint"); a = ax[1]; a.loglog(c[:, 0], c[:, 2], "o-", color=BLUE, label="adjoint, measured"); a.loglog(c[:, 0], c[:, 1] * (c[:, 0] + 1), "s--", color=RED, label="differences, from one solution"); a.plot([60], [gr["fd_seconds"]], "D", color="k", ms=7, label="differences, measured"); a.set(xlabel="number of parameters", ylabel="time for one gradient (s)"); a.legend(fontsize=10); save(fig, "appB_cost_v4.pdf")
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.5), layout="constrained"); a = ax[0]
    for h, cc, l, k in ((corr[0], BLUE, "with its slope", "o-"), (corr[1], RED, "without", "s-")):
        n = int(np.flatnonzero(np.array(h) < 1e-12)[0]) + 1 if min(h) < 1e-12 else len(h); a.semilogy(np.maximum(h[:n], 1e-17), k, color=cc, ms=4, label=l)
    a.set(xlabel="round", ylabel="relative residual", title="correction term"); a.legend(fontsize=10)
    for a, name, t in ((ax[1], "fast", "$10^{-3}$ per second"), (ax[2], "slow", "$10^{-7}$ per second")):
        q = ep[name]; a.plot(100 * np.array(q["e"]), q["y"], color="k", lw=2.2, label="stress")
        for (k, v), cc, ls in zip(q["d"].items(), (BLUE, RED, GOLD, pal.PLIES[-45]), ("-", "-", "-", "-")):
            a.plot(100 * np.array(q["e"]), v, ls, color=cc, lw=1.8, label=LABEL[k])
        a.set(xlabel="strain (%)", title=t, ylim=(-48, 120)); a.set_ylabel("MPa") if name == "fast" else a.legend(fontsize=8.8, loc="upper left", ncol=1, handlelength=1.2)
    save(fig, "appB_epoxy_v4.pdf")


def listings():
    t = (HERE / "appB_derivatives.py").read_text(encoding="utf-8"); (TAB / "appB_lst_tape_v4.py").write_text(t.split("# [tape]\n")[1].split("# [end]")[0].strip() + "\n")
    use = '''x, y = Var(2.0), Var(3.0)
f = x * y + x ** 2
backward(f)
print("f =", f.value, "  df/dx =", x.grad, "  df/dy =", y.grad)
'''
    adj = '''import numpy as np
from fea_engine import elements as elmod
from fea_engine.differentiable import AdditiveCorrection, _newton_equilibrium, adjoint_gradient
from fea_engine.mesh import Mesh
from fea_engine.solver import FESystem

nodes = np.array([[-1.0, 0.0], [0.0, 0.6], [1.0, 0.0]])          # two bars, loaded at the top
system = FESystem(Mesh(nodes, np.array([[0, 1], [1, 2]]), dim=2), elmod.TrussTL2D())
system.fix_dofs([0, 2], [0, 1]); system.add_nodal_force([1], 1, -2.0e6)
bars = (210e9, 2e-4)                                             # E, A

class Spring(AdditiveCorrection):                                # a spring at the top, stiffness theta
    def __init__(self, theta): self.theta = theta
    def value(self, u): return self.theta * u
    def jacobian(self, u): return self.theta * np.eye(2)

def solve(theta):
    _, u, K, _, ok, _ = _newton_equilibrium(system, bars, Spring(theta), system.F.copy(), tol=1e-12)
    assert ok; return u, K

theta = 5.0e6; u, K = solve(theta)                               # wanted: derivative of the deflection u[1]
g = adjoint_gradient(K, np.array([0.0, 1.0]), lambda lam: lam @ u)
h = 1e-4 * theta
print("deflection (mm): ", round(1e3 * u[1], 4))
print("adjoint:         ", f"{g:.8e}")
print("difference:      ", f"{(solve(theta + h)[0][1] - solve(theta - h)[0][1]) / (2 * h):.8e}")
'''
    (TAB / "appB_lst_use_v4.py").write_text(use); (TAB / "appB_lst_adjoint_v4.py").write_text(adj)
    for name, code in (("use", (TAB / "appB_lst_tape_v4.py").read_text() + use), ("adjoint", adj)):
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=str(ROOT / "fea_engine/src"))); assert r.returncode == 0, r.stderr; (TAB / ("appB_out_%s_v4.txt" % name)).write_text(r.stdout); print(r.stdout)
    num("TapeLines", sum(bool(q.strip()) for q in (TAB / "appB_lst_tape_v4.py").read_text().splitlines()))


BEST = "a1"


def main():
    tap = rubber(); tr = stored("track", identify); gr = stored("gradients", gradients); corr = correction(); ep = stored("epoxy", epoxy); listings()
    b = tr[BEST]; k, f = np.array(tr["k"]), np.array(b["k"]); c = (np.arange(len(k)) + 0.5) * 0.6; use = (c > 3) & (c < 33)
    for n, s in (("Soft", (c > 9.6) & (c < 12)), ("Stiff", (c > 21.6) & (c < 26.4)), ("Sound", use & ((c < 8) | (c > 28)))):
        num(n, "%.0f" % (1e-6 * f[s].mean())); num(n + "Lo", "%.0f" % (1e-6 * f[s].min())); num(n + "Hi", "%.0f" % (1e-6 * f[s].max()))
    num("Bays", len(k)); num("Places", len(tr["places"])); num("Runs", b["runs"]); num("Seconds", "%.0f" % b["seconds"]); num("Misfit", "%.1f" % b["misfit"]); num("Same", sci(tr["same"])); num("Rms", "%.3f" % (1e3 * np.sqrt(np.mean((np.array(b["fit"]) - np.array(tr["data"])) ** 2))))
    num("GradBest", sci(min(gr["err"]))); num("Package", sci(gr["package"])); num("FdSeconds", "%.1f" % gr["fd_seconds"]); q = dict((int(a), (p, d)) for a, p, d in gr["cost"]); num("AdjSeconds", "%.2f" % q[60][1]); num("PlainSeconds", "%.2f" % q[60][0]); num("AdjMore", "%.0f\\,\\%%" % (100 * (q[60][1] / q[60][0] - 1))); num("AdjGain", "%.0f" % (gr["fd_seconds"] / q[60][1])); num("FdDiff", sci(gr["fd_diff"]))
    num("EpoxyErr", sci(max(max(v["err"].values()) for v in ep.values()))); num("EpoxyFast", "%.0f" % ep["fast"]["y"][-1]); num("EpoxySlow", "%.0f" % ep["slow"]["y"][-1])
    figures(tr, gr, tap, corr, ep)
    (TAB / "numbers_appB_v4.tex").write_text("% generated by scripts/appB_derivatives.py -- do not edit\n" + "".join("\\newcommand{\\%s}{%s\\xspace}\n" % q for q in N.items()), encoding="utf-8"); print("\n".join("%s = %s" % q for q in N.items()))


if __name__ == "__main__":
    main()
