# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch08_assets.py -- numbers, figures and tables of Chapter 12 (projection: POD, Galerkin, affine sweeps; file ch08 since version 3), version 4.

Two springs by hand; a plate with a hole and a repaired region (ch08_plate.py): errors of displacement, energy and stress, bound without a full solution,
cost on four meshes, 20,000 random cases, greedy choice of the training, sampling plans, separate bases per region, mass weighting; the beam of version 3
for the moving load and for vibration modes.  Writes figures/ch08_*.pdf, tables/ch08_*.tex, tables/numbers_ch08_v4.tex (prefix cpr).
Pictures of the mesh: materials_meshes.py (ch08); opening figure: intro_pictures.py.  Run from the repository root with one thread (about 15 minutes the first time, then cached):
    OMP_NUM_THREADS=1 PYTHONPATH=fea_engine/src:rom_engine/src python packages_book/book_v4/scripts/ch08_assets.py [exp_modes ...]
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / "scripts")); sys.path.insert(0, str(BOOK.parents[1] / "rom_engine" / "examples"))

import palette as pal                                                           # sketches; plots keep the colours of ch17_assets
import print_text  # noqa: F401  (no text below 7.5 pt in print)
from ch08_plate import Plate, Reduced, cases
from ch17_assets import BLUE, CACHE, FIG, GOLD, GREY, RED, TAB                    # also sets the figure style
from rom_engine import GalerkinROM, PodBasis
from rom_engine.pod import PartitionedPodBasis
from rom_engine.sampling import optimal_lhs

NUM = {}
NTRAIN, NTEST, RANKS, PICK = 40, 40, (2, 4, 6, 8, 10, 12, 16, 20, 24, 30, 40), 16


def num(k, v):
    NUM[k] = str(v)


def sci(x, d=0):
    if not x:
        return "0"
    m, e = f"{x:.{d}e}".split("e"); return f"${m}\\times10^{{{int(e)}}}$"


def pct(x):
    x = 100 * x; return "%.2f" % x if x < 0.095 else "%.1f" % x if x < 9.95 else "%.0f" % x


def count(n):
    return "{:,}".format(int(n)).replace(",", "\\,")


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", dpi=250); plt.close(fig)


def stored(name, run):
    f = CACHE / ("ch08_%s.json" % name)
    if not f.exists():
        f.write_text(json.dumps(run()))
    return json.loads(f.read_text())


def arr(ax, p, q, color=None, lw=2.4, style="-|>", size=16):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle=style, color=color or pal.INK, lw=lw, mutation_scale=size, shrinkA=0, shrinkB=0))


_S = {}


def plate():
    """Plate, training and test solutions, basis."""
    if not _S:
        P = Plate(); f = CACHE / "ch08_plate.pkl"; tr, te = cases(NTRAIN, 0), cases(NTEST, 5, "rand")
        if not f.exists():
            t, S = [], []
            for q in tr:
                S.append(P.solve(q)); t.append(P.t)
            f.write_bytes(pickle.dumps((np.array(S).T, np.array([P.solve(q) for q in te]).T, float(np.median(t)))))
        S, U, t = pickle.loads(f.read_bytes()); V, s, _ = np.linalg.svd(S, full_matrices=False); _S.update(P=P, tr=tr, te=te, S=S, U=U, t=t, V=V, s=s / s[0], lu=sl.splu(sum(P.K).tocsc()))
    return _S


def errors(M, tests, U):
    """Per test: displacement, energy norm, largest stress, bound / true energy error, largest stress away from the joint of the two halves."""
    P, out = M.P, []; far = np.abs(np.abs(P.angle) - 90) > 5
    for q, u in zip(tests, U.T):
        a = M.solve(q); w = M.V @ a; d = u - w; K = P.stiffness(q); e, n = np.sqrt(d @ (K @ d)), np.sqrt(u @ (K @ u)); x, y = P.stress(u), P.stress(w); out.append((np.linalg.norm(d) / np.linalg.norm(u), e / n, abs(y.max() / x.max() - 1), M.bound(q, a) / e if hasattr(M, "R") else np.nan, abs(y[far].max() / x[far].max() - 1), M.energy(q, a) / n))
    return np.array(out)


# ---------------------------------------------------------------- two springs by hand
def exp_springs():
    K = lambda a, b: np.array([[a + b, -b], [-b, b]], float); f = np.array([0.0, 1.0]); v = np.linalg.solve(K(1, 1), f); q = (v @ f) / (v @ K(1, 0.5) @ v); u = np.linalg.solve(K(1, 0.5), f); r = f - K(1, 0.5) @ (q * v); e = np.sqrt((u - q * v) @ K(1, 0.5) @ (u - q * v)); b = np.sqrt(r @ np.linalg.solve(K(1, 1), r) / 0.5); print("springs", v, q, u, r, e, b); assert np.allclose((v, u), ((1, 2), (1, 3))) and np.isclose(q, 4 / 3) and np.isclose(e ** 2, 1 / 3) and np.isclose(b ** 2, 4 / 9)


# ---------------------------------------------------------------- errors of the plate
def exp_modes():
    s = plate(); P, V = s["P"], s["V"]; E = {r: errors(Reduced(P, V[:, :r], s["lu"]), s["te"], s["U"]) for r in RANKS}; W = {r: e.max(axis=0) for r, e in E.items()}; proj = {r: max(np.linalg.norm(u - V[:, :r] @ (V[:, :r].T @ u)) / np.linalg.norm(u) for u in s["U"].T) for r in RANKS}; eff = np.array([e[:, 3] for e in E.values()]); assert eff.min() >= 1
    for r in RANKS:
        print(r, np.round(W[r], 4), "median stress %.4f" % np.median(E[r][:, 2]), "proj %.4f" % proj[r])
    with open(TAB / "ch08_modes.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}rrrrrrr@{}}\n\\toprule\n & & \\multicolumn{2}{c}{largest stress at the hole} & & \\multicolumn{2}{c}{bound / true error} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(l){6-7}\n\\shortstack[r]{modes\\\\$r$} & \\shortstack[r]{displace-\\\\ment (\\%)} & \\shortstack[r]{worst\\\\(\\%)} & \\shortstack[r]{median\\\\(\\%)} & \\shortstack[r]{energy\\\\norm (\\%)} & smallest & largest \\\\\n\\midrule\n" + "".join(f"{r} & {pct(W[r][0])} & {pct(W[r][2])} & {pct(np.median(E[r][:, 2]))} & {pct(W[r][1])} & {E[r][:, 3].min():.2f} & {E[r][:, 3].max():.1f} \\\\\n" for r in (4, 8, 12, 16, 20, 30, 40)) + "\\bottomrule\n\\end{tabular}\n")
    p = W[PICK]; num("cprN", count(P.n)); num("cprNe", count(len(P.E))); num("cprTrain", NTRAIN); num("cprTest", NTEST); num("cprFull", f"{s['t']:.1f}"); num("cprPick", PICK); num("cprU", pct(p[0])); num("cprE", pct(p[1])); num("cprS", pct(p[2])); num("cprSmed", pct(np.median(E[PICK][:, 2]))); num("cprSfar", pct(p[4])); num("cprEffLo", f"{eff.min():.2f}"); num("cprEffHi", f"{eff.max():.1f}"); num("cprStiffLow", f"{min(e[:, 5].min() for e in E.values()):.2f}"); num("cprStiffHigh", f"{max(e[:, 5].max() for e in E.values()):.6f}"); num("cprGalProj", f"{max(W[r][0] / proj[r] for r in RANKS):.1f}"); num("cprSvPick", sci(s["s"][PICK - 1])); num("cprEnergyGap", sci(1 - (s["s"][:PICK] ** 2).sum() / (s["s"] ** 2).sum())); pk = [P.stress(u).max() for u in s["U"].T]; num("cprPeakLo", f"{min(pk):.1f}"); num("cprPeakHi", f"{max(pk):.0f}"); num("cprPeakPlain", f"{P.stress(P.solve((1, 1, 0))).max():.2f}"); num("cprRankE", next(r for r in RANKS if W[r][1] < 0.05)); need = [next(r for r in RANKS if all(W[z][k] < 0.05 for z in RANKS if z >= r)) if any(W[z][k] < 0.05 for z in RANKS[-1:]) else None for k in (0, 1, 2)]; num("cprNeedU", need[0]); num("cprNeedE", need[1]); num("cprNeedS", need[2])
    j = int(E[PICK][:, 2].argmax()); q, u = s["te"][j], s["U"][:, j]; M = Reduced(P, V[:, :PICK]); a, b = P.stress(u), P.stress(V[:, :PICK] @ M.solve(q)); num("cprWorstA", f"{q[0]:.1f}"); num("cprWorstB", f"{q[1]:.1f}"); num("cprWorstPhi", f"{np.degrees(q[2]):.0f}"); num("cprWorstTrue", f"{a.max():.2f}"); num("cprWorstRed", f"{b.max():.2f}"); num("cprWorstAt", f"{abs(P.angle[b.argmax()]):.0f}"); num("cprWorstTrueAt", f"{abs(P.angle[a.argmax()]):.0f}")
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.8), layout="constrained"); x = ax[0]; x.semilogy(range(1, NTRAIN + 1), s["s"], "o-", ms=4, color=BLUE); x.set(xlabel="index", title="Singular values", ylim=(1e-7, 3)); x = ax[1]
    for k, c, l in ((2, RED, "largest stress"), (1, GOLD, "energy norm"), (0, BLUE, "displacement")):
        x.semilogy(RANKS, [W[r][k] for r in RANKS], "o-", ms=5, color=c, label=l)
    x.set(xlabel="number of modes", title="Worst error, %d unseen cases" % NTEST, ylim=(1e-4, 40)); x.legend(loc="upper right", fontsize=10.5); x = ax[2]; x.loglog([1e-4, 1], [1e-4, 1], ":", color=GREY)
    for r, c in ((8, GOLD), (16, RED), (30, BLUE)):
        x.loglog(E[r][:, 1], E[r][:, 1] * E[r][:, 3], ".", ms=8, color=c, label="%d modes" % r)
    x.set(xlabel="true error", ylabel="bound", title="Energy norm", xlim=(1e-4, 1), ylim=(1e-4, 5)); x.legend(loc="upper left", fontsize=10.5); save(fig, "ch08_modes.pdf")
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.6), layout="constrained"); x = ax[0]; o = np.argsort(P.angle); x.plot(P.angle[o], a[o], color="k", lw=3, alpha=0.35, label="full"); x.plot(P.angle[o], b[o], color=RED, label="%d modes" % PICK); x.set(xlabel="angle around the hole (degrees)", ylabel="stress / applied stress", title="The worst case"); x.set_xticks([-180, -90, 0, 90, 180]); x.set_ylim(top=1.35 * b.max()); x.legend(loc="upper right"); x = ax[1]; k = P.angle > 0; z = np.array([np.abs(P.stress(V[:, :PICK] @ M.solve(g)) - P.stress(v)) / P.stress(v).max() for g, v in zip(s["te"], s["U"].T)]).max(axis=0); x.semilogy(P.angle[o], z[o], color=BLUE); x.set(xlabel="angle around the hole (degrees)", ylabel="error / largest stress", title="Largest error of all cases"); x.set_xticks([-180, -90, 0, 90, 180]); save(fig, "ch08_stress.pdf")


def exp_outside():
    """States beyond the training range, separate bases per region, mass weighting."""
    s = plate(); P, V = s["P"], s["V"]; M = Reduced(P, V[:, :PICK], s["lu"]); out = np.array([(0.05, 1.0, 0.3), (0.05, 5.0, 1.0), (20.0, 1.0, 0.3), (20.0, 0.05, 2.0)]); U = np.array([P.solve(q) for q in out]).T; e = errors(M, out, U); print("outside", e); num("cprOutE", pct(e[:, 1].max())); num("cprOutBound", pct((e[:, 1] * e[:, 3]).max())); num("cprOutLo", pct(e[:, 1].min()))
    X = P.X[P.free // 2]; rad = np.hypot(*X.T); dom = dict(plate=rad > 50, left=(rad <= 50) & (X[:, 0] < 0), right=(rad <= 50) & (X[:, 0] >= 0)); b = PartitionedPodBasis(); b.fit(s["S"], domains=dom, n_modes=13); w = errors(Reduced(P, b.V), s["te"], s["U"]).max(axis=0); num("cprPartN", b.V.shape[1]); num("cprPartU", pct(w[0])); num("cprPartE", pct(w[1])); print("separate bases", b.V.shape[1], w)
    E, d = P.E, P.dofs; q = P.X[E]; area = 0.5 * np.abs((q[:, 2, 0] - q[:, 0, 0]) * (q[:, 3, 1] - q[:, 1, 1]) - (q[:, 3, 0] - q[:, 1, 0]) * (q[:, 2, 1] - q[:, 0, 1])); m = np.zeros(P.N); np.add.at(m, d, np.repeat(area[:, None] / 4, 8, axis=1)); m = np.sqrt(m[P.free]); num("cprArea", f"{area.max() / area.min():.0f}"); Vm = np.linalg.svd(m[:, None] * s["S"], full_matrices=False)[0] / m[:, None]; R = (4, 8, 12, 16, 20, 24, 30); a = [errors(Reduced(P, V[:, :r]), s["te"], s["U"]).max(axis=0) for r in R]; c = [errors(Reduced(P, np.linalg.qr(Vm[:, :r])[0]), s["te"], s["U"]).max(axis=0) for r in R]; z = np.array([[y[1] / x[1], y[2] / x[2]] for x, y in zip(a, c)]); print("weighted / plain", z); num("cprMassLo", f"{z[:, 0].min():.1f}"); num("cprMassHi", f"{z[:, 0].max():.1f}"); num("cprMassWins", int((z[:, 0] < 1).sum())); num("cprMassN", len(R))


def exp_cost():
    def run():
        out = []
        for a in ((20, 48), (40, 96), (60, 144), (80, 192)):
            P = Plate(*a); t0 = time.perf_counter(); S, ts = [], []
            for q in cases(NTRAIN, 0):
                S.append(P.solve(q)); ts.append(P.t)
            t1 = time.perf_counter(); V = np.linalg.svd(np.array(S).T, full_matrices=False)[0][:, :PICK]; t2 = time.perf_counter(); M = Reduced(P, V); t3 = time.perf_counter(); q = cases(400, 1, "rand"); on = lambda f: (lambda t: [f(z) for z in q] and (time.perf_counter() - t) / len(q))(time.perf_counter()); a_on = on(M.solve); B = np.einsum("eij,ejr->eir", P.Bs, P.lift(V)[P.dofs[P.ring]])
            def stress(z):
                s = B @ M.solve(z); return np.sqrt(s[:, 0] ** 2 + s[:, 1] ** 2 - s[:, 0] * s[:, 1] + 3 * s[:, 2] ** 2).max()
            out.append(dict(n=P.n, full=float(np.median(ts)), snaps=t1 - t0, svd=t2 - t1, proj=t3 - t2, on=a_on, stress=on(stress), lift=on(lambda z: V @ M.solve(z)))); print(out[-1], flush=True)
        return out
    d = stored("cost", run); off = lambda q: q["snaps"] + q["svd"] + q["proj"]; pay = lambda q: int(np.ceil(off(q) / (q["full"] - q["stress"]))); a, z = d[1], d[-1]; num("cprOn", f"{1e6 * a['on']:.0f}"); num("cprOnS", f"{1e6 * a['stress']:.0f}"); num("cprGain", count(round(a["full"] / a["on"], -3))); num("cprBigN", count(z["n"])); num("cprBigFull", f"{z['full']:.1f}"); num("cprBigGain", count(round(z["full"] / z["on"], -4))); num("cprPayLo", min(map(pay, d))); num("cprPayHi", max(map(pay, d))); num("cprSnapShare", f"{100 * min(q['snaps'] / off(q) for q in d):.0f}"); num("cprOff", f"{off(a):.0f}")
    with open(TAB / "ch08_cost_v4.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}rrrrrrr@{}}\n\\toprule\n & & & \\multicolumn{3}{c}{one reduced case ($\\mu$s)} & \\\\\n\\cmidrule(lr){4-6}\n\\shortstack[r]{free\\\\unknowns} & \\shortstack[r]{full model,\\\\one case (s)} & \\shortstack[r]{preparation,\\\\once (s)} & solution & \\shortstack[r]{with largest\\\\stress} & \\shortstack[r]{with all\\\\displacements} & \\shortstack[r]{pays\\\\after} \\\\\n\\midrule\n" + "".join(f"{count(q['n'])} & {q['full']:.2f} & {off(q):.1f} & {1e6 * q['on']:.0f} & {1e6 * q['stress']:.0f} & {1e6 * q['lift']:.0f} & {pay(q)} \\\\\n" for q in d) + "\\bottomrule\n\\end{tabular}\n")


def exp_random():
    """20,000 random repairs: spread of the largest stress; the bound decides which cases go back to the full model."""
    s = plate(); P, r = s["P"], 24; V = s["V"][:, :r]; M = Reduced(P, V, s["lu"]); g = np.random.default_rng(11); n = 20000; T = np.exp(np.log(2.5) + 0.2 * g.standard_normal((n, 2))); loose = g.uniform(size=n) < 0.1; T[loose, 0] = 1.0; T = np.clip(T, 0.2, 5); Q = np.c_[T, np.mod(np.radians(15) * g.standard_normal(n), np.pi)]; B = np.einsum("eij,ejr->eir", P.Bs, P.lift(V)[P.dofs[P.ring]]); t = time.perf_counter(); pk, bd = np.empty(n), np.empty(n)
    for i, q in enumerate(Q):
        a = M.solve(q); x = B @ a; pk[i] = np.sqrt((x[:, 0] ** 2 + x[:, 1] ** 2 - x[:, 0] * x[:, 1] + 3 * x[:, 2] ** 2).max()); bd[i] = M.bound(q, a) / M.energy(q, a)
    t = time.perf_counter() - t; pick = np.r_[g.choice(n, 10, False), np.argsort(pk)[-10:]]; chk = max(abs(pk[i] / P.stress(P.solve(Q[i])).max() - 1) for i in pick); num("cprRndN", count(n)); num("cprRndT", f"{t:.0f}"); num("cprRndHours", f"{n * s['t'] / 3600:.1f}"); num("cprRndR", r); num("cprRndChk", pct(chk)); num("cprRndTight", f"{np.median(pk[~loose]):.2f}"); num("cprRndLoose", f"{np.median(pk[loose]):.2f}"); num("cprRndOver", f"{100 * np.mean(pk > 2.0):.0f}"); num("cprRndBound", pct(bd.max())); num("cprRndBoundMed", pct(np.median(bd))); print("random", t, chk, np.percentile(pk, [1, 50, 99]))
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.5), layout="constrained"); x = ax[0]; b = np.linspace(pk.min(), pk.max(), 70); x.hist([pk[~loose], pk[loose]], b, stacked=True, color=[BLUE, RED], label=["patch bonded", "left half loose"]); x.set(xlabel="largest stress / applied stress", ylabel="cases", title="%s repairs" % "{:,}".format(n)); x.legend(loc="upper right"); x = ax[1]; x.hist(np.log10(bd), 60, color=GREY); k = np.arange(np.floor(np.log10(bd.min())), np.ceil(np.log10(bd.max())) + 1); x.set(xlabel="bound / energy norm", ylabel="cases", title="Error bound of the same cases"); x.set_xticks(k); x.set_xticklabels(["$10^{%d}$" % v for v in k]); save(fig, "ch08_random.pdf")


def exp_training():
    """Greedy choice with the bound against a Latin hypercube (fine mesh); Latin hypercube against random points (coarse mesh, 20 repetitions)."""
    def run():
        s = plate(); P = s["P"]; pool = cases(500, 21, "rand"); V = np.zeros((P.n, 0)); q = np.array([1.0, 1.0, 0.0]); ns = (4, 8, 12, 16, 20, 24, 30); g, l, order = {}, {}, []
        for k in range(1, 31):
            order.append(q.tolist()); u = P.solve(q)
            for _ in range(2):
                u = u - V @ (V.T @ u)
            V = np.c_[V, u / np.linalg.norm(u)]; M = Reduced(P, V, s["lu"]); b = []
            for z in pool:
                a = M.solve(z); b.append(M.bound(z, a) / M.energy(z, a))
            q = pool[int(np.argmax(b))]
            if k in ns:
                g[k] = errors(M, s["te"], s["U"]).max(axis=0)[:3].tolist(); print("greedy", k, g[k], max(b), flush=True)
        for k in ns:
            W = np.linalg.qr(np.array([P.solve(z) for z in cases(k, 0)]).T)[0]; l[k] = errors(Reduced(P, W), s["te"], s["U"]).max(axis=0)[:3].tolist(); print("hypercube", k, l[k], flush=True)
        C = Plate(12, 24); te = cases(NTEST, 5, "rand"); U = np.array([C.solve(z) for z in te]).T; ks = (5, 10, 20, 40); res = {}
        for kind in ("lhs", "rand"):
            for k in ks:
                res["%s %d" % (kind, k)] = [float(errors(Reduced(C, np.linalg.qr(np.array([C.solve(z) for z in cases(k, 100 + i, kind)]).T)[0]), te, U)[:, 1].max()) for i in range(20)]; print(kind, k, np.median(res["%s %d" % (kind, k)]), flush=True)
        return dict(ns=ns, g=[g[k] for k in ns], l=[l[k] for k in ns], order=order, ks=ks, res=res, coarse=C.n)
    d = stored("training", run); g, l = np.array(d["g"]), np.array(d["l"]); num("cprGrWins", int((g[:, 1] < l[:, 1]).sum())); num("cprGrN", len(g)); num("cprGrBest", f"{(l[:, 1] / g[:, 1]).max():.1f}"); num("cprGrEnd", pct(g[-1, 1])); num("cprLhEnd", pct(l[-1, 1])); num("cprCoarse", count(d["coarse"])); med = {k: np.median(v) for k, v in d["res"].items()}; num("cprLhsLo", f"{min(med['rand %d' % k] / med['lhs %d' % k] for k in d['ks']):.1f}"); num("cprLhsHi", f"{max(med['rand %d' % k] / med['lhs %d' % k] for k in d['ks']):.1f}"); num("cprSpread", f"{max(max(v) / min(v) for v in d['res'].values()):.0f}"); o = np.array(d["order"]); num("cprGrEdge", int((np.abs(np.log(o[:20, :2]) / np.log(5)) > 0.8).any(axis=1).sum()))
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.7), layout="constrained"); x = ax[0]; x.semilogy(d["ns"], l[:, 1], "s--", color=GREY, label="Latin hypercube"); x.semilogy(d["ns"], g[:, 1], "o-", color=BLUE, label="greedy, with the bound"); x.set(xlabel="training solutions", ylabel="worst error, energy norm", title="Greedy or hypercube", ylim=(1e-3, 8)); x.legend(loc="upper right", fontsize=10.5); x = ax[1]; x.loglog(o[:, 0], o[:, 1], "o", color=BLUE, mfc="none"); [x.annotate(str(i + 1), o[i, :2], xytext=(4, 4), textcoords="offset points", fontsize=10.5) for i in range(6)]; x.set(xlabel="thickness ratio, left half", ylabel="right half", title="30 greedy choices", xlim=(0.15, 8), ylim=(0.15, 8)); [(getattr(x, "set_%sticks" % c)([0.2, 1, 5]), getattr(x, "set_%sticklabels" % c)(["0.2", "1", "5"])) for c in "xy"]; x.minorticks_off(); x = ax[2]
    for kind, c, lab, sh in (("rand", GREY, "random", 1.06), ("lhs", BLUE, "Latin hypercube", 0.94)):
        v = np.array([d["res"]["%s %d" % (kind, k)] for k in d["ks"]]); m = np.median(v, axis=1); x.errorbar(np.array(d["ks"]) * sh, m, [m - v.min(axis=1), v.max(axis=1) - m], fmt="o-", color=c, capsize=4, label=lab)
    x.set_xscale("log"); x.set_yscale("log"); x.set_xticks(d["ks"]); x.set_xticklabels(d["ks"]); x.minorticks_off(); x.set(xlabel="training solutions", title="Median and range of 20", ylim=(1e-3, 8)); x.legend(loc="upper right", fontsize=10.5); save(fig, "ch08_training.pdf")


# ---------------------------------------------------------------- the beam: moving load, vibration modes
def exp_beam():
    from two_region_beam_rom import build_two_region_beam
    b = build_two_region_beam(n=120); f = b["free_dofs"]; d = lambda A: (A.toarray() if sp.issparse(A) else np.asarray(A))[np.ix_(f, f)]; K1, K2, M = d(b["K1"]), d(b["K2"]), d(b["M"]); n = len(f); z = optimal_lhs(60, 3, rng=np.random.default_rng(0)); mu = 0.5 + 4.5 * z[:, :2]; fixed, moving = [], []
    for (a, c), x in zip(mu, 0.1 + 0.8 * z[:, 2]):
        K = a * K1 + c * K2; F = np.zeros(n); F[n - 2] = 1; fixed.append(np.linalg.solve(K, F)); F = np.zeros(n); F[2 * (round(120 * x) - 1)] = 1; moving.append(np.linalg.solve(K, F))
    sv = [(lambda s: s / s[0])(np.linalg.svd(np.array(A).T, compute_uv=False)) for A in (fixed, moving)]; V = PodBasis().fit(np.array(moving).T, n_modes=12).V; num("cprBeamN", n); num("cprBeamFixed", sci(sv[0][2])); num("cprBeamMoving", sci(sv[1][2])); num("cprBeamTen", sci(sv[1][9])); num("cprBeamGap", sci((sv[1][12:] ** 2).sum() / (sv[1] ** 2).sum())); K = 2 * K1 + K2; w = np.sqrt(la.eigh(K, M, eigvals_only=True)[:5]); rows = []
    for r in (4, 6, 8, 12):
        h = GalerkinROM(V[:, :r]).reduce_system(K, M).solve_modal(n_modes=5)[0] * 2 * np.pi; rows.append([r] + [h[i] / w[i] - 1 if i < len(h) else None for i in (0, 1, 2, 4)])
    with open(TAB / "ch08_modal_v4.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}rrrrr@{}}\n\\toprule\nvectors $r$ & 1st frequency & 2nd & 3rd & 5th \\\\\n\\midrule\n" + "".join(f"{q[0]} & " + " & ".join("--" if v is None else pct(abs(v)) + "\\,\\%" if v > 1e-4 else "$<0.01$\\,\\%" for v in q[1:]) + " \\\\\n" for q in rows) + "\\bottomrule\n\\end{tabular}\n")
    print("modal", rows); num("cprModalFive", pct(rows[-1][4]))


# ---------------------------------------------------------------- when a small basis exists
def exp_width():
    """Relative mean error of the best r shapes for three sets of solutions: a thickness that varies, a load that moves, a jump that moves."""
    def run():
        s = plate(); P = s["P"]; t = np.geomspace(0.2, 5, 60); Kb = P.stiffness((1.0, 1.0)); U = np.array([P.solve((a, a, 0.0)) for a in t]).T; B, R = [], np.zeros((len(t), len(t)))
        for j, u in enumerate(U.T):                                                 # orthonormal in the energy of the reference, twice, so that small errors are not lost in round-off
            for _ in (0, 1):
                for i, v in enumerate(B):
                    h = v @ (Kb @ u); R[i, j] += h; u = u - h * v
            R[j, j] = np.sqrt(u @ (Kb @ u)); B.append(u / R[j, j])
        z = np.linalg.svd(R)[0]; a = z.T @ R; n = np.sqrt((a ** 2).sum(axis=0)); rel = a / n
        return dict(mean=[float(np.sqrt((rel[r:] ** 2).sum(axis=0).mean())) for r in range(12)], worst=[float(np.sqrt((rel[r:] ** 2).sum(axis=0)).max()) for r in range(12)])
    d = stored("width", run); c = (np.sqrt(25) - 1) / (np.sqrt(25) + 1); r = np.arange(1, 13); bound = 2 * c ** r
    N = 800; x = (np.arange(N) + 0.5) / N; A, X = np.meshgrid(x, x); m = np.minimum(A, X); Gb = m ** 2 * (3 * np.maximum(A, X) - m) / 6; _, sb, Wt = np.linalg.svd(Gb / N); f = lambda b: np.cos(b) * np.cosh(b) + 1
    from scipy.optimize import brentq
    be = np.array([brentq(f, (k - 0.5) * np.pi - 0.5, (k - 0.5) * np.pi + 0.5) for k in range(1, 401)][:12] + [(k - 0.5) * np.pi for k in range(13, 4000)]); tail = lambda s: np.sqrt(np.cumsum((s ** 2)[::-1])[::-1] / (s ** 2).sum())
    load, jump = tail(be ** -4), tail(1 / (2 * np.arange(1, 200001) - 1.0)); dev = np.abs(sb[:8] * be[:8] ** 4 - 1).max(); assert dev < 2e-5
    num("cprWidRate", "%.2f" % c); num("cprWidFive", sci(d["worst"][5])); num("cprWidFiveBound", "%.2f" % bound[4]); num("cprWidTen", sci(d["worst"][10])); q = np.array(d["worst"][1:9]); num("cprWidFall", "%.0f" % (q[0] / q[-1]) ** (1 / 7)); num("cprWidLoadTen", sci(load[10], 1)); num("cprWidLoadThree", sci(load[3])); num("cprWidJumpTen", "%.0f" % (100 * jump[10])); num("cprWidDev", sci(dev)); print("width", d, load[[1, 3, 5, 10]], jump[10], bound[:6], dev); assert all(np.array(d["worst"][1:10]) < bound[:9])
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.0), layout="constrained"); a = ax[0]
    a.semilogy(r, jump[r], "s-", color=RED, ms=5, label="jump that moves"); a.semilogy(r, load[r], "o-", color=GOLD, ms=5, label="load that moves"); k = r[:-1]; a.semilogy(k, np.array(d["mean"])[k], "^-", color=BLUE, ms=5, label="thickness of the repair"); a.semilogy(r, bound, ":", color=BLUE, label="its bound"); a.set(xlabel="number of shapes $r$", ylabel="relative error", title="Best possible error", ylim=(1e-12, 30)); a.legend(loc="lower left"); a = ax[1]
    for i, col in enumerate(("k", BLUE, RED, GOLD)):
        b = be[i]; z = np.linspace(0, 1, 13)[1:]; sg = (np.cosh(b) + np.cos(b)) / (np.sinh(b) + np.sin(b)); phi = lambda y: np.cosh(b * y) - np.cos(b * y) - sg * (np.sinh(b * y) - np.sin(b * y)); v = Wt[i] / Wt[i][-1] * (-1) ** i; a.plot(x, v, color=col, label="shape %d" % (i + 1)); a.plot(z, phi(z) / phi(1.0) * (-1) ** i, "o", mfc="none", color=col, ms=5)
    a.set(xlabel="position / length", title="Best shapes for a load that moves"); a.legend(loc="lower left"); save(fig, "ch08_width.pdf")


# ---------------------------------------------------------------- projection near a resonance
def exp_indefinite():
    """Two masses that move together in the reduced model: projection, least squares in the energy norm, nearest vector."""
    K, M, F, v = np.array([[2.0, -1], [-1, 1]]), np.eye(2), np.array([0.0, 1.0]), np.array([1.0, 1.0]); w = la.eigvalsh(K, M); iK = np.linalg.inv(K); nrm = lambda e: np.sqrt(e @ K @ e)
    def one(w2):
        A = K - w2 * M; x = np.linalg.solve(A, F); g = (v @ F) / (v @ A @ v); B = A @ v; l = (B @ iK @ F) / (B @ iK @ B); b = (v @ K @ x) / (v @ K @ v); return [nrm(q * v - x) / nrm(x) for q in (g, l, b)], np.abs(1 - w2 / w)
    W = np.unique(np.r_[np.linspace(0.001, 0.9, 1200), np.linspace(0.36, 0.52, 1601)]); E = np.array([one(a)[0] for a in W]); C = np.array([(lambda q: q.max() / q.min())(one(a)[1]) for a in W]); assert np.all(E[:, 1] <= C * E[:, 2] * (1 + 1e-9)); e, s = one(0.49), one(0.1)
    num("cprIndFull", "%.2f" % w[0]); num("cprIndRed", "%.2f" % ((v @ K @ v) / (v @ v))); [num("cprInd" + n + t, "%.2g" % y if y < 9.95 else "%.0f" % y) for t, z in (("Near", e[0]), ("Far", s[0])) for n, y in zip(("Gal", "Lsq", "Best"), z)]; print("indefinite", w, e, s, E.max(axis=0))
    fig, a = plt.subplots(figsize=(6.4, 3.7), layout="constrained"); a.semilogy(W, np.minimum(E[:, 0], 1e3), color=RED, label="projection"); a.semilogy(W, E[:, 1], color=BLUE, label="least squares"); a.semilogy(W, E[:, 2], "--", color=GREY, label="nearest in the basis"); a.axvline(w[0], color=GREY, ls=":", lw=1.2); a.axvline(0.5, color=RED, ls=":", lw=1.2); a.text(w[0] - 0.012, 60, "resonance,\nfull model", ha="right", color=GREY); a.text(0.512, 60, "resonance,\nreduced model", ha="left", color=RED); a.set(xlabel=r"$\omega^2$", ylabel="relative error, energy norm", ylim=(1e-2, 300), xlim=(0, 0.9)); a.legend(loc="lower right"); save(fig, "ch08_indefinite.pdf")


# ---------------------------------------------------------------- the common frame of the part
def fig_frame():
    """States that a reduced model allows: flat, curved; forces from a sample of the elements."""
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.9), layout="constrained", width_ratios=[1, 1, 1.15]); s = np.linspace(-0.05, 1.08, 200); true = lambda t: np.array([2.2 * t, 0.25 * t + 1.35 * t ** 2]); u = true(0.86)
    for a, t in zip(ax, ("flat: $\\mathbf{u}=\\mathbf{V}\\mathbf{q}$", "curved: $\\mathbf{u}=\\mathbf{\\Gamma}(\\mathbf{q})$", "forces from a sample")):
        a.set_title(t); a.axis("off")
    for a in ax[:2]:
        a.plot(*true(s), color=pal.STEEL, lw=3, zorder=1); a.set(xlim=(-0.25, 2.75), ylim=(-0.45, 1.75), aspect="equal"); arr(a, (-0.15, -0.3), (0.45, -0.3), pal.INK, 1.4, size=10); arr(a, (-0.15, -0.3), (-0.15, 0.3), pal.INK, 1.4, size=10); a.text(0.5, -0.36, "$u_1$"); a.text(-0.22, 0.36, "$u_2$")
    a = ax[0]; d = np.array([2.2, 1.0]) / np.hypot(2.2, 1.0); a.plot(*np.outer(d, (-0.1, 2.75)), color=pal.UPPER, lw=5, zorder=0); b = d * (d @ u); g = b - 0.42 * d; a.plot(*np.array([u, b]).T, color=pal.RED, lw=2.2); a.plot(*np.array([b, g]).T + np.array([[0.05], [-0.11]]), color=pal.LOAD, lw=2.2)
    for p, c, t, o, h in ((u, pal.INK, "solution", (-0.1, 0.09), "right"), (b, pal.RED, "nearest", (0.1, -0.12), "left"), (g, pal.LOAD, "computed", (0.0, -0.33), "center")):
        a.plot(*p, "o", ms=8, color=c, zorder=5); a.text(*(p + o), t, color=c, ha=h)
    a.text(0.62, 0.62, "set of all\nsolutions", color="#6b7480", ha="center"); a = ax[1]; c2 = lambda t: np.array([2.2 * t, 0.12 * t + 1.35 * t ** 2]); a.plot(*c2(np.linspace(-0.08, 1.12, 200)), color=pal.UPPER, lw=5, zorder=0); q = c2(0.86); a.plot(*u, "o", ms=8, color=pal.INK, zorder=5); a.plot(*(c2(0.835)), "o", ms=8, color=pal.LOAD, zorder=5); a.text(*(u + (-0.12, 0.1)), "solution", ha="right", color=pal.INK); a.text(*(c2(0.835) + (0.12, -0.2)), "computed", color=pal.LOAD); a.text(0.62, 0.62, "set of all\nsolutions", color="#6b7480", ha="center")
    a = ax[2]; nx, ny = 12, 5; pick = {(1, 0): 0.9, (3, 4): 0.75, (6, 0): 0.6, (9, 3): 0.85, (10, 1): 0.5}
    for i in range(nx):
        for j in range(ny):
            f = lambda x: 0.028 * x ** 1.9; w = pick.get((i, j)); z = np.array([(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)], float); z[:, 1] += f(z[:, 0]); a.add_patch(plt.Polygon(z, fc=pal.CRACK if w else "#eaf4fb", ec="#8fa3b5", lw=0.8, alpha=1.0)); w and a.text(*z.mean(axis=0), "$w_%d$" % (list(pick).index((i, j)) + 1), ha="center", va="center", color="k")
    a.add_patch(plt.Rectangle((-0.7, -0.6), 0.7, 6.2, fc=pal.STEEL, ec=pal.INK)); arr(a, (12.1, 7.0), (12.1, 9.2), pal.LOAD, 2.6); a.set(xlim=(-1, 13), ylim=(-1.2, 9.6), aspect="equal"); [q.set_anchor("N") for q in ax]; save(fig, "ch08_frame.pdf")


# ---------------------------------------------------------------- sketches
def fig_springs():
    """Galerkin solution of the two springs: the springs at rest and loaded, energy contours, and the energy along the basis line."""
    K = np.array([[1.5, -0.5], [-0.5, 0.5]]); f = np.array([0.0, 1.0]); BLUE_T, GREY_T = "#1a7eae", "#4e6578"
    energy = lambda u1, u2: 0.5 * (1.5 * u1 * u1 - u1 * u2 + 0.5 * u2 * u2) - u2
    along = lambda q: 0.75 * q * q - 2.0 * q
    fig, D = plt.subplot_mosaic([["s", "s"], ["l", "r"]], figsize=(9.8, 6.9), layout="constrained", width_ratios=[1.12, 1], height_ratios=[1, 1.95]); axes = [D["l"], D["r"]]; a = D["s"]; L = 4.0
    for y, (u1, u2), name, col in ((2.5, (0, 0), "at rest", GREY_T), (1.25, (1, 3), "exact", pal.INK), (0, (4 / 3, 8 / 3), "reduced", pal.LOAD)):
        x1, x2 = L + u1, 2 * L + u2; a.add_patch(plt.Rectangle((-0.3, y - 0.42), 0.3, 0.84, fc=pal.STEEL, ec=pal.INK, lw=1.0)); a.text(-0.55, y, name, color=col, ha="right", va="center")
        for p, q, c, lab in ((0, x1, pal.UPPER, "$k_1=1$"), (x1, x2, pal.LOWER, "$k_2=1/2$")):
            s = np.linspace(p + 0.35, q - 0.35, 14); z = np.r_[0, [0.21 * (-1) ** k for k in range(12)], 0]; a.plot(np.r_[p, s, q], y + np.r_[0, z, 0], color=c, lw=2.8, solid_joinstyle="round")
            y == 2.5 and a.text((p + q) / 2, y + 0.52, lab, ha="center", va="center")
        for x in (x1, x2):
            a.plot(x, y, "o", ms=8, color=pal.INK, zorder=5)
        if u2:
            arr(a, (x2 + 0.12, y), (x2 + 1.25, y), pal.LOAD if col == pal.LOAD else pal.INK, 2.2, size=13); a.text(x2 + 1.4, y, "$P=1$", va="center", ha="left", color=col)
            for r, x, t in ((L, x1, "$u_1=%s$" % ("1" if col == pal.INK else "1.33")), (2 * L, x2, "$u_2=%s$" % ("3" if col == pal.INK else "2.67"))):
                arr(a, (r, y - 0.42), (x, y - 0.42), pal.RED, 1.5, size=10); a.text(x + 0.12, y - 0.44, t, color=pal.RED, va="center", ha="left")
    for r in (L, 2 * L):
        a.plot([r, r], [-0.62, 2.35], ":", color=GREY_T, lw=1.0, zorder=0)
    a.set(xlim=(-2.2, 14.2), ylim=(-0.75, 3.3)); a.axis("off"); a = axes[0]
    U1, U2 = np.meshgrid(np.linspace(-0.4, 2.7, 400), np.linspace(1.5, 4.3, 400)); Z = energy(U1, U2)
    a.contour(U1, U2, Z, levels=[-1.45, -1.15, -0.95, -0.70], colors="#c3d0da", linewidths=1.0, linestyles="solid")
    a.contour(U1, U2, Z, levels=[-4 / 3], colors=[GREY_T], linewidths=1.9, linestyles="solid")
    q = np.linspace(0.75, 2.10, 2); a.plot(q, 2 * q, color=pal.UPPER, lw=3.2, zorder=3)
    g = np.array([4 / 3, 8 / 3]); u = np.array([1.0, 3.0]); rho = f - K @ g; tip = g + 0.45 * rho / np.linalg.norm(rho); arr(a, g, tip, pal.RED, 2.0, size=13)
    a.plot(*u, "o", ms=8, color=pal.INK, zorder=4); a.plot(*g, "o", ms=8, color=pal.LOAD, zorder=4); a.plot([1.0, 1.4], [3.0, 2.8], "--", color=GREY_T, lw=1.0, zorder=2); a.plot(1.4, 2.8, "o", ms=6.5, mfc="white", mec=pal.INK, mew=1.4, zorder=5); box = dict(fc="white", ec="none", pad=1.0)
    for x, y, t, c, h in ((1.0, 3.14, "exact", pal.INK, "center"), (0.98, 2.61, "residual", pal.RED, "center"), (1.46, 2.55, "Galerkin", pal.LOAD, "left"), (1.52, 2.82, "nearest", pal.INK, "left"), (1.86, 3.45, "basis line", BLUE_T, "left"), (0.72, 1.79, "lowest curve that\nthe line reaches", GREY_T, "right")):
        a.text(x, y, t, color=c, ha=h, va="center", bbox=box, zorder=6)
    a.annotate("", (0.52, 2.06), (0.42, 1.93), arrowprops=dict(arrowstyle="-", color=GREY_T, lw=0.9))
    a.set(xlabel="$u_1$", ylabel="$u_2$", xlim=(-0.35, 2.55), ylim=(1.6, 4.12), aspect="equal", title="Potential energy, seen from above"); a.grid(False)
    a = axes[1]; q = np.linspace(0.62, 2.05, 220); a.plot(q, along(q), color=pal.UPPER, lw=3.2); a.plot(4 / 3, along(4 / 3), "o", ms=8, color=pal.LOAD, zorder=4); a.plot(1.0, along(1.0), "o", ms=8, color=pal.INK, zorder=4); a.axhline(-1.5, ls="--", color=GREY_T, lw=1.4); arr(a, (4 / 3, -1.5), (4 / 3, -1.345), GREY_T, 1.2, style="<|-|>", size=10)
    a.text(0.63, -1.485, "exact solution", color=GREY_T, ha="left", va="bottom"); a.text(1.37, -1.425, "gap $1/6$", color=GREY_T, ha="left", va="center")
    a.text(4 / 3, -1.24, "Galerkin\n$q=4/3$", color=pal.LOAD, ha="center", va="center"); a.text(0.95, -1.30, "training\n$q=1$", color=pal.INK, ha="right", va="center")
    a.set(xlabel="amplitude $q$", ylabel="potential energy", xlim=(0.6, 2.07), ylim=(-1.55, -0.92), title="Energy along the basis line"); a.grid(False); a.set_box_aspect(0.974); save(fig, "ch08_springs.pdf")


def fig_designs():
    """Sixteen points for two parameters: grid, random, Latin hypercube; bins used."""
    r = np.random.default_rng(4); n = 16; g = (np.arange(4) + 0.5) / 4; D = (("grid", np.array([(a, b) for a in g for b in g])), ("random", r.uniform(size=(n, 2))), ("Latin hypercube", optimal_lhs(n, 2, rng=np.random.default_rng(0)))); fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.6), layout="constrained")
    for a, (t, p), c in zip(ax, D, (pal.UPPER, pal.CRACK, pal.PLATE)):
        used = [set(np.floor(p[:, k] * n).astype(int)) for k in (0, 1)]; [(a.plot([0, 1], [i / n] * 2, color="0.88", lw=0.7, zorder=0), a.plot([i / n] * 2, [0, 1], color="0.88", lw=0.7, zorder=0)) for i in range(n + 1)]
        for i in range(n):
            a.add_patch(plt.Rectangle((i / n, -0.1), 1 / n, 0.06, fc=c if i in used[0] else "white", ec=pal.INK, lw=0.6)); a.add_patch(plt.Rectangle((1.04, i / n), 0.06, 1 / n, fc=c if i in used[1] else "white", ec=pal.INK, lw=0.6))
        a.plot(*p.T, "o", ms=8, color=c, mec=pal.INK); a.set(xlim=(-0.02, 1.12), ylim=(-0.12, 1.02), aspect="equal", title="%s: %d and %d of 16" % (t, len(used[0]), len(used[1]))); a.axis("off")
    save(fig, "ch08_designs.pdf")


def listing():
    """Run the listing of the chapter and store its output."""
    s = (BOOK / "chapters" / "ch08.tex").read_text(encoding="utf-8"); i = s.index("label={lst:pod-try}"); i = s.index("\n", i) + 1; code = s[i:s.index("\\end{lstlisting}", i)]; r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True); assert r.returncode == 0, r.stderr; (TAB / "ch08_try_output.txt").write_text(r.stdout); print(r.stdout)


def main():
    CACHE.mkdir(exist_ok=True)
    for part in (fig_frame, fig_springs, fig_designs, exp_springs, exp_width, exp_indefinite, exp_modes, exp_outside, exp_cost, exp_random, exp_training, exp_beam, listing):
        if len(sys.argv) < 2 or part.__name__ in sys.argv[1:]:
            t = time.time(); part(); print(part.__name__, "%.0f s" % (time.time() - t), flush=True)
    if len(sys.argv) > 1:
        print(NUM); return
    (TAB / "numbers_ch08_v4.tex").write_text("% generated by scripts/ch08_assets.py -- do not edit\n" + "".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items())); print("wrote", len(NUM), "macros")


if __name__ == "__main__":
    main()
