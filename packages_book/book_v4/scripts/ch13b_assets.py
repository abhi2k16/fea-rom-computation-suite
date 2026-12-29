# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch13b_assets.py -- numbers, figures and tables of Chapter 18 (reduced contact models; file ch13b since version 3), version 4.

Two contact nodes by hand; a roller on an elastic pad with several descriptions of the contact forces; penetration against the width of the
vectors; positions outside the training; cost on larger meshes and in three dimensions; the pad with large displacements and element weights while
the contact zone moves; the obstacle membrane in time (model of version 3, errors as norms); greedy choice of the training states.
Writes figures/ch13b_*.pdf, tables/ch13b_*.tex, tables/numbers_ch13b.tex (prefix cro).  Pictures of the mesh: materials_meshes.py (ch13b).
Run from the repository root with one thread (about half an hour the first time, then cached):
    OMP_NUM_THREADS=1 PYTHONPATH=fea_engine/src:rom_engine/src:rom_engine/tests python packages_book/book_v4/scripts/ch13b_assets.py [exp_vectors ...]
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / "scripts"))

import palette as pal                                                           # sketches; plots keep the colours of ch17_assets
from ch13b_pad import L, RAD, Block, Pad, PadTL
from ch17_assets import BLUE, CACHE, FIG, GOLD, GREY, RED, TAB                    # also sets the figure style
from rom_engine import ContactROM, nonneg_dual_basis
from rom_engine.complementarity import lcp_active_set
from rom_engine.contact_dual_basis import active_snapshot_columns, svd_dual_basis
from rom_engine.contact_hyper_reduction import ecsw_weights_with_required, solve_reduced_contact_newton
from rom_engine.hyper_reduction import ECSW, ecsw_training_matrix_batched, ecsw_weights

NUM = {}
TRAIN = [(float(x), d) for x in np.linspace(30, 90, 13) for d in (1.0, 2.0, 3.0)]
TEST = [(37.3, 1.5), (52.1, 2.5), (66.6, 2.2), (81.2, 1.2)]
OUT = [(17.4, 2.0), (102.6, 2.0)]
TRAIN_TL = [(float(x), d) for x in np.linspace(30, 90, 13) for d in (1.5, 3.0, 4.5)]
TEST_TL = [(37.3, 2.0), (52.1, 4.0), (66.6, 3.5), (81.2, 2.4)]


def num(k, v):
    NUM[k] = str(v)


def sci(x, d=0):
    if not x:
        return "0"
    m, e = f"{x:.{d}e}".split("e"); return f"${m}\\times10^{{{int(e)}}}$"


def pct(x):
    x = 100 * x; x = round(x, -1) if x > 100.5 else x; return ("%.1f" if x < 0.95 else "%.0f") % x


def count(n):
    return "{:,}".format(int(n)).replace(",", "\\,")


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", dpi=250); plt.close(fig)


def stored(name, run):
    f = CACHE / ("ch13b_%s.json" % name)
    if not f.exists():
        f.write_text(json.dumps(run()))
    return json.loads(f.read_text())


def arr(ax, p, q, color=None, lw=2.4, style="-|>", size=16):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle=style, color=color or pal.INK, lw=lw, mutation_scale=size, shrinkA=0, shrinkB=0))


rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))


def hats(x, k):
    """k hat functions on the surface: non-negative, no training."""
    return np.maximum(0, 1 - np.abs(x[:, None] - np.linspace(0, L, k)[None]) / (L / (k - 1)))


_S = {}


def pad():
    """The pad, its training solutions and the test solutions."""
    if not _S:
        P = Pad(); X, La, t = [], [], []
        for q in TRAIN:
            u, l = P.solve(*q); X.append(u); La.append(l); t.append(P.t)
        _S.update(P=P, X=np.array(X).T, La=np.array(La).T, t=float(np.median(t)), S=(lambda S: (S + S.T) / 2)(np.asarray(P.B @ P.static_modes())))
    return _S


def cone(S, V, c, n=60000, rho=30.0):
    """Signed vectors V, lifted force V a >= 0: minimum of the energy a.V'SV a/2 - a.V'c (alternating projections, ADMM)."""
    w, Q = np.linalg.eigh(V.T @ S @ V); T = V @ (Q / np.sqrt(w)); g = T.T @ c; I = np.linalg.inv(np.eye(len(g)) + rho * T.T @ T); v = np.sign(V[:, 0].sum()) * V[:, 0]; z = np.linalg.lstsq(T, v, rcond=None)[0]; y, w = np.zeros(len(v)), T @ z * max(g @ z, 0) / (z @ z)
    for _ in range(n):
        x = I @ (g + rho * T.T @ (w - y)); w = np.maximum(T @ x + y, 0); y += T @ x - w
    return np.maximum(T @ x, 0)


# ---------------------------------------------------------------- two nodes by hand
def exp_two():
    """Two springs k = 1, two contact nodes; the reduced problems of the hand calculation solved by the package."""
    I = np.eye(2); one = lambda U, c: (lambda r: (r.u, r.lam, r.ok))(ContactROM(I, I, I, np.array(U, float)).solve(np.zeros(2), np.array(c, float)))
    a, b = one([[1, 1], [1, -1]], (3, -3)), one([[1], [1]], (2, 0)); print("two nodes", a, b); assert np.allclose(a[1], (3, -3)) and np.allclose(b[0], (1, 1))


# ---------------------------------------------------------------- descriptions of the force on the pad
def models():
    s = pad(); P, X, La = s["P"], s["X"], s["La"]; W, V = nonneg_dual_basis(La, 30).U, svd_dual_basis(La, 30); U = np.linalg.svd(X, full_matrices=False)[0]; H = hats(P.x, 61); q = lambda A: np.linalg.qr(A)[0]
    return [("signed vectors, coefficients $\\ge0$", U[:, :30], V, "signed"), ("signed vectors, lifted force $\\ge0$", None, V, "cone"), ("non-negative vectors", U[:, :30], W, "nmf"), ("the same, static modes", q(P.static_modes(W)), W, "nmfs"), ("hat functions, static modes", q(P.static_modes(H)), H, "hat"), ("all contact nodes, static modes", q(P.static_modes()), np.eye(P.m), "all")]


def answer(U, W, q):
    """Displacement and force of one reduced model at q = (position, depth)."""
    s = pad(); P = s["P"]; c = P.c(*q)
    if U is None:
        l = cone(s["S"], W, c); return P.lu.solve(np.asarray(P.B.T @ l)), l
    r = ContactROM(P.K, P.B, U, W).solve(P.f, c); assert r.ok; return r.u, r.lam


def exp_vectors():
    s = pad(); P = s["P"]; ref = {q: P.solve(*q) for q in TEST + OUT}; rows = {}
    for name, U, W, key in models():
        z = [answer(U, W, q) for q in TEST]; R = [ref[q] for q in TEST]; o = [rel(answer(U, W, q)[0], ref[q][0]) for q in OUT]; rows[key] = dict(name=name, p=(W if U is None else U).shape[1], pl=W.shape[1], eu=max(rel(a[0], r[0]) for a, r in zip(z, R)), el=max(rel(a[1], r[1]) for a, r in zip(z, R)), low=min(a[1].min() / r[1].max() for a, r in zip(z, R)), pen=max(max(0, -(P.B @ a[0] - P.c(*q)).min()) / q[1] for a, q in zip(z, TEST)), F=max(abs(a[1].sum() / r[1].sum() - 1) for a, r in zip(z, R)), pk=max(abs(a[1].max() / r[1].max() - 1) for a, r in zip(z, R)), out=max(o))
        if U is not None:
            M = ContactROM(P.K, P.B, U, W); c = P.c(*TEST[1]); t = []
            for _ in range(20):
                a = time.perf_counter(); M.solve(P.f, c); t.append(time.perf_counter() - a)
            rows[key]["t"] = float(np.median(t)); rows[key]["rank"] = M.inf_sup_report()["rank"]
        print(key, {k: v for k, v in rows[key].items() if k != "name"}, flush=True)
    V = svd_dual_basis(La := s["La"], 30).copy(); V[:, 0] *= np.sign(V[:, 0].sum()); U30 = np.linalg.svd(s["X"], full_matrices=False)[0][:, :30]; num("croSignFlip", pct(max(rel(answer(U30, V, q)[0], ref[q][0]) for q in TEST))); z = []
    for k in range(10):
        W = nonneg_dual_basis(La[:, np.random.default_rng(k).permutation(La.shape[1])], 30).U; z.append(max(rel(answer(np.linalg.qr(P.static_modes(W))[0], W, q)[0], ref[q][0]) for q in TEST))
    num("croStartLo", pct(min(z))); num("croStartHi", pct(max(z))); print("order of the training solutions", np.round(z, 3))
    with open(TAB / "ch13b_vectors.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\nforces described by & $p$ & $p_\\lambda$ & \\shortstack[r]{displace-\\\\ment (\\%)} & \\shortstack[r]{contact\\\\forces (\\%)} & \\shortstack[r]{total\\\\force (\\%)} & \\shortstack[r]{displacement\\\\outside (\\%)} \\\\\n\\midrule\n" + "".join(f"{r['name']} & {r['p']} & {r['pl']} & " + " & ".join("$<10^{-10}$" if r[k] < 1e-10 else pct(r[k]) for k in ("eu", "el", "F", "out")) + " \\\\\n" for r in rows.values()) + "\\bottomrule\n\\end{tabular}\n")
    t = stored("times", lambda: dict(full=s["t"], **{k: r["t"] for k, r in rows.items() if "t" in r}))                  # times of one run, kept with the other results
    s = dict(s, t=t["full"]); [r.update(t=t[k]) for k, r in rows.items() if "t" in r]
    n = rows["nmf"]; h = rows["hat"]; a = rows["all"]; num("croN", count(P.n)); num("croNe", count(len(P.mesh.elements))); num("croM", P.m); num("croNTrain", len(TRAIN)); num("croTouchLo", min(int((ref[q][1] > 0).sum()) for q in TEST)); num("croTouchHi", max(int((ref[q][1] > 0).sum()) for q in TEST)); num("croFull", f"{1e3 * s['t']:.0f}"); num("croAllT", f"{1e3 * a['t']:.1f}"); num("croTLo", f"{1e3 * min(r['t'] for r in rows.values() if 't' in r):.1f}"); num("croTHi", f"{1e3 * max(r['t'] for r in rows.values() if 't' in r):.1f}"); num("croSigned", pct(rows["signed"]["eu"])); num("croSignedLow", f"{-rows['signed']['low']:.0f}"); num("croCone", pct(rows["cone"]["eu"])); num("croConeF", pct(rows["cone"]["el"])); num("croNmf", pct(n["eu"])); num("croNmfF", pct(n["el"])); num("croNmfPeak", pct(n["pk"])); num("croNmfTot", pct(n["F"])); num("croNmfPen", pct(n["pen"])); num("croNmfOut", pct(n["out"])); num("croHat", pct(h["eu"])); num("croHatF", pct(h["el"])); num("croHatOut", pct(h["out"])); num("croHatPen", pct(h["pen"])); num("croAll", sci(a["eu"])); num("croSignedRank", rows["signed"]["rank"]); num("croHatPeak", pct(h["pk"]))
    # figure: vectors, one unseen position, error along the pad
    M = {k: (U, W) for _, U, W, k in models()}; fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.7), layout="constrained"); b = ax[0]; q = TEST[1]; b.plot(P.x, ref[q][1], "o", mfc="none", color="k", label="full"); b.plot(P.x, answer(*M["nmf"], q)[1], "-", color=RED, label="30 non-negative vectors"); b.plot(P.x, answer(*M["hat"], q)[1], "-", color=BLUE, label="61 hat functions"); b.set(xlim=(q[0] - 15, q[0] + 15), xlabel="position on the pad (mm)", ylabel="contact force (N per mm width)", title="Roller at %.1f mm, %.1f mm deep" % q); b.set_ylim(top=1.55 * ref[q][1].max()); b.legend(loc="upper left", fontsize=10.5); b = ax[1]; xs = np.linspace(10, 110, 51); E = {k: [] for k in ("nmf", "cone", "hat", "all")}
    for x in xs + 0.3:
        r = P.solve(x, 2.0)
        for k in E:
            E[k].append(rel(answer(*M[k], (x, 2.0))[0], r[0]))
    b.axvspan(30, 90, color="0.9")
    for k, c, l in (("cone", GOLD, "30 signed, lifted force $\\geq0$"), ("nmf", RED, "30 non-negative"), ("hat", BLUE, "61 hat functions")):
        b.semilogy(xs, E[k], color=c, label=l)
    b.set(xlabel="position of the roller (mm)", ylabel="error of the displacement", title="Depth 2 mm; grey: trained positions", ylim=(1e-3, 20)); b.legend(loc="upper center", fontsize=10.5, ncols=1); save(fig, "ch13b_vectors.pdf")


def exp_beta():
    """Stability constant beta of the force vectors with several displacement bases: beta^2 is the smallest ratio of reduced to exact compliance."""
    from scipy.linalg import eigh
    s = pad(); P, S, X = s["P"], s["S"], s["X"]; M = {k: (U, W) for _, U, W, k in models()}; Ub = np.linalg.svd(X, full_matrices=False)[0]; ref = {q: P.solve(*q) for q in TEST}; W = M["nmf"][1]; rows = []; en = lambda v: float(np.sqrt(v @ (P.K @ v))); fo = lambda v: float(np.sqrt(v @ S @ v))
    for name, U, V in (("trained, 25 displacement modes", Ub[:, :25], W), ("trained, 30 displacement modes", Ub[:, :30], W), ("trained, 39 displacement modes", Ub[:, :39], W), ("trained, static modes", *M["nmfs"]), ("hat functions, static modes", *M["hat"]), ("signed, 30 displacement modes", *M["signed"])):
        Br = V.T @ (P.B @ U); C = Br @ np.linalg.solve(U.T @ (P.K @ U), Br.T); b = float(np.sqrt(max(eigh((C + C.T) / 2, V.T @ S @ V, eigvals_only=True)[0], 0))); rank = int(np.linalg.matrix_rank(Br)); eu, el, used = [], [], []
        if rank == V.shape[1]:
            from scipy.optimize import nnls
            Ls = np.linalg.cholesky(S)
            for q in TEST:
                u, l = answer(U, V, q); r = ref[q]; eu.append(rel(u, r[0])); el.append(rel(l, r[1])); best = V @ nnls(Ls.T @ V, Ls.T @ r[1])[0]; used.append(fo(best - l) / ((en(r[0] - u) + fo(r[1] - best)) / b))
        rows.append([name, U.shape[1], V.shape[1], rank, b, max(eu) if eu else None, max(el) if el else None, max(used) if used else None]); print(rows[-1], flush=True)
    (TAB / "ch13b_beta.tex").write_text("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\nforce vectors, basis of the body & $p$ & $p_\\lambda$ & \\shortstack[r]{rank\\\\of $\\bm B_r$} & $\\beta$ & \\shortstack[r]{displace-\\\\ment (\\%)} & \\shortstack[r]{contact\\\\forces (\\%)} \\\\\n\\midrule\n" + "".join("%s & %d & %d & %d & %s & %s & %s \\\\\n" % (r[0], r[1], r[2], r[3], "0" if r[3] < r[2] else "%.2f" % r[4], *(("--" if v is None else pct(v)) for v in r[5:7])) for r in rows) + "\\bottomrule\n\\end{tabular}\n")
    num("croBetaPod", "%.2f" % rows[1][4]); num("croBetaMore", "%.2f" % rows[2][4]); num("croBetaSigned", "%.2f" % rows[-1][4]); num("croBetaUsed", "%.2f" % max(r[7] for r in rows if r[7] is not None))


def fig_cone():
    """The two springs of the hand calculation in the plane of the two forces: the answer is the admissible force nearest to c."""
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.7), layout="constrained")
    cases = (("Exact", (3, -3), (3, 0), [(0, 0), (9, 0), (9, 9), (0, 9)]), ("Signed vectors", (3, -3), (3, -3), [(0, 0), (9, 9), (9, -9)]), ("One averaged vector", (2, 0), (1, 1), None))
    for a, (name, c, l, area) in zip(ax, cases):
        a.add_patch(plt.Rectangle((-9, -9), 18, 9, fc=pal.PINK, alpha=0.22, lw=0)); a.add_patch(plt.Rectangle((-9, 0), 9, 9, fc=pal.PINK, alpha=0.22, lw=0))
        if area:
            a.add_patch(plt.Polygon(area, fc=pal.LOAD, alpha=0.22, lw=0))
        for v in {"Exact": ((1, 0), (0, 1)), "Signed vectors": ((1, 1), (1, -1)), "One averaged vector": ((1, 1),)}[name]:
            a.plot([0, 9 * v[0]], [0, 9 * v[1]], color=pal.LOAD, lw=2.4); arr(a, (0, 0), (1.25 * v[0], 1.25 * v[1]), pal.INK, 2.2, size=13)
        if c != l:
            a.plot([c[0], l[0]], [c[1], l[1]], "--", color=pal.INK, lw=1.4)
        a.plot(*c, "s", color=GREY, ms=9, zorder=5); a.plot(*l, "o", color=RED, ms=9, zorder=6); a.annotate("$c$", c, xytext=(9, -13 if c != l else 8), textcoords="offset points"); a.annotate("$\\lambda$", l, xytext=(-16, 6), textcoords="offset points", color=RED); a.axhline(0, color="0.5", lw=0.8); a.axvline(0, color="0.5", lw=0.8); a.set(xlim=(-1.6, 4.6), ylim=(-4.2, 3.4), xlabel="$\\lambda_1$", title=name); a.set_aspect("equal")
    ax[0].set_ylabel("$\\lambda_2$"); ax[0].text(0.3, -3.8, "pulling"); save(fig, "ch13b_cone.pdf")


def exp_width():
    """Singular values of forces and displacements; error and penetration against the number of vectors; the bound of the averaged gap."""
    s = pad(); P, La, X = s["P"], s["La"], s["X"]; sv = lambda A: (lambda z: z / z[0])(np.linalg.svd(A, compute_uv=False)); ref = [P.solve(*q) for q in TEST]; res = {}
    for kind, sizes in (("nmf", (8, 12, 16, 20, 25, 30, 35, 39)), ("hat", (16, 21, 31, 41, 61))):
        for k in sizes:
            W = nonneg_dual_basis(La, k).U if kind == "nmf" else hats(P.x, k); r = ContactROM(P.K, P.B, np.linalg.qr(P.static_modes(W))[0], W); z = [r.solve(P.f, P.c(*q)) for q in TEST]; pen = max(-a.gap.min() for a in z)
            bound = 0.0
            for a in z:
                for j in np.flatnonzero(a.lam_r > 1e-9 * a.lam_r.max()):
                    g = a.gap[W[:, j] > 1e-6 * W[:, j].max()]; bound = max(bound, g.max() - g.min())
            res[kind, k] = (max(rel(a.u, r_[0]) for a, r_ in zip(z, ref)), max(rel(a.lam, r_[1]) for a, r_ in zip(z, ref)), pen, bound); print(kind, k, res[kind, k], flush=True)
    h = [k for t, k in res if t == "hat"]; w = np.array([L / (k - 1) for k in h]); pen = np.array([res["hat", k][2] for k in h]); num("croPenOrder", f"{np.polyfit(np.log(w), np.log(pen), 1)[0]:.1f}"); num("croPenCoarse", f"{pen[0]:.2f}"); num("croPenFine", f"{pen[-1]:.3f}"); num("croHatWide", f"{w[0]:.0f}"); num("croHatFine", f"{w[-1]:.0f}"); num("croBoundOk", max(v[2] / v[3] for v in res.values())); assert float(NUM["croBoundOk"]) <= 1; num("croBoundOk", f"{float(NUM['croBoundOk']):.2f}"); a, b_ = sv(X), sv(La); num("croSvU", sci(a[10], 0)); num("croSvF", sci(b_[10], 0)); num("croNmfAll", pct(res["nmf", 39][0])); num("croNmfFew", pct(res["nmf", 8][0]))
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.7), layout="constrained"); b = ax[0]; b.semilogy(range(1, len(a) + 1), a, "o-", ms=4, color=BLUE, label="displacements"); b.semilogy(range(1, len(b_) + 1), b_, "s-", ms=4, color=RED, label="contact forces"); b.set(xlabel="index", title="Singular values", ylim=(1e-5, 8)); b.legend(loc="lower left"); b = ax[1]
    for t, c, l in (("nmf", RED, "non-negative, trained"), ("hat", BLUE, "hat functions")):
        k = [q for u, q in res if u == t]; b.semilogy(k, [res[t, q][0] for q in k], "o-", color=c, label=l)
    b.set(xlabel="number of force vectors", title="Error of the displacement", ylim=(2e-3, 3)); b.legend(loc="upper right", fontsize=10.5); b = ax[2]; b.loglog(w, pen, "o-", color=BLUE, label="largest penetration"); b.loglog(w, [res["hat", k][3] for k in h], "s--", color=GREY, label="bound"); b.set(xlabel="distance of the hats (mm)", ylabel="mm", title="Penetration", ylim=(0.01, 30)); b.set_xticks([2, 4, 8]); b.set_xticklabels(["2", "4", "8"]); b.minorticks_off(); b.legend(loc="upper left", fontsize=10.5); save(fig, "ch13b_width.pdf")


def exp_cost():
    """All contact forces kept, on finer meshes and in three dimensions: preparation, one load case, accuracy."""
    def run():
        out = []
        for kind, a in (("pad", (120, 30)), ("pad", (240, 60)), ("pad", (480, 120)), ("block", (20, 5)), ("block", (30, 6)), ("block", (40, 8))):
            M = (Pad if kind == "pad" else Block)(*a); q = (37.3, 1.5) if kind == "pad" else (27.0, 33.0, 1.5); u, l = M.solve(*q); full = M.t; t = time.perf_counter(); S = np.asarray(M.B @ M.static_modes()); S = (S + S.T) / 2; off = time.perf_counter() - t; ts = []
            for _ in range(5):
                t = time.perf_counter(); z, ok, it = lcp_active_set(S, -M.c(*q)); ts.append(time.perf_counter() - t)
            out.append(dict(kind=kind, n=M.n, m=M.m, touch=int((l > 0).sum()), full=full, off=off, on=float(np.median(ts)), err=rel(z, l), ok=bool(ok), it=it)); print(out[-1], flush=True)
        return out
    d = stored("cost", run); z = d[2]; b = d[-1]; num("croFineN", count(z["n"])); num("croFineFull", f"{z['full']:.0f}"); num("croFineOn", f"{1e3 * z['on']:.0f}"); num("croBlockN", count(b["n"])); num("croBlockM", count(b["m"])); num("croBlockFull", f"{b['full']:.0f}"); num("croBlockOff", f"{b['off']:.0f}"); num("croBlockOn", f"{1e3 * b['on']:.0f}"); num("croCostErr", sci(max(q["err"] for q in d))); num("croMemTen", f"{8e8 / 1e9:.1f}")
    with open(TAB / "ch13b_cost.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\nbody & \\shortstack[r]{free\\\\unknowns} & \\shortstack[r]{possible\\\\contacts} & \\shortstack[r]{nodes in\\\\contact} & \\shortstack[r]{full model\\\\(s)} & \\shortstack[r]{preparation,\\\\once (s)} & \\shortstack[r]{one load\\\\case (ms)} \\\\\n\\midrule\n" + "".join(f"{'pad, roller' if q['kind'] == 'pad' else 'block, ball'} & {count(q['n'])} & {count(q['m'])} & {q['touch']} & {q['full']:.1f} & {q['off']:.1f} & {1e3 * q['on']:.1f} \\\\\n" for q in d) + "\\bottomrule\n\\end{tabular}\n")


# ---------------------------------------------------------------- large displacements, element weights, moving zone
_T = {}


class Projected:
    def __init__(self, P, V):
        self.P, self.V = P, V

    def reduced_force(self, q):
        return self.V.T @ self.P.force(self.V @ q)

    def reduced_tangent(self, q):
        return self.V.T @ (self.P.tangent(self.V @ q) @ self.V)


def padtl():
    if not _T:
        P = PadTL(); f = CACHE / "ch13b_tl.pkl"
        if not f.exists():
            f.write_bytes(pickle.dumps({q: P.solve_tl(*q) + (P.t,) for q in TRAIN_TL + TEST_TL}))
        d = pickle.loads(f.read_bytes()); X = np.array([d[q][0] for q in TRAIN_TL]).T; W = hats(P.x, 31); V = np.linalg.qr(np.c_[np.linalg.svd(X, full_matrices=False)[0][:, :20], P.static_modes(W)])[0]; top = np.flatnonzero(P.mesh.nodes[P.mesh.elements].mean(axis=1)[:, 1] > 29.0); _T.update(P=P, d=d, X=X, W=W, V=V, VV=P.lift(V), top=top)
    return _T


def weights(ix, tol, pinned):
    """Element weights trained on the solutions ix; pinned: the elements below the surface keep weight one."""
    s = padtl(); P, V = s["P"], s["V"]; G, b = ecsw_training_matrix_batched(s["VV"], P.lift(V @ (V.T @ s["X"][:, ix])), P.dofs, P.ef); w, i = ecsw_weights_with_required(G, b, s["top"], tol=tol) if pinned else ecsw_weights(G, b, tol=tol, method="qr"); return ECSW(s["VV"], P.dofs, None, w, None, i, elem_forces_fn=P.ef, elem_tangents_fn=P.et)


def run_tl(F, tests):
    s = padtl(); P, V, W = s["P"], s["V"], s["W"]; eu, el, tot, ts = [], [], [], []
    for x, d in tests:
        q, t = None, time.perf_counter()
        for k in (0.34, 0.67, 1.0):
            z = solve_reduced_contact_newton(F, P.f, V, P.B, P.c(x, d * k), U_lam=W, q0=q, tol=1e-8); assert z.converged; q = z.q
        ts.append(time.perf_counter() - t); u, l, _ = s["d"][x, d]; eu.append(rel(z.u, u)); el.append(rel(z.lam, l)); tot.append(abs(z.lam.sum() / l.sum() - 1))
    return dict(eu=max(eu), el=max(el), F=max(tot), t=float(np.median(ts)))


def exp_tl():
    def run():
        s = padtl(); P = s["P"]; pos = np.array([q[0] for q in TRAIN_TL]); everywhere, left = np.arange(len(pos)), np.flatnonzero(pos <= 60); L_, R_ = [q for q in TEST_TL if q[0] <= 60], [q for q in TEST_TL if q[0] > 60]; F = Projected(P, s["V"]); out = dict(proj=run_tl(F, TEST_TL), projL=run_tl(F, L_), projR=run_tl(F, R_), full=float(np.median([s["d"][q][2] for q in TEST_TL])), p=s["V"].shape[1], lin=max(rel(P.solve(*q)[0], s["d"][q][0]) for q in TEST_TL), linF=max(abs(P.solve(*q)[1].sum() / s["d"][q][1].sum() - 1) for q in TEST_TL))
        for key, ix, tol, pin in (("a2", everywhere, 1e-2, False), ("a3", everywhere, 1e-3, False), ("p2", everywhere, 1e-2, True), ("l2", left, 1e-2, False), ("l2p", left, 1e-2, True), ("l3", left, 1e-3, False)):
            e = weights(ix, tol, pin); z0 = np.zeros(s["V"].shape[1]); eig = np.linalg.eigvals(np.linalg.solve(F.reduced_tangent(z0), e.reduced_tangent(z0))).real; out[key] = dict(low=float(eig.min()), high=float(eig.max()), n=int(e.n_selected), top=int((e.weights[s["top"]] > 0).sum()), all=run_tl(e, TEST_TL), left=run_tl(e, L_), right=run_tl(e, R_)); print(key, out[key], flush=True)
        return out
    d = stored("tl", run); a, a3, p, l, lp, l3 = (d[k] for k in ("a2", "a3", "p2", "l2", "l2p", "l3")); num("croTlFull", f"{d['full']:.1f}"); num("croTlProj", f"{d['proj']['t']:.1f}"); num("croTlP", d["p"]); num("croTlLin", pct(d["lin"])); num("croTlLinF", pct(d["linF"])); num("croTlSel", a["n"]); num("croTlTop", a["top"]); num("croTlT", f"{a['all']['t']:.2f}"); num("croTlGain", f"{d['full'] / a['all']['t']:.0f}"); num("croTlErr", pct(a["all"]["eu"])); num("croTlErrF", pct(a["all"]["el"])); num("croTlTot", pct(a["all"]["F"])); num("croTlPin", p["n"]); num("croTlTopAll", len(padtl()["top"]))
    with open(TAB / "ch13b_tl.tex", "w") as fh:
        line = lambda n, k, q, m=None: f"{n} & {k} & {pct(q['eu'])} & {pct(q['el'])} & {pct(q['F'])} & {'1' if m is None else '%.2g' % m['low']} & {q['t']:.2f} \\\\\n"
        fh.write("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\nforce of the reduced model from & elements & \\shortstack[r]{displace-\\\\ment (\\%)} & \\shortstack[r]{contact\\\\forces (\\%)} & \\shortstack[r]{total\\\\force (\\%)} & \\shortstack[r]{smallest\\\\stiffness} & \\shortstack[r]{time\\\\(s)} \\\\\n\\midrule\n\\multicolumn{7}{@{}l}{\\emph{trained and tested at positions along the whole pad}}\\\\\n" + line("all elements", count(3600), d["proj"]) + line("weights, $\\varepsilon=10^{-2}$", a["n"], a["all"], a) + line("weights, $\\varepsilon=10^{-3}$", a3["n"], a3["all"], a3) + line("surface pinned, $\\varepsilon=10^{-2}$", p["n"], p["all"], p) + "\\midrule\n\\multicolumn{7}{@{}l}{\\emph{weights trained with the roller on the left half, tested on the right}}\\\\\n" + line("all elements", count(3600), d["projR"]) + line("weights, $\\varepsilon=10^{-2}$", l["n"], l["right"], l) + line("weights, $\\varepsilon=10^{-3}$", l3["n"], l3["right"], l3) + line("surface pinned, $\\varepsilon=10^{-2}$", lp["n"], lp["right"], lp) + "\\bottomrule\n\\end{tabular}\n")
    num("croTlLow", f"{l['low']:.2g}"); num("croTlLowPin", f"{lp['low']:.2g}"); num("croTlRightTight", pct(l3["right"]["eu"])); num("croTlLowGood", f"{a['low']:.2g}")
    num("croTlRightProj", pct(d["projR"]["eu"])); num("croTlRight", pct(l["right"]["eu"])); num("croTlRightPin", pct(lp["right"]["eu"])); num("croTlRightSame", pct(a["right"]["eu"])); num("croTlRightF", pct(l["right"]["F"])); num("croTlRightPinF", pct(lp["right"]["F"]))


# ---------------------------------------------------------------- the membrane in time (version 3), errors as norms
def exp_time():
    from contact_fixtures import ObstacleMembrane
    from fea_engine.contact_solvers import solve_contact_dynamics
    h, ns = 0.005, 120; m = ObstacleMembrane(18); n, N = m.n, m.n_dof; M = sp.diags(np.full(N, m.h ** 2)).tocsr(); force = lambda t: m.f; train = [(0.35, 0.10), (0.45, 0.12), (0.40, 0.18), (0.40, 0.12)]; tests = {"train": train[0], "in": (0.40, 0.15), "out": (0.55, 0.05)}; fom = {}
    for g in dict.fromkeys(train + list(tests.values())):
        c = m.obstacle(g); fom[g] = (c,) + tuple(solve_contact_dynamics(M, m.K, force, m.B, c, h, ns, scheme="bdf2")[:2])
    X, La = (np.hstack([fom[g][i][1:].T for g in train]) for i in (1, 2)); act = active_snapshot_columns(La); U = np.linalg.svd(X, full_matrices=False)[0]; err, low, big, kkt, keep = {}, {}, {}, [], {}
    for p in (10, 20, 30, 40):
        for k, W in (("nmf", nonneg_dual_basis(La[:, act], p).U), ("svd", svd_dual_basis(La[:, act], p))):
            for t, g in tests.items():
                r = ContactROM(m.K, m.B, U[:, :p], W, M=M).solve_dynamic(force, fom[g][0], h, ns); assert r.ok; err[k, p, t] = rel(r.u, fom[g][1]); low[k, p, t] = r.lam.min(); big[k, p, t] = r.lam.max() / fom[g][2].max(); kkt.append(float(np.max(r.kkt_residual))); keep[k, p, t] = r
    with open(TAB / "ch13b_time.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}rrrrrrr@{}}\n\\toprule\n & \\multicolumn{3}{c}{non-negative vectors, error (\\%)} & \\shortstack[r]{largest force,\\\\times full} & \\multicolumn{2}{c}{signed vectors} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){6-7}\n$p=p_\\lambda$ & trained & inside & outside & outside & times too large & smallest force \\\\\n\\midrule\n" + "".join(f"{p} & {pct(err['nmf', p, 'train'])} & {pct(err['nmf', p, 'in'])} & {pct(err['nmf', p, 'out'])} & {big['nmf', p, 'out']:.1f} & {err['svd', p, 'out']:.0f} & ${low['svd', p, 'out']:.0f}$ \\\\\n" for p in (10, 20, 30, 40)) + "\\bottomrule\n\\end{tabular}\n")
    e = [err["nmf", p, t] for p in (10, 20, 30, 40) for t in tests]; num("croTimeLo", pct(min(e))); num("croTimeHi", pct(max(e))); num("croTimeKkt", sci(max(kkt))); num("croTimeSvdLo", f"{min(err['svd', p, 'out'] for p in (10, 20, 30, 40)):.0f}"); num("croTimeBigLo", f"{min(big['nmf', p, 'out'] for p in (10, 20, 30, 40)):.1f}"); num("croTimeBigHi", f"{max(big['nmf', p, 'out'] for p in (10, 20, 30, 40)):.1f}"); print({k: round(v, 3) for k, v in err.items()}, big)
    c, Uf, Lf = fom[tests["out"]]; k = int((Lf > 1e-9).sum(1).argmax()); fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.7), layout="constrained"); a = ax[0]; a.pcolormesh(m.X, m.Y, Uf[k].reshape(n, n), shading="nearest", rasterized=True, cmap="viridis"); i, j = np.nonzero((Lf[k] > 1e-9).reshape(n, n)); a.plot(m.X[i, j], m.Y[i, j], ".", color="w", ms=5); a.set_aspect("equal"); a.grid(False); a.set(xlabel="$x$", ylabel="$y$", title="$t=%.2f$, contact: white" % (k * h)); t = np.arange(ns + 1) * h; a = ax[1]; ic = N // 2 + n // 2; a.plot(t, Uf[:, ic], "k", lw=2.5, alpha=0.4, label="full"); [a.plot(t, keep["nmf", p, "out"].u[:, ic], ls, color=cl, label="%d vectors" % p) for p, ls, cl in ((10, "--", GOLD), (40, "-", BLUE))]; a.set(xlabel="time", title="Displacement at the centre", ylim=(-0.27, 0.2)); a.legend(loc="upper left", fontsize=10.5); a = ax[2]; a.plot(t, Lf.max(1), "k", lw=2.5, alpha=0.4, label="full"); a.plot(t, keep["nmf", 40, "out"].lam.max(1), color=BLUE, label="40 vectors"); a.set(xlabel="time", title="Largest force at a node"); a.set_ylim(top=1.4 * keep["nmf", 40, "out"].lam.max()); a.legend(loc="upper right", fontsize=10.5); save(fig, "ch13b_time.pdf")


def exp_greedy():
    from contact_fixtures import ObstacleMembrane
    from rom_engine import ContactConditionIndicator, greedy_contact_sampling
    m = ObstacleMembrane(18); A = np.array([(a, b) for a in np.linspace(0.3, 0.6, 6) for b in np.linspace(0, 0.1, 6)]); cands = [tuple(a) for a in A]; test = [(0.33, 0.02), (0.41, 0.07), (0.47, 0.04), (0.58, 0.09), (0.36, 0.095), (0.55, 0.01)]; ref = [m.solve(g) for g in test]; ks = (2, 4, 6, 8)
    def make(U, W):
        r = ContactROM(m.K, m.B, np.linalg.qr(U)[0], W / np.maximum(np.linalg.norm(W, axis=0), 1e-300)); return lambda q: r.solve(m.f, m.obstacle(q)).u
    err = lambda r: float(np.mean([rel(r(g), z[0]) for g, z in zip(test, ref)])); I = ContactConditionIndicator(m.K, m.B, m.f, weights=(1, 0, 0)); g, rnd = [], []; rng = np.random.default_rng(0)
    for k in ks:
        r, hist = greedy_contact_sampling(cands, lambda q: m.solve(q)[:2], make, lambda q, u: I(u, m.obstacle(q)), k); g.append(err(r)); z = []
        for _ in range(20):
            S = [m.solve(cands[i]) for i in rng.choice(len(cands), k, replace=False)]; z.append(err(make(np.array([q[0] for q in S]).T, np.array([q[1] for q in S]).T)))
        rnd.append(z)
    rnd = np.array(rnd); sel = list(hist.selected); num("croGrLo", f"{min(np.median(rnd, 1) / g):.1f}"); num("croGrHi", f"{max(np.median(rnd, 1) / g):.1f}"); num("croGrBest", int((np.array(g) < rnd.min(1)).sum())); num("croGrEnd", pct(g[-1])); num("croGrMed", pct(np.median(rnd[-1]))); fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.7), layout="constrained"); a = ax[0]; a.fill_between(ks, rnd.min(1), rnd.max(1), color=GREY, alpha=0.25, label="random, best to worst of 20"); a.semilogy(ks, np.median(rnd, 1), "s--", color=GREY, label="random, median"); a.semilogy(ks, g, "o-", color=BLUE, label="greedy"); a.set(xlabel="training solutions", ylabel="mean error, unseen obstacles", title="Error of the reduced model", ylim=(5e-3, 0.4)); a.set_xticks(ks); a.legend(loc="upper right", fontsize=10.5); a = ax[1]; a.plot(*A.T, ".", color="0.7"); a.plot(*np.array(test).T, "^", color="k", mfc="none", ms=8, label="tests")
    for j, i in enumerate(sel):
        a.annotate(str(j + 1), A[i], color=BLUE, ha="center", va="center", fontsize=11.5, weight="bold", bbox=dict(boxstyle="circle,pad=0.2", fc="w", ec=BLUE))
    a.set(xlabel="position of the first bump", ylabel="height of the second bump", title="Order of the greedy choice", xlim=(0.28, 0.62), ylim=(-0.01, 0.125)); a.legend(loc="upper center"); save(fig, "ch13b_greedy.pdf"); print("greedy", g, np.median(rnd, 1), rnd.min(1), sel)


# ---------------------------------------------------------------- sketches
def fig_two():
    """Two contact nodes: obstacle, exact answer, signed vector, one averaged vector."""
    fig, ax = plt.subplots(1, 4, figsize=(9.8, 3.4), layout="constrained")
    cases = (("exact", (3, -3), (3, 0), (3, 0)), ("signed vectors", (3, -3), (3, -3), (3, -3)), ("exact", (2, 0), (2, 0), (2, 0)), ("one averaged vector", (2, 0), (1, 1), (1, 1)))
    for a, (name, c, u, l) in zip(ax, cases):
        for i in (0, 1):
            x = 1.3 * i; k = 0.28; y0 = -5.2; n = 6; top = u[i] * k; t = np.linspace(y0 * k * 2.4, top, 2 * n + 2); z = np.r_[0, [0.13 * (-1) ** q for q in range(2 * n)], 0]; a.plot(x + z, t, color=(pal.UPPER, pal.LOWER)[i], lw=3); a.add_patch(plt.Rectangle((x - 0.48, c[i] * k - 0.42), 0.96, 0.42, fc=pal.STEEL, ec=pal.INK, alpha=0.75)); a.plot(x, top, "o", ms=10, color=pal.INK, zorder=5)
            if l[i]:
                s = np.sign(l[i]); arr(a, (x + 0.02, top + 0.12 * s), (x + 0.02, top + (0.35 + 0.28 * abs(l[i])) * s), pal.LOAD if s > 0 else pal.RED, 3.0)
            a.text(x, 2.75, "$\\lambda_%d=%d$" % (i + 1, l[i]), ha="center", color=pal.LOAD if l[i] >= 0 else pal.RED)
        a.plot([-0.7, 2.0], [0, 0], ":", color=pal.INK, lw=1.2); a.plot([-0.6, 1.9], [-5.2 * 0.28 * 2.4] * 2, color=pal.INK, lw=3); a.set(xlim=(-0.75, 2.05), ylim=(-3.7, 3.2), title=name); a.axis("off")
    save(fig, "ch13b_two.pdf")


def fig_signorini():
    """The contact conditions read from computed solutions: contact zone of the full model, and force against gap for all contact nodes."""
    from matplotlib.collections import PolyCollection
    P = pad()["P"]; X, E = P.mesh.nodes, P.mesh.elements; M = {k: (U, W) for _, U, W, k in models()}; a_, b_ = (52.1, 2.5), (102.6, 3.0); u, l = P.solve(*a_); z = np.zeros(X.size); z[P.free] = u; Y = X + z.reshape(-1, 2); on = l > 0; top = P.top; gap = lambda u, q: np.asarray(P.B @ u) - P.c(*q); fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.7), layout="constrained", width_ratios=[1.25, 1, 1]); a = ax[0]; a.add_collection(PolyCollection(Y[E], facecolors=pal.UPPER, edgecolors=pal.INK, linewidths=0.3)); x = np.linspace(-20, 20, 300); arc = lambda t: 30 - a_[1] + (t - a_[0]) ** 2 / (2 * RAD); a.fill_between(a_[0] + x, arc(a_[0] + x), 40, color=pal.STEEL, lw=0); a.plot(a_[0] + x, arc(a_[0] + x), color=pal.INK, lw=1.4)
    for i in np.flatnonzero(l > 0.15 * l.max()):
        arr(a, Y[top[i]], Y[top[i]] - (0, 2.6 * l[i] / l.max()), pal.LOAD, 1.8, size=9)
    for i in np.flatnonzero(~on & (np.abs(P.x - a_[0]) < 13)):
        a.plot([Y[top[i], 0]] * 2, [Y[top[i], 1], arc(P.x[i])], ":", color=pal.INK, lw=1.2)
    a.plot(*Y[top[on]].T, "o", ms=6.5, color=pal.LOAD, mec=pal.INK); a.plot(*Y[top[~on]].T, "o", ms=6.5, color="white", mec=pal.INK); a.set(xlim=(a_[0] - 12.5, a_[0] + 12.5), ylim=(22.5, 33.2), title="Contact zone, full model"); a.axis("off"); lim = dict(xlim=(-3.6, 4.2), ylim=(-7.4, 4.6))
    for a in ax[1:]:
        a.axvspan(-9, 0, color=pal.PINK, alpha=0.3, lw=0); a.fill_between([0, 9], -20, 0, color=pal.PINK, alpha=0.3, lw=0); a.plot([0, 0, 9], [9, 0, 0], color=pal.PLATE, lw=5, alpha=0.6, zorder=1); a.set(xlabel="gap $g$ (mm)", **lim); a.text(-1.8, 3.7, "penetration", ha="center", fontsize=11.5); a.text(3.0, -5.3, "pulling", ha="center", fontsize=11.5)
    g = gap(u, a_); a = ax[1]; a.plot(g[on], l[on], "o", ms=6.5, color=pal.LOAD, mec=pal.INK, label="touching"); a.plot(g[~on], l[~on], "o", ms=6.5, color="white", mec=pal.INK, label="apart"); a.set(ylabel="contact force $\\lambda$ (N/mm)", title="All 121 nodes, full model"); a.legend(loc="lower left", fontsize=11); a = ax[2]; s1, s2 = answer(*M["signed"], a_), answer(*M["nmf"], b_); g1, g2 = gap(s1[0], a_), gap(s2[0], b_); a.plot(g1, s1[1], "s", ms=5.5, color=pal.RED, mec=pal.INK, mew=0.5, label="signed"); a.plot(g2, s2[1], "D", ms=5.5, color=pal.LOWER, mec=pal.INK, mew=0.5, label="non-negative"); a.set(title="The same, reduced models"); a.legend(loc="lower left", fontsize=11); save(fig, "ch13b_signorini.pdf"); num("croSigTouch", int(on.sum())); num("croSigPull", int((s1[1] < -1e-6).sum())); num("croSigPen", int((g2 < -1e-3).sum())); num("croSigDeep", f"{-g2.min():.1f}"); print("full: gap", g.min(), "force", l.min(), "signed", g1.min(), s1[1].min(), "nonneg", g2.min(), s2[1].min())


def zone_errors():
    """The pad with nonlinear elements only in a box below the roller, linear ones elsewhere, against the fully nonlinear solution."""
    from fea_engine.contact_solvers import solve_contact_newton
    s = padtl(); P, q = s["P"], TEST_TL[1]; E, d, fr = P.mesh.elements, P.dofs, P.free; e = np.arange(len(E)); mid = P.mesh.nodes[E].mean(axis=1); K0 = P.et(e, np.zeros((len(E), 8))); u0, l0 = s["d"][q][:2]; asm = lambda ke, k: sp.csr_matrix((ke.ravel(), (np.repeat(d[k], 8, 1).ravel(), np.tile(d[k], (1, 8)).ravel())), (P.N, P.N))[fr][:, fr]; a = P.solve(*q); out = [[0, rel(a[0], u0), abs(a[1].sum() / l0.sum() - 1)]]
    for w, y in ((14, 18), (21, 12), (28, 6), (35, 0)):
        near = np.flatnonzero((np.abs(mid[:, 0] - q[0]) < w) & (mid[:, 1] > y)); far = np.setdiff1d(e, near); K = asm(K0[far], far); u = np.zeros(P.n)
        def res(u):
            z = P.lift(u); f = np.zeros(P.N); np.add.at(f, d[near], P.ef(near, z[d[near]])); return f[fr] + K @ u
        tan = lambda u: sp.csc_matrix(K + asm(P.et(near, P.lift(u)[d[near]]), near))
        for t in (0.34, 0.67, 1.0):
            r = solve_contact_newton(res, tan, P.B, P.c(q[0], q[1] * t), u, tol=1e-9); u = r.u; assert r.converged
        out.append([len(near) / len(E), rel(u, u0), abs(r.lam.sum() / l0.sum() - 1)])
    return out


def fig_zones():
    """Where the pad with large displacements is really nonlinear: deviation of the element forces from the linear ones, and the zone that would be kept."""
    from matplotlib.collections import PolyCollection
    s = padtl(); P, q = s["P"], TEST_TL[1]; u = P.lift(s["d"][q][0]); E = P.mesh.elements; e = np.arange(len(E)); ue = u[P.dofs]; K0 = P.et(e, 0 * ue); lin = np.einsum("eij,ej->ei", K0, ue); k = np.linalg.norm(P.ef(e, ue) - lin, axis=1) / np.linalg.norm(lin, axis=1); mid = P.mesh.nodes[E].mean(axis=1); Y = P.mesh.nodes + u.reshape(-1, 2); near = (np.abs(mid[:, 0] - q[0]) < 21) & (mid[:, 1] > 12); fig = plt.figure(figsize=(9.8, 5.2), layout="constrained"); g = fig.add_gridspec(2, 2, width_ratios=[1.25, 1]); ax = [fig.add_subplot(g[0, 0]), fig.add_subplot(g[1, 0])]; x = np.linspace(-20, 20, 200); a = ax[0]; pc = PolyCollection(Y[E], array=100 * k, cmap="turbo", norm=matplotlib.colors.LogNorm(1, 100), edgecolors="face", linewidths=0.2, rasterized=True); a.add_collection(pc); fig.colorbar(pc, ax=ax[0], orientation="vertical", shrink=0.9, label="%"); a.set_title("Element force against its linear value: deviation"); a = ax[1]; a.add_collection(PolyCollection(Y[E[near]], facecolors=pal.LOWER, edgecolors=pal.INK, linewidths=0.2)); n = np.intersect1d(E[near], E[~near]); a.add_collection(PolyCollection(Y[E[~near]], facecolors=pal.UPPER, edgecolors="face", alpha=0.18)); a.plot(*Y[n].T, "o", ms=4.5, color=pal.FRAME); a.set_title("A zone kept nonlinear (yellow) and its interface")
    for a in ax:
        a.fill_between(q[0] + x, 30 - q[1] + x ** 2 / 40, 40, color=pal.STEEL, lw=0); a.add_patch(plt.Rectangle((-3, -4), 126, 4, fc=pal.STEEL, ec=pal.INK)); a.set(xlim=(-4, 124), ylim=(-5, 40), aspect="equal"); a.axis("off")
    t = np.array(stored("zone", zone_errors)); a = fig.add_subplot(g[:, 1]); a.semilogy(100 * t[:, 0], 100 * t[:, 1], "o-", color=BLUE, label="displacement"); a.semilogy(100 * t[:, 0], 100 * t[:, 2], "s-", color=RED, label="total contact force"); a.set(xlabel="elements kept nonlinear (%)", ylabel="error (%)", title="Error of the split model", ylim=(1e-3, 300)); a.legend(loc="upper right"); num("croSplitU", pct(t[2, 1])); num("croSplitF", pct(t[2, 2])); num("croSplitShare", f"{100 * t[2, 0]:.0f}"); num("croSplitSmall", f"{100 * t[1, 0]:.0f}"); num("croSplitSmallF", pct(t[1, 2])); num("croSplitBig", f"{100 * t[3, 0]:.0f}"); num("croSplitBigU", pct(t[3, 1]))
    save(fig, "ch13b_zones.pdf"); out = k[~near]; num("croZoneEl", int(near.sum())); num("croZoneDof", count(2 * len(np.unique(E[near])))); num("croZoneIface", len(n)); num("croZoneMax", f"{100 * k.max():.0f}"); num("croZoneMean", f"{100 * np.median(k[near]):.0f}"); num("croZoneOut", f"{100 * np.median(out):.0f}"); f = lin[~near]; print("zone", near.sum(), len(n), "kappa max %.2f, in median %.3f, out median %.3f max %.3f" % (k.max(), np.median(k[near]), np.median(out), out.max()), "energy share", (np.einsum("ei,ei->e", lin, ue)[near].sum() / np.einsum("ei,ei->e", lin, ue).sum()))


def listing():
    """Run the listing of the chapter and store its output."""
    s = (BOOK / "chapters" / "ch13b.tex").read_text(encoding="utf-8"); i = s.index("label={lst:rc-try}"); i = s.index("\n", i) + 1; code = s[i:s.index("\\end{lstlisting}", i)]; r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True); assert r.returncode == 0, r.stderr; (TAB / "ch13b_try_output.txt").write_text(r.stdout); print(r.stdout)


def main():
    CACHE.mkdir(exist_ok=True)
    for part in (fig_two, fig_zones, exp_two, fig_signorini, exp_vectors, exp_beta, fig_cone, exp_width, exp_cost, exp_tl, exp_time, exp_greedy, listing):
        if len(sys.argv) < 2 or part.__name__ in sys.argv[1:]:
            t = time.time(); part(); print(part.__name__, "%.0f s" % (time.time() - t), flush=True)
    if len(sys.argv) > 1:
        print(NUM); return
    (TAB / "numbers_ch13b.tex").write_text("% generated by scripts/ch13b_assets.py -- do not edit\n" + "".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items())); print("wrote", len(NUM), "macros")


if __name__ == "__main__":
    main()
