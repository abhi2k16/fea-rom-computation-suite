# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch14_assets.py -- numbers, figures and tables of Chapter 20 (verification, file ch14 since version 3), version 4.

A bar by hand; ten planted faults against nine checks; a skin panel with a reinforced hole (ch14_plates.py): order, limit, sharp corner,
reduced model, bound, stored outputs, error budget.  Writes figures/ch14_*.pdf, tables/ch14_*_v4.tex and tables/numbers_ch14_v4.tex
(prefix cvt).  Opening figure and meshes: intro_pictures.py ch14.  Run from the repository root (about 10 minutes the first time, then cached):
    OMP_NUM_THREADS=1 PYTHONPATH=fea_engine/src:rom_engine/src python packages_book/book_v4/scripts/ch14_assets.py [exp_panel ...]
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import itertools
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as sl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / "scripts"))

import ch14_plates as cp
import palette as pal                                                           # sketches; plots keep the colours of ch17_assets
from ch17_assets import BLUE, CACHE, FIG, GOLD, GREY, RED, TAB                    # also sets the figure style
from fea_engine import convergence as cv
from fea_engine.recovery import stress
from rom_engine import StoredOutputs, energy_orthonormal, von_mises_plane_stress

NUM = {}
NQ, S_RANGE, L_RANGE, DESIGN = 64, (1.0, 4.0), (0.0, 1.0), (2.0, 0.5)            # mesh of the study; stiffness factor, load ratio; design case
NAMES = {"shear": "shear stiffness doubled", "plane strain": "plane strain for plane stress", "nu sign": "sign of Poisson's ratio", "weight": "weights $2\\,\\%$ too small", "jacobian": "Jacobian of the centre only", "one point": "one integration point", "body force": "body force $10\\,\\%$ too large", "edge load": "edge load wrong at corners", "mass": "mass halved", "rom load": "reduced load $10\\,\\%$ too small"}
CHECKS = ("zero", "patch_u", "patch_s", "tension", "mms", "three", "tip", "freq", "rom")


def num(k, v):
    NUM["cvt" + k] = str(v)


def pc(x, d=1):
    return f"{100 * x:.{d}f}\\,\\%"


def sci(x, d=0):
    m, e = f"{x:.{d}e}".split("e"); return f"${m}\\times10^{{{int(e)}}}$" if m != "1" or d else f"$10^{{{int(e)}}}$"


def count(n):
    return "{:,}".format(int(n)).replace(",", "\\,")


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", dpi=250); plt.close(fig)


def stored(name, run):
    f = CACHE / ("ch14_%s.json" % name)
    if not f.exists():
        f.write_text(json.dumps(run()))
    return json.loads(f.read_text())


_P = {}


def panel(n=NQ, quadratic=False):
    if (n, quadratic) not in _P:
        _P[n, quadratic] = cp.Panel(n, quadratic)
    return _P[n, quadratic]


# ----------------------------------------------------------------------------------------------------------- the bar
def bar(n, wrong=1.0):
    """Mean displacement of a bar fixed at x = 0 under a unit load per length, n elements with exact nodal loads times ``wrong``."""
    x = np.linspace(0, 1, n + 1); u = wrong * (x - x * x / 2); return x, u, float(np.trapezoid(u, x))


def exp_hand():
    v, w = [bar(n)[2] for n in (1, 2, 4)], [bar(n, 1.1)[2] for n in (1, 2, 4)]; p, q = cv.three_mesh_estimate([1, 0.5, 0.25], v); pw, qw = cv.three_mesh_estimate([1, 0.5, 0.25], w); assert np.allclose((p, q, pw), (2, 1 / 3, 2)); num("HandWrong", "%.4f" % qw); num("HandRight", "%.4f" % q); print(v, w, p, q, pw, qw)
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.8), layout="constrained"); a = ax[0]; z = np.linspace(0, 1, 201); a.plot(z, z - z * z / 2, color=GREY, lw=5, alpha=0.5, label="exact")
    for n, c, m in ((1, RED, "s"), (2, GOLD, "^"), (4, BLUE, "o")):
        x, u, _ = bar(n); a.plot(x, u, m + "-", color=c, ms=8, label="%d element%s" % (n, "s" * (n > 1)))
    a.set(xlabel="position along the bar", ylabel="displacement", title="Exact at the nodes, wrong between them"); a.legend(fontsize=11.5); a = ax[1]; h = np.array([1, 0.5, 0.25]); a.plot(h ** 2, v, "o", color=BLUE, ms=9, label="correct program"); a.plot(h ** 2, w, "s", color=RED, ms=9, label="load 10 % too large"); t = np.linspace(0, 1, 5); a.plot(t, 1 / 3 - t / 12, "--", color=BLUE, lw=1.5); a.plot(t, qw - 1.1 * t / 12, "--", color=RED, lw=1.5); a.plot([0, 0], [q, qw], "*", color="k", ms=14, zorder=5, label="limit from three meshes"); a.axhline(1 / 3, color=GREY, lw=1); a.text(0.97, 0.336, "exact", ha="right", fontsize=11.5, color="0.35"); a.set(xlabel="(element length)$^2$", ylabel="mean displacement", title="Both converge with order 2", xlim=(-0.04, 1.05), ylim=(0.235, 0.41)); a.legend(fontsize=11.5, loc="lower left"); save(fig, "ch14_hand.pdf")


# --------------------------------------------------------------------------------------------------- the planted faults
def run_faults():
    return {f or "none": cp.examine(f) for f in cp.FAULTS}


def seen(k, r, ok):
    """Would a careful user object?  Exact checks: above rounding; orders: off by more than 0.3; beam formulas: off by more than 3 %."""
    v = r[k]
    if k == "zero":
        return v != 3
    if k in ("patch_u", "patch_s", "tension", "rom"):
        return v > 1e-6
    if k == "mms":
        return abs(r["orders"][-1] - 2) > 0.3
    if k == "three":
        return abs(v - 2) > 0.3
    return abs(v) > 0.03


def exp_faults():
    o = stored("faults", run_faults); ok = o["none"]; assert not any(seen(k, ok, ok) for k in CHECKS); M = {f: {k: seen(k, o[f], ok) for k in CHECKS} for f in cp.FAULTS[1:]}; word = lambda f, k: {"zero": lambda r: "%d" % r["zero"], "patch_u": lambda r: pc(r["patch_u"]), "patch_s": lambda r: pc(r["patch_s"], 0 if r["patch_s"] > 0.01 else 1), "tension": lambda r: pc(r["tension"], 0 if r["tension"] > 0.01 else 1), "mms": lambda r: "%.1f" % (r["orders"][-1] + 0.0 if abs(r["orders"][-1]) > 0.05 else 0), "three": lambda r: "%.1f" % r["three"], "tip": lambda r: "$%+.0f\\,\\%%$" % (100 * r["tip"]), "freq": lambda r: "$%+.0f\\,\\%%$" % (100 * r["freq"]), "rom": lambda r: pc(r["rom"], 0)}[k](o[f])
    cell = lambda f, k: "\\cellcolor{%s}%s" % ("vfyes", word(f, k)) if M[f][k] else "\\textcolor{black!45}{--}"; rows = [" & ".join([NAMES[f]] + [cell(f, k) for k in CHECKS]) for f in cp.FAULTS[1:]]; rows.append("\\midrule\nfound, of ten & " + " & ".join("%d" % sum(M[f][k] for f in M) for k in CHECKS)); (TAB / "ch14_faults_v4.tex").write_text("\\begin{tabular}{@{}l" + "c" * 9 + "@{}}\n\\toprule\n & free mo- & \\multicolumn{2}{c}{patch test} & bar in & \\multicolumn{2}{c}{order} & \\multicolumn{2}{c}{beam formula} & reduced \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\nplanted fault & tions (3) & displ. & stress & tension & chosen & 3 meshes & deflec- & fre- & against \\\\\n & & & & & (2) & (2) & tion & quency & full \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n" % " \\\\\n".join(rows).replace("\\\\\n\\midrule", "\\\\\n\\midrule"))
    best = next(c for m in range(1, 10) for c in itertools.combinations(CHECKS, m) if all(any(M[f][k] for k in c) for f in M)); allbest = [c for c in itertools.combinations(CHECKS, len(best)) if all(any(M[f][k] for k in c) for f in M)]; print("smallest sets", allbest)
    assert allbest == [("tension", "mms", "freq", "rom")];                       # said in the text
    num("OkOrder", "%.2f" % ok["orders"][-1]); num("OkThree", "%.1f" % ok["three"]); num("OkTip", pc(abs(ok["tip"]))); num("OkFreq", pc(abs(ok["freq"]))); num("NuTip", pc(abs(o["nu sign"]["tip"]))); num("ShearTip", pc(abs(o["shear"]["tip"]))); num("ShearFreq", pc(abs(o["shear"]["freq"]), 2)); [num("Found" + n, sum(M[f][k] for f in M)) for n, k in (("Mms", "mms"), ("Three", "three"), ("Rom", "rom"), ("Patchu", "patch_u"), ("Patchs", "patch_s"), ("Tip", "tip"))]; num("OneOrders", ", ".join("%.1f" % v for v in o["one point"]["orders"])); num("OneRom", sci(o["one point"]["rom"])); num("EdgeThree", "%.1f" % o["edge load"]["three"])
    same = [f for f in M if abs(o[f]["three"] - ok["three"]) < 0.15]; num("SameThree", len(same)); print("same order", same); num("Yes", 1)
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.1), layout="constrained", width_ratios=[1, 1.1]); a = ax[0]; X, el = cp.grid(8, 0.2); u = cp.chosen(X); f = cp.chosen_force(X); from matplotlib.collections import PolyCollection
    Y = X + 0.12 * u; a.add_collection(PolyCollection(Y[el], array=np.linalg.norm(u[el].mean(axis=1), axis=1), cmap=matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#eef6fb", pal.UPPER]), edgecolors=pal.INK, linewidths=0.8)); a.quiver(*Y.T, *f.T, color=pal.LOAD, width=0.006, zorder=4); a.set(xlim=(-0.06, 1.12), ylim=(-0.06, 1.1), aspect="equal", title="Chosen displacement and its force"); a.axis("off"); a = ax[1]; h = 1 / np.array([8, 16, 32, 64])
    for k, c, m, t in (("none", BLUE, "o", "no fault"), ("weight", GREY, "x", "weights 2 % too small"), ("one point", GOLD, "^", "one integration point"), ("body force", RED, "s", "body force 10 % too large"), ("shear", "k", "d", "shear stiffness doubled")):
        a.loglog(h, o[k]["mms"], m + "-", color=c, ms=8 if k != "weight" else 11, lw=1.8, label=t)
    a.loglog(h, 0.35 * h ** 2, ":", color="k", lw=1.2); a.text(h[2] * 1.05, 0.13 * h[2] ** 2, "order 2", fontsize=11.5); a.set(xlabel="element size", ylabel="error of the displacement", title="Only a correct program reaches order 2", ylim=(4e-5, 90)); a.set_xticks(h, ["1/%d" % round(1 / v) for v in h]); a.minorticks_off(); a.legend(fontsize=11, loc="upper left"); save(fig, "ch14_chosen.pdf")


# ------------------------------------------------------------------------------------------------------------ the panel
def cut_traction(x, m):
    k = cp.kirsch(x); return np.c_[k[:, 0] * m[0] + k[:, 2] * m[1], k[:, 2] * m[0] + k[:, 1] * m[1]]


def run_mesh():
    """Peak stress factor at the hole on a sequence of meshes: piece of an infinite sheet (exact 3) and the design case."""
    out = []
    for quad, sizes in ((False, (4, 8, 16, 32, 64)), (True, (2, 4, 8, 16, 32))):
        for n in sizes:
            p = panel(n, quad); a = p.solve(1.0, p.traction(cut_traction)); b = p.solve(DESIGN[0], p.F[0] + DESIGN[1] * p.F[1]); c = p.solve(1.0, p.F[0]); out.append(dict(quad=quad, n=n, dofs=p.n, sheet=float((p.top @ a)[0]), design=float((p.top @ b)[0]), plain=float((p.top @ c)[0])))
    return out


def run_corner():
    return [cp.square_cutout(n)[:3] for n in (4, 8, 16, 32, 64)]


def run_rom():
    p = panel(); K0, K1 = p.K0, p.K1; lu0 = sl.splu(K0); t = time.perf_counter(); S = []
    for s in np.linspace(*S_RANGE, 6):
        lu = sl.splu(p.K(s)); S += [lu.solve(f) for f in p.F]
    t_snap = time.perf_counter() - t; S = np.array(S).T; t = time.perf_counter(); w, Q = np.linalg.eigh(S.T @ (K0 @ S)); o = np.argsort(-w); V = energy_orthonormal(S @ Q[:, o], K0, tol=1e-13); r = V.shape[1]; k1 = V.T @ (K1 @ V); f = V.T @ p.F.T
    Y = np.column_stack([p.F.T, K0 @ V, K1 @ V]); Q = energy_orthonormal(np.linalg.qr(lu0.solve(Y))[0], K0, tol=1e-13); C = Q.T @ Y                    # residual's parts in K-orthonormal coordinates
    g = p.top[0]; G = float(np.sqrt(g @ lu0.solve(g))); t_basis = time.perf_counter() - t; rng = np.random.default_rng(3); mu = np.c_[rng.uniform(*S_RANGE, 40), rng.uniform(*L_RANGE, 40)]; res = {}; U = []
    for s, l in mu:
        U.append(p.solve(s, p.F[0] + l * p.F[1]))
    for m in range(1, min(r, 12) + 1):
        e = []
        for (s, l), u in zip(mu, U):
            q = np.linalg.solve(np.eye(m) + (s - 1) * k1[:m, :m], f[:m] @ [1, l]); d = u - V[:, :m] @ q; c = np.zeros(2 + 2 * r); c[:2] = 1, l; c[2:2 + m] = -q; c[2 + r:2 + r + m] = -(s - 1) * q; b = np.linalg.norm(C @ c); x = np.sqrt(d @ (K0 @ d)); e.append([x / np.sqrt(u @ (K0 @ u)), b / x, abs(g @ d) / abs(g @ u), G * b / abs(g @ u)])
        e = np.array(e); res[m] = dict(energy=e[:, 0].max(), eff=[e[:, 1].min(), float(np.median(e[:, 1])), e[:, 1].max()], peak=e[:, 2].max(), sbound=float(np.median(e[:, 3] / e[:, 2]))); print(m, res[m], flush=True)
    np.savez(CACHE / "ch14_rom.npz", V=V, k1=k1, f=f); m = 4
    # a load that was not trained
    fn = p.traction(lambda x, n: np.outer(1 - (x[:, 1] / cp.W) ** 2, [1.0, 0.0]) * (n[0] > 0.5)); new = {}; edge = p.at(0.0, cp.W)[0]; size = lambda x: np.sqrt(x @ (K0 @ x))
    for name, B in (("old", V), ("added", np.column_stack([V, energy_orthonormal(np.array([p.solve(s, fn) for s in (1.0, 2.0, 4.0)]).T, K0, against=V)]))):
        kk, ff = B.T @ (K1 @ B), B.T @ fn; e = []
        for s in mu[:, 0]:
            u = p.solve(s, fn); v = B @ np.linalg.solve(np.eye(B.shape[1]) + (s - 1) * kk, ff); d = u - v; res_ = fn - p.K(s) @ v; e.append([size(d) / size(u), abs(g @ d) / abs(g @ u), abs(edge @ d) / abs(edge @ u), np.sqrt(res_ @ lu0.solve(res_)) / size(u)])
        new[name] = np.max(e, axis=0).tolist() + [B.shape[1]]
    z = p.solve(2.0, g); new["influence"] = size(z - V @ (V.T @ (K0 @ z))) / size(z)
    return dict(n=p.n, r=r, sizes=res, new=new, t_snap=t_snap, t_basis=t_basis)


def run_ring():
    """The load that was not trained: error of the strain energy of the ring with all shapes, and error of the stress at the hole with six shapes."""
    p = panel(); V = np.load(CACHE / "ch14_rom.npz")["V"]; g = p.top[0]; f = p.traction(lambda x, n: np.outer(1 - (x[:, 1] / cp.W) ** 2, [1.0, 0.0]) * (n[0] > 0.5)); out = dict(ring=0.0, six=0.0)
    for s in np.linspace(*S_RANGE, 7):
        u = p.solve(s, f); d = [u - B @ np.linalg.solve(B.T @ (p.K(s) @ B), B.T @ f) for B in (V, V[:, :6])]; e = lambda x: float(np.sqrt(x @ (p.K1 @ x))); out["ring"] = max(out["ring"], e(d[0]) / e(u)); out["six"] = max(out["six"], float(abs(g @ d[1]) / abs(g @ u)))
    return out


def exp_ring():
    o = stored("ring", run_ring); num("NewRing", sci(o["ring"])); num("NewSix", pc(o["six"])); print(o)


def run_cost(m=6):
    """One query: displacement, stress of the skin at all nodes, reaction at the plane of symmetry; medians."""
    p = panel(); d = np.load(CACHE / "ch14_rom.npz"); V, k1, f = d["V"][:, :m], d["k1"][:m, :m], d["f"][:m]; s, l = DESIGN; field = lambda u: np.asarray(stress(p.fe, p.full(u), D=cp.DMAT)).reshape(-1, 3); left = 2 * np.flatnonzero(p.mesh.nodes[:, 0] < 1e-7); Ka, Kr = (K[left] for K in p.K_all); one = lambda A: (lambda u: np.array([(A @ p.full(u)).sum()]))
    t = time.perf_counter(); sig = StoredOutputs(V, [field]); rea = StoredOutputs(V, [one(Ka), one(Kr)], lambda mu: (1.0, mu[0] - 1)); off = time.perf_counter() - t
    def med(fn, n):
        a = []
        for _ in range(n):
            t = time.perf_counter(); fn(); a.append(time.perf_counter() - t)
        return float(np.median(a))
    small = lambda: np.linalg.solve(np.eye(m) + (s - 1) * k1, f @ [1, l]); load = p.F[0] + l * p.F[1]
    def full():
        u = p.solve(s, load); return von_mises_plane_stress(field(u)).max(), one(Ka)(u)[0] + (s - 1) * one(Kr)(u)[0]
    def slow():
        u = V @ small(); return von_mises_plane_stress(field(u)).max(), one(Ka)(u)[0] + (s - 1) * one(Kr)(u)[0]
    def fast():
        q = small(); return von_mises_plane_stress(sig((s, l), q)).max(), rea((s, l), q)[0]
    small_mesh = panel(8, True); a, b, c = full(), slow(), fast(); return dict(t_eight=med(lambda: small_mesh.solve(s, small_mesh.F[0] + l * small_mesh.F[1]), 30), m=m, full=a, slow=b, fast=c, t_full=med(full, 9), t_slow=med(slow, 9), t_fast=med(fast, 200), t_small=med(small, 1000), t_solve=med(lambda: p.solve(s, load), 9), off=off, applied=cp.W)


def run_input(m=6):
    """Peak stress factor for uncertain ring stiffness, load ratio and load."""
    p = panel(); d = np.load(CACHE / "ch14_rom.npz"); V, k1, f = d["V"][:, :m], d["k1"][:m, :m], d["f"][:m]; g = p.top[0] @ V; r = np.random.default_rng(0); N = 20000; go = lambda s, l, t: np.array([w * (g @ np.linalg.solve(np.eye(m) + (a - 1) * k1, f @ [1, b])) for a, b, w in zip(s, l, t)]); s, l, t = r.normal(DESIGN[0], 0.05 * DESIGN[0], N), r.normal(DESIGN[1], 0.05, N), r.normal(1, 0.03, N); o = np.ones(N); t0 = time.perf_counter(); z = go(s, l, t); dt = time.perf_counter() - t0; mean = float(go([DESIGN[0]], [DESIGN[1]], [1])[0])
    return dict(nominal=mean, all=float(z.std()), s=float(go(s, DESIGN[1] * o, o).std()), l=float(go(DESIGN[0] * o, l, o).std()), t=float(go(DESIGN[0] * o, DESIGN[1] * o, t).std()), hi=float(np.quantile(z, 0.95)), time=dt, N=N)


def run_opening():
    """The sheet of known answer with the small program, without and with the shear fault: peak stress factor on five meshes, and the fields."""
    out = {}
    for f in ("", "shear"):
        out[f or "none"] = []
        for n in (4, 8, 16, 32, 64):
            p = panel(n); X, el = p.mesh.nodes, p.mesh.elements; K = cp.system(X, el, f)[0][p.free][:, p.free].tocsc(); u = p.full(sl.spsolve(K, p.traction(cut_traction))); D = cp.elastic(cp.NU); D[2, 2] *= 2 if f else 1; out[f or "none"].append(float((p.top[0] @ u[p.free]) / cp.EMOD))
            if n == 16:
                np.savez(CACHE / ("ch14_field_%s.npz" % (f or "none")), s=np.asarray(stress(p.fe, u, D=D)).reshape(-1, 3))
    return out


def exp_opening():
    o = stored("opening", run_opening); lim = [cv.richardson(1 / 32, o[k][-2], 1 / 64, o[k][-1], 1) for k in ("none", "shear")]; print(o, lim); num("OpenRight", "%.2f" % lim[0]); num("OpenWrong", "%.2f" % lim[1]); num("OpenTheory", "%.2f" % (1 + np.sqrt(2 * (1 - cp.NU) + 1 + cp.NU))); num("OpenLow", pc(1 - lim[1] / 3, 0))


def exp_panel():
    o = stored("mesh", run_mesh); Q4, Q8 = [q for q in o if not q["quad"]], [q for q in o if q["quad"]]; est = {}
    for name, L in (("Four", Q4), ("Eight", Q8)):
        for key, K in (("sheet", "Sheet"), ("design", "Design")):
            p, lim = cv.three_mesh_estimate([1 / q["n"] for q in L[-3:]], [q[key] for q in L[-3:]]); est[name, key] = p, lim; num(K + name + "P", "%.2f" % p); num(K + name + "Lim", "%.3f" % lim)
        num("Sheet" + name + "One" if name == "Four" else "Sheet" + name + "Two", "%.3f" % cv.richardson(1 / L[-2]["n"], L[-2]["sheet"], 1 / L[-1]["n"], L[-1]["sheet"], 1 if name == "Four" else 2))
    ref = cv.richardson(1 / Q8[-2]["n"], Q8[-2]["design"], 1 / Q8[-1]["n"], Q8[-1]["design"], 2); num("Ref", "%.3f" % ref); print(est, ref); rows = []
    for a, b in zip(Q4, Q8):
        rows.append(" & ".join([count(a["dofs"]), "%.3f" % a["sheet"], pc(abs(a["sheet"] / 3 - 1), 2), "%.3f" % a["design"], count(b["dofs"]), "%.3f" % b["sheet"], pc(abs(b["sheet"] / 3 - 1), 2), "%.3f" % b["design"]]))
    (TAB / "ch14_mesh_v4.tex").write_text("\\begin{tabular}{@{}rrrrrrrr@{}}\n\\toprule\n\\multicolumn{4}{c}{4-node elements} & \\multicolumn{4}{c}{8-node elements} \\\\\n\\cmidrule(r){1-4}\\cmidrule(l){5-8}\nunknowns & large sheet & error & panel & unknowns & large sheet & error & panel \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n" % " \\\\\n".join(rows)); mesh = abs(Q4[-1]["design"] / ref - 1); num("MeshErr", pc(mesh, 2)); num("MeshSheet", pc(abs(Q4[-1]["sheet"] / 3 - 1), 2)); num("Plain", "%.2f" % Q8[-1]["plain"]); num("Dofs", count(Q4[-1]["dofs"])); num("DofsEight", count(Q8[2]["dofs"])); num("EightErr", pc(abs(Q8[2]["design"] / ref - 1), 2)); num("Design", "%.3f" % Q4[-1]["design"])
    c = np.array(stored("corner", run_corner)); d = np.diff(c[:, 1]); num("CornerLo", "%.1f" % c[0, 1]); num("CornerHi", "%.1f" % c[-1, 1]); num("CornerStep", "%.2f" % (d[-1] / d[-2])); num("CornerTheory", "%.2f" % 2 ** 0.4555); num("CornerEnd", pc(abs(c[-1, 2] / c[-2, 2] - 1), 2)); print("corner", c, d[1:] / d[:-1])
    R = stored("rom", run_rom); s = {int(k): v for k, v in R["sizes"].items()}; print(R["new"], R["r"]); m = 6; num("RomN", m); num("RomErr", pc(s[m]["peak"], 3)); num("RomEn", sci(s[m]["energy"])); num("EffLo", "%.2f" % min(v["eff"][0] for v in s.values() if v["energy"] > 1e-9)); num("EffHi", "%.1f" % max(v["eff"][2] for k, v in s.items() if v["energy"] > 1e-9)); num("SBound", "%.0f" % s[m]["sbound"]); [num("New" + a + b, sci(v) if v < 1e-3 else pc(v, 0)) for a, k in (("Old", "old"), ("Add", "added")) for b, v in zip(("En", "Peak", "Edge", "Bound"), R["new"][k])]; num("NewInf", pc(R["new"]["influence"], 0)); num("Snaps", 12)
    k = stored("cost", run_cost); print(k); num("Tfull", "%.0f" % (1e3 * k["t_full"])); num("Tsolve", "%.0f" % (1e3 * k["t_solve"])); num("Teight", "%.0f" % (1e3 * k["t_eight"])); num("Tslow", "%.0f" % (1e3 * k["t_slow"])); num("Tfast", "%.2f" % (1e3 * k["t_fast"])); num("Tsmall", "%.3f" % (1e3 * k["t_small"])); num("GainSmall", count(float("%.1g" % (k["t_solve"] / k["t_small"])))); num("GainSlow", "%.1f" % (k["t_full"] / k["t_slow"])); num("GainFast", count(float("%.2g" % (k["t_full"] / k["t_fast"])))); num("Off", "%.1f" % (R["t_snap"] + R["t_basis"] + k["off"])); num("OffOut", "%.1f" % k["off"]); num("Pay", "%.0f" % np.ceil((R["t_snap"] + R["t_basis"] + k["off"]) / (k["t_full"] - k["t_fast"]))); num("SameVm", sci(abs(k["fast"][0] / k["slow"][0] - 1))); num("Reaction", "%.4f" % abs(k["fast"][1])); num("Applied", "%.0f" % k["applied"]); num("ReacErr", sci(abs(abs(k["fast"][1]) / k["applied"] - 1)))
    i = stored("input", run_input); print(i); rel = {q: i[q] / i["nominal"] for q in ("all", "s", "l", "t")}; num("InAll", pc(rel["all"], 1)); num("InS", pc(rel["s"], 1)); num("InL", pc(rel["l"], 1)); num("InT", pc(rel["t"], 1)); num("InN", count(i["N"])); num("InTime", "%.1f" % i["time"]); num("InHours", "%.1f" % (i["N"] * k["t_solve"] / 3600)); num("InHi", "%.2f" % i["hi"]); num("InSum", pc(np.sqrt(rel["s"] ** 2 + rel["l"] ** 2 + rel["t"] ** 2), 1)); tot = np.sqrt(rel["all"] ** 2 + mesh ** 2); num("Tot", pc(tot, 1)); num("MeshBasis", "%.0f" % float("%.1g" % (mesh / s[m]["peak"]))); num("InRoot", "\\sqrt{%s}" % "+".join("%.1f^2" % (100 * rel[z]) for z in ("s", "t", "l"))); num("RefShort", "%.2f" % ref); num("TotNoMesh", pc(rel["all"], 1))
    # figures
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.0), layout="constrained"); a = ax[0]
    for L, c_, m_, t in ((Q4, BLUE, "o", "4 nodes"), (Q8, RED, "s", "8 nodes")):
        a.loglog([q["dofs"] for q in L], [abs(q["sheet"] / 3 - 1) for q in L], m_ + "-", color=c_, ms=8, lw=2, label=t)
    a.set(xlabel="unknowns", ylabel="error of the peak stress", title="Round hole, known answer", ylim=(1e-4, 4e-2)); a.legend(title="elements with"); a = ax[1]; h = c[:, 0]; a.semilogx(12 / h, c[:, 1], "s-", color=RED, ms=8, lw=2, label="square cut-out, sharp corner"); a.semilogx([q["n"] for q in Q4], [q["plain"] for q in Q4], "o-", color=BLUE, ms=8, lw=2, label="round hole"); a.set(xlabel="elements over the half width of the opening", ylabel="peak stress / applied stress", title="With a limit and without one", ylim=(1.5, 6.6)); a.set_xticks([4, 8, 16, 32, 64], ["4", "8", "16", "32", "64"]); a.minorticks_off(); a.legend(loc="upper left"); save(fig, "ch14_mesh.pdf")
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.0), layout="constrained", width_ratios=[1.15, 1]); a = ax[0]; q = sorted(s)[:10]; a.semilogy(q, [100 * s[j]["peak"] for j in q], "o-", color=BLUE, ms=8, lw=2, label="reduced model"); a.axhline(100 * mesh, color=GOLD, lw=2.5, label="mesh, 4 nodes"); a.axhline(100 * rel["all"], color=RED, lw=2.5, label="input data"); a.axvspan(0.5, 10.5, ymin=0, ymax=0, color="w"); a.set(xlabel="size of the reduced model", ylabel="error of the peak stress (%)", title="When is the basis large enough?", xticks=q); a.legend(loc="lower left"); a = ax[1]; v = [("load ratio", rel["l"], RED), ("load", rel["t"], RED), ("ring stiffness", rel["s"], RED), ("mesh", mesh, GOLD), ("basis, %d" % m, s[m]["peak"], BLUE)]; a.barh(range(5), [100 * z[1] for z in v], color=[z[2] for z in v], edgecolor="k", lw=0.6); a.set_yticks(range(5), [z[0] for z in v]); a.invert_yaxis(); [a.text(100 * z[1] + 0.05, j, "%.1f %%" % (100 * z[1]) if z[1] > 5e-3 else "%.2f %%" % (100 * z[1]) if z[1] > 5e-5 else "below 0.01 %", va="center", fontsize=11.5) for j, z in enumerate(v)]; a.set(xlabel="error or standard deviation (%)", title="Error budget of the peak stress", xlim=(0, 1.35 * 100 * max(z[1] for z in v))); a.grid(axis="y", visible=False); save(fig, "ch14_budget.pdf")
    print({q: v for q, v in NUM.items()})


def listing():
    tex = BOOK / "chapters" / "ch14.tex"
    if not tex.exists():
        return
    body = re.search(r"\\begin\{lstlisting\}\[caption=.*?label=\{lst:vf-try\}\]\n(.*?)\\end\{lstlisting\}", tex.read_text(encoding="utf-8"), re.S).group(1); r = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True); assert r.returncode == 0, r.stderr; (TAB / "ch14_try_output_v4.txt").write_text(r.stdout); print(r.stdout)


def main():
    todo = sys.argv[1:] or ["exp_hand", "exp_opening", "exp_faults", "exp_panel", "exp_ring", "listing"]
    for f in todo:
        globals()[f](); print(f, flush=True)
    if not sys.argv[1:]:
        (TAB / "numbers_ch14_v4.tex").write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items()))


if __name__ == "__main__":
    main()
