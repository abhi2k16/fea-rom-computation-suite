# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch02_assets.py -- numbers, figures and tables of Chapter 2 (meshes), version 4.

A bar by hand; skin around a fuselage window (ch02_window.py): grading, curved edges, refinement by an error estimate with new nodes on the
chords and on the arc; a clockwise element, a seam that does not match, distorted elements, a sheared strip, Cook's membrane.  Writes
figures/ch02_*.pdf, tables/ch02_*_v4.tex and tables/numbers_ch02_v4.tex (prefix cmw).  Opening figure and meshes: intro_pictures.py ch02.
Run from the repository root (about 3 minutes the first time, then cached):
    OMP_NUM_THREADS=2 PYTHONPATH=fea_engine/src:rom_engine/src python packages_book/book_v4/scripts/ch02_assets.py [exp_window ...]
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
import pickle
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as sl
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / "scripts"))

import ch02_window as cw
import ch14_plates as cp
import palette as pal                                                           # sketches; plots keep the colours of ch17_assets
from ch17_assets import BLUE, CACHE, FIG, GOLD, GREY, RED, TAB                    # also sets the figure style
from fea_engine import D_plane_stress, FESystem, Material, Quad4PlaneStress, Quad8PlaneStress
from fea_engine import convergence as cv
from fea_engine.grading import growth_ratio_of_partition, partition_from_density
from fea_engine.mesh import Mesh, rectangle_mesh, weld_meshes
from fea_engine.mesh_optimization import element_quality, make_quality_criterion, optimize_mesh, split_quads_to_tri3, swap_edges
from fea_engine.recovery import stress

NUM = {}
QUALITY = matplotlib.colors.LinearSegmentedColormap.from_list("q", [pal.RED, pal.CRACK, "#fff06b", "#a5e874", pal.PLATE])


def num(k, v):
    NUM["cmw" + k] = str(v)


def pc(x, d=1):
    return f"{100 * x:.{d}f}\\,\\%"


def sci(x, d=0):
    m, e = f"{x:.{d}e}".split("e"); return f"${m}\\times10^{{{int(e)}}}$" if m != "1" or d else f"$10^{{{int(e)}}}$"


def count(n):
    return "{:,}".format(int(n)).replace(",", "\\,")


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", dpi=250); plt.close(fig)


def table(name, cols, head, rows):
    (TAB / name).write_text("\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n" % (cols, head, " \\\\\n".join(" & ".join(r) for r in rows)))


def stored(name, run):
    f = CACHE / ("ch02_%s.json" % name)
    if not f.exists():
        f.write_text(json.dumps(run()))
    return json.loads(f.read_text())


def solve(system, F, fixed):
    K = system.K.tocsr(); f = np.setdiff1d(np.arange(len(F)), fixed); u = np.zeros(len(F)); u[f] = sl.spsolve(K[f][:, f].tocsc(), F[f]); return u


# ------------------------------------------------------------------------------------------------------------- by hand
def bar_error(c):
    """Squared energy error of two linear elements [0, c], [c, 1] for a bar with u'' = -x."""
    e = lambda p, q: ((p + q) / 2) ** 2 * (q - p) ** 3 / 12 + (q - p) ** 5 / 720; return np.array([e(0, c), e(c, 1)])


def exp_hand():
    o = minimize_scalar(lambda c: bar_error(c).sum(), bounds=(0.3, 0.9), method="bounded", options=dict(xatol=1e-10)).x; r = partition_from_density(lambda x: np.maximum(x, 1e-9) ** (2 / 3), 0, 1, 2)[1]; assert abs(r - 0.5 ** 0.6) < 1e-3; h, b, q = (bar_error(c) for c in (0.5, o, r)); num("HandBest", "%.2f" % o); num("HandRule", "%.2f" % r); num("HandGain", "%.0f" % (100 * (1 - np.sqrt(b.sum() / h.sum())))); num("HandLeft", "%.1f" % (h[1] / h[0])); num("HandShare", "%.0f" % (100 * b[0] / b.sum())); num("HandRuleLoss", "%.1f" % (100 * (np.sqrt(q.sum() / b.sum()) - 1))); print(o, r, h, b, q)
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.9), layout="constrained"); a = ax[0]; c = np.linspace(0.2, 0.95, 200); e = np.array([bar_error(v) for v in c]); a.plot(c, 1e3 * e[:, 0], color=GOLD, lw=2, label="left element"); a.plot(c, 1e3 * e[:, 1], color=RED, lw=2, label="right element"); a.plot(c, 1e3 * e.sum(1), color=BLUE, lw=2.6, label="sum"); a.plot([o], [1e3 * b.sum()], "o", color=BLUE, ms=10); a.annotate("best", (o, 1e3 * b.sum()), (o - 0.03, 9), arrowprops=dict(arrowstyle="->"), fontsize=12); a.axvline(0.5, color=GREY, lw=1, ls="--"); a.text(0.49, 19, "middle", ha="right", fontsize=11.5); a.set(xlabel="position of the middle node", ylabel="error squared $\\times10^3$", title="Where should the node be?", ylim=(0, 26)); a.legend(loc="upper right"); a = ax[1]; x = np.linspace(0, 1, 2); a.plot([0, 1], [1, 0], color="k", lw=2.4, label="exact"); n = 4; g = np.linspace(0, 1, n + 1); m = 1 - (g[1:] + g[:-1]) / 2
    for i in range(n):
        a.plot(g[i:i + 2], [m[i]] * 2, color=RED, lw=3, label="elements" if i == 0 else None); s = [m[0] if i == 0 else 1 - g[i], m[-1] if i == n - 1 else 1 - g[i + 1]]; a.plot(g[i:i + 2], s, "--", color=BLUE, lw=2.4, marker="o", ms=6, label="smoothed" if i == 0 else None); a.fill_between(g[i:i + 2], [m[i]] * 2, s, color=BLUE, alpha=0.18, lw=0)
    a.set(xlabel="position along the bar", ylabel="stress", title="Jumps show the error"); a.legend(loc="lower left"); save(fig, "ch02_hand.pdf")


# --------------------------------------------------------------------------------------------------------------- window
def run_reference():
    out = []
    for n in (6, 12, 24, 48):
        m = cw.quads(n, 2 * n, ("power", 2.0), True); p, w, at, _ = cw.solve_quads(m, True); out.append([p, w, m.nodes.size, *at])
    return out


def reference():
    r = stored("reference", run_reference); return r[-1][0], r[-1][1]


def true_error(work):
    return float(np.sqrt(max(reference()[1] - work, 0) / reference()[1]))


def refined():
    f = CACHE / "ch02_refined.pkl"
    if not f.exists():
        f.write_bytes(pickle.dumps({k: cw.refine(cw.triangles(3, 6), 18, k == "arc", 16000) for k in ("chord", "arc")}))
    return pickle.loads(f.read_bytes())


def run_families():
    out = {}
    for name, p in (("uniform", 1.0), ("graded", 2.0)):
        out[name] = []
        for n in (3, 6, 12, 24, 48):
            m = cw.triangles(n, 2 * n, ("power", p)); s, w, _ = cw.solve_triangles(m); out[name].append([m.nodes.size, float(cw.mises(s).max()), true_error(w), cw.estimate(m, s)[0]])
    return out


LAWS = (("uniform", ("power", 1.0)), ("power, first ratio 1.2", ("power", float(np.log2(2.2)))), ("power, $p=2$", ("power", 2.0)), ("power, $p=3$", ("power", 3.0)), ("constant ratio 1.1", ("geo", 1.1)), ("constant ratio 1.2", ("geo", 1.2)), ("constant ratio 1.3", ("geo", 1.3)))


def run_grading():
    return [[[(lambda q: [q[0] / reference()[0] - 1, true_error(q[1])])(cw.solve_quads(cw.quads(n, 2 * n, law))) for n in (6, 12, 24)]] for _, law in LAWS]


def run_curved():
    return [[n, *[cw.solve_quads(cw.quads(n, 2 * n, ("power", 2.0), True, st), True)[0] / reference()[0] - 1 for st in (False, True)]] for n in (6, 12, 24)]


def exp_window():
    P, W_ = reference(); r = stored("reference", run_reference); num("Ref", "%.2f" % P); num("RefDofs", count(r[-1][2])); num("RefStep", pc(abs(r[-1][0] / r[-2][0] - 1), 2)); nominal = 8.25 * 61.5 / 0.036; num("Nominal", count(round(nominal, -2))); num("MeasLo", "%.1f" % (43500 / nominal)); num("MeasHi", "%.1f" % (47700 / nominal)); print(r, nominal)
    f, g = stored("families", run_families), refined(); T = {k: [[o["dofs"], o["peak"], true_error(o["work"]), o["eta"]] for o in v] for k, v in g.items()}; [print(k, np.round(v, 3).tolist()) for k, v in T.items()]; print(f)
    pick = lambda L, d: min(L, key=lambda q: abs(np.log(q[0] / d))); row = lambda t, q: [t, count(q[0]), "$%+.1f\\,\\%%$" % (100 * (q[1] / P - 1)), pc(q[2]), pc(q[3])]; rows = [row("uniform", f["uniform"][3]), row("uniform", f["uniform"][4]), row("graded", f["graded"][2]), row("graded", f["graded"][3]), row("refined, nodes on the arc", pick(T["arc"], 2300)), row("refined, nodes on the arc", T["arc"][-1]), row("refined, nodes on the chords", pick(T["chord"], 750)), row("refined, nodes on the chords", T["chord"][-1])]; rows[1][-1] += " \\\\[2pt]%"; rows[3][-1] += " \\\\[2pt]%"; rows[5][-1] += " \\\\[2pt]%"
    body = ""
    for i, q in enumerate(rows):
        body += " & ".join(x.replace(" \\\\[2pt]%", "") for x in q) + (" \\\\\\addlinespace\n" if i in (1, 3, 5) else " \\\\\n")
    (TAB / "ch02_window_v4.tex").write_text("\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\nmesh of triangles & unknowns & peak stress & true error & estimate \\\\\n\\midrule\n%s\\bottomrule\n\\end{tabular}\n" % body)
    G0 = f["graded"]; c, a = T["chord"][-1], T["arc"][-1]; num("ChPeak", pc(c[1] / P - 1, 0)); num("ChTimes", "%.1f" % (c[1])); num("ChTrue", pc(c[2])); num("ChEst", pc(c[3])); num("ArPeak", pc(abs(a[1] / P - 1))); num("ArTrue", pc(a[2])); num("ArEst", pc(a[3])); num("ChDofs", count(c[0])); num("ArDofs", count(a[0])); best = min(T["chord"], key=lambda q: abs(q[1] / P - 1)); num("LuckyDofs", count(best[0])); num("LuckyErr", pc(abs(best[1] / P - 1))); num("GrSix", pc(G0[2][2])); num("GrDofs", count(G0[2][0])); num("Uni", pc(f["uniform"][3][2])); num("UniDofs", count(f["uniform"][3][0])); u = f["uniform"][3]; A = np.array(T["arc"]); G = np.array(f["graded"]); need = lambda L: float(np.exp(np.interp(-np.log(u[2]), -np.log(L[:, 2]), np.log(L[:, 0])))); num("NeedArc", count(round(need(A), -2))); num("NeedGraded", count(round(need(G), -2))); num("ArcSpread", pc(np.abs(A[A[:, 0] > 1500][:, 1] / P - 1).max()))
    q = stored("grading", run_grading); n = (6, 12, 24); mesh = lambda law, k: cw.graded_partition(0, 1, k, law[1]) if law[0] == "power" else cw.geometric_partition(0, 1, k, law[1]); rows = [[t] + ["%.1f" % growth_ratio_of_partition(mesh(law, 24))] + [pc(q[i][0][j][1]) for j in range(3)] + ["$%+.1f\\,\\%%$" % (100 * q[i][0][j][0]) for j in range(3)] for i, (t, law) in enumerate(LAWS)]
    for j in range(3):
        k = min(range(len(LAWS)), key=lambda i: q[i][0][j][1]); rows[k][2 + j] = "\\textbf{%s}" % rows[k][2 + j]
    (TAB / "ch02_grading_v4.tex").write_text("\\begin{tabular}{@{}lcrrrrrr@{}}\n\\toprule\n & largest ratio & \\multicolumn{3}{c}{error in the energy norm} & \\multicolumn{3}{c}{error of the peak stress} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(l){6-8}\nsizes from the window outwards & of neighbours & 72 & 288 & 1152 & 72 & 288 & 1152 \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n" % " \\\\\n".join(" & ".join(x) for x in rows))
    k = stored("curved", run_curved); print(k); num("CurveOn", pc(abs(k[1][1]), 1)); num("CurveOff", pc(abs(k[1][2]), 1)); assert abs(k[2][1]) < 1e-4; num("CurveOffFine", pc(abs(k[2][2]), 1))
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.0), layout="constrained"); a = ax[0]; C = np.array(T["chord"])
    for L, col, m, t in ((np.array(f["uniform"]), GREY, "s-", "uniform"), (G, GOLD, "^-", "graded"), (A, BLUE, "o-", "refined, on the arc"), (C, RED, "d-", "refined, on the chords")):
        a.loglog(L[:, 0], 100 * L[:, 2], m, color=col, lw=2, ms=6, label=t)
    a.set(xlabel="unknowns", ylabel="true error (%)", title="What the error is", ylim=(0.6, 40)); a.legend(loc="lower left", fontsize=11); a = ax[1]; a.loglog(A[:, 0], 100 * A[:, 2], color=BLUE, lw=2.4, label="on the arc: true"); a.loglog(A[:, 0], 100 * A[:, 3], "--", color=BLUE, lw=2, label="estimate"); a.loglog(C[:, 0], 100 * C[:, 2], color=RED, lw=2.4, label="on the chords: true"); a.loglog(C[:, 0], 100 * C[:, 3], "--", color=RED, lw=2, label="estimate"); a.set(xlabel="unknowns", ylabel="error (%)", title="What the estimate says", ylim=(0.6, 40)); a.legend(loc="lower left", fontsize=11)
    for a in ax:
        a.set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"]); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    save(fig, "ch02_errors.pdf")


# ------------------------------------------------------------------------------------------------------ what goes wrong
UNIT = np.asarray(D_plane_stress(Material(E=1.0, nu=0.3, rho=1.0)))


def tension(m, n):
    """Block or strip fixed at the left, unit tension at the right end with n elements: mean extension, element stresses, displacements."""
    X = m.nodes; s = FESystem(m, Quad4PlaneStress(), sparse=True); s.assemble_stiffness(UNIT); F = np.zeros(X.size); L = X[:, 0].max(); q = np.flatnonzero(X[:, 0] > L - 1e-9); w = np.full(len(q), 1 / n); w[(X[q, 1] < 1e-9) | (X[q, 1] > 1 - 1e-9)] /= 2; F[2 * q] = w; l = np.flatnonzero(X[:, 0] < 1e-9); u = solve(s, F, np.r_[2 * l, 2 * l[np.argmin(X[l, 1])] + 1]); return float(u[2 * q].mean()), np.asarray(stress(s, u, UNIT, at="elements")).reshape(-1, 3), u


def seam(a, b):
    return weld_meshes(rectangle_mesh(1.0, 1.0, a, a), rectangle_mesh(1.0, 1.0, b, b, x0=1.0))


def exp_defects():
    rows = []
    for a, b in ((4, 4), (4, 8), (4, 6), (16, 24), (16, 17)):
        m = seam(a, b); e, s, _ = tension(m, b); on = m.compute_boundary_mask() & (np.abs(m.nodes[:, 0] - 1) < 1e-9); inner = on & (m.nodes[:, 1] > 1e-9) & (m.nodes[:, 1] < 1 - 1e-9); joined = sum(1 for y in np.arange(a + 1) / a if np.isclose(np.arange(b + 1) / b, y).any()); area = sum(0.5 * abs(np.dot(m.nodes[q, 0], np.roll(m.nodes[q, 1], -1)) - np.dot(m.nodes[q, 1], np.roll(m.nodes[q, 0], -1))) for q in m.elements); assert np.isclose(area, 2)
        rows.append(["%d / %d" % (a, b), "%d" % joined, "0" if abs(e / 2 - 1) < 1e-9 else pc(e / 2 - 1, 0), "%.2f" % s[:, 0].max(), "%d" % inner.sum()]); num("Seam" + {4: "Four", 8: "Eight", 6: "Six", 24: "Tf", 17: "Seventeen"}[b], rows[-1][2]); num("SeamTimes", "%.1f" % (e / 2)); num("SeamStress", "%.0f" % s[:, 0].max())
    table("ch02_seam_v4.tex", "@{}lrrrr@{}", "elements left / right & common nodes & extra stretch & largest stress & nodes reported", rows); rows = []
    for n in (3, 9, 27):
        g = rectangle_mesh(1.0, 1.0, n, n); E = g.elements.copy(); E[len(E) // 2] = E[len(E) // 2][::-1]; e, s, _ = tension(Mesh(g.nodes, E, 2), n); rows.append(["%d" % (n * n), "%.3f" % e, "$%+.1f\\,\\%%$" % (100 * (e - 1)) if abs(e - 1) < 1 else "$%+.0f\\,\\%%$" % (100 * (e - 1)), "%.2f" % np.abs(s[:, 0]).max()]); num({3: "FlipNine", 9: "FlipEighty", 27: "FlipMany"}[n], rows[-1][2])
    table("ch02_flip_v4.tex", "@{}rrrr@{}", "elements & extension (exact: 1) & error & largest stress (exact: 1)", rows); print(rows); d = stored("distort", run_distort); print(d); Q = lambda k, j: d[k][j][-1]; num("DisFour", "%.1f" % (Q("4", 3) / Q("4", 0))); num("DisEightSmall", "%.0f" % (Q("8", 1) / Q("8", 0))); num("DisEight", "%.0f" % float("%.2g" % (Q("8", 3) / Q("8", 0)))); num("DisStill", "%.0f" % (Q("4", 3) / Q("8", 3)))
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.5), layout="constrained", width_ratios=[1, 1, 1.75])
    for a, sh in zip(ax, (0.15, 0.45)):
        X, E = cp.grid(12, sh); q = np.array([angle_quality(X[e]) for e in E]); a.add_collection(PolyCollection(X[E], array=q, cmap=QUALITY, edgecolors=pal.INK, linewidths=0.6, clim=(0, 1))); a.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), aspect="equal", title="nodes moved by %d %%" % (100 * sh)); a.axis("off")
    a = ax[2]; x = [0, 15, 30, 45]; a.semilogy(x, [Q("4", j) for j in range(4)], "o-", color=BLUE, lw=2, ms=8, label="4 nodes"); a.semilogy(x, [Q("8", j) for j in range(4)], "s-", color=RED, lw=2, ms=8, label="8 nodes"); a.set(xlabel="largest shift of the nodes (% of an element)", ylabel="error of the displacement", title="$32\\times32$ elements", xticks=x, ylim=(1e-7, 1e-2)); a.legend(loc="lower right"); save(fig, "ch02_distort.pdf")


def angle_quality(x):
    """1 for a rectangle, 0 for an element with a corner of 0 or 180 degrees."""
    d = np.roll(x, -1, 0) - x; b = np.roll(x, 1, 0) - x; s = (d[:, 0] * b[:, 1] - d[:, 1] * b[:, 0]) / np.linalg.norm(d, axis=1) / np.linalg.norm(b, axis=1); return max(float(s.min()), 0.0)


def run_distort():
    """Rms error for the chosen displacement of ch14_plates on 8, 16 and 32 elements per side."""
    out = {"4": [], "8": []}
    for name in out:
        for sh in (0.0, 0.15, 0.3, 0.45):
            e = []
            for n in (8, 16, 32):
                X, E = cp.grid(n, sh)
                if name == "8":
                    ed = np.concatenate([E[:, [i, (i + 1) % 4]] for i in range(4)]); u, b = np.unique(np.sort(ed, 1), axis=0, return_inverse=True); E = np.c_[E, len(X) + np.ravel(b).reshape(4, -1).T]; X = np.vstack([X, X[u].mean(1)])
                el = Quad8PlaneStress() if name == "8" else Quad4PlaneStress(); m = Mesh(X, E, 2); s = FESystem(m, el, sparse=True); s.assemble_stiffness(UNIT); F = cv.body_load(m, el, lambda x: cv.manufactured_body_force(cp.chosen, UNIT, x)); e.append(float(np.sqrt(np.mean((solve(s, F, cp.outline(X)) - cp.chosen(X).ravel()) ** 2))))
            out[name].append(e)
    return out


def exp_strip():
    m = rectangle_mesh(3.0, 1.0, 18, 6); X = m.nodes.copy(); X[:, 0] += 0.75 * X[:, 1]; first = split_quads_to_tri3(Mesh(X, m.elements, 2)); fine, _ = optimize_mesh(first, make_quality_criterion(quality=0.8, ratio=0.9), max_iter=4, fraction=0.4); swap, n = swap_edges(first); Q = [element_quality(k) for k in (first, fine, swap)]; num("StripN", len(first.elements)); num("StripFine", count(len(fine.elements))); num("StripQ", "%.2f" % Q[0].min()); num("StripFineMin", "%.2f" % Q[1].min()); num("StripFineMean", "%.2f" % Q[1].mean()); num("StripSwap", "%.2f" % Q[2].min()); num("StripSwaps", n)
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 2.2), layout="constrained")
    for a, k, q, t in zip(ax, (first, fine, swap), Q, ("start, {} triangles", "refined, {} triangles", "swapped, {} triangles")):
        c = a.add_collection(PolyCollection(k.nodes[k.elements], array=q, cmap=QUALITY, edgecolors=pal.INK, linewidths=0.6, clim=(0.4, 1))); a.set(xlim=(0.95, 2.6), ylim=(-0.01, 1.01), aspect="equal"); a.set_title(t.format("{:,}".format(len(k.elements)))); a.axis("off")
    fig.colorbar(c, ax=ax, shrink=0.95, label="quality $q$"); save(fig, "ch02_strip.pdf")


# --------------------------------------------------------------------------------------------------- check of the estimate
def run_cook():
    D = np.asarray(D_plane_stress(Material(E=1.0, nu=1 / 3, rho=1.0))); Di = np.linalg.inv(D); points = lambda n: np.array([(48 * s, (44 + 16 * t) * s + 44 * t * (1 - s)) for s in np.linspace(0, 1, n + 1) for t in np.linspace(0, 1, n + 1)]); tip = lambda X, u: float(u[2 * int(np.argmin(np.hypot(X[:, 0] - 48, X[:, 1] - 52))) + 1]); fine = []
    for n in (16, 32, 64):
        X, k = points(2 * n), 2 * n + 1; idx = np.arange(k * k).reshape(k, k); E = np.array([[idx[2 * i + a, 2 * j + b] for a, b in ((0, 0), (2, 0), (2, 2), (0, 2), (1, 0), (2, 1), (1, 2), (0, 1))] for i in range(n) for j in range(n)]); used, back = np.unique(E, return_inverse=True); m = Mesh(X[used], back.reshape(E.shape), 2); X = m.nodes; s = FESystem(m, Quad8PlaneStress(), sparse=True); s.assemble_stiffness(D); F = np.zeros(X.size); r = np.flatnonzero(X[:, 0] > 48 - 1e-9); r = r[np.argsort(X[r, 1])]
        for i in range(0, len(r) - 2, 2):
            F[2 * r[i:i + 3] + 1] += np.array([1, 4, 1]) / 6 / n
        l = np.flatnonzero(X[:, 0] < 1e-9); u = solve(s, F, np.r_[2 * l, 2 * l + 1]); fine.append([tip(X, u), float(F @ u)])
    p, W_ = cv.three_mesh_estimate([1 / 16, 1 / 32, 1 / 64], [q[1] for q in fine]); rows = []
    for n in (6, 12, 24, 48):
        X = points(n); i = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel(); m = split_quads_to_tri3(Mesh(X, np.c_[i, i + n + 1, i + n + 2, i + 1], 2)); r = np.flatnonzero(X[:, 0] > 48 - 1e-9); r = r[np.argsort(X[r, 1])]; F = np.zeros(X.size); F[2 * r + 1] = 1 / n; F[2 * r[[0, -1]] + 1] /= 2; l = np.flatnonzero(X[:, 0] < 1e-9); s, w, u = cw.solve_triangles(m, F, np.r_[2 * l, 2 * l + 1], D); eta, _, eps = cw.estimate(m, s, Di); rows.append([len(m.elements), tip(X, u), float(np.sqrt(1 - w / W_)), eta, eps])
    return dict(fine=fine, order=p, work=W_, rows=rows)


def exp_cook():
    o = stored("cook", run_cook); print(o); num("CookTip", "%.2f" % o["fine"][-1][0]); table("ch02_cook_v4.tex", "@{}rrrrrr@{}", "triangles & deflection & true error & estimate $\\eta$ & energy change $\\varepsilon$ & $\\sqrt\\varepsilon$", [[count(r[0]), "%.2f" % r[1], pc(r[2], 0), pc(r[3], 0), pc(r[4], 1), pc(np.sqrt(r[4]), 0)] for r in o["rows"]]); num("CookEps", pc(o["rows"][-1][4], 1)); num("CookTrue", pc(o["rows"][-1][2], 0)); num("CookLow", pc(1 - o["rows"][-1][1] / o["fine"][-1][0], 1))


def exp_terms():
    """Nodes, elements and rows of the connectivity of a small curved piece."""
    n, t = 4, np.linspace(np.pi / 2, 0, 5); r = np.linspace(1.0, 2.2, 4); X = np.array([(a * np.cos(b), a * np.sin(b)) for b in t for a in r]); i = (np.arange(4)[:, None] * 4 + np.arange(3)).ravel(); E = np.c_[i, i + 4, i + 5, i + 1]; m = Mesh(X, E, 2); assert (cw.t3(X, E[:, :3])[0] > 0).all(); k = 9; mine = np.flatnonzero((E == k).any(axis=1)); fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.2), layout="constrained", width_ratios=[1, 1.05]); a = ax[0]; col = [pal.LOWER if e in mine else pal.UPPER for e in range(len(E))]; a.add_collection(PolyCollection(X[E], facecolors=col, edgecolors=pal.INK, linewidths=1.2)); a.plot(*X.T, "o", ms=17, color="w", mec=pal.INK); [a.text(*x, str(j), ha="center", va="center", fontsize=10.5, color=pal.RED if j == k else "k", weight="bold" if j == k else None) for j, x in enumerate(X)]; [a.text(*X[e].mean(axis=0), str(j), ha="center", va="center", fontsize=13, color=pal.INK, weight="bold") for j, e in enumerate(E)]; a.set(xlim=(-0.15, 2.4), ylim=(-0.15, 2.4), aspect="equal", title="12 elements, 20 nodes"); a.axis("off"); a = ax[1]; a.axis("off"); a.set(xlim=(0, 10), ylim=(0, 10)); a.text(0, 9.4, "connectivity: element, its four nodes", fontsize=12.5, weight="bold")
    for j, e in enumerate(mine):
        a.text(0.2, 8.4 - 0.95 * j, "%2d :" % e, fontsize=12.5, family="monospace", color=pal.INK, weight="bold"); [a.text(2.0 + 1.5 * q, 8.4 - 0.95 * j, "%2d" % v, fontsize=12.5, family="monospace", color=pal.RED if v == k else "k", weight="bold" if v == k else None) for q, v in enumerate(E[e])]
    a.text(0, 4.1, "coordinates: node, $x$, $y$", fontsize=12.5, weight="bold"); [a.text(0.2, 3.2 - 0.95 * j, "%2d :  %5.2f  %5.2f" % (v, *(X[v] + 0.0)), fontsize=12.5, family="monospace", color=pal.RED if v == k else "k") for j, v in enumerate((8, 9, 10))]; save(fig, "ch02_terms.pdf"); num("TermNode", k); num("TermN", len(mine))


def exp_elements():
    """Ideal elements; the place of each node is found from the shape functions of the package."""
    import itertools
    from fea_engine import elements as el
    solid = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]; tet = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]; tri, quad = [(0, 1), (1, 2), (2, 0)], [(0, 1), (1, 2), (2, 3), (3, 0)]
    fig, ax = plt.subplots(2, 4, figsize=(9.8, 5.0), layout="constrained")
    for a, (name, t, lines, nc) in zip(ax.ravel(), (("Tri3PlaneStress", "triangle, 3 nodes", tri, 3), ("Quad4PlaneStress", "quadrilateral, 4", quad, 4), ("Tri6PlaneStress", "triangle, 6", tri, 3), ("Quad8PlaneStress", "quadrilateral, 8", quad, 4), ("Tet4Solid3D", "tetrahedron, 4", tet, 4), ("Hex8Solid3D", "brick, 8", solid, 8), ("Tet10Solid3D", "tetrahedron, 10", tet, 4), ("Hex20Solid3D", "brick, 20", solid, 8))):
        e = getattr(el, name)(); d = e.dim; simplex = nc in (3, 4) and lines in (tri, tet); X = []
        for k in range(e.n_nodes):
            X.append(next(p for p in itertools.product((0.0, 0.5, 1.0) if simplex else (-1.0, 0.0, 1.0), repeat=d) if (not simplex or sum(p) <= 1) and np.allclose(e.shape_and_derivs(p)[0], np.eye(e.n_nodes)[k])))
        X = np.array(X); P = X if d == 2 else np.c_[X[:, 0] + 0.42 * X[:, 1], X[:, 2] + 0.30 * X[:, 1] - 0.12 * X[:, 0]]
        if d == 2:
            a.add_patch(plt.Polygon(P[:nc], fc=pal.UPPER, ec=pal.INK, lw=1.6))
        else:
            a.add_patch(plt.Polygon(P[:nc][hull(P[:nc])], fc=pal.PLATE, ec="none", alpha=0.55)); [a.plot(*P[[i, j]].T, color=pal.INK, lw=1.4, ls="--" if hidden(name, i, j) else "-") for i, j in lines]
        for k, p in enumerate(P):
            a.text(*p, str(k), ha="center", va="center", fontsize=9.5, zorder=5, bbox=dict(boxstyle="circle,pad=0.18", fc="w" if k < nc else pal.LOWER, ec=pal.INK, lw=0.9))
        c, h = (P.min(0) + P.max(0)) / 2, 0.62 * np.ptp(P, axis=0).max(); a.set(xlim=(c[0] - h, c[0] + h), ylim=(c[1] - h, c[1] + h), aspect="equal"); a.set_title(t, fontsize=12); a.axis("off")
    save(fig, "ch02_elements.pdf")


def hull(P):
    from scipy.spatial import ConvexHull
    return ConvexHull(P).vertices


def hidden(name, i, j):
    """Edges at the back of the drawings."""
    return 3 in (i, j) if name.startswith("Hex") else (i, j) in ((0, 2), (2, 0))


def listing():
    tex = BOOK / "chapters" / "ch02.tex"
    if not tex.exists():
        return
    for key in ("check", "refine"):
        body = re.search(r"\\begin\{lstlisting\}\[caption=(?:(?!\\end\{lstlisting\}).)*?label=\{lst:me-%s\}\]\n(.*?)\\end\{lstlisting\}" % key, tex.read_text(encoding="utf-8"), re.S).group(1); r = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True); assert r.returncode == 0, r.stderr; (TAB / ("ch02_%s_output_v4.txt" % key)).write_text(r.stdout); print(r.stdout)


def main():
    todo = sys.argv[1:] or ["exp_terms", "exp_elements", "exp_hand", "exp_window", "exp_defects", "exp_strip", "exp_cook", "listing"]
    for f in todo:
        globals()[f](); print(f, flush=True)
    if not sys.argv[1:]:
        (TAB / "numbers_ch02_v4.tex").write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items())); print(NUM)


if __name__ == "__main__":
    main()
