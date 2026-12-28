# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch06_assets.py -- numbers, figures and tables of Chapter 7 (computing time, file ch06 since version 3), version 4.

Leaf spring and block (ch06_leaf.py): loop and batched assembly, a product of four arrays in two orders, order of the equations, conjugate
gradients with multigrid, several processes.  Writes figures/ch06_*.pdf, tables/ch06_*_v4.tex and tables/numbers_ch06_v4.tex (prefix cba).
Opening figure and meshes: intro_pictures.py ch06.  Times are kept in cache/ch06_*.json; delete a file to measure again.  Run from the repository
root on an idle computer (about 15 minutes):
    OMP_NUM_THREADS=1 PYTHONPATH=fea_engine/src:rom_engine/src python packages_book/book_v4/scripts/ch06_assets.py [exp_leaf ...]
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
import re
import subprocess
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / "scripts"))
warnings.simplefilter("ignore")

import ch06_leaf as cl
import palette as pal                                                           # sketches; plots keep the colours of ch17_assets
from ch17_assets import BLUE, CACHE, FIG, GOLD, GREY, RED, TAB                    # also sets the figure style
plt.rcParams.update({"legend.fontsize": 12.2, "xtick.labelsize": 12.2, "ytick.labelsize": 12.2})      # at least 7.5 pt in print
from fea_engine import D_plane_stress, FESystem, Material, Quad4PlaneStress
from fea_engine.elements import Quad4PlaneStressTL
from fea_engine.equation_ordering import METHODS, choose_ordering, node_graph
from fea_engine.iterative_solvers import MultigridPreconditioner, dof_prolongation_matrix, grid_prolongation, jacobi_preconditioner, preconditioned_cg, restrict_prolongation_to_free_dofs
from fea_engine.mesh import box_mesh, rectangle_mesh

NUM = {}


def num(k, v):
    NUM["cba" + k] = str(v)


def pc(x, d=0):
    return f"{100 * x:.{d}f}\\,\\%"


def sci(x, d=0):
    m, e = f"{x:.{d}e}".split("e"); return f"${m}\\times10^{{{int(e)}}}$" if m != "1" or d else f"$10^{{{int(e)}}}$"


def count(n):
    return "{:,}".format(int(n)).replace(",", "\\,")


def sec(t):
    return "%.0f" % t if t >= 9.95 else "%.1f" % t if t >= 0.995 else "%.2f" % t if t >= 0.0995 else "%.3f" % t


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", dpi=250); plt.close(fig)


def table(name, cols, head, rows):
    (TAB / name).write_text("\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n" % (cols, head, " \\\\\n".join(" & ".join(r) for r in rows)))


def stored(name, run):
    f = CACHE / ("ch06_%s.json" % name)
    if not f.exists():
        f.write_text(json.dumps(run()))
    return json.loads(f.read_text())


def best(fn, n=3):
    """Shortest of n runs, and the result.  The same rule for every method that is compared."""
    t = []
    for _ in range(n):
        t0 = time.perf_counter(); r = fn(); t.append(time.perf_counter() - t0)
    return min(t), r


# --------------------------------------------------------------------------------------------------------------- the leaf
def run_leaf():
    out = {}
    for name, size, kw in (("loop", (30, 4, 2), dict(batched=False, sparse=False)), ("batched", (30, 4, 2), dict(batched=True, sparse=False)), ("sparse", (30, 4, 2), dict(batched=True, sparse=True)), ("order", (30, 4, 2), dict(batched=True, sparse=True, order=True)), ("fine", (60, 8, 2), dict(batched=True, sparse=True, order=True))):
        r = min((cl.analyse(size, **kw)[0] for _ in range(1 if name in ("loop", "fine") else 2)), key=lambda q: q["total"]); out[name] = r; print(name, r, flush=True)
    return out


def exp_leaf():
    o = stored("leaf", run_leaf); L, B, S, O, F = (o[k] for k in ("loop", "batched", "sparse", "order", "fine")); num("LeafN", count(L["unknowns"])); num("LeafE", L["elements"]); num("LeafIt", L["count"]); num("LeafTip", "%.0f" % L["tip"][2]); num("FineN", count(F["unknowns"])); num("FineE", F["elements"]); num("FineTip", "%.1f" % F["tip"][2]); num("CoarseTip", "%.1f" % L["tip"][2]); [num("T" + k, sec(r["total"])) for k, r in (("loop", L), ("batched", B), ("sparse", S), ("order", O), ("fine", F))]; num("ShareLoop", pc((L["force"] + L["tangent"]) / L["total"])); num("ShareBatched", pc(B["solve"] / B["total"])); num("ShareSparse", pc(S["solve"] / S["total"])); num("GainAll", "%.0f" % (L["total"] / min(S["total"], O["total"]))); num("GainB", "%.1f" % (L["total"] / B["total"])); num("Same", sci(max(abs(r["tip"][2] / L["tip"][2] - 1) for r in (B, S, O)))); a = L["force"] + L["tangent"]; num("AsmGain", "%.0f" % (a / (B["force"] + B["tangent"]))); num("AsmGainSparse", "%.0f" % (a / (S["force"] + S["tangent"]))); num("Limit", "%.1f" % (L["total"] / (L["total"] - a))); num("StudyLoop", "%.1f" % (200 * L["total"] / 3600)); num("StudyBest", "%.0f" % (200 * min(S["total"], O["total"]) / 60)); num("LoopRest", sec(L["total"] - a)); num("SolveL", sec(L["solve"])); num("SolveS", sec(S["solve"])); num("AsmL", sec(a)); num("AsmB", sec(B["force"] + B["tangent"]))
    rows = [[t, *[sec(r[k]) for k in ("tangent", "force", "solve")], sec(max(r["total"] - r["tangent"] - r["force"] - r["solve"], 0)), sec(r["total"])] for t, r in (("loop, full matrix", L), ("batched, full matrix", B), ("batched, sparse matrix", S), ("the same, chosen order", O))]; table("ch06_leaf_v4.tex", "@{}lrrrrr@{}", "time in seconds & tangents & forces & equations & rest & total", rows); print(rows)


# ------------------------------------------------------------------------------------------------------------ the assembly
def run_overhead():
    """Internal force of plane elements by the loop and batched; both the best of five."""
    out = []
    for nx, ny in ((2, 1), (4, 2), (8, 4), (16, 8), (32, 16), (64, 32), (128, 64), (192, 96)):
        m = rectangle_mesh(2.0, 1.0, nx, ny); s = FESystem(m, Quad4PlaneStressTL(), sparse=True); D = D_plane_stress(Material(E=1.0, nu=0.3, rho=1.0)); u = 1e-2 * np.random.default_rng(0).normal(size=s.n_dof); s.assemble_internal_force(u, D, vectorized=True); b, f = best(lambda: s.assemble_internal_force(u, D, vectorized=True), 9); l, g = best(lambda: s.assemble_internal_force(u, D), 5 if nx < 128 else 3); assert np.allclose(f, g, atol=1e-14); out.append([nx * ny, l, b])
    return out


def run_product():
    """Element matrices of 4096 bricks: one contraction of four arrays, and two matrix products."""
    r = np.random.default_rng(0); n = 4096; B, w = r.normal(size=(n, 8, 6, 24)), r.uniform(size=(n, 8)); D = cl.STEEL; t1, a = best(lambda: np.einsum("eqsm,st,eqtn,eq->emn", B, D, B, w), 1)
    def two():
        Bw = (B * w[:, :, None, None]).reshape(n, 48, 24); return Bw.transpose(0, 2, 1) @ (D @ B).reshape(n, 48, 24)
    t2, b = best(two, 5); return [t1, t2, float(abs(a - b).max() / abs(a).max())]


def exp_assembly():
    o = np.array(stored("overhead", run_overhead)); N, L, B = o.T; cl_ = float(np.median(L[3:] / N[3:])); w = 1 / B; c = np.linalg.lstsq(np.c_[w, w * N], np.ones(len(N)), rcond=None)[0]; fixed, each = c; num("CostLoop", "%.0f" % (1e6 * cl_)); num("CostFixed", "%.0f" % (1e6 * fixed)); num("CostEach", "%.1f" % (1e6 * each)); num("CostHalf", "%.0f" % round(fixed / each, -1)); num("CostTop", "%.0f" % (cl_ / each)); num("CostFirst", "%.0f" % (L[0] / B[0])); num("CostLast", "%.0f" % (L[-1] / B[-1])); num("CostBig", count(N[-1])); num("CostErr", pc(np.abs(cl_ * N / (fixed + each * N) / (L / B) - 1).max())); t = np.geomspace(2, 3e4, 100); num("CostHund", "%.0f" % (cl_ * 100 / (fixed + 100 * each))); print(o, fixed, each, cl_)
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.9), layout="constrained"); a = ax[0]; a.loglog(N, 1e3 * L, "s", color=RED, ms=8, label="loop"); a.loglog(N, 1e3 * B, "o", color=BLUE, ms=8, label="batched"); a.loglog(t, 1e3 * cl_ * t, color=RED, lw=1.5); a.loglog(t, 1e3 * (fixed + each * t), color=BLUE, lw=1.5); a.axhline(1e3 * fixed, color=GREY, ls="--", lw=1.2); a.text(300, 0.82e3 * fixed, "fixed cost of the calls", fontsize=12.2, color="0.35", va="top"); a.set_ylim(0.08, 3e4); a.set(xlabel="elements", ylabel="time (ms)", title="Internal force of a sheet"); a.legend(loc="upper left"); a = ax[1]; a.loglog(N, L / B, "o", color=BLUE, ms=8, label="measured"); a.loglog(t, cl_ * t / (fixed + each * t), color="k", lw=1.5, label="from the two costs"); a.set(xlabel="elements", ylabel="loop / batched", title="Gain"); a.legend(loc="lower right"); save(fig, "ch06_cost.pdf")
    p = stored("product", run_product); print(p); num("ProdOne", "%.1f" % p[0]); num("ProdTwo", "%.3f" % p[1]); num("ProdGain", "%.0f" % float("%.1g" % (p[0] / p[1]))); num("ProdSame", sci(p[2])); a, b = 3 * 8 * 6 * 6 * 24 * 24, 8 * 6 * 6 * 24 + 8 * 6 * 24 * 24 + 8 * 6 * 24; num("ProdOpsOne", count(a)); num("ProdOpsTwo", count(b)); num("ProdOps", "%.0f" % (a / b))


# --------------------------------------------------------------------------------------------------- order of the equations
def sheet(n):
    m = rectangle_mesh(2.0, 1.0, 2 * n, n); s = FESystem(m, Quad4PlaneStress(), sparse=True); s.assemble_stiffness(D_plane_stress(Material(E=1.0, nu=0.3, rho=1.0)), vectorized=True); s.fix_dofs(np.flatnonzero(m.nodes[:, 0] < 1e-9), [0, 1]); s.add_nodal_force(np.flatnonzero(m.nodes[:, 0] > 2 - 1e-9), 1, -1.0); return s


def leaf_linear(size):
    from fea_engine.elements import Hex20Solid3D
    m, tip = cl.leaf_mesh(*size); s = FESystem(m, Hex20Solid3D(), sparse=True); s.assemble_stiffness(cl.STEEL, vectorized=True); s.fix_dofs(np.flatnonzero(m.nodes[:, 0] < 1e-6), [0, 1, 2]); s.add_nodal_force(tip, 2, 1.0); return s


def parts(s):
    f = s.free_dofs; return s.K.tocsr()[f][:, f], s.F[f], f


def run_orders():
    out = []
    for name, make in (("sheet", lambda: sheet(96)), ("sheet", lambda: sheet(192)), ("block", lambda: cl.block(14)), ("block", lambda: cl.block(20)), ("leaf", lambda: leaf_linear((60, 8, 2))), ("leaf", lambda: leaf_linear((90, 10, 3)))):
        s = make(); K, b, f = parts(s); d = s.npn; node = f // d; pts = s.mesh.nodes[np.unique(node)]; n = 3 if K.shape[0] < 30000 else 2; t0, lu = best(lambda: sl.splu(K.tocsc()), n); e0 = lu.L.nnz; tc, o = best(lambda: s.equation_ordering(K), 1); r = dict(name=name, n=K.shape[0], default=[t0, e0], choose=tc, chosen=o.name, methods={}); ref = lu.solve(b); del lu
        for m in METHODS:
            q = choose_ordering(K, node, pts, [m]); t, g = best(lambda: q.factor(K), n); x = g(b); r["methods"][m] = [t, g.entries, q.work, float(abs(x - ref).max() / abs(ref).max())]; ts, _ = best(lambda: g(b), 5); r["one"] = ts; del g
        out.append(r); print(r, flush=True)
    return out


def run_growth():
    """Entries of the factor and work for growing meshes, from the graph of the nodes: natural order of the mesh and nested dissection."""
    out = {}
    for name, sizes in (("sheet", (16, 32, 64, 128, 256)), ("block", (6, 9, 13, 18, 25))):
        out[name] = []
        for n in sizes:
            m = rectangle_mesh(2.0, 1.0, 2 * n, n) if name == "sheet" else box_mesh(1.0, 1.0, 1.0, n, n, n); E = np.asarray(m.elements); A = sp.csr_matrix((np.ones(E.size), (np.repeat(np.arange(len(E)), E.shape[1]), E.ravel())), (len(E), len(m.nodes))); G = (A.T @ A).tocsr(); o = choose_ordering(G, points=m.nodes, methods=["nested dissection"]); H = node_graph(G); band = n + 1 if name == "sheet" else (n + 1) ** 2; N = len(m.nodes); out[name].append([N, o.fill, o.work, float(N * (band + 2)), float(N) * (band + 2) ** 2, H.nnz])
    return out


def exp_orders():
    o = stored("orders", run_orders); rows = []; short = {"column": "by columns", "minimum degree": "minimum degree", "nested dissection": "nested dissection"}
    for r in o:
        M = r["methods"]; fast = min(M, key=lambda k: M[k][0]); cell = lambda k: ("\\textbf{%s}" if k == r["chosen"] else "%s") % sec(M[k][0]); rows.append([r["name"], count(r["n"]), sec(r["default"][0])] + [cell(k) for k in METHODS] + [sec(r["choose"])])
    table("ch06_orders_v4.tex", "@{}lrrrrrr@{}", "part & unknowns & SuperLU & by columns & minimum degree & nested dissection & time to choose", rows); print(rows, max(v[3] for r in o for v in r["methods"].values())); b = [r for r in o if r["name"] == "block"][-1]; l = [r for r in o if r["name"] == "leaf"][-1]; M = b["methods"]; num("OrdN", count(b["n"])); num("OrdDef", sec(b["default"][0])); num("OrdNd", sec(M["nested dissection"][0])); num("OrdGain", "%.0f" % (b["default"][0] / M["nested dissection"][0])); num("OrdFill", "%.1f" % (M["column"][1] / M["nested dissection"][1])); num("OrdLeafNd", "%.1f" % (l["methods"]["nested dissection"][0] / min(v[0] for v in l["methods"].values()))); num("OrdWorst", pc(max(r["methods"][r["chosen"]][0] / min(v[0] for v in r["methods"].values()) - 1 for r in o))); num("One", "%.0f" % (1e3 * b["one"])); num("OneRatio", "%.0f" % float("%.1g" % (M["nested dissection"][0] / b["one"]))); k = b["methods"]["nested dissection"][1] * (104544 / b["n"]) ** 1.41; num("BigGb", "%.1f" % (2 * 12 * k / 1e9)); num("OrdDiff", sci(max(v[3] for r in o for v in r["methods"].values())))
    g = {k: np.array(v) for k, v in stored("growth", run_growth).items()}; e = lambda k, j: float(np.polyfit(np.log(g[k][-3:, 0]), np.log(g[k][-3:, j]), 1)[0]); num("GrSheetFill", "%.2f" % e("sheet", 1)); num("GrSheetWork", "%.1f" % e("sheet", 2)); num("GrBlockFill", "%.1f" % e("block", 1)); num("GrBlockWork", "%.1f" % e("block", 2)); print({(k, j): e(k, j) for k in g for j in (1, 2, 3, 4)})
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.9), layout="constrained")
    for a, j, t, y in ((ax[0], 1, "Memory", "entries of the factor / unknown"), (ax[1], 2, "Work", "multiplications / unknown")):
        for k, c in (("sheet", BLUE), ("block", RED)):
            q = g[k]; a.loglog(q[:, 0], q[:, j] / q[:, 0], "o-", color=c, lw=2, ms=7, label=k + ", nested dissection"); a.loglog(q[:, 0], q[:, j + 2] / q[:, 0], "s--", color=c, lw=1.5, ms=5, mfc="w", label=k + ", order of the mesh")
        a.set(xlabel="nodes, one unknown each", ylabel=y, title=t)
    ax[0].set_ylim(12, 3e4); ax[0].legend(fontsize=12.2, loc="upper left"); save(fig, "ch06_growth.pdf")


def exp_star():
    """Five masses, four of them connected to the fifth: factors for two orders, by hand in the text."""
    fig, ax = plt.subplots(1, 5, figsize=(9.8, 2.5), layout="constrained", width_ratios=[1.15, 1, 1, 1, 1]); a = ax[0]; P = np.array([(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)]) * 1.0
    for p in P[1:]:
        a.plot([0, p[0]], [0, p[1]], color=pal.INK, lw=2.5, zorder=1)
    a.scatter(*P[1:].T, s=420, color=pal.UPPER, ec=pal.INK, zorder=2); a.scatter(0, 0, s=420, color=pal.LOWER, ec=pal.INK, zorder=2); [a.text(*p, t, ha="center", va="center", fontsize=12.5, zorder=3) for p, t in zip(P, "cabde"[:1] + "abde")]; a.set(xlim=(-1.45, 1.45), ylim=(-1.45, 1.45), aspect="equal", title="springs"); a.axis("off"); K = np.eye(5) * 2.0; K[0, 1:] = K[1:, 0] = -1.0; K[0, 0] = 5.0
    def grid(a, order, title, factor):
        Q = K[np.ix_(order, order)]; L = np.linalg.cholesky(Q); names = ["cabde"[i] for i in order]
        for i in range(5):
            for j in range(5):
                on = abs(Q[i, j]) > 0; new = factor and j <= i and abs(L[i, j]) > 1e-12 and not on; show = (on and (not factor or j <= i)) or new; a.add_patch(plt.Rectangle((j, 4 - i), 1, 1, fc=pal.CRACK if new else (pal.LOWER if order[i] == 0 or order[j] == 0 else pal.UPPER) if show else "w", ec="0.75", lw=0.8))
        [a.text(j + 0.5, 5.15, t, ha="center", fontsize=12.2) for j, t in enumerate(names)]; [a.text(-0.35, 4.5 - i, t, va="center", ha="center", fontsize=12.2) for i, t in enumerate(names)]; a.set(xlim=(-0.7, 5.05), ylim=(-0.05, 5.7), aspect="equal"); a.set_title(title, fontsize=12); a.axis("off"); return int((abs(L) > 1e-12).sum())
    grid(ax[1], [0, 1, 2, 3, 4], "centre first", False); n1 = grid(ax[2], [0, 1, 2, 3, 4], "its factor", True); grid(ax[3], [1, 2, 3, 4, 0], "centre last", False); n2 = grid(ax[4], [1, 2, 3, 4, 0], "its factor", True); assert (n1, n2) == (15, 9); save(fig, "ch06_star.pdf")


# --------------------------------------------------------------------------------------------------------------- iteration
def multigrid(kind, n, K, free):
    """Preconditioner for the regular meshes of sheet and block; n is halved as long as it is even and larger than 5."""
    mesh = (lambda k: rectangle_mesh(2.0, 1.0, 2 * k, k)) if kind == "sheet" else (lambda k: box_mesh(100.0, 100.0, 100.0, k, k, k)); d = 2 if kind == "sheet" else 3; axis = 0 if kind == "sheet" else 2; P, k = [], n; fine, ff = mesh(n).nodes, free
    while k % 2 == 0 and k > 5:
        k //= 2; coarse = mesh(k).nodes; fc = np.flatnonzero(np.repeat(coarse[:, axis] > 1e-9, d)); P.append(restrict_prolongation_to_free_dofs(dof_prolongation_matrix(grid_prolongation(fine, coarse), d), ff, fc)); fine, ff = coarse, fc
    return MultigridPreconditioner(K, P)


def run_cg():
    out = []
    for kind, sizes in (("sheet", (32, 64, 128, 256)), ("block", (8, 16, 24, 32))):
        for n in sizes:
            s = sheet(n) if kind == "sheet" else cl.block(n); K, b, f = parts(s); M = jacobi_preconditioner(K); tj, (xj, nj) = best(lambda: preconditioned_cg(K, b, M=M, tol=1e-8), 1 if n in (256, 32) else 3); ts, G = best(lambda: multigrid(kind, n, K, f), 1); tm, (xm, nm) = best(lambda: preconditioned_cg(K, b, M=G, tol=1e-8), 3); r = [kind, K.shape[0], nj, tj, nm, tm, ts, None, None]
            if not (kind == "block" and n > 24):
                o = s.equation_ordering(K); t, g = best(lambda: o.factor(K), 1 if K.shape[0] > 40000 else 3); x = g(b); r[7], r[8] = t, float(abs(xm - x).max() / abs(x).max()); del g
            out.append(r); print(r, flush=True)
    return out


def smooth_bar():
    """Error of a bar of 32 elements before and after three steps of damped Jacobi, and after one correction on 16 elements."""
    n = 32; h = 1 / n; K = (np.diag([2.0] * (n - 1)) - np.diag([1.0] * (n - 2), 1) - np.diag([1.0] * (n - 2), -1)) / h; x = np.arange(1, n) * h; e0 = np.sin(2 * np.pi * x) + 0.6 * np.sin(26 * np.pi * x); e = e0.copy()
    for _ in range(3):
        e = e - (2 / 3) * h / 2 * (K @ e)
    P = grid_prolongation(np.arange(1, n) * h, np.arange(0, n // 2 + 1) * 2 * h).toarray()[:, 1:-1]; c = e - P @ np.linalg.solve(P.T @ K @ P, P.T @ (K @ e)); return x, e0, e, c


def exp_iterate():
    o = stored("cg", run_cg); rows = [[r[0], count(r[1]), count(r[2]), sec(r[3]), "%d" % r[4], sec(r[5]), sec(r[6]), sec(r[7]) if r[7] else "--"] for r in o]; rows[3][-1] += " \\\\\\addlinespace\n%"
    (TAB / "ch06_cg_v4.tex").write_text("\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\n & & \\multicolumn{2}{c}{Jacobi} & \\multicolumn{3}{c}{multigrid} & direct, \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\npart & unknowns & steps & time & steps & time & set-up & chosen order \\\\\n\\midrule\n" + "".join(" & ".join(r) .replace("\n%", "") + ("\n" if "addlinespace" in r[-1] else " \\\\\n") for r in rows) + "\\bottomrule\n\\end{tabular}\n"); print(rows, [r[8] for r in o]); s, b = o[3], o[7]; num("CgSheetN", count(s[1])); num("CgSheetJ", count(s[2])); num("CgSheetTj", sec(s[3])); num("CgSheetTm", sec(s[5] + s[6])); num("CgSteps", ", ".join(count(r[2]) for r in o[:4])); num("CgLo", min(r[4] for r in o)); num("CgHi", max(r[4] for r in o)); num("CgBlockN", count(b[1])); num("CgBlockTm", sec(b[5] + b[6])); num("CgBlockTj", sec(b[3])); num("CgMidN", count(o[6][1])); num("CgMidD", sec(o[6][7])); num("CgMidM", sec(o[6][5] + o[6][6])); num("CgDiff", sci(max(r[8] for r in o if r[8]))); q = o[2]; num("GpuN", count(q[1])); num("GpuMg", sec(q[5] + q[6])); num("GpuDirect", sec(q[7])); num("CgSheetTd", sec(s[7])); g = next(l for l in (TAB / "ch06_torch_solve.tex").read_text().splitlines() if l.startswith("66\\,048")).split("&"); num("GpuTime", "%.1f" % (float(g[3]) / 1e3)); num("GpuScipy", "%.1f" % (float(g[1]) / 1e3))
    x, e0, e1, e2 = smooth_bar(); num("SmoothA", "%.2f" % abs(e0).max()); num("SmoothB", "%.2f" % abs(e1).max()); num("SmoothC", "%.3f" % abs(e2).max()); fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.9), layout="constrained"); a = ax[0]; a.plot(x, e0, "o-", color=GREY, lw=1.2, ms=4, label="at the start"); a.plot(x, e1, "s-", color=GOLD, lw=2, ms=5, label="after three smoothing steps"); a.plot(x, e2, "d-", color=BLUE, lw=2, ms=5, label="after the coarse mesh"); a.set(xlabel="position along the bar", ylabel="error", title="Two kinds of error", ylim=(-1.75, 2.9)); a.legend(loc="upper right", fontsize=12.2); a = ax[1]
    for k, c in (("sheet", BLUE), ("block", RED)):
        q = np.array([r[1:5] for r in o if r[0] == k], float); a.loglog(q[:, 0], q[:, 1], "s--", color=c, ms=7, lw=1.6, mfc="w", label=k + ", Jacobi"); a.loglog(q[:, 0], q[:, 3], "o-", color=c, ms=7, lw=2, label=k + ", multigrid")
    a.set(xlabel="unknowns", ylabel="steps", title="Steps of the iteration", ylim=(5, 4e5)); a.legend(loc="upper left", fontsize=12.2); save(fig, "ch06_multigrid.pdf")


# ----------------------------------------------------------------------------------------------------------- several cores
def work_cache(_):
    a = np.random.default_rng(0).normal(size=(60, 60))
    for _ in range(4000):
        a = np.tanh(a @ a * 1e-2)
    return float(a[0, 0])


def work_memory(_):
    a = np.ones(25_000_000); s = 0.0
    for _ in range(12):
        a += 1.0; s += float(a[::8].sum())
    return s


DESIGNS = [(t, p) for t in np.linspace(12.0, 20.0, 8) for p in (4000.0, 6000.0, 8000.0)]


def run_pool():
    out = {}
    for name, fn, jobs in (("cache", work_cache, list(range(16))), ("memory", work_memory, list(range(16))), ("leaf", cl.case, DESIGNS)):
        out[name] = []
        for w in (1, 2, 3, 4):
            with Pool(w) as p:
                p.map(abs, range(w)); t, r = best(lambda: p.map(fn, jobs, chunksize=1), 2)
            out[name].append(t); print(name, w, t, flush=True)
        if name == "leaf":
            out["tips"] = r
    return out


def exp_cores():
    o = stored("pool", run_pool); S = {k: o[k][0] / np.array(o[k]) for k in ("cache", "memory", "leaf")}; print(S); [num("Pool" + a + b, "%.1f" % S[k][i]) for a, k in (("Cache", "cache"), ("Mem", "memory"), ("Leaf", "leaf")) for b, i in (("Two", 1), ("Four", 3))]; num("PoolJobs", len(DESIGNS)); num("PoolOne", sec(o["leaf"][0] / len(DESIGNS))); num("PoolT", sec(o["leaf"][0])); num("PoolTfour", sec(o["leaf"][3])); T = np.array(o["tips"]).reshape(8, 3); num("TipLo", "%.0f" % T.min()); num("TipHi", "%.0f" % T.max())
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.8), layout="constrained"); a = ax[0]; w = [1, 2, 3, 4]; a.plot(w, w, "--", color=GREY, lw=1.4, label="ideal"); [a.plot(w, S[k], m + "-", color=c, ms=8, lw=2, label=t) for k, c, m, t in (("cache", BLUE, "o", "data stay in the cache"), ("leaf", GOLD, "^", "leaf spring"), ("memory", RED, "s", "through the main memory"))]; a.axvline(2, color="0.8", lw=6, zorder=0); a.set(xlabel="processes", ylabel="speed-up", title="Two cores with two threads each", xticks=w, ylim=(0.8, 4.3)); a.legend(loc="upper left", fontsize=12.2); a = ax[1]; t = np.linspace(12, 20, 8)
    for j, (p, c, m) in enumerate(((4, BLUE, "o"), (6, GOLD, "^"), (8, RED, "s"))):
        a.plot(t, T[:, j], m + "-", color=c, ms=7, lw=2, label="%d kN" % p)
    a.set(xlabel="thickness of the leaf (mm)", ylabel="deflection of the end (mm)", title="What the study is for", ylim=(0, None)); a.legend(title="load"); save(fig, "ch06_pool.pdf")


def listing():
    tex = BOOK / "chapters" / "ch06.tex"
    if not tex.exists():
        return
    body = re.search(r"\\begin\{lstlisting\}\[caption=.*?label=\{lst:bk-try\}\]\n(.*?)\\end\{lstlisting\}", tex.read_text(encoding="utf-8"), re.S).group(1); r = subprocess.run([sys.executable, "-W", "ignore", "-c", body], capture_output=True, text=True); assert r.returncode == 0, r.stderr; (TAB / "ch06_try_output_v4.txt").write_text(r.stdout); print(r.stdout)


def main():
    todo = sys.argv[1:] or ["exp_leaf", "exp_assembly", "exp_star", "exp_orders", "exp_iterate", "exp_cores", "listing"]
    for f in todo:
        globals()[f](); print(f, flush=True)
    if not sys.argv[1:]:
        (TAB / "numbers_ch06_v4.tex").write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items())); print(NUM)


if __name__ == "__main__":
    main()
