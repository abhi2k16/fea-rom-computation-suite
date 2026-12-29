# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch13_assets.py -- sketches, plate and theory checks of Chapter 17 (hyper-reduction; file ch13 since version 3), version 4.

Model problem: a cantilever plate of four-node total-Lagrangian elements that bends until its tip moves by half its length.  Full model, projected
model and hyper-reduced model (ECSW, batched) on five meshes; three springs by hand; rank of the training matrix; error estimate; Newton iterates;
states beyond the training; energy of a free vibration with ECSW and DEIM.  The studies on the chain of springs are in ch13_chain.py, the mesh
pictures in materials_meshes.py (ch13).  Writes figures/ch13_*.pdf, tables/ch13_*.tex, tables/numbers_ch13_plate.tex (prefix chp).
Run from the repository root with one thread (about ten minutes the first time, then cached):
    OMP_NUM_THREADS=1 PYTHONPATH=fea_engine/src:rom_engine/src python packages_book/book_v4/scripts/ch13_assets.py [exp_mesh ...]
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / "scripts"))

import palette as pal                                                           # sketches; plots keep the colours of ch17_assets
from ch17_assets import BLUE, CACHE, FIG, GOLD, GREY, RED, TAB                    # also sets the figure style
from fea_engine import FESystem, Material, D_plane_stress
from fea_engine import elements as el, nonlinear_solver as nls
from fea_engine.mesh import rectangle_mesh
from rom_engine.hyper_reduction import DEIM, ECSW, ecsw_training_matrix_batched, ecsw_weights

NUM = {}
L, H, T, R, STEPS = 1.0, 0.05, 0.01, 5, 12                                      # m; basis size; load steps
D = D_plane_stress(Material(E=70e9, nu=0.3))
MESHES = ((40, 4), (80, 8), (160, 8), (320, 16), (640, 16))


def num(k, v):
    NUM[k] = str(v)


def sci(x, d=0):
    m, e = f"{x:.{d}e}".split("e"); return f"${m}\\times10^{{{int(e)}}}$" if x else "0"


def count(n):
    return "{:,}".format(int(n)).replace(",", "\\,")


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", dpi=250); plt.close(fig)


def stored(name, run):
    f = CACHE / ("ch13_%s.json" % name)
    if not f.exists():
        f.write_text(json.dumps(run()))
    return json.loads(f.read_text())


def arr(ax, p, q, color=None, lw=2.4, style="-|>", size=16):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle=style, color=color or pal.INK, lw=lw, mutation_scale=size, shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------- the plate
class Plate:
    """Full solutions for twelve load steps, POD basis, and the three ways to compute the reduced force and tangent."""

    def __init__(self, nx, ny, r=R):
        m = rectangle_mesh(L, H, nx, ny); X = m.nodes; f = self.f = FESystem(m, el.Quad4PlaneStressTL(), thickness=T, sparse=True); f.batched = True; f.fix_dofs(np.flatnonzero(X[:, 0] < 1e-9), [0, 1]); tip = np.flatnonzero(X[:, 0] > L - 1e-9); f.add_nodal_force(tip, 1, 70e9 * T * H ** 3 / 12 * 3 * 0.7 / L ** 3); self.load = float(np.asarray(f.F)[2 * tip + 1].sum()); self.k = 2 * tip[0] + 1; self.levels = np.linspace(0, 1, STEPS + 1)[1:]
        t = time.perf_counter(); _, U = nls.solve_nonlinear_static(f, D, load_factors=self.levels, tol=1e-8, sparse_tangent=True, thickness=T); self.t_full = time.perf_counter() - t; self.U = np.asarray(U)[-STEPS:]; self.mesh, self.r = m, r; t = time.perf_counter(); A, s, _ = np.linalg.svd(self.U.T, full_matrices=False); self.t_svd = time.perf_counter() - t; self.V, self.s = A[:, :r], s / s[0]; self.dofs = np.stack([2 * m.elements, 2 * m.elements + 1], -1).reshape(len(m.elements), 8); self.F, self.Q = self.V.T @ np.asarray(f.F), self.V.T @ self.U.T

    def ef(self, e, u):
        return self.f.element_forces_local(e, u, D, vectorized=True, thickness=T)

    def et(self, e, u):
        return self.f.element_tangents_local(e, u, D, vectorized=True, thickness=T)

    def force(self, q):
        return self.V.T @ np.asarray(self.f.assemble_internal_force(self.V @ q, D, thickness=T))

    def tangent(self, q):
        return self.V.T @ (self.f.assemble_tangent_stiffness(self.V @ q, D, sparse=True, thickness=T) @ self.V)

    def matrix(self, Q):
        return ecsw_training_matrix_batched(self.V, self.V @ Q, self.dofs, self.ef)

    def ecsw(self, G, b, tol):
        w, info = ecsw_weights(G, b, tol=tol); return ECSW(self.V, self.dofs, None, w, None, info, elem_forces_fn=self.ef, elem_tangents_fn=self.et)

    def newton(self, force, tangent, levels, keep=None):
        q, out = np.zeros(self.r), []; self.its = 0
        for l in levels:
            for _ in range(40):
                g = force(q) - l * self.F; self.its += 1
                if keep is not None:
                    keep.append(q.copy())
                if np.linalg.norm(g) < 1e-8 * np.linalg.norm(self.F):
                    break
                q = q - np.linalg.solve(tangent(q), g)
            else:
                raise RuntimeError("no convergence")
            out.append(q.copy())
        return np.array(out)

    def tip(self, Q):
        return np.asarray(Q) @ self.V[self.k]


def exp_mesh():
    """Time of the three models on five meshes (one thread, single runs)."""
    def run():
        out = []
        for nx, ny in MESHES:
            p = Plate(nx, ny); t = time.perf_counter(); G, b = p.matrix(p.Q); tg = time.perf_counter() - t; t = time.perf_counter(); q = p.newton(p.force, p.tangent, p.levels); tp = time.perf_counter() - t; ref = p.U[:, p.k]; row = dict(nx=nx, ny=ny, n=len(p.f.free_dofs), ne=len(p.dofs), tip=ref[-1], full=p.t_full, svd=p.t_svd, G=tg, proj=tp, its=p.its, eproj=float(np.abs(p.tip(q) / ref - 1).max()), s=p.s[:8].tolist(), load=p.load, hyper={})
            for tol in (1e-2, 1e-4, 1e-6):
                t = time.perf_counter(); e = p.ecsw(G, b, tol); tw = time.perf_counter() - t; t = time.perf_counter(); q = p.newton(e.reduced_force, e.reduced_tangent, p.levels); th = time.perf_counter() - t; row["hyper"]["%g" % tol] = dict(n=e.n_selected, fit=tw, run=th, err=float(np.abs(p.tip(q) / ref - 1).max()))
            t = time.perf_counter(); e = p.ecsw(G, b, 1e-6); one = ECSW(p.V, p.dofs, lambda i, u: p.f.element_forces_local(np.array([i]), u[None], D, vectorized=True, thickness=T)[0], e.weights, lambda i, u: p.f.element_tangents_local(np.array([i]), u[None], D, vectorized=True, thickness=T)[0], e.info); t = time.perf_counter(); p.newton(one.reduced_force, one.reduced_tangent, p.levels); row["single"] = time.perf_counter() - t; out.append(row); print(row, flush=True)
        return out
    d = stored("mesh", run); a, z = d[2], d[-1]; h, hz = a["hyper"]["1e-06"], z["hyper"]["1e-06"]
    with open(TAB / "ch13_mesh.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}rrrrrrrr@{}}\n\\toprule\n\\shortstack[r]{free\\\\unknowns} & elements & \\shortstack[r]{full\\\\(s)} & \\shortstack[r]{projected\\\\(s)} & \\shortstack[r]{elements\\\\selected} & \\shortstack[r]{hyper-\\\\reduced (s)} & \\shortstack[r]{times faster\\\\than full} & \\shortstack[r]{error of\\\\the tip} \\\\\n\\midrule\n" + "".join(f"{count(q['n'])} & {count(q['ne'])} & {q['full']:.2f} & {q['proj']:.2f} & {q['hyper']['1e-06']['n']} & {q['hyper']['1e-06']['run']:.2f} & {q['full'] / q['hyper']['1e-06']['run']:.0f} & {sci(q['hyper']['1e-06']['err'])} \\\\\n" for q in d) + "\\bottomrule\n\\end{tabular}\n")
    num("chpN", count(a["n"])); num("chpNe", count(a["ne"])); num("chpFull", f"{a['full']:.1f}"); num("chpProj", f"{a['proj']:.1f}"); num("chpProjGain", f"{a['full'] / a['proj']:.1f}"); num("chpHyp", f"{h['run']:.2f}"); num("chpSel", h["n"]); num("chpHypErr", sci(h["err"])); num("chpProjErr", sci(a["eproj"])); num("chpIts", a["its"]); num("chpTip", f"{a['tip']:.2f}"); num("chpLoad", f"{a['load']:.0f}"); num("chpGain", f"{a['full'] / h['run']:.0f}"); num("chpMaxN", count(z["n"])); num("chpMaxGain", f"{z['full'] / hz['run']:.0f}"); num("chpMaxProjGain", f"{z['full'] / z['proj']:.1f}"); num("chpMaxFull", f"{z['full']:.0f}"); num("chpMaxHyp", f"{hz['run']:.2f}"); num("chpMaxSel", hz["n"]); num("chpMinSel", min(q["hyper"]["1e-06"]["n"] for q in d)); num("chpManySel", max(q["hyper"]["1e-06"]["n"] for q in d)); num("chpLoose", a["hyper"]["0.01"]["n"]); num("chpLooseErr", sci(a["hyper"]["0.01"]["err"]))
    off = a["G"] + h["fit"] + a["svd"]; num("chpOffG", f"{a['G']:.2f}"); num("chpOffFit", f"{h['fit']:.3f}"); num("chpOffSvd", f"{a['svd']:.3f}"); num("chpOffShare", f"{100 * a['full'] / (a['full'] + off):.0f}"); num("chpBreak", f"{int(np.ceil((a['full'] + off) / (a['full'] - h['run'])))}"); num("chpSingle", f"{a['single']:.1f}"); num("chpSingleSmall", f"{d[0]['single']:.1f}"); num("chpFullSmall", f"{d[0]['full']:.2f}"); num("chpSingFive", sci(a["s"][5])); num("chpSpeedMin", f"{d[0]['full'] / d[0]['hyper']['1e-06']['run']:.0f}")
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.0), layout="constrained"); n = [q["ne"] for q in d]; b = ax[0]; b.loglog(n, [q["full"] for q in d], "o-", color=GREY, label="full"); b.loglog(n, [q["proj"] for q in d], "s-", color=RED, label="projected, 5 unknowns"); b.loglog(n, [q["single"] for q in d], "^--", color=GOLD, label="hyper-reduced, one call per element"); b.loglog(n, [q["hyper"]["1e-06"]["run"] for q in d], "o-", color=BLUE, label="hyper-reduced, one call for all"); b.set(xlabel="elements in the mesh", ylabel="seconds, one thread", title="Twelve load steps", ylim=(0.02, 300)); b.legend(loc="upper left"); b = ax[1]
    b.plot(H * 0 + np.linspace(0, 1, STEPS + 1), np.r_[0, np.linspace(0, 1, STEPS + 1)[1:] * 0.7], ":", color=GREY, label="linear analysis"); p = plate(); lv = np.linspace(0, 1, STEPS + 1)[1:]; b.plot(np.r_[0, lv], np.r_[0, p.U[:, p.k]], "o", mfc="none", color="k", label="full"); G, bb = p.matrix(p.Q); e = p.ecsw(G, bb, 1e-6); f = np.linspace(0, 1, 41)[1:]; b.plot(np.r_[0, f], np.r_[0, p.tip(p.newton(e.reduced_force, e.reduced_tangent, f))], color=BLUE, label="hyper-reduced, %d elements" % e.n_selected); b.set(xlabel="load / largest load", ylabel="tip deflection (m)", title="Deflection"); b.legend(loc="upper left"); save(fig, "ch13_mesh.pdf"); num("chpLinear", f"{100 * (0.7 / a['tip'] - 1):.0f}")


_P = {}


def plate(nx=160, ny=8, r=R):
    if (nx, ny, r) not in _P:
        _P[nx, ny, r] = Plate(nx, ny, r)
    return _P[nx, ny, r]


# ---------------------------------------------------------------- theory checks
def exp_springs():
    """Three springs and one mode: the weights of the hand calculation against the package."""
    a = np.array([1.0, 2.0, 3.0]); q = np.linspace(-1, 1, 9); q = q[q != 0]; G = np.array([a * (a * v + 0.7 * (a * v) ** 3) for v in q]); w, _ = ecsw_weights(G, G.sum(axis=1), tol=1e-12); pairs = {(i, j): np.linalg.solve([[a[i] ** 2, a[j] ** 2], [a[i] ** 4, a[j] ** 4]], [14, 98]) for i, j in ((0, 1), (0, 2), (1, 2))}; num("chpSpringFit", sci(np.linalg.norm(G @ w - G.sum(axis=1)) / np.linalg.norm(G.sum(axis=1)))); num("chpSpringW", ", ".join(f"{v:.4f}" for v in w)); print("springs", w, pairs)


def exp_rank():
    p = plate(); rng = np.random.default_rng(0); out = []
    for r in (1, 2, 3):
        V = p.V[:, :r]; Q = np.abs(V.T @ p.U.T).max(axis=1)[:, None] * rng.uniform(-1, 1, (r, 80)); G, b = ecsw_training_matrix_batched(V, V @ Q, p.dofs, p.ef); s = np.linalg.svd(G, compute_uv=False); w, i = ecsw_weights(G, b, tol=1e-9); out.append([r, comb(r + 4, 4) - 1 - r, int((s > 1e-9 * s[0]).sum()), i["n_selected"], i["residual"]])
    G, b = p.matrix(p.Q); s = np.linalg.svd(G, compute_uv=False); num("chpRankEq", int((s > 1e-10 * s[0]).sum())); num("chpRows", G.shape[0]); num("chpRankOne", out[0][2]); num("chpRankOneSel", out[0][3]); num("chpRankOneRes", sci(out[0][4])); num("chpBoundFive", comb(9, 4) - 6); print("rank", out)
    with open(TAB / "ch13_rank.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}rrrr@{}}\n\\toprule\nmodes $r$ & bound of Equation~\\eqref{eq:hy-rank} & rank found & elements selected \\\\\n\\midrule\n" + "".join("%d & %d & %d & %d \\\\\n" % tuple(q[:4]) for q in out) + "\\bottomrule\n\\end{tabular}\n")


def exp_estimate():
    """Displacement error of the hyper-reduced model against the estimate from the force error; stiffness; states beyond the training; Newton iterates."""
    p = plate(); G, b = p.matrix(p.Q); held = np.array([0.29, 0.54, 0.79, 0.96]); qg = p.newton(p.force, p.tangent, held); E = {}; rows, low = [], []
    for tol in (1e-2, 1e-3, 1e-4, 1e-6):
        e = E[tol] = p.ecsw(G, b, tol); qh = p.newton(e.reduced_force, e.reduced_tangent, held); act = p.tip(qg - qh); est = np.array([np.linalg.solve(e.reduced_tangent(q), e.reduced_force(q) - p.force(q)) @ p.V[p.k] for q in qh]); rows.append([tol, e.n_selected, e.info["residual"], np.abs(act / p.tip(qg)).max(), np.abs(est / p.tip(qg)).max(), np.abs(est / act - 1).max()]); low.append(min(np.linalg.eigvalsh(e.reduced_tangent(q))[0] / np.linalg.eigvalsh(p.tangent(q))[0] for q in qg))
    with open(TAB / "ch13_estimate.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}rrrrr@{}}\n\\toprule\ntolerance $\\varepsilon$ & \\shortstack[r]{elements\\\\selected} & \\shortstack[r]{residual\\\\of the fit} & \\shortstack[r]{error of the tip,\\\\measured} & \\shortstack[r]{error of the tip,\\\\Equation~\\eqref{eq:hy-errq}} \\\\\n\\midrule\n" + "".join("$10^{%d}$ & %d & %s & %s & %s \\\\\n" % (round(np.log10(q[0])), q[1], sci(q[2], 1), sci(q[3], 2), sci(q[4], 2)) for q in rows) + "\\bottomrule\n\\end{tabular}\n")
    num("chpEstWorst", f"{100 * max(q[5] for q in rows):.1f}"); num("chpEigLow", f"{min(low):.2f}"); num("chpEigHigh", f"{max(low):.2f}"); one = np.zeros(len(p.dofs)); one[0] = 1.0; K = ECSW(p.V, p.dofs, None, one, None, {}, elem_forces_fn=p.ef, elem_tangents_fn=p.et).reduced_tangent(np.zeros(R)); w = np.linalg.eigvalsh(K); num("chpOneEl", int((w > 1e-9 * w[-1]).sum())); mid = np.flatnonzero(p.mesh.nodes[p.mesh.elements].mean(axis=1)[:, 0] > L - L / 160)[:1]; print("one element eig", w / w[-1])
    lv = np.array([0.5, 0.75, 1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0]); q = p.newton(p.force, p.tangent, np.r_[np.linspace(0.1, 0.4, 4), lv])[4:]; rel = lambda a, c: np.linalg.norm(a - c) / np.linalg.norm(c); err = [rel(E[1e-3].reduced_force(v), p.force(v)) for v in q]; ind = [rel(E[1e-3].reduced_force(v), E[1e-6].reduced_force(v)) for v in q]; num("chpOutOne", sci(err[2])); num("chpOutTwo", f"{100 * err[-1]:.0f}"); num("chpIndWorst", f"{100 * max(abs(a / c - 1) for a, c in zip(ind, err)):.0f}"); num("chpIndLoose", E[1e-3].n_selected); num("chpIndTight", E[1e-6].n_selected)
    # Newton iterates: training on equilibria, on equilibria and iterates; test at the iterates for other loads
    tr, te = [], []; p.newton(p.force, p.tangent, p.levels, tr); p.newton(p.force, p.tangent, held, te); tr, te = (np.array([v for v in z if np.linalg.norm(v) > 0]).T for z in (tr, te)); sets = {"equilibria": (G, b), "with iterates": p.matrix(np.c_[p.Q, tr])}; it = []
    for name, (g, c) in sets.items():
        for tol in (1e-2, 1e-3, 1e-4, 1e-6):
            e = p.ecsw(g, c, tol); it.append([name, tol, e.n_selected, max(rel(e.reduced_force(v), p.force(v)) for v in te.T), max(rel(e.reduced_force(v), p.force(v)) for v in qg)])
    print("iterates", it, tr.shape, te.shape); num("chpIterStates", tr.shape[1]); num("chpIterEq", sci(it[2][3], 1)); num("chpIterEqAtEq", sci(it[2][4], 1)); num("chpIterWith", sci(it[6][3], 1)); num("chpIterEqN", it[2][2]); num("chpIterWithN", it[6][2]); num("chpIterWithAtEq", sci(it[6][4], 1))
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.9), layout="constrained"); a = ax[0]; a.axvspan(0.5, 1.0, color="0.9", label="training"); a.semilogy(lv, err, "o-", color=RED, label="true error, %d elements" % E[1e-3].n_selected); a.semilogy(lv, ind, "k+", ms=13, mew=1.6, label="difference to %d elements" % E[1e-6].n_selected); a.set(xlabel="load / largest training load", ylabel="error of the reduced force", title="Beyond the training", ylim=(1e-5, 1)); a.legend(loc="lower right"); a = ax[1]
    for name, col, k in (("equilibria", RED, 0), ("with iterates", BLUE, 4)):
        z = it[k:k + 4]; a.semilogy([v[2] for v in z], [v[3] for v in z], "o-", color=col, label="trained on equilibria" if k == 0 else "and on iterates")
    a.set(xlabel="elements selected", title="Error at Newton iterates"); a.legend(); save(fig, "ch13_beyond.pdf")


def exp_energy():
    """Free vibration of the plate from its bent state, 3 modes, 160 elements: energy with the projected force, ECSW and DEIM, all trained on one vibration."""
    def run():
        from scipy.integrate import solve_ivp
        p = Plate(40, 4, 3); r = 3; f = p.f; f.assemble_mass(2700 * np.eye(2), thickness=T); M = p.V.T @ (f.M @ p.V); iM = np.linalg.inv(M); gx, gw = np.polynomial.legendre.leggauss(4); pot = lambda F, q: sum(0.5 * w * F((x + 1) / 2 * q) @ q for x, w in zip(gx, gw)); T1 = 2 * np.pi / np.sqrt(np.linalg.eigvals(iM @ p.tangent(np.zeros(r))).real.min()); y0 = np.r_[p.Q[:, -1], np.zeros(r)]; go = lambda F, n, k: solve_ivp(lambda t, y: np.r_[y[r:], -iM @ F(y[:r])], (0, n * T1), y0, method="DOP853", rtol=1e-8, atol=1e-12, t_eval=np.linspace(0, n * T1, k))
        Q = go(p.force, 1, 41).y[:r]; Fs = np.array([np.asarray(f.assemble_internal_force(p.V @ q, D, thickness=T)) for q in Q.T]).T; B = np.zeros_like(Fs); fr = np.asarray(f.free_dofs); B[fr] = Fs[fr]; G, b = p.matrix(Q); F, out = {"projected": (p.force, 160, 0.0)}, {}
        for tol in (1e-2, 1e-4):
            e = p.ecsw(G, b, tol); F["ECSW, %d elements" % e.n_selected] = (e.reduced_force, e.n_selected, 0.0)
        for n in (4, 8, 12):
            d = DEIM.from_snapshots(B, n_points=n); A = p.V.T @ d.interp; fn = lambda q, d=d, A=A: A @ np.asarray(f.assemble_internal_force(p.V @ q, D, thickness=T))[d.indices]; K = np.array([fn(1e-6 * x) / 1e-6 for x in np.eye(r)]).T; F["DEIM, %d points" % n] = (fn, len({i for i, g in enumerate(p.dofs) if set(g) & set(d.indices)}), float(np.linalg.norm(K - K.T) / np.linalg.norm(K)))
        for name, (fn, ne, asym) in F.items():
            o = go(fn, 5, 101); Y = o.y.T; true = [0.5 * y[r:] @ M @ y[r:] + pot(p.force, y[:r]) for y in Y]; own = [0.5 * y[r:] @ M @ y[r:] + pot(fn, y[:r]) for y in Y]; out[name] = dict(t=(o.t / T1).tolist(), tip=(Y[:, :r] @ p.V[p.k]).tolist(), true=true, own=own, ne=ne, asym=asym, ok=bool(o.status == 0)); print(name, o.status, len(Y), flush=True)
        return out
    d = stored("energy", run); names = list(d); fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.1), layout="constrained")
    for name, c, ls in zip(names, ("k", BLUE, BLUE, RED, RED, RED), ("-", "--", "-", ":", "--", "-")):
        q = d[name]
        for a, k in zip(ax, ("true", "tip")):
            y = np.array(q[k]) / (q[k][0] if k == "true" else 1); a.plot(q["t"][:len(y)], np.clip(y, -20, 20), ls, color=c, lw=3 if name == "projected" else 1.6, alpha=0.35 if name == "projected" else 1, label=name)
    ax[0].set(xlabel="time / first period", ylabel="energy / energy at the start", title="Energy of the free vibration", ylim=(0.75, 1.5)); ax[0].legend(loc="upper center", ncols=2, fontsize=10, handlelength=1.2, columnspacing=0.8, handletextpad=0.4, borderaxespad=0.3); ax[1].set(xlabel="time / first period", ylabel="tip deflection (m)", title="Motion", ylim=(-0.9, 0.9)); save(fig, "ch13_energy.pdf"); span = lambda v: np.ptp(v) / v[0]
    with open(TAB / "ch13_energy.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\nforce & \\shortstack[r]{elements\\\\touched} & \\shortstack[r]{asymmetry of\\\\the tangent} & \\shortstack[r]{change of\\\\its own energy} & \\shortstack[r]{change of the\\\\true energy} & \\shortstack[r]{largest error of\\\\the tip (m)} \\\\\n\\midrule\n")
        for name in names:
            q = d[name]; e = np.abs(np.array(q["tip"]) - np.array(d["projected"]["tip"])[:len(q["tip"])]).max(); ec = "DEIM" not in name; fh.write(f"{name} & {q['ne']} & {'0' if ec else sci(q['asym'])} & {sci(span(q['own'])) if ec else '--'} & {sci(span(q['true'])) if q['ok'] else 'grows'} & {('stopped' if not q['ok'] else sci(e, 1)) if name != 'projected' else '--'} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    num("chpEnOwn", sci(max(span(d[n]["own"]) for n in names if "ECSW" in n))); num("chpEnLoose", f"{100 * span(d[names[1]]['true']):.0f}"); num("chpEnStop", f"{d[names[3]]['t'][len(d[names[3]]['tip']) - 1]:.1f}"); num("chpEnEight", f"{100 * span(d[names[4]]['true']):.0f}"); num("chpEnTwelveEl", d[names[5]]["ne"]); num("chpEnTightEl", d[names[2]]["ne"])


def exp_floor():
    """Error of the whole field at four unseen loads: nearest state in the basis, projected model, hyper-reduced models of several tolerances, for 1 to 5 modes."""
    def run():
        lv = np.linspace(0, 1, 41)[1:]; ix = [11, 21, 31, 38]; p = plate(80, 4, R); _, U = nls.solve_nonlinear_static(p.f, D, load_factors=lv, tol=1e-9, sparse_tangent=True, thickness=T); full = np.asarray(U)[-40:][ix]; E = lambda Y: float(max(np.linalg.norm(y - u) / np.linalg.norm(u) for y, u in zip(Y, full))); out = {}
        for r in range(1, R + 1):
            p = plate(80, 4, r); lev = np.sort(np.unique(np.r_[p.levels, lv[ix]])); at = [int(np.argmin(abs(lev - v))) for v in lv[ix]]; go = lambda F, K: E((p.V @ p.newton(F, K, lev)[at].T).T); G, b = p.matrix(p.Q); fits = []
            for tol in 10.0 ** np.arange(-1, -9.6, -0.5):
                e = p.ecsw(G, b, tol)
                try:
                    fits.append([e.n_selected, go(e.reduced_force, e.reduced_tangent), float(tol)])
                except (RuntimeError, np.linalg.LinAlgError):
                    fits.append([e.n_selected, None, float(tol)])
            out[r] = dict(best=E((p.V @ (p.V.T @ full.T)).T), projected=go(p.force, p.tangent), fits=fits); print(r, out[r], flush=True)
        return out
    d = stored("floor", run); word = ("One", "Two", "Three", "Four", "Five")
    for r, w in zip(d, word):
        num("chpBest" + w, sci(d[r]["best"], 1)); num("chpProjE" + w, sci(d[r]["projected"], 1)); num("chpFac" + w, "%.0f" % (d[r]["projected"] / d[r]["best"])); z = [q for q in d[r]["fits"] if q[1] and q[1] < 1.1 * d[r]["projected"]]; num("chpFloorN" + w, min([q[0] for q in z], default=0))
    fig, a = plt.subplots(figsize=(6.6, 4.1), layout="constrained")
    for r, col in zip("2345", (GREY, GOLD, BLUE, RED)):
        z = sorted({q[0]: q[1] for q in d[r]["fits"] if q[1]}.items()); a.semilogy([q[0] for q in z], [q[1] for q in z], "o-", color=col, ms=5, label=r + " modes"); a.axhline(d[r]["projected"], color=col, ls="--", lw=1.2)
    a.set(xlabel="elements selected", ylabel="error of the displacement", ylim=(1e-8, 1)); a.legend(loc="upper right"); save(fig, "ch13_floor.pdf")


def exp_deim():
    """Interpolated force of the vibrating plate (3 modes): constant of the error bound, measured ratio, constants of random points, and the work on a closed path."""
    def run():
        from scipy.integrate import solve_ivp
        p = Plate(40, 4, 3); r = 3; f = p.f; f.assemble_mass(2700 * np.eye(2), thickness=T); M = p.V.T @ (f.M @ p.V); iM = np.linalg.inv(M); fr = np.asarray(f.free_dofs); T1 = 2 * np.pi / np.sqrt(np.linalg.eigvals(iM @ p.tangent(np.zeros(r))).real.min()); y0 = np.r_[p.Q[:, -1], np.zeros(r)]
        Q = solve_ivp(lambda t, y: np.r_[y[r:], -iM @ p.force(y[:r])], (0, T1), y0, method="DOP853", rtol=1e-8, atol=1e-12, t_eval=np.linspace(0, T1, 81)).y[:r]; S = np.zeros((len(p.V), 81))
        for i, q in enumerate(Q.T):
            S[fr, i] = np.asarray(f.assemble_internal_force(p.V @ q, D, thickness=T))[fr]
        tr, te = S[:, ::2], S[:, 1::2]; fine = solve_ivp(lambda t, y: np.r_[y[r:], -iM @ p.force(y[:r])], (0, T1), y0, method="DOP853", rtol=1e-10, atol=1e-13, t_eval=np.linspace(0, T1, 401)).y[:r]; k = 200 + int(np.argmin(np.linalg.norm(fine[:, 200:] - fine[:, :1], axis=0))); path = np.c_[fine[:, :k + 1], fine[:, :1]]; gap = float(np.linalg.norm(fine[:, k] - fine[:, 0]) / np.linalg.norm(fine[:, 0]))   # one period, closed by a straight piece
        gx, gw = np.polynomial.legendre.leggauss(4); q0 = p.Q[:, -1]; W0 = sum(0.5 * w * p.force((x + 1) / 2 * q0) @ q0 for x, w in zip(gx, gw)); work = lambda F: float(sum(0.5 * w * F((1 - x) / 2 * a + (1 + x) / 2 * b) @ (b - a) for a, b in zip(path.T[:-1], path.T[1:]) for x, w in zip(gx, gw)) / W0); rng = np.random.default_rng(0); Phi = np.linalg.svd(tr, full_matrices=False)[0]
        out = dict(rows=[], projected=work(p.force), ecsw=[], gap=gap, steps=k); G, b = p.matrix(Q[:, ::2])
        for tol in (1e-2, 1e-4):
            e = p.ecsw(G, b, tol); out["ecsw"].append([e.n_selected, work(e.reduced_force)])
        for n in (4, 6, 8, 10, 12, 16):
            d = DEIM.from_snapshots(tr, n_points=n); U = Phi[:, :n]; con = lambda i: float(1 / np.linalg.svd(U[i], compute_uv=False).min()); A = p.V.T @ d.interp; F = lambda q: A @ np.asarray(f.assemble_internal_force(p.V @ q, D, thickness=T))[d.indices]; e = np.array([[np.linalg.norm(d.interp @ g[d.indices] - g), np.linalg.norm(g - U @ (U.T @ g)), np.linalg.norm(g)] for g in te.T])
            out["rows"].append(dict(n=n, constant=con(d.indices), best=float((e[:, 1] / e[:, 2]).max()), error=float((e[:, 0] / e[:, 2]).max()), ratio=float((e[:, 0] / e[:, 1]).max()), random=[con(rng.choice(fr, n, replace=False)) for _ in range(200)], work=work(F))); print({k: v for k, v in out["rows"][-1].items() if k != "random"}, np.median(out["rows"][-1]["random"]), flush=True)
        return out
    d = stored("deim", run); print(d["projected"], d["ecsw"]); sel = [q for q in d["rows"] if q["n"] in (4, 8, 12, 16)]
    (TAB / "ch13_deim_v4.tex").write_text("\\begin{tabular}{@{}rrrrrr@{}}\n\\toprule\npoints & \\shortstack[r]{constant,\\\\points of DEIM} & \\shortstack[r]{constant,\\\\random points} & \\shortstack[r]{best error\\\\in $\\bm U$} & \\shortstack[r]{error of the\\\\interpolation} & \\shortstack[r]{work on the\\\\closed path} \\\\\n\\midrule\n" + "".join("%d & %.0f & %s & %s & %s & %s \\\\\n" % (q["n"], q["constant"], sci(np.median(q["random"])), sci(q["best"], 1), sci(q["error"], 1), ("%.0f\\,\\%%" % (100 * q["work"]) if abs(q["work"]) > 0.02 else sci(q["work"]))) for q in sel) + "\\bottomrule\n\\end{tabular}\n")
    num("chpDmCLo", "%.0f" % min(q["constant"] for q in d["rows"])); num("chpDmCHi", "%.0f" % max(q["constant"] for q in d["rows"])); num("chpDmRLo", "%.1f" % min(q["ratio"] for q in d["rows"])); num("chpDmRHi", "%.1f" % max(q["ratio"] for q in d["rows"])); num("chpDmEcsw", sci(max(abs(q[1]) for q in d["ecsw"])))


# ---------------------------------------------------------------- sketches
def fig_springs():
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.4), layout="constrained", width_ratios=[1.35, 1]); a = ax[0]
    for i, (l, c) in enumerate(zip((1, 2, 3), (pal.UPPER, pal.LOWER, pal.PINK))):
        y = 2.2 - 1.0 * i; a.add_patch(plt.Rectangle((-0.25, y - 0.3), 0.25, 0.6, fc=pal.STEEL, ec=pal.INK)); n = 7; t = np.linspace(0, 2.2 + 0.55 * l, 2 * n + 2); z = np.r_[0, [0.16 * (-1) ** k for k in range(2 * n)], 0]; a.plot(t, y + z, color=c, lw=3.5); a.plot(t[-1], y, "o", color=pal.INK, ms=8); arr(a, (2.2, y - 0.33), (2.2 + 0.55 * l, y - 0.33), pal.RED, 2.0, size=12); a.text(2.35 + 0.55 * l, y, "stretched by $%s q$" % ("" if l == 1 else l), va="center")
    a.plot([2.2, 2.2], [-0.35, 2.6], ":", color=pal.INK); a.set(xlim=(-0.4, 6.4), ylim=(-0.4, 2.8), title="Three springs that move in one mode"); a.axis("off"); a = ax[1]; q = np.linspace(0, 1, 60); f = lambda s: s + 0.7 * s ** 3; tot = sum(l * f(l * q) for l in (1, 2, 3)); a.plot(q, tot, color="k", lw=3, alpha=0.3, label="all three springs"); a.plot(q, 3.5 * f(q) + 7 / 6 * 3 * f(3 * q), "--", color=BLUE, label="3.5 and 7/6 times two"); a.plot(q, 14 / 9 * 3 * f(3 * q), color=RED, label="only the third, 14/9 times"); a.set(xlabel="amplitude $q$", title="Reduced force"); a.legend(); save(fig, "ch13_springs.pdf")


def main():
    CACHE.mkdir(exist_ok=True)
    for part in (fig_springs, exp_springs, exp_mesh, exp_rank, exp_estimate, exp_energy, exp_floor, exp_deim):
        if len(sys.argv) < 2 or part.__name__ in sys.argv[1:]:
            t = time.time(); part(); print(part.__name__, "%.0f s" % (time.time() - t), flush=True)
    if len(sys.argv) > 1:
        print(NUM); return
    (TAB / "numbers_ch13_plate.tex").write_text("% generated by scripts/ch13_assets.py -- do not edit\n" + "".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items())); print("wrote", len(NUM), "macros")


if __name__ == "__main__":
    main()
