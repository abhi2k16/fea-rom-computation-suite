# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch10_assets.py -- numbers, figures and tables of Chapter 14 (frequency-domain reduction, bounds, random load; file ch10 since version 3), version 4.

Two masses by hand; a panel with a damping layer (ch10_panel.py): bases, choice of frequencies, bound, second load, random shaking; the beam of
version 3: columns against solves, old and new bound, variance without a frequency grid.  Writes figures/ch10_*.pdf, tables/ch10_*_v4.tex and
tables/numbers_ch10_v4.tex (prefix cfd).  Opening figure and meshes: intro_pictures.py.  Run from the repository root (about 15 minutes the first
time, then cached; the reference solutions of the panel, 40 MB, stay in the temporary folder):
    OMP_NUM_THREADS=1 PYTHONPATH=fea_engine/src:rom_engine/src python packages_book/book_v4/scripts/ch10_assets.py [exp_panel ...]
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy.linalg as la
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BOOK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BOOK / "scripts"), str(BOOK.parents[1] / "rom_engine" / "examples")]

import ch10_panel as cp
import palette as pal                                                           # sketches; plots keep the colours of ch17_assets
from ch17_assets import BLUE, CACHE, FIG, GOLD, GREY, RED, TAB                    # also sets the figure style
from rom_engine import EnergyErrorBound, FrequencyROM, greedy_train_frequency_basis, real_columns

NUM = {}
FREQ = np.linspace(cp.F_LO, cp.F_HI, 99)
SOLVES, MODES = (3, 5, 7, 9, 11), 24


def num(k, v):
    NUM[k] = str(v)


def sci(x, d=0):
    if not x:
        return "0"
    m, e = f"{x:.{d}e}".split("e"); return f"${m}\\times10^{{{int(e)}}}$" if m != "1" or d else f"$10^{{{int(e)}}}$"


def count(n):
    return "{:,}".format(int(n)).replace(",", "\\,")


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", dpi=250); plt.close(fig)


def stored(name, run):
    f = CACHE / ("ch10_%s.json" % name)
    if not f.exists():
        f.write_text(json.dumps(run()))
    return json.loads(f.read_text())


def table(name, cols, head, rows):
    (TAB / name).write_text("\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n" % (cols, head, " \\\\\n".join(" & ".join(r) for r in rows)))


_P = {}


def panel():
    if not _P:
        _P["p"] = cp.Panel()
    return _P["p"]


def reference():
    """Full solutions at the 99 test frequencies for both loads, (99, n, 2)."""
    f = Path(tempfile.gettempdir()) / "ch10_reference.npy"
    if not f.exists() or not (CACHE / "ch10_sweep_time.json").exists():
        p = panel(); t = time.perf_counter(); X = np.array([p.solve(2 * np.pi * q, np.c_[p.shake, p.push]) for q in FREQ]); stored("sweep_time", lambda: (time.perf_counter() - t) / len(FREQ)); np.save(f, X)
    return np.load(f)


def even(n):
    return np.linspace(0, len(FREQ) - 1, n).round().astype(int).tolist()


# ---------------------------------------------------------------- the panel
def run_panel():
    p = panel(); X = reference(); om = 2 * np.pi * FREQ; K0 = p.K0; energy = lambda x: np.sqrt(np.einsum("ij,ij->i", x.conj(), (K0 @ x.T).T).real); x1, x2 = X[:, :, 0], X[:, :, 1]; n1, n2 = energy(x1), energy(x2); c = p.centre; peak = np.abs(x1 @ c).max(); out = dict(n=p.n)
    base = EnergyErrorBound(p.parts, cp.theta, real_columns(x1[:1].T), p.shake, K0); fac = base.factor; wm, P0 = p.modes(60); out["modes"] = (wm / 2 / np.pi).tolist()

    def model(V, F=None, bound=False, m=MODES):
        return EnergyErrorBound(p.parts, cp.theta, V, p.shake if F is None else F, K0, factor=fac, **(dict(modes=P0[:, :m], omega_next=wm[m]) if bound else {}))

    def test(e, x=x1, n=n1):
        Y = np.array([e.V @ e.solve(w) for w in om]); d = energy(Y - x); a = np.abs(om ** 2 * (Y @ c) - cp.G_ACC); b = np.abs(om ** 2 * (x @ c) - cp.G_ACC)
        return dict(cols=e.V.shape[1], state=(d / n).tolist(), centre=float(np.abs((Y - x) @ c).max() / np.abs(x @ c).max()), rms=float(abs(np.sqrt((a ** 2).sum() / (b ** 2).sum()) - 1)))
    snap = lambda i, x=x1: real_columns(x[i].T)
    # modes with the polymer at its state at 180 Hz (first peak) and at 500 Hz
    for tag, f in (("a", 180.0), ("b", 500.0)):
        K = (p.Ke + cp.modulus(2 * np.pi * f).real * p.Kv).tocsr(); w, P = p.modes(40, K)
        for k in (10, 18, 40):
            out["modes_%s_%d" % (tag, k)] = test(model(P[:, :k]))
        if tag == "b":
            for k in (10, 18):
                from rom_engine.frequency import sparse_factor
                lu = sparse_factor(K); out["static_%d" % k] = test(model(np.c_[P[:, :k], lu.solve(p.shake), lu.solve(np.asarray(p.Kv @ P[:, :k]))]))
    # damping ratio of each mode from its share of strain energy, modulus at its own frequency (modal strain energy method)
    K = (p.Ke + cp.modulus(2 * np.pi * 500).real * p.Kv).tocsr(); w, P = p.modes(40, K); Y = np.zeros_like(x1); Er = cp.modulus(2 * np.pi * 500).real; eta = []
    for j in range(40):
        s = P[:, j] @ (p.Kv @ P[:, j]); q = w[j]
        for _ in range(20):
            k = w[j] ** 2 + (cp.modulus(q).real - Er) * s; q = np.sqrt(k)
        eta.append(cp.modulus(q).imag * s / k); Y += np.outer((P[:, j] @ p.shake) / (k * (1 + 1j * eta[-1]) - om ** 2), P[:, j])
    a = np.abs(om ** 2 * (Y @ c) - cp.G_ACC); b = np.abs(om ** 2 * (x1 @ c) - cp.G_ACC); out["mse"] = dict(centre=float(np.abs((Y - x1) @ c).max() / peak), rms=float(np.sqrt((a ** 2).sum() / (b ** 2).sum()) - 1), eta=eta[:12], state=(energy(Y - x1) / n1).tolist(), curve=np.abs(Y @ c).tolist())
    # choice of the frequencies
    picks = {"even": {n: even(n) for n in SOLVES}}
    for tag, ind in (("residual", "residual"), ("hier", "hierarchical")):
        h = stored("picks_" + tag, lambda: greedy_train_frequency_basis(om, None, None, p.shake, components=p.parts, theta_func=cp.theta, K_ref=K0, real=True, indicator=ind, tol=1e-14, max_modes=max(SOLVES))[1])
        s = even(3) + [int(np.argmin(abs(om - q[0]))) for q in h]; picks[tag] = {n: s[:n] for n in SOLVES}; out["order_" + tag] = FREQ[s[:max(SOLVES)]].tolist()
    for tag, d in picks.items():
        for n, i in d.items():
            out["%s_%d" % (tag, n)] = dict(test(model(snap(i))), freq=FREQ[i].tolist())
    # residual, Euclidean residual and bound
    for n in SOLVES:
        V = snap(picks["residual"][n]); e = model(V); r = [e.residual(w) for w in om]; Y = np.array([e.V @ e.solve(w) for w in om]); d = energy(Y - x1)
        R = np.array([np.linalg.norm(p.shake - p.matrix(w) @ y) for w, y in zip(om, Y)]); d2 = np.linalg.norm(Y - x1, axis=1)
        b = model(V, bound=True); Z = np.array([b.V @ b.solve(w) for w in om]); db = energy(Z - x1)
        out["est_%d" % n] = dict(err=d.tolist(), res=r, res2=R.tolist(), err2=d2.tolist(), size=n1.tolist(), cols=b.V.shape[1], berr=db.tolist(), bound=[b.bound(w) for w in om], bres=[b.residual(w) for w in om])
    for m in (14, 18, 24, 40, 59):
        b = model(snap(picks["residual"][9]), bound=True, m=m); Z = np.array([b.V @ b.solve(w) for w in om]); q = np.array([b.bound(w) for w in om]) / energy(Z - x1); g = np.setdiff1d(np.arange(99), picks["residual"][9]); out["m_%d" % m] = dict(next=wm[m] / 2 / np.pi, cols=b.V.shape[1], med=float(np.median(q[g])), hi=float(np.max(q[g])), lo=float(np.min(q[g])), finite=int(np.isfinite(q).sum()), err=float((energy(Z - x1) / n1).max()))
    # second load
    i = picks["residual"][9]; V, V2 = snap(i), np.c_[snap(i), snap(i, x2)]; out["other"] = test(model(V, p.push), x2, n2); out["both"] = test(model(V2, p.push), x2, n2); out["both_shake"] = test(model(V2)); e = model(V, p.push); out["other_est"] = [e.residual(w) / e.energy(w) for w in om]; out["push9"] = test(model(snap(i, x2), p.push), x2, n2)
    # random shaking, 0.04 g^2/Hz: acceleration of the centre, on a fine grid with the reduced model; bound of the RMS
    fine = np.linspace(cp.F_LO, cp.F_HI, 4901); S = 0.04; acc = lambda e, ff: np.array([1.0 - (2 * np.pi * f) ** 2 * (c @ e.V @ e.solve(2 * np.pi * f)) / cp.G_ACC for f in ff]); lu = fac; dual = float(np.sqrt(c @ lu.solve(c)))
    for n in SOLVES:
        e = model(snap(picks["residual"][n]), bound=True); H = acc(e, fine); d = np.array([(2 * np.pi * f) ** 2 * dual * e.bound(2 * np.pi * f) / cp.G_ACC for f in fine[::10]]); out["rms_%d" % n] = [float(np.sqrt(np.trapezoid(S * abs(H) ** 2, fine))), float(np.sqrt(np.trapezoid(S * d ** 2, fine[::10])))]
    out["fine"] = [fine.tolist(), (S * abs(H) ** 2).tolist()]
    H = acc(e, FREQ); full = 1.0 - om ** 2 * (x1 @ c) / cp.G_ACC; out["acc_check"] = float(np.abs(H - full).max() / np.abs(full).max()); out["accgrid"] = [float(np.sqrt(np.trapezoid(S * abs(full) ** 2, FREQ)))]
    # cost
    b = model(snap(picks["residual"][9]), bound=True); t = time.perf_counter(); [b.solve(w) for w in om]; out["t_solve"] = (time.perf_counter() - t) / 99; t = time.perf_counter(); [b.bound(w) for w in om]; out["t_bound"] = (time.perf_counter() - t) / 99
    t = time.perf_counter(); model(snap(picks["residual"][9]), bound=True); out["t_off"] = time.perf_counter() - t; t = time.perf_counter(); p.modes(MODES + 1); out["t_modes"] = time.perf_counter() - t; out["centre"] = np.abs(x1 @ c).tolist(); out["cols9"] = b.V.shape[1]
    return out


# ---------------------------------------------------------------- the beam of version 3
def run_beam():
    from greedy_frequency_training import build_damped_cantilever
    from rom_engine.scm import SingularValueLowerBound, certified_error_bound
    from rom_engine.scm_lp import LPSingularValueLowerBound
    from rom_engine.scm_lp import certified_error_bound as lp_bound
    s, al, be = build_damped_cantilever(n=20); fr, n = s.free_dofs, s.n_dof; K, M, C = (a[np.ix_(fr, fr)] for a in (s.K, s.M, s.C)); F = np.zeros(n); F[n - 2] = 1000.0; F = F[fr]; lam, P = la.eigh(K, M); w = np.sqrt(lam); w1 = w[0]; ray = (al, be); pool = np.linspace(0.1, 20, 400) * w1
    om = np.r_[np.linspace(0.1, 20, 200) * w1, [wi * x for wi in w[:3] for x in np.linspace(0.98, 1.02, 41)]]; full = np.array([np.linalg.solve(K - q * q * M + 1j * q * C, F + 0j) for q in om]); out = dict(n=len(fr), f1=w1 / 2 / np.pi, number=len(om)); parts, theta = [M, C, K], lambda q: np.array([-q * q, 1j * q, 1.0])
    rel = lambda V: max(np.linalg.norm(FrequencyROM.from_MCK(M, K, V, rayleigh=ray).frequency_response([q], F)[0] - x) / np.linalg.norm(x) for q, x in zip(om, full))
    from rom_engine import build_pod_basis_from_frf_snapshots as build
    g, _ = greedy_train_frequency_basis(pool, M, K, F, rayleigh=ray, n_seed=3, tol=1e-12, max_modes=5); u = lambda k: np.linspace(0.1, 20, k) * w1
    out["solves"] = dict(greedy5=rel(g.V), even5=rel(build(u(5), M, K, F, C=C, n_modes=5).V), **{"split%d" % k: rel(build(u(k), M, K, F, C=C, real=True).V) for k in (2, 3, 4, 5)}, **{"complex%d" % k: rel(build(u(k), M, K, F, C=C, n_modes=k).V) for k in (2, 3, 4)})
    # one model, three bounds: 3 modes and one full solve
    V = np.c_[P[:, :3], real_columns(np.linalg.solve(K - (10 * w1) ** 2 * M + 10j * w1 * C, F + 0j)[:, None])]; est = EnergyErrorBound(parts, theta, V, F, K, modes=P[:, :3], omega_next=w[3]); en = lambda x: np.sqrt((x.conj() @ (K @ x)).real); size = np.array([en(x) for x in full]); size2 = np.linalg.norm(full, axis=1); Y = np.array([est.V @ est.solve(q) for q in om])
    e = np.array([en(d) for d in full - Y]); e2 = np.linalg.norm(full - Y, axis=1); d = np.array([est.bound(q) for q in om]); r = np.array([est.residual(q) for q in om]); ok = e > 1e-9 * size; q3 = lambda v: [float(np.min(v)), float(np.median(v)), float(np.max(v))]
    out["new"] = dict(cols=est.V.shape[1], finite=int(np.isfinite(d).sum()), used=int(ok.sum()), ratio=q3((d / e)[ok]), res=q3((r / e)[ok]), worst=float((e / size).max()), next=w[3] / w1)
    rom = FrequencyROM.from_MCK(M, K, est.V, rayleigh=ray); grid = om[:200]; cand = np.linspace(0.1, 20, 300) * w1
    for tag, cls, fn in (("lip", SingularValueLowerBound, certified_error_bound), ("lp", LPSingularValueLowerBound, lp_bound)):
        b = cls.from_affine(rom.affine); b.greedy_train(cand, tol=0.05, max_references=15); v = np.array([fn(rom, b, q, F) for q in grid]); h = np.isfinite(v); out[tag] = dict(finite=int(h.sum()), med=float(np.median((v / e2[:200])[h])), x=(grid[h] / w1).tolist(), y=(v / size2[:200])[h].tolist())
    ex = np.array([rom.residual_norm(q, F) / np.linalg.svd(K - q * q * M + 1j * q * C, compute_uv=False)[-1] for q in grid]); out["exact"] = q3(ex / e2[:200]); out["curve"] = dict(x=(grid / w1).tolist(), err=(e / size)[:200].tolist(), new=(d / size)[:200].tolist(), err2=(e2 / size2)[:200].tolist(), exact=(ex / size2[:200]).tolist())
    # variance of the tip for a flat spectrum: grid against Lyapunov equation of the lowest modes; output error
    gm = P.T @ F; H = lambda f: np.array([np.sum(gm * gm / 1000 / (lam - q * q + 1j * q * (al + be * lam))) for q in 2 * np.pi * f]); lo, hi = 0.1 * w1 / 2 / np.pi, 20 * w1 / 2 / np.pi
    out["grid"] = {str(N): float(np.sqrt(np.trapezoid(abs(H(f)) ** 2, f))) for N in (1500, 3000, 6000, 200000) for f in [np.linspace(lo, hi, N)]}
    for k in (1, 3):
        A = np.block([[np.zeros((k, k)), np.eye(k)], [-np.diag(lam[:k]) / w1 ** 2, -np.diag(al + be * lam[:k]) / w1]]); B = np.r_[np.zeros(k), gm[:k] / w1 ** 1.5][:, None]; Q = la.solve_continuous_lyapunov(A, -B @ B.T); c = np.r_[gm[:k] / 1000, np.zeros(k)]; out["lyap_%d" % k] = float(np.sqrt(c @ Q @ c / 2))
    out["tip"], out["state"] = float(np.median(np.abs((Y - full) @ F) / np.abs(full @ F))), float(np.median(e / size))
    return out


def exp_hand():
    """Two masses, soft spring to the wall, stiff spring between them; basis: both move together."""
    F = np.array([0.0, 1.0]); V = np.ones((2, 1)); w2 = 0.2; rows = []
    for kap, tag in ((1e2, "A"), (1e4, "B")):
        K = np.array([[1 + kap, -kap], [-kap, kap]]); A = K - w2 * np.eye(2); x = np.linalg.solve(A, F); q = np.linalg.solve(V.T @ A @ V, V.T @ F); y = V @ q; r = F - A @ y; e = x - y; n2, ne = np.linalg.norm(e), np.sqrt(e @ K @ e); r2, re = np.linalg.norm(r), np.sqrt(r @ np.linalg.solve(K, r)); s = np.linalg.svd(A, compute_uv=False)[-1]
        rows.append(["$%s$" % ("10^2" if tag == "A" else "10^4"), "%.4f" % n2 if kap < 1e3 else sci(n2, 2), "%.2f" % r2, "%.0f" % (r2 / s / n2) if tag == "A" else count(round(r2 / s / n2, -2)), "%.4f" % ne, "%.4f" % re, "%.4f" % (re / ne)])
        if tag == "A":
            num("cfdHq", "%.3f" % q[0]); num("cfdHx", "(%.3f,\\ %.3f)" % tuple(x)); num("cfdHr", "(%.3f,\\ %.3f)" % tuple(r)); num("cfdHen", "%.3f" % ne); num("cfdHren", "%.3f" % re); num("cfdHs", "%.2f" % s)
        num("cfdHb" + tag, count(round(r2 / s / n2, -2 if tag == "B" else 0))); num("cfdHratio" + tag, "%.3f" % (re / ne))
    table("ch10_hand_v4.tex", "@{}rrrrrrr@{}", r"$\kappa$ & $\|\bm e\|_2$ & $\|\bm\rho\|_2$ & bound / error & $\|\bm e\|_K$ & $\|\bm\rho\|_{K^{-1}}$ & ratio", rows)


def q3(v):
    return float(np.min(v)), float(np.median(v)), float(np.max(v))


def run_refine():
    """Change of the full solutions at 110 and 130 Hz by three steps of iterative refinement, relative, energy norm."""
    p = panel(); X = reference(); out = []; n = lambda v: float(np.sqrt((v.conj() @ (p.K0 @ v)).real))
    for q in (110.0, 130.0):
        w = 2 * np.pi * q; A = p.matrix(w); x = X[int(np.argmin(abs(FREQ - q))), :, 0]; lu = cp.sparse_factor(A); y = x
        for _ in range(3):
            y = y + lu.solve(p.shake - A @ y)
        out.append(n(y - x) / n(x))
    return out


def exp_panel():
    r = stored("refine", run_refine); num("cfdRefA", sci(r[0])); num("cfdRefB", sci(r[1])); o = stored("panel", run_panel); f = np.array(FREQ); W = {3: "Three", 5: "Five", 7: "Seven", 9: "Nine", 11: "Eleven"}
    for k, v in dict(N=count(o["n"]), Nf=len(FREQ), ModesIn=sum(m < cp.F_HI for m in o["modes"]), Mk=MODES, Next=count(round(o["modes"][MODES], -1)), T="%.1f" % stored("sweep_time", dict), Ton="%.2f" % (1e3 * o["t_solve"]), Tbound="%.0f" % (1e3 * o["t_bound"]), Toff="%.0f" % o["t_off"], Tmodes="%.0f" % o["t_modes"], ColsN=o["residual_9"]["cols"], ColsB=o["cols9"], FirstHz="%.0f" % o["modes"][0]).items():
        num("cfd" + k, v)
    num("cfdSweep", "%.0f" % (len(FREQ) * stored("sweep_time", dict) / 60)); num("cfdElo", "%.1f" % cp.modulus(2 * np.pi * cp.F_LO).real); num("cfdEhi", "%.0f" % cp.modulus(2 * np.pi * cp.F_HI).real); lo, hi = (cp.modulus(2 * np.pi * v) for v in (cp.F_LO, cp.F_HI)); num("cfdLlo", "%.1f" % (lo.imag / lo.real)); num("cfdLhi", "%.1f" % (hi.imag / hi.real)); num("cfdEtaLo", "%.0f" % (100 * min(o["mse"]["eta"]))); num("cfdEtaHi", "%.0f" % (100 * max(o["mse"]["eta"])))
    row = lambda name, d, solves: [name, solves, "%d" % d["cols"], sci(max(d["state"])) if max(d["state"]) < 0.05 else "%.2f" % max(d["state"]), sci(d["centre"]) if d["centre"] < 0.05 else "%.2f" % d["centre"], sci(d["rms"]) if d["rms"] < 5e-3 else "%.3f" % d["rms"]]
    rows = [row("18 modes, stiffness at 500 Hz", o["modes_b_18"], "--"), row("40 modes, stiffness at 500 Hz", o["modes_b_40"], "--"), row("18 modes with static answers", o["static_18"], "--"), row("5 frequencies, evenly spaced", o["even_5"], "5"), row("9 frequencies, evenly spaced", o["even_9"], "9"), row("9 frequencies, chosen by the residual", o["residual_9"], "9")]
    table("ch10_bases_v4.tex", "@{}lrrrrr@{}", "Basis & solves & columns & whole field & centre & rms", rows)
    for t, k in (("Meighteen", "modes_b_18"), ("Mforty", "modes_b_40"), ("Mstat", "static_18"), ("Ev", "even_9"), ("Re", "residual_9"), ("Hi", "hier_9"), ("Other", "other"), ("Both", "both"), ("BothS", "both_shake"), ("Push", "push9")):
        d = o[k]; m = max(d["state"]); num("cfd" + t, sci(m) if m < 0.05 else "%.0f\\,\\%%" % (100 * m)); num("cfd" + t + "C", sci(d["centre"]) if d["centre"] < 0.05 else "%.0f\\,\\%%" % (100 * d["centre"])); num("cfd" + t + "Med", sci(np.median(d["state"])) if np.median(d["state"]) < 0.05 else "%.0f\\,\\%%" % (100 * np.median(d["state"])))
    num("cfdBothCols", o["both"]["cols"]); num("cfdMseC", "%.0f" % (100 * o["mse"]["centre"])); num("cfdMseR", "%.1f" % (100 * abs(o["mse"]["rms"]))); num("cfdOtherEst", "%.2f" % np.median(o["other_est"])); num("cfdOrder", ", ".join("%.0f" % v for v in o["order_residual"][3:9])); num("cfdOrderHi", ", ".join("%.0f" % v for v in o["order_hier"][3:9]))
    ratio = [max(o["even_%d" % n]["state"]) / max(o["residual_%d" % n]["state"]) for n in (5, 7, 9, 11)]; num("cfdGainFive", "%.1f" % ratio[0]); num("cfdGainLo", "%.0f" % min(ratio[1:])); num("cfdGainHi", "%.0f" % max(ratio[1:])); num("cfdGainMed", "%.1f" % (np.median(o["residual_9"]["state"]) / np.median(o["even_9"]["state"])))
    # residual and bound
    rows, allr, alle = [], [], []
    for n in SOLVES:
        e = o["est_%d" % n]; a = {k: np.array(v) for k, v in e.items() if isinstance(v, list)}; g = h = ~np.isin(np.round(f, 6), np.round(o["residual_%d" % n]["freq"], 6)); r, b, u = a["res"][g] / a["err"][g], a["bound"][h] / a["berr"][h], a["res2"][g] / a["err2"][g]; rows.append(["%d" % n, "%d" % e["cols"], sci((a["berr"] / a["size"]).max(), 1), sci((a["bound"] / a["size"]).max(), 1), "%.1f / %.1f / %.1f" % q3(b), "%.2f / %.2f / %.2f" % q3(r), "%s to %s" % (count(round(u.min())), count(round(u.max(), -1)))]); allr.append(r); alle.append(b); num("cfdFin" + W[n], int(np.isfinite(a["bound"]).sum())); num("cfdBnd" + W[n], sci((a["bound"] / a["size"]).max())); num("cfdBerr" + W[n], sci((a["berr"] / a["size"]).max())); num("cfdRms" + W[n], "%.2f" % o["rms_%d" % n][0])
        d = o["rms_%d" % n][1]; num("cfdDrms" + W[n], ("%.1f" % d) if d > 1 else ("%.2f" % d) if d > 0.05 else sci(d)); print(n, r.min(), b.min(), len(b))
    table("ch10_bound_v4.tex", "@{}rrrrrrr@{}", r"solves & columns & \shortstack[r]{largest\\error} & \shortstack[r]{largest\\bound} & bound / error & residual / error & \shortstack[r]{residual / error,\\Euclidean}", rows)
    al = np.concatenate(alle); num("cfdPmed", "%.1f" % min(np.median(b) for b in alle)); num("cfdPmedHi", "%.1f" % max(np.median(b) for b in alle)); num("cfdPhi", "%.0f" % al.max()); ar = np.concatenate(allr); num("cfdRlo", "%.1f" % ar.min()); num("cfdRhi", "%.1f" % ar.max())
    for m, t in ((14, "Lo"), (18, "Mid"), (59, "Hi")):
        d = o["m_%d" % m]; num("cfdM%sN" % t, m); num("cfdM%sF" % t, d["finite"]); num("cfdM%sNext" % t, count(round(d["next"], -1))); num("cfdM%sMed" % t, "%.1f" % d["med"])
    num("cfdBreak", "%.0f" % (9 + (o["t_off"] + o["t_modes"]) / stored("sweep_time", dict)))
    # figures
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained"); a = ax[0]
    for k, lab, c, ls in (("modes_b_40", "40 modes", RED, "-"), ("static_18", "18 modes, static answers", GOLD, "-"), ("residual_9", "9 full solves", BLUE, "-")):
        a.semilogy(f, o[k]["state"], ls, color=c, label="%s: %d columns" % (lab, o[k]["cols"]))
    a.set(xlabel="frequency (Hz)", ylabel="relative error of the field", ylim=(1e-14, 60), title="One basis for the whole band"); a.legend(loc="lower left", fontsize=11); a = ax[1]; nn = list(SOLVES)
    for k, lab, c, mk in (("even", "evenly spaced", GREY, "s"), ("hier", "change of the model", GOLD, "^"), ("residual", "residual", BLUE, "o")):
        a.semilogy(nn, [max(o["%s_%d" % (k, n)]["state"]) for n in nn], mk + "-", color=c, label=lab)
    a.set(xlabel="full solves", ylabel="largest error in the band", xticks=nn, title="Where to solve"); a.legend(); save(fig, "ch10_solves.pdf")
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained", sharey=True)
    for a, n in zip(ax, (5, 9)):
        e = o["est_%d" % n]; s = np.array(e["size"]); a.semilogy(f, np.array(e["bound"]) / s, color=RED, label="bound"); a.semilogy(f, np.array(e["berr"]) / s, color=BLUE, lw=2, label="true error"); a.semilogy(f, np.array(e["bres"]) / s, ":", color=GOLD, lw=2, label="residual"); q = o["residual_%d" % n]["freq"]; a.plot(q, [2e-13] * n, "^", color=GREY, ms=8, clip_on=False); a.set(xlabel="frequency (Hz)", title="%d full solves" % n, ylim=(2e-13, 3))
    ax[0].set_ylabel("relative to the size of the field"); ax[0].legend(loc="lower left", bbox_to_anchor=(0.0, 0.08)); save(fig, "ch10_bound.pdf")
    x, y = map(np.array, o["fine"]); fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8), layout="constrained", width_ratios=[1.25, 1]); ax[0].semilogy(x, y, color=BLUE, label="centre of the panel"); ax[0].axhline(0.04, color=GREY, ls="--", label="shaker"); ax[0].set(xlabel="frequency (Hz)", ylabel="spectrum (g$^2$/Hz)", title="Acceleration"); ax[0].legend(loc="upper right"); ax[1].semilogy(nn, [o["rms_%d" % n][1] for n in nn], "o-", color=RED, label="bound of the error"); ref = o["rms_11"][0]; ax[1].semilogy(nn[:-1], [abs(o["rms_%d" % n][0] - ref) for n in nn[:-1]], "s-", color=BLUE, label="change against 11 solves"); ax[1].axhline(ref, color=GREY, ls="--"); ax[1].text(7.2, 1.6 * ref, "rms, %.1f g" % ref, color="0.35", ha="left"); ax[1].set(xlabel="full solves", ylabel="rms acceleration (g)", xticks=nn, title="Error of the rms", ylim=(1e-11, 3e2)); ax[1].legend(loc="lower left"); save(fig, "ch10_random.pdf"); num("cfdFine", count(len(x))); num("cfdGain", "%.0f" % (ref / np.sqrt(0.04 * (cp.F_HI - cp.F_LO)))); num("cfdIn", "%.1f" % np.sqrt(0.04 * (cp.F_HI - cp.F_LO))); num("cfdShare", "%.0f" % (100 * np.trapezoid(y[x < 220], x[x < 220]) / np.trapezoid(y, x)))


def run_cancel():
    """Forty modes (polymer at its state at 500 Hz) at two peaks: acceleration of the centre and loss factor of the shape, full and reduced."""
    p = panel(); w, P = p.modes(40, (p.Ke + cp.modulus(2 * np.pi * 500.0).real * p.Kv).tocsr()); e = EnergyErrorBound(p.parts, cp.theta, P[:, :40], p.shake, p.K0); out = {}
    for f in (160.0, 700.0):
        q = 2 * np.pi * f; E = cp.modulus(q); s = []
        for x in (p.solve(q, np.c_[p.shake])[:, 0], e.V @ e.solve(q)):
            v = (x.conj() @ (p.Kv @ x)).real; s.append([float(abs(1.0 - q * q * (x @ p.centre) / cp.G_ACC)), float(E.imag * v / ((x.conj() @ (p.Ke @ x)).real + E.real * v))])
        out["%.0f" % f] = s
    return out


def exp_cancel():
    o = stored("cancel", run_cancel); (f1, m1), (f2, m2) = o["160"], o["700"]; print("full, 40 modes: acceleration, loss factor", o)
    num("cfdCanF", "%.1f" % f1[0]); num("cfdCanM", "%.1f" % m1[0]); num("cfdCanFh", "%.1f" % f2[0]); num("cfdCanMh", "%.1f" % m2[0])
    q = stored("panel", run_panel); num("cfdHierSeven", "%.0f" % (max(q["even_7"]["state"]) / max(q["hier_7"]["state"]))); num("cfdHierEleven", "%.0f" % (max(q["even_11"]["state"]) / max(q["hier_11"]["state"]))); print({k: v for k, v in NUM.items()})


def exp_beam():
    o = stored("beam", run_beam); s = o["solves"]
    for k, v in dict(Bn=o["n"], Bgreedy=sci(s["greedy5"], 1), Beven=sci(s["even5"], 1), Bsplit=sci(s["split3"], 1), Bsplitfour=sci(s["split4"], 1), Bcomplex="%.1f" % s["complex3"], Bcfour=sci(s["complex4"], 1), Bnum=o["number"], Bfin=o["new"]["finite"], Bmed="%.2f" % o["new"]["ratio"][1], Bmax="%.2f" % o["new"]["ratio"][2], Brlo="%.2f" % o["new"]["res"][0], Bworst=sci(o["new"]["worst"]), Lip=o["lip"]["finite"], Lp=o["lp"]["finite"], LpMed=count(round(o["lp"]["med"], -2)), LipMed=count(round(o["lip"]["med"], -2)), Exact=count(round(o["exact"][1], -1)), Tip=sci(o["tip"]), State=sci(o["state"]), Gone="%.1f" % (100 * abs(o["grid"]["1500"] / o["grid"]["200000"] - 1)), Gtwo="%.1f" % (100 * abs(o["grid"]["3000"] / o["grid"]["200000"] - 1)), Lone="%.2f" % (100 * abs(o["lyap_1"] / o["grid"]["200000"] - 1)), Lthree="%.2f" % (100 * abs(o["lyap_3"] / o["grid"]["200000"] - 1))).items():
        num("cfd" + k, v)
    q = o["curve"]; x = q["x"]; fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained", sharey=True)
    ax[0].semilogy(x, q["exact"], color=GOLD, label="bound with the exact $\\sigma_{min}$"); ax[0].semilogy(o["lp"]["x"], o["lp"]["y"], "^", color=RED, ms=5, label="bound from a linear program"); ax[0].semilogy(x, q["err2"], color=BLUE, lw=2, label="true error"); ax[0].set(xlabel=r"$\omega/\omega_1$", ylabel="relative error", title="Euclidean norm", ylim=(1e-9, 1e4)); ax[0].legend(loc="upper left", fontsize=11)
    ax[1].semilogy(x, q["new"], color=RED, lw=3.5, alpha=0.5, label="bound"); ax[1].semilogy(x, q["err"], color=BLUE, lw=1.6, label="true error"); ax[1].set(xlabel=r"$\omega/\omega_1$", title="Energy norm"); ax[1].legend(loc="upper left", fontsize=11); save(fig, "ch10_norms.pdf")


def sketches():
    """How a constrained layer works; modulus of the polymer; the two masses."""
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7), layout="constrained", width_ratios=[1.35, 1]); a = ax[0]; a.axis("off"); a.set(xlim=(-5.4, 5.6), ylim=(-0.5, 5.9)); s = np.linspace(-4.4, 4.4, 60)
    for y0, slip, title in ((3.7, 0.0, "flat"), (0.1, 0.55, "bent: the sheet slides, the polymer is sheared")):
        bend = 0.0 if not slip else 0.055
        mid = lambda x, h: (x - 2 * bend * x * h, y0 + bend * (4.4 ** 2 - x ** 2) + h)
        for h0, h1, c in ((0.0, 0.55, pal.PLATE), (0.55, 1.0, pal.RESIN_C), (1.0, 1.25, pal.UPPER)):
            sh = lambda h: slip * s / 4.4 * -1 * np.clip((h - 0.55) / 0.45, 0, 1); p0, p1 = mid(s + sh(h0), h0), mid(s + sh(h1), h1); a.fill(np.r_[p0[0], p1[0][::-1]], np.r_[p0[1], p1[1][::-1]], fc=c, ec=pal.INK, lw=1.0)
        for x in np.linspace(-4.0, 4.0, 9):
            q0 = mid(x, 0.55); q1 = mid(x - slip * x / 4.4, 1.0); a.plot([q0[0], q1[0]], [q0[1], q1[1]], color=pal.RED, lw=1.8)
        a.text(0, y0 + (1.55 if not slip else 2.6), title, ha="center", fontsize=12.5)
    a.annotate("thin sheet", (4.0, 4.85), (5.2, 5.6), ha="center", fontsize=11.5, arrowprops=dict(arrowstyle="->")); a.text(-4.6, 3.85, "panel", ha="right", fontsize=11.5); a.text(-4.6, 4.38, "polymer", ha="right", fontsize=11.5); a.set_xlim(-6.4, 6.0)
    f = np.geomspace(5, 5000, 200); E = cp.modulus(2 * np.pi * f); a = ax[1]; a.loglog(f, E.real, color=BLUE, label="stiffness $E'$"); a.loglog(f, E.imag, color=RED, label="loss $E''$"); a.axvspan(cp.F_LO, cp.F_HI, color="0.92"); a.set(xlabel="frequency (Hz)", ylabel="modulus (MPa)", title="Polymer at 27 °C"); a.legend(loc="upper left"); save(fig, "ch10_layer.pdf")
    fig, a = plt.subplots(figsize=(8.0, 2.7), layout="constrained"); a.axis("off"); a.set(xlim=(-0.5, 10.6), ylim=(-0.9, 2.3), aspect="equal"); a.add_patch(plt.Rectangle((-0.3, -0.3), 0.3, 1.9, fc=pal.STEEL, ec=pal.INK))

    def spring(x0, x1, y, lw, n=6, c=pal.INK):
        t = np.linspace(x0 + 0.25, x1 - 0.25, 2 * n + 1); a.plot(np.r_[x0, t, x1], y + 0.22 * np.r_[0, 0, [(-1) ** k for k in range(2 * n - 1)], 0, 0], color=c, lw=lw)
    spring(0, 3.0, 0.65, 1.6); spring(4.2, 6.2, 0.65, 4.0, 4)
    for x, t, c in ((3.0, "1", pal.UPPER), (6.2, "2", pal.LOWER)):
        a.add_patch(plt.Rectangle((x, 0.1), 1.2, 1.1, fc=c, ec=pal.INK)); a.text(x + 0.6, 0.65, t, ha="center", va="center", fontsize=14)
    a.annotate("", (9.3, 0.65), (7.45, 0.65), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=3, mutation_scale=20)); a.text(9.45, 0.65, "$\\cos\\omega t$", color=pal.LOAD, fontsize=14, va="center"); a.text(1.5, 1.2, "stiffness 1", ha="center", fontsize=12.5); a.text(5.2, 1.45, "stiffness $\\kappa$", ha="center", fontsize=12.5)
    a.annotate("", (7.4, -0.45), (3.0, -0.45), arrowprops=dict(arrowstyle="<->", color=pal.RED, lw=1.6)); a.text(5.2, -0.82, "basis: both move together", ha="center", color=pal.RED, fontsize=12.5); save(fig, "ch10_masses.pdf")


def listing():
    import re
    tex = BOOK / "chapters" / "ch10.tex"
    if not tex.exists():
        return
    body = re.search(r"\\begin\{lstlisting\}\[caption=.*?label=\{lst:fr-try\}\]\n(.*?)\\end\{lstlisting\}", tex.read_text(), re.S).group(1); r = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True, check=True); (TAB / "ch10_try_output.txt").write_text(r.stdout); print(r.stdout)


def main():
    todo = sys.argv[1:] or ["exp_hand", "exp_panel", "exp_cancel", "exp_beam", "sketches", "listing"]
    for f in todo:
        globals()[f](); print(f, flush=True)
    if not sys.argv[1:]:
        (TAB / "numbers_ch10_v4.tex").write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items()))


if __name__ == "__main__":
    main()
