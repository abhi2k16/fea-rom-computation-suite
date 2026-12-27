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
    if not f.exists():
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
        Y = np.array([e.V @ e.solve(w) for w in om]); d = energy(Y - x); a = np.abs(om ** 2 * (Y @ c) - cp.G_ACC * 1.0); b = np.abs(om ** 2 * (x @ c) - cp.G_ACC * 1.0)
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
        _, h = greedy_train_frequency_basis(om, None, None, p.shake, components=p.parts, theta_func=cp.theta, K_ref=K0, real=True, indicator=ind, tol=1e-14, max_modes=max(SOLVES))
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
    fine = np.linspace(cp.F_LO, cp.F_HI, 4901); S = 0.04; acc = lambda e, ff: np.array([1.0 - (2 * np.pi * f) ** 2 * (c @ e.V @ e.solve(2 * np.pi * f)) / cp.G_ACC * -1 * -1 for f in ff]); lu = fac; dual = float(np.sqrt(c @ lu.solve(c)))
    for n in SOLVES:
        e = model(snap(picks["residual"][n]), bound=True); H = acc(e, fine); d = np.array([(2 * np.pi * f) ** 2 * dual * e.bound(2 * np.pi * f) / cp.G_ACC for f in fine]); out["rms_%d" % n] = [float(np.sqrt(np.trapezoid(S * abs(H) ** 2, fine))), float(np.sqrt(np.trapezoid(S * d ** 2, fine)))]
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
    m = 6; est = EnergyErrorBound(parts, theta, g.V, F, K, modes=P[:, :m], omega_next=w[m]); plain = EnergyErrorBound(parts, theta, g.V, F, K); en = lambda x: np.sqrt((x.conj() @ (K @ x)).real)
    e = np.array([en(x - est.V @ est.solve(q)) for q, x in zip(om, full)]); d = np.array([est.bound(q) for q in om]); e0 = np.array([en(x - plain.V @ plain.solve(q)) for q, x in zip(om, full)]); r0 = np.array([plain.residual(q) for q in om]); size = np.array([en(x) for x in full]); ok = e > 1e-9 * size; ok0 = e0 > 1e-9 * size
    out["new"] = dict(finite=int(np.isfinite(d).sum()), med=float(np.median((d / e)[ok])), hi=float((d / e)[ok].max()), lo=float((d / e)[ok].min()), used=int(ok.sum()), rmed=float(np.median((r0 / e0)[ok0])), rlo=float((r0 / e0)[ok0].min()), rhi=float((r0 / e0)[ok0].max()), cols=est.V.shape[1])
    rom = FrequencyROM.from_MCK(M, K, g.V, rayleigh=ray); grid = om[:200]; err2 = np.array([np.linalg.norm(rom.frequency_response([q], F)[0] - x) for q, x in zip(grid, full)]); cand = np.linspace(0.1, 20, 300) * w1; pick = np.r_[0:200:1]
    for tag, cls, fn in (("lip", SingularValueLowerBound, certified_error_bound), ("lp", LPSingularValueLowerBound, lp_bound)):
        b = cls.from_affine(rom.affine); b.greedy_train(cand, tol=0.05, max_references=15); v = np.array([fn(rom, b, q, F) for q in grid[pick]]); h = np.isfinite(v); out[tag] = dict(finite=int(h.sum()), med=float(np.median(v[h] / err2[pick][h])))
    e2 = err2; exact = np.array([rom.residual_norm(q, F) / np.linalg.svd(K - q * q * M + 1j * q * C, compute_uv=False)[-1] for q in grid]); out["exact"] = float(np.median(exact / e2)); out["curve"] = dict(x=(grid / w1).tolist(), err=(e[:200] / size[:200]).tolist(), new=(d[:200] / size[:200]).tolist(), err2=(e2 / np.linalg.norm(full[:200], axis=1)).tolist(), exact=(exact / np.linalg.norm(full[:200], axis=1)).tolist())
    # variance of the tip for a flat spectrum: grid against Lyapunov equation of the lowest modes; output error
    gm = P.T @ F; H = lambda f: np.array([np.sum(gm * gm / 1000 / (lam - q * q + 1j * q * (al + be * lam))) for q in 2 * np.pi * f]); lo, hi = 0.1 * w1 / 2 / np.pi, 20 * w1 / 2 / np.pi
    out["grid"] = {str(N): float(np.sqrt(np.trapezoid(abs(H(f)) ** 2, f))) for N in (1500, 3000, 6000, 200000) for f in [np.linspace(lo, hi, N)]}
    for k in (1, 3):
        A = np.block([[np.zeros((k, k)), np.eye(k)], [-np.diag(lam[:k]) / w1 ** 2, -np.diag(al + be * lam[:k]) / w1]]); B = np.r_[np.zeros(k), gm[:k] / w1 ** 1.5][:, None]; Q = la.solve_continuous_lyapunov(A, -B @ B.T); c = np.r_[gm[:k] / 1000, np.zeros(k)]; out["lyap_%d" % k] = float(np.sqrt(c @ Q @ c / 2))
    q = np.array([rom.frequency_response([o], F)[0] for o in grid]); out["tip"] = float(np.median(np.abs((q - full[:200]) @ F) / np.abs(full[:200] @ F))); out["state"] = float(np.median(e2 / np.linalg.norm(full[:200], axis=1)))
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


def main():
    todo = sys.argv[1:] or ["exp_hand", "exp_panel", "exp_beam", "sketches", "listing"]
    for f in todo:
        globals()[f](); print(f, flush=True)
    if not sys.argv[1:]:
        (TAB / "numbers_ch10_v4.tex").write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items()))


if __name__ == "__main__":
    main()
