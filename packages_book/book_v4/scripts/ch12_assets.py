# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch12_assets.py -- numbers, figures and tables of Chapter 16 (reduced models without the matrices, file ch12 since version 3), version 4.

A string by hand; a panel as a black box (ch12_panel.py): model fitted to static solutions, static part and stretching, pulse, random pressure,
frequency against amplitude, split of the error; the beam and the chain of version 3: identification from responses, fitted matrices.  Writes
figures/ch12_*.pdf, tables/ch12_*_v4.tex and tables/numbers_ch12_v4.tex (prefix cbb).  Opening figure: intro_pictures.py.  Run from the repository
root (about 25 minutes on 4 cores the first time, then cached):
    OMP_NUM_THREADS=1 PYTHONPATH=fea_engine/src:rom_engine/src:rom_engine/tests python packages_book/book_v4/scripts/ch12_assets.py [exp_panel ...]
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.linalg as la
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BOOK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BOOK / "scripts"), str(BOOK.parents[1] / "rom_engine" / "tests")]

import ch12_panel as cp
import palette as pal                                                           # sketches; plots keep the colours of ch17_assets
from ch12_panel import H
from ch17_assets import BLUE, CACHE, FIG, GOLD, GREY, RED, TAB                    # also sets the figure style
from rom_engine import LoewnerROM, MembraneBasis, full_displacement, static_remainder
from rom_engine.nnm import HarmonicBalanceSystem, solve_nnm_backbone
from rom_engine.nonlinear_rom import AppliedLoadStrategy, MultiFidelitySurrogate, PolynomialModalROM

NUM = {}
LOADS = (1e3, 5e3, 2e4, 5e4)                                                   # Pa
REACH = np.array([3.5, 1.2, 1.2, 0.6])                                         # largest linear amplitude of each mode in training / thickness
DT, NRUN, NSTEP = 1e-4, 8, 10000                                               # random pressure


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


def table(name, cols, head, rows):
    (TAB / name).write_text("\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n" % (cols, head, " \\\\\n".join(" & ".join(r) for r in rows)))


def stored(name, run):
    f = CACHE / ("ch12_%s.json" % name)
    if not f.exists():
        f.write_text(json.dumps(run()))
    return json.loads(f.read_text())


_P = {}


def panel():
    if not _P:
        _P["p"] = cp.Panel()
    return _P["p"]


def training(n=80, signed=True, seed=0):
    """Static solutions for loads that push the four modes; cached: linear amplitudes, amplitudes, nonlinear forces, displacements."""
    f = CACHE / ("ch12_train_%d_%d.npz" % (n, signed))
    if not f.exists():
        p = panel(); i = modes(p); V = p.V[:, i]; peak = np.abs(V[p.w]).max(axis=0); t = time.perf_counter(); r = np.c_[-REACH if signed else 0 * REACH, REACH]
        a, q, g, W = AppliedLoadStrategy(r, H, n, np.random.default_rng(seed)).generate(V, p.M, np.sqrt(p.lam[i]) / 2 / np.pi, peak, p.static, return_snapshots=True); np.savez_compressed(f, a=a, q=q, g=g, W=W.astype(np.float32), t=time.perf_counter() - t, V=V, lam=p.lam[i])
    return np.load(f)


def modes(p, m=4):
    """The modes that a uniform pressure excites most, ranked by the static deflection times the root of the frequency."""
    s = (p.V.T @ p.pressure) ** 2 / p.lam ** 1.5; return np.sort(np.argsort(-s)[:m])


class Fitted:
    """Polynomial model of the panel with static remainder and stretching; ``sub``: which of the four modes are used."""

    def __init__(self, n=80, signed=True, keep=None):
        t = training(n, signed); self.V, self.lam = t["V"], t["lam"]; k = slice(None) if keep is None else slice(0, keep); self.ice = PolynomialModalROM(4).fit(t["q"][k], t["g"][k]); self.mem = MembraneBasis().fit(self.V, t["q"][k], t["W"][:, k].astype(float)); self.rbf = MultiFidelitySurrogate().fit(t["a"][k], t["g"][k]); self.fit = float(np.linalg.norm(self.ice.force(t["q"]) - t["g"]) / np.linalg.norm(t["g"])); p = panel(); self.f = self.V.T @ p.pressure
        self.rem = static_remainder(cp.factor(p.K).solve(p.pressure), self.V, self.lam, self.f); self.w = self.V[p.mid]; m = 4; self.B, self.A = np.zeros((m, m, m)), np.zeros((m, m, m, m)); nq = len(self.ice.quad_idx)
        for c, (i, j) in enumerate(self.ice.quad_idx):
            self.B[:, i, j] += self.ice.coeffs[c]
        for c, (i, j, l) in enumerate(self.ice.cub_idx):
            self.A[:, i, j, l] += self.ice.coeffs[nq + c]

    def static(self, p, q0=None):
        q, ok = self.ice.predict(F_ext=p * self.f, Lambda=self.lam, q0=q0); assert ok; return q

    def motion(self, P, dt, damp, linear=False, q0=None):
        """Newmark for several pressure histories at once, P (steps, runs); amplitudes (steps, runs, 4)."""
        B, A = (0 * self.B, 0 * self.A) if linear else (self.B, self.A); n = P.shape[1]; x = np.zeros((n, 4)) if q0 is None else np.tile(q0, (n, 1)); v = np.zeros((n, 4)); g = lambda x: np.einsum("rij,ni,nj->nr", B, x, x) + np.einsum("rijk,ni,nj,nk->nr", A, x, x, x)
        jac = lambda x: np.einsum("rij,nj->nri", B, x) + np.einsum("rij,ni->nrj", B, x) + np.einsum("rijk,nj,nk->nri", A, x, x) + np.einsum("rijk,ni,nk->nrj", A, x, x) + np.einsum("rijk,ni,nj->nrk", A, x, x); a = P[0][:, None] * self.f - self.lam * x - g(x); out = np.zeros((len(P), n, 4)); out[0] = x; al = cp.ALPHA; be, ga = (1 + al) ** 2 / 4, 0.5 + al; I = np.eye(4) * ((1 - al) * self.lam + 1 / (be * dt ** 2) + (1 - al) * damp * ga / (be * dt)); rest = al * a
        for s in range(1, len(P)):
            up, vp = x + dt * v + dt * dt * (0.5 - be) * a, v + dt * (1 - ga) * a; z = x + dt * v + dt * dt / 2 * a; F = P[s][:, None] * self.f
            for _ in range(20):
                an = (z - up) / (be * dt ** 2); vn = vp + ga * dt * an; inner = F - self.lam * z - g(z) - damp * vn; r = (1 - al) * inner + rest - an
                if np.abs(r).max() < 1e-9 * (np.abs(F).max() + 1.0):
                    break
                z = z + np.linalg.solve(I + (1 - al) * jac(z), r[:, :, None])[:, :, 0]
            x, v, a, rest = z, vn, an, al * inner; out[s] = x
        return out


def pressure(seed, rms, n=NSTEP, dt=DT, top=1500.0):
    """Random pressure with a flat spectrum up to ``top`` Hz."""
    W = np.fft.rfft(np.random.default_rng(seed).standard_normal(n)); W[np.fft.rfftfreq(n, dt) > top] = 0; W[0] = 0; q = np.fft.irfft(W, n); q *= rms / q.std(); q[0] = 0; return q


def pulse(dt, T=0.02, p0=2e4, width=2e-3):
    t = np.arange(int(round(T / dt)) + 1) * dt; return t, p0 * np.sin(np.pi * t / width) * (t < width)


# ---------------------------------------------------------------- computations on the panel
def galerkin(p, V, F, q):
    """Exact force on the basis V: Newton for V^T f(V q) = V^T F."""
    for _ in range(60):
        r = V.T @ (F - p.force(V @ q))
        if np.linalg.norm(r) < 1e-9 * np.linalg.norm(V.T @ F):
            return q
        q = q + np.linalg.solve(V.T @ (p.tangent(V @ q) @ V), r)
    raise RuntimeError


def run_static():
    p = panel(); m = Fitted(); pos = Fitted(80, False); i = modes(p); lin = cp.factor(p.K).solve(p.pressure); Tm = m.mem.Tm.T; rich = np.linalg.qr(np.c_[m.V, np.linalg.svd(Tm, full_matrices=False)[0]])[0]; e = lambda y, u: float(np.linalg.norm(y - u) / np.linalg.norm(u)); one = lambda y: float(y[p.mid] / H); out = dict(n=p.n, hz=(np.sqrt(p.lam[:12]) / 2 / np.pi).tolist(), picked=i.tolist(), fit=m.fit, t_train=float(training()["t"]), rows=[], strain=[]); q = None; edge = (0.0, cp.LY / 2)
    for P in LOADS:
        t = time.perf_counter(); u = p.static(P * p.pressure, 8); tf = time.perf_counter() - t; t = time.perf_counter(); q = m.static(P, q); ti = time.perf_counter() - t; y = m.V @ q; z = full_displacement(m.V, q, m.mem, m.rem, P); g = m.V @ galerkin(p, m.V, P * p.pressure, q); h = rich @ galerkin(p, rich, P * p.pressure, rich.T @ y); row = lambda y: [one(y), e(y, u)]
        rb = {k: {s: row(mm.V @ mm.rbf.reconstruct_q_nl(s * P * mm.f / mm.lam, mm.lam) * s) for s in (1, -1)} for k, mm in (("both", m), ("one", pos))}; out["rows"].append(dict(p=P, full=one(u), lin=one(P * lin), ice=row(y), static=row(full_displacement(m.V, q, None, m.rem, P)), all=row(z), gal=row(g), rich=row(h), rbf=rb, tf=tf, ti=ti)); out["strain"].append([p.strain(v, cp.LX / 2, cp.LY / 2) for v in (u, y, z, P * lin)])
    out["samples"] = {}
    for k in (20, 35, 50, 80):
        s = Fitted(keep=k); out["samples"][k] = [max(abs((s.V @ s.static(P))[p.mid] / H / r["full"] - 1) for P, r in zip(LOADS, out["rows"])), s.fit]
    return out


def run_pulse():
    p = panel(); m = Fitted(); out = {}
    for dt in (1e-4, 5e-5):
        t, P = pulse(dt); c = time.perf_counter(); full = p.motion(P, dt, keep="all"); tf = time.perf_counter() - c; c = time.perf_counter(); q = m.motion(P[:, None], dt, p.c)[:, 0]; ti = time.perf_counter() - c; ql = m.motion(P[:, None], dt, p.c, linear=True)[:, 0]; w = full[:, p.mid] / H; a = (q @ m.w + P * m.rem[p.mid]) / H; b = (ql @ m.w + P * m.rem[p.mid]) / H; out[str(dt)] = dict(t=t.tolist(), P=P.tolist(), full=w.tolist(), ice=a.tolist(), lin=b.tolist(), tf=tf, ti=ti, err=float(np.linalg.norm(a - w) / np.linalg.norm(w)))
    from rom_engine.intrusive_nonlinear_rom import IntrusiveNonlinearROM
    from rom_engine.rom_diagnostics import decompose_rom_error
    M = p.M.toarray(); step = dt; out["split"] = {}; Tm = m.mem.Tm.T
    for name, V in (("modes", m.V), ("rich", None)):
        if V is None:
            V = np.c_[m.V, np.linalg.svd(Tm, full_matrices=False)[0]]; L = np.linalg.cholesky(V.T @ M @ V); V = np.linalg.solve(L, V.T).T
        G = IntrusiveNonlinearROM(V, M, p.c * M, p.force, lambda t: np.interp(t, *pulse(step)) * p.pressure, tangent_fn=lambda u: p.tangent(u).toarray())
        if name == "modes":
            d = decompose_rom_error(G, m.ice, full, step, output_fn=lambda U: U[:, [p.mid]]); s = {k: float(v) for k, v in d.relative_rms.items()}; s["centre"] = {k: float(v) for k, v in getattr(d, "output_relative_rms", {}).items()} if hasattr(d, "output_relative_rms") else None; out["split"][name] = s
        else:
            r = G.integrate_newton_newmark(np.zeros(V.shape[1]), np.zeros(V.shape[1]), step, len(full) - 1); qh = r[1]; out["split"][name] = dict(total=float(np.linalg.norm((qh @ V.T - full)[:, p.w]) / np.linalg.norm(full[:, p.w])), size=V.shape[1])
    np.savez_compressed(CACHE / "ch12_pulse.npz", U=full[::4].astype(np.float32), t=t[::4]); return out


def _one(job):
    """One record of the full model, 1,000 steps at a time; the state is kept in the temporary folder, so the run can be continued."""
    seed, rms, until = job; import tempfile; f = Path(tempfile.gettempdir()) / ("ch12_%d_%d.npz" % (rms, seed)); p = panel(); P = pressure(seed, rms); w, state, used = np.zeros(1), None, 0.0
    if f.exists():
        d = np.load(f); w, state, used = d["w"], tuple(d["s"]), float(d["t"])
    while len(w) < NSTEP and time.time() < until:
        t = time.perf_counter(); k = len(w) - 1; w = np.r_[w, p.motion(P[k:k + 1001], DT, state=state)[1:]]; state = p.state; used += time.perf_counter() - t; np.savez(f, w=w, s=np.array(state), t=used)
    return (w / H).astype(np.float32), used


def full_random(rms, runs, seconds=1e9):
    """Centre deflection of the full model under random pressure, (steps, runs); finished runs are stored."""
    name = lambda s: CACHE / ("ch12_random_%d_%d.npz" % (rms, s)); todo = [s for s in runs if not name(s).exists()]; until = time.time() + seconds
    with ProcessPoolExecutor(4) as pool:
        for s, (w, t) in zip(todo, pool.map(_one, [(s, rms, until) for s in todo])):
            print(rms, s, len(w), "%.0f s" % t, w[1000:].std(), flush=True)
            if len(w) >= NSTEP:
                np.savez_compressed(name(s), w=w[:NSTEP:2], t=t)
    if all(name(s).exists() for s in runs):
        d = [np.load(name(s)) for s in runs]; return np.array([q["w"] for q in d]).T, float(np.mean([q["t"] for q in d]))


def main():
    todo = sys.argv[1:] or ["exp_hand", "exp_panel", "exp_identify", "exp_matrices", "listing"]
    for f in todo:
        globals()[f](); print(f, flush=True)
    if not sys.argv[1:]:
        (TAB / "numbers_ch12_v4.tex").write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items()))


if __name__ == "__main__":
    main()
