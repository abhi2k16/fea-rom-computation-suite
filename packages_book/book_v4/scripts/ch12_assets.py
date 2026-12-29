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


def run_random():
    m = Fitted(); p = panel(); out = {}; from scipy.signal import welch
    for rms, runs in ((4000, range(8)), (1000, range(4))):
        W, t = full_random(rms, runs); P = np.array([pressure(s, rms) for s in runs]).T; c = time.perf_counter(); q = m.motion(P, DT, p.c); ti = (time.perf_counter() - c) / len(runs); a = ((q @ m.w + P * m.rem[p.mid]) / H)[::2]; l = ((m.motion(P, DT, p.c, linear=True) @ m.w + P * m.rem[p.mid]) / H)[::2]; k = 500
        r = {n: dict(rms=x[k:].std(axis=0).tolist(), peak=np.abs(x[k:]).max(axis=0).tolist(), kurt=float(np.mean((x[k:] / x[k:].std()) ** 4))) for n, x in (("full", W), ("ice", a), ("lin", l))}; r.update(t_full=t, t_ice=ti, path=[float(np.linalg.norm(a[:n, 0] - W[:n, 0]) / np.linalg.norm(W[:n, 0])) for n in (100, 200, 400, 800, 1600)]); f, S = welch(W[k:].T, 1 / (2 * DT), nperseg=1000); r["psd"] = [f.tolist(), S.mean(axis=0).tolist(), welch(a[k:].T, 1 / (2 * DT), nperseg=1000)[1].mean(axis=0).tolist(), welch(l[k:].T, 1 / (2 * DT), nperseg=1000)[1].mean(axis=0).tolist()]; out[str(rms)] = r; print(rms, {n: (np.mean(r[n]["rms"]), np.std(r[n]["rms"]), np.mean(r[n]["peak"]), r[n]["kurt"]) for n in ("full", "ice", "lin")}, r["path"], t, ti, flush=True)
    out["level"] = []
    for rms in (250, 500, 1000, 2000, 4000, 8000):
        P = np.array([pressure(100 + s, rms) for s in range(16)]).T; q = m.motion(P, DT, p.c); a = (q @ m.w + P * m.rem[p.mid]) / H; l = (m.motion(P, DT, p.c, linear=True) @ m.w + P * m.rem[p.mid]) / H; out["level"].append([rms, float(a[1000:].std(axis=0).mean()), float(l[1000:].std(axis=0).mean()), float(np.abs(q).max() if False else np.abs(a).max())])
    return out


def run_backbone():
    """Frequency against amplitude without damping: harmonic balance on the fitted model, release from a deflected shape in the full and the fitted model."""
    p, m = panel(), Fitted(); hb = HarmonicBalanceSystem(m.lam, n_harmonics=5, n_time_samples=64); top = 2.6 * H / abs(m.w[0]); a, w, Z, ok = solve_nnm_backbone(hb, m.ice, (0.05 * top, top), n_points=40, domain="q_nl"); k = np.array(ok, bool) if np.ndim(ok) else np.ones(len(a), bool); A = [float(np.max(np.abs(sum(Z[i, 2 * h - 1] * np.cos(h * x) + Z[i, 2 * h] * np.sin(h * x) for h in range(1, 6)) @ m.w + Z[i, 0] @ m.w for x in np.linspace(0, 2 * np.pi, 5)[:1])) / H) if False else float(abs((Z[i, 0] + sum(Z[i, 2 * h - 1] for h in range(1, 6))) @ m.w) / H) for i in range(len(a))]; out = dict(amp=np.array(A)[k].tolist(), hz=(np.array(w)[k] / 2 / np.pi).tolist(), full=[], ice=[])

    def freq(x, dt):
        z = np.flatnonzero((x[:-1] > 0) & (x[1:] <= 0)); t = z + x[z] / (x[z] - x[z + 1]); return 1 / (np.diff(t).mean() * dt)
    for P in (1e3, 5e3, 2e4, 4e4):
        F = p.K @ m.V[:, 0]; F *= P / 2e4 * 1.0 / abs(m.V[p.mid, 0]) * H * 5.0 * np.sign(m.V[p.mid, 0]); u = p.static(F, 8); dt = 5e-5; n = 600; x = p.motion(np.zeros(n), dt, u0=u, damped=False); q0 = m.V.T @ (p.M @ u); y = m.motion(np.zeros((n, 1)), dt, 0.0, q0=q0)[:, 0] @ m.w; out["full"].append([float(u[p.mid] / H), freq(x, dt)]); out["ice"].append([float(q0 @ m.w / H), freq(y, dt)]); print(out["full"][-1], out["ice"][-1], flush=True)
    return out


# ---------------------------------------------------------------- curved set of states, inertia of the stretching, loss of symmetry
def run_curved():
    """Modal derivatives of the four modes: stretching without any nonlinear solution, and the cubic stiffness of the first mode."""
    from rom_engine.modal_derivatives import static_modal_derivatives
    p, m = panel(), Fitted(); V = m.V; t = time.perf_counter(); d = static_modal_derivatives(p.K, V, tangent_fn=p.tangent, length_scale=1.0, step=1e-4 / abs(V).max()); out = dict(seconds=time.perf_counter() - t, tangents=int(d.n_tangent_evals), asym=float(d.asymmetry), rows=[]); T = d.theta; flat = p.free % 5 < 2
    for q0 in (1e3, 5e3, 2e4, 5e4):
        u = p.static(q0 * p.pressure, 8); q = V.T @ (p.M @ u); r = (u - V @ q)[flat]; a = 0.5 * np.einsum("aij,i,j->a", T, q, q)[flat]; b = m.mem.predict(q)[flat] if hasattr(m.mem, "predict") else (full_displacement(V, q, m.mem) - V @ q)[flat]; out["rows"].append([q0, float(u[p.mid] / H), float(np.linalg.norm(a - r) / np.linalg.norm(r)), float(np.linalg.norm(b - r) / np.linalg.norm(r))]); print(out["rows"][-1], flush=True)
    v = V[:, 0]; th = T[:, 0, 0]; out["cubic"] = []
    for z in (0.05, 0.25, 0.5, 1.0):                                            # amplitude / thickness
        s = z * H / abs(v[p.mid]); flat_ = v @ (p.force(s * v) - s * (p.K @ v)) / s ** 3; u = s * v + 0.5 * s * s * th; curved = ((v + s * th) @ p.force(u) - s * m.lam[0]) / s ** 3; u = p.static(s * (p.K @ v)); q = v @ (p.M @ u); static = m.lam[0] * (s - q) / q ** 3; out["cubic"].append([z, float(flat_ / static), float(curved / static)])
    side = int(np.searchsorted(p.free, 5 * np.argmin(((p.xy - [cp.LX / 4, cp.LY / 2]) ** 2).sum(axis=1)))); w = V[p.mid, :2] / H; out["side"] = dict(theta=(T[side, :2, :2] / np.outer(w, w) / H).tolist(), points=[])   # sideways displacement of the point (Lx/4, Ly/2)
    for a in np.linspace(-1.4, 1.4, 5):
        for b in (-0.5, 0.0, 0.5):
            if a == b == 0:                                                     # no load, no displacement
                continue
            u = p.static(p.K @ (V[:, 0] * a / w[0] * (1 + 0.55 * a * a) + V[:, 1] * b / w[1] * (1 + 0.55 * a * a)), 12); q = V.T @ (p.M @ u); out["side"]["points"].append([float(q[0] * w[0]), float(q[1] * w[1]), float(u[side] / H)])
    i = np.flatnonzero(flat); import scipy.sparse.linalg as sl; out["plane"] = float(np.sqrt(sl.eigsh(p.K[i][:, i], 1, p.M[i][:, i], sigma=0, return_eigenvectors=False)[0]) / 2 / np.pi); print(out["cubic"], out["plane"]); return out


def run_inertia():
    """Two modes, w'' + w + 2 b w s + c w^3 = 0 and s'' + r^2 s + b w^2 = 0 (static: s = -b w^2 / r^2).  Shift of the frequency of the first mode with the
    inertia of the second, relative to the shift with a static second mode: formula and integration in time at a small amplitude."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq
    from scipy.optimize import least_squares
    out = dict(points=[]); a = 0.02
    for r in (2.3, 2.6, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0):
        b, c = r, 0.0                                                           # the static shift is then the same for every ratio: -3/2 b^2/r^2 with c = 0

        def f(t, y):
            w, s, v, z = y; return [v, z, -w - 2 * b * w * s - c * w ** 3, -r * r * s - b * w * w]

        def back(x):                                                           # periodic motion that starts at rest: period and s(0)
            T, s0 = x; y = solve_ivp(f, (0, T / 2), [a, s0 * a * a, 0, 0], rtol=1e-11, atol=1e-15).y[:, -1]; return [y[2] / a, y[3] / a ** 2]
        s0 = -b / 2 * (1 / r ** 2 + 1 / (r ** 2 - 4)); x = least_squares(back, [2 * np.pi, s0], xtol=1e-14, ftol=1e-14, gtol=1e-14); om2 = (2 * np.pi / x.x[0]) ** 2; dyn = -b * b * (1 / r ** 2 + 1 / (2 * (r ** 2 - 4))); out["points"].append([r, float((om2 - 1) / a ** 2 / (-1.5)), float(dyn / (-1.5)), float(abs(x.fun).max())]); print(out["points"][-1], flush=True)
    return out


def odd_branch(m, top=2.7, step=0.05):
    """Free vibration of the fitted model that is the same up and down: odd multiples 1, 3, 5, 7 only, cubic terms only.  For each amplitude of the
    first mode the frequency, the largest deflection of the centre and the growth rate of a small disturbance (from half a period)."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import fsolve
    A, lam = m.A, m.lam; odd = np.array([1, 3, 5, 7]); n = 64; C = np.cos(np.outer(np.arange(n) * 2 * np.pi / n, odd)); w0 = np.sqrt(lam[0]); S = H / abs(m.w)
    g = lambda q: np.einsum("rijk,ni,nj,nk->nr", A, q, q, q, optimize=True); J = lambda q: np.einsum("rijk,j,k->ri", A, q, q) + np.einsum("rijk,i,k->rj", A, q, q) + np.einsum("rijk,i,j->rk", A, q, q)

    def rest(x, a):
        X = x.reshape(4, 4).copy(); w = X[0, 0] * w0; X[0, 0] = a; q = X * S; return (((lam - np.outer((odd * w) ** 2, np.ones(4))) * q + 2 / n * C.T @ g(C @ q)) / S / lam[0]).ravel()
    x = np.zeros(16); x[0] = 1.0; out = []
    for a in np.arange(step, top, step):
        x = fsolve(rest, x, args=(a,), xtol=1e-12); X = x.reshape(4, 4).copy(); w = X[0, 0] * w0; X[0, 0] = a; q = X * S; T = 2 * np.pi / w

        def var(t, y):
            P = y.reshape(8, 8); return np.r_[P[4:].ravel(), (-(np.diag(lam) + J(np.cos(t * w * odd) @ q)) @ P[:4]).ravel()]
        mu = np.linalg.eigvals(solve_ivp(var, (0, T / 2), np.eye(8).ravel(), rtol=1e-8, atol=1e-10).y[:, -1].reshape(8, 8)); out.append([float(a), float(w / 2 / np.pi), float(abs(q.sum(axis=0) @ m.w) / H), float(np.log(abs(mu).max()) / (T / 2)), q.sum(axis=0).tolist()])
    return out


def run_branch():
    """The backbone: branch with equal motion to both sides, its stability, and the second branch, which harmonic balance follows on its own."""
    from rom_engine.nnm import _newton_fixed_amplitude
    p, m = panel(), Fitted(); O = odd_branch(m, step=0.025); out = dict(odd=O, second=[], free=[]); nh = 9; hb = HarmonicBalanceSystem(m.lam, n_harmonics=nh, n_time_samples=144); s = H / abs(m.w[0]); free = np.array([i for i in range(hb.n_coeffs * 4) if i not in (4, 8)]); z, om = np.zeros(len(free)), np.sqrt(m.lam[0]); x = np.linspace(0, 2 * np.pi, 721)
    for a in 2.6 * np.arange(0.05, 1.0, 0.0025):
        z, om, ok = _newton_fixed_amplitude(hb, m.ice, a * s, z, om, 0, "q_nl", "auto", 1e-9, 40)
        if not ok:
            print("stopped at", a); break
        Z = np.zeros(hb.n_coeffs * 4); Z[free] = z; Z[4] = a * s; Z = Z.reshape(-1, 4); y = (Z[0] + sum(np.outer(np.cos(h * x), Z[2 * h - 1]) + np.outer(np.sin(h * x), Z[2 * h]) for h in range(1, nh + 1))) @ m.w / H; out["second"].append([float(a), float(om / 2 / np.pi), float(y.max()), float(-y.min()), (Z[0] * m.w / H).tolist(), (Z[3] * m.w / H).tolist()])
    # the full model, started on the branch at 274 Hz (stable) and at 301 Hz (unstable) with a small push to one side
    for a in (1.6, 1.95):
        q = np.array(O[int(np.argmin([abs(o[0] - a) for o in O]))][4]); hz = O[int(np.argmin([abs(o[0] - a) for o in O]))][1]; dt = 5e-5; n = 2400; row = dict(a=a, hz=hz)
        for tag, e in (("push", 0.01),):
            q1 = q + np.array([e * s, 0, 0, 0]) * np.sign(q[0] or 1); q1 = q.copy(); q1[1] += e * H / abs(m.w[1]); u = full_displacement(m.V, q1, m.mem); y = p.motion(np.zeros(n), dt, u0=u, damped=False) / H; f = m.motion(np.zeros((n, 1)), dt, 0.0, q0=q1)[:, 0] @ m.w / H
            for name, h in (("full", y), ("ice", f)):
                k = np.arange(1, len(h) - 1); up = [h[i] for i in k if h[i] > h[i - 1] and h[i] >= h[i + 1] and h[i] > 0.8]; dn = [-h[i] for i in k if h[i] < h[i - 1] and h[i] <= h[i + 1] and h[i] < -0.8]; win = int(round(1 / hz / dt)); mean = np.convolve(h, np.ones(win) / win, "valid"); row[name] = [float(abs(mean[int(j * 200):int(j * 200) + 200]).max()) for j in range(11)]; row[name + "_curve"] = h[::4].tolist(); print(a, hz, name, np.round(row[name], 4), flush=True)
        out["free"].append(row)
    return out


# ---------------------------------------------------------------- the beam and the chain of version 3
def run_identify():
    """Steel cantilever of version 3: 14 or 100 samples of the response at the tip."""
    import fea_fixtures as ff, loewner_fixtures as lf
    fx = ff.damped_cantilever_beam_system(n=20); f = fx["free_dofs"]; ix = np.ix_(f, f); K, M, C, s, n = fx["K"][ix], fx["M"][ix], fx["C"][ix], fx["sys"], fx["n_dof"]; fu = np.sqrt(abs(la.eigh(K, M, eigvals_only=True))) / 2 / np.pi; lo, hi = 0.7 * fu[0], 1.3 * fu[3]
    ev = la.eigvals(np.block([[0 * K, np.eye(len(K))], [-np.linalg.solve(M, K), -np.linalg.solve(M, C)]])); ev = ev[ev.imag > 0]; fr = np.abs(ev) / 2 / np.pi; k = (fr > lo) & (fr < hi); o = np.argsort(fr[k]); ft, zt = fr[k][o], (-ev.real / np.abs(ev))[k][o]
    F = np.zeros(n); F[n - 2] = 1000.0; r = np.random.default_rng(7); fp = np.linspace(lo, hi, 100) * (1 + 1e-3 * r.standard_normal(100)); om = 2 * np.pi * fp; x = np.array([s.solve_harmonic(w, F)[n - 2] for w in om]); out = dict(f=ft.tolist(), z=zt.tolist(), band=[lo, hi], table={}, samples=[fp.tolist(), np.abs(x).tolist()])

    def check(rom, z):
        k = (rom.f >= lo) & (rom.f <= hi) & (z > 0) & (z < 1); a, b = rom.f[k], z[k]
        if not len(a):
            return [9.0, 9.0, 0]
        j = [int(np.argmin(abs(a - q))) for q in ft]; return [float(max(abs(a[j] / ft - 1))), float(max(abs(b[j] - zt))), len(a)]
    for nz in (0.0, 1e-4, 1e-3, 1e-2, 1e-1):
        got = {k: [] for k in ("square", "few", "many12", "many14", "many18")}
        for d in range(30):
            q = np.random.default_rng(100 + d); xn = x + nz * abs(x) * (q.standard_normal(100) + 1j * q.standard_normal(100)) / 2 ** 0.5; i = q.choice(100, 14, replace=False); a, b = i[:7], i[7:]; m = LoewnerROM.fit(om[a], om[b], xn[a], xn[b]); got["square"].append(check(m, m.eta / np.sqrt(1 + m.eta ** 2))); m = LoewnerROM.fit_damped(om[a], om[b], xn[a], xn[b], order=14); got["few"].append(check(m, m.eta))
            for r_ in (12, 14, 18):
                m = LoewnerROM.fit_damped(om[::2], om[1::2], xn[::2], xn[1::2], order=r_); got["many%d" % r_].append(check(m, m.eta))
        out["table"][str(nz)] = {k: dict(found=sum(v[0] < 0.02 for v in g), f=float(np.median([v[0] for v in g])), z=float(np.median([v[1] for v in g])), extra=float(np.mean([v[2] - 4 for v in g]))) for k, g in got.items()}; print(nz, out["table"][str(nz)], flush=True)
    out["sv"] = {str(nz): (lambda m: (m.singular_values / m.singular_values[0]).tolist())(LoewnerROM.fit_damped(om[::2], om[1::2], *(lambda y: (y[::2], y[1::2]))(x + nz * abs(x) * (lambda q: (q.standard_normal(100) + 1j * q.standard_normal(100)) / 2 ** 0.5)(np.random.default_rng(100))))) for nz in (0.0, 1e-3, 1e-2)}; return out


def run_matrices():
    import test_operator_inference as toi
    from rom_engine.operator_inference import infer_contact_operators
    K, M = toi.system(); I = np.setdiff1d(np.arange(toi.N), toi.BND); w2, P = la.eigh(K[np.ix_(I, I)], M[np.ix_(I, I)]); Phi = P[:, :toi.R]; Psi = -np.linalg.solve(K[np.ix_(I, I)], K[np.ix_(I, toi.BND)]); U, A, G = toi.training_data(K, M, np.linalg.qr(Phi)[0]); out = {}
    for nz in (0.0, 1e-3, 1e-2, 1e-1):
        e = {"all": [], "known": []}
        for d in range(10):
            An = A + nz * np.abs(A).max() * np.random.default_rng(d).standard_normal(A.shape)
            for k, kw in (("all", {}), ("known", dict(omega2=w2[:toi.R]))):
                m = infer_contact_operators(U, An, G, toi.BND, Phi, Psi, **kw); rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b)); e[k].append([rel(m.M, m.T.T @ M @ m.T), rel(m.K, m.T.T @ K @ m.T)])
        out[str(nz)] = {k: np.median(v, axis=0).tolist() for k, v in e.items()}; print(nz, out[str(nz)], flush=True)
    return dict(n=toi.N, nb=len(toi.BND), r=toi.R, table=out)


def exp_hand():
    """String of length 1 deflected at a quarter; stretching evened out along the string or kept in each piece."""
    a = 0.25; e1, e2 = 0.5 / a ** 2, 0.5 / (1 - a) ** 2; fixed = e1 ** 2 * a + e2 ** 2 * (1 - a); even = (e1 * a + e2 * (1 - a)) ** 2; num("cbbSa", "%.0f" % e1); num("cbbSb", "%.2f" % e2); num("cbbSmean", "%.2f" % (e1 * a + e2 * (1 - a))); num("cbbSfix", "%.1f" % fixed); num("cbbSeven", "%.2f" % even); num("cbbSratio", "%.1f" % (fixed / even))
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 2.6), layout="constrained")
    for q, t, c in zip(ax, ("The point moves only up", "The point may also slide"), ((pal.RED, pal.UPPER), (pal.LOWER, pal.LOWER))):
        q.axis("off"); q.set(xlim=(-0.06, 1.06), ylim=(-0.16, 0.5), title=t); x = a if q is ax[0] else 0.21; q.plot([0, x], [0, 0.3], color=c[0], lw=6, solid_capstyle="round"); q.plot([x, 1], [0.3, 0], color=c[1], lw=6, solid_capstyle="round"); q.plot([0, 1], [0, 0], ":", color="0.5", lw=1.5); q.plot(x, 0.3, "o", color=pal.INK, ms=11); [q.add_patch(plt.Rectangle((z - 0.02, -0.07), 0.04, 0.14, fc=pal.STEEL, ec=pal.INK)) for z in (0, 1)]; q.annotate("", (x, 0.48), (x, 0.34), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=2.6, mutation_scale=16)); q.annotate("", (a, 0.0), (a, 0.27), arrowprops=dict(arrowstyle="<->", color="0.4", lw=1)); q.text(a + 0.02, 0.1, "$w$", fontsize=13)
    ax[0].text(0.03, 0.24, "stretched\nmuch", color=pal.RED, fontsize=11.5, ha="center"); ax[0].text(0.68, 0.2, "stretched little", color=pal.UPPER, fontsize=11.5); ax[1].text(0.62, 0.2, "same tension everywhere", fontsize=11.5); ax[1].annotate("", (0.13, 0.36), (0.2, 0.36), arrowprops=dict(arrowstyle="-|>", color=pal.INK, lw=1.6)); save(fig, "ch12_string.pdf")


def pc(v, d=1):
    v *= 100; return ("%.0f" if v >= 9.95 else "%%.%df" % d) % v + "\\,\\%"


def exp_panel():
    s, u, r, b = stored("static", run_static), stored("pulse", run_pulse), stored("random", run_random), stored("backbone", run_backbone); R = {int(q["p"]): q for q in s["rows"]}
    for k, v in dict(N=count(s["n"]), Fone="%.0f" % s["hz"][0], Fpick=", ".join("%.0f" % s["hz"][i] for i in s["picked"]), Tr="%.0f" % s["t_train"], Tone="%.1f" % (s["t_train"] / 80), Tms="%.0f" % (1e3 * np.mean([q["ti"] for q in s["rows"]])), Twenty=pc(s["samples"]["20"][0]), Thirtyfive=pc(s["samples"]["35"][0]), Eighty=pc(s["samples"]["80"][0]), Terms=len(Fitted().ice.quad_idx) + len(Fitted().ice.cub_idx)).items():
        num("cbb" + k, v)
    q = R[20000]; num("cbbWfull", "%.2f" % q["full"]); num("cbbWlin", "%.1f" % q["lin"]); num("cbbWice", "%.2f" % q["ice"][0]); num("cbbWgal", "%.2f" % q["gal"][0]); num("cbbGalStiff", pc(1 - q["gal"][0] / q["full"])); num("cbbFieldIce", pc(q["ice"][1])); num("cbbFieldStat", pc(q["static"][1])); num("cbbFieldAll", pc(q["all"][1])); num("cbbLowIce", pc(R[1000]["ice"][1])); num("cbbLowStat", pc(R[1000]["static"][1], 2)); num("cbbWhigh", "%.1f" % R[50000]["full"]); num("cbbHighAll", pc(R[50000]["all"][1])); num("cbbRich", "%.2f" % q["rich"][0])
    rows = [["%s" % count(q["p"])] + ["%.3f" % v if v < 9.95 else "%.1f" % v for v in (q["full"], q["lin"], q["gal"][0], q["ice"][0], q["static"][0])] + [pc(q["ice"][1]), pc(q["static"][1], 2 if q["static"][1] < 1e-3 else 1), pc(q["all"][1])] for q in s["rows"]]
    (TAB / "ch12_static_v4.tex").write_text("\\begin{tabular}{@{}rrrrrrrrr@{}}\n\\toprule\n & \\multicolumn{5}{c}{deflection of the centre / thickness} & \\multicolumn{3}{c}{error of the whole field} \\\\\n\\cmidrule(lr){2-6}\\cmidrule(l){7-9}\npressure & full & linear & exact force & fitted & with static & fitted & with static & with static part \\\\\n(Pa) & & & on four modes & & part & & part & and stretching \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n" % " \\\\\n".join(" & ".join(x) for x in rows))
    e = np.array(s["strain"][2]) * 1e6; [num("cbbE" + n + k, "%.0f" % e[i, j]) for i, n in enumerate(("full", "modes", "all", "lin")) for j, k in enumerate(("Up", "Low", "Mid"))]; q = R[5000]["rbf"]; num("cbbRbfLin", "%.1f" % R[5000]["lin"]); num("cbbRbfBoth", pc(max(abs(abs(v[0]) / R[5000]["full"] - 1) for v in q["both"].values()))); num("cbbRbfUp", pc(abs(q["one"]["1"][0] / R[5000]["full"] - 1))); num("cbbRbfDown", pc(abs(q["one"]["-1"][0] / R[5000]["full"] - 1))); num("cbbRbfFar", "%.1f" % R[50000]["rbf"]["both"]["1"][0])
    d = u["5e-05"]; mx = lambda k: max(map(abs, d[k])); num("cbbPfull", "%.2f" % mx("full")); num("cbbPice", "%.2f" % mx("ice")); num("cbbPlin", "%.1f" % mx("lin")); num("cbbPerr", pc(d["err"])); num("cbbPtf", "%.0f" % d["tf"]); num("cbbPti", "%.2f" % d["ti"]); q = u["split"]; num("cbbRep", pc(q["modes"]["representability"])); num("cbbDyn", pc(q["modes"]["dynamics"])); num("cbbTot", pc(q["modes"]["total"])); num("cbbRichT", pc(q["rich"]["total"])); num("cbbRichN", q["rich"]["size"])
    for t, k in (("", "4000"), ("L", "1000")):
        q = r[k]; [num("cbbR%s%s" % (t, n), "%.2f" % np.mean(q[m]["rms"])) for n, m in (("full", "full"), ("ice", "ice"), ("lin", "lin"))]; num("cbbR%sLo" % t, "%.2f" % min(q["full"]["rms"])); num("cbbR%sHi" % t, "%.2f" % max(q["full"]["rms"])); num("cbbR%serr" % t, pc(abs(np.mean(q["ice"]["rms"]) / np.mean(q["full"]["rms"]) - 1))); [num("cbbR%speak%s" % (t, n), "%.1f" % np.mean(q[m]["peak"])) for n, m in (("Full", "full"), ("Ice", "ice"), ("Lin", "lin"))]
    q = r["4000"]; num("cbbTfull", "%.0f" % (q["t_full"] / 60)); num("cbbTice", "%.1f" % q["t_ice"]); num("cbbPathA", pc(q["path"][0])); num("cbbPathB", pc(q["path"][2])); num("cbbDb", "%.0f" % (20 * np.log10(4000 / 2e-5))); v = stored("halfstep", run_halfstep); print("half", v); num("cbbHalf", pc(abs(v[1] / v[0] - 1))); v = stored("steps", run_steps); print(v); num("cbbStepA", pc(v["200"])); num("cbbStepB", pc(v["1600"])); f_ = np.array(q["psd"][0]); num("cbbHill", "%.0f" % round(float(f_[np.argmax(q["psd"][1])]), -1)); num("cbbNinety", "%.0f" % (96 * q["t_full"] / 3600)); num("cbbDbL", "%.0f" % (20 * np.log10(1000 / 2e-5)))
    q = np.array(b["full"]), np.array(b["ice"]); num("cbbBerr", pc(np.abs(q[1][:, 1] / q[0][:, 1] - 1).max())); num("cbbBlo", "%.0f" % q[0][0, 1]); num("cbbBhi", "%.0f" % q[0][-1, 1]); num("cbbBamp", "%.1f" % q[0][-1, 0])
    # figures
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained", width_ratios=[1.15, 1]); a = ax[0]; m = Fitted(); P = np.linspace(0, 5e4, 26); w, q = [0.0], None
    for z in P[1:]:
        q = m.static(z, q); w.append((m.V @ q + z * m.rem)[panel().mid] / H)
    x = np.array([v["p"] for v in s["rows"]]) / 1e3; a.plot(P / 1e3, w, color=BLUE, lw=2.2, label="fitted, 4 modes"); a.plot(P / 1e3, P / 1e3 * R[1000]["lin"], color=GREY, label="linear"); a.plot(np.r_[0, x], np.r_[0, [v["gal"][0] for v in s["rows"]]], "^--", color=GOLD, label="exact force, 4 modes"); a.plot(x, [v["full"] for v in s["rows"]], "o", color=RED, ms=8, label="full model"); a.set(xlabel="pressure (kPa)", ylabel="deflection / thickness", ylim=(0, 3.6), title="Centre of the panel"); a.legend(loc="lower right", fontsize=11)
    a = ax[1]; z = np.array([1, -1]); [a.plot(e[i, :2], z, ls, color=c, lw=2.2, ms=7, label=t) for i, c, ls, t in ((0, RED, "o-", "full model"), (2, BLUE, "s--", "fitted, with stretching"), (1, GOLD, "^-", "fitted, modes only"))]; a.axvline(0, color="k", lw=0.8); a.set(xlabel="strain ($10^{-6}$)", yticks=[-1, 0, 1], yticklabels=["bottom", "middle", "top"], title="Through the thickness, 20 kPa", ylim=(-1.3, 1.9)); a.legend(loc="upper left", fontsize=11); save(fig, "ch12_static.pdf")
    q = r["4000"]; f, A, B, C = map(np.array, q["psd"]); fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained"); a = ax[0]; k = (f > 10) & (f < 1500); a.semilogy(f[k], C[k], color=GREY, label="linear"); a.semilogy(f[k], A[k], color=RED, lw=3, alpha=0.6, label="full model"); a.semilogy(f[k], B[k], color=BLUE, lw=1.4, label="fitted"); a.set(xlabel="frequency (Hz)", ylabel="spectrum of deflection / thickness (1/Hz)", title="Pressure of %d dB" % round(20 * np.log10(4000 / 2e-5))); a.legend(); L = np.array(r["level"]); a = ax[1]; a.loglog(L[:, 0], L[:, 2], color=GREY, label="linear"); a.loglog(L[:, 0], L[:, 1], color=BLUE, lw=2.2, label="fitted"); a.loglog([1000, 4000], [np.mean(r[k_]["full"]["rms"]) for k_ in ("1000", "4000")], "o", color=RED, ms=8, label="full model"); a.set(xlabel="rms pressure (Pa)", ylabel="rms deflection / thickness", title="Louder is not proportionally worse"); a.legend(); save(fig, "ch12_random.pdf")
    print({k: v for k, v in NUM.items()})


def exp_curved():
    """Figures and numbers of the curved set of states, the inertia of the stretching and the backbone with its two branches."""
    d, n, b, u = (stored(k, globals()["run_" + k]) for k in ("curved", "inertia", "branch", "pulse")); s = stored("backbone", run_backbone); hz = stored("static", run_static)["hz"][0]
    num("cbbMdT", d["tangents"]); num("cbbMdSec", "%.1f" % d["seconds"]); [num("cbbMd" + k, pc(q[2])) for k, q in zip(("Low", "Mid", "High"), d["rows"])]; [num("cbbFit" + k, pc(q[3])) for k, q in zip(("Low", "Mid", "High"), d["rows"])]; num("cbbCubFlat", pc(d["cubic"][0][1] - 1, 0)); num("cbbCubCurved", pc(d["cubic"][0][2] - 1, 2)); num("cbbCubHalf", pc(d["cubic"][2][2] - 1)); num("cbbCubOne", pc(d["cubic"][3][2] - 1)); num("cbbPlane", count(round(d["plane"], -2))); num("cbbPlaneR", "%.0f" % (d["plane"] / hz)); P = {q[0]: q for q in n["points"]}; r = d["plane"] / hz; form = lambda r: 2 / 3 * (1 + r ** 2 / (2 * (r ** 2 - 4))); num("cbbInThree", pc(P[3.0][1] - 1, 0)); num("cbbInSix", pc(P[6.0][1] - 1, 0)); num("cbbInTen", pc(P[10.0][1] - 1, 1)); num("cbbInPanel", pc(form(r) - 1, 2))
    O = np.array([q[:4] for q in b["odd"]]); bad = O[:, 3] > 5; num("cbbUnLo", "%.0f" % O[bad, 1].min()); num("cbbUnHi", "%.0f" % O[bad, 1].max()); num("cbbUnRate", "%.0f" % O[:, 3].max()); num("cbbDampRate", "%.0f" % (0.02 * 2 * np.pi * hz)); F = {round(q["a"], 2): q for q in b["free"]}; g = F[1.95]; num("cbbAsLo", "%.2f" % g["full"][0]); num("cbbAsHi", "%.2f" % max(g["full"])); num("cbbAsSt", "%.3f" % max(F[1.6]["full"])); S = np.array([q[:4] for q in b["second"]]); q = min(b["second"], key=lambda q: abs(q[1] - 325)); num("cbbTwoAmp", "%.1f" % abs(q[5][1])); num("cbbTwoHz", "%.0f" % round(2 * S[np.argmax(np.abs(S[:, 2] - S[:, 3]) > 0.1), 1], -1))
    # the curved set of states
    fig = plt.figure(figsize=(9.6, 4.0), layout="constrained"); G = fig.add_gridspec(1, 2, width_ratios=[1, 1.25]); a = fig.add_subplot(G[0]); w = np.linspace(-0.3, 0.3, 61); a.plot(w, -4 / 3 * w ** 2, color=BLUE, lw=2.6, label="point may slide"); a.axhline(0, color=GOLD, lw=2.6, label="only up and down"); a.plot([0.2], [-4 / 3 * 0.04], "o", color=RED, ms=8); k = -8 / 3 * 0.2; a.annotate("", (0.29, -4 / 3 * 0.04 + 0.09 * k), (0.2, -4 / 3 * 0.04), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2, mutation_scale=15)); a.text(0.13, -0.092, "tangent", color=RED); a.set(xlabel="upward displacement $w$", ylabel="sideways displacement $x$", title="String", ylim=(-0.125, 0.045)); a.legend(loc="upper center", ncol=1)
    a = fig.add_subplot(G[1], projection="3d"); th = np.array(d["side"]["theta"]); x, y = np.meshgrid(np.linspace(-1.5, 1.5, 31), np.linspace(-0.6, 0.6, 21)); z = 0.5 * (th[0, 0] * x * x + 2 * th[0, 1] * x * y + th[1, 1] * y * y); a.plot_surface(x, y, 100 * z, cmap="YlGnBu", alpha=0.75, linewidth=0.2, edgecolor="0.5"); p = np.array(d["side"]["points"]); a.scatter(p[:, 0], p[:, 1], 100 * p[:, 2], color=RED, s=26, depthshade=False); a.set(xlabel="mode 1", ylabel="mode 2", title="Panel: sideways displacement (% of thickness)", xticks=(-1, 0, 1), yticks=(-0.5, 0, 0.5), zticks=(-0.5, 0, 0.5, 1)); a.xaxis.labelpad = a.yaxis.labelpad = 6; a.view_init(26, -62); a.set_box_aspect((1.3, 1, 0.8), zoom=0.86); save(fig, "ch12_surface.pdf"); print("surface: error of the points", np.abs(p[:, 2] - 0.5 * (th[0, 0] * p[:, 0] ** 2 + 2 * th[0, 1] * p[:, 0] * p[:, 1] + th[1, 1] * p[:, 1] ** 2)).max(), np.abs(p[:, 2]).max(), p.round(4).tolist())
    # inertia
    fig, a = plt.subplots(figsize=(6.2, 3.7), layout="constrained"); x = np.geomspace(2.05, 80, 300); a.semilogx(x, form(x), color=BLUE, lw=2.4, label="formula"); a.semilogx([q[0] for q in n["points"]], [q[1] for q in n["points"]], "o", color=RED, label="integration in time"); a.axhline(1, color=GREY, ls="--", label="static solutions"); a.axvline(2, color=GREY, ls=":", lw=1.2); a.plot([r], [form(r)], "D", color=GOLD, ms=9, mec="k", label="stretching of the panel"); a.set(xlabel="frequency of the second mode / frequency of the first", ylabel="softening / static value", ylim=(0.9, 2.6), xlim=(1.9, 90)); a.set_xticks([2, 3, 5, 10, 20, 50], ["2", "3", "5", "10", "20", "50"]); a.minorticks_off(); a.legend(loc="upper right"); save(fig, "ch12_inertia.pdf")
    # backbone with both branches; growth of the asymmetry in the full model
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained", width_ratios=[1.15, 1]); a = ax[0]; y = np.where(bad, np.nan, O[:, 2]); a.plot(O[:, 1], y, color=BLUE, lw=2.4, label="same motion up and down"); a.plot(O[:, 1], np.where(np.convolve(bad, [1, 1, 1], "same") > 0, O[:, 2], np.nan), "--", color=BLUE, lw=1.8, label="the same, unstable"); k = np.argmax(np.abs(S[:, 2] - S[:, 3]) > 0.08); a.plot(S[k:, 1], np.maximum(S[k:, 2], S[k:, 3]), color=GOLD, lw=1.8, label="more to one side"); q = np.array(s["full"]); a.plot(q[:, 1], q[:, 0], "o", color=RED, ms=8, label="full model, released"); a.set(xlabel="frequency of free vibration (Hz)", ylabel="largest deflection / thickness", ylim=(0, 3.0), xlim=(195, 385), title="Frequency rises with amplitude"); a.legend(loc="lower right"); a = ax[1]; x = 10 * np.arange(11)
    for z, c, l in ((1.95, RED, "301 Hz"), (1.6, BLUE, "274 Hz")):
        a.semilogy(x, F[z]["full"], "o-", color=c, label="full model" if c == RED else None); a.semilogy(x, F[z]["ice"], "--", color=c, lw=1.4, label="fitted model" if c == RED else None); a.text(4, {RED: 0.032, BLUE: 0.0048}[c], "started at " + l, color=c)
    a.set(xlabel="time (ms)", ylabel="mean deflection / thickness", title="A small push to one side", ylim=(8e-4, 1)); a.legend(loc="upper left"); save(fig, "ch12_backbone.pdf")
    fig, a = plt.subplots(figsize=(6.4, 2.9), layout="constrained"); q = u["split"]; v = [q["modes"]["representability"], q["modes"]["dynamics"], q["rich"]["total"], q["modes"]["total"]]; a.barh(range(4), v, color=[GREY, GOLD, GOLD, BLUE], edgecolor="k", lw=0.6); a.set_yticks(range(4), ["best with four modes", "exact force, four modes", "exact force, with\nstretching shapes", "fitted force, four modes"]); a.invert_yaxis(); a.set(xscale="log", xlim=(5e-3, 1.5), xlabel="error over the pulse"); a.grid(axis="y", visible=False); save(fig, "ch12_split.pdf"); print({k: v for k, v in NUM.items()})


def exp_identify():
    o = stored("identify", run_identify); T = o["table"]; rows = []
    for k in ("0.0", "0.0001", "0.001", "0.01", "0.1"):
        t = T[k]; g = lambda q: "%d" % t[q]["found"]; h = lambda q, z: sci(t[q][z]) if t[q]["found"] > 15 else "--"; rows.append(["0" if k == "0.0" else pc(float(k), 2 if float(k) < 1e-3 else 1 if float(k) < 1e-2 else 0), g("square"), g("few"), g("many14"), h("few", "z"), h("many14", "f"), h("many14", "z")])
    (TAB / "ch12_identify_v4.tex").write_text("\\begin{tabular}{@{}rrrrrrr@{}}\n\\toprule\n & \\multicolumn{3}{c}{successes in 30 trials} & 14 samples & \\multicolumn{2}{c}{100 samples, 14 states} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-5}\\cmidrule(l){6-7}\nnoise & 14 samples, $\\omega^2$ & 14 samples, $\\mathrm i\\omega$ & 100 samples, $\\mathrm i\\omega$ & damping & frequency & damping \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n" % " \\\\\n".join(" & ".join(x) for x in rows)); num("cbbIz", " to ".join("%.1f" % (100 * v) for v in (min(o["z"]), max(o["z"])))); num("cbbIf", ", ".join("%.0f" % v for v in o["f"])); num("cbbIsq", T["0.0"]["square"]["found"]); num("cbbIsqZ", sci(T["0.0"]["square"]["z"])); num("cbbIfew", T["0.0"]["few"]["found"]); num("cbbIfewZ", sci(T["0.0"]["few"]["z"])); num("cbbIextra", "%.0f" % round(T["0.01"]["many14"]["extra"])); num("cbbImany", T["0.01"]["many14"]["found"]); num("cbbIsqOne", T["0.01"]["square"]["found"]); num("cbbIfOne", sci(T["0.01"]["many14"]["f"], 1)); num("cbbIzOne", sci(T["0.01"]["many14"]["z"])); num("cbbIzmin", sci(min(o["z"])))
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8), layout="constrained"); a = ax[0]; f, x = map(np.array, o["samples"]); a.semilogy(f, x / x.max(), ".", color=BLUE, ms=6, label="100 samples"); [a.axvline(v, color=GREY, lw=1, ls=":") for v in o["f"]]; a.set(xlabel="frequency (Hz)", ylabel="response / largest", title="What is measured"); a.legend(); a = ax[1]
    for (k, v), c in zip(o["sv"].items(), (GREY, BLUE, RED)):
        a.semilogy(np.arange(1, 31), v[:30], "o-", ms=4, color=c, label={"0.0": "no noise", "0.001": "0.1 %", "0.01": "1 %"}[k])
    a.axvline(14, color="k", lw=1, ls="--"); a.text(14.5, 0.3, "14 kept", fontsize=11.5); a.set(xlabel="number", ylabel="singular value / largest", title="How many states?", ylim=(1e-13, 3)); a.legend(loc="lower left"); save(fig, "ch12_identify.pdf"); print(rows)


def exp_matrices():
    o = stored("matrices", run_matrices); rows = [["0" if k == "0.0" else pc(float(k), 1 if float(k) < 1e-2 else 0)] + [sci(v, 1) for v in (t["all"][0], t["known"][0], t["all"][1], t["known"][1])] for k, t in o["table"].items()]
    (TAB / "ch12_matrices_v4.tex").write_text("\\begin{tabular}{@{}rrrrr@{}}\n\\toprule\n & \\multicolumn{2}{c}{mass} & \\multicolumn{2}{c}{stiffness} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\nnoise & all fitted & modes known & all fitted & modes known \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n" % " \\\\\n".join(" & ".join(x) for x in rows)); q = o["table"]["0.01"]; num("cbbMgain", "%.0f" % (q["all"][1] / q["known"][1])); q = o["table"]["0.1"]; num("cbbMgainTen", "%.0f" % (q["all"][1] / q["known"][1])); num("cbbMn", o["n"]); num("cbbMr", o["r"]); num("cbbMclean", pc(o["table"]["0.0"]["all"][0]))


def listing():
    tex = BOOK / "chapters" / "ch12.tex"
    if not tex.exists():
        return
    body = re.search(r"\\begin\{lstlisting\}\[caption=.*?label=\{lst:ni-try\}\]\n(.*?)\\end\{lstlisting\}", tex.read_text(), re.S).group(1); r = subprocess.run([sys.executable, "-c", body], capture_output=True, text=True); assert r.returncode == 0, r.stderr; (TAB / "ch12_try_output_v4.txt").write_text(r.stdout); print(r.stdout)


def run_steps():
    """The full model under the same random pressure with two time steps, 0.2 s."""
    p = panel(); n = 2000; q = pressure(0, 4000)[:n + 1]; a = p.motion(q, DT) / H; t = np.arange(2 * n + 1) / 2; b = p.motion(np.interp(t, np.arange(n + 1), q), DT / 2)[::2] / H; return {str(k): float(np.linalg.norm(a[:k] - b[:k]) / np.linalg.norm(b[:k])) for k in (200, 400, 800, 1600, 2000)}


def run_halfstep():
    """Rms deflection of the fitted model for the same eight pressure histories with two time steps."""
    m, p = Fitted(), panel(); P = np.array([pressure(s, 4000) for s in range(8)]).T; n = len(P); fine = np.array([np.interp(np.arange(2 * n - 1) / 2, np.arange(n), P[:, k]) for k in range(8)]).T; return [float((m.motion(q, dt, p.c) @ m.w / H)[k:].std(axis=0).mean()) for q, dt, k in ((P, DT, 1000), (fine, DT / 2, 2000))]


def main():
    todo = sys.argv[1:] or ["exp_hand", "exp_panel", "exp_curved", "exp_identify", "exp_matrices", "listing"]
    for f in todo:
        globals()[f](); print(f, flush=True)
    if not sys.argv[1:]:
        (TAB / "numbers_ch12_v4.tex").write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items()))


if __name__ == "__main__":
    main()
