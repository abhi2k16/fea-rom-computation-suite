# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch09_assets.py -- numbers, figures and tables of Chapter 13 (balanced truncation, Krylov, second-order bases; file ch09 since version 3), version 4.

An oscillator by hand; a positioning arm with actuator and sensor (ch09_arm.py): which modes matter, six reductions at equal size, static correction,
error against frequency, bound, cost, feedback; units in the Lyapunov equations and order of matching on the beam of version 3; moments matched on a
small system.  Writes figures/ch09_*.pdf, tables/ch09_*_v4.tex, tables/numbers_ch09_v4.tex (prefix cbs).  Mesh: materials_meshes.py (ch09).
Run from the repository root with one thread (about five minutes the first time, then cached):
    OMP_NUM_THREADS=1 PYTHONPATH=fea_engine/src:rom_engine/src python packages_book/book_v4/scripts/ch09_assets.py [exp_arm ...]
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.linalg as la
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / "scripts"))

import palette as pal                                                           # sketches; plots keep the colours of ch17_assets
from ch09_arm import Arm
from ch17_assets import BLUE, CACHE, FIG, GOLD, GREY, RED, TAB                    # also sets the figure style
from rom_engine.balanced_truncation import BalancedTruncationROM, SingularPerturbationROM, hankel_singular_values
from rom_engine.krylov import KrylovROM
from rom_engine.soar import SOARROM, soar_basis, undamped_krylov_basis

NUM = {}
NMODES, RS = 80, (6, 8, 12, 16, 20, 24, 32)


def num(k, v):
    NUM[k] = str(v)


def sci(x, d=0):
    if not x:
        return "0"
    m, e = f"{x:.{d}e}".split("e"); return f"${m}\\times10^{{{int(e)}}}$"


def count(n):
    return "{:,}".format(int(n)).replace(",", "\\,")


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", dpi=250); plt.close(fig)


def stored(name, run):
    f = CACHE / ("ch09_%s.json" % name)
    if not f.exists():
        f.write_text(json.dumps(run()))
    return json.loads(f.read_text())


def arr(ax, p, q, color=None, lw=2.4, style="-|>", size=16):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle=style, color=color or pal.INK, lw=lw, mutation_scale=size, shrinkA=0, shrinkB=0))


sweep = lambda m, w: np.array([m[4] @ np.linalg.solve(-x * x * m[0] + 1j * x * m[1] + m[2], m[3]) for x in w])    # second-order model (M, C, K, b, c)
_A = {}


def arm():
    if not _A:
        A = Arm(); f = CACHE / "ch09_full.npz"
        if not f.exists():
            w = np.linspace(0.05, 30, 300); t = time.perf_counter(); H = A.full(w * A.w1); np.savez(f, w=w, H=H, t=(time.perf_counter() - t) / len(w), t2=A.t_modes)
        d = np.load(f); R = (A.V.T @ A.b) * (A.V.T @ A.c); z = (A.alpha / np.sqrt(A.lam) + A.beta * np.sqrt(A.lam)) / 2; _A.update(A=A, w=d["w"], H=d["H"], t=float(d["t"]), t_modes=float(d["t2"]), R=R, z=z, peak=np.abs(R) / (2 * z * A.lam), top=np.abs(d["H"]).max(), st=A.static())
    return _A


def reductions(r):
    """The reductions of the arm with r states: name -> function of the scaled frequency."""
    s = arm(); A, R = s["A"], s["R"]; k = r // 2; o = np.sort(np.argsort(-s["peak"])[:k]); m = A.modal(NMODES); rest = lambda i: s["st"] - np.sum((R / A.lam)[i]); w1 = A.w1; low, dom = A.modal(k), A.modal(o); bt = BalancedTruncationROM.from_MCK(m[0], m[2], m[3], m[4], C=m[1], r=r); sp_ = SingularPerturbationROM.from_MCK(m[0], m[2], m[3], m[4], C=m[1], r=r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); so = SOARROM.from_MCK(A.M, A.K, A.b, A.c, C=A.C, k=k); un = SOARROM.from_MCK(A.M, A.K, A.b, A.c, C=A.C, k=k, basis="undamped"); kr = KrylovROM.from_MCK(w1 ** 2 * A.M, A.K, A.b, A.c, C=w1 * A.C, k=r)
    return dict(low=lambda w: sweep(low, w), lowst=lambda w: sweep(low, w) + rest(slice(k)), dom=lambda w: sweep(dom, w), domst=lambda w: sweep(dom, w) + rest(o), bt=lambda w: np.ravel(bt.frequency_response(w)), btst=lambda w: np.ravel(sp_.frequency_response(w)) + rest(slice(None)), soar=lambda w: np.ravel(so.frequency_response(w * w1)), und=lambda w: np.ravel(un.frequency_response(w * w1)), kry=lambda w: np.ravel(kr.frequency_response(w)), _bound=bt.h_infinity_error_bound(), _stable=(bt.is_stable(), kr.is_stable()))


# ---------------------------------------------------------------- the arm
def exp_arm():
    s = arm(); A, w, H, top = s["A"], s["w"], s["H"], s["top"]
    def run():
        out = {}
        for r in RS:
            m = reductions(r); out[str(r)] = {k: (float(np.abs(f(w) - H).max() / top), float(np.mean(np.abs(f(w) - H) / np.abs(H)))) for k, f in m.items() if k[0] != "_"}; out[str(r)].update(bound=float(m["_bound"] / top), stable=[bool(v) for v in m["_stable"]]); print(r, out[str(r)], flush=True)
        return out
    d = stored("arm", run); E = lambda k, r, i=0: d[str(r)][k][i]; assert all(all(v["stable"]) for v in d.values()); names = (("low", "lowest modes"), ("dom", "modes ranked by the port"), ("domst", "\\quad with static part of the rest"), ("bt", "balanced truncation"), ("btst", "\\quad with static part of the rest"), ("soar", "SOAR"), ("und", "second-order Krylov, undamped"), ("kry", "first-order Krylov"))
    with open(TAB / "ch09_arm_v4.tex", "w") as fh:
        c = (8, 12, 16, 24, 32); fh.write("\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\n & \\multicolumn{5}{c}{states} \\\\\n\\cmidrule(l){2-6}\nreduced model from & " + " & ".join(map(str, c)) + " \\\\\n\\midrule\n" + "".join(f"{n} & " + " & ".join(sci(E(k, r)) for r in c) + " \\\\\n" for k, n in names) + "\\bottomrule\n\\end{tabular}\n")
    m80 = A.modal(NMODES); full80 = sweep(m80, w); num("cbsN", count(A.n)); num("cbsEightyModes", NMODES); num("cbsNe", count(len(A.mesh.elements))); num("cbsFone", f"{A.w1 / 2 / np.pi:.0f}"); num("cbsT", f"{s['t']:.1f}"); num("cbsSweep", f"{300 * s['t'] / 60:.0f}" if 300 * s["t"] > 90 else f"{300 * s['t']:.0f}"); num("cbsEighty", sci(np.abs(full80 - H).max() / top)); num("cbsZlo", f"{100 * s['z'][:12].min():.1f}"); num("cbsZhi", f"{100 * s['z'][np.sqrt(A.lam) < 30 * A.w1].max():.1f}"); num("cbsModesIn", int((np.sqrt(A.lam) < 30 * A.w1).sum())); num("cbsLowEight", sci(E("low", 8))); num("cbsBtEight", sci(E("bt", 8))); num("cbsDomEight", sci(E("dom", 8))); num("cbsGain", count(round(E("low", 8) / E("bt", 8), -2))); num("cbsUndEight", sci(E("und", 8))); num("cbsUnd", sci(E("und", 24))); num("cbsKry", sci(E("kry", 24))); num("cbsSoar", sci(E("soar", 24))); num("cbsSoarBig", sci(E("soar", 32))); num("cbsBtTw", sci(E("bt", 24))); num("cbsBtSt", sci(E("btst", 24))); num("cbsDomTw", sci(E("dom", 24))); num("cbsDomSt", sci(E("domst", 24))); num("cbsLowMeanSt", sci(E("domst", 24, 1))); num("cbsLowMean", sci(E("dom", 24, 1))); ra = [d[str(r)]["bound"] / E("bt", r) for r in RS]; num("cbsBndLo", f"{min(ra):.0f}"); num("cbsBndHi", f"{max(ra):.0f}"); num("cbsLowTw", sci(E("low", 24))); num("cbsLowTt", sci(E("low", 32))); print(ra)
    m = reductions(8); fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.9), layout="constrained", width_ratios=[1.35, 1]); a = ax[0]; a.semilogy(w, np.abs(H), color="k", lw=3, alpha=0.35, label="full"); a.semilogy(w, np.abs(m["low"](w)), "--", color=GOLD, label="four lowest modes"); a.semilogy(w, np.abs(m["bt"](w)), color=BLUE, label="balanced, 8 states"); a.set(xlabel="frequency / first natural frequency", ylabel="tip displacement / force (mm/N)", title="Response at the sensor"); a.set_ylim(top=60 * np.abs(H).max()); a.legend(loc="upper right"); a = ax[1]
    for k, c, l, st in (("low", GOLD, "lowest modes", "s-"), ("bt", BLUE, "balanced", "o-"), ("domst", GREY, "ranked, static part", "^--"), ("soar", "k", "SOAR", "d:"), ("und", RED, "Krylov, undamped", "o-")):
        a.semilogy(RS, [E(k, r) for r in RS], st, ms=5, color=c, label=l)
    a.set(xlabel="states", title="Largest error / largest response", ylim=(1e-9, 1e4)); a.legend(loc="upper right", fontsize=10.5, ncols=1); save(fig, "ch09_arm.pdf")


def exp_rank():
    s = arm(); A = s["A"]; n = 16; p = s["peak"][:n] / s["peak"].max(); f = np.sqrt(A.lam[:n]) / A.w1; m = A.modal(NMODES); S = BalancedTruncationROM.from_MCK(m[0], m[2], m[3], m[4], C=m[1], r=8); h = np.asarray(S.hsv); o = np.argsort(-s["peak"]); est = s["peak"][o] / 2; pair = h[::2][:12]; pair2 = h[1::2][:12]; r = np.array([np.sqrt(a * b) for a, b in zip(pair, pair2)]) / est[:12]; print("Hankel / estimate", r); on = [i + 1 for i in range(8) if p[i] > 1e-6]; num("cbsOn", ", ".join(map(str, on[:-1])) + " and " + str(on[-1])); num("cbsFirstTwelve", ", ".join(map(str, np.sort(o[:4] + 1)))); num("cbsHsvLo", f"{r[:7].min():.2f}"); num("cbsHsvHi", f"{r[:7].max():.2f}"); fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.5), layout="constrained"); a = ax[0]; a.bar(range(1, n + 1), np.maximum(p, 1e-9), color=[BLUE if q > 1e-6 else GOLD for q in p]); a.set_yscale("log"); a.set(xlabel="mode", title="Peak of each mode at the sensor", ylim=(1e-7, 5)); a.set_xticks(range(1, n + 1, 2)); a = ax[1]; a.semilogy(range(1, 25), h[:24] / h[0], "o", color=BLUE, label="Hankel singular values"); a.semilogy(np.arange(1, 25), np.repeat(est[:12], 2) / h[0], "_", ms=14, mew=2, color=RED, label="estimate from the modes"); a.set(xlabel="index", title="Ranking of the states", ylim=(1e-8, 60)); a.legend(loc="upper right"); save(fig, "ch09_rank.pdf")
    num("cbsSilent", sci(max(p[i] for i in range(8) if p[i] <= 1e-6)))


def exp_local():
    s = arm(); w, H = s["w"], s["H"]; m = reductions(16); fig, a = plt.subplots(figsize=(6.6, 3.7), layout="constrained")
    for k, c, l in (("bt", BLUE, "balanced truncation"), ("und", RED, "Krylov, undamped"), ("soar", GREY, "SOAR")):
        a.semilogy(w, np.abs(m[k](w) - H) / s["top"], color=c, label=l)
    a.set(xlabel="frequency / first natural frequency", ylabel="error / largest response", title="16 states", ylim=(1e-13, 30)); a.legend(loc="lower right", fontsize=10.5); save(fig, "ch09_local.pdf")


def exp_cost():
    def run():
        s = arm(); A = s["A"]; m = A.modal(NMODES); w = s["w"]; T = lambda f, n=3: min((lambda t: (f(), time.perf_counter() - t)[1])(time.perf_counter()) for _ in range(n)); out = dict(full=s["t"], modes=s["t_modes"], lyap=T(lambda: BalancedTruncationROM.from_MCK(m[0], m[2], m[3], m[4], C=m[1], r=8))); out["basis"] = T(lambda: undamped_krylov_basis(A.M, A.K, A.b, 12), 2); un = SOARROM.from_MCK(A.M, A.K, A.b, A.c, C=A.C, k=12, basis="undamped"); out["online"] = T(lambda: un.frequency_response(w * A.w1)) / len(w); out["first"] = T(lambda: KrylovROM.from_MCK(A.w1 ** 2 * A.M, A.K, A.b, A.c, C=A.w1 * A.C, k=24), 1); return out
    d = stored("cost", run); print(d); num("cbsTmodes", f"{d['modes']:.1f}"); num("cbsTlyap", f"{d['lyap']:.2f}"); num("cbsTbasis", f"{d['basis']:.1f}"); num("cbsTon", f"{1e6 * d['online']:.0f}"); num("cbsTfirst", f"{d['first']:.1f}"); num("cbsFreqs", f"{max(1, round(d['basis'] / d['full']))}")


def exp_control():
    """Velocity feedback force = -g (sensor velocity): largest stable gain of reduced and full (80 modes) model."""
    s = arm(); A = s["A"]; g = np.logspace(-2, 3, 2000)
    def limit(m):
        M, C, K, b, c = m; n = len(K)
        for x in g:
            if np.linalg.eigvals(np.block([[np.zeros((n, n)), np.eye(n)], [-np.linalg.solve(M, K), -np.linalg.solve(M, C + x * np.outer(b, c))]])).real.max() > 0:
                return x / A.w1
        return np.inf
    def kry(k, c):
        V = undamped_krylov_basis(A.M, A.K, A.b, k); return A.w1 ** 2 * V.T @ (A.M @ V), A.w1 * V.T @ (A.C @ V), V.T @ (A.K @ V), V.T @ A.b, V.T @ c
    assert s["R"][2] < 0 < s["R"][0]
    ref = limit(A.modal(40)); same = limit(A.modal(40, c=A.b)); t = {k: limit(A.modal(k)) for k in (1, 2, 3)}; kr = {k: limit(kry(k, A.c)) for k in (2, 3)}; print("gain limit", ref, same, t, kr); assert np.isinf(same) and np.isinf(t[2]) and abs(t[3] / ref - 1) < 0.01 and abs(kr[3] / ref - 1) < 0.02; num("cbsGainLim", f"{1e3 * ref:.1f}"); num("cbsGainTwo", f"{1e3 * kr[2]:.1f}")
    x = np.logspace(-2, 1.3, 40); D = lambda k: [max(np.linalg.eigvals((lambda M, C, K, b, c: np.block([[0 * K, np.eye(len(K))], [-K, -C - q * np.outer(b, c)]]))(*A.modal(k))).real) for q in x]; fig, a = plt.subplots(figsize=(6.6, 3.6), layout="constrained"); a.axhline(0, color="0.6", lw=1); [a.semilogx(1e3 * x / A.w1, 100 * np.array(D(k)), ls, color=c, lw=lw, label=l) for k, ls, c, lw, l in ((40, "-", "k", 3, "40 modes"), (2, "--", GOLD, 2, "two lowest modes"), (3, ":", BLUE, 3, "three lowest modes"))]; a.set(xlabel="gain ($10^{-3}$ N s/mm)", ylabel="growth rate (% of $\\omega_1$)", title="Least damped motion with feedback", ylim=(-1.2, 1.2)); a.legend(loc="upper left"); save(fig, "ch09_control.pdf")


# ---------------------------------------------------------------- the beam of version 3 and a small system
def exp_beam():
    from fea_engine import elements
    from fea_engine.damping import RayleighDamping
    from fea_engine.geometry import generate_mesh
    from fea_engine.material import EI_beam, Material, Section
    from fea_engine.solver import FESystem
    s = FESystem(generate_mesh(dim=1, L=1.0, n=24), elements.Beam2DEulerBernoulli()); s.assemble_stiffness(EI_beam(Material(E=210e9, nu=0.3, rho=7800.0), Section(A=0.01, I=8.33e-6))); s.assemble_mass(78.0); s.assemble_damping(RayleighDamping(alpha=2.0, beta=1e-5)); s.fix_dofs([0], [0, 1]); f = np.asarray(s.free_dofs); K, M, C = (np.asarray(a)[np.ix_(f, f)] for a in (s.K, s.M, s.C)); n = len(f); b = np.zeros(n); b[n - 2] = 1.0; lam, V = la.eigh(K, M); w1 = np.sqrt(lam[0]); w = np.linspace(0.05, 8, 400); H = sweep((w1 ** 2 * M, w1 * C, K, b, b), w); top = np.abs(H).max(); err = lambda h: np.abs(np.ravel(h) - H).max() / top; raw = BalancedTruncationROM.from_MCK(M, K, b, b, C=C, r=8); T = np.diag(1 / np.sqrt(np.diag(M))); sc = BalancedTruncationROM.from_MCK(T @ M @ T, T @ K @ T / w1 ** 2, T @ b, T @ b, C=T @ C @ T / w1, r=8); num("cbsBeamN", n); num("cbsRaw", sci(err(raw.frequency_response(w * w1)))); num("cbsScaled", sci(err(np.ravel(sc.frequency_response(w)) / w1 ** 2))); num("cbsSpan", sci(np.sqrt(lam[-1] / lam[0])))
    P = V[:, :15]; m = P.T @ M @ P, P.T @ K @ P / w1 ** 2, P.T @ b, P.T @ C @ P / w1; Hp = sweep((m[0], m[3], m[1], m[2], m[2]), w); rs = range(2, 21, 2); e, bd = [], []
    for r in rs:
        q = BalancedTruncationROM.from_MCK(m[0], m[1], m[2], m[2], C=m[3], r=r); e.append(np.abs(np.ravel(q.frequency_response(w)) - Hp).max()); bd.append(q.h_infinity_error_bound())
    e, bd = np.array(e) / np.abs(Hp).max(), np.array(bd) / np.abs(Hp).max(); assert np.all(e <= bd); num("cbsBeamBndLo", f"{(bd / e).min():.1f}"); num("cbsBeamBndHi", f"{(bd / e).max():.0f}"); x = np.logspace(-2, np.log10(0.85), 40); Hx = sweep((w1 ** 2 * M, w1 * C, K, b, b), x); fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.6), layout="constrained"); a = ax[0]; a.semilogy(rs, bd, "s--", color=GREY, label="bound"); a.semilogy(rs, e, "o-", color=BLUE, label="largest error"); a.set(xlabel="states", ylabel="relative to the peak", title="Balanced truncation"); a.legend(); a = ax[1]; slope = []
    for k, c in ((1, GOLD), (2, RED)):
        Q = undamped_krylov_basis(M, K, b, k); h = sweep((w1 ** 2 * Q.T @ M @ Q, w1 * Q.T @ C @ Q, Q.T @ K @ Q, Q.T @ b, Q.T @ b), x); y = np.abs(h - Hx) / np.abs(Hx); a.loglog(x, y, "o-", ms=3, color=c, label="%d vector%s" % (k, "s" * (k > 1))); g = (y > 3e-10) & (x < 0.65); slope.append(np.polyfit(np.log(x[g]), np.log(y[g]), 1)[0])
    a.set(xlabel="frequency / first natural frequency", title="Error of undamped Krylov vectors", ylim=(1e-13, 10)); a.legend(loc="upper left", fontsize=10.5); save(fig, "ch09_beam.pdf"); print("slopes", slope); [num("cbsSlope" + t, f"{v:.1f}") for t, v in zip(("One", "Two"), slope)]


def exp_moments():
    """Number of moments that agree, for symmetric matrices, general and Rayleigh damping, force and sensor together or apart."""
    r = np.random.default_rng(0); n = 9; Q = np.linalg.qr(r.normal(size=(n, n)))[0]; K = Q @ np.diag(np.linspace(1, 6, n)) @ Q.T; X = r.normal(size=(n, n)); M = X @ X.T / n + np.eye(n); Y = r.normal(size=(n, n)); damp = dict(general=0.3 * Y @ Y.T / n, Rayleigh=0.1 * M + 0.05 * K); b, c = r.normal(size=n), r.normal(size=n)
    def mom(M, C, K, b, c):
        z = [np.linalg.solve(K, b)]; z.append(-np.linalg.solve(K, C @ z[0]))
        while len(z) < 9:
            z.append(-np.linalg.solve(K, C @ z[-1] + M @ z[-2]))
        return np.array([c @ v for v in z])
    out = {}
    for d, C in damp.items():
        for name, V in (("soar", lambda k: soar_basis(M, K, b, k, C=C)), ("und", lambda k: undamped_krylov_basis(M, K, b, k))):
            for t, s in (("same", b), ("apart", c)):
                out[d, name, t] = [int(np.argmax(np.r_[np.abs(mom(*(W.T @ A @ W for A in (M, C, K)), W.T @ b, W.T @ s) / mom(M, C, K, b, s) - 1) > 1e-8, True])) for W in (V(k) for k in (1, 2, 3))]
    print(out); assert out["general", "soar", "same"] == [2, 4, 6] and out["Rayleigh", "und", "same"] == [2, 4, 6] and out["general", "soar", "apart"] == [1, 2, 3] and out["Rayleigh", "und", "apart"] == [1, 2, 3]
    with open(TAB / "ch09_moments_v4.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}llccc@{\\qquad}ccc@{}}\n\\toprule\n & & \\multicolumn{3}{c}{sensor at the force} & \\multicolumn{3}{c}{sensor elsewhere} \\\\\n\\cmidrule(r){3-5}\\cmidrule{6-8}\ndamping & vectors from & $k=1$ & $2$ & $3$ & $1$ & $2$ & $3$ \\\\\n\\midrule\n" + "".join(f"{d} & {l} & " + " & ".join(map(str, out[d, n_, "same"] + out[d, n_, "apart"])) + " \\\\\n" for d in damp for n_, l in (("soar", "SOAR"), ("und", "undamped structure"))) + "\\bottomrule\n\\end{tabular}\n")


def exp_oscillator():
    """Figure of balancing for k = 1, c = 3; checks the numbers of the hand calculation."""
    A = np.array([[0, 1], [-1, -3.0]]); B, C = np.array([[0], [1.0]]), np.array([[1.0, 0]]); P, Q = la.solve_continuous_lyapunov(A, -B @ B.T), la.solve_continuous_lyapunov(A.T, -C.T @ C); s = np.sqrt(np.linalg.eigvals(P @ Q).real); s = np.sort(s)[::-1]; print(P, Q, s); assert np.allclose(P, np.eye(2) / 6) and np.allclose(Q, [[10 / 6, 0.5], [0.5, 1 / 6]]) and np.allclose(s, [0.5505, 0.0505], atol=1e-3); t = np.linspace(0, 2 * np.pi, 200); u = np.array([np.cos(t), np.sin(t)]); fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.8), layout="constrained")
    for a, p, q, ti, x in ((ax[0], P, Q, "Displacement and velocity", ("displacement", "velocity")), (ax[1], np.diag(s), np.diag(s), "Balanced states", ("first state", "second state"))):
        e = la.sqrtm(np.linalg.inv(q)).real @ u * 0.25; a.fill(*(la.sqrtm(p).real @ u), color=pal.UPPER, alpha=0.8, label="easy to reach"); a.plot(*e, color=pal.CRACK, lw=3.5, label="same output"); a.set(xlabel=x[0], ylabel=x[1], title=ti, aspect="equal", xlim=(-1.5, 1.5), ylim=(-1.25, 1.25))
    ax[0].legend(loc="lower left", fontsize=10.5); save(fig, "ch09_balance.pdf")


# ---------------------------------------------------------------- sketches
def fig_places():
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.1), layout="constrained"); a = ax[0]; a.add_patch(plt.Rectangle((-0.7, -0.6), 1.4, 1.2, fc=pal.LOWER, ec=pal.INK))
    for s in (-1, 1):
        a.plot([0.7 * s, 1.2 * s], [0, 0], color=pal.INK, lw=3); [a.add_patch(plt.Rectangle((1.2 * s + (0.95 * i if s > 0 else -0.95 * (i + 1)), -0.45 + 0.09 * i * i), 0.9, 0.9, angle=0, fc=pal.UPPER, ec=pal.INK)) for i in range(3)]
    arr(a, (0, 0.65), (0, 1.55), pal.LOAD, 2.4); a.plot([3.9], [0.85], "o", ms=11, color=pal.RED, mec=pal.INK); a.set(xlim=(-4.4, 4.4), ylim=(-2, 2), title="(a) spacecraft"); a = ax[1]; a.add_patch(plt.Rectangle((-2.6, -1.7), 5.2, 0.5, fc=pal.STEEL, ec=pal.INK)); a.add_patch(plt.Rectangle((-2.4, -1.2), 0.9, 3.0, fc=pal.UPPER, ec=pal.INK)); a.add_patch(plt.Rectangle((-1.5, 0.9), 2.6, 0.7, fc=pal.PLATE, ec=pal.INK)); a.add_patch(plt.Rectangle((0.4, -0.2), 0.6, 1.1, fc=pal.LEVER, ec=pal.INK)); a.plot([0.7, 0.7], [-0.75, -0.2], color=pal.INK, lw=4); a.add_patch(plt.Rectangle((-0.4, -1.2), 2.2, 0.4, fc=pal.LOWER, ec=pal.INK)); arr(a, (1.3, 1.25), (2.3, 1.25), pal.LOAD, 2.4); a.plot([0.7], [-0.72], "o", ms=11, color=pal.RED, mec=pal.INK, zorder=5); a.set(xlim=(-2.9, 2.9), ylim=(-2, 2.1), title="(b) machine tool"); a = ax[2]; a.add_patch(plt.Polygon([(-2.6, 0.45), (2.4, 0.2), (2.4, -0.2), (-2.6, -0.45)], fc=pal.UPPER, ec=pal.INK)); a.add_patch(plt.Rectangle((-3.0, -0.9), 0.4, 1.8, fc=pal.STEEL, ec=pal.INK)); arr(a, (-1.4, -1.5), (-1.4, -0.42), pal.LOAD, 2.4); a.plot([2.3], [0.0], "o", ms=11, color=pal.RED, mec=pal.INK); a.set(xlim=(-3.2, 2.9), ylim=(-2, 2), title="(c) positioning arm"); [(q.axis("off"), q.set_aspect("equal")) for q in ax]; save(fig, "ch09_places.pdf")


def fig_port():
    """The rest of the machine sees two numbers: force in, displacement out."""
    P = matplotlib.patches; fig, a = plt.subplots(figsize=(8.6, 2.5), layout="constrained")
    for y, c, t in ((1.35, pal.UPPER, "full model\n%s states" % "{:,}".format(2 * arm()["A"].n)), (0.0, pal.LOWER, "reduced model\n8 states")):
        a.add_patch(P.FancyBboxPatch((3.0, y), 2.6, 0.8, boxstyle="round,pad=0.08", fc=c, ec=pal.INK)); a.text(4.3, y + 0.4, t, ha="center", va="center"); arr(a, (1.6, y + 0.4), (2.9, y + 0.4), pal.LOAD); arr(a, (5.7, y + 0.4), (7.0, y + 0.4), pal.RED)
    a.add_patch(P.FancyBboxPatch((0.1, 0.4), 1.4, 1.35, boxstyle="round,pad=0.08", fc=pal.STEEL, ec=pal.INK)); a.text(0.8, 1.08, "controller,\nrest of the\nmachine", ha="center", va="center"); a.text(2.25, 1.98, "force", ha="center", color=pal.LOAD); a.text(6.35, 1.98, "sensor", ha="center", color=pal.RED); a.text(7.2, 1.08, "the same\nanswer?", va="center"); a.set(xlim=(-0.1, 8.4), ylim=(-0.2, 2.4)); a.axis("off"); save(fig, "ch09_port.pdf")


def listing():
    """Run the listing of the chapter and store its output."""
    s = (BOOK / "chapters" / "ch09.tex").read_text(encoding="utf-8"); i = s.index("label={lst:bt-try}"); i = s.index("\n", i) + 1; code = s[i:s.index("\\end{lstlisting}", i)]; r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True); assert r.returncode == 0, r.stderr; (TAB / "ch09_try_output.txt").write_text(r.stdout); print(r.stdout)


def main():
    CACHE.mkdir(exist_ok=True)
    for part in (fig_places, fig_port, exp_oscillator, exp_moments, exp_beam, exp_rank, exp_arm, exp_local, exp_cost, exp_control, listing):
        if len(sys.argv) < 2 or part.__name__ in sys.argv[1:]:
            t = time.time(); part(); print(part.__name__, "%.0f s" % (time.time() - t), flush=True)
    if len(sys.argv) > 1:
        print(NUM); return
    (TAB / "numbers_ch09_v4.tex").write_text("% generated by scripts/ch09_assets.py -- do not edit\n" + "".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items())); print("wrote", len(NUM), "macros")


if __name__ == "__main__":
    main()
