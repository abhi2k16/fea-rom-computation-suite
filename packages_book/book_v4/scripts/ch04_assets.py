# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch04_assets.py -- figures, tables and number macros of Chapter 4 (dynamics), version 4.

Replaces ch04_assets.py, ch04_mass.py and ch04_stability.py of version 3: the same runs, plus one mass on a spring, hand formulas for the period
error, for the mass matrices and for the critical step with damping, static correction, numerical damping, a wave in a bar, random load against
Miles' formula, and a bracket of solid elements that carries an equipment box.  The pictures of the bracket are in materials_meshes.py (ch04).
Writes figures/ch04_*.pdf, tables/ch04_*, tables/numbers_ch04.tex, tables/numbers_ch04_mass.tex.  Run from the repository root (about four
minutes the first time; the bracket is cached):
    PYTHONPATH=fea_engine/src python packages_book/book_v4/scripts/ch04_assets.py [exp_mass ...]
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import contextlib
import io
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy.linalg as sl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BOOK = Path(__file__).resolve().parents[1]
ROOT = BOOK.parents[1]
sys.path[:0] = [str(BOOK / "scripts"), str(ROOT / "fea_engine/tests")]

import palette as pal                                                           # sketches; plots keep the colours of ch17_assets
from ch17_assets import BLUE, CACHE, FIG, GOLD, GREY, RED, TAB                    # also sets the figure style
from fea_engine import Beam2DEulerBernoulli, D_plane_stress, D_solid3d, FESystem, Hex20Solid3D, Material, Quad4PlaneStress, convergence as cv
from fea_engine.damping import RayleighDamping
from fea_engine.geometry import generate_mesh
from fea_engine.loads import LoadPattern, TimeHistoryLoad
from fea_engine.material import EI_beam, Section
from fea_engine.mesh import Mesh, MultiBlockMesh, rectangle_mesh

warnings.simplefilter("ignore")
NUM, MASS = {}, {}
E, RHO, A, I, L, NEL = 210e9, 7800.0, 0.01, 8.33e-6, 2.0, 20                    # cantilever
EB, RB, LB = 1.0e9, 1000.0, 1.0                                                # bar
TIP = 2 * NEL                                                                  # unknown "uy" of the last node


def num(k, v):
    NUM[k] = str(v)


def sci(x, d=1):
    if x == 0:
        return "0"
    m, e = f"{x:.{d}e}".split("e"); return f"${m}\\times10^{{{int(e)}}}$"


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", dpi=250); plt.close(fig)


def arr(ax, p, q, color=None, lw=2.4, style="-|>", size=16):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle=style, color=color or pal.INK, lw=lw, mutation_scale=size, shrinkA=0, shrinkB=0))


def dense(a):
    return np.asarray(a.toarray() if hasattr(a, "toarray") else a)


def spring(ax, x0, x1, y, n=6, h=0.13):
    t = np.r_[x0, np.linspace(x0 + 0.12 * (x1 - x0), x1 - 0.12 * (x1 - x0), 2 * n), x1]; v = np.r_[0, 0, [h * (-1) ** i for i in range(2 * n - 2)], 0, 0]; ax.plot(t, y + v, color=pal.INK, lw=2)


# ---------------------------------------------------------------- sketches
def fig_places():
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.4), layout="constrained"); a = ax[0]; x = np.linspace(0, 10, 200)
    a.fill_between(x, 1.5 - 0.35 * np.sin(np.pi * x / 10), 2.3 - 0.35 * np.sin(np.pi * x / 10), color=pal.UPPER, ec=pal.INK); a.plot(x, 1.5 + 0.55 * np.sin(np.pi * x / 10), "--", color=pal.INK); a.plot(x, 2.3 + 0.55 * np.sin(np.pi * x / 10), "--", color=pal.INK)
    for i, q in enumerate(np.linspace(1.2, 8.8, 9)):
        y = 1.9 - 0.35 * np.sin(np.pi * q / 10) + (0.12 if i % 2 else -0.12); a.add_patch(matplotlib.patches.Ellipse((q, y), 0.42, 0.24, fc=pal.LOWER, ec=pal.INK)); arr(a, (q, y), (q, y + (0.62 if i % 2 else -0.62)), pal.LOAD, 1.8, size=11)
    for q in (0, 10):
        a.add_patch(plt.Rectangle((q - 0.25, 1.1), 0.5, 1.6, fc=pal.STEEL, ec=pal.INK))
    a.text(5, 0.35, "from above: the deck sways", ha="center"); a.set(xlim=(-0.6, 10.6), ylim=(0, 3.9), title="(a) footbridge")
    a = ax[1]; a.add_patch(plt.Rectangle((0, 0), 4.4, 0.35, fc=pal.STEEL, ec=pal.INK)); a.add_patch(plt.Polygon([(0.9, 0.35), (3.0, 0.35), (3.0, 0.6), (1.2, 0.6), (1.2, 2.9), (0.9, 2.9)], fc=pal.UPPER, ec=pal.INK)); a.add_patch(plt.Rectangle((1.2, 1.55), 1.7, 1.35, fc=pal.LOWER, ec=pal.INK)); a.text(2.05, 2.22, "box", ha="center", va="center"); t = np.linspace(0, 4.4, 300); r = np.random.default_rng(4); w = sum(r.normal() * np.sin(k * 1.9 * t + r.uniform(0, 6)) for k in range(2, 16)); a.plot(t, -0.75 + 0.075 * w, color=pal.LOAD, lw=1.8); arr(a, (3.5, 0.72), (4.4, 0.72), pal.LOAD, 2.2, "<|-|>"); a.text(2.2, -1.5, "random shaking of the base", ha="center"); a.set(xlim=(-0.2, 4.7), ylim=(-1.7, 3.3), title="(b) equipment on a launcher")
    a = ax[2]; a.add_patch(plt.Rectangle((0, 1.1), 7.6, 0.9, fc=pal.UPPER, ec=pal.INK)); a.add_patch(plt.Rectangle((2.6, 1.1), 1.5, 0.9, fc=pal.PINK, ec=pal.INK)); arr(a, (4.2, 1.55), (5.5, 1.55), pal.RED, 2.6); a.add_patch(plt.Rectangle((-2.0, 0.95), 1.3, 1.2, fc=pal.LEVER, ec=pal.INK)); arr(a, (-1.6, 2.5), (-0.4, 2.5), pal.LOAD, 2.6); a.text(-1.0, 2.75, "blow", ha="center"); a.text(3.9, 2.35, "wave runs on", ha="center"); a.text(3.8, 0.45, "microseconds count", ha="center"); a.set(xlim=(-2.3, 7.9), ylim=(0, 3.5), title="(c) impact"); [q.axis("off") for q in ax]; save(fig, "ch04_places.pdf")


def fig_oscillator():
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.6), layout="constrained", width_ratios=[0.9, 1, 1]); a = ax[0]; a.add_patch(plt.Rectangle((-0.2, 0), 0.2, 2.2, fc=pal.STEEL, ec=pal.INK)); spring(a, 0, 1.6, 1.6); a.plot([0, 0.65], [0.6, 0.6], color=pal.INK, lw=2); a.add_patch(plt.Rectangle((0.6, 0.42), 0.45, 0.36, fc=pal.DAMPER, ec=pal.INK)); a.plot([0.95, 1.6], [0.6, 0.6], color=pal.INK, lw=2); a.add_patch(plt.Rectangle((1.6, 0.2), 1.1, 1.8, fc=pal.UPPER, ec=pal.INK)); a.text(2.15, 1.1, "$m$", ha="center", va="center", fontsize=16); a.text(0.8, 1.88, "$k$", ha="center"); a.text(0.82, 0.05, "$c$", ha="center"); arr(a, (2.7, 1.1), (3.4, 1.1), pal.LOAD, 2.8); a.text(3.1, 1.3, "$f(t)$", ha="center"); arr(a, (2.15, 2.3), (2.8, 2.3), pal.INK, 1.6); a.text(2.9, 2.3, "$u$", va="center"); a.set(xlim=(-0.3, 3.6), ylim=(-0.3, 2.7), aspect="equal", title="One mass"); a.axis("off")
    t = np.linspace(0, 6, 600); a = ax[1]
    for z, c in ((0.0, GREY), (0.05, BLUE), (0.3, RED)):
        d = np.sqrt(1 - z * z); w = 2 * np.pi; a.plot(t, 1 - np.exp(-z * w * t) * (np.cos(d * w * t) + z / d * np.sin(d * w * t)), color=c, label="$\\zeta=%g$" % z)
    a.axhline(1, ls=":", color="k"); a.set(xlabel="time / period", ylabel="deflection / static", title="Load applied suddenly", ylim=(-0.1, 2.9)); a.legend(loc="upper right", ncols=1); a = ax[2]; r = np.linspace(0, 2.5, 800)
    for z, c in ((0.02, GOLD), (0.05, BLUE), (0.3, RED)):
        a.semilogy(r, 1 / np.sqrt((1 - r * r) ** 2 + (2 * z * r) ** 2), color=c, label="$\\zeta=%g$" % z)
    a.set(xlabel="load frequency / own frequency", title="Load that oscillates", ylim=(0.1, 100)); a.legend(loc="upper right"); save(fig, "ch04_oscillator.pdf")


# ---------------------------------------------------------------- models
def beam(n=NEL):
    b = FESystem(generate_mesh(dim=1, L=L, n=n), Beam2DEulerBernoulli()); b.assemble_stiffness(EI_beam(Material(E=E, nu=0.3, rho=RHO), Section(A=A, I=I))); b.assemble_mass(RHO * A); b.fix_dofs([0], ["uy", "rz"]); b.assemble_damping(RayleighDamping(0.0, 0.0)); return b


def bar(n=20):
    m = rectangle_mesh(Lx=LB, Ly=0.1, nx=n, ny=1); s = FESystem(m, Quad4PlaneStress(), thickness=0.1); s.assemble_stiffness(D_plane_stress(Material(E=EB, nu=0.0, rho=RB)), thickness=0.1); s.assemble_mass(RB * np.eye(2), thickness=0.1); s.assemble_lumped_mass(RB * np.eye(2), thickness=0.1); m.select_nodes(x=0.0, name="root"); s.fix_dofs("root", ["ux"]); s.fix_dofs(np.arange(len(m.nodes)), ["uy"]); f = s.free_dofs; return s, dense(s.K)[np.ix_(f, f)], dense(s.M)[np.ix_(f, f)], dense(s.M_lumped)[np.ix_(f, f)]


def tip_step(P):
    return TimeHistoryLoad(LoadPattern(np.array([NEL]), 0), lambda t: P)


def exp_model():
    """The cantilever: modes, checks of orthogonality and frequencies, spread of the time scales."""
    b = beam(); f, Phi = b.solve_modal(n_modes=2 * NEL - 1); Phi = np.asarray(Phi); K, M = dense(b.K), dense(b.M); w = 2 * np.pi * f; roots = np.array([1.875104069, 4.694091133, 7.854757438]); ex = roots ** 2 * np.sqrt(E * I / (RHO * A * L ** 4)) / (2 * np.pi); G = Phi.T @ K @ Phi / np.outer(w, w); H = Phi.T @ M @ Phi
    num("cdyFirstFreq", f"{f[0]:.3f}"); num("cdyFirstExact", f"{ex[0]:.3f}"); num("cdyFreqList", ", ".join(f"{v:.1f}" for v in f[1:3])); num("cdyFreqErrThree", sci(np.abs(f[:3] / ex - 1).max())); num("cdyOrthM", sci(np.abs(H - np.eye(len(f))).max())); num("cdyOrthK", sci(np.abs(G - np.eye(len(f))).max())); wm = np.sqrt(sl.eigh(K[np.ix_(b.free_dofs, b.free_dofs)], M[np.ix_(b.free_dofs, b.free_dofs)], eigvals_only=True)[-1]); num("cdySpread", f"{wm / w[0]:.0f}"); num("cdyModalAll", len(f)); num("cdyExplicitSteps", f"{np.pi * wm / w[0]:.0f}")
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 2.9), layout="constrained"); x = np.linspace(0, L, NEL + 1); s = np.linspace(0, 1, 9)
    for a, i, c in zip(ax, range(3), (pal.UPPER, pal.LOWER, pal.PLATE)):
        v = Phi[:, i].reshape(-1, 2); v = v / v[-1, 0]; h = x[1]; y = np.concatenate([[(1 - 3 * q * q + 2 * q ** 3) * v[e, 0] + h * (q - 2 * q * q + q ** 3) * v[e, 1] + (3 * q * q - 2 * q ** 3) * v[e + 1, 0] + h * (q ** 3 - q * q) * v[e + 1, 1] for q in s] for e in range(NEL)]); X = np.concatenate([x[e] + h * s for e in range(NEL)])
        for g, al in ((1, 1.0), (-1, 0.35)):
            a.plot(X, 0.5 * g * y, color=c, lw=9, alpha=al, solid_capstyle="butt")
        a.plot([0, L], [0, 0], "--", color=pal.INK); a.add_patch(plt.Rectangle((-0.12, -0.35), 0.12, 0.7, fc=pal.STEEL, ec=pal.INK)); a.set(xlim=(-0.2, 2.1), ylim=(-0.72, 0.72), title="mode %d: %.1f Hz" % (i + 1, f[i])); a.axis("off")
    save(fig, "ch04_model.pdf")


# ---------------------------------------------------------------- mass matrices
def exp_mass():
    ex = (np.pi / 2) ** 2 * EB / (RB * LB ** 2); ns = [4, 8, 16, 32, 64]; err = {k: [] for k in "cla"}; hand = {k: [] for k in "cl"}
    for n in ns:
        _, K, Mc, Ml = bar(n); h = LB / n; k = np.pi / 2 / LB; c2 = EB / RB; [err[q].append(sl.eigh(K, M, eigvals_only=True)[0] / ex - 1) for q, M in (("c", Mc), ("l", Ml), ("a", 0.5 * (Mc + Ml)))]; hand["c"].append(6 * c2 / h ** 2 * (1 - np.cos(k * h)) / (2 + np.cos(k * h)) / ex - 1); hand["l"].append(4 * c2 / h ** 2 * np.sin(k * h / 2) ** 2 / ex - 1)
    fex = 1.875104069 ** 2 / (2 * np.pi * L ** 2) * np.sqrt(E * I / (RHO * A)); st = cv.run_study(lambda n: beam(n).solve_modal(n_modes=1)[0][0], [2, 4, 8, 16], exact=fex); h = 1 / np.array(ns); o = {k: cv.observed_order(h, np.abs(v)) for k, v in err.items()}
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.9), layout="constrained"); a = ax[0]; a.loglog([2, 4, 8, 16], st.errors / fex, "o-", color=BLUE); a.set_xticks([2, 4, 8, 16], ["2", "4", "8", "16"]); a.minorticks_off(); a.set(xlabel="elements", ylabel="relative error", title="Cantilever, first frequency: order %.1f" % st.order); a = ax[1]
    for k, c, mk, n_ in (("c", BLUE, "o", "consistent (too high)"), ("l", RED, "s", "lumped (too low)"), ("a", GOLD, "^", "average")):
        a.loglog(ns, np.abs(err[k]), mk + "-", color=c, mfc="none" if k == "l" else c, ms=9 if k == "l" else 5, label=n_)
    a.loglog(ns, (np.pi / 2 / np.array(ns)) ** 2 / 12, "k+", ms=13, label="$(kh)^2/12$"); a.set_xticks(ns, [str(n) for n in ns]); a.minorticks_off(); a.set(xlabel="elements", title="Bar, first eigenvalue"); a.legend(loc="lower left"); save(fig, "ch04_mass.pdf")
    MASS.update({"cdyMassConsCoarse": "%.2f\\,\\%%" % (100 * err["c"][0]), "cdyMassLumpCoarse": "%.2f\\,\\%%" % (-100 * err["l"][0]), "cdyMassConsFine": sci(err["c"][-1]), "cdyMassLumpFine": sci(-err["l"][-1]), "cdyMassAvgFine": sci(abs(err["a"][-1])), "cdyMassConsOrder": "%.1f" % o["c"], "cdyMassLumpOrder": "%.1f" % o["l"], "cdyMassAvgOrder": "%.1f" % o["a"], "cdyMassNFine": ns[-1], "cdyBeamFreqOrder": "%.1f" % st.order, "cdyMassHand": sci(max(abs(a - b) for k in "cl" for a, b in zip(err[k], hand[k])))})


# ---------------------------------------------------------------- time integration
def step_matrix(x, beta=0.25, gam=0.5):
    """Newmark step for u'' + u = 0 with x = omega dt, state (u, dt v)."""
    k = x * x; return np.linalg.solve(np.array([[1 + beta * k, 0], [gam * k, 1]]), np.array([[1 - (0.5 - beta) * k, 1], [-(1 - gam) * k, 1]]))


def exp_newmark():
    b = beam(); f, Phi = b.solve_modal(n_modes=1); Phi = np.asarray(Phi)[:, 0]; w, T1 = 2 * np.pi * f[0], 1 / f[0]; errs, amp, dts, hand = [], [], [], []
    for k in (10, 20, 40, 80, 160):
        t, U = b.solve_transient_implicit(TimeHistoryLoad(LoadPattern(np.array([NEL]), 0), lambda t: 0.0), 3 * T1, T1 / k, v0=Phi); ex = np.outer(np.sin(w * t) / w, Phi); errs.append(np.abs(U - ex).max() / np.abs(ex).max()); amp.append(np.abs(U[:, TIP]).max() / np.abs(ex[:, TIP]).max()); dts.append(1 / k); hand.append(6 * np.pi * (2 * np.pi / k) ** 2 / 12)
    o = cv.observed_order(np.array(dts), np.array(errs)); num("cdyNewmarkOrder", f"{o:.2f}"); num("cdyNewmarkErrCoarse", f"{100 * errs[0]:.0f}\\,\\%"); num("cdyNewmarkErrForty", f"{100 * errs[2]:.0f}\\,\\%"); num("cdyNewmarkErrFine", f"{100 * errs[-1]:.2f}\\,\\%"); num("cdyNewmarkHandFine", f"{100 * hand[-1]:.2f}\\,\\%"); num("cdyNewmarkHandCoarse", f"{100 * hand[0]:.0f}\\,\\%"); num("cdyNewmarkAmpWorst", f"{max(abs(a - 1) for a in amp) * 100:.0f}\\,\\%"); num("cdyNewmarkAmpNext", sci(max(abs(a - 1) for a in amp[1:])))
    # energy of the free vibration, all modes excited
    rng = np.random.default_rng(1); fr = b.free_dofs; K, M = (dense(q)[np.ix_(fr, fr)] for q in (b.K, b.M)); u0 = np.zeros(b.n_dof); u0[fr] = np.linalg.solve(K, rng.normal(size=len(fr))); dt = T1 / 20; t, U = b.solve_transient_implicit(TimeHistoryLoad(LoadPattern(np.array([NEL]), 0), lambda t: 0.0), 5 * T1, dt, u0=u0); U = np.asarray(U)[:, fr]; V = np.zeros_like(U)
    for i in range(len(U) - 1):
        V[i + 1] = 2 * (U[i + 1] - U[i]) / dt - V[i]
    en = 0.5 * np.einsum("ti,ij,tj->t", V, M, V) + 0.5 * np.einsum("ti,ij,tj->t", U, K, U); num("cdyEnergy", sci(np.abs(en / en[0] - 1).max()))
    # stability and period error
    x = np.linspace(0.02, 6, 900); rho = lambda g: np.array([np.abs(np.linalg.eigvals(step_matrix(v, (g + 0.5) ** 2 / 4, g))).max() for v in x]); fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.9), layout="constrained"); a = ax[0]; cd = np.where(x <= 2, 1.0, x * x / 2 - 1 + np.sqrt(np.maximum((x * x / 2 - 1) ** 2 - 1, 0)))
    a.plot(x, cd, color=RED, label="central differences"); a.plot(x, rho(0.5), color=BLUE, label="Newmark, $\\gamma=0.5$"); a.plot(x, rho(0.6), color=GOLD, label="Newmark, $\\gamma=0.6$"); a.axvline(2, ls=":", color="k"); a.set(xlim=(0, 6), ylim=(0, 3), xlabel="$\\omega\\Delta t$", title="Growth in one step"); a.legend(loc="lower right"); a = ax[1]; q = np.linspace(0.02, 3.2, 300); a.plot(q, 100 * (q / (2 * np.arctan(q / 2)) - 1), color=BLUE, label="Newmark"); r = q[q < 2]; a.plot(r, 100 * (r / (2 * np.arcsin(r / 2)) - 1), color=RED, label="central differences"); a.plot(q[q < 1.8], 100 * q[q < 1.8] ** 2 / 12, ":", color="k", label="$(\\omega\\Delta t)^2/12$"); a.axhline(0, color="k", lw=0.8); a.set(xlabel="$\\omega\\Delta t$", title="Period error (%)", ylim=(-40, 75)); a.legend(loc="upper left")
    a = ax[2]; a.loglog([10, 20, 40, 80, 160], errs, "o-", color=BLUE, label="beam, 3 periods"); a.loglog([10, 20, 40, 80, 160], hand, "k+", ms=13, label="by hand"); a.set_xticks([10, 20, 40, 80, 160], ["10", "20", "40", "80", "160"]); a.minorticks_off(); a.set(xlabel="steps per period", title="Error of Newmark"); a.legend(loc="lower left"); save(fig, "ch04_stability.pdf")


def exp_damping():
    """Rayleigh damping against frequency; numerical damping of gamma = 0.6 in the package against the eigenvalue of the step."""
    b = beam(); f, Phi = b.solve_modal(n_modes=6); Phi = np.asarray(Phi); w = 2 * np.pi * f; ray = RayleighDamping.calibrate(w[0], w[2], 0.01); num("cdyRayleighMid", f"{100 * ray.modal_ratio(w[1]):.2f}"); num("cdyRayleighSix", f"{100 * ray.modal_ratio(w[5]):.1f}"); g = 0.6; be = (g + 0.5) ** 2 / 4; dt = 1 / f[0] / 40; left, pred = [], []
    for i in range(6):
        t, U = b.solve_transient_implicit(TimeHistoryLoad(LoadPattern(np.array([NEL]), 0), lambda t: 0.0), 100 * dt, dt, beta=be, gamma=g, v0=Phi[:, i]); q = np.asarray(U) @ (dense(b.M) @ Phi[:, i]); S = step_matrix(w[i] * dt, be, g); z = np.array([0.0, dt]); ref = [0.0]
        for _ in range(100):
            z = S @ z; ref.append(z[0])
        left.append(np.abs(q[-1] - ref[-1]) / np.abs(ref).max()); pred.append(np.abs(np.linalg.eigvals(S)).max() ** 100)
    num("cdyNumDampErr", sci(max(left))); num("cdyNumDampOne", f"{pred[0]:.2f}"); num("cdyNumDampTwo", f"{pred[1]:.3f}"); num("cdyNumDampThree", sci(pred[2], 0)); fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.8), layout="constrained"); a = ax[0]; q = np.geomspace(5, 3000, 300); W = 2 * np.pi * q; al, bt = 2 * 0.01 * w[0] * w[2] / (w[0] + w[2]), 2 * 0.01 / (w[0] + w[2]); num("cdyRayAlpha", f"{al:.2f}"); num("cdyRayBeta", sci(bt)); num("cdyRayCheck", sci(max(abs(ray.alpha / al - 1), abs(ray.beta / bt - 1))))
    a.loglog(q, 100 * (al + bt * W ** 2) / 2 / W, color=BLUE, label="sum"); a.loglog(q, 100 * al / 2 / W, "--", color=GREY, label="mass part"); a.loglog(q, 100 * bt * W / 2, ":", color=GREY, label="stiffness part"); a.loglog(f, 100 * np.array([ray.modal_ratio(v) for v in w]), "o", color=RED, label="modes of the beam"); a.set(xlabel="frequency (Hz)", ylabel="damping ratio (%)", title="Rayleigh damping, fitted at modes 1 and 3", ylim=(0.05, 30)); a.legend(loc="upper left"); a = ax[1]; a.semilogy(range(1, 7), np.maximum(pred, 1e-30), "o-", color=GOLD); a.set(xlabel="mode", title="Amplitude left after 100 steps, $\\gamma=0.6$"); save(fig, "ch04_damping.pdf"); print("numerical damping", left, pred)


def exp_explicit():
    s, K, Mc, Ml = bar(); top = lambda M: np.sqrt(sl.eigh(K, M, eigvals_only=True)[-1]); dl, dc = 2 / top(Ml), s.critical_timestep(); loc = s.critical_timestep_local(np.sqrt(EB / RB), alpha=1.0); num("cdyDtcLumped", sci(dl)); num("cdyDtcConsistent", sci(dc)); num("cdyDtcRatio", f"{dl / dc:.2f}"); num("cdyDtcLocal", f"{loc / dl:.2f}"); num("cdyDtcRatioHand", f"{np.sqrt(13.5) / 2:.2f}")
    tip = np.flatnonzero(np.abs(s.mesh.nodes[:, 0] - LB) < 1e-9); load = TimeHistoryLoad(LoadPattern(tip, 0), lambda t: 1.0e5 if t < 20 * dl else 0.0); rows, keep = [], {}
    for r in (0.5, 0.9, 0.99, 1.01, 1.1):
        t, U = s.solve_transient_explicit(load, 600 * r * dl, r * dl); u = np.abs(U).max(axis=1); keep[r] = (t / dl, u); rows.append((r, u[-50:].max() / u[100:200].max(), u.max()))
    with open(TAB / "ch04_stability.tex", "w") as fh:
        fh.write("\\begin{tabular}{rrr}\n\\toprule\n$\\Delta t/\\Delta t_c$ & late/early amplitude & largest $|u|$ (m) \\\\\n\\midrule\n" + "".join(f"{r} & {sci(g) if g > 100 else f'{g:.2f}'} & {sci(m)} \\\\\n" for r, g, m in rows) + "\\bottomrule\n\\end{tabular}\n")
    num("cdyGrowUnstable", sci(rows[4][1])); num("cdyGrowJustOver", sci(rows[3][1])); damp = []
    for z in (0.1, 0.5):                                                          # mass-proportional damping: ratio z at the highest mode
        s.C = 2 * z * (2 / dl) * dense(s.M_lumped); damp.append([np.abs(s.solve_transient_explicit(load, 600 * r * dl, r * dl)[1]).max() for r in (0.999, 1.02)])
    s.C = None; num("cdyDampStable", sci(max(q[0] for q in damp))); num("cdyDampGrow", sci(min(q[1] for q in damp))); num("cdyLagHalf", f"{np.sqrt(1.25) - 0.5:.2f}"); print("explicit with damping", damp)
    fig, ax = plt.subplots(figsize=(6.2, 3.7), layout="constrained")
    for r, c in ((0.9, BLUE), (1.01, GOLD), (1.1, RED)):
        t, u = keep[r]; ax.semilogy(t, np.maximum(u, 1e-12), color=c, label="%g $\\Delta t_c$" % r)
    ax.set(xlabel="time / $\\Delta t_c$", ylabel="largest displacement (m)", ylim=(1e-6, 1e240)); ax.legend(loc="upper left"); save(fig, "ch04_explicit.pdf")


def exp_wave():
    """A force of short duration at the free end of the bar: the pulse at three times, central differences at the limit step and Newmark, against d'Alembert."""
    n = 100; s, *_ = bar(n); c, h = np.sqrt(EB / RB), LB / n; s.assemble_damping(RayleighDamping(0.0, 0.0)); tip = np.flatnonzero(np.abs(s.mesh.nodes[:, 0] - LB) < 1e-9); T = LB / c; tp = 0.2 * T; F = 1.0e5; pulse = lambda t: F * np.sin(np.pi * t / tp) ** 2 if 0 <= t <= tp else 0.0; area = 0.01; low = np.flatnonzero(s.mesh.nodes[:, 1] < 1e-9); x = s.mesh.nodes[low, 0]; low = low[np.argsort(x)]; x = np.sort(x); load = TimeHistoryLoad(LoadPattern(tip, 0), pulse); out = {}
    P = lambda t: np.where(t <= 0, 0, np.where(t >= tp, F * tp / 2, F * (np.clip(t, 0, tp) / 2 - tp / (4 * np.pi) * np.sin(2 * np.pi * np.clip(t, 0, tp) / tp))))      # integral of the pulse
    exact = lambda t: c / (EB * area) * (P(t - (LB - x) / c) - P(t - (LB + x) / c)); times = (0.5 * T, 0.9 * T, 1.5 * T)
    for name, fac, run in (("central differences, $\\Delta t=h/c$", 1, s.solve_transient_explicit), ("Newmark, $\\Delta t=h/c$", 1, s.solve_transient_implicit), ("Newmark, $\\Delta t=5h/c$", 5, s.solve_transient_implicit)):
        dt = fac * h / c; t, U = run(load, 1.5 * T, dt); out[name] = [np.asarray(U)[int(round(q / dt)), 2 * low] for q in times]
    t, U = s.solve_transient_explicit(load, 1.5 * T, 0.5 * h / c); half = max(np.abs(np.asarray(U)[int(round(q / (0.5 * h / c))), 2 * low] - exact(q)).max() for q in times); num("cdyWaveHalf", sci(half / np.abs(exact(times[0])).max()))
    scale = np.abs(exact(times[0])).max(); e = {k: max(np.abs(u - exact(q)).max() for u, q in zip(v, times)) / scale for k, v in out.items()}; k = list(e); num("cdyWaveExplicit", sci(e[k[0]])); num("cdyWaveNewmark", f"{100 * e[k[1]]:.1f}"); num("cdyWaveNewmarkBig", f"{100 * e[k[2]]:.0f}"); print("wave", e)
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.7), layout="constrained", sharey=True); st = lambda u: np.gradient(u, x) * EB / 1e6
    for a, i, q in zip(ax, range(3), times):
        a.plot(x, st(exact(q)), color="k", lw=3, alpha=0.35, label="exact")
        for (name, u), col in zip(out.items(), (RED, BLUE, GOLD)):
            a.plot(x, st(u[i]), color=col, lw=1.4, label=name)
        a.set(xlabel="$x$ (m)", title=("on its way to the clamp", "arriving", "reflected")[i], ylim=(-7, 16))
    ax[0].set_ylabel("stress (MPa)"); h_, l_ = ax[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="outside upper center", ncols=2, frameon=False); save(fig, "ch04_wave.pdf")


# ---------------------------------------------------------------- modal superposition
def exp_modal():
    b = beam(); z = 0.01; n = len(b.free_dofs) - 1; f, Phi = b.solve_modal(n_modes=n); Phi = np.asarray(Phi); w = 2 * np.pi * f; T1, P = 1 / f[0], 1000.0; dt = T1 / 200; load = tip_step(P); static = P * L ** 3 / (3 * E * I); hist = {m: b.solve_modal_superposition(load, 4 * T1, dt, m, z)[1][:, TIP] for m in (1, 2, 4, 8, n)}; t = np.arange(len(hist[1])) * dt; ref = hist[n]; cor = {m: hist[m] + static - P * (Phi[TIP, :m] ** 2 / w[:m] ** 2).sum() for m in (1, 2, 4, 8)}
    late = t > 0.02 * T1; err = {m: np.abs(hist[m] - ref).max() / ref.max() for m in hist}; ec = {m: np.abs(cor[m] - ref)[late].max() / ref.max() for m in cor}; sd = 1 + np.exp(-np.pi * z / np.sqrt(1 - z * z)); num("cdyPeakAll", f"{ref.max() / static:.3f}"); num("cdyPeakOne", f"{hist[1].max() / static:.3f}"); num("cdyPeakSDOF", f"{sd:.3f}"); num("cdyPeakRatioOne", f"{hist[1].max() / static / sd:.3f}"); num("cdyPeakCorr", f"{cor[1].max() / static:.3f}")
    num("cdyModalErrOne", f"{100 * err[1]:.1f}\\,\\%"); num("cdyModalErrFour", sci(err[4])); num("cdyModalErrEight", sci(err[8])); num("cdyModalCorOne", f"{100 * ec[1]:.1f}\\,\\%"); num("cdyModalCorFour", sci(ec[4])); num("cdyShareOne", f"{Phi[TIP, 0] ** 2 / w[0] ** 2 / (static / P):.3f}"); num("cdyShareTwo", f"{100 * Phi[TIP, 1] ** 2 / w[1] ** 2 / (static / P):.1f}")
    M1, K1 = (dense(q)[np.ix_(b.free_dofs, b.free_dofs)] for q in (b.M, b.K)); ps = Phi[b.free_dofs]; u = np.zeros(len(b.free_dofs)); us = np.linalg.solve(K1, np.eye(len(u))[list(b.free_dofs).index(TIP)]) * P; one = Phi[:, 0][b.free_dofs]; bm = lambda v: v @ K1 @ v; num("cdyEnergyMiss", f"{100 * (1 - bm(one * (one @ K1 @ us) / (one @ K1 @ one)) / bm(us)):.1f}")
    ray = RayleighDamping.calibrate(w[0], w[2], z); b.assemble_damping(ray); num("cdyPeakNewmark", f"{np.asarray(b.solve_transient_implicit(load, 4 * T1, dt)[1])[:, TIP].max() / static:.3f}")
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.9), layout="constrained"); a = ax[0]; a.plot(t / T1, ref / static, "k", lw=3, alpha=0.3, label="all %d modes" % n); a.plot(t / T1, hist[1] / static, color=RED, label="1 mode"); a.plot(t / T1, cor[1] / static, color=BLUE, label="1 mode, corrected"); a.set(xlabel="time / first period", ylabel="tip deflection / static", title="Around the first peak", xlim=(0.38, 0.62), ylim=(1.75, 1.99)); a.legend(loc="lower center"); a = ax[1]; m = [1, 2, 4, 8]; a.semilogy(m, [err[q] for q in m], "o-", color=RED, label="modes only"); a.semilogy(m, [ec[q] for q in m], "s-", color=BLUE, label="with static correction"); a.set_xticks(m); a.set(xlabel="modes", ylabel="largest error / peak", title="Error of the tip deflection"); a.legend(); save(fig, "ch04_modal.pdf"); print("modal", err, ec)


# ---------------------------------------------------------------- frequency domain, random load
def exp_harmonic():
    b = beam(); n = len(b.free_dofs) - 1; fq, Phi = b.solve_modal(n_modes=n); w = 2 * np.pi * fq; z = 0.01; ray = RayleighDamping.calibrate(w[0], w[2], z); b.assemble_damping(ray); zi = np.array([ray.modal_ratio(v) for v in w]); ph = np.asarray(Phi)[TIP]; F0 = np.zeros(b.n_dof); F0[TIP] = 1.0; stat = L ** 3 / (3 * E * I); val = lambda q: complex(np.asarray(getattr(q, "values", q))[TIP]); num("cdyHarmZeroErr", sci(abs(val(b.solve_harmonic(0.0, F0)).real / stat - 1)))
    fr = np.unique(np.r_[np.linspace(0.5, 160.0, 800), np.linspace(20.0, 22.0, 401)]); H = np.array([val(b.solve_harmonic(2 * np.pi * v, F0)) for v in fr]); Hs = lambda v: np.sum(ph * ph / (w ** 2 - (2 * np.pi * v) ** 2 + 2j * zi * w * 2 * np.pi * v)); Hm = np.array([Hs(v) for v in fr]); num("cdyHarmDiff", sci(np.abs(H - Hm).max() / np.abs(Hm).max())); k = np.abs(H).argmax(); share = ph[0] ** 2 / w[0] ** 2 / stat; num("cdyHarmPred", f"{share / 2 / z:.1f}"); num("cdyHarmPeakHz", f"{fr[k]:.1f}"); num("cdyHarmAmp", f"{np.abs(H[k]) / stat:.0f}")
    hp = fr[(np.abs(H) > np.abs(H[k]) / np.sqrt(2)) & (np.abs(fr - fr[k]) < 2)]; num("cdyHalfPower", f"{100 * (hp[-1] - hp[0]) / 2 / fr[k]:.2f}")
    # flat random force: sweep of the package, Miles with one mode, exact sum of all modes
    q = np.unique(np.r_[np.linspace(1.0, 160.0, 1600), np.linspace(18, 24, 1200)]); S, sig = b.solve_random_vibration(q, np.ones_like(q), F0, TIP); miles = ph[0] ** 2 / w[0] ** 2 * np.sqrt(np.pi * fq[0] / (4 * z)); num("cdyMiles", sci(miles, 2)); num("cdyRms", sci(sig, 2)); num("cdyMilesDiff", f"{100 * abs(sig / miles - 1):.1f}"); coarse = np.linspace(1.0, 160.0, 80); num("cdyRmsCoarse", f"{100 * (b.solve_random_vibration(coarse, np.ones(80), F0, TIP)[1] / miles - 1):+.0f}"); print("random", sig, miles)
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.9), layout="constrained"); a = ax[0]; a.semilogy(fr, np.abs(H) / stat, color=BLUE, label="solve_harmonic"); a.semilogy(fr, np.abs(Hm) / stat, "--", color="k", lw=1, label="sum over modes"); a.set(xlabel="frequency (Hz)", ylabel="tip deflection / static", title="Oscillating load at the tip"); a.legend(loc="upper center"); a = ax[1]; m = np.abs(fr - fr[k]) < 1; a.plot(fr[m], np.abs(H[m]) / stat, color=BLUE); lv = np.abs(H[k]) / stat / np.sqrt(2); a.plot([hp[0], hp[-1]], [lv, lv], "o-", color=RED); a.text(fr[k], lv - 3.5, "width $2\\zeta f_1$", ha="center", color=RED); a.set(xlabel="frequency (Hz)", title="First peak and its width at $1/\\sqrt{2}$", ylim=(0, 53)); save(fig, "ch04_harmonic.pdf")


# ---------------------------------------------------------------- bracket with an equipment box
BR = dict(zeta=0.02, psd=0.04, lo=20.0, hi=2000.0, g=9.80665, mass=1.0)


def bracket_mesh():
    """L-shaped aluminium bracket, 6 mm thick, and a box on its upright; 20-node bricks.  Returns mesh and part (0 bracket, 1 box) of every element."""
    import hex_meshes as HM
    x, y, z = np.array([0, 6, 18, 30, 42, 56, 70]) / 1e3, np.arange(6) * 0.012, np.array([0, 6, 24, 42, 60, 85, 110]) / 1e3; ids, N, el, kind = {}, [], [], []

    def nd(*q):
        if q not in ids:
            ids[q] = len(N); N.append((x[q[0]], y[q[1]], z[q[2]]))
        return ids[q]
    for i in range(6):
        for j in range(5):
            for k in range(6):
                box = 1 <= i <= 4 and k >= 4
                if k == 0 or i == 0 or box:
                    el.append([nd(i + a, j + b, k + c) for a, b, c in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))]); kind.append(int(box))
    return HM.hex20_from_hex8(Mesh(nodes=np.array(N), elements=np.array(el), dim=3)), np.array(kind)


def bracket():
    """Matrices, all modes and the sweep of the package for shaking of the base along x; cached."""
    name = CACHE / "ch04_bracket.npz"
    if not name.exists():
        m, kind = bracket_mesh(); X = m.nodes; vol = 0.05 * 0.06 * 0.05; al, bx = Material(E=70e9, nu=0.33, rho=2700.0), Material(E=70e9, nu=0.33, rho=BR["mass"] / vol); s = FESystem(MultiBlockMesh(nodes=X, blocks={"frame": m.elements[kind == 0], "box": m.elements[kind == 1]}, dim=3), {"frame": Hex20Solid3D(), "box": Hex20Solid3D()}); s.assemble_stiffness({"frame": D_solid3d(al), "box": D_solid3d(bx)}); s.assemble_mass({"frame": al.rho * np.eye(3), "box": bx.rho * np.eye(3)})
        s.fix_dofs(np.flatnonzero((X[:, 2] < 1e-9) & (X[:, 0] > 0.0299) & (X[:, 0] < 0.0561) & ((X[:, 1] < 0.0121) | (X[:, 1] > 0.0479))), [0, 1, 2]); fr = np.asarray(s.free_dofs); f, Phi = s.solve_modal(n_modes=len(fr)); w = 2 * np.pi * f; ray = RayleighDamping.calibrate(w[0], w[4], BR["zeta"]); s.assemble_damping(ray); zi = np.array([ray.modal_ratio(v) for v in w]); M = dense(s.M); r = np.zeros(s.n_dof); r[::3] = 1; out = 3 * int(np.argmin(np.linalg.norm(X - [0.03, 0.03, 0.11], axis=1)))
        q = np.unique(np.concatenate([np.geomspace(BR["lo"], BR["hi"], 160)] + [f[i] * (1 + zi[i] * np.linspace(-6, 6, 41)) for i in (0, 2, 4)])); q = q[(q >= BR["lo"]) & (q <= BR["hi"])]; F0 = -M @ r; S, sig = s.solve_random_vibration(q, np.full_like(q, BR["psd"] * BR["g"] ** 2), F0, out); np.savez(name, X=X, el=m.elements, kind=kind, f=f, Phi=np.asarray(Phi)[:, :12], ph=np.asarray(Phi)[out], z=zi, part=np.asarray(Phi).T @ (M @ r), total=r @ M @ r, q=q, S=S, sig=sig, out=out, dtc=s.critical_timestep(), parts=np.array([np.asarray(Phi).T @ (M @ np.eye(3)[np.arange(s.n_dof) % 3][:, d]) for d in range(3)]))
    return dict(np.load(name))


def exp_bracket():
    d = bracket(); f, z, ph, part, tot = d["f"], d["z"], d["ph"], d["part"], float(d["total"]); w = 2 * np.pi * f; eff = d["parts"] ** 2 / tot; S0 = BR["psd"] * BR["g"] ** 2; num("cdyBrDof", f"{len(f)}".replace("2082", "2\\,082")); num("cdyBrEl", len(d["el"])); num("cdyBrMass", f"{tot:.2f}"); num("cdyBrF", f"{f[0]:.0f}"); num("cdyBrSpread", "{:,}".format(int(round(1 / f[0] / float(d["dtc"]), -2))).replace(",", "\\,")); num("cdyBrStep", sci(float(d["dtc"])))
    with open(TAB / "ch04_bracket.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\nmode & 1 & 2 & 3 & 4 & 5 & all below 2000~Hz \\\\\n\\midrule\nfrequency (Hz) & " + " & ".join(f"{v:.0f}" for v in f[:5]) + " & \\\\\n" + "".join("share of the mass along $%s$ (\\%%) & " % n + " & ".join(f"{100 * v:.0f}" for v in e[:5]) + f" & {100 * e[f < 2000].sum():.0f} \\\\\n" for n, e in zip("xyz", eff)) + "\\bottomrule\n\\end{tabular}\n")
    q = np.unique(np.concatenate([np.linspace(BR["lo"], BR["hi"], 6000)] + [f[i] * (1 + z[i] * np.linspace(-8, 8, 400)) for i in range(5)])); q = q[(q >= BR["lo"]) & (q <= BR["hi"])]; Om = 2 * np.pi * q
    U = lambda m: -(ph[:m] * part[:m]) @ (1 / (w[:m, None] ** 2 - Om ** 2 + 2j * z[:m, None] * w[:m, None] * Om)); rms = lambda h: np.sqrt(np.trapezoid(np.abs(h) ** 2 * S0, q)); full = U(len(f)); Ha = 1 - Om ** 2 * full; acc = rms(Ha) / BR["g"]; one = 1 - Om ** 2 * U(1); miles = np.sqrt(np.pi / 2 * f[0] / (2 * z[0]) * BR["psd"]); gam = abs(ph[0] * part[0]); um = gam / w[0] ** 2 * np.sqrt(S0 * np.pi * f[0] / (4 * z[0]))
    pk = np.array([-(ph[:len(f)] * part) @ (1 / (w ** 2 - (2 * np.pi * v) ** 2 + 2j * z * w * 2 * np.pi * v)) for v in d["q"]]); num("cdyBrSweep", sci(np.abs(np.sqrt(d["S"] / S0) / np.abs(pk) - 1).max())); num("cdyBrDisp", f"{1e3 * float(d['sig']):.3f}"); num("cdyBrDispFine", f"{1e3 * rms(full):.3f}"); num("cdyBrDispMiles", f"{1e3 * um:.3f}"); num("cdyBrDispDiff", f"{100 * abs(um / rms(full) - 1):.0f}"); num("cdyBrAcc", f"{acc:.1f}"); num("cdyBrMiles", f"{miles:.1f}"); num("cdyBrMilesG", f"{gam * miles:.1f}"); num("cdyBrGamma", f"{gam:.2f}"); num("cdyBrAccDiff", f"{100 * (1 - gam * miles / acc):.0f}"); num("cdyBrMilesDiff", f"{100 * (1 - miles / acc):.0f}"); num("cdyBrIn", f"{np.sqrt(BR['psd'] * (BR['hi'] - BR['lo'])):.1f}"); num("cdyBrThree", f"{3 * acc:.0f}")
    for m, k in ((1, "One"), (3, "Three"), (5, "Five")):
        num("cdyBrAcc" + k, f"{rms(1 - Om ** 2 * U(m)) / BR['g']:.1f}"); num("cdyBrDisp" + k, f"{100 * abs(rms(U(m)) / rms(full) - 1):.1f}")
    print("bracket", f[:6], z[:6], "acc", acc, "miles", miles, "gamma", gam, "disp", rms(full), float(d["sig"]), um); C = np.sqrt(np.concatenate([[0], np.cumsum(np.diff(q) * (np.abs(Ha[1:]) ** 2 + np.abs(Ha[:-1]) ** 2) / 2)]) * S0) / BR["g"]; fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.9), layout="constrained"); a = ax[0]; a.loglog(q, np.abs(Ha) ** 2 * BR["psd"], color=BLUE, label="top of the box"); a.loglog(q, np.abs(one) ** 2 * BR["psd"], "--", color=RED, label="mode 1 only"); a.loglog([BR["lo"], BR["hi"]], [BR["psd"]] * 2, color=GREY, label="base"); a.set(xlabel="frequency (Hz)", ylabel="spectrum (g$^2$/Hz)", title="Acceleration", ylim=(1e-5, 2e3)); a.legend(loc="upper right"); a = ax[1]; a.semilogx(q, C, color=BLUE, label="all modes"); a.axhline(gam * miles, ls="--", color=RED, label="Miles, mode 1"); a.set(xlabel="frequency (Hz)", ylabel="root mean square (g)", title="Collected up to this frequency", ylim=(0, 1.35 * acc)); a.legend(loc="lower right"); save(fig, "ch04_bracket.pdf")


def listings():
    """Runs the listing of the explicit bar as printed in the chapter and stores its output."""
    tex = BOOK / "chapters" / "ch04.tex"
    if tex.exists():
        code = re.search(r"\\begin\{lstlisting\}\[caption=.*?label=\{lst:dy-try\}\]\n(.*?)\\end\{lstlisting\}", tex.read_text(), re.S)[1]; out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(code, "listing", "exec"), {})
        (TAB / "ch04_try_output.txt").write_text(out.getvalue()); print(out.getvalue())


def main():
    for part in (fig_places, fig_oscillator, exp_model, exp_mass, exp_newmark, exp_damping, exp_explicit, exp_wave, exp_modal, exp_harmonic, exp_bracket, listings):
        if len(sys.argv) < 2 or part.__name__ in sys.argv[1:]:
            part()
    if len(sys.argv) > 1:
        print(NUM, MASS); return
    for name, d in (("numbers_ch04.tex", NUM), ("numbers_ch04_mass.tex", MASS)):
        (TAB / name).write_text("% generated by scripts/ch04_assets.py -- do not edit\n" + "".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in d.items()))
    print("wrote", len(NUM) + len(MASS), "macros")


if __name__ == "__main__":
    main()
