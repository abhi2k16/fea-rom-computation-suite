# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch18_assets.py -- figures, tables and number macros of the chapter on time-dependent materials.

Finished cases are kept in book_v4/cache (delete a file to compute it again).  Writes
    figures/ch18_*.pdf, tables/ch18_*.tex, tables/ch18_lst_*.txt, tables/numbers_ch18.tex
Run from the repository root (a few minutes):
    PYTHONPATH=fea_engine/src python packages_book/book_v4/scripts/ch18_assets.py
Units: GPa, mm, minutes for the bolted joint (data of Shivakumar & Crews, NASA TM 83268); MPa and seconds for the epoxy SR 1500.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import contextlib
import io
import itertools
import json
import re
import sys
import time
from math import gamma
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import nnls

BOOK = Path(__file__).resolve().parents[1]
ROOT = BOOK.parents[1]
sys.path[:0] = [str(BOOK / "scripts"), str(ROOT / "fea_engine/examples/gallery"), str(ROOT / "fea_engine/examples/epoxy_validation")]

from fea_engine import Material, MaxwellMaterial, UnitCell, ViscoelasticCell, ViscoelasticStructure, ViscoplasticCell, ViscoplasticMaterial, ViscoplasticStructure
from fea_engine import GlassyPolymerMaterial, engineering_constants, fibre_cell_mesh, orthotropic_solid
from fea_engine.elements.solids import Hex20Solid3D, Quad8PlaneStress
from fea_engine.elements.base import gauss_product
from fea_engine.mesh import rectangle_mesh
import palette as pal                                                           # drawings; plots keep the colours below
from ch17_assets import BLUE, CACHE, EDGE, FIG, GOLD, GREY, RED, RESIN, TAB, layup, paint, sci      # also sets the figure style

NUM = {}
POINT = rectangle_mesh(1, 1, 1, 1)
NAN5 = [np.nan] * 5
DAY = 1440.0
TIMES = np.array([1, 30, 365, 20 * 365]) * DAY                                  # NASA TM 83268: 1 day, 1 month, 1 year, 20 years
NASA = np.array([8, 13, 20, 30])                                              # loss of clamping force (%), room temperature, dry
D0, D1, POWER = 1 / 4.1, 0.010, 0.20                                           # compliance of 5208 epoxy, D0 + D1 t^n (1/GPa, minutes)


def num(k, v):
    NUM[k] = str(v)


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def table(name, cols, head, rows):
    (TAB / name).write_text("\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n" % (cols, head, " \\\\\n".join(" & ".join(r) for r in rows)))


def stored(name, run):
    f = CACHE / ("ch18_%s.json" % name)
    if not f.exists():
        f.write_text(json.dumps(run()))
    return json.loads(f.read_text())


def spectrum(s, y, taus):
    """Non-negative c with y(s) = c0 + sum c_i s tau_i / (1 + s tau_i): Prony series of a function known in the transformed domain."""
    A = np.c_[np.ones(len(s)), s[:, None] * taus / (1 + s[:, None] * taus)]
    c, _ = nnls(A / y[:, None], np.ones(len(s)))
    return c, np.abs(A @ c / y - 1).max()


TAUS = 10.0 ** np.arange(-4, 13)


def resin():
    """5208 epoxy: exact relaxation of the power-law compliance as a Prony series, constant Poisson's ratio."""
    s = 10.0 ** np.linspace(-9, 4, 131)
    c, err = spectrum(s, 1 / (D0 + D1 * gamma(1 + POWER) * s ** -POWER), TAUS)
    E = c.sum()
    return MaxwellMaterial.isotropic(E, 0.33, [(a / E, a / E, t) for a, t in zip(c[1:], TAUS) if a > 0]), c, err


FIBRE = orthotropic_solid(205.5, 37, 37, 101.7, 101.7, 37 / 2.9, 0.34, 0.34, 0.45, axis="z")          # T300, table 1 of the report


def ply(h=0.2):
    mesh, phase = fibre_cell_mesh(0.63, "hexagonal", h=h)
    return ViscoelasticCell(mesh, [resin()[0], FIBRE], phase)


# ---------------------------------------------------------------- theory figures
def spring(ax, a, b, y, k=6, amp=0.12, color=pal.UPPER):
    x = np.r_[a, np.linspace(a + 0.15 * (b - a), b - 0.15 * (b - a), 2 * k + 1), b]
    ax.plot(x, y + amp * np.r_[0, 0, np.tile([1, -1], k)[:2 * k - 1], 0, 0], color=color, lw=2.4)


def damper(ax, a, b, y, amp=0.13, k=pal.DAMPER):
    m, w = 0.5 * (a + b), 0.16 * (b - a)
    ax.fill([m - w, m + w, m + w, m - w], [y + amp, y + amp, y - amp, y - amp], color=k, alpha=0.3, lw=0); ax.plot([a, m], [y, y], color=k, lw=2.2); ax.plot([m, m], [y - 0.7 * amp, y + 0.7 * amp], color=k, lw=2.8)
    ax.plot([m - w, m + w, m + w, m - w], [y + amp, y + amp, y - amp, y - amp], color=k, lw=2.2); ax.plot([m + w, b], [y, y], color=k, lw=2.2)


def part_kinds():
    """Load, hold, unload, wait: four kinds of material."""
    E, f = 3000.0, 30.0
    up = np.array([0, 1, 101, 102, 302.0]); lv = np.array([0, 1, 1, 0, 0])
    t = np.unique(np.r_[np.linspace(0, 1, 11), 1 + np.geomspace(0.05, 100, 40), 101 + np.linspace(0, 1, 11), 102 + np.geomspace(0.05, 200, 40)])
    kinds = {"elastic": ViscoelasticCell(POINT, MaxwellMaterial.isotropic(E, 0.35, [])), "viscoelastic": ViscoelasticCell(POINT, MaxwellMaterial.isotropic(E, 0.35, [(0.4, 0.4, 20.0)])),
             "plastic": ViscoplasticCell(POINT, ViscoplasticMaterial(E, 0.35, sigma_y=20.0, H=1500.0)), "viscoplastic": ViscoplasticCell(POINT, ViscoplasticMaterial(E, 0.35, sigma_y=20.0, H=1500.0, K=60.0, n=1.0 / 0.45))}
    fig, ax = plt.subplots(1, 4, figsize=(9.8, 3.2), layout="constrained", sharey=True)
    for a, (name, c) in zip(ax, kinds.items()):
        e = [0.0]
        for q in t[1:]:
            e.append(np.ravel(c.step(q - c.time, stress=np.r_[f * np.interp(q, up, lv), np.zeros(5)])[0])[0])
        a.plot(t, 100 * np.array(e), color=BLUE, lw=2); a.axvspan(1, 101, color=RESIN, alpha=0.7); a.set(title=name, xlabel="time", xticks=[]); a.set_ylim(0, 2.35)
    ax[0].set_ylabel("strain (%)")
    save(fig, "ch18_kinds.pdf")


def part_element():
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained", width_ratios=[1, 1.35])
    a = ax[0]; a.axis("off"); a.set(xlim=(0, 4), ylim=(-0.25, 2.5))
    for x in (0.4, 3.6):
        a.plot([x, x], [0.3, 2.0], color=pal.INK, lw=3)
    spring(a, 0.4, 3.6, 2.0, color=pal.PINK); a.text(2, 2.22, r"$E_\infty$", ha="center", fontsize=13)
    spring(a, 0.4, 2.0, 1.15); damper(a, 2.0, 3.6, 1.15); a.text(1.2, 1.38, "$E_1$", ha="center", fontsize=13); a.text(2.8, 1.38, r"$\eta_1=E_1\tau_1$", ha="center", fontsize=13)
    spring(a, 0.4, 2.0, 0.3); damper(a, 2.0, 3.6, 0.3); a.text(1.2, 0.53, "$E_2$", ha="center", fontsize=13); a.text(2.8, 0.53, r"$\eta_2=E_2\tau_2$", ha="center", fontsize=13)
    a.annotate("", (0.02, 1.15), (0.38, 1.15), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=2.6)); a.annotate("", (3.98, 1.15), (3.62, 1.15), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=2.6)); a.text(2, -0.15, r"same strain $\varepsilon$, stresses add up", ha="center", fontsize=12)
    t = np.linspace(0, 8, 300); g = 0.6; r = 1 - g + g * np.exp(-t); c = (1 - g * np.exp(-(1 - g) * t)) / (1 - g)
    ax[1].plot(t, r, color=RED, label=r"stress at constant strain, $E(t)/E_0$"); ax[1].plot(t, c, color=BLUE, label=r"strain at constant stress, $J(t)E_0$"); ax[1].plot(t, 1 / r, ":", color=GREY, label=r"$E_0/E(t)$")
    ax[1].set(xlabel=r"time / $\tau_1$", ylim=(0, 3.6), title=r"One branch, $E_1=0.6\,E_0$"); ax[1].legend(loc="upper left")
    save(fig, "ch18_element.pdf")
    num("ctmCreepTau", "%.1f" % (1 / (1 - g))); num("ctmQuasi", "%.0f" % (100 * (1 / r / c - 1).max()))


def part_step():
    """Creep of one branch with equal steps: recursive update against implicit Euler and the exact answer."""
    g, E, T = 0.6, 1.0, 4.0
    exact = (1 - g * np.exp(-(1 - g) * T)) / (1 - g)
    N = np.array([2, 4, 8, 16, 32, 64]); err = []
    for n in N:
        x = T / n; out = []
        for a, b in ((np.exp(-x), -np.expm1(-x) / x), (1 / (1 + x), 1 / (1 + x))):              # branch strain e -> a e + b de
            e, q = 1.0, 1.0                                                      # sudden stress 1: strain 1, branch strain 1
            for _ in range(n):
                new = (1 - g * (a * q - b * e)) / ((1 - g) + g * b); q, e = a * q + b * (new - e), new
            out.append(abs(e / exact - 1))
        c = ViscoelasticCell(POINT, MaxwellMaterial.isotropic(E, 0.3, [(g, g, 1.0)])); c.step(0.0, stress=[1, 0, 0, 0, 0, 0])
        for _ in range(n):
            c.step(x, stress=[1, 0, 0, 0, 0, 0])
        out.append(abs(c.strain[0, 0] / exact - 1)); err.append(out)
    err = 100 * np.array(err)
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.8), layout="constrained")
    t = np.linspace(0, 1, 100); x = 1.5
    ax[0].plot(t, np.exp(-x * t), color=GREY, ls="--", label=r"old strain fades: $e^{-x}e_n$"); ax[0].plot(t, 0.8 * -np.expm1(-x * t) / x, color=GOLD, label=r"new strain added: $\frac{1-e^{-x}}{x}\Delta\varepsilon$")
    ax[0].plot(t, np.exp(-x * t) + 0.8 * -np.expm1(-x * t) / x, color=BLUE, lw=2, label="spring strain $e$"); ax[0].set(xlabel="time within the step", xticks=[0, 1], ylim=(0, 1.55), ylabel="strain", title=r"One step, $x=\Delta t/\tau$"); ax[0].set_xticklabels(["$t_n$", "$t_{n+1}$"]); ax[0].legend(loc="upper right")
    ax[1].loglog(T / N, err[:, 1], "s-", color=GOLD, label="implicit Euler"); ax[1].loglog(T / N, err[:, 0], "-", color=BLUE, label="recursive update"); ax[1].loglog(T / N, err[:, 2], "o", mfc="none", color=RED, label="package")
    ax[1].set(xlabel=r"step size / $\tau$", ylabel="error of the creep strain (%)", title="Creep under constant stress"); ax[1].legend(loc="lower right")
    save(fig, "ch18_step.pdf")
    num("ctmStepExact", "%.2f" % err[2, 0]); num("ctmStepEuler", "%.1f" % err[2, 1]); num("ctmStepRatio", "%.1f" % (err[4, 0] / err[5, 0])); num("ctmEulerRatio", "%.1f" % (err[4, 1] / err[5, 1]))
    num("ctmStepSame", sci(np.abs(err[:, 0] - err[:, 2]).max() / 100))
    m = MaxwellMaterial.isotropic(E, 0.3, [(g, g, 1.0)]); big = ViscoelasticCell(POINT, m); big.step(0.0, strain=[1e-2] + NAN5); s0 = big.stress[0, 0]; big.step(5.0, strain=[1e-2] + NAN5)
    num("ctmRelaxOne", sci(abs(big.stress[0, 0] / s0 / (1 - g + g * np.exp(-5)) - 1)))


# ---------------------------------------------------------------- resin, ply, laminate, joint
def part_model():
    mat, c, err = resin(); E0 = c.sum()
    t = np.unique(np.r_[0, np.geomspace(0.1, TIMES[-1], 90), TIMES])
    cell = ply(); start = time.perf_counter(); C = cell.relaxation(t); num("ctmSeconds", "%.0f" % (time.perf_counter() - start))
    num("ctmNodes", "{:,}".format(len(cell.cell.nodes)).replace(",", "\\,")); num("ctmSteps", "%d" % (len(t) - 1)); num("ctmBranches", "%d" % len(mat.branches))
    Et = lambda q: mat.relaxation(q)[..., 3, 3] / mat.C0[3, 3]                     # all moduli of the resin fade alike
    E2 = np.array([1 / np.linalg.inv(q)[0, 0] for q in C]); E1 = np.array([1 / np.linalg.inv(q)[2, 2] for q in C])
    at = [int(np.flatnonzero(t == v)[0]) for v in TIMES]
    # hold the mean strain across the fibres, other directions free
    held = ViscoelasticCell(cell.cell_mesh if hasattr(cell, "cell_mesh") else (cell.cell.nodes, cell.cell.elements), cell.materials, cell.cell.phase)
    s = []; maps = []; W = []
    for v in t:
        held.step(v - held.time, strain=[1e-3] + NAN5); s.append(held.stress[0, 0]); W.append((held.history.stored()[0], held.history.dissipated[0]))
        if v in (0.0, TIMES[-1]):
            maps.append(held.element_stress()[:, 0])
    s, W = np.array(s), np.array(W) / held.volume
    num("ctmSudden", "%.1f" % (1e3 * s[0])); num("ctmLate", "%.1f" % (1e3 * s[-1]))
    for k, i in zip(("Day", "Month", "Year", "Twenty"), at):
        num("ctmPly%s" % k, "%.0f" % (100 * (1 - s[i] / s[0]))); num("ctmRes%s" % k, "%.0f" % (100 * (1 - Et(t[i]))))
    num("ctmAlong", "%.1f" % (100 * (1 - E1[-1] / E1[0]))); num("ctmEnergyLost", "%.0f" % (100 * W[-1, 1] / W[0, 0])); num("ctmEnergyBal", sci(abs(W[-1].sum() / W[0, 0] - 1)))
    f = cell.cell.phase == 1; ph = cell.cell.phase; vol = cell.cell.w.sum(axis=1)
    num("ctmPeakOld", "%.2f" % (maps[0][~f].max() / s[0])); num("ctmPeakNew", "%.2f" % (maps[1][~f].max() / s[-1]))
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 4.2), layout="constrained", width_ratios=[1.9, 1, 1])
    q = t[1:] / DAY
    ax[0].semilogx(q, 100 * E1[1:] / E1[0], color=GREY, label="ply, along the fibres"); ax[0].semilogx(q, 100 * s[1:] / s[0], color=BLUE, lw=2, label="ply, across the fibres"); ax[0].semilogx(q, 100 * Et(t[1:]), "--", color=RED, label="resin alone")
    ax[0].set(xlabel="time (days)", ylabel="stress left (%)", ylim=(0, 105), title="Strain held constant"); ax[0].legend(loc="lower left")
    top = max(m.max() for m in maps) * 1e3
    for a, m, name in ((ax[1], maps[0], "at once"), (ax[2], maps[1], "after 20 years")):
        im = paint(a, held.cell.nodes, held.cell.elements, 1e3 * m, name, cmap="viridis", vmin=0, vmax=top)
    plt.colorbar(im, ax=ax[1:], shrink=0.7, label="stress (MPa)", location="bottom")
    save(fig, "ch18_model.pdf")
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.8), layout="constrained")
    J = ViscoelasticCell(POINT, mat).creep(t)[:, 0, 0]
    ax[0].semilogx(t[1:] / DAY, J[1:], color=BLUE, label="Prony series"); ax[0].semilogx(t[1::5] / DAY, D0 + D1 * t[1::5] ** POWER, "o", mfc="none", color=RED, label="power law (tests)"); ax[0].set(xlabel="time (days)", ylabel="compliance (1/GPa)", title="Epoxy 5208: creep"); ax[0].legend()
    ax[1].bar(np.log10(TAUS / DAY)[c[1:] > 0], c[1:][c[1:] > 0], width=0.6, color=EDGE); ax[1].axvspan(np.log10(0.1 / DAY), np.log10(TIMES[-1] / DAY), color=GOLD, alpha=0.2); ax[1].set(xlabel=r"$\log_{10}$ of the relaxation time in days", ylabel="stiffness of the branch (GPa)", title="Its branches")
    save(fig, "ch18_resin.pdf")
    num("ctmFit", "%.2f" % (100 * err)); num("ctmPower", "%.1f" % (100 * np.abs(J[1:] / (D0 + D1 * t[1:] ** POWER) - 1).max())); num("ctmCreepTwenty", "%.1f" % (J[-1] / J[0])); num("ctmEZero", "%.2f" % E0)
    e = engineering_constants(UnitCell((cell.cell.nodes, cell.cell.elements), [Material(4.1, 0.33), FIBRE], cell.cell.phase).solve()); C0 = UnitCell((cell.cell.nodes, cell.cell.elements), [Material(4.1, 0.33), FIBRE], cell.cell.phase).solve()
    L = np.linalg.inv(layup(e, (0, 45, 90, -45)))
    rows = [["ply", "$E_1$", "%.0f" % e["E1"], "131"], ["", "$E_2$", "%.1f" % e["E2"], "13.0"], ["", "$G_{12}$", "%.1f" % e["G12"], "6.4"], ["", r"$\nu_{12}$", "%.2f" % e["nu12"], "0.34"],
            ["laminate", "in the plane", "%.1f" % (1 / L[0, 0]), "53.3"], ["", "through the thickness", "%.1f" % (1 / L[2, 2]), "14.3"]]
    table("ch18_nasa.tex", "@{}llrr@{}", "& & here & report", rows); num("ctmNasaDiff", "%.0f" % max(100 * abs(float(q[2]) / float(q[3]) - 1) for q in rows))
    # correspondence principle: transform of the time-stepped relaxation against elastic solves
    tt = np.r_[0, np.geomspace(1e-3, 1e11, 160)]; R = cell.relaxation(tt)[:, 0, 0]; sv = 10.0 ** np.arange(-7, 0)
    ex = np.exp(-np.outer(sv, tt)); lap = R[0] + ((np.diff(R) / np.diff(tt)) * (ex[:, :-1] - ex[:, 1:])).sum(axis=1) / sv
    num("ctmCorr", "%.3f" % (100 * np.abs(lap / np.array([cell.carson(v)[0, 0] for v in sv]) - 1).max()))
    S = cell.creep(t)
    for i, k in ((0, "Across"), (4, "Shear"), (2, "Fibre")):
        num("ctmGrow%s" % k, "%.2f" % (S[-1, i, i] / S[0, i, i]))
    hot = ViscoelasticCell(POINT, mat.shifted(0.01)).creep([DAY])[0, 0, 0]; num("ctmHot", "%.4f" % (hot / ViscoelasticCell(POINT, mat).creep([100 * DAY])[0, 0, 0]))


def corner_order():
    f, out = Hex20Solid3D(), [None] * 20
    for c in itertools.product((0, 1, 2), repeat=3):
        if sum(v == 1 for v in c) <= 1:
            out[int(np.argmax(f.shape_and_derivs(tuple(v - 1.0 for v in c))[0]))] = c
    return out


def joint_mesh(head=4.0, bore=0.3, k=1, half=6.0, rmax=25.4, tl=0.02):
    """Quarter of a bolted plate above its middle plane: bolt with washer (0), laminate (1), thin slippery layer between them (2)."""
    a, w, tw = 3.175, 6.25, 1.3                                                # shank and washer radius, washer thickness (mm)
    rs = np.r_[np.linspace(bore, a, 3 * k + 1), np.linspace(a, w, 5 * k + 1)[1:], w + (rmax - w) * (np.geomspace(1, 20, 5 * k + 1)[1:] - 1) / 19]
    zs = np.r_[half - half * (np.geomspace(1, 12, 6 * k + 1)[::-1] - 1) / 11, half + tl, np.linspace(half + tl, half + tl + tw, 2 * k + 1)[1:]]
    if head:
        zs = np.r_[zs, np.linspace(zs[-1], zs[-1] + head, 2 * k + 1)[1:]]

    def mid(v):
        return np.interp(np.arange(2 * len(v) - 1) / 2, np.arange(len(v)), v)
    r, th, z = mid(rs), np.linspace(0, np.pi / 2, 5), mid(zs)
    idx, x, el, ph, order = {}, [], [], [], corner_order()

    def node(i, j, m, side):
        if (i, j, m, side) not in idx:
            idx[i, j, m, side] = len(x); x.append([r[i] * np.cos(th[j]), r[i] * np.sin(th[j]), z[m]])
        return idx[i, j, m, side]
    for i in range(len(rs) - 1):
        for m in range(len(zs) - 1):
            rm, zm = rs[i:i + 2].mean(), zs[m:m + 2].mean()
            p = 0 if rm < a else 1 if zm < half else 2 if zm < half + tl and rm < w else 0 if zm < half + tl + tw and zm > half + tl and rm < w else 0 if zm > half + tl + tw and rm < 4.8 else None
            if p is None:
                continue
            for j in range(2):
                el.append([node(2 * i + c[0], 2 * j + c[1], 2 * m + c[2], "b" if p == 0 or (p == 2 and c[2] == 2) else "l" if p == 1 or c[2] == 0 else "g") for c in order]); ph.append(p)
    side = np.array([q[3] == "b" for q in sorted(idx, key=idx.get)])
    return np.array(x), np.array(el), np.array(ph), side, rmax


def clamp_force(C, mesh):
    """Elastic force when the bolt is pulled down by a fixed amount at the middle plane; ``C``: stiffness of the laminate."""
    x, el, ph, side, rmax = mesh
    low = np.flatnonzero(x[:, 2] < 1e-9); out = np.flatnonzero(np.hypot(x[:, 0], x[:, 1]) > rmax - 1e-6)
    fixed = np.unique(np.r_[3 * np.flatnonzero(abs(x[:, 0]) < 1e-9), 3 * np.flatnonzero(abs(x[:, 1]) < 1e-9) + 1, 3 * low + 2, 3 * out, 3 * out + 1])
    s = ViscoelasticStructure((x, el), [Material(206.8, 0.30), C, np.diag([1e-3, 1e-3, 300.0, 1e-6, 1e-6, 1e-6])], fixed, ph)
    bolt = 3 * low[side[low]] + 2
    s.step(0.0, displacement=np.where(np.isin(s.fixed, bolt), -0.01, 0.0))
    return float(-4 * s.reaction[bolt].sum()), s


def laminate(C):
    return layup(engineering_constants(C), (0, 45, 90, -45))


def run_joint():
    """Share of the clamping force left, by the correspondence principle: elastic solves at real s, then a Prony series."""
    cell = ply(); s = 10.0 ** np.arange(-9, 4.01, 0.5); L = [laminate(cell.carson(v)) for v in s]
    t = np.r_[0, np.geomspace(0.1, TIMES[-1], 60), TIMES, 100 * DAY]; out = {"t": t.tolist()}
    for name, kw in (("bolt", {}), ("washer", dict(head=0.0)), ("hollow", dict(bore=1.95)), ("fine", dict(k=2))):
        mesh = joint_mesh(**kw); F = np.array([clamp_force(C, mesh)[0] for C in L[::1 if name != "fine" else 2]]); sv = s[::1 if name != "fine" else 2]
        c, err = spectrum(sv, F, TAUS); f = c[0] + np.exp(-t[:, None] / TAUS) @ c[1:]
        out[name] = (f / f[0]).tolist(); out[name + "_err"] = err; out[name + "_nodes"] = len(mesh[0])
    S = np.array([np.linalg.inv(C)[2, 2] for C in L]); c, _ = spectrum(s, 1 / S, TAUS); out["free"] = ((c[0] + np.exp(-t[:, None] / TAUS) @ c[1:]) / c.sum()).tolist()
    return out


def part_joint():
    r = stored("joint", run_joint); t = np.array(r["t"]); k = slice(61, 65)
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.0), layout="constrained", width_ratios=[1, 1.25])
    m = joint_mesh(); cell = ply(); F, s = clamp_force(laminate(cell.cell.solve()), m)
    x, el, ph = m[:3]; front = (np.abs(x[el][:, :8, 1]) < 1e-9).sum(axis=1) == 4
    sz = s.element_stress()[:, 2]
    from matplotlib.collections import PolyCollection
    for sign in (1, -1):
        poly = []
        for e in el[front]:
            q = x[e[:8]]; q = q[np.abs(q[:, 1]) < 1e-9][:, [0, 2]]; o = np.argsort(np.arctan2(*(q - q.mean(axis=0)).T[::-1])); poly.append(q[o] * [sign, 1])
        im = ax[0].add_collection(PolyCollection(poly, array=np.where(ph[front] == 1, -sz[front] / -sz[ph == 1].min(), np.nan), cmap="viridis", edgecolors="w", lw=0.4)); im.cmap.set_bad("0.75")
    ax[0].set(xlim=(-13, 13), ylim=(-0.3, 12), aspect="equal", title="Pressure through the thickness", xlabel="mm", ylabel="mm"); ax[0].grid(False); plt.colorbar(im, ax=ax[0], shrink=0.7, orientation="horizontal", label="pressure / largest pressure")
    q = np.r_[1:61]
    ax[1].semilogx(t[q] / DAY, 100 * np.array(r["free"])[q], "--", color=GREY, label="laminate, thickness held"); ax[1].fill_between(t[q] / DAY, 100 * np.array(r["bolt"])[q], 100 * np.array(r["washer"])[q], color=BLUE, alpha=0.3); ax[1].semilogx(t[q] / DAY, 100 * np.array(r["bolt"])[q], color=BLUE, lw=2, label="joint, with and without bolt head")
    ax[1].semilogx(TIMES / DAY, 100 - NASA, "o", color=RED, label="report, finite elements"); ax[1].semilogx([100], [88], "k*", ms=11, label="report, test (hollow bolt)"); ax[1].set(xlabel="time (days)", ylabel="clamping force left (%)", ylim=(40, 102)); ax[1].legend(loc="lower left")
    save(fig, "ch18_joint.pdf")
    rows = [[n] + ["%.0f" % (100 * (1 - v)) for v in np.array(r[key])[k]] for n, key in (("laminate alone, thickness held", "free"), ("joint, bolt with head", "bolt"), ("joint, washer only", "washer"))] + [[r"report, finite elements"] + ["%d" % v for v in NASA]]
    table("ch18_joint.tex", "@{}lrrrr@{}", "Clamping force lost (\\%) & 1 day & 1 month & 1 year & 20 years", rows)
    num("ctmHollow", "%.0f" % (100 * r["hollow"][65])); num("ctmJointFit", "%.1f" % (100 * max(r[n + "_err"] for n in ("bolt", "washer", "hollow")))); num("ctmJointMesh", "%.1f" % (100 * np.abs(np.array(r["fine"]) - r["bolt"]).max())); num("ctmJointNodes", "{:,}".format(r["bolt_nodes"]).replace(",", "\\,"))
    num("ctmJointTwenty", "%.0f" % (100 * (1 - r["bolt"][64]))); num("ctmWasherTwenty", "%.0f" % (100 * (1 - r["washer"][64]))); num("ctmFreeTwenty", "%.0f" % (100 * (1 - r["free"][64])))


# ---------------------------------------------------------------- viscoplasticity
def part_flow():
    m = dict(E=200e3, nu=0.3, sigma_y=200.0, Q=100.0, b=50.0, K=150.0, n=5.0)                       # invented metal, MPa and s
    rates = 10.0 ** np.arange(-7, 1.0); end = 0.03; got = []
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.8), layout="constrained")
    for r in rates:
        c = ViscoplasticCell(POINT, ViscoplasticMaterial(**m)); e, s = c.run(np.linspace(0, end / r, 121), strain=lambda t: [r * t] + NAN5); got.append((s[-1, 0], c.p.max()))
        if r in (rates[0], rates[3], rates[6]):
            ax[0].plot(100 * e[:, 0], s[:, 0], color=plt.cm.viridis(np.log10(r) / 8 + 0.9), label=r"$10^{%d}$ per s" % round(np.log10(r)))
    c = ViscoplasticCell(POINT, ViscoplasticMaterial(**{**m, "K": 0.0})); e, s = c.run(np.linspace(0, end, 121), strain=lambda t: [t] + NAN5); ax[0].plot(100 * e[:, 0], s[:, 0], "--", color=GREY, label="infinitely slow")
    ax[0].set(xlabel="strain (%)", ylabel="stress (MPa)", title="Pulled at three speeds"); ax[0].legend(loc="lower right")
    got = np.array(got); H = m["Q"] * m["b"] * np.exp(-m["b"] * got[:, 1]); pdot = rates * m["E"] / (m["E"] + H)
    exact = m["sigma_y"] + m["Q"] * -np.expm1(-m["b"] * got[:, 1]) + m["K"] * rates ** (1 / m["n"])
    ax[1].semilogx(rates, exact, color=BLUE, label="formula"); ax[1].semilogx(rates, got[:, 0], "o", mfc="none", color=RED, label="computed"); ax[1].axhline(300 - 100 * np.exp(-1.5), color=GREY, ls="--"); ax[1].set(xlabel="strain rate (1/s)", ylabel="stress at 3% strain (MPa)", title="Overstress"); ax[1].legend()
    save(fig, "ch18_flow.pdf")
    num("ctmFlowErr", "%.2f" % (100 * np.abs(got[:, 0] / exact - 1).max()))
    # one scalar equation: Newton in d and in log d
    G, E = 200e3 / 2.6, 200e3; f0, dt, K, n = 100.0, 1e-4, 150.0, 5.0; d_e = f0 / (3 * G)
    F = lambda d: f0 - 3 * G * d - K * (d / dt) ** (1 / n); dF = lambda d: -3 * G - K / n * d ** (1 / n - 1) / dt ** (1 / n)
    from scipy.optimize import brentq
    root = brentq(F, 1e-30, d_e); count = []
    for log in (False, True):
        d, k, path = d_e, 0, [d_e]
        while abs(d / root - 1) > 1e-10 and k < 60 and d > 0:
            d = d * np.exp(-F(d) / (dF(d) * d)) if log else d - F(d) / dF(d); k += 1; path.append(d)
        count.append((k, d > 0, path))
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.6), layout="constrained")
    d = np.linspace(1e-9, d_e, 400); ax[0].plot(1e4 * d, F(d), color=BLUE); ax[0].plot(1e4 * root, 0, "o", color=RED); q = np.geomspace(1e-7, d_e, 300); ax[1].semilogx(q, F(q), color=BLUE); ax[1].plot(root, 0, "o", color=RED)
    for a in ax:
        a.axhline(0, color="k", lw=0.8)
    ax[0].set(xlabel=r"plastic strain increment $d$ ($10^{-4}$)", ylabel="remaining stress $r(d)$ (MPa)", title="Infinite slope at zero"); ax[1].set(xlabel=r"$d$, logarithmic scale", title="The same equation in $\\ln d$"); save(fig, "ch18_scalar.pdf")
    num("ctmNewtonPlain", "%d" % count[0][0]); num("ctmNewtonLog", "%d" % count[1][0]); num("ctmNewtonPlainOK", str(count[0][1])); num("ctmRoot", sci(root, 1)); num("ctmTrial", sci(d_e, 1))


def part_cylinder():
    import fea_15_viscoplasticity as g15
    a, b, n, p = 1.0, 2.0, 5.0, 0.1; mesh, f, fixed = g15.ring(a, b, 8, 5)
    s = ViscoplasticStructure(mesh, ViscoplasticMaterial.norton(150.0, 0.3, 1.0, n), fixed, quad_order=2)
    N = np.array([Quad8PlaneStress().shape_and_derivs(q)[0] for q in gauss_product(2, 2)[0]]); x = np.einsum("qn,end->eqd", N, mesh[0][mesh[1]]).reshape(-1, 2)
    r = np.hypot(*x.T); c, z = x[:, 0] / r, x[:, 1] / r
    hoop = lambda: (s.sig[:, 0] * z * z + s.sig[:, 1] * c * c - 2 * s.sig[:, 3] * c * z) / p
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.9), layout="constrained")
    times = np.r_[0, np.geomspace(1e-3, 1e3, 60)]; o = np.argsort(r); hist = []
    for i, t in enumerate(times):
        s.step(t - s.time, force=p * f); hist.append([hoop()[r < r.min() + 1e-6].mean(), hoop()[r > r.max() - 1e-6].mean()])
        if i in (0, 30, 60):
            ax[0].plot(r[o], hoop()[o], "o", ms=3.5, mfc="none", color=(BLUE, GOLD, RED)[i // 30], label=("at once", "in between", "steady")[i // 30])
    q = np.linspace(a, b, 100); D = (b / a) ** (2 / n) - 1; steady = lambda v: (1 + (2 / n - 1) * (b / v) ** (2 / n)) / D; el = lambda v: (1 + (b / v) ** 2) / ((b / a) ** 2 - 1)
    ax[0].plot(q, el(q), color=BLUE, lw=1); ax[0].plot(q, steady(q), color=RED, lw=1); ax[0].set(xlabel="radius / inner radius", ylabel="hoop stress / pressure", title="Thick tube, pressure constant"); ax[0].legend()
    num("ctmTubeEl", "%.2f" % el(a)); num("ctmTubeElOut", "%.2f" % el(b)); num("ctmTubeSt", "%.2f" % steady(a)); num("ctmTubeStOut", "%.2f" % steady(b)); num("ctmTubeErr", "%.3f" % (100 * np.abs(hoop() - steady(r)).max()))
    lim = 2 / np.sqrt(3) * np.log(b / a); u = []
    s = ViscoplasticStructure(mesh, ViscoplasticMaterial(150e3, 0.3, sigma_y=100.0), fixed, quad_order=2); rim = np.flatnonzero(np.hypot(*mesh[0].T) > b - 1e-6)
    P = np.r_[np.linspace(0, 0.9, 10), 0.93, 0.96, 0.98, 0.99, 0.995]; bore = np.argmin(np.hypot(mesh[0][:, 0] - a, mesh[0][:, 1]))
    for v in P:
        s.step(1.0, force=v * lim * 100 * f); u.append(s.u[2 * bore])
    ax[1].plot(1e3 * np.array(u), P, "o-", ms=4, color=BLUE); ax[1].axhline(1, color=RED, ls="--"); ax[1].set(xlabel="bore displacement / inner radius ($10^{-3}$)", ylabel="pressure / limit pressure", title="Without viscosity: collapse", ylim=(0, 1.08))
    try:
        s.step(1.0, force=1.0 * lim * 100 * f); num("ctmLimitRefused", "no")
    except RuntimeError:
        num("ctmLimitRefused", "yes")
    num("ctmLimit", "%.2f" % lim); save(fig, "ch18_tube.pdf")


# ---------------------------------------------------------------- stress-activated relaxation
def part_eyring():
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.7), layout="constrained")
    x = np.linspace(0, 14, 300); ax[0].semilogy(x, np.where(x > 0, x / np.sinh(np.maximum(x, 1e-9)), 1), color=BLUE); ax[0].plot(x[x > 2], 2 * x[x > 2] * np.exp(-x[x > 2]), ":", color=GREY, lw=2); ax[0].set(xlabel=r"$\sigma_{\mathrm{eff}}/\sigma_0$", ylabel=r"factor $a$ on all times", title="Speed-up by stress")
    m, tau, al = GlassyPolymerMaterial(3000.0, 0.38, [(1.0, 1e8)], 2.0, 0.13), 1e8, 0.13; rates = 10.0 ** np.arange(-9, 1.0); k = np.sqrt(3) / (1 + np.sqrt(3) * al); worst = 0
    form = {"tension": lambda r: 2 * np.arcsinh(3 * m.G * tau * r / 2), "shear": lambda r: 2 / k * np.arcsinh(m.G * tau * r * k / 2)}
    for name, comp, col in (("tension", 0, BLUE), ("shear", 3, RED)):
        got = [ViscoplasticCell(POINT, m).run(np.linspace(0, 0.12 / r, 61), strain=lambda t: [r * t if i == comp else np.nan for i in range(6)])[1][-1, comp] for r in rates]
        ax[1].semilogx(rates, form[name](rates), color=col, label=name); ax[1].semilogx(rates, got, "o", mfc="none", color=col); worst = max(worst, np.abs(np.array(got) / form[name](rates) - 1).max())
    ax[1].set(xlabel="strain rate (1/s)", ylabel="flow stress (MPa)", title="One relaxation time"); ax[1].legend(); num("ctmEyrErr", sci(worst))
    import glassy_polymer_validation as gv
    m = gv.material("SR 1500")
    for s, col in ((5, BLUE), (15, GOLD), (25, RED)):
        c = ViscoplasticCell(POINT, m); c.step(0.0, stress=[s, 0, 0, 0, 0, 0]); e0 = c.strain[0]; t = np.geomspace(0.01, 1e5, 50); e = []
        for v in t:
            c.step(v - c.time, stress=[s, 0, 0, 0, 0, 0]); e.append(c.strain[0])
        ax[2].semilogx(t, np.array(e) / e0, color=col, label="%d MPa" % s); num("ctmGrowth%s" % {5: "Five", 15: "Fifteen", 25: "TwentyFive"}[s], "%.2f" % (e[-1] / e0))
    ax[2].set(xlabel="time (s)", ylabel="strain / sudden strain", title="Creep of an epoxy"); ax[2].legend(loc="upper left")
    save(fig, "ch18_eyring.pdf")
    def pull(i, q):                                                                   # q times 5 % at q times 0.01 per s
        return ViscoplasticCell(POINT, m).run(np.linspace(0, 5, 81), strain=lambda t: [0.01 * q * t if j == i else np.nan for j in range(6)])[1][-1, i]
    num("ctmRatioFive", "%.1f" % (pull(0, 1) / pull(3, 1))); num("ctmRatioEquiv", "%.1f" % (pull(0, 1) / pull(3, np.sqrt(3))))
    num("ctmRatio", "%.2f" % k); num("ctmDecade", "%.1f" % (np.log(10) * 1.934)); num("ctmTen", "%.0f" % (1 / (10 / np.sinh(10)))); num("ctmSigmaZero", "%.2f" % gv.FITTED["SR 1500"][3])


def part_epoxy():
    import glassy_polymer_validation as gv
    import run_validation as rv
    models = {"lin": lambda: rv.linear(rv.LINEAR), "vp": lambda: rv.viscoplastic(rv.VISCOPLASTIC), "gl": lambda: ViscoplasticCell(POINT, gv.material("SR 1500"))}
    rows, worst = [], {k: [] for k in models}
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.9), layout="constrained")
    for name, t in rv.tests().items():
        pred = {k: t.predict(f()) for k, f in models.items()}; e = {k: 100 * np.sqrt(np.mean((v / t.y - 1) ** 2)) for k, v in pred.items()}
        rows.append([name.replace("%", "\\,\\%").replace(" MPa", "~MPa"), "fitted" if t.fitted else "predicted"] + ["%.1f" % e[k] for k in models] + ["%.1f" % t.data_error])
        if not t.fitted:
            for k in models:
                worst[k].append(e[k])
        if name.startswith("pull at 0.01") or name.startswith("pull at 0.0001"):
            x = np.interp(t.t, t.kt, t.kv) * 100; ax[0].plot(x, t.y, "o", ms=4, mfc="none", color="k")
            for k, col, ls in (("lin", GOLD, ":"), ("vp", RED, "--"), ("gl", BLUE, "-")):
                ax[0].plot(np.r_[0, x], np.r_[0, pred[k]], ls, color=col)
        if "24 h" in name:
            ax[1].semilogx(t.t, 100 * t.y, "o", ms=4, mfc="none", color="k", label="test, rebuilt")
            for k, col, ls, lab in (("lin", GOLD, ":", "linear viscoelastic"), ("vp", RED, "--", "viscoplastic"), ("gl", BLUE, "-", "stress-activated")):
                ax[1].semilogx(t.t, 100 * pred[k], ls, color=col, label=lab)
    ax[0].set(xlabel="strain (%)", ylabel="stress (MPa)", title="Pulled, 0.01 and 0.0001 per s"); ax[1].set(xlabel="time (s)", ylabel="strain (%)", title="Creep at 6 MPa, 24 hours"); ax[1].legend(loc="upper left", fontsize=9)
    rate, top = 1e-3, 0.02; t = np.unique(np.r_[np.linspace(0, top / rate, 41)])
    for k, col, ls in (("lin", GOLD, ":"), ("vp", RED, "--"), ("gl", BLUE, "-")):
        c = models[k](); e, s = [0], [0]
        for v in t[1:]:
            c.step(v - c.time, strain=[rate * v] + NAN5); e.append(np.ravel(c.strain)[0]); s.append(np.ravel(c.stress)[0])
        t0, s1 = c.time, s[-1]
        for f in np.linspace(1, 0, 21)[1:]:
            c.step(10 / 20, stress=np.r_[f * s1, np.zeros(5)]); e.append(np.ravel(c.strain)[0]); s.append(np.ravel(c.stress)[0])
        num("ctmLeft%s" % {"lin": "Lin", "vp": "Vp", "gl": "Gl"}[k], "%.2f" % (100 * e[-1]))
        ax[2].plot(100 * np.array(e), s, ls, color=col)
        for v in np.geomspace(1, 86400, 40):
            c.step(v if v == 1 else v - last, stress=np.zeros(6)); last = v
        num("ctmDay%s" % {"lin": "Lin", "vp": "Vp", "gl": "Gl"}[k], "%.2f" % (100 * np.ravel(c.strain)[0])); ax[2].plot([100 * np.ravel(c.strain)[0]], [0], "o", color=col, clip_on=False, zorder=5)
    ax[2].set(xlabel="strain (%)", title="Pulled and released (models)", ylabel="stress (MPa)", ylim=(0, None), xlim=(-0.03, 2.1))
    save(fig, "ch18_epoxy.pdf")
    table("ch18_epoxy.tex", "@{}llrrrr@{}", r"Test & & linear & viscoplastic & stress-activated & data", rows)
    for k, n in (("lin", "Lin"), ("vp", "Vp"), ("gl", "Gl")):
        num("ctmBest" + n, "%.0f" % min(worst[k])); num("ctmWorst" + n, "%.0f" % max(worst[k]))
    # time step: pull at 0.001 per s to 2%, stress at the end
    def end(k, n):
        c = models[k]()
        for v in np.linspace(0, 20, n + 1)[1:]:
            c.step(20 / n, strain=[rate * v] + NAN5)
        return float(np.ravel(c.stress)[0])
    rows = []
    for k, name in (("lin", "linear viscoelastic"), ("vp", "viscoplastic"), ("gl", "stress-activated")):
        ref = end(k, 1280); e = [100 * abs(end(k, n) / ref - 1) for n in (5, 10, 20, 40, 80)]; rows.append([name] + ["exact" if v < 1e-9 else "%.2g" % v if v < 0.1 else "%.1f" % v if v >= 1 else "%.2f" % v for v in e])
    table("ch18_steps.tex", "@{}lrrrrr@{}", r"Error of the stress (\%) with & 5 & 10 & 20 & 40 & 80 steps", rows)


def listings():
    tex = BOOK / "chapters" / "ch18.tex"
    if not tex.exists():
        return
    space = {}
    for label, body in re.findall(r"\\begin\{lstlisting\}\[caption=.*?label=\{lst:tm-(\w+)\}\]\n(.*?)\\end\{lstlisting\}", tex.read_text(), re.S):
        out, t = io.StringIO(), time.time()
        with contextlib.redirect_stdout(out):
            exec(compile(body, label, "exec"), space)
        (TAB / ("ch18_lst_%s.txt" % label)).write_text(out.getvalue())
        print(label, "%.1f s" % (time.time() - t), out.getvalue())


def main():
    CACHE.mkdir(exist_ok=True)
    only = sys.argv[1:]
    for part in (part_kinds, part_element, part_step, part_model, part_joint, part_flow, part_cylinder, part_eyring, part_epoxy, listings):
        if not only or part.__name__ in only:
            t = time.time(); part(); print(part.__name__, "%.0f s" % (time.time() - t), flush=True)
    if not only:
        (TAB / "numbers_ch18.tex").write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items()))
        print("wrote", len(NUM), "macros")
    return NUM


if __name__ == "__main__":
    main()
