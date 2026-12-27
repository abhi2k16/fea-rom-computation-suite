# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch20_assets.py -- figures, tables and number macros of the chapter on phase-field fracture.

Finished cases are kept in book_v4/cache (delete a file to compute it again).  Writes
    figures/ch20_*.pdf, tables/ch20_*.tex, tables/ch20_lst_*.txt, tables/numbers_ch20.tex
Run from the repository root:
    PYTHONPATH=fea_engine/src python packages_book/book_v4/scripts/ch20_assets.py
The 3-D results come from the caches of fea_engine/examples/phase_field_3d (hours to compute again; see the scripts there).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import contextlib
import io
import json
import os
import platform
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fea_engine.fracture import fracture_parameters, slit_rectangle_mesh
from fea_engine.phase_field import PhaseFieldFE

BOOK = Path(__file__).resolve().parents[1]
ROOT = BOOK.parents[1]
sys.path.insert(0, str(BOOK / "scripts"))
import palette as pal                                                           # drawings; plots keep the colours below
FIG, TAB, CACHE = BOOK / "figures", BOOK / "tables", BOOK / "cache"
E, NU, GC, ELL = 210e3, 0.3, 2.7, 0.03                                                       # N, mm


def graded(points, h, growth=1.25):
    """Coordinates: size ``h`` between points[1] and points[2], growing outside up to points[0] and points[3]."""
    a, b, c, d = points

    def fill(length):
        s, step = [], h
        while sum(s) < length - 1e-12:
            step *= growth
            s.append(step)
        return np.cumsum(np.array(s) * length / sum(s)) if s else np.zeros(0)
    core = b + (c - b) * np.linspace(0, 1, int(round((c - b) / h)) + 1)
    return np.r_[b - fill(b - a)[::-1], core, c + fill(d - c)]


def notched(gx, gy, tip=0.5):
    """Quadrilaterals on the grid ``gx x gy`` with a slit along y = 0.5 from the left edge to ``tip``."""
    nx, ny = len(gx) - 1, len(gy) - 1
    j, k = int(np.argmin(abs(gy - 0.5))), int(np.argmin(abs(gx - tip)))
    g, el, _ = slit_rectangle_mesh(0, nx, 0, ny, nx, ny, (0, k), j)
    g = np.rint(g).astype(int)
    return np.c_[gx[g[:, 0]], gy[g[:, 1]]], el


def plate(h=0.01, split="spectral", model="AT1", ell=ELL, tension=False):
    gx = graded((0, 0.44, 1.0, 1.0), h)
    gy = graded((0, 0.0, 0.56, 1.0), h) if not tension else graded((0, 0.42, 0.58, 1.0), h)
    if split == "none" and not tension:
        gy = np.linspace(0, 1, int(round(1 / h)) + 1)
    x, el = notched(gx, gy)
    m = PhaseFieldFE(x, el, E, NU, GC, ell, model=model, split=split, irreversibility="bound")
    low, top = np.flatnonzero(x[:, 1] < 1e-9), np.flatnonzero(x[:, 1] > 1 - 1e-9)
    held = np.r_[2 * low, 2 * low + 1, 2 * top, 2 * top + 1]
    unit = np.r_[np.zeros(2 * len(low)), (np.zeros(len(top)), np.ones(len(top)))[not tension], (np.zeros(len(top)), np.ones(len(top)))[tension]]
    return m, held, unit


def drive(m, held, unit, values, solver="monolithic", stop=None, fallback=True, **kw):
    """Rows: displacement, load, elastic energy, crack energy, crack length, iterations, seconds.  Also the damage after every step."""
    out, shots = [], []
    for v in values:
        t = time.perf_counter()
        i = m.step(held, v * unit, solver=solver, **kw)
        if not i["converged"] and fallback:                                                  # the coupled solver can stall when the crack runs
            i = m.step(held, v * unit, solver="staggered", max_iter=3000)
        if not i["converged"]:
            break
        out.append([float(v), float(i["reaction"][held] @ unit), i["elastic"], i["fracture"], m.crack_surface(), i["iterations"], time.perf_counter() - t])
        shots.append(m.d.astype(np.float32).copy())
        if stop and stop(m, out):
            break
    return np.array(out), np.array(shots)


SHEAR = np.r_[np.arange(1, 8, 1), np.arange(8, 9.6, 0.5), np.arange(9.6, 11.05, 0.1), np.arange(11.25, 14.1, 0.25)] * 1e-3
FEW = np.r_[np.arange(2, 8, 2), np.arange(8, 14.1, 0.5)] * 1e-3


def reach(m, _out):
    return m.nodes[m.d > 0.95, 1].min(initial=1) < 0.12


def run_model():
    m, held, unit = plate(h=0.01)
    r = drive(m, held, unit, SHEAR, stop=reach)
    return dict(rows=r[0], d=r[1], x=m.nodes, el=m.elems)


def run_pull():
    m, held, unit = plate(h=0.015, ell=0.045, tension=True)
    r = drive(m, held, unit, np.r_[1:4, np.arange(4, 7.1, 0.25)] * 1e-3, stop=lambda m, _: m.nodes[m.d > 0.95, 0].max(initial=0) > 0.98)
    return dict(rows=r[0], d=r[1][-1:], x=m.nodes, el=m.elems)


def run_split(split):
    m, held, unit = plate(h=0.015, split=split, ell=0.045)
    r = drive(m, held, unit, FEW)
    return dict(rows=r[0], d=r[1][-1:], x=m.nodes, el=m.elems)


def run_solver(solver, tol=1e-6):
    m, held, unit = plate(h=0.015, ell=0.045)
    kw = dict(tol_energy=tol, max_iter=3000) if solver == "staggered" else {}
    r = drive(m, held, unit, FEW, solver=solver, fallback=solver != "staggered", **kw)
    return dict(rows=r[0])


def run_mesh(h, ell):
    m, held, unit = plate(h=h, ell=ell)
    r = drive(m, held, unit, FEW, stop=reach)
    return dict(rows=r[0], d=r[1][-1:], x=m.nodes, el=m.elems)


# ---------------------------------------------------------------- a crack forced to run steadily: its toughness (units: E = Gc = ell = 1)
def gradients(x, el):
    """Derivatives of the shape functions of rectangles at 2 x 2 points and the weights."""
    g = 1 / np.sqrt(3)
    a, b = np.ptp(x[el][:, :, 0], axis=1) / 2, np.ptp(x[el][:, :, 1], axis=1) / 2
    s = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    N, dN = [], []
    for u, v in s * g:
        N.append((1 + s[:, 0] * u) * (1 + s[:, 1] * v) / 4)
        dN.append(np.stack([s[:, 0] * (1 + s[:, 1] * v) / 4 / a[:, None], s[:, 1] * (1 + s[:, 0] * u) / 4 / b[:, None]], axis=1))
    return np.array(N), np.stack(dN, axis=1), a * b


def j_integral(m, box):
    """Energy that flows to the tip, from the reduced stresses; ``box`` (x0, x1, y1): inside it the weight is 1, on the boundary 0."""
    x, el = m.nodes, m.elems
    N, dN, w = gradients(x, el)
    L, H = x[:, 0].max(), x[:, 1].max()
    q = np.minimum.reduce([x[:, 0] / box[0], (L - x[:, 0]) / (L - box[1]), (H - abs(x[:, 1])) / (H - box[2]), np.ones(len(x))]).clip(0)
    u, d = m.U.reshape(-1, 2)[el], m.d[el] @ N.T
    du = np.einsum("eqjn,eni->eqij", dN, u)
    dq = np.einsum("eqjn,en->eqj", dN, q[el])
    eps = 0.5 * (du + du.transpose(0, 1, 3, 2))
    lam, mu = m.lam, m.mu
    sig = (lam * np.trace(eps, axis1=2, axis2=3)[..., None, None] * np.eye(2) + 2 * mu * eps) * ((1 - d) ** 2 + m.k)[..., None, None]
    W = 0.5 * (sig * eps).sum(axis=(2, 3))
    return float(np.sum((np.einsum("eqij,eqi,eqj->eq", sig, du[..., 0], dq) - W * dq[..., 0]) * w[:, None]))


def run_surf(model, cells):
    """Strip whose boundary is moved like the surroundings of a crack that runs at constant speed."""
    h, nu = 1.0 / cells, 0.3
    rows = int(round(5 * cells)) | 1                                                        # odd: one row of elements lies on the crack line
    core = h * (np.arange(rows + 1) - rows / 2)
    up = graded((core[-1], core[-1], core[-1], 14.0), h)[1:]
    gy = np.r_[-up[::-1], core, up]
    gx = h * np.arange(int(round(30 * cells)) + 1)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    n = len(gy)
    x = np.c_[X.ravel(), Y.ravel()]
    i = np.add.outer(np.arange(len(gx) - 1) * n, np.arange(n - 1)).ravel()
    el = np.c_[i, i + n, i + n + 1, i + 1]
    m = PhaseFieldFE(x, el, 1.0, nu, 1.0, 1.0, model=model, split="none", irreversibility="bound", k=1e-6)
    line = np.flatnonzero((abs(x[:, 1]) < 0.51 * h) & (x[:, 0] < 8 + 1e-9))
    m.d[line] = 1.0; m.d_prev = m.d.copy()
    edge = np.flatnonzero((x[:, 0] < 1e-9) | (x[:, 0] > gx[-1] - 1e-9) | (abs(x[:, 1]) > gy[-1] - 1e-9))
    held, K = np.r_[2 * edge, 2 * edge + 1], 1.1 * np.sqrt(1 / (1 - nu ** 2))
    out = []
    for tip in np.arange(8.0, 18.1, 0.5):
        r, th = np.hypot(x[edge, 0] - tip, x[edge, 1]), np.arctan2(x[edge, 1], x[edge, 0] - tip)
        f = K * np.sqrt(r / (2 * np.pi)) * (1 + nu) * (3 - 4 * nu - np.cos(th))
        s = m.step(held, np.r_[f * np.cos(th / 2), f * np.sin(th / 2)], solver="staggered", tol_energy=1e-7, max_iter=3000)
        out.append([tip, x[(m.d > 0.95), 0].max(), j_integral(m, (3.0, 27.0, 8.0)), s["fracture"], float(s["converged"])])
    return dict(rows=np.array(out))


# ---------------------------------------------------------------- strength or toughness: a crack of half length a (units as above)
def run_size(a, h=1 / 3, grown=True, tol=1e-10, tol_d=1e-5):
    """One quarter of a plate.  grown: the crack is a broken row of elements, as if it had run to its length; otherwise a cut."""
    nu, S = 0.3, max(30.0, 5 * a)
    gx = graded((0, 0, max(a + 5, 8), S), h) if a else graded((0, 0, 1, S), h)
    k = int(np.argmin(abs(gx - a)))
    gx[: k + 1] *= a / gx[k] if a else 1
    gy = graded((0, 0, 4, S), h)
    X, Y = np.meshgrid(gx, gy, indexing="ij"); n = len(gy)
    x = np.c_[X.ravel(), Y.ravel()]
    i = np.add.outer(np.arange(len(gx) - 1) * n, np.arange(n - 1)).ravel()
    m = PhaseFieldFE(x, np.c_[i, i + n, i + n + 1, i + 1], 1.0, nu, 1.0, 1.0, model="AT1", split="none", irreversibility="bound", k=1e-6)
    low, top, left = np.flatnonzero((x[:, 1] < 1e-9) & ((x[:, 0] > a + 1e-9) | grown | (a == 0))), np.flatnonzero(x[:, 1] > S - 1e-9), np.flatnonzero(x[:, 0] < 1e-9)
    held = np.r_[2 * low + 1, 2 * left, 2 * top + 1]
    unit = np.r_[np.zeros(len(low) + len(left)), np.full(len(top), S * (1 - nu ** 2))]     # displacement for a mean stress of about 1
    if a and grown:
        m.d[(x[:, 1] < 1.01 * h) & (x[:, 0] < a + 1e-9)] = 1.0
        m.d_prev = m.d.copy()                                                              # before the first step: damage cannot fall below it
        m.step(held, 0 * unit, solver="staggered")
    guess = min(np.sqrt(3 / 8 / (1 - nu ** 2)), np.sqrt(1 / (1 - nu ** 2) / np.pi / max(a, 1e-9)))
    out = []
    for f in np.arange(0.5, 1.4, 0.02):
        s = m.step(held, f * guess * unit, solver="staggered", tol_energy=tol, tol_d=tol_d, max_iter=400)
        if not s["converged"]:                                                             # the crack runs
            break
        out.append([f * guess, s["reaction"][2 * top + 1].sum() / S, x[(m.d > 0.95) & (x[:, 1] < 1e-9), 0].max(initial=a)])
        if out[-1][2] > a + 2 or out[-1][1] < 0.8 * max(q[1] for q in out):
            break
    return dict(rows=np.array(out))


def run_fibre(angle, ratio):
    sys.path.insert(0, str(ROOT / "fea_engine" / "examples" / "phase_field_checks"))
    import fibre_kink as f
    r = f.run((angle, ratio, 0.01, 3.0))
    return dict(rows=np.array([[r[0], r[1], r[2], r[3]]]), d=np.asarray(r[4])[None], x=f.mesh(0.01)[0], el=f.mesh(0.01)[1])


CASES = dict(model=(run_model,), pull=(run_pull,), split_none=(run_split, "none"), split_amor=(run_split, "amor"), split_spectral=(run_split, "spectral"),
             alternate=(run_solver, "staggered"), coupled=(run_solver, "monolithic"),
             mesh_a=(run_mesh, 0.02, 0.06), mesh_b=(run_mesh, 0.01, 0.06))
CASES.update({"surf_%s_%d" % (q, n): (run_surf, q, n) for q in ("AT1", "AT2") for n in (2, 3, 4)})
CASES.update({"size_%g" % a: (run_size, a) for a in (0, 0.5, 1, 2, 4, 8, 16)})
CASES.update({"cut_%g" % a: (run_size, a, 1 / 3, False) for a in (0.5, 1, 2, 4, 8, 16)})
CASES.update({"fibre_%d_%g" % q: (run_fibre,) + q for q in ((0, 1.0), (30, 2.0), (45, 2.0), (60, 2.0))})


def case(name):
    f = CACHE / ("ch20_%s.npz" % name)
    if not f.exists():
        CACHE.mkdir(exist_ok=True)
        run, *args = CASES[name]
        np.savez_compressed(f, **run(*args))
    return dict(np.load(f))


# ---------------------------------------------------------------------------------------------- figures, tables, numbers
plt.rcParams.update({"font.size": 12.5, "axes.titlesize": 12.5, "axes.labelsize": 12.5, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5, "legend.fontsize": 10.5,
                     "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})
BLUE, RED, GOLD, GREY = "#2a788e", "#d1495b", "#e8a33d", "0.45"
NUM = {}


def num(k, v):
    NUM[k] = str(v)


def sci(x, d=1):
    m, e = f"{x:.{d}e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def table(name, cols, head, rows):
    (TAB / name).write_text("\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n" % (cols, head, " \\\\\n".join(" & ".join(r) for r in rows)))


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def paint(a, q, d, title="", box=(0, 1, 0, 1)):
    el = q["el"]
    im = a.tripcolor(q["x"][:, 0], q["x"][:, 1], np.vstack([el[:, [0, 1, 2]], el[:, [0, 2, 3]]]), d, cmap="magma_r", vmin=0, vmax=1, shading="gouraud", rasterized=True)
    a.set(aspect="equal", title=title, xlim=box[:2], ylim=box[2:]); a.grid(False)
    return im


def part_places():
    fig, ax = plt.subplots(1, 3, figsize=(9.4, 2.9), layout="constrained")
    skin, dark = pal.PLATE, pal.INK
    a = ax[0]
    a.fill([0, 10, 10, 0], [0, 0, 6, 6], color=skin, ec=dark)
    for x in (2, 8):
        a.fill([x - 0.35, x + 0.35, x + 0.35, x - 0.35], [0, 0, 6, 6], color=pal.LEVER, ec=dark, lw=0.6)
    a.plot([4, 6], [3, 3], color="k", lw=2.5)
    t = np.linspace(0, 1, 30)
    for sg in (-1, 1):
        a.plot(5 + sg * (1 + 1.55 * t), 3 + 2.1 * t ** 2.2, color=pal.RED, lw=3)
    a.text(5, 3.45, "flap", ha="center", fontsize=10.5); a.text(2, -0.9, "strap", ha="center", fontsize=10.5); a.text(8, -0.9, "strap", ha="center", fontsize=10.5)
    a.set_title("(a) aircraft skin under pressure")
    a = ax[1]
    for k, (lo, hi) in enumerate(((0, 1.4), (1.4, 4.6), (4.6, 6))):
        a.fill([0, 10, 10, 0], [lo, lo, hi, hi], color=pal.PLIES[(0, 90)[k % 2]], ec=dark, lw=0.6)
    for x in (2.5, 5, 7.5):
        a.plot([x, x], [1.4, 4.6], color=pal.RED, lw=3)
    a.annotate("", xy=(-1.4, 3), xytext=(0, 3), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=2.2, mutation_scale=16)); a.annotate("", xy=(11.4, 3), xytext=(10, 3), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=2.2, mutation_scale=16))
    a.set_title("(b) cracks across a ply")
    a = ax[2]
    a.fill([0, 10, 10, 0], [0, 0, 6, 6], color=pal.LOWER, ec=dark)
    a.add_patch(plt.Circle((5, 3), 1.1, color="w", ec=dark))
    a.plot([6.1, 7.4], [3, 3], color=pal.RED, lw=3); a.plot([2.6, 3.9], [3, 3], color=pal.RED, lw=3)
    for x in (2, 5, 8):
        a.annotate("", xy=(x, 7.2), xytext=(x, 6), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=2.2, mutation_scale=16)); a.annotate("", xy=(x, -1.2), xytext=(x, 0), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=2.2, mutation_scale=16))
    a.set_title("(c) crack that starts at a hole")
    for a in ax:
        a.axis("off"); a.set_aspect("equal"); a.set_xlim(-1.6, 11.6); a.set_ylim(-1.5, 7.4)
    save(fig, "ch20_places.pdf")


def part_theory():
    """Figures of the theory sections: energy against crack length, smeared crack, energy landscape of one element, onset of damage."""
    Eb, h, G = 135e3, 1.5, 0.28                                                                    # the beam of the chapter on cohesive interfaces
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.9), layout="constrained")
    a = np.linspace(20, 45, 400)
    for v, col in ((1.0, GREY), (1.5, BLUE), (2.0, RED)):
        W = v ** 2 * Eb * h ** 3 / (16 * a ** 3) + G * a
        best = (3 * Eb * h ** 3 * v ** 2 / (16 * G)) ** 0.25; rest = max(best, 25.0)
        ax[0].plot(a, W, color=col, label="opening %.1f mm" % v); ax[0].plot(rest, v ** 2 * Eb * h ** 3 / (16 * rest ** 3) + G * rest, "o", color=col)
        num("cpfBeam" + {1.0: "One", 1.5: "Two", 2.0: "Three"}[v], "%.1f" % best)
    ax[0].axvspan(20, 25, color="0.92"); ax[0].text(20.4, 14.45, "already\ncracked", fontsize=10.5, va="top")
    ax[0].set(title="Energy of a beam with a crack", xlabel="crack length $a$ (mm)", ylabel="stored + $G_c a$ (N)", xlim=(20, 45), ylim=(8, 15)); ax[0].legend(loc="upper right")
    z = np.linspace(-1, 1, 1001)
    for l, col in ((0.3, GREY), (0.1, BLUE), (0.03, RED)):
        ax[1].plot(z, np.exp(-abs(z) / l), color=col, label=r"$\ell=%g$" % l)
    ax[1].set(title="One crack, three widths", xlabel="distance from the crack", ylabel="$d=e^{-|x|/\\ell}$"); ax[1].legend()
    save(fig, "ch20_griffith.pdf")

    k = 0.1
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 4.0), layout="constrained")
    u, d = np.meshgrid(np.linspace(0, 4.4, 300), np.linspace(0, 1, 200))
    for x, v in zip(ax, (3.6, 3.9)):
        W = 0.5 * k * (v - u) ** 2 + 0.5 * (1 - d) ** 2 * u ** 2 + 0.5 * d ** 2
        x.contourf(u, d, W, np.linspace(0.4, 2.0, 25), cmap="Blues_r", extend="both"); x.contour(u, d, W, np.r_[np.linspace(0.42, 0.7, 15)], colors="0.4", linewidths=0.5)
        un, dn, path = 0.0, 0.0, []
        for n in range(500):
            un2 = k * v / (k + (1 - dn) ** 2); path.append((un2, dn)); dn2 = un2 ** 2 / (1 + un2 ** 2); path.append((un2, dn2))
            stop = abs(un2 - un) + abs(dn2 - dn) < 1e-6; un, dn = un2, dn2
            if stop:
                break
        q = np.array(path); x.plot(q[:, 0], q[:, 1], "-", color=RED, lw=1.3); x.plot(q[-1, 0], q[-1, 1], "o", color=RED, label="end of the alternation")
        g = np.linspace(0, v, 200001); f = k * (v - g) - g / (1 + g * g) ** 2; root = g[:-1][f[:-1] * f[1:] < 0]
        en = lambda y: 0.5 * k * (v - y) ** 2 + 0.5 * y * y / (1 + y * y)
        if len(root) == 3:
            x.plot(root[2], root[2] ** 2 / (1 + root[2] ** 2), "s", color=GOLD, label="lower minimum"); num("cpfLandIntact", "%.2f" % en(root[0])); num("cpfLandBroken", "%.2f" % en(root[2]))
        num("cpfLand" + ("Before" if v == 3.6 else "After"), n + 1); num("cpfLandD" + ("Before" if v == 3.6 else "After"), "%.2f" % dn)
        x.set(title="$v=%.1f$" % v, xlabel="displacement $u$", ylabel="damage $d$", ylim=(0, 1), xlim=(0, 4.4)); x.grid(False); x.legend(loc="lower right")
    save(fig, "ch20_landscape.pdf")

    fig, ax = plt.subplots(figsize=(5.0, 4.4), layout="constrained")
    t = np.linspace(0, 2 * np.pi, 7201); sig = np.c_[np.cos(t), np.sin(t), 0 * t]
    x4 = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
    top = np.sqrt(3 / 8 / (1 - NU ** 2))                                                          # uniaxial strength for E = Gc = ell = 1
    for split, col, lab in (("none", GREY, "no split"), ("amor", GOLD, "volume and shape"), ("spectral", RED, "tension and compression"), ("he", BLUE, "He and Shao")):
        m = PhaseFieldFE(x4, np.array([[0, 1, 2, 3]]), 1.0, NU, 1.0, 1.0, model="AT1", split=split, irreversibility="bound")
        psi = m.split_state(np.linalg.solve(m.C, sig.T).T)[0]
        with np.errstate(divide="ignore"):
            size = np.sqrt(3 / 16 / psi) / top
        size[size > 60] = np.nan
        ax.plot(size * np.cos(t), size * np.sin(t), color=col, label=lab, lw=1.8)
        i = int(np.argmin(abs(t - np.pi))); num("cpfComp" + {"none": "None", "amor": "Amor", "spectral": "Spectral", "he": "He"}[split], "%.1f" % size[i] if np.isfinite(size[i]) else "no")
    ax.axhline(0, color="k", lw=0.6); ax.axvline(0, color="k", lw=0.6)
    ax.set(aspect="equal", xlim=(-4.2, 1.6), ylim=(-4.2, 1.6), xlabel=r"principal stress $\sigma_1/\sigma_c$", ylabel=r"principal stress $\sigma_2/\sigma_c$"); ax.legend(loc="lower left")
    save(fig, "ch20_onset.pdf")


def path_length(p):
    """Length of the broken band of nodes from its uppermost to its lowest point."""
    return float(np.hypot(*(p[np.argmin(p[:, 1])] - p[np.argmax(p[:, 1])])))


def part_model():
    q = case("model"); o, x = q["rows"], q["x"]
    W = np.r_[0.5 * o[0, 1] * o[0, 0], 0.5 * o[0, 1] * o[0, 0] + np.cumsum(0.5 * (o[1:, 1] + o[:-1, 1]) * np.diff(o[:, 0]))]
    n, peak = len(o) - 1, int(np.argmax(o[:, 1]))
    fig = plt.figure(figsize=(9.4, 7.0), layout="constrained"); g = fig.add_gridspec(2, 6, height_ratios=(1, 0.95))
    shown = (peak, peak + 1, n)
    for k, i in enumerate(shown):
        a = fig.add_subplot(g[0, 2 * k:2 * k + 2]); im = paint(a, q, q["d"][i], r"$v=%.1f\ \mu$m" % (1e3 * o[i, 0])); a.set_xticks([0, 0.5, 1]); a.set_yticks([0, 0.5, 1]); a.plot([0, 0.5], [0.5, 0.5], color="k", lw=1.5)
    fig.colorbar(im, ax=fig.axes, label="damage", shrink=0.85)
    a = fig.add_subplot(g[1, :3]); a.plot(1e3 * np.r_[0, o[:, 0]], np.r_[0, o[:, 1]], color=BLUE)
    a.plot(1e3 * o[list(shown), 0], o[list(shown), 1], "o", color=RED); a.set(title="Load curve", xlabel=r"displacement ($\mu$m)", ylabel="load (N/mm)", xlim=(0, None), ylim=(0, None))
    a = fig.add_subplot(g[1, 3:])
    for y, lab, c in ((W, "work of the load", "0.3"), (o[:, 2], "stored", BLUE), (o[:, 3], "used by the crack", RED)):
        a.plot(1e3 * np.r_[0, o[:, 0]], np.r_[0, y], color=c, label=lab)
    a.set(title="Energy", xlabel=r"displacement ($\mu$m)", ylabel="energy (N mm/mm)", xlim=(0, None)); a.legend()
    save(fig, "ch20_model.pdf")
    first, last = x[q["d"][peak + 1] > 0.95], x[q["d"][n] > 0.95]
    lowest = lambda p: p[np.argmin(p[:, 1])]
    e = lowest(last) - lowest(first)
    num("cpfModN", "%d" % len(x)); num("cpfModEl", "%d" % len(q["el"])); num("cpfModPeak", "%.0f" % o[peak, 1]); num("cpfModAt", "%.1f" % (1e3 * o[peak, 0])); num("cpfModNext", "%.1f" % (1e3 * o[peak + 1, 0]))
    num("cpfModDmax", "%.2f" % q["d"][peak].max()); num("cpfModJump", "%.2f" % path_length(np.r_[first, [[0.5, 0.5]]])); num("cpfModEnd", "%.2f" % path_length(np.r_[last, [[0.5, 0.5]]]))
    num("cpfModAngle", "%.0f" % abs(np.degrees(np.arctan2(*(lowest(first) - [0.5, 0.5])[::-1])))); num("cpfModFree", "%.2f" % (W[peak + 1] - o[peak + 1, 2] - o[peak + 1, 3] - (W[peak] - o[peak, 2] - o[peak, 3])))
    num("cpfModBalance", "%.1f" % (100 * abs(W[peak] - o[peak, 2] - o[peak, 3]) / W[peak])); num("cpfModHeal", "%.0f" % (1e3 * max(0, -np.diff(q["d"], axis=0).min())) if -np.diff(q["d"], axis=0).min() > 5e-4 else "0")
    num("cpfModGain", "%.2f" % ((o[n, 3] - o[peak + 1, 3]) / GC / np.hypot(*e)))
    # sharp crack: G and direction
    from fea_engine.fracture import crack_direction
    m, held, unit = plate(h=0.01)
    m.Gq = m.Gq * 1e9; m.step(held, 1e-3 * unit, solver="staggered")
    f = fracture_parameters(m.nodes, m.elems, m.U, (0.5, 0.5), E=E, nu=NU, plane_strain=True, r_inner=0.02, r_outer=0.05)
    k = crack_direction(max(f.K_I, 0.0), abs(f.K_II), "mts")
    num("cpfSharpAngle", "%.0f" % abs(k.degrees)); num("cpfSharpAt", "%.1f" % (1e3 * 1e-3 * np.sqrt(GC * E / (1 - NU ** 2)) / k.K_eq))
    num("cpfSharpMore", "%.0f" % (100 * (o[peak, 0] / (1e-3 * np.sqrt(GC * E / (1 - NU ** 2)) / k.K_eq) - 1)))


def profile(model, cells, size=8.0):
    """Damage around a crack plane in one dimension (one broken element) and its energy; ell = Gc = 1."""
    n = int(round(2 * size * cells)) | 1
    gx = np.arange(n + 1) / cells - n / 2 / cells
    x = np.vstack([np.c_[gx, 0 * gx], np.c_[gx, 0 * gx + 1]])
    i = np.arange(n)
    m = PhaseFieldFE(x, np.c_[i, i + 1, i + n + 2, i + n + 1], 1.0, 0.0, 1.0, 1.0, model=model, split="none", irreversibility="bound")
    fixed = np.flatnonzero(abs(x[:, 0]) < 0.51 / cells)
    d = m.solve_damage(np.zeros((m.ne, m.ng)), lb=np.zeros(m.nn), fixed=fixed, fixed_vals=np.ones(len(fixed)))
    d = d[0] if isinstance(d, tuple) else d
    return gx, d[: n + 1], m.fracture_energy(d)


def factor(model, cells):
    return 1 + 3 / (8 * cells) if model == "AT1" else 1 + 1 / (2 * cells)


def part_profile():
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.8), layout="constrained")
    z = np.linspace(-4, 4, 401); c = np.linspace(0, 0.55, 50)
    for model, col in (("AT1", BLUE), ("AT2", RED)):
        gx, d, _ = profile(model, 20)
        exact = np.clip(1 - abs(z) / 2, 0, None) ** 2 if model == "AT1" else np.exp(-abs(z))
        ax[0].plot(z, exact, color=col, label=model); ax[0].plot(gx[::4], d[::4], "o", ms=3.5, color=col)
        ax[1].plot(c, 1 + (0.375 if model == "AT1" else 0.5) * c, color=col, label=model + ", formula")
        q = np.array([(1 / n, profile(model, n)[2]) for n in (2, 3, 4, 6, 10)])
        ax[1].plot(q[:, 0], q[:, 1], "o", color=col, ms=5)
        J = np.array([(1 / n, case("surf_%s_%d" % (model, n))["rows"][-5:, 2].mean()) for n in (2, 3, 4)])
        ax[1].plot(J[:, 0], J[:, 1], "s", mfc="w", mec=col, ms=7)
        for n, j in zip((2, 3, 4), J[:, 1]):
            num("cpfJ%s%s" % (model.replace("1", "One").replace("2", "Two"), {2: "Two", 3: "Three", 4: "Four"}[n]), "%.3f" % j)
    ax[0].set(title="Damage across a crack", xlabel=r"distance / $\ell$", ylabel="damage $d$", xlim=(-4, 4)); ax[0].legend()
    ax[1].set(title="Energy of the discrete crack", xlabel=r"element size $h/\ell$", ylabel=r"energy / $G_c$", ylim=(0.98, 1.32), xlim=(0, 0.55)); ax[1].legend(loc="upper left")
    save(fig, "ch20_profile.pdf")
    rows = []
    err = 0
    for n in (2, 3, 4):
        r = ["1/%d" % n]
        for model in ("AT1", "AT2"):
            j = case("surf_%s_%d" % (model, n))["rows"][-5:, 2].mean(); err = max(err, abs(j / factor(model, n) - 1))
            r += ["%.3f" % factor(model, n), "%.3f" % profile(model, n)[2], "%.3f" % j]
        rows.append(r)
    table("ch20_factor.tex", "r|rrr|rrr", "$h/\\ell$ & AT1 & crack at & running & AT2 & crack at & running \\\\\n & formula & rest & crack & formula & rest & crack", rows)
    num("cpfFactorErr", "%.1f" % (100 * err))


def part_strength():
    from fea_engine.phase_field import analytic_homogeneous_response
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.9), layout="constrained")
    e = np.linspace(0, 3, 601)
    for model, col in (("AT1", BLUE), ("AT2", RED)):
        r = analytic_homogeneous_response(e, 1.0, 1.0, 1.0, model)
        s = r["sigma"] if isinstance(r, dict) else r[0]
        ax[0].plot(e, s, color=col, label=model); num("cpfPeak" + model.replace("1", "One").replace("2", "Two"), "%.3f" % np.max(s))
    ax[0].plot(e[e < 0.75], e[e < 0.75], ":", color=GREY, label="elastic"); ax[0].set(title="Bar without a crack", xlabel=r"strain / $\sqrt{G_c/(E'\ell)}$", ylabel=r"stress / $\sqrt{E'G_c/\ell}$", ylim=(0, 0.75)); ax[0].legend()
    Ep, h = 1 / (1 - 0.09), 1 / 3
    a = np.array([0.5, 1, 2, 4, 8, 16]); S = np.maximum(30, 5 * a)
    g = np.sqrt(np.cos(np.pi * a / 2 / S))                                                                # finite plate
    u = np.sqrt(Ep)
    cut, grown = (np.array([case("%s_%g" % (k, v))["rows"][:, 1].max() for v in a]) for k in ("cut", "size"))
    s0 = case("size_0")["rows"][:, 1].max()
    z = np.geomspace(0.3, 25, 100)
    ax[1].loglog(z, np.sqrt((1 + 0.75 * h) / np.pi / z), "--", color="k", lw=1.2, label="toughness (Griffith)")
    ax[1].axhline(s0 / u, color=GREY, ls=":", label="strength of the model")
    ax[1].loglog(a, cut / g / u, "o-", color=RED, label="cut notch"); ax[1].loglog(a, grown / g / u, "s-", color=BLUE, label="grown crack")
    ax[1].set(title="Plate with a crack", xlabel=r"half crack length $a/\ell$", ylabel=r"stress at failure / $\sqrt{E'G_c/\ell}$", ylim=(0.055, 1.1), yticks=[0.2, 0.4, 0.6, 1.0], yticklabels=["0.2", "0.4", "0.6", "1.0"], xticks=[0.5, 1, 2, 4, 8, 16], xticklabels=["0.5", "1", "2", "4", "8", "16"]); ax[1].minorticks_off(); ax[1].legend(loc="lower left")
    save(fig, "ch20_strength.pdf")
    ref = np.sqrt((1 + 0.75 * h) / np.pi / a) * u * g
    num("cpfStrErr", "%.1f" % (100 * abs(s0 / np.sqrt(3 / 8 * Ep) - 1)))
    for k, i in (("Sixteen", 5), ("Four", 3), ("Two", 2), ("Half", 0)):
        num("cpfCut" + k, "%.2f" % (cut[i] / ref[i])); num("cpfGrown" + k, "%.2f" % (grown[i] / ref[i]))
    num("cpfSigModel", "%.0f" % np.sqrt(3 * E / (1 - NU ** 2) * GC / (8 * ELL))); num("cpfEllExample", "%.2f" % (3 * E / (1 - NU ** 2) * GC / (8 * 2000.0 ** 2)))
    num("cpfCross", "%.2f" % ((1 + 0.75 * h) * 8 / (3 * np.pi)))


def part_split():
    fig, ax = plt.subplots(1, 3, figsize=(9.4, 3.2), layout="constrained")
    for a, (n, t) in zip(ax, (("split_none", "no split"), ("split_amor", "volume and shape"), ("split_spectral", "tension and compression"))):
        q = case(n); im = paint(a, q, q["d"][-1], t); a.set_xticks([0, 0.5, 1]); a.set_yticks([0, 0.5, 1]); a.plot([0, 0.5], [0.5, 0.5], color="k", lw=1.5)
        num("cpf%sEnd" % n[6:].capitalize(), "%.0f" % q["rows"][-1, 1]); num("cpf%sPeak" % n[6:].capitalize(), "%.0f" % q["rows"][:, 1].max())
    fig.colorbar(im, ax=ax, label="damage", shrink=0.85)
    save(fig, "ch20_split.pdf")


def part_solver():
    A, B = case("alternate")["rows"], case("coupled")["rows"]
    table("ch20_solver.tex", "lrrr", "solver & iterations & time (s) & load at the end (N/mm)", [["alternating", "%d" % A[:, 5].sum(), "%.0f" % A[:, 6].sum(), "%.1f" % A[-1, 1]], ["coupled", "%d" % B[:, 5].sum(), "%.0f" % B[:, 6].sum(), "%.1f" % B[-1, 1]]])
    num("cpfSolRatio", "%.1f" % (A[:, 6].sum() / B[:, 6].sum())); num("cpfSolDiff", "%.1f" % (100 * np.abs(A[:, 1] / B[:, 1] - 1).max())); num("cpfSolWorst", "%d" % A[:, 5].max()); num("cpfSolWorstC", "%d" % B[:, 5].max())
    rows = []
    for n, h, l in (("mesh_a", 0.02, 0.06), ("mesh_b", 0.01, 0.06), ("coupled", 0.015, 0.045), ("model", 0.01, 0.03)):
        q = case(n); o = q["rows"]
        rows.append(["%g" % l, "1/%.0f" % (l / h), "%.0f" % o[:, 1].max(), "%.1f" % (1e3 * o[np.argmax(o[:, 1]), 0]), "%.2f" % o[-1, 3]])
    table("ch20_mesh.tex", "rrrrr", "$\\ell$ & $h/\\ell$ & largest load & at displacement & crack energy at $14\\,\\mu$m \\\\\n(mm) & & (N/mm) & ($\\mu$m) & (N mm/mm)", rows)


def part_fibre():
    from fea_engine.phase_field_anisotropic import fibre_tensor, kink_angle
    fig, ax = plt.subplots(1, 3, figsize=(9.4, 3.3), layout="constrained")
    err = []
    for a, ang in zip(ax, (30, 45, 60)):
        q = case("fibre_%d_2" % ang); t = kink_angle(0.0, fibre_tensor(ang, 2.0))[0]; got = q["rows"][0, 2]; err.append(got - t)
        im = paint(a, q, q["d"][-1], "fibres at %d degrees" % ang, (-0.1, 0.3, -0.12, 0.28))
        r = np.radians(ang)
        for c in np.arange(-0.5, 0.6, 0.06):
            a.plot([-np.cos(r) - c * np.sin(r), np.cos(r) - c * np.sin(r)], [-np.sin(r) + c * np.cos(r), np.sin(r) + c * np.cos(r)], color="0.75", lw=0.5)
        a.plot([0, 0.3 * np.cos(np.radians(t))], [0, 0.3 * np.sin(np.radians(t))], "--", color="#19a7b5", lw=2); a.set_xticks([0, 0.2]); a.set_yticks([0, 0.2])
        num("cpfFib%sGot" % {30: "Three", 45: "Four", 60: "Six"}[ang], "%.0f" % got); num("cpfFib%sTheory" % {30: "Three", 45: "Four", 60: "Six"}[ang], "%.0f" % t)
    fig.colorbar(im, ax=ax, label="damage", shrink=0.85); save(fig, "ch20_fibre.pdf")
    num("cpfFibErrMin", "%.0f" % min(abs(np.array(err)))); num("cpfFibErrMax", "%.0f" % max(abs(np.array(err)))); num("cpfFibIso", "%.0f" % abs(case("fibre_0_1")["rows"][0, 2]))


def part_3d():
    sys.path.insert(0, str(ROOT / "fea_engine" / "examples" / "phase_field_3d"))
    import curved_cracks as cc
    import straight_cracks as sc
    load = lambda n: np.array([r[:4] for r in json.loads((cc.CACHE / (n + ".json")).read_text())])
    for k in ("pull", "shear"):
        a, b = load(k + "_2d"), load(k + "_3d"); num("cpf3dPlate".replace("3d", "Three") + k.capitalize(), sci(np.abs(a[:, 1] - b[:, 1]).max() / a[:, 1].max(), 0))
    q = np.array(json.loads((cc.CACHE / "dcb.json").read_text())); q = q[q[:, 3] > sc.A0 + 0.25]
    r = np.r_[q[:, 1] / sc.beam(q[:, 0]), q[:, 1] / sc.beam(q[:, 0], sc.E / (1 - sc.NU ** 2))]; num("cpfDcbLo", "%.2f" % r.min()); num("cpfDcbHi", "%.2f" % r.max())
    ells, ratio = (0.15, 0.1, 0.07), []
    for ell in ells:
        o = load("penny_%g" % ell); i = int(np.argmax(o[:, 1])); s = cc.sneddon(cc.radius(ell)); ratio.append((o[i, 1] / s, o[i, 1] * o[i + 1, 0] / o[i, 0] / s))
    mid = np.mean(ratio, axis=1); fit = np.polyfit(ells, mid, 1)
    for k, v in zip(("Coarse", "Mid", "Fine"), mid):
        num("cpfPenny" + k, "%.2f" % v)
    num("cpfPennyZero", "%.2f" % fit[1])
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.7), layout="constrained", width_ratios=(1, 1.25, 1))
    ax[0].errorbar(ells, mid, yerr=np.ptp(ratio, axis=1) / 2, fmt="o", color=BLUE, capsize=3); ax[0].plot([0, 0.16], np.polyval(fit, [0, 0.16]), "--", color=BLUE, lw=1); ax[0].axhline(1, color=GREY, lw=1.5)
    ax[0].set(title="Penny-shaped crack", xlabel=r"$\ell/a$", ylabel="failure stress / theory", xlim=(0, 0.17), ylim=(0.8, 1.05))
    for angle, col in ((30, RED), (20, BLUE)):
        ax[1].axhline(angle, color=col, lw=4, alpha=0.3)
        for (ell, h), ls in zip(cc.TWIST.items(), (":", "--", "-")):
            z = np.load(cc.CACHE / ("twist_%d_%g_end.npz" % (angle, ell))); t = cc.slopes(z["x"], z["d"], h)
            ax[1].plot(t[:, 0], t[:, 1], ls, color=col, label=r"$\ell=%g$" % ell if angle == 20 else None)
            num("cpfTwist%s%s" % ({30: "Thirty", 20: "Twenty"}[angle], {0.15: "Coarse", 0.1: "Mid", 0.07: "Fine"}[ell]), "%.0f" % t[-3:, 1].mean())
    ax[1].axvline(0.3, color=GREY, lw=1, ls=":"); ax[1].set(title="Twisting crack", xlabel="distance in growth direction", ylabel="angle (degrees)", ylim=(-6, 34)); ax[1].legend(loc="lower right")
    z = np.load(cc.CACHE / "twist_30_0.07_end.npz"); x, d = z["x"], z["d"]; k = abs(np.round(x[:, 0] * 34 / 1.2) - round(0.9 * 34 / 1.2)) < 0.5
    ax[2].tricontourf(x[k, 2], x[k, 1], np.clip(d[k], 0, 0.9999), np.linspace(0, 1, 11), cmap="magma_r"); w = np.array([-0.6, 0.6]); ax[2].plot(w, -np.tan(np.radians(30)) * w, "--", color="#19a7b5")
    ax[2].set(title="Cut across it", aspect="equal", xlabel="$z$", ylabel="$y$", ylim=(-0.6, 0.6), xticks=[-0.5, 0, 0.5], yticks=[-0.5, 0, 0.5]); ax[2].grid(False)
    save(fig, "ch20_3d.pdf")


def part_laminate():
    import ply_crack_delamination as pd
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.8), layout="constrained")
    for s in pd.STRENGTHS:
        for r in pd.RATIOS:
            t = json.loads((pd.CACHE / ("switch_%g_%g.json" % (r, s))).read_text())
            ax[0].plot(r, 1000 * s, "o" if t else "s", ms=8, color=RED if t else BLUE, label={(0.6, 0.3): "runs through", (0.15, 0.1): "turns along"}.get((r, s)))
    ax[0].axvspan(0.24, 0.27, color="0.85"); ax[0].set(title="Crack meets an interface", xlabel="toughness ratio", ylabel="interface strength (MPa)", ylim=(50, 390), xlim=(0.1, 0.65)); ax[0].legend(loc="upper right")
    q = np.load(pd.CACHE / "laminate.npz"); x, o = q["x"], q["steps"]
    try:
        refs = json.loads((CACHE / "ch20_refs.json").read_text())
    except FileNotFoundError:
        refs = [float(v) for v in pd.references()]; (CACHE / "ch20_refs.json").write_text(json.dumps(refs))
    ax[1].plot(100 * np.r_[0, o[:, 0]], 1e3 * np.r_[0, o[:, 1]], "o-", ms=3, color=BLUE); c = pd.slab(0.02); ax[1].plot(100 * c[:, 0], 1e3 * c[:, 1], "s-", ms=3, color=GOLD); ax[1].axvline(100 * refs[0], color=RED, ls="--", lw=1.2); ax[1].set(title="[0/90]s laminate", xlabel="strain (%)", ylabel="load (N/mm)", xlim=(0, 0.85), ylim=(0, 330))
    k = abs(x[:, 2] - pd.WIDTH / 2) < 1e-6; d = q["d"][-1]
    ax[2].scatter(x[k, 0], x[k, 1], c=np.clip(d[k], 0, 1), s=16, cmap="magma_r", vmin=0, vmax=1, marker="s"); ax[2].axhline(pd.H90, color="#19a7b5", lw=1.2)
    ax[2].set(title="Section at 0.80%", xlabel="length (mm)", ylabel="thickness (mm)", xlim=(-0.03, 0.6)); ax[2].grid(False)
    save(fig, "ch20_laminate.pdf")
    tip = o[o[:, 2] > 0.31]; keep = o[:, 5] / o[:, 4]; i = int(np.argmin(keep))
    num("cpfTunLo", "%.2f" % (100 * tip[0, 0])); num("cpfTunHi", "%.3f" % (100 * o[o[:, 2] > pd.WIDTH - 1e-6][0, 0])); num("cpfTunRef", "%.2f" % (100 * refs[0]))
    r0 = pd.STRENGTH ** 2 / (2 * 3e3 * pd.GI); worst = q["interface"][-1].max()                         # onset / final separation; traction left at the most damaged point
    num("cpfLamLeft", "%.0f" % (100 * (1 - r0 / (1 - worst * (1 - r0))) / (1 - r0)))
    b = int(np.argmax(c[:, 2] > 0)); num("cpfSlabFrom", "%.3f" % (100 * c[b - 1, 0])); num("cpfSlabAt", "%.2f" % (100 * c[b, 0])); num("cpfSlabOver", "%.2f" % (c[b, 1] / refs[1]))
    num("cpfLamEnergy", "%.1f" % (100 * (1 - keep.min()))); num("cpfLamJump", "%.0f" % (100 * (o[i, 4] - o[i, 5]) / o[i, 6]))


def listings():
    tex = BOOK / "chapters" / "ch20.tex"
    if not tex.exists():
        return
    space = {}
    for label, body in re.findall(r"\\begin\{lstlisting\}\[caption=.*?label=\{lst:pf-(\w+)\}\]\n(.*?)\\end\{lstlisting\}", tex.read_text(), re.S):
        out, t = io.StringIO(), time.time()
        with contextlib.redirect_stdout(out):
            exec(compile(body, label, "exec"), space)
        (TAB / ("ch20_lst_%s.txt" % label)).write_text(out.getvalue())
        print(label, "%.0f s" % (time.time() - t), out.getvalue())


def main():
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(case, CASES))
    only = sys.argv[1:]
    for part in (part_places, part_theory, part_model, part_profile, part_strength, part_split, part_solver, part_fibre, part_3d, part_laminate, listings):
        if not only or part.__name__ in only:
            r = part(); print(part.__name__, flush=True)
    if not only:
        (TAB / "numbers_ch20.tex").write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items()))
        print("wrote", len(NUM), "macros")
    return NUM


if __name__ == "__main__":
    main()
