# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch17_assets.py -- figures, tables and number macros of the chapter on homogenization.

Finished cases are kept in book_v4/cache (delete a file to compute it again).  Writes
    figures/ch17_*.pdf, tables/ch17_*.tex, tables/ch17_lst_*.txt, tables/numbers_ch17.tex
Run from the repository root (a few minutes on 4 cores):
    PYTHONPATH=fea_engine/src python packages_book/book_v4/scripts/ch17_assets.py
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import contextlib
import io
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fea_engine import Material
from fea_engine.homogenization import (UnitCell, engineering_constants, fibre_cell_mesh, hashin_shtrikman, laminate_stiffness, orthotropic_solid,
                                       voigt_reuss)

import palette as pal                                                           # drawings; plots keep the colours below

BOOK = Path(__file__).resolve().parents[1]
FIG, TAB, CACHE = BOOK / "figures", BOOK / "tables", BOOK / "cache"
VF = 0.59                                                                       # GPa everywhere
FIBRE = dict(E1=229.0, E2=18.4, G12=16.6, nu12=0.239, nu23=0.311)
EPOXY = Material(3.35, 0.35)


def carbon(E1=229.0, E2=18.4, G12=16.6, nu12=0.239, nu23=0.311):
    return orthotropic_solid(E1, E2, E2, G12, G12, E2 / (2 * (1 + nu23)), nu12, nu12, nu23)


def ply(f=VF, fibre=None, matrix=EPOXY, packing="hexagonal", **kw):
    mesh, phase = fibre_cell_mesh(f, packing, **kw)
    cell = UnitCell(mesh, [matrix, carbon() if fibre is None else fibre], phase)
    return cell, engineering_constants(cell.solve())


def tiled(n, h=0.2):
    """n x n copies of the square cell."""
    m, phase = fibre_cell_mesh(VF, "square", h=h)
    L = m.nodes.max(axis=0)
    x = np.vstack([m.nodes + np.array([i, j]) * L for i in range(n) for j in range(n)])
    el = np.vstack([m.elements + k * len(m.nodes) for k in range(n * n)])
    key = np.round(x / (1e-6 * L[0])).astype(np.int64)
    _, first, back = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return (x[first], np.ravel(back)[el]), np.tile(phase, n * n)


def run_window(n):
    mesh, phase = tiled(n)
    c = UnitCell(mesh, [EPOXY, carbon()], phase)
    out = []
    for bc in ("displacement", "periodic", "traction"):
        e = engineering_constants(c.solve(bc)); out.append([e["E2"], e["G12"], e["G23"]])
    return out


def run_random(q):
    n, seed, gap = (*q, 0.12)[:3]
    c, e = ply(packing="random", n_fibres=n, seed=seed, h=0.15 if len(q) > 2 else 0.2, min_gap=gap)
    s = c.fields(stress=[1, 0, 0, 0, 0, 0])["stress"][c.phase == 0]
    a = c.w.sum(axis=1)[c.phase == 0]; o = np.argsort(s[:, 0]); top = np.interp(0.99, np.cumsum(a[o]) / a.sum(), s[o, 0])
    return [e["E2"], e["E3"], e["G12"], e["G13"], e["G23"], e["E1"], e["coupling"], top]


def stored(name, run, args):
    f = CACHE / ("ch17_%s.json" % name)
    if not f.exists():
        with ProcessPoolExecutor(4) as pool:
            f.write_text(json.dumps(list(pool.map(run, args))))
    return np.array(json.loads(f.read_text()))


RANDOM = [(12, s) for s in range(20)] + [(30, s) for s in range(20)] + [(60, s) for s in range(12)]
PLIES = {"HTS45/LY556": (0.59, 229.0, 3.35, (136.0, 7.7, 3.75, 0.28)), "AS4/3501-6": (0.60, 225.0, 4.2, (126.0, 11.0, 6.6, 0.28))}
HOLES = {0.1: 0.9770, 0.2: 0.9139, 0.3: 0.8244, 0.4: 0.7244, 0.5: 0.6168, 0.6: 0.5117, 0.7: 0.4069, 0.8: 0.3000}      # Qin (2018), Table 1
PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))

plt.rcParams.update({"font.size": 12.5, "axes.titlesize": 12.5, "axes.labelsize": 12.5, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5, "legend.fontsize": 10.5,
                     "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})
BLUE, RED, GOLD, GREY = "#2a788e", "#d1495b", "#e8a33d", "0.45"
RESIN, CARBON, EDGE = "#cfe3ea", "#a9cfdb", "#5b7f8c"
NUM = {}


def num(k, v):
    NUM[k] = str(v)


def sci(x, d=0):
    m, e = f"{x:.{d}e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def table(name, cols, head, rows):
    (TAB / name).write_text("\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n" % (cols, head, " \\\\\n".join(" & ".join(r) for r in rows)))


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def paint(ax, x, el, values, title="", **kw):
    im = ax.tripcolor(x[:, 0], x[:, 1], el[:, :3], facecolors=values, edgecolors="face", lw=0.2, **kw)
    ax.set(aspect="equal", title=title, xticks=[], yticks=[]); ax.grid(False)
    return im


def cylinder(f, Gf=16.6, Gm=EPOXY.E / (2 * (1 + EPOXY.nu))):
    return Gm * (Gf * (1 + f) + Gm * (1 - f)) / (Gf * (1 - f) + Gm * (1 + f))


def simple(f, F, M):
    """Chamis (1983), figure 6: E2 and G12."""
    return M / (1 - np.sqrt(f) * (1 - M / F))


def turn(C, degrees):
    """Stiffness of a ply (z normal to it) turned by an angle about z."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    T = np.zeros((3, 3, 3, 3))
    for i, (a, b) in enumerate(PAIRS):
        for j, (p, q) in enumerate(PAIRS):
            T[a, b, p, q] = T[b, a, p, q] = T[a, b, q, p] = T[b, a, q, p] = C[i, j]
    T = np.einsum("ai,bj,pk,ql,ijkl->abpq", R, R, R, R, T)
    return np.array([[T[a, b, p, q] for p, q in PAIRS] for a, b in PAIRS])


def part_scales():
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.7), layout="constrained")
    for i, a in enumerate((0, 90, 45, -45, 90, 0)):
        ax[0].add_patch(plt.Rectangle((0, i), 9, 1, fc=pal.PLIES[a], ec=pal.INK)); ax[0].text(4.5, i + 0.5, r"$%d^\circ$" % a, ha="center", va="center", fontsize=12)
    ax[0].add_patch(plt.Rectangle((7.5, 1.1), 0.9, 0.8, fc="none", ec=pal.FRAME, lw=2.4)); ax[0].set(xlim=(-0.2, 9.2), ylim=(-0.2, 6.2), aspect="equal", title="Laminate: millimetres")
    m, phase = fibre_cell_mesh(VF, "random", n_fibres=30, seed=3, h=0.2)
    ax[1].tripcolor(m.nodes[:, 0], m.nodes[:, 1], m.elements[:, :3], facecolors=1.0 * phase, cmap=matplotlib.colors.ListedColormap([pal.RESIN_C, pal.FIBRE_C]))
    c = m.nodes.max(axis=0) / 2; ax[1].add_patch(plt.Rectangle(c - [1.25, 2.1], 2.5, 4.2, fc="none", ec=pal.FRAME, lw=2.4)); ax[1].set(aspect="equal", title="Ply: 0.1 millimetre")
    m, phase = fibre_cell_mesh(VF, "hexagonal", h=0.25)
    ax[2].tripcolor(m.nodes[:, 0], m.nodes[:, 1], m.elements[:, :3], facecolors=1.0 * phase, cmap=matplotlib.colors.ListedColormap([pal.RESIN_C, pal.FIBRE_C]), edgecolors=pal.INK, lw=0.3)
    ax[2].set(aspect="equal", title="Cell: 0.01 millimetre")
    for a in ax:
        a.axis("off")
    save(fig, "ch17_scales.pdf")
    d = 0.0076; per = VF / (np.pi * d ** 2 / 4) * 125.0                                       # fibres in a section 1 m x 0.125 mm
    cell, _ = ply(); nodes = len(cell.nodes)
    num("choFibres", "%.1f" % (per / 1e6)); num("choNodesPly", "%.1f" % (per * nodes / 2 / 1e9))


def part_model():
    t = time.perf_counter(); cell, e = ply(); t = time.perf_counter() - t
    C, vol = cell.C_eff, cell.w.sum(axis=1)
    num("choElements", "%d" % len(cell.elements)); num("choNodes", "{:,}".format(len(cell.nodes)).replace(",", "\\,")); num("choSeconds", "%.1f" % t)
    for k, d in (("E1", 1), ("E2", 2), ("E3", 2), ("G12", 2), ("G13", 2), ("G23", 2), ("nu12", 3), ("nu23", 3)):
        num("cho" + {"E1": "EOne", "E2": "ETwo", "E3": "EThree", "G12": "GOT", "G13": "GOH", "G23": "GTT", "nu12": "NuOT", "nu23": "NuTT"}[k], "%.*f" % (d, e[k]))
    num("choCoupling", sci(max(e["coupling"], 1e-17)) if e["coupling"] > 1e-16 else "zero to rounding")
    num("choIso", "%.2f" % (100 * abs(e["G23"] / (e["E2"] / (2 * (1 + e["nu23"]))) - 1)))
    r = cell.fields(stress=[1, 0, 0, 0, 0, 0]); q = r["macro_strain"]
    r["u"] -= r["u"][np.argmin(np.abs(cell.nodes).sum(axis=1))]                                 # drawn with the lower left corner held
    s, eps = r["stress"], r["strain"]
    mean_s, mean_e = vol @ s / cell.volume, vol @ eps / cell.volume
    num("choAvStress", sci(np.abs(mean_s - [1, 0, 0, 0, 0, 0]).max())); num("choAvStrain", sci(np.abs(mean_e - q).max() / np.abs(q).max()))
    w = cell.W @ q                                                                            # energy at the integration points, not from C_eff
    full = (cell.B @ w).reshape(cell.w.shape + (6,)) + q
    energy = np.einsum("eq,eqi,eij,eqj->", cell.w, full, cell.C[cell.phase], full) / cell.volume
    num("choEnergy", sci(abs(energy / (mean_s @ mean_e) - 1)))
    resin = cell.phase == 0
    num("choSLo", "%.2f" % s[resin, 0].min()); num("choSHi", "%.2f" % s[resin, 0].max()); num("choStrainHi", "%.1f" % (eps[resin, 0].max() / q[0])); num("choStrainFib", "%.2f" % (vol[~resin] @ eps[~resin, 0] / vol[~resin].sum() / q[0]))
    num("choStrainRes", "%.2f" % (vol[resin] @ eps[resin, 0] / vol[resin].sum() / q[0]))
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 4.6), layout="constrained")
    amp = 0.15 / q[0]; flat = cell.nodes
    paint(ax[0], flat + amp * r["u"][:, :2], cell.elements, 1.0 * cell.phase, "Deformed cell", cmap=matplotlib.colors.ListedColormap([pal.RESIN_C, pal.FIBRE_C]))
    L = cell.size; ax[0].plot([0, L[0], L[0], 0, 0], [0, 0, L[1], L[1], 0], "--", color=pal.RED, lw=1.4)
    im = paint(ax[1], flat, cell.elements, s[:, 0], "Stress / mean stress", cmap="viridis"); plt.colorbar(im, ax=ax[1], shrink=0.8)
    im = paint(ax[2], flat, cell.elements, eps[:, 0] / q[0], "Strain / mean strain", cmap="magma_r"); plt.colorbar(im, ax=ax[2], shrink=0.8)
    save(fig, "ch17_model.pdf")
    V, R = (engineering_constants(c) for c in voigt_reuss([1 - VF, VF], [EPOXY, carbon()]))
    sq = ply(packing="square")[1]
    rows = []
    for k, name, d in (("E1", "$E_1$ (GPa)", 1), ("E2", "$E_2$ (GPa)", 2), ("G12", "$G_{12}$ (GPa)", 2), ("G23", "$G_{23}$ (GPa)", 2), ("nu12", r"$\nu_{12}$", 3), ("nu23", r"$\nu_{23}$", 3)):
        rows.append([name] + ["%.*f" % (d, c[k]) for c in (R, e, sq, V)])
    table("ch17_constants.tex", "@{}lrrrr@{}", "Constant & uniform stress & hexagonal cell & square cell & uniform strain", rows)
    num("choVE", "%.1f" % V["E2"]); num("choRE", "%.1f" % R["E2"]); num("choVG", "%.1f" % V["G12"]); num("choRG", "%.1f" % R["G12"]); num("choRatioG", "%.1f" % (V["G12"] / R["G12"]))
    num("choCyl", "%.2f" % cylinder(VF)); num("choCylErr", "%.1f" % (100 * (e["G12"] / cylinder(VF) - 1))); num("choSqE", "%.0f" % (100 * (sq["E2"] / e["E2"] - 1))); num("choSqG", "%.0f" % (100 * (sq["G12"] / e["G12"] - 1)))
    num("choMix", "%.2f" % (VF * 229 + (1 - VF) * 3.35)); num("choMixCell", "%.2f" % e["E1"]); num("choFibShare", "%.0f" % (100 * VF * 229 / e["E1"]))
    num("choSqAniso", "%.0f" % (100 * (sq["E2"] / (2 * (1 + sq["nu23"])) / sq["G23"] - 1)))
    num("choSqETwo", "%.2f" % sq["E2"]); num("choSqDiag", "%.2f" % (1 / np.linalg.inv(turn(ply(packing="square")[0].C_eff, 45))[0, 0]))


def part_bar():
    """A bar of two layers, 40% stiff (modulus 4) and 60% soft (modulus 1)."""
    f, E1, E2 = 0.4, 4.0, 1.0
    s = 1 / (f / E1 + (1 - f) / E2)
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.7), layout="constrained")
    x = np.array([0, f, 1, 1 + f, 2]); w = np.array([0, f * (s / E1 - 1), 0, f * (s / E1 - 1), 0])
    for k in (0, 1):
        ax[0].axvspan(k, k + f, color=CARBON, alpha=0.6)
    ax[0].plot(x, x + w, "o-", ms=4, color=BLUE, label=r"displacement $\bar\varepsilon x+w$"); ax[0].plot([0, 2], [0, 2], "--", color=GREY, label=r"uniform part $\bar\varepsilon x$"); ax[0].plot(x, w, "o-", ms=4, color=RED, label="fluctuation $w$")
    ax[0].set(title="Two periods of the layered bar", xlabel="$x/L$ (stiff layers shaded)", ylabel=r"displacement / $\bar\varepsilon L$", ylim=(-0.5, 2.9)); ax[0].legend(loc="upper left")
    a = np.linspace(-1, 0.35, 200); en = f * E1 * (1 + a) ** 2 + (1 - f) * E2 * (1 - f * a / (1 - f)) ** 2
    ax[1].plot(a, en, color=BLUE); ax[1].plot(0, f * E1 + (1 - f) * E2, "o", color=GREY); ax[1].annotate("uniform strain", (0, f * E1 + (1 - f) * E2), (-0.62, 2.9), arrowprops=dict(arrowstyle="->")); ax[1].plot(s / E1 - 1, s, "o", color=RED); ax[1].annotate("solution", (s / E1 - 1, s), (-0.95, 2.35), arrowprops=dict(arrowstyle="->"))
    ax[1].set(title="Energy of all trial fields", xlabel=r"extra strain of the stiff layer, $a/\bar\varepsilon$", ylabel=r"$2\times$ energy / $\bar\varepsilon^2$", ylim=(1, 4))
    save(fig, "ch17_bar.pdf")
    num("choBarV", "%.1f" % (f * E1 + (1 - f) * E2)); num("choBarR", "%.2f" % s); num("choBarA", "%.2f" % (s / E1)); num("choBarB", "%.2f" % s)


FR = np.linspace(0.05, 0.8, 16)


def part_bounds():
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.0), layout="constrained")
    hexa = [ply(f)[1] for f in FR]
    F = np.r_[np.linspace(0, 1, 60)]
    V, R = zip(*[[engineering_constants(c) for c in voigt_reuss([1 - f, f], [EPOXY, carbon()])] for f in F])
    for a, k, name in ((ax[0], "E2", "$E_2$ (GPa)"), (ax[1], "G12", "$G_{12}$ (GPa)")):
        a.fill_between(F, [r[k] for r in R], [v[k] for v in V], color=RESIN, label="between the bounds"); a.plot(F, [v[k] for v in V], color=EDGE, lw=1); a.plot(F, [r[k] for r in R], color=EDGE, lw=1)
        a.plot(FR, [c[k] for c in hexa], "o", ms=4, color=BLUE, label="hexagonal cell"); a.set(xlabel="fibre fraction $f$", ylabel=name, xlim=(0, 1))
    ax[1].plot(F, cylinder(F), "-", color=RED, lw=1.3, label="composite cylinder")
    ax[0].set_title("Pull across the fibres"); ax[1].set_title("Shear along the fibres"); ax[0].legend(loc="upper left"); ax[1].legend(loc="upper left")
    save(fig, "ch17_bounds.pdf")
    num("choCylMax", "%.1f" % max(100 * abs(c["G12"] / cylinder(f) - 1) for f, c in zip(FR, hexa) if f < 0.71)); num("choCylEighty", "%.0f" % (100 * (hexa[-1]["G12"] / cylinder(0.8) - 1)))
    (KL, KH), (GL, GH) = hashin_shtrikman(0.3, EPOXY, Material(73.0, 0.22))
    v, r = voigt_reuss([0.7, 0.3], [EPOXY, Material(73.0, 0.22)]); num("choHSlo", "%.1f" % GL); num("choHShi", "%.1f" % GH); num("choHSR", "%.1f" % r[3, 3]); num("choHSV", "%.1f" % v[3, 3])


def part_conditions():
    mesh, phase = tiled(2)
    c = UnitCell(mesh, [EPOXY, carbon()], phase)
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.6), layout="constrained")
    x, el = mesh
    for a, bc, name in zip(ax, ("displacement", "periodic", "traction"), ("Displacements prescribed", "Periodic", "Uniform tractions")):
        G = c.solve(bc)[3, 3]; u = c.fields(strain=[0, 0, 0, 0.3, 0, 0])["u"][:, :2]
        paint(a, x + u, el, 1.0 * phase, "%s\n$C_{44}=%.2f$ GPa" % (name, G), cmap=matplotlib.colors.ListedColormap([pal.RESIN_C, pal.FIBRE_C])); a.axis("off")
    save(fig, "ch17_conditions.pdf")
    n = [1, 2, 4, 8]; r = stored("window", run_window, n)                                      # (window, condition, constant)
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.8), layout="constrained")
    for a, k, name in ((ax[0], 0, "$E_2$ (GPa)"), (ax[1], 2, "$G_{23}$ (GPa)")):
        for j, (bc, col, mk) in enumerate((("displacements prescribed", RED, "o"), ("periodic", BLUE, "s"), ("uniform tractions", GOLD, "^"))):
            a.plot(n, r[:, j, k], mk + "-", color=col, label=bc)
        a.set(xscale="log", xlabel="cells per side of the window", ylabel=name); a.set_xticks(n, n); a.minorticks_off()
    ax[0].legend(loc="lower right")
    save(fig, "ch17_window.pdf")
    ref = r[0, 1]; num("choWinPer", sci(np.abs(r[:, 1] / ref - 1).max()))
    for name, j in (("Dis", 0), ("Tra", 2)):
        for i, w in enumerate(("One", "Two", "Four", "Eight")):
            num("choWin%sE%s" % (name, w), "%.1f" % (100 * abs(r[i, j, 0] / ref[0] - 1))); num("choWin%sG%s" % (name, w), "%.1f" % (100 * abs(r[i, j, 2] / ref[2] - 1)))


def part_verify():
    fibre, err = carbon(), 0
    from fea_engine.mesh import rectangle_mesh
    m = rectangle_mesh(1, 1, 10, 3); ph = (m.nodes[m.elements].mean(axis=1)[:, 0] < 0.3).astype(int)
    C = UnitCell(m, [EPOXY, fibre], ph).solve(); L = laminate_stiffness([0.7, 0.3], [EPOXY, fibre], "x"); num("choLamErr", sci(np.abs(C - L).max() / L.max()))
    hs = np.array([0.5, 0.25, 0.125, 0.0625]); vals = {q: np.array([[ply(h=h, quadratic=q)[1][k] for k in ("E2", "G12")] for h in hs]) for q in (True, False)}
    ref = np.array([ply(h=1 / 32)[1][k] for k in ("E2", "G12")])
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.8), layout="constrained")
    for q, ls, name in ((False, "--", "3-node"), (True, "-", "6-node")):
        for k, col in ((0, BLUE), (1, RED)):
            ax[0].loglog(hs, 100 * abs(vals[q][:, k] / ref[k] - 1), "o" + ls, color=col, label="%s, %s" % (("$E_2$", "$G_{12}$")[k], name))
    ax[0].set(title="Ply cell", xlabel="element size / fibre radius", ylabel="error (%)"); ax[0].legend(); ax[0].set_xticks(hs, ["1/2", "1/4", "1/8", "1/16"]); ax[0].minorticks_off()
    a = np.array(list(HOLES)); E = np.array([1 / np.linalg.inv(UnitCell(fibre_cell_mesh(np.pi * v * v / 4, "square", h=0.06 / v, hole=True)[0], Material(1.0, 0.3), kind="plane stress").solve())[0, 0] for v in a])
    b = np.linspace(0.02, 0.85, 25); f = np.pi * b * b / 4
    ax[1].plot(a, E, "-", color=BLUE, label="unit cell"); ax[1].plot(a, list(HOLES.values()), "o", mfc="none", color=RED, label="published"); ax[1].plot(b, 1 - f, ":", color=GREY, label="uniform strain, $1-f$")
    ax[1].set(title="Sheet with holes", xlabel="hole radius / half cell size", ylabel="modulus / modulus of the sheet"); ax[1].legend(loc="lower left")
    save(fig, "ch17_verify.pdf")
    d = abs(E - np.array(list(HOLES.values()))); num("choHoles", "%.4f" % np.delete(d, 3).max()); num("choHoleOdd", "%.4f" % d[3])
    num("choMeshQ", "%.2f" % (100 * abs(vals[True][2, 0] / ref[0] - 1))); num("choMeshQC", "%.1f" % (100 * abs(vals[True][0, 0] / ref[0] - 1))); num("choMeshL", "%.1f" % (100 * abs(vals[False][2, 0] / ref[0] - 1))); num("choMeshLC", "%.1f" % (100 * abs(vals[False][0, 0] / ref[0] - 1)))


def part_plies():
    rows = []
    for name, (f, E1, Em, test) in PLIES.items():
        e = ply(f, carbon(E1), Material(Em, 0.35))[1]
        rows.append([name, "cell"] + ["%.*f" % (d, e[k]) for k, d in (("E1", 0), ("E2", 1), ("G12", 2), ("nu12", 2))]); rows.append(["", "measured"] + ["%.0f" % test[0], "%.1f" % test[1], "%.2f" % test[2], "%.2f" % test[3]])
        rows.append(["", "difference"] + [("$%+.0f\\,\\%%$" % (100 * (e[k] / t - 1))).replace("$-0", "$0").replace("$+0", "$0") for k, t in zip(("E1", "E2", "G12", "nu12"), test)])
        tag = name[:2].capitalize().replace("Ht", "Hts").replace("As", "Asf")
        for k, t in zip(("E1", "E2", "G12"), test):
            num("cho%s%s" % (tag, {"E1": "EOne", "E2": "ETwo", "G12": "G"}[k]), "%.0f" % abs(100 * (e[k] / t - 1)))
    table("ch17_plies.tex", "@{}llrrrr@{}", r"Ply &  & $E_1$ (GPa) & $E_2$ (GPa) & $G_{12}$ (GPa) & $\nu_{12}$", rows)
    from scipy.optimize import brentq
    f, E1, Em, test = PLIES["AS4/3501-6"]
    need = brentq(lambda m: ply(f, carbon(E1), Material(m, 0.35), h=0.25)[1]["G12"] - test[2], 4, 12); c = ply(f, carbon(E1), Material(need, 0.35))[1]
    num("choNeedEm", "%.1f" % need); num("choNeedETwo", "%.1f" % c["E2"]); num("choNeedOver", "%.0f" % (100 * (c["E2"] / test[1] - 1)))
    base = ply()[1]; keys = ("E1", "E2", "G12", "G23", "nu12"); rows = []
    for name, kw in ((r"fibre $E_1$", dict(E1=1.1 * 229)), (r"fibre $E_2$", dict(E2=1.1 * 18.4)), (r"fibre $G_{12}$", dict(G12=1.1 * 16.6)), (r"fibre $\nu_{12}$", dict(nu12=1.1 * 0.239))):
        e = ply(fibre=carbon(**kw))[1]; rows.append([name] + ["$%+.1f$" % (100 * (e[k] / base[k] - 1)) for k in keys])
    for name, m in ((r"epoxy $E$", Material(1.1 * 3.35, 0.35)), (r"epoxy $\nu$", Material(3.35, 1.1 * 0.35))):
        e = ply(matrix=m)[1]; rows.append([name] + ["$%+.1f$" % (100 * (e[k] / base[k] - 1)) for k in keys])
    e = ply(f=1.1 * VF)[1]; rows.append([r"fibre fraction $f$"] + ["$%+.1f$" % (100 * (e[k] / base[k] - 1)) for k in keys])
    rows = [[c.replace("$-0.0$", "0").replace("$+0.0$", "0") for c in r] for r in rows]
    table("ch17_sensitivity.tex", "@{}lrrrrr@{}", r"Input, raised by $10\,\%$ & $E_1$ & $E_2$ & $G_{12}$ & $G_{23}$ & $\nu_{12}$", rows)
    e = ply(fibre=carbon(E2=15.0, G12=15.0))[1]
    fr = np.linspace(0.3, 0.72, 15); hexa, sq = [[ply(f, packing=p)[1] for f in fr] for p in ("hexagonal", "square")]
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.9), layout="constrained")
    for a, k, F, M, t, name in ((ax[0], "E2", 18.4, 3.35, 7.7, "$E_2$ (GPa)"), (ax[1], "G12", 16.6, EPOXY.E / 2.7, 3.75, "$G_{12}$ (GPa)")):
        a.plot(fr, [c[k] for c in hexa], color=BLUE, label="hexagonal"); a.plot(fr, [c[k] for c in sq], "--", color=RED, label="square"); a.plot(fr, simple(fr, F, M), ":", color=GREY, lw=2, label="simple formula"); a.plot(VF, t, "ko", label="measured"); a.set(xlabel="fibre fraction $f$", ylabel=name)
    ax[0].legend(loc="upper left"); save(fig, "ch17_fraction.pdf")
    num("choSimE", "%.1f" % simple(VF, 18.4, 3.35)); num("choSimG", "%.1f" % simple(VF, 16.6, EPOXY.E / 2.7))
    lo, hi = ply(0.55)[1], ply(0.65)[1]
    for k, n in (("E1", "EOne"), ("E2", "ETwo"), ("G12", "G")):
        num("choFrac%s" % n, "%.0f" % (100 * (hi[k] / lo[k] - 1)))


def part_random():
    r = stored("random", run_random, RANDOM); n = np.array([q[0] for q in RANDOM]); hexa = ply()[1]
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.7), layout="constrained", width_ratios=[1.1, 1, 1])
    c, e = ply(packing="random", n_fibres=30, seed=3, h=0.15); s = c.fields(stress=[1, 0, 0, 0, 0, 0])["stress"]
    im = paint(ax[0], c.nodes, c.elements, s[:, 0], "Stress / mean stress", cmap="viridis"); plt.colorbar(im, ax=ax[0], shrink=0.75)
    rows = []
    for a, cols, k, name in ((ax[1], (0, 1), "E2", "$E_2$ and $E_3$ (GPa)"), (ax[2], (2, 3), "G12", "$G_{12}$ and $G_{13}$ (GPa)")):
        for i, m in enumerate((12, 30, 60)):
            v = r[n == m][:, cols].ravel(); a.plot(i + np.linspace(-0.2, 0.2, len(v)), v, "o", ms=3, color=BLUE, alpha=0.6); a.errorbar(i + 0.32, v.mean(), yerr=v.std(ddof=1), fmt="s", color=RED, capsize=4)
        a.axhline(hexa[k], color=GREY, ls="--", lw=1.2); a.set(xlabel="fibres in the cell", title=name); a.set_xticks([0, 1, 2], [12, 30, 60])
    save(fig, "ch17_random.pdf")
    for m, w in ((12, "Twelve"), (30, "Thirty"), (60, "Sixty")):
        q = r[n == m]; E, G = q[:, :2].mean(axis=1), q[:, 2:4].mean(axis=1)                    # both directions of a cell averaged
        rows.append(["%d" % m, "%d" % len(q), "$%.2f\\pm%.2f$" % (q[:, :2].mean(), q[:, :2].std(ddof=1)), "$%.2f\\pm%.2f$" % (q[:, 2:4].mean(), q[:, 2:4].std(ddof=1)), "$%.2f\\pm%.2f$" % (q[:, 4].mean(), q[:, 4].std(ddof=1)), "%.2f" % q[:, 5].mean(), "%.2f" % q[:, 7].mean()])
        num("choRanSd%s" % w, "%.1f" % (100 * q[:, :2].std(ddof=1) / q[:, :2].mean())); num("choRanSdG%s" % w, "%.1f" % (100 * q[:, 2:4].std(ddof=1) / q[:, 2:4].mean()))
        num("choRanE%s" % w, "%.2f" % q[:, :2].mean()); num("choRanG%s" % w, "%.2f" % q[:, 2:4].mean())
    h = c_top()
    rows.append(["hexagonal", "1", "%.2f" % hexa["E2"], "%.2f" % hexa["G12"], "%.2f" % hexa["G23"], "%.2f" % hexa["E1"], "%.2f" % h])
    table("ch17_random.tex", "@{}lrccccc@{}", r"Fibres & cells & $E_2,E_3$ & $G_{12},G_{13}$ & $G_{23}$ & $E_1$ & stress peak", rows)
    q = r[n == 60]; num("choRanEUp", "%.0f" % (100 * (q[:, :2].mean() / hexa["E2"] - 1))); num("choRanGUp", "%.0f" % (100 * (q[:, 2:4].mean() / hexa["G12"] - 1))); num("choRanCoup", sci(r[:, 6].max())); num("choRanPeak", "%.2f" % q[:, 7].mean()); num("choHexPeak", "%.2f" % h)
    g = stored("gap", run_random, [(30, s, v) for v in (0.12, 0.05) for s in range(10)]).reshape(2, 10, -1).mean(axis=1)   # smallest gap 0.12 and 0.05 radii
    num("choGapE", "%.1f" % (100 * (g[1, :2].mean() / g[0, :2].mean() - 1))); num("choGapG", "%.1f" % (100 * (g[1, 2:4].mean() / g[0, 2:4].mean() - 1))); num("choGapPeak", "%.1f" % (100 * (g[1, 7] / g[0, 7] - 1)))
    num("choRanCells", "%d" % len(RANDOM))


def c_top():
    c, _ = ply(); s = c.fields(stress=[1, 0, 0, 0, 0, 0])["stress"][c.phase == 0]; a = c.w.sum(axis=1)[c.phase == 0]; o = np.argsort(s[:, 0])
    return float(np.interp(0.99, np.cumsum(a[o]) / a.sum(), s[o, 0]))


def layup(e, angles):
    C = orthotropic_solid(e["E1"], e["E2"], e["E3"], e["G12"], e["G13"], e["G23"], e["nu12"], e["nu13"], e["nu23"], axis="x")
    return laminate_stiffness([1 / len(angles)] * len(angles), [turn(C, a) for a in angles], "z")


def part_laminate():
    e = ply()[1]; t = np.linspace(0, 360, 181)
    fig, ax = plt.subplots(figsize=(5.4, 4.6), subplot_kw=dict(projection="polar"), layout="constrained")
    for name, a, col in (("one ply", (0,), BLUE), ("[0/90]", (0, 90), GOLD), ("[0/45/90/$-$45]", (0, 45, 90, -45), RED)):
        C = layup(e, a); ax.plot(np.radians(t), [1 / np.linalg.inv(turn(C, -v))[0, 0] for v in t], color=col, label=name)
    ax.set_rticks([50, 100]); ax.set_title("Modulus against direction (GPa)"); ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False)
    save(fig, "ch17_laminate.pdf")

    def plane(C):
        S = np.linalg.inv(C); return 1 / S[0, 0], -S[0, 1] / S[0, 0], 1 / S[3, 3]
    x, q = plane(layup(e, (0, 90))), plane(layup(e, (0, 45, 90, -45)))
    num("choCrossE", "%.1f" % x[0]); num("choCrossNu", "%.3f" % x[1]); num("choCrossG", "%.2f" % x[2]); num("choQuasiE", "%.1f" % q[0]); num("choQuasiNu", "%.3f" % q[1]); num("choQuasiG", "%.1f" % q[2]); num("choQuasiIso", sci(abs(q[0] / (2 * (1 + q[1])) / q[2] - 1)))
    num("choTen", "%.0f" % (1 / np.linalg.inv(turn(layup(e, (0,)), 10))[0, 0]))
    soft = dict(e); soft.update(E2=1.2 * e["E2"], E3=1.2 * e["E3"], G12=1.2 * e["G12"], G13=1.2 * e["G13"], G23=1.2 * e["G23"])
    y, r = plane(layup(soft, (0, 90))), plane(layup(soft, (0, 45, 90, -45))); num("choErrCrossE", "%.1f" % (100 * (y[0] / x[0] - 1))); num("choErrCrossG", "%.0f" % (100 * (y[2] / x[2] - 1))); num("choErrQuasi", "%.1f" % (100 * (r[0] / q[0] - 1)))


def listings():
    tex = BOOK / "chapters" / "ch17.tex"
    if not tex.exists():
        return
    space = {}
    for label, body in re.findall(r"\\begin\{lstlisting\}\[caption=.*?label=\{lst:ho-(\w+)\}\]\n(.*?)\\end\{lstlisting\}", tex.read_text(), re.S):
        out, t = io.StringIO(), time.time()
        with contextlib.redirect_stdout(out):
            exec(compile(body, label, "exec"), space)
        (TAB / ("ch17_lst_%s.txt" % label)).write_text(out.getvalue())
        print(label, "%.1f s" % (time.time() - t), out.getvalue())


def main():
    CACHE.mkdir(exist_ok=True)
    only = sys.argv[1:]
    for part in (part_scales, part_model, part_bar, part_bounds, part_conditions, part_verify, part_plies, part_random, part_laminate, listings):
        if not only or part.__name__ in only:
            part(); print(part.__name__, flush=True)
    if not only:
        (TAB / "numbers_ch17.tex").write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items()))
        print("wrote", len(NUM), "macros")
    return NUM


if __name__ == "__main__":
    main()
