# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch21_assets.py -- figures, tables and number macros of the chapter on reduced-order models for cracking and damage.

The delamination runs come from rom_engine/examples/delamination_rom (run_example.py there; about 40 minutes the first time, then cached).  Writes
    figures/ch21_*.pdf, tables/ch21_*.tex, tables/ch21_lst_*.txt, tables/numbers_ch21.tex, cache/ch21_*
Run from the repository root (one thread, as for the stored times):
    OMP_NUM_THREADS=1 PYTHONPATH=fea_engine/src:rom_engine/src python packages_book/book_v4/scripts/ch21_assets.py
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import contextlib
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BOOK = Path(__file__).resolve().parents[1]
ROOT = BOOK.parents[1]
sys.path[:0] = [str(BOOK / "scripts"), str(ROOT / "rom_engine/examples/delamination_rom")]

import palette as pal                                                           # drawings; plots keep the colours of ch17_assets
import run_example as ex
from condensed_delamination import CondensedDelamination
from ch17_assets import BLUE, CACHE, FIG, GOLD, GREY, RED, TAB, sci               # also sets the figure style
from fea_engine import Material, UnitCell, fibre_cell_mesh, orthotropic_solid
from rom_engine import ROHPhaseFieldCell, split_matrix_partitions

NUM = {}
KIND = ("broken, open", "broken, closed", "window", "intact")
TONE = ("#c9ced8", pal.PLATE, pal.PINK, pal.UPPER)


def num(k, v):
    NUM[k] = str(v)


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", dpi=250)
    plt.close(fig)


def table(name, cols, head, rows):
    (TAB / name).write_text("\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n" % (cols, head, " \\\\\n".join(" & ".join(r) for r in rows)))


def count(n):
    return "{:,}".format(int(n)).replace(",", "\\,")


# ---------------------------------------------------------------- sketches
def part_idea():
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.5), layout="constrained")
    x = np.linspace(0, 10, 200); lift = lambda a: 0.55 * np.clip((a - x) / 6, 0, None) ** 2
    for a, tip, title in ((ax[0], 6.0, "What a growing crack changes"), (ax[1], 6.0, "What a trained basis knows")):
        u = lift(tip); a.fill_between(x, 1.05 + u, 2.05 + u, color=pal.UPPER, ec=pal.INK, lw=0.8); a.fill_between(x, -0.05 - u, 0.95 - u, color=pal.LOWER, ec=pal.INK, lw=0.8)
        a.set(title=title, xlim=(-1.2, 10.4), ylim=(-1.9, 4.1)); a.axis("off")
    a = ax[0]
    for s in np.arange(6.1, 10, 0.45):
        a.plot([s, s], [0.95, 1.05], color=pal.INK, lw=2)
    a.add_patch(plt.Rectangle((5.3, 0.35), 1.6, 1.3, fc="none", ec=pal.FRAME, lw=2.6)); a.text(6.1, 3.45, "front: moves, nonlinear", color=pal.FRAME, ha="center", fontsize=12); a.annotate("", (6.1, 1.7), (6.1, 3.25), arrowprops=dict(arrowstyle="-|>", color=pal.FRAME, lw=1.8))
    a.text(3.0, 1.57, "arm: elastic", fontsize=12, ha="center", rotation=-8); a.text(3.0, 0.2, "always the same", fontsize=12, ha="center", rotation=8); a.text(8.6, 0.42, "ahead: springs", fontsize=12, ha="center")
    a = ax[1]; a.axvspan(4.2, 6.0, ymin=0.34, ymax=0.53, color=pal.RESIN_C, zorder=3, ec=pal.INK, hatch="///", lw=0.6); a.plot([4.2, 4.2], [-0.9, 3.1], "--", color=pal.INK, lw=1.4); a.text(4.2, 3.35, "end of the training", ha="center", fontsize=12)
    a.annotate("no mode opens here", (5.1, 0.75), (7.4, -1.35), fontsize=12, ha="center", color=pal.RED, arrowprops=dict(arrowstyle="-|>", color=pal.RED, lw=1.8), zorder=5)
    for a in ax:
        for y, s in ((2.75, 1), (-0.75, -1)):
            a.annotate("", (-0.35, y + 1.0 * s), (-0.35, y), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=2.4, mutation_scale=18))
    save(fig, "ch21_idea.pdf")


def part_needs():
    """Three tasks that repeat the same damage computation many times."""
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.3), layout="constrained"); a = ax[0]
    a.add_patch(plt.Rectangle((0, 0), 10, 6.4, fc=pal.UPPER, ec=pal.INK))
    for y in (1.3, 3.2, 5.1):
        a.add_patch(plt.Rectangle((0, y - 0.22), 10, 0.44, fc=pal.LOWER, ec=pal.INK, lw=0.7))
    for x, y, r in ((1.6, 2.25, 0.5), (4.3, 4.15, 0.75), (7.4, 2.25, 0.62), (8.7, 5.75, 0.38), (3.0, 0.55, 0.36)):
        a.add_patch(plt.Circle((x, y), r, fc=pal.RED, ec="w", lw=1.5))
    a.set(xlim=(-0.3, 10.3), ylim=(-0.3, 6.8), title="(a) places and sizes", aspect="equal"); a = ax[1]; x = np.linspace(-3, 3, 200)
    a.fill_between(x, 3.0 * np.exp(-x ** 2 / 1.2), color=pal.PLIES[90], ec=pal.INK)
    for s, c in zip(np.linspace(-1.8, 1.8, 7), pal.SIZES + [pal.PINK, pal.UPPER]):
        a.plot([s, s], [0, 3.0 * np.exp(-s ** 2 / 1.2)], color=pal.INK, lw=1); a.add_patch(plt.Rectangle((s - 0.22, -1.15), 0.44, 0.75, fc=c, ec=pal.INK))
    a.text(0, -1.75, "one run for each toughness", ha="center", fontsize=12); a.set(xlim=(-3.1, 3.1), ylim=(-2.0, 3.3), title="(b) scatter of the material"); a = ax[2]
    a.add_patch(plt.Rectangle((0, 0), 4.6, 4.6, fc=pal.PLATE, ec=pal.INK)); [a.plot([q, q], [0, 4.6], color=pal.INK, lw=0.7) for q in (1.15, 2.3, 3.45)]; [a.plot([0, 4.6], [q, q], color=pal.INK, lw=0.7) for q in (1.15, 2.3, 3.45)]
    a.plot(*np.meshgrid(np.arange(4) * 1.15 + 0.575, np.arange(4) * 1.15 + 0.575), "o", ms=5, color=pal.INK); a.add_patch(plt.Rectangle((6.2, 0.5), 3.6, 3.6, fc=pal.RESIN_C, ec=pal.FRAME, lw=2.4)); a.add_patch(plt.Circle((8.0, 2.3), 1.4, fc=pal.FIBRE_C, ec=pal.INK)); a.plot([6.3, 6.5, 6.35, 6.6], [0.55, 1.6, 2.9, 4.05], color=pal.CRACK, lw=3.5)
    for y in (0.5, 4.1):
        a.plot([4.025, 6.2], [4.025, y], color=pal.FRAME, lw=1.4)
    a.set(xlim=(-0.3, 10.1), ylim=(-0.8, 5.2), title="(c) a unit cell at every point", aspect="equal"); [q.axis("off") for q in ax]; save(fig, "ch21_needs.pdf")


def part_pairs():
    """Unit pair of forces and separation; columns of the compliance along the middle of the beam."""
    f, fixed, moved, shape, _ = ex.beam(); c = CondensedDelamination(f, fixed, moved, shape); num("crdOff", "%.0f" % ex.condensed("beam", 2.0)["offline"])
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.8), layout="constrained", width_ratios=[1.05, 1]); a = ax[0]
    x = np.linspace(0, 10, 200); u = 0.0105 * x * (10 - x) ** 2
    a.fill_between(x, 1.3 + u, 2.2 + u, color=pal.UPPER, ec=pal.INK, lw=0.8); a.fill_between(x, -0.2 - u, 0.7 - u, color=pal.LOWER, ec=pal.INK, lw=0.8); a.add_patch(plt.Rectangle((10, -1.4), 0.5, 4.8, fc=pal.STEEL, ec=pal.INK))
    g = lambda s: 0.0105 * s * (10 - s) ** 2; a.add_patch(plt.Circle((0.25, 1.75), 0.22, fc=pal.STEEL, ec=pal.INK, zorder=6)); a.add_patch(plt.Circle((0.25, 0.25), 0.22, fc=pal.STEEL, ec=pal.INK, zorder=6)); a.text(0.0, -1.0, "held", fontsize=12, ha="center"); a.text(10.25, -1.95, "clamp", fontsize=12, ha="center")
    for y0, y1 in ((1.3 + g(3.0) - 0.05, 1.3 + g(3.0) + 1.75), (0.7 - g(3.0) + 0.05, 0.7 - g(3.0) - 1.75)):
        a.annotate("", (3.0, y1), (3.0, y0), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=2.6, mutation_scale=18), zorder=5)
    a.text(3.0, 5.35, "unit forces at pair $j$", fontsize=13, color=pal.LOAD, ha="center"); a.annotate("", (6.0, 1.3 + g(6.0)), (6.0, 0.7 - g(6.0)), arrowprops=dict(arrowstyle="<->", color=pal.RED, lw=1.8)); a.text(6.2, 1.0, "separation $F_{ij}$", fontsize=13, color=pal.RED, va="center"); a.set(xlim=(-0.6, 11), ylim=(-3.6, 6.0), title="Two free arms, one pair of forces"); a.axis("off")
    mid = np.flatnonzero(c.xy[:, 1] < 1e-9); mid = mid[np.argsort(c.xy[mid, 0])]; X = c.xy[mid, 0]
    for t, col in ((10, GREY), (27, BLUE), (35, RED)):
        j = mid[np.argmin(abs(X - t))]; ax[1].plot(X, 1e3 * c.F[3 * mid, 3 * j], color=col, label="$j$ at %.0f mm" % c.xy[j, 0])
    ax[1].set(xlabel="position $i$ along the beam (mm)", ylabel=r"$F_{ij}$, opening ($\mu$m/N)", title="Three columns of $F$"); ax[1].legend(); save(fig, "ch21_pairs.pdf")
    s = np.linalg.eigvalsh(c.F); num("crdNull", int((s < 1e-12 * s[-1]).sum())); num("crdNullLow", sci(-s[0] / s[-1])); num("crdFmb", "%.0f" % (c.F.nbytes / 1e6)); num("crdMemBig", "%.0f" % (8 * 1e5 ** 2 / 1e9))


# ---------------------------------------------------------------- the peeled string
def part_string():
    n = 4000; x = (np.arange(n) + 0.5) / n; m = 800; A = (np.arange(m) + 0.5) / m
    open_, state = np.clip(A[None] - x[:, None], 0, None), (x[:, None] < A[None]).astype(float); s1, s2 = (np.linalg.svd(M / np.sqrt(n * m), compute_uv=False) for M in (open_, state))
    U = np.linalg.svd(open_[::10], full_matrices=False)[0]; r = np.arange(1, 101); left = lambda s: np.array([np.sqrt((s[k:] ** 2).sum() / (s ** 2).sum()) for k in r])
    beta = np.array([1.875104069, 4.694091133, 7.854757438, 10.99554073]); num("crdBeam", sci(np.abs(s1[:4] * beta ** 2 - 1).max())); num("crdVolt", sci(np.abs(s2[:4] * (2 * np.arange(1, 5) - 1) * np.pi / 2 - 1).max()))
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.7), layout="constrained")
    for a, col in ((0.3, GREY), (0.5, BLUE), (0.7, GOLD), (0.9, RED)):
        ax[0].plot(x, np.clip(a - x, 0, None), color=col, label="$a=%.1f$" % a)
    ax[0].set(title="Peeled string", xlabel="$x$", ylabel="opening / slope"); ax[0].legend()
    for k, col in zip(range(3), (BLUE, RED, GOLD)):
        q = U[:, k] / U[0, k]; ax[1].plot(x[::10], q, color=col, label="mode %d" % (k + 1))
    ax[1].set(title="Best modes for the opening", xlabel="$x$"); ax[1].legend()
    e1, e2 = left(s1), left(s2); ax[2].loglog(r, 100 * e2, color=RED, label="broken or not"); ax[2].loglog(r, 100 * e1, color=BLUE, label="opening"); ax[2].loglog(r, 45 * r ** -0.5, ":", color=GREY); ax[2].loglog(r, 20.3 * r ** -1.5, ":", color=GREY); ax[2].set(title="Error with $r$ modes", xlabel="$r$", ylabel="rms error (%)"); ax[2].legend(loc="lower left"); save(fig, "ch21_string.pdf")
    num("crdStrOpen", "%.1f" % (100 * e1[9])); num("crdStrState", "%.0f" % (100 * e2[9])); num("crdStrStateH", "%.1f" % (100 * e2[99]))
    half = A <= 0.5; Q = np.linalg.svd(open_[:, half], full_matrices=False)[0][:, :60]; y = open_[:, -1]; num("crdStrPast", "%.0f" % (100 * np.linalg.norm(y - Q @ (Q.T @ y)) / np.linalg.norm(y))); num("crdStrOut", "%.0f" % np.abs(Q[x > 0.5]).max())


# ---------------------------------------------------------------- the delaminations
def snapshot(problem, v):
    """State of the condensed model at the load ``v``: displacements, groups of the node pairs."""
    f_ = CACHE / ("ch21_%s_%g.npz" % (problem, v))
    if not f_.exists():
        build, values = ex.PROBLEMS[problem]; f, fixed, moved, shape, _ = build(); c = CondensedDelamination(f, fixed, moved, shape)
        for q in values[values <= v + 1e-9]:
            c.step(q)
        gone, window, closed = c._choose(); kind = np.where(gone, np.where(closed, 1, 0), np.where(window, 2, 3))
        np.savez(f_, u=c.displacement(), x=f.nodes, el=f.solid.elems, pair=np.unique(np.stack([f.minus.ravel(), f.plus.ravel()], 1), axis=0), kind=kind, xy=c.xy, minus=f.minus)
    return dict(np.load(f_))


def part_model():
    full = ex.full("beam", True, size=0.5, layers=2)["rows"]; c = ex.condensed("beam", 2.0); r = np.array(c["rows"]); g = snapshot("beam", 2.6)
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.0), layout="constrained")
    ax[0].plot(full[:, 0], full[:, 1], "o", mfc="none", color="k", ms=5, label="full model"); ax[0].plot(r[:, 0], r[:, 1], color=BLUE, label="reduced arms"); ax[0].set(xlabel="opening (mm)", ylabel="load (N)", title="Beam, 20 mm wide", ylim=(0, 62)); ax[0].legend(loc="lower right")
    for k in (0, 2, 3):
        q = g["xy"][g["kind"] == k]; ax[1].plot(q[:, 0], q[:, 1], "s", ms=3.6, color=TONE[k], label="%s (%d)" % (KIND[k], len(q)))
    ax[1].set(xlabel="along the beam (mm)", ylabel="across, from the middle (mm)", title="Node pairs at 2.6 mm", ylim=(-0.5, 15)); ax[1].legend(loc="upper left", markerscale=1.8); save(fig, "ch21_model.pdf")
    e = np.abs(r[:, 1] / full[:, 1] - 1); num("crdFree", count(c["unknowns"])); num("crdM", count(c["interface"])); num("crdMpairs", c["interface"] // 3); num("crdWin", c["largest"]); num("crdFull", "%.0f" % full[:, 3].sum()); num("crdRun", "%.0f" % c["online"]); num("crdSum", "%.0f" % (c["offline"] + c["online"])); num("crdFast", "%.0f" % (full[:, 3].sum() / (c["offline"] + c["online"])))
    num("crdMed", sci(np.median(e))); num("crdMax", "%.1f" % (100 * e.max())); num("crdEnd", sci(e[-1])); num("crdPmax", "%.1f" % r[:, 1].max()); num("crdWinPairs", int((g["kind"] == 2).sum()))


def part_pod():
    ref = ex.full("beam", True, size=0.5, layers=2)["rows"]; other = ex.full("beam", size=0.5, layers=2, G=0.4)["rows"]
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.8), layout="constrained")
    half = ex.pod(20, "half"); cut = ref[half["training"] - 1, 0]; ax[0].plot(ref[:, 0], ref[:, 1], "o", mfc="none", color="k", ms=4.5, label="full model")
    for t, col, lab in (("all", GOLD, "trained on all"), ("half", RED, "trained on half")):
        r = np.array(ex.pod(20, t)["rows"]); ax[0].plot(r[:, 0], r[:, 1], color=col, label=lab)
    ax[0].axvline(cut, color=GREY, ls=":"); ax[0].set(xlabel="opening (mm)", ylabel="load (N)", title="20 modes", ylim=(0, 100)); ax[0].legend(loc="upper left")
    s = np.array(ex.pod(40, "all")["singular"]); h = np.array(ex.pod(40, "half")["singular"]); ax[1].semilogy(np.arange(1, 41), s[:40] / s[0], color=GOLD, label="all"); ax[1].semilogy(np.arange(1, 27), h[:26] / h[0], color=RED, label="half"); ax[1].set(xlabel="mode", ylabel="singular value / first", title="What the training shows"); ax[1].legend()
    rows = []
    for lab, t, G, rf, ms, col in (("the training run itself", "all", 0.28, ref, (5, 10, 20, 40), GOLD), ("another toughness", "all", 0.4, other, (10, 20, 40), BLUE), ("trained on half of the growth", "half", 0.28, ref, (5, 10, 20, 40), RED)):
        e = [ex.error(ex.pod(m, t, G)["rows"], rf)[0] for m in ms]; ax[2].semilogy(ms, e, "o-", color=col, label=lab.replace("the training run itself", "training run").replace("trained on half of the growth", "beyond training")); rows.append([lab] + ["--"] * (4 - len(e)) + [("%.1f" % v if v < 10 else "%.0f" % v) for v in e])
        num("crdPod" + {"t": "Self", "a": "Other"}[lab[0]] if t == "all" else "crdPodPast", "%.1f" % e[-2] if t == "all" else "%.0f" % e[-1])
    ax[2].set(xlabel="modes", ylabel="largest error (%)", title="Error of the load", ylim=(0.1, 9000)); ax[2].legend(loc="upper right", fontsize=9.5); save(fig, "ch21_pod.pdf")
    table("ch21_pod.tex", "@{}lrrrr@{}", r"Used for & 5 modes & 10 & 20 & 40", rows); num("crdPodSteps", half["training"]); num("crdPodTime", "%.0f" % (ex.pod(20, "all")["online"] + ex.pod(20, "all")["offline"])); num("crdPodHalfModes", ex.pod(40, "half")["modes"]); num("crdPodCut", "%.1f" % cut)
    r = np.array(half["rows"]); num("crdPodBefore", "%.2f" % (100 * np.abs(r[:half["training"], 1] / ref[:half["training"], 1] - 1).max())); num("crdSingFive", sci(s[4] / s[0])); num("crdSingTen", sci(s[9] / s[0]))
    rows = []
    for e in (1, 2, 4):
        q = ex.adaptive(e); m = ex.error(q["rows"], ref); top = 100 * (max(float(v[1]) for v in q["rows"]) / ref[:, 1].max() - 1); num("crdAdPeak" + {1: "A", 2: "B", 4: "D"}[e], "%.0f" % top); num("crdAdWorst" + {1: "A", 2: "B", 4: "D"}[e], "%.0f" % m[0]); rows.append(["%d" % e, "%d of 45" % sum(v[3] for v in q["rows"]), "%.0f" % (q["full"] + q["reduced"] + q["build"]), "%.0f" % m[0], "%.0f" % top, "%.1f" % m[1], "%.2g" % m[2]])
    table("ch21_adaptive.tex", "@{}rrrrrrr@{}", r"\shortstack[r]{reduced steps\\between full ones} & full steps & time (s) & \shortstack[r]{largest\\error (\%)} & \shortstack[r]{error of the\\largest load (\%)} & \shortstack[r]{median\\error (\%)} & \shortstack[r]{error at\\the end (\%)}", rows)


CASES = (("beam, 0.75 mm", "beam", dict(size=0.75, layers=2)), ("beam, 0.5 mm", "beam", dict(size=0.5, layers=2)), ("beam, 0.5 mm, 4 layers", "beam", dict(size=0.5, layers=4)), ("beam, 0.375 mm", "beam", dict(size=0.375, layers=2)), ("plate, 1 mm", "plate", {}))


def part_check():
    rows, fig = [], plt.figure(figsize=(9.8, 3.9), layout="constrained"); ax = fig.subplots(1, 2); base = dict(size=0.5, layers=2)
    for i, (lab, p, kw) in enumerate(CASES):
        c, f = ex.condensed(p, 2.0, **({} if kw == base else kw)), ex.full(p, **kw); T = f["rows"][:, 3].sum(); S = c["offline"] + c["online"]; m = ex.error(c["rows"], f["rows"]); assert (np.array(c["broken"]) == f["broken"]).all()
        rows.append([lab, count(c["unknowns"]), count(c["interface"]), "%d" % c["largest"], "%d" % f["rows"][-1, 4], "%.0f" % T, "%.0f" % c["offline"], "%.0f" % c["online"], "%.0f" % (T / S), sci(m[1] / 100), ("%.1f\\,\\%%" % m[0]) if m[0] > 0.1 else sci(m[0] / 100)])
        ax[1].bar(i - 0.2, T, 0.38, color=GREY, label="full model" if i == 0 else None); ax[1].bar(i + 0.2, S, 0.38, color=BLUE, label="reduced arms, all included" if i == 0 else None); ax[1].text(i + 0.2, S * 1.12, "%.0f×" % (T / S), ha="center", fontsize=11)
        num("crdFast" + "ABCDE"[i], "%.0f" % (T / S)); num("crdFull" + "ABCDE"[i], "%.0f" % T)
        if i in (0, 3, 4):
            r, q = np.array(c["rows"]), f["rows"]; ax[0].semilogy(q[:, 0] / q[-1, 0], 100 * np.maximum(np.abs(r[:, 1] / q[:, 1] - 1), 1e-12), color=(RED, None, None, BLUE, GOLD)[i], label=lab)
    ax[0].set(xlabel="load / last load", ylabel="difference of the load (%)", title="Reduced arms against the full model", ylim=(1e-10, 1e3)); ax[0].legend(loc="upper left", ncols=1); ax[1].set_xticks(range(5), ["beam\n0.75", "beam\n0.5", "4 layers", "beam\n0.375", "plate"]); ax[1].set(yscale="log", ylabel="seconds, one thread", title="Time", ylim=(1, 4000)); ax[1].legend(loc="upper right"); save(fig, "ch21_check.pdf")
    table("ch21_check.tex", "@{}lrrrrrrrrrr@{}", r"Problem & \shortstack[r]{all\\unknowns} & \shortstack[r]{inter-\\face} & window & jumps & \shortstack[r]{full\\(s)} & \shortstack[r]{prepare\\(s)} & \shortstack[r]{run\\(s)} & \shortstack[r]{times\\faster} & \shortstack[r]{median\\difference} & largest", rows)
    a, b = ex.condensed("beam", None), ex.condensed("beam", 4.0); num("crdAll", "%.0f" % (a["online"] + a["offline"])); num("crdAllWin", count(a["largest"])); x, y, z = (np.array(q["rows"])[:, 1] for q in (a, b, ex.condensed("beam", 2.0))); num("crdAmong", "%.1f" % (100 * max(np.abs(x / z - 1).max(), np.abs(y / z - 1).max())))
    big = ex.condensed("beam", 2.0, size=0.3, layers=2); num("crdBigM", count(big["interface"])); num("crdBigOff", "%.0f" % big["offline"]); num("crdPlateM", count(ex.condensed("plate", 2.0)["interface"])); num("crdPlateRep", ex.condensed("plate", 2.0)["repeats"]); num("crdBeamRep", ex.condensed("beam", 2.0)["repeats"]); num("crdPlateSum", "%.0f" % (ex.condensed("plate", 2.0)["offline"] + ex.condensed("plate", 2.0)["online"]))


def part_study():
    s = ex.study(); r = np.array(s["rows"]); fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.8), layout="constrained")
    for t, col in zip(np.unique(r[:, 1]), (GREY, GOLD, BLUE, RED)):
        z = r[r[:, 1] == t]; ax[0].plot(z[:, 0], z[:, 2], "o-", color=col, label="%.0f MPa" % t); ax[1].plot(z[:, 0], z[:, 2] / z[:, 0] ** 0.5, "o-", color=col)
    ax[0].set(xlabel="toughness (N/mm)", ylabel="largest load (N)", title="24 interfaces, arms reduced once"); ax[0].legend(title="strength"); ax[1].set(xlabel="toughness (N/mm)", ylabel=r"largest load / $\sqrt{G_c}$", title="Departure from the square root"); save(fig, "ch21_study.pdf")
    num("crdStudy", "%.0f" % r[:, 4].sum()); num("crdStudyOff", "%.0f" % s["offline"]); num("crdStudyOne", "%.0f" % r[:, 4].mean()); num("crdStudyFull", "%.1f" % (24 * 0.5 * (ex.full("beam", True, size=0.5, layers=2)["rows"][:, 3].sum() + ex.full("beam", size=0.5, layers=2, G=0.4)["rows"][:, 3].sum()) / 3600))
    z = r[r[:, 1] == 30]; q = z[:, 2] / np.sqrt(z[:, 0]); num("crdStudyDrop", "%.0f" % (100 * (1 - q[-1] / q[0]))); num("crdStudyCheck", "%.4f" % (100 * abs(z[z[:, 0] == 0.4][0, 2] / ex.full("beam", size=0.5, layers=2, G=0.4)["rows"][:, 1].max() - 1)))


# ---------------------------------------------------------------- damage in the volume of a unit cell
STRAIN = np.linspace(0, 0.04, 41)


def cell_problem():
    epoxy, carbon = Material(3.5, 0.35), orthotropic_solid(230, 15, 15, 15, 15, 5.7, 0.2, 0.2, 0.3, axis="z")
    mesh, phase = fibre_cell_mesh(0.5, "square", h=0.28, quadratic=False); cell = UnitCell(mesh, [epoxy, carbon], phase); cell.solve(); return mesh, phase, cell


def partition(mesh, phase, n):
    if n < (phase == 0).sum():
        return split_matrix_partitions(mesh, phase, n_matrix=n)
    p = np.full(len(phase), n); p[phase == 0] = np.arange(n); return p


def cells():
    f = CACHE / "ch21_cell.json"
    if not f.exists():
        mesh, phase, cell = cell_problem(); ne = int((phase == 0).sum()); out = {}
        for n in (1, 2, 4, 8, 16, 32, 64, ne):
            t = time.perf_counter(); p = ROHPhaseFieldCell.from_cell(cell, Gc=1e-4, ell=0.05, partition=partition(mesh, phase, n), model="AT1"); prep = time.perf_counter() - t; s, d = [], []; t = time.perf_counter()
            try:
                for e in STRAIN:
                    v = np.full(6, np.nan); v[0] = e; v[3:] = 0; p.step(v, stress=np.zeros(6)); s.append(float(p.stress[0])); d.append(p.element_damage().tolist())
            except RuntimeError:
                pass
            out[n] = dict(s=s, d=d, prepare=prep, run=time.perf_counter() - t)
        f.write_text(json.dumps(out))
    return {int(k): v for k, v in json.loads(f.read_text()).items()}


def part_cell():
    r = cells(); mesh, phase, _ = cell_problem(); ne = max(r); peak = 1e3 * max(r[ne]["s"]); fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.9), layout="constrained"); rng = np.random.default_rng(3)
    for a, n in ((ax[0], 8),):
        p = partition(mesh, phase, n); tones = [pal.UPPER, pal.LOWER, pal.PINK, pal.PLIES[-45], pal.LEVER, pal.PLATE, "#ff8a1f", "#9ad7f5"]; col = [tones[i] if i < n else pal.FIBRE_C for i in p]
        for e, c in zip(mesh.elements[:, :3], col):
            a.fill(*mesh.nodes[e].T, color=c, ec=pal.INK, lw=0.3)
        a.set(aspect="equal", title="Eight patches of epoxy"); a.axis("off")
    for n, col, ls in ((1, GREY, "-"), (4, GOLD, "-"), (8, RED, "-"), (16, BLUE, "-"), (ne, "k", ":")):
        s = 1e3 * np.array(r[n]["s"]); ax[1].plot(100 * STRAIN[:len(s)], s, ls, color=col, lw=2.4 if n == ne else 1.8, label="%d" % n if n < ne else "every element (%d)" % n)
    ax[1].set(xlabel="strain across the fibres (%)", ylabel="stress (MPa)", title="Pulled across the fibres", ylim=(-4, 190)); ax[1].legend(title="patches", fontsize=9.5, loc="upper left")
    i = int(np.argmax(r[ne]["s"])) + 2; im = ax[2].tripcolor(*mesh.nodes.T, mesh.elements[:, :3], facecolors=np.array(r[ne]["d"][i]), cmap="magma_r", vmin=0, vmax=1); ax[2].set(aspect="equal", title="Damage, every element"); ax[2].axis("off"); plt.colorbar(im, ax=ax[2], shrink=0.75); save(fig, "ch21_cell.pdf")
    rows = []
    for n in sorted(r):
        s = 1e3 * np.array(r[n]["s"]); done = len(s) == len(STRAIN); rows.append(["%d" % n if n < ne else "%d (every element)" % n, "%d" % (6 * (n + 1)), "%.0f" % s.max(), "$%+.1f$" % (100 * (s.max() / peak - 1)) if n < ne else "", ("%.0f" % s[-1]) if done else "stopped at %.1f\\,\\%%" % (100 * STRAIN[len(s) - 1]), "%.1f" % r[n]["run"] if done else ""])
    table("ch21_cell.tex", "@{}lrrrrr@{}", r"Patches of epoxy & unknowns & \shortstack[r]{largest\\stress (MPa)} & \shortstack[r]{difference\\(\%)} & \shortstack[r]{stress at $4\,\%$\\strain (MPa)} & time (s)", rows)
    num("crdCellEl", ne); num("crdCellPeak", "%.0f" % peak); num("crdCellOne", "%.0f" % (1e3 * max(r[1]["s"]))); num("crdCellFour", "%.0f" % (1e3 * max(r[4]["s"]))); num("crdCellRatio", "%.1f" % (1e3 * max(r[1]["s"]) / peak)); num("crdCellEight", "%.0f" % (100 * (1e3 * max(r[8]["s"]) / peak - 1))); num("crdCellSixteen", "%.1f" % (100 * (1e3 * max(r[16]["s"]) / peak - 1))); num("crdCellTime", "%.0f" % r[ne]["run"]); num("crdCellTimeS", "%.0f" % r[16]["run"]); num("crdCellFast", "%.0f" % (r[ne]["run"] / r[16]["run"]))


def listings():
    tex = BOOK / "chapters" / "ch21.tex"
    if not tex.exists():
        return
    space = {}
    for label, body in re.findall(r"\\begin\{lstlisting\}\[caption=.*?label=\{lst:cd-(\w+)\}\]\n(.*?)\\end\{lstlisting\}", tex.read_text(), re.S):
        out, t = io.StringIO(), time.time()
        with contextlib.redirect_stdout(out):
            exec(compile(body, label, "exec"), space)
        (TAB / ("ch21_lst_%s.txt" % label)).write_text(out.getvalue()); print(label, "%.1f s" % (time.time() - t), out.getvalue())


def main():
    CACHE.mkdir(exist_ok=True); only = sys.argv[1:]
    for part in (part_needs, part_idea, part_pairs, part_string, part_model, part_pod, part_check, part_study, part_cell, listings):
        if not only or part.__name__ in only:
            t = time.time(); part(); print(part.__name__, "%.0f s" % (time.time() - t), flush=True)
    if not only:
        (TAB / "numbers_ch21.tex").write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items())); print("wrote", len(NUM), "macros")
    return NUM


if __name__ == "__main__":
    main()
