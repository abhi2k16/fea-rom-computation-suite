# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch22_assets.py -- figures, tables and number macros of the chapter on comparison with experiments.

Long computations come from the caches of fea_engine/examples/delamination_validation and epoxy_validation (hours to compute again; see
the scripts there).  The raw curves of Bru et al. (CC BY 4.0) must be in delamination_validation/data.  Writes
    figures/ch22_*.pdf, tables/ch22_*.tex, tables/ch22_lst_*.txt, tables/numbers_ch22.tex
Run from the repository root (a few minutes):
    PYTHONPATH=fea_engine/src python packages_book/book_v4/scripts/ch22_assets.py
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
DEL, EPO = ROOT / "fea_engine/examples/delamination_validation", ROOT / "fea_engine/examples/epoxy_validation"
sys.path[:0] = [str(BOOK / "scripts"), str(EPO), str(DEL)]                     # both hold a run_validation.py; the one for epoxies is needed

from fea_engine import CohesiveLaw3D, DelaminationFE3D, ViscoplasticCell, fibre_cell_mesh, orthotropic_solid, split_interface
from fea_engine import Material, UnitCell, engineering_constants
from fea_engine.mesh import Mesh, extrude_mesh, rectangle_mesh_from_partitions
from fea_engine.phase_field_specimens import RCurve, beam_onset
import palette as pal                                                           # drawings; plots keep the colours below
from ch17_assets import BLUE, CACHE, EDGE, FIG, GOLD, GREY, RED, RESIN, TAB
import materials as mt

NUM, ALL = {}, []                                                               # ALL: case, quantity, measured, spread, model, status
PEEK = dict(mt.AS4_PEEK, E11=mt.AS4_PEEK_E11_LAB)


def num(k, v):
    NUM[k] = str(v)


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", dpi=250)
    plt.close(fig)


def table(name, cols, head, rows):
    (TAB / name).write_text("\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n" % (cols, head, " \\\\\n".join(" & ".join(r) for r in rows)))


def stored(name, run):
    f = CACHE / ("ch22_%s.json" % name)
    if not f.exists():
        f.write_text(json.dumps(run()))
    return json.loads(f.read_text())


def pct(model, test):
    return ("$%+.1f$" % (100 * (model / test - 1))).replace("$-0.0$", "$0.0$").replace("$+0.0$", "$0.0$")


def lever(name):
    t = mt.AS4_PEEK_TESTS[name]
    return (mt.LEVER_WEIGHT, mt.lever_centre_of_gravity(t["c_test"])) if t["kind"] == "mmb" else None


def peek_run(name, variant):
    r, _, _ = json.loads((DEL / "cache" / ("%s_%d.json" % (name.replace(" ", "").replace("%", ""), variant))).read_text())
    return {k: np.array(v) for k, v in r.items()}


# ---------------------------------------------------------------- the cohesive interface of Chapter 10 on the same specimens
def cohesive(kind, he=0.2):
    """AS4/PEEK beam one brick wide, plane strain across the width: displacement and load for the full width."""
    M, a0, L, h, b = PEEK, mt.AS4_PEEK_TESTS[kind]["a0"], 102.0, PEEK["arm_thickness"], PEEK["width"]
    C = orthotropic_solid(M["E11"], M["E33"], M["E33"], M["G13"], M["G13"], M["E33"] / (2 * (1 + M["nu23"])), M["nu12"], M["nu13"], M["nu23"], axis="x")
    xs = np.r_[np.linspace(0, a0 - 4, int((a0 - 4) / 2) + 1)[:-1], np.arange(a0 - 4, a0 + 10 + 1e-9, he)]
    xs = np.unique(np.round(np.r_[xs, np.linspace(xs[-1], L, int((L - xs[-1]) / 2) + 2)[1:], L / 2], 9)); xs = xs[np.r_[True, np.diff(xs) > 1e-6]]
    f = rectangle_mesh_from_partitions(xs, [0.0, 1.0]); m = extrude_mesh(Mesh(f.nodes, f.elements, 2), 2 * h, 6)
    x, bricks, lo, hi = split_interface(m.nodes, m.elements, m.nodes[m.elements].mean(axis=1)[:, 2] > h)
    s = DelaminationFE3D(x, bricks, lo, hi, CohesiveLaw3D(K=1e6, t_n=M["sigma_c"], t_s=M["tau_c"], G_Ic=M["G_Ic"], G_IIc=M["G_IIc"], eta=2.284), C=C,
                         cracked=x[lo].mean(axis=1)[:, 0] < a0)
    at = lambda X, Z: np.flatnonzero((abs(x[:, 0] - X) < 1e-6) & (abs(x[:, 2] - Z) < 1e-6))
    side = 3 * np.arange(len(x)) + 1
    if kind == "DCB":
        far = np.flatnonzero(x[:, 0] > L - 1e-6); up, down = 3 * at(0, 2 * h) + 2, 3 * at(0, 0) + 2
        fixed, moved, sign = np.unique(np.r_[side, 3 * far, 3 * far + 2]), [up, down], [0.5, -0.5]; steps = np.r_[np.arange(0.5, 3, 0.5), np.arange(3, 7.01, 0.1)]
    else:
        fixed, moved, sign = np.unique(np.r_[side, 3 * at(0, 0) + 2, 3 * at(L, 0) + 2, 3 * at(L, 0)]), [3 * at(L / 2, 2 * h) + 2], [-1.0]; steps = np.arange(0.4, 4.61, 0.1)
    out = [[0.0, 0.0]]
    for v in steps:
        s.step(np.r_[tuple([fixed] + moved)], np.r_[tuple([np.zeros(len(fixed))] + [np.full(len(d), q * v) for d, q in zip(moved, sign)])])
        out.append([float(v), float(abs(s.reaction[moved[0]].sum()) * b)])
    return dict(curve=out, nodes=len(x))


# ---------------------------------------------------------------- figures
def part_ladder():
    fig, ax = plt.subplots(figsize=(9.6, 3.9), layout="constrained"); ax.axis("off"); ax.set(xlim=(0, 12), ylim=(0, 5.2))
    steps = [("fibre, resin, bond", "Case 3: four epoxies", 7.4), ("ply", "Case 4: T700/LY556", 5.8), ("bonded plies", "Cases 1 and 2: delamination", 4.2), ("joint, stiffener, panel", "Chapter 9: bolted joint", 3.1), ("whole structure", "not in this book", 2.1)]
    for i, (a, b, w) in enumerate(steps):
        ax.add_patch(plt.Rectangle((3.9 - w / 2, 0.15 + i), w, 0.88, fc=(pal.RESIN_C, pal.PLIES[90], pal.UPPER, pal.PLATE, pal.LEVER)[i], ec=pal.INK)); ax.text(3.9, 0.59 + i, a, ha="center", va="center", fontsize=12)
        ax.text(8.0, 0.59 + i, b, ha="left", va="center", fontsize=12, color=GREY if i == 4 else "k")
    ax.annotate("", (0.05, 5.0), (0.05, 0.2), arrowprops=dict(arrowstyle="-|>", color=pal.FRAME, lw=2.6)); ax.text(0.2, 4.55, "fewer tests,\nhigher cost", color=pal.FRAME, fontsize=11.5, va="center")
    save(fig, "ch22_ladder.pdf")


def part_model():
    r, c = peek_run("DCB", 1), np.array(stored("coh_dcb", lambda: cohesive("DCB"))["curve"]); num("cexCohNodes", "{:,}".format(stored("coh_dcb", dict)["nodes"]).replace(",", "\\,"))
    P, d = mt.AS4_PEEK_TESTS["DCB"]["Pmax"], PEEK; E, h, b, a0 = d["E11"], d["arm_thickness"], d["width"], 32.9
    from fea_engine.phase_field_specimens import crack_length_correction
    chi = crack_length_correction(E, d["E33"], d["G13"]); a = np.linspace(a0, a0 + 12, 60)
    load = lambda a: b * np.sqrt(d["G_Ic"] * E * h ** 3 / 12) / (a + chi * h); op = lambda a: load(a) * 8 * (a + chi * h) ** 3 / (b * E * h ** 3)
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.0), layout="constrained", width_ratios=[1.25, 1])
    ax[0].plot(r["delta"], r["P"], color=BLUE, lw=2, label="phase-field interface"); ax[0].plot(c[:, 0], c[:, 1], "--", color=RED, lw=1.6, label="cohesive interface"); ax[0].plot(np.r_[0, op(a)], np.r_[0, load(a)], ":", color=GREY, lw=2, label="beam theory")
    ax[0].axhline(P, color="k", lw=1.2); ax[0].text(0.15, P + 2.5, "largest load in the test", fontsize=11.5); ax[0].set(xlabel="opening (mm)", ylabel="load (N)", xlim=(0, 6.5), ylim=(0, 175), title="Double cantilever beam, AS4/PEEK"); ax[0].legend(loc="lower right")
    # error budget: assumed uncertainties of the input times exponent of the load
    items = [("toughness, 10 %", 0.5 * 10), ("bending modulus, 5 %", 0.5 * 5), ("thickness, 0.05 mm", 1.5 * 5 / h), ("crack length, 0.5 mm", 50 / (a0 + chi * h)), ("mesh and steps", 0.3)]
    tot = np.sqrt(sum(v * v for _, v in items)); miss = [("this model", abs(100 * (r["P"].max() / P - 1))), ]
    lab = [k for k, _ in items] + ["all together", "difference to the test"]; val = [v for _, v in items] + [tot, miss[0][1]]
    ax[1].barh(range(len(lab)), val, color=[RESIN] * 5 + [EDGE, BLUE], edgecolor=EDGE); ax[1].set_yticks(range(len(lab)), lab); ax[1].invert_yaxis(); ax[1].set(xlabel="effect on the load (%)", title="What the inputs allow")
    save(fig, "ch22_model.pdf")
    num("cexDcbPeak", "%.1f" % r["P"].max()); num("cexDcbCoh", "%.1f" % c[:, 1].max()); num("cexDcbTest", "%.1f" % P); num("cexDcbBeam", "%.1f" % load(a0)); num("cexDcbErr", "%.1f" % abs(100 * (r["P"].max() / P - 1))); num("cexDcbCohErr", "%.1f" % abs(100 * (c[:, 1].max() / P - 1)))
    num("cexChi", "%.1f" % (chi * h)); num("cexBudget", "%.0f" % tot); num("cexBudgetG", "%.1f" % items[0][1]); num("cexBudgetE", "%.1f" % items[1][1]); num("cexBudgetH", "%.1f" % items[2][1]); num("cexBudgetA", "%.1f" % items[3][1])
    num("cexModels", "%.0f" % (100 * abs(r["P"].max() / c[:, 1].max() - 1)))


def part_peek():
    enf = np.array(stored("coh_enf", lambda: cohesive("ENF"))["curve"]); dcb = np.array(stored("coh_dcb", lambda: cohesive("DCB"))["curve"])
    w = lever("ENF") or (mt.LEVER_WEIGHT, mt.lever_centre_of_gravity(0.0)); L = PEEK["half_span"]
    coh = {"DCB": dcb[:, 1].max(), "ENF": enf[:, 1].max() - w[0] * (w[1] + L) / L}                     # the weight of the lever loads the beam too
    rows, best, code, nasa, beam = [], [], [], [], []
    for n, t in mt.AS4_PEEK_TESTS.items():
        P = t["Pmax"]; a, d = peek_run(n, 1)["P"].max(), peek_run(n, 3)["P"].max(); k = "mmb" if n == "ENF" else t["kind"]; c = 0.0 if n == "ENF" else t.get("c_test")
        lw = (mt.LEVER_WEIGHT, mt.lever_centre_of_gravity(c)) if k == "mmb" else None
        q, mix = beam_onset(k, PEEK, t["a0"], c, 2.284, lever_weight=lw)
        best.append(a / P - 1); code.append(d / P - 1); nasa.append(t["nasa"] / P - 1); beam.append(q / P - 1)
        rows.append([{"DCB": "opening", "ENF": "sliding"}.get(n, "mixed, " + n[4:].replace("%", r"\,\%")), "%.0f" % (100 * mix), "%.1f" % P, pct(a, P), pct(coh[n], P) if n in coh else "", pct(q, P), pct(d, P), pct(t["nasa"], P)])
        ALL.append(("AS4/PEEK", n, P, None, a, "predicted"))
    avg = lambda v: 100 * np.mean(np.abs(v)); rows.append(["mean size", "", "", "%.1f" % avg(best), "", "%.1f" % avg(beam), "%.1f" % avg(code), "%.1f" % avg(nasa)])
    table("ch22_peek.tex", "@{}lrrrrrrr@{}", r"Test & sliding (\%) & load (N) & phase field & cohesive & beam & \shortstack[r]{phase field,\\report input} & \shortstack[r]{report\\(2002)}", rows)
    for k, v in (("Best", best), ("Code", code), ("Nasa", nasa), ("Beam", beam)):
        num("cexPeek" + k, "%.1f" % avg(v))
    num("cexEnfCoh", "%.1f" % abs(100 * (coh["ENF"] / 733.96 - 1))); num("cexLeverW", "%.0f" % (w[0] * (w[1] + L) / L))
    num("cexModelAgree", "%.1f" % (100 * np.mean([abs(peek_run(n, 3)["P"].max() / t["nasa"] - 1) for n, t in mt.AS4_PEEK_TESTS.items()])))
    tail = [abs(peek_run(n, 0)["P"].max() / t["Pmax"] - 1) for n, t in mt.AS4_PEEK_TESTS.items()]; num("cexPeekTail", "%.1f" % (100 * np.mean(tail)))
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained", width_ratios=[1, 1.15])
    a = ax[0]; a.axis("off"); a.set(xlim=(-0.6, 5.4), ylim=(-0.6, 3.3)); y = 1.0
    a.add_patch(plt.Rectangle((0, y), 4.4, 0.2, fc=pal.LOWER, ec=pal.INK)); a.add_patch(plt.Rectangle((0, y + 0.2), 4.4, 0.2, fc=pal.UPPER, ec=pal.INK)); a.plot([0, 1.7], [y + 0.2] * 2, color=pal.RED, lw=3)
    a.plot([0, 0], [2.05, y + 0.4], color=pal.LEVER, lw=3.5); a.plot([2.2, 2.2], [2.05, y + 0.4], color=pal.LEVER, lw=3.5); a.plot([0, 4.3], [2.05, 2.05], color=pal.LEVER, lw=7)
    for q in (0, 4.4):
        a.plot([q], [y - 0.12], "^", color=pal.STEEL, ms=12)
    a.annotate("", (3.6, 2.1), (3.6, 3.0), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=2.8)); a.text(3.72, 2.7, "$P$", color=pal.LOAD, fontsize=14); a.annotate("", (2.2, 0.35), (3.6, 0.35), arrowprops=dict(arrowstyle="<->")); a.text(2.9, 0.05, "$c$", fontsize=13, ha="center"); a.annotate("", (0, 0.35), (2.2, 0.35), arrowprops=dict(arrowstyle="<->")); a.text(1.1, 0.05, "$L$", fontsize=13, ha="center")
    a.text(0.85, 1.5, "crack", color=pal.RED, fontsize=11.5, ha="center"); a.text(1.0, 2.25, "rigid lever", fontsize=11.5, ha="center"); a.set_title("Mixed-mode bending test")
    x = np.arange(5); a = ax[1]
    for j, (v, lab, col) in enumerate(((best, "inputs of the laboratory", BLUE), (code, "inputs of the 2002 report", RESIN), (nasa, "computed in 2002", GOLD))):
        a.bar(x + 0.27 * (j - 1), 100 * np.array(v), 0.26, color=col, edgecolor=EDGE, lw=0.6, label=lab)
    a.axhline(0, color="k", lw=0.8); a.set_xticks(x, ["opening", "20%", "50%", "80%", "sliding"]); a.set(ylabel="error of the largest load (%)", title="Five tests", ylim=(-31, 8)); a.legend(loc="lower right"); save(fig, "ch22_peek.pdf")


def fabric(name, label):
    with np.load(DEL / "cache" / ("carbon_%s_%s_12.npz" % (name, label))) as f:
        return f["delta"], f["P"], f["front"]


def part_fabric():
    da, G = [], []
    for n, (a0, b) in mt.DCB_GEOMETRY.items():
        from fea_engine.phase_field_specimens import dcb_toughness
        d = mt.read_curve(n); da.append(d[:, 2] - a0); G.append(1e3 * dcb_toughness(d[:, 0], d[:, 1], d[:, 2], b)[0])
    rc = RCurve.fit(np.concatenate(da), np.concatenate(G)); num("cexRLow", "%.0f" % rc.G0); num("cexRHigh", "%.0f" % rc.G1); num("cexRLen", "%.1f" % rc.length)
    fig, ax = plt.subplots(2, 2, figsize=(9.6, 7.2), layout="constrained")
    a = ax[0, 0]
    for x, g, mk in zip(da, G, "os^"):
        a.plot(x, g, mk, ms=5, mfc="none", color=GREY)
    q = np.linspace(0, 36, 200); a.plot(q, rc(q), color=BLUE, lw=2, label="fitted curve"); a.axhline(149, color=RED, ls="--", label="value at the first crack"); a.set(xlabel="crack growth (mm)", ylabel="toughness (J/m$^2$)", title="Opening toughness, three specimens", ylim=(0, 400)); a.legend(loc="lower right")
    rows = []; models = (("constant_onset_toughness", "constant toughness", RED, "--"), ("rising_mode_I", "rising in opening", BLUE, "-"), ("rising_mode_I_and_II", "rising in both", GOLD, "-"))
    for a, (n, t), title in zip(ax.ravel()[1:], mt.CARBON_EPOXY_TESTS.items(), ("Opening", "Sliding", "Mixed")):
        meas = [mt.read_curve(f) for f in t["files"]]; top = np.array([m[:, 0].max() for m in meas])
        for i, m in enumerate(meas):
            a.plot(m[:, 1], m[:, 0], color="0.72", lw=1, label="tests" if i == 0 else None)
        out = [title.lower(), "%d" % len(meas), "$%.0f\\pm%.0f$" % (top.mean(), top.std(ddof=1))]
        for key, lab, col, ls in models:
            f = DEL / "cache" / ("carbon_%s_%s_12.npz" % (n, key))
            if not f.exists():
                out.append("fitted" if False else ""); continue
            d, P, _ = fabric(n, key); a.plot(d, P, ls, color=col, lw=2, label=lab); out.append(pct(P.max(), top.mean()))
            num("cexFab%s%s" % (n.capitalize(), {"c": "Const", "i": "RiseI"}.get(key[0], "") if key[0] == "c" else "RiseII" if key.endswith("II") else "RiseI"), "%.0f" % abs(100 * (P.max() / top.mean() - 1)))
            if (n, key) in (("DCB", models[0][0]), ("ENF", models[0][0]), ("MMB", models[0][0])):
                ALL.append(("HTS45/LY556", n, top.mean(), top.std(ddof=1), P.max(), "predicted"))
        a.set(xlabel="displacement (mm)", ylabel="load (N)", title=title); a.legend(loc="lower right" if n != "MMB" else "upper left"); rows.append(out)
        num("cexFab%sScat" % n.capitalize(), "%.0f" % (100 * top.std(ddof=1) / top.mean())); num("cexFab%sSe" % n.capitalize(), "%.0f" % (100 * top.std(ddof=1) / top.mean() / np.sqrt(len(top))))
    save(fig, "ch22_fabric.pdf")
    table("ch22_fabric.tex", "@{}lrrrrr@{}", r"Test & specimens & largest load (N) & constant & rising in opening & rising in both", rows)


def part_epoxy():
    import glassy_polymer_validation as gv, ly556_validation as ly, nasa_validation as na
    old = {"visco": ly.MODELS["linear viscoelastic"], "vp": ly.MODELS["viscoplastic"]}
    fig, ax = plt.subplots(2, 2, figsize=(9.6, 7.2), layout="constrained"); rows = []
    err = {}
    for rate, col in zip(ly.PULL, (BLUE, GOLD, RED)):
        e, s, y = gv.ly_pull(gv.material("LY556"), rate); ax[0, 0].plot(e, s, "o", ms=4.5, mfc="none", color=col); ax[0, 0].plot(e, y, color=col, label=r"%s%% per hour" % {120: "120", 1200: "1200", 12000: "12000"}[rate]); err[rate] = 100 * np.sqrt(np.mean((y / s - 1) ** 2))
    ax[0, 0].set(xlabel="strain (%)", ylabel="stress (MPa)", title="LY556: pulled at three speeds", ylim=(0, 95)); ax[0, 0].legend(loc="lower right"); num("cexLyFit", "%.0f" % max(err[1200], err[12000])); num("cexLyPull", "%.0f" % err[120])
    t, x = gv.ly_creep(gv.material("LY556", a_T=ly.SHIFT_50)); a = ax[0, 1]; a.fill_between(ly.CREEP[:, 0], ly.CREEP[:, 1], ly.CREEP[:, 2], color="0.82", label="range of the tests"); a.plot(t, x, color=BLUE, lw=2, label="stress-activated (fitted)")
    end = {}
    for k, lab, col, ls in (("visco", "linear, predicted", GOLD, ":"), ("vp", "viscoplastic, predicted", RED, "--")):
        Cell, mat = old[k][:2]; y = 100 * ly.history(Cell(ly.POINT, mat(ly.SHIFT_50)), t, 0, stress=lambda t: 43 * min(t / 200, 1))[0]; a.plot(t, y, ls, color=col, lw=2, label=lab); end[k] = np.interp(3500, t, y)
    a.set(xlabel="time (s)", ylabel="strain (%)", title="LY556: creep at 43 MPa and 50 °C", ylim=(0, 3)); a.legend(loc="lower right"); num("cexCreepLin", "%.2f" % end["visco"]); num("cexCreepVp", "%.2f" % end["vp"]); num("cexCreepGl", "%.2f" % np.interp(3500, t, x))
    for lab, v in (("creep, linear", end["visco"]), ("creep, viscoplastic", end["vp"])):
        ALL.append(("LY556 epoxy", lab, 2.55, 0.25, v, "predicted"))
    for name, col, tag in (("E-862", BLUE, "A"), ("PR-520", RED, "B")):
        r, m = na.RESINS[name], gv.material(name); rate, e, y = r["pull"]; fit = 100 * np.sqrt(np.mean((gv.rate_curve(m, 0, rate, np.array(e)) / y - 1) ** 2)); loss = gv.complex_modulus(m, 1.59).imag
        t, s = np.array(r["relaxation"]); c = ViscoplasticCell(gv.POINT, m); q = np.array([c.step(v - c.time, strain=[0.01] + 5 * [np.nan])[1][0] for v in np.r_[0, 0.5, 1, 3, 60 * t]])[4:]
        ax[1, 0].semilogx(t, 100 * s / s[0], "o", mfc="none", color=col, label=name); ax[1, 0].semilogx(t, 100 * q / q[0], color=col); lost = 100 * (1 - q[-1] / q[0]), 100 * (1 - s[-1] / s[0])
        lin = na.linear(np.array(r["storage"])); E = np.array([1 / np.linalg.inv(lin.relaxation(60 * v))[0, 0] for v in t]); ax[1, 0].semilogx(t, 100 * E / E[0], ":", color=col); lostl = 100 * (1 - E[-1] / E[0])
        rows += [[name, "slow pull, 0.00006 per s", "fitted", "", "", r"%.1f\,\%% rms" % fit], ["", "loss modulus at 1.6 Hz (MPa)", "predicted", "%.1f" % r["loss"], "%.1f" % loss, pct(loss, r["loss"]) + r"\,\%"], ["", r"stress lost in an hour (\%)", "predicted", "%.1f" % lost[1], "%.1f" % lost[0], pct(lost[0], lost[1]) + r"\,\%"]]
        num("cexLost%s" % tag, "%.1f" % lost[0]); num("cexLostTest%s" % tag, "%.1f" % lost[1]); num("cexLostLin%s" % tag, "%.1f" % lostl); ALL.extend([(name, "loss modulus", r["loss"], None, loss, "predicted"), (name, "relaxation, linear", lost[1], None, lostl, "predicted"), (name, "relaxation", lost[1], None, lost[0], "predicted")])
        for i, (rt, y) in enumerate(r["shear"].items()):
            q = gv.rate_curve(m, 3, rt, na.GAMMA); rows.append(["", "shear at %s per s, 15\\,\\%% strain (MPa)" % {0: "0.00013", 1: "%.1f" % rt, 2: "700"}[i], ("linked", "predicted", "predicted")[i], "%.1f" % y[-1], "%.1f" % q[-1], pct(q[-1], y[-1]) + r"\,\%"])
            if i:
                ALL.append((name, "shear %g" % rt, y[-1], None, q[-1], "predicted"))
            if name == "E-862":
                ax[1, 1].plot(100 * na.GAMMA, y, "o", mfc="none", color=(BLUE, GOLD, RED)[i]); ax[1, 1].plot(100 * na.GAMMA, q, color=(BLUE, GOLD, RED)[i], label=("0.00013 per s", "2.5 per s", "700 per s")[i])
    ax[1, 0].set(xlabel="time (min)", ylabel="stress left (%)", title="Relaxation at 1% strain", ylim=(84, 100.8)); ax[1, 0].legend(loc="lower left"); ax[1, 1].set(xlabel="shear strain (%)", ylabel="shear stress (MPa)", title="E-862: shear", ylim=(0, 85)); ax[1, 1].legend(loc="lower right")
    save(fig, "ch22_epoxy.pdf"); table("ch22_epoxy.tex", "@{}llllll@{}", "Epoxy & Quantity &  & test & model & difference", rows)
    ALL.append(("LY556 epoxy", "slow pull, end", ly.PULL[120][1][-1], None, gv.ly_pull(gv.material("LY556"), 120)[2][-1], "predicted"))


def part_ply():
    import glassy_polymer_validation as gv, ly556_validation as ly, ply_random_fibres as pr, ply_cracking as pc, ply_compression as pp, ply_measured_bond as pb, ply_strength as ps
    mesh, phase = fibre_cell_mesh(ly.FIBRES, "hexagonal", h=0.25); sudden = engineering_constants(UnitCell(mesh, [Material(gv.FITTED["LY556"][0], 0.35), ly.T700], phase).solve()); rows = []

    def at_speed():
        """Chord moduli between 0.05 and 0.25% strain in pulls at 1e-4 per s, as a testing laboratory reads them."""
        out = {}
        for k, comp in (("E1", 2), ("E2", 0), ("G12", 4)):
            cell = ViscoplasticCell(mesh, [gv.material("LY556"), ly.T700], phase); e, s = ly.history(cell, np.linspace(0, 25, 26), comp, strain=lambda v: 1e-4 * v); out[k] = float((s[25] - s[5]) / (e[25] - e[5]))
            if k == "E1":
                out["nu12"] = float(-cell.strain[0] / cell.strain[2])
        return out
    c = stored("speed", at_speed)
    for k, name in (("E1", "$E_1$ (GPa)"), ("E2", "$E_2$ (GPa)"), ("G12", "$G_{12}$ (GPa)"), ("nu12", r"$\nu_{12}$")):
        v, s = ly.PLY[k]; f = 1 if k == "nu12" else 1e-3; x, y = c[k] * f, sudden[k] * f; d = {"E1": 0, "nu12": 3}.get(k, 2); rows.append([name, "$%.*f\\pm%.*f$" % (d, v, d, s), "%.*f" % (d, x), pct(x, v) + r"\,\%", "%.*f" % (d, y), pct(y, v) + r"\,\%"]); ALL.append(("T700/LY556 ply", k, v, s, x, "predicted")); num("cexPly" + {"E1": "EOne", "E2": "ETwo", "G12": "G", "nu12": "Nu"}[k], "%.0f" % abs(100 * (x / v - 1)))
    table("ch22_plystiff.tex", "@{}lrrrrr@{}", "Constant & test & at the speed of a test & & right after loading &", rows)

    def loops():
        out = {}; m2, p2 = fibre_cell_mesh(ly.FIBRES, "hexagonal", h=0.35)
        for f, n in ((6.0, 10), (0.01, 4)):
            t = np.r_[0, np.linspace(0, n / f, 24 * n + 1) + 1 / f]; g, s = ly.history(ViscoplasticCell(m2, [gv.material("LY556"), ly.T700], p2), t, 4, stress=lambda t: 20.3 - 16.55 * np.cos(2 * np.pi * f * t)); out[str(f)] = [(100 * g[-25:]).tolist(), s[-25:].tolist()]
        return out

    def perfect():
        return [float(ps.pull(ps.PERFECT, k)[0][:, 1].max()) for k in (0, 1, 4)]
    lp, pf = stored("loops", loops), stored("perfect", perfect); area = lambda g, s: abs(np.trapezoid(s, g))
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 4.2), layout="constrained", width_ratios=[1.1, 1, 1])
    a = ax[0]; e = ly.LOOP_ENDS
    a.fill(np.r_[e[0, 0], ly.LOOP[:, 0], e[1, 0], ly.LOOP[::-1, 0]] - e[0, 0], np.r_[e[0, 1], ly.LOOP[:, 1], e[1, 1], ly.LOOP[::-1, 2]], color="0.82", label="test")
    for f, col in (("6.0", BLUE), ("0.01", RED)):
        g, s = map(np.array, lp[f]); a.plot(g - g.min(), s, color=col, label="%g cycles per s" % float(f)); num("cexLoop" + {"6.0": "Fast", "0.01": "Slow"}[f], "%.2f" % area(g, s)); num("cexLoopRatio" + {"6.0": "Fast", "0.01": "Slow"}[f], "%.1f" % (np.trapezoid(ly.LOOP[:, 1] - ly.LOOP[:, 2], ly.LOOP[:, 0]) / area(g, s)))
    test = np.trapezoid(ly.LOOP[:, 1] - ly.LOOP[:, 2], ly.LOOP[:, 0]); num("cexLoopTest", "%.2f" % test); ALL.append(("T700/LY556 ply", "energy per cycle", test, None, area(*lp["6.0"]), "predicted")); a.set(xlabel="shear strain (%)", ylabel="shear stress (MPa)", title="Cyclic shear"); a.legend(loc="upper left")
    crack = lambda s, k, cool: pc.strength(pc.case((s, k, cool, pc.FT, pc.G, 1.05))[1][0])[0]; press = lambda s, k, cool, ch=(): pp.case((s, k, cool, ch))[1][0][:, 1].max(); bond = lambda p, b: [pb.case((p, b, s))[1][:, 1].max() for s in pb.SEEDS]
    for col, k in ((GREY, None), (BLUE, 0), (GOLD, 1), (RED, 2)):
        o = pc.case((k, 4, 1, pc.FT, pc.G, 1.05))[1][0]; ax[1].plot(100 * o[:, 0], o[:, 1], color=col, label="regular" if k is None else "random %d" % (k + 1))
    ax[1].axhspan(52.2 - 5.4, 52.2 + 5.4, color="0.85"); ax[1].set(xlabel="shear strain (%)", title="Shear", ylim=(0, 62)); ax[1].legend(loc="lower right")
    names = list(pb.BONDS)
    for b, col, lab in ((names[0], GREY, "99 MPa, no friction"), (names[1], BLUE, "92 MPa, friction"), (names[2], RED, "63 MPa, friction")):
        for s in pb.SEEDS:
            o = pb.case(("compression", b, s))[1]; ax[2].plot(100 * o[:, 0], o[:, 1], color=col, label=lab if s == 0 else None)
    ax[2].axhspan(164.4 - 7.9, 164.4 + 7.9, color="0.85"); ax[2].set(xlabel="strain (%)", title="Pressed across the fibres", ylim=(0, 185)); ax[2].legend(loc="lower right", title="bond, sliding"); save(fig, "ch22_ply.pdf")
    rng = lambda v: "%.0f to %.0f" % (min(v), max(v)); st = lambda s, k, cool, col=2: pr.strength(pr.case((s, k, cool))[1], col)[0]
    rows = [["1", "perfect bond, regular fibres; breaks when the epoxy does", rng(pf[:2]), "%.0f" % pf[2], ""],
            ["2", r"bond with $33$~MPa in opening, fitted", rng([st(None, k, 0) for k in (0, 1)]) + "*", "%.0f" % st(None, 4, 0), ""],
            ["3", "random fibres", rng([st(s, k, 0) for s in (0, 1, 2) for k in (0, 1)]), rng([st(s, 4, 0) for s in (0, 1, 2)]), ""],
            ["4", "epoxy that softens and cracks", rng([crack(s, k, 0) for s in (0, 1, 2) for k in (0, 1)]), rng([crack(s, 4, 0) for s in (0, 1, 2)]), rng([press(s, k, 0) for s in (0, 1, 2) for k in (0, 1)])],
            ["5", "stresses from cooling", rng([crack(s, k, 1) for s in (0, 1, 2) for k in (0, 1)]), rng([crack(s, 4, 1) for s in (0, 1, 2)]), rng([press(s, k, 1) for s in (0, 1, 2) for k in (0, 1)])],
            ["6", r"bond data from single fibres: $92$~MPa, friction", rng(bond("tension", names[1])), rng(bond("shear", names[1])), rng(bond("compression", names[1]))],
            ["", r"the same with $63$~MPa", rng(bond("tension", names[2])), rng(bond("shear", names[2])), rng(bond("compression", names[2]))],
            ["", r"\textbf{test}", r"$36\pm5$", r"$52\pm5$", r"$164\pm8$"]]
    table("ch22_steps.tex", "@{}lp{0.42\\linewidth}rrr@{}", " & Added to the model & pull (MPa) & shear (MPa) & press (MPa)", rows)
    for p, k, v, s in (("compression", "Press", 164.4, 7.9), ("shear", "Shear", 52.2, 5.4), ("tension", "Pull", 36.2, 5.3)):
        for b, tag in ((names[1], "A"), (names[2], "B")):
            m = np.mean(bond(p, b)); num("cexStr%s%s" % (k, tag), "%.0f" % abs(100 * (m / v - 1)))
        ALL.append(("T700/LY556 ply", p + " strength", v, s, np.mean(bond(p, names[1])), "linked" if p == "tension" else "predicted"))
    num("cexPressFirst", "%.0f" % np.mean([press(s, k, 1) for s in (0, 1, 2) for k in (0, 1)])); num("cexNoPressure", "%.0f" % press(0, 0, 0, (("alpha", 0.0),))); num("cexShearTwo", "%.0f" % st(0, 4, 0)); num("cexShearQuarter", "%.0f" % st(0, 4, 0, 4))
    num("cexGapRule", "%.0f" % (74.5 * (1 + np.sqrt(3) * 0.13) / np.sqrt(3))); num("cexStrong", "%.0f" % pc.strength(pc.case((0, 4, 0, 88.0, 92.0, 1.05))[1][0])[0]); num("cexTough", "%.1f" % pc.strength(pc.case((0, 4, 0, 74.5, 184.0, 1.05))[1][0])[0]); num("cexBaseShear", "%.1f" % crack(0, 4, 0))


def part_all():
    ALL.extend([("Chapter 9", "clamping force", 88.0, None, 86.0, "predicted"), ("Chapter 8", "E2, HTS45/LY556", 7.7, None, 8.30, "predicted"), ("Chapter 8", "G12, HTS45/LY556", 3.75, None, 3.81, "predicted"), ("Chapter 8", "E2, AS4/3501-6", 11.0, None, 9.7, "predicted"), ("Chapter 8", "G12, AS4/3501-6", 6.6, None, 4.65, "predicted")])
    p = [q for q in ALL if q[5] == "predicted"]; e = np.array([100 * (q[4] / q[2] - 1) for q in p]); groups = {}
    for q, v in zip(p, e):
        g = "stiffness" if any(k in q[1] for k in ("E1", "E2", "G12", "nu12")) else "energy loss" if any(k in q[1] for k in ("loss", "relax", "energy")) else "creep, speed" if any(k in q[1] for k in ("creep", "slow", "clamp")) or q[1].startswith("shear ") and q[1] != "shear strength" else "strength, delamination"
        groups.setdefault(g, []).append((v, q))
    fig, ax = plt.subplots(figsize=(9.4, 3.9), layout="constrained"); order = ("stiffness", "strength, delamination", "creep, speed", "energy loss")
    for i, g in enumerate(order):
        v = np.sort([a for a, _ in groups[g]]); ax.plot(v, i + 0.22 * np.linspace(-1, 1, len(v)) if len(v) > 1 else [i], "o", color=(BLUE, RED, GOLD, EDGE)[i], ms=7, alpha=0.8)
    ax.axvspan(-10, 10, color="0.9"); ax.axvline(0, color="k", lw=0.8); ax.set_yticks(range(4), order); ax.invert_yaxis(); ax.set(xlabel="model relative to test (%)", xlim=(-78, 32), title="All predictions of this part of the book"); ax.grid(axis="y", visible=False); save(fig, "ch22_all.pdf")
    num("cexCount", "%d" % len(e)); num("cexInside", "%d" % (np.abs(e) <= 10).sum()); num("cexMedian", "%.0f" % np.median(np.abs(e))); num("cexLow", "%d" % (e < 0).sum()); num("cexWorst", "%.0f" % np.abs(e).max()); num("cexOutside", "%d" % (np.abs(e) > 10).sum())
    print("\n".join("%-24s %-28s %8.1f %%" % (q[0], q[1], v) for v, q in sorted(zip(e, p), key=lambda t: t[0])))


def listings():
    tex = BOOK / "chapters" / "ch22.tex"
    if not tex.exists():
        return
    space = {}
    for label, body in re.findall(r"\\begin\{lstlisting\}\[caption=.*?label=\{lst:ex-(\w+)\}\]\n(.*?)\\end\{lstlisting\}", tex.read_text(), re.S):
        out, t = io.StringIO(), time.time()
        with contextlib.redirect_stdout(out):
            exec(compile(body, label, "exec"), space)
        (TAB / ("ch22_lst_%s.txt" % label)).write_text(out.getvalue()); print(label, "%.1f s" % (time.time() - t), out.getvalue())


def main():
    CACHE.mkdir(exist_ok=True); only = sys.argv[1:]
    for part in (part_ladder, part_model, part_peek, part_fabric, part_epoxy, part_ply, part_all, listings):
        if not only or part.__name__ in only:
            t = time.time(); part(); print(part.__name__, "%.0f s" % (time.time() - t), flush=True)
    if not only:
        (TAB / "numbers_ch22.tex").write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items())); print("wrote", len(NUM), "macros")
    return NUM


if __name__ == "__main__":
    main()
