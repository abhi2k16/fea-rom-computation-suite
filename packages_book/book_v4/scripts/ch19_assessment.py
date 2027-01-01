# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch19_assessment.py -- figure and numbers of the section "Is a given crack tolerable?" in Chapter 10.

    python ch19_assessment.py        writes figures/ch19_assess.pdf and tables/numbers_ch19_assess.tex          (about one minute)

The two computations are the examples fea_engine/examples/cracked_parts/plate_with_hole.py and pressure_vessel.py.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "fea_engine" / "src"), str(HERE.parents[2] / "fea_engine" / "examples" / "cracked_parts")]
import palette as pal  # noqa: E402
import print_text  # noqa: E402,F401
import measured_failure_loads as tests  # noqa: E402
import plate_with_hole as plate  # noqa: E402
import pressure_vessel as vessel  # noqa: E402
from ch17_assets import BLUE, GREY, RED  # noqa: E402
from fea_engine.crack_growth import GrowthLaw, fatigue_life  # noqa: E402
from fea_engine.fracture_assessment import FailureDiagram  # noqa: E402

plt.rcParams.update({"font.size": 12.5, "axes.grid": True, "grid.alpha": 0.3})
NUM = {}


def num(k, v):
    NUM[k] = v


def thousands(n):
    return f"{round(n, -3):,.0f}".replace(",", "\\,")


# the sheet of the Comet (Roylance 2001), inches and pounds to millimetres and newtons
psi, inch = 0.00689476, 25.4
Gc, E, s = 300 * psi * inch, 11e6 * psi, 20e3 * psi
num("cczFadCometG", "%.1f" % Gc); num("cczFadCometE", "%.0f" % (E / 1e3)); num("cczFadCometS", "%.0f" % s); num("cczFadCometA", "%.0f" % (E * Gc / (np.pi * s ** 2)))
num("cczFadCometTiny", "%.0f" % np.sqrt(E * Gc / np.pi))                                                # crack of a = 1 mm

L = np.array([0.5, 0.8])
strip = L * (8 / np.pi ** 2 * np.log(1 / np.cos(np.pi * L / 2))) ** -0.5
num("cczFadStripHalf", "%.2f" % strip[0]); num("cczFadStripEight", "%.2f" % strip[1])
num("cczFadSteelOne", "%.2f" % FailureDiagram(300, 450, 207e3).limit(1.0)); num("cczFadAluOne", "%.2f" % FailureDiagram(417, 496, 71e3).limit(1.0))

v = vessel.results()
bulged = brentq(lambda a: vessel.PRESSURE * vessel.k_through(a) - vessel.K_IC, 0.1, 20)
num("cczFadVesP", "%.1f" % vessel.PRESSURE); num("cczFadVesHoop", "%.1f" % (vessel.PRESSURE * vessel.HOOP)); num("cczFadVesK", "%.1f" % v["k_alone"])
num("cczFadVesBulge", "%.1f" % bulged); num("cczFadVesA", "%.1f" % v["through"]); num("cczFadVesFail", "%.1f" % v["at_k_alone"]); num("cczFadVesNeed", "%.0f" % v["valid"].needed)
num("cczFadVesSurfFour", "%.1f" % v["surface"][0.4]); num("cczFadVesSurfSix", "%.1f" % v["surface"][0.6])

m, groups = tests.summary(), tests.read()
num("cczFadTests", "%d" % sum(len(q[2]) for q in groups.values())); num("cczFadPred", "%d" % len(m["longest", "diagram"]))
for key, name in (("longest", "Long"), ("shortest", "Short")):
    for how, tag in (("K alone", "K"), ("diagram", "D")):
        num("cczFad%s%sMin" % (name, tag), "%.2f" % m[key, how].min()); num("cczFad%s%sMax" % (name, tag), "%.2f" % m[key, how].max())
num("cczFadShortHigh", "%d" % (m["shortest", "diagram"] > 1.05).sum())
num("cczFadRise", "%.0f" % max(100 * (tests.toughness(q)[1].max() / tests.toughness(q)[1].min() - 1) for q in groups.values()))
ratio = np.concatenate([q[3] / tests.yield_centre_crack(q[1], q[2], tests.WIDTH) for q in groups.values()])
num("cczFadLrMax", "%.0f" % (100 * ratio.max()))

a, K, (x, e) = plate.k_table()
r = plate.assess(a, K); g = r["growth"]
num("cczFadElems", f"{len(e):,}".replace(",", "\\,")); num("cczFadLr", "%.2f" % r["now"].L_r); num("cczFadKr", "%.2f" % r["now"].K_r); num("cczFadNow", "%.1f" % r["now"].load_factor)
num("cczFadCrit", "%.0f" % r["last"]); num("cczFadCritK", "%.0f" % r["k_alone"]); num("cczFadLife", thousands(g.life)); num("cczFadHalf", "%.0f" % g.length_at(g.life / 2))
law = GrowthLaw(5.01e-12, 3.1, units="m")
num("cczFadLifeTwo", thousands(fatigue_life(law, lambda q: plate.STRESS * r["k_unit"](q), 2.0, r["last"]).life))
num("cczFadLifeK", thousands(fatigue_life(law, lambda q: plate.STRESS * r["k_unit"](q), 1.0, r["k_alone"]).life))
long = K / plate.k_centre_crack(1.0, plate.R + a, plate.W)
num("cczFadLong", "%.1f" % (100 * np.abs(long[(a > 50) & (a < 62)] - 1).max()))

fig, ax = plt.subplots(2, 2, figsize=(9.8, 6.7), layout="constrained")
q = ax[0, 0]; q.grid(False); q.set_aspect("equal"); tip = 8.0
for sx in (1, -1):
    for sy in (1, -1):
        for c in e[:, :4]:
            p = x[c]
            if p[:, 0].min() < 26 and p[:, 1].min() < 20:
                size = np.sqrt(np.ptp(p[:, 0]) * np.ptp(p[:, 1]) + 1e-12)
                q.add_patch(plt.Polygon(p * [sx, sy], fc=pal.SIZES[min(int(size / 0.7), 4)], ec=pal.INK, lw=0.35))
    q.plot([sx * plate.R, sx * (plate.R + tip)], [0, 0], color=pal.RED, lw=4, solid_capstyle="butt")
q.set(xlim=(-25, 25), ylim=(-19, 19), xticks=[-20, -10, 0, 10, 20], yticks=[-10, 0, 10], xlabel="mm", title="plate with a hole, two cracks")
q = ax[0, 1]; c = np.linspace(0.3, 15, 150)
q.plot(c, vessel.K_IC / (vessel.HOOP * np.sqrt(np.pi * c)), "--", color=GREY, label="K alone"); q.plot(c, vessel.DIAGRAM.failure_load(vessel.k_through, vessel.yield_through, c, vessel.K_IC), color=BLUE, label="diagram")
q.axhline(vessel.PRESSURE, color="k", lw=1, ls=":"); q.plot([v["k_alone"], v["through"]], [vessel.PRESSURE] * 2, "o", color=RED)
q.text(14.8, vessel.PRESSURE + 0.4, "working pressure", ha="right"); q.set(ylim=(0, 25), xlabel="half length $a$ (mm)", ylabel="pressure at failure (MPa)", title="vessel, crack through the wall"); q.legend()
q = ax[1, 0]; d = r["diagram"]; l = np.linspace(0, d.L_max, 300)
q.plot(np.r_[l, d.L_max], np.r_[d.limit(l), 0], color=BLUE)
way = [d.assess(plate.STRESS * r["k_unit"](w), plate.STRESS, r["yields"](w), plate.TOUGHNESS) for w in np.linspace(1, r["last"], 80)]
q.plot([p.L_r for p in way], [p.K_r for p in way], color=RED); q.plot(way[0].L_r, way[0].K_r, "o", color=RED); q.plot(way[-1].L_r, way[-1].K_r, "X", ms=10, color=RED)
q.text(0.36, 0.17, "$a=1$ mm"); q.text(0.86, 0.80, "$a=%.0f$ mm" % r["last"]); q.text(0.15, 0.62, "safe"); q.text(1.0, 0.95, "fails")
q.set(xlim=(0, 1.3), ylim=(0, 1.05), xlabel="$L_r$ = load / yield load", ylabel="$K_r$ = $K$ / toughness", title="plate: the crack grows")
q = ax[1, 1]; q.plot(g.cycles / 1e3, g.a, color=RED); q.axhline(r["last"], color="k", lw=1, ls=":"); q.text(5, r["last"] - 4.5, "fails")
q.set(xlabel="load cycles (thousands)", ylabel="crack length $a$ (mm)", title="plate: life")
fig.savefig(HERE.parent / "figures" / "ch19_assess.pdf", bbox_inches="tight"); fig.savefig("/tmp/ch19_assess.png", dpi=90)
(HERE.parent / "tables" / "numbers_ch19_assess.tex").write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items()))
print(NUM)
