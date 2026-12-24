# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ply_random_fibres.py -- strength of a T700/LY556 ply with randomly placed fibres and cooling stresses.

  python ply_random_fibres.py          writes ply_random_fibres.png    (~10 min on 4 cores; finished cases are kept in cache/)

Same epoxy, bond (33 MPa opening, 99 MPa sliding, 2 J/m2) and failure rule as ply_strength.py, but cells with 6 randomly placed fibres
(smallest gap 0.42 um) and, optionally, cooling by 100 K after cure.  In shear the epoxy stress is recorded for the most loaded 2, 10 and
25% of the epoxy, because the result depends strongly on that choice.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import ly556_validation as ly
from fea_engine import Bond, BondedCell, fibre_cell_mesh
from glassy_polymer_validation import material

HERE = Path(__file__).parent
EPOXY, STRENGTH, SHARES = material("LY556"), 74.5, (0.02, 0.10, 0.25)
BOND = Bond(33, 99, 2, 1e5, 0, 0.5)
COOLING = -100.0                                                               # K, over one hour
EXPANSION = 60e-6, np.array([10e-6, 10e-6, -0.5e-6, 0, 0, 0])                    # 1/K, epoxy and fibre (across, across, along)
NAMES = {0: "across the fibres, x", 1: "across the fibres, y", 4: "shear"}


def cell(seed):
    if seed is None:
        return fibre_cell_mesh(ly.FIBRES, "hexagonal", h=1.05, radius=3.5)
    return fibre_cell_mesh(ly.FIBRES, "random", h=1.05, radius=3.5, n_fibres=6, seed=seed)


def case(job):
    """Rows: strain, stress, epoxy driving stress of the most loaded shares; until the load drops by 2%."""
    seed, comp, cool = job
    store = HERE / "cache" / ("ply_%s_%d_%d.json" % (seed, comp, cool))
    if store.exists():
        return job, np.array(json.loads(store.read_text()))
    mesh, phase = cell(seed)
    c, k = BondedCell(mesh, [EPOXY, ly.T700], phase, BOND), phase == 0
    w = c.w.reshape(c.shape).sum(axis=1)[k]
    if cool:
        for a in np.linspace(0, 1, 13)[1:]:
            c.step(300.0, stress=np.zeros(6), thermal=[COOLING * a * v for v in EXPANSION], tol=1e-7)
    t0, e0, rate, out = c.time, c.strain[comp], 2e-4 if comp == 4 else 1e-4, [[0.0] * 5]
    for e in np.arange(1, 61) * (6e-4 if comp == 4 else 3e-4):
        try:
            c.step(e / rate - (c.time - t0), strain=np.where(np.arange(6) == comp, e0 + e, np.nan), tol=1e-7, cutbacks=6)
        except RuntimeError:
            break
        s = EPOXY.driving_stress(c.element_stress()[k])
        j = np.argsort(-s)
        share = np.cumsum(w[j]) / w.sum()
        n = [np.searchsorted(share, f) + 1 for f in SHARES]
        out.append([e, c.stress[comp]] + [float(np.average(s[j[:i]], weights=w[j[:i]])) for i in n])
        if out[-1][1] < 0.98 * max(o[1] for o in out) or out[-1][4] > 1.05 * STRENGTH:
            break
    store.parent.mkdir(exist_ok=True)
    store.write_text(json.dumps(out))
    return job, np.array(out)


def strength(o, column=2):
    """Largest stress before the load drops or the chosen share of the epoxy reaches its strength; and which came first."""
    i = np.argmax(o[:, column] >= STRENGTH) if (o[:, column] >= STRENGTH).any() else None
    if i is None:
        return o[:, 1].max(), "bond" if o[-1, 1] < 0.985 * o[:, 1].max() else "not reached"
    at = np.interp(STRENGTH, o[i - 1:i + 1, column], o[i - 1:i + 1, 1])
    return max(at, o[:i, 1].max()), "epoxy"


def main():
    jobs = [(s, c, cool) for cool in (0, 1) for s in (None, 0, 1, 2) for c in (0, 1, 4)]
    with ProcessPoolExecutor(4) as pool:
        res = dict(pool.map(case, jobs))
    for cool in (0, 1):
        print("with cooling stresses" if cool else "no cooling stresses")
        for s in (None, 0, 1, 2):
            print("  %-13s" % ("regular" if s is None else "random, %d" % s) + "  ".join("%s %.1f (%s)" % ("xy"[c], *strength(res[s, c, cool])) for c in (0, 1))
                  + "   shear, 2 / 10 / 25%% of the epoxy: " % () + " / ".join("%.1f" % strength(res[s, 4, cool], k)[0] for k in (2, 3, 4)))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.9), layout="constrained")
    mesh, phase = cell(1)
    ax[0].tripcolor(*mesh.nodes.T, mesh.elements[:, :3], facecolors=phase.astype(float), cmap="GnBu", edgecolors="0.6", linewidth=0.2)
    ax[0].set(aspect="equal", title="Random cell (seed 1), repeats in both directions", xlabel="um")
    for i, comps, m, d, title in ((1, (0, 1), 36.2, 5.3, "Pull across the fibres"), (2, (4,), 52.2, 5.4, "Shear along the fibres")):
        ax[i].axhspan(m - d, m + d, color="0.88", label="measured strength")
        for cool, ls in ((0, "-"), (1, "--")):
            for s, col in ((None, "0.4"), (0, "#2a788e"), (1, "#7ad151"), (2, "#d1495b")):
                for c in comps:
                    o = res[s, c, cool]
                    v = strength(o)[0]
                    j = o[:, 1] <= v * 1.0001 if i == 1 else np.ones(len(o), bool)
                    ax[i].plot(100 * o[j, 0], o[j, 1], ls, color=col, lw=1.2, label=None if cool or c == 1 else "regular" if s is None else "random, seed %d" % s)
                    if i == 2 and not cool:
                        for k, mark in ((2, "o"), (3, "s"), (4, "D")):
                            q = strength(o, k)[0]
                            ax[i].plot(100 * np.interp(q, o[:, 1], o[:, 0]), q, mark, color=col, ms=5)
        ax[i].set(title=title + " (dashed: with cooling)", xlabel="strain (%)", ylabel="stress (MPa)", xlim=(0, None), ylim=(0, None))
        ax[i].legend(fontsize=9, loc="lower right")
    ax[2].text(0.03, 0.97, "2% (o), 10% (squares), 25% (diamonds)\nof the epoxy at its strength", transform=ax[2].transAxes, va="top", fontsize=9)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=110)


if __name__ == "__main__":
    main()
