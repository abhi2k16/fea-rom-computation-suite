# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ply_cracking.py -- strength of a T700/LY556 ply when the epoxy between the fibres softens and cracks.

  python ply_cracking.py          writes ply_cracking.png    (~40 min on 4 cores; finished cases are kept in cache/)

Same cells, epoxy, bond and cooling as ply_random_fibres.py.  New: the epoxy loses its strength (74.5 MPa, tension test of the ply paper) with
a toughness of 92 J/m2 (Huntsman datasheet LY 556 / Aradur 917 / DY 070: 88 to 96 J/m2; the hardener of the ply is not named in the
paper).  Nothing is fitted to the shear strength.  Strength = largest load.  Also given: the load when the strain in the most
stretched point of the epoxy reaches 50%, beyond which small-strain theory is not reliable.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import ly556_validation as ly
from fea_engine import BondedCell, CrackingMaterial, fibre_cell_mesh
from ply_random_fibres import BOND, COOLING, EPOXY, EXPANSION

HERE = Path(__file__).parent
FT, G = 74.5, 92.0
SEEDS = (None, 0, 1, 2)
VARIANTS = {"toughness 184 J/m2": (FT, 184.0, 1.05), "toughness 46 J/m2": (FT, 46.0, 1.05), "toughness 9.2 J/m2": (FT, 9.2, 1.05),
            "strength 88 MPa": (88.0, G, 1.05), "elements 0.7 um": (FT, G, 0.7)}


def build(seed, ft, g, h):
    p = dict(packing="hexagonal") if seed is None else dict(packing="random", n_fibres=6, seed=seed)
    mesh, phase = fibre_cell_mesh(ly.FIBRES, h=h, radius=3.5, **p)
    c = BondedCell(mesh, [CrackingMaterial(EPOXY, ft, g, viscosity=0.1), ly.T700], phase, BOND)
    c.max_strain = 2.0
    return c, mesh, phase


def cool_down(c):
    for a in np.linspace(0, 1, 13)[1:]:
        c.step(300.0, stress=np.zeros(6), thermal=[COOLING * a * v for v in EXPANSION], tol=1e-7)


def case(job):
    """Rows: strain, stress, largest local strain; until the load drops by 5% or no solution is found.  Also the lost strength."""
    seed, comp, cool, ft, g, h = job
    store = HERE / "cache" / ("crack_%s_%d_%d_%g_%g_%g.json" % job)
    if not store.exists():
        c, mesh, phase = build(seed, ft, g, h)
        if cool:
            cool_down(c)
        t0, e0, rate, out, lost = c.time, c.strain[comp], 2e-4 if comp == 4 else 1e-4, [[0.0] * 3], None
        for e in np.arange(1, 61) * (1e-3 if comp == 4 else 3e-4):
            try:
                c.step(e / rate - (c.time - t0), strain=np.where(np.arange(6) == comp, e0 + e, np.nan), tol=1e-7, cutbacks=5)
            except RuntimeError:
                break
            out.append([e, c.stress[comp], np.abs(c.eps).max()])
            if out[-1][1] >= max(o[1] for o in out):
                lost = c.element_average(c.p).tolist()
            if out[-1][1] < 0.95 * max(o[1] for o in out):
                break
        store.parent.mkdir(exist_ok=True)
        store.write_text(json.dumps([out, lost]))
    out, lost = json.loads(store.read_text())
    return job, (np.array(out), np.array(lost))


def loop(seed, f=6.0, cycles=3, k=24):
    """Third cycle of the shear test, after cooling: strain, stress."""
    store = HERE / "cache" / ("crack_loop_%s_%g.json" % (seed, f))
    if not store.exists():
        c, out = build(seed, FT, G, 1.05)[0], []
        cool_down(c)
        t0 = c.time
        for t in np.r_[0, np.linspace(0, cycles / f, k * cycles + 1) + 1 / f]:
            s = 20.3 - 16.55 * np.cos(2 * np.pi * f * t)
            c.step(max(t - (c.time - t0), 0.0), stress=[0, 0, 0, 0, s, 0], tol=1e-7)
            out.append((100 * c.strain[4], s))
        store.write_text(json.dumps(out[-k - 1:]))
    return np.array(json.loads(store.read_text())).T


def strength(o):
    """Largest load, load at 50% local strain (or None)."""
    i = np.argmax(o[:, 2] >= 0.5)
    return o[:, 1].max(), None if o[i, 2] < 0.5 else max(o[:i, 1].max(), np.interp(0.5, o[i - 1:i + 1, 2], o[i - 1:i + 1, 1]))


def main():
    base = [(s, c, cool, FT, G, 1.05) for c in (4, 0, 1) for cool in (0, 1) for s in SEEDS]
    more = {n: (0, 4, 0) + v for n, v in VARIANTS.items()}
    with ProcessPoolExecutor(4) as pool:
        loops = [pool.submit(loop, s) for s in (None, 0)]
        res = dict(pool.map(case, base + list(more.values())))
        loops = [q.result() for q in loops]

    def text(job):
        a, b = strength(res[job][0])
        return "%.1f%s" % (a, "" if b is None else " (%.1f)" % b)
    print("largest load, in brackets: when the largest local strain reaches 50%")
    for cool in (0, 1):
        print("with cooling stresses" if cool else "no cooling stresses")
        for s in SEEDS:
            print("  %-12s" % ("regular" if s is None else "random, %d" % s) + "".join("%s %-14s" % (n, text((s, c, cool, FT, G, 1.05))) for n, c in (("shear", 4), ("x", 0), ("y", 1))))
    print("shear, random cell 0, no cooling")
    for n, job in more.items():
        print("  %-20s%s" % (n, text(job)))
    for s, (g, q) in zip((None, 0), loops):
        print("shear loop at 6 Hz, %s: area %.2f MPa%%, slope %.2f GPa" % ("regular" if s is None else "random", abs(np.trapezoid(q, g)), np.ptp(q) / np.ptp(g) / 10))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.9), layout="constrained")
    _, mesh, phase = build(0, FT, G, 1.05)
    k = np.where(phase == 0, res[0, 4, 0, FT, G, 1.05][1], np.nan)
    im = ax[0].tripcolor(*mesh.nodes.T, mesh.elements[:, :3], facecolors=np.ma.masked_invalid(100 * k), cmap="magma_r", vmin=0, vmax=30)
    ax[0].set_facecolor("#c9d6df")
    fig.colorbar(im, ax=ax[0], label="strain used for tearing (%)", extend="max")
    ax[0].set(aspect="equal", title="Epoxy at the largest shear load (random cell 0)", xlabel="um")
    ax[1].axhspan(36.2 - 5.3, 36.2 + 5.3, color="0.88", label="measured strength")
    ax[2].axhspan(52.2 - 5.4, 52.2 + 5.4, color="0.88", label="measured strength")
    for cool, ls in ((0, "-"), (1, "--")):
        for s, col in zip(SEEDS, ("0.4", "#2a788e", "#7ad151", "#d1495b")):
            for i, c in ((1, 0), (1, 1), (2, 4)):
                o = res[s, c, cool, FT, G, 1.05][0]
                ax[i].plot(100 * o[:, 0], o[:, 1], ls, color=col, lw=1.2, label=None if cool or c == 1 else "regular" if s is None else "random, seed %d" % s)
    o = res[more["toughness 9.2 J/m2"]][0]
    ax[2].plot(100 * o[:, 0], o[:, 1], ":", color="#2a788e", label="seed 0, toughness 9.2 J/m2")
    for a, t in zip(ax[1:], ("Pull across the fibres", "Shear along the fibres")):
        a.set(title=t + " (dashed: with cooling)", xlabel="strain (%)", ylabel="stress (MPa)", xlim=(0, None), ylim=(0, None))
        a.legend(fontsize=9, loc="lower right")
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=110)


if __name__ == "__main__":
    main()
