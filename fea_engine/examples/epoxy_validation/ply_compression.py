# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ply_compression.py -- strength of a T700/LY556 ply pressed across the fibres.

  python ply_compression.py          writes ply_compression.png    (~70 min on 4 cores; finished cases are kept in cache/)

Everything is taken over from ply_cracking.py: epoxy with 74.5 MPa and 92 J/m2, bond with 33 / 99 MPa and 2 J/m2, no friction, same cells,
same cooling.  Nothing is fitted.  Strength = largest load.  The result, 10 to 25% too low in random
cells, is discussed in README.md.  Friction on broken bonds, unknown for this ply, is studied separately.
Measured: 164.4 +- 7.9 MPa (Koch et al. 2019, Table 1).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import ly556_validation as ly
from fea_engine import Bond, BondedCell, CrackingMaterial, fibre_cell_mesh
from ply_cracking import EPOXY, FT, G, SEEDS, cool_down

HERE = Path(__file__).parent
BASE = dict(ft=FT, g=G, h=1.05, n=6, bond=(33, 99, 2), friction=0.0, alpha=0.13)
VARIANTS = {"friction 0.2 on broken bonds": dict(friction=0.2), "friction 0.4": dict(friction=0.4), "bond that never breaks": dict(bond=(1e3, 1e3, 100)),
            "bond 66 MPa in sliding": dict(bond=(33, 66, 2)), "epoxy strength 88 MPa": dict(ft=88.0), "epoxy toughness 46 J/m2": dict(g=46.0),
            "epoxy toughness 184 J/m2": dict(g=184.0), "strength without pressure effect": dict(alpha=0.0), "12 fibres": dict(n=12), "elements 0.8 um": dict(h=0.8)}


def build(seed, o):
    p = dict(packing="hexagonal") if seed is None else dict(packing="random", n_fibres=o["n"], seed=seed)
    mesh, phase = fibre_cell_mesh(ly.FIBRES, h=o["h"], radius=3.5, **p)
    epoxy = CrackingMaterial(EPOXY, o["ft"], o["g"], alpha=o["alpha"], viscosity=0.1)
    c = BondedCell(mesh, [epoxy, ly.T700], phase, Bond(*o["bond"], 1e5, o["friction"], 0.5))
    c.max_strain = 2.0
    return c, mesh, phase


def case(job):
    """Rows: strain, stress (both positive in compression), largest local strain, broken share of the bond; and at the largest load
    the strain used for tearing (elements)."""
    seed, comp, cool, change = job
    o = {**BASE, **dict(change)}
    name = "_".join(str(v).replace(" ", "") for v in (seed, comp, cool, *o.values()))
    store = HERE / "cache" / ("press_%s.json" % name)
    if not store.exists():
        c, _, _ = build(seed, o)
        if cool:
            cool_down(c)
        t0, e0, out, lost = c.time, c.strain[comp], [[0.0] * 4], None
        for e in np.arange(1, 81) * 1e-3:
            try:
                c.step(e / 1e-4 - (c.time - t0), strain=np.where(np.arange(6) == comp, e0 - e, np.nan), tol=1e-7, cutbacks=5)
            except RuntimeError:
                break
            out.append([e, -c.stress[comp], np.abs(c.eps).max(), np.average(c.damage, weights=c.bond_weight)])
            top = max(r[1] for r in out)
            if out[-1][1] >= top:
                lost = c.element_average(c.p).tolist()
            if out[-1][1] < 0.95 * top:
                break
        store.parent.mkdir(exist_ok=True)
        store.write_text(json.dumps([out, lost]))
    out, lost = json.loads(store.read_text())
    return job, (np.array(out), np.array(lost))


def main():
    base = [(s, c, cool, ()) for cool in (0, 1) for s in SEEDS for c in (0, 1)]
    more = {n: (0, 0, 0, tuple(v.items())) for n, v in VARIANTS.items()}
    more.update({"friction 0.4, seed %d" % s: (s, 0, 0, (("friction", 0.4),)) for s in (1, 2)})
    more.update({"12 fibres, seed %d" % s: (s, 0, 0, (("n", 12),)) for s in (1, 2)})
    with ProcessPoolExecutor(4) as pool:
        res = dict(pool.map(case, base + list(more.values())))

    def text(job):
        o = res[job][0]
        i = o[:, 1].argmax()
        return "%.0f MPa at %.1f%% (local %.0f%%, bond broken %.0f%%)" % (o[i, 1], 100 * o[i, 0], 100 * o[i, 2], 100 * o[i, 3])
    for cool in (0, 1):
        print("with cooling stresses" if cool else "no cooling stresses")
        for s in SEEDS:
            print("  %-12s" % ("regular" if s is None else "random, %d" % s) + "   ".join("%s: %s" % ("xy"[c], text((s, c, cool, ()))) for c in (0, 1)))
    print("random cell 0 along x, no cooling")
    for n, job in more.items():
        print("  %-34s%s" % (n, text(job)))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.9), layout="constrained")
    _, mesh, phase = build(0, BASE)
    k = np.where(phase == 0, res[0, 0, 0, ()][1], np.nan)
    im = ax[0].tripcolor(*mesh.nodes.T, mesh.elements[:, :3], facecolors=np.ma.masked_invalid(100 * k), cmap="magma_r", vmin=0, vmax=20)
    ax[0].set_facecolor("#c9d6df")
    fig.colorbar(im, ax=ax[0], label="strain used for tearing (%)", extend="max")
    ax[0].set(aspect="equal", title="Epoxy at the largest load (cell 0, pressed along x)", xlabel="um")
    for a in ax[1:]:
        a.axhspan(164.4 - 7.9, 164.4 + 7.9, color="0.88", label="measured strength")
    for cool, ls in ((0, "-"), (1, "--")):
        for s, col in zip(SEEDS, ("0.4", "#2a788e", "#7ad151", "#d1495b")):
            for c in (0, 1):
                o = res[s, c, cool, ()][0]
                ax[1].plot(100 * o[:, 0], o[:, 1], ls, color=col, lw=1.2, label=None if cool or c else "regular" if s is None else "random, seed %d" % s)
    for n, col in (("", "0.2"), ("friction 0.2 on broken bonds", "#7ad151"), ("friction 0.4", "#2a788e"), ("bond that never breaks", "#d1495b"), ("epoxy strength 88 MPa", "#e8a33d"),
                   ("strength without pressure effect", "#8e63b0")):
        o = res[more[n] if n else (0, 0, 0, ())][0]
        ax[2].plot(100 * o[:, 0], o[:, 1], color=col, lw=1.2, label=n or "as predicted")
    for a, t in zip(ax[1:], ("Pressed across the fibres (dashed: with cooling)", "What matters (random cell 0)")):
        a.set(title=t, xlabel="compressive strain (%)", ylabel="compressive stress (MPa)", xlim=(0, None), ylim=(0, None))
        a.legend(fontsize=9, loc="lower right")
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=110)


if __name__ == "__main__":
    main()
