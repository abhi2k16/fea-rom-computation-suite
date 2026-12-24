# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ply_strength.py -- why does a T700/LY556 ply break where it does, and why is its shear loop so wide?

  python ply_strength.py        writes ply_strength.png     (~3 min)

Unit cell with elastic fibres, the LY556 epoxy model fitted to epoxy tests only (glassy_polymer_validation.py) and a fibre bond that
can open, slide and rub.  A curve counts as broken at the first load drop of 2% or when the epoxy reaches its own strength, 74.5 MPa,
measured with the pressure-dependent stress of the epoxy model (mean of the most loaded 2% of the epoxy).

Measured (Koch et al. 2019, Table 1): 36.2 +- 5.3 MPa across the fibres, 52.2 +- 5.4 MPa in shear; loop area 2.37 MPa%.
Nominal data: fibre radius 3.5 um, regular hexagonal packing.  Bond toughness is unknown; 2 and 5 J/m2 are typical orders of magnitude.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
from pathlib import Path

import numpy as np

import ly556_validation as ly
from fea_engine import Bond, BondedCell, fibre_cell_mesh
from glassy_polymer_validation import material

EPOXY, STRENGTH = material("LY556"), 74.5
MESH, PHASE = fibre_cell_mesh(ly.FIBRES, "hexagonal", h=1.05, radius=3.5)          # um, MPa, s
PERFECT = Bond(1e3, 1e3, 100.0, 1e5)


def pull(bond, component, end=0.03, steps=90, rate=1e-4):
    """Strain, stress and epoxy driving stress until the ply counts as broken; also the reason."""
    c, k = BondedCell(MESH, [EPOXY, ly.T700], PHASE, bond), PHASE == 0
    w = c.w.reshape(c.shape).sum(axis=1)[k]
    r, out = rate * (2 if component > 2 else 1), [(0.0, 0.0, 0.0)]
    for e in np.linspace(0, end, steps + 1)[1:]:
        try:
            c.step(e / r - c.time, strain=np.where(np.arange(6) == component, e, np.nan), tol=1e-7, cutbacks=6)
        except RuntimeError:
            return np.array(out), "drop"
        s = EPOXY.driving_stress(c.element_stress()[k])
        j = np.argsort(-s)
        j = j[:np.searchsorted(np.cumsum(w[j]), 0.02 * w.sum()) + 1]
        out.append((e, c.stress[component], np.average(s[j], weights=w[j])))
        if c.stress[component] < 0.98 * max(o[1] for o in out):
            return np.array(out), "bond"
        if out[-1][2] >= STRENGTH:
            return np.array(out), "epoxy"
    return np.array(out), "not broken"


def loop(bond, f=6.0, cycles=4, k=24):
    c, out = BondedCell(MESH, [EPOXY, ly.T700], PHASE, bond), []
    for t in np.r_[0, np.linspace(0, cycles / f, k * cycles + 1) + 1 / f]:
        s = 20.3 - 16.55 * np.cos(2 * np.pi * f * t)
        c.step(max(t - c.time, 0.0), stress=[0, 0, 0, 0, s, 0], tol=1e-7)
        out.append((100 * c.strain[4], s))
    g, s = np.array(out)[-k - 1:].T
    return g, s, abs(np.trapezoid(s, g)), np.average(c.damage, weights=c.bond_weight)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.9), layout="constrained")
    v = 0.5                                                                    # s, helps convergence when the bond breaks
    cases = {"perfect bond": (PERFECT, "0.3"), "N = S = 33 MPa, 2 J/m2": (Bond(33, 33, 2, 1e5, 0, v), "#d1495b"), "N = 33, S = 99 MPa, 2 J/m2": (Bond(33, 99, 2, 1e5, 0, v), "#2a788e")}
    for name, (bond, col) in cases.items():
        for i, comps in ((0, (0, 1)), (1, (4,))):
            for comp in comps:
                o, why = pull(bond, comp)
                print("%-28s %-20s %.1f MPa at %.2f%% strain (%s)" % (name, {0: "across, x", 1: "across, y", 4: "shear"}[comp], o[:, 1].max(), 100 * o[np.argmax(o[:, 1]), 0], why), flush=True)
                ax[i].plot(100 * o[:, 0], o[:, 1], "--" if comp == 1 else "-", color=col, label=name + ("" if i else ", pull along %s" % "xy"[comp]))
                ax[i].plot(100 * o[-1, 0], o[-1, 1], "x", color=col)
    for i, (m, s, title) in enumerate(((36.2, 5.3, "Pull across the fibres"), (52.2, 5.4, "Shear along the fibres"))):
        ax[i].axhspan(m - s, m + s, color="0.88", label="measured strength")
        ax[i].set(title=title, xlabel="strain (%)", ylabel="stress (MPa)", xlim=(0, None), ylim=(0, None))
    print("shear strength against the sliding strength of the bond (N = 33 MPa, 5 J/m2):")
    for S in (33, 50, 66):
        o, why = pull(Bond(33, S, 5, 1e5, 0, v), 4, steps=60)
        print("   S = %d MPa: %.1f MPa (%s)" % (S, o[:, 1].max(), why), flush=True)
    end = ly.LOOP_ENDS
    for j in (1, 2):
        ax[2].plot(np.r_[end[0, 0], ly.LOOP[:, 0], end[1, 0]] - end[0, 0], np.r_[end[0, 1], ly.LOOP[:, j], end[1, 1]], color="0.3", label="test" if j == 1 else None)
    for name, bond, col in (("perfect bond", PERFECT, "0.6"), ("S = 45 MPa, friction 0.4", Bond(33, 45, 5, 1e5, 0.4, 1e-4), "#2a788e")):
        g, s, area, d = loop(bond)
        print("loop at 6 Hz, %s: area %.2f MPa%% (test 2.37), broken share of the bond %.2f" % (name, area, d), flush=True)
        ax[2].plot(g - g.min(), s, "--" if d > 0 else "-", color=col, label=name)
    ax[2].set(title="Cyclic shear, 6 Hz", xlabel="shear strain from the lower turning point (%)", ylabel="shear stress (MPa)")
    for a in ax:
        a.legend(fontsize=8.5)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=110)


if __name__ == "__main__":
    main()
