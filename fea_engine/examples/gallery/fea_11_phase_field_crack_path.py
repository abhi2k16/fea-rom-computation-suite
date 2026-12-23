# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
fea_11_phase_field_crack_path.py -- Example Gallery: cracks that choose their own path, `run_sent` (AT2 phase field, spectral split,
coupled Newton solver) on the single-edge-notched plate.

Panels 1, 2: damage field for a plate pulled apart (the crack runs straight on) and for a plate sheared (it turns downwards).
             No crack path is prescribed in either case.
Panel 3: load-displacement curves with the peak loads of the Griffith (sharp crack) reference on the same mesh.
Printed: peak load / Griffith load and the crack end point.  Takes about 2 minutes.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fea_engine.phase_field_benchmarks import crack_path, run_sent

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
    titles = {"tension": "Pulled apart: straight crack", "shear": "Sheared: the crack turns"}
    colors = {"tension": "#2a788e", "shear": "#d1495b"}
    for x, load in zip(ax, titles):
        rec, c, m = run_sent(40, load, solver="monolithic")
        q = m.elems
        tri = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        im = x.tripcolor(m.nodes[:, 0], m.nodes[:, 1], tri, m.d, shading="gouraud", cmap="inferno", vmin=0, vmax=1)
        x.plot([0, 0.5], [0.5, 0.5], color="white", lw=2)
        x.annotate("notch", (0.2, 0.53), color="white", fontsize=9)
        x.set(aspect="equal", title=titles[load], xlabel="x (mm)", ylabel="y (mm)")
        path = crack_path(m)[0]
        end = path[np.argmax(path[:, 0])] if load == "tension" else path[np.argmin(path[:, 1])]
        r = rec.results
        print("%s: peak load %.3f kN/mm, %.2f of the Griffith load; crack reaches (%.2f, %.2f) mm" % (
            load, r["peak_force"], r["peak_force_over_griffith"], *end))
        ax[2].plot(1e3 * np.asarray(c["amp"]), c["force"], color=colors[load], label=load)
        ax[2].axhline(r["peak_force"] / r["peak_force_over_griffith"], color=colors[load], ls=":", lw=1.2, label="Griffith load, " + load)
    fig.colorbar(im, ax=ax[1], label="damage d (1 = broken)", shrink=0.85)
    ax[2].set(xlabel="displacement (um)", ylabel="load (kN per mm width)", title="Load curves and sharp-crack reference")
    ax[2].legend(fontsize=9)
    fig.savefig(os.path.join(HERE, "fea_11_phase_field_crack_path.png"), dpi=130)


if __name__ == "__main__":
    main()
