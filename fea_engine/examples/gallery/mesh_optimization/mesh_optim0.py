# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
mesh_optim0.py -- Mesh optimization by element quality.

A structured triangle mesh of a rectangle is deliberately spoiled by
moving interior nodes, then optimize_mesh() bisects the worst-aspect
triangles for a few Rivara passes. New nodes are edge midpoints, so
this does not relocate the spoiled vertices — quality rises as slivers
are split. No finite-element solve: the criterion is geometric.

Panel 1: quality on the perturbed mesh.
Panel 2: quality after Rivara bisection.
Panel 3: quality histograms before and after.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fea_engine.mesh import rectangle_mesh
from fea_engine.mesh_optimization import (
    split_quads_to_tri3,
    perturb_interior_nodes,
    element_quality,
    make_quality_criterion,
    optimize_mesh,
)

from _plot import plot_tris

OUT = Path(__file__).resolve().parent
QUALITY = 0.80
RATIO = 1.0   # run a fixed number of passes; slivers from moved nodes do not all vanish


def main():
    mesh0 = perturb_interior_nodes(
        split_quads_to_tri3(rectangle_mesh(2.0, 1.0, 10, 5)),
        amplitude=0.25,
        rng=4,
    )
    q0 = element_quality(mesh0)
    mesh1, hist = optimize_mesh(
        mesh0,
        make_quality_criterion(criteria="aspect", quality=QUALITY, ratio=RATIO),
        max_iter=3,
        fraction=0.5,
        verbose=True,
    )
    q1 = element_quality(mesh1)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)
    plot_tris(
        axes[0], mesh0, q0, cmap="RdYlGn", vmin=0.4, vmax=1.0,
        title=f"Perturbed  ({len(mesh0.elements)} tris)",
        cbar_label="aspect quality",
    )
    plot_tris(
        axes[1], mesh1, q1, cmap="RdYlGn", vmin=0.4, vmax=1.0,
        title=f"Optimized  ({len(mesh1.elements)} tris)",
        cbar_label="aspect quality",
    )
    bins = np.linspace(0.4, 1.0, 13)
    axes[2].hist(q0, bins=bins, alpha=0.55, color="C3", label="before")
    axes[2].hist(q1, bins=bins, alpha=0.55, color="C2", label="after")
    axes[2].axvline(QUALITY, color="k", ls="--", lw=1, label=f"target {QUALITY}")
    axes[2].set_xlabel("aspect quality")
    axes[2].set_ylabel("elements")
    axes[2].set_title("Quality histogram")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Mesh optimization — quality criterion (fea_engine)", fontsize=12)
    out = OUT / "mesh_optim0.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out.name}")
    frac0 = float(np.mean(q0 >= QUALITY))
    frac1 = float(np.mean(q1 >= QUALITY))
    print(
        f"CHECK  mean quality {q0.mean():.3f} -> {q1.mean():.3f};  "
        f"fraction >= {QUALITY}: {100 * frac0:.1f}% -> {100 * frac1:.1f}%;  "
        f"elements {len(mesh0.elements)} -> {len(mesh1.elements)};  "
        f"converged={hist[-1]['converged']}"
    )


if __name__ == "__main__":
    main()
