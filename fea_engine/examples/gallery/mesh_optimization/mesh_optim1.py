# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
mesh_optim1.py -- Mesh optimization by ZZ1 energy error on an L-bracket.

An L-shaped plane-stress bracket is clamped on the left and loaded
along the top. The ZZ1 relative energy error (raw vs nodally recovered
stress) drives Rivara bisection toward the re-entrant corner.

Panel 1: ZZ1 indicator on the initial mesh.
Panel 2: ZZ1 indicator after optimize_mesh.
Panel 3: element count and global ZZ1 error versus iteration.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fea_engine import Material, D_plane_stress, Tri3PlaneStress, FESystem
from fea_engine.mesh import rectangle_mesh, weld_meshes
from fea_engine.mesh_optimization import (
    split_quads_to_tri3,
    zz1_error,
    make_zz1_criterion,
    optimize_mesh,
)

from _plot import plot_tris

OUT = Path(__file__).resolve().parent
STEEL = Material(E=2.1e11, nu=0.3, rho=7850.0)
THRESHOLD = 0.02


def l_bracket():
    A = rectangle_mesh(2.0, 0.8, 8, 3)
    B = rectangle_mesh(0.8, 1.2, 3, 5, x0=0.0, y0=0.8)
    return split_quads_to_tri3(weld_meshes(A, B))


def setup(fs, mesh):
    fs.fix_dofs(mesh.nodes_on_line(0, 0.0), [0, 1])
    top = mesh.nodes_on_line(1, 2.0)
    fs.add_nodal_force(top, 0, 8.0e4)


def zz1_on(mesh, D):
    fs = FESystem(mesh, Tri3PlaneStress(), sparse=False)
    fs.assemble_stiffness(D)
    setup(fs, mesh)
    U = fs.solve_static()
    err, err_e = zz1_error(mesh, Tri3PlaneStress(), D, U)
    return err, err_e


def main():
    D = D_plane_stress(STEEL)
    mesh0 = l_bracket()
    mesh1, hist = optimize_mesh(
        mesh0,
        make_zz1_criterion(setup, D, threshold=THRESHOLD, verbose=True),
        max_iter=5,
        fraction=0.3,
    )
    err0, e0 = zz1_on(mesh0, D)
    err1, e1 = zz1_on(mesh1, D)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), constrained_layout=True)
    vmax = max(float(e0.max()), float(e1.max()), 1e-16)
    plot_tris(
        axes[0], mesh0, e0, cmap="magma", vmin=0.0, vmax=vmax,
        title=f"Initial  error={100 * err0:.2f}%  ({len(mesh0.elements)} tris)",
        cbar_label="ZZ1 error_e",
    )
    plot_tris(
        axes[1], mesh1, e1, cmap="magma", vmin=0.0, vmax=vmax,
        title=f"Optimized  error={100 * err1:.2f}%  ({len(mesh1.elements)} tris)",
        cbar_label="ZZ1 error_e",
    )
    iters = [h["iteration"] for h in hist]
    nels = [h["n_elements"] for h in hist]
    # recompute global error on stored meshes (criterion already ran)
    gerr = []
    for h in hist:
        g, _ = zz1_on(h["mesh"], D)
        gerr.append(100.0 * g)
    ax = axes[2]
    ax.plot(iters, nels, "o-", color="steelblue", label="elements")
    ax.set_xlabel("iteration")
    ax.set_ylabel("elements", color="steelblue")
    ax2 = ax.twinx()
    ax2.plot(iters, gerr, "s--", color="C3", label="ZZ1 %")
    ax2.set_ylabel("global ZZ1 error (%)", color="C3")
    ax.set_title("Refinement history")
    ax.grid(True, alpha=0.3)
    ax.set_xticks(iters)

    fig.suptitle("Mesh optimization — ZZ1 on an L-bracket (fea_engine)", fontsize=12)
    out = OUT / "mesh_optim1.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out.name}")
    print(
        f"CHECK  ZZ1 {100 * err0:.3f}% -> {100 * err1:.3f}%;  "
        f"elements {len(mesh0.elements)} -> {len(mesh1.elements)};  "
        f"converged={hist[-1]['converged']}"
    )


if __name__ == "__main__":
    main()
