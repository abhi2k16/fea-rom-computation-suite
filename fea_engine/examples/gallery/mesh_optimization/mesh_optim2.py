# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
mesh_optim2.py -- Mesh optimization by ZZ1 energy error on a cantilever.

A coarse Tri3 cantilever in plane stress is refined from the ZZ1
indicator (bending error concentrates at the root). Tip deflection is
compared with Euler-Bernoulli PL^3/(3EI).

Panel 1: ZZ1 indicator on the coarse mesh.
Panel 2: refined mesh, same scale.
Panel 3: tip deflection versus iteration against beam theory.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fea_engine import Material, D_plane_stress, Tri3PlaneStress, FESystem
from fea_engine.mesh import rectangle_mesh
from fea_engine.mesh_optimization import (
    split_quads_to_tri3,
    zz1_error,
    make_zz1_criterion,
    optimize_mesh,
)

from _plot import plot_tris

OUT = Path(__file__).resolve().parent
STEEL = Material(E=2.1e11, nu=0.3, rho=7850.0)
L, H = 10.0, 1.0
P_TOTAL = -5.0e4
I = H ** 3 / 12.0
DELTA_EB = P_TOTAL * L ** 3 / (3.0 * STEEL.E * I)
THRESHOLD = 0.03


def setup(fs, mesh):
    fs.fix_dofs(mesh.nodes_on_line(0, 0.0), [0, 1])
    tip = mesh.nodes_on_line(0, L)
    for n in tip:
        fs.F[fs._global_dofs([n])[1]] += P_TOTAL / len(tip)


def solve(mesh, D):
    fs = FESystem(mesh, Tri3PlaneStress(), sparse=False)
    fs.assemble_stiffness(D)
    setup(fs, mesh)
    U = fs.solve_static()
    err, err_e = zz1_error(mesh, Tri3PlaneStress(), D, U)
    tip = mesh.nodes_on_line(0, L)
    tip_uy = U[fs._global_dofs(tip)[1]].mean()
    return err, err_e, tip_uy


def main():
    D = D_plane_stress(STEEL)
    mesh0 = split_quads_to_tri3(rectangle_mesh(L, H, 12, 3))
    mesh1, hist = optimize_mesh(
        mesh0,
        make_zz1_criterion(setup, D, threshold=THRESHOLD, verbose=True),
        max_iter=5,
        fraction=0.3,
    )
    err0, e0, uy0 = solve(mesh0, D)
    err1, e1, uy1 = solve(mesh1, D)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6), constrained_layout=True)
    vmax = max(float(e0.max()), float(e1.max()), 1e-16)
    plot_tris(
        axes[0], mesh0, e0, cmap="plasma", vmin=0.0, vmax=vmax,
        title=f"Initial  ZZ1={100 * err0:.2f}%",
        cbar_label="ZZ1 error_e",
    )
    plot_tris(
        axes[1], mesh1, e1, cmap="plasma", vmin=0.0, vmax=vmax,
        title=f"Optimized  ZZ1={100 * err1:.2f}%",
        cbar_label="ZZ1 error_e",
    )
    uys = []
    for h in hist:
        _, _, uy = solve(h["mesh"], D)
        uys.append(uy * 1000.0)
    axes[2].axhline(
        DELTA_EB * 1000.0, color="k", ls="--", lw=1,
        label=f"Euler-Bernoulli {DELTA_EB * 1000:.3f} mm",
    )
    axes[2].plot(
        [h["iteration"] for h in hist], uys, "o-", color="steelblue",
        label="FE tip (Tri3)",
    )
    axes[2].set_xlabel("iteration")
    axes[2].set_ylabel("tip deflection (mm)")
    axes[2].set_title("Tip vs beam theory")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Mesh optimization — ZZ1 on a cantilever (fea_engine)", fontsize=12)
    out = OUT / "mesh_optim2.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out.name}")
    rel0 = abs(uy0 - DELTA_EB) / abs(DELTA_EB)
    rel1 = abs(uy1 - DELTA_EB) / abs(DELTA_EB)
    print(
        f"CHECK  tip rel. diff {100 * rel0:.2f}% -> {100 * rel1:.2f}% "
        f"(EB {DELTA_EB * 1000:.3f} mm);  "
        f"ZZ1 {100 * err0:.3f}% -> {100 * err1:.3f}%;  "
        f"elements {len(mesh0.elements)} -> {len(mesh1.elements)}"
    )


if __name__ == "__main__":
    main()
