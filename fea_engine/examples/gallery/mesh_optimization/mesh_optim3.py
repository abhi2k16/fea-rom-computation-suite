# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
mesh_optim3.py -- Mesh optimization by ZZ1 energy error on a plate with a hole.

A rectangular plate with a circular hole is pulled in tension. Stress
concentrates at the hole; ZZ1 marking plus Rivara bisection puts new
elements there.

Panel 1: ZZ1 indicator on the initial triangulation.
Panel 2: indicator on the optimized mesh.
Panel 3: von Mises on the optimized mesh.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fea_engine import Material, D_plane_stress, Tri3PlaneStress, FESystem
from fea_engine.adaptivity import element_stresses
from fea_engine.mesh import hole_in_rectangle_mesh
from fea_engine.mesh_optimization import (
    split_quads_to_tri3,
    zz1_error,
    make_zz1_criterion,
    optimize_mesh,
)

from _plot import plot_tris

OUT = Path(__file__).resolve().parent
STEEL = Material(E=2.1e11, nu=0.3, rho=7850.0)
LX, LY, R = 4.0, 2.0, 0.35
TRACTION = 1.0e7
THRESHOLD = 0.015


def setup(fs, mesh):
    left = mesh.nodes_on_line(0, 0.0)
    right = mesh.nodes_on_line(0, LX)
    fs.fix_dofs(left, [0])
    mid = left[np.argmin(np.abs(mesh.nodes[left, 1] - LY / 2.0))]
    fs.fix_dofs([mid], [1])
    right_sorted = right[np.argsort(mesh.nodes[right, 1])]
    pairs = [
        (int(right_sorted[i]), int(right_sorted[i + 1]))
        for i in range(len(right_sorted) - 1)
    ]
    fs.add_consistent_edge_load(pairs, 0, traction=TRACTION, thickness=1.0)


def solve(mesh, D):
    fs = FESystem(mesh, Tri3PlaneStress(), sparse=False)
    fs.assemble_stiffness(D)
    setup(fs, mesh)
    U = fs.solve_static()
    err, err_e = zz1_error(mesh, Tri3PlaneStress(), D, U)
    sig = element_stresses(mesh, Tri3PlaneStress(), D, U)
    sx, sy, txy = sig[:, 0], sig[:, 1], sig[:, 2]
    vm = np.sqrt(sx ** 2 - sx * sy + sy ** 2 + 3.0 * txy ** 2)
    return err, err_e, vm


def main():
    D = D_plane_stress(STEEL)
    mesh0 = split_quads_to_tri3(
        hole_in_rectangle_mesh(LX, LY, (LX / 2.0, LY / 2.0), R, nr=2, ntheta=6)
    )
    mesh1, hist = optimize_mesh(
        mesh0,
        make_zz1_criterion(setup, D, threshold=THRESHOLD, verbose=True),
        max_iter=4,
        fraction=0.3,
    )
    err0, e0, _ = solve(mesh0, D)
    err1, e1, vm1 = solve(mesh1, D)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7), constrained_layout=True)
    vmax = max(float(e0.max()), float(e1.max()), 1e-16)
    plot_tris(
        axes[0], mesh0, e0, cmap="inferno", vmin=0.0, vmax=vmax,
        title=f"Initial  ZZ1={100 * err0:.2f}%  ({len(mesh0.elements)} tris)",
        cbar_label="ZZ1 error_e",
    )
    plot_tris(
        axes[1], mesh1, e1, cmap="inferno", vmin=0.0, vmax=vmax,
        title=f"Optimized  ZZ1={100 * err1:.2f}%  ({len(mesh1.elements)} tris)",
        cbar_label="ZZ1 error_e",
    )
    plot_tris(
        axes[2], mesh1, vm1 / 1e6, cmap="viridis",
        title="Optimized von Mises (MPa)",
        cbar_label="MPa",
    )

    fig.suptitle(
        "Mesh optimization — ZZ1 on a plate with a hole (fea_engine)",
        fontsize=12,
    )
    out = OUT / "mesh_optim3.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out.name}")
    print(
        f"CHECK  ZZ1 {100 * err0:.3f}% -> {100 * err1:.3f}%;  "
        f"elements {len(mesh0.elements)} -> {len(mesh1.elements)};  "
        f"max von Mises {vm1.max() / 1e6:.1f} MPa;  "
        f"converged={hist[-1]['converged']}"
    )


if __name__ == "__main__":
    main()
