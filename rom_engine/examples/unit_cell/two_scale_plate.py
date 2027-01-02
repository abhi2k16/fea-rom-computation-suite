# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""A plate with a hole made of a fibre composite, computed on two scales ("FE2"): with the reduced cell and with full cells.

At every integration point of the plate sits a periodic cell (one fibre, 30 %, elasto-plastic matrix).  The plate is stretched
to 1 % and let go again.  Full FE2 solves a finite element cell at every point; the reduced FE2 uses
``rom_engine.ReducedCellMaterial`` (POD and empirical cubature, trained on nine straight strain paths).  A finer plate mesh is
then run with the reduced cell only.

Run: ``python two_scale_plate.py`` (about 15 minutes, most of it the full FE2).
"""
from __future__ import annotations

import copy
import os
import time

import numpy as np

import fea_engine as fea
from rom_engine import ReducedCell, ReducedCellMaterial, cell_snapshots

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

DIRECTIONS = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (0, 1, 1), (1, 0, -1), (0, 1, -1)]
AMPLITUDE = 0.05
FIBRE = fea.material.Material(E=500.0, nu=0.19)
CELL_MESH = fea.fibre_cell_mesh(0.3, "square", h=0.3)
HALF, RADIUS, STRETCH = 4.0, 1.0, 0.01                                       # half width, hole radius, applied strain
HISTORY = np.r_[np.linspace(0.2, 1.0, 6), [0.75, 0.5]] * STRETCH * HALF      # displacement of the top edge


def new_cell():
    mesh, phase = CELL_MESH
    matrix = fea.ViscoplasticMaterial(E=100.0, nu=0.3, curve=[(0, 0.5), (0.04, 0.7), (1, 2.62)])
    return fea.ViscoplasticCell(mesh, [matrix, FIBRE], phase)


def train(n_modes=20, n_points=100):
    data = []
    for d in DIRECTIONS:
        v = AMPLITUDE * np.array(d, float) / np.linalg.norm(d)
        data.append(cell_snapshots(new_cell(), np.linspace(0.1, 1, 10), strain=lambda t: [v[0] * t, v[1] * t, 0, v[2] * t, 0, 0]))
    W = np.hstack([w for w, _ in data])
    S = np.concatenate([s for _, s in data])
    return ReducedCell(new_cell(), W, S, n_modes=n_modes, n_points=n_points)


class FullCellMaterial:
    """A full finite element cell at every point: the reference.  The state is one committed cell per point."""

    def __init__(self):
        self.base = new_cell()
        self.C = self.base.tangent()
        self.C = 0.5 * (self.C + self.C.T)
        self.matrix = self.base.at[0]

    def virgin(self, N):
        return [self.base] * N, np.zeros(N)

    def update(self, eps, state, dt):
        cells, sig, T, p = [], np.empty_like(eps), np.empty((len(eps), 6, 6)), np.empty(len(eps))
        for i, (committed, e) in enumerate(zip(state[0], eps)):
            cell = copy.copy(committed)                                        # step() replaces its arrays, except p
            cell.p = committed.p.copy()
            sig[i] = cell.step(dt, strain=e)[1]
            T[i] = cell.tangent()
            p[i] = cell.p[self.matrix] @ cell.w[self.matrix] / cell.w[self.matrix].sum()
            cells.append(cell)
        return sig, T, (cells, p)


def quarter_plate(n_radial, n_angle, grading=1.6):
    """Eight-node quadrilaterals between the hole and the sides of a square quarter plate; ``n_angle`` even."""
    ni, nj = 2 * n_radial + 1, 2 * n_angle + 1
    number, nodes = -np.ones((ni, nj), int), []
    for j in range(nj):
        a = j / (nj - 1)
        theta = a * np.pi / 2
        inner = RADIUS * np.array([np.cos(theta), np.sin(theta)])
        outer = np.array([HALF, HALF * np.tan(theta)]) if a <= 0.5 else np.array([HALF * np.tan(np.pi / 2 - theta), HALF])
        for i in range(ni):
            if i % 2 and j % 2:
                continue                                                       # no node in the middle of an element
            s = (i / (ni - 1)) ** grading
            number[i, j] = len(nodes)
            nodes.append((1 - s) * inner + s * outer)
    at = [(0, 0), (2, 0), (2, 2), (0, 2), (1, 0), (2, 1), (1, 2), (0, 1)]
    elements = [[number[i + a, j + b] for a, b in at] for j in range(0, nj - 1, 2) for i in range(0, ni - 1, 2)]
    return np.array(nodes), np.array(elements)


def solve(material, n_radial, n_angle):
    """``(force on the top edge per step, plastic strain at the points, stresses, seconds, number of points)``."""
    nodes, elements = quarter_plate(n_radial, n_angle)
    left = np.flatnonzero(np.abs(nodes[:, 0]) < 1e-9)
    bottom = np.flatnonzero(np.abs(nodes[:, 1]) < 1e-9)
    top = np.flatnonzero(np.abs(nodes[:, 1] - HALF) < 1e-9)
    fixed = np.unique(np.r_[2 * left, 2 * bottom + 1, 2 * top + 1])
    on_top = np.isin(fixed, 2 * top + 1)
    structure = fea.ViscoplasticStructure((nodes, elements), [material], fixed, kind="plane strain", quad_order=2)
    force, start, largest = [], time.time(), 0.0
    for u in HISTORY:
        structure.step(1.0, displacement=np.where(on_top, u, 0.0), tol=1e-7)
        force.append(structure.reaction[2 * top + 1].sum())
        largest = max(largest, np.abs(structure.eps).max())
        print("  top edge at %.4f: force %.4f, %d iterations, %.0f s" % (u, force[-1], structure.iterations, time.time() - start), flush=True)
    print("  largest strain component at any point and step: %.4f (cells trained to %.2f)" % (largest, AMPLITUDE))
    return np.array(force), structure.p.copy(), structure.sig.copy(), time.time() - start, len(structure.p)


def main(coarse=(4, 4), fine=(10, 16)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    start = time.time()
    rom = train()
    setup = time.time() - start
    print("set-up of the reduced cell: %.0f s (%d modes, %d points; the full cell has %d points)" % (setup, rom.n_modes, rom.n_points,
                                                                                                    len(new_cell().w)))
    print("reduced FE2, coarse plate")
    f_r, p_r, s_r, t_r, n = solve(ReducedCellMaterial(rom), *coarse)
    print("full FE2, coarse plate")
    f_f, p_f, s_f, t_f, _ = solve(FullCellMaterial(), *coarse)
    print("reduced FE2, fine plate")
    f_fine, p_fine, _, t_fine, n_fine = solve(ReducedCellMaterial(rom), *fine)

    print("\ncoarse plate, %d points: reduced %.0f s, full %.0f s (%.0f times faster)" % (n, t_r, t_f, t_f / t_r))
    print("force: largest difference %.3f %% of the largest force" % (100 * np.abs(f_r - f_f).max() / np.abs(f_f).max()))
    print("stress at the points: largest difference %.2f %% of the largest stress" % (100 * np.abs(s_r - s_f).max() / np.abs(s_f).max()))
    print("plastic strain at the points: largest difference %.2f %% of its largest value (%.4f)" % (100 * np.abs(p_r - p_f).max() / p_f.max(), p_f.max()))
    print("fine plate, %d points, reduced: %.0f s" % (n_fine, t_fine))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    u = np.r_[0, HISTORY]
    ax[0].plot(u, np.r_[0, f_f], "k", lw=2.5, label="full FE2, %d points" % n)
    ax[0].plot(u, np.r_[0, f_r], "C1--", lw=1.8, label="reduced FE2, %d points" % n)
    ax[0].plot(u, np.r_[0, f_fine], "C0:", lw=1.8, label="reduced FE2, %d points" % n_fine)
    ax[0].set(xlabel="displacement of the top edge", ylabel="force", title="Load and unload")
    ax[0].legend(fontsize=8)
    ax[1].plot([0, p_f.max()], [0, p_f.max()], "0.6")
    ax[1].plot(p_f, p_r, "o", ms=4)
    ax[1].set(xlabel="full FE2", ylabel="reduced FE2", title="Mean plastic strain of the matrix at the points")
    nodes, elements = quarter_plate(*fine)
    structure_p = p_fine.reshape(len(elements), -1).mean(axis=1)
    c = elements[:, :4]
    tri = np.vstack([c[:, [0, 1, 2]], c[:, [0, 2, 3]]])
    m = ax[2].tripcolor(nodes[:, 0], nodes[:, 1], tri, facecolors=np.r_[structure_p, structure_p], cmap="inferno")
    ax[2].set_aspect("equal")
    ax[2].set_title("Plastic strain left after unloading, fine plate")
    fig.colorbar(m, ax=ax[2])
    fig.tight_layout()
    fig.savefig(os.path.splitext(os.path.abspath(__file__))[0] + ".png", dpi=130)


if __name__ == "__main__":
    main()
