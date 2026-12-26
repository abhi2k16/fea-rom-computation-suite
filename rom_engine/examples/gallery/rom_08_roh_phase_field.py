# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
rom_08_roh_phase_field.py -- Example Gallery: reduced-order homogenization with a matrix phase field.

Panel 1: homogeneous epoxy, AT2, against the closed-form bar response.
Panel 2: square fibre cell after transverse tension: matrix damage (one partition per phase).
Panel 3: ply stress-strain across the fibres, 1 vs 4 matrix partitions, and the elastic slope.

The full-order cell is ``fea_engine.UnitCell``; the reduced model is ``rom_engine.roh_phase_field``.
Printed: homogeneous peak relative to the closed form; ply stiffness vs UnitCell; matrix damage.
About 15 seconds.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fea_engine.homogenization import UnitCell, fibre_cell_mesh, orthotropic_solid
from fea_engine.material import D_solid3d, Material
from fea_engine.mesh import rectangle_mesh
from fea_engine.phase_field import analytic_homogeneous_response
from rom_engine.roh_phase_field import ROHPhaseFieldCell, split_matrix_partitions

HERE = os.path.dirname(os.path.abspath(__file__))
EPOXY = Material(3.5, 0.35)
CARBON = orthotropic_solid(230.0, 15.0, 15.0, 15.0, 15.0, 5.7, 0.2, 0.2, 0.3, axis="z")
GC, ELL = 1e-4, 0.05


def _solved(mesh, phases, phase=None):
    cell = UnitCell(mesh, phases, phase)
    cell.solve()
    return cell


def homogeneous():
    return ROHPhaseFieldCell.from_cell(_solved(rectangle_mesh(1, 1, 2, 2), EPOXY), GC, ELL, model="AT2")


def ply_cell(n_matrix=1):
    mesh, phase = fibre_cell_mesh(0.5, "square", h=0.28, quadratic=False)
    cell = _solved(mesh, [EPOXY, CARBON], phase)
    part = split_matrix_partitions(mesh, phase, n_matrix=n_matrix, seed=0)
    return ROHPhaseFieldCell.from_cell(cell, GC, ELL, partition=part, model="AT1")


def transverse(pfm, e):
    """Uniaxial stress across the fibres: prescribe ε_xx, keep shears at 0, σ_yy = σ_zz = 0."""
    E = np.full(6, np.nan)
    E[0], E[3], E[4], E[5] = e, 0.0, 0.0, 0.0
    return pfm.step(E, stress=np.zeros(6))


def main():
    Ep = D_solid3d(EPOXY)[0, 0]
    e = np.linspace(0, 0.04, 21)
    pfm = homogeneous()
    sig = np.array([pfm.step(np.r_[ei, 0, 0, 0, 0, 0])[1][0] for ei in e])
    ref, dref = analytic_homogeneous_response(e, Ep, GC, ELL, "AT2")
    print("homogeneous AT2: max |sigma/closed-form - 1| = %.2e" % np.max(np.abs(sig[1:] / ref[1:] - 1)))

    one = ply_cell(1)
    C = one.roh.C_eff
    print("elastic C_eff xx, zz (GPa): %.3f, %.3f (UnitCell %.3f, %.3f)" % (C[0, 0], C[2, 2], one.roh.cell.C_eff[0, 0], one.roh.cell.C_eff[2, 2]))
    et = np.linspace(0, 0.035, 15)
    s1 = np.array([transverse(one, ei)[1][0] for ei in et])
    print("one matrix partition: damage matrix %.3f, fibre %.3f; sigma_xx at 3.5%% = %.4f GPa" %
          (one.damage[one.damaging].mean(), one.damage[~one.damaging].mean(), s1[-1]))
    loc = one.fields()

    four = ply_cell(4)
    s4 = np.array([transverse(four, ei)[1][0] for ei in et])
    print("four matrix partitions: damage min/max %.3f / %.3f; sigma_xx at 3.5%% = %.4f GPa" %
          (four.damage[four.damaging].min(), four.damage[four.damaging].max(), s4[-1]))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.9), layout="constrained")
    ax[0].plot(e, ref, color="0.55", lw=3, label="closed form")
    ax[0].plot(e, sig, "o", ms=4, color="#2a788e", label="ROH-PFM")
    ax[0].set(xlabel="strain", ylabel="stress (GPa)", title="Homogeneous epoxy, AT2")
    ax[0].legend()

    cell = one.roh.cell
    tri = cell.elements[:, :3]
    im = ax[1].tripcolor(cell.nodes[:, 0], cell.nodes[:, 1], tri, facecolors=loc["damage"], cmap="magma", vmin=0, vmax=1)
    ax[1].set(aspect="equal", title="Matrix damage, square packing", xlabel="x (fibre radii)", ylabel="y")
    plt.colorbar(im, ax=ax[1], shrink=0.85)

    ax[2].plot(et, C[0, 0] * et, ":", color="0.5", label="elastic")
    ax[2].plot(et, s1, color="#2a788e", label="1 matrix partition")
    ax[2].plot(et, s4, "--", color="#d1495b", label="4 matrix partitions")
    ax[2].set(xlabel="transverse strain", ylabel="stress (GPa)", title="Ply across the fibres, AT1")
    ax[2].legend()
    fig.savefig(os.path.join(HERE, "rom_08_roh_phase_field.png"), dpi=110)


if __name__ == "__main__":
    main()
