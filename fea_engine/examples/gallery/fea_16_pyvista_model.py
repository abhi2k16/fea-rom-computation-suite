# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
fea_16_pyvista_model.py -- Example Gallery: structural PyVista plots (fea_engine.visualization; needs
``pip install fea_engine[viz]``). Formulation-aware displacement, load/support glyphs, a line probe and an
iso-surface -- written against this package's own Mesh / FESystem objects, not against another FE library.

  1. Beam2DEulerBernoulli cantilever: deformed shape (tubes). Tip deflection is the Euler-Bernoulli value
     P L^3 / (3 E I) to machine precision (cubic Hermite).
  2. Plane-stress cantilever: mesh with supports and loads; von Mises along the mid-height line (the probe of a
     linear field x on a box is also printed, recovering x).
  3. Hex8 box: iso-surfaces of the nodal x-coordinate at mid-span; the cut lies on x = L/2.

On a headless Linux machine run under a virtual display:  xvfb-run -a python fea_16_pyvista_model.py
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import os

import numpy as np

from fea_engine import (Beam2DEulerBernoulli, D_plane_stress, EI_beam, FESystem, Material, Quad4PlaneStress,
                        Section)
from fea_engine.mesh import box_mesh, line_mesh, rectangle_mesh
from fea_engine.visualization import (contour_field, plot_deformed, plot_isosurface, plot_model, plot_over_line,
                                     sample_over_line)

HERE = os.path.dirname(os.path.abspath(__file__))
E, NU, RHO = 210e9, 0.3, 7800.0
MAT = Material(E=E, nu=NU, rho=RHO)


def beam_cantilever(L=1.0, P=-1000.0, n=10):
    sec = Section(A=8.0e-4, I=1.667e-7)
    m = line_mesh(L, n)
    s = FESystem(m, Beam2DEulerBernoulli())
    s.assemble_stiffness(EI_beam(MAT, sec))
    s.fix_dofs([0], [0, 1])
    s.add_nodal_force([len(m.nodes) - 1], 0, P)
    U = s.solve_static()
    tip = U[2 * (len(m.nodes) - 1)]
    ref = P * L ** 3 / (3 * E * sec.I)
    return m, s, U, tip, ref


def plate_cantilever(L=4.0, H=1.0, t=0.1, P=-2.0e4, nx=32, ny=8):
    m = rectangle_mesh(L, H, nx, ny)
    s = FESystem(m, Quad4PlaneStress(), thickness=t)
    s.assemble_stiffness(D_plane_stress(MAT), thickness=t)
    s.fix_dofs(m.nodes_on_line(0, 0.0), [0, 1])
    tip = np.where(np.abs(m.nodes[:, 0] - L) < 1e-9)[0]
    s.add_nodal_force(tip, 1, P)
    U = s.solve_static()
    return m, s, U, P


def main():
    m1, s1, U1, tip, ref = beam_cantilever()
    plot_deformed(s1, U1, scale="auto",
                  title=f"Beam2DEulerBernoulli cantilever (tip {tip:.4e} m)",
                  screenshot=os.path.join(HERE, "fea_16_beam_deformed.png"), show=False, window_size=(1000, 360))
    print(f"1-D beam: tip {tip:.6e} m, Euler-Bernoulli {ref:.6e} m, "
          f"match {np.isclose(tip, ref, rtol=1e-6)}")

    m2, s2, U2, P = plate_cantilever()
    vm = s2.von_mises(U2)
    plot_model(s2, U=U2, field=vm, component="von_mises", scale="auto",
               title="plane-stress cantilever: von Mises, supports and tip load",
               screenshot=os.path.join(HERE, "fea_16_model_bcs.png"), show=False, window_size=(1100, 450))
    a = (0.0, 0.5, 0.0)
    b = (4.0, 0.5, 0.0)
    fig, ax, probe = plot_over_line(s2, vm, a, b, n_samples=81, U=U2, component="von_mises",
                                    ylabel="von Mises [Pa]", title="von Mises along mid-height",
                                    screenshot=os.path.join(HERE, "fea_16_probe_vm.png"), show=False)
    print(f"2-D plate: {len(m2.nodes)} nodes; mid-height von Mises {probe['values'].min():.3e} .. "
          f"{probe['values'].max():.3e} Pa; applied Fy {P:.3e} N")

    box = box_mesh(2.0, 1.0, 1.0, 8, 4, 4)
    x = box.nodes[:, 0]
    data = sample_over_line(box, x, (0.0, 0.5, 0.5), (2.0, 0.5, 0.5), n_samples=21)
    print(f"box probe of x: max |sampled - x| = {np.max(np.abs(data['values'] - data['points'][:, 0])):.2e}")
    iso = contour_field(box, x, 1.0)
    area = float(iso.compute_cell_sizes()["Area"].sum())
    plot_isosurface(box, x, [0.5, 1.0, 1.5], title="iso-surfaces of x on a 2 x 1 x 1 box",
                    screenshot=os.path.join(HERE, "fea_16_isosurface.png"), show=False, window_size=(900, 650))
    print(f"iso-surface x = 1: area {area:.4f} (cross-section 1.0000)")
    print("Saved fea_16_beam_deformed.png, fea_16_model_bcs.png, fea_16_probe_vm.png, fea_16_isosurface.png")


if __name__ == "__main__":
    main()
