# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
materials_meshes.py -- geometry and meshes of the problems in Chapters 3, 4, 5, 8 to 11 (ch17 to ch20) and 19 (ch21), 17 (ch13), drawn with fea_engine.visualization.

The meshes are those of the computations.  Writes figures/ch17_meshes.pdf ... ch21_meshes.pdf and tables/numbers_ch17_meshes.tex ... .
Run from the repository root (PyVista needs a display; without one use xvfb-run); arguments select chapters:
    PYTHONPATH=fea_engine/src xvfb-run -a python packages_book/book_v4/scripts/materials_meshes.py [ch03 ch04 ch05 ch17 ch18 ch19 ch20 ch21 ch13]
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import print_text  # noqa: F401  (no text below 7.5 pt in print)

BOOK = Path(__file__).resolve().parents[1]
EX = BOOK.parents[1] / "fea_engine" / "examples"
sys.path[:0] = [str(BOOK / "scripts"), str(EX / "delamination_3d"), str(EX / "phase_field_3d")]

from fea_engine import visualization as viz
from fea_engine.homogenization import fibre_cell_mesh
from fea_engine.mesh import Mesh
from mesh_pictures import (CRACK, FRAME, INK, LEVER, LOWER, PLATE, PLIES, RED, RESIN_C, STEEL, UPPER, Picture, arrow, by_size, coloured,
                           flat_view, measure, pointer, show)

NUM = {}


def num(k, v):
    NUM[k] = str(v)


def count(n):
    return "{:,}".format(int(n)).replace(",", "\\,")


def save(fig, name):
    fig.savefig(BOOK / "figures" / name, bbox_inches="tight", dpi=250); plt.close(fig)


def outline(mesh2d, elements):
    s = viz.to_pyvista(Mesh(mesh2d.nodes, elements, 2)).extract_surface(algorithm="dataset_surface")
    return s, s.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False)


# ---------------------------------------------------------------- Chapter 8
def ch17():
    """Cells, plies and layers of the chapter on homogenization."""
    import real_materials
    real_materials.main(["cells"])
    for k, m in (("Hex", fibre_cell_mesh(0.59, "hexagonal")), ("Random", fibre_cell_mesh(0.59, "random", n_fibres=30, seed=3, h=0.2)), ("Hole", fibre_cell_mesh(np.pi * 0.36 / 4, "square", h=0.1, hole=True))):
        num("choMesh" + k, count(len(m[0].elements)))


# ---------------------------------------------------------------- Chapter 9
def ch18():
    """Bolted joint cut open, the computed quarter and the thick tube."""
    import ch18_assets as c18
    import fea_15_viscoplasticity as g15
    import real_materials
    real_materials.main(["bolt"]); num("ctmMeshJoint", count(len(c18.joint_mesh()[1]))); num("ctmMeshTube", count(len(g15.ring(1.0, 2.0, 8, 5)[0][1])))


# ---------------------------------------------------------------- Chapter 10
def ch19():
    import ch19_assets as c19
    import curved_fronts as cf
    fig, ax = plt.subplots(2, 3, figsize=(9.8, 5.2), layout="constrained"); up = lambda x: x[:, [0, 2, 1]] * [1, 1, -1]              # thickness upwards
   
    b = c19.Beam("dcb", 0.25); x, el = up(b.x), b.f.solid.elems; y = x[el].mean(axis=1)[:, 1]; H = c19.H; num("cczMeshBeam", count(len(el)))
    # upper row: geometry
    pic = Picture((1300, 1000)); pic.pl.add_mesh(pv.Box((0, 60, H, 2 * H, -1, 0)), color=UPPER); pic.pl.add_mesh(pv.Box((0, 60, 0, H, -1, 0)), color=LOWER); pic.pl.add_mesh(pv.Box((0, 25, H - 0.06, H + 0.06, -1.01, 0.01)), color=RED); pic.pl.add_mesh(pv.Box((60, 62, -3, 2 * H + 3, -3, 2)), color=STEEL)
    arrow(pic, (0.5, 2 * H + 9, -0.5), (0, 1, 0), 8); arrow(pic, (0.5, -9, -0.5), (0, -1, 0), 8); pic.view((0.25, 0.3, 1.0)); show(ax[0, 0], pic, "Model beam", pad=(20, 20, 20, 110)); measure(ax[0, 0], pic, (0, -11, 0), (60, -11, 0), "60 mm", (0, 45)); measure(ax[0, 0], pic, (3, -3, 0), (25, -3, 0), "crack 25 mm", (60, 48), RED)
    pic = Picture((1300, 1000)); pic.pl.add_mesh(pv.Box((0, 55, H, 2 * H, -20, 0)), color=UPPER); pic.pl.add_mesh(pv.Box((0, 55, 0, H, -20, 0)), color=LOWER); pic.pl.add_mesh(pv.Box((0, 25, H - 0.06, H + 0.06, -20.02, 0.02)), color=RED); pic.pl.add_mesh(pv.Box((55, 57, -3, 2 * H + 3, -22, 2)), color=STEEL)
    for z in (-3, -10, -17):
        arrow(pic, (0.5, 2 * H + 9, z), (0, 1, 0), 8)
    arrow(pic, (0.5, -9, -0.5), (0, -1, 0), 8); pic.view((-0.55, 0.6, 1.0)); show(ax[0, 1], pic, "Beam 20 mm wide", pad=(60, 20, 20, 20)); measure(ax[0, 1], pic, (-3, 0, 0), (-3, 0, -20), "20 mm", (-60, 25))
    pic = Picture((1300, 1000)); pic.pl.add_mesh(pv.Box((-40, 40, 0, 3, -40, 0)), color=UPPER)
    for s in (-1, 1):
        pic.pl.add_mesh(pv.Box((s * 40 - 1.5, s * 40 + 1.5, -2, 5, -40, 1.5)), color=STEEL)
    pic.pl.add_mesh(pv.Box((-40, 40, -2, 5, -41.5, -38.5)), color=STEEL); pic.pl.add_mesh(pv.Box((-12, 12, 1.4, 1.6, -0.02, 0.05)), color=RED); arrow(pic, (0, 3.2, 0), (0, -1, 0), 14); pic.view((0.35, 0.75, 1.0)); show(ax[0, 2], pic, "Clamped plate, front half removed", pad=(20, 20, 20, 60)); pointer(ax[0, 2], pic, (9, 1.5, 0), (18, -9, 0), "delamination, 24 mm wide")
    # lower row: meshes
    pic = Picture((1300, 1000)); coloured(pic, Mesh(x, el, 3), y > H, (LOWER, UPPER)); pic.pl.add_mesh(pv.Box((0, 25, H - 0.012, H + 0.012, -1.002, 0.002)), color=RED); pic.view((0.5, 0.4, 1.0)); d = np.array([0.5, 0.4, 1.0]); f = np.array([25.3, H, -0.5]); c = pic.pl.camera; c.focal_point = tuple(f); c.position = tuple(f + 400 * d); c.parallel_scale = 2.4; show(ax[1, 0], pic, "One brick wide, at the crack tip", pad=(0, 0, 0, 0)); pointer(ax[1, 0], pic, (25, H, 0), (23.6, 2 * H - 0.3, 0), "crack tip")
    size = 0.375; h, a0 = 1.5, 25.0; xs = np.unique(np.r_[np.linspace(0, a0 - 3, 12), np.arange(a0 - 3, a0 + 15 + 1e-9, size), np.linspace(a0 + 15, a0 + 30, 7)].round(9)); ys = np.linspace(0, 10, int(round(10 / (2 * size))) + 1)
    x3, el3, *_ = cf.solid(xs, ys, 2 * h, 2); q = up(x3); pic = Picture((1300, 1000)); by_size(pic, Mesh(q, el3, 3)); pic.view((-0.55, 0.7, 1.0)); show(ax[1, 1], pic, "Half of the width"); num("cczMeshWide", count(len(el3)))
    size = 0.75; xs = np.unique(np.r_[np.arange(0, 26 + 1e-9, size), np.linspace(26, 40, 6)].round(9)); x4, el4, lo, _ = cf.solid(xs, xs, 3.0, 2); low = np.unique(lo); q = up(x4); y4 = q[el4].mean(axis=1)[:, 1] < 1.5; cen = np.hypot(*x4[el4].mean(axis=1)[:, :2].T)
    pic = Picture((1300, 1000)); inner = y4 & (cen < 12); by_size(pic, Mesh(q, el4[y4 & ~inner], 3)); coloured(pic, Mesh(q, el4[inner], 3), np.zeros(inner.sum()), (RED, RED)); pic.view((-0.5, 1.1, 1.0)); show(ax[1, 2], pic, "Quarter of the plate, lower half"); num("cczMeshPlate", count(len(el4)))
    save(fig, "ch19_meshes.pdf")


# ---------------------------------------------------------------- Chapter 11
def ch20():
    import ch20_assets as c20
    import curved_cracks as cc
    import ply_crack_delamination as pd
    fig, ax = plt.subplots(2, 3, figsize=(9.8, 6.7), layout="constrained"); up = lambda x: x[:, [0, 2, 1]] * [1, 1, -1]
    x, el = c20.notched(c20.graded((0, 0.44, 1.0, 1.0), 0.01), c20.graded((0, 0.0, 0.56, 1.0), 0.01)); m = Mesh(x, el, 2)
    pic = Picture((1000, 1000)); by_size(pic, m); pic.pl.add_mesh(pv.Line((0, 0.5, 0.01), (0.5, 0.5, 0.01)), color=RED, line_width=9); pic.pl.add_mesh(pv.Box((-0.03, 1.03, -0.05, 0, 0, 0.02)), color=STEEL)
    for v in (0.35, 0.95):
        arrow(pic, (v, 1.06, 0.1), (1, 0, 0), 0.28)
    flat_view(pic, (0.5, 0.5), 0.62); show(ax[0, 0], pic, "Sheared plate, 1 × 1 mm", True); b = pic.at((0.4, 0.6, 0)), pic.at((0.6, 0.4, 0)); ax[0, 0].add_patch(plt.Rectangle(b[0], *(b[1] - b[0]), fc="none", ec=FRAME, lw=2.2))
    pic = Picture((1000, 1000)); by_size(pic, m); pic.pl.add_mesh(pv.Line((0, 0.5, 0.01), (0.5, 0.5, 0.01)), color=RED, line_width=9); flat_view(pic, (0.5, 0.5), 0.1); show(ax[0, 1], pic, "At the tip of the notch", True, (0, 0, 0, 0)); pointer(ax[0, 1], pic, (0.5, 0.5, 0), (0.45, 0.555, 0), "end of the notch"); measure(ax[0, 1], pic, (0.52, 0.45, 0), (0.55, 0.45, 0), r"$\ell$", (0, 40)); num("cpfMeshPlate", count(len(el)))
    # penny: one eighth
    ell = 0.1; s = cc.spaced(1 + 4 * ell, 5.0, ell / 2); m3 = cc.block(s, s, cc.spaced(3 * ell, 5.0, ell / 3)); q = m3.nodes * [1, 1, 1]; q = np.c_[q[:, 0], -q[:, 2], q[:, 1]]                       # crack plane on top
    c3 = m3.nodes[m3.elements].mean(axis=1); part = (c3[:, 2] < ell / 3) & (np.hypot(c3[:, 0], c3[:, 1]) < 1); pic = Picture((1100, 1000)); by_size(pic, Mesh(q, m3.elements[~part], 3)); coloured(pic, Mesh(q, m3.elements[part], 3), np.zeros(part.sum()), (RED, RED)); pic.view((-0.6, 0.9, -1.0)); show(ax[0, 2], pic, "Circular crack: an eighth of the block"); num("cpfMeshPenny", count(len(m3.elements)))
    # twisting crack: mesh and result
    p = cc.twist(30.0, 0.07, 1.2 / 34)()[0]; X, EL = np.asarray(p.nodes), np.asarray(p.elems); z = np.load(cc.CACHE / "twist_30_0.07_end.npz"); mt = Mesh(X, EL, 3); num("cpfMeshTwist", count(len(EL)))
    inside = X[EL].mean(axis=1); cut = inside[:, 0] > 0.62
    pic = Picture((1100, 1000)); coloured(pic, Mesh(X, EL[cut], 3), np.zeros(cut.sum()), (PLATE, PLATE)); pic.pl.add_mesh(pv.Box((0, 0.3, -0.006, 0.006, -0.5, 0.5)), color=RED); pic.pl.add_mesh(pv.Box((0, 1.2, -0.6, 0.6, -0.6, 0.6)), color=INK, style="wireframe", line_width=2); pic.view((-0.8, 0.5, 1.0)); show(ax[1, 0], pic, "Notch in a cube, half the mesh cut away")
    pic = Picture((1100, 1000)); pic.pl.add_mesh(viz.contour_field(mt, np.asarray(z["d"], float), [0.9]), color=CRACK, smooth_shading=True)
    pic.pl.add_mesh(pv.Box((0, 0.3, -0.006, 0.006, -0.5, 0.5)), color=RED); pic.pl.add_mesh(pv.Box((0, 1.2, -0.6, 0.6, -0.6, 0.6)), color=INK, style="wireframe", line_width=2); pic.view((-0.8, 0.5, 1.0)); show(ax[1, 1], pic, "The crack after growth")
    # laminate quarter
    ys = np.linspace(0, pd.WIDTH, int(round(pd.WIDTH / pd.HY)) + 1); xl, ell_, lo, _, above, _ = pd.laminate(ys); q = xl * [1, 1, 1]; pic = Picture((1300, 1000)); coloured(pic, Mesh(q, ell_, 3), above, (PLIES[90], PLIES[0]))
    pic.pl.add_mesh(pv.Box((-0.012, 0.0, 0, pd.H90, pd.WIDTH - pd.NOTCH, pd.WIDTH)), color=RED); arrow(pic, (pd.LENGTH + 0.55, 0.4, pd.WIDTH * 0.8), (1, 0, 0), 0.5); pic.view((-0.75, 0.6, 1.0)); show(ax[1, 2], pic, "Quarter of the [0/90]s laminate", pad=(20, 20, 20, 70)); a = ax[1, 2]; num("cpfMeshLam", count(len(ell_)))
    a.text(*pic.at((0.9, 0.62, pd.WIDTH)), "0°", fontsize=12, ha="center", va="center", bbox=dict(fc="w", ec="none", alpha=0.85, pad=1)); a.text(*pic.at((0.9, 0.25, pd.WIDTH)), "90°", fontsize=12, ha="center", va="center", bbox=dict(fc="w", ec="none", alpha=0.85, pad=1))
    save(fig, "ch20_meshes.pdf")


# ---------------------------------------------------------------- Chapter 3
def ch03():
    """The solved problems of the chapter: strip of plate elements with two integration rules, slender cantilever of bricks, distorted patch, wall."""
    import ch03_assets as c3
    fig, ax = plt.subplots(2, 3, figsize=(9.8, 5.4), layout="constrained"); up = lambda x: np.c_[x[:, 0], x[:, 2], -x[:, 1]]                   # z upwards
    mat = c3.Material(E=2.1e11, nu=0.3, rho=7850.0); h, L, W, P = 0.01, 1.0, 0.2, -1000.0; Db, Ds = c3.D_mindlin_plate(mat, h); m = c3.rectangle_mesh(L, W, 4, 2)

    react = []

    def strip(rule):
        s = c3.FESystem(m, c3.Quad4MindlinPlate()); s.assemble_stiffness((Db, Ds), integration=rule); left = m.nodes_on_plane(axis=0, value=0.0); s.fix_dofs(left, [0, 1, 2]); s.add_nodal_force(m.nodes_on_plane(axis=0, value=L), 0, P); u = np.asarray(s.solve_static()).ravel(); react.append(abs(np.asarray(s.K @ u).ravel()[3 * left].sum() / P + 1)); return u[::3]
    w1, w2 = strip("sri"), strip("full"); num("cecStripReact", "$%s\\times10^{%d}$" % ("%.0f" % (max(react) / 10 ** np.floor(np.log10(max(react)))), np.floor(np.log10(max(react)))) if max(react) > 0 else "0"); num("cecStripTip", "%.0f" % (-1e3 * w1.min())); num("cecStripTipFull", "%.2g" % (-1e3 * w2.min())); lift = lambda w: np.c_[m.nodes[:, 0], w, -m.nodes[:, 1]]; D = (0.45, 0.75, 1.0)
    pic = Picture((1300, 1000)); pic.pl.add_mesh(pv.Box((0, L, -h / 2, h / 2, -W, 0)), color=UPPER); pic.pl.add_mesh(pv.Box((-0.04, 0, -0.08, 0.08, -W - 0.03, 0.03)), color=STEEL); [arrow(pic, (0.985, 0.01, -z), (0, -1, 0), 0.16) for z in (0.02, 0.1, 0.18)]; pic.view(D); show(ax[0, 0], pic, "Thin strip", pad=(20, 20, 20, 140)); measure(ax[0, 0], pic, (0, -0.12, 0.03), (L, -0.12, 0.03), "1 m, 10 mm thick", (-60, 75))
    pic = Picture((1300, 1000)); coloured(pic, Mesh(lift(0 * w1), m.elements, 3), np.arange(8) % 2, (LOWER, RESIN_C)); pic.pl.add_mesh(pv.Box((-0.04, 0, -0.08, 0.08, -W - 0.03, 0.03)), color=STEEL); pic.view(D); show(ax[0, 1], pic, "Mesh: 4 × 2 plate elements", pad=(20, 20, 20, 110))
    pic = Picture((1300, 1000)); q = 0.25 / -w1.min(); coloured(pic, Mesh(lift(q * w1), m.elements, 3), np.zeros(8), (PLATE, PLATE)); coloured(pic, Mesh(lift(q * w2), m.elements, 3), np.zeros(8), (CRACK, CRACK)); pic.pl.add_mesh(pv.Box((-0.04, 0, -0.08, 0.08, -W - 0.03, 0.03)), color=STEEL); pic.view(D); show(ax[0, 2], pic, "Two integration rules", pad=(20, 20, 20, 60)); a = ax[0, 2]; a.text(*pic.at((0.72, 0.06, 0)), "full: locked", ha="center", va="bottom", fontsize=11.5); a.text(*pic.at((0.62, -0.23, 0.0)), "one point\nfor shear", ha="center", va="center", fontsize=11.5)
    # bricks
    b = c3.box_mesh(1.0, 0.05, 0.05, 20, 4, 4); pic = Picture((1300, 1000)); coloured(pic, Mesh(up(b.nodes), b.elements, 3), (np.arange(len(b.elements)) // 16) % 2, (UPPER, "#9ad4ef")); pic.pl.add_mesh(pv.Box((-0.04, 0, -0.03, 0.08, -0.08, 0.03)), color=STEEL); arrow(pic, (0.99, 0.055, -0.025), (0, -1, 0), 0.13); pic.view(D); show(ax[1, 0], pic, "Slender beam of bricks", pad=(20, 20, 20, 20)); num("cecMeshBricks", count(len(b.elements)))
    p = c3.T._patch_mesh(c3.T.Hex8Solid3D); x = p.nodes; cen = x[p.elements].mean(axis=1); cut = ~((cen[:, 0] > np.median(x[:, 0])) & (cen[:, 1] < np.median(x[:, 1])) & (cen[:, 2] > np.median(x[:, 2]))); pic = Picture((1300, 1000)); coloured(pic, Mesh(up(x), p.elements[cut], 3), np.arange(cut.sum()) % 4, (PLIES[90], PLIES[0], PLIES[45], PLIES[-45])); pic.view((0.8, 0.7, 1.0)); show(ax[1, 1], pic, "Distorted patch, cut open"); num("cecMeshPatch", count(len(p.elements)))
    wl = c3.wall_mesh(2); X = wl.nodes; ex = Mesh(np.r_[np.c_[X, 0 * X[:, 0]], np.c_[X, 0 * X[:, 0] - 0.5]], np.c_[wl.elements, wl.elements + len(X)], 3); pic = Picture((1300, 1000)); coloured(pic, ex, X[wl.elements].mean(axis=1)[:, 0] > 2, (PLATE, LEVER)); pic.pl.add_mesh(pv.Box((3.0, 3.15, -0.6, 1.1, -0.6, 0.1)), color=STEEL)
    for v in np.linspace(0.15, 1.75, 5):
        arrow(pic, (v, 0.53, -0.25), (0, -1, 0), 0.45)
    pic.view((-0.25, 0.4, 1.0)); show(ax[1, 2], pic, "Wall: half, 2 through it", pad=(20, 20, 20, 100)); measure(ax[1, 2], pic, (0, -0.45, 0), (2, -0.45, 0), "2 m", (0, 45)); save(fig, "ch03_meshes.pdf")


# ---------------------------------------------------------------- Chapter 4
def ch04():
    """Bracket with an equipment box: the box on its shaker, mesh and the first four modes."""
    import ch04_assets as c4
    import real_figures
    real_figures.main(["bracket"]); num("cdyBrNodes", count(len(c4.bracket()["X"])))


# ---------------------------------------------------------------- Chapter 5
def ch05():
    """Shallow arch of solid elements: geometry, mesh and three states of the snap-through."""
    import ch05_assets as c5
    fig, ax = plt.subplots(2, 3, figsize=(9.8, 3.6), layout="constrained"); m, idx = c5.arch_mesh(4.0); z = c5.arch_run(4.0, 40, 36); x, D = m.nodes, (0.16, 0.2, 1.0); num("cnlMeshArch", count(len(m.elements)))

    def clamps(pic):
        for a, b in ((-3, 0.6), (99.4, 103)):
            pic.pl.add_mesh(pv.Box((a, b, -3.5, 4.0, -1.0, 11.0)), color=STEEL)
    body = Mesh(x, m.elements, 3)
    pic = Picture((1400, 700)); coloured(pic, body, np.zeros(len(m.elements)), (UPPER, UPPER), edges=False); clamps(pic); arrow(pic, (50, 5.2, 5), (0, -1, 0), 13); pic.view(D); show(ax[0, 0], pic, "Geometry", pad=(20, 20, 20, 130)); measure(ax[0, 0], pic, (0, -7, 11), (100, -7, 11), "100 mm", (0, 50))
    pic = Picture((1400, 700)); coloured(pic, body, np.arange(len(m.elements)) % 2, (LOWER, RESIN_C)); clamps(pic); pic.view(D); show(ax[0, 1], pic, "Mesh")
    pic = Picture((1400, 700)); coloured(pic, body, np.arange(len(m.elements)) % 2, (LOWER, RESIN_C)); pic.view(D, focus=(50, 4, 5), zoom=4.5); show(ax[0, 2], pic, "Mesh at the crown")
    k1, k2 = int(np.argmax(z["lam"][z["w"] < 3])), int(np.argmin(np.where((z["w"] > 3) & (z["w"] < 6), z["lam"], 1e9))); k3 = int(np.argmax((z["w"] > 5) & (z["lam"] > z["lam"][k1])))
    for a, k, name in ((ax[1, 0], k1, "Limit load"), (ax[1, 1], k2, "Lowest load after it"), (ax[1, 2], k3, "Turned through")):
        u = z["U"][k].reshape(-1, 3); q = Mesh(x + u, m.elements, 3); pic = Picture((1400, 700)); viz.plot_field(q, -u[:, 1], cmap="plasma", clim=(0, 7), show_edges=True, edge_color=INK, scalar_bar_title=" ", title=" ", show=False, plotter=pic.pl); [pic.pl.remove_scalar_bar(n) for n in list(pic.pl.scalar_bars.keys())]
        clamps(pic); pic.view(D); show(a, pic, "%s: %.1f mm, %.0f N" % (name, z["w"][k], z["lam"][k]))
    fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(0, 7), "plasma"), ax=ax[1].tolist(), shrink=0.8, label="deflection (mm)"); save(fig, "ch05_meshes.pdf")


# ---------------------------------------------------------------- Chapter 19
def ch21():
    """Beam and plate of the reduced delaminations; the node pairs of the interface in the groups of the reduced model."""
    import ch21_assets as c21
    fig, ax = plt.subplots(2, 3, figsize=(9.8, 5.6), layout="constrained"); up = lambda x: x[:, [0, 2, 1]] * [1, 1, -1]; H = 1.5

    def groups(g, pic, lower, lift):
        """Lower arm and, on its upper face, the faces of the interface in the colour of their group."""
        x, el = up(g["x"] + lift * g["u"].reshape(-1, 3)), g["el"]; mean = g["x"][el].mean(axis=1)[:, 2]; low = mean < H
        coloured(pic, Mesh(x, el[low], 3), np.zeros(low.sum()), (lower, lower))
        kind = np.full(len(x), -1); kind[g["pair"][:, 0]] = g["kind"]; k = kind[g["minus"]]; face = np.where((k == 2).any(axis=1), 2, np.where((k == 1).all(axis=1), 1, np.where((k <= 1).any(axis=1), 0, 3)))
        for j in range(4):
            if (face == j).any():
                f = g["minus"][face == j]; m = pv.PolyData(x + [0, 0.03, 0], np.c_[np.full(len(f), 4), f].ravel()); pic.pl.add_mesh(m, color=c21.TONE[j], show_edges=True, edge_color=INK)
        return x, el, low
    # beam
    pic = Picture((1300, 1000)); pic.pl.add_mesh(pv.Box((0, 55, H, 2 * H, -20, 0)), color=UPPER); pic.pl.add_mesh(pv.Box((0, 55, 0, H, -20, 0)), color=LOWER); pic.pl.add_mesh(pv.Box((0, 25, H - 0.06, H + 0.06, -20.02, 0.02)), color=RED); pic.pl.add_mesh(pv.Box((55, 57, -3, 2 * H + 3, -22, 2)), color=STEEL)
    for z in (-3, -10, -17):
        arrow(pic, (0.5, 2 * H + 9, z), (0, 1, 0), 8)
    arrow(pic, (0.5, -9, -0.5), (0, -1, 0), 8); pic.view((-0.55, 0.6, 1.0)); show(ax[0, 0], pic, "Beam", pad=(60, 20, 20, 20)); measure(ax[0, 0], pic, (-3, 0, 0), (-3, 0, -20), "20 mm", (-60, 25))
    g = c21.snapshot("beam", 2.6); num("crdMeshBeam", count(len(g["el"])))
    pic = Picture((1300, 1000)); by_size(pic, Mesh(up(g["x"]), g["el"], 3)); pic.view((-0.55, 0.7, 1.0)); show(ax[0, 1], pic, "Mesh, half of the width")
    pic = Picture((1300, 1000)); x, el, low = groups(g, pic, LOWER, 1.0); pic.view((-0.4, 1.1, 1.0)); show(ax[0, 2], pic, "Upper arm removed, 2.6 mm")
    # plate
    pic = Picture((1300, 1000)); pic.pl.add_mesh(pv.Box((-40, 40, 0, 3, -40, 0)), color=UPPER)
    for s in (-1, 1):
        pic.pl.add_mesh(pv.Box((s * 40 - 1.5, s * 40 + 1.5, -2, 5, -40, 1.5)), color=STEEL)
    pic.pl.add_mesh(pv.Box((-40, 40, -2, 5, -41.5, -38.5)), color=STEEL); pic.pl.add_mesh(pv.Box((-12, 12, 1.4, 1.6, -0.02, 0.05)), color=RED); arrow(pic, (0, 3.2, 0), (0, -1, 0), 14); pic.view((0.35, 0.75, 1.0)); show(ax[1, 0], pic, "Plate, front half removed", pad=(20, 20, 20, 60)); pointer(ax[1, 0], pic, (9, 1.5, 0), (18, -9, 0), "delamination")
    g = c21.snapshot("plate", 1.2); num("crdMeshPlate", count(len(g["el"]))); num("crdPlateOpen", int((g["kind"] == 0).sum())); num("crdPlateClosed", int((g["kind"] == 1).sum())); num("crdPlateWin", int((g["kind"] == 2).sum())); num("crdPlateFar", int((g["kind"] == 3).sum()))
    pic = Picture((1300, 1000)); by_size(pic, Mesh(up(g["x"]), g["el"], 3)); pic.view((-0.5, 1.1, 1.0)); show(ax[1, 1], pic, "Mesh, a quarter")
    pic = Picture((1300, 1000)); groups(g, pic, LOWER, 1.0); pic.view((-0.5, 1.1, 1.0)); show(ax[1, 2], pic, "Upper half removed, 1.2 mm")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=c, ec=INK, lw=0.6, label=l) for c, l in zip(c21.TONE, c21.KIND)], loc="outside lower right", ncols=4, frameon=False, fontsize=12)
    save(fig, "ch21_meshes.pdf")


# ---------------------------------------------------------------- Chapter 17
def ch13():
    """Cantilever plate of Chapter 17: load, selected elements, bent state."""
    import ch13_assets as c13
    p = c13.plate(); G, b = p.matrix(p.Q); e = p.ecsw(G, b, 1e-6); w = e.weights; X, E = p.mesh.nodes, p.mesh.elements; sel = np.flatnonzero(w > 0); fig, ax = plt.subplots(3, 1, figsize=(9.8, 6.6), layout="constrained", height_ratios=[1, 1, 2.3])
    pic = Picture((2400, 330)); pic.pl.add_mesh(pv.Box((0, 1, 0, 0.05, 0, 0.01)), color=UPPER); pic.pl.add_mesh(pv.Box((-0.025, 0, -0.03, 0.08, 0, 0.012)), color=STEEL); arrow(pic, (0.997, 0.145, 0.02), (0, 1, 0), 0.085); flat_view(pic, (0.5, 0.05), 0.11); show(ax[0], pic, "Plate, 1 m long, 50 mm high, 10 mm thick, pushed at its end", True, (20, 20, 10, 10))
    kind = np.where(w > 0, 1, 0); pic = Picture((2400, 330)); coloured(pic, Mesh(X, E, 2), kind, (LOWER, RED)); pic.pl.add_mesh(pv.Box((-0.025, 0, -0.03, 0.08, 0, 0.012)), color=STEEL); flat_view(pic, (0.5, 0.025), 0.085); show(ax[1], pic, "%s elements, %d selected (red)" % (count(len(E)).replace("\\,", ","), len(sel)), True, (20, 20, 10, 10))
    pic = Picture((2400, 1500))
    for i, c in ((3, UPPER), (7, PLATE), (11, LOWER)):
        U = p.V @ p.newton(e.reduced_force, e.reduced_tangent, p.levels)[i]; x = X + U.reshape(-1, 2); coloured(pic, Mesh(x, E, 2), np.zeros(len(E)), (c, c), edges=False); pic.pl.add_mesh(pv.PolyData(np.c_[x, np.full(len(x), 0.002)], np.c_[np.full(len(sel), 4), E[sel]].ravel()), color=RED)
    pic.pl.add_mesh(pv.Box((-0.025, 0, -0.03, 0.08, 0, 0.012)), color=STEEL); flat_view(pic, (0.5, 0.27), 0.34); show(ax[2], pic, "Hyper-reduced solution at a third, two thirds and all of the load", True, (20, 20, 10, 10)); save(fig, "ch13_meshes.pdf")


def ch13b():
    """Roller and pad of Chapter 18: geometry, mesh with the solution, elements that carry weight when the pad deforms strongly."""
    import real_tests
    real_tests.main(["roller"])


def ch08():
    """Plate with a hole and a repaired region of Chapter 12: regions, mesh, stress of one case and error of the reduced model."""
    import ch08_assets as c
    import real_materials
    P = c.plate()["P"]; e = np.arange(len(P.E)); real_materials.main(["patch"]); num("cprMeshPeak", "%.1f" % P.stress(P.solve((1.0, 3.0, 0.0)), P.strain_rows(range(len(P.E)), P.D), e).max())


def main():
    pick = sys.argv[1:] or ["ch03", "ch04", "ch05", "ch17", "ch18", "ch19", "ch20", "ch21", "ch13", "ch13b", "ch08"]
    for name in pick:
        NUM.clear(); globals()[name](); (BOOK / "tables" / ("numbers_%s_meshes.tex" % name)).write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items())); print(name, NUM, flush=True)


if __name__ == "__main__":
    main()
