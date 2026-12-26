# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch22_meshes.py -- geometry and meshes of the experiments in the chapter on comparison with experiments.

The meshes are those of the computations.  They are drawn with fea_engine.visualization (PyVista); matplotlib adds the lettering.  Writes
    figures/ch22_specimens.pdf, ch22_tipmesh.pdf, ch22_cells.pdf, tables/ch22_geometry.tex, tables/numbers_ch22_meshes.tex
Run from the repository root (PyVista needs a display; without one use xvfb-run):
    PYTHONPATH=fea_engine/src xvfb-run -a python packages_book/book_v4/scripts/ch22_meshes.py
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys

import numpy as np
import pyvista as pv
import vtk

import ch22_assets as base                                                      # paths to the examples, figure style
from ch22_assets import BLUE, EDGE, GOLD, RED, TAB, mt, save, table
from fea_engine import visualization as viz
from fea_engine.mesh import Mesh, box_mesh, extrude_mesh
from fea_engine.phase_field_sharp_interface import _sharp_mesh
import matplotlib.pyplot as plt

UPPER, LOWER, RESIN_C, FIBRE_C, STEEL = "#a9cfdb", "#dbeaf0", "#e4eef2", "#5b7f8c", "#8d8d8d"
NUM = {}
TESTS = {"AS4/PEEK": (mt.AS4_PEEK, {"dcb": ("DCB", 32.9, None), "mmb": ("MMB 50%", 34.1, 42.2), "enf": ("ENF", 39.3, None)}, 0.33, {"dcb": 4.0, "mmb": 4.0, "enf": 6.0}),
         "HTS45/LY556": (mt.CARBON_EPOXY, {"dcb": ("DCB", 48.8, None), "mmb": ("MMB", 28.1, 43.7), "enf": ("ENF", 35.4, None)}, 0.5, {"dcb": 36.0, "mmb": 21.0, "enf": 14.0})}


def num(k, v):
    NUM[k] = str(v)


def specimen(lam, kind):
    """The side-view mesh of the computation: nodes, elements, interface layer, layer thickness."""
    mat, tests, ell, win = TESTS[lam]
    L = mat["length"] if kind == "dcb" else mat["half_span"]; a = tests[kind][1]
    nodes, el, layer, xs, t, _ = _sharp_mesh(kind, L, mat["arm_thickness"], a, ell, 12, (1.5, win[kind]), a)
    return nodes, el, layer, t


class Picture:
    """A PyVista scene that also tells where a point of the model lies in the image."""

    def __init__(self, size=(1800, 900)):
        self.size, self.pl = size, pv.Plotter(off_screen=True, window_size=list(size)); self.pl.set_background("white"); self.pl.enable_anti_aliasing("ssaa")

    def view(self, direction, up=(0, 1, 0), zoom=1.0, focus=None, parallel=True):
        self.pl.camera_position = [tuple(np.asarray(direction, float) * 400), (0, 0, 0), up]
        if parallel:
            self.pl.enable_parallel_projection()
        self.pl.reset_camera()
        if focus is not None:
            d = np.array(self.pl.camera.position) - np.array(self.pl.camera.focal_point); self.pl.camera.focal_point = tuple(focus); self.pl.camera.position = tuple(np.asarray(focus, float) + d)
        self.pl.camera.zoom(zoom)

    def image(self, flat=False):
        for a in self.pl.actors.values():                                        # pale colours: little shading
            if isinstance(a, pv.Actor):
                a.prop.ambient, a.prop.diffuse, a.prop.specular = (1.0, 0.0, 0.0) if flat else (0.5, 0.55, 0.0)
        self.pl.render(); im = self.pl.screenshot(return_img=True); self.scale = im.shape[1] / self.size[0]; return im

    def at(self, p):
        c = vtk.vtkCoordinate(); c.SetCoordinateSystemToWorld(); c.SetValue(*[float(v) for v in p]); x, y = c.GetComputedDoubleDisplayValue(self.pl.renderer)
        return np.array([x, self.size[1] - y]) * self.scale


def show(ax, pic, title=None, flat=False, pad=(20, 20, 20, 20)):
    """Draw the image and cut the white margins, leaving ``pad`` = left, right, top, bottom for the lettering."""
    im = pic.image(flat); used = (im[:, :, :3].min(axis=2) < 250); i, j = np.flatnonzero(used.any(axis=1)), np.flatnonzero(used.any(axis=0)); ax.imshow(im, interpolation="lanczos"); ax.axis("off"); ax.set(xlim=(j[0] - pad[0], j[-1] + pad[1]), ylim=(i[-1] + pad[3], i[0] - pad[2]))
    if title:
        ax.set_title(title)
    return im


def measure(ax, pic, p, q, text, shift=(0, 0), color="k"):
    a, b = pic.at(p), pic.at(q)
    ax.annotate("", a, b, arrowprops=dict(arrowstyle="<->", lw=0.9, color=color, shrinkA=0, shrinkB=0)); ax.text(*(0.5 * (a + b) + np.array(shift)), text, ha="center", va="center", fontsize=11, color=color)


def arrow(pic, tip, d, length=9.0, color=BLUE):
    d = np.asarray(d, float); pic.pl.add_mesh(pv.Arrow(start=np.asarray(tip, float) - length * d, direction=d, scale=length, tip_length=0.35, tip_radius=0.13, shaft_radius=0.05), color=color)


def beam(kind, lam="AS4/PEEK"):
    """Three-dimensional view: the side-view mesh drawn out over the width of the specimen, with loads, supports and lever."""
    nodes, el, layer, t = specimen(lam, kind); mat, tests, *_ = TESTS[lam]; W, a, c, h = mat["width"], tests[kind][1], tests[kind][2], mat["arm_thickness"]; H = h + t / 2
    pic = Picture((1900, 860)); y = nodes[el].mean(axis=1)[:, 1]
    for part, col in ((y > 0, UPPER), (y < 0, LOWER)):
        viz.plot_mesh(extrude_mesh(Mesh(nodes, el[part], 2), W, 4), color=col, show_edges=False, show=False, plotter=pic.pl)
    pic.pl.add_mesh(pv.Box((0, a, -t / 2, t / 2, -0.02, W + 0.02)), color=RED)
    roll = lambda x, yy: pic.pl.add_mesh(pv.Cylinder((x, yy, W / 2), (0, 0, 1), 1.6, W + 3), color=STEEL)
    end = nodes[:, 0].max()
    if kind == "dcb":
        for s, col in ((1, BLUE), (-1, BLUE)):
            arrow(pic, (0.8, s * (H + 10), W / 2 if s > 0 else W), (0, s, 0), 9.5)
        pic.pl.add_mesh(pv.Box((end, end + 2.5, -5, 5, -2, W + 2)), color=STEEL)
    else:
        L = end / 2; roll(1.0, -H - 1.6); roll(end - 1.0, -H - 1.6); roll(L, H + 1.6)
        if kind == "mmb":
            pic.pl.add_mesh(pv.Box((-1, L + c + 4, H + 7.5, H + 10.5, W / 2 - 4, W / 2 + 4)), color="#c9c9c9"); pic.pl.add_mesh(pv.Box((-0.2, 2.2, H, H + 7.5, W / 2 - 4, W / 2 + 4)), color="#c9c9c9"); pic.pl.add_mesh(pv.Box((L - 1.2, L + 1.2, H + 2.8, H + 7.5, W / 2 - 4, W / 2 + 4)), color="#c9c9c9"); arrow(pic, (L + c, H + 10.7, W / 2), (0, -1, 0), 10.0)
        else:
            arrow(pic, (L, H + 3.4, W / 2), (0, -1, 0), 10.0)
    pic.view((0.35, 0.42, 1.0), zoom=1.6 if kind != "mmb" else 1.5)
    return pic, dict(end=end, W=W, H=H, a=a, c=c)


def fig_specimens():
    fig, ax = plt.subplots(3, 1, figsize=(8.6, 8.2), layout="constrained")
    for x, (kind, title) in zip(ax, (("dcb", "Opening: double cantilever beam"), ("mmb", "Mixed: bending with a lever (50% sliding)"), ("enf", "Sliding: three-point bending"))):
        pic, g = beam(kind); show(x, pic, title, pad=(20, 190, 40 if kind != "mmb" else 70, 130)); z, y = g["W"], -g["H"]
        measure(x, pic, (0, y - 5, z), (g["a"], y - 5, z), "crack %.1f mm" % g["a"], (-20, 40), RED); measure(x, pic, (0, y - 13, z), (g["end"], y - 13, z), "%.0f mm" % g["end"], (0, 42))
        e = g["end"] + (6 if kind == "dcb" else 3); measure(x, pic, (e, y - 1, 0), (e, y - 1, z), "%.1f mm" % z, (100, 25))
        if kind == "mmb":
            L = g["end"] / 2; measure(x, pic, (L, g["H"] + 13, z / 2 + 4), (L + g["c"], g["H"] + 13, z / 2 + 4), "$c=%.1f$ mm" % g["c"], (10, -42))
    save(fig, "ch22_specimens.pdf")


def fig_tipmesh():
    fig, ax = plt.subplots(2, 2, figsize=(9.6, 5.2), layout="constrained", height_ratios=[0.22, 1])
    nodes, el, layer, t = specimen("AS4/PEEK", "dcb"); y = nodes[el].mean(axis=1)[:, 1]; a, h = 32.9, 1.56
    col = np.where(layer, 2, np.where(y > 0, 1, 0)).astype(float); cmap = [LOWER, UPPER, RED]

    def side(mesh, field, size, focus, half):
        """Side view with the model height ``2 half`` filling the picture."""
        pic = Picture(size); viz.plot_field(mesh, field, cmap=cmap, clim=(0, 2), show_edges=True, edge_color="#33505c", scalar_bar_title=" ", title=" ", show=False, plotter=pic.pl)
        for name in list(pic.pl.scalar_bars.keys()):
            pic.pl.remove_scalar_bar(name)
        pic.view((0, 0, 1)); pic.pl.camera.focal_point = focus; pic.pl.camera.position = (focus[0], focus[1], focus[2] + 400); pic.pl.camera.parallel_scale = half; return pic
    gs = ax[0, 0].get_gridspec(); ax[0, 0].remove(); ax[0, 1].remove(); top = fig.add_subplot(gs[0, :])
    m = Mesh(nodes, el, 2)
    pic = side(m, col, (2600, 420), (51.0, 0, 0), 9.0); show(top, pic, "Whole beam in side view, 102 mm long", True, (10, 10, 70, 10)); p, q = pic.at((a - 0.6, 0.6, 0)), pic.at((a + 0.8, -0.6, 0)); top.add_patch(plt.Rectangle(p, *(q - p), fc="none", ec=RED, lw=1.6)); top.text(q[0] + 15, p[1] - 45, "enlarged below", color=RED, fontsize=11.5)
    pic = side(m, col, (1300, 1000), (a + 0.15, 0, 0), 0.45); show(ax[1, 0], pic, "Phase-field interface: quadrilaterals", True, (0, 0, 0, 0)); ax[1, 0].annotate("crack tip", pic.at((a, 0, 0)), pic.at((a - 0.3, 0.2, 0)), color=RED, fontsize=12, arrowprops=dict(arrowstyle="->", color=RED, lw=1.4), bbox=dict(fc="w", ec="none", alpha=0.9, pad=1.5))
    # brick mesh of the cohesive computation (cohesive() in ch22_assets.py)
    he = 0.2; xs = np.r_[np.linspace(0, a - 4, int((a - 4) / 2) + 1)[:-1], np.arange(a - 4, a + 10 + 1e-9, he)]; xs = np.unique(np.round(np.r_[xs, np.linspace(xs[-1], 102.0, int((102.0 - xs[-1]) / 2) + 2)[1:], 51.0], 9)); xs = xs[np.r_[True, np.diff(xs) > 1e-6]]
    from fea_engine.mesh import rectangle_mesh_from_partitions
    flat = rectangle_mesh_from_partitions(xs, np.linspace(-h, h, 7)); bricks = extrude_mesh(flat, 1.0, 1); yb = bricks.nodes[bricks.elements].mean(axis=1)[:, 1]
    pic = Picture((1300, 1000)); viz.plot_field(bricks, np.where(yb > 0, 1.0, 0.0), cmap=cmap, clim=(0, 2), show_edges=True, edge_color="#33505c", scalar_bar_title=" ", title=" ", show=False, plotter=pic.pl)
    for name in list(pic.pl.scalar_bars.keys()):
        pic.pl.remove_scalar_bar(name)
    pic.pl.add_mesh(pv.Box((0, a, -0.015, 0.015, -0.002, 1.002)), color=RED); pic.view((0.5, 0.4, 1)); d = np.array([0.5, 0.4, 1.0]); f = np.array([a + 0.6, 0, 0.5]); pic.pl.camera.focal_point = tuple(f); pic.pl.camera.position = tuple(f + 400 * d); pic.pl.camera.parallel_scale = 2.35
    show(ax[1, 1], pic, "Cohesive interface: bricks", False, (0, 0, 0, 0)); ax[1, 1].annotate("crack tip", pic.at((a, 0, 1)), pic.at((a - 1.5, 1.15, 1)), color=RED, fontsize=12, arrowprops=dict(arrowstyle="->", color=RED, lw=1.4), bbox=dict(fc="w", ec="none", alpha=0.9, pad=1.5))
    save(fig, "ch22_tipmesh.pdf")
    num("cexMeshEl", "{:,}".format(len(el)).replace(",", "\\,")); num("cexMeshT", "%.3f" % t); num("cexBrickEl", "{:,}".format(len(bricks.elements)).replace(",", "\\,")); num("cexMeshLayer", "%d" % layer.sum())


def cell_mesh(seed, n=6):
    import ply_cracking as pc, ply_compression as pp
    if n == 12:
        return pp.build(seed, {**pp.BASE, "n": 12})[1:]
    return pc.build(seed, pc.FT, pc.G, 1.05)[1:]


def fig_cells():
    fig = plt.figure(figsize=(9.6, 7.0), layout="constrained"); gs = fig.add_gridspec(2, 12)
    # one element for the epoxies
    cube = box_mesh(1, 1, 1, 1, 1, 1); x = cube.nodes
    for i, (title, U, arrows) in enumerate((("pull, creep, relaxation", x * [0.3, -0.11, -0.11], (((1.85, 0.45, 0.5), (1, 0, 0)), ((-0.55, 0.45, 0.9), (-1, 0, 0)))), ("shear", np.c_[0.35 * x[:, 1], 0 * x[:, 0], 0 * x[:, 0]], (((1.25, 1.12, 0.5), (1, 0, 0)), ((0.1, -0.12, 1.0), (-1, 0, 0)))))):
        pic = Picture((800, 760)); viz.plot_deformed(cube, U, scale=1.0, field=None, title=" ", show=False, plotter=pic.pl)
        for tip, d in arrows:
            arrow(pic, tip, d, 0.5 if i == 0 else 0.75)
        pic.view((0.45, 0.4, 1.0), zoom=0.95); ax = fig.add_subplot(gs[0, 3 * i:3 * i + 3]); show(ax, pic, "Epoxy: " + title)
    # a ply cell drawn out along the fibres
    mesh, phase = cell_mesh(0); size = np.ptp(mesh.nodes, axis=0); pic = Picture((1500, 860))
    for k, c in ((0, RESIN_C), (1, FIBRE_C)):
        solid = viz.to_pyvista(Mesh(mesh.nodes, mesh.elements[phase == k], 2)).extract_surface(algorithm="dataset_surface").triangulate().extrude((0, 0, -1.6 * size[0]), capping=True); pic.pl.add_mesh(solid, color=c)
        if k:
            pic.pl.add_mesh(viz.to_pyvista(Mesh(mesh.nodes, mesh.elements[phase == 1], 2)).extract_surface(algorithm="dataset_surface").extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False), color=RED, line_width=4)
    s, mid = size[0], size / 2; arrow(pic, (s * 1.5, mid[1], -0.5 * s), (1, 0, 0), 0.45 * s); arrow(pic, (-0.5 * s, mid[1], 0), (-1, 0, 0), 0.45 * s); pic.view((0.62, 0.42, 1.0), zoom=1.15); ax = fig.add_subplot(gs[0, 6:]); show(ax, pic, "Ply: cell with 6 fibres", pad=(20, 60, 20, 20)); p = pic.at((s * 1.5, mid[1], -0.5 * s)); ax.text(p[0] - 30, p[1] + 75, "pull", color=BLUE, fontsize=11.5, ha="center")
    p = pic.at((mid[0], 1.0 * s, -0.8 * s)); q = pic.at((mid[0], 1.0 * s, -1.5 * s)); ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color="w", lw=1.8)); ax.text(*(p + [-10, 30]), "fibres", fontsize=11.5, color="w", ha="center", va="center"); q = pic.at((s, 0.1 * s, -0.2 * s))
    info = []
    for i, (seed, n, title) in enumerate(((None, 2, "regular"), (0, 6, "random, 6 fibres"), (0, 12, "random, 12 fibres"))):
        mesh, phase = cell_mesh(seed, n); pic = Picture((900, 900)); viz.plot_field(mesh, phase.astype(float), cmap=[RESIN_C, FIBRE_C], clim=(0, 1), show_edges=True, edge_color="#33505c", scalar_bar_title=" ", title=" ", show=False, plotter=pic.pl)
        for name in list(pic.pl.scalar_bars.keys()):
            pic.pl.remove_scalar_bar(name)
        pic.pl.add_mesh(viz.to_pyvista(Mesh(mesh.nodes, mesh.elements[phase == 1], 2)).extract_surface(algorithm="dataset_surface").extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False), color=RED, line_width=4)
        b = np.ptp(mesh.nodes, axis=0); pic.view((0, 0, 1)); f = (*(mesh.nodes.min(axis=0) + b / 2), 0.0); pic.pl.camera.focal_point = f; pic.pl.camera.position = (f[0], f[1], 400.0); pic.pl.camera.parallel_scale = 0.56 * b.max(); ax = fig.add_subplot(gs[1, 4 * i:4 * i + 4]); show(ax, pic, "%s\n%.0f × %.0f µm" % (title, b[0], b[1]), True); info.append(len(mesh.elements))
    save(fig, "ch22_cells.pdf"); num("cexCellReg", "%d" % info[0]); num("cexCellSix", "%d" % info[1]); num("cexCellTwelve", "{:,}".format(info[2]).replace(",", "\\,"))


def geometry_table():
    rows = []
    for lam, (mat, tests, ell, win) in TESTS.items():
        cracks = {"AS4/PEEK": "32.9 / 31.4 to 34.1 / 39.3", "HTS45/LY556": "48.8 / 28.1 / 35.4"}[lam]; levers = {"AS4/PEEK": "27.6 to 97.4", "HTS45/LY556": "43.7*"}[lam]
        n = {k: specimen(lam, k) for k in ("dcb", "mmb", "enf")}; count = " / ".join("{:,}".format(len(v[1])).replace(",", "\\,") for v in n.values())
        rows.append((lam, "%.1f" % mat["width"], "%.2f" % mat["arm_thickness"], "%.0f" % mat["length"], ("%.0f" % (2 * mat["half_span"])) + ("*" if lam != "AS4/PEEK" else ""), cracks, levers, "%.3f" % n["dcb"][3], count))
    names = ("width", "thickness of an arm", "length, opening test", "span, mixed and sliding", "crack: opening / mixed / sliding", "lever $c$", "smallest element", "elements: opening / mixed / sliding")
    table("ch22_geometry.tex", "@{}lrr@{}", " & " + " & ".join(r[0] for r in rows), [[n, rows[0][i + 1], rows[1][i + 1]] for i, n in enumerate(names)])


def main():
    only = sys.argv[1:]
    for f in (geometry_table, fig_specimens, fig_tipmesh, fig_cells):
        if not only or f.__name__ in only:
            f(); print(f.__name__, flush=True)
    if not only:
        (TAB / "numbers_ch22_meshes.tex").write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items())); print(NUM)


if __name__ == "__main__":
    main()
