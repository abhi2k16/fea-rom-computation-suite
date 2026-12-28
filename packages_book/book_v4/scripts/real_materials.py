# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
real_materials.py -- materials and structures of the book drawn as they look, with the meshes and results of the computations.

    PYTHONPATH=fea_engine/src:rom_engine/src python packages_book/book_v4/scripts/real_materials.py [scales cells bolt places patch panel]

scales ch17_scales, cells ch17_meshes, bolt ch18_meshes, places ch19_places, patch ch08_meshes, panel ch10_meshes.  Every figure is written twice,
for the printed book and, with the ending _dark, for the dark pages.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

import palette as pal
from real_figures import THEME, finish, mix, span
from real_scene import ALU, DARK, FIBRE, LOOK, RESIN, STEEL, Scene, box, hexagon, place, ply, rod, socket_screw, thread, turned

PLY = {k: mix(v, "#7d8894", 0.18) for k, v in pal.PLIES.items()}
words = lambda c, **k: dict(dict(color=c["ink"], fontsize=11.5, ha="center", va="center"), **k)


def curved(pic, x, el, edges, col="#1b2430", width=1.6, n=7, lift=None):
    """Edges of quadratic elements as curves."""
    e = np.vstack([el[:, list(t)] for t in edges]); _, i = np.unique(np.sort(e, axis=1), axis=0, return_index=True); s = np.linspace(-1, 1, n); N = np.c_[0.5 * s * (s - 1), 1 - s ** 2, 0.5 * s * (s + 1)]; P = np.einsum("kj,ejd->ekd", N, x[e[i]]) + (0 if lift is None else np.asarray(lift)); m = len(P); f = np.c_[np.full(m, n), np.arange(m * n).reshape(m, n)]; pic.pl.add_mesh(pv.PolyData(P.reshape(-1, 3), lines=f.ravel()), color=col, line_width=width, lighting=False)


# ------------------------------------------------------------------------------------------------------------- Chapter 8
def laminate(s, plies, L=9.0, B=5.0, t=1.0, step=0.75):
    """Stack of plies (from below), each shorter than the one under it so that its fibres can be seen."""
    for i, a in enumerate(plies):
        e = L - step * i; ply(s, [(0, i * t), (e, i * t)], [(0, (i + 1) * t), (e, (i + 1) * t)], B, a, PLY[a], seed=i)


def bundle(s, m, phase, back, out=0.0, seed=0, mesh=False, width=1.2, skin=None):
    """Extruded picture of a plane mesh: resin with its front at z = 0, fibres that reach out of it."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    X, E = m.nodes, m.elements; rng = np.random.default_rng(seed); k = E.shape[1]; e = E[:, :3] if k in (3, 6) else E[:, :4]; nc = e.shape[1]

    def body(el, z0, z1, col, look):
        q = pv.PolyData(np.c_[X, np.full(len(X), z0)], np.c_[np.full(len(el), nc), el].ravel()).clean(); b = q.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False, non_manifold_edges=False); wall = b.extrude((0, 0, z1 - z0), capping=False); s.pl.add_mesh(wall, color=col, smooth_shading=True, split_sharp_edges=True, feature_angle=40, **LOOK[look]); top = q.translate((0, 0, z1 - z0), inplace=False); s.pl.add_mesh(top, color=mix(col, "#ffffff", 0.12), **LOOK["paper"]); [s.pl.add_mesh(b.translate((0, 0, h), inplace=False), color="#1b2430", line_width=2.0, lighting=False) for h in (0.0, z1 - z0 + 0.004)]
        if mesh:
            s.pl.add_mesh(top.translate((0, 0, 0.006), inplace=False).extract_all_edges(), color="#1b2430", line_width=width, lighting=False)
    body(e[phase == 0], -back, 0.0, skin or RESIN, "matt")
    f = e[phase == 1]
    if len(f):
        r = np.repeat(np.arange(len(f)), nc); A = coo_matrix((np.ones(len(r)), (r, f.ravel())), (len(f), len(X))).tocsr(); n, lab = connected_components(A @ A.T)
        for i in range(n):
            body(f[lab == i], -back, out * (rng.uniform(0.35, 1.0) if seed else 1.0) + 0.002, FIBRE, "metal")


def scales(theme):
    """Three sizes: laminate, ply, cell."""
    from fea_engine.homogenization import fibre_cell_mesh
    c = THEME[theme]; W, H = 9.8, 3.75; fig = plt.figure(figsize=(W, H), facecolor=c["bg"]); fr = c["frame"]
    s = Scene((1500, 1300)); stack = (0, 90, 45, -45, 90, 0); laminate(s, stack); f = np.array([(5.6, -0.03, 1.06), (6.5, -0.03, 1.06), (6.5, -0.03, 1.94), (5.6, -0.03, 1.94), (5.6, -0.03, 1.06)]); s.line(f, fr, 10); s.see((0.42, -1.0, 0.62)); a, at = place(fig, W, H, (0.05, 0.25, 3.9, 2.85), s, (95, 0, 0, 0)); one = [at(p) for p in f[[2, 1]]]
    [a.text(*(at((0, 0, i + 0.5)) - [14, 0]), "%d°" % k if k >= 0 else "−%d°" % -k, **words(c, ha="right", fontsize=11)) for i, k in enumerate(stack)]
    m, ph = fibre_cell_mesh(0.59, "random", n_fibres=30, seed=3, h=0.2); s = Scene((1300, 1300)); bundle(s, m, ph, 7.0, 2.6, seed=5); b0 = m.nodes.max(axis=0) / 2; q = np.array([(b0[0] + 1.25 * i, b0[1] + 2.1 * j, 2.75) for i, j in ((-1, 1), (1, 1), (1, -1), (-1, -1), (-1, 1))]); s.line(q, fr, 10); s.see((0.42, 0.34, 1.0), up=(0, 1, 0)); b, bt = place(fig, W, H, (4.25, 0.25, 2.95, 2.85), s); two = [bt(p) for p in q[[1, 2]]]; left = [bt((m.nodes[:, 0].min(), y, 0)) for y in (m.nodes[:, 1].max(), m.nodes[:, 1].min())]
    m, ph = fibre_cell_mesh(0.59, "hexagonal", h=0.25); s = Scene((1100, 1300)); bundle(s, m, ph, 3.0, 0.0, mesh=True); s.see((0.42, 0.34, 1.0), up=(0, 1, 0)); d, dt = place(fig, W, H, (7.75, 0.25, 1.95, 2.85), s); lo, hi = m.nodes.min(axis=0), m.nodes.max(axis=0); three = [dt((lo[0], y, 0)) for y in (hi[1], lo[1])]
    for (p, x), (r, y) in ((((one, a)), (left, b)), ((two, b), (three, d))):
        for i in range(2):
            fig.add_artist(matplotlib.patches.ConnectionPatch(p[i], r[i], "data", "data", axesA=x, axesB=y, color=fr, lw=1.0, ls=(0, (4, 3)), zorder=0 if y is d else 20))
    [fig.text(x / W, 3.42 / H, t, **words(c, fontsize=12.5)) for x, t in ((2.0, "Laminate: millimetres"), (5.7, "Ply: 0.1 millimetre"), (8.7, "Cell: 0.01 millimetre"))]; finish(fig, "ch17_scales", theme)


def cells(theme):
    """Geometry and meshes of the chapter on homogenization."""
    from fea_engine.homogenization import fibre_cell_mesh
    from fea_engine.mesh import rectangle_mesh
    c = THEME[theme]; W, H = 9.8, 6.7; fig = plt.figure(figsize=(W, H), facecolor=c["bg"]); m, ph = fibre_cell_mesh(0.59, "hexagonal"); n = np.ptp(m.nodes, axis=0); lo = m.nodes.min(axis=0); mid = lo + n / 2; D = 1.25 * n[1]; title = lambda x, y, t: fig.text(x / W, y / H, t, **words(c, fontsize=12.5))
    s = Scene((1300, 1300)); bundle(s, m, ph, D, 0.0); s.arrow((lo[0] + n[0] + 2.0, mid[1], -D / 2), (1, 0, 0), 1.9, c["load"], 0.05); s.arrow((mid[0], lo[1] + n[1] + 2.0, -D / 2), (0, 1, 0), 1.9, c["load"], 0.05); s.arrow((mid[0], mid[1], 2.7), (0, 0, 1), 2.6, c["red"], 0.045); s.see((0.8, 0.5, 1.0), up=(0, 1, 0)); a, at = place(fig, W, H, (0.05, 3.45, 3.1, 2.85), s, (50, 50, 40, 0)); [a.text(*(at(p) + d), t, **words(c, color=k, fontsize=14)) for p, t, k, d in (((lo[0] + n[0] + 2.0, mid[1], -D / 2), "2", c["load"], (34, 8)), ((mid[0], lo[1] + n[1] + 2.0, -D / 2), "3", c["load"], (34, 0)), ((mid[0], mid[1], 2.7), "1", c["red"], (-32, 14)))]
    s = Scene((1500, 1200)); stack = (-45, 90, 45, 0); laminate(s, stack, 6.6, 4.6, 0.95, 0.9); s.see((0.42, -1.0, 0.62)); a, at = place(fig, W, H, (3.35, 3.45, 3.35, 2.85), s, (105, 0, 0, 0)); [a.text(*(at((0, 0, 0.95 * (i + 0.5))) - [14, 0]), "%d°" % k if k >= 0 else "−%d°" % -k, **words(c, ha="right")) for i, k in enumerate(stack)]
    see = ((0.42, 0.34, 1.0), 1.0, (0, 1, 0)); lay = rectangle_mesh(1, 1, 10, 3); on = (lay.nodes[lay.elements].mean(axis=1)[:, 0] < 0.3).astype(int); s = Scene((1200, 1200)); bundle(s, lay, on, 0.55, 0.0, mesh=True, width=1.8); s.see(*see); place(fig, W, H, (6.95, 3.45, 2.75, 2.85), s)
    for x, w, (q, p), k in ((0.05, 2.6, (m, ph), {}), (3.2, 3.3, fibre_cell_mesh(0.59, "random", n_fibres=30, seed=3, h=0.2), {}), (6.75, 3.0, fibre_cell_mesh(np.pi * 0.36 / 4, "square", h=0.1, hole=True), dict(skin="#b9c2cc"))):
        s = Scene((1300, 1300)); g = np.ptp(q.nodes, axis=0).max(); bundle(s, q, p, 0.32 * g if not k else 0.10 * g, 0.0, mesh=True, width=0.9 if len(q.elements) > 3000 else 1.2, **k); s.see(*see); place(fig, W, H, (x, 0.1, w, 2.85), s)
    [title(x, 6.45, t) for x, t in ((1.6, "Cell of the model ply"), (5.2, "Laminate of four plies"), (8.35, "Flat layers"))]; [title(x, 3.12, t) for x, t in ((1.35, "Hexagonal pattern"), (4.85, "30 random fibres"), (8.25, "Sheet with holes: one cell"))]; finish(fig, "ch17_meshes", theme)


# ------------------------------------------------------------------------------------------------------------- Chapter 9
def bolt(theme):
    """Bolted joint cut open, the computed quarter and the thick tube."""
    import ch18_assets as c18
    import fea_15_viscoplasticity as g15
    from fea_engine import visualization as viz
    from fea_engine.mesh import Mesh
    c = THEME[theme]; W, H = 9.8, 6.7; fig = plt.figure(figsize=(W, H), facecolor=c["bg"]); title = lambda x, y, t: fig.text(x / W, y / H, t, **words(c, fontsize=12.5)); R, a0, w, tw, hh = 25.4, 3.175, 6.25, 1.3, 4.0; cut = (0.0, 1.5 * np.pi)
    s = Scene((1900, 1250)); n = 24; z = np.linspace(-6, 6, n + 1)                       # layers of the laminate, four plies each
    for i in range(n):
        k = (0, 45, -45, 90)[min(i, n - 1 - i) % 4]; s.put(turned([(a0 + 0.08, z[i]), (R, z[i]), (R, z[i + 1]), (a0 + 0.08, z[i + 1])], *cut), mix(PLY[k], "#4b5661", 0.55), "matt", 0)
    s.put(turned([(a0 + 0.08, -6), (R, -6), (R, 6), (a0 + 0.08, 6)], *cut), "#59636f", "matt", 2.4, opacity=0.02)
    for q in (6.0, -6.0 - tw):
        s.put(turned([(a0 + 0.15, q), (w - 0.15, q), (w, q + 0.15), (w, q + tw - 0.15), (w - 0.15, q + tw), (a0 + 0.15, q + tw)], *cut), "#eef1f4", "shiny", 2.0)
    s.put(rod((0, 0, -2.2), (0, 0, 1), a0, 9.0, 96), "#dfe4e9", "shiny", 2.0); t0 = -6 - tw - 5.0; s.put(thread(a0, 1.27, t0 - 6.0, -2.2), "#dfe4e9", "shiny", 0); s.put(rod((0, 0, t0 - 6.3), (0, 0, 1), a0 - 0.7, 0.5), "#aeb7c1", "metal", 1.4)
    head = hexagon(5.54, 6 + tw, 6 + tw + hh, 0.2).triangulate(); s.put(head, "#dfe4e9", "shiny", 2.0); s.pl.add_mesh(pv.Disc(center=(0, 0, 6 + tw + hh + 0.05), inner=0, outer=4.7, c_res=80), color="#f0f3f6", **LOOK["metal"]); s.line(np.c_[4.7 * np.cos(np.linspace(0, 2 * np.pi, 90)), 4.7 * np.sin(np.linspace(0, 2 * np.pi, 90)), np.full(90, 6 + tw + hh + 0.09)], width=1.6); s.put(hexagon(5.54, t0, -6 - tw, 0.45), "#d5dbe1", "shiny", 2.0)
    s.see((0.9, -0.9, 0.62)); a, at = place(fig, W, H, (0.05, 3.35, 5.9, 3.0), s, (0, 0, 0, 0)); note = lambda t, p, q: a.annotate(t, at(p), q, arrowprops=dict(arrowstyle="-", color=c["ink"], lw=1.0, shrinkB=1), **words(c)); e = at((0, 0, 11)); lo = at((0, 0, t0))
    note("bolt", (-2, 2, 11.35), e + [-480, -50]); note("washer", (4.4, 4.4, 7.3), e + [560, -40]); note("nut and thread", (3.5, -3.5, t0 + 2), lo + [400, 100]); a.text(*(at((-13, -13, 6))), "laminate,\n12 mm", **words(c, color="#f4f6f8", path_effects=[pe.withStroke(linewidth=2.4, foreground="#232a32")]))
    x, el, ph, side, rmax = c18.joint_mesh(); order = c18.corner_order(); brick = [(order.index(tuple(0 if v == 1 else v for v in k)), i, order.index(tuple(2 if v == 1 else v for v in k))) for i, k in enumerate(order) if 1 in k]; s = Scene((1700, 900))
    for part, col, look in ((1, mix(pal.PLATE, "#8d97a2", 0.12), "matt"), (0, "#b9c2cc", "metal")):
        s.pl.add_mesh(viz.to_pyvista(Mesh(x, el[ph == part], 3)).extract_surface(algorithm="dataset_surface", nonlinear_subdivision=4), color=col, smooth_shading=True, split_sharp_edges=True, **LOOK[look]); curved(s, x, el[ph == part], brick, lift=(-0.03, -0.03, 0.03))
    s.see((-0.9, -0.95, 0.62)); a, at = place(fig, W, H, (0.05, 0.1, 5.9, 2.75), s)
    (xy, q8), f, fixed = g15.ring(1.0, 2.0, 8, 5); s = Scene((1300, 1300)); s.put(turned([(1, -2.6), (2, -2.6), (2, -0.01), (1, -0.01)], n=181), STEEL, "metal", 2.4); m = Mesh(xy, q8, 2); g = viz.to_pyvista(m).extract_surface(algorithm="dataset_surface", nonlinear_subdivision=4); g.points[:, 2] = 0.004; s.pl.add_mesh(g, color=pal.PLATE, **LOOK["paper"]); curved(s, np.c_[xy, np.full(len(xy), 0.012)], q8, [(0, 4, 1), (1, 5, 2), (2, 6, 3), (3, 7, 0)], width=1.8)
    for t in np.radians([10, 34, 56, 80, 125, 170, 215, 260, 305]):
        v = np.array([np.cos(t), np.sin(t), 0]); s.arrow(0.98 * v + [0, 0, 0.02], v, 0.42, c["load"], 0.055)
    s.see((0.34, 0.30, 1.0), up=(0, 1, 0)); a, at = place(fig, W, H, (6.05, 1.35, 3.7, 4.2), s, (0, 0, 20, 60)); a.text(*at((0, 0, 0)), "pressure", **words(c, color=c["load"], path_effects=[pe.withStroke(linewidth=3, foreground=c["bg"])]))
    [title(x_, y, t) for x_, y, t in ((3.0, 6.47, "Bolted joint, one quarter of the plate removed"), (3.0, 3.0, "Computed quarter above the middle plane"), (7.9, 5.75, "Thick tube, computed quarter in green"))]; finish(fig, "ch18_meshes", theme)


# ------------------------------------------------------------------------------------------------------------- Chapter 10
def places(theme):
    """Places where delaminations start, as blocks cut out of laminates."""
    c = THEME[theme]; W, H = 9.8, 5.9; fig = plt.figure(figsize=(W, H), facecolor=c["bg"]); red, load, SEE = "#ff2d3f", c["load"], (0.38, -1.0, 0.55); st = [pe.withStroke(linewidth=2.6, foreground="#1a2027")]; A = (0, 45, 90, -45); slot = lambda k: (0.08 + 3.28 * (k % 3), 3.05 - 2.95 * (k // 3), 3.08, 2.42); D = 3.4
    straight = lambda x0, x1, z0, z1: ([(x0, z0), (x1, z0)], [(x0, z1), (x1, z1)])

    def crack(s, p, r=0.075, deep=None, y0=-0.04):
        """Red line on the front; deep: also along the end of the block at that x."""
        p = np.asarray(p, float); s.cord(np.c_[p[:, 0], np.full(len(p), y0), p[:, 1]], r, red, "flat")
        if deep is not None:
            s.cord([(deep + 0.03, y0, p[-1, 1]), (deep + 0.03, D, p[-1, 1])], r, red, "flat")
    s = Scene((1200, 900)); [ply(s, *straight(0, 8, i, i + 1), D, A[i], PLY[A[i]], i) for i in range(4)]; crack(s, [(5.9, 2), (8, 2)], deep=8.0); [s.arrow((x, -2.6, z), (0, -1, 0), 2.5, load, 0.07) for x, z in ((1.4, 1.0), (4.0, 2.6))]; s.see(SEE); a, at = place(fig, W, H, slot(0), s, (0, 150, 0, 0)); a.text(*(at((8, 1.7, 2)) + [150, 90]), "free\nedge", **words(c)); a.annotate("", at((8.05, 1.7, 1.6)), at((8, 1.7, 2)) + [115, 85], arrowprops=dict(arrowstyle="-", color=c["ink"], lw=1.0))
    x = np.linspace(0, 10, 160); f = 1.2 * np.clip((6.6 - x) / 1.6, 0, 1); s = Scene((1200, 900)); ply(s, *straight(0, 10, 0, 1), D, 0, PLY[0], 1); ply(s, *straight(0, 5, 1, 2.2), D, 45, PLY[45], 2); s.put(pv.PolyData(np.array([(5, 0, 1), (6.6, 0, 1), (5, 0, 2.2)], float), [3, 0, 1, 2]).extrude((0, D, 0), capping=True), RESIN, "matt", 2.0); ply(s, np.c_[x, 1 + f], np.c_[x, 2 + f], D, 0, PLY[0], 3); crack(s, [(2.6, 2.2), (5.0, 2.2)]); crack(s, [(6.6, 1), (8.4, 1)]); s.arrow((-2.6, D / 2, 1.5), (-1, 0, 0), 2.4, load, 0.07); s.arrow((12.6, D / 2, 1.0), (1, 0, 0), 2.4, load, 0.07); s.see(SEE); a, at = place(fig, W, H, slot(1), s)
    t = np.linspace(0, np.pi / 2, 60); s = Scene((1200, 900))
    for i in range(4):
        q = lambda r: np.vstack([[(-3.2, r)], np.c_[r * np.sin(t), r * np.cos(t)], [(r, -1.8)]]); ply(s, q(2.4 + 0.6 * i), q(3.0 + 0.6 * i), D, A[i], PLY[A[i]], i, top=True)
    v = np.linspace(0.42, 1.15, 40); crack(s, np.c_[3.6 * np.sin(v), 3.6 * np.cos(v)]); s.arrow((-2.4, D / 2, 7.2), (0, 0, 1), 2.3, load, 0.07); s.arrow((7.6, D / 2, -1.0), (1, 0, 0), 2.6, load, 0.07); s.see(SEE); place(fig, W, H, slot(2), s)
    s = Scene((1200, 900)); [ply(s, *straight(0, 10, *h), D, k, PLY[k], i) for i, (k, h) in enumerate(((0, (0, 1)), (90, (1, 3)), (0, (3, 4))))]; s.cord([(5, -0.04, 1), (4.95, -0.04, 1.6), (5.05, -0.04, 2.3), (5, -0.04, 3)], 0.06, "#0c0f12", "flat"); crack(s, [(3.8, 3), (6.2, 3)]); crack(s, [(3.8, 1), (6.2, 1)]); s.arrow((-2.6, D / 2, 2), (-1, 0, 0), 2.4, load, 0.07); s.arrow((12.6, D / 2, 2), (1, 0, 0), 2.4, load, 0.07); s.see(SEE); a, at = place(fig, W, H, slot(3), s); a.text(*(at((5.35, 0, 2.0))), "ply crack", **words(c, color="#ffffff", ha="left", path_effects=st))
    s = Scene((1200, 900)); x = np.linspace(0, 10, 120); dent = -0.22 * np.exp(-((x - 5) / 0.9) ** 2)
    for i in range(5):
        k = (0, 45, 90, -45, 0)[i]; g = dent * (i / 5) ** 2, dent * ((i + 1) / 5) ** 2; ply(s, np.c_[x, i + g[0]], np.c_[x, i + 1 + g[1]], D, k, PLY[k], i)
    for i, h in ((4, 0.7), (3, 1.3), (2, 1.9), (1, 2.5)):
        for sg in (-1, 1):
            crack(s, [(5 + sg * 0.2, i), (5 + sg * h, i)]); s.cord([(5 + sg * h, -0.05, i), (5 + sg * (h + 0.5), -0.05, i - 1)], 0.05, "#0c0f12", "flat")
    s.put(pv.Sphere(radius=1.05, center=(5, 0.9, 5.95), theta_resolution=80, phi_resolution=80), "#c9d0d7", "shiny", 2.0); s.arrow((5, 0.9, 7.3), (0, 0, -1), 2.4, load, 0.07); s.see(SEE); place(fig, W, H, slot(4), s)
    s = Scene((1200, 900)); x = np.linspace(0, 10, 200); g = np.where(abs(x - 5) < 2.6, 0.75 * (1 + np.cos(np.pi * (x - 5) / 2.6)), 0.0); [ply(s, *straight(0, 10, i, i + 1), D, A[i], PLY[A[i]], i) for i in range(3)]; ply(s, np.c_[x, 3 + g], np.c_[x, 3.7 + g], D, -45, PLY[-45], 5); k = abs(x - 5) <= 2.6; crack(s, np.c_[x[k], 3 + 0 * x[k]], 0.06); crack(s, np.c_[x[k], 3 + g[k]], 0.06); s.arrow((-0.2, D / 2, 1.8), (1, 0, 0), 2.4, load, 0.07); s.arrow((10.2, D / 2, 1.8), (-1, 0, 0), 2.4, load, 0.07); s.see(SEE); place(fig, W, H, slot(5), s)
    for k, t in enumerate(("(a) free edge or hole", "(b) ply that ends inside", "(c) curved part, bent open", "(d) crack inside a ply", "(e) impact", "(f) consequence: buckling")):
        q = slot(k); fig.text((q[0] + q[2] / 2) / W, (q[1] + q[3] + 0.17) / H, t, **words(c, fontsize=12.5))
    finish(fig, "ch19_places", theme)


# ------------------------------------------------------------------------------------------------------------- Chapter 12
def patch(theme):
    """Plate with a hole and a bonded patch in the grips of a testing machine; mesh, stress and error."""
    import ch08_assets as c8
    from fea_engine import visualization as viz
    from fea_engine.mesh import Mesh
    from mesh_pictures import Picture, coloured, flat_view
    c = THEME[theme]; W, H = 9.8, 8.0; fig = plt.figure(figsize=(W, H), facecolor=c["bg"]); q = c8.plate(); P = q["P"]; X, E = P.X, P.E; cols = (pal.UPPER, pal.LOWER, pal.PLATE); g = np.linspace(-np.pi / 2, np.pi / 2, 90); T = 5.0
    s = Scene((1900, 1150)); t = np.linspace(0, 2 * np.pi, 121); o = np.c_[np.cos(t), np.sin(t)]; o[-1] = o[0]; k = 100 / np.maximum(abs(o[:, 0]), abs(o[:, 1])); out = o * k[:, None]; inn = 20 * o

    def ring(a, b, z0, z1):
        Q = np.vstack([np.c_[r, np.full(len(r), z)] for r, z in ((a, z0), (b, z0), (b, z1), (a, z1))]); m = len(a); f = [[4, j * m + i, j * m + i + 1, ((j + 1) % 4) * m + i + 1, ((j + 1) % 4) * m + i] for j in range(4) for i in range(m - 1)]; f += [] if np.allclose(a[0], a[-1]) else [[4, 0, m, 2 * m, 3 * m], [4, m - 1, 2 * m - 1, 3 * m - 1, 4 * m - 1]]; return pv.PolyData(Q, np.array(f).ravel()).triangulate().clean().compute_normals(auto_orient_normals=True, consistent_normals=True, split_vertices=False)
    s.put(ring(inn, out, 0, T), ALU, "metal", 2.4)
    for sg, col, h in ((-1, cols[1], 5.0), (1, cols[2], 10.0)):
        e = np.c_[sg * np.cos(g), np.sin(g)]; s.put(ring(20.2 * e, 51.2 * e, T, T + 1.2), "#f7ecc8", "matt", 1.2); s.put(ring(20 * e, 50 * e, T + 1.2, T + 1.2 + h), mix(col, "#8d97a2", 0.1), "matt", 2.2)
        for r in np.linspace(0.18, 0.82, 4):
            u = np.c_[50.05 * e, np.full(len(e), T + 1.2 + r * h)]; s.line(u, mix(col, "#10151b", 0.45), 1.5)
    for sg in (-1, 1):
        for z0, z1 in ((T, T + 16), (-16, 0)):
            s.put(box((min(sg * 86, sg * 128), -104, z0), (max(sg * 86, sg * 128), 104, z1)), DARK, "metal", 2.2)
        [socket_screw(s, (sg * 107, y, T + 16), 6.5) for y in (-80, -40, 0, 40, 80)]; [s.arrow((sg * 172, y, T / 2), (sg, 0, 0), 40, c["load"], 0.06) for y in (-60, 0, 60)]
    s.see((0.30, -1.0, 1.05)); a, at = place(fig, W, H, (0.05, 4.25, 5.95, 3.25), s, (0, 0, 0, 0)); st = [pe.withStroke(linewidth=2.6, foreground="#ffffff")]; a.annotate("two halves of the patch,\n50 mm in radius", at((-34, 14, T + 6)), at((-40, 160, 0)), arrowprops=dict(arrowstyle="-", color=c["ink"], lw=1.0), **words(c)); a.annotate("", at((34, 14, T + 11)), at((-14, 150, 0)), arrowprops=dict(arrowstyle="-", color=c["ink"], lw=1.0)); a.text(*at((0, -78, T)), "plate, 200 mm × 200 mm", **words(c, color="#1f2937", path_effects=st)); a.set_ylim(a.get_ylim()[0], -95)
    size = (1500, 1500); z = (1.0, 3.0, 0.0); u = P.solve(z); M = c8.Reduced(P, q["V"][:, :c8.PICK]); w = M.V @ M.solve(z); B = P.strain_rows(range(len(E)), P.D); a1, b1 = P.stress(u, B, np.arange(len(E))), P.stress(w, B, np.arange(len(E))); err = np.log10(np.abs(a1 - b1) / a1.max() + 1e-9)

    def flat(m, v, cm, lim):
        pic = Picture(size); viz.plot_field(m, v, cmap=cm, clim=lim, show_edges=False, scalar_bar_title=" ", title=" ", show=False, plotter=pic.pl); [pic.pl.remove_scalar_bar(k) for k in list(pic.pl.scalar_bars.keys())]; return pic
    pic = Picture(size); coloured(pic, Mesh(X, E, 2), P.region, cols); shots = [((6.25, 4.25, 3.3, 3.3), pic, "Mesh around the hole", None), ((0.35, 0.15, 3.65, 3.65), flat(Mesh(X, E, 2), a1, "turbo", (0, a1.max())), "Stress, left half 1, right half 3 times as thick", ("turbo", 0, a1.max(), None, "stress / applied stress")), ((5.15, 0.15, 3.65, 3.65), flat(Mesh(X, E, 2), err, "magma", (-5, -1)), "Error of %d modes" % c8.PICK, ("magma", -5, -1, ["$10^{-5}$", "$10^{-4}$", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$"], "error / largest stress"))]
    for b, pic, t_, bar in shots:
        flat_view(pic, (0, 0), 62); im = pic.image(True); a = fig.add_axes([b[0] / W, b[1] / H, b[2] / W, b[3] / H]); a.imshow(im, interpolation="hanning"); a.axis("off"); fig.text((b[0] + b[2] / 2) / W, (b[1] + b[3] + 0.16) / H, t_, **words(c, fontsize=12.5)); r = 20 / 62 * im.shape[0] / 2; a.add_patch(plt.Circle((im.shape[1] / 2, im.shape[0] / 2), r, fc=c["bg"], ec="#1b2430", lw=0.8))
        if bar:
            k = fig.add_axes([(b[0] + b[2] + 0.1) / W, (b[1] + 0.35) / H, 0.12 / W, (b[3] - 0.7) / H]); cb = fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(bar[1], bar[2]), bar[0]), cax=k); cb.outline.set_edgecolor(c["soft"]); k.tick_params(length=0, labelsize=10, colors=c["ink"]); cb.set_label(bar[4], color=c["ink"], fontsize=10.5)
            if bar[3]:
                cb.set_ticks(range(-5, 0)); cb.set_ticklabels(bar[3])
    fig.text(3.0 / W, 7.71 / H, "Plate with a bonded patch around the hole", **words(c, fontsize=12.5)); finish(fig, "ch08_meshes", theme)


# ------------------------------------------------------------------------------------------------------------- Chapter 14
def panel(theme):
    """Panel, polymer and thin sheet in their frame, cut back; the mesh."""
    import ch10_assets as c10
    from fea_engine.mesh import Mesh
    c = THEME[theme]; cp = c10.cp; p = c10.panel(); A, B = cp.A, cp.B; z = np.r_[0, np.cumsum(cp.T)] * 9; W, H = 9.8, 3.75; fig = plt.figure(figsize=(W, H), facecolor=c["bg"]); s = Scene((1900, 1200))

    def brushed(w, h, col, seed):
        r = np.random.default_rng(seed); m = r.normal(size=(h, w + 200)); m = np.cumsum(m, axis=1); m = (m[:, 200:] - m[:, :-200]) / 14; return (255 * np.clip(np.array(matplotlib.colors.to_rgb(col)) * (1 + 0.035 * m[:, :, None]), 0, 1)).astype(np.uint8)
    for k, (e, col, look) in enumerate(((A, "#b9c6d2", "metal"), (0.70 * A, RESIN, "matt"), (0.42 * A, "#dfe5ea", "metal"))):
        s.put(box((0, 0, z[k]), (e, B, z[k + 1])), col, look, 2.2)
        if k != 1:
            h = z[k + 1] + 0.15; s.sheet(np.array([[(0, 0, h), (0, B, h)], [(e, 0, h), (e, B, h)]], float), brushed(700, 500, col, k))
    f = 26
    for lo, hi in (((-f, 0, -16), (0, B + f, 42)), ((0, B, -16), (A, B + f, 42)), ((A, 0, -16), (A + f, B + f, 42))):
        s.put(box(lo, hi), "#6b7580", "metal", 2.2)
    s.put(box((-f, -f, -40), (A + f, B + f, -16)), "#59636f", "metal", 2.2); [socket_screw(s, q, 7.0) for q in [(-f / 2, y, 42) for y in (25, 110, 195, 280)] + [(A + f / 2, y, 42) for y in (25, 110, 195, 280)] + [(x, B + f / 2, 42) for x in (55, 150, 250, 345)]]
    s.see((0.38, -1.0, 0.95)); a, at = place(fig, W, H, (0.05, 0.05, 5.3, 3.3), s, (0, 0, 0, 60)); dk = [pe.withStroke(linewidth=2.6, foreground="#ffffff")]
    [a.text(*at((x, 150, h)), t, **words(c, color="#1f2937", path_effects=dk)) for x, h, t in ((84, z[3], "sheet\n0.5 mm"), (224, z[2], "polymer\n0.2 mm"), (340, z[1], "panel\n2 mm"))]; d = np.array([0, 38]); m0, m1 = at((0, -f, -40)), at((A, -f, -40)); span(a, m0 + d, m1 + d, "", c["ink"]); a.text(*((m0 + m1) / 2 + d + [0, 32]), "400 mm", **words(c, rotation=np.degrees(np.arctan2(-(m1 - m0)[1], (m1 - m0)[0]))))
    s = Scene((1700, 1100)); Y = p.mesh.nodes.copy(); Y[:, 2] = np.interp(Y[:, 2], np.r_[0, np.cumsum(cp.T)], [0, 18, 24, 32]); E = p.mesh.elements[:, :8]
    from fea_engine import visualization as viz
    for k, col in enumerate(("#a9b6c3", RESIN, "#dfe5ea")):
        s.pl.add_mesh(viz.to_pyvista(Mesh(Y, E[p.layer == k], 3)).extract_surface(algorithm="dataset_surface"), color=col, show_edges=True, edge_color="#2b3550", line_width=1.2, **LOOK["matt"])
    s.arrow((0.3 * A, 0.375 * B, 33), (0, 0, -1), 95, c["load"], 0.045); s.see((0.38, -1.0, 0.95)); b, bt = place(fig, W, H, (5.6, 0.25, 4.15, 2.75), s); b.text(*(bt((0.3 * A, 0.375 * B, 105)) + [26, 0]), "point force", **words(c, color=c["load"], ha="left", path_effects=[pe.withStroke(linewidth=2.6, foreground=c["bg"])]))
    [fig.text(x / W, 3.52 / H, t, **words(c, fontsize=12.5)) for x, t in ((2.7, "Layers cut back, front of the frame removed"), (7.7, "Mesh"))]; finish(fig, "ch10_meshes", theme)


FIGURES = dict(scales=scales, cells=cells, bolt=bolt, places=places, patch=patch, panel=panel)


def main(names=(), themes=tuple(THEME)):
    for n in names or FIGURES:
        for t in themes:
            with plt.rc_context():                                              # the style must not depend on the script that calls
                matplotlib.rcdefaults(); plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11, "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.grid": False}); FIGURES[n](t)
        print(n, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
