# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
real_figures.py -- model problems of the book drawn as the real objects they stand for, together with the computed meshes and shapes.

    PYTHONPATH=fea_engine/src:rom_engine/src python packages_book/book_v4/scripts/real_figures.py [window wall bracket arm wing bridge]

Every figure is written twice, for the printed book and, with the ending _dark, for the dark pages (build_html.py takes that one).
What is computed comes from the scripts of the chapters; the surroundings are drawings and say so in the captions.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import print_text  # noqa: F401  (no text below 7.5 pt in print)
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle, ConnectionPatch, Ellipse, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as P

from ch06_aircraft import BOOK, CACHE, FIG, mix, ramp, solid

sys.path.insert(0, str(BOOK / "scripts"))
import palette as pal

THEME = {
    "light": dict(bg="#ffffff", ink="#1f2937", soft="#5b6675", grid="#e3e7ec", sky=("#9cc7e8", "#eef6fc"), hill=("#a9c39c", "#8fb07f"), grass=("#8fb573", "#5f8449"), water=("#5fa9cf", "#2c6f99"), load="#0f8a45", red="#d81e34",
                  frame="#d81b9a", orange="#c2570c", mesh="#2b3550", panel="#eef2fb", violet="#7c3aed"),
    "dark": dict(bg="#141414", ink="#e8eaed", soft="#a4adb8", grid="#2c3136", sky=("#1b2c3d", "#3d5266"), hill=("#2c4034", "#24352b"), grass=("#3b5535", "#263823"), water=("#2a5f7d", "#143a52"), load="#3ddc84", red="#ff5a68",
                 frame="#ff5fc0", orange="#ff9a45", mesh="#10151f", panel="#1c222b", violet="#b79bff"),
}
OUT, KIND = FIG, "pdf"


def finish(fig, name, theme):
    fig.savefig(Path(OUT) / ("%s%s.%s" % (name, "_dark" if theme == "dark" else "", KIND)), facecolor=THEME[theme]["bg"], dpi=300, bbox_inches="tight", pad_inches=0.06); plt.close(fig)


def bare(a, box):
    a.set(xlim=box[:2], ylim=box[2:], aspect="equal", xticks=[], yticks=[]); a.axis("off")


def push(a, p, q, col, lw=2.4, z=12, head=0.32, halo=None):
    a.annotate("", q, p, zorder=z, annotation_clip=False, arrowprops=dict(arrowstyle="-|>,head_width=%g,head_length=%g" % (head, 1.6 * head), color=col, lw=lw, shrinkA=0, shrinkB=0, **({"path_effects": [pe.withStroke(linewidth=lw + 2, foreground=halo)]} if halo else {})))


def span(a, p, q, text, col, dy=0.0, z=12, **k):
    a.annotate("", p, q, zorder=z, annotation_clip=False, arrowprops=dict(arrowstyle="<|-|>,head_width=0.2,head_length=0.4", color=col, lw=1.0, shrinkA=0, shrinkB=0)); a.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, text, color=col, ha="center", va="center", zorder=z, **k)


def rounded(w, h, r, n=14):
    """Outline of a rectangle with round corners around the origin."""
    t = np.linspace(0, np.pi / 2, n); c = np.c_[np.cos(t), np.sin(t)] * r; out = []
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        q = c @ np.array([[np.cos(k * np.pi / 2), np.sin(k * np.pi / 2)], [-np.sin(k * np.pi / 2), np.cos(k * np.pi / 2)]]); out.append(q + [sx * (w / 2 - r), sy * (h / 2 - r)])
    return np.vstack(out)


def lens(fig, a, b, box, target, col):
    """Frame around `box` in axes a, and lines to the corners of the frame of axes b."""
    a.add_patch(Rectangle(box[::2], box[1] - box[0], box[3] - box[2], fc="none", ec=col, lw=1.7, zorder=20))
    for y, v in ((box[3], target[3]), (box[2], target[2])):
        fig.add_artist(ConnectionPatch((box[1], y), (target[0], v), "data", "data", axesA=a, axesB=b, color=col, lw=1.0, ls=(0, (4, 3)), zorder=21))


# ------------------------------------------------------------------------------------------------------------- Chapter 2
def window_meshes():
    f = CACHE / "ch02_window_meshes.json"
    if not f.exists():
        import ch02_assets as c
        cw = c.cw; best = min(c.refined()["arc"], key=lambda v: abs(v["dofs"] - 650))["mesh"]
        f.write_text(json.dumps([dict(name=t, X=np.round(m.nodes, 3).tolist(), E=np.asarray(m.elements)[:, :3].tolist(), n=int(m.nodes.size)) for t, m in (("uniform", cw.triangles(12, 24)), ("graded", cw.triangles(12, 24, ("power", 2.0))), ("refined", best))]))
    return json.loads(f.read_text())


def window(theme):
    """Nose of an airliner, the piece of skin around one window, and three meshes of a quarter of it."""
    c = THEME[theme]; fig = plt.figure(figsize=(9.8, 5.9), facecolor=c["bg"]); W, H = 9.8, 5.9
    box = (0.0, 10.4, -2.35, 2.25); a = fig.add_axes([0.02 / W, 2.98 / H, 6.35 / W, 6.35 * 4.6 / 10.4 / H]); ramp(a, c["sky"], box, 0)
    for x, y, s in ((1.2, 1.75, 1.0), (7.9, 2.0, 1.3), (4.9, -2.1, 1.2)):
        for dx, dy, r in ((-0.5, 0, 0.22), (-0.15, 0.08, 0.3), (0.25, 0.05, 0.26), (0.6, -0.02, 0.18)):
            a.add_patch(Ellipse((x + s * dx, y + s * dy), 3.2 * r * s, 1.3 * r * s, fc="w", alpha=0.35 if theme == "light" else 0.07, lw=0, zorder=0.5))
    R = 1.55; t = np.linspace(0, 1, 60); nx = 0.55 + 3.3 * t; up = -0.25 + (R + 0.25) * (1 - (1 - t) ** 2.1) ** 0.62; lo = -0.25 - (R - 0.25) * (1 - (1 - t) ** 2.3) ** 0.55
    body = np.vstack([np.c_[nx, up], [[box[1] + 0.3, R], [box[1] + 0.3, -R]], np.c_[nx, lo][::-1]])
    solid(a, body, ("#d6dde4", "#ffffff", "#fbfcfd", "#dfe4ea", "#aeb8c3", "#77838f"), 2, lw=1.1)
    hull = Polygon(body, transform=a.transData)
    for x in np.arange(2.4, 10.5, 0.52):                         # frames, rows of rivets
        v = a.plot([x, x], [-R, R], color="#7f8b97", lw=0.5, alpha=0.55, zorder=2.2)[0]; v.set_clip_path(hull)
        q = a.scatter(np.full(34, x + 0.035), np.linspace(-R, R, 34), s=0.8, c="#66727e", lw=0, alpha=0.6, zorder=2.2); q.set_clip_path(hull)
    for y in (1.12, 0.78, -0.55, -1.0):
        v = a.plot([0, 10.7], [y, y], color="#7f8b97", lw=0.45, alpha=0.5, zorder=2.2)[0]; v.set_clip_path(hull)
    for y0, y1, col in ((-0.42, -0.20, ("#2f74b3", "#174a78")), (-0.50, -0.46, ("#d9a520", "#b98812"))):
        im = ramp(a, col, (0, 10.8, y0, y1), 2.3); im.set_clip_path(hull)
    glass = ("#101d2a", "#33536e", "#7fa3bd")
    for pts in ([(1.34, 0.62), (1.72, 0.60), (1.86, 0.97), (1.60, 0.955)], [(1.80, 0.60), (2.20, 0.58), (2.26, 0.93), (1.94, 0.975)], [(2.28, 0.58), (2.62, 0.57), (2.56, 0.86), (2.34, 0.92)]):
        solid(a, pts, glass, 2.6, lw=1.2, ec="#46525e")
    door = rounded(0.78, 1.55, 0.13) + [3.75, 0.02]; a.add_patch(Polygon(door, fc="none", ec="#46525e", lw=1.1, zorder=2.6)); a.add_patch(Rectangle((3.93, -0.03), 0.13, 0.05, fc="#46525e", lw=0, zorder=2.7)); g = rounded(0.2, 0.24, 0.06) + [3.75, 0.42]; solid(a, g, glass, 2.65, lw=0.8, ec="#46525e")
    win = [5.05 + 1.22 * k for k in range(5)]; wy = 0.28
    for x in win:
        a.add_patch(Polygon(rounded(0.52, 0.455, 0.11) + [x, wy], fc="#cfd6dd", ec="#6b7783", lw=0.7, zorder=2.6)); q = rounded(0.46, 0.395, 0.08) + [x, wy]; a.scatter(*(rounded(0.49, 0.425, 0.095)[::3] + [x, wy]).T, s=0.7, c="#59646f", lw=0, zorder=2.65)
        solid(a, rounded(0.422, 0.356, 0.076) + [x, wy], glass, 2.7, lw=0.8, ec="#3c4854"); a.add_patch(Polygon(np.array([(-0.12, -0.17), (-0.04, -0.17), (0.09, 0.17), (0.01, 0.17)]) + [x, wy], fc="w", alpha=0.22, lw=0, zorder=2.75))
    bare(a, box); z = 0.64; b = fig.add_axes([6.78 / W, 2.92 / H, 2.95 / W, 2.95 / H]); side = 0.80
    # the computed piece, plain sheet with a hole
    u = 0.6; hole = rounded(0.422, 0.356, 0.076); path = P(np.vstack([[(-u, -u), (u, -u), (u, u), (-u, u), (-u, -u)], hole[::-1], hole[-1:]]), [P.MOVETO] + [P.LINETO] * 3 + [P.CLOSEPOLY] + [P.MOVETO] + [P.LINETO] * (len(hole) - 1) + [P.CLOSEPOLY])
    ramp(b, ("#eef1f4", "#ffffff", "#d3dae1", "#b2bcc7"), (-u, u, -u, u), 2, PathPatch(path)); rng = np.random.default_rng(3); y = rng.uniform(-u, u, 420); x0 = rng.uniform(-u, u, 420); lc = LineCollection([[(s, v), (min(s + l, u), v)] for s, v, l in zip(x0, y, rng.uniform(0.08, 0.5, 420))], colors="#7d8996", linewidths=0.35, alpha=0.28, zorder=2.1); b.add_collection(lc); lc.set_clip_path(PathPatch(path, transform=b.transData))
    b.add_patch(PathPatch(path, fc="none", ec="#2b3540", lw=1.2, zorder=2.3)); b.add_patch(Polygon(hole * 0.965, fc="none", ec="#8f9aa6", lw=1.3, zorder=2.2))
    for s in (-0.45, -0.15, 0.15, 0.45):
        for h in (-1, 1):
            push(b, (s, h * u), (s, h * (u + 0.175)), c["load"]); push(b, (h * u, s), (h * (u + 0.095), s), c["load"])
    dark = dict(fontsize=11, ha="center", va="center", zorder=5); b.text(0, 0, "422 mm\n$\\times$\n356 mm", color=c["ink"], **dict(dark, fontsize=10)); b.text(0, 0.41, "1200 mm wide", color="#1f2937", **dark); b.text(0, -0.36, "corner radius\n76 mm", color="#1f2937", **dark); bare(b, (-side, side, -side, side))
    lens(fig, a, b, (win[2] - 0.6, win[2] + 0.6, wy - 0.6, wy + 0.6), (-u, u, -u, u), c["frame"])
    cm = LinearSegmentedColormap.from_list("size", pal.SIZES)
    for k, m in enumerate(window_meshes()):
        q = fig.add_axes([(0.55 + 3.12 * k) / W, 0.04 / H, 2.5 / W, 2.5 / H]); X, E = np.array(m["X"]), np.array(m["E"]); T = X[E]; ar = 0.5 * abs(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])); s = np.log(ar); q.add_collection(PolyCollection(T, array=s, cmap=cm, edgecolors=c["mesh"], linewidths=0.4)); q.set(xlim=(-4, 604), ylim=(-4, 604), aspect="equal"); q.axis("off"); q.set_title("%s, %d unknowns" % (m["name"], m["n"]), color=c["ink"], fontsize=11.5, pad=4)
    finish(fig, "ch02_meshes", theme)


# ------------------------------------------------------------------------------------------------------------- Chapter 3
def wall_shapes():
    f = CACHE / "ch03_wall_shapes.json"
    if not f.exists():
        from ch03_assets import WALL as w, FESystem, Material, T, wall_mesh
        from fea_engine.material import D_plane_strain

        def run(n, name, order=None):
            m = wall_mesh(n, name); e = getattr(T, name)(); X = m.nodes; s = FESystem(m, e, thickness=1.0); s.assemble_stiffness(D_plane_strain(Material(E=w["E"], nu=w["nu"], rho=1.0)), thickness=1.0, **({} if order is None else dict(gauss_order=order))); s.fix_dofs(np.flatnonzero(X[:, 0] < 1e-9), [0]); s.fix_dofs(np.flatnonzero(X[:, 0] > X[:, 0].max() - 1e-9), [0, 1])
            top = np.flatnonzero((np.abs(X[:, 1] - w["t"]) < 1e-9) & (X[:, 0] < w["span"] / 2 + 1e-9)); top = top[np.argsort(X[top, 0])]; F = np.zeros(s.n_dof); k = 2 if e.n_nodes in (6, 8) else 1; q = np.array([1, 4, 1]) / 6 if k == 2 else np.array([0.5, 0.5])
            for i in range(0, len(top) - 1, k):
                F[2 * top[i:i + k + 1] + 1] -= w["p"] * w["t"] / n * q
            s.F[:] = F; U = np.asarray(s.solve_static()).reshape(-1, 2); return X, np.asarray(m.elements), U, float(-U[np.argmin(np.hypot(*X.T)), 1])
        X, _, U, ref = run(8, "Quad8PlaneStress"); lines = []
        for y in (0.0, 0.5):
            i = np.flatnonzero((np.abs(X[:, 1] - y) < 1e-9) & (X[:, 0] < 2 + 1e-9)); i = i[np.argsort(X[i, 0])]; lines.append([X[i].tolist(), U[i].tolist()])
        rows = []
        for name, order, t in (("Tri3PlaneStress", None, "triangles"), ("Quad4PlaneStress", None, "four nodes, four points"), ("Quad4PlaneStress", 1, "four nodes, one point"), ("Quad8PlaneStress", None, "eight nodes")):
            X, E, U, d = run(2, name, order); rows.append(dict(name=t, X=X.tolist(), E=E.tolist(), U=U.tolist(), share=d / ref))
        f.write_text(json.dumps(dict(ref=ref, lines=lines, rows=rows)))
    return json.loads(f.read_text())


def concrete(a, path, box, rng, z, tone=("#c9c7c1", "#b3b1ab"), n=900):
    """Cut concrete: grey paste with stones."""
    clip = PathPatch(path); ramp(a, tone, box, z, clip); q = np.c_[rng.uniform(box[0], box[1], n), rng.uniform(box[2], box[3], n)]; polys, cols = [], []
    for p in q:
        k = rng.integers(5, 9); r = rng.choice([0.012, 0.02, 0.032, 0.045], p=[0.4, 0.3, 0.2, 0.1]); t = np.sort(rng.uniform(0, 2 * np.pi, k)); polys.append(p + r * np.c_[1.25 * np.cos(t), np.sin(t)] * rng.uniform(0.75, 1.1, (k, 1))); cols.append(mix("#a19f99", "#d6d3cc", rng.random()))
    pc = PolyCollection(polys, facecolors=cols, edgecolors="#8d8b85", linewidths=0.2, zorder=z + 0.05, rasterized=True); a.add_collection(pc); pc.set_clip_path(PathPatch(path, transform=a.transData)); a.add_patch(PathPatch(path, fc="none", ec="#35332f", lw=1.3, zorder=z + 0.1))


def wall(theme):
    """Section through the wall between two thick blocks with water on one side; below, the computed half with four elements."""
    c = THEME[theme]; d = wall_shapes(); rng = np.random.default_rng(5); W, H = 9.8, 5.45; fig = plt.figure(figsize=(W, H), facecolor=c["bg"]); box = (-3.3, 3.3, -0.78, 1.52); a = fig.add_axes([0.0, 1.98 / H, 1.0, W * 2.3 / 6.6 / H])
    ramp(a, c["water"][::-1], (box[0], box[1], 0.0, box[3]), 0); ramp(a, c["sky"], (box[0], box[1], box[2], 0.3), 0.1)
    for y in np.linspace(0.62, 1.48, 9):                         # light in the water
        x = np.linspace(-3.3, 3.3, 260); a.plot(x, y + 0.016 * np.sin(5.2 * x + 9 * y) + 0.011 * np.sin(11 * x - 5 * y), color="w", lw=0.8, alpha=0.20, zorder=0.3)
    q = np.c_[rng.uniform(-2, 2, 46), rng.uniform(0.55, 1.5, 46)]
    for p, r in zip(q, rng.uniform(0.007, 0.022, 46)):
        a.add_patch(Circle(p, r, fc="w", ec="w", alpha=0.32, lw=0.4, zorder=0.4))
    o = [(-3.0, -0.5), (-2, -0.5), (-2, 0), (2, 0), (2, -0.5), (3.0, -0.5), (3.0, 1.0), (2, 1.0), (2, 0.5), (-2, 0.5), (-2, 1.0), (-3.0, 1.0), (-3.0, -0.5)]; concrete(a, P(o), (-3, 3, -0.5, 1.0), rng, 2, n=5200)
    for s in (-1, 1):                                            # held at the back
        a.add_patch(Rectangle((min(s * 3.0, s * 3.3), -0.72), 0.3, 1.94, fc="#7b818a", ec="#2b3038", lw=1.0, zorder=1.9)); [a.plot([s * 3.0, s * 3.3], [y, y + s * 0.0 + 0.16], color="#4b515a", lw=0.8, zorder=1.95) for y in np.arange(-0.7, 1.05, 0.12)]
    for x in np.linspace(-1.85, 1.85, 13):
        push(a, (x, 0.83), (x, 0.515), "#ffffff" if theme == "light" else c["load"], 2.2, 6, 0.3)
    lab = dict(ha="center", va="center", fontsize=12, zorder=8); st = [pe.withStroke(linewidth=2.6, foreground="#173e55")]; a.text(-1.0, 1.14, "water, pressure 0.6 MPa", color="w", path_effects=st, **lab); cs = [pe.withStroke(linewidth=3.2, foreground="#e4e2dc")]
    a.text(-0.95, 0.25, "concrete wall, 0.5 m thick", color="#1f2937", path_effects=cs, **lab); a.text(-2.5, 0.25, "thick\nblock", color="#1f2937", path_effects=cs, **lab); a.text(-1.02, -0.56, "dry side", color=c["ink"], **lab); span(a, (-2, -0.2), (2, -0.2), "", c["ink"]); a.text(-1.02, -0.32, "4 m", color=c["ink"], **lab)
    a.add_patch(Rectangle((0, -0.66), 3.0, 1.82, fc="none", ec=c["frame"], lw=1.8, ls=(0, (5, 3)), zorder=9)); a.text(1.02, -0.56, "computed half", color=c["frame"], **lab); bare(a, box)
    s = 0.42 / d["ref"]; cols = (pal.PINK, pal.LOWER, pal.CRACK, pal.PLATE); order = {3: [0, 1, 2], 4: [0, 1, 2, 3], 8: [0, 4, 1, 5, 2, 6, 3, 7]}
    for k, (r, col) in enumerate(zip(d["rows"], cols)):
        w = 2.38; b = fig.add_axes([(0.06 + 2.44 * k) / W, 0.02 / H, w / W, w * 1.72 / 3.24 / H]); Y = np.array(r["X"]) + s * np.array(r["U"]); E = np.array(r["E"]); b.add_collection(PolyCollection(Y[E[:, order[E.shape[1]]]], facecolors=col, edgecolors=c["mesh"], linewidths=0.7)); b.add_patch(Rectangle((3.0, -0.6), 0.12, 1.7, fc="#8b93a7", ec=c["mesh"], lw=0.7))
        for X, U in d["lines"]:
            b.plot(*(np.array(X) + s * np.array(U)).T, color=c["ink"], lw=1.6, ls=(0, (4, 2)))
        bare(b, (-0.08, 3.16, -0.64, 1.08)); fig.text((0.06 + 2.44 * k + w / 2) / W, 1.60 / H, "%s:\n%.0f %% of the deflection" % (r["name"].capitalize(), 100 * r["share"]), color=c["ink"], fontsize=11, ha="center", va="center", linespacing=1.25)
    finish(fig, "ch03_opening", theme)


# ------------------------------------------------------------------------------------------------------------- Chapter 22
def car(a, x, y, s=1.0, z=6):
    """Small car seen from the side, driving to the right; x is the middle, y the road."""
    f = lambda q: np.array(q) * s + [x, y]
    a.add_patch(Ellipse((x, y + 0.02), 4.1 * s, 0.16, fc="k", alpha=0.35, lw=0, zorder=z - 0.1))
    body = [(-1.98, 0.32), (-2.0, 0.78), (-1.90, 0.98), (-1.62, 1.36), (-1.25, 1.50), (0.05, 1.50), (0.42, 1.40), (1.05, 0.95), (1.75, 0.84), (2.0, 0.66), (2.0, 0.34), (1.9, 0.26), (-1.9, 0.26)]
    solid(a, f(body), ("#f06a5d", "#d63b30", "#a81f19"), z, lw=1.0)
    for g in ([(-1.55, 0.97), (-1.33, 1.32), (-0.62, 1.38), (-0.62, 0.97)], [(-0.50, 0.97), (-0.50, 1.385), (0.02, 1.385), (0.33, 1.29), (0.80, 0.97)]):
        solid(a, f(g), ("#1b2a38", "#5d7f99"), z + 0.1, lw=0.8)
    for g in ([(-0.56, 0.36), (-0.56, 0.93)], [(0.72, 0.42), (0.80, 0.92)], [(-1.35, 0.42), (-1.62, 0.9)]):
        a.plot(*f(g).T, color="#6d120e", lw=0.7, zorder=z + 0.1)
    a.add_patch(Ellipse(f((1.84, 0.70)), 0.24 * s, 0.13 * s, fc="#fff4c4", ec="#6d120e", lw=0.5, zorder=z + 0.2)); a.add_patch(Rectangle(f((-1.99, 0.72)), 0.1 * s, 0.16 * s, fc="#7d0f0f", lw=0, zorder=z + 0.2)); a.plot(*f([(-0.38, 0.85), (-0.2, 0.85)]).T, color="#5a0f0c", lw=1.3, zorder=z + 0.2)
    for w in (-1.27, 1.25):
        m = f((w, 0.31)); a.add_patch(Circle(m, 0.38 * s, fc="#3a0b09", lw=0, zorder=z + 0.15))
        for r, k in ((0.31, "#15171a"), (0.205, "#c7ced6"), (0.17, "#8f99a4"), (0.05, "#e9edf1")):
            a.add_patch(Circle(m, r * s, fc=k, ec="#0c0d0f", lw=0.5, zorder=z + 0.3))
        for g in np.radians(np.arange(0, 360, 72)):
            a.plot([m[0], m[0] + 0.18 * s * np.cos(g)], [m[1], m[1] + 0.18 * s * np.sin(g)], color="#dfe4e9", lw=1.1, zorder=z + 0.35)


def bridge(theme):
    """Bridge of 20 m with a car as the moving load; domain of the network."""
    c = THEME[theme]; rng = np.random.default_rng(8); W, H = 9.8, 3.75; fig = plt.figure(figsize=(W, H), facecolor=c["bg"]); box = (-3.6, 23.6, -5.0, 5.4); a = fig.add_axes([0.02 / W, 0.55 / H, 6.95 / W, 6.95 * 10.4 / 27.2 / H]); ramp(a, c["sky"], (box[0], box[1], -4.2, box[3]), 0)
    x = np.linspace(box[0], box[1], 400); a.fill_between(x, -4.2, 0.9 + 0.55 * np.sin(0.33 * x + 1) + 0.25 * np.sin(0.9 * x), color=c["hill"][0], lw=0, zorder=0.4); a.fill_between(x, -4.2, -0.9 + 0.35 * np.sin(0.5 * x + 3), color=c["hill"][1], lw=0, zorder=0.5)
    for tx, s in ((2.8, 0.9), (4.1, 1.1), (15.9, 1.0), (17.4, 1.25), (18.8, 0.85)):
        a.add_patch(Rectangle((tx - 0.08 * s, 0.3), 0.16 * s, 1.5, fc="#5b4634", lw=0, zorder=0.55)); [a.add_patch(Circle((tx + 1.5 * dx * s, 1.9 + 1.5 * dy * s), 1.5 * r * s, fc=mix(c["grass"][1], c["grass"][0], k), lw=0, zorder=0.6)) for dx, dy, r, k in ((-0.28, 0, 0.42, 0.1), (0.3, 0.05, 0.40, 0.3), (0, 0.38, 0.45, 0.6))]
    ramp(a, c["water"], (box[0], box[1], box[2], -3.55), 0.7)
    for y in (-3.8, -4.1, -4.45, -4.8):
        a.plot(x, y + 0.05 * np.sin(2.6 * x + 7 * y), color="w", lw=0.8, alpha=0.30, zorder=0.75)
    for s, x0 in ((-1, 0.0), (1, 20.0)):                          # banks and abutments
        e = lambda v: x0 + s * v; solid(a, [(e(4), -5.0), (e(-3.6), -5.0), (e(-2.4), -3.6), (e(-0.5), -2.6), (e(0.0), -1.6), (e(4), -1.6)], c["grass"], 1, lw=0.6, ec="#2d3d25")
        solid(a, [(e(-0.7), -3.0), (e(-0.7), -1.42), (e(0.75), -1.42), (e(0.75), 0.0), (e(4), 0.0), (e(4), -3.0)], ("#d2d0ca", "#8f8d87"), 1.2, lw=0.9); solid(a, [(e(0.55), -0.28), (e(4), -0.28), (e(4), 0.02), (e(0.55), 0.02)], ("#5d6168", "#3d4046"), 1.4, lw=0.6)
    solid(a, [(-0.45, -0.95), (20.45, -0.95), (20.45, -0.25), (-0.45, -0.25)], ("#dedcd6", "#c2c0ba", "#96948e"), 3, lw=1.0); solid(a, [(-0.5, -0.27), (20.5, -0.27), (20.5, 0.0), (-0.5, 0.0)], ("#5d6168", "#3d4046"), 3.1, lw=0.7); a.plot([-0.45, 20.45], [-0.62, -0.62], color="#85837d", lw=0.6, zorder=3.1)
    a.add_patch(Polygon([(0, -0.95), (-0.36, -1.40), (0.36, -1.40)], fc="#3f6f94", ec="#15222d", lw=0.9, zorder=3.2)); a.add_patch(Circle((20, -1.17), 0.21, fc="#3f6f94", ec="#15222d", lw=0.9, zorder=3.2))
    for v in np.arange(-3.4, 23.7, 1.5):                          # railing behind the car
        a.plot([v, v], [0, 1.02], color="#8a949f", lw=1.1, zorder=3.6)
    [a.plot([box[0], box[1]], [y, y], color="#a9b2bc", lw=1.3 if y > 1 else 0.8, zorder=3.6) for y in (1.02, 0.68, 0.36)]
    xc = 6.0; car(a, xc, 0.0); push(a, (xc, 3.9), (xc, 1.62), c["orange"], 3.2, 12, 0.38); a.text(xc + 0.45, 3.3, "$p=12$ kN at $x=vt$", color=c["orange"], fontsize=12, va="center", zorder=12); push(a, (8.35, 0.86), (10.6, 0.86), c["orange"], 2.6, 12, 0.32); a.text(9.4, 1.55, "$v$", color=c["orange"], fontsize=13, ha="center", va="center", zorder=12)
    solid(a, [(9.68, -1.32), (10.32, -1.32), (10.32, -0.95), (9.68, -0.95)], ("#ff7a72", "#c01f2b"), 5, lw=0.9); a.text(10, -1.85, "sensor at $L/2$", color=c["red"] if theme == "light" else "#ff8a92", fontsize=11.5, ha="center", va="center", zorder=12, path_effects=[pe.withStroke(linewidth=2.6, foreground="#ffffff" if theme == "light" else "#1c2a22")])
    st = [pe.withStroke(linewidth=2.6, foreground="#1d4f6d" if theme == "light" else "#0f2c3e")]; span(a, (0, -3.0), (20, -3.0), "$L=20$ m", "#ffffff" if theme == "dark" else "#16324a", -0.62, fontsize=12, path_effects=[pe.withStroke(linewidth=2.8, foreground="#e8f1f6" if theme == "light" else "#0f2c3e")]); bare(a, box)
    fig.text(3.5 / W, 3.42 / H, "(a) simply supported bridge under a moving load", color=c["ink"], fontsize=12, ha="center"); fig.text(3.5 / W, 0.28 / H, "$EI=2.4\\times10^9$ N m$^2$,  $m=3000$ kg/m,  damping ratio 0.025", color=c["ink"], fontsize=11.5, ha="center")
    b = fig.add_axes([7.72 / W, 0.72 / H, 2.0 / W, 2.45 / H]); r = np.random.default_rng(1); b.set_facecolor(c["panel"]); b.scatter(r.random(70), r.random(70), s=9, color=c["violet"], lw=0, zorder=3); b.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 1], yticks=[0, 1], xlabel="$x/L$", ylabel="$\\omega$ (band 0–5 Hz)"); b.set_yticklabels(["0", "$\\omega_{\\max}$"]); fig.text(8.6 / W, 3.42 / H, "(b) network domain $(x,\\omega)$", color=c["ink"], fontsize=12, ha="center"); b.tick_params(colors=c["soft"]); b.xaxis.label.set_color(c["ink"]); b.yaxis.label.set_color(c["ink"]); b.yaxis.set_label_coords(-0.09, 0.5); [s.set_color(c["soft"]) for s in b.spines.values()]
    finish(fig, "ch14_geom_fdpinn", theme)


# ------------------------------------------------------------------------------------------------------------- views in space
class View:
    """Parallel projection of points (x, y, z), z upwards, seen from the direction d."""
    def __init__(self, d):
        d = np.array(d, float) / np.linalg.norm(d); self.r = np.cross((0, 0, 1), d); self.r /= np.linalg.norm(self.r); self.u = np.cross(d, self.r)

    def __call__(self, q):
        q = np.asarray(q, float); return np.stack([q @ self.r, q @ self.u], -1)


def block(a, v, lo, hi, cols, z, ec="#1b2430", lw=0.9, sides=(1, -1)):
    """Box between two corners: top, side towards x (sign sides[0]) and side towards y (sign sides[1]); cols: colours of the three faces."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi; x = x1 if sides[0] > 0 else x0; y = y1 if sides[1] > 0 else y0
    solid(a, v([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]), cols[0], z, ec, lw); solid(a, v([(x, y0, z0), (x, y1, z0), (x, y1, z1), (x, y0, z1)]), cols[1], z, ec, lw); solid(a, v([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)]), cols[2], z, ec, lw)


def disc(v, m, r, n=60, axis="z"):
    t = np.linspace(0, 2 * np.pi, n); o = np.zeros((n, 3)); i, j = {"z": (0, 1), "x": (1, 2), "y": (0, 2)}[axis]; o[:, i], o[:, j] = r * np.cos(t), r * np.sin(t); return v(o + np.array(m, float))


def drum(a, v, m, r, h, cols, top, z, ec="#1b2430", lw=0.9, axis="z", shift=None):
    """Cylinder with its lower end at m; cols: colours across it."""
    from scipy.spatial import ConvexHull
    e = np.zeros(3); e["xyz".index(axis)] = h; q = np.vstack([disc(v, m, r, 60, axis), disc(v, np.array(m) + e, r, 60, axis)]); solid(a, q[ConvexHull(q).vertices], cols, z, ec, lw, across=True); solid(a, disc(v, np.array(m) + (e if shift is None else shift), r, 60, axis), top, z + 0.02, ec, lw)


def screw(a, v, m, r, z, axis="z", col=("#e8ecf0", "#8f99a4")):
    """Head of a hexagon socket screw."""
    e = np.zeros(3); e["xyz".index(axis)] = 1; h = 0.7 * r * (e if axis != "y" else -e); solid(a, disc(v, m, r, 24, axis), ("#5d6772", "#3c444d"), z, "#1b2430", 0.5); solid(a, disc(v, np.array(m) + h, r, 24, axis), col, z + 0.01, "#1b2430", 0.6); a.add_patch(Polygon(disc(v, np.array(m) + h, 0.5 * r, 7, axis), fc="#2a3037", lw=0, zorder=z + 0.03))


def clear(pic):
    """Picture with transparent background and smooth edges: the transparency follows from a picture on white and one on black."""
    from scipy.ndimage import distance_transform_edt
    pic.image(); q = []
    for col in ("white", "black"):
        pic.pl.set_background(col); pic.pl.render(); q.append(np.asarray(pic.pl.screenshot(return_img=True), float)[:, :, :3])
    al = np.clip(1 - (q[0] - q[1]).mean(axis=2) / 255, 0, 1); k = distance_transform_edt(al < 0.99, return_distances=False, return_indices=True); rgb = q[1][k[0], k[1]]; return np.dstack([np.clip(rgb, 0, 255), 255 * al]).astype(np.uint8)


def photo(pic):
    """Picture of a PyVista scene without its background."""
    im = clear(pic); used = im[:, :, 3] > 8; i, j = np.flatnonzero(used.any(axis=1)), np.flatnonzero(used.any(axis=0)); pic.corner = np.array([j[0], i[0]]); return im[i[0]:i[-1] + 1, j[0]:j[-1] + 1]


# ------------------------------------------------------------------------------------------------------------- Chapter 4
def bracket(theme):
    """Electronics box on its bracket on the table of a shaker; mesh and the first four modes."""
    import pyvista as pv
    import ch04_assets as c4
    from fea_engine import visualization as viz
    from fea_engine.mesh import Mesh
    from mesh_pictures import Picture, by_size
    c = THEME[theme]; W, H = 9.8, 5.7; fig = plt.figure(figsize=(W, H), facecolor=c["bg"]); a = fig.add_axes([0.0, 0.0, 4.15 / W, 1.0]); v = View((0.75, -1.0, 0.50))
    steel = (("#eef1f4", "#c5ccd4"), ("#8d97a2", "#6b7580"), ("#b9c1ca", "#8f99a4")); alu = (("#ffffff", "#d5dbe1"), ("#aab3bd", "#828c97"), ("#dfe4e9", "#b4bdc7")); box = (("#5b6b7d", "#45525f"), ("#2a333d", "#1d242c"), ("#3d4956", "#2b343e"))
    # table of the shaker
    m = (38, 30, -34); drum(a, v, (38, 30, -62), 40, 22, ("#2b3138", "#6b7580", "#3b434b", "#22282e"), ("#59636e", "#4a535d"), 1); drum(a, v, m, 78, 26, ("#59636f", "#c9d0d7", "#aab3bd", "#6d7783", "#4b545e"), ("#dfe4e9", "#b5bdc6"), 1.2)
    for x in np.arange(-24, 105, 25.0):
        for y in np.arange(-32, 100, 25.0):
            if np.hypot(x - m[0], y - m[1]) < 70:
                a.add_patch(Polygon(disc(v, (x, y, -8), 2.6, 20), fc="#4a535d", ec="#2a3037", lw=0.4, zorder=1.4))
    for y in (48, 0):
        block(a, v, (30, y, -8), (56, y + 12, 0), steel, 2 + (0.1 if y == 0 else 0))
    block(a, v, (0, 0, 0), (70, 60, 6), alu, 3)
    for y in (54, 6):
        for x in (36.5, 49.5):
            screw(a, v, (x, y, 6), 3.4, 3.3)
    block(a, v, (0, 0, 6), (6, 60, 110), alu, 3.6); solid(a, v([(6, 0, 6), (11, 0, 6), (6, 0, 11)]), ("#c9d0d7", "#aab3bd"), 3.62, lw=0.6); solid(a, v([(11, 0, 6), (11, 60, 6), (6, 60, 11), (6, 0, 11)]), ("#eef1f4", "#c5ccd4"), 3.61, lw=0.5)
    # the box: lid, cooling ribs, plugs, label
    block(a, v, (6, 0, 60), (56, 60, 110), box, 4); a.plot(*v([(6, 0, 104), (56, 0, 104), (56, 60, 104)]).T, color="#12171c", lw=0.9, zorder=4.1)
    for y in np.arange(5, 58, 5.0):
        solid(a, v([(56, y, 64), (56, y + 2.6, 64), (56, y + 2.6, 101), (56, y, 101)]), ("#5b6875", "#39434d"), 4.2, lw=0.4)
    for x, y in ((10, 4), (52, 4), (52, 56), (10, 56), (31, 4), (31, 56)):
        screw(a, v, (x, y, 110), 1.9, 4.3)
    solid(a, v([(16, 14, 110), (46, 14, 110), (46, 46, 110), (16, 46, 110)]), ("#f7f9fb", "#d9dfe5"), 4.25, lw=0.5)
    for k, y in enumerate((39, 33, 27, 21)):
        a.plot(*v([(20, y, 110), (42 - 6 * (k % 2), y, 110)]).T, color="#2f74b3" if k == 0 else "#7f8a95", lw=2.2 if k == 0 else 1.1, zorder=4.3)
    for x in (19, 41):
        for r, q, h in ((8.0, ("#d5dbe1", "#8f99a4"), 0), (6.4, ("#59636e", "#2a3037"), -2.0), (4.7, ("#15191d", "#2b323a"), -2.0)):
            solid(a, disc(v, (x, h, 82), r, 40, "y"), q, 4.4 + 0.01 * (9 - r), lw=0.6)
        for g in np.radians(np.arange(0, 360, 60)):
            a.add_patch(Circle(v((x + 2.6 * np.cos(g), -2, 82 + 2.6 * np.sin(g))), 0.55, fc="#e0b94a", lw=0, zorder=4.6))
    for k, q in enumerate(("#4be08a", "#f2c230")):
        a.add_patch(Circle(v((27 + 6 * k, 0, 98)), 1.0, fc=q, ec="#10151a", lw=0.4, zorder=4.5))
    span(a, v((-14, 0, 0)), v((-14, 0, 110)), "", c["ink"]); a.text(*(v((-14, 0, 55)) - [3, 0]), "110 mm", color=c["ink"], fontsize=11.5, ha="right", va="center"); [a.plot(*v([(-1, 0, z), (-17, 0, z)]).T, color=c["soft"], lw=0.7, zorder=2.9) for z in (110, 0)]
    q0, q1 = v((8, -66, -40)), v((78, -66, -40)); a.annotate("", q0, q1, zorder=12, arrowprops=dict(arrowstyle="<|-|>,head_width=0.42,head_length=0.7", color=c["load"], lw=3.4, shrinkA=0, shrinkB=0)); a.text(*(v((43, -66, -40)) + [0, -9]), "shaking", color=c["load"], fontsize=12, ha="center", va="center", rotation=np.degrees(np.arctan2(*(q1 - q0)[::-1])))
    a.set(aspect="equal"); a.autoscale_view(); o = v(m)[0]; a.set(xlim=(o - 82, o + 82), ylim=(v((38, 30, -62))[1] - 48, v((6, 60, 110))[1] + 16)); a.axis("off"); a.text(0.5, 0.955, "Box of 1 kg on its bracket", transform=a.transAxes, color=c["ink"], fontsize=12.5, ha="center")
    d = c4.bracket(); up = lambda x: np.c_[x[:, 0], x[:, 2], -x[:, 1]] * 1e3; X, el, see = d["X"], d["el"][:, :8], (0.75, 0.50, 1.0); edge = "#2b3550"

    def picture(more):
        pic = Picture((1000, 1150)); more(pic); [pic.pl.remove_scalar_bar(n) for n in list(pic.pl.scalar_bars.keys())]; [pic.pl.add_mesh(pv.Box((30, 56, -8, 0, -y - 12, -y)), color=pal.STEEL) for y in (0, 48)]; pic.view(see); return photo(pic)
    shots = [("Mesh: %d bricks" % len(el), picture(lambda pic: by_size(pic, Mesh(up(X), el, 3))))]
    for i in range(4):
        u = d["Phi"][:, i].reshape(-1, 3); k = 0.016 / np.abs(u).max(); shots.append(("Mode %d: %.0f Hz" % (i + 1, d["f"][i]), picture(lambda pic: viz.plot_field(Mesh(up(X + k * u), el, 3), np.linalg.norm(u, axis=1) / np.linalg.norm(u, axis=1).max(), cmap="plasma", clim=(0, 1), show_edges=True, edge_color=edge, scalar_bar_title=" ", title=" ", show=False, plotter=pic.pl))))
    top = max(im.shape[0] for _, im in shots); wide = max(im.shape[1] for _, im in shots)
    for (t, im), (i, j) in zip(shots, ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2))):
        b = fig.add_axes([(4.25 + 1.86 * j) / W, (2.98 - 2.88 * i) / H, 1.76 / W, 2.36 / H]); b.imshow(im, interpolation="hanning"); m = (im.shape[1] - wide) / 2; b.set(xlim=(m, m + wide), ylim=(im.shape[0], im.shape[0] - top)); b.axis("off"); b.set_title(t, color=c["ink"], fontsize=11.5, pad=5)
    k = fig.add_axes([4.55 / W, 0.55 / H, 0.13 / W, 1.55 / H]); cb = fig.colorbar(matplotlib.cm.ScalarMappable(Normalize(0, 1), "plasma"), cax=k, ticks=[0, 1]); cb.ax.set_yticklabels(["none", "largest"], color=c["ink"], fontsize=11); cb.outline.set_edgecolor(c["soft"]); k.tick_params(length=0); fig.text(4.45 / W, 2.27 / H, "motion", color=c["ink"], fontsize=11.5)
    finish(fig, "ch04_meshes", theme)


# ------------------------------------------------------------------------------------------------------------- Chapter 13
def arm_mesh():
    f = CACHE / "ch09_arm_mesh.json"
    if not f.exists():
        import ch09_assets as c
        A = c.arm()["A"]; i, j = A.nodes; f.write_text(json.dumps(dict(X=np.round(A.mesh.nodes, 4).tolist(), E=np.asarray(A.mesh.elements)[:, :8].tolist(), act=int(i), sen=int(j), n=int(A.n))))
    d = json.loads(f.read_text()); return np.array(d["X"]), np.array(d["E"]), d["act"], d["sen"], d["n"]


def cable(a, pts, col, z):
    """Cable along the curve with these four control points."""
    q = np.array(pts, float); t = np.linspace(0, 1, 200)[:, None]; l = (1 - t) ** 3 * q[0] + 3 * t * (1 - t) ** 2 * q[1] + 3 * t ** 2 * (1 - t) * q[2] + t ** 3 * q[3]; a.plot(*l.T, color="#0c0f12", lw=5.2, solid_capstyle="round", zorder=z); a.plot(*l.T, color=col, lw=3.4, solid_capstyle="round", zorder=z + 0.01); a.plot(*(l + [-0.5, 0.5]).T, color="w", lw=0.7, alpha=0.4, zorder=z + 0.02)


def arm(theme):
    """Positioning arm on a base with clamp, actuator, distance sensor and controller."""
    c = THEME[theme]; X, E, i, j, n = arm_mesh(); v = View((-0.35, -1.0, 0.75)); W, H = 9.8, 5.35; fig = plt.figure(figsize=(W, H), facecolor=c["bg"]); a = fig.add_axes([0, 0, 1, 1]); mid = 0.5 * (X[:, 1].min() + X[:, 1].max()); th = X[:, 2].max(); L = X[:, 0].max()
    stone = (("#5a5f66", "#44484e"), ("#26292d", "#1c1f22"), ("#33373c", "#24272b")); steel = (("#f0f3f6", "#c9d0d7"), ("#8d97a2", "#6b7580"), ("#c3cad2", "#949ea9")); dark = (("#6a7683", "#4d5762"), ("#2b323a", "#1f252b"), ("#48525d", "#323a43")); S = (-1, -1)
    block(a, v, (-75, -45, -74), (365, 100, -52), stone, 1, sides=S); rng = np.random.default_rng(2); q = np.c_[rng.uniform(-73, 363, 1500), rng.uniform(-43, 98, 1500), np.full(1500, -52)]; a.scatter(*v(q).T, s=rng.uniform(0.2, 2.2, 1500), c="#9aa1a9", alpha=0.5, lw=0, zorder=1.1, rasterized=True)
    for x in np.arange(-55, 360, 40):
        for y in (-28, 82):
            a.add_patch(Polygon(disc(v, (x, y, -52), 3.2, 20), fc="#14171a", ec="#7b838c", lw=0.5, zorder=1.15))
    a.add_patch(Polygon(v([(10, mid - 30, -52), (L + 8, mid - 22, -52), (L + 8, mid + 8, -52), (10, mid + 18, -52)]), fc="k", alpha=0.28, lw=0, zorder=1.2))
    # stand of the sensor, behind the tip
    P_ = X[j]; block(a, v, (P_[0] + 12, 48, -52), (P_[0] + 44, 80, -44), dark, 1.6, sides=S); drum(a, v, (P_[0] + 28, 64, -44), 5.5, 118, ("#6b7580", "#f0f3f6", "#aab3bd", "#59636f"), ("#dfe4e9", "#aab3bd"), 1.7)
    # column, clamp and arm
    block(a, v, (-52, mid - 32, -52), (0, mid + 32, 0), steel, 2, sides=S)
    top = ([4, 5, 6, 7], [0, 1, 2, 3], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]); faces = np.vstack([E[:, f] for f in top]); Z = X[faces]; up = np.isclose(Z[:, :, 2], th).all(axis=1); half = 0.5 * (X[:, 1].max() - X[:, 1].min()); edge = lambda x: mid - (half + (0.5 * half - half) * x / L); front = np.isclose(Z[:, :, 1], edge(Z[:, :, 0]), atol=1e-2).all(axis=1)
    lx = Z.mean(axis=1)[:, 0] / L; g = lambda b, k: [mix(b[0], b[1], t) for t in np.clip(0.5 + 0.5 * np.sin(5.5 * lx[k] + 0.6), 0, 1)]
    a.add_collection(PolyCollection(v(Z[up]), facecolors=g(("#f7f9fb", "#ccd3da"), up), edgecolors="#7f8a95", linewidths=0.45, zorder=4)); a.add_collection(PolyCollection(v(Z[front]), facecolors=g(("#b4bdc7", "#8a949f"), front), edgecolors="#5b6570", linewidths=0.45, zorder=4)); o = [(0, edge(0), 0), (L, edge(L), 0), (L, edge(L), th), (L, 2 * mid - edge(L), th), (0, 2 * mid - edge(0), th), (0, edge(0), th), (L, edge(L), th)]; a.plot(*v(o).T, color="#1b2430", lw=1.1, zorder=4.1, solid_joinstyle="round")
    block(a, v, (-52, mid - 32, 0), (0, mid + 32, th + 20), steel, 4.4, sides=S); a.plot(*v([(-52, mid - 32, th), (0, mid - 32, th)]).T, color="#4b545e", lw=0.8, zorder=4.5)
    for y in (mid - 22, mid + 22):
        for x in (-40, -12):
            screw(a, v, (x, y, th + 20), 5.2, 4.6)
    # holder and actuator
    A_ = X[i]; block(a, v, (-44, mid - 13, th + 20), (-24, mid + 13, 112), dark, 5, sides=S); r = 15; drum(a, v, (A_[0], A_[1], th), 3.2, 30, ("#6b7580", "#f0f3f6", "#8d97a2"), ("#dfe4e9", "#aab3bd"), 5.05); drum(a, v, (A_[0], A_[1], th), 6.5, 4, ("#6b7580", "#f0f3f6", "#8d97a2"), ("#dfe4e9", "#aab3bd"), 5.04)
    drum(a, v, (A_[0], A_[1], th + 26), r, 60, ("#0d5b31", "#35c477", "#12904a", "#0a4425"), ("#2aa866", "#1a8a50"), 5.1); [a.plot(*disc(v, (A_[0], A_[1], h), r)[30:60].T, color="#083a20", lw=0.7, zorder=5.15) for h in (th + 34, th + 40, th + 46, th + 74)]; block(a, v, (-44, mid - 13, 98), (A_[0] + 20, mid + 13, 112), dark, 5.3, sides=S)
    for x in (-34, A_[0] - 12, A_[0] + 12):
        screw(a, v, (x, mid, 112), 3.4, 5.5)
    # distance sensor above the corner of the tip
    s = P_ + [0, 0, 44]; block(a, v, (s[0] - 6, s[1] + 14, s[2] + 10), (s[0] + 34, 70, s[2] + 20), dark, 5.6, sides=S); block(a, v, (s[0] - 13, s[1] - 9, s[2]), (s[0] + 13, s[1] + 16, s[2] + 34), (("#ff8a86", "#e2424c"), ("#8e1420", "#6d0d17"), ("#e2353f", "#a81824")), 5.7, sides=S); f = v((s[0], s[1] - 9, s[2] + 8)); a.add_patch(Ellipse(f, 12, 6.5, fc="#14171a", ec="#f4c9cb", lw=0.7, zorder=5.8)); a.plot(*v([(s[0], s[1], s[2]), P_ + [0, 0, th - P_[2]]]).T, color=c["red"], lw=6, alpha=0.25, zorder=5.65); a.plot(*v([(s[0], s[1], s[2]), P_ + [0, 0, th - P_[2]]]).T, color=c["red"], lw=1.8, zorder=5.66); a.add_patch(Circle(v(P_ + [0, 0, th - P_[2]]), 2.6, fc="#ffd9db", ec=c["red"], lw=1.4, zorder=5.67))
    # controller
    p0, p1 = v((A_[0], A_[1], 112)), v((s[0], s[1] + 4, s[2] + 34)); cw, ch = 124, 64; x0, y0 = v((192, mid, 0))[0] - 62, max(v((A_[0] + 20, mid + 13, 112))[1] + 2, p1[1] - 8); tone = ("#59646f", "#39424b", "#2b323a"); solid(a, rounded(cw, ch, 6) + [x0 + cw / 2, y0 + ch / 2], tone, 7, lw=1.1); solid(a, rounded(cw - 8, ch - 8, 4) + [x0 + cw / 2, y0 + ch / 2], ("#e6eaee", "#c5ccd4"), 7.1, lw=0.7); solid(a, rounded(62, 38, 2.5) + [x0 + 42, y0 + 36], ("#0b1a24", "#12303f"), 7.2, lw=1.0); t = np.linspace(0, 1, 200); sx, sy = x0 + 14 + 56 * t, y0 + 36
    [a.plot([x0 + 13, x0 + 71], [sy + h, sy + h], color="#2d5568", lw=0.4, zorder=7.25) for h in (-12, -6, 0, 6, 12)]; a.plot(sx, sy + 13 * np.exp(-3.2 * t) * np.cos(26 * t), color="#ff7a83", lw=1.5, zorder=7.3); a.plot(sx, sy + 9 * np.exp(-3.2 * t) * np.sin(26 * t), color="#5df0a2", lw=1.5, zorder=7.3)
    for k in range(2):
        m = (x0 + 87 + 21 * k, y0 + 43); a.add_patch(Circle(m, 7.2, fc="#2b323a", ec="#14181c", lw=0.8, zorder=7.2)); a.add_patch(Circle(m, 5.2, fc="#59646f", lw=0, zorder=7.21)); g_ = np.radians(60 + 70 * k); a.plot([m[0], m[0] + 5 * np.cos(g_)], [m[1], m[1] + 5 * np.sin(g_)], color="w", lw=1.5, zorder=7.22); a.add_patch(Circle((x0 + 87 + 21 * k, y0 + 27), 2.2, fc=("#3ddc84", "#ff5a68")[k], ec="#14181c", lw=0.6, zorder=7.2))
    a.text(x0 + cw / 2, y0 + 10.2, "controller with reduced model", fontsize=11, color="#1f2937", ha="center", va="center", zorder=7.4)
    yc = y0 + 38; cable(a, [p0, (p0[0], yc - 8), (p0[0] + 12, yc), (x0, yc)], c["load"], 6.5); cable(a, [p1, (p1[0], yc - 8), (p1[0] - 12, yc), (x0 + cw, yc)], c["red"], 6.5)
    a.text(p0[0] - 8, yc - 10, "force $u$", color=c["load"], fontsize=12.5, ha="right", va="center"); a.text(p1[0] + 8, yc - 2, "measured\ndisplacement $y$", color=c["red"], fontsize=12.5, ha="left", va="center"); y = v((A_[0] - 34, edge(0), th + 40)); push(a, v((A_[0] + 27, mid, th + 48)), v((A_[0] + 27, mid, th + 6)), c["load"], 3.0, 13, 0.36)
    lab = dict(fontsize=11.5, color=c["ink"], zorder=13); note = lambda t, p, q, **k: a.annotate(t, v(p), q, ha="center", va="center", arrowprops=dict(arrowstyle="-", color=c["soft"], lw=0.9), **lab)
    lo, hi = v([(-75, -45, -74), (365, 100, -52)]).min(0), v([(365, 100, -52)]).max(0); note("clamp", (-52, mid - 10, th + 4), v((-52, mid, 0)) + [-34, 14]); note("actuator", (A_[0] + 15, mid, th + 72), v((A_[0], mid, th + 72)) + [62, 6]); note("distance sensor", (s[0] + 13, s[1], s[2] + 14), v((s[0], s[1], s[2])) + [62, -6]); a.text(*v((158, -45, -63)), "aluminium arm: %s unknowns, of which the controller sees one" % "{:,}".format(n), ha="center", va="center", fontsize=11.5, color="#f2f4f6", zorder=13, rotation=np.degrees(np.arctan2(*(v((1, 0, 0)) - v((0, 0, 0)))[::-1])))
    a.set(xlim=(lo[0] - 32, hi[0] + 32), aspect="equal"); y_ = v((-75, -45, -74))[1] - 5, y0 + ch + 5; a.set_ylim(*y_); fig.set_size_inches(W, W * (y_[1] - y_[0]) / (hi[0] - lo[0] + 64)); a.axis("off"); finish(fig, "ch09_loop", theme)


# ------------------------------------------------------------------------------------------------------------- Chapter 15
def wing(theme):
    """Airliner from the front with the three parts; the parts of the model and their mesh at the pylon."""
    import pyvista as pv
    import ch11_assets as ca
    from fea_engine import visualization as viz
    from fea_engine.mesh import Mesh
    from mesh_pictures import Picture, coloured
    c = THEME[theme]; W, H = 9.8, 6.45; fig = plt.figure(figsize=(W, H), facecolor=c["bg"]); box = (-4.6, 17.2, -4.05, 2.8); h = 9.76 * (box[3] - box[2]) / (box[1] - box[0]); a = fig.add_axes([0.02 / W, 1 - (h + 0.02) / H, 9.76 / W, h / H]); ramp(a, c["sky"], box, 0); hull = ("#ffffff", "#f6f8fa", "#dfe5ea", "#a3aeba", "#7d8995")
    for x, y, s in ((9.5, 2.0, 1.5), (14.6, -2.6, 1.7), (2.9, -3.2, 1.3), (-3.6, 2.2, 1.0)):
        for dx, dy, r in ((-1.0, 0, 0.45), (-0.3, 0.16, 0.6), (0.5, 0.1, 0.5), (1.2, -0.04, 0.36)):
            a.add_patch(Ellipse((x + s * dx, y + s * dy), 3.0 * r * s, 1.2 * r * s, fc="w", alpha=0.33 if theme == "light" else 0.06, lw=0, zorder=0.5))
    solid(a, [(-0.13, 1.5), (0.13, 1.5), (0.08, 3.4), (-0.08, 3.4)], ("#f6f8fa", "#aeb8c3"), 1.5, lw=0.8); blue, gold, green = ("#7cc6ee", "#3fa7dc", "#1f6f9c"), ("#ffe08a", "#ffc84a", "#c98f12"), ("#7fe0c8", "#45c0a5", "#1e7f69")
    for s in (-1, 1):                                          # tailplane, wing, pylon, engine
        solid(a, [(0, 1.05), (s * 5.4, 1.60), (s * 5.4, 1.68), (0, 1.32)], ("#ffffff", "#aeb8c3"), 1.4, lw=0.7); t = np.linspace(0, 1, 40); x = 1.2 + 15.2 * t; y = -1.15 + 1.35 * t + 0.55 * t ** 2; w = 0.86 * (1 - t) ** 1.2 + 0.16; solid(a, np.vstack([np.c_[s * x, y + 0.42 * w], np.c_[s * x, y - 0.58 * w][::-1]]), blue if s > 0 else ("#ffffff", "#cdd5dc", "#8d98a4"), 3, lw=1.0)
        if s > 0:
            solid(a, [(16.36, 0.72), (16.5, 0.74), (16.75, 1.9), (16.68, 1.9)], blue, 2.9, lw=0.8)
        for x, col in ((s * 3.4, "#7d8995"), (s * 8.6, "#7d8995"), (s * 11.4, "#7d8995")):
            k = (abs(x) - 1.2) / 15.2; yy = -1.15 + 1.35 * k + 0.55 * k ** 2 - 0.5 * (0.86 * (1 - k) ** 1.2 + 0.16); a.add_patch(Ellipse((x, yy), 0.2, 0.34, fc="#8fb6cc" if s > 0 else "#aeb8c3", ec="#1b2430", lw=0.6, zorder=2.9))
        m = np.array([s * 5.6, -2.62]); solid(a, [(m[0] - 0.24, m[1] + 0.9), (m[0] + 0.24, m[1] + 0.9), (m[0] + 0.17, -0.95), (m[0] - 0.17, -0.95)], gold if s > 0 else ("#e6ebf0", "#9aa5b1"), 3.2, lw=1.0)
        o = green if s > 0 else ("#ffffff", "#cdd5dc", "#7d8995"); tt = np.linspace(0, 2 * np.pi, 120); out = np.c_[1.22 * np.cos(tt), 1.18 * np.sin(tt) - 0.05 * (np.sin(tt) < 0) * abs(np.sin(tt))] + m; solid(a, out, o, 3.6, lw=1.1)
        for k in range(12):
            f = k / 11; a.add_patch(Circle(m, 1.06 - 0.10 * f, fc=mix("#ffffff", "#8f9aa6", abs(2 * f - 0.7) / 1.3), lw=0, zorder=3.7 + 0.001 * k))
        a.add_patch(Circle(m, 0.95, fc="#0c1014", ec="#1b2430", lw=0.8, zorder=3.8))
        for g in np.linspace(0, 2 * np.pi, 23)[:-1]:            # blades of the fan
            r = np.linspace(0.27, 0.93, 12); b0 = g + 0.42 * (r - 0.27); b1 = b0 + 0.20 - 0.07 * r; q = np.vstack([np.c_[r * np.cos(b0), r * np.sin(b0)], np.c_[r * np.cos(b1), r * np.sin(b1)][::-1]]) + m; a.add_patch(Polygon(q, fc=mix("#59646f", "#c3cbd3", 0.5 + 0.5 * np.sin(g + 0.8)), ec="#20272e", lw=0.35, zorder=3.85))
        for k in range(10):
            f = k / 9; a.add_patch(Circle(m + [-0.07 * f, 0.08 * f], 0.27 * (1 - 0.92 * f), fc=mix("#2b323a", "#b9c2cb", f), lw=0, zorder=3.9 + 0.001 * k))
        th = np.linspace(0, 2.2 * np.pi, 60); a.plot(m[0] + 0.022 * th * np.cos(th) + 0.02, m[1] + 0.022 * th * np.sin(th), color="w", lw=1.1, zorder=3.95)
    solid(a, np.c_[2.0 * np.cos(np.linspace(0, 2 * np.pi, 160)), 2.05 * np.sin(np.linspace(0, 2 * np.pi, 160))], hull, 4, lw=1.2)
    solid(a, [(-1.75, -1.25), (-1.0, -1.95), (0, -2.12), (1.0, -1.95), (1.75, -1.25), (1.2, -1.5), (0, -1.68), (-1.2, -1.5)], ("#c5ced6", "#7d8995"), 4.05, lw=0.6)
    for k in range(18):
        f = k / 17; a.add_patch(Ellipse((-0.25 * f, -0.38 + 0.18 * f), 2.6 * (1 - f) + 0.05, 2.2 * (1 - f) + 0.05, fc="#ffffff", alpha=0.10, lw=0, zorder=4.1))
    glass = ("#101d2a", "#33536e", "#86a9c2")
    for s in (-1, 1):
        solid(a, [(s * 0.05, 0.62), (s * 0.72, 0.56), (s * 0.66, 1.04), (s * 0.05, 1.12)], glass, 4.3, ec="#46525e", lw=1.1); solid(a, [(s * 0.80, 0.55), (s * 1.24, 0.42), (s * 1.10, 0.86), (s * 0.74, 1.02)], glass, 4.3, ec="#46525e", lw=1.1)
    a.add_patch(Circle((0, -0.42), 0.62, fc="none", ec="#aab4be", lw=0.7, zorder=4.3)); st = [pe.withStroke(linewidth=2.6, foreground="#eaf4fb" if theme == "light" else "#1b2c3d")]; lab = dict(fontsize=12.5, color=c["ink"], ha="center", va="center", zorder=9, path_effects=st)
    a.text(10.6, 0.98, "wing", **lab); [a.annotate(t, p, q, arrowprops=dict(arrowstyle="-", color=c["ink"], lw=0.9), **lab) for t, p, q in (("pylon", (5.80, -1.32), (7.7, -1.72)), ("engine", (6.80, -2.8), (8.3, -3.05)))]; bare(a, box)
    # the model
    m = ca.wing(); X, E, part = m.X, m.mesh.elements[:, :8], m.part; up = lambda x: np.c_[x[:, 1], x[:, 2], x[:, 0]]; cols = (pal.UPPER, pal.LOWER, pal.PLATE); gap = 60; pic = Picture((1700, 1100)); face = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    for p in range(3):
        pic.pl.add_mesh(viz.to_pyvista(Mesh(up(X) + [0, -gap * p, 0], E[part == p], 3)).extract_surface(algorithm="dataset_surface"), color=cols[p])
    for z, sh in ((0.0, 0), (0.0, -gap), (-40.0, -gap), (-40.0, -2 * gap)):
        k = 1 if z == 0.0 else 0; q = E[part == 1][:, face[k]]; q = q[np.isclose(X[q][:, :, 2], z).all(axis=1)]; pts = up(X)[q.ravel()] + [0, sh + 0.4, 0]; pic.pl.add_mesh(pv.PolyData(pts, np.c_[np.full(len(q), 4), np.arange(4 * len(q)).reshape(-1, 4)].ravel()), color=pal.RED)
    pic.pl.add_mesh(pv.Box((-25, 0, -40, 50, -15, 265)), color=pal.STEEL); pic.view((-0.45, 0.55, 1.0)); im = photo(pic); at = lambda q: pic.at(q) - pic.corner; b = fig.add_axes([0.1 / W, 0.02 / H, 5.5 / W, 2.95 / H]); b.imshow(im, interpolation="hanning"); b.set(xlim=(-10, im.shape[1] + 10), ylim=(im.shape[0] + 5, -110)); b.axis("off"); b.set_anchor("S"); w = dict(fontsize=12, ha="center", va="center"); p, q = at((0, 30, 0)), at((800, 30, 0)); span(b, p, q, "", c["ink"]); b.text(*(0.5 * (p + q) + [-10, -48]), "800 mm", color=c["ink"], rotation=np.degrees(np.arctan2(-(q - p)[1], (q - p)[0])), **w)
    b.text(*at((560, 12, 140)), "wing", color="#10202c", **w); b.text(*(at((345, -80, 130)) + [30, 0]), "pylon", color=c["ink"], **w); b.text(*(at((420, -205, 90)) + [40, 0]), "engine", color=c["ink"], **w); fig.text(2.9 / W, 3.13 / H, "The model: three parts, joined at the red faces", color=c["ink"], fontsize=12, ha="center")
    pic = Picture((1200, 940)); coloured(pic, Mesh(up(X), E, 3), part, cols); pic.view((-0.5, -0.35, 1.0)); cam = pic.pl.camera; d = np.array([-0.5, -0.35, 1.0]); o = np.array([275.0, -48.0, 120.0]); cam.focal_point = tuple(o); cam.position = tuple(o + 900 * d); cam.parallel_scale = 112; im = clear(pic); b = fig.add_axes([5.85 / W, 0.05 / H, 3.85 / W, 3.0 / H]); b.imshow(im, interpolation="hanning"); b.axis("off"); fig.text(7.78 / W, 3.13 / H, "Its mesh at the pylon, from below", color=c["ink"], fontsize=12, ha="center")
    finish(fig, "ch11_meshes", theme)


FIGURES = dict(window=window, wall=wall, bracket=bracket, arm=arm, wing=wing, bridge=bridge)


def main(names=()):
    with plt.rc_context({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11, "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.grid": False}):
        for n in names or FIGURES:
            [FIGURES[n](t) for t in THEME]; print(n, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
