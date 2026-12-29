# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
real_tests.py -- tests and set-ups of the book drawn as they look, with the meshes and results of the computations.

    PYTHONPATH=fea_engine/src:rom_engine/src:rom_engine/tests python packages_book/book_v4/scripts/real_tests.py [roller specimens water pellet joint track]

roller ch13b_meshes, specimens ch22_specimens, water ch14_fluid, pellet ch14_pellet, joint ch14_joint, track appB_track_v4.  The plate in water is
computed here from the data of the text (cache/ch14_fluid.json); the meshes of pellet and joint are rebuilt from the dimensions of the studies.
Every figure is written twice, for the printed book and, with the ending _dark, for the dark pages.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle, ConnectionPatch, Polygon, Rectangle

import palette as pal
from real_figures import CACHE, THEME, finish, mix, push, ramp, solid, span
from real_materials import words
from real_scene import DARK, LOOK, STEEL, Scene, box, place, prism, rod, socket_screw, turned


def halo(col, w=2.6):
    return [pe.withStroke(linewidth=w, foreground=col)]


# ------------------------------------------------------------------------------------------------------------- Chapter 18
def disc(a, x, y, r, z):
    """Steel roller seen from its end."""
    for k in range(26):
        f = k / 25; a.add_patch(Circle((x - 0.10 * r * f, y + 0.14 * r * f), r * (1 - 0.80 * f), fc=mix("#7b8692", "#eef1f4", f), lw=0, zorder=z + 0.001 * k))
    a.add_patch(Circle((x, y), r, fc="none", ec="#1b2430", lw=1.3, zorder=z + 0.1)); a.add_patch(Circle((x, y), 0.24 * r, fc="#59636f", ec="#1b2430", lw=1.0, zorder=z + 0.1)); a.add_patch(Circle((x, y), 0.13 * r, fc="#aeb7c1", ec="#1b2430", lw=0.8, zorder=z + 0.11))


def roller_data():
    f = CACHE / "ch13b_roller_shapes.json"
    if not f.exists():
        import ch13b_assets as c
        P = c.pad()["P"]; X, E = P.mesh.nodes, P.mesh.elements; q = c.TEST[1]; u, l = P.solve(*q); U = np.zeros(2 * len(X)); U[P.free] = u; one = X + U.reshape(-1, 2); t = P.top[l > 0]; s = c.padtl(); e = c.weights(np.arange(len(c.TRAIN_TL)), 1e-2, False); g = c.TEST_TL[1]; z = None
        for k in (0.34, 0.67, 1.0):
            r = c.solve_reduced_contact_newton(e, P.f, s["V"], P.B, P.c(g[0], g[1] * k), U_lam=s["W"], q0=z, tol=1e-8); z = r.q
        two = X + s["P"].lift(r.u).reshape(-1, 2); f.write_text(json.dumps(dict(E=np.asarray(E).tolist(), one=np.round(one, 5).tolist(), two=np.round(two, 5).tolist(), touch=t.tolist(), m=int(P.m), q=list(q), g=list(g), on=np.flatnonzero(e.weights > 0).tolist(), n=int(e.n_selected), R=float(c.RAD))))
    return json.loads(f.read_text())


def roller(theme):
    """Steel roller on a rubber pad; full solution; solution with large displacements from a few elements."""
    c = THEME[theme]; d = roller_data(); R = d["R"]; W, H = 9.8, 8.75; fig = plt.figure(figsize=(W, H), facecolor=c["bg"]); s = Scene((2000, 1050)); B = 58
    s.put(box((-10, -8, -7), (130, B + 8, 0)), "#aeb7c1", "metal", 2.4); s.put(box((0, 0, 0), (120, B, 30)), "#454e58", "matt", 2.4); [socket_screw(s, (x, y, 0), 3.0, 2.2) for x in (-5, 125) for y in (4, B - 4)]
    s.put(rod((60, -6, 30 + R), (0, 1, 0), R, B + 12, 160), "#dfe4e9", "shiny", 2.4); s.put(rod((60, -20, 30 + R), (0, 1, 0), 5.0, B + 40, 60), "#aeb7c1", "shiny", 2.0)
    for y in (-17, B + 11):
        s.put(box((52, y, 24 + R), (68, y + 6, 60 + R)), DARK, "metal", 2.2)
    s.put(box((48, -17, 60 + R), (72, B + 17, 70 + R)), DARK, "metal", 2.2); s.arrow((60, B / 2, 71 + R), (0, 0, -1), 22, c["load"], 0.09); s.see((0.42, -1.0, 0.42)); a, at = place(fig, W, H, (1.7, 5.2, 6.4, 3.25), s, (0, 120, 0, 60)); k = np.array([0, 40]); p, q = at((0, -8, -7)) + k, at((120, -8, -7)) + k; span(a, p, q, "", c["ink"]); a.text(*((p + q) / 2 + [0, 34]), "120 mm", **words(c, rotation=np.degrees(np.arctan2(-(q - p)[1], (q - p)[0])))); note = lambda t, m, r, **o: a.annotate(t, at(m), r, arrowprops=dict(arrowstyle="-", color=c["ink"], lw=1.0), **words(c, **o)); note("steel roller,\nradius 20 mm", (76, -6, 38 + R), at((120, 0, 44 + R)) + [190, -60]); note("rubber pad,\n30 mm high", (120, 20, 16), at((120, 40, 16)) + [380, 10]); note("plate, pad\nfixed to it", (-6, -8, -3), at((-10, -8, 24)) + [-190, -40])
    for i, (key, col, x0, dep, on, t) in enumerate((("one", pal.LOWER, *d["q"], None, "Full solution at %.1f mm, %.1f mm deep; %d of %d top nodes touch (red)" % (*d["q"], len(d["touch"]), d["m"])), ("two", pal.PLATE, *d["g"], d["on"], "Large displacements, %.1f mm deep, computed from %d elements (red)" % (d["g"][1], d["n"])))):
        b = fig.add_axes([1.65 / W, (2.6 - 2.57 * i) / H, 6.5 / W, 2.2 / H]); Y, E = np.array(d[key]), np.array(d["E"]); f = [mix(col, "#7d8894", 0.10)] * len(E)
        for j in on or ():
            f[j] = "#e11d2e"
        b.add_collection(PolyCollection(Y[E], facecolors=f, edgecolors="#1b2430", linewidths=0.22, zorder=2)); y = 30 - dep + R; disc(b, x0, y, R, 3); solid(b, [(-4, -5), (124, -5), (124, 0), (-4, 0)], ("#c9d0d7", "#87919c"), 1.5, lw=1.0)
        if key == "one":
            b.plot(*Y[d["touch"]].T, "o", color="#e11d2e", ms=4.5, mec="#ffffff", mew=0.5, zorder=5)
        b.set(xlim=(-5, 125), ylim=(-5.2, 38.8), aspect="equal"); b.axis("off"); fig.text(4.9 / W, (4.97 - 2.57 * i) / H, t, **words(c, fontsize=12.5))
    fig.text(4.9 / W, 8.55 / H, "Rubber pad under a steel roller that can stand at any place", **words(c, fontsize=12.5)); finish(fig, "ch13b_meshes", theme)


# ------------------------------------------------------------------------------------------------------------- Chapter 21
def specimens(theme):
    """The three tests of delamination with their fixtures."""
    import ch22_meshes as c22
    c = THEME[theme]; mat, tests, *_ = c22.TESTS["AS4/PEEK"]; B, h = mat["width"], mat["arm_thickness"]; W, H = 9.8, 9.9; fig = plt.figure(figsize=(W, H), facecolor=c["bg"]); red = "#ff2d3f"; SEE = (0.36, -1.0, 0.42); load = c["load"]; note_ = dict(arrowstyle="-", color=c["ink"], lw=1.0)
    grey, light = "#87919c", "#c9d0d7"

    def specimen(s, end, a):
        s.put(box((0, 0, -h), (end, B, h)), "#39424c", "matt", 2.0); s.put(box((0, -0.12, -h), (end, 0.0, h)), "#f4f6f8", "paper", 1.6); s.line([(0, -0.16, 0), (end, -0.16, 0)], "#5b6570", 1.6); s.put(box((0, -0.42, -0.24), (a, -0.13, 0.24)), red, "flat", 0)
        for x in np.arange(np.ceil(a), min(a + 26, end - 2), 1.0):
            s.line([(x, -0.17, -h), (x, -0.17, -h + (1.1 if int(x) % 5 == 0 else 0.55))], "#1b2430", 1.8 if int(x) % 5 == 0 else 1.0)

    def dims(a, at, end, crack, low, first, second):
        for x1, z, t, col, off in ((crack, first, "crack %.1f mm" % crack, c["red"], 30), (end, second, "%.0f mm" % end, c["ink"], 34)):
            p, q = at((0, low, z)), at((x1, low, z)); span(a, p, q, "", col); a.text(*((p + q) / 2 + [0, off]), t, **words(c, color=col, zorder=9, path_effects=halo(c["bg"], 3.4), rotation=np.degrees(np.arctan2(-(q - p)[1], (q - p)[0]))))
    y0 = (6.75, 3.4, 0.0); hs = (2.85, 3.0, 3.05); size = (2100, 1100)
    # opening: hinges and grips
    end, a0 = 102.0, tests["dcb"][1]; s = Scene(size); specimen(s, end, a0)
    for sg in (1, -1):
        s.put(box((0, 0, min(sg * h, sg * (h + 1.4))), (15, B, max(sg * h, sg * (h + 1.4)))), light, "metal", 1.8)
        for i in range(5):
            s.put(rod((0, i * B / 5 + 0.1, sg * (h + 2.2)), (0, 1, 0), 2.0, B / 5 - 0.2, 40), light if i % 2 else grey, "shiny", 1.5)
        for i in (0, 2, 4):
            s.put(box((-0.8, i * B / 5 + 0.1, min(sg * (h + 3.6), sg * (h + 14))), (0.8, (i + 1) * B / 5 - 0.1, max(sg * (h + 3.6), sg * (h + 14)))), grey, "metal", 1.5)
        s.put(box((-0.8, 0.1, min(sg * (h + 7), sg * (h + 14))), (0.8, B - 0.1, max(sg * (h + 7), sg * (h + 14)))), grey, "metal", 1.5)
        for x0, x1 in ((-6, -0.8), (0.8, 6)):
            s.put(box((x0, -1, min(sg * (h + 10), sg * (h + 24))), (x1, B + 1, max(sg * (h + 10), sg * (h + 24)))), DARK, "metal", 2.0)
        [socket_screw(s, (x, y, h + 1.4), 1.5, 0.8) for x in (5, 11) for y in (5, B - 5)] if sg > 0 else None; s.arrow((0, B / 2, sg * (h + 40)), (0, 0, sg), 15, load, 0.085)
    for z0, z1 in ((h, h + 12), (-h - 12, -h)):
        s.put(box((end - 1, -4, z0), (end + 14, B + 4, z1)), DARK, "metal", 2.0)
    s.put(box((end + 0.2, -4, -h), (end + 14, B + 4, h)), DARK, "metal", 1.6); [socket_screw(s, (end + 6.5, y, h + 12), 2.6) for y in (3, B / 2, B - 3)]; s.see(SEE); a, at = place(fig, W, H, (1.2, y0[0], 7.4, hs[0]), s, (230, 230, 0, 40)); dims(a, at, end, a0, -4, -h - 7, -h - 22)
    a.annotate("hinge", at((13, 14, h + 1.4)), at((34, B, h + 22)), arrowprops=note_, **words(c)); a.annotate("grip of the\ntesting machine", at((-6, 4, h + 18)), at((-32, 0, h + 26)), arrowprops=note_, **words(c)); a.annotate("clamp (model)", at((end + 8, B, h + 12)), at((end + 10, B, h + 28)), arrowprops=note_, **words(c)); p, q = at((end + 17, 0, -h - 12)), at((end + 17, B, -h - 12)); span(a, p, q, "", c["ink"]); a.text(*((p + q) / 2 + [24, 14]), "%.1f mm" % B, **words(c, ha="left"))

    def support(s, x, tall, r=3.0):
        s.put(rod((x, -2.5, -h - r), (0, 1, 0), r, B + 5, 60), light, "shiny", 1.8); s.put(prism([(-7, 0), (7, 0), (7, tall - 1.2), (2.4, tall - 1.2), (0, tall - 3.0), (-2.4, tall - 1.2), (-7, tall - 1.2)], 0, B + 5).rotate_x(90, inplace=False).translate((x, B + 2.5, -h - 2 * r - tall + 1.4), inplace=False), DARK, "metal", 2.0)

    # mixed: lever
    a0, cc = tests["mmb"][1:3]; half = end / 2; s = Scene(size); specimen(s, end, a0); support(s, end - 1, 11); zb = -h - 6 - 11 + 1.4; zl = h + 15
    s.put(box((-14, -8, zb - 8), (end + 14, B + 8, zb)), "#6b7580", "metal", 2.0)
    s.put(box((0, 0, -h - 1.4), (13, B, -h)), light, "metal", 1.5); s.put(rod((0, 0, -h - 2.4), (0, 1, 0), 2.0, B, 40), light, "shiny", 1.5); s.put(box((-5, 1, zb), (5, B - 1, -h - 4.4)), DARK, "metal", 2.0)
    s.put(box((0, 0, h), (13, B, h + 1.4)), light, "metal", 1.5); s.put(rod((0, 0, h + 2.4), (0, 1, 0), 2.0, B, 40), light, "shiny", 1.5); s.put(box((-3, 4, h + 4.0), (3, B - 4, zl)), grey, "metal", 1.8)
    s.put(rod((half, -2.5, h + 3), (0, 1, 0), 3.0, B + 5, 60), light, "shiny", 1.8); s.put(box((half - 5, 2, h + 5.4), (half + 5, B - 2, zl)), grey, "metal", 1.8); s.put(box((-7, 5, zl), (half + cc + 9, B - 5, zl + 9)), "#6f8fae", "metal", 2.0); s.put(box((-7, 7, zl + 2), (half + cc + 9, 5.0, zl + 7)), "#5b7a98", "metal", 0)
    s.put(rod((half + cc, -1, zl + 12), (0, 1, 0), 3.0, B + 2, 60), light, "shiny", 1.8); s.put(prism([(-6, 0), (6, 0), (6, 9), (-6, 9)], 0, B - 6).rotate_x(90, inplace=False).translate((half + cc, B - 3, zl + 14), inplace=False), DARK, "metal", 2.0); s.arrow((half + cc, B / 2, zl + 23.5), (0, 0, -1), 14, load, 0.09); s.see(SEE); a, at = place(fig, W, H, (1.2, y0[1], 7.4, hs[1]), s, (200, 200, 0, 70)); dims(a, at, end, a0, -8, zb + 4, zb - 13)
    p, q = at((half, 5, zl + 15)), at((half + cc - 7, 5, zl + 15)); e = at((half + cc, 5, zl + 15)); span(a, p, e, "", c["ink"]); a.text(*((p + e) / 2 + [-6, -28]), "$c=%.1f$ mm" % cc, **words(c, rotation=np.degrees(np.arctan2(-(q - p)[1], (q - p)[0])))); a.annotate("lever", at((-4, 5, zl + 6)), at((-26, 5, zl + 15)), arrowprops=note_, **words(c)); a.annotate("roller", at((half + 3, -2.5, h + 3)), at((half + 28, -8, h + 1)), arrowprops=note_, **words(c, path_effects=halo(c["bg"], 3))); a.annotate("hinge", at((-2, 0, h + 2.4)), at((-26, 0, h + 8)), arrowprops=note_, **words(c))
    # sliding: three-point bending
    a0 = tests["enf"][1]; s = Scene(size); specimen(s, end, a0); [support(s, x, 11) for x in (1, end - 1)]; s.put(box((-14, -8, zb - 8), (end + 14, B + 8, zb)), "#6b7580", "metal", 2.0); s.put(rod((half, -2.5, h + 3), (0, 1, 0), 3.0, B + 5, 60), light, "shiny", 1.8); s.put(prism([(-2.6, 3.4), (2.6, 3.4), (7, 9), (7, 20), (-7, 20), (-7, 9)], 0, B + 3).rotate_x(90, inplace=False).translate((half, B + 1.5, h + 1.2), inplace=False), DARK, "metal", 2.0); s.arrow((half, B / 2, h + 21.6), (0, 0, -1), 15, load, 0.09); s.see(SEE); a, at = place(fig, W, H, (1.2, y0[2], 7.4, hs[2]), s, (200, 200, 0, 70)); dims(a, at, end, a0, -8, zb + 4, zb - 13); a.annotate("roller", at((end + 2, -2.5, -h - 3)), at((end + 24, -2, h + 6)), arrowprops=note_, **words(c)); a.annotate("loading nose", at((half + 7, 0, h + 14)), at((half + 36, 0, h + 24)), arrowprops=note_, **words(c))
    [fig.text(4.9 / W, (y + z + 0.12) / H, t, **words(c, fontsize=12.5)) for y, z, t in zip(y0, hs, ("Opening: double cantilever beam", "Mixed: bending with a lever (50 % sliding)", "Sliding: three-point bending"))]; finish(fig, "ch22_specimens", theme)


# ------------------------------------------------------------------------------------------------------------- Chapter 22: plate in water
def fluid_data():
    """Plate of the study on water: ratio of added to structural mass of three modes over the frequency, shape of the first mode, pressure below."""
    f = CACHE / "ch14_fluid.json"
    if not f.exists():
        sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "rom_engine" / "tests"))
        import plate_fixtures as pf
        from scipy.linalg import eigh
        s = pf.build_paper_plate_system(); X, r = s["coords"], s["free"]; K, M = s["K"][np.ix_(r, r)], s["M_dry"][np.ix_(r, r)]; lx, ly = s["Lx"], s["Ly"]; S = np.full(len(X), lx * ly / 256); S[np.isclose(abs(X[:, 0]), lx / 2)] /= 2; S[np.isclose(abs(X[:, 1]), ly / 2)] /= 2; R = np.linalg.norm(X[:, None] - X[None], axis=2); w_ = np.flatnonzero(r % 3 == 0); n = r[w_] // 3; rho, cw = 1000.0, 1500.0

        def added(w):
            k = w / cw; G = np.where(R > 0, np.exp(-1j * k * R) / (2 * np.pi * np.where(R > 0, R, 1)), 0); np.fill_diagonal(G, (1 - np.exp(-1j * k * np.sqrt(S / np.pi))) / (1j * k) / S); return (rho * S[:, None] * G * S[None])[np.ix_(n, n)]
        A = np.zeros_like(M); A[np.ix_(w_, w_)] = added(1e-3).real; lam, V = eigh(K, M + A); fr = np.linspace(5, 450, 60); out = {}
        for m in (1, 2, 4):
            v = V[:, m - 1]; z = np.array([v[w_] @ added(2 * np.pi * q) @ v[w_] for q in fr]) / (v @ M @ v); out[str(m)] = dict(f=float(np.sqrt(lam[m - 1]) / 2 / np.pi), re=z.real.tolist(), im=(-z.imag).tolist())
        w = np.zeros(len(X)); w[n] = V[w_, 0]; w /= w[np.argmax(abs(w))]; x, z = np.linspace(-0.62, 0.62, 249), np.linspace(-0.40, -0.004, 100); P = np.array([[np.sum(S * w / np.sqrt((X[:, 0] - a) ** 2 + X[:, 1] ** 2 + b * b)) for a in x] for b in z]) / (2 * np.pi); f.write_text(json.dumps(dict(freq=fr.tolist(), modes=out, w=w.tolist(), X=X.tolist(), p=(P / P.max()).round(4).tolist())))
    return json.loads(f.read_text())


def water(theme):
    """Vibrating plate in a rigid wall above water, cut open; added mass and radiation of three modes."""
    c = THEME[theme]; d = fluid_data(); W, H = 9.8, 7.3; fig = plt.figure(figsize=(W, H), facecolor=c["bg"]); X, w = np.array(d["X"]), np.array(d["w"]); n = 17; X, w = X.reshape(n, n, 2), w.reshape(n, n); s = Scene((2100, 1050)); a_, b_ = 0.2275, 0.1895; big, back, t = 0.62, 0.52, 0.016; amp = -0.035
    p = np.array(d["p"])[::-1]; col = matplotlib.colors.LinearSegmentedColormap.from_list("w", ["#2d7fb0", "#7cc0de", "#d9f1f7", "#fff3c4"] if theme == "light" else ["#143f5c", "#2f7fa8", "#8fd0e4", "#fff0b8"]); tex = (255 * col(np.clip(p, 0, 1) ** 0.8)[:, :, :3]).astype(np.uint8)
    s.sheet(np.array([[(-big, 0, -0.40), (-big, 0, 0)], [(big, 0, -0.40), (big, 0, 0)]]), tex, "flat"); s.put(box((big - 0.0005, 0, -0.40), (big, back, 0)), col(0.05)[:3], "paper", 0); s.line([(big, 0, -0.4), (big, back, -0.4), (big, back, 0)]); s.line([(-big, 0, 0), (-big, 0, -0.4), (big, 0, -0.4), (big, 0, 0)])
    for lo, hi in (((-big, 0, 0), (-a_, back, t)), ((a_, 0, 0), (big, back, t)), ((-a_, b_, 0), (a_, back, t))):
        s.put(box(lo, hi), "#7b8692", "matt", 0)
    for q in ([(-big, 0, t), (-a_, 0, t), (-a_, b_, t), (a_, b_, t), (a_, 0, t), (big, 0, t), (big, back, t), (-big, back, t), (-big, 0, t)], [(-big, 0, 0), (-big, 0, t)], [(-a_, 0, 0), (-a_, 0, t)], [(a_, 0, 0), (a_, 0, t)], [(big, 0, 0), (big, 0, t)], [(big, 0, 0), (big, back, 0), (big, back, t)], [(-big, 0, 0), (-a_, 0, 0)], [(a_, 0, 0), (big, 0, 0)]):
        s.line(q, width=2.2)
    from scipy.interpolate import RectBivariateSpline
    f = RectBivariateSpline(X[:, 0, 0], X[0, :, 1], w); gx, gy = np.linspace(-a_, a_, 81), np.linspace(0, b_, 41); Z = 0.008 + amp * f(gx, gy); GX, GY = np.meshgrid(gx, gy, indexing="ij"); th = 0.006
    top = pv.StructuredGrid(GX, GY, Z + th / 2).extract_surface(algorithm="dataset_surface"); s.pl.add_mesh(top, color="#d7dde3", smooth_shading=True, **LOOK["shiny"]); front = np.stack([np.c_[gx, 0 * gx - 0.002, Z[:, 0] - th / 2], np.c_[gx, 0 * gx - 0.002, Z[:, 0] + th / 2]], 1); s.sheet(front, np.full((4, 4, 3), (201, 80, 40), np.uint8), "flat"); [s.line(front[:, k] - [0, 0.001, 0], width=2.0) for k in (0, 1)]
    for v in np.linspace(-a_, a_, 9)[1:-1]:
        s.line(np.c_[np.full(41, v), gy, 0.0095 + th / 2 + amp * f(v, gy)[0]], "#7b8692", 1.0)
    for v in np.linspace(0, b_, 5)[1:-1]:
        s.line(np.c_[gx, np.full(81, v), 0.0095 + th / 2 + amp * f(gx, v)[:, 0]], "#7b8692", 1.0)
    e = np.array([-0.1422, 0.0711]); ze = 0.008 + amp * f(*e)[0, 0] + th / 2; s.put(rod((*e, ze), (0, 0, 1), 0.012, 0.008, 40), STEEL, "metal", 1.5); s.put(rod((*e, ze), (0, 0, 1), 0.004, 0.13, 30), "#dfe4e9", "metal", 1.4); s.put(rod((*e, ze + 0.12), (0, 0, 1), 0.045, 0.085, 90), "#4b5661", "metal", 2.2); s.put(rod((*e, ze + 0.205), (0, 0, 1), 0.030, 0.018, 90), "#87919c", "metal", 1.8); s.arrow((e[0] + 0.036, e[1], ze + 0.012), (0, 0, -1), 0.10, c["orange"], 0.06)
    s.see((0.26, -1.0, 0.52)); a, at = place(fig, W, H, (0.35, 3.2, 9.1, 3.75), s, (0, 0, 0, 0)); a.text(*(at((e[0] + 0.06, e[1], ze + 0.255))), "force $F(\\omega)$ at node 193", **words(c, color=c["orange"], ha="left", path_effects=halo(c["bg"], 3))); a.annotate("shaker", at((e[0] - 0.045, e[1], ze + 0.16)), at((e[0] - 0.19, e[1], ze + 0.21)), arrowprops=dict(arrowstyle="-", color=c["ink"], lw=1.0), **words(c)); a.text(*at((0.43, 0.30, t)), "rigid wall", **words(c, color="#ffffff", path_effects=halo("#2a323b"))); a.annotate("steel plate, 3 mm", at((0.12, 0.10, 0.0)), at((0.34, 0.36, 0.20)), arrowprops=dict(arrowstyle="-", color=c["ink"], lw=1.0, shrinkB=0), **words(c)); deep = words(c, color="#10202c" if theme == "light" else "#ffffff"); a.text(*at((0, -0.01, -0.285)), "water: $\\rho_f=1000$ kg/m$^3$, $c_f=1500$ m/s", **deep); a.text(*at((0, -0.01, -0.355)), "$p_i=i\\omega\\rho_f\\sum_j\\,\\frac{e^{-ikR_{ij}}}{2\\pi R_{ij}}\\,S_jv_j$", **dict(deep, fontsize=15)); a.text(*at((0.0, -0.01, -0.095)), "largest pressure", **words(c, color="#1f2937", path_effects=halo("#ffffff", 2)))
    fr = np.array(d["freq"]); cols = dict(zip("124", ("#2f7de1", "#7c5ce0", "#1fae7a") if theme == "dark" else ("#1f6fd6", "#5b3fc4", "#128a5e")))
    for k, (key, t_, yl) in enumerate((("re", "(b) added mass / mass of the plate", r"$\mathrm{Re}(\varphi^T M_f\varphi)\,/\,\varphi^T M_s\varphi$"), ("im", "(c) radiation term", r"$-\mathrm{Im}(\varphi^T M_f\varphi)\,/\,\varphi^T M_s\varphi$"))):
        b = fig.add_axes([(0.75 + 4.8 * k) / W, 0.55 / H, 4.0 / W, 2.1 / H]); b.set_facecolor(c["bg"])
        for m, q in d["modes"].items():
            b.plot(fr, q[key], color=cols[m], lw=2.2, label="mode %s (%.0f Hz)" % (m, q["f"]) if k == 0 else "mode " + m)
            if k == 0:
                b.plot(q["f"], np.interp(q["f"], fr, q[key]), "o", color=cols[m], ms=6.5, mec=c["bg"], mew=1.2)
        b.set(xlabel="frequency (Hz)", ylabel=yl, xlim=(0, 460), ylim=(0, 7.9) if k == 0 else (-0.04, 1.5)); b.grid(color=c["grid"], lw=0.7); b.set_axisbelow(True); b.tick_params(colors=c["soft"], length=3); [x.label.set_color(c["ink"]) for x in (b.xaxis, b.yaxis)]; [v.set_visible(j in ("left", "bottom")) or v.set_color(c["soft"]) for j, v in b.spines.items()]; b.legend(frameon=False, labelcolor=c["ink"], fontsize=10.5, loc="center right" if k == 0 else "upper left", bbox_to_anchor=(1.0, 0.66) if k == 0 else None); fig.text((2.75 + 4.8 * k) / W, 2.83 / H, t_, **words(c, fontsize=12.5))
    fig.text(4.9 / W, 7.12 / H, "(a) plate in a rigid wall on water, cut through the middle", **words(c, fontsize=12.5)); finish(fig, "ch14_fluid", theme)


# ------------------------------------------------------------------------------------------------------------- Chapter 22: pellet
def sector(r0, r1, nr, th0, th1, nt, z0, z1, nz):
    """Outer faces of a block of bricks in polar coordinates, and its element edges."""
    r, t, z = np.linspace(r0, r1, nr + 1), np.linspace(th0, th1, nt + 1), np.linspace(z0, z1, nz + 1); R, T, Z = np.meshgrid(r, t, z, indexing="ij"); return pv.StructuredGrid(R * np.cos(T), R * np.sin(T), Z).extract_surface(algorithm="dataset_surface")


def pellet(theme):
    """Fuel rod cut open; one pellet in its tube with the mesh; the part that is computed."""
    c = THEME[theme]; W, H = 9.8, 5.2; fig = plt.figure(figsize=(W, H), facecolor=c["bg"]); UO, ZR = "#8a6a52", "#b9c6d2"; Rp, Ri, Ro, h = 4.06, 4.10, 4.70, 6.75; q = np.pi / 2; fr = c["frame"]
    s = Scene((1000, 1900)); lo, hi = -34.5, 40.0; opened = (0.0, 1.5 * np.pi)
    s.put(turned([(Ri, lo), (Ro, lo), (Ro, 26), (Ri, 26)], *opened), ZR, "shiny", 2.0); s.put(turned([(Ri, 26), (Ro, 26), (Ro, hi), (Ri, hi)], *opened), ZR, "shiny", 2.0); s.put(turned([(0.0, hi), (Ro, hi), (Ro, hi + 2.5), (3.0, hi + 6), (0.0, hi + 6)]), ZR, "shiny", 2.0); s.put(turned([(0.0, lo - 5), (3.2, lo - 5), (Ro, lo - 2.5), (Ro, lo), (0.0, lo)]), ZR, "shiny", 2.0)
    for i in range(4):
        z0 = lo + 0.3 + 13.5 * i + 0.02 * i; s.put(turned([(0, z0), (3.6, z0), (Rp, z0 + 0.45), (Rp, z0 + 13.05), (3.6, z0 + 13.5), (0, z0 + 13.5)]), UO, "matt", 2.0)
    t = np.linspace(0, 1, 500); z0 = lo + 54.6; s.pl.add_mesh(pv.lines_from_points(np.c_[3.3 * np.cos(18 * np.pi * t), 3.3 * np.sin(18 * np.pi * t), z0 + 0.4 + (hi - z0 - 0.8) * t]).tube(radius=0.42, n_sides=14), color="#c9d0d7", smooth_shading=True, **LOOK["shiny"])
    see = (1.0, -1.0, 0.55); s.see(see); a, at = place(fig, W, H, (0.3, 0.1, 2.3, 4.7), s, (230, 70, 0, 0)); note = lambda x, m, r, **o: a.annotate(x, at(m), r, arrowprops=dict(arrowstyle="-", color=c["ink"], lw=1.0), **words(c, **o)); note("spring", (2.4, -2.4, 32), at((-6, -6, 32)) + [-30, -30], ha="right"); note("pellet", (2.9, -2.9, 12), at((-6, -6, 12)) + [-30, 0], ha="right"); note("tube", (-Ro * 0.70, -Ro * 0.70, -28), at((-6, -6, -28)) + [-30, 0], ha="right")
    mid = lo + 0.3 + 13.52 * 1.5; x0, x1 = at((-Ro, -Ro, 0))[0], at((Ro, Ro, 0))[0]; o = at((0, 0, mid + 6.75))[1], at((0, 0, mid - 6.75))[1]; f = Rectangle((x0 - 12, o[0] - 22), x1 - x0 + 24, o[1] - o[0] + 44, fc="none", ec=fr, lw=1.8, zorder=5, clip_on=False); a.add_patch(f)
    # one pellet in its tube, one quarter cut away, with the mesh of the computation mirrored
    s = Scene((1200, 1400)); keep = dict(show_edges=True, edge_color="#1b2430", line_width=1.2)
    s.pl.add_mesh(sector(0, Rp, 6, 0, 3 * q, 24, -h, h, 54), color=mix(UO, "#c98a4b", 0.45), **keep, **LOOK["matt"]); s.pl.add_mesh(sector(Ri, Ro, 3, 0, 3 * q, 24, -h, h, 54), color=ZR, **keep, **LOOK["matt"])
    s.see(see); b, bt = place(fig, W, H, (3.55, 0.35, 2.75, 4.2), s); top, bot = bt((-Ro * 0.71, -Ro * 0.71, h)), bt((-Ro * 0.71, -Ro * 0.71, -h)); [fig.add_artist(ConnectionPatch((f.get_x() + f.get_width(), y), p, "data", "data", axesA=a, axesB=b, color=fr, lw=1.0, ls=(0, (4, 3)), zorder=0, annotation_clip=False)) for y, p in ((f.get_y(), top), (f.get_y() + f.get_height(), bot))]
    # the eighth that is computed
    s = Scene((1250, 1300)); s.pl.add_mesh(sector(0, Rp, 6, 0, q, 8, 0, h, 27), color=mix(UO, "#c98a4b", 0.45), **keep, **LOOK["matt"]); s.pl.add_mesh(sector(Ri, Ro, 3, 0, q, 8, 0, h, 27), color=ZR, **keep, **LOOK["matt"]); see2 = (-1.0, -0.8, 0.75)
    for x, y in ((1.2, 1.0), (2.6, 1.2), (1.0, 2.7)):
        s.arrow((x, y, h + 0.05), (0, 0, -1), 1.3, c["load"], 0.09)
    for ang in (0.02, q - 0.02):
        v = np.array([np.cos(ang), np.sin(ang), 0])
        for z in (0.35, 1.0, 1.65):
            s.arrow((Ro + 0.05) * v + [0, 0, z], -v, 1.9, c["red"], 0.07)
        for z in (2.9, 4.2, 5.5):
            s.arrow((Ro + 0.05) * v + [0, 0, z], -v, 0.95, c["orange"], 0.09)
    s.see(see2); d, dt = place(fig, W, H, (6.45, 0.6, 3.35, 3.7), s, (20, 330, 60, 20)); side = max(((Ro, 0), (0, Ro)), key=lambda v: dt((*v, 0))[0]); right = lambda z, l: dt((side[0] * (1 + l / Ro), side[1] * (1 + l / Ro), z))[1]; edge = dt((side[0] * (1 + 2.1 / Ro), side[1] * (1 + 2.1 / Ro), 1.0))[0] + 25; d.text(*(dt((1.6, 1.6, h + 1.5)) + [0, -62]), "5 MPa", **words(c, color=c["load"])); d.text(edge, right(1.0, 1.9), "250 MPa", **words(c, color=c["red"], ha="left")); d.text(edge, right(4.2, 0.95), "50 MPa", **words(c, color=c["orange"], ha="left"))
    [fig.text(x / W, y / H, t_, **words(c, fontsize=12.5)) for x, y, t_ in ((1.85, 5.0, "Fuel rod, cut open"), (4.9, 5.0, "One pellet in its tube"), (8.05, 5.0, "Computed eighth"))]; finish(fig, "ch14_pellet", theme)


# ------------------------------------------------------------------------------------------------------------- Chapter 22: joint
RAD, ARC, SHUT = 1800.0, 600.0, 5.0
gap = lambda s: SHUT * (1 - (s / 300.0) ** 2)
bend = lambda s, z: ((RAD + z) * np.sin(s / RAD), (RAD + z) * np.cos(s / RAD) - RAD)
FAST = np.array([-270, -217.5, -165, -105, -52.5, 0, 52.5, 105, 165, 217.5, 270])
PARTS = dict(skin1=((-64, 0), lambda s: -2.0 + 0 * s), skin2=((0, 64), lambda s: -2.0 - gap(s)), strap=((-32, 32), lambda s: 0.0 * s))


def joint(theme):
    """Two skins and a strap with their eleven connectors: where such a joint lies, its mesh, its section."""
    c = THEME[theme]; W, H = 9.8, 6.6; fig = plt.figure(figsize=(W, H), facecolor=c["bg"]); fr = c["frame"]; cols = dict(skin1="#b9c6d2", skin2="#8fb3d6", strap="#e0b765"); used = dict(skin1=("skin 1", "#b9c6d2"), skin2=("skin 2", "#8fb3d6"), strap=("strap", "#e0b765"))
    # part of a fuselage
    s = Scene((1300, 1100)); R, L = 1.8, 3.4
    for k, (y0, y1, col) in enumerate(((-L, 0, "#dfe5ea"), (0, L, "#cfdce9"))):
        t = np.linspace(0, 2 * np.pi, 181); y = np.array([y0, y1]); T, Y = np.meshgrid(t, y, indexing="ij"); s.put(pv.StructuredGrid(R * np.sin(T), Y, R * np.cos(T)).extract_surface(algorithm="dataset_surface"), col, "shiny", 2.0, angle=60)
        for y in np.linspace(y0, y1, 6)[1:-1]:
            u = np.linspace(-np.pi, np.pi, 90); s.line(np.c_[1.002 * R * np.sin(u), np.full(90, y), 1.002 * R * np.cos(u)], "#97a3af", 1.0)
        for y in np.linspace(y0, y1, 7)[1:-1]:
            u, v = np.meshgrid(np.linspace(-0.5, 0.5, 14), np.linspace(-0.5, 0.5, 14), indexing="ij"); al = np.pi / 2 - 0.12 + 0.20 * v; q = pv.StructuredGrid(1.004 * R * np.sin(al), y + 0.26 * u, 1.004 * R * np.cos(al)).extract_surface(algorithm="dataset_surface"); s.pl.add_mesh(q, color="#24384a", **LOOK["shiny"]); s.line(np.vstack([np.c_[1.006 * R * np.sin(al[i, j]), y + 0.26 * u[i, j], 1.006 * R * np.cos(al[i, j])] for i, j in [(k_, 0) for k_ in range(14)] + [(13, k_) for k_ in range(14)] + [(k_, 13) for k_ in range(13, -1, -1)] + [(0, k_) for k_ in range(13, -1, -1)]]), "#5b6570", 2.0)
    for i in range(5):
        a0, a1 = -np.pi + i * 2 * np.pi / 5, -np.pi + (i + 1) * 2 * np.pi / 5; T, Y = np.meshgrid(np.linspace(a0, a1, 40), [-0.09, 0.09], indexing="ij"); s.pl.add_mesh(pv.StructuredGrid(1.008 * R * np.sin(T), Y, 1.008 * R * np.cos(T)).extract_surface(algorithm="dataset_surface"), color=cols["strap"], smooth_shading=True, **LOOK["metal"])
    [s.line(np.c_[1.009 * R * np.sin(t), np.full(181, y), 1.009 * R * np.cos(t)], width=1.6) for y in (-0.09, 0.09)]; t0 = 0.52; w = np.linspace(t0 - 0.24, t0 + 0.24, 20); q = np.vstack([np.c_[1.03 * R * np.sin(w), 0 * w - 0.22, 1.03 * R * np.cos(w)], np.c_[1.03 * R * np.sin(w[::-1]), 0 * w + 0.22, 1.03 * R * np.cos(w[::-1])], [[1.03 * R * np.sin(w[0]), -0.22, 1.03 * R * np.cos(w[0])]]]); s.line(q, fr, 6); s.put(turned([(0.985 * R, 0), (R, 0), (R, 0.01), (0.985 * R, 0.01)]).rotate_x(90, inplace=False).translate((0, -L, 0), inplace=False), "#87919c", "metal", 1.6); s.see((0.95, -0.75, 0.55)); a, at = place(fig, W, H, (0.05, 2.75, 3.75, 3.35), s); f1, f2 = at(q[19]), at(q[20])
    # the joint with its mesh
    s = Scene((2000, 1100)); n, m = 40, 4
    for k, ((y0, y1), low) in PARTS.items():
        S, Y, Z = np.meshgrid(np.linspace(-300, 300, n + 1), np.linspace(y0, y1, m + 1), [0.0, 2.0], indexing="ij"); x, z = bend(S, low(S) + Z); s.pl.add_mesh(pv.StructuredGrid(x, Y, z).extract_surface(algorithm="dataset_surface"), color=cols[k], show_edges=True, edge_color="#2b3550", line_width=1.1, **LOOK["metal"])
    for v in FAST:
        x, z = bend(v, 2.0); u = np.array([np.sin(v / RAD), 0, np.cos(v / RAD)]); s.put(rod((x, 16, z), u, 4.6, 1.0, 40), "#dfe4e9", "shiny", 1.4); s.put(prism(4.0 * np.c_[np.cos(np.radians(np.arange(0, 360, 60))), np.sin(np.radians(np.arange(0, 360, 60)))], 0, 3.2).translate((x, 16, z + 0.9), inplace=False), "#c9d0d7", "shiny", 1.5)
    s.see((0.42, -1.0, 0.95)); b, bt = place(fig, W, H, (4.0, 2.75, 5.75, 3.3), s, (0, 0, 0, 0)); lab = lambda k, p, d: b.annotate(used[k][0], bt(p), bt(p) + d, arrowprops=dict(arrowstyle="-", color=c["ink"], lw=1.0), **words(c)); X_ = lambda v, y, z: (bend(v, z)[0], y, bend(v, z)[1]); lab("skin1", X_(60, -56, 0), np.array([-30, 170])); lab("skin2", X_(-190, 56, -4), np.array([-120, -120])); lab("strap", X_(-240, -20, 2), np.array([-90, 200])); b.annotate("connector", bt(X_(0, 16, 6)), bt(X_(0, 16, 6)) + [90, -170], arrowprops=dict(arrowstyle="-", color=c["ink"], lw=1.0), **words(c)); p = [bt(X_(v, y, 0)) for v, y in ((-300, 64), (-300, -64))]; [fig.add_artist(ConnectionPatch(e, r, "data", "data", axesA=a, axesB=b, color=fr, lw=1.0, ls=(0, (4, 3)), zorder=0)) for e, r in ((f1, p[1]), (f2, p[0]))]
    # section through the connectors, height enlarged
    d = fig.add_axes([0.72 / W, 0.55 / H, 8.95 / W, 38 * 3 * 8.95 / 616 / H]); d.set_facecolor(c["bg"]); v = np.linspace(-300, 300, 241); nodes = np.linspace(-300, 300, n + 1)
    for k in ("skin2", "strap"):
        low = PARTS[k][1]; lo_, hi_ = np.c_[bend(v, low(v))], np.c_[bend(v, low(v) + 2)]; d.add_patch(Polygon(np.vstack([lo_, hi_[::-1]]), fc=cols[k], ec="#1b2430", lw=1.0, zorder=2)); [d.plot(*np.c_[bend(e, low(e)), bend(e, low(e) + 2)], color="#2b3550", lw=0.6, zorder=2.1) for e in nodes[1:-1]]
    for e in FAST:
        x0, z0 = bend(e, -3.0 - gap(e)); x1, z1 = bend(e, 4.0); d.plot([x0, x1], [z0, z1], color="#59636f", lw=4.2, zorder=1.5, solid_capstyle="butt"); d.plot([x0, x1], [z0, z1], color="#e8ecf0", lw=1.6, zorder=1.6, solid_capstyle="butt")
        for z, g in ((2.2, 1.9), (-2.0 - gap(e) - 1.9, 1.9)):
            x, y = bend(e, z); d.add_patch(Rectangle((x - 5, y), 10, g, fc="#c9d0d7", ec="#1b2430", lw=0.9, zorder=3))
    d.set(xlim=(-308, 308), ylim=(-32.5, 5.5), xlabel="along the arc (mm)", ylabel="height (mm)"); d.tick_params(colors=c["soft"], length=3); [x.label.set_color(c["ink"]) for x in (d.xaxis, d.yaxis)]; [q_.set_visible(j in ("left", "bottom")) or q_.set_color(c["soft"]) for j, q_ in d.spines.items()]; d.annotate("", (26, bend(26, -gap(26))[1]), (26, bend(26, 0)[1]), arrowprops=dict(arrowstyle="<|-|>,head_width=0.18,head_length=0.35", color=c["red"], lw=1.2, shrinkA=0, shrinkB=0), zorder=5); d.annotate("gap, 5 mm in the middle", (27, -2.6), (0, -16), arrowprops=dict(arrowstyle="-", color=c["red"], lw=1.0), **words(c, color=c["red"]))
    [fig.text(x / W, y / H, t_, **words(c, fontsize=12.5)) for x, y, t_ in ((1.95, 6.38, "Joint of two barrels of a fuselage"), (6.85, 6.38, "Model: two skins, strap and 11 connectors, 480 elements"), (5.2, 2.5, "Section through strap and skin 2 at the connectors, height enlarged 3 times"))]; finish(fig, "ch14_joint", theme)


# ------------------------------------------------------------------------------------------------------------- Appendix B
def track(theme):
    """Track with a soft place and a small bridge; deflection under the wheel and stiffness of the bed, true and found."""
    c = THEME[theme]; tr = json.loads((CACHE / "appB_track.json").read_text()); W, H = 9.8, 6.35; fig = plt.figure(figsize=(W, H), facecolor=c["bg"]); X0, X1 = 3.0, 33.0; left, wide = 0.85, 8.85; up = 1.75; dn = -2.75; h = wide * (up - dn) / (X1 - X0); a = fig.add_axes([left / W, (H - 0.42 - h) / H, wide / W, h / H]); rng = np.random.default_rng(6); soft, bridge = (9.0, 12.6), (21.0, 27.0); base = -0.62
    ramp(a, c["sky"], (X0, X1, -2, up), 0); soil = ("#a98a63", "#6f5638") if theme == "light" else ("#6f5a40", "#3d3022"); x = np.linspace(X0, X1, 400); a.fill_between(x, 0.10 + 0.10 * np.sin(0.7 * x) + 0.08 * np.sin(1.9 * x + 1), 0.72 + 0.22 * np.sin(0.45 * x + 1) + 0.12 * np.sin(1.3 * x), color=c["hill"][0], lw=0, zorder=0.5)
    solid(a, [(X0, dn), (X1, dn), (X1, base), (X0, base)], soil, 1, ec="none", lw=0); q = np.c_[rng.uniform(X0, X1, 2600), rng.uniform(dn, base, 2600)]; a.scatter(*q.T, s=rng.uniform(0.2, 2.4, 2600), c=[mix(soil[0], "#2b2118" if r < 0.5 else "#e0c79f", 0.45) for r in rng.random(2600)], lw=0, zorder=1.1, rasterized=True)
    t = np.linspace(0, np.pi, 70); o = np.c_[10.8 + 2.15 * np.cos(t), base - 1.35 * np.sin(t) * (1 + 0.06 * np.sin(5 * t))]; solid(a, o, ("#5f6f78", "#36454f"), 1.2, ec="#26323a", lw=0.8)
    for _ in range(46):
        r, g = 0.92 * np.sqrt(rng.random()), rng.uniform(0, np.pi); u, v = 10.8 + 2.0 * r * np.cos(g), base - 0.08 - 1.2 * r * np.sin(g); a.plot([u - 0.11, u + 0.11], [v, v], color="#8fc3de", lw=1.1, alpha=0.8, zorder=1.3)
    # bridge: opening with a stream, abutments, deck
    solid(a, [(21.4, base - 0.05), (26.6, base - 0.05), (26.6, dn), (21.4, dn)], ("#cfe3f0", "#9dbfd3") if theme == "light" else ("#26394a", "#1a2833"), 1.4, ec="none", lw=0); solid(a, [(21.4, dn), (26.6, dn), (26.6, -2.15), (21.4, -2.15)], c["water"], 1.5, ec="none", lw=0); [a.plot(np.linspace(21.5, 26.5, 90), v + 0.035 * np.sin(np.linspace(0, 40, 90) + 9 * v), color="#cfeaf6", lw=0.8, alpha=0.8, zorder=1.6) for v in (-2.25, -2.42, -2.6)]; con = ("#d9d6cd", "#a5a299")
    for z in ([(20.7, base - 0.45), (21.4, base - 0.45), (21.75, dn), (20.7, dn)], [(27.3, base - 0.45), (26.6, base - 0.45), (26.25, dn), (27.3, dn)]):
        solid(a, z, con, 1.7, lw=0.9)
    solid(a, [(20.7, base), (27.3, base), (27.3, base - 0.45), (20.7, base - 0.45)], con, 1.8, lw=0.9); a.plot([20.9, 27.1], [base - 0.34] * 2, color="#8b887f", lw=0.7, zorder=1.9)
    # ballast, sleepers, rail
    a.fill_between([X0, X1], base, -0.03, color="#5f5c57", lw=0, zorder=2); g = np.c_[rng.uniform(X0, X1, 3600), rng.uniform(base + 0.02, -0.02, 3600)]; P = []
    for u, v in g:
        k = rng.integers(5, 8); w = np.sort(rng.uniform(0, 2 * np.pi, k)); r = rng.uniform(0.03, 0.062, k); P.append(np.c_[u + r * np.cos(w), v + 0.85 * r * np.sin(w)])
    a.add_collection(PolyCollection(P, facecolors=[mix("#77736c", "#d3cec4", r) for r in rng.random(len(P))], edgecolors="#4a4743", linewidths=0.2, zorder=2.1))
    for s in np.arange(X0 + 0.3, X1, 0.6):
        solid(a, [(s - 0.13, -0.20), (s + 0.13, -0.20), (s + 0.10, 0.0), (s - 0.10, 0.0)], ("#e6e3da", "#a9a69d"), 3, ec="#34322e", lw=0.5)
    solid(a, [(X0, 0.0), (X1, 0.0), (X1, 0.17), (X0, 0.17)], ("#eef1f4", "#8d847b", "#5b4a3d"), 4, ec="#20262d", lw=0.6)
    xw, R = 15.6, 0.46
    for r0, col in ((R, "#eef1f4"), (0.40, "#4b545e"), (0.36, "#7b8592"), (0.17, "#59636f"), (0.11, "#c9d0d7"), (0.05, "#39414a")):
        a.add_patch(Circle((xw, 0.17 + R), r0, fc=col, ec="#20262d", lw=0.7, zorder=6))
    push(a, (xw, 0.17 + R + 0.95), (xw, 0.17 + R + 0.12), c["load"], 3.2, 8, 0.36); a.text(xw + 0.3, 1.38, "125 kN", **words(c, color=c["load"], ha="left", zorder=9, path_effects=halo(c["sky"][1]))); push(a, (xw + 0.75, 0.62), (xw + 2.6, 0.62), c["ink"], 1.6, 8, 0.24); a.set(xlim=(X0, X1), ylim=(dn, up), aspect="equal"); a.axis("off"); tag = words(c, color="#ffffff", zorder=9, path_effects=halo("#22282e")); a.text(10.8, -1.25, "soft place", **tag); a.text(24, -1.55, "small bridge", **tag); a.text(6.0, -1.5, "firm ground", **tag)
    x = np.array(tr["places"]); m = len(tr["k"]); edge = np.arange(m + 1) * 0.6; best = tr["a10"]; grey = "#7b8592" if theme == "light" else "#a4adb8"; bands = [(soft, "#7d6bb0"), (bridge, "#3f9fd0")]
    b1 = fig.add_axes([left / W, 2.65 / H, wide / W, 1.72 / H]); b2 = fig.add_axes([left / W, 0.55 / H, wide / W, 1.95 / H]); b1.plot(x, -1e3 * np.array(tr["data"]), "o", ms=4, mfc="none", color=c["ink"], label="measured"); b1.plot(x, -1e3 * np.array(tr["start"]), "--", color=grey, lw=1.8, label="uniform bed"); b1.plot(x, -1e3 * np.array(best["fit"]), color=c["red"], lw=2, label="bed that was found"); b1.set(ylabel="deflection under\nthe wheel (mm)", ylim=(0.8, 5.9)); b2.stairs(1e-6 * np.array(tr["k"]), edge, color=c["ink"], lw=1.8, label="true"); b2.stairs(1e-6 * np.array(best["k"]), edge, color=c["red"], lw=1.8, label="found"); b2.axhline(30, color=grey, ls="--", lw=1.8, label="start"); b2.set(xlabel="along the track (m)", ylabel="stiffness of the\nbed (MN/m$^2$)", ylim=(0, 97))
    for b in (b1, b2):
        b.set_facecolor(c["bg"]); b.set_xlim(X0, X1); [b.axvspan(*z, color=col, alpha=0.22, lw=0, zorder=0) for z, col in bands]; b.grid(color=c["grid"], lw=0.7); b.set_axisbelow(True); b.tick_params(colors=c["soft"], length=3); [v.label.set_color(c["ink"]) for v in (b.xaxis, b.yaxis)]; [v.set_visible(j in ("left", "bottom")) or v.set_color(c["soft"]) for j, v in b.spines.items()]; b.legend(ncol=3, loc="upper right", frameon=False, labelcolor=c["ink"]); b.yaxis.set_label_coords(-0.045, 0.5)
    b1.set_xticklabels([]); fig.text((left + wide / 2) / W, (H - 0.2) / H, "The track, cut open along the rail", **words(c, fontsize=12.5)); finish(fig, "appB_track_v4", theme)


FIGURES = dict(roller=roller, specimens=specimens, water=water, pellet=pellet, joint=joint, track=track)


def main(names=(), themes=tuple(THEME)):
    for n in names or FIGURES:
        for t in themes:
            with plt.rc_context():                                              # the style must not depend on the script that calls
                matplotlib.rcdefaults(); plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11, "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.grid": False}); FIGURES[n](t)
        print(n, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
