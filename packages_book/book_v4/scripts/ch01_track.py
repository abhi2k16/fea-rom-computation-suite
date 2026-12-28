# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch01_track.py -- the opening figure of Chapter 1: the track under two wheels as it looks, bent as the model computes it.

    python packages_book/book_v4/scripts/ch01_track.py

Reads cache/ch01_passage.json (written by ch01_assets.py).  Writes figures/ch01_rail.pdf for the printed book and figures/ch01_rail_dark.pdf,
which build_html.py takes for the dark pages.  Lengths are true to scale in metres; only the deflections are enlarged, E = 100 times.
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
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Circle, Polygon
from scipy.spatial import Voronoi

BOOK = Path(__file__).resolve().parents[1]
FIG, DATA = BOOK / "figures", BOOK / "cache" / "ch01_passage.json"
E = 0.1                                                          # metres in the drawing for 1 mm of deflection
X0, X1 = 12.35, 22.35
VOID, GAP, K_BED, AXLES = (17.1, 18.9), 2.0, 30.0, (15.5, 18.0)  # as in ch01_rail.py; mm, kN/m per mm
RAIL, SLEEPER, PITCH, R = 0.172, 0.21, 0.6, 0.46                 # heights of rail and sleeper, distance of sleepers, radius of a wheel
BASE, DEEP = -0.66, -1.34                                        # lower edge of the ballast, of the drawing

THEME = {
    "light": dict(bg="#ffffff", ink="#1f2937", soft="#5b6675", grid="#e3e7ec", sky=("#cfe3f3", "#ffffff"), stone=("#8d8a84", "#a39c90", "#77767a", "#b3aa9b"), gap="#2a2723",
                  soil=("#a98a63", "#7d6142"), sub="#c4ab84", concrete="#c9c8c2", tint="#8b5cf6", red="#e11d2e", load="#0f8a45", sound="#6b7280", band="#ece4fb", halo="#ffffff"),
    "dark": dict(bg="#141414", ink="#e8eaed", soft="#a4adb8", grid="#2c3136", sky=("#20303f", "#141414"), stone=("#7b7974", "#8f897e", "#66666b", "#9c9486"), gap="#0b0a09",
                 soil=("#6f5a40", "#46372a"), sub="#8a7657", concrete="#b4b3ad", tint="#a78bfa", red="#ff4d5a", load="#3ddc84", sound="#a4adb8", band="#2b2440", halo="#101010"),
}


def shade(c, f):
    """Lighter for f > 0, darker for f < 0."""
    c = np.array(to_rgb(c)); return tuple(np.clip(c + (1 - c) * f if f > 0 else c * (1 + f), 0, 1))


def stones(rng, bed, c):
    """Crushed stone: cells between random points, moved with the bed, each with facets lit from the upper left."""
    d = 0.066; gx, gy = np.meshgrid(np.arange(X0 - 0.5, X1 + 0.5, d), np.arange(BASE - 0.25, 0.2, d * 0.87))
    gx[1::2] += d / 2; pts = np.c_[gx.ravel(), gy.ravel()] + rng.uniform(-0.36, 0.36, (gx.size, 2)) * d
    v = Voronoi(pts); tri, col = [], []; light = np.array([-0.55, 0.83])
    for p, r in zip(pts, v.point_region):
        q = v.regions[r]
        if not (X0 - 0.2 < p[0] < X1 + 0.2 and BASE - 0.02 < p[1] < -0.035 - 0.05 * rng.random()) or -1 in q or not q:
            continue
        near = abs(p[0] - (18 + PITCH * round((p[0] - 18) / PITCH))) < 0.155
        if near and p[1] > -SLEEPER:
            continue
        w = v.vertices[q]; w = p + (w - p) * rng.uniform(0.86, 0.95)
        if near:
            w[:, 1] = np.minimum(w[:, 1], -SLEEPER)
        w = np.c_[w[:, 0], w[:, 1] - bed(w[:, 0], w[:, 1])]; m = w.mean(0); top = m + rng.uniform(-0.25, 0.25, 2) * d
        base = c["stone"][rng.integers(len(c["stone"]))]; tone = rng.uniform(-0.18, 0.12); inside = VOID[0] < p[0] < VOID[1]
        for a, b in zip(w, np.roll(w, -1, 0)):
            n = (a + b) / 2 - m; n = n / (np.linalg.norm(n) + 1e-12); f = np.array(shade(shade(base, tone), 0.42 * (n @ light)))
            tri.append([a, b, top]); col.append(0.8 * f + 0.2 * np.array(to_rgb(c["tint"])) if inside else f)
    return PolyCollection(tri, facecolors=col, edgecolors=col, linewidths=0.25, rasterized=True, zorder=3)


def ramp(a, colours, y0, y1, z):
    """Vertical change of colour over the whole width."""
    m = LinearSegmentedColormap.from_list("r", colours)
    return a.imshow(np.linspace(0, 1, 200)[:, None], cmap=m, extent=(X0, X1, y0, y1), aspect="auto", origin="upper", zorder=z)


def wheel(a, x, y):
    """Wheel seen from the side: tyre, disc, hub."""
    for r0, r1, c0, c1, n in ((R, 0.405, "#f1f3f5", "#8f98a3", 10), (0.40, 0.375, "#3c434c", "#596270", 5), (0.37, 0.16, "#7b8592", "#4a525d", 24), (0.155, 0.02, "#aab2bc", "#5a636e", 14)):
        for k, r in enumerate(np.linspace(r0, r1, n)):
            t = k / (n - 1); a.add_patch(Circle((x, y), r, fc=(1 - t) * np.array(to_rgb(c0)) + t * np.array(to_rgb(c1)), ec="none", zorder=8))
    a.add_patch(Circle((x, y), R, fc="none", ec="#20262d", lw=0.9, zorder=8.1))
    s = np.linspace(np.radians(105), np.radians(165), 40)
    a.plot(x + 0.432 * np.cos(s), y + 0.432 * np.sin(s), color="w", lw=1.8, alpha=0.75, solid_capstyle="round", zorder=8.2)


def bogie(a, centres):
    """Frame, axle boxes and springs between the two axles."""
    p, q = map(np.array, centres); ex = (q - p) / np.linalg.norm(q - p); ey = np.array([-ex[1], ex[0]])
    at = lambda s: p + np.outer(np.array(s)[:, 0], ex) + np.outer(np.array(s)[:, 1], ey)
    for s0 in (0.0, 2.5):                                        # springs beside the axle box, and the box
        for s in (-0.25, 0.25):
            t = np.linspace(-0.03, 0.2, 120); z = np.c_[s0 + s + 0.05 * np.sin((t + 0.03) / 0.23 * 2 * np.pi * 4.5), t]
            a.plot(*at(z).T, color="#15181c", lw=3.0, zorder=9); a.plot(*at(z).T, color="#c9a13a", lw=1.7, zorder=9.1)
        box = [(-0.34, -0.09), (0.34, -0.09), (0.34, -0.03), (0.15, 0.0), (0.12, 0.13), (-0.12, 0.13), (-0.15, 0.0), (-0.34, -0.03)]
        a.add_patch(Polygon(at([(s0 + u, v) for u, v in box]), fc="#3a424c", ec="#14181c", lw=0.9, joinstyle="round", zorder=9.2))
        m = at([(s0, 0.01)])[0]
        for r, f in ((0.095, "#59636f"), (0.075, "#7f8a97"), (0.03, "#39414a")):
            a.add_patch(Circle(m, r, fc=f, ec="#14181c", lw=0.6, zorder=9.3))
        for g in np.radians(np.arange(30, 390, 60)):
            a.add_patch(Circle(m + 0.056 * np.array([np.cos(g), np.sin(g)]), 0.009, fc="#22282e", ec="none", zorder=9.4))
    frame = np.array([(-0.55, 0.2), (0.48, 0.2), (0.78, 0.0), (1.72, 0.0), (2.02, 0.2), (3.05, 0.2), (3.05, 0.31), (2.0, 0.35), (1.72, 0.2), (0.78, 0.2), (0.5, 0.35), (-0.55, 0.31)])
    a.add_patch(Polygon(at(frame), fc="#3f6f94", ec="#15222d", lw=1.1, joinstyle="round", zorder=9.6))
    a.plot(*at(frame[[11, 10, 9, 8, 7, 6]] - [0, 0.022]).T, color="#8fbcdc", lw=1.3, zorder=9.7); a.plot(*at(frame[:6] + [0, 0.02]).T, color="#28495f", lw=1.6, zorder=9.7)
    for v, h, wd, f in ((0.20, 0.03, 0.30, "#2b3138"), (0.23, 0.05, 0.27, "#17191c"), (0.28, 0.05, 0.27, "#23262a"), (0.33, 0.03, 0.32, "#59636f")):   # air spring in the middle
        a.add_patch(Polygon(at([(1.25 - wd, v), (1.25 + wd, v), (1.25 + wd, v + h), (1.25 - wd, v + h)]), fc=f, ec="#0f1113", lw=0.6, joinstyle="round", zorder=9.8))
    return at


def draw(p, name, file):
    c = THEME[name]; rng = np.random.default_rng(4); xs = np.array(p["settled"]["x"]); one = np.array(p["one"])
    from scipy.interpolate import CubicSpline
    w = CubicSpline(xs, one); step = lambda x: GAP * 0.5 * (np.tanh((x - VOID[0]) / 0.05) - np.tanh((x - VOID[1]) / 0.05))
    ground = lambda x: np.maximum(np.maximum(w(x), 0), step(x))                                     # where the top of the bed is, mm
    bed = lambda x, y: E * ground(x) * np.clip((y - DEEP) / (-SLEEPER - DEEP), 0, 1)
    x = np.linspace(X0, X1, 1200); y = -E * w(x)
    fig = plt.figure(figsize=(9.8, 6.1), facecolor=c["bg"]); a = fig.add_axes([0.075, 0.47, 0.915, 0.515]); b = fig.add_axes([0.075, 0.085, 0.915, 0.30])

    # ground
    top = 1.62; ramp(a, c["sky"][::-1], -0.7, top, 0)
    img = ramp(a, c["soil"], DEEP, -0.60, 1)
    a.fill_between(x, BASE - 0.13 - bed(x, BASE - 0.13), BASE + 0.03 - bed(x, BASE), color=c["sub"], lw=0, zorder=2)
    q = np.c_[rng.uniform(X0, X1, 5200), rng.uniform(DEEP, BASE + 0.02, 5200)]
    a.scatter(q[:, 0], q[:, 1] - bed(q[:, 0], q[:, 1]), s=rng.uniform(0.2, 2.6, len(q)), c=[shade(c["soil"][0], f) for f in rng.uniform(-0.5, 0.35, len(q))], lw=0, zorder=2.1, rasterized=True)
    a.fill_between(x, BASE - bed(x, BASE), -0.13 - bed(x, -0.13), color=c["gap"], lw=0, zorder=2.5)
    a.add_collection(stones(rng, bed, c))

    # sleepers with pads and clips; the bed pushes them up
    for k in range(-10, 9):
        s = 18 + PITCH * k
        if not X0 - 0.2 < s < X1 + 0.2:
            continue
        g = np.arctan(-E * w(s, 1)); T = np.array([[np.cos(g), -np.sin(g)], [np.sin(g), np.cos(g)]]); put = lambda z: np.array(z) @ T.T + [s, -E * w(s)]
        for t in np.linspace(0, 1, 14)[:-1]:
            h = SLEEPER / 13; v = -t * SLEEPER * 13 / 13; hw = 0.10 + 0.035 * t
            a.add_patch(Polygon(put([(-hw, v), (hw, v), (hw + 0.003, v - h), (-hw - 0.003, v - h)]), fc=shade(c["concrete"], 0.25 - 0.5 * t), ec="none", zorder=4))
        a.add_patch(Polygon(put([(-0.10, 0), (0.10, 0), (0.137, -SLEEPER), (-0.137, -SLEEPER)]), fc="none", ec="#34322e", lw=0.8, joinstyle="round", zorder=4.2))
        z = put(np.c_[rng.uniform(-0.09, 0.09, 26), rng.uniform(-SLEEPER + 0.02, -0.02, 26)]); a.scatter(*z.T, s=0.7, c="#77756e", lw=0, zorder=4.1)
        a.add_patch(Polygon(put([(-0.085, -0.004), (0.085, -0.004), (0.085, 0.012), (-0.085, 0.012)]), fc="#1c1c1c", ec="none", zorder=4.4))
        push = K_BED * (w(s) - (GAP if VOID[0] < s < VOID[1] else 0.0))
        if push > 4:
            foot = -SLEEPER - E * w(s) - 0.015; n = 0.0068 * push
            a.annotate("", (s, foot), (s, foot - n), zorder=12, arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.5", color=c["red"], lw=2.4, shrinkA=0, shrinkB=0, path_effects=[pe.withStroke(linewidth=4.4, foreground=c["halo"])]))
        for u in (-0.06, 0.06):                                   # clips on the foot of the rail
            a.add_patch(Polygon(put([(u - 0.028, 0.012), (u + 0.028, 0.012), (u + 0.02, 0.045), (u - 0.02, 0.045)]), fc="#2d3238", ec="#0f1113", lw=0.4, zorder=6))

    # rail: foot, web, head
    for lo, hi, c0, c1 in ((0.010, 0.030, "#4d4640", "#8a7d70"), (0.030, 0.128, "#5b4a3d", "#7d6756"), (0.128, 0.158, "#4c4d50", "#8d949c"), (0.158, RAIL, "#b9c1c9", "#f4f7f9")):
        n = 8
        for k in range(n):
            t = k / (n - 1); u = lo + (hi - lo) * k / n; a.fill_between(x, y + u, y + u + (hi - lo) / n + 0.001, color=(1 - t) * np.array(to_rgb(c0)) + t * np.array(to_rgb(c1)), lw=0, zorder=5)
    a.plot(x, y + RAIL, color="#20262d", lw=0.7, zorder=5.2); a.plot(x, y + 0.010, color="#20262d", lw=0.6, zorder=5.2); a.plot(x, y + 0.128, color="#2a2522", lw=0.6, zorder=5.2)

    # train
    centres = [(s, RAIL + R - E * float(w(s))) for s in AXLES]
    [wheel(a, *m) for m in centres]; at = bogie(a, centres)
    for s0 in (0.0, 2.5):
        m = at([(s0, 0.36)])[0]
        a.annotate("", m, m + [0, 0.52], zorder=12, arrowprops=dict(arrowstyle="-|>,head_width=0.42,head_length=0.7", color=c["load"], lw=3.6, shrinkA=0, shrinkB=0)); a.text(m[0] + 0.12, m[1] + 0.36, "125 kN", color=c["load"], fontsize=12, va="center", zorder=12)

    # words
    tag = dict(ha="center", va="center", fontsize=11.5, color="#ffffff", zorder=13, path_effects=[pe.withStroke(linewidth=2.6, foreground="#2b2118")])
    a.text(13.6, -1.2, "sound bed", **tag); a.text(18.0, -1.2, "settled by 2 mm", **tag)
    up = x[(w(x) < 0) & (x > 18.9)]; lift = -w(up).min(); mid = up[np.argmin(w(up))]
    a.annotate("rail lifts off", (mid, RAIL + 0.02 + E * lift), (mid, 0.78), ha="center", fontsize=11.5, color=c["ink"], zorder=13, arrowprops=dict(arrowstyle="-|>", color=c["ink"], lw=1.1, shrinkB=0))
    img.set_clip_on(True); a.set(xlim=(X0, X1), ylim=(DEEP, top), aspect="equal"); a.set_yticks([RAIL - E * v for v in (0, 2, 4)], ["0", "2", "4"]); a.set_xticks(range(13, 23))
    a.set_xlabel("along the rail (m)"); a.set_ylabel("deflection (mm)"); a.yaxis.set_label_coords(-0.035, (RAIL - 0.2 - DEEP) / (top - DEEP))

    # deflection under the front wheel
    pos, X = np.array(p["settled"]["pos"]), np.array(p["settled"]["x"]); b.axvspan(*VOID, color=c["band"], lw=0, zorder=0)
    for k, col, l in (("sound", c["sound"], "sound bed"), ("settled", c["red"], "bed settled between 17.1 and 18.9 m")):
        b.plot(pos, [np.interp(s, X, r) for s, r in zip(pos, p[k]["w"])], "o-", ms=3.6, lw=1.7, color=col, label=l)
    b.set(xlim=(14, 24), ylim=(1.5, 4.1), xlabel="place of the front wheel (m)", ylabel="deflection under it (mm)"); b.grid(color=c["grid"], lw=0.7); b.set_axisbelow(True)
    b.legend(loc="upper right", frameon=False, labelcolor=c["ink"])
    for h in (a, b):
        h.set_facecolor(c["bg"]); h.tick_params(colors=c["soft"], length=3); h.xaxis.label.set_color(c["ink"]); h.yaxis.label.set_color(c["ink"])
        for side, s in h.spines.items():
            s.set_visible(side in ("left", "bottom") and h is b); s.set_color(c["soft"])
    fig.savefig(file, facecolor=c["bg"], dpi=300, bbox_inches="tight", pad_inches=0.06); plt.close(fig)


def main():
    p = json.loads(DATA.read_text())
    with plt.rc_context({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11, "pdf.fonttype": 42, "axes.grid": False}):
        draw(p, "light", FIG / "ch01_rail.pdf"); draw(p, "dark", FIG / "ch01_rail_dark.pdf")


if __name__ == "__main__":
    main()
