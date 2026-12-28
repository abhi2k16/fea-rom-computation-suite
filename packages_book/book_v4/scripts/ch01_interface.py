# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch01_interface.py -- the figure of Section 1.3: which solution method asks which question, and that every element answers them all.

    python packages_book/book_v4/scripts/ch01_interface.py

Writes figures/ch01_interface.pdf for the printed book and figures/ch01_interface_dark.pdf, which build_html.py takes for the dark pages.
ch01_assets.py calls it as well.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import print_text  # noqa: F401  (no text below 7.5 pt in print)
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as P

FIG = Path(__file__).resolve().parents[1] / "figures"
THEME = {
    "light": dict(bg="#ffffff", ink="#22304a", soft="#5d6b80", line="#9aa8bb", el="#e3f1fa", el_e="#2f8fc6", so="#e0f4ee", so_e="#2a9d84",
                  mid="#fff6dc", mid_e="#d9a21b", pill="#ffffff", new="#fff0e0", new_e="#e8720c"),
    "dark": dict(bg="#141414", ink="#e8edf4", soft="#a3b0c0", line="#66768a", el="#15293a", el_e="#5ab0e6", so="#142e29", so_e="#4fc9ac",
                 mid="#2a2413", mid_e="#e3b341", pill="#1b1b1b", new="#38220f", new_e="#ff9a3c"),
}
CW, CH = 30.5, 6.6                                   # size of a card
YS = [40.2, 31.7, 23.2, 14.7, 6.2]                 # centres of the cards
ROWS = [("sizes", "nodes, unknowns", 38.6), ("stiffness", r"$\mathbf{K}_e$", 31.2), ("mass", r"$\mathbf{M}_e$", 24.9),
        ("force and tangent", r"$\mathbf{f}_e,\ \mathbf{K}_{T,e}$", 18.6), ("memory", "of the material", 9.9), ("many at once", "for speed", 4.6)]


def icon(a, name, x, y, c):
    """A small drawing of about 7 by 4 units with its centre at (x, y)."""
    k = dict(color=c, lw=1.3, solid_capstyle="round", solid_joinstyle="round", zorder=5)
    dots = lambda X, Y: a.plot(np.add(X, x), np.add(Y, y), "o", ms=2.6, color=c, zorder=5.2)
    L = lambda X, Y, **o: a.plot(np.add(X, x), np.add(Y, y), **{**k, **o})
    if name == "plane":
        g = lambda s, t: (-2.9 + 5.2 * s + 0.6 * t, -1.8 + 3.6 * t + 0.5 * s * (1 - t))
        for s in (0, 0.5, 1):
            L(*zip(g(s, 0), g(s, 1))); L(*zip(g(0, s), g(1, s)))
        dots(*zip(*[g(s, t) for s in (0, .5, 1) for t in (0, .5, 1)]))
    elif name == "beam":
        L([-3, -1, 1, 3], [-1.5] * 4); L([-2, 0, 2], [1.5] * 3); L([-3, -2, -1, 0, 1, 2, 3], [-1.5, 1.5, -1.5, 1.5, -1.5, 1.5, -1.5])
        dots([-3, -1, 1, 3, -2, 0, 2], [-1.5] * 4 + [1.5] * 3)
    elif name == "shell":
        t = np.linspace(-1, 1, 30); f = lambda t, d: (2.5 * t + d, -0.6 + 1.5 * (1 - t ** 2) + 0.9 * d)
        for d in (-0.9, 0, 0.9):
            L(*f(t, d))
        for s in (-1, -1 / 3, 1 / 3, 1):
            L(*zip(f(s, -0.9), f(s, 0.9)))
    elif name == "contact":
        a.add_patch(Rectangle((x - 3, y - 1.9), 6, 1.4, fc="none", ec=c, lw=1.3, zorder=5)); a.add_patch(Polygon([(x - 2, y + 1.9), (x + 2, y + 1.9), (x + 1.3, y + 0.3), (x - 1.3, y + 0.3)], fc="none", ec=c, lw=1.3, zorder=5))
        dots([-1.3, 1.3], [0.3, 0.3]); L([-1.3, -1.3], [0.3, -0.5], ls=":"); L([1.3, 1.3], [0.3, -0.5], ls=":")
    elif name == "bed":
        L([-3.2, 3.2], [1.5, 1.5], lw=2.6); L([-3.2, 3.2], [-1.8, -1.8])
        for s in (-2.4, 0, 2.4):
            L(s + np.array([0, 0, .5, -.5, .5, -.5, 0, 0]), [1.4, 1.0, .7, .2, -.3, -.8, -1.2, -1.8], lw=1.1)
    elif name == "static":
        s = np.linspace(0, 1, 30); L([-3, -3], [-1.9, 1.9], lw=2.4); L(-3 + 6 * s, 0.9 * np.ones(30), ls="--", lw=0.9); L(-3 + 6 * s, 0.9 - 2.5 * s ** 2 * (3 - s) / 2, lw=1.8)
    elif name == "freq":
        s = np.linspace(0, 1, 160); h = 1 / np.sqrt((1 - (s / .32) ** 2) ** 2 + (0.16 * s / .32) ** 2) + .5 / np.sqrt((1 - (s / .74) ** 2) ** 2 + (.09 * s / .74) ** 2)
        L([-3, -3, 3], [2, -1.9, -1.9], lw=1); L(-3 + 6 * s, -1.7 + 3.5 * h / h.max())
    elif name == "time":
        s = np.linspace(0, 1, 80); f = lambda s: 1.7 * np.exp(-1.2 * s) * np.sin(11 * s); L([-3, 3], [0, 0], lw=.8); L(-3 + 6 * s, f(s), lw=1); q = np.linspace(0, 1, 13); dots(-3 + 6 * q, f(q))
    elif name == "newton":
        t = np.linspace(0, 1, 80); X = 3 * (t * 3.2 - 5.4 * t ** 2 + 3.2 * t ** 3); Y = 8.4 * t - 19 * t ** 2 + 12.4 * t ** 3
        L([-2.7, -2.7, 3], [2, -1.9, -1.9], lw=1); L(-2.7 + 5.4 * X / X.max(), -1.9 + 3.6 * Y / Y.max(), lw=1.8)
    elif name == "passage":
        s = np.linspace(-1, 1, 40); L(3.2 * s, -1.3 - .5 * np.exp(-(s / .35) ** 2), lw=2.2); a.add_patch(Circle((x, y - .35), 1.3, fc="none", ec=c, lw=1.4, zorder=5)); dots([0], [-.35])
        a.annotate("", (x + 3.4, y + 1.5), (x + .9, y + 1.5), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2, mutation_scale=8, shrinkA=0, shrinkB=0), zorder=5)


def draw(name, file):
    c = THEME[name]
    fig, a = plt.subplots(figsize=(10.4, 5.5)); fig.patch.set_facecolor(c["bg"]); a.set(xlim=(0, 111), ylim=(-0.6, 51.5), aspect="equal"); a.axis("off")
    box = lambda x, y, w, h, fc, ec, z=3, **k: a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc=fc, ec=ec, zorder=z, **k))

    def curve(p, q, new, arrow):
        col, lw, z = (c["new_e"], 2.0, 2.5) if new else (c["line"], 1.2, 2)
        m = (p[0] + q[0]) / 2
        a.add_patch(PathPatch(P([p, (m, p[1]), (m, q[1]), q], [P.MOVETO, P.CURVE4, P.CURVE4, P.CURVE4]), fc="none", ec=col, lw=lw, zorder=z))
        if arrow:
            d = np.sign(q[0] - p[0]); a.add_patch(Polygon([q, (q[0] - 1.3 * d, q[1] + .55), (q[0] - 1.3 * d, q[1] - .55)], fc=col, ec="none", zorder=z + .1))

    text = lambda x, y, t, s=11, col=None, **k: a.text(x, y, t, fontsize=s, color=col or c["ink"], va="center", zorder=6, **k)
    # heads
    text(CW / 2 + 1, 49.6, "Elements answer", 13, c["el_e"], ha="center"); text(55.5, 49.6, "The questions", 13, c["mid_e"], ha="center"); text(110 - CW / 2, 49.6, "Solution methods ask", 13, c["so_e"], ha="center")
    for x, t in ((CW / 2 + 1, "how they do it stays inside"), (55.5, "the interface: all that either side knows"), (110 - CW / 2, "which element replies, they never see")):
        text(x, 46.6, t, 9, c["soft"], ha="center", style="italic")
    # the questions
    box(38.5, 1, 34, 43, c["mid"], c["mid_e"], lw=1.4)
    for i, (t, s, y) in enumerate(ROWS):
        opt = i > 3; h = 4.4 if opt else (5.4 if i else 5.6)
        box(40, y - h / 2, 31, h, c["pill"], c["mid_e"], 4, lw=1.0, ls=(0, (4, 2.5)) if opt else "-", alpha=1)
        text(41.5, y, t, 10 if opt else 10.8); text(69.6, y, s, 8.4 if i in (0, 4, 5) else 11.5, c["soft"] if i in (0, 4, 5) else None, ha="right")
    text(55.5, 13.6, "optional", 9, c["soft"], ha="center", style="italic")
    # elements: every one answers the same questions, so they share one line into the interface
    for (t, ic), y in zip((("plane, solid", "plane"), ("beam, truss", "beam"), ("plate, shell", "shell"), ("contact, interface", "contact"), ("bed of the rail", "bed")), YS):
        new = ic == "bed"; box(1, y - CH / 2, CW, CH, c["new" if new else "el"], c["new_e" if new else "el_e"], lw=1.8 if new else 1.1)
        icon(a, ic, 6.2, y, c["new_e" if new else "el_e"]); text(11.2, y, t, 11); curve((1 + CW, y), (38.5, 23.2), new, y == 23.2 or new)
    # solution methods: each asks only what it needs
    asks = (("static, modal", "static", (1, 2)), ("frequency, random", "freq", (1, 2)), ("time steps", "time", (1, 2, 3)), ("Newton, arc length", "newton", (3,)), ("passage of a load", "passage", (3,)))
    for (t, ic, qs), y in zip(asks, YS):
        new = ic == "passage"; box(110 - CW, y - CH / 2, CW, CH, c["new" if new else "so"], c["new_e" if new else "so_e"], lw=1.8 if new else 1.1)
        icon(a, ic, 84.7, y, c["new_e" if new else "so_e"]); text(89.7, y, t, 10.6)
        for q in qs:
            curve((110 - CW, y + (0.9 * (np.mean(qs) - q) if len(qs) > 1 else 0)), (72.5, ROWS[q][2]), new, True)
    fig.savefig(FIG / file, bbox_inches="tight", facecolor=c["bg"]); plt.close(fig)


def main():
    with plt.rc_context({"font.family": ["Arial", "DejaVu Sans"], "mathtext.fontset": "stix", "pdf.fonttype": 42}):
        draw("light", "ch01_interface.pdf"); draw("dark", "ch01_interface_dark.pdf")


if __name__ == "__main__":
    main()
