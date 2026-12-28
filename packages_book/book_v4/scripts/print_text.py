# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
print_text.py -- no text in a figure prints smaller than MIN_PT points.

    import print_text        (before the figures are saved; nothing else is needed)

The size of a letter on the page is  font size x printed width / width of the figure.  The printed width stands in the chapters, as
\\includegraphics[width=...].  When a figure is saved, every label, tick label, legend and note that would print smaller is enlarged to
MIN_PT.  Larger text stays as it is.  Exponents and indices are smaller by nature.  Pictures of PyVista are not changed.
A legend that then covers a curve, a point or a note moves to a free corner; if there is none, the vertical axis is made a little longer.
Where the font Arial is missing, Liberation Sans takes its place, which has the same widths.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import re
from pathlib import Path

import matplotlib.font_manager as fm
import numpy as np
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.text import Text

MIN_PT = 7.7                                                                    # aim is 7.5; tight cutting of the margins changes the scale a little
LINE_PT = 449.0                                                                 # width of a line of the book
BOOK = Path(__file__).resolve().parents[1]
WIDTH = {}
for _p in (BOOK / "chapters").glob("*.tex"):
    for _w, _f in re.findall(r"includegraphics\[[^\]]*?width=([0-9.]*)\\(?:line|text)width[^\]]*\]\{figures/([^}]*?)\.pdf\}", _p.read_text(encoding="utf-8")):
        WIDTH[_f] = float(_w or 1)


def smallest(fig, stem):
    """Font size that prints at MIN_PT, or None if the figure is not in the book."""
    w = WIDTH.get(stem[:-5] if stem.endswith("_dark") else stem)
    return None if w is None else MIN_PT * fig.get_figwidth() * 72.0 / (w * LINE_PT)


def enlarge(fig, size):
    fig.canvas.draw()                                                           # tick labels exist only after a first drawing
    for a in fig.findobj(lambda o: hasattr(o, "xaxis") and hasattr(o, "yaxis")):
        for q in (a.xaxis, a.yaxis):
            for which in ("major", "minor"):
                t = [s for s in q.get_ticklabels(which=which) if s.get_text()]
                if t and min(s.get_fontsize() for s in t) < size:
                    q.set_tick_params(which=which, labelsize=size)
    for t in fig.findobj(Text):
        if t.get_text().strip() and t.get_visible() and t.get_fontsize() < size:
            t.set_fontsize(size)


def points(ax, r):
    """Curves (densely), points and notes of a diagram, in pixels."""
    out = [np.zeros((0, 2))]
    for q in ax.lines:
        if not q.get_visible() or q.get_transform() != ax.transData:           # not the lines from edge to edge
            continue
        z = ax.transData.transform(np.c_[np.ma.filled(np.ma.asarray(q.get_xdata(), float), np.nan), np.ma.filled(np.ma.asarray(q.get_ydata(), float), np.nan)])
        z = z[np.isfinite(z).all(1)]
        if len(z) > 1 and q.get_linestyle() not in ("None", "none", " ", ""):
            d = np.r_[0, np.cumsum(np.hypot(*np.diff(z, axis=0).T))]; s = np.linspace(0, d[-1], min(4000, int(d[-1] / 3) + 2)); z = np.c_[np.interp(s, d, z[:, 0]), np.interp(s, d, z[:, 1])]
        out.append(z)
    for q in ax.collections:
        if isinstance(q, PathCollection) and len(q.get_offsets()):
            out.append(q.get_offset_transform().transform(np.ma.filled(q.get_offsets(), np.nan)))
    for q in ax.texts:
        if q.get_visible() and q.get_text().strip():
            b = q.get_window_extent(r); out.append(np.array([[x, y] for x in np.linspace(b.x0, b.x1, 12) for y in np.linspace(b.y0, b.y1, 4)]))
    z = np.vstack(out); z = z[np.isfinite(z).all(1)]; b = ax.get_window_extent(r)
    return z[(z[:, 0] >= b.x0) & (z[:, 0] <= b.x1) & (z[:, 1] >= b.y0) & (z[:, 1] <= b.y1)]


def covered(ax, r):
    b = ax.get_legend().get_window_extent(r); z = points(ax, r)
    return int(((z[:, 0] > b.x0 - 2) & (z[:, 0] < b.x1 + 2) & (z[:, 1] > b.y0 - 2) & (z[:, 1] < b.y1 + 2)).sum())


def place_legends(fig, name):
    for a in fig.axes:
        g = a.get_legend()
        if g is None or not g.get_visible() or a.name != "rectilinear":
            continue
        fig.canvas.draw(); r = fig.canvas.get_renderer(); n0 = covered(a, r)
        if n0 == 0:
            continue
        b, c = g.get_window_extent(r), a.get_window_extent(r)
        if b.x0 < c.x0 - 5 or b.x1 > c.x1 + 5 or b.y0 < c.y0 - 5 or b.y1 > c.y1 + 5:                     # legend outside of the diagram: placed by hand
            continue
        first, anchor, lim, lin = g._get_loc(), g._bbox_to_anchor, a.get_ylim(), a.get_yscale() != "log"

        def put(loc, up, down):
            """Legend at loc (None: where it was), axis longer by up and down steps of 12 %; number of points it covers."""
            g._bbox_to_anchor = anchor if loc is None else None
            g.set_loc(first if loc is None else loc); lo, hi = lim if lin else np.log(lim)
            z = (lo - 0.12 * down * (hi - lo), hi + 0.12 * up * (hi - lo)); a.set_ylim(*(z if lin else np.exp(z)))
            fig.canvas.draw(); return covered(a, r)

        best = (n0, None, 0, 0)
        for up, down in [(0, 0)] + [q for k in range(1, 6) for q in ((k, 0), (0, k))]:
            for loc in (None, 1, 2, 4, 3, 9, 8, 6, 7):
                n = put(loc, up, down)
                if n < best[0]:
                    best = (n, loc, up, down)
                if n == 0:
                    break
            if best[0] == 0:
                break
        put(*best[1:])
        print("print_text:", name, repr(a.get_title()), "legend covered", n0, "points; now", best[0], "after longer axis" if best[2] or best[3] else "", flush=True)


if not any(f.name == "Arial" for f in fm.fontManager.ttflist):
    import dataclasses
    fm.fontManager.ttflist += [dataclasses.replace(f, name="Arial") for f in fm.fontManager.ttflist if f.name == "Liberation Sans"]

_save = Figure.savefig


def savefig(self, fname, *a, **k):
    s = None if hasattr(fname, "write") else smallest(self, Path(str(fname)).stem)
    if s:
        enlarge(self, s)
        if k.get("bbox_inches") == "tight":                                      # labels beyond the edge make the picture wider and its print smaller
            enlarge(self, s * max(1.0, self.get_tightbbox(self.canvas.get_renderer()).width / self.get_figwidth()))
        place_legends(self, Path(str(fname)).stem)
    return _save(self, fname, *a, **k)


if not getattr(Figure.savefig, "_print_text", False):
    savefig._print_text = True
    Figure.savefig = savefig
