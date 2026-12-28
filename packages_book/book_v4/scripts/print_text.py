# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
print_text.py -- no text in a figure prints smaller than MIN_PT points.

    import print_text        (before the figures are saved; nothing else is needed)

The size of a letter on the page is  font size x printed width / width of the figure.  The printed width stands in the chapters, as
\\includegraphics[width=...].  When a figure is saved, every label, tick label, legend and note that would print smaller is enlarged to
MIN_PT.  Larger text stays as it is.  Exponents and indices are smaller by nature.  Pictures of PyVista are not changed.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import re
from pathlib import Path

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


_save = Figure.savefig


def savefig(self, fname, *a, **k):
    s = None if hasattr(fname, "write") else smallest(self, Path(str(fname)).stem)
    if s:
        enlarge(self, s)
    return _save(self, fname, *a, **k)


if not getattr(Figure.savefig, "_print_text", False):
    savefig._print_text = True
    Figure.savefig = savefig
