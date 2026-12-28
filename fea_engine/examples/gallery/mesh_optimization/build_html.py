#!/usr/bin/env python
# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Build a nested HTML gallery for mesh_optimization (package docs, not the book).

Run from anywhere:
    python fea_engine/examples/gallery/mesh_optimization/build_html.py

Output: fea_engine/examples/gallery/mesh_optimization/html/index.html

Open with:
    python -m http.server 8766
    from that html directory, then http://127.0.0.1:8766/
"""
from __future__ import annotations

import ast
import html as htmlmod
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
HTML = HERE / "html"
IMAGES = HTML / "_images"
STATIC = HTML / "_static"

EXAMPLES = [
    {
        "slug": "mesh_optim0",
        "title": "Quality on a perturbed plate",
        "summary": (
            "Interior nodes of a rectangle triangulation are moved, then "
            "optimize_mesh bisects the worst-aspect triangles until most "
            "elements meet a quality target. No solve — geometry only."
        ),
    },
    {
        "slug": "mesh_optim1",
        "title": "ZZ1 on an L-bracket",
        "summary": (
            "An L-shaped plane-stress bracket, clamped on the left and "
            "loaded on the top. ZZ1 relative energy error drives Rivara "
            "bisection toward the re-entrant corner."
        ),
    },
    {
        "slug": "mesh_optim2",
        "title": "ZZ1 on a cantilever",
        "summary": (
            "A coarse Tri3 cantilever is refined from the ZZ1 indicator. "
            "Tip deflection is compared with Euler-Bernoulli PL³/(3EI)."
        ),
    },
    {
        "slug": "mesh_optim3",
        "title": "ZZ1 on a plate with a hole",
        "summary": (
            "A plate with a circular hole in tension. Stress concentrates "
            "at the hole; ZZ1 marking puts new elements there."
        ),
    },
]


CSS = """
:root {
  --nav: #343131;
  --search: #2980B9;
  --text: #404040;
  --link: #2980B9;
  --caption: #55a5d9;
  --pale: #e7f2fa;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: Lato, "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 16px;
  line-height: 1.55;
  color: var(--text);
  background: #fcfcfc;
}
a { color: var(--link); text-decoration: none; }
a:hover { text-decoration: underline; }
.wy-nav-side {
  position: fixed; top: 0; bottom: 0; left: 0; width: 280px;
  background: var(--nav); overflow-y: auto; z-index: 20;
}
.wy-side-nav-search {
  background: var(--search); padding: 0.9em 1em 1.1em; text-align: center;
}
.wy-side-nav-search a.brand {
  color: #fff; font-weight: 700; font-size: 1.05em; display: block;
}
.wy-side-nav-search .subtitle {
  color: #d6eaf8; font-size: 0.75em; margin-top: 0.35em;
}
.wy-menu { padding: 0.5em 0 2em; }
.wy-menu p.caption {
  color: var(--caption); font-size: 0.72em; font-weight: 700;
  letter-spacing: 0.08em; text-transform: uppercase;
  padding: 0.9em 1.2em 0.25em; margin: 0;
}
.wy-menu a {
  display: block; color: #d9d9d9; padding: 0.35em 1.2em; font-size: 0.92em;
}
.wy-menu a:hover, .wy-menu a.current {
  background: #4e4a4a; color: #fff; text-decoration: none;
}
.wy-nav-content { margin-left: 280px; padding: 1.4em 2.2em 3em; max-width: 920px; }
h1 { font-weight: 400; color: #1a1a1a; margin: 0.2em 0 0.6em; }
h2 { font-size: 1.25em; font-weight: 400; border-bottom: 1px solid #e1e4e5; padding-bottom: 0.3em; }
.rst-content p { margin: 0.7em 0; }
.admonition {
  background: var(--pale); border-left: 4px solid var(--search);
  padding: 0.7em 1em; margin: 1em 0;
}
.gallery {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
  gap: 1.1em; margin: 1.4em 0 2em;
}
.thumb {
  display: block; background: #fff; border: 1px solid #e1e4e5;
  border-radius: 2px; padding: 0.55em; text-align: center; color: inherit;
}
.thumb:hover { border-color: var(--search); text-decoration: none; box-shadow: 0 2px 8px rgba(0,0,0,.08); }
.thumb img { width: 100%; height: 140px; object-fit: cover; background: #f6f6f6; }
.thumb .cap { display: block; margin-top: 0.45em; font-size: 0.88em; color: #333; }
.figure { margin: 1.2em 0; text-align: center; }
.figure img { max-width: 100%; border: 1px solid #e1e4e5; }
.figure .caption { color: #6c6c6c; font-size: 0.88em; margin-top: 0.4em; }
pre { overflow-x: auto; background: #f8f8f8; border: 1px solid #e1e4e5; padding: 0.8em 1em; font-size: 0.82em; }
footer { margin-top: 2.5em; color: #888; font-size: 0.82em; border-top: 1px solid #e1e4e5; padding-top: 0.8em; }
@media (max-width: 720px) {
  .wy-nav-side { position: static; width: auto; }
  .wy-nav-content { margin-left: 0; padding: 1em; }
}
"""

PYGMENTS_FALLBACK = """
.highlight .k { color: #007020; font-weight: bold; }
.highlight .s, .highlight .s1, .highlight .s2 { color: #4070a0; }
.highlight .c, .highlight .c1 { color: #60a0b0; font-style: italic; }
.highlight .n { color: #333; }
.highlight .mi, .highlight .mf { color: #40a070; }
.highlight .ow { color: #007020; font-weight: bold; }
.highlight .nb { color: #007020; }
.highlight .kn { color: #007020; font-weight: bold; }
"""


def highlight_python(src: str) -> str:
    try:
        from pygments import highlight
        from pygments.formatters import HtmlFormatter
        from pygments.lexers import PythonLexer
        return highlight(src, PythonLexer(), HtmlFormatter(nowrap=False))
    except ImportError:
        return f"<pre>{htmlmod.escape(src)}</pre>"


def nav(active: str) -> str:
    items = ['<p class="caption">Mesh optimization</p>']
    items.append(
        f'<a href="index.html" class="{"current" if active == "index" else ""}">Gallery</a>'
    )
    for ex in EXAMPLES:
        cls = "current" if active == ex["slug"] else ""
        items.append(f'<a href="{ex["slug"]}.html" class="{cls}">{ex["slug"]}</a>')
    return "\n".join(items)


def page(title: str, active: str, body: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{htmlmod.escape(title)} — fea_engine</title>
<link rel="stylesheet" href="_static/theme.css">
</head>
<body>
<nav class="wy-nav-side">
  <div class="wy-side-nav-search">
    <a class="brand" href="index.html">fea_engine</a>
    <div class="subtitle">Mesh optimization</div>
  </div>
  <div class="wy-menu">{nav(active)}</div>
</nav>
<main class="wy-nav-content">
{body}
<footer>fea_engine mesh_optimization gallery. Built locally; not part of the book HTML.</footer>
</main>
</body>
</html>
"""


def first_paragraph(src: str) -> str:
    try:
        doc = ast.get_docstring(ast.parse(src)) or ""
    except SyntaxError:
        doc = ""
    parts = [p.strip() for p in doc.split("\n\n") if p.strip()]
    if not parts:
        return ""
    # Skip the "filename.py -- title" line when a longer paragraph follows.
    first = " ".join(parts[0].split())
    if len(parts) > 1 and ".py --" in first:
        return " ".join(parts[1].split())
    return first


def build() -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    STATIC.mkdir(parents=True, exist_ok=True)
    (STATIC / "theme.css").write_text(CSS + PYGMENTS_FALLBACK, encoding="utf-8")

    cards = []
    for ex in EXAMPLES:
        src_path = HERE / f"{ex['slug']}.py"
        png_src = HERE / f"{ex['slug']}.png"
        if png_src.exists():
            shutil.copy2(png_src, IMAGES / png_src.name)
            img = f'_images/{png_src.name}'
        else:
            img = ""
        src = src_path.read_text(encoding="utf-8") if src_path.exists() else ""
        doc = first_paragraph(src) or ex["summary"]

        thumb = (
            f'<img src="{img}" alt="{ex["slug"]}">' if img else
            '<div style="height:140px;background:#eee;line-height:140px;color:#888">no figure yet</div>'
        )
        cards.append(
            f'<a class="thumb" href="{ex["slug"]}.html">{thumb}'
            f'<span class="cap"><b>{htmlmod.escape(ex["slug"])}</b><br>'
            f'{htmlmod.escape(ex["title"])}</span></a>'
        )

        figure = (
            f'<div class="figure"><img src="{img}" alt="{ex["slug"]}">'
            f'<div class="caption">{htmlmod.escape(ex["title"])}</div></div>'
            if img else "<p><em>Figure not found — run the example script first.</em></p>"
        )
        body = f"""
<h1>{htmlmod.escape(ex["slug"])}</h1>
<p>{htmlmod.escape(doc)}</p>
<div class="admonition">Source: <code>fea_engine/examples/gallery/mesh_optimization/{ex["slug"]}.py</code></div>
{figure}
<h2>Source code</h2>
{highlight_python(src)}
"""
        (HTML / f"{ex['slug']}.html").write_text(
            page(ex["title"], ex["slug"], body), encoding="utf-8"
        )

    index_body = f"""
<h1>Mesh optimization</h1>
<p>Examples for <code>fea_engine.mesh_optimization.optimize_mesh</code>:
refining a triangle mesh from an element-quality criterion, and from the
ZZ1 relative energy error on an L-bracket, a cantilever, and a plate with
a hole.</p>
<p>Tri3 only. New nodes are Rivara longest-edge midpoints of the current
mesh — there is no CAD remesh. Quality and ZZ1 are implemented in this
package; the loop is original.</p>
<div class="gallery">
{"".join(cards)}
</div>
<p>Run a script from this folder, then rebuild this page:</p>
<pre>python mesh_optim0.py
python {Path(__file__).name}</pre>
"""
    (HTML / "index.html").write_text(
        page("Mesh optimization", "index", index_body), encoding="utf-8"
    )
    print(f"Wrote {HTML / 'index.html'}")


if __name__ == "__main__":
    build()
