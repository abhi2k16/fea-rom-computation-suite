#!/usr/bin/env python
"""HTML edition of the book, from the LaTeX sources.

    python packages_book/book_v4/scripts/build_html.py          writes book_v4/html/index.html
    python packages_book/book_v4/scripts/build_html.py --zip    also packs it into book_v4/dist/ to pass on
    python packages_book/book_v4/scripts/build_html.py --site   also writes the folder book_v4/dist/site for a web server (GitHub Pages)
    python packages_book/book_v4/scripts/build_html.py --serve  only shows it at http://localhost:8767

Needs pdflatex and bibtex, PyMuPDF, Pygments and BeautifulSoup. The chapters and their order are read from
main.tex, the entries of the page "Corrections" from corrections.txt. The numbers of figures, tables and equations come from a LaTeX run of the whole book in a folder outside
the repository; the run is repeated when a chapter is newer than the last one (about 3 minutes). main.pdf is not
touched.
"""
from __future__ import annotations

import hashlib
import html as htmlmod
import io
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unicodedata
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    fitz = None

try:
    from pygments import highlight
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import PythonLexer, TextLexer, get_lexer_by_name
except ImportError:  # pragma: no cover
    highlight = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_chapter
import html_semantic

BOOK = Path(__file__).resolve().parents[1]
HTML = BOOK / "html"
IMAGES = HTML / "_images"
STATIC = HTML / "_static"
CACHE = HTML / "_cache"
THEME = Path(__file__).resolve().parent / "html_theme"
MACROS: dict[str, str] = {}
NUMBERS: dict[str, str] = {}  # label -> number in the PDF
UNKNOWN: dict[str, int] = {}  # commands the converter has no rule for
AUX = Path(tempfile.gettempdir()) / "book_v4_html"

# ---------------------------------------------------------------------------
# Site map (mirrors main.tex)
# ---------------------------------------------------------------------------

@dataclass
class Page:
    slug: str
    title: str
    source: str | None  # path relative to BOOK, or None for extracted pages
    numbered: bool = True
    part: str | None = None


ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X")


def read_site_map() -> list[Page]:
    """Pages in the order of main.tex. The menu shows the part of a chapter title before the colon."""
    main = strip_comments((BOOK / "main.tex").read_text(encoding="utf-8"))
    pages: list[Page] = []
    part, numbered, n = "Front matter", False, 0
    for m in re.finditer(r"\\(mainmatter|appendix)\b|\\part\[([^\]]*)\]|\\include\{chapters/(\w+)\}", main):
        if m.group(1) == "mainmatter":
            numbered = True
        elif m.group(1) == "appendix":
            part, numbered = "Appendix", False
        elif m.group(2):
            part = f"{ROMAN[n]}. {m.group(2)}"
            n += 1
        else:
            source = f"chapters/{m.group(3)}.tex"
            text = (BOOK / source).read_text(encoding="utf-8")
            t = re.search(r"\\chapter\*?(?:\[[^\]]*\])?\{", text)
            title = text[t.end(): _matching_brace(text, t.end() - 1)] if t else m.group(3)
            title = re.sub(r"\\[A-Za-z]+\s*|[{}$]", "", title.split(":")[0]).strip()
            pages.append(Page(m.group(3).replace("_", "-"), title, source, numbered=numbered, part=part))
    return pages


PAGES: list[Page] = []


def slugify_label(lab: str) -> str:
    return lab.replace(":", "-").replace("/", "-").replace(" ", "-")


# ---------------------------------------------------------------------------
# Macros
# ---------------------------------------------------------------------------

CMD_RE = re.compile(
    r"""\\(?:DeclareRobustCommand|newcommand)\*?\{?\\([A-Za-z@]+)\}?"""
    r"""(?:\[(\d+)\])?(?:\[([^\]]*)\])?\{""",
    re.VERBOSE,
)


def _matching_brace(s: str, i: int) -> int:
    """i points at '{'. Return index of matching '}'."""
    depth = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == "\\" and i + 1 < n:
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return n


# Pseudocode commands: handled by handle_pseudo, never expanded as text.
_PSEUDO_CMDS = frozenset({
    "State", "Require", "Ensure", "Comment", "algin", "algout",
    "For", "EndFor", "While", "EndWhile", "If", "Else", "EndIf",
    "Repeat", "Until", "Return", "alglabel",
})
_TEX_LAYOUT_MARKERS = (
    r"\par", r"\advance", r"\hangindent", r"\stepcounter",
    r"\hspace", r"\makebox", r"\global", r"\hangafter",
)


def load_simple_macros() -> dict[str, str]:
    """Zero-argument macros (numbers, names) from macros.tex and tables/numbers*.tex."""
    macros: dict[str, str] = {}
    files = [BOOK / "macros.tex"]
    files.extend(sorted((BOOK / "tables").glob("numbers*.tex")))
    for path in files:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        pos = 0
        while True:
            m = CMD_RE.search(text, pos)
            if not m:
                break
            name, nargs = m.group(1), m.group(2)
            body_start = m.end() - 1
            body_end = _matching_brace(text, body_start)
            body = text[body_start + 1 : body_end]
            pos = body_end + 1
            if name in _PSEUDO_CMDS or name in ("chapterrefs", "bibsection"):
                continue
            if any(tok in body for tok in _TEX_LAYOUT_MARKERS):
                continue
            if nargs is None or nargs == "0":
                macros[name] = body.replace(r"\xspace", "")
    # Canonical names used throughout the book
    macros["fea"] = r"\texttt{fea\_engine}"
    macros["rom"] = r"\texttt{rom\_engine}"
    macros["booktag"] = r"\texttt{release-fea%s-rom%s}" % (macros["feaver"], macros["romver"])
    macros["machine"] = "the reference setup of this book"
    macros["KKT"] = r"\mathrm{KKT}"
    macros["repourl"] = "https://github.com/abhi2k16/fea-rom-computation-suite"
    macros["lchk"] = r"\limittag{Checked here} "
    macros["lknown"] = r"\limittag{Known} "
    macros["lyou"] = r"\limittag{Check yourself} "
    return macros


_MATH_ENVS = frozenset({
    "equation", "equation*", "align", "align*", "gather", "gather*",
    "multline", "multline*", "eqnarray", "eqnarray*", "displaymath", "math",
    "flalign", "flalign*",
})
_TABULAR_MATH_ENVS = _MATH_ENVS | frozenset({
    "bmatrix", "pmatrix", "vmatrix", "Bmatrix", "Vmatrix",
    "matrix", "smallmatrix", "cases", "aligned", "alignedat",
    "gathered", "split", "array",
})


def _unwrap_dollar_wrap(body: str) -> str:
    """Strip a wrapping `$...$` or `\\(...\\)` so the body can sit inside math."""
    b = body.strip()
    if len(b) >= 2 and b[0] == "$" and b[-1] == "$" and "$" not in b[1:-1]:
        return b[1:-1]
    if b.startswith(r"\(") and b.endswith(r"\)"):
        return b[2:-2]
    return body


def expand_zero_arg_macros(tex: str, macros: dict[str, str]) -> str:
    """Expand zero-arg macros, unwrapping `$...$` bodies that land inside math.

    Number tables write ``\\newcommand{\\cbtExMomC}{$8$\\xspace}`` so the token
    works in prose. Blind substitution inside ``$m_2=\\cbtExMomC$`` yields
    ``$m_2=$8$$``, which the HTML walker treats as display math and MathJax
    then reports as a recursive-macro / buffer overflow.
    """
    names = sorted(macros, key=len, reverse=True)
    if not names:
        return tex
    pattern = re.compile(r"\\(" + "|".join(map(re.escape, names)) + r")(\{\})?")

    def expand_once(s: str) -> str:
        out: list[str] = []
        i, n = 0, len(s)
        in_inline = False
        in_display = False
        math_env: str | None = None

        def in_math() -> bool:
            return in_inline or in_display or math_env is not None

        while i < n:
            if s[i] == "\\" and i + 1 < n:
                nxt = s[i + 1]
                if nxt in "$%&#_{}":
                    out.append(s[i : i + 2])
                    i += 2
                    continue
                if s.startswith(r"\begin{", i):
                    close = s.find("}", i + 7)
                    if close > i:
                        env = s[i + 7 : close]
                        out.append(s[i : close + 1])
                        i = close + 1
                        if env in _MATH_ENVS:
                            math_env = env
                        continue
                if s.startswith(r"\end{", i):
                    close = s.find("}", i + 5)
                    if close > i:
                        env = s[i + 5 : close]
                        out.append(s[i : close + 1])
                        i = close + 1
                        if math_env == env:
                            math_env = None
                        continue
                # `\\[1ex]` is a row break, not display math `\[`.
                if s.startswith(r"\[", i) and (i == 0 or s[i - 1] != "\\"):
                    in_display = True
                    out.append(r"\[")
                    i += 2
                    continue
                if s.startswith(r"\]", i) and (i == 0 or s[i - 1] != "\\"):
                    in_display = False
                    out.append(r"\]")
                    i += 2
                    continue
                if s.startswith(r"\(", i) and (i == 0 or s[i - 1] != "\\"):
                    in_inline = True
                    out.append(r"\(")
                    i += 2
                    continue
                if s.startswith(r"\)", i) and (i == 0 or s[i - 1] != "\\"):
                    in_inline = False
                    out.append(r"\)")
                    i += 2
                    continue
                m = pattern.match(s, i)
                if m:
                    body = macros[m.group(1)]
                    if in_math():
                        body = _unwrap_dollar_wrap(body)
                    out.append(body)
                    i = m.end()
                    continue
                out.append(s[i])
                i += 1
                continue
            if s[i] == "$":
                if s.startswith("$$", i):
                    in_display = not in_display
                    out.append("$$")
                    i += 2
                    continue
                in_inline = not in_inline
                out.append("$")
                i += 1
                continue
            out.append(s[i])
            i += 1
        return "".join(out)

    out = tex
    for _ in range(4):
        nxt = expand_once(out)
        if nxt == out:
            break
        out = nxt
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _crop_white(pix, png: Path, pad: int = 10) -> None:
    """Save a pixmap, trimming near-white margins (used for TikZ on A4)."""
    from PIL import Image
    import numpy as np

    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    arr = np.asarray(img)
    mask = np.any(arr < 248, axis=2)
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        img.save(png)
        return
    box = (
        max(0, int(cols[0]) - pad),
        max(0, int(rows[0]) - pad),
        min(img.width, int(cols[-1]) + pad + 1),
        min(img.height, int(rows[-1]) + pad + 1),
    )
    img.crop(box).save(png)


def pdf_to_png(pdf: Path, png: Path, zoom: float = 2.0, crop: bool = False) -> bool:
    if fitz is None or not pdf.exists():
        return False
    if png.exists() and png.stat().st_mtime >= pdf.stat().st_mtime:
        return True
    png.parent.mkdir(parents=True, exist_ok=True)
    try:
        doc = fitz.open(pdf)
        page = doc[0]
        clip = page.rect
        if pdf.stem.endswith("_dark"):  # whole pixels only; a half covered last one would show as a light line
            clip = fitz.Rect(0, 0, int(clip.width * zoom) / zoom, int(clip.height * zoom) / zoom)
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False, clip=clip)
        if crop:
            _crop_white(pix, png)
        else:
            pix.save(str(png))
        doc.close()
        return True
    except Exception as exc:
        print(f"  pdf->png failed {pdf.name}: {exc}")
        return False


CHAPTER_NUMS: dict[str, str] = {}

TIKZ_PREAMBLE = r"""
\documentclass{article}
\usepackage[margin=8mm,paperwidth=32cm,paperheight=24cm]{geometry}
\pagestyle{empty}
\usepackage{amsmath,amssymb,bm}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{positioning,fit,arrows.meta,calc,backgrounds,decorations.pathreplacing,decorations.pathmorphing,shapes.geometric}
\definecolor{hnavy}{HTML}{0B2A4A}
\definecolor{hblue}{HTML}{2F7FC1}
\definecolor{hsec}{HTML}{1B5E9B}
\definecolor{hteal}{HTML}{138A7B}
\definecolor{hamber}{HTML}{A35F00}
\definecolor{hlink}{HTML}{B03A2E}
\definecolor{hdeep}{HTML}{14407A}
\definecolor{hpale}{HTML}{EAF2FB}
\newcommand{\code}[1]{\texttt{#1}}
\newcommand{\fea}{\texttt{fea\_engine}}
\newcommand{\rom}{\texttt{rom\_engine}}
\tikzset{
  cmFE/.style={draw=blue!60!black,fill=blue!10,rounded corners=3pt,thick,align=center,inner sep=3pt,minimum height=9mm},
  cmROM/.style={draw=violet!70!black,fill=violet!12,rounded corners=3pt,thick,align=center,inner sep=3pt,minimum height=9mm},
  cmCERT/.style={draw=green!50!black,fill=green!12,rounded corners=3pt,thick,align=center,inner sep=3pt,minimum height=9mm},
  cmPLAIN/.style={draw=gray!60!black,fill=gray!12,rounded corners=3pt,thick,align=center,inner sep=3pt,minimum height=9mm},
  cmWARN/.style={draw=orange!70!black,fill=orange!12,rounded corners=3pt,thick,align=center,inner sep=3pt,minimum height=9mm},
  cmDASH/.style={draw=gray!70!black,dashed,rounded corners=6pt,thick,align=center,inner sep=3pt},
  cmFlow/.style={-{Latex[length=2.2mm]},thick},
  cmFb/.style={-{Latex[length=2mm]},thick,dashed,gray!70!black},
  cmLab/.style={font=\sffamily\scriptsize,fill=white,inner sep=1pt}
}
\begin{document}
\noindent
"""


def load_chapter_numbers() -> dict[str, str]:
    """Map ``ch:...`` labels to the book's chapter/appendix numbers."""
    out: dict[str, str] = {}
    ch_no = 0
    app_no = 0
    lab_re = re.compile(r"\\label\{(ch:[^}]+)\}")
    for page in PAGES:
        if page.numbered:
            ch_no += 1
            disp = str(ch_no)
        elif (page.part or "").startswith("Appendix"):
            app_no += 1
            disp = chr(ord("A") + app_no - 1)
        else:
            continue
        if not page.source:
            continue
        path = BOOK / page.source
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")[:4000]
        m = lab_re.search(text)
        if m:
            out[m.group(1)] = disp
    return out


REF_WORDS = {"ch": "Chapter", "sec": "Section", "fig": "Figure", "tab": "Table", "eq": "Equation",
             "lst": "Listing", "alg": "Algorithm"}


def rewrite_tikz_refs(body: str) -> str:
    """Put the printed numbers into a drawing; compiled on its own it would show ??."""

    def repl(m: re.Match) -> str:
        cmd, lab = m.group(1), m.group(2)
        num = NUMBERS.get(lab) or CHAPTER_NUMS.get(lab)
        if num is None:
            print(f"  drawing refers to unknown label {lab}")
            return "??"
        if cmd == "eqref":
            return f"({num})"
        if cmd == "ref":
            return num
        kind = lab.split(":")[0]
        word = "Appendix" if kind == "ch" and num.isalpha() else REF_WORDS.get(kind, "")
        return f"{word}~({num})" if kind == "eq" else f"{word}~{num}"

    return re.sub(r"\\(Cref|cref|ref|eqref)\{([^},]+)\}", repl, body)


def compile_tikz_source(name: str, body: str, *, src_mtime: float | None = None) -> Path | None:
    """Compile a TikZ snippet to PNG. Return PNG path or None."""
    png = IMAGES / f"tikz_{name}.png"
    pdf = CACHE / "tikz" / f"{name}.pdf"
    stamp = CACHE / "tikz" / f"{name}.sha"
    if MACROS:
        body = expand_zero_arg_macros(body, MACROS)
    body = rewrite_tikz_refs(body)
    tex = TIKZ_PREAMBLE + body + "\n\\end{document}\n"
    digest = hashlib.sha1(tex.encode("utf-8", errors="replace")).hexdigest()[:16]
    if png.exists() and stamp.exists() and stamp.read_text(encoding="utf-8") == digest:
        if src_mtime is None or png.stat().st_mtime >= src_mtime:
            return png
    pdf.parent.mkdir(parents=True, exist_ok=True)
    job = CACHE / "tikz" / name
    tex_path = job.with_suffix(".tex")
    tex_path.write_text(tex, encoding="utf-8")
    try:
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
            cwd=tex_path.parent,
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"  tikz failed {name}: {exc if isinstance(exc, FileNotFoundError) else 'pdflatex error'}")
        return png if png.exists() else None
    built = tex_path.with_suffix(".pdf")
    if built.exists():
        if built.resolve() != pdf.resolve():
            shutil.copy2(built, pdf)
        else:
            pdf = built
        if pdf_to_png(pdf, png, zoom=2.5, crop=True):
            stamp.write_text(digest, encoding="utf-8")
            return png
    return None


def compile_tikz(name: str) -> Path | None:
    """Compile figures/tikz/<name>.tex to PNG. Return PNG path or None."""
    src = BOOK / "figures" / "tikz" / f"{name}.tex"
    if not src.exists():
        return None
    body = src.read_text(encoding="utf-8", errors="replace")
    return compile_tikz_source(name, body, src_mtime=src.stat().st_mtime)


def resolve_graphics(path: str) -> str | None:
    """Copy/convert a graphics file into html/_images. Return web path or None."""
    raw = path.strip().replace("\\", "/")
    if raw.startswith("figures/tikz/"):
        name = Path(raw).stem
        png = compile_tikz(name)
        return f"_images/{png.name}" if png else None
    cand = BOOK / raw
    if not cand.suffix:
        for ext in (".png", ".pdf", ".jpg", ".jpeg"):
            if (BOOK / (raw + ext)).exists():
                cand = BOOK / (raw + ext)
                break
    if not cand.exists():
        # try under figures/
        alt = BOOK / "figures" / Path(raw).name
        if alt.exists():
            cand = alt
        else:
            return None
    dest_name = cand.name
    dark = cand.with_name(f"{cand.stem}_dark.pdf")
    if dark.exists():  # a version drawn for the dark pages
        cand = dark
    if cand.suffix.lower() == ".pdf":
        dest_name = cand.stem + ".png"
        dest = IMAGES / dest_name
        # disambiguate same stem from different folders
        dest = IMAGES / (cand.parent.name + "_" + dest_name if cand.parent.name not in ("figures",) else dest_name)
        if cand.parent.name not in ("figures", "."):
            dest = IMAGES / f"{cand.parent.name}_{cand.stem}.png"
        else:
            dest = IMAGES / f"{cand.stem}.png"
        if pdf_to_png(cand, dest):
            return f"_images/{dest.name}"
        return None
    dest = IMAGES / f"{cand.parent.name}_{cand.name}" if cand.parent.name not in ("figures", ".") else IMAGES / cand.name
    if cand.parent.name not in ("figures", "."):
        dest = IMAGES / f"{cand.parent.name}_{cand.name}"
    else:
        dest = IMAGES / cand.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_mtime < cand.stat().st_mtime:
        shutil.copy2(cand, dest)
    return f"_images/{dest.name}"


# ---------------------------------------------------------------------------
# LaTeX helpers
# ---------------------------------------------------------------------------

def strip_comments(tex: str) -> str:
    tex = re.sub(r"\\input\{tables/ch16_compact_(?:on|off)\}", "", tex)   # page make-up, print only
    out = []
    for line in tex.splitlines(True):
        if line.lstrip().startswith("%"):
            continue
        i, buf, in_verb = 0, [], False
        while i < len(line):
            if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
                buf.append("\n")
                break
            buf.append(line[i])
            i += 1
        out.append("".join(buf))
    return "".join(out)


def skip_space(s: str, i: int) -> int:
    n = len(s)
    while i < n and s[i] in " \t\r\n":
        i += 1
    return i


def parse_group(s: str, i: int) -> tuple[str, int]:
    i = skip_space(s, i)
    if i >= len(s):
        return "", i
    if s[i] == "{":
        end = _matching_brace(s, i)
        return s[i + 1 : end], end + 1
    # single token
    if s[i] == "\\":
        j = i + 1
        while j < len(s) and s[j].isalpha():
            j += 1
        return s[i:j], j
    return s[i], i + 1


def parse_optional(s: str, i: int) -> tuple[str | None, int]:
    i = skip_space(s, i)
    if i < len(s) and s[i] == "[":
        depth = 0
        j = i
        while j < len(s):
            if s[j] == "\\":
                j += 2
                continue
            if s[j] == "[":
                depth += 1
            elif s[j] == "]":
                depth -= 1
                if depth == 0:
                    return s[i + 1 : j], j + 1
            elif s[j] == "{":
                j = _matching_brace(s, j)
            j += 1
        return s[i + 1 :], len(s)
    return None, i


def find_env_end(s: str, start: int, name: str) -> tuple[int, int]:
    """start is index after \\begin{name}[opt]. Return (inner_start, end_of_endcmd)."""
    begin, end = f"\\begin{{{name}}}", f"\\end{{{name}}}"
    depth = 1
    pos = start
    while pos < len(s):
        b, e = s.find(begin, pos), s.find(end, pos)
        if e < 0:
            return start, len(s)
        if b >= 0 and b < e:
            depth += 1
            pos = b + len(begin)
        else:
            depth -= 1
            if depth == 0:
                return start, e + len(end)
            pos = e + len(end)
    return start, len(s)


def cmd_name_at(s: str, i: int) -> tuple[str, int] | None:
    if i >= len(s) or s[i] != "\\":
        return None
    j = i + 1
    if j < len(s) and s[j].isalpha():
        while j < len(s) and s[j].isalpha():
            j += 1
        return s[i + 1 : j], j
    if j < len(s):
        return s[j], j + 1
    return None


# ---------------------------------------------------------------------------
# Chapter bibliographies (natbib: numbers, sort&compress, unsrtnat, per chapter)
# ---------------------------------------------------------------------------

CITE_CMDS = ("cite", "citep", "citet", "citealp", "citealt")
_CITE_RE = re.compile(
    r"\\(" + "|".join(CITE_CMDS) + r")\*?"
    r"(?:\[[^\]]*\]){0,2}\{([^}]+)\}"
)
_INPUT_RE = re.compile(r"\\(?:input|include)\{([^}]+)\}")


@dataclass
class BibEntry:
    key: str
    short: str
    body_html: str
    number: int = 0


def _skip_input(rel: str) -> bool:
    rel = rel.strip().replace("\\", "/")
    return (
        rel.endswith(".bib")
        or "/numbers" in rel
        or rel.startswith("tables/numbers")
    )


def expanded_chapter_tex(rel: str, seen: set[str] | None = None) -> str:
    """Chapter source with the same \\input files the HTML converter includes."""
    seen = seen if seen is not None else set()
    path = BOOK / rel
    if not path.suffix:
        path = BOOK / (rel + ".tex")
    key = str(path.resolve()) if path.exists() else rel
    if key in seen or not path.exists():
        return ""
    seen.add(key)
    tex = strip_comments(path.read_text(encoding="utf-8", errors="replace"))

    def repl(m: re.Match) -> str:
        child = m.group(1).strip()
        if _skip_input(child):
            return ""
        return expanded_chapter_tex(child, seen)

    return _INPUT_RE.sub(repl, tex)


def citation_keys_in_order(tex: str) -> list[str]:
    keys: list[str] = []
    seen: set[str] = set()
    for m in _CITE_RE.finditer(tex):
        for raw in m.group(2).split(","):
            key = raw.strip()
            if key and key not in seen:
                seen.add(key)
                keys.append(key)
    return keys


def _bib_group(s: str, i: int) -> tuple[str, int]:
    if i < len(s) and s[i] == "{":
        depth = 0
        j = i
        while j < len(s):
            if s[j] == "\\" and j + 1 < len(s):
                j += 2
                continue
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0:
                    return s[i + 1 : j], j + 1
            j += 1
    return "", i


_ACCENT = {
    "'": "\u0301",
    "`": "\u0300",
    '"': "\u0308",
    "^": "\u0302",
    "~": "\u0303",
    "=": "\u0304",
    ".": "\u0307",
    "u": "\u0306",
    "v": "\u030c",
    "H": "\u030b",
    "c": "\u0327",
    "k": "\u0328",
}
_SPECIAL = {
    "o": "ø", "O": "Ø", "l": "ł", "L": "Ł", "aa": "å", "AA": "Å",
    "ae": "æ", "AE": "Æ", "oe": "œ", "OE": "Œ", "ss": "ß", "i": "ı",
}


def bib_latex_to_html(tex: str) -> str:
    """Turn one unsrtnat bibliography entry into HTML."""
    tex = tex.replace("\\newblock", " ")
    tex = re.sub(r"\\penalty0\s*", "", tex)
    tex = tex.replace("\\ ", " ").replace("~", "\u00a0")
    out: list[str] = []
    i, n = 0, len(tex)
    while i < n:
        ch = tex[i]
        if ch == "\\":
            if i + 1 < n and tex[i + 1] in _ACCENT and not re.match(r"\\[A-Za-z]{2}", tex[i:]):
                mark = _ACCENT[tex[i + 1]]
                j = i + 2
                if j < n and tex[j] == "{":
                    inner, j = _bib_group(tex, j)
                    letter = bib_latex_to_html(inner)
                elif j < n:
                    letter = htmlmod.escape(tex[j])
                    j += 1
                else:
                    letter = ""
                out.append(letter + mark)
                i = j
                continue
            m = re.match(r"\\([A-Za-z]+)\*?", tex[i:])
            if not m:
                if i + 1 < n:
                    nxt = tex[i + 1]
                    out.append({"&": "&amp;", "%": "%", "_": "_", "#": "#", "$": "$"}.get(nxt, htmlmod.escape(nxt)))
                    i += 2
                    continue
                i += 1
                continue
            name = m.group(1)
            j = i + len(m.group(0))
            j = skip_space(tex, j)
            if name in ("emph", "textit", "textsl"):
                inner, j = _bib_group(tex, j)
                out.append(f"<em>{bib_latex_to_html(inner)}</em>")
            elif name in ("textbf",):
                inner, j = _bib_group(tex, j)
                out.append(f"<strong>{bib_latex_to_html(inner)}</strong>")
            elif name in ("texttt", "path"):
                inner, j = _bib_group(tex, j)
                out.append(f"<code>{htmlmod.escape(inner)}</code>")
            elif name == "url":
                inner, j = _bib_group(tex, j)
                inner = inner.replace("\u00a0", "~")
                href = htmlmod.escape(inner, quote=True)
                out.append(f'<a href="{href}"><code>{htmlmod.escape(inner)}</code></a>')
            elif name == "doi":
                inner, j = _bib_group(tex, j)
                href = htmlmod.escape("https://doi.org/" + inner, quote=True)
                out.append(f'doi: <a href="{href}">{htmlmod.escape(inner)}</a>')
            elif name == "natexlab":
                inner, j = _bib_group(tex, j)
                out.append(htmlmod.escape(inner))
            elif name in _SPECIAL:
                out.append(_SPECIAL[name])
            elif name in ("newblock",):
                out.append(" ")
            else:
                if j < n and tex[j] == "{":
                    inner, j = _bib_group(tex, j)
                    out.append(bib_latex_to_html(inner))
            i = j
            continue
        if ch == "$" and "$" in tex[i + 1:]:
            j = tex.index("$", i + 1)
            out.append(f"\\({tex[i + 1:j]}\\)")
            i = j + 1
            continue
        if tex.startswith("``", i) or tex.startswith("''", i):
            out.append("“" if ch == "`" else "”")
            i += 2
            continue
        if ch == "{":
            inner, j = _bib_group(tex, i)
            out.append(bib_latex_to_html(inner))
            i = j
            continue
        if ch == "}":
            i += 1
            continue
        if tex.startswith("---", i):
            out.append("—")
            i += 3
            continue
        if tex.startswith("--", i):
            out.append("–")
            i += 2
            continue
        if ch == "&":
            out.append("&amp;")
        elif ch == "<":
            out.append("&lt;")
        elif ch == ">":
            out.append("&gt;")
        elif ch in "\n\r\t":
            out.append(" ")
        else:
            out.append(ch)
        i += 1
    text = re.sub(r" {2,}", " ", "".join(out)).strip()
    return unicodedata.normalize("NFC", text)


def _short_author(label: str) -> str:
    m = re.match(r"(.*?)\(\d{4}", label)
    raw = m.group(1) if m else label
    return bib_latex_to_html(raw).replace("\u00a0", " ")


def run_unsrtnat(slug: str, keys: list[str]) -> list[BibEntry]:
    if not keys:
        return []
    bibtex = shutil.which("bibtex")
    if not bibtex:
        raise RuntimeError("bibtex is required to format chapter references")
    work = CACHE / "bib" / slug
    work.mkdir(parents=True, exist_ok=True)
    for bib in ("refs", "refs_v4"):
        shutil.copy2(BOOK / f"{bib}.bib", work / f"{bib}.bib")
    aux = ["\\relax", "\\bibstyle{unsrtnat}"]
    aux.extend(f"\\citation{{{k}}}" for k in keys)
    aux.append("\\bibdata{refs,refs_v4}")
    (work / f"{slug}.aux").write_text("\n".join(aux) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [bibtex, slug],
        cwd=work,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    bbl_path = work / f"{slug}.bbl"
    if proc.returncode != 0 or not bbl_path.exists():
        raise RuntimeError(f"bibtex failed for {slug}:\n{proc.stdout}\n{proc.stderr}")
    bbl = bbl_path.read_text(encoding="utf-8", errors="replace")
    if "Warning--" in (work / f"{slug}.blg").read_text(encoding="utf-8", errors="replace"):
        blg = (work / f"{slug}.blg").read_text(encoding="utf-8", errors="replace")
        if "didn't find" in blg or "Warning--" in blg:
            print(blg)
    entries: list[BibEntry] = []
    parts = re.split(r"\\bibitem", bbl)[1:]
    for n, part in enumerate(parts, start=1):
        m = re.match(r"(?:\[(.*?)\])?\{([^}]+)\}\s*(.*)", part, re.S)
        if not m:
            continue
        label, key, body = m.group(1) or "", m.group(2), m.group(3)
        body = re.split(r"\\end\{thebibliography\}", body, maxsplit=1)[0]
        entries.append(
            BibEntry(
                key=key.strip(),
                short=_short_author(label) if label else key,
                body_html=bib_latex_to_html(body),
                number=n,
            )
        )
    missing = [k for k in keys if k not in {e.key for e in entries}]
    if missing:
        raise RuntimeError(f"{slug}: bibliography missing {', '.join(missing)}")
    # unsrtnat follows citation order; keep that order and the [1] numbering
    by_key = {e.key: e for e in entries}
    ordered = []
    for n, key in enumerate(keys, start=1):
        entry = by_key[key]
        entry.number = n
        ordered.append(entry)
    return ordered


def references_html(entries: list[BibEntry]) -> str:
    if not entries:
        return ""
    items = []
    for e in entries:
        items.append(
            f'<li id="ref-{e.number}"><span class="bibnum">[{e.number}]</span> {e.body_html}</li>'
        )
    return (
        '<h2 id="references">References</h2>\n'
        '<ol class="references">\n'
        + "\n".join(items)
        + "\n</ol>\n"
    )


# ---------------------------------------------------------------------------
# Converter
# ---------------------------------------------------------------------------

SKIP_CMDS = {
    "centering", "noindent", "hfill", "vfill", "par", "relax", "xspace",
    "smallskip", "medskip", "bigskip", "newline", "clearpage", "newpage",
    "FloatBarrier", "Needspace", "raggedbottom", "raggedright", "arraybackslash",
    "sffamily", "rmfamily", "ttfamily", "normalfont", "itshape", "bfseries",
    "small", "footnotesize", "scriptsize", "normalsize", "large", "Large",
    "huge", "Huge", "em", "sloppy", "fussy", "protect", "leavevmode",
    "maketitle", "tableofcontents", "listoffigures", "listoftables",
    "frontmatter", "mainmatter", "backmatter", "appendix", "twocolumn",
    "onecolumn", "and", "quad", "qquad", "allowbreak", "nobreak",
    "addcontentsline", "bibliographystyle", "bibliography",
    "hypersetup", "captionsetup", "setlist", "lstset", "tcbset",
    "begingroup", "endgroup", "linewidth", "textwidth", "textheight",
    "columnwidth",
}

# layout commands with this many arguments and nothing to show
LAYOUT_ARGS = {"vspace": 1, "hspace": 1, "needspace": 1, "Needspace": 1, "setlength": 2, "addtolength": 2,
               "setcounter": 2, "renewcommand": 2, "enlargethispage": 1, "pagebreak": 0, "label*": 1,
               "thispagestyle": 1, "pagestyle": 1, "markboth": 2, "markright": 1}

MATH_ENVS = {
    "equation", "equation*", "align", "align*", "gather", "gather*",
    "multline", "multline*", "eqnarray", "eqnarray*", "displaymath",
}


@dataclass
class FigureRec:
    page: str
    label: str
    caption: str
    img: str
    chapter_title: str
    part: str | None


@dataclass
class ConvertResult:
    html: str
    title: str
    headings: list[tuple[str, str, int]] = field(default_factory=list)  # id, text, level
    figures: list[FigureRec] = field(default_factory=list)
    labels: dict[str, str] = field(default_factory=dict)  # latex label -> html id
    label_meta: dict[str, dict] = field(default_factory=dict)
    search_text: str = ""


class Converter:
    def __init__(self, macros: dict[str, str], page: Page, chapter_no: int | None, chapter_disp: str | None = None):
        self.macros = macros
        self.page = page
        self.chapter_no = chapter_no
        self.ch_disp = chapter_disp if chapter_disp is not None else (str(chapter_no) if chapter_no else None)
        self.fig_no = 0
        self.tab_no = 0
        self.eq_no = 0
        self.lst_no = 0
        self.code_no = 0
        self.alg_no = 0
        self.tikz_i = 0
        self.headings: list[tuple[str, str, int]] = []
        self.used_ids: set[str] = set()
        self.figures: list[FigureRec] = []
        self.labels: dict[str, str] = {}
        self.label_meta: dict[str, dict] = {}
        self.title = page.title
        self.search_chunks: list[str] = []
        self.bib: list[BibEntry] = []
        self.cite_num: dict[str, int] = {}
        self.cite_short: dict[str, str] = {}
        self.sec_no = 0
        self.sub_no = 0
        self.subsub_no = 0
        self.sec_word = "Section"
        self.sec_num = ""

    def prepare_bibliography(self) -> None:
        if not self.page.source:
            return
        keys = citation_keys_in_order(expanded_chapter_tex(self.page.source))
        self.bib = run_unsrtnat(self.page.slug, keys)
        self.cite_num = {e.key: e.number for e in self.bib}
        self.cite_short = {e.key: e.short for e in self.bib}

    def cite_link(self, key: str) -> str:
        num = self.cite_num.get(key)
        if num is None:
            return f'<span class="cite">[{htmlmod.escape(key)}]</span>'
        return f'<a class="cite" href="#ref-{num}">{num}</a>'

    def compressed_cite(self, keys: list[str]) -> str:
        numbered = []
        for key in keys:
            num = self.cite_num.get(key)
            if num is None:
                numbered.append((10**9, key, None))
            else:
                numbered.append((num, key, num))
        numbered.sort(key=lambda t: t[0])
        chunks: list[str] = []
        i = 0
        while i < len(numbered):
            j = i
            while (
                j + 1 < len(numbered)
                and numbered[j][2] is not None
                and numbered[j + 1][2] == numbered[j][2] + 1
            ):
                j += 1
            if j - i >= 2:
                a, b = numbered[i], numbered[j]
                chunks.append(f"{self.cite_link(a[1])}–{self.cite_link(b[1])}")
            else:
                for item in numbered[i : j + 1]:
                    chunks.append(self.cite_link(item[1]) if item[2] is not None else htmlmod.escape(item[1]))
            i = j + 1
        return ", ".join(chunks)

    def render_cite(self, name: str, keys: list[str], prenote: str | None, postnote: str | None) -> str:
        pre = self.inline(prenote) + " " if prenote else ""
        post = ", " + self.inline(postnote) if postnote else ""
        if name in ("citet", "citealt"):
            bits = []
            for key in keys:
                author = htmlmod.escape(self.cite_short.get(key, key))
                num = self.cite_link(key)
                if name == "citet":
                    bits.append(f"{author}&nbsp;[{num}]")
                else:
                    bits.append(f"{author}&nbsp;{num}")
            body = ", ".join(bits)
            if prenote or postnote:
                # notes attach to the citation list, as in natbib
                inner = self.compressed_cite(keys)
                if name == "citet":
                    authors = ", ".join(htmlmod.escape(self.cite_short.get(k, k)) for k in keys)
                    body = f"{authors}&nbsp;[{pre}{inner}{post}]"
                else:
                    body = f"{pre}{body}{post}"
            return body
        inner = pre + self.compressed_cite(keys) + post
        if name == "citealp":
            return inner
        return f"[{inner}]"

    def convert_file(self, rel: str) -> str:
        path = BOOK / rel
        if not path.suffix:
            path = BOOK / (rel + ".tex")
        if not path.exists():
            return f"<p><em>Missing source {htmlmod.escape(rel)}</em></p>"
        tex = path.read_text(encoding="utf-8", errors="replace")
        return self.convert_tex(tex)

    def convert_tex(self, tex: str) -> str:
        tex = strip_comments(tex)
        tex = expand_zero_arg_macros(tex, self.macros)
        html, _ = self.flow(tex, 0, len(tex))
        return html

    def unique_hid(self, hid: str) -> str:
        base = hid or "section"
        cand = base
        n = 2
        while cand in self.used_ids:
            cand = f"{base}-{n}"
            n += 1
        self.used_ids.add(cand)
        return cand

    def record_label(self, lab: str, html_id: str) -> None:
        lab = lab.strip()
        if not lab:
            return
        self.labels[lab] = html_id
        kind = lab.split(":", 1)[0] if ":" in lab else ""
        tail = lab.split(":", 1)[-1]
        if kind == "fig":
            num, word = str(self.fig_no), "Figure"
        elif kind == "tab":
            num, word = str(self.tab_no), "Table"
        elif kind == "eq":
            num, word = f"({self.eq_no})", "Equation"
        elif kind == "lst":
            num, word = str(self.lst_no), "Listing"
        elif kind == "alg":
            num, word = str(self.alg_no), "Algorithm"
        elif kind == "ch":
            num = self.ch_disp or tail
            word = "Appendix" if (self.page.part or "").startswith("Appendix") else "Chapter"
        elif kind == "sec":
            num = self.sec_num or (self.headings[-1][1] if self.headings else tail)
            word = self.sec_word
        elif kind == "ex" and lab in NUMBERS:
            num, word = NUMBERS[lab], "Exercise"
        else:
            num, word = tail, ""
        self.label_meta[lab] = {
            "id": html_id,
            "ref": num.strip("()") if kind == "eq" else num,
            "cref": f"{word} {num}".strip() if word else num,
        }

    def flow(self, s: str, i: int, end: int) -> tuple[str, int]:
        out: list[str] = []
        para: list[str] = []

        def flush():
            text = "".join(para).strip()
            para.clear()
            if text:
                out.append(f"<p>{text}</p>\n")
                self.search_chunks.append(re.sub(r"<[^>]+>", "", text))

        while i < end:
            ch = s[i]
            if ch == "\n":
                # paragraph break on blank line
                if i + 1 < end and s[i + 1] == "\n":
                    flush()
                    i += 2
                    while i < end and s[i] in "\n\t ":
                        i += 1
                    continue
                para.append(" ")
                i += 1
                continue
            if ch == "%":
                nl = s.find("\n", i)
                i = end if nl < 0 else nl
                continue
            if ch == "$":
                if s.startswith("$$", i):
                    k = s.find("$$", i + 2)
                    if k < 0:
                        # Unmatched $$ must not swallow the rest of the chapter.
                        i += 2
                        continue
                    math = s[i + 2 : k]
                    para.append("\\[" + math + "\\]")
                    i = k + 2
                else:
                    k = s.find("$", i + 1)
                    math = s[i + 1 : k if k >= 0 else end]
                    para.append("\\(" + math + "\\)")
                    i = (k + 1) if k >= 0 else end
                continue
            if s.startswith("\\[", i):
                k = s.find("\\]", i + 2)
                math = s[i + 2 : k if k >= 0 else end]
                para.append("\\[" + math + "\\]")
                i = (k + 2) if k >= 0 else end
                continue
            if s.startswith("\\(", i):
                k = s.find("\\)", i + 2)
                math = s[i + 2 : k if k >= 0 else end]
                para.append("\\(" + math + "\\)")
                i = (k + 2) if k >= 0 else end
                continue
            if s.startswith("\\begin{", i):
                flush()
                html, i = self.handle_begin(s, i, end)
                out.append(html)
                continue
            if ch == "\\":
                name_i = cmd_name_at(s, i)
                if name_i is None:
                    para.append("\\")
                    i += 1
                    continue
                name, j = name_i
                if name in ("chapter", "section", "subsection", "subsubsection", "paragraph"):
                    flush()
                    html, i = self.handle_heading(s, i, name)
                    out.append(html)
                    continue
                if name in ("input", "include"):
                    flush()
                    grp, j2 = parse_group(s, j)
                    # skip bib / numbers-only
                    rel = grp.strip()
                    if rel.endswith(".bib") or "/numbers" in rel.replace("\\", "/") or rel.startswith("tables/numbers"):
                        i = j2
                        continue
                    out.append(self.convert_file(rel))
                    i = j2
                    continue
                if name == "tikzfigure":
                    flush()
                    html, i = self.handle_tikzfigure(s, j)
                    out.append(html)
                    continue
                if name == "adjustbox":
                    flush()
                    _, j = parse_group(s, j)
                    g, j = parse_group(s, j)
                    html, _ = self.flow(g, 0, len(g))
                    out.append(html)
                    i = j
                    continue
                if name == "includegraphics":
                    flush()
                    html, i = self.handle_includegraphics(s, j)
                    out.append(html)
                    continue
                if name == "lstinputlisting":
                    flush()
                    html, i = self.handle_lstinputlisting(s, j)
                    out.append(html)
                    continue
                if name == "chopen":
                    flush()
                    html, i = self.handle_chopen(s, j)
                    out.append(html)
                    continue
                if name == "studycard":
                    flush()
                    html, i = self.handle_studycard(s, j)
                    out.append(html)
                    continue
                if name == "caption":
                    # stray caption outside figure/table: treat as paragraph lead
                    grp, j2 = parse_group(s, j)
                    opt, j2 = parse_optional(s, j) if False else (None, j)
                    # caption always braced
                    para.append(f"<strong>{self.inline(grp)}</strong> ")
                    i = j2 if False else parse_group(s, j)[1]
                    continue
                if name == "label":
                    grp, j2 = parse_group(s, j)
                    hid = slugify_label(grp)
                    self.record_label(grp, hid)
                    para.append(f'<span id="{hid}"></span>')
                    i = j2
                    continue
                if name == "chapterrefs":
                    flush()
                    html = references_html(self.bib)
                    if html:
                        hid = self.unique_hid("references")
                        self.headings.append((hid, "References", 2))
                        out.append(html.replace('id="references"', f'id="{hid}"', 1))
                    i = j
                    continue
                if name in SKIP_CMDS:
                    # eat optional/braced args for some
                    if name in ("addcontentsline",):
                        _, j = parse_group(s, j)
                        _, j = parse_group(s, j)
                        _, j = parse_group(s, j)
                    elif name in ("markboth",):
                        _, j = parse_group(s, j)
                        _, j = parse_group(s, j)
                    elif name in ("vspace", "hspace", "vskip", "hskip", "Needspace"):
                        opt, j = parse_optional(s, j)
                        _, j = parse_group(s, j) if j < len(s) and skip_space(s, j) < len(s) and s[skip_space(s, j)] == "{" else ("", j)
                    i = j
                    # optional star
                    continue
                # inline command inside paragraph
                piece, i = self.inline_cmd(s, i)
                para.append(piece)
                continue
            if ch in "{}":
                i += 1
                continue
            piece, i = self.inline_text_char(s, i, end)
            para.append(piece)
        flush()
        return "".join(out), i

    def handle_heading(self, s: str, i: int, name: str) -> tuple[str, int]:
        j = i + 1 + len(name)
        star = False
        if j < len(s) and s[j] == "*":
            star = True
            j += 1
        opt, j = parse_optional(s, j)
        title_src, j = parse_group(s, j)
        title_html = self.inline(title_src)
        title_plain = re.sub(r"<[^>]+>", "", title_html)
        # optional \label after heading
        k = skip_space(s, j)
        hid = None
        label = None
        if s.startswith("\\label", k):
            label, j = parse_group(s, k + 6)
            hid = slugify_label(label)
        if name == "chapter" and self.headings:
            name = "section"  # a second chapter in one file, as on the copyright page
        if name == "chapter":
            self.title = title_plain or self.page.title
            if hid is None:
                hid = self.page.slug
            hid = self.unique_hid(hid)
            self.sec_no = self.sub_no = self.subsub_no = 0
            self.sec_num = ""
            num = f"Chapter {self.chapter_no}. " if (self.chapter_no and not star) else ""
            self.headings.append((hid, f"{num}{title_plain}".strip(), 1))
            if label:
                self.record_label(label, hid)
            return f'<h1 id="{hid}">{num}{title_html}</h1>\n', j
        level = {"section": 2, "subsection": 3, "subsubsection": 4, "paragraph": 4}[name]
        num_prefix = ""
        if not star and self.ch_disp and name in ("section", "subsection", "subsubsection"):
            if name == "section":
                self.sec_no += 1
                self.sub_no = 0
                self.subsub_no = 0
                self.sec_word = "Section"
                self.sec_num = f"{self.ch_disp}.{self.sec_no}"
            elif name == "subsection":
                self.sub_no += 1
                self.subsub_no = 0
                self.sec_word = "Section"
                self.sec_num = f"{self.ch_disp}.{self.sec_no}.{self.sub_no}"
            else:
                self.subsub_no += 1
                self.sec_word = "Section"
                self.sec_num = f"{self.ch_disp}.{self.sec_no}.{self.sub_no}.{self.subsub_no}"
            num_prefix = self.sec_num + " "
        elif star and name in ("section", "subsection", "subsubsection"):
            # Unnumbered heading: a reference names it, and does not borrow the previous number.
            self.sec_word = {"section": "Section", "subsection": "Subsection", "subsubsection": "Subsubsection"}[name]
            self.sec_num = title_plain
        if hid is None:
            hid = re.sub(r"[^a-z0-9]+", "-", htmlmod.unescape(title_plain).lower())[:40].strip("-") or f"h-{len(self.headings)}"
        hid = self.unique_hid(hid)
        self.headings.append((hid, f"{num_prefix}{title_plain}".strip(), level))
        if label:
            self.record_label(label, hid)
        shown = f"{num_prefix}{title_html}"
        if name == "paragraph":
            return f'<h4 id="{hid}">{shown}</h4> ', j
        return f'<h{level} id="{hid}">{shown}</h{level}>\n', j

    def handle_begin(self, s: str, i: int, end: int) -> tuple[str, int]:
        # \begin{name}
        m = re.match(r"\\begin\{([A-Za-z0-9*]+)\}", s[i:])
        if not m:
            return "\\begin", i + 6
        name = m.group(1)
        j = i + m.end()
        opt, j = parse_optional(s, j)
        if name in ("sidenote", "codebox"):
            title, j = parse_group(s, j)
            opt = title
        elif name == "algbox":
            title, j = parse_group(s, j)
            opt = title
        elif name in ("tabular", "tabularx", "longtable"):
            # {column spec} is mandatory; drop it so it is not a table cell
            _, j = parse_group(s, j)
        elif name in ("adjustbox", "minipage"):
            _, j = parse_group(s, j)
        inner_start, env_end = find_env_end(s, j, name)
        inner = s[inner_start : env_end - len("\\end{" + name + "}")]
        nxt = env_end

        if name == "lstlisting":
            return self.handle_listing(inner, opt), nxt
        if name in MATH_ENVS:
            return self.handle_math_env(name, inner), nxt
        if name in ("sidenote", "implnote", "limitsbox", "codebox", "algbox"):
            return self.handle_box(name, opt, inner), nxt
        if name == "tcolorbox":
            title = ""
            if opt and "title=" in opt:
                tm = re.search(r"title=\{([^}]*)\}", opt) or re.search(r"title=([^,\]]+)", opt)
                title = tm.group(1) if tm else ""
            body, _ = self.flow(inner, 0, len(inner))
            return (
                f'<div class="admonition sidenote"><p class="admonition-title">'
                f'{htmlmod.escape(title or "Note")}</p>{body}</div>\n'
            ), nxt
        if name in ("itemize", "enumerate", "description"):
            return self.handle_list(name, inner), nxt
        if name == "table":
            return self.handle_table(inner), nxt
        if name == "figure" and len(re.findall(r"\\captionof\{(?:figure|table)\}", inner)) > 1:   # side by side: two floats
            html = []
            for box in re.findall(r"\\begin\{minipage\}(?:\[[^\]]*\])?\{[^}]*\}(.*?)\\end\{minipage\}", inner, re.S):
                kind = re.search(r"\\captionof\{(figure|table)\}", box).group(1)
                box = box.replace("\\vspace{0pt}", "").replace("\\captionof{%s}{" % kind, "\\caption{", 1)
                html.append(self.handle_table(box) if kind == "table" else self.handle_figure(box))
            return "".join(html), nxt
        if name == "figure":
            return self.handle_figure(inner), nxt
        if name == "tikzpicture":
            return self.handle_tikzpicture(opt, inner), nxt
        if name in ("center", "minipage", "adjustbox", "small", "footnotesize",
                    "large", "Large", "quote", "quotation", "mdframed"):
            if name == "center" and re.search(r"\\captionof\{figure\}", inner):
                return self.handle_figure(inner), nxt
            html, _ = self.flow(inner, 0, len(inner))
            if name == "center":
                return f'<div style="text-align:center">{html}</div>\n', nxt
            return html, nxt
        if name == "longtable" and "\\caption{" in inner:
            return self.handle_table(s[i:env_end]), nxt
        if name in ("tabular", "tabularx", "longtable"):
            return self.handle_tabular(inner), nxt
        if name == "pseudo":
            return self.handle_pseudo(inner), nxt
        if name == "algdet":
            return self.handle_list("description", inner), nxt
        if name in ("verbatim", "lstlisting"):
            return f"<pre>{htmlmod.escape(inner)}</pre>\n", nxt
        html, _ = self.flow(inner, 0, len(inner))
        return html, nxt

    def handle_box(self, name: str, opt: str | None, inner: str) -> str:
        if name == "sidenote":
            title = opt or "Note"
            body, _ = self.flow(inner, 0, len(inner))
            return (
                f'<div class="admonition sidenote"><p class="admonition-title">'
                f"{self.inline(title)}</p>{body}</div>\n"
            )
        if name == "implnote":
            title = opt or "Implementation note"
            body, _ = self.flow(inner, 0, len(inner))
            return (
                f'<div class="admonition implnote"><p class="admonition-title">'
                f"{self.inline(title)}</p>{body}</div>\n"
            )
        if name == "limitsbox":
            title = opt or "Limits, as measured"
            lead = (
                "<p><small><span class='tag-checked'>Checked here:</span> shown by a measurement in this chapter. "
                "<span class='tag-known'>Known:</span> follows from the method or the documented design. "
                "<span class='tag-you'>Check yourself:</span> not examined here; verify it on your model.</small></p>"
            )
            body, _ = self.flow(inner, 0, len(inner))
            return (
                f'<div class="admonition limits"><p class="admonition-title">'
                f"{htmlmod.escape(title)}</p>{lead}{body}</div>\n"
            )
        if name == "codebox":
            title = opt or "Code"
            body, _ = self.flow(inner, 0, len(inner))
            return (
                f'<div class="admonition codebox"><p class="admonition-title">'
                f"{self.inline(title)}</p>{body}</div>\n"
            )
        if name == "algbox":
            self.alg_no += 1
            title = self.inline(opt or "Algorithm")
            body, _ = self.flow(inner, 0, len(inner))
            hid = f"alg-{self.page.slug}-{self.alg_no}"
            return (
                f'<div class="admonition algbox" id="{hid}">'
                f'<p class="admonition-title">Algorithm {self.alg_no}: {title}</p>'
                f"{body}</div>\n"
            )
        return inner

    def handle_listing(self, inner: str, opt: str | None) -> str:
        self.code_no += 1
        caption = ""
        label = f"code-{self.page.slug}-{self.code_no}"
        if opt and "caption=" in opt:
            self.lst_no += 1
        lang = "python"
        if opt:
            ci = opt.find("caption=")
            if ci >= 0:
                after = opt[ci + 8 :]
                after = after.lstrip()
                if after.startswith("{"):
                    end = _matching_brace(after, 0)
                    caption = self.inline(after[1:end])
                else:
                    caption = self.inline(after.split(",")[0])
            lm = re.search(r"label=\{([^}]+)\}", opt)
            if lm:
                label = slugify_label(lm.group(1))
                self.record_label(lm.group(1), label)
            if re.search(r"language=\{\}|language=bash|language=sh|language=text", opt):
                lang = "text"
            if "numbers=none" in opt and "language={}" in opt:
                lang = "text"
        code = inner
        if opt and "escapeinside" in opt:
            code = re.sub(r"\(\*(.*?)\*\)", r"\1", code)
        if code.startswith("\n"):
            code = code[1:]
        if code.endswith("\n"):
            code = code[:-1]
        if highlight is not None:
            lexer = TextLexer() if lang == "text" else PythonLexer()
            fmt = HtmlFormatter(nowrap=True, noclasses=False)
            try:
                body = highlight(code, lexer, fmt)
            except Exception:
                body = htmlmod.escape(code)
            html = f'<div class="highlight" id="{label}"><pre>{body}</pre></div>\n'
        else:
            html = f'<pre id="{label}">{htmlmod.escape(code)}</pre>\n'
        if caption:
            html += (
                f'<p class="listing-caption"><strong>Listing {self.lst_no}.</strong> {caption}</p>\n'
            )
        return html

    def handle_math_env(self, name: str, inner: str) -> str:
        self.eq_no += 1
        lab = None
        m = re.search(r"\\label\{([^}]+)\}", inner)
        if m:
            lab = m.group(1)
            inner = inner[: m.start()] + inner[m.end() :]
        hid = slugify_label(lab) if lab else f"eq-{self.page.slug}-{self.eq_no}"
        if lab:
            self.record_label(lab, hid)
        inner = inner.strip()
        env = name.rstrip("*")
        if env in ("align", "gather", "multline", "eqnarray"):
            tex = f"\\begin{{{env}}}{inner}\\end{{{env}}}"
        else:
            tex = inner
        return f'<div class="math-block" id="{hid}">\\[{tex}\\]</div>\n'

    def handle_list(self, name: str, inner: str) -> str:
        tag = "ul" if name == "itemize" else "ol" if name == "enumerate" else "ul"
        items = re.split(r"\\item\b", inner)
        lis = []
        for it in items[1:]:
            opt, k = parse_optional(it, 0)
            rest = it[k:]
            body, _ = self.flow(rest, 0, len(rest))
            if opt is not None:
                lis.append(f"<li><strong>{self.inline(opt)}</strong> {body}</li>")
            else:
                lis.append(f"<li>{body}</li>")
        return f"<{tag}>\n" + "\n".join(lis) + f"\n</{tag}>\n"

    def handle_table(self, inner: str) -> str:
        self.tab_no += 1
        cap, lab = "", None
        m = re.search(r"\\caption\{", inner)
        if m:
            end = _matching_brace(inner, m.end() - 1)
            cap = self.inline(inner[m.end() : end])
            inner = inner[: m.start()] + inner[end + 1 :]
        m = re.search(r"\\label\{([^}]+)\}", inner)
        if m:
            lab = m.group(1)
            inner = inner[: m.start()] + inner[m.end() :]
        hid = slugify_label(lab) if lab else f"tab-{self.page.slug}-{self.tab_no}"
        if lab:
            self.record_label(lab, hid)
        # nested tabular
        tm = re.search(r"\\begin\{(tabularx|tabular|longtable)\}", inner)
        table_html = ""
        if tm:
            env = tm.group(1)
            opt, k = parse_optional(inner, tm.end())
            spec, k = parse_group(inner, k)
            inner_s, env_end = find_env_end(inner, k, env)
            tab_inner = inner[inner_s : env_end - len(f"\\end{{{env}}}")]
            table_html = self.handle_tabular(tab_inner)
        else:
            # maybe \input{tables/...}
            im = re.search(r"\\(?:input|include)\{([^}]+)\}", inner)
            if im:
                table_html = self.convert_file(im.group(1))
            else:
                table_html, _ = self.flow(inner, 0, len(inner))
        cap_html = (
            f'<p class="table-caption" id="{hid}"><strong>Table {self.tab_no}.</strong> {cap}</p>\n'
            if cap
            else f'<div id="{hid}"></div>'
        )
        return table_html + cap_html

    def handle_tabular(self, inner: str) -> str:
        inner = inner.strip()
        if inner.startswith("{"):
            _, k = parse_group(inner, 0)
            inner = inner[k:]
        inner = re.sub(r"\\addlinespace(\[[^\]]*\])?", "", inner)
        inner = re.sub(r"^\s*\\\\", "", inner)  # left behind by the caption of a long table
        # A long table states its head twice, for the first page and for the next ones, then its foot.
        marks = list(re.finditer(r"\\end(firsthead|head|foot|lastfoot)(?![A-Za-z])", inner))
        if marks:
            inner = inner[: marks[0].start()] + inner[marks[-1].end():]
        head_rows = 0
        rows, row = [], []
        i, n = 0, len(inner)
        cell = []
        rule_cmds = ("toprule", "midrule", "bottomrule", "hline", "cmidrule", "cline")

        def flush_cell():
            row.append("".join(cell).strip())
            cell.clear()

        def flush_row():
            while row and not str(row[-1]).strip():
                row.pop()
            cleaned = [c.strip() for c in row]
            if any(c and c not in ("\\",) for c in cleaned):
                rows.append(list(row))
            row.clear()

        in_inline = False
        in_display = False
        math_env = 0
        brace = 0

        def protected() -> bool:
            return in_inline or in_display or math_env > 0 or brace > 0

        while i < n:
            if inner[i] == "%" and (i == 0 or inner[i - 1] != "\\"):
                nl = inner.find("\n", i)
                i = n if nl < 0 else nl
                continue
            if inner.startswith("\\", i) and i + 1 < n:
                nxt = inner[i + 1]
                if nxt in "$%&#_{}" or (nxt == "\\" and protected()):
                    cell.append(inner[i : i + 2])
                    i += 2
                    continue
                if not protected() and inner.startswith("\\multicolumn", i):
                    j = i + len("\\multicolumn")
                    ncols, j = parse_group(inner, j)
                    _, j = parse_group(inner, j)
                    text, j = parse_group(inner, j)
                    flush_cell()
                    if row and not row[-1]:
                        row.pop()
                    row.append(f"COLSPAN:{ncols}:{text}")
                    i = j
                    continue
                name_i = cmd_name_at(inner, i)
                if not protected() and name_i and name_i[0] in rule_cmds:
                    _, j = name_i
                    if name_i[0] in ("midrule", "hline") and rows and not head_rows:
                        head_rows = len(rows)
                    opt, j = parse_optional(inner, j)
                    if j < n and inner[j] == "(":
                        rp = inner.find(")", j)
                        j = n if rp < 0 else rp + 1
                    j2 = skip_space(inner, j)
                    if name_i[0] in ("cmidrule", "cline") and j2 < n and inner[j2] == "{":
                        _, j = parse_group(inner, j2)
                    i = j
                    continue
                if inner.startswith("\\begin{", i):
                    close = inner.find("}", i + 7)
                    env = inner[i + 7 : close] if close > i else ""
                    end_at = close + 1 if close > i else i + 1
                    cell.append(inner[i:end_at])
                    i = end_at
                    if env in _TABULAR_MATH_ENVS:
                        math_env += 1
                    continue
                if inner.startswith("\\end{", i):
                    close = inner.find("}", i + 5)
                    env = inner[i + 5 : close] if close > i else ""
                    end_at = close + 1 if close > i else i + 1
                    cell.append(inner[i:end_at])
                    i = end_at
                    if env in _TABULAR_MATH_ENVS and math_env:
                        math_env -= 1
                    continue
                if inner.startswith(r"\[", i) and (i == 0 or inner[i - 1] != "\\"):
                    in_display = True
                    cell.append(r"\[")
                    i += 2
                    continue
                if inner.startswith(r"\]", i) and (i == 0 or inner[i - 1] != "\\"):
                    in_display = False
                    cell.append(r"\]")
                    i += 2
                    continue
                if inner.startswith(r"\(", i) and (i == 0 or inner[i - 1] != "\\"):
                    in_inline = True
                    cell.append(r"\(")
                    i += 2
                    continue
                if inner.startswith(r"\)", i) and (i == 0 or inner[i - 1] != "\\"):
                    in_inline = False
                    cell.append(r"\)")
                    i += 2
                    continue
                if not protected() and inner.startswith("\\\\", i):
                    flush_cell()
                    flush_row()
                    i += 2
                    if i < n and inner[i] == "*":
                        i += 1
                    opt, i = parse_optional(inner, i)
                    continue
                cell.append(inner[i])
                i += 1
                continue
            if inner[i] == "$":
                if inner.startswith("$$", i):
                    in_display = not in_display
                    cell.append("$$")
                    i += 2
                    continue
                in_inline = not in_inline
                cell.append("$")
                i += 1
                continue
            if inner[i] == "&" and not protected():
                flush_cell()
                i += 1
                continue
            if inner[i] == "{":
                brace += 1
            elif inner[i] == "}":
                brace = max(0, brace - 1)
            cell.append(inner[i])
            i += 1
        flush_cell()
        flush_row()

        def cell_html(c: str, header: bool) -> str:
            tag = "th" if header else "td"
            span = ""
            cls = ""
            if c.startswith("COLSPAN:"):
                _, ncols, text = c.split(":", 2)
                span = f' colspan="{htmlmod.escape(ncols)}"'
                cls = ' class="section"'
                c = text
                tag = "th" if header else "td"
            if "\\cellcolor" in c:
                c, cls = re.sub(r"\\cellcolor(\[[^\]]*\])?\{[^}]*\}", "", c), ' class="cell-yes"'
            return f"<{tag}{span}{cls}>{self.inline(c)}</{tag}>"

        if not rows:
            return "<div class='table-wrap'><table class='docutils'></table></div>\n"
        html = ["<div class='table-wrap'><table class='docutils'>"]
        if head_rows:
            html.append("<thead>")
            for r in rows[:head_rows]:
                html.append("<tr>" + "".join(cell_html(c, True) for c in r) + "</tr>")
            html.append("</thead>")
        html.append("<tbody>")
        for r in rows[head_rows:]:
            html.append("<tr>")
            html.extend(cell_html(c, False) for c in r)
            html.append("</tr>")
        html.append("</tbody></table></div>\n")
        return "".join(html)

    def handle_figure(self, inner: str) -> str:
        self.fig_no += 1
        cap, lab = "", None
        m = re.search(r"\\caption\{", inner)
        if not m:
            m = re.search(r"\\captionof\{figure\}\{", inner)
        if m:
            end = _matching_brace(inner, m.end() - 1)
            cap = self.inline(inner[m.end() : end])
            inner = inner[: m.start()] + inner[end + 1 :]
        m = re.search(r"\\label\{([^}]+)\}", inner)
        if m:
            lab = m.group(1)
            inner = inner[: m.start()] + inner[m.end() :]
        hid = slugify_label(lab) if lab else f"fig-{self.page.slug}-{self.fig_no}"
        if lab:
            self.record_label(lab, hid)
        imgs = []
        for gm in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", inner):
            url = resolve_graphics(gm.group(1))
            if url:
                imgs.append(url)
        for tm in re.finditer(r"\\input\{figures/tikz/([^}]+)\}", inner):
            png = compile_tikz(Path(tm.group(1)).stem)
            if png:
                imgs.append(f"_images/{png.name}")
        if not imgs:
            html, _ = self.flow(inner, 0, len(inner))
            imgs_html = html
            for im in re.finditer(r'<img src="([^"]+)"', html):
                imgs.append(im.group(1))
        else:
            imgs_html = "".join(
                f'<img src="{u}" alt="">'  # html_semantic.py writes the text; a caption cut here could end inside a formula
                for u in imgs
            )
        cap_plain = re.sub(r"<[^>]+>", "", cap)
        if imgs:
            self.figures.append(
                FigureRec(
                    page=self.page.slug,
                    label=hid,
                    caption=cap_plain or hid,
                    img=imgs[0],
                    chapter_title=self.page.title,
                    part=self.page.part,
                )
            )
        return (
            f'<div class="figure" id="{hid}">{imgs_html}'
            f'<p class="figure-caption"><strong>Figure {self.fig_no}.</strong> {cap}</p></div>\n'
        )

    def handle_tikzfigure(self, s: str, j: int) -> tuple[str, int]:
        opt, j = parse_optional(s, j)
        name, j = parse_group(s, j)
        cap_src, j = parse_group(s, j)
        lab, j = parse_group(s, j)
        self.fig_no += 1
        hid = slugify_label(lab) if lab else f"fig-{self.page.slug}-{self.fig_no}"
        if lab:
            self.record_label(lab, hid)
        png = compile_tikz(name.strip())
        cap = self.inline(cap_src)
        cap_plain = re.sub(r"<[^>]+>", "", cap)
        img = f"_images/{png.name}" if png else ""
        if img:
            self.figures.append(
                FigureRec(self.page.slug, hid, cap_plain or hid, img, self.page.title, self.page.part)
            )
            img_html = f'<img src="{img}" alt="">'
        else:
            img_html = f"<p><em>TikZ figure {htmlmod.escape(name)}</em></p>"
        return (
            f'<div class="figure" id="{hid}">{img_html}'
            f'<p class="figure-caption"><strong>Figure {self.fig_no}.</strong> {cap}</p></div>\n',
            j,
        )

    def handle_tikzpicture(self, opt: str | None, inner: str) -> str:
        self.tikz_i += 1
        name = f"inline_{self.page.slug}_{self.tikz_i}"
        opt_s = f"[{opt}]" if opt else ""
        body = f"\\begin{{tikzpicture}}{opt_s}\n{inner}\n\\end{{tikzpicture}}\n"
        png = compile_tikz_source(name, body)
        if png:
            return f'<img src="_images/{png.name}" alt="">'
        return "<p><em>TikZ diagram</em></p>"

    def handle_lstinputlisting(self, s: str, j: int) -> tuple[str, int]:
        opt, j = parse_optional(s, j)
        path, j = parse_group(s, j)
        src = BOOK / path
        if not src.is_file():
            return f"<p><em>Missing listing output {htmlmod.escape(path)}</em></p>\n", j
        text = src.read_text(encoding="utf-8")
        if opt and "caption=" in opt:
            return self.handle_listing(text.rstrip() + "\n", opt), j
        return (
            '<div class="highlight listing-output"><pre>'
            + htmlmod.escape(text.rstrip())
            + "</pre></div>\n"
        ), j

    def handle_includegraphics(self, s: str, j: int) -> tuple[str, int]:
        opt, j = parse_optional(s, j)
        path, j = parse_group(s, j)
        url = resolve_graphics(path)
        if url:
            return f'<p class="figure"><img src="{url}" alt=""></p>\n', j
        return f"<p><em>Missing figure {htmlmod.escape(path)}</em></p>\n", j

    def handle_chopen(self, s: str, j: int) -> tuple[str, int]:
        q, j = parse_group(s, j)
        r, j = parse_group(s, j)
        n, j = parse_group(s, j)
        body = (
            f"<p><strong>Question.</strong> {self.inline(q)}</p>"
            f"<p><strong>Result.</strong> {self.inline(r)}</p>"
            f"<p><strong>Needs.</strong> {self.inline(n)}</p>"
        )
        return (
            '<div class="admonition chopen"><p class="admonition-title">In this chapter</p>'
            f'<div class="admonition-body">{body}</div></div>\n',
            j,
        )

    def handle_studycard(self, s: str, j: int) -> tuple[str, int]:
        args = []
        for _ in range(5):
            a, j = parse_group(s, j)
            args.append(self.inline(a))
        labels = ["Original question", "Method reproduced", "Evidence", "Result status", "Number status"]
        body = "".join(f"<p><strong>{lab}.</strong> {val}</p>" for lab, val in zip(labels, args))
        return (
            '<div class="admonition studycard"><p class="admonition-title">Summary card</p>'
            f'<div class="admonition-body">{body}</div></div>\n',
            j,
        )

    def handle_pseudo(self, inner: str) -> str:
        lines: list[str] = []
        indent = 0
        i, n = 0, len(inner)
        lineno = 0
        stop_at = _PSEUDO_CMDS

        def add(text_html: str, numbered: bool = True):
            nonlocal lineno
            text_html = text_html.strip()
            if not text_html:
                return
            if numbered:
                lineno += 1
                ln = f'<span class="ln">{lineno}</span>'
            else:
                ln = '<span class="ln"></span>'
            pad = f' style="padding-left:{1.4 * indent:.2f}em"' if indent else ""
            lines.append(f'<div class="algo-line">{ln}<span class="algo-text"{pad}>{text_html}</span></div>')

        def scan_arg_or_line(j: int) -> tuple[str, int]:
            j2 = skip_space(inner, j)
            if j2 < n and inner[j2] == "{":
                return parse_group(inner, j2)
            k, _ = next_pseudo(j)
            return inner[j:k], k

        def next_pseudo(j: int) -> tuple[int, str | None]:
            k = j
            while k < n:
                if inner[k] == "$":
                    nxt = inner.find("$", k + 1)
                    k = n if nxt < 0 else nxt + 1
                    continue
                if inner.startswith("\\Comment", k):
                    return k, "Comment"
                name_i = cmd_name_at(inner, k) if inner[k] == "\\" else None
                if name_i and name_i[0] in stop_at:
                    return k, name_i[0]
                k += 1
            return k, None

        def skip_empty_group(j: int) -> int:
            j2 = skip_space(inner, j)
            if j2 < n and inner[j2] == "{":
                g, j3 = parse_group(inner, j2)
                if not g.strip():
                    return j3
            return j

        def oneline_until(cmd: str, j: int) -> int | None:
            k = inner.find("\\" + cmd, j)
            if k < 0:
                return None
            chunk = inner[j:k]
            if "\\State" in chunk or "\\For" in chunk or "\\While" in chunk or "\\Repeat" in chunk:
                return None
            if "\\If" in chunk:
                return None
            return k

        while i < n:
            i = skip_space(inner, i)
            if i >= n:
                break
            if not inner.startswith("\\", i):
                k, _ = next_pseudo(i)
                txt = inner[i:k].strip()
                if txt:
                    add(self.inline(txt))
                i = k
                continue
            name_i = cmd_name_at(inner, i)
            if not name_i:
                i += 1
                continue
            name, j = name_i
            if name in ("algin", "algout", "alglabel"):
                if name == "alglabel":
                    _, i = parse_group(inner, j)
                else:
                    i = j
                continue
            if name in ("Require", "Ensure"):
                rest, i = scan_arg_or_line(j)
                add(f'<span class="kw">{name}:</span> {self.inline(rest)}', numbered=False)
            elif name == "State":
                k, nxt = next_pseudo(j)
                text = inner[j:k]
                comm = ""
                if nxt == "Comment":
                    c, k = parse_group(inner, k + 8)
                    comm = f' <span class="algo-cmt">▹ {self.inline(c)}</span>'
                add(self.inline(text) + comm)
                i = k
            elif name in ("For", "While"):
                grp, j = parse_group(inner, j)
                kw = {"For": ("for", "do"), "While": ("while", "do")}[name]
                add(f'<span class="kw">{kw[0]}</span> {self.inline(grp)} <span class="kw">{kw[1]}</span>')
                indent += 1
                i = j
            elif name == "If":
                grp, j = parse_group(inner, j)
                end_at = oneline_until("EndIf", j)
                if end_at is not None:
                    chunk = inner[j:end_at]
                    if "\\Else" in chunk:
                        then, els = chunk.split("\\Else", 1)
                        els = re.sub(r"^\s*\{\s*\}", "", els)
                        add(
                            f'<span class="kw">if</span> {self.inline(grp)} '
                            f'<span class="kw">then</span> {self.inline(then)} '
                            f'<span class="kw">else</span> {self.inline(els)}'
                        )
                    else:
                        add(
                            f'<span class="kw">if</span> {self.inline(grp)} '
                            f'<span class="kw">then</span> {self.inline(chunk)}'
                        )
                    i = end_at + len("\\EndIf")
                else:
                    add(f'<span class="kw">if</span> {self.inline(grp)} <span class="kw">then</span>')
                    indent += 1
                    i = j
            elif name in ("EndFor", "EndWhile", "EndIf"):
                indent = max(0, indent - 1)
                endw = {"EndFor": "end for", "EndWhile": "end while", "EndIf": "end if"}[name]
                add(f'<span class="kw">{endw}</span>')
                i = j
            elif name == "Else":
                j = skip_empty_group(j)
                end_at = oneline_until("EndIf", j)
                if end_at is not None and "\\State" not in inner[j:end_at]:
                    add(f'<span class="kw">else</span> {self.inline(inner[j:end_at])}')
                    indent = max(0, indent - 1)
                    i = end_at + len("\\EndIf")
                else:
                    indent = max(0, indent - 1)
                    add('<span class="kw">else</span>')
                    indent += 1
                    i = j
            elif name == "Repeat":
                add('<span class="kw">repeat</span>')
                indent += 1
                i = j
            elif name == "Until":
                grp, j = parse_group(inner, j)
                indent = max(0, indent - 1)
                add(f'<span class="kw">until</span> {self.inline(grp)}')
                i = j
            elif name == "Comment":
                grp, i = parse_group(inner, j)
                note = f'<span class="algo-cmt">▹ {self.inline(grp)}</span>'
                if lines:
                    lines[-1] = lines[-1].removesuffix("</span></div>") + f" {note}</span></div>"
                else:
                    add(note, numbered=False)
            elif name == "Return":
                rest, i = scan_arg_or_line(j)
                add(f'<span class="kw">return</span> {self.inline(rest)}')
            else:
                piece, i = self.inline_cmd(inner, i)
                if piece.strip():
                    add(piece)
        return '<div class="algo">\n' + "\n".join(lines) + "\n</div>\n"

    def inline(self, s: str) -> str:
        out: list[str] = []
        i, n = 0, len(s)
        while i < n:
            if s[i] == "\\":
                piece, i = self.inline_cmd(s, i)
                out.append(piece)
                continue
            if s[i] == "$":
                if s.startswith("$$", i):
                    k = s.find("$$", i + 2)
                    if k < 0:
                        i += 2
                        continue
                    math = s[i + 2 : k]
                    out.append(f"\\[{math}\\]")
                    i = k + 2
                else:
                    k = s.find("$", i + 1)
                    math = s[i + 1 : k if k >= 0 else n]
                    out.append(f"\\({math}\\)")
                    i = (k + 1) if k >= 0 else n
                continue
            piece, i = self.inline_text_char(s, i, n)
            out.append(piece)
        return "".join(out)

    def inline_text_char(self, s: str, i: int, end: int) -> tuple[str, int]:
        ch = s[i]
        if ch == "`" and i + 1 < end and s[i + 1] == "`":
            return "“", i + 2
        if ch == "'" and i + 1 < end and s[i + 1] == "'":
            return "”", i + 2
        if ch == "-" and i + 2 < end and s[i : i + 3] == "---":
            return "—", i + 3
        if ch == "-" and i + 1 < end and s[i : i + 2] == "--":
            return "–", i + 2
        if ch == "~":
            return "&nbsp;", i + 1
        if ch in "{}":
            return "", i + 1
        if ch == "&":
            return "&amp;", i + 1
        if ch == "<":
            return "&lt;", i + 1
        if ch == ">":
            return "&gt;", i + 1
        return htmlmod.escape(ch) if ch in "<>&" else ch, i + 1

    def inline_cmd(self, s: str, i: int) -> tuple[str, int]:
        name_i = cmd_name_at(s, i)
        if name_i is None:
            return "\\", i + 1
        name, j = name_i
        # star
        if j < len(s) and s[j] == "*":
            j += 1
        if name in ("emph", "textit", "textsl"):
            g, j = parse_group(s, j)
            return f"<em>{self.inline(g)}</em>", j
        if name in ("textbf", "mathbf"):
            g, j = parse_group(s, j)
            return f"<strong>{self.inline(g)}</strong>", j
        if name in ("texttt", "path", "verb"):
            g, j = parse_group(s, j)
            if name == "texttt":  # \\path and \\code print their text as it is
                g = re.sub(r"\\allowbreak\s*|\{\}", "", g)
                g = re.sub(r"\\([#%&$])", r"\1", g).replace("~", " ")
            cleaned = g.replace("\\_", "_")
            return f"<code>{htmlmod.escape(cleaned)}</code>", j
        if name == "code":
            g, j = parse_group(s, j)
            cleaned = g.replace("\\_", "_")
            return f"<code>{htmlmod.escape(cleaned)}</code>", j
        if name == "anchor":
            g, j = parse_group(s, j)
            return f'<span class="anchor">[Code: {htmlmod.escape(g)}]</span>', j
        if name in ("textsf", "textrm", "text"):
            g, j = parse_group(s, j)
            return self.inline(g), j
        if name == "textcolor":
            _, j = parse_group(s, j)
            g, j = parse_group(s, j)
            return self.inline(g), j
        if name in ("Cref", "cref", "ref", "eqref", "autoref"):
            g, j = parse_group(s, j)
            return self.xref(name, g), j
        if name in CITE_CMDS:
            prenote, j = parse_optional(s, j)
            postnote = None
            if prenote is not None:
                postnote, j = parse_optional(s, j)
                if postnote is None:
                    # natbib: a single optional argument is the post-note
                    postnote, prenote = prenote, None
            g, j = parse_group(s, j)
            keys = [k.strip() for k in g.split(",") if k.strip()]
            return self.render_cite(name, keys, prenote, postnote), j
        if name == "chapterrefs":
            return references_html(self.bib), j
        if name == "href":
            url, j = parse_group(s, j)
            txt, j = parse_group(s, j)
            return f'<a href="{htmlmod.escape(url, quote=True)}">{self.inline(txt)}</a>', j
        if name == "url":
            url, j = parse_group(s, j)
            e = htmlmod.escape(url)
            return f'<a href="{e}"><code>{e}</code></a>', j
        if name == "ghfile":
            path, j = parse_group(s, j)
            txt, j = parse_group(s, j)
            url = f"https://github.com/abhi2k16/fea-rom-computation-suite/blob/main/{path}"
            return f'<a href="{url}">{self.inline(txt)}</a>', j
        if name == "ghdir":
            path, j = parse_group(s, j)
            txt, j = parse_group(s, j)
            url = f"https://github.com/abhi2k16/fea-rom-computation-suite/tree/main/{path}"
            return f'<a href="{url}">{self.inline(txt)}</a>', j
        if name == "footnote":
            g, j = parse_group(s, j)
            return f'<span class="footnote"> ({self.inline(g)})</span>', j
        if name == "evidence":
            g, j = parse_group(s, j)
            return f"<em>Evidence: {self.inline(g)}</em>", j
        if name == "todo":
            g, j = parse_group(s, j)
            return f'<strong style="color:#f0b27a">[to do: {self.inline(g)}]</strong>', j
        if name in ("label",):
            g, j = parse_group(s, j)
            hid = slugify_label(g)
            self.record_label(g, hid)
            return f'<span id="{hid}"></span>', j
        if name in ("item",):
            return "", j
        if name == "alglabel":
            g, j = parse_group(s, j)
            hid = slugify_label(g)
            self.record_label(g, hid)
            return f'<span id="{hid}"></span>', j
        if name in SKIP_CMDS:
            return "", j
        if name in LAYOUT_ARGS:
            for _ in range(LAYOUT_ARGS[name]):
                _, j = parse_group(s, j)
            return "", j
        if name == "Comment":
            g, j = parse_group(s, j)
            return f' <span class="algo-cmt">▹ {self.inline(g)}</span>', j
        if name in _ACCENT and not name.isalpha():
            if s.startswith("{", j):
                g, j = parse_group(s, j)
            else:
                g, j = s[j:j + 1], j + 1
            return unicodedata.normalize("NFC", self.inline(g) + _ACCENT[name]), j
        if name == "limittag":
            g, j = parse_group(s, j)
            return f"[{g}]", j
        if name == "texorpdfstring":
            g, j = parse_group(s, j)
            _, j = parse_group(s, j)
            return self.inline(g), j
        if name in ("shortstack", "mbox"):
            _, j = parse_optional(s, j)
            g, j = parse_group(s, j)
            return self.inline(g), j
        # spacing / symbols
        simple = {
            " ": " ",
            ",": " ",
            ";": " ",
            "/": "/",
            "&": "&amp;",
            "%": "%",
            "#": "#",
            "_": "_",
            "{": "{",
            "}": "}",
            "$": "$",
            "\\": "<br>",
            "backslash": "\\",
            "textbackslash": "\\",
            "ldots": "…",
            "dots": "…",
            "cdots": "⋯",
            "infty": "∞",
            "times": "×",
            "cdot": "·",
            "circ": "∘",
            "degree": "°",
            "textdegree": "°",
            "textendash": "–",
            "textemdash": "—",
            "textquoteleft": "‘",
            "textquoteright": "’",
            "textquotedblleft": "“",
            "textquotedblright": "”",
            "LaTeX": "LaTeX",
            "TeX": "TeX",
            "ie": "i.e.",
            "eg": "e.g.",
            "nbsp": "&nbsp;",
            "textmu": "µ",
            "textcopyright": "©",
        }
        if name in simple:
            return simple[name], j
        # math-ish leftover: keep as math if it looks like a symbol command
        if name in (
            "bm", "mathrm", "mathbf", "mathit", "mathsf", "boldsymbol", "mathbb",
            "mathcal", "operatorname", "hat", "bar", "tilde", "vec", "dot",
            "ddot", "overline", "underline", "sqrt", "frac", "partial",
            "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon",
            "zeta", "eta", "theta", "vartheta", "iota", "kappa", "lambda",
            "mu", "nu", "xi", "pi", "rho", "sigma", "tau", "upsilon", "phi",
            "varphi", "chi", "psi", "omega", "Gamma", "Delta", "Theta",
            "Lambda", "Xi", "Pi", "Sigma", "Phi", "Psi", "Omega",
            "ell", "hbar", "nabla", "infty", "sum", "prod", "int",
            "left", "right", "big", "Big", "le", "ge", "neq", "approx",
            "sim", "simeq", "equiv", "propto", "in", "subset", "subseteq",
            "forall", "exists", "to", "mapsto", "rightarrow", "leftarrow",
            "Rightarrow", "Leftarrow", "quad", "qquad", "!",
        ):
            # reconstruct as math
            args = []
            jj = j
            while jj < len(s) and skip_space(s, jj) < len(s) and s[skip_space(s, jj)] == "{":
                g, jj = parse_group(s, jj)
                args.append("{" + g + "}")
            if args:
                return "\\(" + "\\" + name + "".join(args) + "\\)", jj
            return "\\(" + "\\" + name + "\\)", j
        UNKNOWN[name] = UNKNOWN.get(name, 0) + 1
        print(f"  no rule for \\{name}: {s[max(0, i - 60):i + 40]!r}")
        # eat one group if present so we don't leak braces
        jj = skip_space(s, j)
        if jj < len(s) and s[jj] == "{":
            g, j2 = parse_group(s, jj)
            return self.inline(g), j2
        if jj < len(s) and s[jj] == "[":
            _, j2 = parse_optional(s, jj)
            if j2 < len(s) and skip_space(s, j2) < len(s) and s[skip_space(s, j2)] == "{":
                g, j3 = parse_group(s, j2)
                return self.inline(g), j3
            return "", j2
        return "", j

    def xref(self, cmd: str, labs: str) -> str:
        parts = []
        for lab in [x.strip() for x in labs.split(",") if x.strip()]:
            hid = slugify_label(lab)
            meta = self.label_meta.get(lab)
            if meta:
                text = meta["cref"] if cmd in ("Cref", "cref", "autoref") else meta["ref"]
            else:
                tail = htmlmod.escape(lab.split(":")[-1])
                if cmd in ("Cref", "cref", "autoref"):
                    prefix = "§"
                    if lab.startswith("fig:"):
                        prefix = "Figure"
                    elif lab.startswith("tab:"):
                        prefix = "Table"
                    elif lab.startswith("eq:") or cmd == "eqref":
                        prefix = "Eq."
                    elif lab.startswith("ch:"):
                        prefix = "Chapter"
                    elif lab.startswith("sec:"):
                        prefix = "Section"
                    elif lab.startswith("lst:"):
                        prefix = "Listing"
                    elif lab.startswith("alg:"):
                        prefix = "Algorithm"
                    text = f"{prefix}&nbsp;{tail}"
                else:
                    text = tail
            parts.append(
                f'<a class="xref" data-label="{htmlmod.escape(lab)}" data-cmd="{htmlmod.escape(cmd)}" href="#{hid}">{text}</a>'
            )
        sep = " and " if len(parts) == 2 else ", "
        if cmd == "eqref" and parts:
            return parts[0]
        joined = sep.join(parts)
        if len(parts) > 1 and cmd in ("Cref", "cref", "autoref"):
            return f'<span class="cref-group" data-cmd="{htmlmod.escape(cmd)}">{joined}</span>'
        return joined


# ---------------------------------------------------------------------------
# HTML page wrapper
# ---------------------------------------------------------------------------

MATHJAX = """
<script>
window.MathJax = {
  tex: {
    inlineMath: [['\\\\(','\\\\)']],
    displayMath: [['\\\\[','\\\\]']],
    processEscapes: true,
    tags: 'none',
    macros: {
      bm: ['\\\\boldsymbol{#1}', 1],
      argmin: '\\\\operatorname{arg\\\\,min}',
      KKT: '\\\\mathrm{KKT}'
    }
  },
  svg: {fontCache: 'global'},
  startup: {
    pageReady: function () {
      return MathJax.startup.defaultPageReady().then(function () {
        document.querySelectorAll('mjx-container:not([display])').forEach(function (e) {
          if (e.getBoundingClientRect().right > document.documentElement.clientWidth) e.classList.add('wide');
        });
      });
    }
  }
};
</script>
<script defer src="@PREFIX@_static/mathjax/tex-svg-full.js"></script>
"""

PYGMENTS_CSS = HtmlFormatter(style="monokai").get_style_defs(".highlight") if highlight else ""


def nested_toc_html(
    headings: list[tuple[str, str, int]],
    href_for,
    *,
    max_level: int = 3,
) -> str:
    """Nested list of section links, in the order of the headings."""
    items = [(hid, text, level) for hid, text, level in headings if 2 <= level <= max_level]
    if not items:
        return ""

    def render(chunk: list[tuple[str, str, int]]) -> str:
        if not chunk:
            return ""
        parts = ["<ul>"]
        i = 0
        while i < len(chunk):
            hid, text, level = chunk[i]
            j = i + 1
            while j < len(chunk) and chunk[j][2] > level:
                j += 1
            child = render(chunk[i + 1 : j])
            parts.append(
                f'<li><a href="{htmlmod.escape(href_for(hid), quote=True)}">'
                f"{htmlmod.escape(text)}</a>{child}</li>"
            )
            i = j
        parts.append("</ul>")
        return "".join(parts)

    return render(items)


def page_toc_html(headings: list[tuple[str, str, int]], title: str) -> str:
    body = nested_toc_html(headings, lambda hid: f"#{hid}")
    if not body:
        return ""
    root = next((h for h in headings if h[2] == 1), None)
    root_id = root[0] if root else ""
    root_text = root[1] if root else title
    root_link = (
        f'<p class="toc-page"><a href="#{htmlmod.escape(root_id, quote=True)}">'
        f"{htmlmod.escape(root_text)}</a></p>"
        if root_id
        else f'<p class="toc-page">{htmlmod.escape(root_text)}</p>'
    )
    return (
        '<nav class="page-toc" aria-label="Table of contents">\n'
        '<p class="toc-heading">Table of Contents</p>\n'
        f"{root_link}\n{body}\n</nav>\n"
    )


def insert_page_toc(body: str, headings: list[tuple[str, str, int]], title: str) -> str:
    toc = page_toc_html(headings, title)
    if not toc:
        return body
    match = re.search(r"</h1>\s*", body)
    if not match:
        return toc + body
    return body[: match.end()] + toc + body[match.end() :]


def sidebar_html(
    current: str,
    prefix: str,
    headings: list[tuple[str, str, int]] | None = None,
) -> str:
    parts: dict[str, list[Page]] = {}
    for p in PAGES:
        parts.setdefault(p.part or "Book", []).append(p)
    gal_cur = ' class="current" aria-current="page"' if current == "gallery" else ""
    idx_cur = ' class="current" aria-current="page"' if current == "index" else ""
    cor_cur = ' class="current" aria-current="page"' if current == "corrections" else ""
    blocks = [
        f'<a href="{prefix}index.html"{idx_cur}>Overview</a>',
        f'<a href="{prefix}index.html#table-of-contents">Table of contents</a>',
        f'<a href="{prefix}gallery/index.html"{gal_cur}>Examples gallery</a>',
        f'<a href="{prefix}corrections.html"{cor_cur}>Corrections</a>',
    ]
    for part, pages in parts.items():
        blocks.append(f'<p class="caption">{htmlmod.escape(part)}</p>')
        for p in pages:
            cls = ' class="current" aria-current="page"' if p.slug == current else ""
            blocks.append(f'<a href="{prefix}{p.slug}.html"{cls}>{htmlmod.escape(p.title)}</a>')
            if p.slug == current and headings:
                for hid, text, level in headings:
                    if level < 2 or level > 3:
                        continue
                    kind = "toc-h2" if level == 2 else "toc-h3"
                    blocks.append(
                        f'<a class="{kind}" href="#{htmlmod.escape(hid, quote=True)}">'
                        f"{htmlmod.escape(text)}</a>"
                    )
    return "\n".join(blocks)


def wrap_page(
    slug: str,
    title: str,
    body: str,
    *,
    prefix: str = "",
    wide: bool = False,
    prev: Page | None = None,
    nxt: Page | None = None,
    breadcrumbs: str = "",
    headings: list[tuple[str, str, int]] | None = None,
) -> str:
    search_js = prefix + "search.js"
    wide_cls = " wide" if wide else ""
    crumbs = breadcrumbs or (
        f'<a href="{prefix}index.html">Docs</a> › {htmlmod.escape(title)}'
    )
    prev_html = (
        f'<a href="{prefix}{prev.slug}.html">← {htmlmod.escape(prev.title)}</a>'
        if prev
        else ""
    )
    next_html = (
        f'<a href="{prefix}{nxt.slug}.html">{htmlmod.escape(nxt.title)} →</a>'
        if nxt
        else ""
    )
    parts = [
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n",
        '<meta charset="utf-8">\n',
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n',
        f"<title>{htmlmod.escape(title)} — Implementing ROM in Computational Mechanics</title>\n",
        f'<link rel="stylesheet" href="{prefix}_static/theme.css">\n',
        "<style>",
        PYGMENTS_CSS,
        "</style>\n",
        MATHJAX.replace("@PREFIX@", prefix),
        "\n</head>\n<body>\n",
        """<a class="skip-link" href="#content">Skip to content</a>\n"""
        """<button class="menu-toggle" type="button" aria-label="Open contents" onclick="document.querySelector('.wy-nav-side').classList.toggle('open')">☰</button>\n""",
        '<nav class="wy-nav-side" aria-label="Book contents">\n  <div class="wy-side-nav-search">\n',
        f'    <a class="brand" href="{prefix}index.html">Implementing Reduced-Order<br>Modeling In Computational Mechanics</a>\n',
        f'    <div class="subtitle">Companion to fea_engine {MACROS["feaver"]} and rom_engine {MACROS["romver"]}</div>\n',
        '    <label class="visually-hidden" for="q">Search the book</label>\n',
        '    <input id="q" type="search" placeholder="Search docs" autocomplete="off">\n',
        '    <div id="search-results" role="listbox" aria-live="polite"></div>\n  </div>\n',
        f'  <div class="wy-menu">{sidebar_html(slug, prefix, headings)}</div>\n</nav>\n',
        '<div class="wy-nav-content-wrap" id="content">\n',
        f'  <div class="wy-nav-content{wide_cls}">\n    <div class="rst-content">\n',
        f'      <div class="breadcrumbs">{crumbs}</div>\n',
        body,
        '      <div class="prev-next">\n',
        f"        <div>{prev_html}</div>\n        <div>{next_html}</div>\n",
        "      </div>\n    </div>\n  </div>\n</div>\n",
        f'<script src="{search_js}"></script>\n',
        "<script>\ndocument.getElementById('q').addEventListener('input', function() {\n",
        "  if (window.bookSearch) window.bookSearch(this.value);\n});\n</script>\n",
        "</body>\n</html>\n",
    ]
    return "".join(parts)


def rewrite_xrefs(
    html: str,
    label_pages: dict[str, tuple[str, str, str, str]],
    this_slug: str,
) -> str:
    """Point xref anchors at the page that owns the label, and fill in numbers."""

    def repl(m: re.Match) -> str:
        lab = m.group(1)
        cmd = m.group(2) or "ref"
        hid = m.group(3)
        inner = m.group(4)
        if lab not in label_pages:
            return m.group(0)
        slug, hid2, ref_t, cref_t = label_pages[lab]
        href = f"{slug}.html#{hid2}" if slug != this_slug else f"#{hid2}"
        text = cref_t if cmd in ("Cref", "cref", "autoref") else ref_t
        if cmd == "eqref" and not text.startswith("("):
            text = f"({text})"
        return (
            f'<a class="xref" data-label="{htmlmod.escape(lab)}" data-cmd="{htmlmod.escape(cmd)}" '
            f'href="{href}">{text}</a>'
        )

    html = re.sub(
        r'<a class="xref" data-label="([^"]+)"(?: data-cmd="([^"]*)")? href="#([^"]+)"[^>]*>(.*?)</a>',
        repl,
        html,
        flags=re.S,
    )
    return format_cref_groups(html)


_CREF_PLURAL = {
    "Section": "Sections",
    "Subsection": "Subsections",
    "Subsubsection": "Subsubsections",
    "Chapter": "Chapters",
    "Appendix": "Appendices",
    "Figure": "Figures",
    "Table": "Tables",
    "Listing": "Listings",
    "Algorithm": "Algorithms",
    "Equation": "Equations",
}


def format_cref_groups(html: str) -> str:
    """clevereref-style plural for one \\Cref with several labels of the same kind."""

    def repl(m: re.Match) -> str:
        cmd = m.group(1)
        inner = m.group(2)
        anchors = re.findall(
            r'<a class="xref"[^>]*>(.*?)</a>',
            inner,
            flags=re.S,
        )
        if len(anchors) < 2:
            return inner
        words = []
        nums = []
        for text in anchors:
            plain = re.sub(r"<[^>]+>", "", text).replace("&nbsp;", " ").strip()
            bits = plain.split(" ", 1)
            if len(bits) != 2 or bits[0] not in _CREF_PLURAL:
                return inner
            words.append(bits[0])
            nums.append(bits[1])
        if len(set(words)) != 1:
            return inner
        plural = _CREF_PLURAL[words[0]]
        if cmd == "cref":
            plural = plural.lower()
        links = re.findall(r'(<a class="xref"[^>]*>).*?(</a>)', inner, flags=re.S)
        pieces = [f"{open_a}{htmlmod.escape(num)}{close_a}" for (open_a, close_a), num in zip(links, nums)]
        if len(pieces) == 2:
            body = f"{pieces[0]} and {pieces[1]}"
        else:
            body = ", ".join(pieces[:-1]) + f" and {pieces[-1]}"
        return f"{plural}&nbsp;{body}"

    return re.sub(
        r'<span class="cref-group" data-cmd="([^"]+)">(.*?)</span>',
        repl,
        html,
        flags=re.S,
    )


# ---------------------------------------------------------------------------
# Gallery + index
# ---------------------------------------------------------------------------

def gallery_body(figures: list[FigureRec], prefix: str = "../") -> str:
    by_part: dict[str, list[FigureRec]] = {}
    for f in figures:
        by_part.setdefault(f.part or "Book", []).append(f)
    chunks = [
        "<h1>Examples gallery</h1>",
    ]
    for part, figs in by_part.items():
        chunks.append(f'<h2>{htmlmod.escape(part)}</h2>')
        # subgroup by chapter
        by_ch: dict[str, list[FigureRec]] = {}
        for f in figs:
            by_ch.setdefault(f.chapter_title, []).append(f)
        for ch, chfigs in by_ch.items():
            chunks.append(f'<p class="part-lead"><strong>{htmlmod.escape(ch)}</strong></p>')
            chunks.append('<div class="sphx-glr-thumbnails">')
            for f in chfigs:
                full = htmlmod.unescape(f.caption); cap = full[:90]
                if cap.count("\\(") > cap.count("\\)"):  # not inside a formula
                    cap = cap[: cap.rindex("\\(")].rstrip()
                cap = htmlmod.escape(cap + ("…" if len(full) > len(cap) else ""))
                chunks.append(
                    f'<a class="sphx-glr-thumbcontainer" href="{prefix}{f.page}.html#{f.label}">'
                    f'<img src="{prefix}{f.img}" alt="{cap}">'
                    f'<div class="caption">{cap}</div></a>'
                )
            chunks.append("</div>")
    chunks.append('<p style="clear:both;color:#a8a8a8;font-size:0.85em">Gallery generated from the book figures.</p>')
    return "\n".join(chunks)


def book_toc_html(results: dict[str, ConvertResult]) -> str:
    """Full book contents: parts, chapters, and the sections inside each page."""
    parts: list[str] = [
        '<nav class="book-toc" id="table-of-contents" aria-labelledby="toc-title">',
        '<h2 id="toc-title">Table of Contents</h2>',
        "<ul>",
    ]
    current_part = None
    chapter_counter = 0
    appendix_counter = 0
    for page in PAGES:
        if page.part != current_part:
            if current_part is not None:
                parts.append("</ul></li>")
            current_part = page.part
            parts.append(
                f'<li class="toc-part">{htmlmod.escape(page.part or "Book")}<ul>'
            )
        res = results[page.slug]
        if page.numbered:
            chapter_counter += 1
            label = f"Chapter {chapter_counter}. {res.title}"
        elif (page.part or "").startswith("Appendix"):
            appendix_counter += 1
            letter = chr(ord("A") + appendix_counter - 1)
            label = f"Appendix {letter}. {res.title}"
        else:
            label = res.title
        sections = nested_toc_html(
            res.headings,
            lambda hid, slug=page.slug: f"{slug}.html#{hid}",
        )
        parts.append(
            f'<li><a href="{page.slug}.html">{htmlmod.escape(label)}</a>{sections}</li>'
        )
    if current_part is not None:
        parts.append("</ul></li>")
    parts.append("</ul></nav>")
    return "\n".join(parts)


def index_body(figures: list[FigureRec], results: dict[str, ConvertResult]) -> str:
    cover: dict[str, FigureRec] = {}
    for fig in figures:
        cover.setdefault(fig.page, fig)
    cards = []
    for part in dict.fromkeys(p.part for p in PAGES if p.part != "Front matter"):
        pages = [p for p in PAGES if p.part == part]
        thumbs = []
        for p in pages:
            title = htmlmod.escape(p.title)
            fig = cover.get(p.slug)
            if fig:
                thumbs.append(
                    f'<a class="sphx-glr-thumbcontainer" href="{p.slug}.html">'
                    f'<img src="{htmlmod.escape(fig.img)}" alt="{title}">'
                    f'<div class="caption">{title}</div></a>'
                )
            else:
                thumbs.append(
                    f'<a class="sphx-glr-thumbcontainer thumb-text" href="{p.slug}.html">'
                    f'<div class="caption">{title}</div></a>'
                )
        cards.append(
            f"<h2>{htmlmod.escape(part)}</h2>"
            f"<div class='sphx-glr-thumbnails'>{''.join(thumbs)}</div>"
        )
    return f"""
<h1>Implementing Reduced-Order Modeling In Computational Mechanics</h1>
<h2>Overview</h2>
<p>The book explains how the two packages are written and checks that they do
what is claimed. It is meant to be read with the repository open. Start with
<a href="getting-started.html">Getting started</a> for the install, then
<a href="ch01.html">Chapter 1</a> for the engine structure, or jump to a
physics or ROM chapter from the gallery.</p>
{book_toc_html(results)}
<h2>Chapters</h2>
{''.join(cards)}
"""


ISSUES = "https://github.com/abhi2k16/fea-rom-computation-suite/issues"


def corrections_body() -> str:
    """The page of corrections, from the lines "date | place | correction" of corrections.txt."""
    src = BOOK / "corrections.txt"
    lines = [q.strip() for q in src.read_text(encoding="utf-8").splitlines()] if src.exists() else []
    rows = []
    for q in lines:
        if q and not q.startswith("#"):
            fields = [x.strip() for x in q.split(" | ", 2)]
            if len(fields) != 3:
                raise ValueError(f"corrections.txt: three fields separated by ' | ' expected: {q!r}")
            rows.append("<tr>" + "".join(f"<td>{htmlmod.escape(x)}</td>" for x in fields) + "</tr>")
    if rows:
        body = ("<p>The pages of this site contain these corrections already. A PDF or a printed copy may not.</p>"
                "<table><thead><tr><th>Date</th><th>Place</th><th>Correction</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")
    else:
        body = "<p>No corrections so far.</p>"
    return f"""
<h1>Corrections</h1>
<p>This page lists the errors that were found in the book after its publication, the newest first.</p>
{body}
<h2>Reports of errors</h2>
<p>Errors in the text, in an equation or in the code can be reported on the
<a href="{ISSUES}">issues page</a> of the repository. The number of the
chapter and of the equation, figure or table helps to find the place.</p>
"""


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

MATHJAX_URL = "https://registry.npmjs.org/mathjax/-/mathjax-3.2.2.tgz"


def add_mathjax() -> None:
    """Copy MathJax into the book, so that formulas show without the internet. Downloaded once, then kept."""
    kept = CACHE / "mathjax"
    names = {"package/es5/tex-svg-full.js": "tex-svg-full.js", "package/LICENSE": "LICENSE"}
    if not all((kept / n).exists() for n in names.values()):
        print("Downloading MathJax…")
        kept.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(MATHJAX_URL, timeout=120) as r:
            with tarfile.open(fileobj=io.BytesIO(r.read())) as tar:
                for member, n in names.items():
                    (kept / n).write_bytes(tar.extractfile(member).read())
    shutil.copytree(kept, STATIC / "mathjax", dirs_exist_ok=True)


def add_versions(pages: list[Path]) -> None:
    """Links to pictures, styles and scripts with a mark of their content, so that no browser shows an old copy."""
    marks: dict[Path, str] = {}

    def repl(m: re.Match) -> str:
        path = (page.parent / urllib.parse.unquote(m.group(2))).resolve()
        if not path.is_file():
            return m.group(0)  # reported by the check of the links
        if path not in marks:
            marks[path] = hashlib.sha1(path.read_bytes()).hexdigest()[:8]
        return f'{m.group(1)}="{m.group(2)}?v={marks[path]}"'

    for page in pages:
        html = page.read_text(encoding="utf-8")
        page.write_text(re.sub(r'\b(src|href)="([^"#:?]+\.(?:png|jpe?g|svg|gif|css|js))"', repl, html), encoding="utf-8")


def serve(port: int = 8767) -> None:
    """The book at http://localhost:8767; the browser has to ask for every file whether it has changed."""
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    class Handler(SimpleHTTPRequestHandler):
        def end_headers(self):
            self.send_header("Cache-Control", "no-cache")
            super().end_headers()

    print(f"http://localhost:{port}/index.html")
    ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(HTML))).serve_forever()


def used_files(pages: list[Path]) -> list[Path]:
    """The pages and what they use, without the working files."""
    used = {*pages, HTML / "search.js", *STATIC.rglob("*")}
    for p in pages:
        for ref in re.findall(r'(?:src|href)="([^"#:?]+)', p.read_text(encoding="utf-8")):
            used.add((p.parent / urllib.parse.unquote(ref)).resolve())
    return sorted(f for f in used if f.is_file())


def make_site(pages: list[Path]) -> Path:
    """The folder dist/site for a web server. An existing .git folder in it is kept, so that a new state can be pushed."""
    out = BOOK / "dist" / "site"
    out.mkdir(parents=True, exist_ok=True)
    files = {f.relative_to(HTML) for f in used_files(pages)}
    for old in sorted(out.rglob("*"), reverse=True):
        rel = old.relative_to(out)
        if rel.parts[0] == ".git":
            continue
        if old.is_dir():
            if not any(old.iterdir()):
                old.rmdir()
        elif rel not in files and rel.name not in ("API_REFERENCE.html", "USER_GUIDE.html"):  # these two are published with the book
            old.unlink()
    for rel in files:
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(HTML / rel, out / rel)
    (out / ".nojekyll").write_text("", encoding="utf-8")  # else GitHub Pages leaves out _images and _static
    shutil.copyfile(BOOK.parent / "LICENSE-BOOK.txt", out / "LICENSE-BOOK.txt")
    for name in ("API_REFERENCE.html", "USER_GUIDE.html"):  # made by tools/build_user_guide_html.py
        if (BOOK.parents[1] / name).is_file():
            shutil.copyfile(BOOK.parents[1] / name, out / name)
    return out


def make_zip(pages: list[Path]) -> Path:
    """The book in one file to pass on."""
    out = BOOK / "dist" / "Implementing-ROM-html.zip"  # dist/ is ignored by git
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in used_files(pages):
            z.write(f, "Implementing-ROM-html/" + f.relative_to(HTML).as_posix())
    return out


def latex_numbers() -> dict[str, str]:
    """Numbers of all labels, after a LaTeX run of the whole book when a chapter is newer than the last run."""
    build_chapter.WORK = AUX
    auxs = sorted((AUX / "chapters").glob("*.aux"))
    done = AUX / "main.pdf"
    sources = [BOOK / "main.tex", *(BOOK / "chapters").glob("*.tex")]
    if not auxs or not done.exists() or max(p.stat().st_mtime for p in sources) > done.stat().st_mtime:
        print("Running LaTeX for the numbers…")
        build_chapter.copy_sources()
        build_chapter.latex("main")
        for aux in sorted((AUX / "chapters").glob("*.aux")):
            build_chapter.bibtex(aux)
        for _ in range(2):
            build_chapter.latex("main")
    return html_semantic.load_numbers(AUX / "chapters")


TAGS = {"Checked here": "tag-checked", "Known": "tag-known", "Check yourself": "tag-you"}


def colour_tags(html: str) -> str:
    """The three tags of the limits boxes, each in its colour; the title after a tag takes the same colour."""

    def repl(m: re.Match) -> str:
        cls = TAGS[m.group(2)]
        title = f' <span class="{cls}">{m.group(3)}</span>' if m.group(3) else ""
        return f'<span class="{cls}">[{m.group(2)}]</span>{title}'

    return re.sub(r"(<strong>)?\[(Checked here|Known|Check yourself)\](?(1)</strong>)"
                  r"(?:\s*<strong>(.*?)</strong>)?", repl, html, flags=re.S)


def page_kind(page: Page) -> tuple[str, str | None]:
    """HTMLBook component of a page, and its chapter number or letter."""
    if page.numbered:
        num = str([p for p in PAGES if p.numbered].index(page) + 1)
        return "chapter", num
    if page.part == "Appendix":
        num = chr(ord("A") + [p for p in PAGES if p.part == "Appendix"].index(page))
        return ("glossary" if page.title == "Glossary" else "appendix"), num
    return "preface", None


def build() -> None:
    global MACROS, CHAPTER_NUMS, NUMBERS
    PAGES[:] = read_site_map()
    print("Loading macros…")
    macros = load_simple_macros()
    MACROS = macros
    CHAPTER_NUMS = load_chapter_numbers()
    NUMBERS = latex_numbers()
    files, source = html_semantic.repo_scripts(), html_semantic.Source()
    unlinked: list[str] = []

    def finish(html: str, slug: str, kind: str, chap: str | None) -> str:
        out, stats = html_semantic.convert(html, kind, chap, NUMBERS, files, source)
        unlinked.extend(f"{slug}: {n}" for n in stats.pop("not found") + stats.pop("code not found"))
        for d in stats.pop("differ"):
            print(f"  number differs in {slug}: {d}")
        print(f"  {slug}: " + ", ".join(f"{v} {k}" for k, v in stats.items()))
        return out

    print(f"  {len(macros)} zero-argument macros")

    HTML.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    STATIC.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    shutil.copy2(THEME / "theme.css", STATIC / "theme.css")
    # The pages and search.js hold the text of the book, which the repository leaves out.
    (HTML / ".gitignore").write_text("*\n", encoding="utf-8")
    add_mathjax()

    results: dict[str, ConvertResult] = {}
    chapter_counter = 0
    appendix_counter = 0
    slug_to_page = {p.slug: p for p in PAGES}

    for page in PAGES:
        ch_no = None
        ch_disp = None
        if page.numbered:
            chapter_counter += 1
            ch_no = chapter_counter
            ch_disp = str(chapter_counter)
        elif (page.part or "").startswith("Appendix"):
            appendix_counter += 1
            ch_disp = chr(ord("A") + appendix_counter - 1)
        print(f"Converting {page.slug}…")
        conv = Converter(macros, page, ch_no, ch_disp)
        conv.prepare_bibliography()
        body = colour_tags(conv.convert_file(page.source))
        results[page.slug] = ConvertResult(
            html=body,
            title=conv.title or page.title,
            headings=conv.headings,
            figures=conv.figures,
            labels=conv.labels,
            label_meta=conv.label_meta,
            search_text=" ".join(conv.search_chunks)[:8000],
        )

    # Global label -> (slug, html_id, ref text, Cref text)
    label_pages: dict[str, tuple[str, str, str, str]] = {}
    for slug, res in results.items():
        for lab, hid in res.labels.items():
            meta = res.label_meta.get(lab, {})
            tail = lab.split(":")[-1]
            label_pages[lab] = (
                slug,
                hid,
                meta.get("ref", tail),
                meta.get("cref", tail),
            )

    all_figures: list[FigureRec] = []
    search_index = []

    for idx, page in enumerate(PAGES):
        prev = PAGES[idx - 1] if idx else None
        nxt = PAGES[idx + 1] if idx + 1 < len(PAGES) else None
        res = results[page.slug]
        body = rewrite_xrefs(res.html, label_pages, page.slug)
        body = insert_page_toc(body, res.headings, res.title)
        html = wrap_page(
            page.slug,
            res.title,
            body,
            prev=prev,
            nxt=nxt,
            headings=res.headings,
        )
        html = finish(html, page.slug, *page_kind(page))
        (HTML / f"{page.slug}.html").write_text(html, encoding="utf-8")
        all_figures.extend(res.figures)
        search_index.append(
            {
                "slug": page.slug,
                "title": res.title,
                "text": res.search_text[:4000],
                "headings": [
                    {"id": hid, "text": text}
                    for hid, text, level in res.headings
                    if 2 <= level <= 3
                ],
            }
        )

    (HTML / "gallery").mkdir(exist_ok=True)
    gal = wrap_page(
        "gallery",
        "Examples gallery",
        gallery_body(all_figures),
        prefix="../",
        wide=True,
        breadcrumbs='<a href="../index.html">Docs</a> › Examples gallery',
    )
    (HTML / "gallery" / "index.html").write_text(finish(gal, "gallery", "toc", None), encoding="utf-8")

    (HTML / "index.html").write_text(
        finish(wrap_page("index", "Overview", index_body(all_figures, results), wide=True), "index", "toc", None),
        encoding="utf-8",
    )

    cor = corrections_body()
    (HTML / "corrections.html").write_text(
        finish(wrap_page("corrections", "Corrections", cor), "corrections", "preface", None), encoding="utf-8"
    )
    search_index.append({"slug": "corrections", "title": "Corrections", "text": re.sub(r"<[^>]+>|\s+", " ", cor)[:4000], "headings": []})

    # search.js with embedded index
    import json

    (HTML / "search.js").write_text(
        "window.BOOK_INDEX = "
        + json.dumps(search_index)
        + """;
window.bookSearch = function(q) {
  q = (q || '').trim().toLowerCase();
  var box = document.getElementById('search-results');
  if (!q) { box.style.display = 'none'; box.innerHTML = ''; return; }
  var hits = [];
  for (var i = 0; i < BOOK_INDEX.length; i++) {
    var it = BOOK_INDEX[i];
    var heads = it.headings || [];
    for (var h = 0; h < heads.length; h++) {
      if ((heads[h].text || '').toLowerCase().indexOf(q) >= 0) {
        hits.push({href: it.slug + '.html#' + heads[h].id, title: heads[h].text});
      }
    }
    var hay = (it.title + ' ' + it.text).toLowerCase();
    if (hay.indexOf(q) >= 0) hits.push({href: it.slug + '.html', title: it.title});
  }
  if (!hits.length) { box.style.display = 'block'; box.innerHTML = '<a>No matches</a>'; return; }
  var prefix = location.pathname.indexOf('/gallery/') >= 0 ? '../' : '';
  function esc(s) {
    return String(s).replace(/[&<>"']/g, function(c) {
      return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];
    });
  }
  box.innerHTML = hits.slice(0, 16).map(function(it) {
    return '<a href="' + prefix + esc(it.href) + '">' + esc(it.title) + '</a>';
  }).join('');
  box.style.display = 'block';
};
""",
        encoding="utf-8",
    )

    pages = [HTML / f"{p.slug}.html" for p in PAGES] + [HTML / "index.html", HTML / "corrections.html", HTML / "gallery" / "index.html"]
    add_versions(pages)
    ids_of = {p.resolve(): set(re.findall(r'\bid="([^"]+)"', p.read_text(encoding="utf-8"))) for p in pages}
    problems = [f"{p.name}: {q}" for p in pages for q in html_semantic.check(p, ids_of)]
    print("\nLinks, ids and images:", "ok" if not problems else "")
    print(*problems, sep="\n")
    print("Names without a file in the repository:", *unlinked, sep="\n  ")
    print("Commands without a rule:", UNKNOWN)
    print(f"\nDone. Open {HTML / 'index.html'}")
    print(f"  {len(PAGES)} pages, {len(all_figures)} gallery figures")
    if "--site" in sys.argv:
        out = make_site(pages)
        print(f"  {out} ({sum(f.stat().st_size for f in out.rglob('*') if f.is_file() and '.git' not in f.parts) / 1e6:.0f} MB)")
    if "--zip" in sys.argv:
        out = make_zip(pages)
        print(f"  {out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    serve() if "--serve" in sys.argv else build()
