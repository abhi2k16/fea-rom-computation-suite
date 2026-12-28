"""Sample of the HTML book with HTMLBook-style semantic markup.

Reads a few pages already built in ``html/`` and writes restructured copies to
``html_sample/``. Nothing in ``html/`` is changed. Images, the theme and the
pages outside the sample are used from ``html/`` by relative link.

Numbers of figures, tables, equations, listings and algorithms come from the
LaTeX ``.aux`` files, so they are the numbers printed in the PDF.

Run from anywhere:  python scripts/htmlbook_sample.py
"""
from __future__ import annotations

import html as htmlmod
import ast
import re
import subprocess
import zlib
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

BOOK = Path(__file__).resolve().parents[1]
SRC = BOOK / "html"
OUT = BOOK / "html_sample"

# slug -> (HTMLBook component, chapter number or None)
SAMPLE = {
    "index": ("toc", None),
    "preface": ("preface", None),
    "ch03": ("chapter", "3"),
    "ch07": ("chapter", "6"),
    "appE": ("glossary", "E"),
}

REPO = "https://github.com/abhi2k16/fea-rom-computation-suite/blob/main/"
SCRIPT = re.compile(r"(?<![\w./*-])[\w./-]*\w\.py\b")
# where a script name is looked up, in this order
SCRIPT_ROOTS = ("fea_engine/", "rom_engine/", "packages_book/book_v3/")

MATH = re.compile(r"\\\((.*?)\\\)|\\\[(.*?)\\\]", re.S)
NUM = re.compile(r"(?:\d+|[A-E])(?:\.\d+)*(?=\)?$)")

CSS = """
/* Colours. Change them here only. */
:root {
  --c-section: #6cb6ff;      /* section heading: blue */
  --c-section-rule: #2c4a6b;
  --c-subsection: #ff5f5f;   /* sub-section heading: red italic */
  --c-head: #8cc4ff;         /* other headings: blue italic */
  --c-mark: #6fd08c;         /* key terms: green */
  --c-mark-soft: #9adbb0;    /* inline code */
  --c-anchor: #d9534f;       /* code references [Code: ...]: dark red, as dark as stays readable here */
  --c-box-panel: #17212e;
  --c-box-bar: #1f4468;
  --c-box-line: #4a7fb5;
  --c-caption: #4f8fe6;      /* caption: dark blue italic, as dark as stays readable here */
  --c-cite: #ff5f5f;         /* citation: red */
  --c-xref: #5aa9ff;         /* cross-reference: blue */
}
.rst-content h1 { border-bottom-color: var(--c-section); }
.rst-content h2 { color: var(--c-section); border-bottom-color: var(--c-section-rule); }
.rst-content h3 { color: var(--c-subsection); font-style: italic; }
a.xref { color: var(--c-xref); }
a.script { color: var(--c-xref); text-decoration: underline dotted; text-underline-offset: 0.2em; }
a.anchor { text-decoration: underline dotted; text-underline-offset: 0.2em; }
a.anchor:hover { color: #ff8d89; text-decoration: underline; }
a.script:hover { color: #a5d0ff; text-decoration: underline; }
.cites, a.cite, ol.references .bibnum { color: var(--c-cite); }
.cites, a.cite, ol.references .bibnum { font-weight: 400; }
a.xref:hover { color: #a5d0ff; }
a.cite:hover { color: #ff9c9c; }
.rst-content strong, .rst-content p > em, .rst-content li > em { color: var(--c-mark); }
.rst-content ol.references em { color: inherit; }
.rst-content code { color: var(--c-mark-soft); }
.anchor, .rst-content .anchor code { color: var(--c-anchor); }
.rst-content pre code { color: inherit; }
.tag-checked, .tag-known, .tag-you { color: var(--c-mark); }
table.docutils td.section, table.docutils th.section,
table.docutils tr:nth-child(even) td.section { background: var(--c-box-panel); color: var(--c-head); font-style: italic; }
.admonition.sidenote, .admonition.implnote, .admonition.limits, .admonition.codebox,
.admonition.algbox, .admonition.chopen, .admonition.studycard {
  background: var(--c-box-panel); border-color: var(--c-box-line);
}
.rst-content .run-in, .rst-content h4,
.rst-content .admonition .admonition-title { color: var(--c-head); font-style: italic; }
.rst-content .admonition.chopen .admonition-title, .rst-content .admonition.studycard .admonition-title {
  background: var(--c-box-bar); color: #e6f1ff;
}
.rst-content .admonition-title strong { color: inherit; }
.algo .kw { color: var(--c-mark); }
.listing-caption, .sphx-glr-thumbcontainer .caption { color: var(--c-caption); font-style: italic; }
.rst-content figcaption strong, .rst-content caption strong,
.rst-content .listing-caption strong { color: inherit; }

/* Additions to theme.css for the semantic elements. */
figure { margin: 1.4em 0; text-align: center; }
figure img { max-width: 100%; height: auto; border: 1px solid #3a3a3a; background: #fff; }
figcaption, table.docutils caption {
  font-size: 0.92em; color: var(--c-caption); font-style: italic; margin: 0.4em 0 1em; text-align: left;
}
table.docutils caption { caption-side: top; margin: 0; padding: 0 0 0.5em; }
[data-type="example"] { margin: 1.2em 0; }
[data-type="example"] .listing-caption { margin: 0 0 0.4em; }
[data-type="example"] pre { margin: 0; }
[data-type="example"] .highlight { padding: 0; }
[data-type="example"] .highlight pre { border: 0; }
[data-type="example"] .listing-output { margin-top: 0.4em; }
[data-type="equation"] { overflow-x: auto; overflow-y: hidden; }
nav[data-type="toc"] ol { list-style: none; padding-left: 0; margin: 0.1em 0 0.15em; }
nav[data-type="toc"] ol ol { padding-left: 1.35em; }
.book-toc li.toc-part > ol { font-weight: 400; margin-top: 0.2em; }
.run-in { margin-right: 0.35em; }
dl[data-type="glossary"] dt { margin-top: 1em; }
dl[data-type="glossary"] dfn { font-style: normal; font-weight: 700; color: var(--c-mark); }
dl[data-type="glossary"] dd { margin: 0.15em 0 0 1.2em; }
dl[data-type="glossary"] dd p { margin: 0; }
.sample-note { color: var(--muted); font-size: 0.85em; margin: 0 0 1em; }
:target { scroll-margin-top: 0.8em; }
"""

TEX_WORDS = {
    "times": "×", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "lambda": "λ", "Delta": "Δ",
    "delta": "δ", "theta": "θ", "nu": "ν", "mu": "μ", "pi": "π", "omega": "ω", "circ": "°",
    "cdot": "·", "pm": "±", "approx": "≈", "infty": "∞", "alpha": "α", "beta": "β",
    "sigma": "σ", "varepsilon": "ε", "epsilon": "ε", "phi": "φ", "xi": "ξ", "to": "→",
}


def slug(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", label).strip("-")


def load_numbers() -> dict[str, str]:
    """label -> number printed in the PDF."""
    out: dict[str, str] = {}
    for aux in sorted((BOOK / "chapters").glob("*.aux")):
        text = aux.read_text(encoding="utf-8", errors="replace")
        for lab, num in re.findall(r"\\newlabel\{([^}@]+)\}\{\{([^{}]*)\}", text):
            out[lab] = num
    return out


def repo_scripts() -> list[str]:
    """Python files on the pushed main branch, so a link never points to a file that is only local."""
    out = subprocess.run(["git", "ls-tree", "-r", "--name-only", "--full-tree", "origin/main"],
                         cwd=BOOK, capture_output=True, text=True, check=True).stdout
    return [f for f in out.splitlines() if f.endswith(".py")]


def find_script(name: str, files: list[str]) -> str | None:
    """Path in the repository of a script named in the text; None if absent or not unique."""
    if name in files:
        return name
    for root in SCRIPT_ROOTS:
        hits = [f for f in files if f.startswith(root) and f.endswith("/" + name)]
        if hits:
            return hits[0] if len(hits) == 1 else None
    return None


def link_scripts(soup, root: Tag, files: list[str]) -> tuple[int, list[str]]:
    """Link every script name outside listings and existing links to its file on GitHub."""
    done, missed = 0, []
    for text in root.find_all(string=SCRIPT):
        if text.find_parent(["a", "pre"]):
            continue
        parts, pos, hit = [], 0, False
        for m in SCRIPT.finditer(text):
            path = find_script(m.group(0), files)
            if path is None:
                missed.append(m.group(0))
                continue
            a = soup.new_tag("a", href=REPO + path, title="Open the script on GitHub: " + path)
            a["class"] = "script"
            a.string = m.group(0)
            parts += [NavigableString(text[pos:m.start()]), a]
            pos, hit = m.end(), True
            done += 1
        if not hit:
            continue
        parts.append(NavigableString(text[pos:]))
        for q in parts:
            text.insert_before(q)
        text.extract()
    return done, missed


class Source:
    """Where the names of the two packages are defined, read from the pushed main branch.

    Links carry the commit, so the line number stays right when the file changes later.
    """

    def __init__(self) -> None:
        self.commit = self._git("rev-parse", "origin/main").strip()
        self.modules: dict[str, str] = {}
        for path in repo_scripts():
            m = re.match(r"(?:fea|rom)_engine/src/(.+)\.py$", path)
            if m:
                self.modules[re.sub(r"/__init__$", "", m.group(1)).replace("/", ".")] = path
        self.trees: dict[str, ast.Module] = {}

    @staticmethod
    def _git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=BOOK, capture_output=True, check=True).stdout.decode("utf-8")

    def tree(self, module: str) -> ast.Module:
        if module not in self.trees:
            self.trees[module] = ast.parse(self._git("show", f"{self.commit}:{self.modules[module]}"))
        return self.trees[module]

    @staticmethod
    def _statements(body):
        """Statements of a module or class, including those under if and try."""
        for node in body:
            yield node
            if isinstance(node, (ast.If, ast.Try)):
                for part in ("body", "orelse", "finalbody"):
                    yield from Source._statements(getattr(node, part, []))
                for h in getattr(node, "handlers", []):
                    yield from Source._statements(h.body)

    def _find(self, module: str, names: list[str], seen: frozenset = frozenset()) -> tuple[str, int, int] | None:
        """(module, first line, last line) of names[0].names[1]... in a module, following re-exports."""
        if module not in self.modules or (module, names[0]) in seen:
            return None
        seen = seen | {(module, names[0])}
        body, found = self.tree(module).body, None
        for depth, name in enumerate(names):
            found = None
            for node in self._statements(body):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
                    found = node
                elif isinstance(node, (ast.Assign, ast.AnnAssign)) and found is None:
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                        found = node
            if found is None:
                break
            body = getattr(found, "body", [])
        if found is not None:
            return module, found.lineno, found.end_lineno
        if depth:
            return None
        package = module if self.modules[module].endswith("__init__.py") else module.rpartition(".")[0]
        for node in self._statements(self.tree(module).body):
            if not isinstance(node, ast.ImportFrom):
                continue
            base = package.split(".")
            base = base[:len(base) - node.level + 1] if node.level else []
            target = ".".join(base + ([node.module] if node.module else []))
            for alias in node.names:
                if alias.name == "*" or (alias.asname or alias.name) == names[0]:
                    real = names if alias.name == "*" else [alias.name, *names[1:]]
                    hit = self._find(target, real, seen)
                    if hit:
                        return hit
        return None

    def url(self, dotted: str) -> tuple[str, str] | None:
        """(address, "path, line n") of an importable name, or None."""
        base = f"{REPO.removesuffix('main/')}{self.commit}/"
        parts = dotted.split(".")
        for k in range(len(parts), 0, -1):
            module = ".".join(parts[:k])
            if module not in self.modules:
                continue
            if k == len(parts):
                return base + self.modules[module], self.modules[module]
            hit = self._find(module, parts[k:])
            if hit is None:
                return None
            path = self.modules[hit[0]]
            return f"{base}{path}#L{hit[1]}-L{hit[2]}", f"{path}, line {hit[1]}"
        return None


def link_anchors(soup, root: Tag, source: Source) -> tuple[int, list[str]]:
    """Link every [Code: importable.name] to the line where the name is defined."""
    done, missed = 0, []
    for span in root.select("span.anchor"):
        m = re.fullmatch(r"\[Code:\s*([\w.]+)\]", span.get_text().replace("\xa0", " "))
        hit = source.url(m.group(1)) if m and not span.find_parent("a") else None
        if hit is None:
            missed.append(span.get_text())
            continue
        span.name = "a"
        span["href"], span["title"] = hit[0], "Open the source on GitHub: " + hit[1]
        done += 1
    return done, missed


def escape_math(raw: str) -> tuple[str, int]:
    """Escape <, > and & inside formulas; count those a browser would misread."""
    bad = 0

    def repl(m: re.Match) -> str:
        nonlocal bad
        s = m.group(0)
        if re.search(r"<[A-Za-z/!?]", s):
            bad += 1
        return htmlmod.escape(htmlmod.unescape(s), quote=False)

    return MATH.sub(repl, raw), bad


def plain(text: str) -> str:
    """Readable text from a caption that holds TeX."""
    text = re.sub(r"\\(?:bm|boldsymbol|mathrm|mathbf|mathcal|text|operatorname)\b", "", text)
    text = re.sub(r"\\([A-Za-z]+)", lambda m: TEX_WORDS.get(m.group(1), ""), text)
    text = re.sub(r"\\.", " ", text.replace(r"\(", "").replace(r"\)", ""))
    text = re.sub(r"[{}^$]", "", text)
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def alt_text(caption: str) -> str:
    """First sentence of the caption, without its number."""
    text = re.sub(r"^Figure\s+[\w.]+\.\s*", "", plain(caption))
    return re.split(r"(?<=[.])\s+(?=[A-Z(])", text, maxsplit=1)[0]


def wrap_children(soup, nodes, parent):
    for n in nodes:
        parent.append(n.extract())


def nest_sections(soup, root: Tag, level: int = 2) -> None:
    """Turn a flat run of h2/h3 into nested sect1/sect2 sections."""
    name = f"h{level}"
    heads = [c for c in root.children if isinstance(c, Tag) and c.name == name]
    for h in heads:
        sec = soup.new_tag("section")
        title = h.get_text(strip=True)
        sec["data-type"] = "bibliography" if title == "References" else f"sect{level - 1}"
        if h.get("id"):
            sec["id"] = h["id"]
            del h["id"]
        following = []
        for sib in h.next_siblings:
            if isinstance(sib, Tag) and sib.name == name:
                break
            following.append(sib)
        h.insert_before(sec)
        sec.append(h.extract())
        wrap_children(soup, following, sec)
        if level < 3:
            nest_sections(soup, sec, level + 1)


def convert(name: str, numbers: dict[str, str], report: dict) -> str:
    kind, chap = SAMPLE[name]
    raw, bad = escape_math((SRC / f"{name}.html").read_text(encoding="utf-8"))
    soup = BeautifulSoup(raw, "html.parser")
    by_id = {slug(k): v for k, v in numbers.items()}
    content = soup.select_one("div.rst-content")
    stats = {"math": bad, "renumbered": 0}

    def full_number(hid: str | None, old: str) -> str:
        if hid and hid in by_id:
            return by_id[hid]
        return f"{chap}.{old}" if chap else old

    def renumber_caption(strong: Tag, hid: str | None) -> None:
        m = re.match(r"(\w+) (\d+)\.", strong.get_text())
        if m:
            strong.string = f"{m.group(1)} {full_number(hid, m.group(2))}."
            stats["renumbered"] += 1

    # cross-references -----------------------------------------------------
    for a in soup.select("a.xref"):
        a["data-type"] = "xref"
        num = numbers.get(a.get("data-label", ""))
        text = a.get_text().replace("\xa0", " ")
        if num and NUM.search(text):
            a.string = NUM.sub(num, text, count=1)
        # "Chapter 5": put the word inside the link, so all of it is coloured
        before = a.previous_sibling
        if isinstance(before, NavigableString) and a.find_parent("nav") is None:
            word = re.search(r"\b(Chapter|Section|Appendix|Figure|Table|Listing|Algorithm|[Ee]quation)[\s\xa0]$", before)
            if word:
                a.insert(0, word.group(0))
                before.replace_with(NavigableString(before[:word.start()]))
        for k in ("data-label", "data-cmd"):
            if a.has_attr(k):
                del a[k]

    # citations: colour the brackets with the numbers ------------------------
    for a in soup.select("a.cite"):
        before = a.previous_sibling
        if not isinstance(before, NavigableString) or not before.endswith("["):
            continue
        run, node = [], a
        while node is not None and not (isinstance(node, NavigableString) and "]" in node):
            run.append(node)
            node = node.next_sibling
        if node is None:
            continue
        inside, _, rest = str(node).partition("]")
        group = soup.new_tag("span")
        group["class"] = "cites"
        a.insert_before(group)
        before.replace_with(NavigableString(before[:-1]))
        group.append("[")
        wrap_children(soup, run, group)
        group.append(inside + "]")
        node.replace_with(NavigableString(rest))

    # equations ------------------------------------------------------------
    for eq in soup.select("div.math-block"):
        eq["data-type"] = "equation"
        num = by_id.get(eq.get("id", ""))
        tex = eq.get_text().strip()
        if num and tex.endswith(r"\]") and r"\begin{align}" not in tex and r"\begin{gather}" not in tex:
            eq.string = f"{tex[:-2]}\\tag{{{num}}}\\]"
            stats["renumbered"] += 1

    # run-in paragraph titles ------------------------------------------------
    for h in soup.select("div.rst-content h4"):
        p = h.find_next_sibling()
        strong = soup.new_tag("strong")
        strong["class"] = "run-in"
        if h.get("id"):
            strong["id"] = h["id"].rstrip(".")
        for c in list(h.contents):
            strong.append(c.extract())
        if p is not None and p.name == "p":
            p.insert(0, strong)
            strong.insert_after(" ")
            h.decompose()
        else:
            holder = soup.new_tag("p")
            h.replace_with(holder)
            holder.append(strong)

    # figures ----------------------------------------------------------------
    for d in soup.select("div.figure"):
        d.name = "figure"
        del d["class"]
        cap = d.select_one("p.figure-caption")
        if cap:
            cap.name = "figcaption"
            del cap["class"]
            if cap.strong:
                renumber_caption(cap.strong, d.get("id"))
            alt = alt_text(cap.get_text())
            for img in d.find_all("img"):
                img["alt"] = alt

    # tables -----------------------------------------------------------------
    for p in soup.select("p.table-caption"):
        if p.strong:
            renumber_caption(p.strong, p.get("id"))
        wrap = p.find_previous_sibling()
        table = wrap.find("table") if wrap is not None and "table-wrap" in (wrap.get("class") or []) else None
        if table is None:
            report.setdefault("loose table captions", []).append(p.get_text()[:60])
            continue
        cap = soup.new_tag("caption")
        for c in list(p.contents):
            cap.append(c.extract())
        table.insert(0, cap)
        if p.get("id"):
            table["id"] = p["id"]
        p.decompose()
    for th in soup.select("table thead th"):
        th["scope"] = "colgroup" if th.get("colspan") else "col"

    # listings ---------------------------------------------------------------
    for cap in soup.select("p.listing-caption"):
        code = cap.find_previous_sibling()
        if code is None or "highlight" not in (code.get("class") or []):
            report.setdefault("loose listing captions", []).append(cap.get_text()[:60])
            continue
        out = cap.find_next_sibling()
        box = soup.new_tag("div")
        box["data-type"] = "example"
        hid = code.get("id")
        if cap.strong:
            renumber_caption(cap.strong, slug(hid) if hid else None)
        if hid:
            box["id"] = slug(hid)
            del code["id"]
        code.insert_before(box)
        box.append(cap.extract())
        box.append(code.extract())
        if out is not None and "listing-output" in (out.get("class") or []):
            box.append(out.extract())
    for pre in soup.select("div.highlight pre"):
        pre["data-type"] = "programlisting"
        if "listing-output" not in pre.parent.get("class", []):
            pre["data-code-language"] = "python"

    # boxes ------------------------------------------------------------------
    kinds = {
        "sidenote": ("aside", "sidebar"), "chopen": ("aside", "sidebar"),
        "studycard": ("aside", "sidebar"), "limits": ("div", "warning"),
        "implnote": ("div", "note"), "codebox": ("div", "note"), "algbox": ("div", "example"),
    }
    for d in soup.select("div.admonition"):
        for cls in d["class"]:
            if cls in kinds:
                d.name, d["data-type"] = kinds[cls]
        if "algbox" in d["class"]:
            title = d.select_one("p.admonition-title")
            anchor = d.find("span", id=True)
            m = re.match(r"Algorithm (\d+)", title.get_text())
            if m:
                num = full_number(anchor["id"] if anchor else None, m.group(1))
                first = title.find(string=re.compile(r"^Algorithm \d+"))
                first.replace_with(NavigableString(re.sub(r"^Algorithm \d+", f"Algorithm {num}", first)))
                stats["renumbered"] += 1

    # contents ---------------------------------------------------------------
    for nav in soup.select("nav.page-toc, nav.book-toc"):
        nav["data-type"] = "toc"
        for ul in nav.find_all("ul"):
            ul.name = "ol"

    # glossary ---------------------------------------------------------------
    if kind == "glossary":
        ul = content.find("ul", recursive=False)
        ul.name = "dl"
        ul["data-type"] = "glossary"
        for li in ul.find_all("li", recursive=False):
            term = li.find("strong", recursive=False)
            dt, dfn, dd = soup.new_tag("dt"), soup.new_tag("dfn"), soup.new_tag("dd")
            dt["data-type"], dd["data-type"] = "glossterm", "glossdef"
            for c in list(term.contents):
                dfn.append(c.extract())
            term.decompose()
            dt.append(dfn)
            dfn["id"] = "gloss-" + slug(plain(dfn.get_text()).lower())
            for c in list(li.contents):
                dd.append(c.extract())
            li.insert_before(dt)
            li.insert_before(dd)
            li.decompose()

    # links to scripts ---------------------------------------------------------
    stats["scripts linked"], stats["not found"] = link_scripts(soup, content, report["files"])
    stats["code linked"], stats["code not found"] = link_anchors(soup, content, report["source"])

    # component wrapper and nested sections ------------------------------------
    crumbs = content.select_one("div.breadcrumbs")
    foot = content.select_one("div.prev-next")
    inner = []
    for sib in crumbs.next_siblings:
        if sib is foot:
            break
        inner.append(sib)
    comp = soup.new_tag("section")
    comp["data-type"] = "chapter" if kind == "toc" else kind
    crumbs.insert_after(comp)
    wrap_children(soup, inner, comp)
    h1 = comp.find("h1")
    if h1.get("id"):
        comp["id"] = h1["id"]
        del h1["id"]
    header = soup.new_tag("header")
    h1.insert_before(header)
    header.append(h1.extract())
    nest_sections(soup, comp)

    # page shell ---------------------------------------------------------------
    note = BeautifulSoup(
        f'<p class="sample-note">Sample page. <a href="../html/{name}.html">Compare with the current version</a></p>',
        "html.parser",
    )
    crumbs.insert_after(note)
    soup.body["data-type"] = "book"
    for sel in ("#q", "#search-results", 'label[for="q"]'):
        for t in soup.select(sel):
            t.decompose()
    for s in soup.find_all("script"):
        if s.get("src") == "search.js" or "bookSearch" in s.get_text():
            s.decompose()
    link = soup.find("link", rel="stylesheet")
    link["href"] = "../html/_static/theme.css"
    extra = soup.new_tag("link", rel="stylesheet", href=f"sample.css?v={zlib.crc32(CSS.encode()):08x}")
    soup.head.append(extra)
    for img in soup.find_all("img"):
        if img["src"].startswith("_images/"):
            img["src"] = "../html/" + img["src"]
    for a in soup.find_all("a", href=True):
        page = re.match(r"([\w/-]+)\.html", a["href"])
        if page and page.group(1) not in SAMPLE:
            a["href"] = "../html/" + a["href"]

    report[name] = stats
    return str(soup)


def check(name: str, text: str) -> list[str]:
    """Duplicate ids, dead in-sample links, missing images."""
    soup = BeautifulSoup(text, "html.parser")
    problems = []
    ids = [t["id"] for t in soup.find_all(id=True)]
    problems += [f"duplicate id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    for a in soup.find_all("a", href=True):
        if a["href"].startswith("#") and a["href"][1:] not in ids:
            problems.append(f"dead link {a['href']}")
        elif not re.match(r"#|https?:|mailto:", a["href"]):
            target, _, frag = a["href"].partition("#")
            path = (OUT / target).resolve()
            if not path.exists():
                problems.append(f"missing page {a['href']}")
            elif frag and f'id="{frag}"' not in path.read_text(encoding="utf-8"):
                problems.append(f"missing anchor {a['href']}")
    for img in soup.find_all("img"):
        if not (OUT / img["src"]).resolve().exists():
            problems.append(f"missing image {img['src']}")
    return problems


def main() -> None:
    numbers = load_numbers()
    OUT.mkdir(exist_ok=True)
    (OUT / "sample.css").write_text(CSS.lstrip(), encoding="utf-8")
    report: dict = {"files": repo_scripts(), "source": Source()}
    for name in SAMPLE:
        text = convert(name, numbers, report)
        (OUT / f"{name}.html").write_text(text, encoding="utf-8")
    for name in SAMPLE:
        text = (OUT / f"{name}.html").read_text(encoding="utf-8")
        print(name, report[name], check(name, text) or "ok")
    for k in ("loose table captions", "loose listing captions"):
        if k in report:
            print(k, report[k])
    total = {}
    for f in sorted(SRC.glob("*.html")):
        n = escape_math(f.read_text(encoding="utf-8"))[1]
        if n:
            total[f.stem] = n
    print("formulas a browser misreads in html/:", sum(total.values()), total)


if __name__ == "__main__":
    main()
