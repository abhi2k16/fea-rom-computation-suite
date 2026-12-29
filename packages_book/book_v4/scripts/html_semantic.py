"""Second step of build_html.py: structure, numbers and links of the HTML pages.

build_html.py turns LaTeX into plain pages. This module
  - marks them up after the HTMLBook convention (nested sections, figures, captions, notes, glossary),
  - takes the numbers of figures, tables, equations, listings and algorithms from the LaTeX .aux files,
    so they are the numbers printed in the PDF,
  - escapes < and > in formulas, which a browser would otherwise read as tags,
  - links script names and [Code: ...] references to the files on GitHub.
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
OUT = BOOK / "html"

REPO = "https://github.com/abhi2k16/fea-rom-computation-suite/blob/main/"
SCRIPT = re.compile(r"(?<![\w./*-])[\w./-]*\w\.py\b")
# where a script name is looked up, in this order
SCRIPT_ROOTS = ("fea_engine/", "rom_engine/", "packages_book/book_v4/")

MATH = re.compile(r"\\\((.*?)\\\)|\\\[(.*?)\\\]", re.S)
NUM = re.compile(r"(?:\d+|[A-E])(?:\.\d+)*(?=\)?$)")

TEX_WORDS = {
    "times": "×", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "lambda": "λ", "Delta": "Δ",
    "delta": "δ", "theta": "θ", "nu": "ν", "mu": "μ", "pi": "π", "omega": "ω", "circ": "°",
    "cdot": "·", "pm": "±", "approx": "≈", "infty": "∞", "alpha": "α", "beta": "β",
    "sigma": "σ", "varepsilon": "ε", "epsilon": "ε", "phi": "φ", "xi": "ξ", "to": "→",
}


def slug(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", label).strip("-")


ALGO_JOBS = {"Require:": "io", "Ensure:": "io",
             **dict.fromkeys(("for", "do", "end for", "while", "end while", "repeat", "until"), "loop"),
             **dict.fromkeys(("if", "then", "else", "end if"), "cond")}


def load_numbers(folder: Path) -> dict[str, str]:
    """label -> number printed in the PDF, from the .aux files of the last LaTeX run."""
    out: dict[str, str] = {}
    for aux in sorted(folder.glob("*.aux")):
        text = aux.read_text(encoding="utf-8", errors="replace")
        for lab, num in re.findall(r"\\newlabel\{([^}@]+)\}\{\{\{?([^{}]*)\}", text):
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


def convert(raw: str, kind: str, chap: str | None, numbers: dict[str, str], files: list[str], source: Source) -> tuple[str, dict]:
    """The finished page, and a short report. kind is the HTMLBook component of the page."""
    report: dict = {}
    raw, bad = escape_math(raw)
    soup = BeautifulSoup(raw, "html.parser")
    by_id = {slug(k): v for k, v in numbers.items()}
    content = soup.select_one("div.rst-content")
    stats = {"formulas": bad, "numbers": 0, "differ": []}

    def full_number(hid: str | None, old: str) -> str:
        if hid and hid in by_id:
            if chap and by_id[hid] != f"{chap}.{old}":
                stats["differ"].append(f"{hid}: counted {chap}.{old}, PDF {by_id[hid]}")
            return by_id[hid]
        return f"{chap}.{old}" if chap else old

    def renumber_caption(strong: Tag, hid: str | None) -> None:
        m = re.match(r"(\w+) (\d+)\.", strong.get_text())
        if m:
            strong.string = f"{m.group(1)} {full_number(hid, m.group(2))}."
            stats["numbers"] += 1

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
            stats["numbers"] += 1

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
                stats["numbers"] += 1

    # contents ---------------------------------------------------------------
    for nav in soup.select("nav.page-toc, nav.book-toc"):
        nav["data-type"] = "toc"
        for ul in nav.find_all("ul"):
            ul.name = "ol"

    # algorithms: a class for the job of each word, coloured in theme.css -------
    for word in content.select(".algo .kw"):
        word["class"] = ["kw", ALGO_JOBS.get(word.get_text(strip=True), "act")]
    for word in content.select(".algo strong"):
        word.name = "span"
        word["class"] = ["kw", "cond" if word.get_text(strip=True) in ("and", "or") else "act"]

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
    stats["scripts linked"], stats["not found"] = link_scripts(soup, content, files)
    stats["code linked"], stats["code not found"] = link_anchors(soup, content, source)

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
    soup.body["data-type"] = "book"
    stats.update(report)
    return str(soup), stats


def check(page: Path, ids_of: dict[Path, set[str]]) -> list[str]:
    """Duplicate ids, dead links and missing images of a finished page."""
    soup = BeautifulSoup(page.read_text(encoding="utf-8"), "html.parser")
    problems = []
    ids = [t["id"] for t in soup.find_all(id=True)]
    problems += [f"duplicate id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    for a in soup.find_all("a", href=True):
        if a["href"].startswith("#") and a["href"][1:] not in ids:
            problems.append(f"dead link {a['href']}")
        elif not re.match(r"#|https?:|mailto:", a["href"]):
            target, _, frag = a["href"].partition("#")
            path = (page.parent / target.partition("?")[0]).resolve()
            if not path.exists():
                problems.append(f"missing page {a['href']}")
            elif frag and frag not in ids_of.get(path, set()):
                problems.append(f"missing anchor {a['href']}")
    for img in soup.find_all("img"):
        if not (page.parent / img["src"].partition("?")[0]).resolve().exists():
            problems.append(f"missing image {img['src']}")
    return problems
