# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
build_user_guide_html.py -- render USER_GUIDE.md (or README.md / API_REFERENCE.md) as a styled, single-file HTML page.

    pip install markdown pygments
    python tools/build_user_guide_html.py                 # USER_GUIDE.md -> USER_GUIDE.html
    python tools/build_user_guide_html.py in.md out.html   # also README.md and API_REFERENCE.md

The markdown is the source of truth; edit it and rebuild. Every ``<a id="s-..."></a>`` (or ``mod-...`` / ``part...``) anchor that sits right
above a heading becomes an entry in the sidebar (level-1 headings flush left, deeper ones indented).
GitHub-style alert quotes (``> [!NOTE]``, TIP, WARNING, IMPORTANT) become coloured callout boxes.
A ``mermaid`` fence becomes a diagram on the page.
On the API reference page and the user guide, each script name outside a code listing opens that file on GitHub, as the book HTML does.
Other API names written as code open the definition in the source, including the nonlinear solvers.
The same page has a search box, module filters, and copy buttons on the examples and import paths.
The sidebar keeps its links to the sections of the page.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import html
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

HEAD_CSS = r''':root{--bg:#0b1220;--panel:#131c2e;--panel2:#1b2740;--line:#26344f;--tx:#e5edf7;--dim:#94a3b8;--cy:#22d3ee;--pu:#a78bfa;--pk:#e879f9;--gr:#34d399;--am:#fbbf24;--rd:#f87171;--bl:#60a5fa}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:15px/1.65 system-ui,-apple-system,Segoe UI,sans-serif}
#side{position:fixed;top:0;left:0;bottom:0;width:270px;overflow:auto;background:linear-gradient(180deg,#0f172a,#131c2e);border-right:1px solid var(--line);padding:14px 12px}
#side a{display:block;color:var(--tx);text-decoration:none;padding:3px 8px;border-radius:6px;font-size:13px;font-weight:600}#side a.sm{color:var(--dim);font-weight:400;padding-left:18px}#side a:hover{background:var(--panel2);color:var(--cy)}
#main{margin-left:270px;padding:26px 44px 90px;max-width:1180px}
h1{font-size:30px;background:linear-gradient(90deg,var(--cy),var(--pu),var(--pk));-webkit-background-clip:text;background-clip:text;color:transparent;margin-top:46px}
h2{border-left:5px solid var(--cy);padding-left:10px;margin-top:38px}h3{border-left:4px solid var(--pu);padding-left:10px;margin-top:28px}h4{color:var(--pk)}
a{color:var(--cy)}a.script{text-decoration:underline dotted;text-underline-offset:.2em}a.script:hover{text-decoration:underline}
code{background:#0f1a30;border:1px solid var(--line);border-radius:5px;padding:1px 5px;font-size:.88em;color:#bde9ff}
pre{background:#0f1a30;border:1px solid var(--line);border-left:4px solid var(--cy);border-radius:10px;padding:12px 14px;overflow:auto}pre code{background:none;border:0;padding:0;color:inherit}
.hl{background:#0f1a30;border-radius:10px;margin:10px 0}.hl pre{border:1px solid var(--line);border-left:4px solid var(--cy);margin:0}
'''
TAIL_CSS = r'''table{border-collapse:collapse;width:100%;margin:12px 0;background:var(--panel);border-radius:10px;overflow:hidden;display:block;overflow-x:auto}th{background:linear-gradient(90deg,#1b2740,#25345a);text-align:left}
th,td{border-bottom:1px solid var(--line);padding:7px 10px;vertical-align:top}tr:hover td{background:#17223a}
details{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:6px 14px;margin:8px 0 18px}summary{cursor:pointer;color:var(--cy)}
blockquote{border-left:4px solid var(--pu);margin:12px 0;padding:4px 14px;background:var(--panel);border-radius:0 8px 8px 0;color:var(--dim)}
.callout{border-radius:10px;padding:8px 14px;margin:14px 0;border:1px solid;border-left-width:5px}.callout p{margin:4px 0}.callout .ct{font-weight:700;text-transform:uppercase;font-size:12px;letter-spacing:.06em}
.callout.note{background:#10243a;border-color:var(--bl)}.callout.note .ct{color:var(--bl)}.callout.tip{background:#0f2a22;border-color:var(--gr)}.callout.tip .ct{color:var(--gr)}
.callout.warning{background:#2e2410;border-color:var(--am)}.callout.warning .ct{color:var(--am)}.callout.important{background:#2a1530;border-color:var(--pk)}.callout.important .ct{color:var(--pk)}
div.sg{margin:14px 6px 4px;font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--pk)}
pre.mermaid{background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--cy);border-radius:10px;padding:12px 14px;overflow:auto;text-align:center}
pre.mermaid svg{max-width:100%;height:auto}
.flow{display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:8px;margin:12px 0 6px;padding:14px;background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--cy);border-radius:10px}
.flow-step{background:#1b2740;border:1px solid var(--line);border-radius:8px;padding:8px 10px;text-align:center;font-size:13px;line-height:1.35;min-width:108px}
.flow-step.fea{background:#2563eb;border-color:#1e40af;color:#fff}
.flow-step.rom{background:#7c3aed;border-color:#5b21b6;color:#fff}
.flow-step.fast{background:#16a34a;border-color:#166534;color:#fff}
.flow-step.torch{background:#ee4c2c;border-color:#b91c1c;color:#fff}
.flow-arrow{color:var(--dim);font-size:18px}
.flow-note{flex-basis:100%;text-align:center;color:var(--dim);font-size:13px;margin:2px 0 0}
div[align=center]{text-align:center;padding:10px 0}div[align=center] h1{margin-top:6px;font-size:38px}img{max-width:100%}hr{border:0;border-top:1px solid var(--line);margin:26px 0}
#api-tools{position:sticky;top:0;z-index:5;background:var(--bg);border:1px solid var(--line);border-radius:12px;padding:12px 14px;margin:18px 0 8px}
#api-tools label{display:block;color:var(--dim);font-size:13px;margin-bottom:6px}
#api-q{width:100%;background:var(--panel);color:var(--tx);border:1px solid var(--line);border-radius:8px;padding:8px 10px;font:inherit}
#api-pills{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
#api-pills button,.copy{background:var(--panel2);color:var(--tx);border:1px solid var(--line);border-radius:999px;padding:4px 10px;font:inherit;font-size:13px;cursor:pointer}
#api-pills button[aria-pressed="true"]{border-color:var(--cy);color:var(--cy)}
#api-count{margin:8px 0 0;color:var(--dim);font-size:13px}
.copywrap{position:relative}.copywrap .copy{position:absolute;top:8px;right:8px;border-radius:8px}
p.imp .copy{margin-left:8px;border-radius:8px}
.is-hidden{display:none !important}
h1,h2,h3,h4,[id]{scroll-margin-top:168px}
@media(max-width:900px){#side{display:none}#main{margin-left:0;padding:16px}}
'''

CENTER_OPEN, CENTER_CLOSE = "@@CENTER_OPEN@@", "@@CENTER_CLOSE@@"
ALERT = re.compile(r"^>\s*\[!(NOTE|TIP|WARNING|IMPORTANT|CAUTION)\]\s*$", re.I)
MERMAID = re.compile(r"^```mermaid[ \t]*\n(.*?)^```[ \t]*$", re.M | re.S)
MERMAID_JS = (
    '<script type="module">'
    'import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";'
    'mermaid.initialize({startOnLoad:true,theme:"dark",securityLevel:"strict"});'
    "</script>"
)
API_FLOW = (
    '<div class="flow" role="img" aria-label="Material, Mesh and Element enter FESystem in fea_engine. '
    'Stiffness, mass and force go to full-order snapshots, then to PodBasis and the reduced models in rom_engine, '
    'then to fast online solves. PyTorch is optional.">'
    '<div class="flow-step">Material<br>Mesh<br>Element</div>'
    '<div class="flow-arrow">→</div>'
    '<div class="flow-step fea">FESystem<br>fea_engine</div>'
    '<div class="flow-arrow">K, M, F<br>→</div>'
    '<div class="flow-step">Snapshots<br>full-order solves</div>'
    '<div class="flow-arrow">→</div>'
    '<div class="flow-step rom">PodBasis<br>rom_engine</div>'
    '<div class="flow-arrow">→</div>'
    '<div class="flow-step rom">GalerkinROM<br>AffineDecomposition<br>FrequencyROM</div>'
    '<div class="flow-arrow">→</div>'
    '<div class="flow-step fast">Fast online solves<br>sweeps, optimisation, UQ</div>'
    '<p class="flow-note">PyTorch (CPU / GPU / autograd) is optional for FESystem and for the reduced models.</p>'
    "</div>"
)
REPO = "https://github.com/abhi2k16/fea-rom-computation-suite/blob/main/"
SCRIPT = re.compile(r"(?<![\w./*-])[\w./-]*\w\.py\b")
SCRIPT_ROOTS = ("fea_engine/", "rom_engine/", "packages_book/book_v4/")
# The flat geometry.py module was split; the dimension-driven front end now lives here.
SCRIPT_ALIASES = {"geometry.py": "fea_engine/src/fea_engine/geometry/shapes.py"}
SOLVER_FILE = "fea_engine/src/fea_engine/nonlinear_solver.py"
SOLVERS = (
    "solve_nonlinear_displacement_control",
    "solve_nonlinear_arc_length",
    "solve_nonlinear_transient",
    "solve_nonlinear_static",
)
SOLVER = re.compile(r"(?<![\w.])(?:" + "|".join(SOLVERS) + r")\b")
LINKED = re.compile(SCRIPT.pattern + "|" + SOLVER.pattern)


def _repo_scripts(root):
    """Python files on the pushed main branch, so a link never points to a file that is only local."""
    out = subprocess.run(["git", "ls-tree", "-r", "--name-only", "--full-tree", "origin/main"],
                         cwd=root, capture_output=True, text=True, check=True).stdout
    return [f for f in out.splitlines() if f.endswith(".py")]


def _find_script(name, files):
    """Path in the repository of a script named in the text; None if absent or not unique."""
    if name in files:
        return name
    for prefix in SCRIPT_ROOTS:
        hits = [f for f in files if f.startswith(prefix) and f.endswith("/" + name)]
        if hits:
            return hits[0] if len(hits) == 1 else None
    alias = SCRIPT_ALIASES.get(name)
    if alias in files:
        return alias
    return None


def _script_anchor(name, path):
    return (f'<a class="script" href="{REPO}{path}" title="Open the script on GitHub: {path}">'
            f"{html.escape(name, quote=False)}</a>")


def _solver_sources(root):
    """GitHub line links for the four nonlinear solvers, pinned to origin/main."""
    import ast
    commit = subprocess.run(["git", "rev-parse", "origin/main"], cwd=root,
                            capture_output=True, text=True, check=True).stdout.strip()
    source = subprocess.run(["git", "show", f"{commit}:{SOLVER_FILE}"], cwd=root,
                            capture_output=True, text=True, check=True).stdout
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in SOLVERS:
            found[node.name] = (
                f"https://github.com/abhi2k16/fea-rom-computation-suite/blob/{commit}/{SOLVER_FILE}"
                f"#L{node.lineno}-L{node.end_lineno}",
                f"{SOLVER_FILE}, line {node.lineno}",
            )
    missing = [name for name in SOLVERS if name not in found]
    if missing:
        raise SystemExit("solver definition not on origin/main: " + ", ".join(missing))
    return found


def _solver_anchor(name, sources):
    href, where = sources[name]
    return (f'<a class="script" href="{href}" title="Open the source on GitHub: {where}">'
            f"{name}</a>")


class _LinkScripts(HTMLParser):
    """Link script names in the API reference, and point the contents list at the same files."""

    def __init__(self, files, solvers):
        super().__init__(convert_charrefs=False)
        self.files = files
        self.solvers = solvers
        self.out = []
        self.skip = 0          # inside a code listing
        self.in_side = 0
        self.in_a = 0
        self.mod_link = None   # contents link whose label is a script name
        self.done = 0

    def handle_starttag(self, tag, attrs):
        raw = self.get_starttag_text()
        if tag == "nav" and dict(attrs).get("id") == "side":
            self.in_side += 1
        if tag == "pre":
            self.skip += 1
        href = dict(attrs).get("href", "")
        if tag == "a" and not self.in_side and href.startswith("#mod-"):
            self.mod_link = {"raw": raw, "text": "", "inner": []}
            return
        if tag == "a":
            self.in_a += 1
        if self.mod_link is not None:
            self.mod_link["inner"].append(raw)
            return
        self.out.append(raw)

    def handle_endtag(self, tag):
        if self.mod_link is not None and tag != "a":
            self.mod_link["inner"].append(f"</{tag}>")
            return
        if tag == "a" and self.mod_link is not None:
            label = self.mod_link["text"]
            path = _find_script(label, self.files) if SCRIPT.fullmatch(label) else None
            if path:
                self.out.append("<code>" + _script_anchor(label, path) + "</code>")
                self.done += 1
            else:
                self.out.append(self.mod_link["raw"] + "".join(self.mod_link["inner"]) + "</a>")
            self.mod_link = None
            return
        self.out.append(f"</{tag}>")
        if tag == "pre" and self.skip:
            self.skip -= 1
        if tag == "a" and self.in_a:
            self.in_a -= 1
        if tag == "nav" and self.in_side:
            self.in_side -= 1

    def handle_startendtag(self, tag, attrs):
        raw = self.get_starttag_text()
        if self.mod_link is not None:
            self.mod_link["inner"].append(raw)
        else:
            self.out.append(raw)

    def handle_data(self, data):
        if self.mod_link is not None:
            self.mod_link["text"] += data
            self.mod_link["inner"].append(data)
            return
        pattern = LINKED if self.solvers else SCRIPT
        if self.skip or self.in_side or self.in_a or not pattern.search(data):
            self.out.append(data)
            return
        parts, pos = [], 0
        for m in pattern.finditer(data):
            name = m.group(0)
            if name in self.solvers:
                anchor = _solver_anchor(name, self.solvers)
            else:
                path = _find_script(name, self.files)
                if path is None:
                    continue
                anchor = _script_anchor(name, path)
            parts.append(html.escape(data[pos:m.start()], quote=False))
            parts.append(anchor)
            pos = m.end()
            self.done += 1
        if pos == 0:
            self.out.append(data)
            return
        parts.append(html.escape(data[pos:], quote=False))
        self.out.append("".join(parts))

    def handle_entityref(self, name):
        token = f"&{name};"
        if self.mod_link is not None:
            self.mod_link["text"] += token
            self.mod_link["inner"].append(token)
        else:
            self.out.append(token)

    def handle_charref(self, name):
        token = f"&#{name};"
        if self.mod_link is not None:
            self.mod_link["text"] += token
            self.mod_link["inner"].append(token)
        else:
            self.out.append(token)

    def handle_comment(self, data):
        self.out.append(f"<!--{data}-->")

    def handle_decl(self, decl):
        self.out.append(f"<!{decl}>")


def _link_scripts(page, root, solvers=None):
    """Link script names to GitHub. Solver definitions are linked only when sources are given."""
    linker = _LinkScripts(_repo_scripts(root), solvers or {})
    linker.feed(page)
    linker.close()
    return "".join(linker.out), linker.done


def _link_api_scripts(page, root):
    return _link_scripts(page, root, _solver_sources(root))


class _ApiSource:
    """Definitions of the two packages on origin/main, with the commit kept in each link."""

    def __init__(self, root, files):
        import ast
        self.ast = ast
        self.commit = subprocess.run(["git", "rev-parse", "origin/main"], cwd=root,
                                     capture_output=True, text=True, check=True).stdout.strip()
        self.root = root
        self.modules = {}
        for path in files:
            m = re.match(r"(?:fea|rom)_engine/src/(.+)\.py$", path)
            if m:
                self.modules[re.sub(r"/__init__$", "", m.group(1)).replace("/", ".")] = path
        self.trees = {}
        self.defined = {}
        self.classes = {}
        self.methods = {}
        self.bases = {}
        for module in self.modules:
            self._index(module)

    def _git_show(self, path):
        return subprocess.run(["git", "show", f"{self.commit}:{path}"], cwd=self.root,
                              capture_output=True, text=True, check=True).stdout

    def tree(self, module):
        if module not in self.trees:
            self.trees[module] = self.ast.parse(self._git_show(self.modules[module]))
        return self.trees[module]

    @staticmethod
    def _statements(body):
        for node in body:
            yield node
            if isinstance(node, (__import__("ast").If, __import__("ast").Try)):
                ast = __import__("ast")
                for part in ("body", "orelse", "finalbody"):
                    yield from _ApiSource._statements(getattr(node, part, []))
                for handler in getattr(node, "handlers", []):
                    yield from _ApiSource._statements(handler.body)

    def _index(self, module):
        ast = self.ast
        for node in self._statements(self.tree(module).body):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.defined.setdefault(node.name, []).append((module, node.lineno, node.end_lineno))
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        self.defined.setdefault(target.id, []).append((module, node.lineno, node.end_lineno))
            if isinstance(node, ast.ClassDef):
                self.classes.setdefault(node.name, []).append(module)
                self.bases[(module, node.name)] = [b.id for b in node.bases if isinstance(b, ast.Name)]
                for child in self._statements(node.body):
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        self.methods.setdefault((node.name, child.name), []).append(
                            (module, child.lineno, child.end_lineno))
                    elif isinstance(child, (ast.Assign, ast.AnnAssign)):
                        targets = child.targets if isinstance(child, ast.Assign) else [child.target]
                        for target in targets:
                            if isinstance(target, ast.Name):
                                self.methods.setdefault((node.name, target.id), []).append(
                                    (module, child.lineno, child.end_lineno))

    def _url(self, module, lineno=None, end=None):
        path = self.modules[module]
        href = f"https://github.com/abhi2k16/fea-rom-computation-suite/blob/{self.commit}/{path}"
        if lineno:
            href += f"#L{lineno}-L{end}"
            return href, f"{path}, line {lineno}"
        return href, path

    def _one(self, hits, module=None):
        if not hits:
            return None
        if module:
            local = [h for h in hits if h[0] == module]
            if len(local) == 1:
                return local[0]
        uniq = list(dict.fromkeys(hits))
        return uniq[0] if len(uniq) == 1 else None

    def _method(self, cls, meth, module=None, seen=None):
        seen = seen or set()
        if (cls, module) in seen:
            return None
        seen.add((cls, module))
        hit = self._one(self.methods.get((cls, meth), []), module)
        if hit:
            return hit
        owners = [module] if module and module in self.classes.get(cls, []) else self.classes.get(cls, [])
        if module and not owners:
            owners = self.classes.get(cls, [])
        found = []
        for owner in owners or [None]:
            for base in self.bases.get((owner, cls), []):
                base_hit = self._method(base, meth, owner, seen)
                if base_hit:
                    found.append(base_hit)
        return found[0] if len(found) == 1 else None

    def _reexport(self, module, name, seen=None):
        """Definition of name in module, following a re-export."""
        ast = self.ast
        seen = seen or set()
        if module not in self.modules or (module, name) in seen:
            return None
        seen.add((module, name))
        local = [h for h in self.defined.get(name, []) if h[0] == module]
        if len(local) == 1:
            return local[0]
        package = module if self.modules[module].endswith("__init__.py") else module.rpartition(".")[0]
        for node in self._statements(self.tree(module).body):
            if not isinstance(node, ast.ImportFrom):
                continue
            base = package.split(".") if package else []
            base = base[:len(base) - node.level + 1] if node.level else []
            target = ".".join(base + ([node.module] if node.module else []))
            for alias in node.names:
                if alias.name == "*" or (alias.asname or alias.name) == name:
                    real = name if alias.name == "*" else alias.name
                    hit = self._reexport(target, real, seen)
                    if hit:
                        return hit
        return None

    def locate(self, name, module=None, cls=None, row_classes=(), row_modules=()):
        """(href, where) for an API name, or None if the definition is missing or not unique."""
        if name in self.modules:
            return self._url(name)
        if name.startswith(".") and name[1:] in self.modules_by_tail():
            tails = self.modules_by_tail()[name[1:]]
            packages = [m.split(".")[0] for m in row_modules if m]
            hits = [t for t in tails if not packages or t.split(".")[0] in packages]
            if len(hits) == 1:
                return self._url(hits[0])
        if name.startswith("."):
            meth = name[1:]
            owners = [cls] if cls else []
            owners += [c for c in row_classes if c not in owners]
            hits = []
            for owner in owners:
                hit = self._method(owner, meth, module)
                if hit:
                    hits.append(hit)
            hit = hits[0] if len({(h[0], h[1]) for h in hits}) == 1 else None
            if hit is None:
                tails = self.modules_by_tail().get(meth, [])
                packages = [m.split(".")[0] for m in list(row_modules) + ([module] if module else []) if m]
                mods = [t for t in tails if not packages or t.split(".")[0] in packages]
                if len(mods) == 1:
                    return self._url(mods[0])
            if hit is None and not owners:
                hit = self._one(self.methods_named(meth))
            return self._url(*hit) if hit else None
        if "." in name:
            owner, meth = name.split(".", 1)
            if "." not in meth and owner in self.classes:
                hit = self._method(owner, meth, module)
                return self._url(*hit) if hit else None
            if owner in self.modules and meth in self.classes or owner in self.modules:
                hit = self._reexport(owner, meth.split(".")[0])
                if hit and "." not in meth:
                    return self._url(*hit)
            return None
        if module:
            hit = self._reexport(module, name)
            if hit:
                return self._url(*hit)
            if cls:
                hit = self._method(cls, name, module)
                if hit:
                    return self._url(*hit)
        row_hits = []
        for owner in row_classes:
            hit = self._method(owner, name, None)
            if hit:
                row_hits.append(hit)
        if len(row_hits) == 1:
            return self._url(*row_hits[0])
        if row_modules:
            module_hits = []
            for meth, locs in ((meth, locs) for (cls, meth), locs in self.methods.items() if meth == name):
                module_hits.extend(loc for loc in locs if loc[0] in row_modules)
            hit = self._one(module_hits)
            if hit:
                return self._url(*hit)
        hit = self._one(self.defined.get(name, []), module)
        # A short bare word is often a parameter or a matrix, not the API being named.
        if hit and (name in self.classes or "_" in name or (len(name) > 1 and name[:1].isupper())):
            return self._url(*hit)
        return None

    def modules_by_tail(self):
        if not hasattr(self, "_tails"):
            self._tails = {}
            for module in self.modules:
                self._tails.setdefault(module.rsplit(".", 1)[-1], []).append(module)
        return self._tails

    def methods_named(self, meth):
        if not hasattr(self, "_by_meth"):
            self._by_meth = {}
            for (_cls, name), hits in self.methods.items():
                self._by_meth.setdefault(name, []).extend(hits)
        return self._by_meth.get(meth, [])


REF = re.compile(r"^(class\s+)?(\.?[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)")
CODE_SPAN = re.compile(r"<code>(.*?)</code>", re.S)


def _api_anchor(label, hit):
    href, where = hit
    return (f'<a class="script" href="{href}" title="Open the source on GitHub: {where}">'
            f"{html.escape(label, quote=False)}</a>")


def _link_code_text(text, source, module, cls, row_classes, row_modules):
    if "<a " in text:
        return None
    plain = html.unescape(text)
    m = REF.match(plain)
    if not m:
        return None
    label = m.group(2)
    if label in ("fea_engine", "rom_engine") or label.endswith(".py"):
        return None
    hit = source.locate(label, module, cls, row_classes, row_modules)
    if hit is None:
        return None
    start = m.start(2)
    return html.escape(plain[:start], quote=False) + _api_anchor(label, hit) + html.escape(plain[m.end(2):], quote=False)


class _LinkApiNames(HTMLParser):
    """Link API names written as code to their definition on GitHub."""

    def __init__(self, source):
        super().__init__(convert_charrefs=False)
        self.source = source
        self.out = []
        self.skip = 0
        self.in_side = 0
        self.module = None
        self.cls = None
        self.expect_import = False
        self.row = None
        self.done = 0

    def _emit(self, text):
        if self.row is not None:
            self.row.append(text)
        else:
            self.out.append(text)

    def handle_starttag(self, tag, attrs):
        raw = self.get_starttag_text()
        if tag == "nav" and dict(attrs).get("id") == "side":
            self.in_side += 1
        if tag == "pre":
            self.skip += 1
        if tag == "tr" and self.row is None and not self.skip and not self.in_side:
            self.row = [raw]
            return
        self._emit(raw)

    def handle_endtag(self, tag):
        if tag == "tr" and self.row is not None:
            self.row.append("</tr>")
            self.out.append(self._link_row("".join(self.row)))
            self.row = None
        else:
            self._emit(f"</{tag}>")
        if tag == "pre" and self.skip:
            self.skip -= 1
        if tag == "nav" and self.in_side:
            self.in_side -= 1

    def handle_startendtag(self, tag, attrs):
        self._emit(self.get_starttag_text())

    def handle_data(self, data):
        if self.skip or self.in_side or self.row is not None:
            self._emit(data)
            return
        if data.strip() == "Import:":
            self.expect_import = True
        self._emit(data)

    def handle_entityref(self, name):
        self._emit(f"&{name};")

    def handle_charref(self, name):
        self._emit(f"&#{name};")

    def handle_comment(self, data):
        self._emit(f"<!--{data}-->")

    def handle_decl(self, decl):
        self._emit(f"<!{decl}>")

    def _link_row(self, row):
        texts = [html.unescape(re.sub(r"<[^>]+>", "", inner)) for inner in CODE_SPAN.findall(row)]
        row_modules, row_classes = [], []
        for text in texts:
            plain = text.strip()
            if plain in self.source.modules or plain.startswith(("fea_engine.", "rom_engine.")):
                row_modules.append(plain)
            m = REF.match(plain)
            if m:
                owner = m.group(2).lstrip(".").split(".")[0]
                if owner in self.source.classes:
                    row_classes.append(owner)
            if plain.startswith(".") and row_modules:
                tail = plain[1:]
                guess = row_modules[0].split(".")[0] + "." + tail
                if guess in self.source.modules:
                    row_modules.append(guess)

        def repl(match):
            linked = _link_code_text(match.group(1), self.source, None, None, row_classes, row_modules)
            if linked is None:
                return match.group(0)
            self.done += 1
            return "<code>" + linked + "</code>"

        return CODE_SPAN.sub(repl, row)

    def close(self):
        super().close()
        # Code spans outside tables are linked in a second walk, so module and class context can be tracked in order.
        self.out = [self._link_flow("".join(self.out))]

    def _link_flow(self, page):
        chunks = re.split(r"(<pre[\s\S]*?</pre>|<table[\s\S]*?</table>)", page)
        return "".join(chunk if chunk.startswith(("<pre", "<table")) else self._link_flow_chunk(chunk)
                       for chunk in chunks)

    def _link_flow_chunk(self, page):
        parts = []
        pos = 0
        module, cls = self.module, self.cls
        expect_import = False
        for m in CODE_SPAN.finditer(page):
            before = page[pos:m.start()]
            parts.append(before)
            if re.search(r"Import:\s*$", re.sub(r"<[^>]+>", "", before)[-20:]):
                expect_import = True
            if "<a id=\"mod-" in before:
                cls = None
            inner = m.group(1)
            plain = html.unescape(re.sub(r"<[^>]+>", "", inner)).strip()
            if expect_import and plain in self.source.modules:
                module, cls, expect_import = plain, None, False
                parts.append(m.group(0) if "<a " in inner else self._wrap(inner, module, cls))
            else:
                expect_import = False
                ref = REF.match(plain)
                if plain.startswith("class "):
                    cm = re.match(r"class ([A-Za-z_]\w*)", plain)
                    if cm:
                        cls = cm.group(1)
                elif ref:
                    lead = ref.group(2)
                    owner = lead.split(".")[0]
                    if owner in self.source.classes and (plain.startswith(owner + "(") or plain.startswith(owner + ".")):
                        cls = owner
                parts.append(m.group(0) if "<a " in inner else self._wrap(inner, module, cls))
            pos = m.end()
        parts.append(page[pos:])
        self.module, self.cls = module, cls
        return "".join(parts)

    def _wrap(self, inner, module, cls):
        linked = _link_code_text(inner, self.source, module, cls, (), ())
        if linked is None:
            return "<code>" + inner + "</code>"
        self.done += 1
        return "<code>" + linked + "</code>"


def _link_api_names(page, root, files):
    linker = _LinkApiNames(_ApiSource(root, files))
    linker.feed(page)
    linker.close()
    return "".join(linker.out), linker.done


def _plain(text):
    """Heading text without markdown markup, for the sidebar."""
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\*\*([^*]*)\*\*", r"\1", text)
    return html.escape(text.strip(), quote=False)


def _nav(lines):
    items = []
    for i, line in enumerate(lines):
        m = re.fullmatch(r'<a id="((?:s-|mod-|part|grp-)[^"]+)"></a>', line.strip())
        if not m:
            continue
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        h = re.match(r"^(#{1,6}) (.*)$", lines[j]) if j < len(lines) else None
        if h:
            items.append((m.group(1), len(h.group(1)), _plain(h.group(2))))
    return "".join(f'<a class="{"" if lvl == 1 else "sm"}" href="#{a}">{t}</a>' for a, lvl, t in items)


def _mermaid_blocks(text):
    """Pull mermaid fences out before Markdown turns them into ordinary code listings."""
    boxes = {}

    def repl(match):
        key = f"@@MERMAID{len(boxes)}@@"
        boxes[key] = '<pre class="mermaid">' + html.escape(match.group(1).rstrip("\n"), quote=False) + "</pre>"
        return f"\n{key}\n"

    return MERMAID.sub(repl, text), boxes


def _callouts(lines, md):
    """Replace ``> [!KIND]`` quote blocks by placeholders; return the new lines and {placeholder: html}."""
    out, boxes, i = [], {}, 0
    while i < len(lines):
        m = ALERT.match(lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        kind = m.group(1).lower()
        i += 1
        body = []
        while i < len(lines) and lines[i].startswith(">"):
            body.append(re.sub(r"^>\s?", "", lines[i]))
            i += 1
        inner = md.convert("\n".join(body))
        md.reset()
        key = f"@@CALLOUT{len(boxes)}@@"
        boxes[key] = f'<div class="callout {kind}"><div class="ct">{kind.title()}</div>{inner}</div>'
        out += ["", key, ""]
    return out, boxes


API_TOOLS = '''<div id="api-tools">
<label for="api-q">Search modules, names and the task table</label>
<input id="api-q" type="search" placeholder="FESystem, PodBasis, contact, ..." autocomplete="off">
<div id="api-pills" role="group" aria-label="Filter modules">
<button type="button" data-filter="all" aria-pressed="true">All</button>
<button type="button" data-filter="top" aria-pressed="false">Top-level</button>
<button type="button" data-filter="torch" aria-pressed="false">PyTorch</button>
<button type="button" data-filter="nonlinear" aria-pressed="false">Nonlinear</button>
<button type="button" data-filter="contact" aria-pressed="false">Contact</button>
<button type="button" data-filter="phase" aria-pressed="false">Phase field</button>
</div>
<p id="api-count" aria-live="polite"></p>
</div>'''

API_JS = r'''<script>
(function () {
  const q = document.getElementById("api-q");
  const pills = document.getElementById("api-pills");
  const count = document.getElementById("api-count");
  if (!q || !pills) return;
  let filter = "all";
  const mods = Array.from(document.querySelectorAll(".mod"));
  const part1 = document.getElementById("part1");
  const part2 = document.getElementById("part2");
  function textOf(el) { return (el.textContent || "").toLowerCase(); }
  function inPart1(el) {
    if (!part1 || !part2) return false;
    return (part1.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING) &&
           (el.compareDocumentPosition(part2) & Node.DOCUMENT_POSITION_FOLLOWING);
  }
  function apply() {
    const query = q.value.trim().toLowerCase();
    let shown = 0;
    mods.forEach(function (mod) {
      const flags = (mod.getAttribute("data-flags") || "").split(" ");
      const okFilter = filter === "all" || flags.indexOf(filter) !== -1;
      const okQuery = !query || textOf(mod).indexOf(query) !== -1;
      const show = okFilter && okQuery;
      mod.classList.toggle("is-hidden", !show);
      if (show) shown += 1;
      const details = mod.querySelector("details");
      if (details && query && show) details.open = true;
    });
    document.querySelectorAll("h3").forEach(function (h) {
      let n = h.nextElementSibling, any = false, saw = false;
      while (n && n.tagName !== "H3" && n.tagName !== "H2" && n.tagName !== "H1") {
        if (n.classList && n.classList.contains("mod")) {
          saw = true;
          if (!n.classList.contains("is-hidden")) any = true;
        }
        n = n.nextElementSibling;
      }
      if (saw) h.classList.toggle("is-hidden", !any);
    });
    document.querySelectorAll("#side a").forEach(function (a) {
      const href = a.getAttribute("href") || "";
      if (href.indexOf("#mod-") === 0) {
        const mod = document.getElementById(href.slice(1));
        const box = mod && mod.closest(".mod");
        a.classList.toggle("is-hidden", !!(box && box.classList.contains("is-hidden")));
      } else if (href.indexOf("#grp-") === 0) {
        const group = href.slice(1);
        const any = mods.some(function (mod) {
          return mod.getAttribute("data-group") === group && !mod.classList.contains("is-hidden");
        });
        a.classList.toggle("is-hidden", !any);
      }
    });
    document.querySelectorAll("table").forEach(function (table) {
      if (!inPart1(table)) return;
      let visible = 0;
      table.querySelectorAll("tbody tr").forEach(function (row) {
        const show = !query || textOf(row).indexOf(query) !== -1;
        row.classList.toggle("is-hidden", !show);
        if (show) visible += 1;
      });
      table.classList.toggle("is-hidden", visible === 0);
      const prev = table.previousElementSibling;
      if (prev && prev.tagName === "H3") prev.classList.toggle("is-hidden", visible === 0);
    });
    count.textContent = shown + " of " + mods.length + " modules";
  }
  pills.addEventListener("click", function (ev) {
    const btn = ev.target.closest("button");
    if (!btn) return;
    filter = btn.getAttribute("data-filter") || "all";
    pills.querySelectorAll("button").forEach(function (b) {
      b.setAttribute("aria-pressed", b === btn ? "true" : "false");
    });
    apply();
  });
  q.addEventListener("input", apply);
  q.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape") { q.value = ""; apply(); }
  });
  document.addEventListener("click", function (ev) {
    const btn = ev.target.closest("button.copy");
    if (!btn) return;
    const wrap = btn.closest(".copywrap");
    const code = wrap ? wrap.querySelector("code") : btn.parentElement.querySelector("code");
    const text = code ? code.textContent : "";
    const done = function () {
      btn.textContent = "Copied";
      setTimeout(function () { btn.textContent = "Copy"; }, 1200);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done, done);
    } else {
      done();
    }
  });
  apply();
})();
</script>'''


def _api_flags(mod_id, group, block):
    flags = []
    if "★" in block:
        flags.append("top")
    if "uses PyTorch" in block or "torch" in mod_id:
        flags.append("torch")
    if group in ("grp-fea-nonlinear", "grp-rom-nonlinear") or "nonlinear" in mod_id:
        flags.append("nonlinear")
    if group in ("grp-fea-contact", "grp-rom-contact") or "contact" in mod_id:
        flags.append("contact")
    if "phase-field" in mod_id or mod_id == "mod-roh-phase-field-py":
        flags.append("phase")
    return " ".join(flags)


def _prepare_api_page(page):
    """Add the search bar, wrap inventory modules, and put copy buttons on examples and imports."""
    marker = '<p><a id="part1"></a></p>'
    if marker not in page or 'id="api-tools"' in page:
        return page
    page = page.replace(marker, API_TOOLS + "\n" + marker, 1)
    def _import_copy(match):
        body = match.group(1).replace(
            "</code>",
            '</code> <button type="button" class="copy">Copy</button>',
            1,
        )
        return '<p class="imp">Import: ' + body + "</p>"

    page = re.sub(r"<p>Import: (.*?)</p>", _import_copy, page, flags=re.S)
    start2 = page.find('<p><a id="part2"></a></p>')
    start3 = page.find('<p><a id="part3"></a></p>')
    if start2 != -1 and start3 != -1 and start2 < start3:
        head, mid, tail = page[:start2], page[start2:start3], page[start3:]
        mid = mid.replace('<div class="hl">', '<div class="hl copywrap"><button type="button" class="copy">Copy</button>')
        page = head + mid + tail
    return _wrap_api_modules(page)


def _wrap_api_modules(page):
    starts = [m for m in re.finditer(r'<p><a id="((?:mod-|grp-|part)[^"]+)"></a></p>|<hr />', page)]
    out = []
    pos = 0
    group = ""
    i = 0
    while i < len(starts):
        match = starts[i]
        token = match.group(0)
        if token.startswith("<p><a id=\"grp-"):
            group = match.group(1)
            i += 1
            continue
        if not token.startswith("<p><a id=\"mod-"):
            i += 1
            continue
        out.append(page[pos:match.start()])
        end = starts[i + 1].start() if i + 1 < len(starts) else len(page)
        # A module ends at the next anchor or rule. Trailing whitespace stays inside the box.
        block = page[match.start():end]
        mod_id = match.group(1)
        flags = _api_flags(mod_id, group, block)
        out.append(
            f'<div class="mod" data-group="{group}" data-flags="{flags}">' + block + "</div>"
        )
        pos = end
        i += 1
    out.append(page[pos:])
    return "".join(out)


def build(md_text, root=None):
    import markdown
    from pygments.formatters import HtmlFormatter
    md = markdown.Markdown(extensions=["tables", "fenced_code", "codehilite", "md_in_html"],
                           extension_configs={"codehilite": {"css_class": "hl", "guess_lang": False}})
    md_text, diagrams = _mermaid_blocks(md_text)
    lines = md_text.splitlines()
    nav = _nav(lines)
    title = _plain(next((ln[2:] for ln in lines if ln.startswith("# ")), "User guide"))
    lines, boxes = _callouts(lines, md)
    text = "\n".join(lines)
    if "API Reference" in title:                      # the inventory nests members two spaces deep; Markdown needs four
        text = re.sub(r"(?m)^  - ", "    - ", text)
        nav = nav.replace('<a class="sm" href="#part3-fea">', '<div class="sg">fea_engine</div><a class="sm" href="#part3-fea">', 1)
        nav = nav.replace('<a class="sm" href="#part3-rom">', '<div class="sg">rom_engine</div><a class="sm" href="#part3-rom">', 1)
    text = text.replace('<div align="center">', CENTER_OPEN).replace("</div>", CENTER_CLOSE)
    body = md.convert(text)
    body = body.replace(f"<p>{CENTER_OPEN}</p>", '<div align="center">').replace(CENTER_OPEN, '<div align="center">')
    body = body.replace(f"<p>{CENTER_CLOSE}</p>", "</div>").replace(CENTER_CLOSE, "</div>")
    for key, box in boxes.items():
        body = body.replace(f"<p>{key}</p>", box).replace(key, box)
    for key, diagram in diagrams.items():
        if "API Reference" in title:
            diagram = API_FLOW
        body = body.replace(f"<p>{key}</p>", diagram).replace(key, diagram)
    css = HEAD_CSS + HtmlFormatter(style="monokai").get_style_defs(".hl") + "\n" + TAIL_CSS
    script = MERMAID_JS if diagrams and "API Reference" not in title else ""
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>\n'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">\n<style>\n{css}</style></head>'
            f'<body><nav id="side">{nav}</nav><div id="main">{body}</div>{script}</body></html>')
    if "API Reference" in title:
        root = root or Path(__file__).resolve().parent.parent
        page, n = _link_api_scripts(page, root)
        print(f"linked {n} script names to GitHub")
        page, n = _link_api_names(page, root, _repo_scripts(root))
        print(f"linked {n} API names to GitHub")
        page = _prepare_api_page(page)
        page = page.replace("</body>", API_JS + "</body>", 1)
    elif "user guide" in title.lower():
        root = root or Path(__file__).resolve().parent.parent
        page, n = _link_scripts(page, root)
        print(f"linked {n} script names to GitHub")
    return page


def online_images(page):
    """Pictures of the repository from GitHub, because the published page stands alone; without a connection the local file is shown."""
    raw = REPO.replace("github.com", "raw.githubusercontent.com").replace("/blob/", "/")
    return re.sub(r'(<img[^>]*?)src="(?!https?:|data:)([^"]+)"',
                  lambda m: f"""{m[1]}src="{raw}{m[2]}" onerror="this.onerror=null;this.src='{m[2]}'\"""", page)


def main(argv):
    root = Path(__file__).resolve().parent.parent
    src = Path(argv[1]) if len(argv) > 1 else root / "USER_GUIDE.md"
    dst = Path(argv[2]) if len(argv) > 2 else src.with_suffix(".html")
    dst.write_text(online_images(build(src.read_text(encoding="utf-8"), root)), encoding="utf-8", newline="\n")
    print(f"wrote {dst} ({dst.stat().st_size} bytes)")


if __name__ == "__main__":
    main(sys.argv)
