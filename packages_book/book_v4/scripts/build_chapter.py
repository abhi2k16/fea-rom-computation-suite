# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
build_chapter.py -- PDF of the book, or of one chapter with the numbers and references of the whole book.

    python build_chapter.py               writes book_v4/main.pdf               (about 2 minutes)
    python build_chapter.py ch19          writes book_v4/main_ch19.pdf          (needs one build of the whole book before; made if missing)
    python build_chapter.py --clean       starts again from an empty working folder

Needs pdflatex and bibtex.  The sources are copied to a working folder outside the repository, where all auxiliary files stay.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BOOK = Path(__file__).resolve().parents[1]
WORK = Path(tempfile.gettempdir()) / "book_v4_build"


def copy_sources():
    WORK.mkdir(exist_ok=True)
    files = [BOOK / f for f in ("main.tex", "macros.tex", "colors.tex", "v3.tex", "refs.bib", "refs_v4.bib")]
    files += [p for d in ("chapters", "figures", "tables") for p in (BOOK / d).rglob("*") if p.is_file() and p.suffix not in (".aux", ".bbl", ".blg", ".log")]
    for p in files:
        q = WORK / p.relative_to(BOOK); s = p.stat()
        if not q.exists() or q.stat().st_size != s.st_size or q.stat().st_mtime < s.st_mtime:
            q.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, q)


def run(*cmd):
    return subprocess.run(cmd, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, check=False).stdout.decode(errors="replace")


def latex(name):
    run("pdflatex", "-interaction=nonstopmode", name)


def bibtex(aux):
    if aux.exists() and "\\bibdata" in aux.read_text(errors="replace"):
        out = run("bibtex", "chapters/" + aux.stem)
        [print(aux.stem, q) for q in out.splitlines() if "didn't find" in q or "error" in q.lower() and "error message" not in q]


def report(name):
    log = (WORK / (name + ".log")).read_text(errors="replace")
    bad = [q for q in log.splitlines() if q.startswith("!") or "undefined" in q or "multiply defined" in q or "Overfull" in q]
    print("\n".join(bad) or "no errors, no undefined references, no overfull lines")
    print("".join(re.findall(r"Output written on \S+ \(\d+ pages", log.replace("\n", ""))[-1:]) + ")")
    shutil.copy(WORK / (name + ".pdf"), BOOK)
    return not bad


def whole():
    latex("main")
    [bibtex(a) for a in sorted((WORK / "chapters").glob("*.aux"))]
    [latex("main") for _ in range(3)]
    return report("main")


def chapter(name):
    """The chapter alone: all \\include lines of main.tex, of which LaTeX sets only this one and takes the numbers of the others from the last build."""
    t = (WORK / "main.tex").read_text(encoding="utf-8")
    if "\\include{chapters/%s}" % name not in t:
        sys.exit("main.tex does not include chapters/%s" % name)
    if not (WORK / "chapters" / (name + ".aux")).exists():
        print("whole book first"); whole()
    head, body = t.split("\\begin{document}", 1)
    keep = [q for q in body.splitlines() if re.match(r"\\(include\{|frontmatter|mainmatter|appendix|backmatter)", q)]
    stub = "main_" + name
    (WORK / (stub + ".tex")).write_text(head + "\\includeonly{chapters/%s}\n\\begin{document}\n" % name + "\n".join(keep) + "\n\\end{document}\n", encoding="utf-8")
    latex(stub); bibtex(WORK / "chapters" / (name + ".aux")); latex(stub); latex(stub)
    return report(stub)


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--clean" in args:
        shutil.rmtree(WORK, ignore_errors=True); args.remove("--clean")
    copy_sources()
    ok = [chapter(a) for a in args] if args else [whole()]
    sys.exit(0 if all(ok) else 1)
