# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
build_chapter.py -- PDF of one new chapter of version 4 in the style of version 3, without changing book_v3.

    python build_chapter.py ch19          writes book_v4/main_ch19.pdf          (needs pdflatex and bibtex)

Style files, tables and references of book_v3 and the files of book_v4 are copied to a temporary folder and compiled there.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

V4 = Path(__file__).resolve().parents[1]
V3 = V4.parent / "book_v3"


def main(name):
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for f in ("macros.tex", "colors.tex", "v3.tex"):
            shutil.copy(V3 / f, d)
        shutil.copytree(V3 / "tables", d / "tables")
        shutil.copytree(V4 / "tables", d / "tables", dirs_exist_ok=True)
        shutil.copytree(V4 / "figures", d / "figures")
        (d / "chapters").mkdir()
        shutil.copy(V4 / "chapters" / (name + ".tex"), d / "chapters")
        shutil.copy(V4 / ("main_%s.tex" % name), d)
        (d / "refs.bib").write_text((V3 / "refs.bib").read_text(encoding="utf-8") + (V4 / "refs_v4.bib").read_text(encoding="utf-8"), encoding="utf-8")
        tex = ["pdflatex", "-interaction=nonstopmode", "main_" + name]
        for cmd in (tex, ["bibtex", "chapters/" + name], tex, tex, tex):
            subprocess.run(cmd, cwd=d, stdout=subprocess.DEVNULL, check=False)
        log = (d / ("main_%s.log" % name)).read_text(errors="replace")
        bad = [q for q in log.splitlines() if q.startswith("!") or "undefined" in q or "Overfull" in q]
        print("\n".join(bad) or "no errors, no undefined references, no overfull lines")
        shutil.copy(d / ("main_%s.pdf" % name), V4)


if __name__ == "__main__":
    main(sys.argv[1])
