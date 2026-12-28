"""
colour_sample.py -- trial build of the book with the colours of colour_sample/colours_sample.tex.

    python colour_sample.py

Works in its own temporary folder. main.pdf and the sources of the book are not changed.
Writes colour_sample/book_colour_trial.pdf, the whole book in the trial colours.
"""
import re
import shutil
import tempfile
from pathlib import Path

import build_chapter as bc

OUT = bc.BOOK / "colour_sample"
bc.WORK = Path(tempfile.gettempdir()) / "book_v4_colour_sample"


def main():
    bc.copy_sources()
    shutil.copy2(OUT / "colours_sample.tex", bc.WORK)
    text = (bc.BOOK / "main.tex").read_text(encoding="utf-8")
    new = text.replace("\\input{v3}\n", "\\input{v3}\n\\input{colours_sample}\n", 1)
    assert new != text, "main.tex no longer loads v3.tex"
    (bc.WORK / "main.tex").write_text(new, encoding="utf-8")
    bc.latex("main")
    for aux in sorted((bc.WORK / "chapters").glob("*.aux")):
        bc.bibtex(aux)
    for _ in range(3):
        bc.latex("main")
    log = (bc.WORK / "main.log").read_text(errors="replace")
    bad = [q for q in log.splitlines() if q.startswith("!") or "undefined" in q or "multiply defined" in q or "Overfull" in q]
    print("\n".join(bad[:40]) or "no errors, no undefined references, no overfull lines")
    print(re.findall(r"Output written on \S+ \(\d+ pages", log.replace("\n", ""))[-1:])
    shutil.copy(bc.WORK / "main.pdf", OUT / "book_colour_trial.pdf")


if __name__ == "__main__":
    main()
