# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
run.py -- runs scripts of version 3 for version 4 without touching what the new scripts have written.

    python packages_book/book_v4/scripts_v3/run.py ch07_assets ch07_hertz        (names without .py; from the repository root)
    python packages_book/book_v4/scripts_v3/run.py --all                         (everything that files.txt needs, without PyTorch and the study folders)

Some of these scripts also write figures and tables that a new script in ../scripts has replaced under the same name, and others that
the book no longer uses.  Only the files listed in files.txt are kept; all others are put back as they were.  A file of numbers that
has lost a number, for example because a study folder is missing, is put back too.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOOK, ROOT = HERE.parent, HERE.parents[2]
KEEP = {q for q in (HERE / "files.txt").read_text().split("\n") if q and not q.startswith("#")}
ALL = """ch01_assets ch02_assets ch02_figs ch02_plan_fig ch02_import_assets ch03_beams ch03_dmatrix_check ch03_listings ch03_strain_fig
ch03_strongweak_fig ch06_multicore_fig ch07_assets ch07_complementarity ch07_hertz ch09_math ch11_assets ch13_assets
ch14_geom ch14_intro ch14_more appA_assets appa_viz appB_figures""".split()                # not here: ch06_torch_assets (PyTorch, graphics card), ch14_assets (saved results of the nine studies)


def files():
    return {str(p.relative_to(BOOK)).replace(os.sep, "/"): p for d in ("figures", "tables") for p in (BOOK / d).glob("*") if p.is_file()}


def names_in(b):
    return set(re.findall(rb"\\newcommand\{\\(\w+)\}", b))


def main(names):
    env = dict(os.environ, FINAL="1", MPLBACKEND="Agg"); bad = []
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / q) for q in ("fea_engine/src", "rom_engine/src", "rom_engine/tests")] + [env.get("PYTHONPATH", "")])
    preview = BOOK / "preview_figs"; own = not preview.exists(); preview.mkdir(exist_ok=True)
    before = {k: p.read_bytes() for k, p in files().items()}
    try:
        for n in names:
            r = subprocess.run([sys.executable, str(HERE / (n + ".py"))], cwd=ROOT, env=env, capture_output=True, text=True, errors="replace")
            print(n, "done" if r.returncode == 0 else "FAILED\n" + r.stderr[-1500:], flush=True)
            bad += [n] if r.returncode else []
    finally:
        for k, p in files().items():
            if k in KEEP and k in before and names_in(before[k]) - names_in(p.read_bytes()):
                p.write_bytes(before[k]); bad.append(k); print("put back, numbers were missing:", k)
            elif k in KEEP:
                if before.get(k) != p.read_bytes() and p.suffix != ".pdf":
                    print("changed:", k)
            elif k not in before:
                p.unlink()
            elif before[k] != p.read_bytes():
                p.write_bytes(before[k])
        if own:
            shutil.rmtree(preview, ignore_errors=True)
    return bad


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    sys.exit(1 if main(ALL if args == ["--all"] else args) else 0)
