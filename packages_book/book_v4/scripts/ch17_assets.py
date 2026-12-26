# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch17_assets.py -- figures, tables and number macros of the chapter on homogenization.

Finished cases are kept in book_v4/cache (delete a file to compute it again).  Writes
    figures/ch17_*.pdf, tables/ch17_*.tex, tables/ch17_lst_*.txt, tables/numbers_ch17.tex
Run from the repository root (a few minutes on 4 cores):
    PYTHONPATH=fea_engine/src python packages_book/book_v4/scripts/ch17_assets.py
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import contextlib
import io
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fea_engine import Material
from fea_engine.homogenization import (UnitCell, engineering_constants, fibre_cell_mesh, hashin_shtrikman, laminate_stiffness, orthotropic_solid,
                                       voigt_reuss)

BOOK = Path(__file__).resolve().parents[1]
FIG, TAB, CACHE = BOOK / "figures", BOOK / "tables", BOOK / "cache"
VF = 0.59                                                                       # GPa everywhere
FIBRE = dict(E1=229.0, E2=18.4, G12=16.6, nu12=0.239, nu23=0.311)
EPOXY = Material(3.35, 0.35)


def carbon(E1=229.0, E2=18.4, G12=16.6, nu12=0.239, nu23=0.311):
    return orthotropic_solid(E1, E2, E2, G12, G12, E2 / (2 * (1 + nu23)), nu12, nu12, nu23)


def ply(f=VF, fibre=None, matrix=EPOXY, packing="hexagonal", **kw):
    mesh, phase = fibre_cell_mesh(f, packing, **kw)
    cell = UnitCell(mesh, [matrix, carbon() if fibre is None else fibre], phase)
    return cell, engineering_constants(cell.solve())


def tiled(n, h=0.2):
    """n x n copies of the square cell."""
    m, phase = fibre_cell_mesh(VF, "square", h=h)
    L = m.nodes.max(axis=0)
    x = np.vstack([m.nodes + np.array([i, j]) * L for i in range(n) for j in range(n)])
    el = np.vstack([m.elements + k * len(m.nodes) for k in range(n * n)])
    key = np.round(x / (1e-6 * L[0])).astype(np.int64)
    _, first, back = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return (x[first], np.ravel(back)[el]), np.tile(phase, n * n)


def run_window(n):
    mesh, phase = tiled(n)
    c = UnitCell(mesh, [EPOXY, carbon()], phase)
    out = []
    for bc in ("displacement", "periodic", "traction"):
        e = engineering_constants(c.solve(bc)); out.append([e["E2"], e["G12"], e["G23"]])
    return out


def run_random(q):
    n, seed = q
    c, e = ply(packing="random", n_fibres=n, seed=seed, h=0.2)
    s = c.fields(stress=[1, 0, 0, 0, 0, 0])["stress"][c.phase == 0]
    a = c.w.sum(axis=1)[c.phase == 0]; o = np.argsort(s[:, 0]); top = np.interp(0.99, np.cumsum(a[o]) / a.sum(), s[o, 0])
    return [e["E2"], e["E3"], e["G12"], e["G13"], e["G23"], e["E1"], e["coupling"], top]


def stored(name, run, args):
    f = CACHE / ("ch17_%s.json" % name)
    if not f.exists():
        with ProcessPoolExecutor(4) as pool:
            f.write_text(json.dumps(list(pool.map(run, args))))
    return np.array(json.loads(f.read_text()))


if __name__ == "__main__":
    pass
