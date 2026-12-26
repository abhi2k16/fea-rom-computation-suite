# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch20_assets.py -- figures, tables and number macros of the chapter on phase-field fracture.

Finished cases are kept in book_v4/cache (delete a file to compute it again).  Writes
    figures/ch20_*.pdf, tables/ch20_*.tex, tables/ch20_lst_*.txt, tables/numbers_ch20.tex
Run from the repository root:
    PYTHONPATH=fea_engine/src python packages_book/book_v4/scripts/ch20_assets.py
The 3-D results come from the caches of fea_engine/examples/phase_field_3d (hours to compute again; see the scripts there).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import contextlib
import io
import json
import os
import platform
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fea_engine.fracture import fracture_parameters, slit_rectangle_mesh
from fea_engine.phase_field import PhaseFieldFE

BOOK = Path(__file__).resolve().parents[1]
ROOT = BOOK.parents[1]
FIG, TAB, CACHE = BOOK / "figures", BOOK / "tables", BOOK / "cache"
E, NU, GC, ELL = 210e3, 0.3, 2.7, 0.03                                                       # N, mm


def graded(points, h, growth=1.25):
    """Coordinates: size ``h`` between points[1] and points[2], growing outside up to points[0] and points[3]."""
    a, b, c, d = points

    def fill(length):
        s, step = [], h
        while sum(s) < length - 1e-12:
            step *= growth
            s.append(step)
        return np.cumsum(np.array(s) * length / sum(s)) if s else np.zeros(0)
    core = b + (c - b) * np.linspace(0, 1, int(round((c - b) / h)) + 1)
    return np.r_[b - fill(b - a)[::-1], core, c + fill(d - c)]


def notched(gx, gy, tip=0.5):
    """Quadrilaterals on the grid ``gx x gy`` with a slit along y = 0.5 from the left edge to ``tip``."""
    nx, ny = len(gx) - 1, len(gy) - 1
    j, k = int(np.argmin(abs(gy - 0.5))), int(np.argmin(abs(gx - tip)))
    g, el, _ = slit_rectangle_mesh(0, nx, 0, ny, nx, ny, (0, k), j)
    g = np.rint(g).astype(int)
    return np.c_[gx[g[:, 0]], gy[g[:, 1]]], el


def plate(h=0.01, split="spectral", model="AT1", ell=ELL, tension=False):
    gx = graded((0, 0.44, 1.0, 1.0), h)
    gy = graded((0, 0.0, 0.56, 1.0), h) if not tension else graded((0, 0.42, 0.58, 1.0), h)
    if split == "none" and not tension:
        gy = np.linspace(0, 1, int(round(1 / h)) + 1)
    x, el = notched(gx, gy)
    m = PhaseFieldFE(x, el, E, NU, GC, ell, model=model, split=split, irreversibility="bound")
    low, top = np.flatnonzero(x[:, 1] < 1e-9), np.flatnonzero(x[:, 1] > 1 - 1e-9)
    held = np.r_[2 * low, 2 * low + 1, 2 * top, 2 * top + 1]
    unit = np.r_[np.zeros(2 * len(low)), (np.zeros(len(top)), np.ones(len(top)))[not tension], (np.zeros(len(top)), np.ones(len(top)))[tension]]
    return m, held, unit


def drive(m, held, unit, values, solver="staggered", keep=(), stop=None, **kw):
    out, shots = [], []
    for v in values:
        t = time.perf_counter()
        i = m.step(held, v * unit, solver=solver, **kw)
        if not i["converged"]:
            out.append([v] + [np.nan] * 6); break
        out.append([float(v), float(i["reaction"][held] @ unit), i["elastic"], i["fracture"], m.crack_surface(), i["iterations"], time.perf_counter() - t])
        if keep and any(abs(v - q) < 1e-9 for q in keep):
            shots.append(m.d.copy())
        if stop and stop(m, out):
            break
    return np.array(out), shots


if __name__ == "__main__":
    pass
