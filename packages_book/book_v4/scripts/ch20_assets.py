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


def drive(m, held, unit, values, solver="monolithic", stop=None, fallback=True, **kw):
    """Rows: displacement, load, elastic energy, crack energy, crack length, iterations, seconds.  Also the damage after every step."""
    out, shots = [], []
    for v in values:
        t = time.perf_counter()
        i = m.step(held, v * unit, solver=solver, **kw)
        if not i["converged"] and fallback:                                                  # the coupled solver can stall when the crack runs
            i = m.step(held, v * unit, solver="staggered", max_iter=3000)
        if not i["converged"]:
            break
        out.append([float(v), float(i["reaction"][held] @ unit), i["elastic"], i["fracture"], m.crack_surface(), i["iterations"], time.perf_counter() - t])
        shots.append(m.d.astype(np.float32).copy())
        if stop and stop(m, out):
            break
    return np.array(out), np.array(shots)


SHEAR = np.r_[np.arange(1, 8, 1), np.arange(8, 9.6, 0.5), np.arange(9.6, 11.05, 0.1), np.arange(11.25, 14.1, 0.25)] * 1e-3
FEW = np.r_[np.arange(2, 8, 2), np.arange(8, 14.1, 0.5)] * 1e-3


def reach(m, _out):
    return m.nodes[m.d > 0.95, 1].min(initial=1) < 0.12


def run_model():
    m, held, unit = plate(h=0.01)
    r = drive(m, held, unit, SHEAR, stop=reach)
    return dict(rows=r[0], d=r[1], x=m.nodes, el=m.elems)


def run_split(split):
    m, held, unit = plate(h=0.015, split=split, ell=0.045)
    r = drive(m, held, unit, FEW)
    return dict(rows=r[0], d=r[1][-1:], x=m.nodes, el=m.elems)


def run_solver(solver, tol=1e-6):
    m, held, unit = plate(h=0.015, ell=0.045)
    kw = dict(tol_energy=tol, max_iter=3000) if solver == "staggered" else {}
    r = drive(m, held, unit, FEW, solver=solver, fallback=solver != "staggered", **kw)
    return dict(rows=r[0])


def run_mesh(h, ell):
    m, held, unit = plate(h=h, ell=ell)
    r = drive(m, held, unit, FEW, stop=reach)
    return dict(rows=r[0], d=r[1][-1:], x=m.nodes, el=m.elems)


# ---------------------------------------------------------------- a crack forced to run steadily: its toughness (units: E = Gc = ell = 1)
def gradients(x, el):
    """Derivatives of the shape functions of rectangles at 2 x 2 points and the weights."""
    g = 1 / np.sqrt(3)
    a, b = np.ptp(x[el][:, :, 0], axis=1) / 2, np.ptp(x[el][:, :, 1], axis=1) / 2
    s = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    N, dN = [], []
    for u, v in s * g:
        N.append((1 + s[:, 0] * u) * (1 + s[:, 1] * v) / 4)
        dN.append(np.stack([s[:, 0] * (1 + s[:, 1] * v) / 4 / a[:, None], s[:, 1] * (1 + s[:, 0] * u) / 4 / b[:, None]], axis=1))
    return np.array(N), np.stack(dN, axis=1), a * b


def j_integral(m, box):
    """Energy that flows to the tip, from the reduced stresses; ``box`` (x0, x1, y1): inside it the weight is 1, on the boundary 0."""
    x, el = m.nodes, m.elems
    N, dN, w = gradients(x, el)
    L, H = x[:, 0].max(), x[:, 1].max()
    q = np.minimum.reduce([x[:, 0] / box[0], (L - x[:, 0]) / (L - box[1]), (H - abs(x[:, 1])) / (H - box[2]), np.ones(len(x))]).clip(0)
    u, d = m.U.reshape(-1, 2)[el], m.d[el] @ N.T
    du = np.einsum("eqjn,eni->eqij", dN, u)
    dq = np.einsum("eqjn,en->eqj", dN, q[el])
    eps = 0.5 * (du + du.transpose(0, 1, 3, 2))
    lam, mu = m.lam, m.mu
    sig = (lam * np.trace(eps, axis1=2, axis2=3)[..., None, None] * np.eye(2) + 2 * mu * eps) * ((1 - d) ** 2 + m.k)[..., None, None]
    W = 0.5 * (sig * eps).sum(axis=(2, 3))
    return float(np.sum((np.einsum("eqij,eqi,eqj->eq", sig, du[..., 0], dq) - W * dq[..., 0]) * w[:, None]))


def run_surf(model, cells):
    """Strip whose boundary is moved like the surroundings of a crack that runs at constant speed."""
    h, nu = 1.0 / cells, 0.3
    rows = int(round(5 * cells)) | 1                                                        # odd: one row of elements lies on the crack line
    core = h * (np.arange(rows + 1) - rows / 2)
    up = graded((core[-1], core[-1], core[-1], 14.0), h)[1:]
    gy = np.r_[-up[::-1], core, up]
    gx = h * np.arange(int(round(30 * cells)) + 1)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    n = len(gy)
    x = np.c_[X.ravel(), Y.ravel()]
    i = np.add.outer(np.arange(len(gx) - 1) * n, np.arange(n - 1)).ravel()
    el = np.c_[i, i + n, i + n + 1, i + 1]
    m = PhaseFieldFE(x, el, 1.0, nu, 1.0, 1.0, model=model, split="none", irreversibility="bound", k=1e-6)
    line = np.flatnonzero((abs(x[:, 1]) < 0.51 * h) & (x[:, 0] < 8 + 1e-9))
    m.d[line] = 1.0; m.d_prev = m.d.copy()
    edge = np.flatnonzero((x[:, 0] < 1e-9) | (x[:, 0] > gx[-1] - 1e-9) | (abs(x[:, 1]) > gy[-1] - 1e-9))
    held, K = np.r_[2 * edge, 2 * edge + 1], 1.1 * np.sqrt(1 / (1 - nu ** 2))
    out = []
    for tip in np.arange(8.0, 18.1, 0.5):
        r, th = np.hypot(x[edge, 0] - tip, x[edge, 1]), np.arctan2(x[edge, 1], x[edge, 0] - tip)
        f = K * np.sqrt(r / (2 * np.pi)) * (1 + nu) * (3 - 4 * nu - np.cos(th))
        s = m.step(held, np.r_[f * np.cos(th / 2), f * np.sin(th / 2)], solver="staggered", tol_energy=1e-7, max_iter=3000)
        out.append([tip, x[(m.d > 0.95), 0].max(), j_integral(m, (3.0, 27.0, 8.0)), s["fracture"], float(s["converged"])])
    return dict(rows=np.array(out))


# ---------------------------------------------------------------- strength or toughness: a crack of half length a (units as above)
def run_size(a, h=1 / 3, grown=True, tol=1e-10, tol_d=1e-5):
    """One quarter of a plate.  grown: the crack is a broken row of elements, as if it had run to its length; otherwise a cut."""
    nu, S = 0.3, max(30.0, 5 * a)
    gx = graded((0, 0, max(a + 5, 8), S), h) if a else graded((0, 0, 1, S), h)
    k = int(np.argmin(abs(gx - a)))
    gx[: k + 1] *= a / gx[k] if a else 1
    gy = graded((0, 0, 4, S), h)
    X, Y = np.meshgrid(gx, gy, indexing="ij"); n = len(gy)
    x = np.c_[X.ravel(), Y.ravel()]
    i = np.add.outer(np.arange(len(gx) - 1) * n, np.arange(n - 1)).ravel()
    m = PhaseFieldFE(x, np.c_[i, i + n, i + n + 1, i + 1], 1.0, nu, 1.0, 1.0, model="AT1", split="none", irreversibility="bound", k=1e-6)
    low, top, left = np.flatnonzero((x[:, 1] < 1e-9) & ((x[:, 0] > a + 1e-9) | grown | (a == 0))), np.flatnonzero(x[:, 1] > S - 1e-9), np.flatnonzero(x[:, 0] < 1e-9)
    held = np.r_[2 * low + 1, 2 * left, 2 * top + 1]
    unit = np.r_[np.zeros(len(low) + len(left)), np.full(len(top), S * (1 - nu ** 2))]     # displacement for a mean stress of about 1
    if a and grown:
        m.d[(x[:, 1] < 1.01 * h) & (x[:, 0] < a + 1e-9)] = 1.0
        m.d_prev = m.d.copy()                                                              # before the first step: damage cannot fall below it
        m.step(held, 0 * unit, solver="staggered")
    guess = min(np.sqrt(3 / 8 / (1 - nu ** 2)), np.sqrt(1 / (1 - nu ** 2) / np.pi / max(a, 1e-9)))
    out = []
    for f in np.arange(0.5, 1.4, 0.02):
        s = m.step(held, f * guess * unit, solver="staggered", tol_energy=tol, tol_d=tol_d, max_iter=400)
        if not s["converged"]:                                                             # the crack runs
            break
        out.append([f * guess, s["reaction"][2 * top + 1].sum() / S, x[(m.d > 0.95) & (x[:, 1] < 1e-9), 0].max(initial=a)])
        if out[-1][2] > a + 2 or out[-1][1] < 0.8 * max(q[1] for q in out):
            break
    return dict(rows=np.array(out))


def run_fibre(angle, ratio):
    sys.path.insert(0, str(ROOT / "fea_engine" / "examples" / "phase_field_checks"))
    import fibre_kink as f
    r = f.run((angle, ratio, 0.01, 3.0))
    return dict(rows=np.array([[r[0], r[1], r[2], r[3]]]), d=np.asarray(r[4])[None], x=f.mesh(0.01)[0], el=f.mesh(0.01)[1])


def run_refined():
    from fea_engine.phase_field_adaptive import quads_to_tris, run_adaptive
    gx = np.linspace(0, 1, 21)
    x, el = notched(gx, gx)
    x, el = quads_to_tris(x, el)
    m = PhaseFieldFE(x, el, E, NU, GC, 0.045, model="AT1", split="spectral", irreversibility="bound")

    def bc(x):
        low, top = np.flatnonzero(x[:, 1] < 1e-9), np.flatnonzero(x[:, 1] > 1 - 1e-9)
        return np.r_[2 * low, 2 * low + 1, 2 * top + 1], np.zeros(2 * len(low) + len(top)), 2 * top, np.ones(len(top))
    t = time.perf_counter()
    m, r = run_adaptive(m, bc, FEW, 0.015, solver="staggered", seeds=[(0.5, 0.5)], max_iter=3000)
    return dict(rows=np.c_[r["amp"], r["force"], r["elastic"], r["fracture"], r["n_elements"]], d=m.d[None], x=m.nodes, el=m.elems, seconds=np.array(time.perf_counter() - t))


CASES = dict(model=(run_model,), split_none=(run_split, "none"), split_amor=(run_split, "amor"), split_spectral=(run_split, "spectral"),
             alternate=(run_solver, "staggered"), loose=(run_solver, "staggered", 1e-3), coupled=(run_solver, "monolithic"),
             mesh_a=(run_mesh, 0.02, 0.06), mesh_b=(run_mesh, 0.01, 0.06), refined=(run_refined,))
CASES.update({"surf_%s_%d" % (q, n): (run_surf, q, n) for q in ("AT1", "AT2") for n in (2, 3, 4)})
CASES.update({"size_%g" % a: (run_size, a) for a in (0, 0.5, 1, 2, 4, 8, 16)})
CASES.update({"cut_%g" % a: (run_size, a, 1 / 3, False) for a in (0.5, 1, 2, 4, 8, 16)})
CASES.update({"fibre_%d_%g" % q: (run_fibre,) + q for q in ((0, 1.0), (30, 2.0), (45, 2.0), (60, 2.0))})


def case(name):
    f = CACHE / ("ch20_%s.npz" % name)
    if not f.exists():
        CACHE.mkdir(exist_ok=True)
        run, *args = CASES[name]
        np.savez_compressed(f, **run(*args))
    return dict(np.load(f))


if __name__ == "__main__":
    pass
