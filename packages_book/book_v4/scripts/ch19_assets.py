# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch19_assets.py -- figures, tables and number macros of the chapter on cohesive interfaces and delamination.

Finished cases are kept in book_v4/cache (delete a file to compute it again).  Writes
    figures/ch19_*.pdf, tables/ch19_*.tex, tables/ch19_lst_*.txt, tables/numbers_ch19.tex
Run from the repository root:
    PYTHONPATH=fea_engine/src python packages_book/book_v4/scripts/ch19_assets.py       (about 10 minutes on 4 cores; the curved
    fronts in 3-D come from fea_engine/examples/delamination_3d/curved_fronts.py, 10 minutes more if its cache is empty)
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import contextlib
import io
import json
import os
import platform
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fea_engine import CohesiveLaw3D, DelaminationFE3D, FESystem, Material, split_interface
from fea_engine.fracture import fracture_parameters, slit_rectangle_mesh
from fea_engine.mesh import Mesh, extrude_mesh, rectangle_mesh_from_partitions

BOOK = Path(__file__).resolve().parents[1]
ROOT = BOOK.parents[1]
FIG, TAB, CACHE = BOOK / "figures", BOOK / "tables", BOOK / "cache"
sys.path.insert(0, str(ROOT / "fea_engine" / "examples" / "delamination_3d"))
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})
BLUE, RED, GOLD, GREY = "#2a788e", "#d1495b", "#e8a33d", "0.45"
E, H, L, GI, GII, ETA = 135e3, 1.5, 60.0, 0.28, 0.84, 2.0                                     # N, mm
NUM = {}


def num(k, v):
    NUM[k] = str(v)


def sci(x, d=1):
    m, e = f"{x:.{d}e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


# ------------------------------------------------------------------------------------------------ the beam of the chapter
class Beam:
    """Two arms, one brick wide, Poisson's ratio 0, so that beam theory applies.  test: dcb (opening), shear (both arms pushed the same way),
    mixed (upper arm only).  The far end is clamped."""

    def __init__(self, test="dcb", size=0.25, t=30.0, K=1e6, viscosity=0.0, residual=1e-12, a0=None, grow=15.0, g2=GII, eta=ETA):
        a0 = a0 or dict(dcb=25.0, mixed=30.0, shear=35.0)[test]
        n = int(round((grow + 4) / size))
        xs = np.unique(np.r_[np.linspace(0, a0 - 4, 9), a0 - 4 + size * np.arange(n + 1), np.linspace(a0 - 4 + n * size, L, 9)].round(9))
        flat = rectangle_mesh_from_partitions(xs, [0.0, 1.0])
        m = extrude_mesh(Mesh(flat.nodes, flat.elements, 2), 2 * H, 4)
        x, el, lo, up = split_interface(m.nodes, m.elements, m.nodes[m.elements].mean(axis=1)[:, 2] > H)
        law = CohesiveLaw3D(K, t, t, GI, g2, eta=eta, viscosity=viscosity, residual=residual)
        self.f = DelaminationFE3D(x, el, lo, up, law, E, 0.0, cracked=x[lo].mean(axis=1)[:, 0] < a0)
        left = np.flatnonzero(x[:, 0] < 1e-9)
        U, W = np.intersect1d(left, up), np.intersect1d(left, lo)
        self.clamp = (3 * np.flatnonzero(x[:, 0] > L - 1e-9)[:, None] + np.arange(3)).ravel()
        self.dofs = 3 * U + 2 if test == "mixed" else np.r_[3 * U + 2, 3 * W + 2]
        self.s = {"dcb": np.r_[np.full(len(U), 0.5), np.full(len(W), -0.5)], "mixed": np.ones(len(U)), "shear": -np.ones(len(self.dofs))}[test]
        self.test, self.a0, self.x, self.lo = test, a0, x, lo
        self.law = law
        self.broken = 1 - max(1e-9, 1.01 * residual)
        self.xi = x[lo][:, :, 0].ravel()

    def lost(self):
        """Energy lost in the interface, from the largest separation of every point (one mode only).  Unlike the sum over the load steps that
        ``dissipated()`` returns, it does not contain the energy set free when the crack jumps within a step."""
        f, law = self.f, self.law
        t, G = (law.t_s, law.G_IIc) if self.test == "shear" else (law.t_n, law.G_Ic)
        d0, s = t / law.K, f.state[0]
        df = 2 * G / t
        T = np.where(s < d0, law.K * s, np.where(s < df, t * (df - s) / (df - d0), 0.0))
        g = np.where(s < d0, 0.0, np.where(s < df, 0.5 * (t * s - T * d0), G))
        faces = np.repeat(self.x[self.lo].mean(axis=1)[:, 0] > self.a0, self.lo.shape[1])
        return float(g[faces] @ f.weight[faces])

    def run(self, values, stop=10.0, **kw):
        """Rows: displacement, load, crack tip, work, elastic energy, dissipated energy, points in the breaking zone, length of the zone, jumps."""
        f, pd, z = self.f, np.r_[self.clamp, self.dofs], np.zeros(len(self.clamp))
        out, W, u0, r0 = [(0, 0, self.a0, 0, 0, 0, 0, 0, 0)], 0.0, 0.0, 0.0
        shares, A, d0, T0 = [], 0.0, f.state[4].copy(), f.state[3].copy()
        for v in values:
            f.step(pd, np.r_[z, v * self.s], **kw)
            r = f.reaction[self.dofs]
            W += 0.5 * np.sum((r + r0) * (v * self.s - u0))
            u0, r0 = v * self.s, r.copy()
            d, T = f.state[4], f.state[3]
            A = A + 0.5 * (T + T0) * (d - d0)
            d0, T0 = d.copy(), T.copy()
            D = f.state[1]
            tip = self.xi[D >= self.broken].max()
            zone = np.unique(self.xi[(D > 0) & (D < self.broken) & (self.xi > tip - 1e-9)].round(6))
            stored = 0.5 * f.U @ (f.K @ f.U) + 0.5 * ((T * d).sum(axis=1) @ f.weight)
            out.append((v, r @ self.s, tip, W, stored, f.dissipated() if self.test == "mixed" else self.lost(), len(zone), np.ptp(zone) if len(zone) else 0.0, f.jumped))
            shares.append(np.c_[(d[:, 1:] ** 2).sum(axis=1), d[:, 0]][np.argmin(abs(self.xi - self.a0 - 3.0))])
            if tip > self.a0 + stop:
                break
        done = (D >= self.broken) & (self.xi > self.a0 + 0.6)
        A = np.atleast_2d(A)[done] if done.any() else np.zeros((1, 3))
        return dict(rows=np.array(out).tolist(), share=np.array(shares).tolist(), work=[float(A[:, 0].sum()), float(A[:, 1:].sum())])


def toughness(rows, test):
    """Energy release rate and crack length from load and displacement alone (beam theory with an effective crack length)."""
    v, P = rows[1:, 0], rows[1:, 1]
    C = v / P * E * H ** 3
    c, a = {"dcb": (12.0, np.cbrt(C / 8)), "mixed": (5.25, np.cbrt((2 * C - L ** 3) / 7)), "shear": (2.25, np.cbrt((2 * C - L ** 3) / 3))}[test]
    return c * (P * a) ** 2 / (E * H ** 3), a


STEPS = {"dcb": np.linspace(0.1, 5, 50), "mixed": np.linspace(0.25, 12, 48), "shear": np.linspace(0.5, 25, 50)}
CASES = {}
for _t, _s in ((15, 1.0), (15, 0.5), (15, 0.25), (30, 1.0), (30, 0.5), (30, 0.25), (60, 1.0), (60, 0.5), (60, 0.25), (60, 0.125)):
    CASES["mesh_%g_%g" % (_t, _s)] = dict(size=_s, t=float(_t))
CASES.update({"visc_%g" % v: dict(size=0.5, viscosity=v) for v in (1e-4, 1e-3, 1e-2)})
CASES.update(residual=dict(size=0.5, residual=1e-8), mixed=dict(test="mixed"), shear=dict(test="shear"),
             same=dict(test="mixed", size=0.5, g2=GI, eta=1.0), unstable=dict(test="shear", a0=20.0, grow=25.0, size=0.5))


def case(name):
    f = CACHE / (name + ".json")
    if not f.exists():
        kw = CASES[name]
        steps = STEPS[kw.get("test", "dcb")] if name != "unstable" else np.r_[np.linspace(0.5, 4, 8), np.arange(4.1, 5.01, 0.1), np.arange(5.5, 8.1, 0.5)]
        f.write_text(json.dumps(Beam(**kw).run(steps, stop=24.0 if name == "unstable" else 10.0)))
    q = json.loads(f.read_text())
    return {k: np.array(v) for k, v in q.items()}


def no_jump():
    """The same run without the treatment of jumps: opening at which it stops."""
    f = CACHE / "nojump.json"
    if not f.exists():
        b, last = Beam(size=0.5), 0.0
        z = np.zeros(len(b.clamp))
        try:
            for v in STEPS["dcb"]:
                b.f.step(np.r_[b.clamp, b.dofs], np.r_[z, v * b.s], jumps=False)
                last = float(v)
            msg = ""
        except RuntimeError as e:
            msg = str(e)
        f.write_text(json.dumps([last, msg]))
    return json.loads(f.read_text())


# ------------------------------------------------------------------------------------------------ stress and energy at a sharp crack
def sharp(ny):
    """Elastic beam with a sharp crack: (element size, stress ahead of the tip, G of the interaction integral) for the load P = 1."""
    from fea_engine import D_plane_stress, Quad4PlaneStress
    h = 2 * H / ny
    m = slit_rectangle_mesh(0.0, L, -H, H, int(round(L / h)), ny, (0.0, 25.0), 0.0)
    nodes, el = (m.nodes, m.elements) if hasattr(m, "nodes") else m[:2]
    fes = FESystem(Mesh(nodes, el, 2), Quad4PlaneStress(), sparse=True)
    D = D_plane_stress(Material(E=E, nu=0.0))
    fes.assemble_stiffness(D)
    fes.fix_dofs(np.flatnonzero(nodes[:, 0] > L - 1e-9), [0, 1])
    pair = np.flatnonzero((abs(nodes[:, 0]) < 1e-9) & (abs(nodes[:, 1]) < 1e-9))
    c = np.array([nodes[el[(el == p).any(axis=1)]][:, :, 1].mean() for p in pair])
    fes.add_nodal_force([pair[np.argmax(c)]], 1, 1.0)
    fes.add_nodal_force([pair[np.argmin(c)]], 1, -1.0)
    U = np.asarray(fes.solve_static()).ravel()
    e = np.flatnonzero((nodes[el].mean(axis=1)[:, 0] > 25) & (nodes[el].mean(axis=1)[:, 0] < 25 + h) & (nodes[el].mean(axis=1)[:, 1] > 0) & (nodes[el].mean(axis=1)[:, 1] < h))[0]
    u = U.reshape(-1, 2)[el[e]]
    top = nodes[el[e]][:, 1] > 1e-9
    stress = E * (u[top, 1].mean() - u[~top, 1].mean()) / h
    tip = int(np.argmin(np.hypot(nodes[:, 0] - 25, nodes[:, 1])))
    r = fracture_parameters(nodes, el, U, nodes[tip], E=E, nu=0.0, r_inner=0.5, r_outer=1.2)
    opening = abs(np.ptp(U.reshape(-1, 2)[pair, 1]))
    return h, stress, r.J, r.K_I ** 2 / E, opening


if __name__ == "__main__":
    pass
