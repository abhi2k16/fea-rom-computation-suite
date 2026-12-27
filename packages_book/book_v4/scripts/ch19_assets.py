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
sys.path[:0] = [str(BOOK / "scripts"), str(ROOT / "fea_engine" / "examples" / "delamination_3d")]
import palette as pal                                                           # drawings; plots keep the colours below
plt.rcParams.update({"font.size": 12.5, "axes.titlesize": 12.5, "axes.labelsize": 12.5, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 150})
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
            shares.append(np.c_[(d[:, 1:] ** 2).sum(axis=1), d[:, 0], D][np.argmin(abs(self.xi - self.a0 - 3.0))])
            if tip > self.a0 + stop:
                break
        done = (D >= self.broken) & (self.xi > self.a0 + 0.6)
        A = np.atleast_2d(A)[done] if done.any() else np.zeros((1, 3))
        return dict(rows=np.array(out).tolist(), share=np.array(shares).tolist(), U=f.U.round(6).tolist(), work=[float(A[:, 0].sum()), float(A[:, 1:].sum())])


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
CASES.update(residual=dict(size=0.5, residual=1e-8), mixed=dict(test="mixed"), history=dict(test="mixed"), shear=dict(test="shear"),
             soft_1e4=dict(K=1e4), soft_1e5=dict(K=1e5),
             same=dict(test="mixed", size=0.5, g2=GI, eta=1.0), unstable=dict(test="shear", a0=20.0, grow=25.0, size=0.5))


def case(name):
    f = CACHE / (name + ".json")
    if not f.exists():
        kw = CASES[name]
        steps = STEPS[kw.get("test", "dcb")] if name not in ("unstable", "history") else np.r_[np.linspace(0.25, 2, 8), np.arange(2.02, 4, 0.02)] if name == "history" else np.r_[np.linspace(0.5, 4, 8), np.arange(4.1, 4.56, 0.1), np.arange(4.55, 4.705, 0.01), np.arange(4.8, 5.01, 0.1), np.arange(5.5, 8.1, 0.5)]
        f.write_text(json.dumps(Beam(**kw).run(steps, stop=dict(unstable=24.0, history=4.0).get(name, 10.0))))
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



def stack(K, layers=6, thick=0.25):
    """Stretch of a column of elements with an interface between all layers, relative to the solid column."""
    from fea_engine import D_plane_stress, Quad4PlaneStress
    from fea_engine.elements.cohesive import Cohesive2D
    from fea_engine.interface_insertion import insert_interfaces
    from fea_engine.materials.cohesive_laws import BilinearCohesiveLaw
    from fea_engine.mesh import rectangle_mesh
    m = rectangle_mesh(1.0, layers * thick, 1, layers)
    r = insert_interfaces(m.nodes, m.elements)
    mesh = r.to_multiblock()
    name = [b for b in mesh.blocks if b != "bulk"][0]
    fes = FESystem(mesh, {"bulk": Quad4PlaneStress(), name: Cohesive2D()}, sparse=True)
    fes.assemble_stiffness({"bulk": D_plane_stress(Material(E=E, nu=0.0)), name: BilinearCohesiveLaw(K, 30.0, 30.0, GI, GII)})
    y = mesh.nodes[:, 1]
    top = np.flatnonzero(y > y.max() - 1e-9)
    fes.fix_dofs(np.flatnonzero(y < 1e-9), [0, 1])
    fes.fix_dofs(top, [0])
    for n in top:
        fes.add_nodal_force([n], 1, 0.5)
    return float(np.asarray(fes.solve_static()).ravel()[2 * top + 1].mean() / (layers * thick / E))


def law_path(direction, end, n=4000, unload=None):
    """Drive one interface point along a fixed direction; traction and separation along it, energy lost per area."""
    law = CohesiveLaw3D(1e6, 30.0, 60.0, GI, GII, eta=ETA, residual=0.0)
    e = np.array(direction) / np.linalg.norm(direction)
    s = np.linspace(0, end, n)
    if unload:
        s = np.r_[np.linspace(0, unload, n), np.linspace(unload, 0, n // 4), np.linspace(0, end, n)]
    state, T = law.virgin(1), []
    for v in s:
        t, _, state = law.update((v * e)[None], state)
        T.append(float(t[0] @ e))
    return s, np.array(T), float(state[5][0])


def table(name, cols, head, rows):
    (TAB / name).write_text("\\begin{tabular}{%s}\n\\toprule\n%s \\\\\n\\midrule\n%s \\\\\n\\bottomrule\n\\end{tabular}\n" % (cols, head, " \\\\\n".join(" & ".join(r) for r in rows)))


def beam_load(test, G, a):
    """Displacement and load at which the crack of length ``a`` grows."""
    c, C = {"dcb": (12.0, 8 * a ** 3), "mixed": (5.25, (7 * a ** 3 + L ** 3) / 2), "shear": (2.25, (3 * a ** 3 + L ** 3) / 2)}[test]
    P = np.sqrt(G * E * H ** 3 / c) / a
    return P * C / (E * H ** 3), P


START = {"dcb": 25.0, "mixed": 30.0, "shear": 35.0}


def growth(name, after=2.0):
    """Toughness ratio of all steps with at least ``after`` mm of growth, and the averages the tables need."""
    kw, o = CASES[name], case(name)["rows"]
    test = kw.get("test", "dcb")
    g, a = toughness(o, test)
    k = o[1:, 2] > kw.get("a0", START[test]) + after
    ref = {"dcb": GI, "shear": GII, "mixed": GI + (kw.get("g2", GII) - GI) * (3 / 7) ** kw.get("eta", ETA)}[test]
    return dict(G=g[k] / ref, points=o[1:, 6][k].mean(), zone=o[1:, 7][k].mean(), jumps=int(o[-1, 8]), free=(o[-1, 3] - o[-1, 4] - o[-1, 5]) / o[-1, 3], o=o, a=a, g=g / ref, k=k)


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ the parts of the chapter
def part_places():
    """Sketches of the places where delamination starts, and the strain at which a delaminated layer buckles."""
    ply, dark = [pal.PLIES[k] for k in (0, 45, 90, -45)], pal.INK
    fig, axs = plt.subplots(2, 3, figsize=(9.0, 4.8), layout="constrained")
    ax = axs.ravel()

    def band(a, x, lo, hi, n):
        a.fill_between(x, lo, hi, color=ply[n % 4], ec=dark, lw=0.6)

    def crack(a, x, y):
        a.plot(x, y, color=pal.RED, lw=3, solid_capstyle="round")

    def arrow(a, p, q, c=pal.LOAD):
        a.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2, mutation_scale=16))

    x = np.array([0.0, 8.0])
    for i in range(4):
        band(ax[0], x, i, i + 1, i)
    crack(ax[0], [6.0, 8.0], [2, 2]); ax[0].text(8.2, 1.7, "free edge", fontsize=10.5)
    for u in (1.5, 3.5):
        ax[0].plot(u, 2.5 if u > 2 else 1.5, "o", mfc="w", mec=pal.LOAD, mew=1.8, ms=9); ax[0].plot(u, 2.5 if u > 2 else 1.5, ".", color=pal.LOAD, ms=5)
    ax[0].set_title("(a) free edge or hole")

    x = np.linspace(0, 10, 200); s = np.clip((x - 4) / 2.2, 0, 1); drop = 1.2 * (1 - s)
    band(ax[1], x, 0, 1, 0); ax[1].fill_between(x[x <= 5.0], 1, 2.2, color=ply[1], ec=dark, lw=0.6); ax[1].fill_between(x, 1 + np.where(x <= 5, 1.2, 1.2 * np.clip((6.6 - x) / 1.6, 0, 1)), 2 + np.where(x <= 5, 1.2, 1.2 * np.clip((6.6 - x) / 1.6, 0, 1)), color=ply[0], ec=dark, lw=0.6)
    ax[1].fill([5, 6.6, 5], [1, 1, 2.2], color=pal.RESIN_C, ec=dark, lw=0.6)
    crack(ax[1], [2.6, 5.0], [2.2, 2.2]); crack(ax[1], [6.6, 8.2], [1, 1])
    arrow(ax[1], (-0.1, 1.6), (-1.5, 1.6)); arrow(ax[1], (10.1, 1.0), (11.5, 1.0)); ax[1].set_title("(b) ply that ends inside")

    w = np.linspace(0, np.pi / 2, 60)
    for i in range(4):
        r0, r1 = 2.4 + 0.6 * i, 3.0 + 0.6 * i
        X = lambda r: np.r_[-3, -r * np.sin(w[::-1]) * 0 - 0, 0]
        px = np.r_[-3.2, r0 * np.sin(w), r0, r1, r1 * np.sin(w[::-1]), -3.2]
        py = np.r_[r0, r0 * np.cos(w), -1.6, -1.6, r1 * np.cos(w[::-1]), r1]
        ax[2].fill(px, py, color=ply[i % 4], ec=dark, lw=0.6)
    v = np.linspace(0.45, 1.12, 30); crack(ax[2], 3.6 * np.sin(v), 3.6 * np.cos(v))
    arrow(ax[2], (-3.0, 5.0), (-3.0, 6.3)); arrow(ax[2], (5.0, -1.4), (6.3, -1.4)); ax[2].set_title("(c) curved part, bent open")

    x = np.array([0.0, 10.0])
    for i, (lo, hi) in zip((0, 2, 0), ((0, 1), (1, 3), (3, 4))):
        band(ax[3], x, lo, hi, i)
    ax[3].plot([5, 5], [1, 3], color="k", lw=1.6); crack(ax[3], [3.9, 6.1], [3, 3]); crack(ax[3], [3.9, 6.1], [1, 1])
    arrow(ax[3], (-0.1, 2), (-1.5, 2)); arrow(ax[3], (10.1, 2), (11.5, 2)); ax[3].text(5.2, 1.75, "ply crack", fontsize=10.5); ax[3].set_title("(d) crack inside a ply")

    for i in range(5):
        band(ax[4], x, i, i + 1, i)
    for i, half in ((4, 0.7), (3, 1.3), (2, 1.9), (1, 2.5)):
        crack(ax[4], [5 - half, 5 - 0.25], [i, i]); crack(ax[4], [5 + 0.25, 5 + half], [i, i])
        for sg in (-1, 1):
            ax[4].plot([5 + sg * half, 5 + sg * (half + 0.55)], [i, i - 1], color="k", lw=1.1)
    arrow(ax[4], (5, 7.0), (5, 5.1)); ax[4].set_title("(e) impact")

    for i in range(3):
        band(ax[5], x, i, i + 1, i)
    x = np.linspace(0, 10, 300); bump = np.where(abs(x - 5) < 2.6, 0.75 * (1 + np.cos(np.pi * (x - 5) / 2.6)), 0.0)
    band(ax[5], x, 3 + bump, 3.7 + bump, 3); k = abs(x - 5) <= 2.6
    ax[5].plot(x[k], 3 + 0 * x[k], color=pal.RED, lw=2.6); ax[5].plot(x[k], 3 + bump[k], color=pal.RED, lw=2.6)
    arrow(ax[5], (-1.5, 1.8), (-0.1, 1.8)); arrow(ax[5], (11.5, 1.8), (10.1, 1.8)); ax[5].set_title("(f) consequence: buckling")
    for a in ax:
        a.axis("off"); a.title.set_fontsize(12); a.set_aspect("equal")
    lim = ((-1, 11, -0.6, 4.6), (-1.8, 11.8, -1, 4.2), (-4, 7.5, -2.2, 6.6), (-1.8, 11.8, -0.6, 4.6), (-1, 11, -0.4, 7.2), (-1.8, 11.8, -0.4, 5.6))
    for a, q in zip(ax, lim):
        a.set_xlim(q[:2]); a.set_ylim(q[2:])
    save(fig, "ch19_places.pdf")
    t, whole, length = 0.5, 4.0, 40.0
    num("cczBucT", "%g" % t); num("cczBucH", "%g" % whole); num("cczBucL", "%g" % length); num("cczBucEps", "%.2f" % (100 * np.pi ** 2 / 3 * (t / length) ** 2)); num("cczBucRatio", "%.0f" % (whole / t) ** 2)


def part_model():
    """The solved model problem: deformed beam, separation and traction along the interface, and the conditions it must satisfy."""
    f = CACHE / "model.json"
    if not f.exists():
        b = Beam(size=0.25)
        q = b.run(np.linspace(0.1, 2.0, 20), stop=99)
        T, d, D, g = b.f.state[3], b.f.state[4], b.f.state[1], b.f
        inner = np.setdiff1d(np.arange(g.n), np.r_[b.clamp, b.dofs])
        f.write_text(json.dumps(dict(x=b.xi.tolist(), t=T[:, 0].tolist(), d=d[:, 0].tolist(), D=D.tolist(), U=g.U.tolist(), P=q["rows"][-1][1],
                                     rest=float(np.linalg.norm(g.reaction[inner]) / np.linalg.norm(g.reaction[b.dofs])), limit=b.broken, top=float(np.abs(T[:, 1:]).max()))))
    q = json.loads(f.read_text()); x, t, d, D = (np.array(q[k]) for k in ("x", "t", "d", "D"))
    broken, zone = D >= q["limit"], (D > 0) & (D < q["limit"])
    k = np.unique(x.round(6), return_index=True)[1]
    tip, end = x[broken].max(), x[zone].max()
    b, U = Beam(size=0.25), np.array(q["U"]).reshape(-1, 3)
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.7), layout="constrained")
    front = b.x[:, 1] < 1e-9
    top = np.zeros(len(b.x), bool); top[b.f.plus.ravel()] = True
    upper = front & (top | (b.x[:, 2] > H + 1e-9)); lower = front & ~upper
    for side, tone in ((lower, pal.LOWER), (upper, pal.UPPER)):
        i = np.flatnonzero(side); lev = np.unique(b.x[i, 2].round(6))
        rim = [i[abs(b.x[i, 2] - z) < 1e-6] for z in (lev[0], lev[-1])]
        rim = [r[np.argsort(b.x[r, 0])] for r in rim]
        p = b.x[:, [0, 2]] + U[:, [0, 2]]
        ax[0].fill(np.r_[p[rim[0], 0], p[rim[1][::-1], 0]], np.r_[p[rim[0], 1], p[rim[1][::-1], 1]], color=tone, ec=pal.INK, lw=0.8)
    ax[0].axvline(tip, color=pal.RED, lw=1.4); ax[0].text(tip + 0.6, 4.6, "crack tip", color=pal.RED, fontsize=10.5)
    ax[0].plot([25, 25], [-1.3, -0.6], color=GREY, lw=0.8); ax[0].text(24, -2.0, "tip at the start", color=GREY, fontsize=10.5, ha="right")
    ax[0].set(title="Beam at an opening of 2 mm", xlabel="mm", ylabel="mm", ylim=(-2.4, 5.4), xlim=(-2, 62)); ax[0].grid(False); ax[0].axvspan(60, 62, color=pal.STEEL)
    ax[1].axvspan(20, tip, color="0.93"); ax[1].axvspan(tip, end, color="#fbe9d0")
    ax[1].plot(x[k], t[k], "o-", ms=2.5, color=BLUE)
    for a, lab in ((tip - 2.6, "broken"), ((tip + end) / 2, "breaking"), (end + 3.4, "intact")):
        ax[1].text(a, 35.0, lab, fontsize=10.5, ha="center")
    ax[1].axhline(30, color=GREY, ls="--", lw=0.8)
    ax[1].set(title="Traction of the interface", xlabel="position along the beam (mm)", ylabel="opening traction (MPa)", xlim=(tip - 5, end + 7), ylim=(-36, 42))
    save(fig, "ch19_model.pdf")
    num("cczModP", "%.2f" % q["P"]); num("cczModTip", "%.1f" % tip); num("cczModZone", "%.1f" % (end - tip)); num("cczModPts", int(len(np.unique(x[zone].round(6)))))
    num("cczModTmax", "%.1f" % t.max()); num("cczModBroken", sci(max(np.abs(t[broken]).max(), 1e-99), 0)); num("cczModClose", "%.0f" % -t.min()); num("cczModPen", sci(-d.min() * 1e6, 0) if -d.min() * 1e6 < 0.1 else "%.0f" % (-d.min() * 1e6))
    num("cczModRest", sci(q["rest"], 0)); num("cczModN", b.f.n - len(b.clamp) - len(b.dofs)); num("cczModM", int(len(x) // 2))
    g, a = toughness(np.array([[0, 0], [2.0, q["P"]]]), "dcb"); num("cczModG", "%.3f" % g[0])
    print("tip", tip, "end", end, "slide", q["top"])


def part_sharp():
    f = CACHE / "sharp.json"
    if not f.exists():
        f.write_text(json.dumps([[float(v) for v in sharp(ny)] for ny in (6, 12, 24, 48, 96)]))
    q = np.array(json.loads(f.read_text()))
    a = np.cbrt(q[-1, 4] * E * H ** 3 / 8)
    ref = 12 * a ** 2 / (E * H ** 3)
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.7), layout="constrained")
    ax[0].loglog(q[:, 0], q[:, 1], "o-", color=RED, label="finite elements")
    ax[0].loglog(q[:, 0], q[-1, 1] * np.sqrt(q[-1, 0] / q[:, 0]), "--", color=GREY, label=r"slope $-1/2$")
    ax[0].set(title="Stress ahead of the crack tip", xlabel="element size (mm)", ylabel="stress (MPa)")
    ax[1].semilogx(q[:, 0], q[:, 2] * 1e3, "o-", color=BLUE, label="J-integral")
    ax[1].axhline(ref * 1e3, color=GREY, ls="--", label="from the compliance")
    ax[1].set(title="Energy release rate", xlabel="element size (mm)", ylabel=r"$G$ ($10^{-3}$ N/mm)", ylim=(0, 21))
    ax[0].set_yticks([20, 50, 100], ["20", "50", "100"])
    for x in ax:
        x.set_xticks([0.03, 0.1, 0.3], ["0.03", "0.1", "0.3"]); x.minorticks_off(); x.legend(fontsize=10.5)
    save(fig, "ch19_sharp.pdf")
    num("cczSharpCoarse", "%.0f" % q[0, 1]); num("cczSharpFine", "%.0f" % q[-1, 1]); num("cczSharpHCoarse", "%.1f" % q[0, 0]); num("cczSharpHFine", "%.2f" % q[-1, 0])
    num("cczSharpLast", "%.2f" % (q[-1, 1] / q[-2, 1])); num("cczJErrCoarse", "%.0f" % (100 * abs(q[0, 2] / ref - 1))); num("cczJErrFine", "%.2f" % (100 * abs(q[-1, 2] / ref - 1)))
    num("cczBeamErr", "%.0f" % (100 * (ref / (12 * 25 ** 2 / (E * H ** 3)) - 1))); num("cczAeff", "%.1f" % a)


def part_law():
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.7), layout="constrained")
    for d, lab, col in (((1, 0, 0), "opening", BLUE), ((0, 1, 0), "sliding", RED), ((1, 1, 0), "both, equal parts", GOLD)):
        s, T, _ = law_path(d, 0.04)
        ax[0].plot(1e3 * s, T, color=col, label=lab)
    s, T, _ = law_path((1, 0, 0), 0.04, unload=0.008)
    ax[0].plot(1e3 * s[4000:5000], T[4000:5000], ":", color=BLUE, label="unloading and reloading")
    ax[0].set(title="Traction and separation", xlabel=r"separation ($\mu$m)", ylabel="traction (MPa)", xlim=(0, 32), ylim=(0, None))
    ax[0].legend(fontsize=10.5)
    b = np.linspace(0, 1, 50)
    for e, st in ((1.0, ":"), (ETA, "-")):
        ax[1].plot(b, GI + (GII - GI) * b ** e, st, color=GREY, label=r"equation, $\eta=%g$" % e)
    err = []
    for x in np.linspace(0, 1, 6):
        G = law_path((np.sqrt(1 - x), np.sqrt(x), 0), 0.08, n=20000)[2]
        err.append(G / (GI + (GII - GI) * x ** ETA) - 1)
        ax[1].plot(x, G, "o", color=BLUE, label="energy lost by the law" if x == 0 else None)
    ax[1].set(title="Toughness", xlabel=r"share of sliding $\beta$", ylabel="toughness (N/mm)", ylim=(0, None))
    ax[1].legend(fontsize=10.5)
    save(fig, "ch19_law.pdf")
    num("cczLawErr", "%.3f" % (100 * np.abs(err).max()))
    law = CohesiveLaw3D(1e6, 30, 30, GI, GII)
    num("cczDzero", "%.0f" % (1e6 * law.t_n / law.K)); num("cczDf", "%.1f" % (1e3 * 2 * GI / law.t_n))
    d0, df = law.t_n / law.K, 2 * GI / law.t_n
    s99 = d0 / (1 - 0.99 * (1 - d0 / df))
    num("cczAtNN", "%.0f" % (100 * s99 / df)); num("cczTNN", "%.0f" % (100 * (df - s99) / (df - d0)))


def part_theory():
    """Figures of the theory sections: the beam cut at the crack and the stability of the tests; an elastic body that pulls a softening point."""
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.7), layout="constrained", width_ratios=(1.25, 1))
    x = ax[0]; dark = pal.INK
    x.fill([0, 4.2, 4.2, 0], [1.05, 1.05, 2.05, 2.05], color=pal.UPPER, ec=dark); x.fill([0, 4.2, 4.2, 0], [-0.05, -0.05, 0.95, 0.95], color=pal.LOWER, ec=dark)
    x.fill([4.2, 8.4, 8.4, 4.2], [1, 1, 2.05, 2.05], color=pal.UPPER, ec=dark); x.fill([4.2, 8.4, 8.4, 4.2], [-0.05, -0.05, 1, 1], color=pal.LOWER, ec=dark); x.plot([4.2, 8.4], [1, 1], ":", color=dark); x.plot([0, 4.2], [1, 1], color=pal.RED, lw=3)
    x.fill([4.2, 5.2, 5.2, 4.2], [-0.05, -0.05, 2.05, 2.05], color=pal.PLIES[90], ec=dark, lw=0.6); x.text(4.7, 2.2, r"$\mathrm{d}a$", ha="center", fontsize=12)
    for y0, lab in ((1.55, "$M_1$"), (0.45, "$M_2$")):
        x.annotate("", xy=(-0.25, y0 + 0.42), xytext=(-0.25, y0 - 0.42), arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=-0.6", lw=2.2, color=pal.LOAD)); x.text(-1.0, y0, lab, ha="right", va="center", fontsize=12)
    x.annotate("", xy=(8.65, 0.45), xytext=(8.65, 1.55), arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=-0.6", lw=2.2, color=pal.LOAD)); x.text(9.75, 1, "$M_1+M_2$", va="center", fontsize=12)
    x.text(2.1, -0.55, "two arms, $I$ each", ha="center", fontsize=11); x.text(6.8, -0.55, "one beam, $8I$", ha="center", fontsize=11)
    x.set(xlim=(-2.0, 12.8), ylim=(-1.0, 2.7), title="The beam near the crack tip"); x.axis("off")
    a = np.linspace(0.05, 1, 300)
    for f, lab, col in ((lambda a: 0.3 ** 4 / a ** 4, "opening", BLUE), (lambda a: (a / (7 * a ** 3 + 1)) ** 2, "mixed", GOLD), (lambda a: (a / (3 * a ** 3 + 1)) ** 2, "sliding", RED)):
        g = f(a) if lab == "opening" else f(a) / f(a).max()
        ax[1].plot(a, g, color=col, label=lab)
    ax[1].set(title="Held at a fixed displacement", xlabel="crack length $a/L$", ylabel="$G$ (scaled)", ylim=(0, 1.75), xlim=(0, 1)); ax[1].legend(loc="upper right")
    save(fig, "ch19_beams.pdf")

    t, df = 30.0, 1e3 * 2 * GI / 30.0                                                               # MPa, micrometres
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.8), layout="constrained", sharey=True)
    for x, kb, ttl in zip(ax, (3.2, 0.8), ("stiff body: breaks step by step", "soft body: jumps")):
        x.plot([0, 0, df, 45], [0, t, 0, 0], color="k", lw=2, label="law of the interface")
        for v in ((12, 14, 16) if kb > 2 else (24, 31, t / kb)):
            q = np.array([0, v]); x.plot(q, kb * (v - q), color=BLUE, lw=1, label="body, pulled further and further" if v in (12, 24) else None)
            m = t / df; d = (kb * v - t) / (kb - m) if kb * v > t and kb > m else 0.0
            if 0 <= d < df and kb > m:
                x.plot(d, t - m * d, "o", color=RED)
            elif kb * v <= t + 1e-9:
                x.plot(0, min(kb * v, t), "o", color=RED)
        if kb < 2:
            v = t / kb; x.fill([0, df, v], [t, 0, 0], color="#f3d3a2"); x.plot(v, 0, "o", color=RED); x.annotate("", xy=(v - 1, 1.2), xytext=(1.2, t - 0.6), arrowprops=dict(arrowstyle="->", color=RED, connectionstyle="arc3,rad=-0.25")); x.text(18.5, 3.2, "set free", fontsize=11)
        x.set(title=ttl, xlabel=r"separation ($\mu$m)", xlim=(-1, 42), ylim=(0, 36))
    ax[0].set_ylabel("traction (MPa)"); ax[0].legend(loc="upper right")
    save(fig, "ch19_loadline.pdf")
    num("cczSlopeLimit", "%.0f" % (t ** 2 / (2 * GI))); num("cczTwelve", "%.2f" % 12 ** -0.25)


def ordered(first, fraction, n=20000):
    """One point that slides (or opens) by a share of its breaking separation and then opens (or slides) until it breaks: share of sliding in the
    work done, energy lost."""
    law, k = CohesiveLaw3D(1e6, 30.0, 30.0, GI, GII, eta=ETA, residual=0.0), 1 if first == "slide" else 0
    lim = 2 * (GII if k else GI) / 30.0
    a, b = np.zeros(3), np.zeros(3); a[k] = fraction * lim; b[k] = a[k]; b[1 - k] = 0.08
    state, last, T0, A = law.virgin(1), np.zeros(3), np.zeros(3), np.zeros(3)
    for p, q in ((np.zeros(3), a), (a, b)):
        for v in np.linspace(0, 1, n)[1:]:
            d = p + v * (q - p); T, _, state = law.update(d[None], state); A += 0.5 * (T[0] + T0) * (d - last); last, T0 = d, T[0]
    return A[1] / A.sum(), float(state[5][0])


def part_mesh():
    rows, pts, mean, lo, hi = [], [], [], [], []
    for n in CASES:
        if not n.startswith("mesh"):
            continue
        q, kw = growth(n), CASES[n]
        rows.append(["%g" % kw["t"], "%g" % kw["size"], "%.1f" % q["zone"], "%.0f" % q["points"], "%.3f" % q["G"].mean(), "%.3f to %.3f" % (q["G"].min(), q["G"].max()), "%d" % q["jumps"], "%.1f" % max(0.0, 100 * q["free"])])
        pts.append(q["points"]); mean.append(q["G"].mean()); lo.append(q["G"].min()); hi.append(q["G"].max())
    order = sorted(range(len(rows)), key=lambda i: (float(rows[i][0]), -float(rows[i][1])))
    table("ch19_mesh.tex", "rrrrrrrr", "strength & element & breaking zone & points & $G/G_{Ic}$ & range & jumps & energy set \\\\\n(MPa) & (mm) & (mm) & in it & mean & & & free (\\%)", [rows[i] for i in order])
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.9), layout="constrained")
    v, P = beam_load("dcb", GI, np.linspace(26, 38, 100))
    ax[0].plot(v, P, "--", color="k", lw=1.2, label="beam theory", zorder=5)
    for n, col in (("mesh_60_1", RED), ("mesh_60_0.5", GOLD), ("mesh_60_0.25", BLUE)):
        o = case(n)["rows"]
        ax[0].plot(o[:, 0], o[:, 1], color=col, label="%g mm elements" % CASES[n]["size"])
    ax[0].set(title="Load curve, strength 60 MPa", xlabel="opening (mm)", ylabel="load (N/mm)", ylim=(0, None), xlim=(0, None))
    ax[0].legend(fontsize=10.5, loc="lower right")
    pts, mean, lo, hi = map(np.array, (pts, mean, lo, hi))
    ax[1].errorbar(pts, mean, [mean - lo, hi - mean], fmt="o", color=BLUE, ecolor="0.6", capsize=2, ms=4)
    ax[1].axhline(1, color=GREY, ls="--")
    ax[1].set(title="Toughness read from the load curve", xlabel="interface points in the breaking zone", ylabel=r"$G/G_{Ic}$", xscale="log", xticks=[1, 2, 5, 10, 16], xticklabels=["1", "2", "5", "10", "16"])
    ax[1].minorticks_off()
    save(fig, "ch19_mesh.pdf")
    few, many = pts < 1.5, pts > 3.9
    num("cczErrOne", "%.0f" % (100 * (mean[few] - 1).max())); num("cczErrOneMax", "%.0f" % (100 * (hi[few] - 1).max()))
    num("cczErrMany", "%.1f" % (100 * np.abs(mean[many] - 1).max())); num("cczRangeMany", "%.0f" % (100 * np.maximum(hi - 1, 1 - lo)[many].max())); num("cczRangeSeven", "%.0f" % (100 * np.maximum(hi - 1, 1 - lo)[pts > 7].max()))
    for t, s, w in ((15, 0.25, "Low"), (30, 0.25, "Mid"), (60, 0.125, "High")):
        q = growth("mesh_%g_%g" % (t, s))
        num("cczZone" + w, "%.1f" % q["zone"]); num("cczZoneThin" + w, "%.1f" % ((E * GI / t ** 2) ** 0.25 * H ** 0.75)); num("cczZoneBody" + w, "%.0f" % (E * GI / t ** 2)); num("cczPeak" + w, "%.2f" % q["o"][:, 1].max())
    z = [growth("mesh_%g_%g" % (t, s))["zone"] / ((E * GI / t ** 2) ** 0.25 * H ** 0.75) for t, s in ((15, 0.25), (30, 0.25), (60, 0.125))]
    num("cczZoneRatioMin", "%.1f" % min(z)); num("cczZoneRatioMax", "%.1f" % max(z))
    q = growth("mesh_60_0.125"); num("cczFineJumps", q["jumps"]); num("cczFineFree", "%.1f" % max(0, 100 * q["free"]))
    q = growth("mesh_60_1"); num("cczCoarseFree", "%.0f" % (100 * q["free"]))
    last, msg = no_jump(); num("cczNoJump", "%.1f" % last)


def part_tricks():
    base = growth("mesh_30_0.5")
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.9), layout="constrained")
    v, P = beam_load("dcb", GI, np.linspace(26, 38, 100))
    for x in ax:
        x.plot(v, P, "--", color="k", lw=1.2, label="beam theory", zorder=5)
        x.set(xlabel="opening (mm)", ylim=(0, 4.2), xlim=(0, 3))
    for n, lab, col in (("mesh_30_0.5", "none", BLUE), ("visc_0.001", "0.001", GOLD), ("visc_0.01", "0.01", RED)):
        o = case(n)["rows"]; ax[0].plot(o[:, 0], o[:, 1], color=col, label="viscosity " + lab)
    for n, lab, col in (("mesh_30_0.5", r"$10^{-12}$", BLUE), ("residual", r"$10^{-8}$", RED)):
        o = case(n)["rows"]; ax[1].plot(o[:, 0], o[:, 1], color=col, label="stiffness left: " + lab)
    ax[0].set(title="Viscosity", ylabel="load (N/mm)"); ax[1].set(title="Stiffness left after breaking")
    for x in ax:
        x.legend(fontsize=10.5, loc="lower right")
    save(fig, "ch19_tricks.pdf")
    rows = [["0", "%.3f" % base["G"].mean(), str(base["jumps"])]] + [[sci(CASES[n]["viscosity"], 0), "%.3f" % growth(n)["G"].mean(), str(growth(n)["jumps"])] for n in ("visc_0.0001", "visc_0.001", "visc_0.01")]
    table("ch19_visc.tex", "rrr", "viscosity & mean $G/G_{Ic}$ & jumps", rows)
    num("cczViscLimit", sci(30 ** 2 / (2 * 1e6 * GI))); num("cczViscBad", "%.0f" % (100 * growth("visc_0.01")["G"].mean() - 100)); num("cczViscMid", "%.0f" % (100 * growth("visc_0.001")["G"].mean() - 100))
    q = growth("residual"); num("cczResEnd", "%.0f" % (100 * q["G"][-1] - 100)); num("cczResStart", "%.0f" % (100 * q["G"][0] - 100))
    a, w = q["o"][-1, 2], q["o"][-1, 0]
    num("cczResForce", "%.2f" % (1e-8 * 1e6 * w * a * 3 / 8)); num("cczResP", "%.1f" % q["o"][-1, 1]); num("cczResStress", "%.2f" % (1e-2 * w))
    rows = []
    for K, n in ((1e4, "soft_1e4"), (1e5, "soft_1e5"), (1e6, "mesh_30_0.25")):
        q = growth(n); o = q["o"]; ref = growth("mesh_30_0.25")["o"]
        rows.append([sci(K, 0), "%.1f" % (K * H / E), "%.3f" % stack(K), "%.3f" % (o[1, 1] / ref[1, 1]), "%.3f" % q["G"].mean()])
        num("cczStack" + {1e4: "Low", 1e5: "Mid", 1e6: "High"}[K], "%.0f" % (100 * stack(K) - 100)); num("cczStackErr", sci(max(abs(stack(k) / (1 + 5 / 6 * E / (k * 0.25)) - 1) for k in (1e4, 1e5, 1e6)), 0))
    table("ch19_stiff.tex", "rrrrr", "$k$ & $kh/E$ & stretch of & initial load & mean \\\\\n(N/mm$^3$) & & the column & of the beam & $G/G_{Ic}$", rows)


def part_modes():
    fig, ax = plt.subplots(1, 3, figsize=(9.4, 2.4), layout="constrained")
    for x, (n, ttl) in zip(ax, (("mesh_30_0.25", "opening"), ("mixed", "mixed"), ("shear", "sliding"))):
        b = Beam(**CASES[n]); U = case(n)["U"].reshape(-1, 3)
        front = np.flatnonzero(b.x[:, 1] < 1e-9); mag = 1.0 if n == "shear" else 1.5
        p = b.x[front][:, [0, 2]] + mag * U[front][:, [0, 2]]
        D = np.zeros(len(b.x)); D[b.lo.ravel()] = b.f.state[1]
        for lev in np.unique(b.x[front, 2].round(6)):
            for side in ((b.lo, b.f.plus) if abs(lev - H) < 1e-9 else (None,)):
                k = np.flatnonzero(abs(b.x[front, 2] - lev) < 1e-6) if side is None else np.flatnonzero(np.isin(front, side) | ((abs(b.x[front, 2] - lev) < 1e-6) & False))
                k = k[np.argsort(p[k, 0])]; x.plot(*p[k].T, color=pal.INK, lw=1.2 if lev in (0, H, 2 * H) else 0.4)
        lev = np.unique(b.x[front, 2].round(6)); up = np.isin(front, b.f.plus)
        row = lambda z, k=slice(None): (lambda i: p[i[np.argsort(p[i, 0])]])(np.flatnonzero((abs(b.x[front, 2] - z) < 1e-6) & k))
        for lo, hi, tone in ((row(lev[0]), row(H, ~up), pal.LOWER), (row(H, up), row(lev[-1]), pal.UPPER)):
            x.fill(*np.r_[lo, hi[::-1]].T, color=tone, lw=0, zorder=0)
        x.set(title=ttl, aspect="equal", xlabel="mm", xlim=(-3, 63), yticks=[]); x.grid(False); x.axvspan(60, 63, color=pal.STEEL)
    save(fig, "ch19_tests.pdf")
    rows = []
    for n, lab, b in (("mesh_30_0.25", "opening", 0), ("mixed", "mixed", 3 / 7), ("shear", "sliding", 1), ("same", "mixed, equal toughnesses", 3 / 7)):
        q = growth(n); w = case(n)["work"]
        rows.append([lab, "%.2f" % b, "--" if n[0] == "m" and n != "mixed" else "%.2f" % (w[1] / sum(w)), "%.3f" % (GI if n == "same" else GI + (GII - GI) * b ** ETA), "%.3f" % q["G"].mean(), "%.1f" % q["zone"]])
    rows[0][2] = "0.00"
    table("ch19_modes.tex", "lrrrrr", "test & share $\\beta$, & share $\\beta$ in & toughness & mean & breaking \\\\\n & beam theory & the zone & (N/mm) & $G/G_c$ & zone (mm)", rows)
    num("cczMixLow", "%.0f" % (100 - 100 * growth("mixed")["G"].mean())); w = case("mixed")["work"]; num("cczMixWork", "%.2f" % (w[1] / sum(w)))
    num("cczSameErr", "%.0f" % (100 * abs(growth("same")["G"].mean() - 1))); num("cczShearErr", "%.1f" % (100 * abs(growth("shear")["G"].mean() - 1))); num("cczDcbErr", "%.1f" % (100 * abs(growth("mesh_30_0.25")["G"].mean() - 1)))
    num("cczShearZone", "%.0f" % growth("shear")["zone"])
    s = case("history")["share"]
    d = np.sqrt(s[:, 0] + np.maximum(s[:, 1], 0) ** 2)
    b = s[:, 0] / np.maximum(d, 1e-30) ** 2
    k = (s[:, 2] > 0) & (s[:, 2] < 1 - 1e-9)
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.9), layout="constrained")
    ax[0].plot(1e3 * d[k], b[k], "o-", color=BLUE, ms=4, label="point 3 mm ahead of the first tip")
    ax[0].axhline(3 / 7, color=GREY, ls="--", label="beam theory")
    ax[0].set(title="One point of the beam", xlabel=r"separation of the point ($\mu$m)", ylabel=r"share of sliding $\beta$", ylim=(0, 1.02)); ax[0].legend(fontsize=10.5)
    z = np.linspace(0, 1, 50); ax[1].plot(z, GI + (GII - GI) * z ** ETA, color=GREY, label="constant share")
    curves = {f: np.array([ordered(f, q, 4000) for q in np.linspace(0, 0.98, 25)]) for f in ("slide", "open")}
    ax[1].plot(*curves["slide"].T, color=BLUE, label="slides first, then opens"); ax[1].plot(*curves["open"].T, color=RED, label="opens first, then slides")
    got = growth("mixed")["G"].mean() * (GI + (GII - GI) * (3 / 7) ** ETA)
    ax[1].plot(case("mixed")["work"][1] / case("mixed")["work"].sum(), got, "s", color="k", ms=7, label="mixed test of the beam")
    ax[1].set(title="The order matters", xlabel="share of sliding in the work", ylabel="energy lost (N/mm)", ylim=(0, None), xlim=(0, 1)); ax[1].legend(fontsize=10.5, loc="upper left")
    save(fig, "ch19_share.pdf")
    for f, nm in (("slide", "Slide"), ("open", "Open")):
        c = curves[f][np.argsort(curves[f][:, 0])]; num("cczOrder" + nm, "%.2f" % np.interp(3 / 7, c[:, 0], c[:, 1]))
    num("cczShareFirst", "%.2f" % b[k][0]); num("cczShareLast", "%.2f" % b[k][-1])
    num("cczMixGiven", "%.2f" % (growth("mixed")["G"].mean() * (GI + (GII - GI) * (3 / 7) ** ETA))); num("cczMixEnd", "%.2f" % (GI + (GII - GI) * b[k][-1] ** ETA)); num("cczMixGlobal", "%.2f" % (GI + (GII - GI) * (3 / 7) ** ETA)); num("cczMixTheory", "%.2f" % (3 / 7))


def part_jump():
    q = growth("unstable"); o, a, g = q["o"], q["a"], q["g"]
    i = int(np.argmax(np.diff(a)))
    w = o[i + 2, 0]; aa = np.linspace(a[i], a[i + 1], 4000)
    P = w * 2 * E * H ** 3 / (3 * aa ** 3 + L ** 3)
    free = np.sum((2.25 * (P * aa) ** 2 / (E * H ** 3) - GII)[1:] * np.diff(aa))
    bal = o[:, 3] - o[:, 4] - o[:, 5]
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.9), layout="constrained")
    al = np.linspace(20, 57, 300); v, Pl = beam_load("shear", GII, al)
    ax[0].plot(v, Pl, "--", color="k", lw=1.2, label="beam theory, growing crack")
    ax[0].plot(o[:, 0], o[:, 1], "o-", ms=2.5, color=BLUE, label="computed")
    ax[0].set(title="Load curve", xlabel="displacement (mm)", ylabel="load (N/mm)", xlim=(0, 6.5), ylim=(0, 19)); ax[0].legend(fontsize=10.5, loc="upper left")
    for col, lab, c in ((3, "work of the load", "0.3"), (4, "stored", BLUE), (5, "used by the crack", RED)):
        ax[1].plot(o[:, 0], o[:, col], color=c, label=lab)
    ax[1].plot(o[:, 0], bal, color=GOLD, label="set free")
    ax[1].set(title="Energy", xlabel="displacement (mm)", ylabel="energy (N mm/mm)"); ax[1].legend(fontsize=10.5)
    save(fig, "ch19_jump.pdf")
    num("cczJumpAt", "%.2f" % w); num("cczJumpFrom", "%.0f" % a[i]); num("cczJumpTo", "%.0f" % a[i + 1]); num("cczJumpFree", "%.2f" % (bal[i + 2] - bal[i + 1])); num("cczJumpTheory", "%.2f" % free)
    num("cczJumpAfter", "%.1f" % (100 * np.abs(g[i + 1:] - 1).max())); num("cczJumpBal", "%.2f" % abs(bal[i + 1])); num("cczJumpCount", q["jumps"])


def part_3d():
    import curved_fronts as cf
    res = {n: cf.compute(n) for n in cf.CASES}
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.7), layout="constrained")
    for n, col, lab in (("dcb, 0.375 mm", RED, r"$\nu=0.3$"), ("dcb, nu = 0", GREY, r"$\nu=0$")):
        y, x = res[n]["front"]; ax[0].plot(np.r_[-y[::-1], y], np.r_[x[::-1], x] - x.max(), "o-", ms=2.5, color=col, label=lab)
    ax[0].set(title="Front of the beam", xlabel="across the width (mm)", ylabel="behind the front (mm)", ylim=(-3, 0.5)); ax[0].legend(fontsize=10.5)
    ax[1].axhline(cf.circle_theory(), color=GREY, ls="--", label="thin-plate theory")
    for n, col in (("circle, 1 mm elements", BLUE), ("circle, 0.75 mm", RED)):
        ax[1].plot(res[n]["radius"], res[n]["P"], color=col, label=n.split(", ")[1].replace(" elements", "") + " elements")
    ax[1].set(title="Circular delamination", xlabel="radius (mm)", ylabel="load (N)", ylim=(0, None)); ax[1].legend(fontsize=10.5)
    q = res["circle, 0.75 mm"]; p, d = q["points"], q["damage"]
    ax[2].scatter(np.r_[p[:, 0], -p[:, 0], p[:, 0], -p[:, 0]], np.r_[p[:, 1], p[:, 1], -p[:, 1], -p[:, 1]], c=np.tile(d, 4), s=3, cmap="magma_r", rasterized=True)
    ax[2].set(title="Its area at the end", aspect="equal", xlabel="mm", ylabel="mm", xlim=(-30, 30), ylim=(-30, 30)); ax[2].grid(False); ax[2].set_facecolor("#fcfdbf")
    save(fig, "ch19_fronts.pdf")
    for n, k in (("dcb, 0.375 mm", "Fine"), ("dcb, 0.5 mm elements", "Coarse")):
        q = res[n]; s = q["v"] >= 2.2; num("cczWide" + k + "Lo", "%.3f" % (q["P"][s] / cf.dcb_theory(q["v"][s], stiff=cf.E / (1 - cf.NU ** 2))).mean()); num("cczWide" + k + "Hi", "%.3f" % (q["P"][s] / cf.dcb_theory(q["v"][s])).mean())
    f = res["dcb, 0.375 mm"]["front"][1]; num("cczFrontLag", "%.1f" % (f[0] - f[-1])); f = res["dcb, nu = 0"]["front"][1]; num("cczFrontFlat", "%.1f" % (f.max() - f.min())); num("cczFlatJumps", int(res["dcb, nu = 0"]["jumped"]))
    P = [res[n]["P"].max() for n in ("circle, 1 mm elements", "circle, 0.75 mm")]
    num("cczCircTheory", "%.0f" % cf.circle_theory()); num("cczCircFine", "%.0f" % P[1]); num("cczCircLow", "%.1f" % (100 - 100 * P[1] / cf.circle_theory())); num("cczCircMesh", "%.1f" % (100 * abs(P[0] / P[1] - 1))); num("cczCircR", "%.0f" % res["circle, 0.75 mm"]["radius"][-1])


def listings():
    """Run the listings of the chapter in one namespace and store what they print."""
    tex = BOOK / "chapters" / "ch19.tex"
    if not tex.exists():
        return
    space = {}
    for label, body in re.findall(r"\\begin\{lstlisting\}\[caption=.*?label=\{lst:cz-(\w+)\}\]\n(.*?)\\end\{lstlisting\}", tex.read_text(), re.S):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(body, label, "exec"), space)
        (TAB / ("ch19_lst_%s.txt" % label)).write_text(out.getvalue())
        print(label, out.getvalue())


def main():
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(case, CASES))
    for part in (part_places, part_theory, part_model, part_sharp, part_law, part_mesh, part_tricks, part_modes, part_jump, part_3d, listings):
        part(); print(part.__name__, flush=True)
    num("cczMachine", "%s, NumPy %s" % (platform.system(), np.__version__))
    (TAB / "numbers_ch19.tex").write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % kv for kv in NUM.items()))
    print("wrote", len(NUM), "macros")


if __name__ == "__main__":
    main()
