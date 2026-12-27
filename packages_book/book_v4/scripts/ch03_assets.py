# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch03_assets.py -- figures, tables and number macros of Chapter 3 (linear continua and structural elements), version 4.

Grown out of the version 3 script: the same tests of the elements, plus the false shear energy of the four-node element, the locking of the plate
against a hand formula, the zero-energy patterns, convergence orders on a problem with a known solution, and a wall under water pressure whose shear
force is known from equilibrium.  Helpers of fea_engine/tests are imported.  The mesh pictures are in materials_meshes.py (ch03).  The macros
ck..., cs..., cd... and cecEB..., cecTimo... still come from the small scripts of version 3.
Writes figures/ch03_*.pdf, tables/ch03_*.tex, tables/numbers_ch03.tex.  Run from the repository root (about one minute):
    PYTHONPATH=fea_engine/src python packages_book/book_v4/scripts/ch03_assets.py [exp_wall ...]
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import os
import sys
import platform
import warnings
import importlib.util
import numpy as np
import scipy.linalg as sl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
BOOK = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(BOOK, "..", ".."))
TESTS = os.path.join(ROOT, "fea_engine", "tests")
sys.path.insert(0, TESTS)
FIG, TAB = os.path.join(BOOK, "figures"), os.path.join(BOOK, "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
sys.path.insert(0, HERE)
import palette as pal                                                    # sketches; plots keep the four colours below
from ch17_assets import BLUE, GOLD, GREY, RED                            # also sets the figure style of version 4


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight"); plt.close(fig)


def bare(ax, title=None):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    if title:
        ax.set_title(title)


def arr(ax, p, q, color=None, lw=2.2, style="-|>", **kw):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle=style, color=color or pal.INK, lw=lw, mutation_scale=kw.pop("size", 16), shrinkA=0, shrinkB=0), **kw)


NUM = {}


def num(k, v):
    NUM[k] = v


def sci(x):
    if x == 0:
        return "0"
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


from fea_engine import (FESystem, Material, D_solid3d, D_plane_stress, Quad4Laplace, Quad4MindlinPlate, Shell4MITC,   # noqa: E402
                        Beam2DEulerBernoulli, Beam2DReissner, Hex8Solid3D, Hex8SolidBbar, Hex20Solid3D, convergence as cv)
from fea_engine.geometry import generate_mesh                                                                        # noqa: E402
from fea_engine.material import EI_beam, Section, D_mindlin_plate, D_shell                                           # noqa: E402
from fea_engine.mesh import Mesh, rectangle_mesh, box_mesh                                                           # noqa: E402
from fea_engine import mesh as meshlib                                                                               # noqa: E402

T = load(os.path.join(TESTS, "test_benchmarks_convergence.py"), "bench_helpers")
HM = load(os.path.join(TESTS, "hex_meshes.py"), "hex_meshes")


# ------------------------------------------------------------------------------------------ patch tests
def exp_patch():
    classes = list(T.ELEMENTS)
    rows = []
    for cls in classes:
        u, s = T._patch(cls)
        rows.append((cls.__name__, u, s))
        print(f"patch {cls.__name__}: {u:.1e} {s:.1e}", flush=True)
    # Hex8SolidBbar: same mesh as Hex8Solid3D
    try:
        T.ELEMENTS.append(Hex8SolidBbar)
        u, s = T._patch(Hex8SolidBbar)
        rows.insert(5, (Hex8SolidBbar.__name__, u, s))
        print(f"patch Hex8SolidBbar: {u:.1e} {s:.1e}", flush=True)
    except Exception as e:                                   # report instead of hiding
        print("patch Hex8SolidBbar failed:", repr(e), flush=True)
    finally:
        T.ELEMENTS.remove(Hex8SolidBbar) if Hex8SolidBbar in T.ELEMENTS else None
    with open(os.path.join(TAB, "ch03_patch.tex"), "w") as fh:
        fh.write("\\begin{tabular}{lrr}\n\\toprule\nelement & displacement error & stress error \\\\\n\\midrule\n")
        for n, u, s in rows:
            fh.write(f"\\code{{{n}}} & {sci(u)} & {sci(s)} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    num("cecPatchWorst", sci(max(max(r[1], r[2]) for r in rows)))
    num("cecPatchCount", str(len(rows)))


# ------------------------------------------------------------------------------------------ pure bending
def exp_bending():
    res = {}
    for cls, ns_ in [(T.Quad4PlaneStress, [4, 8, 16, 32]), (T.Tri3PlaneStress, [4, 8, 16, 32]),
                     (T.Quad8PlaneStress, [4, 8]), (T.Tri6PlaneStress, [4, 8])]:
        r = np.array([T._bending_ratio(n, cls) for n in ns_])
        res[cls.__name__] = (ns_, r)
        print(f"bending {cls.__name__}: {r}", flush=True)
    hand = [1 / (1 + 0.5 / max(1, n // 4) ** 2) for n in (4, 8, 16, 32)]; num("cecBendHandDiff", sci(np.abs(np.array(hand) / res["Quad4PlaneStress"][1] - 1).max())); global BEND; BEND = (res, hand)
    q4 = res["Quad4PlaneStress"][1]; t3 = res["Tri3PlaneStress"][1]
    num("cecBendQuadFour", f"{q4[0]:.3f}"); num("cecBendQuadThirtytwo", f"{q4[-1]:.3f}")
    num("cecBendTriFour", f"{t3[0]:.3f}"); num("cecBendTriThirtytwo", f"{t3[-1]:.3f}")
    num("cecBendQuadEightErr", sci(max(abs(res["Quad8PlaneStress"][1] - 1))))
    num("cecBendTriSixErr", sci(max(abs(res["Tri6PlaneStress"][1] - 1))))
    h = 1.0 / np.array(res["Quad4PlaneStress"][0][1:])
    num("cecBendQuadOrder", f"{cv.observed_order(h, np.abs(1 - q4[1:])):.1f}")


# ------------------------------------------------------------------------------------------ locking of hexahedra
def cantilever_ratio(cls, nu, dims, quadratic=False):
    L3, h, w, P = 1.0, 0.05, 0.05, -1000.0
    mesh = box_mesh(L3, w, h, *dims)
    if quadratic:
        mesh = HM.hex20_from_hex8(mesh)
    mat = Material(E=2.1e11, nu=nu, rho=7850.0)
    tip = mesh.nodes_on_plane(axis=0, value=L3)
    fix = mesh.nodes_on_plane(axis=0, value=0.0)
    c = tip[np.argmin(np.abs(mesh.nodes[tip, 1] - w / 2) + np.abs(mesh.nodes[tip, 2] - h / 2))]
    s = FESystem(mesh, cls())
    s.assemble_stiffness(D_solid3d(mat))
    s.add_nodal_force(tip, dof_index=2, total_force=P)
    s.fix_dofs(fix, [0, 1, 2])
    U = s.solve_static()
    return U[3 * c + 2] / (P * L3 ** 3 / (3 * mat.E * w * h ** 3 / 12)), s.n_dof


def exp_locking():
    rows = []
    for cls, dims, quad in [(Hex8Solid3D, (20, 4, 4), False), (Hex8SolidBbar, (20, 4, 4), False), (Hex20Solid3D, (10, 2, 2), True)]:
        r3, nd = cantilever_ratio(cls, 0.3, dims, quad)
        r5, _ = cantilever_ratio(cls, 0.4999, dims, quad)
        rows.append((cls.__name__, "x".join(map(str, dims)), nd, r3, r5))
        print(f"locking {cls.__name__} {dims}: {r3:.4f} {r5:.4f}", flush=True)
    with open(os.path.join(TAB, "ch03_locking.tex"), "w") as fh:
        fh.write("\\begin{tabular}{lrrrr}\n\\toprule\nelement & mesh & dofs & $\\nu=0.3$ & $\\nu=0.4999$ \\\\\n\\midrule\n")
        for n, m, nd, a, b in rows:
            fh.write(f"\\code{{{n}}} & ${m.replace('x', chr(92) + 'times ')}$ & {nd} & {a:.3f} & {b:.3f} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    names = {"Hex8Solid3D": "HexPlain", "Hex8SolidBbar": "HexBbar", "Hex20Solid3D": "HexTwenty"}
    for n, m, nd, a, b in rows:
        num(f"cecLock{names[n]}A", f"{a:.2f}"); num(f"cecLock{names[n]}B", f"{b:.2f}")


# ------------------------------------------------------------------------------------------ beams
def exp_plate():
    mat = Material(E=2.1e11, nu=0.3, rho=7850.0)
    h, L, W, P = 0.01, 1.0, 0.2, -1000.0
    Db, Ds = D_mindlin_plate(mat, h)
    D_sh = D_shell(mat, h)
    Dpl = mat.E * h ** 3 / (12 * (1 - mat.nu ** 2))
    ref = P * L ** 3 / (3 * Dpl * W)                    # strip of plate rigidity: an approximate reference (no anticlastic effect, no shear)
    rows = []
    for nx in (4, 8, 16, 32, 64):
        ny = max(2, nx // 4)
        mesh = rectangle_mesh(L, W, nx, ny)
        left = mesh.nodes_on_plane(axis=0, value=0.0); tip = mesh.nodes_on_plane(axis=0, value=L)
        out = []
        for integ in ("sri", "full"):
            s = FESystem(mesh, Quad4MindlinPlate())
            s.assemble_stiffness((Db, Ds), integration=integ)
            s.fix_dofs(left, [0, 1, 2]); s.add_nodal_force(tip, 0, P)
            out.append(s.solve_static()[3 * tip[0]] / ref)
        nodes3 = np.column_stack([mesh.nodes, np.zeros(len(mesh.nodes))])
        ms = Mesh(nodes3, mesh.elements, dim=3)
        sh = FESystem(ms, Shell4MITC(), sparse=False)
        sh.assemble_stiffness(D_sh); sh.fix_dofs(left, [0, 1, 2, 3, 4, 5]); sh.add_nodal_force(tip, 2, P)
        out.append(sh.solve_static()[6 * tip[0] + 2] / ref)
        rows.append((nx, *out))
        print(f"plate nx={nx}: sri {out[0]:.4f} full {out[1]:.4f} mitc {out[2]:.4f}", flush=True)
    with open(os.path.join(TAB, "ch03_plate.tex"), "w") as fh:
        fh.write("\\begin{tabular}{rrrr}\n\\toprule\nelements along $L$ & \\code{Quad4MindlinPlate} (SRI) & same, full integration & \\code{Shell4MITC} \\\\\n\\midrule\n")
        for nx, a, b, c in rows:
            fh.write(f"{nx} & {a:.3f} & {b:.3f} & {c:.3f} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    guess = [1 / (1 + 5 / 6 * (1 - mat.nu) / 2 * (L / q[0] / h) ** 2) for q in rows]; num("cecPlateHand", ", ".join(f"{q[1] * g:.3f}" for q, g in zip(rows, guess))); num("cecPlateHandWorst", f"{100 * max(abs(q[1] * g / q[2] - 1) for q, g in zip(rows, guess)):.0f}"); num("cecPlateHandFour", f"{1 / guess[0]:.0f}")
    res, hand = BEND; fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.0), layout="constrained"); a = ax[0]
    for name, col, mk in (("Quad8PlaneStress", GOLD, "D"), ("Tri6PlaneStress", GREY, "s"), ("Quad4PlaneStress", BLUE, "o"), ("Tri3PlaneStress", RED, "^")):
        a.semilogx(*res[name], mk + "-", color=col, mfc="none" if mk == "D" else col, ms=9 if mk == "D" else 6, label=name.replace("PlaneStress", ""))
    a.semilogx((4, 8, 16, 32), hand, "k+", ms=13, mew=1.6, label="Quad4 by hand"); a.set_xticks([4, 8, 16, 32], ["4", "8", "16", "32"]); a.minorticks_off(); a.set(xlabel="elements along the beam", ylabel="deflection / exact", title="Plane beam in pure bending", ylim=(0, 1.08)); a.legend(loc="lower right")
    a = ax[1]; n = [q[0] for q in rows]; a.semilogx(n, [q[1] for q in rows], "o-", color=BLUE, label="one point for shear"); a.semilogx(n, [q[2] for q in rows], "^-", color=RED, label="full integration"); a.semilogx(n, [q[1] * g for q, g in zip(rows, guess)], "k+", ms=13, mew=1.6, label="full, by hand"); a.set_xticks(n, [str(v) for v in n]); a.minorticks_off(); a.set(xlabel="elements along the strip", title="Thin strip of plate elements", ylim=(0, 1.2)); a.legend(loc="center left"); save(fig, "ch03_bending.pdf")
    num("cecPlateSriFine", f"{rows[-1][1]:.3f}"); num("cecPlateFullCoarse", f"{rows[0][2]:.3f}")
    num("cecPlateFullFine", f"{rows[-1][2]:.3f}"); num("cecPlateShellFine", f"{rows[-1][3]:.3f}")
    num("cecPlateSriCoarse", f"{rows[0][1]:.3f}"); num("cecPlateShellCoarse", f"{rows[0][3]:.3f}")
    num("cecPlateRatioFS", f"{rows[-1][3] / rows[-1][1]:.4f}")
    num("cecPlateRefine", str(rows[-1][0] // rows[0][0])); num("cecPlateStiffFactor", f"{round(1 / rows[0][2], -1):.0f}")   # mesh ratio; about 1/(full-integration ratio) at 4 elements


# ------------------------------------------------------------------------------------------ element table
def exp_table():
    from fea_engine import elements as el
    rows = []
    for fam, names in [
                       ("plane", ["Tri3PlaneStress", "Tri6PlaneStress", "Quad4PlaneStress", "Quad8PlaneStress"]),
                       ("solid", ["Tet4Solid3D", "Tet10Solid3D", "Hex8Solid3D", "Hex8SolidBbar", "Hex20Solid3D"]),
                       ("beam", ["Beam2DEulerBernoulli", "Beam2DReissner", "Beam3DEulerBernoulli"]),
                       ("plate/shell", ["Quad4MindlinPlate", "Shell4MITC"])]:
        for n in names:
            c = getattr(el, n)
            rows.append((fam, n, c.n_nodes, c.dofs_per_node, c.gauss_order))
    with open(os.path.join(TAB, "ch03_elements.tex"), "w") as fh:
        fh.write("\\begin{tabular}{llrrr}\n\\toprule\nfamily & element & nodes & dofs per node & \\code{gauss\\_order} \\\\\n\\midrule\n")
        for fam, n, nn, dp, g in rows:
            fh.write(f"{fam} & \\code{{{n}}} & {nn} & {dp} & {g} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    print("elements", rows, flush=True)


# ------------------------------------------------------------------------------------------ sketches
def fig_places():
    """Three structures in which the choice of the element decides."""
    P = matplotlib.patches; fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.5), layout="constrained"); a = ax[0]
    a.add_patch(plt.Rectangle((-2.5, -2.2), 5, 4.4, fc=pal.PLATE, ec="none")); c = [np.array([1.62 * np.cos(t), 1.62 * np.sin(t)]) for t in np.radians((90, 210, 330))]
    for q in c:
        a.add_patch(plt.Circle(q, 1.18, fc="white", ec=pal.INK))
    tri = [0.62 * np.array([np.cos(t), np.sin(t)]) for t in np.radians((270, 30, 150))]; a.add_patch(plt.Polygon(tri, fc=pal.UPPER, ec=pal.INK)); m = (tri[0] + tri[1]) / 2; n = m / np.linalg.norm(m)
    for q in (-0.22, 0.0, 0.22):
        s = m + q * np.array([-n[1], n[0]]) * 1.2; arr(a, s * 0.25, s * 0.95, pal.LOAD, 1.8, size=11)
    a.text(0, 1.75, "dry", ha="center"); a.annotate("wall under\nwater pressure", 1.12 * m, (1.55, -1.85), ha="center", va="center", color=pal.RED, arrowprops=dict(arrowstyle="-|>", color=pal.RED), bbox=dict(fc="w", ec="none", alpha=0.9)); a.set(xlim=(-2.5, 2.5), ylim=(-2.3, 2.3), aspect="equal", title="(a) concrete cells, from above")
    a = ax[1]; x = np.linspace(0, 1, 60); f = lambda x, y: (0.2 + 3.6 * x + 1.1 * y, 0.3 + 1.0 * np.sin(np.pi * x) + 1.5 * y)
    a.fill(np.r_[f(x, 0)[0], f(x[::-1], 1)[0]], np.r_[f(x, 0)[1], f(x[::-1], 1)[1]], color=pal.UPPER, ec=pal.INK)
    for y in (0.2, 0.5, 0.8):
        a.plot(*f(x, y), color=pal.LOWER, lw=6, solid_capstyle="butt"); a.plot(*f(x, y), color=pal.INK, lw=0.6)
    a.text(2.5, 3.35, "metres wide,\nmillimetres thick", ha="center", va="center"); a.set(xlim=(0, 5.1), ylim=(-0.1, 4.0), title="(b) thin stiffened skin")
    a = ax[2]
    for i in range(5):
        a.add_patch(plt.Rectangle((0.5, 0.5 + 0.55 * i), 3.6, 0.18, fc=pal.STEEL, ec=pal.INK))
        if i < 4:
            y = 0.68 + 0.55 * i; s = np.linspace(-1, 1, 30); b = 0.13 * (1 - s ** 2); a.fill(np.r_[0.5 - b, 4.1 + b[::-1]], np.r_[y + 0.185 * (s + 1), y + 0.185 * (s[::-1] + 1)], color=pal.LOWER, ec=pal.INK)
    for x_ in (1.1, 2.3, 3.5):
        arr(a, (x_, 3.75), (x_, 2.95), pal.LOAD, 2.4)
    a.text(2.3, 0.12, "rubber between steel plates", ha="center", va="center"); a.set(xlim=(0, 4.6), ylim=(-0.1, 4.0), title="(c) bearing: rubber keeps its volume"); [q.axis("off") for q in ax]; save(fig, "ch03_places.pdf")


def fig_strain():
    """Stretch, shear, rotation: numbers from the displacement gradient."""
    a0 = 0.25; G = (("stretch", [[a0, 0], [0, 0]]), ("simple shear", [[0, a0], [0, 0]]), ("rotation: no strain", [[0, -a0], [a0, 0]]), ("pure shear", [[0, a0 / 2], [a0 / 2, 0]])); fig, ax = plt.subplots(1, 4, figsize=(9.8, 3.3), layout="constrained"); C = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
    for a, (name, g), col in zip(ax, G, (pal.UPPER, pal.LOWER, pal.PLATE, pal.PLIES[90])):
        g = np.array(g, float); e, w = (g + g.T) / 2, (g[1, 0] - g[0, 1]) / 2; q = C + C @ g.T; a.fill(*q.T, color=col, ec=pal.INK, alpha=0.95); a.plot(*np.r_[C, C[:1]].T, "--", color=pal.INK)
        for p, s in zip(C, q):
            if np.linalg.norm(s - p) > 1e-9:
                arr(a, p, s, pal.RED, 1.8, size=11)
        a.set(xlim=(-0.35, 1.35), ylim=(-0.62, 1.35), aspect="equal", title=name); a.axis("off"); a.text(0.5, -0.12, "$\\varepsilon_x=%.2f$, $\\gamma_{xy}=%.2f$" % (e[0, 0], 2 * e[0, 1]), ha="center", va="top"); a.text(0.5, -0.36, "turn $\\omega=%.3f$" % w if abs(w) not in (0, 0.25) else "turn $\\omega=%.2f$" % w, ha="center", va="top")
    save(fig, "ch03_strain.pdf")


def fig_stress():
    """Stress components on a cube, tension test, plane stress and plane strain."""
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.7), layout="constrained", width_ratios=[1.05, 1, 1.1]); a = ax[0]; o = np.array([0.42, 0.34]); q = lambda x, y, z: np.array([x, y]) + z * o * np.array([-1, -1]) + np.array([0.42, 0.34])
    a.add_patch(plt.Polygon([q(0, 0, 1), q(1, 0, 1), q(1, 1, 1), q(0, 1, 1)], fc=pal.UPPER, ec=pal.INK)); a.add_patch(plt.Polygon([q(1, 0, 1), q(1, 0, 0), q(1, 1, 0), q(1, 1, 1)], fc="#2f86b5", ec=pal.INK)); a.add_patch(plt.Polygon([q(0, 1, 1), q(1, 1, 1), q(1, 1, 0), q(0, 1, 0)], fc="#9ad4ef", ec=pal.INK))
    cx, cy, cz = q(1, 0.5, 0.5), q(0.5, 1, 0.5), q(0.5, 0.5, 1); arr(a, cx, cx + [0.55, 0], pal.LOAD, 2.6); arr(a, cy, cy + [0, 0.55], pal.LOAD, 2.6); arr(a, cz, cz - 1.35 * o, pal.LOAD, 2.6); a.text(*(cx + [0.6, 0]), "$\\sigma_x$", va="center"); a.text(*(cy + [0.05, 0.5]), "$\\sigma_y$"); a.text(*(cz - 1.35 * o - [0.05, 0.16]), "$\\sigma_z$", ha="center")
    arr(a, cx + [0, -0.05], cx + [0, 0.4], pal.RED, 2, size=12); a.text(*(cx + [0.07, 0.3]), "$\\sigma_{xy}$", color=pal.RED); arr(a, cy + [-0.05, 0], cy + [0.4, 0], pal.RED, 2, size=12); a.text(*(cy + [0.45, 0.02]), "$\\sigma_{xy}$", color=pal.RED, va="bottom"); a.set(xlim=(-0.75, 2.1), ylim=(-0.65, 2.0), aspect="equal", title="Stress on a small cube"); a.axis("off")
    a = ax[1]; a.add_patch(plt.Rectangle((-0.7, -0.35), 1.4, 0.7, fc="none", ec=pal.INK, ls="--")); a.add_patch(plt.Rectangle((-0.95, -0.27), 1.9, 0.54, fc=pal.LOWER, ec=pal.INK, alpha=0.95)); arr(a, (0.95, 0), (1.5, 0), pal.LOAD, 2.6); arr(a, (-0.95, 0), (-1.5, 0), pal.LOAD, 2.6); a.text(1.5, 0.12, "$\\sigma$", ha="right"); a.text(0, 0.62, "longer by $\\varepsilon=\\sigma/E$", ha="center"); a.text(0, -0.7, "thinner by $\\nu\\,\\varepsilon$", ha="center"); a.set(xlim=(-1.6, 1.6), ylim=(-1.2, 1.2), aspect="equal", title="Tension test"); a.axis("off")
    a = ax[2]; a.add_patch(plt.Polygon([(0, 1.35), (1.3, 1.35), (1.7, 1.75), (0.4, 1.75)], fc=pal.PLATE, ec=pal.INK)); a.add_patch(plt.Rectangle((0, 1.28), 1.3, 0.07, fc="#2f8f7a", ec=pal.INK)); a.add_patch(plt.Polygon([(1.3, 1.28), (1.7, 1.68), (1.7, 1.75), (1.3, 1.35)], fc="#2f8f7a", ec=pal.INK)); arr(a, (1.55, 1.52), (2.0, 1.52), pal.LOAD, 2.2, size=12); arr(a, (0.12, 1.52), (-0.33, 1.52), pal.LOAD, 2.2, size=12); a.text(2.1, 1.5, "plane stress:\n$\\sigma_z=0$", va="center")
    a.add_patch(plt.Polygon([(0, 0.0), (0.5, 0.0), (1.7, 0.75), (1.2, 0.75)], fc=pal.PLIES[90], ec=pal.INK)); a.add_patch(plt.Polygon([(0, -0.5), (0.5, -0.5), (0.5, 0), (0, 0)], fc=pal.LEVER, ec=pal.INK)); a.add_patch(plt.Polygon([(0.5, -0.5), (1.7, 0.25), (1.7, 0.75), (0.5, 0)], fc="#9a78cf", ec=pal.INK)); arr(a, (0.25, 0.6), (0.25, 0.02), pal.LOAD, 2.2, size=12); a.text(2.1, 0.1, "plane strain:\n$\\varepsilon_z=0$", va="center"); a.set(xlim=(-0.4, 3.6), ylim=(-0.7, 2.0), aspect="equal", title="Two dimensions"); a.axis("off"); save(fig, "ch03_stress.pdf")


def fig_equilibrium():
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.6), layout="constrained"); a = ax[0]; a.add_patch(plt.Rectangle((0, 0), 2.4, 1.1, fc=pal.UPPER, ec=pal.INK)); arr(a, (0, 0.55), (-0.9, 0.55), pal.LOAD, 2.8); arr(a, (2.4, 0.55), (3.3, 0.55), pal.LOAD, 2.8); a.text(-0.5, 0.75, "$N$", ha="center"); a.text(3.3, 0.75, "$N+N'\\,\\mathrm{d}x$", ha="center")
    for x in (0.25, 0.85, 1.45):
        arr(a, (x, 0.3), (x + 0.5, 0.3), pal.RED, 1.8, size=12)
    a.text(1.2, 0.62, "load $q\\,\\mathrm{d}x$", ha="center"); arr(a, (0, -0.25), (2.4, -0.25), pal.INK, 1.2, "<->"); a.text(1.2, -0.52, "$\\mathrm{d}x$", ha="center"); a.set(xlim=(-1.3, 4.2), ylim=(-1.0, 1.7), aspect="equal", title="Slice of the bar"); a.axis("off")
    a = ax[1]; a.add_patch(plt.Rectangle((0, 0), 1.7, 1.7, fc=pal.LOWER, ec=pal.INK)); arr(a, (0, 0.85), (-0.8, 0.85), pal.LOAD, 2.8); arr(a, (1.7, 0.85), (2.5, 0.85), pal.LOAD, 2.8); arr(a, (0.35, 1.85), (1.35, 1.85), pal.LOAD, 2.8); arr(a, (1.35, -0.15), (0.35, -0.15), pal.LOAD, 2.8); arr(a, (0.5, 0.85), (1.2, 0.85), pal.RED, 2.4); a.text(0.85, 1.0, "$b_x$", color=pal.RED, ha="center"); a.text(-0.9, 0.85, "$\\sigma_x$", ha="right", va="center"); a.text(2.6, 0.85, "$\\sigma_x+\\frac{\\partial\\sigma_x}{\\partial x}\\mathrm{d}x$", va="center", fontsize=14); a.text(1.45, 1.95, "$\\sigma_{xy}+\\frac{\\partial\\sigma_{xy}}{\\partial y}\\mathrm{d}y$", va="center", fontsize=14); a.text(1.45, -0.2, "$\\sigma_{xy}$", va="center"); a.set(xlim=(-1.6, 4.6), ylim=(-0.55, 2.35), aspect="equal", title="Block: forces along $x$"); a.axis("off"); save(fig, "ch03_equil.pdf")


BAR = dict(L=1.0, EA=1.0e6, q=2.0e3, P=1.0e3)


def bar_solution(ne=4):
    L, EA, q, P = (BAR[k] for k in ("L", "EA", "q", "P")); h = L / ne; K = np.zeros((ne + 1, ne + 1)); f = np.zeros(ne + 1)
    for e in range(ne):
        K[e:e + 2, e:e + 2] += EA / h * np.array([[1, -1], [-1, 1]]); f[e:e + 2] += q * h / 2
    f[-1] += P; u = np.zeros(ne + 1); u[1:] = np.linalg.solve(K[1:, 1:], f[1:]); return np.linspace(0, L, ne + 1), u, K, f


def fig_bar():
    L, EA, q, P = (BAR[k] for k in ("L", "EA", "q", "P")); fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.3), layout="constrained", width_ratios=[1.35, 1, 1]); a = ax[0]
    a.add_patch(plt.Rectangle((-0.18, -0.35), 0.18, 1.0, fc=pal.STEEL, ec=pal.INK)); a.add_patch(plt.Rectangle((0, 0), 2.4, 0.3, fc=pal.UPPER, ec=pal.INK)); arr(a, (2.4, 0.15), (3.0, 0.15), pal.LOAD, 2.8); a.text(2.75, 0.32, "$P$", ha="center")
    for x in np.linspace(0.1, 1.9, 5):
        arr(a, (x, 0.45), (x + 0.38, 0.45), pal.RED, 1.8, size=11)
    a.text(1.2, 0.58, "load $q$ per length", ha="center"); arr(a, (0, -0.15), (2.4, -0.15), pal.INK, 1.2, "<->"); a.text(1.2, -0.38, "$L$", ha="center"); a.set(xlim=(-0.3, 3.2), ylim=(-0.75, 1.05), title="Bar, clamped on the left"); a.axis("off"); x = np.linspace(0, L, 50)
    a = ax[1]; a.fill_between(x, 0, (P + q * (L - x)) / 1e3, color=pal.LOWER, alpha=0.6); a.plot(x, (P + q * (L - x)) / 1e3, color=BLUE); a.set(xlabel="$x$ (m)", title="Force $N$ (kN)", ylim=(0, 3.4)); a = ax[2]; a.plot(x, (P * x + q * (L * x - x ** 2 / 2)) / EA * 1e3, color=BLUE); a.set(xlabel="$x$ (m)", title="Displacement $u$ (mm)", ylim=(0, 2.3)); save(fig, "ch03_bar.pdf")


def fig_weak():
    """Virtual work as areas; residuals of the strong and the weak form for four linear elements."""
    L, EA, q, P = (BAR[k] for k in ("L", "EA", "q", "P")); X, u, K, f = bar_solution(); x = np.linspace(0, 1, 100); fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.7), layout="constrained")
    a = ax[0]; N, qq = 1 + 0.5 * (1 - x), 0.5; a.fill_between(x, 0, N * 2 * x, color=pal.LOWER, ec=pal.INK, label="stresses: 7/6"); a.fill_between(x, 0, qq * x ** 2, color=pal.UPPER, ec=pal.INK, label="load $q$: 1/6"); a.set(xlabel="$x/L$", title="Work per length", ylim=(0, 3.4)); a.legend(loc="upper left")
    a = ax[1]; a.plot([0, 1], [-q / 1e3] * 2, color=BLUE); a.text(0.5, -1.75, "inside: $-q$", ha="center"); s = -np.diff(np.diff(u) / np.diff(X)) * EA
    for xi, v in zip(X[1:-1], s):
        arr(a, (xi, 0), (xi, 2.2), pal.RED, 2.4)
    a.axhline(0, color="k", lw=0.8); a.text(0.5, 2.5, "point forces of %.0f N" % s[0], ha="center", color=pal.RED); a.set(xlabel="$x$ (m)", ylabel="kN/m", title="Strong form: not zero", ylim=(-3, 3.4)); a = ax[2]; sc = P + q * L; bad = (K @ (0.85 * u) - f)[1:] / sc; ok = (K @ u - f)[1:] / sc
    a.bar(np.arange(1, 5) - 0.18, ok, 0.34, color=BLUE, label="finite elements"); a.bar(np.arange(1, 5) + 0.18, bad, 0.34, color=RED, label="wrong function"); a.axhline(0, color="k", lw=0.8); a.set_xticks(range(1, 5), ["$N_%d$" % i for i in range(2, 6)]); a.set(xlabel="tested with", title="Weak form: zero", ylim=(-0.075, 0.045)); a.legend(loc="upper left"); save(fig, "ch03_strongweak.pdf")


def fig_map():
    """Reference square, its image, and one shape function."""
    fig = plt.figure(figsize=(9.8, 3.7), layout="constrained"); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1.25]); N = lambda r, s: np.array([(1 - r) * (1 - s), (1 + r) * (1 - s), (1 + r) * (1 + s), (1 - r) * (1 + s)]) / 4; X = np.array([[0, 0], [2.2, 0.35], [2.0, 1.9], [0.3, 1.5]]); g = 1 / np.sqrt(3); G = [(-g, -g), (g, -g), (g, g), (-g, g)]
    a = fig.add_subplot(gs[0]); a.fill([-1, 1, 1, -1], [-1, -1, 1, 1], color=pal.UPPER, ec=pal.INK); arr(a, (0, 0), (0.75, 0), pal.INK, 1.6); arr(a, (0, 0), (0, 0.75), pal.INK, 1.6); a.text(0.75, 0.08, "$\\xi$"); a.text(0.08, 0.7, "$\\eta$"); b = fig.add_subplot(gs[1]); b.fill(*X.T, color=pal.LOWER, ec=pal.INK)
    for v in np.linspace(-1, 1, 5):
        for q in (np.array([N(v, w) @ X for w in (-1, 1)]), np.array([N(w, v) @ X for w in (-1, 1)])):
            b.plot(*q.T, color=pal.INK, lw=0.6)
        a.plot([v, v], [-1, 1], color=pal.INK, lw=0.6); a.plot([-1, 1], [v, v], color=pal.INK, lw=0.6)
    for r_, s in G:
        a.plot(r_, s, "x", color=pal.RED, ms=10, mew=2.5); b.plot(*(N(r_, s) @ X), "x", color=pal.RED, ms=10, mew=2.5)
    for i, (p, q) in enumerate(zip([(-1, -1), (1, -1), (1, 1), (-1, 1)], X)):
        a.plot(*p, "o", color=pal.INK, ms=8); a.text(1.2 * p[0], 1.2 * p[1], str(i + 1), ha="center", va="center"); b.plot(*q, "o", color=pal.INK, ms=8); d = q - X.mean(0); b.text(*(q + 0.2 * d / np.linalg.norm(d)), str(i + 1), ha="center", va="center")
    a.set(xlim=(-1.4, 1.4), ylim=(-1.4, 1.4), aspect="equal", title="Reference element"); a.axis("off"); b.set(xlim=(-0.4, 2.6), ylim=(-0.4, 2.3), aspect="equal", title="Element in the mesh"); b.axis("off"); c = fig.add_subplot(gs[2], projection="3d"); r_ = np.linspace(-1, 1, 15); R, S = np.meshgrid(r_, r_)
    c.plot_surface(R, S, N(R, S)[2], cmap=matplotlib.colors.LinearSegmentedColormap.from_list("s", pal.SIZES), edgecolor=pal.INK, lw=0.4); c.set(title="Shape function $N_3$", xticks=[-1, 1], yticks=[-1, 1], zticks=[0, 1]); c.set_xlabel("$\\xi$", labelpad=-6); c.set_ylabel("$\\eta$", labelpad=-6); c.view_init(28, -125); save(fig, "ch03_map.pdf")


def fig_assembly():
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.7), layout="constrained", width_ratios=[1.35, 1]); a = ax[0]
    for x, col, e in ((0, pal.UPPER, "element 1"), (2, pal.LOWER, "element 2")):
        a.add_patch(plt.Rectangle((x, 0), 2, 2, fc=col, ec=pal.INK)); a.text(x + 1, 1, e, ha="center", va="center")
    for x, y, n in ((0, 0, 1), (2, 0, 2), (4, 0, 3), (0, 2, 4), (2, 2, 5), (4, 2, 6)):
        a.plot(x, y, "o", color=pal.FRAME if n in (2, 5) else pal.INK, ms=11); a.text(x, y + (0.28 if y else -0.32), str(n), ha="center", va="center", color=pal.FRAME if n in (2, 5) else pal.INK)
    a.set(xlim=(-0.4, 4.4), ylim=(-0.6, 2.6), aspect="equal", title="Two elements share nodes 2 and 5"); a.axis("off"); a = ax[1]; e1, e2 = {1, 2, 5, 4}, {2, 3, 6, 5}
    for i in range(1, 7):
        for j in range(1, 7):
            k1, k2 = i in e1 and j in e1, i in e2 and j in e2; a.add_patch(plt.Rectangle((j, -i), 1, 1, fc=pal.PINK if k1 and k2 else pal.UPPER if k1 else pal.LOWER if k2 else "white", ec=pal.INK, lw=0.8))
        a.text(i + 0.5, 0.25, str(i), ha="center"); a.text(0.75, -i + 0.5, str(i), ha="center", va="center")
    a.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=c, ec=pal.INK, label=l) for c, l in ((pal.UPPER, "element 1"), (pal.LOWER, "element 2"), (pal.PINK, "sum of both"), ("white", "zero"))], loc="center left", bbox_to_anchor=(0.98, 0.5)); a.set(xlim=(0.4, 7.2), ylim=(-6.2, 0.7), aspect="equal", title="Global matrix, by nodes"); a.axis("off"); save(fig, "ch03_assembly.pdf")


def fig_lock():
    """False shear of the four-node element in bending: shapes, and the energy from the package against the formula."""
    D = D_plane_stress(Material(E=1.0, nu=0.3, rho=1.0)); el = T.Quad4PlaneStress(); X = lambda b: np.array([[-b, -1], [b, -1], [b, 1], [-b, 1.0]]); ratio = []
    for b in (1, 2, 4, 8, 16):
        u = np.zeros(8); u[::2] = X(b)[:, 0] * X(b)[:, 1]; ratio.append(0.5 * u @ el.stiffness(X(b), D) @ u / (0.5 * 4 * b / 3))
    f = lambda b: (1 + (1 - 0.3) / 2 * b ** 2) / (1 - 0.09); num("cecFalseDiff", sci(max(abs(r_ / f(b) - 1) for r_, b in zip(ratio, (1, 2, 4, 8, 16))))); num("cecFalseTen", f"{f(10):.0f}")
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.6), layout="constrained", width_ratios=[1, 1, 1.15]); k = 0.33; s = np.linspace(-1, 1, 40); b = 1.5; m = lambda x, y, curved: (x - k * x * y, y * (1 + 0) + (k * x ** 2 / 2 - k * b ** 2 / 2 if curved else 0))
    for a, cv_, col, name in ((ax[0], True, pal.UPPER, "What the beam does"), (ax[1], False, pal.PINK, "What the element can do")):
        e = [m(b * s, -1 + 0 * s, cv_), m(b + 0 * s, s, cv_), m(b * s[::-1], 1 + 0 * s, cv_), m(-b + 0 * s, s[::-1], cv_)]; a.fill(np.concatenate([q[0] for q in e]), np.concatenate([q[1] for q in e]), color=col, ec=pal.INK)
        for v in np.linspace(-1, 1, 5):
            a.plot(*m(b * s, v + 0 * s, cv_), color=pal.INK, lw=0.6); a.plot(*m(b * v + 0 * s, s, cv_), color=pal.INK, lw=0.6)
        for x, y in ((-b, -1), (b, -1), (b, 1), (-b, 1)):
            a.plot(*m(x, y, cv_), "o", color=pal.INK, ms=7)
        a.set(xlim=(-2.2, 2.2), ylim=(-2.0, 1.45), aspect="equal", title=name); a.axis("off"); a.text(0, -1.55, "right angles stay right" if cv_ else "corners are sheared", ha="center", va="top", color=pal.INK if cv_ else pal.RED)
    a = ax[2]; q = np.geomspace(1, 16, 50); a.loglog(q, f(q), color="k", lw=1.2, label="by hand"); a.loglog((1, 2, 4, 8, 16), ratio, "o", color=RED, label="Quad4PlaneStress"); a.axhline(1, ls=":", color=GREY); a.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"]); a.minorticks_off(); a.set(xlabel="length / height of the element", title="Energy needed / exact"); a.legend(loc="upper left"); save(fig, "ch03_shearlock.pdf")


# ------------------------------------------------------------------------------------------ zero-energy patterns
def exp_modes():
    D = D_plane_stress(Material(E=1.0, nu=0.3, rho=1.0)); X = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]); one = type("One", (T.Quad4PlaneStress,), {"gauss_order": 1}); K2, K1 = T.Quad4PlaneStress().stiffness(X, D), one().stiffness(X, D); w, V = np.linalg.eigh(K2); w1 = np.linalg.eigvalsh(K1); num("cecRankTwo", int((w > 1e-10).sum())); num("cecRankOne", int((w1 > 1e-10).sum()))
    c = X - 0.5; pat = [np.r_[[c[i, 0] * c[i, 1] * 4 for i in range(4)]]]; hg = [np.zeros(8), np.zeros(8)]; hg[0][::2] = [1, -1, 1, -1]; hg[1][1::2] = [1, -1, 1, -1]; e2, e1 = [h @ K2 @ h for h in hg], [abs(h @ K1 @ h) for h in hg]; num("cecHourFull", f"{e2[0] / 8:.2f}"); num("cecHourOne", sci(max(e1)) if max(e1) > 1e-17 else "0"); print("modes", w.round(3), w1.round(3), e2, e1)
    rot = np.array([[-q[1], q[0]] for q in c]).ravel(); th = 0.35; R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); turn = (c @ R.T - c).ravel(); st = [np.array([[q[0], 0] for q in c]).ravel(), np.array([[0, q[1]] for q in c]).ravel(), np.array([[q[1], q[0]] for q in c]).ravel()]
    items = [("move", np.tile([0.3, 0], 4), pal.STEEL, "0", "0"), ("move", np.tile([0, 0.3], 4), pal.STEEL, "0", "0"), ("turn", turn, pal.STEEL, "0", "0")] + [(n, 0.55 * q, pal.UPPER, "yes", "yes") for n, q in zip(("stretch", "stretch", "shear"), st)] + [("bend", 0.17 * h, pal.PINK, "yes", "0") for h in hg]
    fig, ax = plt.subplots(2, 4, figsize=(9.8, 4.7), layout="constrained")
    for a, (name, d, col, two, onep) in zip(ax.ravel(), items):
        q = X + d.reshape(-1, 2); a.fill(*q.T, color=col, ec=pal.INK); a.plot(*np.r_[X, X[:1]].T, "--", color=pal.INK, lw=1); a.set(xlim=(-0.5, 1.5), ylim=(-0.75, 1.4), aspect="equal", title=name); a.axis("off"); a.text(0.5, -0.4, "energy: %s | %s" % (two, onep), ha="center", va="top", color=pal.RED if two != onep else pal.INK)
    save(fig, "ch03_modes.pdf")


# ------------------------------------------------------------------------------------------ beams (as ch03_beams.py of version 3)
def exp_beams():
    E, nu, L, P, b = 210e9, 0.3, 1.0, 1000.0, 0.1; G = E / (2 * (1 + nu))

    def tip(n, A, I, full=False):
        if full:                                                          # two-point rule for the shear, linear functions: locks
            K = np.zeros((2 * n + 2,) * 2); h = L / n
            for e in range(n):
                k = np.zeros((4, 4)); Bb = np.array([0, -1 / h, 0, 1 / h]); k += E * I * h * np.outer(Bb, Bb)
                for g in (-1 / 3 ** 0.5, 1 / 3 ** 0.5):
                    Bs = np.array([-1 / h, -(1 - g) / 2, 1 / h, -(1 + g) / 2]); k += G * A * h / 2 * np.outer(Bs, Bs)
                K[2 * e:2 * e + 4, 2 * e:2 * e + 4] += k
            f = np.zeros(2 * n + 2); f[-2] = P; return np.linalg.solve(K[2:, 2:], f[2:])[-2]
        x = np.linspace(0, L, n + 1); s = FESystem(Mesh(nodes=np.c_[x, 0 * x], elements=np.c_[np.arange(n), np.arange(1, n + 1)], dim=1), Beam2DReissner()); s.fix_dofs([0], ["ux", "uy", "rz"]); s.assemble_stiffness((E, G, A, I, 1.0)); s.add_nodal_force([n], "uy", P); return s.solve_static().component("uy", nodes=[n])[0]
    lds = np.array([2, 3, 5, 10, 20, 50, 100, 300, 1000.0]); rows = []
    for ld in lds:
        h = L / ld; A, I = b * h, b * h ** 3 / 12; ex = P * L ** 3 / (3 * E * I) + P * L / (G * A); rows.append((tip(8, A, I) / ex, P * L ** 3 / (3 * E * I) / ex, tip(8, A, I, True) / ex, 1 / (1 + G * A * (L / 8) ** 2 / (12 * E * I))))
    rows = np.array(rows); h = L / 3; A, I = b * h, b * h ** 3 / 12; ex = P * L ** 3 / (3 * E * I) + P * L / (G * A); st = cv.run_study(lambda n: tip(n, A, I), [2, 4, 8, 16], exact=ex); num("cecBeamFull", f"{rows[6, 2]:.4f}"); num("cecBeamFullHand", f"{rows[6, 3]:.4f}"); print("beams", rows.round(4).tolist(), st.order)
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.9), layout="constrained"); a = ax[0]; a.semilogx(lds, rows[:, 0], "o-", color=BLUE, label="Beam2DReissner"); a.semilogx(lds, rows[:, 1], "s--", color=GOLD, label="without shear"); a.semilogx(lds, rows[:, 2], "^-", color=RED, label="shear at two points"); a.set(xlabel="length / depth", ylabel="deflection / exact", title="From thick to thin, 8 elements", ylim=(0, 1.1)); a.legend(loc="center right")
    a = ax[1]; a.loglog(1 / np.array(st.h) if False else [2, 4, 8, 16], st.errors / abs(ex), "o-", color=BLUE); a.set_xticks([2, 4, 8, 16], ["2", "4", "8", "16"]); a.minorticks_off(); a.set(xlabel="elements", ylabel="relative error", title="Beam2DReissner, length / depth = 3: order %.1f" % st.order); save(fig, "ch03_beams.pdf")


# ------------------------------------------------------------------------------------------ convergence orders
def exp_orders():
    """Unit square with a known smooth solution and the body force that belongs to it."""
    from fea_engine.elements.base import gauss_product
    E, nu = 1.0, 0.3; D = D_plane_stress(Material(E=E, nu=nu, rho=1.0)); p = np.pi; ue = lambda x, y: np.array([np.sin(p * x) * np.cos(p * y), np.cos(p * x) * np.sin(p * y) + x * y]); c, G = E / (1 - nu ** 2), E / (2 * (1 + nu))
    ge = lambda x, y: np.array([p * np.cos(p * x) * np.cos(p * y), p * np.cos(p * x) * np.cos(p * y) + x, -2 * p * np.sin(p * x) * np.sin(p * y) + y])
    S, C = np.sin, np.cos; body = lambda x, y: np.array([-(c * (-p * p * S(p * x) * C(p * y) + nu * (-p * p * S(p * x) * C(p * y) + 1)) + G * (-2 * p * p * S(p * x) * C(p * y) + 1)), -(G * (-2 * p * p * C(p * x) * S(p * y)) + c * (-p * p * C(p * x) * S(p * y) - nu * p * p * C(p * x) * S(p * y)))])
    tri_q = [((0.445948490915965, 0.445948490915965), 0.111690794839005), ((0.10810301816807, 0.445948490915965), 0.111690794839005), ((0.445948490915965, 0.10810301816807), 0.111690794839005), ((0.091576213509771, 0.091576213509771), 0.054975871827661), ((0.816847572980459, 0.091576213509771), 0.054975871827661), ((0.091576213509771, 0.816847572980459), 0.054975871827661)]; out = {}
    for cls, col, mk in ((T.Tri3PlaneStress, RED, "^"), (T.Quad4PlaneStress, BLUE, "o"), (T.Tri6PlaneStress, GREY, "s"), (T.Quad8PlaneStress, GOLD, "D")):
        e = cls(); tri = e.quadrature_family == "simplex"; rule = [(q, w) for q, w in tri_q] if tri else [(tuple(q), w) for q, w in zip(*gauss_product(4, 2))]; er = []
        for n in (4, 8, 16, 32):
            m = rectangle_mesh(1.0, 1.0, n, n); m = T._to_tris(m) if tri else m; m = T._quadratic_mesh(m, cls) if e.n_nodes in (6, 8) else m; f = FESystem(m, cls(), thickness=1.0); f.assemble_stiffness(D, thickness=1.0); X = m.nodes; bd = np.flatnonzero((np.abs(X - 0.5) > 0.5 - 1e-9).any(axis=1)); F = np.zeros(2 * len(X))
            for q in m.elements:
                for z, w in rule:
                    N = np.asarray(e.shape_and_derivs(z)[0]); J = e.B_matrix(z, X[q])[1]; x = N @ X[q]; F[2 * q] += N * body(*x)[0] * J * w; F[2 * q + 1] += N * body(*x)[1] * J * w
            u = np.zeros(2 * len(X)); u[np.c_[2 * bd, 2 * bd + 1].ravel()] = ue(*X[bd].T).T.ravel(); fr = np.setdiff1d(np.arange(2 * len(X)), np.c_[2 * bd, 2 * bd + 1].ravel()); K = f.K.toarray() if hasattr(f.K, "toarray") else np.asarray(f.K); u[fr] = np.linalg.solve(K[np.ix_(fr, fr)], F[fr] - K[fr] @ u); a = b = a0 = b0 = 0.0
            for q in m.elements:
                d = np.c_[2 * q, 2 * q + 1].ravel()
                for z, w in rule:
                    N = np.asarray(e.shape_and_derivs(z)[0]); B, J = e.B_matrix(z, X[q]); x = N @ X[q]; a += w * J * ((N @ u[d].reshape(-1, 2) - ue(*x)) ** 2).sum(); a0 += w * J * (ue(*x) ** 2).sum(); t = D @ (B @ u[d] - ge(*x)); b += w * J * t @ t; t = D @ ge(*x); b0 += w * J * t @ t
            er.append((np.sqrt(a / a0), np.sqrt(b / b0)))
        er = np.array(er); o = np.log2(er[-2] / er[-1]); out[cls.__name__] = (er, o, col, mk); print("orders", cls.__name__, er.tolist(), o)
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.0), layout="constrained")
    for name, (er, o, col, mk) in out.items():
        for k in (0, 1):
            ax[k].loglog((4, 8, 16, 32), er[:, k], mk + "-", color=col, label="%s: %.1f" % (name.replace("PlaneStress", ""), o[k]))
        num("cecOrd" + {"Tri3": "TriThree", "Quad4": "QuadFour", "Tri6": "TriSix", "Quad8": "QuadEight"}[name.replace("PlaneStress", "")] + "U", f"{o[0]:.1f}"); num("cecOrd" + {"Tri3": "TriThree", "Quad4": "QuadFour", "Tri6": "TriSix", "Quad8": "QuadEight"}[name.replace("PlaneStress", "")] + "S", f"{o[1]:.1f}")
    for a, s in zip(ax, ("displacement", "stress")):
        a.set_xticks([4, 8, 16, 32], ["4", "8", "16", "32"]); a.minorticks_off(); a.set(xlabel="elements per side", title="Error of the " + s); a.legend(title="order", loc="lower left")
    ax[0].set_ylabel("relative error"); save(fig, "ch03_orders.pdf")


# ------------------------------------------------------------------------------------------ wall under water pressure
WALL = dict(span=4.0, t=0.5, p=0.6, block=1.0, height=1.5, E=30e3, nu=0.2)          # m, MPa; half of the wall is meshed


def wall_mesh(n, name="Quad4PlaneStress"):
    """``n`` elements through the wall, square; the wall runs into a thick block that is held at its back."""
    w = WALL; h = w["t"] / n; nx, nb, ny, j0 = (round(v / h) for v in (w["span"] / 2, w["block"], w["height"], (w["height"] - w["t"]) / 2)); ids, nodes, el = {}, [], []

    def node(i, j):
        if (i, j) not in ids:
            ids[i, j] = len(nodes); nodes.append((i * h, (j - j0) * h))
        return ids[i, j]
    for i in range(nx + nb):
        for j in range(ny):
            if i >= nx or j0 <= j < j0 + n:
                el.append([node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)])
    m = Mesh(nodes=np.array(nodes), elements=np.array(el), dim=2); cls = getattr(T, name); m = T._to_tris(m) if name.startswith("Tri") else m; return T._quadratic_mesh(m, cls) if cls().n_nodes in (6, 8) else m


def wall_run(n, name):
    """Solve; returns unknowns, reaction / pressure, deflection, and the shear force from the stresses in every column of elements at both edges and in the middle."""
    from fea_engine.material import D_plane_strain
    w = WALL; m = wall_mesh(n, name); e = getattr(T, name)(); D = D_plane_strain(Material(E=w["E"], nu=w["nu"], rho=1.0)); X = m.nodes; h = w["t"] / n; f = FESystem(m, e, thickness=1.0); f.assemble_stiffness(D, thickness=1.0); f.fix_dofs(np.flatnonzero(X[:, 0] < 1e-9), [0]); back = np.flatnonzero(X[:, 0] > X[:, 0].max() - 1e-9); f.fix_dofs(back, [0, 1])
    top = np.flatnonzero((np.abs(X[:, 1] - w["t"]) < 1e-9) & (X[:, 0] < w["span"] / 2 + 1e-9)); top = top[np.argsort(X[top, 0])]; F = np.zeros(f.n_dof); k = 2 if e.n_nodes in (6, 8) else 1; q = np.array([1, 4, 1]) / 6 if k == 2 else np.array([0.5, 0.5])
    for i in range(0, len(top) - 1, k):
        F[2 * top[i:i + k + 1] + 1] -= w["p"] * h * q
    f.F[:] = F; U = np.asarray(f.solve_static()).ravel(); K = f.K; R = np.asarray(K @ U).ravel() - F; rows = []

    def local(c, P):
        if len(c) in (4, 8):
            lo, hi = c[:4].min(0), c[:4].max(0); return 2 * (P - lo) / (hi - lo) - 1
        z = np.linalg.solve(np.c_[c[1] - c[0], c[2] - c[0]], P - c[0]); return z if z.min() > -1e-9 and z.sum() < 1 + 1e-9 else None
    for i in range(round(w["span"] / 2 / h)):
        x0 = i * h; col = [q for q in m.elements if X[q, 0].min() > x0 - 1e-9 and X[q, 0].max() < x0 + h + 1e-9]; V = []
        for s in (1e-7, 0.5, 1 - 1e-7):
            tot = 0.0
            for q in col:
                c = X[q]; lo, hi = c[:, 1].min(), c[:, 1].max()
                for g in (-1 / 3 ** 0.5, 1 / 3 ** 0.5):
                    z = local(c, np.array([x0 + s * h, 0.5 * (lo + hi) + 0.5 * g * (hi - lo)]))
                    if z is not None:
                        tot += 0.5 * (hi - lo) * (D @ e.B_matrix(tuple(z), c)[0] @ U[np.c_[2 * q, 2 * q + 1].ravel()])[2]
            V.append(-tot)
        rows.append([x0, *V])
    rows = np.array(rows); rows[:, 1:] *= np.sign(rows[-1, 2]); mid = int(np.argmin(np.hypot(X[:, 0], X[:, 1]))); return f.n_dof, R[2 * back + 1].sum() / (w["p"] * w["span"] / 2), -U[2 * mid + 1] * 1e3, rows


def exp_wall():
    w = WALL; V = w["p"] * w["span"] / 2; tab = []; keep = {}
    for name in ("Tri3PlaneStress", "Quad4PlaneStress", "Quad8PlaneStress"):
        for n in (1, 2, 4, 8) if "8" not in name else (1, 2, 4):
            nd, re, de, q = wall_run(n, name); keep[name, n] = q; h = w["t"] / n; face, inside = q[-1, 3] / V, q[-1, 2] / (w["p"] * (w["span"] / 2 - h / 2)); k = int(round((w["span"] / 2 - w["t"]) / h)); dist = q[k - 1, 3] / (w["p"] * (w["span"] / 2 - w["t"])); mean = (q[-1, 1:] @ [1, 4, 1]) / 6 / (w["p"] * (w["span"] / 2 - h / 2)); tab.append([name, n, nd, de, re, face, dist, mean]); print("wall", tab[-1])
    with open(os.path.join(TAB, "ch03_wall.tex"), "w") as fh:
        fh.write("\\begin{tabular}{@{}lrrrrrrr@{}}\n\\toprule\nelement & \\shortstack[r]{through\\\\the wall} & unknowns & \\shortstack[r]{deflection\\\\(mm)} & \\shortstack[r]{forces at\\\\the nodes} & \\shortstack[r]{stress at\\\\the corner} & \\shortstack[r]{stress $0.5$ m\\\\before it} & \\shortstack[r]{stress, mean of\\\\last element} \\\\\n\\midrule\n")
        for a, n, nd, de, re, fa, di, me in tab:
            fh.write(f"\\code{{{a}}} & {n} & {nd} & {de:.2f} & {re:.3f} & {fa:.2f} & {di:.2f} & {me:.3f} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    get = {(a, n): r_ for a, n, *r_ in tab}; q1 = get["Quad4PlaneStress", 1]; num("cecWallV", f"{V:.1f}"); num("cecWallFaceMax", f"{max(r_[5] for r_ in tab):.1f}"); num("cecWallLow", f"{min(r_[6] for r_ in tab):.2f}"); num("cecWallFaceOne", f"{q1[3]:.1f}"); num("cecWallFaceEight", f"{get['Quad4PlaneStress', 8][3]:.2f}"); num("cecWallQuadEight", f"{get['Quad8PlaneStress', 4][3]:.2f}"); num("cecWallReact", sci(max(abs(r_[4] - 1) for r_ in tab))); num("cecWallMean", sci(max(abs(r_[7] - 1) for r_ in tab))); num("cecWallDefl", f"{q1[1] / get['Quad8PlaneStress', 4][1]:.2f}")
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.1), layout="constrained"); a = ax[0]; a.plot([0, 2], [0, V], "k", lw=1.2, label="equilibrium: $px$")
    for n, col in ((1, RED), (4, BLUE)):
        q = keep["Quad4PlaneStress", n]; h = w["t"] / n; x = np.c_[q[:, 0], q[:, 0] + h, np.full(len(q), np.nan)].ravel(); y = np.c_[q[:, 1], q[:, 3], np.full(len(q), np.nan)].ravel(); a.plot(x, y, color=col, label="stresses, %d through the wall" % n); a.plot(q[:, 0] + h / 2, q[:, 2], "o", color=col, ms=6 if n == 1 else 4)
    a.set(xlabel="distance from the middle of the wall (m)", ylabel="shear force (MN per m)", title="Quad4: a saw around the truth"); a.legend(loc="upper left"); a = ax[1]
    for name, col, mk in (("Tri3PlaneStress", RED, "^"), ("Quad4PlaneStress", BLUE, "o"), ("Quad8PlaneStress", GOLD, "D")):
        z = [r_ for r_ in tab if r_[0] == name]; a.semilogx([r_[1] for r_ in z], [r_[5] for r_ in z], mk + "-", color=col, label=name.replace("PlaneStress", "")); a.semilogx([r_[1] for r_ in z], [r_[6] for r_ in z], mk + ":", color=col, mfc="none")
    a.axhline(1, color="k", lw=1.2); a.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"]); a.minorticks_off(); a.set(xlabel="elements through the wall", ylabel="shear force / exact", title="At the corner (full), 0.5 m before (open)", ylim=(0.5, 2.6)); a.legend(loc="upper right"); save(fig, "ch03_wall.pdf")


def main():
    print(platform.platform(), "numpy", np.__version__, flush=True)
    parts = (fig_places, fig_strain, fig_stress, fig_equilibrium, fig_bar, fig_weak, fig_map, fig_assembly, fig_lock, exp_table, exp_patch, exp_bending, exp_plate, exp_locking, exp_modes, exp_beams, exp_orders, exp_wall)
    for part in parts:
        if len(sys.argv) < 2 or part.__name__ in sys.argv[1:]:
            part()
    if len(sys.argv) > 1:
        print(NUM); return
    num("cecMachine", f"{platform.system()} {platform.release()}, {os.cpu_count()} CPUs, NumPy {np.__version__}")
    with open(os.path.join(TAB, "numbers_ch03.tex"), "w") as fh:
        fh.write("% generated by scripts/ch03_assets.py -- do not edit\n")
        for k, v in NUM.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}\\xspace}}\n")
    print("wrote", len(NUM), "macros")


if __name__ == "__main__":
    main()
