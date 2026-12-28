# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch01_assets.py -- numbers, figures, tables and listings of Chapter 1 (architecture).

    PYTHONPATH=fea_engine/src xvfb-run -a python packages_book/book_v4/scripts/ch01_assets.py        (from the repository root)

The four parts added from outside are in ch01_rail.py; the pieces printed in the chapter are cut out of that file.  Long runs are kept in
cache/ch01_*.json.  Writes figures/ch01_*.pdf, tables/ch01_*_v4.*, tables/numbers_ch01_v4.tex (prefix car).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "fea_engine" / "src")]
import palette as pal
import ch01_rail as R
from ch17_assets import BLUE, CACHE, FIG, GOLD, GREY, RED, TAB
import fea_engine
from fea_engine import FESystem, Material, D_plane_stress
from fea_engine import elements as el, nonlinear_solver as nls
from fea_engine.damping import RayleighDamping
from fea_engine.elements import ELEMENT_REGISTRY, Element
from fea_engine.mesh import rectangle_mesh

N = {}
PKG = Path(fea_engine.__file__).parent
W0 = R.WHEEL * R.BETA / (2 * R.K_BED)
VC = (4 * R.K_BED * R.EI / R.MASS ** 2) ** 0.25


def num(k, v):
    N["car" + k] = str(v)


def sci(x):
    if x == 0:
        return "$0$"
    m, e = ("%.0e" % x).split("e"); return "$%s\\times10^{%d}$" % (m, int(e))


def stored(name, run):
    f = CACHE / ("ch01_%s.json" % name)
    if not f.exists():
        f.write_text(json.dumps(run()))
    return json.loads(f.read_text())


def digest():
    return hashlib.sha256(b"".join(p.read_bytes() for p in sorted(PKG.rglob("*.py")))).hexdigest()


# ---------------------------------------------------------------------------------------------------- the rail
def passage():
    """Two wheels over sound and settled bed; the same with half the element length."""
    out = {}
    for name, void in (("settled", R.VOID), ("sound", None)):
        S, mat, _, x = R.model(void=void); q = R.weight(S, x); pos = np.arange(14.0, 24.01, 0.25)
        U, it = R.pass_over(S, mat, [q + R.MovingWheels(x, R.WHEEL, 0, [p, p - R.AXLES]).force_at(0, S.n_dof, 2) for p in pos])
        out[name] = dict(x=x.tolist(), pos=pos.tolist(), w=(-1e3 * U[:, ::2]).tolist(), rounds=it)
    S, mat, _, x = R.model(h=0.075); q = R.weight(S, x)
    U, _ = R.pass_over(S, mat, [q + R.MovingWheels(x, R.WHEEL, 0, [18.0, 15.5]).force_at(0, S.n_dof, 2)]); out["fine"] = float(-1e3 * U[0, ::2].min())
    # balance of forces and pressure of the bed for the wheel in the middle of the settled place
    S, mat, _, x = R.model(); q = R.weight(S, x); F = q + R.MovingWheels(x, R.WHEEL, 0, [18.0, 15.5]).force_at(0, S.n_dof, 2)
    U, _ = R.pass_over(S, mat, [F]); u = U[0]; out["one"] = (-1e3 * u[::2]).tolist()
    old = nls.solve_nonlinear_static(S, mat, n_steps=4, sparse_tangent=True) if not S.F.any() and not S.F.__setitem__(slice(None), F) else None
    out["old"] = float(abs(np.asarray(old[1])[-1] - u).max() / abs(u).max())
    s, w = np.polynomial.legendre.leggauss(8); total = 0.0
    mid = (x[:-1] + x[1:]) / 2
    for e in range(len(x) - 1):
        L = x[e + 1] - x[e]; m = mat["settled"] if R.VOID[0] < mid[e] < R.VOID[1] else mat["bed"]
        total += sum(m.response(R.hermite((1 + a) / 2, L) @ u[2 * e:2 * e + 4])[0] * b * L / 2 for a, b in zip(s, w))
    out["balance"] = float(total / (2 * R.WHEEL + R.MASS * R.G * R.LENGTH) - 1)
    return out


def checks():
    """The new parts in the solvers that were there before, next to formulas."""
    o = {"static": {}}
    for h in (0.6, 0.3, 0.15):
        S, mat, rho, x = R.model(h, void=None); S.assemble_stiffness({"rail": R.EI, "bed": mat["bed"]})
        S.F[:] = R.MovingWheels(x, R.WHEEL, 0, 18.0).force_at(0, S.n_dof, 2); u = np.asarray(S.solve_static()); o["static"][str(h)] = float(-u[len(x) // 2 * 2] / W0 - 1)
    S.assemble_mass(rho); f, _ = S.solve_modal(n_modes=4)
    lam = np.array([0, 0, 4.730040745, 7.853204624]) / R.LENGTH; o["modal"] = float(abs(np.asarray(f) * 2 * np.pi / np.sqrt((R.EI * lam ** 4 + R.K_BED) / R.MASS) - 1).max()); o["f1"] = float(f[0])
    g = np.random.default_rng(0); B = R.Bed(); X = np.array([[0.0], [0.15]]); m = R.Ballast(R.K_BED, 2e-3); worst = 0.0
    for _ in range(50):
        u = 1e-3 * g.normal(size=4) - np.array([6e-3, 0, 6e-3, 0]); e = 1e-7
        K = B.tangent_stiffness(X, u, m); D = np.array([(B.internal_force(X, u + e * d, m) - B.internal_force(X, u - e * d, m)) / 2 / e for d in np.eye(4)]).T; worst = max(worst, float(abs(K - D).max() / abs(K).max()))
    o["tangent"] = worst
    return o


def moving():
    """Speed effect on a bed that also pulls (formula known), and the settled place at 80 m/s."""
    out = {}; v = 0.5 * VC; S, mat, rho, x = R.model(0.3, length=60.0, void=None, sparse=False); mat["bed"] = R.Winkler(R.K_BED)
    S.assemble_stiffness({"rail": R.EI, "bed": mat["bed"]}); S.assemble_mass(rho); S.assemble_damping(RayleighDamping(0.0, 0.0)); K = np.array(S.K)
    b = el.Beam2DEulerBernoulli()
    for e in range(len(x) - 1):
        i = np.arange(2 * e, 2 * e + 4); K[np.ix_(i, i)] += b.geometric_stiffness(x[e:e + 2, None], -R.MASS * v * v)
    ld = R.MovingWheels(x, R.WHEEL, v, 20.0); st = lambda t: np.linalg.solve(K, ld.force_at(t, S.n_dof, 2))
    T = 20 / v; t, U = nls.solve_nonlinear_transient(S, mat, ld, T, T / 300, u0=st(0.0), v0=(st(1e-5) - st(-1e-5)) / 2e-5, sparse_tangent=True)
    under = [float(ld.force_at(a, S.n_dof, 2) @ q / R.WHEEL / W0) for a, q in zip(t, np.asarray(U))]                  # work of a unit force: deflection under the wheel
    out["factor"] = [min(under), max(under), 1 / np.sqrt(1 - 0.25)]
    S, mat, rho, x = R.model(); q = R.weight(S, x); S.assemble_stiffness({"rail": R.EI, "bed": mat["bed"], "settled": mat["settled"]}); S.assemble_mass(rho); S.assemble_damping(RayleighDamping(5e4 / R.MASS, 0.0))
    run = R.MovingWheels(x, R.WHEEL, 80.0, [9.0, 6.5]); f = type("Sum", (), {"force_at": staticmethod(lambda t, n, p: q + run.force_at(t, n, p))})()
    a, c = R.pass_over(S, mat, [f.force_at(0, S.n_dof, 2), f.force_at(1e-4, S.n_dof, 2)])[0]
    t, U = nls.solve_nonlinear_transient(S, mat, f, 18 / 80.0, 18 / 80.0 / 240, u0=a, v0=(c - a) / 1e-4, sparse_tangent=True)
    out["fast"] = dict(pos=(9 + 80 * np.asarray(t)).tolist(), w=(-1e3 * np.asarray(U)[:, 2 * int(np.argmin(abs(x - 18)))]).tolist(), peak=float(-1e3 * np.asarray(U)[:, ::2].min()), lift=float(1e3 * np.asarray(U)[:, ::2].max()))
    return out


def girder(quad8=True):
    """The new load sequence on other elements: a steel girder in plane stress."""
    m = rectangle_mesh(6.0, 0.6, 24, 3); S = FESystem(m, el.Quad4PlaneStress(), thickness=0.02, sparse=True); D = D_plane_stress(Material(E=210e9, nu=0.3, rho=7850.0))
    S.assemble_stiffness(D); S.fix_dofs(m.nodes_on_line(axis=0, value=0.0), [0, 1]); S.fix_dofs(m.nodes_on_line(axis=0, value=6.0), [0, 1])
    top = m.nodes_on_line(axis=1, value=0.6); top = top[np.argsort(m.nodes[top, 0])]; loads = []
    for n in top[1:-1]:
        F = np.zeros(S.n_dof); F[2 * n + 1] = -R.WHEEL; loads.append(F)
    U, it = R.pass_over(S, D, loads, tol=1e-12); W = []
    for F in loads:
        S.F[:] = F; W.append(np.asarray(S.solve_static()))
    d = float(abs(U - np.array(W)).max() / abs(U).max()); return dict(x=m.nodes[top[1:-1], 0].tolist(), under=[-1e3 * U[i, 2 * n + 1] for i, n in enumerate(top[1:-1])], diff=d, rounds=max(it))


# ---------------------------------------------------------------------------------------------------- the packages themselves
FAMILY = [("plane stress, plane strain", ("quad4_plane", "tri3_plane", "quad8_plane", "tri6_plane", "plastic_j2_plane")), ("solids", ("hex", "tet")), ("beams, trusses", ("beam", "truss")), ("plates, shells", ("plate", "shell", "marguerre")),
          ("membrane", ("laplace",)), ("contact", ("contact",)), ("cohesive interface", ("cohesive",))]


def capabilities(cls):
    """What an element answers, from the methods it defines itself or inherits in working form."""
    own = lambda m: getattr(cls, m, None) is not getattr(Element, m, None)
    try:
        e = cls(); Nn, dN = e.shape_and_derivs(tuple(np.zeros(cls.dim))); shape = np.shape(dN) == (cls.dim, cls.n_nodes)
    except Exception:
        shape = False
    b = own("B_matrix"); return dict(shape=shape, matrix=b or own("stiffness"), force=own("internal_force") and own("tangent_stiffness"), history=own("init_state"), batch=bool(getattr(cls, "supports_batch", False)))


def registry():
    fam = {f: [] for f, _ in FAMILY}; ok = 0; bad = []
    for name, cls in ELEMENT_REGISTRY.items():
        if name == "bed":
            continue
        f = next(f for f, keys in FAMILY if any(k in name for k in keys)); c = capabilities(cls); fam[f].append(c)
        sizes = all(isinstance(getattr(cls, a, None), (int, np.integer)) and getattr(cls, a) > 0 for a in ("n_nodes", "dofs_per_node", "dim", "gauss_order"))
        good = issubclass(cls, Element) and sizes and (c["matrix"] or c["force"]); ok += good; bad += [] if good else [name]
    keys = ("shape", "matrix", "force", "history", "batch"); rows = [[f, str(len(v))] + [str(sum(q[k] for q in v)) for k in keys] for f, v in fam.items()]
    tot = [sum(int(r[i]) for r in rows) for i in range(1, 7)]
    (TAB / "ch01_registry_v4.tex").write_text("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\nFamily & elements & shape & linear & force and & memory & many \\\\\n & & functions & matrix & tangent & & at once \\\\\n\\midrule\n"
                                              + "".join(" & ".join(r) + " \\\\\n" for r in rows) + "\\midrule\ntogether & " + " & ".join(map(str, tot)) + " \\\\\n\\bottomrule\n\\end{tabular}\n")
    num("Elements", tot[0]); num("Shape", tot[1]); num("NoShape", tot[0] - tot[1]); num("Matrix", tot[2]); num("Force", tot[3]); num("Batch", tot[5]); num("Pass", ok); print("not passed", bad, tot)
    methods = [m for m in dir(FESystem) if m.startswith("solve_")] + [m for m in dir(nls) if m.startswith("solve_") and not m.startswith("solve_contact")]
    num("Methods", len(methods)); num("Pairs", "$%d$" % (len(methods) * tot[0])); print(len(methods), methods)
    names = {c.__name__ for n, c in ELEMENT_REGISTRY.items() if n != "bed"}; used = 0
    for f in ("solver.py", "nonlinear_solver.py", "contact_solvers.py"):
        for n in ast.walk(ast.parse((PKG / f).read_text(encoding="utf-8"))):
            used += (isinstance(n, ast.Name) and n.id in names) + (isinstance(n, ast.Attribute) and n.attr in names)
    num("Named", used)


def packages():
    def hits(folder, name):
        k = 0; files = [p for p in folder.rglob("*.py")]
        for p in files:
            t = ast.parse(p.read_text(encoding="utf-8")); k += any((isinstance(n, ast.Import) and any(a.name.split(".")[0] == name for a in n.names)) or (isinstance(n, ast.ImportFrom) and n.module and n.module.split(".")[0] == name) for n in ast.walk(t))
        return k, len(files)
    a, na = hits(ROOT / "fea_engine/src/fea_engine", "rom_engine"); b, nb = hits(ROOT / "rom_engine/src/rom_engine", "fea_engine"); c, _ = hits(ROOT / "rom_engine/tests", "fea_engine")
    num("FeaRom", a); num("RomFea", b); num("FeaFiles", na); num("RomFiles", nb); num("RomTests", c); num("RomTestFiles", len(list((ROOT / "rom_engine/tests").glob("*.py"))))


# ---------------------------------------------------------------------------------------------------- figures
def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", dpi=250); plt.close(fig)


def fig_opening(p):
    s = p["settled"]; x = np.array(s["x"]); w = np.array(p["one"]); sc = 1.0
    fig, ax = plt.subplots(2, 1, figsize=(9.8, 5.6), layout="constrained", height_ratios=[1.25, 1]); a = ax[0]; a.grid(False)
    top = np.where((x > R.VOID[0]) & (x < R.VOID[1]), 2.0, 0.0); depth = np.maximum(w, top)
    a.fill_between(x, depth, 7.5, color=pal.PLIES[45], lw=0, step=None); a.fill_between(x, depth, 7.5, where=(x >= R.VOID[0]) & (x <= R.VOID[1]), color=pal.PLIES[90], lw=0)
    a.fill_between(x, w - 0.9, w, color=pal.STEEL, lw=0); a.plot(x, w, color=pal.INK, lw=1.2)
    touch = w > top + 1e-9
    for q in x[::3]:
        i = int(np.argmin(abs(x - q))); f = (w[i] - (2.0 if top[i] else 0.0)) * R.K_BED * 1e-3
        if touch[i] and f > 4e3:
            a.annotate("", (q, w[i] + 0.08), (q, w[i] + 0.08 + f / 28e3), arrowprops=dict(arrowstyle="-|>", color=pal.RED, lw=1.5))
    for q in (18.0, 15.5):
        i = int(np.argmin(abs(x - q))); yy = w[i] - 0.9
        a.add_patch(matplotlib.patches.Ellipse((q, yy - 1.25), 0.95, 2.5, fc=pal.UPPER, ec=pal.INK, lw=1.2)); a.add_patch(matplotlib.patches.Ellipse((q, yy - 1.25), 0.2, 0.55, fc="w", ec=pal.INK))
        a.annotate("", (q, yy - 1.4), (q, yy - 5.2), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=3)); a.text(q + 0.15, yy - 4.4, "125 kN", color=pal.LOAD, fontsize=11.5)
    a.annotate("rail lifts off", (20.75, -0.15), (21.2, -3.6), fontsize=11.5, ha="center", arrowprops=dict(arrowstyle="->", color="k")); a.text(18.0, 6.3, "settled by 2 mm", ha="center", fontsize=11.5); a.text(12.5, 6.3, "sound bed", ha="center", fontsize=11.5)
    a.set(xlim=(11, 23), ylim=(7.5, -7.2), ylabel="deflection (mm)", xlabel="along the rail (m)", yticks=[0, 2, 4, 6])
    a = ax[1]; pos = np.array(s["pos"]); X = np.array(s["x"])
    for k, c, l in (("sound", GREY, "sound bed"), ("settled", RED, "bed settled between 17.1 and 18.9 m")):
        W = np.array(p[k]["w"]); a.plot(pos, [np.interp(q, X, r) for q, r in zip(pos, W)], "o-", ms=3.5, color=c, label=l)
    a.axvspan(*R.VOID, color=pal.PLIES[90], alpha=0.35, lw=0); a.set(xlabel="place of the front wheel (m)", ylabel="deflection under it (mm)", xlim=(14, 24), ylim=(1.5, 4.1)); a.legend(loc="upper right")
    save(fig, "ch01_rail.pdf")


def fig_wall():
    """Elements on the left, solution methods on the right, the few questions between them."""
    fig, a = plt.subplots(figsize=(9.8, 4.9), layout="constrained"); a.axis("off"); a.set(xlim=(0, 98), ylim=(0, 49))
    box = lambda x, y, w, h, c, t, fs=11.5, **k: (a.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.1", fc=c, ec=pal.INK, lw=1.1)), a.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, **k))
    left = [("plane, solid", pal.UPPER), ("beam, truss", pal.UPPER), ("plate, shell", pal.UPPER), ("contact, interface", pal.UPPER), ("bed of the rail", pal.DAMPER)]
    right = [("static, modal", pal.PLATE), ("time steps", pal.PLATE), ("Newton, arc length", pal.PLATE), ("frequency, random", pal.PLATE), ("passage of a load", pal.DAMPER)]
    for i, ((l, cl), (r, cr)) in enumerate(zip(left, right)):
        y = 36.5 - 8.4 * i; box(1, y, 23, 5.6, cl, l); box(74, y, 23, 5.6, cr, r)
        a.annotate("", (37, 21.5 + (y + 2.8 - 21.5) * 0.45), (25.2, y + 2.8), arrowprops=dict(arrowstyle="-", color=pal.INK, lw=1.1)); a.annotate("", (72.8, y + 2.8), (61, 21.5 + (y + 2.8 - 21.5) * 0.45), arrowprops=dict(arrowstyle="-", color=pal.INK, lw=1.1))
    a.add_patch(matplotlib.patches.FancyBboxPatch((37, 8), 24, 28, boxstyle="round,pad=0.3,rounding_size=1.2", fc=pal.PLIES[45], ec=pal.INK, lw=1.4))
    a.text(49, 32.7, "the interface", ha="center", fontsize=12.5, weight="bold"); a.text(49, 20.3, "sizes:\nnodes, unknowns per node\n\nanswers:\nstiffness, mass\nforce and tangent\n\noptional:\nmemory, many at once", ha="center", va="center", fontsize=11, linespacing=1.12)
    a.text(12.5, 46.2, "elements", ha="center", fontsize=12.5, weight="bold"); a.text(85.5, 46.2, "solution methods", ha="center", fontsize=12.5, weight="bold")
    save(fig, "ch01_interface.pdf")


def fig_material(p, mo):
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.5), layout="constrained"); d = np.linspace(-1.5, 4, 300); a = ax[0]
    for m, c, l, ls in ((R.Winkler(R.K_BED), GREY, "also pulls", "--"), (R.Ballast(R.K_BED), BLUE, "sound bed", "-"), (R.Ballast(R.K_BED, 2e-3), RED, "settled bed", "-")):
        a.plot(d, [m.response(-q * 1e-3)[0] * 1e-3 for q in d], ls, color=c, lw=2, label=l)
    a.set(xlabel="deflection (mm)", ylabel="pressure (kN/m)", title="material", ylim=(-50, 135)); a.legend(loc="upper left", fontsize=9.5)
    a = ax[1]; x = np.linspace(0, 1.0, 200); X = np.linspace(0, 0.9, 4)
    ld = R.MovingWheels(X, 1.0, 1.0, 0.0); f = np.array([ld.force_at(t, 8, 2) for t in np.linspace(0, 0.9, 200)])
    for i, c in zip(range(4), (BLUE, RED, GOLD, GREY)):
        a.plot(np.linspace(0, 0.9, 200), -f[:, 2 * i], color=c, lw=2)
    a.set(xlabel="place of the wheel (m)", ylabel="share of each node", title="load"); a.set_xticks(X)
    a = ax[2]; q = mo["fast"]; s = p["settled"]; i = int(np.argmin(abs(np.array(s["x"]) - 18)))
    a.plot(s["pos"], np.array(s["w"])[:, i], "o", ms=3.5, color=BLUE, label="slow"); a.plot(q["pos"], q["w"], color=RED, lw=1.8, label="80 m/s"); a.set(xlim=(14, 24), xlabel="place of the front wheel (m)", ylabel="deflection at 18 m (mm)", title="method"); a.legend(fontsize=9.5)
    save(fig, "ch01_parts.pdf")


def fig_girder(g):
    from mesh_pictures import Picture, coloured, flat_view, show
    from mesh_pictures import arrow
    m = rectangle_mesh(6.0, 0.6, 24, 3); pic = Picture((1500, 420)); coloured(pic, m, np.zeros(len(m.elements)), [pal.PLATE, pal.PLATE])
    import pyvista as pv
    for x0 in (-0.12, 6.0):
        pic.pl.add_mesh(pv.Box((x0, x0 + 0.12, -0.05, 0.65, -0.01, 0.01)), color=pal.STEEL)
    arrow(pic, (2.25, 0.6, 0), (0, -1, 0), length=0.55); flat_view(pic, (3.0, 0.45), 0.95)
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 2.9), layout="constrained", width_ratios=[1.45, 1]); show(ax[0], pic); pic.close() if hasattr(pic, "close") else None
    a = ax[1]; a.plot(g["x"], g["under"], "o-", ms=4, color=BLUE); a.set(xlabel="place of the force (m)", ylabel="deflection under it (mm)"); save(fig, "ch01_girder.pdf")


# ---------------------------------------------------------------------------------------------------- listings and tables
def pieces():
    t = (HERE / "ch01_rail.py").read_text(encoding="utf-8"); n = {}
    for name in ("material", "element", "load", "method"):
        s = re.search(r"# \[%s\]\n(.*?)# \[end\]" % name, t, re.S)[1].rstrip() + "\n"; (TAB / ("ch01_lst_%s_v4.py" % name)).write_text(s, encoding="utf-8")
        n[name] = sum(bool(q.strip()) for q in s.splitlines())
    num("LinesMat", n["material"]); num("LinesEl", n["element"]); num("LinesLoad", n["load"]); num("LinesMeth", n["method"]); num("LinesAll", sum(n.values()))
    use = '''from ch01_rail import EI, K_BED, WHEEL, Ballast, Bed, MovingWheels, model, pass_over, weight
from fea_engine import nonlinear_solver as nls

system, mat, rho, x = model()                        # rail, bed and settled bed: three blocks on the same nodes
wheels = MovingWheels(x, WHEEL, 80.0, [18.0, 15.5])
F = weight(system, x) + wheels.force_at(0.0, system.n_dof, 2)

U, rounds = pass_over(system, mat, [F])              # the new method
system.F[:] = F                                      # a method that was there before
_, V = nls.solve_nonlinear_static(system, mat, n_steps=4, sparse_tangent=True)
print("deflection (mm):", round(-1e3 * U[0][::2].min(), 3), round(-1e3 * V[-1][::2].min(), 3), " rounds:", rounds)

system.assemble_stiffness({"rail": EI, "bed": Ballast(K_BED), "settled": Ballast(K_BED)})
system.assemble_mass(rho)
f, _ = system.solve_modal(n_modes=1)                 # another one, for a bed that touches everywhere
print("lowest frequency (Hz):", f.round(3), " rigid rail:", round((K_BED / 310.0) ** 0.5 / 6.283185, 3))
'''
    (TAB / "ch01_lst_use_v4.py").write_text(use, encoding="utf-8")
    r = subprocess.run([sys.executable, "-c", use], capture_output=True, text=True, cwd=HERE, env=dict(__import__("os").environ, PYTHONPATH=str(ROOT / "fea_engine/src")))
    assert r.returncode == 0, r.stderr; (TAB / "ch01_use_output_v4.txt").write_text(r.stdout, encoding="utf-8"); print(r.stdout)


def main():
    before = digest(); p = stored("passage", passage); c = stored("checks", checks); m = stored("moving", moving); g = stored("girder", girder)
    pieces(); num("Changed", "none" if digest() == before else "SOME")
    num("Wzero", "%.2f" % (1e3 * W0)); num("Beta", "%.2f" % R.BETA); num("Length", "%.2f" % (1 / R.BETA)); num("Unknowns", 2 * len(p["settled"]["x"])); num("Bodies", len(p["settled"]["x"]) - 1)
    mx = lambda k: max(max(r) for r in p[k]["w"]); num("Sound", "%.2f" % mx("sound")); num("Settled", "%.2f" % mx("settled")); num("More", "%.0f" % (100 * (mx("settled") / mx("sound") - 1)))
    num("Lift", "%.2f" % -min(min(r) for r in p["settled"]["w"])); num("Fine", "%.2f\\,\\%%" % (100 * abs(p["fine"] / max(p["one"]) - 1)) if abs(p["fine"] / max(p["one"]) - 1) > 5e-5 else "less than 0.01\\,\\%")
    num("Balance", sci(abs(p["balance"]))); num("Old", sci(p["old"])); num("RoundsMax", max(p["settled"]["rounds"])); num("RoundsMean", "%.1f" % np.mean(p["settled"]["rounds"])); num("Places", len(p["settled"]["pos"]))
    s = c["static"]; num("StaticErr", sci(abs(s["0.15"]))); num("StaticCoarse", sci(abs(s["0.6"]))); num("Order", "%.1f" % (np.log2(abs(s["0.6"] / s["0.3"])))); num("Modal", sci(c["modal"])); num("Fone", "%.1f" % c["f1"]); num("Tangent", sci(c["tangent"]))
    num("FactorLo", "%.3f" % m["factor"][0]); num("FactorHi", "%.3f" % m["factor"][1]); num("Factor", "%.3f" % m["factor"][2]); num("Vcrit", "%.0f" % VC); num("Fast", "%.2f" % m["fast"]["peak"])
    num("Girder", sci(g["diff"])); num("GirderN", len(g["x"])); num("Weight", "%.1f" % (R.MASS * R.G / 1e3))
    registry(); packages()
    fig_opening(p); fig_wall(); fig_material(p, m); fig_girder(g)
    (TAB / "numbers_ch01_v4.tex").write_text("% generated by scripts/ch01_assets.py -- do not edit\n" + "".join("\\newcommand{\\%s}{%s\\xspace}\n" % q for q in N.items()), encoding="utf-8")
    print("\n".join("%s = %s" % q for q in N.items()))


if __name__ == "__main__":
    main()
