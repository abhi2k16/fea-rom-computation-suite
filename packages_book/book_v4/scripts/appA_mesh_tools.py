# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
appA_mesh_tools.py -- numbers, figures, tables and listing output of Appendix A (mesh tools).

    PYTHONPATH=fea_engine/src xvfb-run -a python packages_book/book_v4/scripts/appA_mesh_tools.py        (from the repository root)

The example is a steel plate with a hole whose mesh is written as text in the forms of three other programs and read back.
Writes figures/appA_*.pdf, tables/appA_*_v4.*, tables/numbers_appA_v4.tex (prefix cmt).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyvista as pv

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "fea_engine" / "src")]
import palette as pal
from ch17_assets import BLUE, FIG, GOLD, GREY, RED, TAB
from mesh_pictures import Picture, by_size, coloured, flat_view, show
from fea_engine import Beam2DEulerBernoulli, FESystem, Hex8Solid3D, Material, Quad4PlaneStress, grading as G, mesh as M, visualization as viz
from fea_engine.build_mesh import RectangleWithHole, build_mesh
from fea_engine.elements import Quad4MindlinPlate
from fea_engine.grading import MeshGradingError
from fea_engine.material import D_solid3d
from fea_engine.mesh_io import read_mesh, write_mesh

N = {}
STEEL = Material(E=210e3, nu=0.3, rho=7.85e-9)                                   # N, mm, s
L, B, T, HOLE, FORCE = 120.0, 60.0, 10.0, 12.0, 4000.0


def num(k, v):
    N["cmt" + k] = str(v)


def sci(x):
    if x < 1e-300:
        return "0"
    m, e = ("%.0e" % x).split("e"); return "$%s\\times10^{%d}$" % (m, int(e))


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", dpi=250); plt.close(fig)


# ------------------------------------------------------------------------------------------------ the plate and its files
def plate():
    return M.extrude_mesh(M.hole_in_rectangle_mesh(L, B, (L / 2, B / 2), HOLE, 5, 8), T, 3)


def groups(m):
    x, y, _ = m.nodes.T; return {"CLAMP": np.flatnonzero(x < 1e-6), "PULL": np.flatnonzero(x > L - 1e-6), "HOLE": np.flatnonzero(abs(np.hypot(x - L / 2, y - B / 2) - HOLE) < 1e-6)}


def numbering(m, seed=4):
    """Node numbers as another program might give them: not in order and with gaps."""
    r = np.random.default_rng(seed); return 1 + r.permutation(2 * len(m.nodes))[:len(m.nodes)]


def rows(v, k=8):
    v = [int(q) for q in v]; return "\n".join(", ".join(map(str, v[i:i + k])) for i in range(0, len(v), k))


def abaqus(m, path):
    """One part, placed in an assembly 200 mm away; sets of the assembly refer to the nodes of the part."""
    n = numbering(m); g = groups(m); o = np.argsort(n)
    t = "*HEADING\nplate with a hole, N and mm\n*PART, NAME=PLATE\n*NODE\n" + "\n".join("%d, %.9g, %.9g, %.9g" % (n[i], m.nodes[i, 0] - 200.0, *m.nodes[i, 1:]) for i in o)
    t += "\n*ELEMENT, TYPE=C3D8R, ELSET=BODY\n" + "\n".join("%d, %s" % (1001 + e, ", ".join(map(str, n[c]))) for e, c in enumerate(m.elements)) + "\n*SOLID SECTION, ELSET=BODY, MATERIAL=STEEL\n*END PART\n"
    t += "*ASSEMBLY, NAME=ALL\n*INSTANCE, NAME=PLATE-1, PART=PLATE\n200., 0., 0.\n*END INSTANCE\n" + "".join("*NSET, NSET=%s, INSTANCE=PLATE-1\n%s\n" % (k, rows(np.sort(n[v]))) for k, v in g.items())
    t += "*END ASSEMBLY\n*MATERIAL, NAME=STEEL\n*ELASTIC\n210000., 0.3\n*STEP\n*STATIC\n*BOUNDARY\nCLAMP, 1, 3\n*CLOAD\nPULL, 2, -100.\n*END STEP\n"
    path.write_text(t); return path


FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def gmsh(m, path):
    """Groups on surfaces, as they are drawn in Gmsh: quadrilaterals on the faces, bricks in the volume."""
    n = numbering(m, 5); g = groups(m); names = list(g); quads = []
    for k, v in enumerate(g.values(), 1):
        s = set(v.tolist()); quads += [(k, c[list(f)]) for c in m.elements for f in FACES if all(q in s for q in c[list(f)])]
    t = "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n%d\n" % (len(names) + 1) + "".join('2 %d "%s"\n' % (k, q) for k, q in enumerate(names, 1)) + '3 %d "BODY"\n$EndPhysicalNames\n' % (len(names) + 1)
    t += "$Nodes\n%d\n" % len(n) + "".join("%d %.9g %.9g %.9g\n" % (n[i], *m.nodes[i]) for i in range(len(n))) + "$EndNodes\n$Elements\n%d\n" % (len(quads) + len(m.elements))
    t += "".join("%d 3 2 %d %d %s\n" % (i, k, k, " ".join(map(str, n[c]))) for i, (k, c) in enumerate(quads, 1))
    t += "".join("%d 5 2 %d 1 %s\n" % (len(quads) + 1 + i, len(names) + 1, " ".join(map(str, n[c]))) for i, c in enumerate(m.elements)) + "$EndElements\n"
    path.write_text(t); return path


def ansys(m, path):
    n = numbering(m, 6); g = groups(m)
    t = "/PREP7\nET,        1,185\nNBLOCK,6,SOLID,%d,%d\n(3i9,6e21.13e3)\n" % (n.max(), len(n)) + "".join("%9d%9d%9d" % (n[i], 0, 0) + "".join("%21.13E" % q for q in m.nodes[i]) + "\n" for i in np.argsort(n)) + "N,R5.3,LOC,       -1,\n"
    t += "EBLOCK,19,SOLID,%d,%d\n(19i9)\n" % (len(m.elements), len(m.elements)) + "".join("".join("%9d" % q for q in [1, 1, 1, 1, 0, 0, 0, 0, 8, 0, e + 1, *n[c]]) + "\n" for e, c in enumerate(m.elements)) + "%9d\n" % -1
    for k, v in g.items():
        q = np.sort(n[v]); t += "CMBLOCK,%-8s,NODE,%8d\n(8i10)\n" % (k, len(q)) + "".join("".join("%10d" % z for z in q[i:i + 8]) + "\n" for i in range(0, len(q), 8))
    path.write_text(t + "FINISH\n"); return path


def solve(m, force=FORCE):
    s = FESystem(m, Hex8Solid3D(), sparse=True); s.assemble_stiffness(D_solid3d(STEEL)); s.fix_dofs("CLAMP", ["ux", "uy", "uz"]); s.add_nodal_force("PULL", "uy", -force); return s, s.solve_static()


def by_place(m, U):
    return np.asarray(U).reshape(-1, 3)[np.lexsort(np.round(m.nodes, 6).T)]


def exchange(d):
    m = plate(); [m.add_node_set(k, v) for k, v in groups(m).items()]; s, U = solve(m); ref = by_place(m, U); out = []
    for name, f, w in (("Abaqus", "plate.inp", abaqus), ("Gmsh", "plate.msh", gmsh), ("Ansys", "plate.cdb", ansys)):
        r = read_mesh(w(m, d / f), dim=3); assert r.check_quality(Hex8Solid3D(), verbose=False)
        _, V = solve(r); out.append([name, "\\texttt{%s}" % f[5:], str(len(r.nodes)), str(len(r.elements)), " / ".join(str(len(r.node_sets[k])) for k in ("CLAMP", "PULL", "HOLE")), sci(abs(by_place(r, V) - ref).max() / abs(ref).max())])
    (TAB / "appA_files_v4.tex").write_text("\\begin{tabular}{@{}llrrrr@{}}\n\\toprule\nWritten by & file & nodes & elements & nodes in the three groups & difference \\\\\n\\midrule\n" + "".join(" & ".join(r) + " \\\\\n" for r in out) + "\\bottomrule\n\\end{tabular}\n")
    # the same mesh written by meshio and read by the package's own reader; and through VTU
    z = M.box_mesh(2, 1, 1, 4, 2, 2); worst = 0.0
    for f in ("a.inp", "a.vtu"):
        write_mesh(z, d / f); r = read_mesh(d / f, dim=3); assert np.array_equal(r.elements, z.elements); worst = max(worst, abs(r.nodes - z.nodes).max())
    num("Round", sci(worst)); num("Nodes", len(m.nodes)); num("Elements", len(m.elements)); return m, s, U


def faults(d):
    m = plate(); text = abaqus(m, d / "ok.inp").read_text(); lines = text.splitlines(); out = []
    k = next(i for i, q in enumerate(lines) if q.startswith("*ELEMENT")) + 1; e = [int(q) for q in lines[k].split(",")]

    def attempt(name, new, dim=3):
        p = d / "bad.inp"; p.write_text(new)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                r = read_mesh(p, dim=dim); good = r.check_quality(Hex8Solid3D(), verbose=False)
                out.append((name, len(r.elements), good, [str(q.message).split(": ", 1)[-1] for q in w], float(np.ptp(r.nodes[:, 0]))))
            except Exception as x:
                out.append((name, None, None, [type(x).__name__ + ": " + str(x).split(": ", 1)[-1]], None))
    attempt("fine", text)
    attempt("wedge", text.replace("*SOLID SECTION", "*ELEMENT, TYPE=C3D6, ELSET=WEDGE\n5001, %s\n*SOLID SECTION" % ", ".join(map(str, e[1:7]))))
    attempt("turned", "\n".join(lines[:k] + [", ".join(map(str, [e[0]] + e[5:9] + e[1:5]))] + lines[k + 1:]))
    attempt("lost", "\n".join(lines[:k] + lines[k + 1:]))
    attempt("ngen", text.replace("*ELEMENT, TYPE", "*NGEN\n1, 9, 1\n*ELEMENT, TYPE", 1))
    attempt("flat", text, 2)
    for q in out:
        print("fault", q)
    return out


# ------------------------------------------------------------------------------------------------ generators
def area(m):
    x, y = m.nodes[m.elements].transpose(2, 0, 1)[:2]; return 0.5 * abs((x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y).sum(1)).sum()


def generators():
    R = 0.3; q = M.rectangle_with_hole_mesh_quarter(2.0, 1.0, R, 8, 16)
    fam = {"rectangle_mesh": (lambda n: M.rectangle_mesh(2.0, 1.0, 12, 6), 2.0), "rectangle_with_hole_mesh_quarter": (lambda n: M.rectangle_with_hole_mesh_quarter(2.0, 1.0, R, 8, n), 2 - np.pi * R ** 2 / 4),
           "hole_in_rectangle_mesh": (lambda n: M.hole_in_rectangle_mesh(3.0, 2.0, (1.2, 1.0), R, 6, n), 6 - np.pi * R ** 2), "notch_in_rectangle_mesh": (lambda n: M.notch_in_rectangle_mesh(2.0, 1.0, "top", 0.8, 1.2, 0.6, 8, 4, 8, 6, 6), 2 - 0.24),
           "fillet_in_rectangle_mesh": (lambda n: M.fillet_in_rectangle_mesh(2.0, 1.0, (2.0, 1.0), R, 10, 6, 6, ntheta=n), 2 - R ** 2 * (1 - np.pi / 4))}
    what = {"rectangle_mesh": "rectangle", "rectangle_with_hole_mesh_quarter": "quarter of such a plate", "hole_in_rectangle_mesh": "plate with a round hole", "notch_in_rectangle_mesh": "rectangular notch", "fillet_in_rectangle_mesh": "rounded corner"}
    ns = np.array([8, 16, 32, 64]); t = ""; err = {}
    for k, (f, exact) in fam.items():
        m = f(16); e = [abs(area(f(n)) / exact - 1) for n in ns]; err[k] = e; good = m.check_quality(Quad4PlaneStress(), verbose=False); assert good
        t += "\\code{%s} & %s & %d & %s & %s \\\\\n" % (k, what[k], len(m.elements), sci(e[1]) if e[1] > 1e-12 else "0", "%.1f" % -np.polyfit(np.log(ns), np.log(e), 1)[0] if e[1] > 1e-12 else "--")
    t += "\\code{box_mesh}, \\code{box_with_hole_mesh} & brick, with and without a hole & & & \\\\\n\\code{extrude_mesh} & a plane mesh given a thickness & & & \\\\\n"
    (TAB / "appA_generators_v4.tex").write_text("\\begin{tabular}{@{}llrrr@{}}\n\\toprule\nFunction & Makes & elements & error of the area & order \\\\\n\\midrule\n" + t + "\\bottomrule\n\\end{tabular}\n")
    num("QuarterOrder", "%.1f" % -np.polyfit(np.log(ns), np.log(err["rectangle_with_hole_mesh_quarter"]), 1)[0]); full = M.mirror_mesh(q, mirror_x=True, mirror_y=True); num("MirQ", len(q.nodes)); num("MirFull", len(full.nodes)); num("MirFour", 4 * len(q.nodes)); num("MirArea", "%.0f" % (area(full) / area(q)))
    a, b, c = M.rectangle_mesh(1, 1, 5, 5), M.rectangle_mesh(1, 1, 5, 5, x0=1.0), M.rectangle_mesh(1, 1, 3, 3, x0=1.0); w1, w2 = M.weld_meshes(a, b), M.weld_meshes(a, c)
    num("WeldA", len(a.nodes)); num("WeldGood", len(w1.nodes)); num("WeldBad", len(w2.nodes)); num("WeldB", len(c.nodes)); num("MergedGood", len(a.nodes) + len(b.nodes) - len(w1.nodes)); num("MergedBad", len(a.nodes) + len(c.nodes) - len(w2.nodes))
    fig = plt.figure(figsize=(9.8, 6.9), layout="constrained"); g = fig.add_gridspec(3, 3)
    flat = [("rectangle_mesh", M.rectangle_mesh(3.0, 2.0, 12, 8)), ("hole_in_rectangle_mesh", M.hole_in_rectangle_mesh(3.0, 2.0, (1.2, 1.0), R, 6, 10)), ("..._mesh_graded, ratio 1.2", M.hole_in_rectangle_mesh_graded(3.0, 2.0, (1.2, 1.0), R, 6, 10, h_far=0.3, growth_ratio=1.2)),
            ("notch_in_rectangle_mesh", M.notch_in_rectangle_mesh(3.0, 2.0, "top", 1.2, 1.8, 1.0, 8, 4, 8, 8, 8)), ("fillet_in_rectangle_mesh", M.fillet_in_rectangle_mesh(3.0, 2.0, (3.0, 2.0), 0.8, 10, 6, 6)), ("mirror_mesh of a quarter", M.mirror_mesh(M.rectangle_with_hole_mesh_quarter(1.5, 1.0, R, 6, 12), mirror_x=True, mirror_y=True))]
    solid = [("box_mesh", M.box_mesh(3, 2, 0.6, 9, 6, 2)), ("box_with_hole_mesh", M.box_with_hole_mesh(1.5, 1.0, 0.4, 0.5, 6, 8, 2)), ("extrude_mesh of the fillet", M.extrude_mesh(M.fillet_in_rectangle_mesh(3.0, 2.0, (3.0, 2.0), 0.8, 8, 5, 5), 0.6, 2))]
    for i, (name, m) in enumerate(flat + solid):
        pic = Picture((900, 620)); q = viz.to_pyvista(m).compute_cell_sizes(); q = np.asarray(q["Volume" if m.dim == 3 else "Area"]); by_size(pic, m) if q.max() > 2.5 * q.min() else coloured(pic, m, np.zeros(len(q)), [pal.SIZES[2]] * 2)
        if m.dim == 2:
            c = m.nodes.mean(axis=0) * 0 + (m.nodes.max(0) + m.nodes.min(0)) / 2; flat_view(pic, c, 1.05)
        else:
            pic.view((-0.55, -1.0, 0.95), up=(0, 0, 1), zoom=1.25)
        a = fig.add_subplot(g[i // 3, i % 3]); show(a, pic); a.set_title(name, family="monospace", fontsize=11.5)
    save(fig, "appA_gallery.pdf")
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.1), layout="constrained")
    for a, (m, c, t1) in zip(ax, ((w1, b, "%d nodes meet" % 6), (w2, c, "2 of 4 nodes meet"), (None, None, "distance to the edge"))):
        if m is None:
            break
        a.grid(False); a.set_aspect("equal"); a.axis("off")
        for k, q in enumerate(m.elements):
            a.add_patch(plt.Polygon(m.nodes[q], fc=pal.UPPER if m.nodes[q][:, 0].mean() < 1 else pal.LOWER, ec=pal.INK, lw=1.1))
        x = m.nodes; on = abs(x[:, 0] - 1) < 1e-9; use = np.zeros(len(x), int)
        for q in m.elements:
            use[q] += 1 if x[q][:, 0].mean() < 1 else 100
        both = on & (use % 100 > 0) & (use >= 100); a.plot(*x[both].T, "o", ms=7, color=pal.LOAD, mec="k"); a.plot(*x[on & ~both].T, "o", ms=7, color=pal.RED, mec="k"); a.set(xlim=(-0.05, 2.05), ylim=(-0.05, 1.05), title=t1)
    a = ax[2]; r = np.linspace(1.01, 2.2, 60)
    for n, c, k in ((6, BLUE, "o"), (20, RED, "^")):
        v = [1.05, 1.2, 1.35, 1.5, 1.75, 2.0]; a.plot(v, [G.grade_for_growth_ratio(n, q) for q in v], k, color=c, label="%d rings" % n, mfc="none" if n == 6 else c, ms=9 if n == 6 else 5)
    a.plot(r, np.log2(1 + r), color=GREY, lw=1.5, zorder=0, label=r"$\log_2(1+\rho)$"); a.set(xlabel=r"growth ratio $\rho$", ylabel="exponent $p$", title="grading"); a.legend()
    save(fig, "appA_join.pdf")
    f = [G.Hole(center=(1.2, 1.0), radius=0.3, n_ring=12), G.Fillet(corner=(2.0, 1.0), radius=0.3, n_ring=8), G.Notch(path=[(0.8, 1.0), (1.2, 1.0)], depth=0.6, n_ring=6)]; P = G.plan(f, h_far=0.3, growth_ratio=1.2)
    num("PlanP", "%.2f" % P.grade_for(f[0])); num("PlanSpread", "%.3f" % max(abs(P.grade_for(q) - P.grade_for(f[0])) for q in f)); num("PlanWarn", len(G.plan(f, h_far=0.3, growth_ratio=1.8).warnings)); num("WarnAt", "%.1f" % G.GROWTH_RATIO_WARN_THRESHOLD)


def dispatcher():
    plain = build_mesh(RectangleWithHole(3.0, 2.0), 0.15, Quad4PlaneStress()); g = RectangleWithHole(3.0, 2.0, hole_center=(1.5, 1.0), hole_radius=0.3); m = build_mesh(g, 0.15, Quad4MindlinPlate())
    num("DispPlain", len(plain.elements)); num("DispHole", len(m.elements))
    try:
        build_mesh(g, 0.15, Quad4PlaneStress()); raise AssertionError
    except MeshGradingError:
        pass


# ------------------------------------------------------------------------------------------------ results
def results(m, s, U):
    vm = np.asarray(s.von_mises(U)).ravel(); r = np.asarray(s.reactions(U)).reshape(-1, 3); num("Tip", "%.4f" % -U.component("uy", nodes="PULL").mean()); num("Peak", "%.0f" % vm.max()); num("React", sci(abs(r[:, 1].sum() / FORCE - 1)))
    code = '''from pathlib import Path
import numpy as np
from fea_engine import FESystem, Hex8Solid3D, Material, visualization as viz
from fea_engine.material import D_solid3d
from fea_engine.mesh_io import read_mesh

mesh = read_mesh("plate.inp", dim=3)                     # nodes, elements, named sets
print({name: len(ids) for name, ids in mesh.node_sets.items()})
assert mesh.check_quality(Hex8Solid3D(), verbose=False)
print("size (mm):", np.ptp(mesh.nodes, axis=0).round(3))

steel = Material(E=210e3, nu=0.3, rho=7.85e-9)           # N, mm, s, as in the file
system = FESystem(mesh, Hex8Solid3D(), sparse=True)
system.assemble_stiffness(D_solid3d(steel))
system.fix_dofs("CLAMP", ["ux", "uy", "uz"])             # supports and loads by name
system.add_nodal_force("PULL", "uy", -4000.0)
U = system.solve_static()
'''
    read = '''i = int(np.argmin(np.linalg.norm(mesh.nodes - [120, 60, 10], axis=1)))
print("node", i, "unknowns", 3 * i, "to", 3 * i + 2)
print("by unknown:", np.round(np.asarray(U)[3 * i:3 * i + 3], 5))
print("by node:   ", np.round(U.nodal[i], 5))

uy = U.component("uy", nodes="PULL")                     # one direction, one group
print("uy at the end:", round(uy.min(), 5), "to", round(uy.max(), 5))

stress = system.von_mises(U)                             # one value per node, averaged
k = int(np.argmax(stress))
print("largest stress", round(float(stress[k]), 1), "MPa at", mesh.nodes[k].round(1))

force = system.reactions(U).component("uy", nodes="CLAMP").sum()
print("force at the clamp:", round(force, 3), "N")
'''
    (TAB / "appA_lst_read_v4.py").write_text(code.replace("from pathlib import Path\n", "").replace(", visualization as viz", "")); (TAB / "appA_lst_result_v4.py").write_text(read)
    with tempfile.TemporaryDirectory() as d:
        abaqus(m, Path(d) / "plate.inp"); q = subprocess.run([sys.executable, "-c", code + 'print("----")\n' + read], cwd=d, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=str(ROOT / "fea_engine/src"))); assert q.returncode == 0, q.stderr
        a, b = q.stdout.split("----\n"); (TAB / "appA_out_read_v4.txt").write_text(a); (TAB / "appA_out_result_v4.txt").write_text(b); print(q.stdout)
        t = (Path(d) / "plate.inp").read_text().splitlines(); k = lambda w: next(i for i, z in enumerate(t) if z.startswith(w)); cut = "..."
        piece = t[2:k("*NODE") + 3] + [cut] + t[k("*ELEMENT"):k("*ELEMENT") + 2] + [cut] + t[k("*ASSEMBLY"):k("*NSET") + 2] + [cut]; (TAB / "appA_lst_inp_v4.txt").write_text("\n".join(piece) + "\n")


def pictures(m, s, U):
    vm = np.asarray(s.von_mises(U)).ravel(); lim = (0, float(vm.max())); see = dict(direction=(-0.45, -1.0, 1.1), up=(0, 0, 1)); cm = "turbo"
    fig = plt.figure(figsize=(9.8, 7.0), layout="constrained"); g = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.0])

    def put(i, j, title, draw, zoom=1.35):
        p = Picture((1500, 760)); draw(p.pl); [p.pl.remove_scalar_bar(k) for k in list(p.pl.scalar_bars.keys())]; p.view(zoom=zoom, **see); a = fig.add_subplot(g[i, j]); show(a, p); a.set_title(title, family="monospace", fontsize=11.5); return a, p

    def model(pl):
        viz.plot_mesh(m, color=pal.PLATE, plotter=pl, show=False, title=" "); viz.plot_supports(s, color=pal.RED, point_size=22, plotter=pl, show=False, label=None); viz.plot_loads(s, scale=0.12, color=pal.LOAD, plotter=pl, show=False, label=None)
    put(0, 0, "plot_model", model, 1.2)
    put(0, 1, "plot_deformed", lambda pl: viz.plot_deformed(m, U, scale=60, field=vm, clim=lim, cmap=cm, plotter=pl, show=False, title=" "))

    def pieces(pl, parts):
        pl.add_mesh(viz.to_pyvista(m).extract_feature_edges(30), color=pal.INK, line_width=2)
        for q in parts:
            pl.add_mesh(q, scalars=q.active_scalars_name, cmap=cm, clim=lim, show_edges=True, edge_color=pal.INK, show_scalar_bar=False)
    put(1, 0, "slice_field, seven cuts", lambda pl: pieces(pl, [viz.slice_field(m, vm, normal="x", origin=(x, B / 2, T / 2)) for x in np.linspace(3, L - 3, 7)]))
    put(1, 1, "threshold_field, above a third", lambda pl: pieces(pl, [viz.threshold_field(m, vm, (lim[1] / 3, lim[1]))]))
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(*lim), cmap=cm), ax=fig.axes[1:], shrink=0.7, label="von Mises stress (MPa)", pad=0.01, aspect=30)
    a = fig.add_subplot(g[2, :]); sx = np.asarray(s.stress(U)).reshape(len(m.nodes), -1)[:, 0]
    for x0, c, lab in ((L / 2, RED, "through the hole"), (L * 0.85, BLUE, "behind it")):
        for y0, y1 in (((0.0, B / 2 - HOLE), (B / 2 + HOLE, B)) if c == RED else ((0.0, B),)):
            q = viz.sample_over_line(m, sx, (x0, y0 + 0.02, T / 2), (x0, y1 - 0.02, T / 2), n_samples=80); arc, v = q["distance"], q["values"]; a.plot(y0 + np.asarray(arc), np.asarray(v).ravel(), color=c, lw=2, label=lab if y0 == 0.0 else None)
        y = np.linspace(0, B, 50); a.plot(y, 12 * FORCE * (L - x0) * (y - B / 2) / (T * B ** 3), "--", color=c, lw=1)
    a.plot([], [], "--", color="k", lw=1, label="beam without a hole"); a.set(xlabel="across the plate (mm)", ylabel=r"$\sigma_{xx}$ (MPa)"); a.set_title("sample_over_line", family="monospace", fontsize=11.5); a.legend(ncol=3, loc="lower right", fontsize=10)
    save(fig, "appA_views.pdf")


def beam_and_error(m, s, U):
    b = M.line_mesh(1.2, 24); q = FESystem(b, Beam2DEulerBernoulli()); q.assemble_stiffness(2.1e11 * 0.02 * 0.02 ** 3 / 12); q.fix_dofs([0], ["uy", "rz"]); q.add_nodal_force([24], "uy", -40.0); V = q.solve_static()
    wrong, right = viz.displacement_vectors(b, V), viz.displacement_vectors(q, V); num("BeamTip", "%.2f" % (-1e3 * V.component("uy")[-1])); print("beam", wrong[-1], right[-1]); assert abs(wrong[-1][1]) < 1e-15 and abs(right[-1][1]) > 1e-4
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 2.9), layout="constrained", width_ratios=[1, 1.25, 1.25]); a = ax[0]; x = b.nodes[:, 0]; f = 40
    a.plot(x, 0 * x, "--", color=GREY); a.plot(x + f * wrong[:, 0], f * wrong[:, 1] - 0.0, color=RED, lw=3, label="only the mesh"); a.plot(x + f * right[:, 0], f * right[:, 1], color=BLUE, lw=3, label="the system"); a.set(xlabel="x (m)", ylabel="y (m), enlarged", title="plot of a beam"); a.legend(loc="lower left", fontsize=10)
    # reduced model: three loads at the end, asked for a load at the hole
    snaps = []; F0 = np.array(s.F); P = m.node_sets["PULL"]
    for d in ("ux", "uy", "uz"):
        s.F[:] = 0; s.add_nodal_force(P, d, 1000.0); snaps.append(np.asarray(s.solve_static()))
    V3 = np.linalg.qr(np.array(snaps).T)[0]; s.F[:] = 0; s.add_nodal_force("HOLE", "uy", -FORCE); W = np.asarray(s.solve_static()); K = s.K; Wr = V3 @ np.linalg.solve(V3.T @ (K @ V3), V3.T @ s.F); s.F[:] = F0
    out = viz.field_error(s, W, Wr); err = np.asarray(out[3]); met = out[4]; num("RomErr", "%.0f\\,\\%%" % (100 * met["rel_l2_displacement"])); num("RomMax", "%.0f\\,\\%%" % (100 * met["rel_max"])); size = np.linalg.norm(W.reshape(-1, 3), axis=1); num("RomDiff", "%.0f\\,\\%%" % (100 * abs(size - np.linalg.norm(Wr.reshape(-1, 3), axis=1)).max() / size.max()))
    for a, v, t, c in ((ax[1], size, "full model", "turbo"), (ax[2], err, "error of the reduced model", "magma_r")):
        p = Picture((1300, 760)); viz.plot_field(m, 1e3 * np.asarray(v), cmap=c, clim=(0, 1e3 * size.max()) if c == "turbo" else (0, 1e3 * err.max()), show_edges=True, edge_color=pal.INK, scalar_bar_title=" ", title=" ", show=False, plotter=p.pl); p.pl.remove_scalar_bar(); p.view((-0.45, -1.0, 1.1), up=(0, 0, 1), zoom=1.35); show(a, p); a.set_title(t)
        fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1e3 * float(np.max(v))), cmap=c), ax=a, shrink=0.8, label=r"$\mu$m")
    save(fig, "appA_compare.pdf")


def main():
    viz.set_off_screen(True)
    with tempfile.TemporaryDirectory() as d:
        m, s, U = exchange(Path(d)); faults(Path(d))
    generators(); dispatcher(); results(m, s, U); pictures(m, s, U); beam_and_error(m, s, U)
    (TAB / "numbers_appA_v4.tex").write_text("% generated by scripts/appA_mesh_tools.py -- do not edit\n" + "".join("\\newcommand{\\%s}{%s\\xspace}\n" % q for q in N.items()), encoding="utf-8")
    print("\n".join("%s = %s" % q for q in N.items()))


if __name__ == "__main__":
    main()
