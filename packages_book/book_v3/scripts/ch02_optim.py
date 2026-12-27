# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch02_optim.py -- figures, table and number macros for the mesh-refinement section of Chapter 2.

Three runs, none of them a remesh from CAD:
  quality   a rectangle sheared into a parallelogram, aspect quality, no solve
  Cook      Cook's membrane, the relative energy-difference indicator
  step      a stepped tension bar, the same indicator against the end displacement

Writes:
  figures/ch02_optim_quality.pdf
  figures/ch02_optim_cook.pdf
  figures/ch02_optim_step.pdf
  tables/ch02_optim.tex
  tables/numbers_ch02_optim.tex

Run from the repository root:
  python packages_book/book_v3/scripts/ch02_optim.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

HERE = os.path.dirname(os.path.abspath(__file__))
BOOK = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(BOOK, "..", ".."))
SRC = os.path.join(ROOT, "fea_engine", "src")
if os.path.isdir(SRC):
    sys.path.insert(0, SRC)

FIG = os.path.join(BOOK, "figures")
TAB = os.path.join(BOOK, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

plt.rcParams.update({"font.size": 8, "axes.grid": False, "figure.dpi": 150})
BLUE, ORANGE, RED, GREY = "#2b6cb0", "#dd8a2f", "#c0392b", "0.45"
NUM: dict[str, str] = {}

from fea_engine import D_plane_stress, FESystem, Material, Tri3PlaneStress  # noqa: E402
from fea_engine.mesh import Mesh, min_angles, rectangle_mesh, weld_meshes  # noqa: E402
from fea_engine.mesh_optimization import (  # noqa: E402
    element_areas,
    element_quality,
    make_quality_criterion,
    make_zz1_criterion,
    optimize_mesh,
    split_quads_to_tri3,
    zz1_error,
)


def num(key, value):
    NUM[key] = value


def fmt(x, n=3):
    return f"{x:.{n}f}"


def pct(x, n=2):
    return f"{100.0 * x:.{n}f}"


def sci(x):
    if x == 0:
        return "0"
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def draw_tris(ax, mesh, values, cmap, vmin, vmax, title):
    polys = [mesh.nodes[e] for e in mesh.elements]
    lw = 0.35 if len(mesh.elements) < 250 else 0.08
    coll = PolyCollection(
        polys, array=np.asarray(values), cmap=cmap, edgecolors="0.2", linewidths=lw
    )
    coll.set_clim(vmin, vmax)
    ax.add_collection(coll)
    ax.autoscale_view()
    pad_x = 0.04 * (mesh.nodes[:, 0].max() - mesh.nodes[:, 0].min())
    pad_y = 0.06 * (mesh.nodes[:, 1].max() - mesh.nodes[:, 1].min())
    ax.set_xlim(mesh.nodes[:, 0].min() - pad_x, mesh.nodes[:, 0].max() + pad_x)
    ax.set_ylim(mesh.nodes[:, 1].min() - pad_y, mesh.nodes[:, 1].max() + pad_y)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8)
    return coll


def sheared_strip():
    mesh = split_quads_to_tri3(rectangle_mesh(3.0, 1.0, 18, 6))
    nodes = mesh.nodes.copy()
    nodes[:, 0] += 0.75 * nodes[:, 1]
    return Mesh(nodes, mesh.elements.copy(), dim=2)


def cook_mesh(nx, ny):
    nodes = []
    for i in range(nx + 1):
        x = 48.0 * i / nx
        yb = 44.0 * i / nx
        yt = 44.0 + 16.0 * i / nx
        for j in range(ny + 1):
            nodes.append([x, yb + (yt - yb) * j / ny])
    nodes = np.asarray(nodes, float)

    def nid(i, j):
        return i * (ny + 1) + j

    quads = []
    for i in range(nx):
        for j in range(ny):
            quads.append([nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)])
    return split_quads_to_tri3(Mesh(nodes, np.asarray(quads, int), dim=2))


def cook_setup(fs, mesh):
    fs.fix_dofs(mesh.nodes_on_line(0, 0.0), [0, 1])
    right = np.where(np.isclose(mesh.nodes[:, 0], 48.0))[0]
    right = right[np.argsort(mesh.nodes[right, 1])]
    pairs = [(int(right[k]), int(right[k + 1])) for k in range(len(right) - 1)]
    fs.add_consistent_edge_load(pairs, 1, traction=1.0 / 16.0, thickness=1.0)


def cook_solve(mesh, D):
    fs = FESystem(mesh, Tri3PlaneStress(), thickness=1.0, sparse=False)
    fs.assemble_stiffness(D)
    cook_setup(fs, mesh)
    U = fs.solve_static()
    err, err_e = zz1_error(mesh, Tri3PlaneStress(), D, U)
    right = np.where(np.isclose(mesh.nodes[:, 0], 48.0))[0]
    k = int(right[np.argmin(np.abs(mesh.nodes[right, 1] - 52.0))])
    return float(err), err_e, float(U[2 * k + 1])


def step_mesh(n_long, n_tall):
    left = rectangle_mesh(2.0, 2.0, n_long, n_tall)
    right = rectangle_mesh(2.0, 1.0, n_long, n_tall // 2, x0=2.0, y0=0.0)
    return split_quads_to_tri3(weld_meshes(left, right))


def step_setup(fs, mesh):
    fs.fix_dofs(mesh.nodes_on_line(0, 0.0), [0, 1])
    right = mesh.nodes_on_line(0, 4.0)
    right = right[np.argsort(mesh.nodes[right, 1])]
    pairs = [(int(right[k]), int(right[k + 1])) for k in range(len(right) - 1)]
    fs.add_consistent_edge_load(pairs, 0, traction=1.0e7, thickness=1.0)


def step_solve(mesh, D):
    fs = FESystem(mesh, Tri3PlaneStress(), thickness=1.0, sparse=False)
    fs.assemble_stiffness(D)
    step_setup(fs, mesh)
    U = fs.solve_static()
    err, err_e = zz1_error(mesh, Tri3PlaneStress(), D, U)
    tip = mesh.nodes_on_line(0, 4.0)
    return float(err), err_e, float(U[2 * tip].mean())


def patch_indicator():
    mesh = split_quads_to_tri3(rectangle_mesh(2.0, 1.0, 6, 3))
    nu, eps = 0.3, 1.0e-3
    D = D_plane_stress(Material(E=2.1e11, nu=nu, rho=1.0))
    U = np.zeros(2 * len(mesh.nodes))
    U[0::2] = eps * mesh.nodes[:, 0]
    U[1::2] = -nu * eps * mesh.nodes[:, 1]
    err, err_e = zz1_error(mesh, Tri3PlaneStress(), D, U)
    return float(err), float(np.max(err_e))


def right_triangle_quality():
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    mesh = Mesh(nodes, np.array([[0, 1, 2]], int), dim=2)
    return float(element_quality(mesh)[0])


def run_quality():
    mesh0 = sheared_strip()
    q0 = element_quality(mesh0)
    ang0 = min_angles(mesh0.nodes, mesh0.elements)
    mesh1, hist = optimize_mesh(
        mesh0,
        make_quality_criterion(criteria="aspect", quality=0.8, ratio=0.9),
        max_iter=4,
        fraction=0.4,
    )
    q1 = element_quality(mesh1)
    ang1 = min_angles(mesh1.nodes, mesh1.elements)
    area0 = float(element_areas(mesh0).sum())
    area1 = float(element_areas(mesh1).sum())

    fig = plt.figure(figsize=(7.5, 3.15), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.08], width_ratios=[1.2, 1.2, 1.0])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    cax = fig.add_subplot(gs[1, :2])
    c0 = draw_tris(ax0, mesh0, q0, "RdYlGn", 0.45, 1.0, f"(a) sheared, {len(mesh0.elements)} triangles")
    draw_tris(ax1, mesh1, q1, "RdYlGn", 0.45, 1.0, f"(b) after four passes, {len(mesh1.elements)}")
    fig.colorbar(c0, cax=cax, orientation="horizontal", label="aspect quality")
    bins = np.linspace(0.45, 1.0, 12)
    ax2.hist(q0, bins=bins, color=RED, alpha=0.75, label="before")
    ax2.hist(q1, bins=bins, color=BLUE, alpha=0.55, label="after")
    ax2.axvline(0.8, color="k", ls="--", lw=0.8)
    ax2.set_xlabel("aspect quality")
    ax2.set_ylabel("triangles")
    ax2.set_title("(c) quality", fontsize=8)
    ax2.legend(fontsize=6.5, frameon=False)
    fig.savefig(os.path.join(FIG, "ch02_optim_quality.pdf"))
    plt.close(fig)

    num("cmeOptQElemsA", str(len(mesh0.elements)))
    num("cmeOptQElemsB", str(len(mesh1.elements)))
    num("cmeOptQMinA", fmt(float(q0.min())))
    num("cmeOptQMinB", fmt(float(q1.min())))
    num("cmeOptQMeanA", fmt(float(q0.mean())))
    num("cmeOptQMeanB", fmt(float(q1.mean())))
    num("cmeOptQFracA", fmt(100.0 * float(np.mean(q0 >= 0.8)), 1))
    num("cmeOptQFracB", fmt(100.0 * float(np.mean(q1 >= 0.8)), 1))
    num("cmeOptQAngA", fmt(float(np.min(ang0)), 1))
    num("cmeOptQAngB", fmt(float(np.min(ang1)), 1))
    num("cmeOptQArea", fmt(area1, 3))
    num("cmeOptQIter", str(len(hist) - 1))
    return {
        "name": "sheared strip, quality",
        "n0": len(mesh0.elements),
        "n1": len(mesh1.elements),
        "m0": f"mean quality {q0.mean():.3f}",
        "m1": f"mean quality {q1.mean():.3f}",
        "met": "no",
    }


def run_cook():
    D = D_plane_stress(Material(E=1.0, nu=1.0 / 3.0, rho=1.0))
    mesh0 = cook_mesh(6, 6)
    err0, e0, uy0 = cook_solve(mesh0, D)
    mesh1, hist = optimize_mesh(
        mesh0,
        make_zz1_criterion(cook_setup, D, threshold=0.04),
        max_iter=4,
        fraction=0.3,
    )
    err1, e1, uy1 = cook_solve(mesh1, D)
    ref = cook_mesh(48, 48)
    err_ref, _, uy_ref = cook_solve(ref, D)

    rows = []
    for h in hist:
        err, _, uy = cook_solve(h["mesh"], D)
        rows.append((h["iteration"], h["n_elements"], err, uy))

    fig = plt.figure(figsize=(7.5, 3.35), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.08], width_ratios=[1.0, 1.0, 1.15])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    axh = fig.add_subplot(gs[0, 2])
    cax = fig.add_subplot(gs[1, :2])
    vmax = max(float(e0.max()), 1e-16)
    c0 = draw_tris(ax0, mesh0, e0, "magma", 0.0, vmax, f"(a) start, {len(mesh0.elements)} triangles")
    # The refined indicator is much smaller; its own scale keeps the pattern visible.
    draw_tris(
        ax1, mesh1, e1, "magma", 0.0, max(float(e1.max()), 1e-16),
        f"(b) refined, {len(mesh1.elements)}, own scale",
    )
    fig.colorbar(c0, cax=cax, orientation="horizontal", label="element indicator, starting mesh")
    it = [r[0] for r in rows]
    axh.plot(it, [100.0 * r[2] for r in rows], "o-", color=RED, ms=4, label="indicator")
    axh.set_xlabel("pass")
    axh.set_ylabel("indicator, %", color=RED)
    axh.tick_params(axis="y", labelcolor=RED)
    axt = axh.twinx()
    axt.plot(it, [r[3] for r in rows], "s--", color=BLUE, ms=4, label="tip")
    axt.axhline(uy_ref, color=GREY, ls=":", lw=0.9)
    axt.set_ylabel("tip deflection", color=BLUE)
    axt.tick_params(axis="y", labelcolor=BLUE)
    axh.set_title("(c) indicator and tip", fontsize=8)
    axh.set_xticks(it)
    fig.savefig(os.path.join(FIG, "ch02_optim_cook.pdf"))
    plt.close(fig)

    num("cmeOptCookElA", str(len(mesh0.elements)))
    num("cmeOptCookElB", str(len(mesh1.elements)))
    num("cmeOptCookZzA", pct(err0))
    num("cmeOptCookZzB", pct(err1))
    num("cmeOptCookUyA", fmt(uy0, 2))
    num("cmeOptCookUyB", fmt(uy1, 2))
    num("cmeOptCookUyR", fmt(uy_ref, 2))
    num("cmeOptCookZzR", pct(err_ref))
    num("cmeOptCookRefN", "48")
    num("cmeOptCookRefEl", str(len(ref.elements)))
    num("cmeOptCookIter", str(len(hist) - 1))
    gap0 = abs(uy0 - uy_ref) / abs(uy_ref)
    gap1 = abs(uy1 - uy_ref) / abs(uy_ref)
    num("cmeOptCookGapA", pct(gap0, 1))
    num("cmeOptCookGapB", pct(gap1, 1))
    return {
        "name": "Cook membrane, indicator",
        "n0": len(mesh0.elements),
        "n1": len(mesh1.elements),
        "m0": f"indicator {100 * err0:.2f}\\%",
        "m1": f"indicator {100 * err1:.2f}\\%",
        "met": "no" if err1 >= 0.04 else "yes",
    }


def run_step():
    D = D_plane_stress(Material(E=2.1e11, nu=0.3, rho=7850.0))
    mesh0 = step_mesh(6, 6)
    err0, e0, ux0 = step_solve(mesh0, D)
    mesh1, hist = optimize_mesh(
        mesh0,
        make_zz1_criterion(step_setup, D, threshold=0.015),
        max_iter=4,
        fraction=0.3,
    )
    err1, e1, ux1 = step_solve(mesh1, D)
    ref = step_mesh(24, 24)
    err_ref, _, ux_ref = step_solve(ref, D)

    rows = []
    for h in hist:
        err, _, ux = step_solve(h["mesh"], D)
        rows.append((h["iteration"], err, ux))

    fig = plt.figure(figsize=(7.5, 3.15), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.08], width_ratios=[1.15, 1.15, 1.05])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    axh = fig.add_subplot(gs[0, 2])
    cax = fig.add_subplot(gs[1, :2])
    c0 = draw_tris(ax0, mesh0, e0, "inferno", 0.0, max(float(e0.max()), 1e-16), f"(a) start, {len(mesh0.elements)} triangles")
    draw_tris(
        ax1, mesh1, e1, "inferno", 0.0, max(float(e1.max()), 1e-16),
        f"(b) refined, {len(mesh1.elements)}, own scale",
    )
    fig.colorbar(c0, cax=cax, orientation="horizontal", label="element indicator, starting mesh")
    it = [r[0] for r in rows]
    axh.plot(it, [1e3 * r[2] for r in rows], "o-", color=BLUE, ms=4, label="refined")
    axh.axhline(1e3 * ux_ref, color=GREY, ls="--", lw=0.9, label="fine mesh")
    axh.set_xlabel("pass")
    axh.set_ylabel("mean end displacement, mm")
    axh.set_title("(c) end displacement", fontsize=8)
    axh.legend(fontsize=6.5, frameon=False)
    axh.set_xticks(it)
    fig.savefig(os.path.join(FIG, "ch02_optim_step.pdf"))
    plt.close(fig)

    num("cmeOptStepElA", str(len(mesh0.elements)))
    num("cmeOptStepElB", str(len(mesh1.elements)))
    num("cmeOptStepZzA", pct(err0))
    num("cmeOptStepZzB", pct(err1))
    num("cmeOptStepUxA", fmt(1e3 * ux0, 4))
    num("cmeOptStepUxB", fmt(1e3 * ux1, 4))
    num("cmeOptStepUxR", fmt(1e3 * ux_ref, 4))
    num("cmeOptStepZzR", pct(err_ref))
    num("cmeOptStepRefEl", str(len(ref.elements)))
    num("cmeOptStepIter", str(len(hist) - 1))
    num("cmeOptStepGapA", pct(abs(ux0 - ux_ref) / abs(ux_ref), 2))
    num("cmeOptStepGapB", pct(abs(ux1 - ux_ref) / abs(ux_ref), 2))
    # where the largest indicator sits on the starting mesh
    cent = mesh0.nodes[mesh0.elements[int(np.argmax(e0))]].mean(0)
    num("cmeOptStepHotX", fmt(float(cent[0]), 2))
    num("cmeOptStepHotY", fmt(float(cent[1]), 2))
    return {
        "name": "stepped bar, indicator",
        "n0": len(mesh0.elements),
        "n1": len(mesh1.elements),
        "m0": f"indicator {100 * err0:.2f}\\%",
        "m1": f"indicator {100 * err1:.2f}\\%",
        "met": "yes" if err1 < 0.015 else "no",
    }


def write_table(rows):
    lines = [
        r"\begin{tabular}{@{}lrrll@{}}",
        r"\toprule",
        r"Run & Start & End & Start value & End value \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['name']} & {r['n0']} & {r['n1']} & {r['m0']} & {r['m1']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    with open(os.path.join(TAB, "ch02_optim.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def main():
    q_right = right_triangle_quality()
    err_patch, ee_patch = patch_indicator()
    num("cmeOptRightQ", fmt(q_right, 3))
    num("cmeOptPatchZz", sci(err_patch) if err_patch < 1e-12 else pct(err_patch))
    num("cmeOptPatchEe", sci(ee_patch) if ee_patch < 1e-12 else pct(ee_patch))

    rows = [run_quality(), run_cook(), run_step()]
    write_table(rows)
    path = os.path.join(TAB, "numbers_ch02_optim.tex")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("% generated by scripts/ch02_optim.py -- do not edit\n")
        for k, v in NUM.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}\\xspace}}\n")
    print("wrote", len(NUM), "macros")
    for k, v in NUM.items():
        print(f"  {k} = {v}")


if __name__ == "__main__":
    main()
