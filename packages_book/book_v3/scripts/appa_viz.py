# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
appa_viz.py -- figures and number macros for the visualisation section of Appendix A.

Four checks, each drawn from the package:
  formulation   a 2-D Euler beam, plotted with and without the element formulation
  mode          four frames of the first mode, one scale and one colour range
  compare       a rank-2 POD of a plane-stress strip against the full solution
  model         loads and supports, and a line sample of a hex cantilever

Writes:
  figures/appa_viz_form.pdf
  figures/appa_viz_mode.pdf
  figures/appa_viz_compare.pdf
  figures/appa_viz_probe.pdf
  tables/numbers_appa_viz.tex

Run from the repository root:
  python packages_book/book_v3/scripts/appa_viz.py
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
for src in (
    os.path.join(ROOT, "fea_engine", "src"),
    os.path.join(ROOT, "rom_engine", "src"),
):
    if os.path.isdir(src):
        sys.path.insert(0, src)

FIG = os.path.join(BOOK, "figures")
TAB = os.path.join(BOOK, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.grid": False, "figure.dpi": 150})


def crop(path):
    from PIL import Image

    im = np.asarray(Image.open(path).convert("RGB"))
    nz = np.where((im < 245).any(2))
    if nz[0].size == 0:
        return im
    return im[max(nz[0].min() - 6, 0) : nz[0].max() + 6, max(nz[1].min() - 6, 0) : nz[1].max() + 6]


def show_row(paths, labels, out, figsize):
    fig, axs = plt.subplots(1, len(paths), figsize=figsize)
    if len(paths) == 1:
        axs = [axs]
    for ax, path, lab in zip(axs, paths, labels):
        ax.imshow(crop(path))
        ax.set_title(lab, fontsize=8, loc="left")
        ax.axis("off")
    fig.tight_layout(w_pad=0.4)
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)


def beam():
    from fea_engine import Beam2DEulerBernoulli, EI_beam, FESystem, Material, Section
    from fea_engine.mesh import line_mesh
    from fea_engine.visualization import displacement_vectors, plot_deformed

    mat = Material(E=2.1e11, nu=0.3, rho=7850.0)
    sec = Section(A=2.0e-4, I=1.0e-8)
    mesh = line_mesh(1.2, 24)
    sys = FESystem(mesh, Beam2DEulerBernoulli())
    sys.assemble_stiffness(EI_beam(mat, sec))
    sys.assemble_mass(mat.rho * sec.A)
    sys.fix_dofs([0], [0, 1])
    tip = len(mesh.nodes) - 1
    sys.add_nodal_force([tip], 0, -40.0)
    U = np.asarray(sys.solve_static(), dtype=float)
    uy = U[0::2]
    naive = displacement_vectors(mesh, U)
    aware = displacement_vectors(mesh, U, formulation=sys)
    freq, shapes = sys.solve_modal(n_modes=1)
    mode = np.asarray(shapes, dtype=float).reshape(-1)
    if mode.ndim > 1:
        mode = mode[:, 0]
    return {
        "mesh": mesh,
        "sys": sys,
        "U": U,
        "uy_tip": float(uy[tip]),
        "naive_tip": naive[tip].copy(),
        "aware_tip": aware[tip].copy(),
        "freq": float(np.asarray(freq).reshape(-1)[0]),
        "mode": mode,
        "plot_deformed": plot_deformed,
    }


def _beam_xy(mesh, vec, scale):
    nodes = np.asarray(mesh.nodes, dtype=float)
    xy = np.zeros((len(nodes), 2))
    xy[:, 0] = nodes[:, 0]
    if nodes.shape[1] > 1:
        xy[:, 1] = nodes[:, 1]
    xy[:, 0] += scale * vec[:, 0]
    xy[:, 1] += scale * vec[:, 1]
    return xy


def fig_formulation(b, tmp):
    from fea_engine.visualization import displacement_vectors

    naive = displacement_vectors(b["mesh"], b["U"])
    aware = displacement_vectors(b["mesh"], b["U"], formulation=b["sys"])
    scale = 8.0
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharex=True, sharey=True)
    panels = [
        (axs[0], naive, "(a) first mesh dimension"),
        (axs[1], aware, "(b) formulation passed"),
    ]
    base = _beam_xy(b["mesh"], np.zeros((len(b["mesh"].nodes), 3)), 0.0)
    for ax, vec, lab in panels:
        ax.plot(base[:, 0], base[:, 1], color="0.65", lw=1.0, ls="--")
        xy = _beam_xy(b["mesh"], vec, scale)
        ax.plot(xy[:, 0], xy[:, 1], color="#2b6cb0", lw=2.0)
        ax.set_title(lab, fontsize=8, loc="left")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (m)")
    axs[0].set_ylabel("y (m)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "appa_viz_form.pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_mode(b, tmp):
    from fea_engine.visualization import displacement_vectors, mode_history

    hist = mode_history(b["mode"], n_frames=16, n_cycles=1)
    vecs = [displacement_vectors(b["mesh"], hist[k], formulation=b["sys"]) for k in range(len(hist))]
    mag = [np.linalg.norm(v, axis=1) for v in vecs]
    peak = float(max(m.max() for m in mag))
    span = float(np.ptp(b["mesh"].nodes[:, 0]))
    scale = 0.18 * span / peak if peak > 0 else 1.0
    picks = [0, 4, 8, 12]
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.2), sharex=True, sharey=True)
    base = _beam_xy(b["mesh"], np.zeros((len(b["mesh"].nodes), 3)), 0.0)
    last = None
    for ax, k, lab in zip(axs, picks, ["(a) frame 0", "(b) frame 4", "(c) frame 8", "(d) frame 12"]):
        ax.plot(base[:, 0], base[:, 1], color="0.75", lw=0.8, ls="--")
        xy = _beam_xy(b["mesh"], vecs[k], scale)
        last = ax.scatter(xy[:, 0], xy[:, 1], c=mag[k], s=10, cmap="viridis", vmin=0.0, vmax=peak)
        ax.plot(xy[:, 0], xy[:, 1], color="0.2", lw=0.6)
        ax.set_title(lab, fontsize=8, loc="left")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (m)")
    axs[0].set_ylabel("y (m)")
    fig.colorbar(last, ax=axs, fraction=0.025, pad=0.02, label="|u|")
    fig.savefig(os.path.join(FIG, "appa_viz_mode.pdf"), bbox_inches="tight")
    plt.close(fig)
    return scale, picks


def plate_compare(tmp):
    from fea_engine import FESystem, Material, Quad4PlaneStress
    from fea_engine.material import D_plane_stress
    from fea_engine.mesh import rectangle_mesh
    from fea_engine.visualization import field_error, set_off_screen
    from rom_engine import PodBasis

    set_off_screen(True)
    L, H, t = 1.6, 0.4, 0.02
    mesh = rectangle_mesh(L, H, 32, 8)
    mat = Material(E=2.1e11, nu=0.3, rho=7850.0)
    sys = FESystem(mesh, Quad4PlaneStress(), thickness=t)
    sys.assemble_stiffness(D_plane_stress(mat))
    root = mesh.select_nodes(x=0.0)
    sys.fix_dofs(root, [0, 1])
    tip = np.where(np.abs(mesh.nodes[:, 0] - L) < 1e-12)[0]
    snaps = []
    for node in tip:
        sys.F[:] = 0.0
        sys.add_nodal_force([int(node)], 1, -800.0)
        snaps.append(np.asarray(sys.solve_static(), dtype=float))
    S = np.column_stack(snaps)
    # Query load is on the top edge, so it is not a combination of the tip-node snapshots.
    top = np.where(np.abs(mesh.nodes[:, 1] - H) < 1e-12)[0]
    sys.F[:] = 0.0
    sys.add_nodal_force(top, 1, -800.0)
    U = np.asarray(sys.solve_static(), dtype=float)
    free = np.asarray(sys.free_dofs, dtype=int)
    U1 = _project(S, U, free, 1)
    U3 = _project(S, U, free, 3)
    _, fv, rv, err, metrics = field_error(sys, U, U3, field="displacement")
    _, _, _, _, m1 = field_error(sys, U, U1, field="displacement")
    from fea_engine.visualization import displacement_vectors

    scale = 0.08 * L / max(float(np.max(np.linalg.norm(displacement_vectors(mesh, U), axis=1))), 1e-30)
    panels = [
        (fv, displacement_vectors(mesh, U), "(a) full-order", "viridis", None),
        (rv, displacement_vectors(mesh, U3), "(b) reduced, 3 modes", "viridis", (float(fv.min()), float(fv.max()))),
        (err, displacement_vectors(mesh, U), "(c) error", "magma", None),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.5))
    quads = np.asarray(mesh.elements, dtype=int)
    for ax, (vals, vec, lab, cmap, clim) in zip(axs, panels):
        xy = np.asarray(mesh.nodes, dtype=float)[:, :2] + scale * vec[:, :2]
        verts = xy[quads]
        face = vals[quads].mean(axis=1)
        pc = PolyCollection(verts, array=face, cmap=cmap, edgecolors="0.25", linewidths=0.15)
        if lab.startswith("(c)"):
            pc.set_clim(0.0, float(err.max()) if err.max() > 0 else 1.0)
        else:
            pc.set_clim(float(fv.min()), float(fv.max()))
        ax.add_collection(pc)
        ax.autoscale_view()
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(lab, fontsize=8, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "appa_viz_compare.pdf"), bbox_inches="tight")
    plt.close(fig)
    return {
        "n_snap": S.shape[1],
        "rel2": float(metrics["rel_l2_displacement"]),
        "relmax": float(metrics["rel_max"]),
        "rel1": float(m1["rel_l2_displacement"]),
        "nodes": len(mesh.nodes),
        "elems": len(mesh.elements),
    }


def _project(S, U, free, rank):
    from rom_engine import PodBasis

    pod = PodBasis().fit(S[free, :], n_modes=rank)
    q = pod.V.T @ U[free]
    out = np.zeros_like(U)
    out[free] = pod.V @ q
    return out


def probe(tmp):
    from fea_engine import FESystem, Hex8Solid3D, Material
    from fea_engine.material import D_solid3d
    from fea_engine.mesh import box_mesh
    from fea_engine.visualization import plot_model, sample_over_line, set_off_screen

    set_off_screen(True)
    L, B, H = 4.0, 0.4, 0.4
    E = 2.1e11
    mesh = box_mesh(L, B, H, 16, 2, 2)
    mat = Material(E=E, nu=0.3, rho=7850.0)
    sys = FESystem(mesh, Hex8Solid3D())
    sys.assemble_stiffness(D_solid3d(mat))
    sys.fix_dofs(mesh.select_nodes(x=0.0), [0, 1, 2])
    tip = mesh.select_nodes(x=L)
    P = -2000.0
    sys.add_nodal_force(tip, 2, P)
    U = np.asarray(sys.solve_static(), dtype=float)
    shot = os.path.join(tmp, "model.png")
    plot_model(
        sys, U=U, field="displacement", scale="auto", show_reactions=False,
        screenshot=shot, show=False, off_screen=True, window_size=(640, 360),
    )
    line = sample_over_line(
        mesh, "uz", (0.0, B / 2, H / 2), (L, B / 2, H / 2),
        n_samples=41, U=U, formulation=sys,
    )
    x = np.asarray(line["distance"])
    uz = np.asarray(line["values"])
    I = B * H**3 / 12.0
    eb = P * x**2 * (3.0 * L - x) / (6.0 * E * I)
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    panel = crop(shot)
    axs[0].imshow(panel[28:] if panel.shape[0] > 40 else panel)
    axs[0].set_title("(a) loads and supports", fontsize=8, loc="left")
    axs[0].axis("off")
    axs[1].plot(x, 1e3 * uz, color="#2b6cb0", label="line sample")
    axs[1].plot(x, 1e3 * eb, color="#c0392b", ls="--", label="Euler–Bernoulli")
    axs[1].set_xlabel("distance along the centre line (m)")
    axs[1].set_ylabel("$u_z$ (mm)")
    axs[1].set_title("(b) sample along the axis", fontsize=8, loc="left")
    axs[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "appa_viz_probe.pdf"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    tip_uz = float(uz[-1])
    eb_tip = float(eb[-1])
    return {
        "nodes": len(mesh.nodes),
        "elems": len(mesh.elements),
        "tip": tip_uz,
        "eb": eb_tip,
        "gap": abs(tip_uz - eb_tip) / abs(eb_tip),
        "n_sample": len(x),
    }


def write_numbers(rows):
    path = os.path.join(TAB, "numbers_appa_viz.tex")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("% Generated by scripts/appa_viz.py\n")
        for key, val in rows:
            fh.write(f"\\newcommand{{\\{key}}}{{{val}\\xspace}}\n")
    print("wrote", path)


def main():
    import pyvista as pv

    pv.OFF_SCREEN = True
    tmp = os.path.join(FIG, "_appa_viz_tmp")
    os.makedirs(tmp, exist_ok=True)
    b = beam()
    fig_formulation(b, tmp)
    scale, picks = fig_mode(b, tmp)
    cmp_ = plate_compare(tmp)
    pr = probe(tmp)
    naive = b["naive_tip"]
    aware = b["aware_tip"]
    rows = [
        ("cmaVizBeamL", "1.2"),
        ("cmaVizBeamTip", f"{abs(b['uy_tip']) * 1e3:.3f}"),
        ("cmaVizNaiveX", f"{naive[0] * 1e3:.3f}"),
        ("cmaVizNaiveY", f"{naive[1] * 1e3:.3f}"),
        ("cmaVizAwareX", f"{aware[0] * 1e3:.3f}"),
        ("cmaVizAwareY", f"{aware[1] * 1e3:.3f}"),
        ("cmaVizFreq", f"{b['freq']:.2f}"),
        ("cmaVizModeScale", f"{scale:.3g}"),
        ("cmaVizSnap", str(cmp_["n_snap"])),
        ("cmaVizNodes", str(cmp_["nodes"])),
        ("cmaVizElems", str(cmp_["elems"])),
        ("cmaVizRelOne", f"{100 * cmp_['rel1']:.2f}"),
        ("cmaVizRelThree", f"{100 * cmp_['rel2']:.2f}"),
        ("cmaVizRelMax", f"{100 * cmp_['relmax']:.2f}"),
        ("cmaVizProbeNodes", str(pr["nodes"])),
        ("cmaVizProbeElems", str(pr["elems"])),
        ("cmaVizProbeTip", f"{abs(pr['tip']) * 1e3:.3f}"),
        ("cmaVizProbeEb", f"{abs(pr['eb']) * 1e3:.3f}"),
        ("cmaVizProbeGap", f"{100 * pr['gap']:.1f}"),
        ("cmaVizProbeN", str(pr["n_sample"])),
    ]
    write_numbers(rows)
    print("beam tip uy", b["uy_tip"], "naive", naive, "aware", aware, "f1", b["freq"])
    print("compare", cmp_)
    print("probe", pr)
    import shutil

    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
