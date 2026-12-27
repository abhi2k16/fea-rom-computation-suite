# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
intro_pictures.py -- opening figures of Chapters 12, 13, 17 and 18, drawn from computed results.

ch08_idea.pdf      four solutions of the repaired plate, and one solution as a sum of the first basis shapes
ch09_loop.pdf      the positioning arm between controller, actuator and sensor
ch09_response.pdf  frequency response of the arm with the shape of the arm at each peak, full and reduced models
ch13_opening.pdf   contribution of every element of the plate to the reduced force, and the elements that replace the sum
ch13b_opening.pdf  roller on a pad: full solution against two reduced models that are wrong although they satisfy their own conditions
Run from the repository root:
    OMP_NUM_THREADS=1 PYTHONPATH=fea_engine/src:rom_engine/src xvfb-run -a python packages_book/book_v4/scripts/intro_pictures.py [ch08 ch09]
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pyvista as pv
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.offsetbox import AnnotationBbox, OffsetImage

import palette as pal
from ch17_assets import BLUE, FIG, GOLD, GREY, RED                                # also sets the figure style
from fea_engine import visualization as viz
from fea_engine.mesh import Mesh
from mesh_pictures import Picture, coloured, flat_view, show


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", dpi=250); plt.close(fig)


def cut(pic, pad=6):
    """Image without its white margins, white made transparent."""
    im = pic.image(); used = im[:, :, :3].min(axis=2) < 250; i, j = np.flatnonzero(used.any(axis=1)), np.flatnonzero(used.any(axis=0)); im = im[max(i[0] - pad, 0):i[-1] + pad, max(j[0] - pad, 0):j[-1] + pad, :3]; return np.dstack([im, np.where(im.min(axis=2) < 250, 255, 0).astype(np.uint8)])


def ch08():
    import ch08_assets as c
    from ch08_plate import Plate, cases
    s = c.plate(); P = s["P"]; al = np.arange(len(P.E)); B = P.strain_rows(range(len(P.E)), P.D); Q = ((1.0, 1.0, 0.0), (3.0, 3.0, 0.0), (1.0, 4.0, np.pi / 4), (0.4, 2.0, np.pi / 2)); fig = plt.figure(figsize=(9.8, 6.1), layout="constrained"); top, low = fig.subfigures(2, 1, height_ratios=[1.12, 1]); ax = top.subplots(1, 5, width_ratios=[1, 1, 1, 1, 0.07])
    for a, q in zip(ax, Q):
        pic = Picture((1100, 1100)); viz.plot_field(Mesh(P.X, P.E, 2), P.stress(P.solve(q), B, al), cmap="turbo", clim=(0, 4), show_edges=False, scalar_bar_title=" ", title=" ", show=False, plotter=pic.pl); [pic.pl.remove_scalar_bar(k) for k in list(pic.pl.scalar_bars.keys())]; flat_view(pic, (0, 0), 70); show(a, pic, "$t_1=%g$, $t_2=%g$, $\\varphi=%d^\\circ$" % (q[0], q[1], round(np.degrees(q[2]))), True, (4, 4, 4, 4))
    top.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(0, 4), "turbo"), cax=ax[4]); top.suptitle("(a) Four of the thousands of cases: stress / applied stress", fontsize=13)
    C = Plate(8, 8); T = np.array([C.solve(q) for q in cases(40, 0)]).T; V = np.linalg.svd(T, full_matrices=False)[0]; q = (0.4, 3.0, np.pi / 5); u = C.solve(q); K = C.stiffness(q); W = V[:, :12]; z = np.linalg.solve(W.T @ (K @ W), W.T @ (C.F @ C.load(q))); size = np.abs(z).max(); ax = low.subplots(1, 5); cols = np.array([pal.UPPER, pal.LOWER, pal.PLATE])[C.region]
    for a, w, t in zip(ax, (u, V[:, 0] * np.sign(z[0]), V[:, 1] * np.sign(z[1]), V[:, 2] * np.sign(z[2]), V[:, 3] * np.sign(z[3])), ("solution $\\ \\approx$",) + tuple("%s$%.2f\\times$ shape %d%s" % ("$+$ " * (k > 1), abs(z[k - 1]) / size, k, " $+\\dots$" * (k == 4)) for k in (1, 2, 3, 4))):
        d = C.lift(w).reshape(-1, 2); d = d - d.mean(axis=0); r = C.X - C.X.mean(axis=0); om = (r[:, 0] * d[:, 1] - r[:, 1] * d[:, 0]).sum() / (r ** 2).sum(); d = d - om * np.c_[-r[:, 1], r[:, 0]]; Y = C.X + 20 * d / np.abs(d).max(); a.add_collection(PolyCollection(Y[C.E], facecolors=cols, edgecolors=pal.INK, linewidths=0.35)); a.set(xlim=(-128, 128), ylim=(-128, 128), aspect="equal", title=t); a.axis("off")
    low.suptitle("(b) One solution as a sum of a few fixed shapes (displacements enlarged)", fontsize=13); save(fig, "ch08_idea.pdf"); print("amplitudes", np.round(z[:12] / size, 3))


def ch09():
    import ch09_assets as c
    s = c.arm(); A, w, H = s["A"], s["w"], s["H"]; X, E8 = A.mesh.nodes, A.mesh.elements[:, :8]; i, j = A.nodes; f = np.sqrt(A.lam) / A.w1
    def body(Y, col, size=(2200, 1000), zoom=1.7, extra=None):
        pic = Picture(size); coloured(pic, Mesh(Y, E8, 3), np.zeros(len(E8)), (col, col)); pic.pl.add_mesh(pv.Box((-14, 0, -8, 48, -14, 26)), color=pal.STEEL)
        if extra:
            extra(pic)
        pic.view((-0.35, -1.0, 0.75), (0, 0, 1), zoom); return pic
    def marks(pic):
        pic.pl.add_mesh(pv.Cylinder(center=X[i] + (0, 0, 14), direction=(0, 0, 1), radius=5.5, height=26), color=pal.LOAD); pic.pl.add_mesh(pv.Sphere(radius=5.5, center=X[j] + (0, 0, 3)), color=pal.RED)
    P = matplotlib.patches; pic = body(X, pal.UPPER, extra=marks); im = pic.image(); used = im[:, :, :3].min(axis=2) < 250; r, k = np.flatnonzero(used.any(axis=1)), np.flatnonzero(used.any(axis=0)); at = lambda p: (pic.at(p) - (k[0], r[0])) / (k[-1] - k[0]); shot = im[r[0]:r[-1], k[0]:k[-1], :3]; h = (r[-1] - r[0]) / (k[-1] - k[0]); fig, a = plt.subplots(figsize=(9.8, 4.5), layout="constrained"); x0, x1, y0 = 0.6, 9.2, 0.0; L = x1 - x0; a.imshow(shot, extent=(x0, x1, y0, y0 + h * L), interpolation="lanczos", zorder=1); pos = lambda p: (x0 + at(p)[0] * L, y0 + (h - at(p)[1]) * L); act, sen = pos(X[i] + (0, 0, 28)), pos(X[j] + (0, 0, 8)); yb = y0 + h * L + 0.75
    a.add_patch(P.FancyBboxPatch((4.0, yb), 2.4, 0.95, boxstyle="round,pad=0.08", fc=pal.LEVER, ec=pal.INK)); a.text(5.2, yb + 0.47, "controller with\nreduced model", ha="center", va="center"); line = dict(lw=2.6, solid_capstyle="round", zorder=2); a.plot([4.0 - 0.08, act[0], act[0]], [yb + 0.47, yb + 0.47, act[1] + 0.5], color=pal.LOAD, **line); a.annotate("", (act[0], act[1] + 0.05), (act[0], act[1] + 0.6), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=2.6, mutation_scale=18, shrinkA=0, shrinkB=0)); a.plot([sen[0], sen[0], 7.0], [sen[1], yb + 0.47, yb + 0.47], color=pal.RED, **line); a.annotate("", (6.5, yb + 0.47), (7.1, yb + 0.47), arrowprops=dict(arrowstyle="-|>", color=pal.RED, lw=2.6, mutation_scale=18, shrinkA=0, shrinkB=0)); a.text(act[0] - 0.15, yb - 0.25, "force $u$", color=pal.LOAD, ha="right"); a.text(sen[0] - 0.15, yb - 0.25, "measured\ndisplacement $y$", color=pal.RED, ha="right", va="center"); piv = pos((0, 0, 0)); a.text(piv[0] + 0.25, piv[1] - 0.55, "clamped pivot"); m = pos((170, 0, 0)); a.text(m[0] + 0.15, m[1] - 0.4, "%s unknowns, of which the controller sees one" % "{:,}".format(A.n)); a.set(xlim=(0.2, 9.9), ylim=(-0.75, yb + 1.15), aspect="equal"); a.axis("off"); save(fig, "ch09_loop.pdf")
    m = c.reductions(8); top = np.abs(H); fig, a = plt.subplots(figsize=(9.8, 5.4), layout="constrained"); a.semilogy(w, top, color="k", lw=4, alpha=0.3, label="full model, %s states" % "{:,}".format(2 * A.n)); a.semilogy(w, np.abs(m["low"](w)), "--", color=GOLD, lw=2, label="four lowest modes, 8 states"); a.semilogy(w, np.abs(m["bt"](w)), color=BLUE, lw=1.6, label="balanced truncation, 8 states"); a.set(xlabel="frequency / first natural frequency", ylabel="displacement at the sensor / force (mm/N)", ylim=(1.5e-7, 60), xlim=(-0.8, 31.5)); place = {0: (2.2, 1.6), 1: (3.4, 1.2e-5), 2: (8.6, 1.6), 3: (12.6, 5e-6), 4: (15.6, 0.35), 6: (26.2, 0.05)}
    for q, (x, y) in place.items():
        U = np.zeros(X.size); U[A.free] = A.V[:, q]; U = U.reshape(-1, 3); seen = s["peak"][q] / s["peak"].max() > 1e-6; pc = cut(body(X + 34 * U / np.abs(U).max(), pal.UPPER if seen else "#d5d8df")); g = f[q]; v = np.interp(g, w, top); a.annotate("", (g, (1.35 if seen else 0.75) * v), (x, y / 3.2 if seen else 4.2 * y), arrowprops=dict(arrowstyle="-", color=pal.INK if seen else "0.6", lw=1.1, ls="-" if seen else ":")); a.add_artist(AnnotationBbox(OffsetImage(pc, zoom=0.068), (x, y), frameon=False)); a.text(x, y * 6.0 if seen else y / 9, "mode %d%s" % (q + 1, "" if seen else ", unseen"), ha="center", fontsize=11, color="k" if seen else "0.45")
    a.legend(loc="upper right", fontsize=11); save(fig, "ch09_response.pdf")


def ch13():
    """Plate of Chapter 17: contribution of every element to the first reduced force, and the few weighted elements that replace the sum."""
    import ch13_assets as c
    p = c.plate(); G, b = p.matrix(p.Q); e = p.ecsw(G, b, 1e-6); w = e.weights; q = p.Q[:, -1]; k = 0; f = np.einsum("eji,ej->ei", p.V[p.dofs], p.ef(np.arange(len(p.dofs)), (p.V @ q)[p.dofs]))[:, k]; sg = np.sign(f.sum()); f = sg * f; Y = p.mesh.nodes + (p.V @ q).reshape(-1, 2); E = p.mesh.elements; sel = np.flatnonzero(w > 0); mid = Y[E].mean(axis=1); full, few = f.sum(), (w * f)[sel].sum(); print("sum", full, few, few / full - 1); fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.7), layout="constrained"); lim = np.abs(f).max()
    for a, on in zip(ax, (False, True)):
        a.add_collection(PolyCollection(Y[E], array=None if on else f, facecolors="#eef1f5" if on else None, cmap="Spectral_r", clim=(-lim, lim), edgecolors="0.75" if on else "face", linewidths=0.15)); a.add_patch(plt.Rectangle((-0.03, -0.05), 0.03, 0.15, fc=pal.STEEL, ec=pal.INK)); a.set(xlim=(-0.06, 0.98), ylim=(-0.08, 0.66), aspect="equal"); a.axis("off")
    m = matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(-1, 1), "Spectral_r"); cb = fig.colorbar(m, ax=ax[0], orientation="horizontal", shrink=0.7, pad=0.02); cb.set_label("contribution of an element (largest = 1)"); a = ax[1]; a.add_collection(PolyCollection(Y[E[sel]], facecolors=pal.RED, edgecolors=pal.INK, linewidths=0.5)); top = w[sel].max(); a.scatter(*mid[sel].T, s=1500 * w[sel] / top, facecolors=pal.UPPER, edgecolors=pal.INK, alpha=0.45, zorder=3); m = matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(-1, 1), "Spectral_r"); ax[0].set_title("Sum over {:,} elements".format(len(E))); a.set_title("Weighted sum over %d elements" % len(sel)); a.text(0.0, 0.52, "size of a circle: weight,\nfrom %.0f to %.0f" % (w[sel].min(), top), fontsize=12)
    save(fig, "ch13_opening.pdf")


def ch13b():
    """Pad and roller of Chapter 18: full solution against two reduced models that satisfy their own contact conditions."""
    import ch13b_assets as c
    P = c.pad()["P"]; X, E = P.mesh.nodes, P.mesh.elements; M = {k: (U, W) for _, U, W, k in c.models()}; a_, b_ = (52.1, 2.5), (102.6, 3.0); u1, l1 = P.solve(*a_); u2, l2 = P.solve(*b_); s1, m1 = c.answer(*M["signed"], a_); s2, m2 = c.answer(*M["nmf"], b_); print("signed", np.abs(s1).max(), m1.min(), m1.max(), l1.max(), "outside", np.abs(s2).max()); cases = ((u1, l1, a_, "Full model, roller at a trained place"), (s1, m1, a_, "Reduced: signed force vectors"), (u2, l2, b_, "Full model, roller at an untrained place"), (s2, m2, b_, "Reduced: trained non-negative vectors")); fig, ax = plt.subplots(2, 2, figsize=(9.8, 5.0), layout="constrained")
    for a, (u, l, (x0, d), t) in zip(ax.ravel(), cases):
        z = np.zeros(X.size); z[P.free] = u; Y = X + z.reshape(-1, 2); a.add_collection(PolyCollection(Y[E], facecolors=pal.UPPER, edgecolors=pal.UPPER, linewidths=0.3)); Z = Y.reshape(121, 31, 2).transpose(1, 0, 2); [a.plot(*Z[q].T, color=pal.INK, lw=0.35) for q in range(0, 31, 3)]; [a.plot(*Z[:, q].T, color=pal.INK, lw=0.35) for q in range(0, 121, 3)]; a.add_patch(plt.Rectangle((-3, -4), 126, 4, fc=pal.STEEL, ec=pal.INK)); x = np.linspace(-20, 20, 200); a.fill_between(x0 + x, 30 - d + x ** 2 / 40, 30 - d + 10, color=pal.STEEL, alpha=0.85, lw=0); a.plot(x0 + x, 30 - d + x ** 2 / 40, color=pal.INK, lw=1.2); top = P.top; scale = 9.0 / l1.max()
        for i in np.flatnonzero(np.abs(l) > 0.02 * l1.max()):
            y = Y[top[i], 1]; h = np.clip(scale * l[i], -16, 16); a.annotate("", (X[top[i], 0], y - (h if h > 0 else 0)), (X[top[i], 0], y + (0 if h > 0 else h)) if h > 0 else (X[top[i], 0], y), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD if h > 0 else pal.RED, lw=1.3, mutation_scale=7, shrinkA=0, shrinkB=0)) if h > 0 else a.annotate("", (X[top[i], 0], y - h), (X[top[i], 0], y), arrowprops=dict(arrowstyle="-|>", color=pal.RED, lw=1.3, mutation_scale=7, shrinkA=0, shrinkB=0))
        a.set(xlim=(-4, 125), ylim=(-5, 43), aspect="equal", title=t); a.axis("off")
    save(fig, "ch13b_opening.pdf")


if __name__ == "__main__":
    for name in sys.argv[1:] or ("ch08", "ch09", "ch13", "ch13b"):
        globals()[name](); print(name, flush=True)
