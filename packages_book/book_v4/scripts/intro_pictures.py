# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
intro_pictures.py -- opening figures of Chapters 3, 4, 5, 12, 13, 17 and 18, drawn from computed results.

ch03_opening.pdf   a wall under water pressure computed with four kinds of elements
ch04_opening.pdf   response of the bracket with its shape at the peaks, and a stretch of random shaking
ch05_opening.pdf   load and deflection of a shallow arch with its shape along the path
ch08_idea.pdf      four solutions of the repaired plate, and one solution as a sum of the first basis shapes
ch09_loop.pdf      the positioning arm between controller, actuator and sensor
ch09_response.pdf  frequency response of the arm with the shape of the arm at each peak, full and reduced models
ch13_opening.pdf   contribution of every element of the plate to the reduced force, and the elements that replace the sum
ch13b_opening.pdf  roller on a pad: full solution against two reduced models that are wrong although they satisfy their own conditions
ch19_opening.pdf   load curve of the double cantilever beam with the state of the interface at three openings
ch22_ladder.pdf    steps from the resin to the joint: solved models, and prediction beside test
ch06_opening.pdf, ch06_meshes.pdf, ch06_order.pdf   leaf spring and time of its analysis; block; orders of the equations
ch02_opening.pdf, ch02_meshes.pdf, ch02_seam.pdf   fuselage window: refined corner, meshes; seam that does not match
ch14_opening.pdf, ch14_tests.pdf, ch14_panel.pdf   sheet with a hole, correct and faulty program; test problems; skin panel
ch12_opening.pdf, ch12_modes.pdf   panel under a pressure pulse, mesh and modes
ch11_opening.pdf, ch11_meshes.pdf, ch11_shapes.pdf   wing, pylon and engine: a mode and its contributions, parts, shapes of the wing
ch10_opening.pdf, ch10_meshes.pdf   panel without and with a damping layer; its layers and mesh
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


def ch03():
    """Half of a wall under water pressure, the same squares computed with four kinds of elements; the outline is a fine solution."""
    from ch03_assets import WALL, FESystem, Material, T, wall_mesh
    from fea_engine.material import D_plane_strain

    def run(n, name, order=None):
        w = WALL; m = wall_mesh(n, name); e = getattr(T, name)(); X = m.nodes; f = FESystem(m, e, thickness=1.0); f.assemble_stiffness(D_plane_strain(Material(E=w["E"], nu=w["nu"], rho=1.0)), thickness=1.0, **({} if order is None else dict(gauss_order=order))); f.fix_dofs(np.flatnonzero(X[:, 0] < 1e-9), [0]); f.fix_dofs(np.flatnonzero(X[:, 0] > X[:, 0].max() - 1e-9), [0, 1]); top = np.flatnonzero((np.abs(X[:, 1] - w["t"]) < 1e-9) & (X[:, 0] < w["span"] / 2 + 1e-9)); top = top[np.argsort(X[top, 0])]; F = np.zeros(f.n_dof); k = 2 if e.n_nodes in (6, 8) else 1; q = np.array([1, 4, 1]) / 6 if k == 2 else np.array([0.5, 0.5])
        for i in range(0, len(top) - 1, k):
            F[2 * top[i:i + k + 1] + 1] -= w["p"] * w["t"] / n * q
        f.F[:] = F; U = np.asarray(f.solve_static()).reshape(-1, 2); return m, U, -U[np.argmin(np.hypot(*X.T)), 1]
    mr, Ur, ref = run(8, "Quad8PlaneStress"); out = {}; fig, ax = plt.subplots(2, 2, figsize=(9.8, 5.0), layout="constrained"); s = 0.42 / ref; Xr = mr.nodes; line = lambda y: (lambda i: i[np.argsort(Xr[i, 0])])(np.flatnonzero((np.abs(Xr[:, 1] - y) < 1e-9) & (Xr[:, 0] < 2 + 1e-9)))
    for a, (name, order, t, c) in zip(ax.ravel(), (("Tri3PlaneStress", None, "triangles", pal.PINK), ("Quad4PlaneStress", None, "four nodes, four points", pal.LOWER), ("Quad4PlaneStress", 1, "four nodes, one point", pal.CRACK), ("Quad8PlaneStress", None, "eight nodes", pal.PLATE))):
        m, U, d = run(2, name, order); out[t] = d / ref; Y = m.nodes + s * U; E = m.elements; k = {3: [0, 1, 2], 4: [0, 1, 2, 3], 8: [0, 4, 1, 5, 2, 6, 3, 7]}[E.shape[1]]; a.add_collection(PolyCollection(Y[E[:, k]], facecolors=c, edgecolors=pal.INK, linewidths=0.9)); [a.plot(*(Xr[line(y)] + s * Ur[line(y)]).T, color=pal.INK, lw=2.2, ls=(0, (4, 2))) for y in (0.0, 0.5)]; a.add_patch(plt.Rectangle((3.0, -0.6), 0.12, 1.7, fc=pal.STEEL, ec=pal.INK))
        for x in np.linspace(0.1, 1.85, 8):
            a.annotate("", (x, 0.56), (x, 0.92), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=1.6, mutation_scale=10, shrinkA=0, shrinkB=0))
        a.set(xlim=(-0.12, 3.2), ylim=(-0.72, 1.12), aspect="equal"); a.set_title("%s: %.0f %% of the deflection" % (t.capitalize(), 100 * d / ref)); a.axis("off")
    print(out, {(n, o): None for n, o in ()}); save(fig, "ch03_opening.pdf")
    k = {"Tri": out["triangles"], "Four": out["four nodes, four points"], "One": out["four nodes, one point"], "Eight": out["eight nodes"]}; one = {q: run(1, n)[2] / ref for q, n in (("Tri", "Tri3PlaneStress"), ("Four", "Quad4PlaneStress"))}; (FIG.parent / "tables" / "numbers_ch03_opening.tex").write_text("".join("\\newcommand{\\cecOpen%s}{%.0f\\xspace}\n" % (q, 100 * v) for q, v in k.items()) + "".join("\\newcommand{\\cecOpenOnce%s}{%.0f\\xspace}\n" % (q, 100 * v) for q, v in one.items()))


def ch04():
    """Bracket with a box: response to shaking of the base over frequency, with the shapes at the peaks, and one second of random shaking."""
    import ch04_assets as c4
    d = c4.bracket(); X, el, kind, f, z, ph, part = (d[k] for k in ("X", "el", "kind", "f", "z", "ph", "part")); w = 2 * np.pi * f; up = lambda x: np.c_[x[:, 0], x[:, 2], -x[:, 1]] * 1e3; H = lambda q: 1 + (2 * np.pi * q) ** 2 * ((ph * part)[:, None] / (w[:, None] ** 2 - (2 * np.pi * q) ** 2 + 2j * z[:, None] * w[:, None] * 2 * np.pi * q)).sum(axis=0); q = np.unique(np.r_[np.geomspace(20, 2000, 1500), [f[i] * (1 + z[i] * u) for i in range(5) for u in np.linspace(-6, 6, 60)]]); q = q[(q >= 20) & (q <= 2000)]; y = np.abs(H(q)); seen = [i for i in range(6) if f[i] < 2000 and abs(ph[i] * part[i]) > 0.02]; print("modes", np.round(f[:6]), np.round(ph[:6] * part[:6], 3), seen); fig = plt.figure(figsize=(9.8, 7.0), layout="constrained"); g = fig.add_gridspec(2, 1, height_ratios=[2.3, 1]); a = fig.add_subplot(g[0]); a.loglog(q, y, color=BLUE, lw=2); a.axhline(1, color="0.6", lw=1); a.text(125, 1.2, "moves with the base", color="0.4", fontsize=11); a.set(xlabel="frequency of the shaking (Hz)", ylabel="acceleration of the box / base", ylim=(1e-3, 3e4), xlim=(20, 2000)); place = {0: (62, 1.4e3), 1: (128, 0.012), 2: (330, 1.4e3), 3: (560, 0.012), 4: (1020, 1.4e3)}
    for i in range(5):
        u = d["Phi"][:, i].reshape(-1, 3); s = 0.016 / np.abs(u).max(); on = i in seen; pic = Picture((1000, 1000)); coloured(pic, Mesh(up(X + s * u), el, 3), kind if on else 0 * kind, (pal.UPPER, pal.LOWER) if on else ("#d5d8df", "#d5d8df"))
        for t in (0, 48):
            pic.pl.add_mesh(pv.Box((30, 56, -8, 0, -t - 12, -t)), color=pal.STEEL)
        pic.view((0.75, 0.45, 1.0)); im = cut(pic); x, h = place[i]; v = np.interp(f[i], q, y); a.annotate("", (f[i], (1.3 if h > 1 else 0.75) * v), (x, h / 11 if h > 1 else h * 7), arrowprops=dict(arrowstyle="-", color=pal.INK if on else "0.6", lw=1.1, ls="-" if on else ":")); a.add_artist(AnnotationBbox(OffsetImage(im, zoom=0.085), (x, h), frameon=False)); a.text(x * 1.33, h, "mode %d\n%.0f Hz%s" % (i + 1, f[i], "" if on else "\nnot excited" if abs(ph[i] * part[i]) < 1e-6 else "\nhardly excited"), va="center", fontsize=11, color="k" if on else "0.45")
    a = fig.add_subplot(g[1]); n, T_ = 2 ** 15, 4.0; fr = np.fft.rfftfreq(n, T_ / n); r = np.random.default_rng(1); amp = np.where((fr >= 20) & (fr <= 2000), np.sqrt(c4.BR["psd"] / 2 / T_) * n, 0); B = amp * np.exp(2j * np.pi * r.uniform(size=len(fr))) ; A = np.zeros_like(B); k = fr > 0; A[k] = B[k] * H(fr[k]); base, box = np.fft.irfft(B, n), np.fft.irfft(A, n); print("rms g", base.std(), box.std()); t = np.arange(n) * T_ / n; m = t < 0.25; a.plot(1e3 * t[m], box[m], color=BLUE, lw=1.2, label="box"); a.plot(1e3 * t[m], base[m], color=GOLD, lw=1.2, label="base"); a.set(xlabel="time (ms)", ylabel="acceleration (g)", xlim=(0, 250)); a.margins(y=0.3); a.legend(loc="upper right", ncols=2); save(fig, "ch04_opening.pdf")


def ch05():
    """Shallow arch of solid elements: load against deflection of the crown, with the shape of the arch along the path."""
    import ch05_assets as c5
    m, _ = c5.arch_mesh(4.0); r = c5.arch_run(4.0, 40, 36); x, E, w, P, U = m.nodes, m.elements, r["w"], r["lam"], r["U"]; keep = w < 7.6; k1 = int(np.argmax(np.where(w < 3, P, -1))); k2 = int(np.argmin(np.where((w > 3) & (w < 6), P, 1e9))); right = np.flatnonzero((np.arange(len(w)) > k2) & (P > P[k1]))[0]; wj = np.interp(P[k1], P[k2:right + 1], w[k2:right + 1]); mid = int(np.argmin(np.where((np.arange(len(w)) > k1) & (np.arange(len(w)) < k2), np.abs(P - 0.5 * (P[k1] + P[k2])), 1e9))); lin = P[1] / w[1]; fig, a = plt.subplots(figsize=(9.8, 5.6), layout="constrained"); a.plot([0, 1.35 * P[k1] / lin], [0, 1.35 * P[k1]], "--", color=GREY, lw=1.6, label="linear analysis"); a.plot(w[keep], P[keep], color=BLUE, lw=3, label="states of equilibrium"); a.annotate("", (wj, P[k1]), (w[k1], P[k1]), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.4, mutation_scale=18, shrinkA=6, shrinkB=4)); a.plot([], [], color=RED, lw=2.4, label="jump, if the load is raised"); print("peak", P[k1], w[k1], "low", P[k2], w[k2], "jump to", wj); top = P[k1]
    for k, px, t in ((0, 0.75, "start"), (k1, 2.35, "largest load"), (mid, 3.95, "cannot be held by a load"), (k2, 5.55, "lowest load"), (right, 7.15, "turned through")):
        u = U[k].reshape(-1, 3); pic = Picture((2000, 1000)); viz.plot_field(Mesh((x + u) * (1, 3, 1), E[:, :8], 3), -u[:, 1], cmap="plasma", clim=(0, 7), show_edges=False, scalar_bar_title=" ", title=" ", show=False, plotter=pic.pl); [pic.pl.remove_scalar_bar(n) for n in list(pic.pl.scalar_bars.keys())]
        for l, h in ((-4, 0.6), (99.4, 104)):
            pic.pl.add_mesh(pv.Box((l, h, -10, 13, -1.0, 11.0)), color=pal.STEEL)
        pic.view((0.16, 0.25, 1.0)); a.add_artist(AnnotationBbox(OffsetImage(cut(pic), zoom=0.098), (px, 2.0 * top), frameon=False)); a.plot([w[k], px], [P[k], 1.78 * top], color=pal.INK, lw=0.9, ls=":", zorder=1); a.plot(w[k], P[k], "o", ms=9, color=pal.LOWER, mec=pal.INK, zorder=6); a.text(px, 2.27 * top, t, ha="center", fontsize=11.5)
    a.set(xlabel="deflection of the crown (mm)", ylabel="load at the crown (N)", xlim=(-0.15, 8.05), ylim=(-0.05 * top, 2.5 * top)); a.legend(loc="lower right", fontsize=11); save(fig, "ch05_opening.pdf")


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


def ch20():
    """Four cracks whose path was not prescribed: the same notched plate pulled and sheared, a plate with fibres, a notch in a twisted stress field."""
    import ch20_assets as c
    from matplotlib.colors import LinearSegmentedColormap
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "fea_engine" / "examples" / "phase_field_3d")); import curved_cracks as cc
    cm = LinearSegmentedColormap.from_list("crack", [pal.UPPER, pal.UPPER, pal.LOWER, pal.RED, "#5a0714"]); fig = plt.figure(figsize=(9.8, 3.5), layout="constrained"); ax = fig.subplots(1, 4); print("pull", c.case("pull")["rows"][-3:, :2])
    for a, name, t, box, way in ((ax[0], "pull", "pulled", (0, 1, 0, 1), (0, 1)), (ax[1], "model", "sheared", (0, 1, 0, 1), (1, 0)), (ax[2], "fibre_60_2", "pulled, fibres at 60°", (-0.42, 0.42, -0.42, 0.42), (0, 1))):
        q = c.case(name); el = q["el"]; w = box[1] - box[0]; a.tripcolor(q["x"][:, 0], q["x"][:, 1], np.vstack([el[:, [0, 1, 2]], el[:, [0, 2, 3]]]), np.clip(q["d"][-1], 0, 1), cmap=cm, vmin=0, vmax=1, shading="gouraud", rasterized=True); n = (box[0], 0.5 * (box[0] + box[1])); y = 0.5 * (box[2] + box[3]); a.plot(n, [y, y], color="w", lw=3.5)
        if "fibre" in name:
            r = np.radians(60); [a.plot([u - np.cos(r), u + np.cos(r)], [-np.sin(r), np.sin(r)], color="w", lw=0.6, alpha=0.7) for u in np.arange(-0.9, 0.91, 0.1)]
        frame = plt.Rectangle((box[0], box[2]), w, w, fc="none", ec=pal.INK, lw=1.2); a.add_patch(frame); [o.set_clip_path(frame) for o in list(a.collections) + list(a.lines)]; top = box[3]
        for u in (0.2, 0.5, 0.8):
            x = box[0] + u * w; a.annotate("", (x + 0.13 * w * way[0], top + (0.06 + 0.13 * way[1]) * w), (x - 0.13 * w * way[0], top + 0.06 * w), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=2.2, mutation_scale=13, shrinkA=0, shrinkB=0))
        a.set(xlim=(box[0] - 0.05 * w, box[1] + 0.05 * w), ylim=(box[2] - 0.05 * w, top + 0.24 * w), aspect="equal", title=t); a.axis("off")
    p = cc.twist(30.0, 0.07, 1.2 / 34)()[0]; mt = Mesh(np.asarray(p.nodes), np.asarray(p.elems), 3); z = np.load(cc.CACHE / "twist_30_0.07_end.npz"); pic = Picture((1100, 1200)); pic.pl.add_mesh(viz.contour_field(mt, np.asarray(z["d"], float), [0.9]), color=pal.RED, smooth_shading=True); pic.pl.add_mesh(pv.Box((0, 0.3, -0.008, 0.008, -0.5, 0.5)), color="#5a0714"); pic.pl.add_mesh(pv.Box((0, 1.2, -0.6, 0.6, -0.6, 0.6)), color=pal.UPPER, opacity=0.25); pic.pl.add_mesh(pv.Box((0, 1.2, -0.6, 0.6, -0.6, 0.6)), color=pal.INK, style="wireframe", line_width=3); pic.view((-0.8, 0.5, 1.0)); show(ax[3], pic, "pulled and torn, in 3-D"); save(fig, "ch20_opening.pdf")


def ch21():
    """Double cantilever beam at three openings: stress across the interface in the full model, and the same from a basis trained on the first 28 steps."""
    import ch21_assets as c
    from pathlib import Path as P_
    ex = c.ex; f, fixed, moved, shape, factor = ex.beam(); full = ex.full("beam", True, size=0.5, layers=2); S = full["S"]; k = ex.pod(20, "half")["training"]; cache = c.CACHE / "ch21_opening.npz"
    if not cache.exists():
        p = ex.PodDelamination(f, fixed, moved, shape, S[:, :k], ex.OPEN[:k], 20); out = []
        for v in ex.OPEN:
            p.step(v); u = p.u0 * v; u[p.free] += p.Phi @ p.a; out.append(u)
        np.savez(cache, U=np.array(out).T)
    U = np.load(cache)["U"]; X, E = f.nodes, f.solid.elems; mu, lam = ex.cf.E / 2 / (1 + ex.cf.NU), ex.cf.E * ex.cf.NU / (1 + ex.cf.NU) / (1 - 2 * ex.cf.NU); C = X[E]; g = np.array([[-1, 1, 1, -1, -1, 1, 1, -1], [-1, -1, 1, 1, -1, -1, 1, 1], [-1, -1, -1, -1, 1, 1, 1, 1]]) / 8; J = np.einsum("ai,eib->eab", g, C); dN = np.linalg.solve(J, np.broadcast_to(g, (len(E),) + g.shape)); front = np.isclose(C[:, :, 1].min(axis=1), 0); face = E[front][:, [0, 1, 5, 4]]; order = X[face][:, :, 1].max(); print("face y", order)
    def szz(u):
        G = np.einsum("eai,eib->eab", dN, u.reshape(-1, 3)[E]); return (lam * np.trace(G, axis1=1, axis2=2) + 2 * mu * G[:, 2, 2])[front]
    rows = full["rows"]; pr = np.array(ex.pod(20, "half")["rows"]); fig, ax = plt.subplots(3, 2, figsize=(9.8, 5.0), layout="constrained"); top = 25.0
    for i, s in enumerate((12, k - 1, len(ex.OPEN) - 1)):
        for j, (u, load) in enumerate(((S[:, s], rows[s, 1]), (U[:, s], pr[s, 1]))):
            a = ax[i, j]; Y = (X + u.reshape(-1, 3))[:, [0, 2]]; pc = PolyCollection(Y[face], array=szz(u), cmap=matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#7a1fa2", pal.UPPER, "#cfe6f3", pal.LOWER, pal.RED]), clim=(-top, top), edgecolors="face", linewidths=0.3, snap=False); a.add_collection(pc); [a.plot(*Y[n[np.argsort(X[n, 0])]].T, color=pal.INK, lw=0.8) for part, z in ((face[X[face][:, :, 2].mean(axis=1) < 1.5], 0.0), (face[X[face][:, :, 2].mean(axis=1) < 1.5], 1.5), (face[X[face][:, :, 2].mean(axis=1) > 1.5], 1.5), (face[X[face][:, :, 2].mean(axis=1) > 1.5], 3.0)) for n in [np.unique(part[np.isclose(X[part][:, :, 2], z)])]]; a.add_patch(plt.Rectangle((55, -1.2), 1.6, 5.4, fc=pal.STEEL, ec=pal.INK)); a.set(xlim=(-2.5, 57.5), ylim=(-3.4, 6.4), aspect=1.9, title="opening %.1f mm, load %.0f N" % (ex.OPEN[s], load)); a.axis("off")
            for y, d in ((Y[:, 1].max(), 1), (Y[:, 1].min(), -1)):
                a.annotate("", (-1.2, y + 1.4 * d), (-1.2, y - 0.6 * d), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=2, mutation_scale=12, shrinkA=0, shrinkB=0))
    fig.colorbar(pc, ax=ax, shrink=0.6, label="stress across the interface (MPa)"); fig.text(0.24, 1.02, "Full model", ha="center", fontsize=13.5, weight="bold"); fig.text(0.67, 1.02, "Basis trained up to %.1f mm" % ex.OPEN[k - 1], ha="center", fontsize=13.5, weight="bold"); save(fig, "ch21_opening.pdf"); print("rows", rows[[12, k - 1, -1], :3], pr[[12, k - 1, -1], :2])


def ch19():
    """Double cantilever beam pulled apart: load curve, and the stress along the arms with the state of the interface at three openings."""
    import ch19_assets as c
    cache = c.CACHE / "ch19_opening.npz"; b = c.Beam(size=0.25, grow=26.0); open_ = np.linspace(0.1, 4.0, 40); keep = (6, 22, 39); H = c.H
    if not cache.exists():
        U, D, rows = [], [], []; pd = np.r_[b.clamp, b.dofs]
        for v in open_:
            b.f.step(pd, np.r_[np.zeros(len(b.clamp)), v * b.s]); U.append(b.f.U.copy()); D.append(b.f.state[1].copy()); rows.append((v, b.f.reaction[b.dofs] @ b.s))
        np.savez(cache, U=np.array(U), D=np.array(D), rows=np.array(rows))
    q = np.load(cache); rows = q["rows"]; X, E = b.x, b.f.solid.elems; C = X[E]; front = np.isclose(C[:, :, 1].min(axis=1), 0); g = np.array([[-1, 1, 1, -1, -1, 1, 1, -1], [-1, -1, 1, 1, -1, -1, 1, 1], [-1, -1, -1, -1, 1, 1, 1, 1]]) / 8
    Xf = C[front]; lx = np.ptp(Xf[:, :, 0], axis=1); face = E[front][:, [0, 1, 5, 4]]
    fig = plt.figure(figsize=(9.8, 4.9), layout="constrained"); gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.45]); a0 = fig.add_subplot(gs[:, 0]); tips = []
    for i, s in enumerate(keep):
        u, d = q["U"][s].reshape(-1, 3), q["D"][s]; a = fig.add_subplot(gs[i, 1]); Y = (X + u)[:, [0, 2]]; sx = c.E * (u[E][front][:, :, 0] @ (2 * g[0])) / lx
        pc = PolyCollection(Y[face], array=sx, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#7a1fa2", pal.UPPER, "#eef6fb", pal.LOWER, pal.RED]), clim=(-400, 400), edgecolors="face", linewidths=0.3, snap=False); a.add_collection(pc)
        mid = X[face][:, :, 2].mean(axis=1) > H
        for part, zs in ((face[~mid], (0.0, H)), (face[mid], (H, 2 * H))):
            for z in zs:
                n = np.unique(part[np.isclose(X[part][:, :, 2], z)]); a.plot(*Y[n[np.argsort(X[n, 0])]].T, color=pal.INK, lw=0.9)
        xi = b.xi; broken, zone = d >= b.broken, (d > 0) & (d < b.broken); tip, end = xi[broken].max(), xi[zone].max(); tips.append((tip, end))
        a.plot([tip, end], [H, H], color=pal.RED, lw=5, solid_capstyle="butt", zorder=5); a.plot([end, 60], [H, H], color=pal.INK, lw=2.4, zorder=4); a.plot([25, 25], [-2.6, -1.0], color="0.35", lw=1.4); a.add_patch(plt.Rectangle((60, -1.2), 1.6, 5.4, fc=pal.STEEL, ec=pal.INK))
        for y, w in ((Y[:, 1].max(), 1), (Y[:, 1].min(), -1)):
            a.annotate("", (0.4, y + 1.5 * w), (0.4, y - 0.1 * w), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=2, mutation_scale=12, shrinkA=0, shrinkB=0))
        a.set(xlim=(-2, 62.5), ylim=(-3.9, 6.9), aspect=1.75); a.axis("off"); a.text(24, 5.4, "%d   opening %.1f mm, crack %.1f mm" % (i + 1, open_[s], tip), fontsize=12, va="center")
    fig.colorbar(pc, ax=fig.axes[1:], shrink=0.6, label="stress along the arm (MPa)")
    k0 = rows[4, 1] / rows[4, 0]; top = rows[:, 1].max(); a0.plot([0, 1.35 * top / k0], [0, 1.35 * top], "--", color=GREY, lw=1.6); a0.text(1.42 * top / k0, 1.3 * top, "bond that\ncannot break", color="0.35", fontsize=11.5, va="center"); a0.plot(np.r_[0, rows[:, 0]], np.r_[0, rows[:, 1]], color=BLUE, lw=2.4)
    for i, s in enumerate(keep):
        a0.plot(*rows[s], "o", color=RED, ms=8); a0.annotate(str(i + 1), rows[s], xytext=(8, 7), textcoords="offset points", fontsize=13, weight="bold")
    a0.set(xlabel="opening (mm)", ylabel="load (N per mm of width)", xlim=(0, 4.55), ylim=(0, 1.45 * top)); save(fig, "ch19_opening.pdf"); print(tips, rows[list(keep)], rows[rows[:, 1].argmax()], rows[-1, 0] * k0)


def ch22():
    """Four steps from the material to the structure: the solved model of each step, and below it the prediction beside the test."""
    import json
    import ch22_assets as b
    import ch22_meshes as m
    import ch18_assets as c18
    import glassy_polymer_validation as gv, ly556_validation as ly, ply_measured_bond as pb
    from fea_engine import Material, UnitCell
    from fea_engine.mesh import extrude_mesh, rectangle_mesh_from_partitions
    from mesh_pictures import arrow
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#7a1fa2", pal.UPPER, "#bfe3f2", pal.LOWER, pal.RED]); one = matplotlib.colors.LinearSegmentedColormap.from_list("p", ["#d5ebf5", "#8fd0ea", pal.LOWER, pal.RED]); view = dict(cmap=cmap, show_scalar_bar=False, smooth_shading=False)

    def points(mesh, elems, values):
        """Element values averaged at the nodes."""
        c, w = np.zeros(len(mesh)), np.zeros(len(mesh)); np.add.at(c, elems, values[:, None]); np.add.at(w, elems, 1.0); return c / np.maximum(w, 1)
    pics = []
    # resin: uniform stress in a pulled bar
    pic = Picture((1100, 800)); pic.pl.add_mesh(pv.Box((-0.15, 3.15, 0, 1, 0, 1)), color="#888888", style="wireframe", line_width=2); pic.pl.add_mesh(pv.Box((-0.5, 3.5, 0.06, 0.94, 0.06, 0.94)), color=pal.LOWER, show_edges=False)
    arrow(pic, (4.7, 0.5, 0.5), (1, 0, 0), 1.1); arrow(pic, (-1.7, 0.5, 0.5), (-1, 0, 0), 1.1); pic.view((0.45, 0.45, 1.0)); pics.append(cut(pic))
    # ply: pressed across the fibres, stress in the loading direction
    mesh, phase = m.cell_mesh(0, 12); cell = UnitCell(mesh, [Material(gv.FITTED["LY556"][0], 0.35), ly.T700], phase); cell.solve(); f = cell.fields(stress=[-1.0, 0, 0, 0, 0, 0]); f = f[-1] if isinstance(f, (tuple, list)) else f["stress"] if isinstance(f, dict) else f
    sx = -np.asarray(f).reshape(len(mesh.elements), -1, 6)[:, :, 0].mean(axis=1); size = np.ptp(mesh.nodes, axis=0); L = size[0]; g = viz.to_pyvista(mesh); g.point_data["s"] = points(mesh.nodes, mesh.elements, sx); lim = np.percentile(sx, [2, 98]); print("stress in the cell", lim, size)
    pic = Picture((1000, 850)); solid = g.extract_surface(algorithm="dataset_surface").triangulate().extrude((0, 0, -0.7 * L), capping=True); pic.pl.add_mesh(solid, scalars="s", clim=lim, **{**view, "cmap": one})
    ring = viz.to_pyvista(Mesh(mesh.nodes, mesh.elements[phase == 1], 2)).extract_surface(algorithm="dataset_surface").extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False); pic.pl.add_mesh(ring.translate((0, 0, 0.002 * L), inplace=False), color=pal.INK, line_width=3)
    x0 = mesh.nodes[:, 0].min(); y0 = mesh.nodes[:, 1].min() + size[1] / 2; arrow(pic, (x0 + L + 0.03 * L, y0, -0.35 * L), (-1, 0, 0), 0.38 * L); arrow(pic, (x0 - 0.03 * L, y0, -0.1 * L), (1, 0, 0), 0.38 * L); pic.view((0.5, 0.4, 1.0)); pics.append(cut(pic))
    # bonded plies: the cohesive model at the largest opening
    cache = b.CACHE / "ch22_beam.npz"
    if not cache.exists():
        old = b.DelaminationFE3D; keep = []

        class Keep(old):
            def __init__(self, *a, **k):
                super().__init__(*a, **k); keep.append(self)
        b.DelaminationFE3D = Keep; b.cohesive("DCB"); b.DelaminationFE3D = old; q = keep[0]; np.savez(cache, x=q.x if hasattr(q, "x") else q.nodes, el=q.solid.elems, U=q.U.reshape(-1, 3), D=q.state[1])
    q = np.load(cache); X, E, U = q["x"], q["el"], q["U"]; C = X[E]; dN = np.array([-1, 1, 1, -1, -1, 1, 1, -1]) / 4; sx = b.PEEK["E11"] * (U[E][:, :, 0] @ dN) / np.ptp(C[:, :, 0], axis=1); W = b.PEEK["width"]; Y = (X + U) * [1, W, 1]; Y = np.c_[Y[:, 0], Y[:, 2], -Y[:, 1]]
    pic = Picture((1500, 800)); up = C[:, :, 2].mean(axis=1) > b.PEEK["arm_thickness"]; print("arm stress", np.abs(sx).max())
    for part in (up, ~up):
        g = viz.to_pyvista(Mesh(Y, E[part], 3)); g.cell_data["s"] = sx[part]; pic.pl.add_mesh(g, scalars="s", clim=(-400, 400), **view)
    top, low = Y[X[:, 0] < 1e-9][:, 1].max(), Y[X[:, 0] < 1e-9][:, 1].min(); pic.pl.add_mesh(pv.Box((102, 106, -6, 9, -W - 3, 3)), color=pal.STEEL); arrow(pic, (0.5, top + 14, -W / 2), (0, 1, 0), 13.0); arrow(pic, (0.5, low - 14, -W / 2), (0, -1, 0), 13.0); pic.view((-0.45, 0.45, 1.0)); pics.append(cut(pic))
    # joint: pressure through the thickness
    jm = c18.joint_mesh(); _, s = c18.clamp_force(c18.laminate(c18.ply().cell.solve()), jm); x, el, ph = jm[:3]; sz = -s.element_stress()[:, 2]; P = x[:, [0, 2, 1]] * [1, 1, -1]; pic = Picture((1300, 850)); top = np.percentile(sz[ph == 1], 98); used = el[ph == 1]; val = points(P, used, sz[ph == 1])
    for part in (1, 0):
        g = viz.to_pyvista(Mesh(P, el[ph == part], 3)); g.point_data["s"] = val; g = g.extract_surface(algorithm="dataset_surface", nonlinear_subdivision=3)
        for turn in (90, 180, 270):
            for sign in (1, -1):
                r = g.rotate_y(turn, inplace=False); r = r if sign > 0 else r.scale((1, -1, 1), inplace=False)
                pic.pl.add_mesh(r, **(dict(color=pal.STEEL) if part == 0 else dict(scalars="s", clim=(0, top), **{**view, "cmap": one})))
    pic.view((0.9, 0.75, 1.0)); pics.append(cut(pic))
    fig = plt.figure(figsize=(9.8, 5.6)); names = ("Resin", "Ply", "Bonded plies", "Joint"); sizes = ("small bar", "cell of 0.03 mm", "beam of 102 mm", "disc of 51 mm"); w = 0.183; left = [0.062 + 0.246 * i for i in range(4)]
    for i, im in enumerate(pics):
        a = fig.add_axes([left[i] - 0.035, 0.52, w + 0.05, 0.36]); a.imshow(im, interpolation="lanczos"); a.axis("off"); xc = left[i] - 0.035 + (w + 0.05) / 2
        fig.text(xc, 0.965, names[i], ha="center", fontsize=14.5, weight="bold", color=pal.INK); fig.text(xc, 0.915, sizes[i], ha="center", fontsize=11.5, color="0.35")
        if i:
            fig.text(xc - 0.123, 0.975, "\u279c", ha="center", va="center", fontsize=17, color=pal.FRAME, family="DejaVu Sans")
    ax = [fig.add_axes([left[i], 0.115, w, 0.29]) for i in range(4)]; test, model = dict(color=RED, zorder=4), dict(color=BLUE, lw=2.4, zorder=3)
    e, sm, y = gv.ly_pull(gv.material("LY556"), 120); ax[0].plot(e, y, **model); ax[0].plot(e, sm, "o", ms=5.5, **test); ax[0].set(title="stress (MPa)", xlabel="strain (%)", ylim=(0, 90), xlim=(0, None))
    bond = list(pb.BONDS)[1]; mean, dev = pb.LOADS["compression"][5:]; ax[1].axhspan(mean - dev, mean + dev, color=RED, alpha=0.3, lw=0); ax[1].axhline(mean, lw=1.6, **test)
    for k in pb.SEEDS:
        o = pb.case(("compression", bond, k))[1]; ax[1].plot(100 * o[:, 0], o[:, 1], **{**model, "lw": 1.8})
    ax[1].set(title="stress (MPa)", xlabel="strain (%)", ylim=(0, 185), xlim=(0, None))
    c = np.array(b.stored("coh_dcb", dict)["curve"]); ax[2].plot(*c.T, **model); ax[2].axhline(b.mt.AS4_PEEK_TESTS["DCB"]["Pmax"], lw=1.6, **test); ax[2].set(title="load (N)", xlabel="opening (mm)", ylim=(0, 165), xlim=(0, 7))
    r = c18.stored("joint", c18.run_joint); t = np.array(r["t"][1:61]) / 1440; ax[3].semilogx(t, 100 * np.array(r["hollow"][1:61]), **model); ax[3].plot([100], [88], "o", ms=7, **test); ax[3].set(title="clamping force left (%)", xlabel="time (days)", ylim=(60, 102), xlim=(0.01, 7300), xticks=[0.01, 1, 100])
    for a in ax:
        a.title.set_fontsize(11.5)
    h = [plt.Line2D([], [], color=BLUE, lw=2.4), plt.Line2D([], [], color=RED, marker="o", lw=1.6)]; fig.legend(h, ["computed", "test"], loc="lower center", bbox_to_anchor=(0.5, -0.045), ncol=2, frameon=False, fontsize=12.5); save(fig, "ch22_ladder.pdf")
    print("resin end", y[-1] / sm[-1] - 1, "ply", [pb.case(("compression", bond, k))[1][:, 1].max() for k in pb.SEEDS], "beam", c[:, 1].max(), "joint", r["hollow"][65])


def ch10():
    """Panel with a damping layer: response of the centre without and with the layer, and shapes at two peaks; second figure: layers and mesh."""
    import ch10_assets as c
    import scipy.sparse as sp
    import scipy.sparse.linalg as sl
    from mesh_pictures import by_size, measure, pointer
    cp = c.cp; p = c.panel(); X = p.mesh.nodes; E = p.mesh.elements; cache = c.CACHE / "ch10_opening.npz"
    if not cache.exists():
        from fea_engine import D_solid3d, FESystem, Hex20Solid3D, Material
        s = FESystem(Mesh(X, E[p.layer == 0], 3), Hex20Solid3D(), sparse=True); s.assemble_stiffness(D_solid3d(Material(E=70e3, nu=0.33, rho=2.7e-9))); s.assemble_mass(2.7e-9 * np.eye(3)); k = np.unique(E[p.layer == 0]); f = np.intersect1d(p.free, (3 * k[:, None] + np.arange(3)).ravel()); K, M = (sp.csr_matrix(q)[f][:, f].tocsc() for q in (s.K, s.M))
        lu = c.cp.sparse_factor(K); lam, P = sl.eigsh(K, 60, M, sigma=0, OPinv=sl.LinearOperator(K.shape, lu.solve)); up = np.zeros(3 * len(X)); up[2::3] = cp.G_ACC; load = P.T @ -(M @ up[f]); row = P[np.searchsorted(f, 3 * p.node(cp.A / 2, cp.B / 2) + 2)]; w = 2 * np.pi * np.linspace(cp.F_LO, cp.F_HI, 4000); bare = np.array([abs(1 - q * q * (row @ (load / (lam * (1 + 0.01j) - q * q))) / cp.G_ACC) for q in w])
        o = c.stored("panel", c.run_panel); i = [int(np.argmin(abs(c.FREQ - q))) for q in o["residual_9"]["freq"]]; m = c.EnergyErrorBound(p.parts, cp.theta, c.real_columns(c.reference()[i, :, 0].T), p.shake, p.K0); y = m.response(w, p.centre); damped = abs(1 - w * w * y / cp.G_ACC); peaks = [w[j] for j in range(1, len(w) - 1) if damped[j] > max(damped[j - 1], damped[j + 1])]; print("peaks", np.array(peaks) / 2 / np.pi, "bare max", bare.max(), "damped", damped.max(), np.sqrt(lam[:8]) / 2 / np.pi)
        S = [p.full(m.V @ m.solve(q))[:, 2] for q in (peaks[0], peaks[1])]; S = [(z * np.exp(-1j * np.angle(z[np.argmax(abs(z))]))).real for z in S]; np.savez(cache, f=w / 2 / np.pi, bare=bare, damped=damped, peaks=peaks, S=np.array(S))
    q = np.load(cache); fig, ax = plt.subplots(figsize=(9.6, 4.6), layout="constrained"); ax.semilogy(q["f"], q["bare"], color=GREY, lw=1.6, label="panel alone, 2 mm of aluminium"); ax.semilogy(q["f"], q["damped"], color=BLUE, lw=2.6, label="with polymer and thin sheet"); ax.set(xlabel="frequency of the shaking (Hz)", ylabel="acceleration of the centre / shaking", xlim=(20, 1000), ylim=(0.03, 600)); ax.legend(loc="lower left", fontsize=12); cm = matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#7a1fa2", pal.UPPER, "#eef6fb", pal.LOWER, pal.RED])
    for z, w, at in zip(q["S"], q["peaks"], ((0.30, 0.86), (0.575, 0.84))):
        top = Mesh(np.c_[X[:, 0], X[:, 2] * 0 + 55 * z / abs(z).max(), -X[:, 1]], E[p.layer == 2], 3); pic = Picture((1100, 700)); g = viz.to_pyvista(top); g.point_data["s"] = z / abs(z).max(); pic.pl.add_mesh(g.extract_surface(algorithm="dataset_surface", nonlinear_subdivision=2), scalars="s", clim=(-1, 1), cmap=cm, show_scalar_bar=False, smooth_shading=True); pic.view((0.5, 0.75, 1.0)); f = w / 2 / np.pi; ax.add_artist(AnnotationBbox(OffsetImage(cut(pic), zoom=0.13), (f, np.interp(f, q["f"], q["damped"])), xybox=at, xycoords="data", boxcoords="axes fraction", frameon=False, arrowprops=dict(arrowstyle="-", color=BLUE, lw=1.2))); ax.text(at[0] + 0.0, at[1] - 0.135, "%.0f Hz" % f, transform=ax.transAxes, ha="center", fontsize=12)
    save(fig, "ch10_opening.pdf"); a = q["bare"].max(), q["damped"].max(); (c.TAB / "numbers_ch10_opening.tex").write_text("\\newcommand{\\cfdPeakBare}{%.0f\\xspace}\n\\newcommand{\\cfdPeakDamped}{%.0f\\xspace}\n\\newcommand{\\cfdPeakOne}{%.0f\\xspace}\n\\newcommand{\\cfdPeakTwo}{%.0f\\xspace}\n\\newcommand{\\cfdMeshEl}{%d\\xspace}\n" % (*a, q["peaks"][0] / 2 / np.pi, q["peaks"][1] / 2 / np.pi, len(E)))
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.5), layout="constrained"); up = lambda x, k=1.0: np.c_[x[:, 0], k * x[:, 2], -x[:, 1]]; pic = Picture((1500, 900)); z = np.r_[0, np.cumsum(cp.T)] * 9
    for k, (cut_, col) in enumerate(((0.0, pal.PLATE), (0.33, pal.RESIN_C), (0.55, pal.UPPER))):
        pic.pl.add_mesh(pv.Box((0, cp.A * (1 - cut_), z[k], z[k + 1], -cp.B, 0)), color=col)
    for b in ((-12, 0, -14, 40, -cp.B - 12, 0), (0, cp.A, -14, 40, -cp.B - 12, -cp.B), (cp.A, cp.A + 12, -14, 40, -cp.B - 12, 0)):
        pic.pl.add_mesh(pv.Box(b), color=pal.STEEL)
    pic.view((0.35, 0.75, 1.0)); show(ax[0], pic, "Layers, front clamp removed", pad=(60, 40, 20, 150)); measure(ax[0], pic, (0, -30, 0), (cp.A, -30, 0), "400 mm", (0, 55)); [ax[0].text(*pic.at((x, y, -150)), t, ha="center", va="center", fontsize=11.5) for x, y, t in ((90, z[3], "sheet"), (223, z[2], "polymer"), (333, z[1], "panel"))]
    pic = Picture((1500, 900)); W = X.copy(); W[:, 2] = np.interp(X[:, 2], np.r_[0, np.cumsum(cp.T)], [0, 18, 24, 32]); coloured(pic, Mesh(up(W), E[:, :8], 3), p.layer, (pal.PLATE, pal.RESIN_C, pal.UPPER)); pic.view((0.35, 0.75, 1.0)); show(ax[1], pic, "Mesh", pad=(40, 40, 20, 150)); pointer(ax[1], pic, (0.3 * cp.A, 32, -0.375 * cp.B), (0.12 * cp.A, 120, -0.6 * cp.B), "point force", pal.LOAD); save(fig, "ch10_meshes.pdf")


def ch11():
    """Wing, pylon and engine: a mode of the assembly split into its two contributions; parts and mesh; kinds of shapes of the wing."""
    import ch11_assets as c
    from matplotlib import gridspec
    from mesh_pictures import measure, pointer
    a = c.wing(); X, E, P = a.X, a.mesh.elements, a.part; C = [c.part(p, "cb")[0] for p in range(3)]; w = c.stored("wing", c.run_wing); m = a.join([c.cw.truncate(q, 16 if p else 60) for p, q in enumerate(C)]); f, Y = m.solve_modal(10); up = lambda x: np.c_[x[:, 1], x[:, 2], x[:, 0]]; VIEW = (-0.45, 0.55, 1.0)
    cm = matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#7a1fa2", pal.UPPER, "#eef6fb", pal.LOWER, pal.RED]); red = np.unique(a.gamma // 3)

    def body(pic, u, gap=0.0, top=None, scale=1.0, field=None):
        g = np.linalg.norm(u, axis=1) if field is None else field; top = top or abs(g).max()
        for p in range(3):
            q = viz.to_pyvista(Mesh(up(X + scale * u) + [0, -gap * p, 0], E[P == p][:, :8], 3)); q.point_data["s"] = g; pic.pl.add_mesh(q.extract_surface(algorithm="dataset_surface"), scalars="s", clim=(-top, top), cmap=cm, show_scalar_bar=False, smooth_shading=False)
    j = 4; y = Y[:, j]; carry = y.copy(); carry[a.nb:] = 0; u, us = a.on_nodes(m, y), a.on_nodes(m, carry); k = np.argmax(abs(u[:, 2])); u, us = u / u[k, 2], us / u[k, 2]; add = u - us; print("mode", f[j], "largest added", abs(add).max(), "of", abs(u).max())
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.6), layout="constrained"); mag = 1.0
    for q, v, t in zip(ax, (u, us, add), ("Mode of the assembly, %.0f Hz" % f[j], "Interfaces move, parts follow", "Each part vibrates by itself")):
        pic = Picture((1200, 900)); body(pic, v, 0.0, 1.0, 90.0, v[:, 2]); pic.view(VIEW); show(q, pic, t, pad=(20, 20, 20, 20)); q.title.set_fontsize(12.5)
    fig.text(0.342, 0.45, "=", fontsize=26, ha="center"); fig.text(0.668, 0.45, "+", fontsize=26, ha="center"); save(fig, "ch11_opening.pdf"); (c.TAB / "numbers_ch11_opening.tex").write_text("\\newcommand{\\ccwOpen}{%.0f\\xspace}\n\\newcommand{\\ccwOpenAdd}{%.0f\\xspace}\n" % (f[j], 100 * abs(add).max()))
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.7), layout="constrained", width_ratios=[1.35, 1]); pic = Picture((1500, 1000)); cols = (pal.UPPER, pal.LOWER, pal.PLATE); gap = 60
    for p in range(3):
        q = viz.to_pyvista(Mesh(up(X) + [0, -gap * p, 0], E[P == p][:, :8], 3)); pic.pl.add_mesh(q.extract_surface(algorithm="dataset_surface"), color=cols[p])
    face = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    for z, sh in ((0.0, 0), (0.0, -gap), (-40.0, -gap), (-40.0, -2 * gap)):
        k = 1 if (z == 0.0) else 0; q = E[P == 1][:, face[k]]; q = q[np.isclose(X[q][:, :, 2], z).all(axis=1)]; pts = up(X)[q.ravel()] + [0, sh + (0.4 if sh in (0, -gap) and z == 0 and sh == 0 else 0.4), 0]; pic.pl.add_mesh(pv.PolyData(pts, np.c_[np.full(len(q), 4), np.arange(4 * len(q)).reshape(-1, 4)].ravel()), color=pal.RED)
    pic.pl.add_mesh(pv.Box((-25, 0, -40, 50, -15, 265)), color=pal.STEEL); pic.view(VIEW); show(ax[0], pic, "Parts and interfaces", pad=(20, 20, 130, 30)); measure(ax[0], pic, (0, 75, 0), (800, 75, 0), "800 mm", (0, -45)); [ax[0].text(*pic.at(q), t, fontsize=12.5, ha="center", va="center") for q, t in (((560, 12, 140), "wing"), ((345, -80, 130), "pylon"), ((420, -205, 90), "engine"))]
    pic = Picture((1200, 1000)); coloured(pic, Mesh(up(X), E[:, :8], 3), P, cols); pic.view((-0.5, -0.35, 1.0)); cam = pic.pl.camera; d = np.array([-0.5, -0.35, 1.0]); o = np.array([275.0, -40.0, 120.0]); cam.focal_point = tuple(o); cam.position = tuple(o + 900 * d); cam.parallel_scale = 125; show(ax[1], pic, "Mesh at the pylon, from below", pad=(0, 0, 0, 0)); save(fig, "ch11_meshes.pdf")
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.1), layout="constrained"); R = a.rigid(); fr = c.kept("free_wing", lambda: free_wing(a))
    for q, v, t in zip(ax, (C[0].T[:, :a.maps[0].size] @ R[a.maps[0], 2], C[0].T[:, a.maps[0].size], fr), ("Interface lifted", "First mode, interface held", "First mode, interface free")):
        z = np.zeros(3 * len(X)); z[a.dofs[0]] = v; z = z.reshape(-1, 3); z /= z[np.argmax(abs(z[:, 2])), 2]; pic = Picture((1200, 800)); g = viz.to_pyvista(Mesh(up(X + 110 * z), E[P == 0][:, :8], 3)); g.point_data["s"] = z[:, 2]; pic.pl.add_mesh(g.extract_surface(algorithm="dataset_surface"), scalars="s", clim=(-1, 1), cmap=cm, show_scalar_bar=False); n = a.cut[0][::3] // 3; pic.pl.add_mesh(pv.PolyData(up(X + 110 * z)[n]), color=pal.RED, point_size=9, render_points_as_spheres=True); pic.view(VIEW); show(q, pic, t, pad=(20, 20, 20, 20)); q.title.set_fontsize(12.5)
    save(fig, "ch11_shapes.pdf")


def free_wing(a):
    import scipy.sparse.linalg as sl
    from rom_engine.frequency import sparse_factor
    K, M, _ = a.parts[0]; lu = sparse_factor(K); return sl.eigsh(K.tocsc(), 1, M.tocsc(), sigma=0, OPinv=sl.LinearOperator(K.shape, lu.solve))[1][:, 0]


def ch12():
    """Panel under a pressure pulse: centre deflection of three models with the shape at the first peak; mesh and the four modes."""
    import ch12_assets as c
    p = c.panel(); s = c.stored("pulse", c.run_pulse)["5e-05"]; m = c.Fitted(); t = 1e3 * np.array(s["t"]); H = c.H; cm = matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#7a1fa2", pal.UPPER, "#eef6fb", pal.LOWER, pal.RED])

    def surface(z, top, size=(1100, 700), edges=False, scale=1.0):
        w = np.zeros(p.nd); w[p.free] = z; w = w[2::5]; pic = Picture(size); g = viz.to_pyvista(Mesh(np.c_[p.xy[:, 0], scale * w, -p.xy[:, 1]] * 1000, p.el, 3)); g.point_data["s"] = w; pic.pl.add_mesh(g.extract_surface(algorithm="dataset_surface"), scalars="s", clim=(-top, top), cmap=cm, show_scalar_bar=False, lighting=False, show_edges=edges, edge_color=pal.INK); pic.view((0.5, 0.8, 1.0)); return pic
    d = np.load(c.CACHE / "ch12_pulse.npz"); k = int(np.argmax(d["U"][:, p.mid])); u = d["U"][k].astype(float); fig, ax = plt.subplots(figsize=(9.6, 4.5), layout="constrained"); ax.plot(t, s["lin"], color=GREY, lw=1.6, label="linear model"); ax.plot(t, s["full"], color=RED, lw=4, alpha=0.55, label="the program, {:,} unknowns".format(p.n)); ax.plot(t, s["ice"], color=BLUE, lw=1.6, label="fitted model, 4 unknowns"); P = np.array(s["P"]); ax.fill_between(t, -9.6, -9.6 + 1.6 * P / P.max(), color=pal.LOAD, alpha=0.6, lw=0); ax.text(2.3, -9.2, "pressure, 20 kPa", color=pal.LOAD, fontsize=11.5, va="center"); ax.set(xlabel="time (ms)", ylabel="deflection of the centre / thickness", xlim=(0, 20), ylim=(-9.8, 13.5)); ax.legend(loc="upper right", fontsize=11.5)
    ax.add_artist(AnnotationBbox(OffsetImage(cut(surface(u, abs(u[p.w]).max(), scale=18)), zoom=0.17), (d["t"][k] * 1e3, u[p.mid] / H), xybox=(0.30, 0.84), boxcoords="axes fraction", frameon=False, arrowprops=dict(arrowstyle="-", color=RED, lw=1.2))); ax.text(0.41, 0.86, "shape at %.1f ms,\ndeflection enlarged" % (d["t"][k] * 1e3), transform=ax.transAxes, fontsize=11.5, va="center"); save(fig, "ch12_opening.pdf")
    fig, ax = plt.subplots(1, 5, figsize=(9.8, 2.3), layout="constrained"); show(ax[0], surface(0 * u, 1.0, edges=True), "Mesh")
    for a, j in zip(ax[1:], range(4)):
        v = m.V[:, j] / abs(m.V[p.w, j]).max(); show(a, surface(v, 1.0, scale=0.045), "%.0f Hz" % (np.sqrt(m.lam[j]) / 2 / np.pi))
    [a.title.set_fontsize(13) for a in ax]; save(fig, "ch12_modes.pdf")


def ch14():
    """Sheet with a hole, correct program and planted fault: fields and convergence; test problems of the small program; skin panel."""
    import ch14_assets as c
    from mesh_pictures import arrow, measure
    cp = c.cp; o = c.stored("opening", c.run_opening); p = c.panel(16); X, E = p.mesh.nodes, p.mesh.elements; fig = plt.figure(figsize=(9.8, 3.7), layout="constrained"); g = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25]); fig.get_layout_engine().set(wspace=0.06); turbo = "turbo"
    whole = lambda Z: (np.vstack([Z * k for k in ((1, 1), (-1, 1), (-1, -1), (1, -1))]), np.vstack([E + q * len(Z) if q in (0, 2) else E[:, ::-1] + q * len(Z) for q in range(4)]))
    for i, (k, t) in enumerate((("none", "Correct program"), ("shear", "Program with a fault"))):
        a = fig.add_subplot(g[i]); s = np.load(c.CACHE / ("ch14_field_%s.npz" % k))["s"][:, 0]; Y, Q = whole(X); pic = Picture((1100, 1100)); m = viz.to_pyvista(Mesh(Y, Q, 2)); m.point_data["s"] = np.tile(s, 4); pic.pl.add_mesh(m, scalars="s", clim=(0, 3), cmap=turbo, show_scalar_bar=False, lighting=False); flat_view(pic, (0, 0), 64); show(a, pic, t, True, (4, 4, 4, 4))
        for sg in (-1, 1):
            for y in (-40, 0, 40):
                a.annotate("", pic.at((sg * 74, y, 0)), pic.at((sg * 62, y, 0)), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=1.8, mutation_scale=11, shrinkA=0, shrinkB=0), annotation_clip=False)
        a.set_xlim(pic.at((-76, 0, 0))[0], pic.at((76, 0, 0))[0])
    fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(0, 3), turbo), ax=fig.axes, location="bottom", shrink=0.6, aspect=30, label="stress in the direction of the pull / applied stress")
    a = fig.add_subplot(g[2]); n = [4, 8, 16, 32, 64]; a.semilogx(n, o["none"], "o-", color=BLUE, ms=8, lw=2, label="correct program"); a.semilogx(n, o["shear"], "s-", color=RED, ms=8, lw=2, label="with the fault"); a.axhline(3, color=GREY, lw=1.2, ls="--"); a.text(64, 3.075, "exact", ha="right", fontsize=11.5, color="0.35"); a.set(xlabel="elements over half the width of the hole", ylabel="largest stress / applied stress", ylim=(2.3, 3.4), title="Both settle down"); a.set_xticks(n, [str(v) for v in n]); a.minorticks_off(); a.legend(loc="upper left", fontsize=11.5); save(fig, "ch14_opening.pdf")
    # test problems
    fig, ax = plt.subplots(1, 4, figsize=(9.8, 2.7), layout="constrained", width_ratios=[1, 1.45, 1, 1.9])
    def picture(a, Y, Q, col, size, title, more=lambda pic: None):
        pic = Picture(size); coloured(pic, Mesh(Y, Q, 2), np.zeros(len(Q)), (col, col)); flat_view(pic, (Y.min(axis=0) + Y.max(axis=0)) / 2, 0.62 * max(np.ptp(Y[:, 1]), np.ptp(Y[:, 0]) * size[1] / size[0])); show(a, pic, title, True, (18, 28, 14, 18)); a.title.set_fontsize(12.5); more(a, pic) if more.__code__.co_argcount == 2 else None; return pic
    go = lambda a, pic, x, d: a.annotate("", pic.at((*(np.array(x) + d), 0)), pic.at((*x, 0)), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=1.8, mutation_scale=11, shrinkA=0, shrinkB=0), annotation_clip=False)
    Y, Q = cp.grid(4, 0.25); d = np.c_[Y[:, 0] + 0.5 * Y[:, 1], Y[:, 1] + 0.5 * Y[:, 0]]; b = np.flatnonzero((Y < 1e-9).any(axis=1) | (Y > 1 - 1e-9).any(axis=1)); picture(ax[0], Y, Q, pal.UPPER, (420, 420), "Patch test\n", lambda a, pic: [go(a, pic, Y[i], 0.13 * d[i]) for i in b if np.linalg.norm(d[i]) > 0.1] and None)
    Y2, Q2 = cp.grid(8, 0.25, 2.0); picture(ax[1], Y2, Q2, pal.LOWER, (600, 420), "Bar in tension", lambda a, pic: ([go(a, pic, (2.0, y), (0.22, 0)) for y in np.linspace(0.05, 0.95, 5)], a.plot(*np.array([pic.at((0, y, 0)) for y in (0, 1)]).T, color=pal.STEEL, lw=6)) and None)
    Y3, Q3 = cp.grid(8, 0.2); picture(ax[2], Y3, Q3, pal.PLATE, (420, 420), "Chosen solution", lambda a, pic: a.plot(*np.array([pic.at((*z, 0)) for z in ((0, 0), (1, 0), (1, 1), (0, 1), (0, 0))]).T, color=pal.STEEL, lw=5) and None)
    Y4, Q4 = cp.grid(8, 0.0, 8.0); picture(ax[3], Y4, Q4, pal.LEVER, (800, 330), "Beam", lambda a, pic: (a.plot(*np.array([pic.at((0, y, 0)) for y in (-0.2, 1.2)]).T, color=pal.STEEL, lw=6), go(a, pic, (8.0, 0.5), (0, 1.4))) and None); save(fig, "ch14_tests.pdf")
    # skin panel
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.7), layout="constrained"); Y, Q = whole(X); ring = np.tile(p.ring, 4).astype(float); pic = Picture((1100, 1100)); m = Mesh(Y, Q, 2); coloured(pic, m, ring, (pal.UPPER, pal.LOWER), edges=False); flat_view(pic, (0, 0), 78); a = ax[0]; show(a, pic, "Panel", True, (90, 90, 90, 90))
    for y in (-45, -15, 15, 45):
        for q in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            z = np.array([61 * q[0] + y * abs(q[1]), 61 * q[1] + y * abs(q[0])]); go(a, pic, z, np.array(q) * (13 if q[0] else 7))
    a.text(*pic.at((0, 0, 0)), "24 mm", ha="center", va="center", fontsize=11.5); a.text(*pic.at((0, -27, 0)), "ring", ha="center", va="center", fontsize=11.5); a.text(*pic.at((0, 44, 0)), "120 mm x 120 mm", ha="center", va="center", fontsize=11.5)
    pic = Picture((620, 620)); coloured(pic, p.mesh, p.ring.astype(float), (pal.UPPER, pal.LOWER)); flat_view(pic, (30, 30), 32); show(ax[1], pic, "Quarter that is computed", True, (10, 10, 10, 10)); u = p.solve(c.DESIGN[0], p.F[0] + c.DESIGN[1] * p.F[1]); s = c.von_mises_plane_stress(np.asarray(c.stress(p.fe, p.full(u), D=cp.DMAT)).reshape(-1, 3)); pic = Picture((1100, 1100)); m = viz.to_pyvista(p.mesh); m.point_data["s"] = s; pic.pl.add_mesh(m, scalars="s", clim=(0, 2), cmap="turbo", show_scalar_bar=False, lighting=False); flat_view(pic, (30, 30), 32); show(ax[2], pic, "Von Mises stress of the skin", True, (10, 10, 10, 10)); fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(0, 2), "turbo"), ax=ax[2], shrink=0.75, label="stress / applied stress"); save(fig, "ch14_panel.pdf")


def ch02():
    """Fuselage window: corner refined with new nodes on the chords and on the arc, peak stress; geometry and meshes; seam that does not match."""
    import ch02_assets as c
    from mesh_pictures import by_size, measure
    cw = c.cw; g = c.refined(); P = c.reference()[0]
    def field(m, v, size, focus, half, top, edges=True, width=1.0, cmap="turbo"):
        pic = Picture(size); q = viz.to_pyvista(m); q.cell_data["s"] = v; pic.pl.add_mesh(q, scalars="s", clim=(0, top), cmap=cmap, show_scalar_bar=False, lighting=False, show_edges=edges, edge_color=pal.INK, line_width=width); flat_view(pic, focus, half); return pic
    def framed(a, pic, t):
        a.imshow(pic.image(True), interpolation="lanczos"); a.set(xticks=[], yticks=[]); a.set_title(t); [v.set(color=pal.FRAME, lw=2) for v in a.spines.values()]
    fig = plt.figure(figsize=(9.8, 6.6), layout="constrained"); up, low = fig.subfigures(2, 1, height_ratios=[1, 0.95]); ax = up.subplots(1, 3); o = {k: min(g[k], key=lambda q: abs(q["dofs"] - 5000)) for k in g}; f = cw.triangles(48, 96, ("power", 2.0)); s = cw.mises(cw.solve_triangles(f)[0]); at = np.array(o["chord"]["at"]) - (4, 4); X, E = f.nodes, f.elements; full = Mesh(np.vstack([X * k for k in ((1, 1), (-1, 1), (-1, -1), (1, -1))]), np.vstack([E + i * len(X) if i % 2 == 0 else E[:, ::-1] + i * len(X) for i in range(4)]), 2); pic = field(full, np.tile(s, 4), (1000, 1000), (0, 0), 420, 4.0, False); show(ax[0], pic, "Skin around a window", True, (2, 2, 2, 2)); a, b = pic.at((at[0] - 32, at[1] - 32, 0)), pic.at((at[0] + 32, at[1] + 32, 0)); ax[0].add_patch(plt.Rectangle((a[0], b[1]), b[0] - a[0], a[1] - b[1], fill=False, ec=pal.FRAME, lw=2.2))
    for q, k, t in ((ax[1], "chord", "new nodes on the chords"), (ax[2], "arc", "new nodes on the arc")):
        framed(q, field(o[k]["mesh"], cw.mises(o[k]["s"]), (800, 800), at, 30, 6.0, True, 1.2), t)
    up.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(0, 6), "turbo"), ax=ax[1:], shrink=0.85, label="stress / applied stress"); q = low.subplots()
    for k, col, m, t in (("chord", RED, "d-", "refined by the error estimate, new nodes on the chords"), ("arc", BLUE, "o-", "the same, new nodes on the arc")):
        q.semilogx([v["dofs"] for v in g[k]], [v["peak"] for v in g[k]], m, color=col, lw=2.2, ms=7, label=t)
    q.axhline(P, color=GREY, ls="--", lw=1.4); q.text(60, P + 0.2, "correct value", fontsize=11.5, color="0.35"); q.set(xlabel="unknowns", ylabel="largest stress / applied stress", ylim=(2, 10.5)); q.legend(loc="upper left"); save(fig, "ch02_opening.pdf"); print({k: (v["dofs"], v["peak"], v["at"]) for k, v in o.items()})
    fig, ax = plt.subplots(1, 4, figsize=(9.8, 3.1), layout="constrained", width_ratios=[1.25, 1, 1, 1]); pic = field(full, np.zeros(len(full.elements)), (1000, 1000), (0, 0), 780, 1.0, False, cmap=[pal.UPPER, pal.LOWER]); a = ax[0]; show(a, pic, "Skin", True, (120, 120, 130, 60)); go = lambda x, d: a.annotate("", pic.at((*(np.array(x) + d), 0)), pic.at((*x, 0)), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=1.7, mutation_scale=10, shrinkA=0, shrinkB=0), annotation_clip=False)
    for y in (-450, -150, 150, 450):
        [go((y, h * 610), (0, h * 150)) for h in (-1, 1)]; [go((h * 610, y), (h * 80, 0)) for h in (-1, 1)]
    a.text(*pic.at((0, 0, 0)), "422 mm\n$\\times$ 356", ha="center", va="center", fontsize=10.5); a.text(*pic.at((0, -330, 0)), "corner radius\n76 mm", ha="center", va="center", fontsize=10.5); a.text(*pic.at((0, 400, 0)), "1200 mm wide", ha="center", va="center", fontsize=10.5); best = min(g["arc"], key=lambda v: abs(v["dofs"] - 650))["mesh"]
    for a, m, t in zip(ax[1:], (cw.triangles(12, 24), cw.triangles(12, 24, ("power", 2.0)), best), ("uniform", "graded", "refined")):
        pic = Picture((620, 620)); by_size(pic, m); flat_view(pic, (300, 300), 302); show(a, pic, "%s, %d" % (t, m.nodes.size), True, (4, 4, 4, 4)); print(t, m.nodes.size)
    save(fig, "ch02_meshes.pdf")
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 2.5), layout="constrained")
    for a, n, k, t in ((ax[0], (4, 6), 0.0, "as drawn, 4 / 6 elements"), (ax[1], (4, 6), 0.25, "loaded"), (ax[2], (16, 17), 0.1, "loaded, 16 / 17 elements")):
        m = c.seam(*n); s, u = c.tension(m, n[1])[1:]; Y = Mesh(m.nodes + k * u.reshape(-1, 2), m.elements, 2); pic = field(Y, s[:, 0] if k else 0 * s[:, 0], (900, 480), Y.nodes.mean(axis=0), 0.72, 2.0, True, 1.4, "turbo" if k else [pal.UPPER, pal.UPPER]); show(a, pic, t, True, (10, 10, 10, 10))
    fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(0, 2), "turbo"), ax=ax, shrink=0.8, label="stress"); save(fig, "ch02_seam.pdf")


def ch06():
    """Leaf spring under load and the time of its analysis in four versions; block with its pressed area; order of nested dissection and factors."""
    import ch06_assets as c
    from mesh_pictures import by_size
    import scipy.sparse.linalg as sl
    cl = c.cl; o = c.stored("leaf", c.run_leaf); r, u, s = cl.analyse((30, 4, 2), True, True); m = s.mesh; X, E = m.nodes, m.elements; up = lambda x: np.c_[x[:, 0], x[:, 2], -x[:, 1]]
    vm = np.zeros(len(E)); el = s._blocks[0][1]
    for k, e in enumerate(E):                                                   # stress of the centre of each element, Cauchy
        dN = el.shape_and_derivs((0.0, 0.0, 0.0))[1]; J = dN @ X[e]; g = np.linalg.solve(J, dN); F = np.eye(3) + (g @ u[e]).T; G = 0.5 * (F.T @ F - np.eye(3)); v = cl.STEEL @ np.r_[np.diag(G), 2 * G[0, 1], 2 * G[1, 2], 2 * G[2, 0]]; S = np.array([[v[0], v[3], v[5]], [v[3], v[1], v[4]], [v[5], v[4], v[2]]]); T = F @ S @ F.T / np.linalg.det(F); d = T - np.eye(3) * np.trace(T) / 3; vm[k] = np.sqrt(1.5 * (d * d).sum())
    print("largest centre stress", vm.max(), "tip", r["tip"]); fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.0), layout="constrained", width_ratios=[1.15, 1]); a = ax[0]; pic = Picture((1500, 1100)); g0 = viz.to_pyvista(Mesh(up(X), E, 3)); pic.pl.add_mesh(g0.extract_surface(algorithm="dataset_surface", nonlinear_subdivision=2), color="#d5d8df", opacity=0.55); g1 = viz.to_pyvista(Mesh(up(X + u), E, 3)); g1.cell_data["s"] = vm; pic.pl.add_mesh(g1.extract_surface(algorithm="dataset_surface", nonlinear_subdivision=2), scalars="s", clim=(0, 800), cmap="turbo", show_scalar_bar=False); pic.pl.add_mesh(pv.Box((-70, 0, -45, 45, -75, 75)), color=pal.STEEL); tip = up(X + u)[np.argmax(X[:, 0])]; pic.view((-0.28, 0.35, 1.0)); show(a, pic, "Leaf spring under 6 kN", pad=(20, 60, 60, 120)); q = pic.at(tip); a.annotate("", q, (q[0], q[1] + 230), arrowprops=dict(arrowstyle="-|>", color=pal.LOAD, lw=3, mutation_scale=20)); fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(0, 800), "turbo"), ax=a, location="bottom", shrink=0.6, aspect=28, label="stress in the element centres (MPa)")
    a = ax[1]; names = ("loop,\nfull matrix", "batched,\nfull matrix", "batched,\nsparse matrix"); left = np.zeros(3); R = [o[k] for k in ("loop", "batched", "sparse")]
    for key, t, col in ((("tangent", "force"), "assembly", BLUE), (("solve",), "equations", RED), (None, "rest", GREY)):
        v = np.array([sum(q[k] for k in key) if key else q["total"] - q["tangent"] - q["force"] - q["solve"] for q in R]); a.barh(range(3), v, left=left, color=col, edgecolor="k", lw=0.6, label=t); left += v
    [a.text(l + 1.5, i, "%.0f s" % l if l > 10 else "%.1f s" % l, va="center", fontsize=12) for i, l in enumerate(left)]; a.set_yticks(range(3), names); a.invert_yaxis(); a.set(xlabel="time (s)", title="One analysis, 30 systems of 4680 equations", xlim=(0, 125)); a.legend(loc="lower right"); a.grid(axis="y", visible=False); save(fig, "ch06_opening.pdf")
    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.1), layout="constrained", width_ratios=[1.5, 1, 1]); pic = Picture((1500, 900)); k = np.linspace(0, 1, len(E)); coloured(pic, Mesh(up(X), E[:, :8], 3), np.arange(len(E)) % 2 * 0, (pal.UPPER, pal.UPPER)); pic.pl.add_mesh(pv.Box((-70, 0, -45, 45, -75, 75)), color=pal.STEEL); pic.view((-0.28, 0.35, 1.0)); show(ax[0], pic, "Leaf, 240 elements with 20 nodes", pad=(20, 20, 20, 20)); b = cl.block(14); Y, Q = b.mesh.nodes, b.mesh.elements; cen = Y[Q].mean(axis=1); hot = (cen[:, 2] > 92.8) & (cen[:, 0] < 50) & (cen[:, 1] < 50); pic = Picture((900, 900)); coloured(pic, Mesh(up(Y), Q, 3), hot, (pal.PLATE, pal.LOAD)); pic.pl.add_mesh(pv.Box((-14, 114, -12, 0, -114, 14)), color=pal.STEEL); pic.view((-0.6, 0.75, 1.0)); show(ax[1], pic, "Block, 2744 with 8 nodes", pad=(20, 20, 20, 20)); w = b.solve_static(method="ordered").reshape(-1, 3); print("block", w[:, 2].min()); size = np.linalg.norm(w, axis=1); g = viz.to_pyvista(Mesh(up(Y + 600 * w), Q, 3)); g.point_data["s"] = size; pic = Picture((900, 900)); pic.pl.add_mesh(g.extract_surface(algorithm="dataset_surface"), scalars="s", cmap="turbo", show_scalar_bar=False, lighting=False); pic.view((-0.6, 0.75, 1.0)); show(ax[2], pic, "its displacement, enlarged", pad=(20, 20, 20, 20)); [a.title.set_fontsize(12) for a in ax]; save(fig, "ch06_meshes.pdf")
    # orders of a small sheet
    m = c.rectangle_mesh(1.0, 1.0, 18, 18); T = np.asarray(m.elements); A = c.sp.csr_matrix((np.ones(T.size), (np.repeat(np.arange(len(T)), 4), T.ravel())), (len(T), len(m.nodes))); G = c.node_graph((A.T @ A).tocsr()); nd = c.choose_ordering((A.T @ A).tocsr(), points=m.nodes, methods=["nested dissection"]).perm
    from fea_engine.equation_ordering import nested_dissection
    nd = nested_dissection(G, m.nodes, leaf=12); n = len(nd); fig, ax = plt.subplots(1, 4, figsize=(9.8, 2.75), layout="constrained")
    for j, (p, t) in enumerate(((np.arange(n), "order of the mesh"), (nd, "nested dissection"))):
        rank = np.empty(n); rank[p] = np.arange(n); a = ax[2 * j]; a.scatter(*m.nodes.T, c=rank, cmap="plasma", s=30, ec="none"); a.set(aspect="equal", title=t, xlim=(-0.04, 1.04), ylim=(-0.04, 1.04)); a.axis("off"); L = np.linalg.cholesky(G[p][:, p].toarray()); K = np.tril(abs(G[p][:, p].toarray()) > 0); fill = (abs(L) > 1e-14) & ~K; a = ax[2 * j + 1]; im = np.ones((n, n, 3)); im[fill] = matplotlib.colors.to_rgb(pal.CRACK); im[K] = matplotlib.colors.to_rgb(pal.INK); a.imshow(im, interpolation="nearest"); a.set(xticks=[], yticks=[], title="factor, %s entries" % "{:,}".format(int(K.sum() + fill.sum())))
    [a.title.set_fontsize(12) for a in ax]; save(fig, "ch06_order.pdf")


if __name__ == "__main__":
    for name in sys.argv[1:] or ("ch03", "ch04", "ch05", "ch20", "ch08", "ch09", "ch13", "ch13b", "ch21", "ch19", "ch22", "ch10", "ch11", "ch12", "ch14", "ch02", "ch06"):
        globals()[name](); print(name, flush=True)
