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
ch22_ladder.pdf    levels of testing with the model used at each level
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
    """Four levels of testing, each with the model that is used for it in the book."""
    import ch22_meshes as m
    import ch18_assets as c18
    from fea_engine.mesh import box_mesh
    from mesh_pictures import arrow
    pics = []; cube = box_mesh(1, 1, 1, 1, 1, 1); pic = Picture((900, 800)); viz.plot_deformed(cube, cube.nodes * [0.3, -0.11, -0.11], scale=1.0, field=None, title=" ", show=False, plotter=pic.pl); m.tint(pic, pal.RESIN_C); arrow(pic, (1.85, 0.45, 0.5), (1, 0, 0), 0.5); arrow(pic, (-0.55, 0.45, 0.9), (-1, 0, 0), 0.5); pic.view((0.45, 0.4, 1.0)); pics.append(cut(pic))
    mesh, phase = m.cell_mesh(0); size = np.ptp(mesh.nodes, axis=0); pic = Picture((1000, 800))
    for k, c in ((0, pal.RESIN_C), (1, pal.FIBRE_C)):
        pic.pl.add_mesh(viz.to_pyvista(Mesh(mesh.nodes, mesh.elements[phase == k], 2)).extract_surface(algorithm="dataset_surface").triangulate().extrude((0, 0, -1.2 * size[0]), capping=True), color=c)
    s = size[0]; arrow(pic, (1.5 * s, s / 2, -0.5 * s), (1, 0, 0), 0.45 * s); arrow(pic, (-0.5 * s, s / 2, 0), (-1, 0, 0), 0.45 * s); pic.view((0.62, 0.42, 1.0)); pics.append(cut(pic))
    pics.append(cut(m.beam("mmb")[0]))
    x, el, ph, side, rmax = c18.joint_mesh(); P = x[:, [0, 2, 1]] * [1, 1, -1]; pic = Picture((1300, 800))
    for part, c in ((1, pal.PLATE), (0, pal.STEEL)):
        g = viz.to_pyvista(Mesh(P, el[ph == part], 3)).extract_surface(algorithm="dataset_surface", nonlinear_subdivision=4)
        for turn in (90, 180, 270):
            for up in (1, -1):
                r = g.rotate_y(turn, inplace=False); pic.pl.add_mesh(r if up > 0 else r.scale((1, -1, 1), inplace=False), color=c)
    pic.view((0.9, 0.75, 1.0)); pics.append(cut(pic))
    fig, ax = plt.subplots(figsize=(9.8, 5.5)); ax.set(xlim=(0, 12), ylim=(0, 6.735)); ax.axis("off"); w, colours = 2.94, (pal.RESIN_C, pal.PINK, pal.UPPER, pal.PLATE)
    for i, (im, name, size) in enumerate(zip(pics, ("resin and fibre", "ply", "bonded plies", "joint"), ("bar of resin", "cell of 0.02 mm", "beam of 100 mm", "disc of 50 mm"))):
        x0, h = 0.05 + 3 * i, 0.95 + 0.85 * i; ax.add_patch(plt.Rectangle((x0, 0.05), w, h, fc=colours[i], ec=pal.INK, lw=1.2)); ax.text(x0 + w / 2, h - 0.28, name, ha="center", va="center", fontsize=13.5, weight="bold"); ax.text(x0 + w / 2, h - 0.7, size, ha="center", va="center", fontsize=12.5)
        z = min(2.75 / im.shape[1], 2.1 / im.shape[0]); W, Hh = im.shape[1] * z, im.shape[0] * z; ax.imshow(im, extent=(x0 + w / 2 - W / 2, x0 + w / 2 + W / 2, h + 0.15, h + 0.15 + Hh), interpolation="lanczos", zorder=3)
    ax.set(xlim=(0, 12), ylim=(0, 6.0), aspect="equal"); ax.annotate("", (5.6, 5.75), (0.3, 4.1), arrowprops=dict(arrowstyle="-|>", color=pal.FRAME, lw=2.6)); ax.text(0.35, 5.35, "fewer tests,\nhigher cost", color=pal.FRAME, fontsize=13, va="center"); save(fig, "ch22_ladder.pdf"); print("cell", s)


if __name__ == "__main__":
    for name in sys.argv[1:] or ("ch03", "ch04", "ch05", "ch20", "ch08", "ch09", "ch13", "ch13b", "ch21", "ch19", "ch22"):
        globals()[name](); print(name, flush=True)
