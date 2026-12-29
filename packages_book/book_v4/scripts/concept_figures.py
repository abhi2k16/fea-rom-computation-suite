# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
concept_figures.py -- figures that explain why the reduced models of Chapters 13 to 19 work, drawn from their computations.

ch09_krylov.pdf   Chapter 13: vectors of the arm from repeated static solutions, and the response with one, two and three of them
ch10_force.pdf    Chapter 14: one force on a stiff and on a soft spring; residual and error of the two masses against the stiffness
ch11_pylon.pdf    Chapter 15: shapes of the two ends of the pylon, found together and found alone
ch12_learn.pdf    Chapter 16: force of the first mode read from static solutions; polynomial and interpolation outside the training
ch13_cone.pdf     Chapter 17: three springs as arrows, and the sums that replace them
ch13b_gap.pdf     Chapter 18: gaps whose average is zero, for hat functions of two widths
ch13b_shapes.pdf  Chapter 18: signed, trained and hat vectors for the contact forces
ch21_beyond.pdf   Chapter 19: modes of the peeled string from short cracks, and a longer crack
Run from the repository root after the scripts of the chapters (it uses their stored results):
    OMP_NUM_THREADS=1 PYTHONPATH=fea_engine/src:rom_engine/src:rom_engine/tests python packages_book/book_v4/scripts/concept_figures.py [krylov force ...]
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
from pathlib import Path

import numpy as np
import scipy.linalg as la
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))

import palette as pal
import print_text  # noqa: F401  (no text below 7.5 pt in print)
from ch17_assets import BLUE, CACHE, FIG, GOLD, GREY, RED                         # also sets the figure style


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", dpi=250); plt.close(fig)


def arr(a, p, q, color, lw=2.4, size=15, **k):
    a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=size, shrinkA=0, shrinkB=0, **k))


def krylov():
    """Vertical displacement of the centre line for z0, G z0, G^2 z0, as computed and after orthogonalization; response at the sensor."""
    import ch09_assets as c
    from rom_engine.soar import undamped_krylov_basis
    s = c.arm(); A, w, H = s["A"], s["w"], s["H"]; X = A.mesh.nodes; line = np.flatnonzero(np.isclose(X[:, 1], 20) & np.isclose(X[:, 2], 12) & (X[:, 0] > 1e-9)); line = line[np.argsort(X[line, 0])]; row = np.searchsorted(A.free, 3 * line + 2); x = np.r_[0, X[line, 0]]
    z = [A.lu.solve(A.b)]; [z.append(A.lu.solve(A.M @ z[-1])) for _ in range(2)]; V = undamped_krylov_basis(A.M, A.K, A.b, 3); cols = (GREY, GOLD, RED); fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.7), layout="constrained", width_ratios=[1, 1, 1.25])
    for a, vec, t in ((ax[0], z, "As computed"), (ax[1], V.T, "What each one adds")):
        for k, (v, col) in enumerate(zip(vec, cols)):
            y = np.r_[0, v[row]]; y = y / y[np.argmax(abs(y))] * (np.sign(y[-1] / y[np.argmax(abs(y))]) or 1); a.plot(x, y, color=col, lw=2.4, label=("first", "second", "third")[k])
        a.axhline(0, color="0.6", lw=0.8); a.set(xlabel="along the arm (mm)", title=t, ylim=(-1.15, 1.9), xticks=[0, 100, 200, 300]); a.legend(loc="upper left")
    ax[0].set_ylabel("vertical displacement / largest"); a = ax[2]; k = w <= 16; a.semilogy(w[k], abs(H[k]), color="k", lw=5, alpha=0.25, label="full model")
    for n, col in zip((1, 2, 3), cols):
        B = V[:, :n]; m = [B.T @ (q @ B) for q in (A.M, A.C, A.K)]; f, g = B.T @ A.b, B.T @ A.c; h = np.array([g @ np.linalg.solve(m[2] + 1j * q * A.w1 * m[1] - (q * A.w1) ** 2 * m[0], f) for q in w]); e = abs(h - H) / abs(H); print("krylov", n, "within 5 % up to", w[np.argmax(e > 0.05)], "peaks", (np.sqrt(la.eigh(m[2], m[0], eigvals_only=True)) / A.w1).round(2)); a.semilogy(w[k], abs(h[k]), color=col, lw=1.9, label="%d vector%s" % (n, "s" * (n > 1)))
    print("true peaks", (np.sqrt(A.lam[:5]) / A.w1).round(2)); a.set(xlabel="frequency / first natural frequency", title="Response at the sensor (mm/N)", ylim=(1e-7, 60)); a.legend(loc="upper right", ncols=2, columnspacing=1.0, handlelength=1.4); save(fig, "ch09_krylov.pdf")


def force():
    """The residual of the two masses is a pair of forces on the stiff spring; the same pair on the soft spring; norms against the stiffness."""
    w2 = 0.2; q = 1 / (1 - 2 * w2); rho = np.array([-(1 - w2) * q, 1 + w2 * q]); F = rho[1]; print("residual", rho, "stretch", F / 100, F)
    fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.9), layout="constrained", width_ratios=[1.3, 1]); a = ax[0]; a.axis("off")

    def spring(x0, x1, y, lw, n):
        t = np.linspace(x0 + 0.15, x1 - 0.15, 2 * n + 1); a.plot(np.r_[x0, t, x1], y + 0.2 * np.r_[0, 0, [(-1) ** k for k in range(2 * n - 1)], 0, 0], color=pal.INK, lw=lw)
    for y, d, lw, n, t in ((3.0, F / 100, 4.0, 5, "stiff spring, $\\kappa=100$: longer by %.3f" % (F / 100)), (0.2, F, 1.6, 5, "soft spring, stiffness 1: longer by %.2f" % F)):
        x1 = 4.6 + d; spring(2.6, x1, y, lw, n); a.plot([2.6, 2.6], [y - 0.42, y + 0.42], color=pal.INK, lw=2); a.plot([x1, x1], [y - 0.42, y + 0.42], color=pal.INK, lw=2); arr(a, (2.6, y), (1.2, y), pal.RED); arr(a, (x1, y), (x1 + 1.4, y), pal.RED); a.plot([4.6, 4.6], [y - 0.75, y + 0.62], ":", color="0.45", lw=1.3); a.text(3.9, y + 0.95, t, ha="center")
        a.text(1.1, y, "$\\frac{4}{3}$", color=pal.RED, ha="right", va="center", fontsize=17); a.text(x1 + 1.5, y, "$\\frac{4}{3}$", color=pal.RED, ha="left", va="center", fontsize=17)
    arr(a, (4.6, -0.42), (4.6 + F, -0.42), pal.LOAD, 1.8, 11); a.text(4.5, -0.85, "length without force", ha="right", va="center", color="0.35"); a.set(xlim=(0.4, 8.0), ylim=(-1.2, 4.5), title="The same pair of forces on two springs")
    kap = np.geomspace(1, 1e4, 60); out = []
    for k in kap:
        K = np.array([[1 + k, -k], [-k, k]]); e = np.linalg.solve(K - w2 * np.eye(2), rho); out.append((np.linalg.norm(rho), np.linalg.norm(e), np.sqrt(rho @ np.linalg.solve(K, rho)), np.sqrt(e @ K @ e)))
    o = np.array(out); a = ax[1]; a.loglog(kap, o[:, 0], color=RED, lw=2.4, label="residual, plain length"); a.loglog(kap, o[:, 2], color=BLUE, lw=5, alpha=0.35, label="residual, energy norm"); a.loglog(kap, o[:, 3], "--", color="k", lw=1.6, label="error, energy norm"); a.loglog(kap, o[:, 1], color=GOLD, lw=2.4, label="error, plain length"); print("k=100", o[np.argmin(abs(kap - 100))], "ratio range for k > 10", (o[kap > 10, 2] / o[kap > 10, 3]).min(), (o[kap > 10, 2] / o[kap > 10, 3]).max()); a.set(xlabel="stiffness $\\kappa$ of the stiff spring", title="Residual and error of the two masses", ylim=(3e-5, 900)); a.legend(loc="upper right"); save(fig, "ch10_force.pdf")


def pylon():
    """First shapes of the interfaces: from the assembly, and for each end of the pylon while the other is held."""
    import intro_pictures as ip
    import ch11_assets as c
    pv, viz, Mesh = ip.pv, ip.viz, ip.Mesh; a = c.wing(); X, E = a.X, a.mesh.elements; C = [c.part(p, "cb")[0] for p in range(3)]; m = a.join([c.cw.truncate(q, 0) for q in C]); g = a.nb; K, M = m.K[:g, :g], m.M[:g, :g]; up = lambda x: np.c_[x[:, 1], x[:, 2], x[:, 0]]; top, low = a.maps[0], a.maps[2]; S = []
    s = la.eigh(K, M, subset_by_index=[0, 5])[1]
    rigid = lambda s: (lambda d, x: (lambda R: np.linalg.norm(d - R @ np.linalg.lstsq(R, d, rcond=None)[0]) / np.linalg.norm(d))(np.stack([np.r_[[(np.arange(3) == k) for _ in x]].ravel().astype(float) for k in range(3)] + [np.cross(np.eye(3)[k], x).ravel() for k in range(3)], 1)))(s, X[a.gamma[::3] // 3] - X[a.gamma // 3].mean(axis=0)) if np.array_equal(a.gamma[::3] % 3, 0 * a.gamma[::3]) else None
    print("share of the ends' motion that is no rigid motion of the pylon:", [round(float(rigid(s[:, k])), 4) for k in range(6)]); S.append((s[:, 0], "Both ends together"))
    for q, t in ((top, "Upper end alone, lower held"), (low, "Lower end alone, upper held")):
        z = np.zeros(g); z[q] = la.eigh(K[np.ix_(q, q)], M[np.ix_(q, q)], subset_by_index=[0, 0])[1][:, 0]; S.append((z, t)); print(t, "not rigid:", round(float(rigid(z)), 3))
    sel = E[a.part == 1][:, :8]; use = np.unique(sel); fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.9), layout="constrained"); cm = matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#eef6fb", pal.UPPER, "#7a1fa2"])
    for q, (z, t) in zip(ax, S):
        u = np.zeros(3 * len(X)); u[a.dofs[1]] = C[1].T[:, :g] @ z; u = u.reshape(-1, 3); size = np.linalg.norm(u, axis=1); u *= np.sign(u[use][np.argmax(size[use])] @ (1, 1, 1)) / size[use].max(); size = size / size[use].max(); pic = ip.Picture((1100, 1100)); rest = viz.to_pyvista(Mesh(up(X), sel, 3)).extract_surface(algorithm="dataset_surface"); d = viz.to_pyvista(Mesh(up(X + 14 * u), sel, 3)); d.point_data["s"] = size
        pic.pl.add_mesh(rest.extract_feature_edges(40), color="#6b7384", line_width=3); f = d.extract_surface(algorithm="dataset_surface"); pic.pl.add_mesh(f, scalars="s", clim=(0, 1), cmap=cm, show_scalar_bar=False, show_edges=True, edge_color=pal.INK, line_width=1.2)
        for part in (0, 1):
            n = a.cut[part][::3] // 3; pic.pl.add_mesh(pv.PolyData(up(X + 14 * u)[n]), color=pal.RED, point_size=9, render_points_as_spheres=True)
        pic.view((-0.8, 0.45, 1.0)); ip.show(q, pic, t, pad=(20, 20, 20, 20))
    fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(0, 1), cm), ax=ax, shrink=0.7, label="displacement / largest"); save(fig, "ch11_pylon.pdf")


def learn():
    """One mode of the panel: loads and amplitudes of static solutions, the cubic law; polynomial and interpolation beyond the training."""
    import ch12_assets as c
    H = c.H; m = c.Fitted(); p = c.panel(); V, lam = m.V[:, 0], m.lam[0]; peak = abs(V[p.w]).max(); f = CACHE / "concept_learn.npz"
    if not f.exists():
        a = np.linspace(-3.5, 3.5, 12) * H / peak; q = np.array([V @ (p.M @ p.static(p.M @ V * lam * z)) for z in a]); x = np.array([0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50]) * 1e3; full = np.array([p.static(z * p.pressure, 8)[p.mid] / H for z in x]); np.savez(f, a=a, q=q, x=x, full=full)
    d = np.load(f); a, q = d["a"] * peak / H, d["q"] * peak / H; g = a - q; co = np.linalg.lstsq(np.c_[q ** 2, q ** 3], g, rcond=None)[0]; print("cubic fit", co, "rel. residual", np.linalg.norm(np.c_[q ** 2, q ** 3] @ co - g) / np.linalg.norm(g)); fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.1), layout="constrained"); b = ax[0]; t = np.linspace(-1.9, 1.9, 200); y = t + co[0] * t ** 2 + co[1] * t ** 3; b.fill_between(t, t, y, color=BLUE, alpha=0.16, lw=0); b.plot(t, t, "--", color=GREY, lw=1.8, label="linear panel"); b.plot(t, y, color=BLUE, lw=2.4, label="fitted: linear and cubic term"); b.plot(q, a, "o", color=RED, ms=7, label="static solutions"); k = int(np.argmin(abs(q - 1.35))); arr(b, (q[k], q[k]), (q[k], a[k]), pal.INK, 1.6, 11); b.annotate("$g$", (q[k], (q[k] + a[k]) / 2), xytext=(7, -4), textcoords="offset points", fontsize=15); b.set(xlabel="amplitude of the first mode / thickness", ylabel="load, as linear amplitude / thickness", title="What a solution tells", xlim=(-2.05, 2.05), ylim=(-4.6, 6.6)); b.legend(loc="upper left")
    x = np.linspace(0, 5.2e4, 105); poly, rbf, z = [0.0], [0.0], None
    for P in x[1:]:
        z = m.static(P, z); poly.append(float(m.w @ z) / H); rbf.append(float(m.w @ m.rbf.reconstruct_q_nl(P * m.f / m.lam, m.lam)) / H)
    pk = abs(m.V[p.w]).max(axis=0); edge = float(np.min(c.REACH * H / (abs(m.f) / m.lam * pk))); print("training box left at", edge, "Pa; linear", (m.f / m.lam * pk / H * edge).round(2)); print("rbf end", rbf[-1], "poly", poly[-1], "full", d["full"][-1]); b = ax[1]; b.axvspan(0, edge / 1e3, color="0.9", lw=0, label="loads inside the training"); b.plot(x / 1e3, rbf, color=GOLD, lw=2.4, label="interpolation"); b.plot(x / 1e3, poly, color=BLUE, lw=2.4, label="polynomial"); b.plot(d["x"] / 1e3, d["full"], "o", color=RED, ms=7, label="the program"); b.set(xlabel="uniform pressure (kPa)", ylabel="deflection of the centre / thickness", title="Beyond the training", xlim=(0, 52), ylim=(0, 14)); b.legend(loc="upper left"); save(fig, "ch12_learn.pdf")


def cone():
    """Each spring gives (a^2, a^4) to the coefficients of q and q^3; the full sum as a sum of two weighted arrows."""
    T = np.array([[1, 1], [4, 16], [9, 81]], float); S = T.sum(axis=0); cols = (pal.UPPER, "#e0a100", "#d8487a"); fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.3), layout="constrained"); a = ax[0]; far = 40; a.fill([0, far, far], [0, far, 9 * far], color=pal.PLATE, alpha=0.18, lw=0); a.plot([0, far], [0, far], ":", color=cols[0], lw=1.4); a.plot([0, far], [0, 4 * far], ":", color=cols[1], lw=1.4); a.plot([0, far], [0, 9 * far], ":", color=cols[2], lw=1.4)
    for v, col in zip(T, cols):
        arr(a, (0, 0), v, col, 3.2, 16)
    arr(a, (0, 0), S, pal.INK, 3.2, 18); [a.text(x, y, t, color=col, ha=h, va="center") for x, y, t, col, h in ((1.6, -5.5, "spring 1", cols[0], "left"), (5.0, 14, "spring 2", cols[1], "left"), (7.4, 84, "spring 3", cols[2], "right"), (14.6, 99, "all three", pal.INK, "left"), (15.2, 42, "positive\nweights", "#1d7f69", "center"))]; a.set(xlim=(-0.6, 19.5), ylim=(-11, 118), xlabel="part of the force that grows with $q$", ylabel="part that grows with $q^3$", title="The springs as arrows"); a.grid(False); a = ax[1]
    for i, j, wi, wj, ls in ((0, 2, 3.5, 7 / 6, "-"), (1, 2, 1.4, 14 / 15, "-"), (1, 0, 7.0, -14.0, "--")):
        p = wi * T[i]; assert np.allclose(p + wj * T[j], S); arr(a, (0, 0), p, cols[i], 2.8, 15, ls=ls); arr(a, p, S, cols[j], 2.8, 15, ls=ls)
    a.plot(*S, "o", ms=10, color=pal.INK, zorder=6); [a.text(x, y, t, color=col, ha=h, va="center") for x, y, t, col, h in ((4.4, 1.5, "$\\frac{7}{2}\\times$ spring 1", cols[0], "left"), (7.6, 52, "$\\frac{7}{6}\\times$ spring 3", cols[2], "right"), (7.0, 20, "$\\frac{7}{5}\\times$ spring 2", cols[1], "left"), (10.9, 57, "$\\frac{14}{15}\\times$ spring 3", cols[2], "left"), (21.5, 76, "$7\\times$ spring 2", cols[1], "left"), (21.5, 115, "$-14\\times$ spring 1", cols[0], "center"), (12.7, 101, "all three", pal.INK, "right"))]; a.set(xlim=(-0.8, 31), ylim=(-11, 126), xlabel="part of the force that grows with $q$", title="Three ways to the same sum"); a.grid(False); save(fig, "ch13_cone.pdf")


def gap():
    """Gap along the surface under the roller for hat functions 8 mm and 4 mm apart: zero on the average, negative at single nodes."""
    import ch13b_assets as c
    s = c.pad(); P = s["P"]; q = c.TEST[1]; fig, ax = plt.subplots(2, 2, figsize=(9.8, 4.7), layout="constrained", height_ratios=[1, 2.1], sharex=True); full = P.solve(*q); print("full gap", (P.B @ full[0] - P.c(*q)).min())
    for j, k in enumerate((16, 31)):
        W = c.hats(P.x, k); r = c.ContactROM(P.K, P.B, np.linalg.qr(P.static_modes(W))[0], W).solve(P.f, P.c(*q)); g = np.asarray(r.gap); on = np.flatnonzero(r.lam_r > 1e-9 * r.lam_r.max()); print(k, "hats: averages", (W[:, on].T @ g).round(10), "deepest", -g.min(), "active", on, "largest gap below them", g[(W[:, on] > 0).any(axis=1)].max()); a = ax[0, j]; [a.fill_between(P.x, 0, W[:, i], color=pal.UPPER, alpha=0.35, lw=0) for i in on]; [a.plot(P.x, W[:, i], color=pal.UPPER, lw=1.8) for i in on]; a.set(title="Hats %d mm apart" % round(c.L / (k - 1)), ylim=(0, 1.15), yticks=[0, 1]); a.grid(False); b = ax[1, j]; x = np.linspace(0, c.L, 4801); y = np.interp(x, P.x, g); b.fill_between(x, 0, np.minimum(y, 0), color=pal.RED, alpha=0.4, lw=0, label="inside the roller"); b.fill_between(x, 0, np.maximum(y, 0), color=pal.PLATE, alpha=0.4, lw=0, label="apart"); b.plot(P.x, g, "o-", color=pal.INK, ms=4.5, lw=1.2); b.axhline(0, color=pal.INK, lw=1.2); b.set(xlabel="position on the pad (mm)", xlim=(q[0] - 14, q[0] + 14), ylim=(-0.75, 1.15))
    ax[0, 0].set_ylabel("force\nvector"); ax[1, 0].set_ylabel("gap (mm)"); ax[1, 1].legend(loc="upper center"); save(fig, "ch13b_gap.pdf")


def shapes():
    """Vectors for the contact forces along the pad: singular vectors, trained non-negative vectors, hat functions."""
    import ch13b_assets as c
    s = c.pad(); P, La = s["P"], s["La"]; V, W, H = c.svd_dual_basis(La, 30), c.nonneg_dual_basis(La, 30).U, c.hats(P.x, 31); used = La.max(axis=1) > 0; edge = P.x[used][[0, -1]]; print("training forces from", edge, "largest trained vector outside", W[~used].max(), W.max()); fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.5), layout="constrained"); a = ax[0]
    for k, col in zip(range(3), (BLUE, RED, GOLD)):
        v = V[:, k] * np.sign(V[np.argmax(abs(V[:, k])), k]); a.plot(P.x, v / abs(v).max(), color=col, lw=2)
    a.fill_between([0, c.L], -1.15, 0, color=pal.PINK, alpha=0.25, lw=0); a.text(4, -1.04, "pulling", va="bottom"); a.set(title="Signed: three of 30", ylabel="force / largest"); a = ax[1]; at = np.argmax(W, axis=0); order = np.argsort(at); pick = order[np.linspace(0, 29, 6).round().astype(int)]
    for k, col in zip(pick, (BLUE, RED, GOLD, pal.PLATE, "#6a51a3", GREY)):
        a.plot(P.x, W[:, k] / W[:, k].max(), color=col, lw=2)
    [a.axvspan(*v, color="0.88", lw=0) for v in ((0, edge[0]), (edge[1], c.L))]; [a.text(v, 1.22, "no\nforce", ha="center", va="center") for v in (edge[0] / 2, (edge[1] + c.L) / 2)]; a.set(title="Non-negative: six of 30"); a = ax[2]; [a.plot(P.x, H[:, k], color=BLUE, lw=1.7) for k in range(31)]; a.set(title="Hat functions, all 31")
    for a in ax:
        a.axhline(0, color=pal.INK, lw=0.8); a.set(xlabel="position on the pad (mm)", xlim=(0, c.L), ylim=(-1.15, 1.45), xticks=[0, 40, 80, 120]); a.grid(False)
    save(fig, "ch13b_shapes.pdf")


def beyond():
    """Peeled string: modes from cracks up to one half, the best description of a longer crack, and its error against the crack length."""
    n, m, a1 = 2000, 400, 0.5; x = (np.arange(n) + 0.5) / n; A = a1 * (np.arange(m) + 0.5) / m; u = lambda a: np.clip(a - x, 0, None); U = np.linalg.svd(np.array([u(a) for a in A]).T, full_matrices=False)[0]; print("largest mode value beyond", abs(U[x > a1, :60]).max()); fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.7), layout="constrained")
    for k, col in zip(range(3), (BLUE, RED, GOLD)):
        ax[0].plot(x, U[:, k] / U[0, k], color=col, lw=2, label="mode %d" % (k + 1))
    y = u(0.9); best = lambda y, r: U[:, :r] @ (U[:, :r].T @ y); z = best(y, 60); b = ax[1]; b.fill_between(x, z, y, where=x > a1, color=pal.RED, alpha=0.25, lw=0); b.plot(x, y, color="k", lw=5, alpha=0.28, label="crack to 0.9"); b.plot(x, best(y, 3), "--", color=GOLD, lw=1.8, label="best with 3 modes"); b.plot(x, z, color=BLUE, lw=1.8, label="best with 60 modes"); b.text(0.71, 0.05, "lost", ha="right", va="bottom"); print("error at 0.9 with 60:", np.linalg.norm(y - z) / np.linalg.norm(y), "limit", (1 - a1 / 0.9) ** 1.5)
    for q, t, lim in ((ax[0], "Modes from cracks up to 0.5", (-0.9, 1.9)), (b, "A longer crack", (-0.12, 1.55))):
        q.axvspan(a1, 1, color="0.92", lw=0, zorder=0); q.axhline(0, color="0.5", lw=0.8); q.set(title=t, xlabel="$x$", xlim=(0, 1), ylim=lim); q.legend(loc="upper right")
    ax[0].text(0.75, 0.14, "no mode\nopens here", ha="center", va="bottom"); b.set_ylabel("opening / slope"); b = ax[2]; L = np.linspace(0.1, 1, 91); b.axvspan(a1, 1, color="0.92", lw=0, zorder=0)
    for r, col, ls in ((3, GOLD, "--"), (10, RED, "-"), (60, BLUE, "-")):
        b.semilogy(L, [100 * np.linalg.norm(u(a) - best(u(a), r)) / np.linalg.norm(u(a)) for a in L], ls, color=col, lw=2, label="%d modes" % r)
    b.set(title="Error (%)", xlabel="crack length", xlim=(0.1, 1), ylim=(1e-3, 3e4)); b.legend(loc="upper left"); save(fig, "ch21_beyond.pdf")


if __name__ == "__main__":
    for name in sys.argv[1:] or ("krylov", "force", "pylon", "learn", "cone", "gap", "shapes", "beyond"):
        globals()[name](); print(name, "done", flush=True)
