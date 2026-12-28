# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch06_aircraft.py -- the opening figure of the chapter on computing time: a light aircraft on its leaf springs, the computed leaf, and the
time of its analysis.

    PYTHONPATH=fea_engine/src python packages_book/book_v4/scripts/ch06_aircraft.py

The leaf is the solution of ch06_leaf.py in its true shape; it is computed once and kept in cache/ch06_shape.json.  The aircraft around it is
a drawing to scale and not part of the model.  Writes figures/ch06_opening.pdf and figures/ch06_opening_dark.pdf (for the dark pages).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import print_text  # noqa: F401  (no text below 7.5 pt in print)
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.patches import Circle, ConnectionPatch, Ellipse, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as P

BOOK = Path(__file__).resolve().parents[1]
FIG, CACHE = BOOK / "figures", BOOK / "cache"
TYRE, WIDE, ROOT = 0.22, 0.15, 0.42                            # radius and width of a tyre, distance of the clamp from the middle, m

THEME = {
    "light": dict(bg="#ffffff", ink="#1f2937", soft="#5b6675", grid="#e3e7ec", sky=("#9cc7e8", "#eef6fc"), hill="#a9c39c", grass=("#8fb573", "#6d9455"), road=("#7c8086", "#5f636a"), ghost="#8d96a3",
                  load="#0f8a45", frame="#d81b9a", bars=("#2b7a8f", "#d3475b", "#7b7f86"), inset=("#dfe9f1", "#f8fbfd")),
    "dark": dict(bg="#141414", ink="#e8eaed", soft="#a4adb8", grid="#2c3136", sky=("#1b2c3d", "#3d5266"), hill="#2c4034", grass=("#3b5535", "#2a3d27"), road=("#4a4e54", "#34373c"), ghost="#9aa4b1",
                 load="#3ddc84", frame="#ff5fc0", bars=("#3f9db5", "#ef6478", "#8d939b"), inset=("#1a232c", "#222d38")),
}


def shape():
    """Nodes, elements, displacements (m) and the von Mises stress in the centre of each element (MPa)."""
    f = CACHE / "ch06_shape.json"
    if not f.exists():
        sys.path.insert(0, str(BOOK / "scripts"))
        import ch06_leaf as cl
        r, u, s = cl.analyse((30, 4, 2), True, True); X, T, el = s.mesh.nodes, s.mesh.elements, s._blocks[0][1]; vm = []
        for e in T:
            dN = el.shape_and_derivs((0.0, 0.0, 0.0))[1]; g = np.linalg.solve(dN @ X[e], dN); F = np.eye(3) + (g @ u[e]).T; G = 0.5 * (F.T @ F - np.eye(3))
            v = cl.STEEL @ np.r_[np.diag(G), 2 * G[0, 1], 2 * G[1, 2], 2 * G[2, 0]]; S = np.array([[v[0], v[3], v[5]], [v[3], v[1], v[4]], [v[5], v[4], v[2]]])
            t = F @ S @ F.T / np.linalg.det(F); d = t - np.eye(3) * np.trace(t) / 3; vm.append(float(np.sqrt(1.5 * (d * d).sum())))
        f.write_text(json.dumps(dict(X=np.round(X, 5).tolist(), u=np.round(u, 5).tolist(), T=T[:, :8].tolist(), vm=np.round(vm, 3).tolist(), tip=r["tip"])))
    q = json.loads(f.read_text()); return np.array(q["X"]) / 1e3, np.array(q["T"]), np.array(q["u"]) / 1e3, np.array(q["vm"]), np.array(q["tip"]) / 1e3


def mix(a, b, t):
    return tuple((1 - t) * np.array(to_rgb(a)) + t * np.array(to_rgb(b)))


def ramp(a, cols, box, z, clip=None, across=False):
    """Change of colour from top to bottom (or left to right) inside a box, cut to a patch."""
    v = np.linspace(0, 1, 256); im = a.imshow(v[None, :] if across else v[:, None], cmap=LinearSegmentedColormap.from_list("r", cols), extent=(box[0], box[1], box[2], box[3]), aspect="auto", origin="upper", zorder=z, interpolation="bicubic")
    if clip is not None:
        clip.set_transform(a.transData); im.set_clip_path(clip)
    return im


def solid(a, pts, cols, z, ec="#1b2430", lw=0.9, smooth=False, across=False):
    """Filled outline with a change of colour; with `smooth` the points are the corners of a rounded shape."""
    pts = np.array(pts, float)
    if smooth:
        m = (pts + np.roll(pts, -1, 0)) / 2; v, c = [m[-1]], [P.MOVETO]
        for p, q in zip(pts, m):
            v += [p, q]; c += [P.CURVE3, P.CURVE3]
        path = P(v, c)
    else:
        path = P(np.vstack([pts, pts[:1]]), [P.MOVETO] + [P.LINETO] * (len(pts) - 1) + [P.CLOSEPOLY])
    e = path.get_extents(); ramp(a, cols, (e.x0, e.x1, e.y0, e.y1), z, PathPatch(path), across); a.add_patch(PathPatch(path, fc="none", ec=ec, lw=lw, joinstyle="round", zorder=z + 0.01))


def tyre(a, x, y, r, w, z, lw=0.9):
    """Tyre seen along the direction of travel, with grooves."""
    a.add_patch(FancyBboxPatch((x - w / 2 + 0.045, y - r + 0.045), w - 0.09, 2 * r - 0.09, boxstyle="round,pad=0.045,rounding_size=0.07", fc="none", ec="none", zorder=z))
    pts = [(x - w / 2, y - r), (x + w / 2, y - r), (x + w / 2, y + r), (x - w / 2, y + r)]; k = 0.42 * w
    v = [(x - w / 2 + k, y - r), (x + w / 2 - k, y - r), (x + w / 2, y - r), (x + w / 2, y - r + 1.6 * k), (x + w / 2, y + r - 1.6 * k), (x + w / 2, y + r), (x + w / 2 - k, y + r), (x - w / 2 + k, y + r), (x - w / 2, y + r), (x - w / 2, y + r - 1.6 * k), (x - w / 2, y - r + 1.6 * k), (x - w / 2, y - r), (x - w / 2 + k, y - r)]
    path = P(v, [P.MOVETO, P.LINETO, P.CURVE3, P.CURVE3, P.LINETO, P.CURVE3, P.CURVE3, P.LINETO, P.CURVE3, P.CURVE3, P.LINETO, P.CURVE3, P.CURVE3])
    ramp(a, ("#101214", "#3a3e43", "#4b5056", "#2a2d31", "#0c0d0f"), (x - w / 2, x + w / 2, y - r, y + r), z, PathPatch(path), True); a.add_patch(PathPatch(path, fc="none", ec="#050607", lw=lw, zorder=z + 0.02))
    for q in (-0.22, 0.0, 0.22):
        a.plot([x + q * w] * 2, [y - r + 0.012, y + r - 0.012], color="#08090a", lw=1.1 * lw, zorder=z + 0.01)


def band(x, y, w):
    """Outline of a strip of width w around a line."""
    t = np.gradient(np.c_[x, y], axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; n = np.c_[-t[:, 1], t[:, 0]] * w / 2; p = np.c_[x, y]; return np.vstack([p + n, (p - n)[::-1]])


def aircraft(a, c, mid, ground):
    """High-wing aircraft from the front.  mid: middle line of the loaded leaf."""
    x0, x1, y0, y1 = -1.95, 1.95, -0.66, 1.66
    ramp(a, c["sky"], (x0, x1, ground + 0.16, y1), 0)
    h = np.linspace(x0, x1, 300); a.fill_between(h, ground + 0.15, ground + 0.27 + 0.05 * np.sin(2.1 * h + 0.6) + 0.025 * np.sin(5.3 * h), color=c["hill"], lw=0, zorder=0.5)
    ramp(a, c["grass"], (x0, x1, ground + 0.06, ground + 0.17), 0.6); ramp(a, c["road"], (x0, x1, y0, ground + 0.07), 0.7)
    a.add_patch(Ellipse((0, ground - 0.02), 3.0, 0.11, fc="#000000", alpha=0.28, lw=0, zorder=0.8))
    white = ("#ffffff", "#f3f5f7", "#c3cbd4"); blue = ("#3f86c4", "#1f5d99", "#16446f")
    for s in (-1, 1):                                          # wing with its strut
        solid(a, [(-s * 0.02, 1.30), (s * 2.3, 1.365), (s * 2.3, 1.475), (-s * 0.02, 1.47)], ("#ffffff", "#e8ecf0", "#8f9aa6"), 2)
        a.plot([s * 1.18, s * 1.18], [1.335, 1.47], color="#7d8894", lw=0.6, zorder=2.1); a.plot([0, s * 2.3], [1.435, 1.446], color="#ffffff", lw=1.5, zorder=2.1)
        solid(a, band(np.array([s * 0.5, s * 2.05]), np.array([0.20, 1.35]), 0.036), ("#ffffff", "#b3bcc6"), 2.2, lw=0.7)
        x, z = s * (ROOT + mid[:, 0]), mid[:, 1]                # the leaf in its computed shape, thickness as drawn 1.6 times
        solid(a, band(x, z, 0.026), ("#dfe5eb", "#77828e"), 2.6, lw=0.7)
        ax = x[-1] + s * 0.03; a.plot([x[-1], ax + s * 0.05], [z[-1]] * 2, color="#2a3037", lw=3.2, solid_capstyle="round", zorder=2.5); tyre(a, ax + s * WIDE / 2, z[-1], TYRE, WIDE, 2.7, 0.7)
    a.plot([0, 0], [1.405, 1.462], color="#f4f6f8", lw=5, solid_capstyle="butt", zorder=2.3)
    # cabin and windscreen, seats behind it
    solid(a, [(-0.56, 0.02), (0.56, 0.02), (0.60, 0.35), (0.585, 0.85), (0.53, 1.40), (-0.53, 1.40), (-0.585, 0.85), (-0.60, 0.35)], white, 3, smooth=False)
    glass = [(-0.50, 0.89), (0.50, 0.89), (0.445, 1.30), (-0.445, 1.30)]; solid(a, glass, ("#31475c", "#6f93b0", "#a9c6da"), 3.2, lw=1.1)
    for s in (-1, 1):
        a.add_patch(FancyBboxPatch((s * 0.235 - 0.10, 0.90), 0.20, 0.17, boxstyle="round,pad=0.0,rounding_size=0.05", fc="#33291f", ec="#1b1510", lw=0.5, alpha=0.85, zorder=3.3)); a.add_patch(FancyBboxPatch((s * 0.235 - 0.055, 1.085), 0.11, 0.085, boxstyle="round,pad=0.0,rounding_size=0.03", fc="#33291f", ec="#1b1510", lw=0.5, alpha=0.85, zorder=3.3))
    a.plot([0, 0], [0.89, 1.30], color="#dfe5ea", lw=2.2, zorder=3.4); a.add_patch(Polygon([(-0.40, 0.92), (-0.25, 0.92), (-0.12, 1.28), (-0.26, 1.28)], fc="w", alpha=0.18, lw=0, zorder=3.5)); a.add_patch(Polygon([(0.12, 0.92), (0.18, 0.92), (0.31, 1.28), (0.25, 1.28)], fc="w", alpha=0.18, lw=0, zorder=3.5))
    # nose wheel, engine cover, propeller
    solid(a, [(-0.028, ground + 0.36), (0.028, ground + 0.36), (0.028, 0.15), (-0.028, 0.15)], ("#eef1f4", "#7f8a95"), 3.6, across=True, lw=0.7); [a.plot([s * 0.075, s * 0.075, 0], [ground + 0.17, ground + 0.36, ground + 0.40], color="#aeb7c1", lw=2.8, solid_joinstyle="round", zorder=3.7) for s in (-1, 1)]; tyre(a, 0, ground + 0.17, 0.17, 0.115, 3.65, 0.7)
    solid(a, [(-0.50, 0.03), (0.50, 0.03), (0.56, 0.42), (0.50, 0.93), (0.22, 0.99), (-0.22, 0.99), (-0.50, 0.93), (-0.56, 0.42)], white, 4, smooth=True)
    solid(a, [(-0.515, 0.36), (0.515, 0.36), (0.522, 0.46), (-0.522, 0.46)], blue, 4.1, lw=0.4)
    for s in (-1, 1):
        solid(a, [(s * 0.14, 0.545), (s * 0.41, 0.545), (s * 0.43, 0.66), (s * 0.36, 0.76), (s * 0.15, 0.76)], ("#07090b", "#2b3138"), 4.2, smooth=True, lw=1.3, ec="#8a95a1")
    solid(a, [(-0.11, 0.14), (0.11, 0.14), (0.12, 0.27), (-0.12, 0.27)], ("#07090b", "#2b3138"), 4.2, smooth=True, lw=1.0, ec="#8a95a1"); a.add_patch(Circle((0.33, 0.235), 0.042, fc="#fff6d2", ec="#5b6570", lw=1, zorder=4.3))
    hub = np.array([0, 0.65]); t = np.linspace(0, 1, 40); w = 0.052 + 0.042 * np.sin(np.pi * np.clip(t * 1.05, 0, 1)) ** 0.8 - 0.035 * t ** 6
    for g in (np.radians(24), np.radians(204)):
        d, n = np.array([np.cos(g), np.sin(g)]), np.array([-np.sin(g), np.cos(g)]); r = 0.05 + 0.89 * t; blade = np.vstack([hub + np.outer(r, d) + np.outer(w / 1.4, n), (hub + np.outer(r, d) - np.outer(w / 1.4, n))[::-1]])
        solid(a, blade, ("#4a5058", "#15181b"), 4.6, lw=0.7); q = t > 0.9; tip = np.vstack([(hub + np.outer(r, d) + np.outer(w / 1.4, n))[q], (hub + np.outer(r, d) - np.outer(w / 1.4, n))[q][::-1]]); a.add_patch(Polygon(tip, fc="#f2c230", ec="none", zorder=4.7))
    for k in range(26):
        f = k / 25; a.add_patch(Circle(hub + np.array([-0.035, 0.04]) * f, 0.125 * (1 - f) + 0.004, fc=mix("#1f4f7d", "#eaf3fb", f ** 1.3), ec="#12283b" if k == 0 else "none", lw=0.8, zorder=4.8))
    a.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal"); a.axis("off")


def gear(a, c, X, T, u, vm, tip, ground):
    """The computed leaf, seen a little from above, between the clamp and the wheel."""
    x0, x1, y0, y1 = -0.27, 1.16, -0.66, 0.24; see = lambda q: np.c_[q[:, 0], q[:, 2] - 0.42 * q[:, 1]]; ramp(a, c["inset"], (x0, x1, ground, y1), 0); ramp(a, c["road"], (x0, x1, y0, ground), 0.5)
    solid(a, [(x0, -0.075), (-0.10, -0.075), (0.115, -0.05), (0.16, 0.05), (0.185, y1), (x0, y1)], ("#ffffff", "#dce2e8"), 1, ec="#7c8793", lw=1.0)
    for y in (0.10, 0.17):
        a.plot([x0, 0.17], [y, y], color="#aab4bf", lw=0.7, zorder=1.1)
    a.scatter(np.full(8, 0.145) + np.linspace(-0.0, 0.028, 8), np.linspace(0.02, 0.225, 8), s=5, c="#8a95a1", lw=0, zorder=1.2)
    top = [4, 5, 6, 7]; front = [3, 2, 6, 7]; Y = X + u; zf = X[:, 1].max()
    low = np.isclose(X[T[:, 2], 1], zf); mid = np.hypot(X[:, 0], X[:, 2] + 0.9 / np.radians(50)); out = mid.max(); up = np.isclose(mid[T[:, 4]], out, atol=1e-6)
    for q, face, al in ((X, c["ghost"], 0.45),):
        s = see(q); a.add_collection(PolyCollection(s[np.vstack([T[up][:, top], T[low][:, front]])], facecolors=face, edgecolors=face, linewidths=0.3, alpha=al, zorder=2))
    s = see(Y); cm = plt.get_cmap("turbo"); no = Normalize(0, 800); col = cm(no(np.r_[vm[up], vm[low]])); col[up.sum():, :3] *= 0.86
    a.add_collection(PolyCollection(s[np.vstack([T[up][:, top], T[low][:, front]])], facecolors=col, edgecolors=col, linewidths=0.4, zorder=4))
    end = np.flatnonzero(X[:, 0] > X[:, 0].max() - 0.02)
    # clamp with bolts
    solid(a, [(-0.17, -0.062), (0.0, -0.062), (0.0, -0.032), (-0.17, -0.032)], ("#aab3bd", "#5d6772"), 4.4); solid(a, [(-0.17, -0.032), (0.0, -0.032), (0.0, 0.036), (-0.17, 0.036)], ("#d5dbe1", "#8c96a1"), 4.4)
    for x in (-0.13, -0.045):
        solid(a, [(x - 0.017, 0.036), (x + 0.017, 0.036), (x + 0.017, 0.056), (x - 0.017, 0.056)], ("#8a939d", "#3c444d", "#8a939d"), 4.5, lw=0.6, across=True); solid(a, [(x - 0.014, -0.08), (x + 0.014, -0.08), (x + 0.014, -0.062), (x - 0.014, -0.062)], ("#8a939d", "#3c444d", "#8a939d"), 4.5, lw=0.6, across=True)
    # axle, brake disc and wheel
    e = np.array([Y[end, 0].max(), Y[end, 2].mean()]); solid(a, [(e[0] - 0.035, e[1] - 0.032), (e[0] + 0.02, e[1] - 0.032), (e[0] + 0.02, e[1] + 0.032), (e[0] - 0.035, e[1] + 0.032)], ("#c7ced6", "#5d6772"), 5, lw=0.8)
    solid(a, [(e[0] + 0.02, e[1] - 0.085), (e[0] + 0.034, e[1] - 0.085), (e[0] + 0.034, e[1] + 0.085), (e[0] + 0.02, e[1] + 0.085)], ("#e2e7ec", "#8b95a0"), 4.9, lw=0.7); wx = e[0] + 0.045 + WIDE / 2; tyre(a, wx, e[1], TYRE, WIDE, 5.1)
    a.annotate("", (wx, ground), (wx, ground - 0.165), zorder=8, arrowprops=dict(arrowstyle="-|>,head_width=0.42,head_length=0.7", color=c["load"], lw=3.6, shrinkA=0, shrinkB=0)); a.text(wx - 0.045, ground - 0.1, "6 kN", color="#ffffff", fontsize=12, ha="right", va="center", zorder=8)
    a.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal", xticks=[], yticks=[])
    for sp in a.spines.values():
        sp.set_color(c["frame"]); sp.set_linewidth(1.6)
    g = np.array([X[end, 0].mean(), X[end, 2].mean()]); lab = dict(fontsize=11, color=c["ink"], zorder=9)
    a.annotate("without load", g + [-0.10, 0.075], (0.33, -0.36), ha="center", va="center", arrowprops=dict(arrowstyle="-", color=c["soft"], lw=0.9), **lab)
    a.text(0.60, 0.185, "end moves up by %.0f mm" % (1e3 * tip[2]), ha="center", va="center", **lab); a.text(-0.085, 0.145, "clamp", ha="center", va="center", fontsize=11, color="#1f2937", zorder=9)
    return (x0, x1, y0, y1), cm, no


def draw(name, file):
    c = THEME[name]; X, T, u, vm, tip = shape(); Y = X + u; o = json.loads((CACHE / "ch06_leaf.json").read_text())
    mids = np.array([[Y[i, 0].mean(), Y[i, 2].mean()] for i in (np.isclose(np.arctan2(X[:, 0], X[:, 2] + 0.9 / np.radians(50)), v, atol=1e-5) for v in np.linspace(0, np.radians(50), 31))]); ground = mids[-1, 1] - TYRE
    fig = plt.figure(figsize=(9.8, 5.75), facecolor=c["bg"]); W, H = 9.8, 5.75
    a = fig.add_axes([0.01, 2.62 / H, 5.2 / W, 5.2 * 2.32 / 3.9 / H]); b = fig.add_axes([5.52 / W, 3.02 / H, 4.2 / W, 4.2 * 0.90 / 1.43 / H]); aircraft(a, c, mids, ground); (x0, x1, y0, y1), cm, no = gear(b, c, X, T, u, vm, tip, ground)
    a.add_patch(Rectangle((ROOT + x0 + 0.02, y0 + 0.02), x1 - x0 - 0.02, y1 - y0, fc="none", ec=c["frame"], lw=1.6, zorder=9))
    for p, q in (((ROOT + x1, y1 + 0.02), (x0, y1)), ((ROOT + x1, y0 + 0.02), (x0, y0))):
        fig.add_artist(ConnectionPatch(p, q, "data", "data", axesA=a, axesB=b, color=c["frame"], lw=1.0, ls=(0, (4, 3)), zorder=10))
    k = fig.add_axes([6.3 / W, 2.82 / H, 2.64 / W, 0.09 / H]); cb = fig.colorbar(matplotlib.cm.ScalarMappable(no, cm), cax=k, orientation="horizontal"); cb.set_label("stress (MPa)", color=c["ink"], labelpad=2); cb.outline.set_edgecolor(c["soft"]); k.tick_params(colors=c["soft"], length=2.5, labelsize=10)
    d = fig.add_axes([1.75 / W, 0.55 / H, 7.75 / W, 1.42 / H]); left = np.zeros(3); R = [o[q] for q in ("loop", "batched", "sparse")]
    for key, t, col in ((("tangent", "force"), "assembly", c["bars"][0]), (("solve",), "equations", c["bars"][1]), (None, "rest", c["bars"][2])):
        v = np.array([sum(q[j] for j in key) if key else q["total"] - q["tangent"] - q["force"] - q["solve"] for q in R]); d.barh(range(3), v, 0.66, left=left, color=col, edgecolor=c["bg"], lw=0.8, label=t); left += v
    for i, l in enumerate(left):
        d.text(l + 1.2, i, "%.0f s" % l if l > 10 else "%.1f s" % l, va="center", fontsize=11.5, color=c["ink"])
    d.set_yticks(range(3), ("loop, full matrix", "batched, full matrix", "batched, sparse")); d.invert_yaxis(); d.set(xlabel="time of one analysis (s)", xlim=(0, 118)); d.grid(axis="x", color=c["grid"], lw=0.7); d.set_axisbelow(True); d.set_facecolor(c["bg"]); d.tick_params(colors=c["soft"], length=3); [t.set_color(c["ink"]) for t in d.get_yticklabels()]; d.xaxis.label.set_color(c["ink"]); d.legend(loc="lower right", frameon=False, labelcolor=c["ink"], ncols=3, bbox_to_anchor=(1.0, -0.02))
    for side, s in d.spines.items():
        s.set_visible(side in ("left", "bottom")); s.set_color(c["soft"])
    fig.savefig(file, facecolor=c["bg"], dpi=300, bbox_inches="tight", pad_inches=0.06); plt.close(fig); print(name, "tip", tip, "ground", ground, "stress", vm.max())


def main(folder=FIG, kind="pdf"):
    with plt.rc_context({"font.family": ["Arial", "DejaVu Sans"], "font.size": 11, "pdf.fonttype": 42, "axes.grid": False}):
        draw("light", Path(folder) / ("ch06_opening." + kind)); draw("dark", Path(folder) / ("ch06_opening_dark." + kind))


if __name__ == "__main__":
    main(*sys.argv[1:])
