# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
curved_cracks.py -- phase-field cracks that only exist in 3-D.

  python curved_cracks.py [seconds]      writes curved_cracks.png   (~5 h on 4 cores; can be stopped and started again)

1. Penny-shaped crack of radius a in a large block, pulled across its plane.  Sneddon: K_I = 2 s sqrt(a / pi), so it grows at
   s_c = sqrt(pi E Gc / (4 (1 - nu^2) a)).  One eighth of the block; the input Gc is corrected for the element size beforehand (see
   straight_cracks.py).  On a mesh of bricks the circle has steps, so its radius is measured: the crack adds the elastic energy
   8 (1 - nu^2) s^2 a^3 / (3 E) at the stress s.
2. Notch under tension and out-of-plane shear.  A crack turns until it is pulled straight open.  Here the stretch of the surroundings gives
   that plane exactly: beta = 30 and 20 degrees from the plane of the notch, which is also a plane of the mesh.
   The inner nodes are shifted at random: flat planes of a regular mesh hold back a crack that wants to turn.  For beta = 20, ell = 0.15
   (cube 1.2 wide) the crack turned by 0.9 / 5.8 / 7.6 degrees with 2 / 3 / 4 regular elements per ell, by 7 / 10 with 2 / 3 shifted ones.

References (methods in this module are adopted from)
----------------------------------------------------
- Sneddon (1946) Proc. R. Soc. A 187:229 (penny-shaped crack).
- Pons & Karma (2010) Nature 464:85 (phase field for cracks under tension and out-of-plane shear).
- Tanne, Li, Bourdin, Marigo & Maurini (2018) J. Mech. Phys. Solids 110:80 (when a phase field gives toughness, when strength).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from fea_engine import PhaseFieldFE3D
from fea_engine.mesh import Mesh, extrude_mesh, rectangle_mesh_from_partitions
from straight_cracks import CACHE, drive

E, NU, GC = 1.0, 0.2, 1.0


def spaced(fine, to, size, growth=1.35, largest=0.8):
    """Coordinates with elements of ``size`` up to ``fine``, then growing up to ``to``."""
    x, s = list(np.linspace(0, fine, int(round(fine / size)) + 1)), size
    while x[-1] < to:
        s = min(s * growth, largest)
        x.append(x[-1] + s)
    x = np.array(x)
    far = x > fine + 1e-9
    x[far] = fine + (x[far] - fine) * (to - fine) / (x[-1] - fine)
    return x


def block(xs, ys, zs):
    f = rectangle_mesh_from_partitions(xs, ys)
    m = extrude_mesh(Mesh(f.nodes, f.elements, 2), 1.0, len(zs) - 1)
    m.nodes[:, 2] = np.asarray(zs)[np.round(m.nodes[:, 2] * (len(zs) - 1)).astype(int)]
    return m


def penny(ell, a=1.0, size=5.0, hz=1 / 3, hr=1 / 2):
    """One eighth of a cube of half width ``size``.  Record: mean stress on the top, crack energy."""
    def build():
        m = block(spaced(a + 4 * ell, size, hr * ell), spaced(a + 4 * ell, size, hr * ell), spaced(3 * ell, size, hz * ell))
        x = m.nodes
        p = PhaseFieldFE3D(x, m.elements, E, NU, Gc=GC / (1 + 0.75 * hz), ell=ell, model="AT1", irreversibility="bound")
        floor, r, top = x[:, 2] < 1e-9, np.hypot(x[:, 0], x[:, 1]), np.flatnonzero(x[:, 2] > size - 1e-9)
        p.initialize_crack(floor & (r < a + 1e-9))
        held = np.unique(np.r_[3 * np.flatnonzero(x[:, 0] < 1e-9), 3 * np.flatnonzero(x[:, 1] < 1e-9) + 1, 3 * np.flatnonzero(floor & (r > a + 1e-9)) + 2, 3 * top + 2])
        return p, held, lambda v: np.where(np.isin(held, 3 * top + 2), v, 0.0), \
            lambda i: [float(i["reaction"][3 * top + 2].sum()) / size ** 2, 8 * i["fracture"], 8 * i["elastic"]]
    return build


def radius(ell, a=1.0, size=5.0):
    """Radius of the initial crack from its elastic energy at the smallest load of the stored run (still elastic)."""
    import json
    v, s, _, W, _ = json.loads((CACHE / ("penny_%g.json" % ell)).read_text())[0]
    extra = W - s ** 2 / (2 * E) * (2 * size) ** 3
    return (3 * E * extra / (8 * (1 - NU ** 2) * s ** 2)) ** (1 / 3)


def sneddon(a):
    return np.sqrt(np.pi * E * GC / (4 * (1 - NU ** 2) * a))


def twist(beta, ell=0.1, h=0.05, L=1.2, split="none", shift=0.3, seed=0):
    """Cube with a flat notch in the mesh plane y = 0, 0.3 deep in x.  Its four faces across y and z follow a uniform stretch in the direction
    n = (0, cos beta, sin beta): tension and out-of-plane shear at the notch.  Without the notch the material would crack across n,
    so the crack has to turn by beta about the x axis.  ``shift``: inner nodes are moved at random by up to this share of ``h`` in every
    direction, so that the mesh has no flat planes."""
    def build():
        k = int(round(L / h))
        m = block(np.linspace(0, L, k + 1), np.linspace(-L / 2, L / 2, k + 1), np.linspace(-L / 2, L / 2, k + 1))
        grid = m.nodes.copy()
        inner = (abs(grid[:, 1:]) < L / 2 - 1e-9).all(axis=1) & (grid[:, 0] > 1e-9) & (grid[:, 0] < L - 1e-9)
        m.nodes[inner] += shift * h * np.random.default_rng(seed).uniform(-1, 1, (int(inner.sum()), 3))
        x, n = m.nodes, np.array([0.0, np.cos(np.radians(beta)), np.sin(np.radians(beta))])
        p = PhaseFieldFE3D(x, m.elements, E, NU, Gc=GC, ell=ell, model="AT1", irreversibility="bound", split=split)
        p.initialize_crack((abs(grid[:, 1]) < 1e-9) & (grid[:, 0] < 0.3 + 1e-9) & (abs(grid[:, 2]) < L / 2 - 0.1))
        face = np.flatnonzero((abs(x[:, 1:]) > L / 2 - 1e-9).any(axis=1))
        held = (3 * face[:, None] + np.arange(3)).ravel()
        shape = ((x[face] @ n)[:, None] * n).ravel()
        return p, held, lambda v: v * shape, lambda i: [float(i["reaction"][held] @ shape) / L ** 3, i["fracture"], i["elastic"]]
    return build


def slopes(x, d, h=0.05):
    """Angle (degrees) of the crack about the x axis for every plane x = const (within h / 2): straight line through the middle of the
    damage band."""
    out, i, k = [], np.round(x[:, 0] / h), np.round(x[:, 2] / h)
    for v in np.unique(i):
        centre = []
        for w in np.unique(k[abs(k * h) < 0.41]):
            q = (i == v) & (k == w) & (abs(x[:, 1]) < 0.45)
            weight = np.maximum(d[q] - 0.5, 0.0)
            if weight.sum() > 0:
                centre.append((weight @ x[q, 2] / weight.sum(), weight @ x[q, 1] / weight.sum()))
        c = np.array(centre)
        out.append((v * h, -np.degrees(np.arctan(np.polyfit(c[:, 0], c[:, 1], 1)[0])) if len(c) > 5 else np.nan))
    return np.array(out)


STRAIN = np.r_[1.0, 3.0, 3.5, np.arange(3.6, 5.6, 0.04)]
broken = lambda o: o[-1][1] < 0.9 * max(q[1] for q in o)
JOBS = {"penny_%g" % ell: (penny(ell), np.r_[1.0, STRAIN[STRAIN >= start]], broken) for ell, start in ((0.15, 3.4), (0.1, 3.8), (0.07, 4.0))}
LOAD = np.r_[0.5, 0.8, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0, 2.4]
TWIST = {0.15: 0.05, 0.1: 0.05, 0.07: 1.2 / 34}                                    # ell: element size
JOBS.update({"twist_%d_%g" % (angle, ell): (twist(float(angle), ell, h), LOAD, lambda o: False) for angle in (30, 20) for ell, h in TWIST.items()})


def compute(args):
    name, until = args
    build, values, stop = JOBS[name]
    return drive(name, build, values, until, stop, runaway=100 if name[0] == "p" else None)


def main():
    until = time.time() + float(sys.argv[1]) if len(sys.argv) > 1 else np.inf
    with ProcessPoolExecutor(4) as pool:
        res = dict(zip(JOBS, pool.map(compute, [(n, until) for n in JOBS])))
    print({n: "running" if r is None else "%d steps" % len(r) for n, r in res.items()})
    if any(r is None for r in res.values()):
        return
    res = {n: np.array([q[:4] for q in r]) for n, r in res.items()}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(16, 8.6), layout="constrained")
    grid = fig.add_gridspec(2, 5, height_ratios=(1.15, 1))
    ax = [fig.add_subplot(grid[0, :2]), fig.add_subplot(grid[0, 2:])]
    ells, ratio = [], []
    for name in [n for n in JOBS if n[0] == "p"]:
        ell, o = float(name[6:]), res[name]
        a, i = radius(ell), int(np.argmax(o[:, 1]))
        next_ = o[i, 1] * o[i + 1, 0] / o[i, 0]                                       # stress at which it was found to be unstable
        ells.append(ell); ratio.append((o[i, 1] / sneddon(a), next_ / sneddon(a)))
        print("penny, ell = %.2f a: radius %.3f, grows between %.3f and %.3f, Sneddon %.3f, ratio %.3f to %.3f" % (ell, a, o[i, 1], next_, sneddon(a), *ratio[-1]))
    mid = np.mean(ratio, axis=1)
    fit = np.polyfit(ells, mid, 1)
    print("straight line through the three: %.3f at ell = 0" % fit[1])
    ax[0].errorbar(ells, mid, yerr=np.ptp(ratio, axis=1) / 2, fmt="o", color="#2a788e", capsize=4, label="3-D phase field (bar: load step)")
    ax[0].plot([0, 0.16], np.polyval(fit, [0, 0.16]), "--", color="#2a788e", lw=1)
    ax[0].axhline(1.0, color="0.6", lw=3, label="Sneddon")
    ax[0].set(title="Penny-shaped crack", xlabel="ell / radius of the crack", ylabel="critical stress / theory", xlim=(0, 0.17), ylim=(0.8, 1.05))
    ax[0].legend(fontsize=9)
    for angle, col in ((30, "#d1495b"), (20, "#2a788e")):
        ax[1].axhline(angle, color=col, lw=4, alpha=0.3, label="expected plane, %d degrees" % angle)
        for (ell, h), ls in zip(TWIST.items(), (":", "--", "-")):
            e = np.load(CACHE / ("twist_%d_%g_end.npz" % (angle, ell)))
            q = slopes(e["x"], e["d"], h)
            print("twisted crack, expected %d degrees, ell = %.2f: %.1f at the notch, %.1f at the far side" % (angle, ell, q[:3, 1].mean(), q[-3:, 1].mean()))
            ax[1].plot(q[:, 0], q[:, 1], ls, color=col, label="ell = %.2f" % ell)
    ax[1].axvline(0.3, color="0.5", lw=1, ls=":")
    ax[1].text(0.29, 31.5, "end of the notch", ha="right", color="0.4", fontsize=9)
    ax[1].set(title="Crack under tension and out-of-plane shear: it twists", xlabel="distance in the direction of growth", ylabel="angle of the crack (degrees)", ylim=(-6, 34))
    ax[1].legend(fontsize=9, loc="lower right", ncols=2)
    e = np.load(CACHE / "twist_30_0.07_end.npz")
    x, d = e["x"], e["d"]
    for j, v in enumerate((0.2, 0.4, 0.6, 0.9, 1.2)):
        b = fig.add_subplot(grid[1, j])
        q = abs(np.round(x[:, 0] * 34 / 1.2) - round(v * 34 / 1.2)) < 0.5
        im = b.tricontourf(x[q, 2], x[q, 1], np.clip(d[q], 0, 0.9999), np.linspace(0, 1, 11), cmap="magma_r")
        z = np.array([-0.6, 0.6])
        b.plot(z, -np.tan(np.radians(30)) * z, "--", color="#19a7b5")
        b.set(title="cut at x = %.1f" % v, aspect="equal", ylim=(-0.6, 0.6), xlabel="z", ylabel="y" if j == 0 else "")
    fig.colorbar(im, ax=fig.axes[-5:], label="damage", shrink=0.8)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=100)


if __name__ == "__main__":
    main()
