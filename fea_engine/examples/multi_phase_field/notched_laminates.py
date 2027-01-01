# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Notched laminates in which the matrix cracks first and unbroken fibres bridge the crack (Singh & Pal 2021, Section 5.1.5).

    python notched_laminates.py                    computes what is missing in cache/ and draws the picture
    python notched_laminates.py 0 90 [h]           one laminate, element size h in mm (default 0.005)

Units: N, mm, MPa.  A plate of 0.55 x 1.2 mm with a notch of 0.05 mm on the left is pulled upwards; the right edge is a symmetry line.  The plies stand
upright, the first is 0.1 mm wide, the others 0.05 mm, and their fibres are turned by theta and -theta (or 0 and 90) from the x axis, all in the plane.
Matrix (60 %): E = 30 GPa, nu = 0.3, Gc = 50 J/m2.  Fibres (40 %): stiffness of Table 3 of the paper, Gc = 500 J/m2 along them and 3.3 times as much across.
Length scale 0.005 mm for both.

The width of the plate is not printed in the paper; 0.55 mm is read off its Figure 11.  The paper uses 66,589 elements of 0.0015 mm at the crack and splits the
energy into volume change and the rest; here the split after He & Shao is used, which fits the turned fibres.  Every load step is saved, so a run
that was stopped goes on where it ended.  One laminate takes one to two hours.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src")]
from fea_engine.phase_field_anisotropic import fibre_tensor  # noqa: E402
from fea_engine.phase_field_multi import Constituent, MultiPhaseFieldFE  # noqa: E402

CACHE = Path(__file__).resolve().parent / "cache"
W, H, NOTCH, ELL, BAND = 0.55, 1.2, 0.05, 0.005, 0.1
FIBRE = 1e3 * np.array([[4.0385, 1.7308, 1.7308, 0], [1.7308, 2.0192, 0.8654, 0], [1.7308, 0.8654, 2.0192, 0], [0, 0, 0, 1.1538]])
LAMINATES = [(0, 90), (30, -30), (60, -60)]
STRAINS = np.r_[np.arange(0.001, 0.0045, 0.001), np.arange(0.0045, 0.0063, 0.00025), np.arange(0.0065, 0.01401, 0.0005)]
KEEP = (0.0060, 0.0075, 0.0095)                                                       # strains at which the damage is stored
PEAK_PAPER = {(0, 90): 87.0, (30, -30): 84.0, (60, -60): 96.0}                        # MPa, read off Figure 12


def mesh(h):
    """Rectangles, fine within BAND of the notch line."""
    x = np.linspace(0, W, round(W / h) + 1)
    n, s = round(BAND / h), [h]
    while sum(s) < H / 2 - BAND:
        s.append(min(1.3 * s[-1], 0.06))
    up = BAND + np.cumsum(np.array(s) * (H / 2 - BAND) / sum(s))
    y = H / 2 + np.r_[-up[::-1], np.linspace(-BAND, BAND, 2 * n + 1), up]
    X, Y = np.meshgrid(x, y, indexing="ij")
    i = (np.arange(len(x) - 1)[:, None] * len(y) + np.arange(len(y) - 1)).ravel()
    return np.c_[X.ravel(), Y.ravel()], np.c_[i, i + len(y), i + len(y) + 1, i + 1]


def turned(C, angle):
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    T = np.array([[c * c, s * s, 0, c * s], [s * s, c * c, 0, -c * s], [0, 0, 1, 0], [-2 * c * s, 2 * c * s, 0, c * c - s * s]])
    return T.T @ C @ T


def model(angles, h):
    nodes, elems = mesh(h)
    xc = nodes[elems, 0].mean(axis=1)
    ply = np.where(xc < 0.1, 0, 1 + np.floor((xc - 0.1) / 0.05 + 1e-9).astype(int))
    matrix = Constituent(0.6, 0.05, ELL, E=30e3, nu=0.3, name="matrix")
    fibres = Constituent(0.4, 0.5, ELL, C=[turned(FIBRE, a) for a in angles], A=np.array([fibre_tensor(a, np.sqrt(11.0)) for a in angles]), name="fibres")
    m = MultiPhaseFieldFE(nodes, elems, [matrix, fibres], region=ply % 2)
    m.initialize_crack((0, H / 2), (NOTCH, H / 2))
    return m


def run(angles, h=0.005, seconds=np.inf):
    """Load steps until the plate is broken or the time is over; continues a saved run.  Returns True when finished."""
    CACHE.mkdir(exist_ok=True)
    path, t0 = CACHE / ("laminate_%d_%d_h%g.npz" % (*angles, h)), time.time()
    m, rows, kept = model(angles, h), [], {}
    x, y = m.nodes.T
    bottom, top, right = (np.flatnonzero(c) for c in (y < 1e-9, y > H - 1e-9, x > W - 1e-9))
    pdofs, E0 = np.r_[2 * bottom + 1, 2 * right, 2 * top + 1], m.fracture_energy()
    work = last = 0.0
    if path.exists():
        s = np.load(path)
        rows, kept, work, last, E0 = s["rows"].tolist(), {k: s[k] for k in s.files if k.startswith("d_")}, float(s["work"]), float(s["last"]), s["E0"]
        m.U = s["U"]
        for q, d, hist in zip(m.models, s["d"], s["H"]):
            q.d, q.d_prev, q.H = d.copy(), d.copy(), hist
        if s["finished"]:
            return True
    finished = False
    for strain in STRAINS[len(rows):]:
        pvals, half = np.r_[np.zeros(len(bottom) + len(right)), np.full(len(top), strain * H)], path.with_suffix(".half.npz")
        info = dict(np.load(half)) if half.exists() else {"iterations": 0, "converged": False}
        while not info["converged"]:                                              # a running crack takes long: save the state in between
            n = int(info["iterations"])
            info = m.step(pdofs, pvals, max_iter=100, start=info if n else None); info["iterations"] += n
            if not info["converged"]:
                np.savez(half, U=info["U"], d=info["d"], iterations=info["iterations"], converged=False)
                if info["iterations"] > 5000:
                    raise RuntimeError("%s: no convergence at strain %g" % (angles, strain))
        half.unlink(missing_ok=True)
        F = float(info["reaction"][2 * top + 1].sum())
        work += 0.5 * (F + last) * H * (strain - (rows[-1][0] if rows else 0.0)); last = F
        rows.append([strain, F / W, *m.crack_front(), *(m.fracture_energy() - E0), info["elastic"], work, info["iterations"], time.time() - t0])
        if min(abs(strain - k) for k in KEEP) < 1e-9:
            kept["d_%.4f" % strain] = m.d
        finished = bool(strain == STRAINS[-1] or F / W < 1.0)
        np.savez_compressed(path, rows=rows, U=m.U, d=m.d, H=np.array([q.H for q in m.models]), work=work, last=last, E0=E0, finished=finished, nodes=m.nodes, elems=m.elems, **kept)
        print("%4d/%-4d strain %.5f  stress %6.2f MPa  crack in matrix %.3f, fibres %.3f mm  %4d iterations  %4.0f s" % (*angles, strain, F / W, rows[-1][2], rows[-1][3], info["iterations"], time.time() - t0), flush=True)
        if finished or time.time() - t0 > seconds:
            break
    return finished


def draw():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "legend.frameon": False})
    col = ("#1f5fa8", "#d1601f", "#1a8f63")
    fig = plt.figure(figsize=(11, 6.0), constrained_layout=True)
    top, low = fig.subfigures(2, 1, height_ratios=(1, 0.62))
    ax = top.subplots(1, 2)
    for a, c in zip(LAMINATES, col):
        s = np.load(CACHE / ("laminate_%d_%d_h0.005.npz" % a)); r = s["rows"]
        ax[0].plot(np.r_[0, 100 * r[:, 0]], np.r_[0, r[:, 1]], color=c, label="%d/%d" % a)
        ax[0].plot([100 * r[r[:, 1].argmax(), 0]], [PEAK_PAPER[a]], "x", color=c, ms=8, mew=2, label="_")
        ax[1].plot(100 * r[:, 0], r[:, 2] - r[:, 3], color=c, label="%d/%d" % a)
    ax[0].plot([], [], "kx", label="peak in the paper")
    ax[0].set(xlabel="strain (%)", ylabel="stress (MPa)", title="Fibres carry the load after the matrix has cracked"); ax[0].legend()
    ax[1].set(xlabel="strain (%)", ylabel="length (mm)", title="Bridged zone: matrix crack ahead of the fibre crack"); ax[1].legend()
    ax = low.subplots(1, 6)
    for i, a in enumerate(LAMINATES):
        s = np.load(CACHE / ("laminate_%d_%d_h0.005.npz" % a)); x, y = s["nodes"].T
        for j, name in enumerate(("matrix", "fibres")):
            p = ax[2 * i + j]; p.grid(False)
            im = p.tripcolor(x, y, np.r_[s["elems"][:, [0, 1, 2]], s["elems"][:, [0, 2, 3]]], s["d_%.4f" % KEEP[-1]][j], shading="gouraud", cmap="turbo", vmin=0, vmax=1)
            for v in np.r_[0.1, np.arange(0.15, W - 0.01, 0.05)]:
                p.axvline(v, color="white", lw=0.4, alpha=0.6)
            p.set(xlim=(0, W), ylim=(0.35, 0.85), aspect="equal", xticks=[], yticks=[], title="%d/%d, %s" % (*a, name))
    low.colorbar(im, ax=ax, label="damage at %.2f%% strain" % (100 * KEEP[-1]), shrink=0.8)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=130); print("wrote", Path(__file__).with_suffix(".png").name)
    for a in LAMINATES:
        r = np.load(CACHE / ("laminate_%d_%d_h0.005.npz" % a))["rows"]; k = r[:, 1].argmax(); g = lambda e: np.interp(e, r[:, 0], r[:, 1])
        print("%4d/%-4d peak %.1f MPa (paper %.0f) at %.2f%%; stress at 0.75%% %.1f, at 0.95%% %.1f; below half of the peak at %.2f%%; cracks in matrix %.3f and fibres %.3f N mm/mm; energy error %.1f%% of the work"
              % (*a, r[k, 1], PEAK_PAPER[a], 100 * r[k, 0], g(0.0075), g(0.0095), 100 * r[k:, 0][r[k:, 1] < 0.5 * r[k, 1]][0], r[-1, 4], r[-1, 5], 100 * ((r[-1, 4:7].sum()) / r[-1, 7] - 1)))


if __name__ == "__main__":
    a = [float(v) for v in sys.argv[1:]]
    for angles in [(int(a[0]), int(a[1]))] if a else LAMINATES:
        run(angles, *a[2:])
    if not a:
        draw()
