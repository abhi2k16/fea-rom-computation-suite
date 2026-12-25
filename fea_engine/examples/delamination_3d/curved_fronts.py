# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
curved_fronts.py -- delamination with a curved front, compared with closed-form solutions.

  python curved_fronts.py          writes curved_fronts.png     (~10 min on 4 cores; finished cases are kept in cache/)

1. Double cantilever beam (DCB), 20 mm wide, isotropic.  With a = crack length, corrected beam theory gives the load for a given opening v
   without knowing a or the root correction:  a_eff = (3 E' h^3 v^2 / (16 G_Ic))^(1/4),  P = v E' b h^3 / (8 a_eff^3).
   E' lies between E (narrow) and E / (1 - nu^2) (wide); this changes P by 2.4%.
2. Circular delamination in the middle plane of a clamped plate with a central load.  A delamination of radius a bends as two plates:
   the compliance grows by a^2 / (16 pi) (4 / D - 1 / D), so  G_II = 3 P^2 / (32 pi^2 D)  does not depend on a, and it grows at
   P = pi sqrt(32 D G_IIc / 3),  D = E t^3 / (12 (1 - nu^2)).  Thin-plate theory, no shear deformation.

The viscosity of the interface must stay far below t_n^2 / (2 K G) (0.016 here): 0.02 makes the DCB 10% too strong, 0.001 is as good as 0.

References (methods in this module are adopted from)
----------------------------------------------------
- Williams (1989) Compos. Sci. Technol. 35:367 (corrected beam theory).
- Davies & Robinson (1992) (critical load of a circular delamination; derived again here, see above).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
from pathlib import Path

import numpy as np

from fea_engine.cohesive_3d import CohesiveLaw3D, DelaminationFE3D, split_interface
from fea_engine.mesh import Mesh, extrude_mesh, rectangle_mesh_from_partitions

HERE = Path(__file__).parent
E, NU = 70e3, 0.3                                                              # N, mm


def solid(xs, ys, t, layers):
    flat = rectangle_mesh_from_partitions(xs, ys)
    m = extrude_mesh(Mesh(flat.nodes, flat.elements, 2), t, 2 * layers)
    return split_interface(m.nodes, m.elements, m.nodes[m.elements].mean(axis=1)[:, 2] > t / 2)


def stored(name, run):
    f = HERE / "cache" / (name + ".json")
    if not f.exists():
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps(run()))
    return {k: np.array(v) for k, v in json.loads(f.read_text()).items()}


def front(f, x, minus, along, across, limit=0.99):
    """Largest coordinate ``along`` of broken points for every value of ``across``."""
    p, D = x[minus].reshape(-1, 3), f.damage.ravel()
    w = np.unique(p[:, across].round(6))
    return [w.tolist(), [float(p[(abs(p[:, across] - v) < 1e-5) & (D >= limit), along].max(initial=0)) for v in w]]


def dcb(size, layers=2, b=20.0, h=1.5, a0=25.0, G=0.28, strength=30.0, nu=NU):
    """Half of the width (symmetry at y = 0); opening in steps.  Load for the full width."""
    xs = np.unique(np.r_[np.linspace(0, a0 - 3, 12), np.arange(a0 - 3, a0 + 15 + 1e-9, size), np.linspace(a0 + 15, a0 + 30, 7)].round(9))
    ys = np.linspace(0, b / 2, int(round(b / 2 / (2 * size))) + 1)
    x, el, lo, up = solid(xs, ys, 2 * h, layers)
    f = DelaminationFE3D(x, el, lo, up, CohesiveLaw3D(1e5, strength, strength, G, G, eta=1.0, viscosity=0.001), E, nu,
                         cracked=x[lo].mean(axis=1)[:, 0] < a0)
    end, mid = np.flatnonzero(x[:, 0] > xs[-1] - 1e-9), np.flatnonzero(x[:, 1] < 1e-9)
    L, U = (np.unique(s[x[s][:, :, 0] < 1e-9]) for s in (lo, up))
    pd = np.r_[(3 * end[:, None] + np.arange(3)).ravel(), 3 * np.setdiff1d(mid, end) + 1, 3 * L + 2, 3 * U + 2]
    zero = np.zeros(3 * len(end) + len(np.setdiff1d(mid, end)))
    out = dict(v=[0.0], P=[0.0], front=None, jumped=0)
    for v in np.linspace(0.1, 4.5, 45):
        f.step(pd, np.r_[zero, np.full(len(L), -v / 2), np.full(len(U), v / 2)])
        out["v"].append(float(v)); out["P"].append(2 * float(f.reaction[3 * U + 2].sum()))
        shape = front(f, x, lo, 0, 1)
        if max(shape[1]) > a0 + 12:
            break
        out["front"], out["jumped"] = shape, f.jumped
    return out


def dcb_theory(v, b=20.0, h=1.5, G=0.28, stiff=E):
    return v * stiff * b * h ** 3 / (8 * (3 * stiff * h ** 3 * v ** 2 / (16 * G)) ** 0.75)


def circle(size, layers=2, t=3.0, R=40.0, a0=12.0, G=0.8, strength=50.0):
    """Quarter of a clamped square plate, 2 R wide; the middle is pushed down.  Load for the full plate."""
    xs = np.unique(np.r_[np.arange(0, 26 + 1e-9, size), np.linspace(26, R, 6)].round(9))
    x, el, lo, up = solid(xs, xs, t, layers)
    r = np.hypot(*x[lo].mean(axis=1)[:, :2].T)
    f = DelaminationFE3D(x, el, lo, up, CohesiveLaw3D(1e5, strength, strength, G, G, eta=1.0, viscosity=0.001), E, NU, cracked=r < a0)
    edge = np.flatnonzero((x[:, :2] > R - 1e-9).any(axis=1))
    sx, sy = (np.setdiff1d(np.flatnonzero(x[:, k] < 1e-9), edge) for k in (0, 1))
    push = np.flatnonzero((x[:, 2] > t - 1e-9) & (np.hypot(x[:, 0], x[:, 1]) < 1.01))
    pd = np.r_[(3 * edge[:, None] + np.arange(3)).ravel(), 3 * sx, 3 * sy + 1, 3 * push + 2]
    zero = np.zeros(3 * len(edge) + len(sx) + len(sy))
    out = dict(w=[0.0], P=[0.0], radius=[a0], points=None, damage=None)
    for w in np.linspace(0.05, 2.0, 40):
        f.step(pd, np.r_[zero, np.full(len(push), -w)])
        out["w"].append(float(w)); out["P"].append(-4 * float(f.reaction[3 * push + 2].sum()))
        out["radius"].append(float(np.sqrt(4 * f.cracked_area() / np.pi)))
        out["points"], out["damage"] = x[lo].reshape(-1, 3)[:, :2].tolist(), f.damage.ravel().tolist()
        if out["radius"][-1] > 22:
            break
    return out


def circle_theory(t=3.0, G=0.8):
    return np.pi * np.sqrt(8 * E * t ** 3 * G / (9 * (1 - NU ** 2)))


CASES = {"dcb, 0.5 mm elements": (dcb, (0.5,), {}), "dcb, 0.375 mm": (dcb, (0.375,), {}), "dcb, nu = 0": (dcb, (0.5,), dict(nu=0.0)),
         "circle, 1 mm elements": (circle, (1.0,), {}), "circle, 0.75 mm": (circle, (0.75,), {})}


def compute(name):
    run, args, kw = CASES[name]
    return stored(name.replace(" ", "_").replace(",", "").replace("=", ""), lambda: run(*args, **kw))


def main():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as pool:
        res = dict(zip(CASES, pool.map(compute, CASES)))
    for name, q in res.items():
        if name[0] == "d":
            k = q["v"] >= 2.2
            lo = q["P"][k] / dcb_theory(q["v"][k])
            hi = q["P"][k] / dcb_theory(q["v"][k], stiff=E / (1 - NU ** 2))
            print("%-24s load / theory: %.3f (narrow beam) to %.3f (wide beam); front %.1f mm in the middle, %.1f mm at the side; %d jumps"
                  % (name, lo.mean(), hi.mean() if "nu" not in name else lo.mean(), q["front"][1][0], q["front"][1][-1], q["jumped"]))
        else:
            print("%-24s largest load %.0f N, theory %.0f N, ratio %.3f; radius 12 to %.1f mm" % (name, q["P"].max(), circle_theory(), q["P"].max() / circle_theory(), q["radius"][-1]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9), layout="constrained")
    v = np.linspace(1.2, 4.2, 100)
    ax[0, 0].fill_between(v, dcb_theory(v), dcb_theory(v, stiff=E / (1 - NU ** 2)), color="0.75", label="beam theory (narrow to wide)")
    for name, col in (("dcb, 0.5 mm elements", "#2a788e"), ("dcb, 0.375 mm", "#d1495b")):
        ax[0, 0].plot(res[name]["v"], res[name]["P"], color=col, label=name)
    ax[0, 0].set(title="Double cantilever beam", xlabel="opening (mm)", ylabel="load (N)", xlim=(0, None), ylim=(0, 90))
    for name, col, lab in (("dcb, 0.375 mm", "#d1495b", "Poisson's ratio 0.3"), ("dcb, nu = 0", "0.4", "Poisson's ratio 0")):
        y, x = res[name]["front"]
        ax[0, 1].plot(np.r_[-y[::-1], y], np.r_[x[::-1], x] - x.max(), "o-", ms=3, color=col, label=lab)
    ax[0, 1].set(title="Crack front of the beam", xlabel="position across the width (mm)", ylabel="behind the foremost point (mm)", ylim=(-3, 0.5))
    ax[1, 0].axhline(circle_theory(), color="0.6", lw=4, label="thin-plate theory")
    for name, col in (("circle, 1 mm elements", "#2a788e"), ("circle, 0.75 mm", "#d1495b")):
        ax[1, 0].plot(res[name]["radius"], res[name]["P"], color=col, label=name)
    ax[1, 0].set(title="Plate with a circular delamination", xlabel="radius of the delamination (mm)", ylabel="central load (N)", ylim=(0, None))
    q = res["circle, 0.75 mm"]
    p, d = q["points"], q["damage"]
    im = ax[1, 1].scatter(np.r_[p[:, 0], -p[:, 0], p[:, 0], -p[:, 0]], np.r_[p[:, 1], p[:, 1], -p[:, 1], -p[:, 1]], c=np.tile(d, 4), s=6, cmap="magma_r")
    fig.colorbar(im, ax=ax[1, 1], label="damage of the interface")
    ax[1, 1].set(title="Delaminated area at the end", aspect="equal", xlabel="mm", ylabel="mm", xlim=(-30, 30), ylim=(-30, 30))
    for a in ax.ravel()[:3]:
        a.legend(fontsize=9)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=110)


if __name__ == "__main__":
    main()
