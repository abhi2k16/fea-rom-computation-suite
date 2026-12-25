# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
curved_fronts.py -- delamination with a curved front, compared with closed-form solutions.

  python curved_fronts.py          writes curved_fronts.png     (finished cases are kept in cache/)

1. Double cantilever beam (DCB), 20 mm wide, isotropic.  With a = crack length, corrected beam theory gives the load for a given opening v
   without knowing a or the root correction:  a_eff = (3 E' h^3 v^2 / (16 G_Ic))^(1/4),  P = v E' b h^3 / (8 a_eff^3).
   E' lies between E (narrow) and E / (1 - nu^2) (wide); this changes P by 2.4%.
2. Circular delamination in the middle plane of a clamped plate with a central load.  A delamination of radius a bends as two plates:
   the compliance grows by a^2 / (16 pi) (4 / D - 1 / D), so  G_II = 3 P^2 / (32 pi^2 D)  does not depend on a, and it grows at
   P = pi sqrt(32 D G_IIc / 3),  D = E t^3 / (12 (1 - nu^2)).  Thin-plate theory, no shear deformation.

References (methods in this module are adopted from)
----------------------------------------------------
- Williams (1989) Compos. Sci. Technol. 35:367 (corrected beam theory).
- Davies & Robinson (1992) (critical load of a circular delamination; derived again here, see above).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
import sys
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
    f = DelaminationFE3D(x, el, lo, up, CohesiveLaw3D(1e5, strength, strength, G, G, eta=1.0, viscosity=0.02), E, nu,
                         cracked=x[lo].mean(axis=1)[:, 0] < a0)
    end, mid = np.flatnonzero(x[:, 0] > xs[-1] - 1e-9), np.flatnonzero(x[:, 1] < 1e-9)
    L, U = (np.unique(s[x[s][:, :, 0] < 1e-9]) for s in (lo, up))
    pd = np.r_[(3 * end[:, None] + np.arange(3)).ravel(), 3 * np.setdiff1d(mid, end) + 1, 3 * L + 2, 3 * U + 2]
    zero = np.zeros(3 * len(end) + len(np.setdiff1d(mid, end)))
    out = dict(v=[0.0], P=[0.0], front=None)
    for v in np.linspace(0.1, 4.5, 45):
        f.step(pd, np.r_[zero, np.full(len(L), -v / 2), np.full(len(U), v / 2)])
        out["v"].append(float(v)); out["P"].append(2 * float(f.reaction[3 * U + 2].sum()))
        shape = front(f, x, lo, 0, 1)
        if max(shape[1]) > a0 + 12:
            break
        out["front"] = shape
    return out


def dcb_theory(v, b=20.0, h=1.5, G=0.28, stiff=E):
    return v * stiff * b * h ** 3 / (8 * (3 * stiff * h ** 3 * v ** 2 / (16 * G)) ** 0.75)


def circle(size, layers=2, t=3.0, R=40.0, a0=12.0, G=0.8, strength=50.0):
    """Quarter of a clamped square plate, 2 R wide; the middle is pushed down.  Load for the full plate."""
    xs = np.unique(np.r_[np.arange(0, 26 + 1e-9, size), np.linspace(26, R, 6)].round(9))
    x, el, lo, up = solid(xs, xs, t, layers)
    r = np.hypot(*x[lo].mean(axis=1)[:, :2].T)
    f = DelaminationFE3D(x, el, lo, up, CohesiveLaw3D(1e5, strength, strength, G, G, eta=1.0, viscosity=0.02), E, NU, cracked=r < a0)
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


if __name__ == "__main__":
    import time
    for name, run in (("dcb_0.5", lambda: dcb(0.5)), ("circle_1", lambda: circle(1.0))):
        t = time.time(); q = stored(name, run); print(name, "%.0f s" % (time.time() - t), flush=True)
        if name[0] == "d":
            for v, P in list(zip(q["v"], q["P"]))[1::4]:
                print("  v %.2f P %.2f theory %.2f to %.2f" % (v, P, dcb_theory(v), dcb_theory(v, stiff=E / (1 - NU ** 2))))
            print(q["front"].round(2))
        else:
            for w, P, r in zip(q["w"], q["P"], q["radius"]):
                print("  w %.2f P %.0f radius %.2f (theory %.0f)" % (w, P, r, circle_theory()))
