# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
curved_cracks.py -- phase-field cracks that only exist in 3-D.

  python curved_cracks.py [seconds]      writes curved_cracks.png   (can be stopped and started again)

1. Penny-shaped crack of radius a in a large block, pulled across its plane.  Sneddon: K_I = 2 s sqrt(a / pi), so it grows at
   s_c = sqrt(pi E Gc / (4 (1 - nu^2) a)).  One eighth of the block; the input Gc is corrected for the element size beforehand (see
   straight_cracks.py).  On a mesh of bricks the circle has steps, so its radius is measured: the crack adds the elastic energy
   8 (1 - nu^2) s^2 a^3 / (3 E) at the stress s.

References (methods in this module are adopted from)
----------------------------------------------------
- Sneddon (1946) Proc. R. Soc. A 187:229 (penny-shaped crack).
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


def twist(beta, ell=0.1, h=0.05, L=1.2, split="none"):
    """Cube with a flat notch in the mesh plane y = 0, 0.3 deep in x.  Its four faces across y and z follow a uniform stretch in the direction
    n = (0, cos beta, sin beta): tension and out-of-plane shear at the notch.  Without the notch the material would crack across n,
    so the crack has to turn by beta about the x axis."""
    def build():
        k = int(round(L / h))
        m = block(np.linspace(0, L, k + 1), np.linspace(-L / 2, L / 2, k + 1), np.linspace(-L / 2, L / 2, k + 1))
        x, n = m.nodes, np.array([0.0, np.cos(np.radians(beta)), np.sin(np.radians(beta))])
        p = PhaseFieldFE3D(x, m.elements, E, NU, Gc=GC, ell=ell, model="AT1", irreversibility="bound", split=split)
        p.initialize_crack((abs(x[:, 1]) < 1e-9) & (x[:, 0] < 0.3 + 1e-9) & (abs(x[:, 2]) < L / 2 - 0.1))
        face = np.flatnonzero((abs(x[:, 1:]) > L / 2 - 1e-9).any(axis=1))
        held = (3 * face[:, None] + np.arange(3)).ravel()
        shape = ((x[face] @ n)[:, None] * n).ravel()
        return p, held, lambda v: v * shape, lambda i: [float(i["reaction"][held] @ shape) / L ** 3, i["fracture"], i["elastic"]]
    return build


def slopes(x, d):
    """Angle (degrees) of the crack about the x axis in every plane x = const: straight line through the middle of the damage band."""
    out = []
    for v in np.unique(x[:, 0].round(6)):
        centre = []
        for w in np.unique(x[abs(x[:, 2]) < 0.41, 2].round(6)):
            q = (abs(x[:, 0] - v) < 1e-5) & (abs(x[:, 2] - w) < 1e-5) & (abs(x[:, 1]) < 0.45)
            weight = np.maximum(d[q] - 0.5, 0.0)
            if weight.sum() > 0:
                centre.append((w, weight @ x[q, 1] / weight.sum()))
        c = np.array(centre)
        out.append((v, -np.degrees(np.arctan(np.polyfit(c[:, 0], c[:, 1], 1)[0])) if len(c) > 5 else np.nan))
    return np.array(out)


STRAIN = np.r_[1.0, 3.0, 3.5, np.arange(3.6, 5.6, 0.04)]
broken = lambda o: o[-1][1] < 0.9 * max(q[1] for q in o)
JOBS = {"penny_%g" % ell: (penny(ell), np.r_[1.0, STRAIN[STRAIN >= start]], broken) for ell, start in ((0.15, 3.4), (0.1, 3.8), (0.07, 4.0))}
for angle in (30, 20):
    JOBS["twist_%d" % angle] = (twist(float(angle)), np.r_[0.5, np.arange(0.8, 3.0, 0.1)], lambda o: False)


def compute(args):
    name, until = args
    build, values, stop = JOBS[name]
    return drive(name, build, values, until, stop, runaway=110 if name[0] == "p" else None)


def main():
    until = time.time() + float(sys.argv[1]) if len(sys.argv) > 1 else np.inf
    with ProcessPoolExecutor(4) as pool:
        res = dict(zip(JOBS, pool.map(compute, [(n, until) for n in JOBS])))
    print({n: "running" if r is None else "%d steps" % len(r) for n, r in res.items()})


if __name__ == "__main__":
    main()
