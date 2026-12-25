# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ply_measured_bond.py -- T700/LY556 ply with bond strength and friction from tests on single fibres instead of assumed values.

  python ply_measured_bond.py       writes ply_measured_bond.png   (~1 h on 4 cores; can be stopped and started again)

The numbers below were fixed before the first run.  They come from other carbon/epoxy composites, not from T700/LY556:

A   92 MPa in sliding, friction 0.35: push-out tests of HF40S (T800 grade) / epoxy with a cohesive, frictional model; 88.5 to 95.5 MPa.
B   63 MPa in sliding (+- 5): push-in tests of T800/epoxy, corrected for packing and cooling.  Friction was not measured there: 0.35 as in A.

Everything else as in ply_compression.py and ply_cracking.py, with cooling.  Compression: 12 fibres.  Shear and tension: 6 fibres.

References (methods in this module are adopted from)
----------------------------------------------------
- Dong, Li, Shen, Zhang & Cai (2026) Eng. Fail. Anal. 190:110753 (push-out, set A; from the abstract).
- Rodriguez, Molina-Aldareguia, Gonzalez & LLorca (2012) Compos. Sci. Technol. 72:1924 (push-in, set B).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ply_compression import BASE, build
from ply_cracking import cool_down

CACHE = Path(__file__).parent / "cache"
BONDS = {"assumed, 99 MPa, no friction": (99, 0.0), "A: 92 MPa, friction 0.35": (92, 0.35), "B: 63 MPa, friction 0.35": (63, 0.35)}
# component, direction, strain step, strain rate, fibres, measured mean and spread
LOADS = {"compression": (0, -1, 1e-3, 1e-4, 12, 164.4, 7.9), "shear": (4, 1, 1e-3, 2e-4, 6, 52.2, 5.4), "tension": (0, 1, 3e-4, 1e-4, 6, 36.2, 5.3)}
SEEDS = (0, 1, 2)


def case(job, until=np.inf):
    """Rows: strain, stress, broken share of the bond, largest local strain.  Saved after every step; ends at a load drop of 5%."""
    load, bond, seed = job
    comp, sign, step, rate, n, _, _ = LOADS[load]
    S, friction = BONDS[bond]
    store = CACHE / ("bond_%s_%d_%g_%d.json" % (load, S, friction, seed))
    if not store.exists():
        part = store.with_suffix(".part")
        CACHE.mkdir(exist_ok=True)
        if part.exists():
            c, out, t0, e0 = pickle.loads(part.read_bytes())
        else:
            c = build(seed, {**BASE, "n": n, "friction": friction, "bond": (33, S, 2)})[0]
            cool_down(c)
            out, t0, e0 = [[0.0] * 4], c.time, c.strain[comp]
        while len(out) <= 80 and out[-1][1] >= 0.95 * max(r[1] for r in out):
            if time.time() > until:
                return job, None
            e = len(out) * step
            try:
                c.step(e / rate - (c.time - t0), strain=np.where(np.arange(6) == comp, e0 + sign * e, np.nan), tol=1e-7, cutbacks=5)
            except RuntimeError:
                break
            out.append([e, sign * c.stress[comp], np.average(c.damage, weights=c.bond_weight), np.abs(c.eps).max()])
            part.with_suffix(".new").write_bytes(pickle.dumps((c, out, t0, e0)))
            os.replace(part.with_suffix(".new"), part)
        store.write_text(json.dumps(out))
        part.unlink(missing_ok=True)
    return job, np.array(json.loads(store.read_text()))


def main():
    until = time.time() + float(sys.argv[1]) if len(sys.argv) > 1 else np.inf                # optional: stop after so many seconds
    jobs = [(p, b, s) for p in LOADS for b in BONDS for s in SEEDS]
    with ProcessPoolExecutor(4) as pool:
        res = dict(pool.map(case, jobs, [until] * len(jobs)))
    for p in LOADS:
        print("%s, measured %.1f +- %.1f MPa" % (p, *LOADS[p][5:]))
        for b in BONDS:
            o = [res[p, b, s] for s in SEEDS]
            if all(v is not None for v in o):
                top = [v[:, 1].argmax() for v in o]
                m = [v[i, 1] for v, i in zip(o, top)]
                print("  %-32s%s  mean %.0f   bond broken %s   local strain %s" % (b, " / ".join("%.1f" % v for v in m), np.mean(m),
                      " / ".join("%.0f%%" % (100 * v[i, 2]) for v, i in zip(o, top)), " / ".join("%.0f%%" % (100 * v[i, 3]) for v, i in zip(o, top))))
            else:
                print("  %-32snot finished (%s steps)" % (b, "?"))
    if any(v is None for v in res.values()):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.9), layout="constrained")
    for a, p in zip(ax, LOADS):
        m, d = LOADS[p][5:]
        a.axhspan(m - d, m + d, color="0.88", label="measured strength")
        for b, col in zip(BONDS, ("0.4", "#2a788e", "#d1495b")):
            for s in SEEDS:
                o = res[p, b, s]
                a.plot(100 * o[:, 0], o[:, 1], color=col, lw=1.2, label=None if s else b)
        a.set(title={"compression": "Pressed across the fibres", "shear": "Shear along the fibres", "tension": "Pulled across the fibres"}[p],
              xlabel="strain (%)", ylabel="stress (MPa)", xlim=(0, None), ylim=(0, None))
        a.legend(fontsize=9, loc="lower right")
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=110)


if __name__ == "__main__":
    main()
