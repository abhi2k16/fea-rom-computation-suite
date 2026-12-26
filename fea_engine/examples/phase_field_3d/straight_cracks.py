# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
straight_cracks.py -- 3-D phase-field cracks compared with the 2-D code and with beam theory.

  python straight_cracks.py [seconds]      writes straight_cracks.png   (~1.5 h on 4 cores; can be stopped and started again)

1. Plate with an edge crack in plane strain, four bricks through the thickness, pulled (half plate) and sheared (whole plate; the crack
   turns).  Reference: the 2-D code on the same mesh.
2. Double cantilever beam (DCB), arms 3 mm thick, 4 mm wide, half model.  Reference, for a given opening v and any crack length:
   a = (3 E h^3 v^2 / (16 G))^(1/4),  P = v E b h^3 / (8 a^3).  Tough material beside the crack plane acts like the side grooves of real
   specimens; without it the crack may leave the plane and break an arm.

A row of broken elements costs energy itself, so the crack is tougher than the input Gc.  With element height h at the crack and model AT1
the factor is 1 + 3 h / (8 ell) for a crack in one row of elements and 1 + 3 h / (4 ell) in a half model with the crack on its edge; for AT2
h / (2 ell) and h / ell.  The input is divided by this factor beforehand (DCB); nothing is fitted.

References (methods in this module are adopted from)
----------------------------------------------------
- Bourdin, Francfort & Marigo (2008) J. Elasticity 91:5 (toughness of the discrete model).
- Williams (1989) Compos. Sci. Technol. 35:367 (beam theory of the DCB).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from fea_engine import PhaseFieldFE, PhaseFieldFE3D
from fea_engine.mesh import Mesh, extrude_mesh, rectangle_mesh, rectangle_mesh_from_partitions

CACHE = Path(__file__).parent / "cache"
STATE = ("U", "d", "d_prev", "H")


def drive(name, build, values, until, stop=lambda out: False, runaway=None):
    """Load steps with a checkpoint after each.  ``runaway``: iterations after which a crack that has grown by 20% within the step counts as
    unstable; the run ends there, with zero load in the last row.  ``build()`` returns ``(model, held, prescribe(v), record(info))``."""
    CACHE.mkdir(exist_ok=True)
    done, part = CACHE / (name + ".json"), CACHE / (name + ".npz")
    if done.exists():
        return json.loads(done.read_text())
    m, held, prescribe, record = build()
    out, spent = [], 0

    def save():
        np.savez(part.with_name("new_" + part.name), out=json.dumps(out), spent=spent, **{k: getattr(m, k) for k in STATE})
        part.with_name("new_" + part.name).replace(part)
    if part.exists():
        q = np.load(part)
        out, spent = json.loads(str(q["out"])), int(q["spent"]) if "spent" in q else 0
        for k in STATE:
            setattr(m, k, q[k])
    for v in values[len(out):]:
        while True:
            if time.time() > until:
                return None
            info = m.step(held, prescribe(v), max_iter=20)                          # in pieces, so that long steps can be interrupted too
            spent += info["iterations"]
            if info["converged"]:
                break
            m.U, m.d = info["U"], info["d"]                                       # not accepted yet: d_prev still holds the last state
            if runaway and spent >= runaway and m.crack_surface() > 1.2 * m.crack_surface(m.d_prev):
                out.append([float(v), 0.0] + [0.0] * (len(out[-1]) - 3) + [spent])
                break
            if spent >= 2000 or "reason" in info and info["iterations"] < 20:
                raise RuntimeError("%s: no convergence at %g" % (name, v))
            save()
        if not info["converged"]:
            break
        out.append([float(v)] + record(info) + [spent])
        spent = 0
        save()
        if stop(out):
            break
    done.write_text(json.dumps(out))
    np.savez(CACHE / (name + "_end.npz"), x=m.nodes, d=m.d)
    part.unlink(missing_ok=True)
    return out


# ------------------------------------------------------------------------------------------------------------- plate
def plate(load, dim, n=32, ell=0.0625, t=0.2):
    """Unit plate, crack from the left edge to the middle; material as in the usual benchmark (kN, mm)."""
    half = load == "pull"
    m2 = rectangle_mesh(1.0, 0.5 if half else 1.0, n, n // 2 if half else n)
    kw = dict(model="AT2", split="he", irreversibility="bound", k=1e-6)
    y0, top_y = (0.0, 0.5) if half else (0.5, 1.0)

    def build():
        if dim == 2:
            m = PhaseFieldFE(m2.nodes, m2.elements, 210.0, 0.3, 2.7e-3, ell, thickness=t, **kw)
            m.initialize_crack([0.0, y0], [0.5, y0])
        else:
            e = extrude_mesh(Mesh(m2.nodes, m2.elements, 2), t, 4)
            m = PhaseFieldFE3D(e.nodes, e.elements, 210.0, 0.3, Gc=2.7e-3, ell=ell, **kw)
            m.initialize_crack((abs(e.nodes[:, 1] - y0) < 1e-9) & (e.nodes[:, 0] < 0.5 + 1e-9))
        x = m.nodes
        low, top = np.flatnonzero(x[:, 1] < 1e-9), np.flatnonzero(x[:, 1] > top_y - 1e-9)
        if half:
            held = [dim * low[x[low, 0] > 0.5 + 1e-9] + 1]
        else:
            held = [dim * low, dim * low + 1]
        held += [dim * top, dim * top + 1]
        if dim == 3:                                                           # plane strain: the two faces cannot bulge
            held.append(3 * np.flatnonzero((x[:, 2] < 1e-9) | (x[:, 2] > t - 1e-9)) + 2)
        held, moved = np.unique(np.concatenate(held)), dim * top + (1 if half else 0)
        return m, held, lambda v: np.where(np.isin(held, moved), v, 0.0), lambda i: [float(i["reaction"][moved].sum()), i["fracture"]]
    return build


# --------------------------------------------------------------------------------------------------------------- DCB
E, NU, G, H, A0, B, ELL = 70e3, 0.3, 0.5, 3.0, 10.0, 4.0, 0.1                    # N, mm


def dcb(size_y=ELL / 3, size_x=ELL / 2):
    def build():
        xs = np.unique(np.r_[np.linspace(0, A0 - 0.5, 20), np.arange(A0 - 0.5, A0 + 2.5 + 1e-9, size_x), np.linspace(A0 + 2.5, A0 + 6, 9)].round(9))
        ys, s = [0.0], size_y
        while ys[-1] < H:
            s = s if ys[-1] < 3 * ELL - 1e-9 else min(1.3 * s, 0.4)
            ys.append(ys[-1] + s)
        ys = np.array(ys)
        far = ys > 3 * ELL + 1e-9
        ys[far] = 3 * ELL + (ys[far] - 3 * ELL) * (H - 3 * ELL) / (ys[-1] - 3 * ELL)
        f = rectangle_mesh_from_partitions(xs, ys)
        e = extrude_mesh(Mesh(f.nodes, f.elements, 2), B / 2, 4)
        x, c = e.nodes, e.nodes[e.elements].mean(axis=1)
        Gc = np.where((c[:, 0] > A0 - 0.4) & (c[:, 1] < 2 * ELL), G, 100 * G) / (1 + 0.75 * size_y / ELL)
        m = PhaseFieldFE3D(x, e.elements, E, NU, Gc=Gc, ell=ELL, model="AT1", irreversibility="bound")
        ahead = np.flatnonzero((x[:, 1] < 1e-9) & (x[:, 0] > A0 - 1e-9))
        end, tip = np.flatnonzero(x[:, 0] > A0 + 6 - 1e-9), np.flatnonzero(x[:, 0] < 1e-9)
        held = np.unique(np.r_[3 * ahead + 1, 3 * end, 3 * end + 1, 3 * end + 2, 3 * tip + 1, 3 * np.flatnonzero(x[:, 2] < 1e-9) + 2])

        def record(info):
            front = [float(x[(x[:, 1] < 1e-9) & (abs(x[:, 2] - z) < 1e-9) & (m.d > 0.95), 0].max(initial=0)) for z in (0.0, B / 2)]
            return [2 * float(info["reaction"][3 * tip + 1].sum()), 4 * info["fracture"]] + front
        return m, held, lambda v: np.where(np.isin(held, 3 * tip + 1), v / 2, 0.0), record
    return build


def beam(v, stiff=E):
    a = (3 * stiff * H ** 3 * v ** 2 / (16 * G)) ** 0.25
    return v * stiff * B * H ** 3 / (8 * a ** 3)


PULL, SHEAR = np.r_[np.linspace(1e-3, 3e-3, 5), 3.25e-3, 3.5e-3, 4e-3, 5e-3], np.r_[np.linspace(2e-3, 8e-3, 4), np.arange(9e-3, 2.01e-2, 1e-3)]
OPEN = np.r_[0.05, 0.1, np.arange(0.12, 0.2401, 0.01)]
JOBS = {"dcb": (dcb(), OPEN, lambda o: o[-1][3] > A0 + 1.9), "shear_3d": (plate("shear", 3), SHEAR, lambda o: o[-1][1] < 0.25 * max(q[1] for q in o)),
        "pull_3d": (plate("pull", 3), PULL, lambda o: False), "shear_2d": (plate("shear", 2), SHEAR, lambda o: o[-1][1] < 0.25 * max(q[1] for q in o)),
        "pull_2d": (plate("pull", 2), PULL, lambda o: False)}


def compute(args):
    name, until = args
    build, values, stop = JOBS[name]
    return drive(name, build, values, until, stop)


def main():
    until = time.time() + float(sys.argv[1]) if len(sys.argv) > 1 else np.inf
    with ProcessPoolExecutor(4) as pool:
        res = dict(zip(JOBS, pool.map(compute, [(n, until) for n in JOBS])))
    print({n: "running" if r is None else "%d steps" % len(r) for n, r in res.items()})
    if any(r is None for r in res.values()):
        return
    res = {n: np.array(r) for n, r in res.items()}
    for load in ("pull", "shear"):
        a, b = res[load + "_2d"], res[load + "_3d"]
        print("plate, %-6s largest difference of the load between 3-D and 2-D: %.1e of the largest load" % (load, abs(a[:, 1] - b[:, 1]).max() / a[:, 1].max()))
    q = res["dcb"]
    k = q[:, 3] > A0 + 0.25
    for v, P, W, mid, side, it in q[k]:
        print("DCB: opening %.2f mm, load %.1f N, beam theory %.1f to %.1f N, ratio %.3f to %.3f; front %.2f mm in the middle, %.2f at the side; %d iterations"
              % (v, P, beam(v), beam(v, E / (1 - NU ** 2)), P / beam(v), P / beam(v, E / (1 - NU ** 2)), mid, side, it))
    g = q[k]
    area = B * (g[:, 3] + g[:, 4]) / 2
    print("DCB: energy spent per crack area, divided by Gc: %.3f" % (np.polyfit(area, g[:, 2], 1)[0] / G))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.9), layout="constrained")
    for load, col in (("pull", "#2a788e"), ("shear", "#d1495b")):
        a, b = (np.vstack([np.zeros((1, 4)), res[load + d]]) for d in ("_2d", "_3d"))
        ax[0].plot(1e3 * a[:, 0], a[:, 1], color=col, lw=4, alpha=0.35, label="%s, 2-D" % {"pull": "pulled", "shear": "sheared"}[load])
        ax[0].plot(1e3 * b[:, 0], b[:, 1], "k.-", lw=0.8, ms=5, label="3-D" if load == "shear" else None)
    ax[0].set(title="Plate with an edge crack, plane strain", xlabel="displacement (um)", ylabel="load (kN)", xlim=(0, None), ylim=(0, None))
    e = np.load(CACHE / "shear_3d_end.npz")
    f = abs(e["x"][:, 2] - 0.1) < 1e-9
    im = ax[1].tricontourf(e["x"][f, 0], e["x"][f, 1], np.clip(e["d"][f], 0, 0.9999), np.linspace(0, 1, 11), cmap="magma_r")
    fig.colorbar(im, ax=ax[1], label="damage")
    ax[1].set(title="Sheared plate, middle of the thickness", aspect="equal", xlabel="mm", ylabel="mm")
    v = np.linspace(0.15, 0.25, 50)
    ax[2].fill_between(v, beam(v), beam(v, E / (1 - NU ** 2)), color="0.75", label="beam theory (narrow to wide)")
    ax[2].plot(np.r_[0, q[:, 0]], np.r_[0, q[:, 1]], "o-", ms=4, color="#2a788e", label="3-D phase field")
    ax[2].set(title="Double cantilever beam", xlabel="opening (mm)", ylabel="load (N)", xlim=(0, None), ylim=(0, None))
    for a in ax[::2]:
        a.legend(fontsize=9, loc="lower right" if a is ax[2] else "upper right")
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=110)


if __name__ == "__main__":
    main()
