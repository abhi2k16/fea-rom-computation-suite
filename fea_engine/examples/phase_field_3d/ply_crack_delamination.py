# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ply_crack_delamination.py -- a crack in a ply meets an interface: it runs through, or stops and starts a delamination.

  python ply_crack_delamination.py [seconds]      writes ply_crack_delamination.png   (~1 h on 4 cores; can be stopped and started again)

1. Notched strip in tension, the crack runs straight at an interface inside one and the same material.  He & Hutchinson: it turns into the
   interface if G_interface / G_solid is below about 1/4.  With cohesive interfaces the strength matters as well (Parmigiani & Thouless).
2. [0/90]s carbon/epoxy laminate in tension.  A crack in the 90 degree plies starts at the free edge, tunnels along the fibres across the
   width, is stopped by the 0 degree ply and then softens the interface.  Quarter model.  References, from the elastic energy of slices with and
   without crack and from the stiffness A of the laminate and A_0 of the 0 degree ply (per width):
      tunnelling at the strain  e_c = sqrt(G_c h_90 / (2 (u - u_cracked)))   (u: energy per strain^2 and width of the half model),
      delamination at the load  N_d = sqrt(2 G_i / (1 / A_0 - 1 / A)).
   N_d is the load at which a long delamination grows by itself.  A new one needs more load to start.  The run ends at 0.80% strain: up to
   there the interface is damaged but nowhere broken; at 0.825% it gives way along the whole length and the step did not finish.
3. When does the delamination break free?  The same laminate as a slice without strain along the width, with a complete, sharp ply crack
   (a few minutes).  This also gives the load at which it grows, to compare with N_d.
   Material data are typical values, not a measured laminate.  The strength of the interface must be below that of the ply in the model,
   sqrt(3 G Gc / (8 ell)) in shear = 53 MPa here; with 60 MPa the ply softened beside the interface and no delamination started.

References (methods in this module are adopted from)
----------------------------------------------------
- He & Hutchinson (1989) Int. J. Solids Struct. 25:1053 (crack at an interface: through or along it).
- Parmigiani & Thouless (2006) J. Mech. Phys. Solids 54:266 (influence of the interface strength).
- Hutchinson & Suo (1992) Adv. Appl. Mech. 29:63 (tunnelling cracks).
- Paggi & Reinoso (2017) Comput. Methods Appl. Mech. Engrg. 321:145 (phase field with cohesive interfaces).
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from fea_engine import CohesiveLaw3D, CrackedLaminateFE3D, DelaminationFE3D, orthotropic_solid, split_interface
from fea_engine.mesh import Mesh, extrude_mesh, rectangle_mesh_from_partitions

CACHE = Path(__file__).parent / "cache"                                          # GPa, mm, kN


def solid(xs, zs, ys, cut):
    """Bricks on a grid; x = load, y = width, z = thickness; cut open at z = ``cut``."""
    f = rectangle_mesh_from_partitions(xs, zs)
    m = extrude_mesh(Mesh(f.nodes, f.elements, 2), 1.0, len(ys) - 1)
    m.nodes[:, 2] = np.asarray(ys)[np.round(m.nodes[:, 2] * (len(ys) - 1)).astype(int)]
    above = m.nodes[m.elements].mean(axis=1)[:, 1] > cut
    x, el, lo, up = split_interface(m.nodes, m.elements, above)                       # columns here: x, z, y
    return x, el, lo, up, above


# ------------------------------------------------------------------------------------------------- 1. through or along
def strip(ratio, strength, ell=0.06, h=0.03, E=70.0, nu=0.3, G=1e-3):
    """Half of a strip, one element thick in plane strain.  True if the crack runs through the interface."""
    xs = np.unique(np.r_[np.arange(0, 0.45 + 1e-9, h), np.linspace(0.45, 1.5, 9)].round(9))
    x, el, lo, up, above = solid(xs, np.r_[np.arange(0, 0.9 + 1e-9, h), np.linspace(0.9, 1.5, 9)[1:]], [0, h], 0.6)
    law = CohesiveLaw3D(3e3, strength, strength, ratio * G, ratio * G, eta=1.0, viscosity=1e-3)
    p = CrackedLaminateFE3D(x, el, lo, up, law, E, nu, Gc=G / (1 + 0.75 * h / ell), ell=ell, model="AT1")
    left, end = x[:, 0] < 1e-9, x[:, 0] > 1.5 - 1e-9
    p.initialize_crack(left & (x[:, 1] < 0.3 + 1e-9))
    held = np.unique(np.r_[3 * np.flatnonzero(left & (x[:, 1] > 0.3 + 1e-9)), 3 * np.flatnonzero(end), 3 * np.arange(len(x)) + 2,
                           3 * np.flatnonzero(end & (x[:, 1] < 1e-9)) + 1])
    moved, beyond = np.isin(held, 3 * np.flatnonzero(end)), np.zeros(len(x), bool)
    beyond[el[above]] = True
    for v in np.arange(1, 41) * 2.5e-4:
        p.step(held, np.where(moved, v, 0.0))
        if x[left & beyond & (p.d > 0.95), 1].max(initial=0) > 0.8:
            return True
        if p.cracked_area() / h > 0.35:
            return False
    raise RuntimeError("neither through nor along the interface")


RATIOS, STRENGTHS = (0.15, 0.2, 0.25, 0.3, 0.4, 0.6), (0.1, 0.2, 0.3)


def switch(q):
    f = CACHE / ("switch_%g_%g.json" % q)
    if not f.exists():
        f.write_text(json.dumps(strip(*q)))
    return json.loads(f.read_text())


# --------------------------------------------------------------------------------------------------- 2. [0/90]s laminate
H90, H0, WIDTH, LENGTH, NOTCH, ELL, HZ, HX, HY = 0.5, 0.25, 1.2, 2.0, 0.3, 0.08, 0.5 / 12, 0.04, 0.05
GC, GI, STRENGTH = 0.2e-3, 0.1e-3, 0.035                                            # the interface must be weaker than the ply, see below
C0 = orthotropic_solid(140.0, 9.0, 9.0, 5.0, 5.0, 3.0, 0.3, 0.3, 0.45, "x")                 # fibres along the load
C90 = orthotropic_solid(140.0, 9.0, 9.0, 5.0, 5.0, 3.0, 0.3, 0.3, 0.45, "z")                # fibres along the width (third axis of the mesh)
XS = np.unique(np.r_[np.arange(0, 0.32 + 1e-9, HX), 0.32 + 1.68 * np.linspace(0, 1, 9) ** 1.4].round(9))
ZS = np.r_[np.linspace(0, H90, 13), H90 + H0 * np.arange(1, 4) / 3]


def laminate(ys):
    x, el, lo, up, above = solid(XS, ZS, ys, H90)
    law = CohesiveLaw3D(3e3, STRENGTH, STRENGTH, GI, GI, eta=1.0, viscosity=1e-3)
    return x, el, lo, up, above, law


def supports(x, el, above, cracked):
    """Symmetry at x = 0 (except where the crack is) and z = 0; the end moves along x."""
    outer = np.zeros(len(x), bool)
    outer[el[above]] = True
    left, end = x[:, 0] < 1e-9, np.flatnonzero(x[:, 0] > LENGTH - 1e-9)
    held = np.unique(np.r_[3 * np.flatnonzero(left & (outer | ~cracked)), 3 * end, 3 * np.flatnonzero(x[:, 1] < 1e-9) + 1,
                           3 * np.flatnonzero((x[:, 0] > LENGTH - 1e-9) & (x[:, 2] < 1e-9)) + 2])
    return held, np.isin(held, 3 * end), outer


def references():
    """Critical strain of tunnelling and load of delamination (per width of the quarter model)."""
    u, N = [], []
    for broken in (False, True):
        x, el, lo, up, above, law = laminate([0, HY])
        held, moved, _ = supports(x, el, above, np.full(len(x), broken))
        held = np.unique(np.r_[held, 3 * np.arange(len(x)) + 2])                       # steady state in the middle: no strain along y
        moved = np.isin(held, 3 * np.flatnonzero(x[:, 0] > LENGTH - 1e-9))
        f = DelaminationFE3D(x, el, lo, up, law, C=np.stack([C90, C0]), phase=above.astype(int), incompatible=False)
        f.step(held, np.where(moved, 1e-4 * LENGTH, 0.0))
        u.append(0.5 * f.reaction[held[moved]].sum() * 1e-4 * LENGTH / HY / 1e-8)
        N.append(f.reaction[held[moved]].sum() / HY / 1e-4)
    S = [np.linalg.inv(C)[0, 0] for C in (C0, C90)]
    A0 = H0 / S[0]
    return np.sqrt(GC * H90 / (2 * (u[0] - u[1]))), np.sqrt(2 * GI / (1 / A0 - 1 / N[0])), N[0]


def slab(size, length=4.0):
    """Slice of the laminate with a complete ply crack.  Rows: strain, load per width, broken length, length with any damage, stress that the
    most damaged point can still carry / strength."""
    f = CACHE / ("slab_%g.json" % size)
    if not f.exists():
        x, el, lo, up, above = solid(np.linspace(0, length, int(round(length / size)) + 1), ZS, [0, size], H90)
        law = CohesiveLaw3D(3e3, STRENGTH, STRENGTH, GI, GI, eta=1.0)
        left, end = x[:, 0] < 1e-9, np.flatnonzero(x[:, 0] > length - 1e-9)
        outer = np.isin(np.arange(len(x)), el[above])
        held = np.unique(np.r_[3 * np.flatnonzero(left & outer), 3 * end, 3 * np.flatnonzero(x[:, 1] < 1e-9) + 1, 3 * np.arange(len(x)) + 2])
        moved = np.isin(held, 3 * end)
        p, out = DelaminationFE3D(x, el, lo, up, law, C=np.stack([C90, C0]), phase=above.astype(int), incompatible=False), []
        first, last, along = law.t_s / law.K, 2 * GI / STRENGTH, x[lo][:, :, 0]
        for e in np.r_[4e-3, 5e-3, np.arange(5.5e-3, 7.6e-3, 2.5e-4)]:
            p.step(held, np.where(moved, e * length, 0.0))
            s = p.state[0].max()
            out.append([float(e), float(p.reaction[held[moved]].sum() / size), float(along[p.broken].max(initial=0)), float(along[p.damage > 0].max(initial=0)),
                        float(np.clip((last - s) / (last - first), 0, 1))])
        f.write_text(json.dumps(out))
    return np.array(json.loads(f.read_text()))


def run(until):
    """Load steps with a checkpoint after each."""
    done, part = CACHE / "laminate.npz", CACHE / "laminate.part"
    if done.exists():
        return np.load(done)
    if part.exists():
        p, x, held, moved, out, shots = pickle.loads(part.read_bytes())
    else:
        x, el, lo, up, above, law = laminate(np.linspace(0, WIDTH, int(round(WIDTH / HY)) + 1))
        Gc = np.where(above, 100 * GC, GC) / (1 + 0.75 * HX / ELL)
        p = CrackedLaminateFE3D(x, el, lo, up, law, C=np.stack([C90, C0]), phase=above.astype(int), Gc=Gc, ell=ELL, model="AT1")
        held, moved, outer = supports(x, el, above, (x[:, 2] < NOTCH + 1e-9))
        p.initialize_crack((x[:, 0] < 1e-9) & (x[:, 2] < NOTCH + 1e-9) & ~outer)
        p._lu, out, shots, p.start = None, [], [], p.energies()["cracks"]

    def save():
        keep, p._lu = p._lu, None
        part.with_suffix(".new").write_bytes(pickle.dumps((p, x, held, moved, out, shots)))
        part.with_suffix(".new").replace(part)
        p._lu = keep
    for e in np.r_[1e-3, 3e-3, 4e-3, np.arange(5e-3, 8.01e-3, 2.5e-4)][len(out):]:
        while True:                                                             # in pieces, so that long steps can be interrupted too
            if time.time() > until:
                return None
            i = p.step(held, np.where(moved, e * LENGTH, 0.0), max_iter=15)
            p.rounds = getattr(p, "rounds", 0) + i["iterations"]
            if i["converged"]:
                break
            save()
        front = x[(x[:, 0] < 1e-9) & (x[:, 1] < 1e-9) & (p.d > 0.95), 2].max()
        balance = i["elastic"] + i["cracks"] - p.start + i["delamination"]
        out.append([float(e), p.reaction[held[moved]].sum() / WIDTH, float(front), p.cracked_area(), i["work"], balance, i["cracks"] - p.start, i["delamination"], p.rounds])
        shots.append((p.d.copy(), p.damage.copy()))
        print("strain %.3f%%: load %.4f kN/mm, crack at y = %.2f mm, interface broken %.3f mm2, energy kept %.4f, %d rounds, %d jumps"
              % (100 * e, out[-1][1], front, out[-1][3], balance / i["work"], p.rounds, p.jumped), flush=True)
        p.rounds = 0
        save()
    np.savez_compressed(done, x=x, minus=p.minus, steps=np.array(out), d=np.array([a for a, _ in shots]), interface=np.array([b for _, b in shots]))
    part.unlink(missing_ok=True)
    return np.load(done)


def main():
    CACHE.mkdir(exist_ok=True)
    refs = references()
    print("references: tunnelling at strain %.3f%%, delamination at %.4f kN/mm, stiffness %.1f kN/mm" % ((100 * refs[0],) + refs[1:]))
    until = time.time() + float(sys.argv[1]) if len(sys.argv) > 1 else np.inf
    with ProcessPoolExecutor(3) as pool:
        table = dict(zip([(r, s) for s in STRENGTHS for r in RATIOS], pool.map(switch, [(r, s) for s in STRENGTHS for r in RATIOS])))
    for s in STRENGTHS:
        print("interface strength %.1f GPa: " % s + ", ".join("%g %s" % (r, "through" if table[r, s] else "along") for r in RATIOS))
    r = run(until)
    if r is None:
        return
    x, minus, o, shots = r["x"], r["minus"], r["steps"], list(zip(r["d"], r["interface"]))
    worst, d0_df = shots[-1][1].max(), STRENGTH ** 2 / (2 * 3e3 * GI)
    left = (1 - 1 / (1 / d0_df * (1 - worst * (1 - d0_df)))) / (1 - d0_df)                 # traction still carried by the most damaged point / strength
    print("laminate: crack through the width at %.3f%%; interface at %.2f%%: %.2f mm2 broken, most damaged point still carries %.0f%% of the strength; "
          "energy kept %.4f to %.4f" % (100 * o[o[:, 2] > WIDTH - 1e-6][0, 0], 100 * o[-1, 0], o[-1, 3], 100 * left, (o[:, 5] / o[:, 4]).min(), (o[:, 5] / o[:, 4]).max()))
    for size in (0.04, 0.02):
        c = slab(size); b = int(np.argmax(c[:, 2] > 0))
        print("slice, %.2f mm elements: breaks free between %.3f and %.3f%% (%.4f kN/mm), then grows at %.4f kN/mm, %.3f of N_d" % (size, 100 * c[b - 1, 0], 100 * c[b, 0], c[b - 1, 1], c[b, 1], c[b, 1] / refs[1]))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.6), layout="constrained")
    for (q, s), through in table.items():
        ax[0, 0].plot(q, 1000 * s, "o" if through else "s", ms=11, color="#d1495b" if through else "#2a788e",
                      label={(0.6, 0.3): "runs through", (0.15, 0.1): "turns into the interface"}.get((q, s)))
    ax[0, 0].axvspan(0.24, 0.27, color="0.85", label="He & Hutchinson, about 1/4")
    ax[0, 0].set(title="Ply crack arrives at an interface", xlabel="toughness of the interface / of the solid", ylabel="strength of the interface (MPa)", ylim=(50, 350), xlim=(0.1, 0.65))
    ax[0, 0].legend(fontsize=9, loc="upper right")
    ax[0, 1].plot(100 * np.r_[0, o[:, 0]], 1000 * np.r_[0, o[:, 1]], "o-", ms=4, color="#2a788e", label="load, 3-D")
    c = slab(0.02); ax[0, 1].plot(100 * c[:, 0], 1000 * c[:, 1], "s-", ms=4, color="#e8a33d", label="slice with complete ply crack")
    e_t, N_d, A = refs
    ax[0, 1].axvline(100 * e_t, color="#d1495b", ls="--", lw=1.2, label="tunnelling, thin crack")
    ax[0, 1].axhline(1000 * N_d, color="0.4", ls="--", lw=1.2, label="growth of a long delamination")
    ax[0, 1].set(title="[0/90]s laminate, quarter model", xlabel="strain (%)", ylabel="load per width (N/mm)", xlim=(0, None), ylim=(0, None))
    ax[0, 1].legend(fontsize=9, loc="lower right")
    for col, lab, c in ((4, "work of the load", "0.3"), (5, "elastic + cracks + delamination", "#2a788e"), (6, "ply crack", "#d1495b"), (7, "interface", "#e8a33d")):
        ax[0, 2].plot(100 * o[:, 0], 1e3 * o[:, col], "--" if col == 5 else "-", color=c, label=lab)
    ax[0, 2].set(title="Energy balance", xlabel="strain (%)", ylabel="energy (N mm)", xlim=(0, None), ylim=(0, None))
    ax[0, 2].legend(fontsize=9)
    y = x[minus].reshape(-1, 3)
    for a, i, what in ((ax[1, 0], int(np.argmin(abs(o[:, 2] - 0.6))), "crack"), (ax[1, 1], -1, "section"), (ax[1, 2], -1, "interface")):
        d, D = shots[i]
        if what == "crack":
            q = (x[:, 0] < 1e-9) & (x[:, 1] < H90 + 1e-9)
            im = a.tricontourf(x[q, 2], x[q, 1], np.clip(d[q], 0, 0.9999), np.linspace(0, 1, 11), cmap="magma_r")
            a.set(title="Crack plane at %.2f%%: it tunnels across the width" % (100 * o[i, 0]), xlabel="width (mm)", ylabel="thickness of the 90 degree plies (mm)")
        elif what == "section":
            q = abs(x[:, 2] - WIDTH / 2) < 1e-6
            a.scatter(x[q, 0], x[q, 1], c=np.clip(d[q], 0, 1), s=26, cmap="magma_r", vmin=0, vmax=1, marker="s")
            a.axhline(H90, color="#19a7b5", lw=1)
            a.set(title="Section at mid width, %.2f%%: stopped by the 0 degree ply" % (100 * o[i, 0]), xlabel="length (mm)", ylabel="thickness (mm)", xlim=(-0.03, 0.8))
        else:
            gx, gy = np.unique(y[:, 0].round(6)), np.unique(y[:, 2].round(6))
            field = np.zeros((len(gy), len(gx)))
            field[np.searchsorted(gy, y[:, 2].round(6)), np.searchsorted(gx, y[:, 0].round(6))] = D.ravel()
            im = a.pcolormesh(gx, gy, field, cmap="magma_r", vmin=0, vmax=1, shading="nearest")
            a.set(title="Damage of the interface at %.2f%%: nowhere broken yet" % (100 * o[i, 0]), xlabel="length (mm)", ylabel="width (mm)", xlim=(0, 0.8))
    fig.colorbar(im, ax=ax[1], label="damage")
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=100)


if __name__ == "__main__":
    main()
