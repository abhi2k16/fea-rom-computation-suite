# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
run_example.py -- reduced arms and a full interface: what can be reduced when a crack grows?

  python run_example.py            writes delamination_rom.png and prints the tables; finished cases are kept in cache/
  python run_example.py 500        stops after 500 seconds; call it again to continue

Cases: (1) double cantilever beam, 20 mm wide, isotropic, and (2) circular delamination in a clamped plate, both from
fea_engine/examples/delamination_3d.  Full model, condensed arms, POD with two training sets, POD that is trained while it runs, and
a study with 24 interfaces for one set of arms.  Use one thread (OMP_NUM_THREADS=1) for comparable times.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "fea_engine" / "examples" / "delamination_3d"), str(HERE.parents[2] / "fea_engine" / "src"), str(HERE.parents[1] / "src")]
import curved_fronts as cf
from condensed_delamination import CondensedDelamination, PodDelamination
from fea_engine.cohesive_3d import CohesiveLaw3D, DelaminationFE3D
from rom_engine.adaptive_rom import AdaptiveROMController, FixedInterval

CACHE = HERE / "cache"
OPEN = np.linspace(0.1, 4.5, 45)                                               # mm, opening of the beam
PUSH = np.linspace(0.05, 1.65, 33)                                             # mm, deflection of the plate
UNTIL = [np.inf]


class Pause(Exception):
    pass


def beam(size=0.5, layers=2, G=0.28, strength=30.0, a0=25.0, b=20.0, h=1.5):
    """Half of the width.  Returns model, fixed and moved unknowns, their shape, and the factor from half to full."""
    xs = np.unique(np.r_[np.linspace(0, a0 - 3, 12), np.arange(a0 - 3, a0 + 15 + 1e-9, size), np.linspace(a0 + 15, a0 + 30, 7)].round(9))
    ys = np.linspace(0, b / 2, int(round(b / 2 / (2 * size))) + 1)
    x, el, lo, up = cf.solid(xs, ys, 2 * h, layers)
    f = DelaminationFE3D(x, el, lo, up, CohesiveLaw3D(1e5, strength, strength, G, G, eta=1.0, viscosity=0.001), cf.E, cf.NU, cracked=x[lo].mean(axis=1)[:, 0] < a0)
    end, mid = np.flatnonzero(x[:, 0] > xs[-1] - 1e-9), np.flatnonzero(x[:, 1] < 1e-9)
    L, U = (np.unique(s[x[s][:, :, 0] < 1e-9]) for s in (lo, up))
    return f, np.r_[(3 * end[:, None] + np.arange(3)).ravel(), 3 * np.setdiff1d(mid, end) + 1], np.r_[3 * L + 2, 3 * U + 2], np.r_[np.full(len(L), -0.5), np.full(len(U), 0.5)], 2.0


def plate(size=1.0, layers=2, G=0.8, strength=50.0, t=3.0, R=40.0, a0=12.0):
    """Quarter of the clamped plate with a circular delamination, pushed in the middle."""
    xs = np.unique(np.r_[np.arange(0, 26 + 1e-9, size), np.linspace(26, R, 6)].round(9))
    x, el, lo, up = cf.solid(xs, xs, t, layers)
    f = DelaminationFE3D(x, el, lo, up, CohesiveLaw3D(1e5, strength, strength, G, G, eta=1.0, viscosity=0.001), cf.E, cf.NU, cracked=np.hypot(*x[lo].mean(axis=1)[:, :2].T) < a0)
    edge = np.flatnonzero((x[:, :2] > R - 1e-9).any(axis=1))
    sx, sy = (np.setdiff1d(np.flatnonzero(x[:, k] < 1e-9), edge) for k in (0, 1))
    push = np.flatnonzero((x[:, 2] > t - 1e-9) & (np.hypot(x[:, 0], x[:, 1]) < 1.01))
    return f, np.r_[(3 * edge[:, None] + np.arange(3)).ravel(), 3 * sx, 3 * sy + 1], 3 * push + 2, -np.ones(len(push)), 4.0


PROBLEMS = {"beam": (beam, OPEN), "plate": (plate, PUSH)}


def force(f, moved, shape):
    return float(f.reaction[moved] @ shape)


def full(problem, snapshots=False, **kw):
    """Full model, saved after every step so that it can be interrupted."""
    name = "full_%s_%s" % (problem, "_".join("%g" % v for v in kw.values()) or "base")
    done, part = CACHE / (name + ".npz"), CACHE / (name + ".part.npz")
    if done.exists():
        return dict(np.load(done))
    build, values = PROBLEMS[problem]
    f, fixed, moved, shape, factor = build(**kw)
    rows, S = [], []
    if part.exists():
        with np.load(part) as z:
            rows, S = z["rows"].tolist(), list(z["S"].T)
            f.U, f.reaction, f.state, f.jumped = z["U"], z["r"], tuple(z["s%d" % i] for i in range(6)), int(rows[-1][4])
    for v in values[len(rows):]:
        if time.time() > UNTIL[0]:
            raise Pause
        t = time.perf_counter()
        f.step(np.r_[fixed, moved], np.r_[np.zeros(len(fixed)), shape * v])
        rows.append([v, factor * force(f, moved, shape), f.cracked_area() * factor, time.perf_counter() - t, f.jumped]); S.append(f.U.copy())
        np.savez(part, rows=rows, S=np.array(S).T, U=f.U, r=f.reaction, **{"s%d" % i: a for i, a in enumerate(f.state)})
        print("   %s: step %d of %d, %.0f s" % (name, len(rows), len(values), sum(r[3] for r in rows)), flush=True)
    np.savez(done, rows=rows, broken=f.broken.ravel(), unknowns=f.n, U=f.U, **({"S": np.array(S).T} if snapshots else {}))
    part.unlink()
    return dict(np.load(done))


def drive(model, values, factor):
    t, out = time.perf_counter(), []
    for v in values:
        s = time.perf_counter(); P = model.step(v); out.append([v, factor * P, factor * model.cracked_area(), time.perf_counter() - s, model.jumped])
    return np.array(out), time.perf_counter() - t


def stored(name, run):
    f = CACHE / (name + ".json")
    if not f.exists():
        if time.time() > UNTIL[0]:
            raise Pause
        f.write_text(json.dumps(run()))
        print("   " + name, flush=True)
    return json.loads(f.read_text())


def condensed(problem, ahead=2.0, **kw):
    def run():
        build, values = PROBLEMS[problem]
        f, fixed, moved, shape, factor = build(**kw)
        c = CondensedDelamination(f, fixed, moved, shape, ahead)
        rows, t = drive(c, values, factor)
        return dict(rows=rows.tolist(), offline=c.offline, online=t, unknowns=f.n, interface=3 * c.m, largest=c.largest, windows=c.windows, newton=c.newton, repeats=c.repeats, broken=c.broken.tolist())
    return stored("condensed_%s_%s_%s" % (problem, ahead, "_".join("%g" % v for v in kw.values()) or "base"), run)


def pod(modes, trained, G=0.28):
    """Beam: modes from the full run with G = 0.28, all steps or only until the front has grown by about half; used for the toughness ``G``."""
    def run():
        z = full("beam", True, size=0.5, layers=2)
        grown = z["rows"][:, 2] - z["rows"][0, 2]
        k = np.arange(len(OPEN)) if trained == "all" else np.flatnonzero(grown <= 0.5 * grown[-1])
        f, fixed, moved, shape, factor = beam(G=G)
        p = PodDelamination(f, fixed, moved, shape, z["S"][:, k], OPEN[k], modes)
        rows, t = drive(p, OPEN, factor)
        return dict(rows=rows.tolist(), offline=p.offline, online=t, modes=p.modes, singular=p.singular.tolist(), training=len(k))
    return stored("pod_%d_%s_%g" % (modes, trained, G), run)


def adaptive(every, train=8, modes=20):
    """No training run: full steps first, then POD steps, refreshed by one full step after ``every`` reduced ones."""
    def run():
        f, fixed, moved, shape, factor = beam()
        spent = dict(full=0.0, reduced=0.0, build=0.0)

        def full_step(s):
            t = time.perf_counter(); f.step(np.r_[fixed, moved], np.r_[np.zeros(len(fixed)), shape * OPEN[len(s)]]); spent["full"] += time.perf_counter() - t
            return s + [(OPEN[len(s)], factor * force(f, moved, shape), factor * f.cracked_area(), 1)]

        def build(X):
            t = time.perf_counter(); n = X.shape[1]
            p = PodDelamination(f, fixed, moved, shape, X[:-1], X[-1], modes)
            p.a, p.v = p.Phi.T @ (f.U - p.u0 * X[-1, -1])[p.free], X[-1, -1]
            p.d = (p.d0 * p.v + p.B @ p.a).reshape(-1, 3)
            spent["build"] += time.perf_counter() - t

            def reduced(s):
                t = time.perf_counter(); P = p.step(OPEN[len(s)]); spent["reduced"] += time.perf_counter() - t
                u = p.u0 * p.v; u[p.free] += p.Phi @ p.a                          # hand the state back to the full model
                f.U, f.state, f._lu = u, p.state, None
                return s + [(OPEN[len(s)], factor * P, factor * p.cracked_area(), 0)]
            return reduced
        c = AdaptiveROMController(full_step, lambda s: np.r_[f.U, s[-1][0]], build, train_steps=train, refresh_steps=1, policy=FixedInterval(every))
        s = c.run([], len(OPEN))
        return dict(rows=[list(map(float, r)) for r in s], **spent)
    return stored("adaptive_%d_%d_%d" % (every, train, modes), run)


def study():
    """24 interfaces (toughness x strength) for one set of arms; the arms are reduced once."""
    def run():
        first, *rest = beam(); c = CondensedDelamination(first, *rest[:3]); out = []
        for G in (0.15, 0.2, 0.28, 0.4, 0.55, 0.75):
            for s in (15.0, 20.0, 30.0, 40.0):
                m = c.restart(beam(G=G, strength=s)[0]); rows, t = drive(m, OPEN, rest[3])
                out.append([G, s, rows[:, 1].max(), rows[-1, 2], t, m.repeats, m.jumped])
        return dict(rows=out, offline=c.offline)
    return stored("study", run)


def error(rows, ref):
    e = 100 * np.abs(np.array(rows)[:, 1] / ref[:, 1] - 1)
    return e.max(), np.median(e), e[-1]


def groups(v=2.6):
    """The groups of node pairs of the beam at the opening ``v``: position, 0 = dropped, 1 = window, 2 = spring."""
    def run():
        f, fixed, moved, shape, _ = beam(); c = CondensedDelamination(f, fixed, moved, shape)
        for q in OPEN[OPEN <= v + 1e-9]:
            c.step(q)
        gone, window, _ = c._choose()
        return dict(xy=c.xy[:, :2].tolist(), kind=np.where(gone, 0, np.where(window, 1, 2)).tolist())
    return stored("groups", run)


def compute():
    for ahead in (2.0, 4.0, None):
        condensed("beam", ahead)
    for kw in (dict(size=0.75, layers=2), dict(size=0.5, layers=4), dict(size=0.375, layers=2), dict(size=0.375, layers=4), dict(size=0.3, layers=2)):
        condensed("beam", 2.0, **kw)
    condensed("plate", 2.0); study(); groups()
    full("beam", True, size=0.5, layers=2); full("beam", False, size=0.5, layers=2, G=0.4)
    for t in ("all", "half"):
        for m in (5, 10, 20, 40):
            pod(m, t)
    for m in (10, 20, 40):
        pod(m, "all", 0.4)
    for e in (1, 2, 4):
        adaptive(e)
    full("plate"); full("beam", size=0.75, layers=2); full("beam", size=0.5, layers=4); full("beam", size=0.375, layers=2)


def report():
    """Tables: what was compared, time, error."""
    pairs = [("beam, 0.75 mm", condensed("beam", 2.0, size=0.75, layers=2), full("beam", size=0.75, layers=2)), ("beam, 0.5 mm", condensed("beam", 2.0), full("beam", size=0.5, layers=2)),
             ("beam, 0.5 mm, 4 layers", condensed("beam", 2.0, size=0.5, layers=4), full("beam", size=0.5, layers=4)), ("beam, 0.375 mm", condensed("beam", 2.0, size=0.375, layers=2), full("beam", size=0.375, layers=2)),
             ("plate, 1 mm", condensed("plate", 2.0), full("plate"))]
    print("condensed arms: unknowns, of the interface, largest window; seconds full, prepare, run; speed-up; load error (%) largest / median / end; jumps full, condensed")
    for n, c, f in pairs:
        T = f["rows"][:, 3].sum(); e = error(c["rows"], f["rows"])
        print("  %-24s %6d %5d %4d   %4.0f %5.1f %5.1f  x%-3.0f  %.1e / %.1e / %.1e   %d %d   same broken points: %s" % (n, c["unknowns"], c["interface"], c["largest"], T, c["offline"], c["online"], T / (c["offline"] + c["online"]),
              *e, f["rows"][-1, 4], c["rows"][-1][4], bool((np.array(c["broken"]) == f["broken"]).all())))
    ref, other = full("beam", True, size=0.5, layers=2)["rows"], full("beam", size=0.5, layers=2, G=0.4)["rows"]
    print("POD of the beam, 0.5 mm: load error (%) largest / median / end")
    for label, trained, G, q in (("same run, all steps", "all", 0.28, ref), ("first half of the growth", "half", 0.28, ref), ("other toughness, 0.40", "all", 0.4, other)):
        for m in (5, 10, 20, 40) if G < 0.3 else (10, 20, 40):
            p = pod(m, trained, G); print("  %-26s %2d modes  %5.1f / %.2g / %.2g   %4.1f s" % ((label, p["modes"]) + error(p["rows"], q) + (p["offline"] + p["online"],)))
    for e in (1, 2, 4):
        a = adaptive(e); print("  trained while running, one full step after %d reduced: %d of 45 full, error %.1f / %.2g / %.2g, %.0f s" % ((e, sum(r[3] for r in a["rows"])) + error(a["rows"], ref) + (a["full"] + a["reduced"] + a["build"],)))
    s = study(); print("study: 24 interfaces, arms reduced once in %.1f s, all runs %.0f s" % (s["offline"], sum(r[4] for r in s["rows"])))


def draw():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, RED, GOLD, GREY = "#2a788e", "#d1495b", "#e8a33d", "0.45"
    fig, ax = plt.subplots(2, 3, figsize=(14.5, 8.4), layout="constrained"); a = ax[0, 0]
    ref = full("beam", True, size=0.5, layers=2)["rows"]; c = np.array(condensed("beam", 2.0)["rows"])
    a.plot(ref[:, 0], ref[:, 1], "o", ms=5, mfc="none", color="k", label="full model")
    for r, lab, col, ls in ((c, "arms condensed", BLUE, "-"), (np.array(pod(20, "all")["rows"]), "20 POD modes, trained on all steps", GOLD, "--"), (np.array(pod(20, "half")["rows"]), "20 POD modes, trained on half the growth", RED, "--")):
        a.plot(r[:, 0], r[:, 1], ls, color=col, label=lab)
    a.set(title="Beam, 20 mm wide", xlabel="opening (mm)", ylabel="load (N)", ylim=(0, None)); a.legend(fontsize=9, loc="lower right")
    a, g = ax[0, 1], groups(); x, k = np.array(g["xy"]), np.array(g["kind"])
    for i, (lab, col) in enumerate((("broken: dropped", "0.8"), ("window: Newton's method", RED), ("intact: springs, eliminated", BLUE))):
        a.plot(*x[k == i].T, "s", ms=3.5, color=col, label="%s (%d)" % (lab, (k == i).sum()))
    a.set(title="Node pairs of the interface, opening 2.6 mm", xlabel="along the beam (mm)", ylabel="across, from the middle (mm)", ylim=(-0.5, 14)); a.legend(fontsize=9, loc="upper left")
    a = ax[0, 2]; names = (("beam\n0.75 mm", "beam", dict(size=0.75, layers=2)), ("beam\n0.5 mm", "beam", dict(size=0.5, layers=2)), ("beam\n4 layers", "beam", dict(size=0.5, layers=4)), ("beam\n0.375 mm", "beam", dict(size=0.375, layers=2)), ("plate\n1 mm", "plate", {}))
    for i, (_, p, kw) in enumerate(names):
        q = condensed(p, 2.0, **({} if kw == dict(size=0.5, layers=2) else kw)); T = full(p, **kw)["rows"][:, 3].sum(); s = q["offline"] + q["online"]
        a.bar(i - 0.2, T, 0.38, color="0.7", label="full" if i == 0 else None); a.bar(i + 0.2, s, 0.38, color=BLUE, label="condensed, preparation included" if i == 0 else None); a.text(i + 0.2, s * 1.1, "x%.0f" % (T / s), ha="center", fontsize=10)
    a.set_xticks(range(5), [n[0] for n in names]); a.set(yscale="log", ylabel="seconds, one thread", title="Time", ylim=(1, 3000)); a.legend(fontsize=9)
    a = ax[1, 0]; f, q = full("plate")["rows"], np.array(condensed("plate", 2.0)["rows"]); a.plot(f[:, 0], f[:, 1], "o", ms=5, mfc="none", color="k", label="full model"); a.plot(q[:, 0], q[:, 1], color=BLUE, label="arms condensed"); a.set(title="Plate with a circular delamination", xlabel="deflection (mm)", ylabel="load (N)"); a.legend(fontsize=9)
    a = ax[1, 1]; other = full("beam", size=0.5, layers=2, G=0.4)["rows"]
    for lab, tr, G, rf, ms, col in (("the training run itself", "all", 0.28, ref, (5, 10, 20, 40), GOLD), ("other toughness", "all", 0.4, other, (10, 20, 40), BLUE), ("trained on half the growth", "half", 0.28, ref, (5, 10, 20, 40), RED)):
        a.semilogy(ms, [error(pod(m, tr, G)["rows"], rf)[0] for m in ms], "o-", color=col, label=lab)
    a.set(title="POD of the beam", xlabel="modes", ylabel="largest error of the load (%)"); a.legend(fontsize=9)
    a = ax[1, 2]; r = np.array(study()["rows"])
    for s, col in zip(np.unique(r[:, 1]), (GREY, GOLD, BLUE, RED)):
        z = r[r[:, 1] == s]; a.plot(z[:, 0], z[:, 2], "o-", color=col, label="strength %.0f MPa" % s)
    a.set(title="24 interfaces, arms reduced once", xlabel="toughness (N/mm)", ylabel="largest load (N)"); a.legend(fontsize=9)
    fig.savefig(HERE / "delamination_rom.png", dpi=110)


def main():
    CACHE.mkdir(exist_ok=True)
    if len(sys.argv) > 1:
        UNTIL[0] = time.time() + float(sys.argv[1])
    try:
        compute()
    except Pause:
        print("time is up; call again to continue")
        return
    report(); draw()


if __name__ == "__main__":
    main()
