# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""POD with empirical cubature against self-consistent clustering analysis (SCA) on the 60-fibre cell of Liu et al. (2016).

Both are measured against the same full cell (element size 0.3 fibre radii): five load paths, none used for training, the
last one 60 % beyond the training range.  The POD model is trained on nine straight strain paths on the same mesh; SCA needs
elastic solutions only.

Run: ``python compare_liu2016.py``.  The first run takes about 40 minutes on 4 cores and needs 4 GB of memory.  Full runs and results
are kept in the temporary folder, so a run that is stopped continues where it was.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from fea_engine.material import D_solid3d
from rom_engine import ClusteringCell, ReducedCell, cell_snapshots

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import clustering_cell_liu2016 as sca                                         # noqa: E402
import reduced_cell_liu2016 as pod                                            # noqa: E402
from reduced_cell_liu2016 import liu                                          # noqa: E402

from fea_engine import ViscoplasticCell                                       # noqa: E402

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

BEYOND = "beyond the training range"
NAMES = sca.NAMES + [BEYOND]
TIMES = dict(sca.TIMES)
TIMES[BEYOND] = sca.SHORT
LOADS = {name: pod.TESTS[name][1] for name in sca.NAMES}
LOADS[BEYOND] = lambda t: [0.08 * t, np.nan, 0, np.nan, 0, 0]               # uniaxial tension; training stops at 0.05

POD_SIZES = [(20, 100), (30, 200), (50, 400)]                                # modes, points
SCA_SIZES = [(rule, size) for rule in ("regression", "shear") for size in ((16, 8), (64, 32), (128, 64))]
IN_PLANE = [0, 1, 3]


def stored(name):
    return os.path.join(tempfile.gettempdir(), "compare_liu2016_%s.npz" % name.replace(" ", "_"))


def new_cell():
    mesh, phase = liu.mesh(sca.H_REFERENCE)
    cell = ViscoplasticCell(mesh, [sca.matrix_material(), liu.FIBRE], phase)
    cell.max_strain = 5.0
    return cell


def training_run(k):
    path = stored("training_%d" % k)
    if not os.path.exists(path):
        cell, start = new_cell(), time.time()
        W, S = cell_snapshots(cell, pod.TRAIN_TIMES, strain=pod.training_load(k))
        np.savez(path, W=W, S=S, seconds=time.time() - start)
        print("training run %d done" % k, flush=True)
    return path


def reference(name):
    if name != BEYOND:
        return dict(np.load(sca.reference(name)))
    path = stored("reference_beyond")
    if not os.path.exists(path):
        cell, start = new_cell(), time.time()
        strain, stress = cell.run(TIMES[name], strain=LOADS[name])
        np.savez(path, strain=strain, stress=stress, seconds=time.time() - start)
    return dict(np.load(path))


def measure(model, ref):
    """``(errors, online seconds, stresses)`` of a reduced model on the five paths."""
    errors, seconds, curves = [], [], {}
    for name in NAMES:
        model.reset()
        start = time.time()
        stress = model.run(TIMES[name], strain=LOADS[name])[1]
        seconds.append(time.time() - start)
        full = ref[name]["stress"][:, IN_PLANE]
        errors.append(np.abs(stress[:, IN_PLANE] - full).max() / np.abs(full).max())
        curves[name] = stress
    return errors, seconds, curves


def save(label, setup, errors, seconds, curves):
    np.savez(stored(label), setup=setup, errors=errors, seconds=seconds, **{n.replace(" ", "_"): curves[n] for n in NAMES})
    print("%-28s set-up %6.0f s; " % (label, setup)
          + "; ".join("%s %.2f %% %.1f s" % (n, 100 * e, s) for n, e, s in zip(NAMES, errors, seconds)), flush=True)


def run_pod(ref):
    todo = [s for s in POD_SIZES if not os.path.exists(stored("POD %d modes %d points" % s))]
    if not todo:
        return
    data = [np.load(training_run(k)) for k in range(len(pod.DIRECTIONS))]
    training = sum(float(d["seconds"]) for d in data)
    W = np.hstack([d["W"] for d in data])
    S = np.concatenate([d["S"] for d in data])
    for modes, points in todo:
        start = time.time()
        # the largest model trains its cubature on 25 stress modes instead of 40: with 40 it needs more than 3 GB
        model = ReducedCell(new_cell(), W, S, n_modes=modes, n_points=points, stress_modes=25 if points > 200 else 40)
        save("POD %d modes %d points" % (modes, points), training + time.time() - start, *measure(model, ref))


def run_sca(ref):
    phase = sca.image()
    for rule, size in SCA_SIZES:
        label = "SCA %s %d+%d" % ((rule,) + size)
        if not os.path.exists(stored(label)):
            start = time.time()
            model = ClusteringCell(phase, [sca.matrix_material(), D_solid3d(liu.FIBRE)], list(size), reference=rule)
            setup = time.time() - start
            save(label, setup, *measure(model, ref))


def report(ref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    full = float(np.mean([float(ref[n]["seconds"]) for n in NAMES]))
    labels = ["POD %d modes %d points" % s for s in POD_SIZES] + ["SCA %s %d+%d" % ((r,) + s) for r, s in SCA_SIZES]
    res = {name: dict(np.load(stored(name))) for name in labels}
    print("\nfull cell: %.0f s per path on average" % full)
    print("%-28s %8s %9s %9s %9s %11s" % ("model", "set-up s", "worst in", "beyond", "online s", "pays after"))
    for name in labels:
        r = res[name]
        online = float(r["seconds"].mean())
        print("%-28s %8.0f %8.1f%% %8.1f%% %9.2f %8.1f paths" % (name, r["setup"], 100 * r["errors"][:-1].max(), 100 * r["errors"][-1],
                                                                online, float(r["setup"]) / (full - online)))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for name in labels:
        r = res[name]
        kind = name.split()[0] if name.startswith("POD") else " ".join(name.split()[:2])
        style = {"POD": ("o", "C0"), "SCA regression": ("s", "C1"), "SCA shear": ("^", "C2")}[kind]
        ax[0].plot(r["seconds"].mean(), 100 * r["errors"][:-1].max(), style[0], color=style[1], ms=8,
                   label=kind if kind not in ax[0].get_legend_handles_labels()[1] else None)
    ax[0].set(xscale="log", yscale="log", xlabel="online seconds per path", ylabel="worst error, paths in range (%)",
              title="Accuracy against speed")
    ax[0].legend()
    paths_run = np.arange(1, 101)
    ax[1].plot(paths_run, paths_run * full / 60, "k", label="full cell")
    for name, colour in (("POD 30 modes 200 points", "C0"), ("SCA shear 64+32", "C2")):
        r = res[name]
        ax[1].plot(paths_run, (float(r["setup"]) + paths_run * r["seconds"].mean()) / 60, color=colour, label=name)
    ax[1].set(xscale="log", yscale="log", xlabel="number of load paths", ylabel="total minutes", title="Total cost with set-up")
    ax[1].legend(fontsize=8)
    strain = np.r_[0, ref[BEYOND]["strain"][:, 0]]
    ax[2].plot(strain, np.r_[0, ref[BEYOND]["stress"][:, 0]], "k", lw=2.5, label="full")
    for name, colour, line in (("POD 30 modes 200 points", "C0", "--"), ("SCA shear 64+32", "C2", ":"),
                               ("SCA regression 64+32", "C1", "-.")):
        ax[2].plot(strain, np.r_[0, res[name][BEYOND.replace(" ", "_")][:, 0]], line, color=colour, lw=1.8, label=name)
    ax[2].axvline(0.05, color="0.7", lw=1)
    ax[2].set(xlabel=r"$\varepsilon_{11}$", ylabel="stress (MPa)", title="Beyond the training range (grey line)")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.splitext(os.path.abspath(__file__))[0] + ".png", dpi=130)


def main():
    with ProcessPoolExecutor(min(3, os.cpu_count() or 1)) as pool:
        list(pool.map(training_run, range(len(pod.DIRECTIONS))))
        ref = dict(zip(NAMES, pool.map(reference, NAMES)))
    run_sca(ref)
    run_pod(ref)
    report(ref)


if __name__ == "__main__":
    main()
