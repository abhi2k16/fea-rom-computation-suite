# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Reduced model (POD and empirical cubature) of the 60-fibre cell of Liu, Bessa & Liu (2016), linear hardening.

Training: nine straight strain paths in (eps11, eps22, gamma12), monotonic.  Test: four paths that are not among them, with
free stresses, unloading and a change of direction.  The cell is the one of
``fea_engine/examples/unit_cell/liu2016_fibre_cell.py``; element size 0.45 fibre radii.

Run: ``python reduced_cell_liu2016.py``.  The full runs (about 12 minutes on 4 cores, 3 GB of memory) are kept in the temporary folder and
reused the next time.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from rom_engine import ReducedCell, cell_snapshots

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "fea_engine", "examples", "unit_cell"))
import liu2016_fibre_cell as liu                                              # noqa: E402

from fea_engine import ViscoplasticCell, ViscoplasticMaterial                 # noqa: E402

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

H = 0.45
A = 0.05
nan = np.nan
DIRECTIONS = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (0, 1, 1), (1, 0, -1), (0, 1, -1)]
TRAIN_TIMES = np.array([.04, .08, .12, .16, .22, .3, .4, .5, .62, .74, .87, 1.0])


def training_load(k):
    d = A * np.array(DIRECTIONS[k], float) / np.linalg.norm(DIRECTIONS[k])
    return lambda t: [d[0] * t, d[1] * t, 0, d[2] * t, 0, 0]


def pieces(t, corners):
    """Piecewise linear history through ``corners``, one per unit of time."""
    c = np.array(corners, float)
    return float(np.interp(t, np.arange(len(c)), c))


TESTS = {
    "uniaxial tension": (np.linspace(0, 1, 26)[1:], lambda t: [A * t, nan, 0, nan, 0, 0]),
    "pure shear": (np.linspace(0, 1, 26)[1:], lambda t: [nan, nan, 0, A * t, 0, 0]),
    "load and unload": (np.linspace(0, 2, 33)[1:], lambda t: [pieces(t, [0, .03, 0]), nan, 0, nan, 0, 0]),
    "change of direction": (np.linspace(0, 3, 37)[1:],
                            lambda t: [pieces(t, [0, .03, .03, 0]), nan, 0, pieces(t, [0, 0, .03, 0]), 0, 0]),
}


def make():
    mesh, phase = liu.mesh(H)
    matrix = ViscoplasticMaterial(E=liu.MATRIX.E, nu=liu.MATRIX.nu, curve=liu.LAWS["linear"])
    cell = ViscoplasticCell(mesh, [matrix, liu.FIBRE], phase)
    cell.max_strain = 5.0
    return cell


def full_run(name):
    """One full run, stored: ``name`` is a training number or a test name."""
    path = os.path.join(tempfile.gettempdir(), "reduced_cell_liu2016_%s.npz" % str(name).replace(" ", "_"))
    if not os.path.exists(path):
        cell = make()
        start = time.time()
        if isinstance(name, int):
            W, S = cell_snapshots(cell, TRAIN_TIMES, strain=training_load(name))
            np.savez(path, W=W, S=S, seconds=time.time() - start)
        else:
            times, load = TESTS[name]
            strain, stress = cell.run(times, strain=load)
            np.savez(path, strain=strain, stress=stress, seconds=time.time() - start)
    return path


def errors(rom, reference, name):
    """Largest stress error over the in-plane components, relative to the largest stress of the path; and the online time."""
    times, load = TESTS[name]
    start = time.time()
    strain, stress = rom.run(times, strain=load)
    seconds = time.time() - start
    ref = reference["stress"][:, [0, 1, 3]]
    return np.abs(stress[:, [0, 1, 3]] - ref).max() / np.abs(ref).max(), seconds, stress


def main(sizes=((10, 50), (20, 100), (30, 200), (50, 400))):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        paths = dict(enumerate(pool.map(full_run, range(len(DIRECTIONS)))))
    paths.update({name: full_run(name) for name in TESTS})                     # one at a time: their time is compared
    data = [np.load(paths[k]) for k in range(len(DIRECTIONS))]
    W = np.hstack([d["W"] for d in data])
    S = np.concatenate([d["S"] for d in data])
    ref = {name: np.load(paths[name]) for name in TESTS}
    full_seconds = {name: float(ref[name]["seconds"]) for name in TESTS}
    table, curves = [], {}
    for modes, points in sizes:
        start = time.time()
        rom0 = ReducedCell(make(), W, S, n_modes=modes, n_points=points)
        fit = time.time() - start
        row = [rom0.n_modes, rom0.n_points]
        for name in TESTS:
            rom0.reset()
            err, seconds, stress = errors(rom0, ref[name], name)
            row += [err, full_seconds[name] / seconds]
            curves[name, modes] = stress
        table.append(row)
        print("%3d modes %4d points (fit %.0f s): " % (row[0], row[1], fit)
              + "; ".join("%s %.2f %% x%.0f" % (n, 100 * row[2 + 2 * i], row[3 + 2 * i]) for i, n in enumerate(TESTS)), flush=True)
    print("full run, seconds: " + "; ".join("%s %.0f" % (n, full_seconds[n]) for n in TESTS))
    print("training: %.0f s of full runs on %d paths" % (sum(float(d["seconds"]) for d in data), len(data)))

    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    shown = sizes[1][0], sizes[-1][0]
    for a, name in zip(ax, TESTS):
        i = 3 if name == "pure shear" else 0
        strain = ref[name]["strain"][:, i]
        a.plot(np.r_[0, strain], np.r_[0, ref[name]["stress"][:, i]], "k", lw=2.5, label="full")
        for modes, style in zip(shown, ("--", ":")):
            j = [s[0] for s in sizes].index(modes)
            a.plot(np.r_[0, strain], np.r_[0, curves[name, modes][:, i]], style, lw=1.8,
                   label="%d modes, %d points" % tuple(table[j][:2]))
        a.set(title=name, xlabel=r"$\gamma_{12}$" if i == 3 else r"$\varepsilon_{11}$")
        a.legend(fontsize=8)
    ax[0].set_ylabel("stress (MPa)")
    fig.tight_layout()
    fig.savefig(os.path.splitext(os.path.abspath(__file__))[0] + ".png", dpi=130)


if __name__ == "__main__":
    main()
