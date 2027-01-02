# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Self-consistent clustering analysis (SCA) of the 60-fibre cell of Liu, Bessa & Liu (2016), linear hardening.

The four load paths of ``reduced_cell_liu2016.py``, none of which is used to set the model up (SCA needs elastic solutions
only).  The reference is the full finite element cell with element size 0.3 fibre radii, which agrees with the article's own
full solution to about 1 %.

Run: ``python clustering_cell_liu2016.py``.  The four full runs take about 25 minutes on 2 cores the first time; they are kept
in the temporary folder.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from fea_engine.material import D_solid3d
from rom_engine import ClusteringCell

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reduced_cell_liu2016 as paths                                          # noqa: E402  (also adds the fea_engine example)
from reduced_cell_liu2016 import liu                                          # noqa: E402

from fea_engine import ViscoplasticCell, ViscoplasticMaterial                 # noqa: E402

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

H_REFERENCE = 0.3
PIXELS = 255
SIZES = [(1, 1), (16, 8), (64, 32), (128, 64)]                                # clusters in matrix and fibres
NAMES = list(paths.TESTS)
SHORT = np.linspace(0, 1, 26)[1:][[0, 1, 2, 3, 4, 6, 8, 11, 14, 17, 20, 24]]
TIMES = {"uniaxial tension": SHORT, "pure shear": SHORT,
         "load and unload": paths.TESTS["load and unload"][0][1::2],
         "change of direction": paths.TESTS["change of direction"][0][1::2]}


def image(n=PIXELS):
    """Phase of each pixel (0 matrix, 1 fibre), axis 0 along x."""
    centres = np.loadtxt(os.path.join(liu.DATA, "liu2016_fibre_centres.csv"), delimiter=",", skiprows=3)
    x = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    radius2 = 0.30 / (len(centres) * np.pi)
    phase = np.zeros((n, n), int)
    for cx, cy in centres:
        phase[((X - cx + 0.5) % 1 - 0.5) ** 2 + ((Y - cy + 0.5) % 1 - 0.5) ** 2 <= radius2] = 1
    return phase


def matrix_material():
    return ViscoplasticMaterial(E=liu.MATRIX.E, nu=liu.MATRIX.nu, curve=liu.LAWS["linear"])


def reference(name):
    """The full run on the fine mesh, stored."""
    path = os.path.join(tempfile.gettempdir(), "clustering_cell_liu2016_%s.npz" % name.replace(" ", "_"))
    if not os.path.exists(path):
        mesh, phase = liu.mesh(H_REFERENCE)
        cell = ViscoplasticCell(mesh, [matrix_material(), liu.FIBRE], phase)
        cell.max_strain = 5.0
        start = time.time()
        strain, stress = cell.run(TIMES[name], strain=paths.TESTS[name][1])
        np.savez(path, strain=strain, stress=stress, seconds=time.time() - start)
    return path


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with ProcessPoolExecutor(min(2, os.cpu_count() or 1)) as pool:
        ref = {name: dict(np.load(path)) for name, path in zip(NAMES, pool.map(reference, NAMES))}
    phase, curves = image(), {}
    for rule, size in [(r, s) for r in ("regression", "shear") for s in SIZES]:
        start = time.time()
        cell = ClusteringCell(phase, [matrix_material(), D_solid3d(liu.FIBRE)], list(size), reference=rule)
        offline = time.time() - start
        line = []
        for name in NAMES:
            cell.reset()
            start = time.time()
            strain, stress = cell.run(TIMES[name], strain=paths.TESTS[name][1])
            seconds = time.time() - start
            full = ref[name]["stress"][:, [0, 1, 3]]
            error = np.abs(stress[:, [0, 1, 3]] - full).max() / np.abs(full).max()
            line.append("%s %.2f %% %.1f s" % (name, 100 * error, seconds))
            curves[rule, size, name] = stress
        print("%-10s clusters %d + %d (offline %.0f s): " % ((rule,) + size + (offline,)) + "; ".join(line), flush=True)
    print("full run, seconds: " + "; ".join("%s %.0f" % (n, float(ref[n]["seconds"])) for n in NAMES))

    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    for a, name in zip(ax, NAMES):
        i = 3 if name == "pure shear" else 0
        strain = np.r_[0, ref[name]["strain"][:, i]]
        a.plot(strain, np.r_[0, ref[name]["stress"][:, i]], "k", lw=2.5, label="full")
        for rule, size, style in (("regression", SIZES[-1], "--"), ("shear", SIZES[1], "-."), ("shear", SIZES[-1], ":")):
            a.plot(strain, np.r_[0, curves[rule, size, name][:, i]], style, lw=1.8, label="%s, %d + %d" % ((rule,) + size))
        a.set(title=name, xlabel=r"$\gamma_{12}$" if i == 3 else r"$\varepsilon_{11}$")
        a.legend(fontsize=8)
    ax[0].set_ylabel("stress (MPa)")
    fig.tight_layout()
    fig.savefig(os.path.splitext(os.path.abspath(__file__))[0] + ".png", dpi=130)


if __name__ == "__main__":
    main()
