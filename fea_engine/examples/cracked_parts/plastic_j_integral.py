# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""J of a deeply notched bar in bending, with plasticity, in two independent ways.

    python plastic_j_integral.py          (about a minute)

Bar of width 50 mm with a crack of 25 mm, plane strain, steel with yield stress 400 MPa and linear hardening.  The moment grows from zero.

1. ``j_integral_plastic``: domain integral of the stress and strain fields around the tip.
2. From the moment and the rotation of the ends, as in a test: J = K**2 / E' + 2 A_pl / (B b), with A_pl the plastic part of the area
   under the moment-rotation curve of the crack and b the uncracked width.  The rotation of the crack is the rotation of the cracked bar
   minus that of the same bar without a crack.

K from linear elasticity alone falls behind as soon as the section beside the crack yields.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src")]
from fea_engine.fracture import j_integral_plastic, to_quadratic_mesh  # noqa: E402
from fea_engine.viscoplasticity import ViscoplasticMaterial, ViscoplasticStructure  # noqa: E402

E, NU, SY, HARD = 200000.0, 0.3, 400.0, 2000.0
W, H, A = 50.0, 100.0, 25.0                     # width, half length, crack length (mm)
RINGS = [(5, 9), (9, 14), (14, 20)]


def _grid(length, fine, coarse, ratio=1.25):
    """Points from 0 to ``length``, spacing ``fine`` at 0, growing to ``coarse``."""
    x = [0.0]
    while x[-1] < length - 1e-9:
        x.append(min(length, x[-1] + min(coarse, fine + (ratio - 1) * x[-1])))
    return np.array(x)


def mesh(fine=0.6, coarse=4.0):
    """Quad8 mesh of one half of the bar, 0 <= x <= W, 0 <= y <= H; the crack is 0 <= x < A on y = 0, fine at its tip."""
    xs = np.r_[A - _grid(A, fine, coarse)[::-1][:-1], A + _grid(W - A, fine, coarse)]
    ys = _grid(H, fine, coarse)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    n = np.arange(X.size).reshape(X.shape)
    quads = np.stack([n[:-1, :-1], n[1:, :-1], n[1:, 1:], n[:-1, 1:]], axis=-1).reshape(-1, 4)
    return to_quadratic_mesh(np.column_stack([X.ravel(), Y.ravel()]), quads)


def bend(peak_stress, steps, cracked=True, fine=0.6):
    """Bend the bar up to the moment whose elastic surface stress without crack is ``peak_stress``.

    Returns (structure, moment, rotation of one end) with one entry per step, starting at zero; moment per unit thickness."""
    nodes, el = mesh(fine)
    base = np.flatnonzero((np.abs(nodes[:, 1]) < 1e-9) & (nodes[:, 0] >= (A - 1e-9 if cracked else 0.0)))
    pin = base[np.argmax(nodes[base, 0])]
    s = ViscoplasticStructure((nodes, el), [ViscoplasticMaterial(E, NU, sigma_y=SY, H=HARD)], np.r_[2 * base + 1, 2 * pin], quad_order=2)
    top = np.flatnonzero(np.abs(nodes[:, 1] - H) < 1e-9)
    top = top[np.argsort(nodes[top, 0])]
    unit = np.zeros(2 * len(nodes))                         # forces of a linear traction with surface value 1: a pure moment
    g, w = np.polynomial.legendre.leggauss(3)
    for k in range(0, len(top) - 2, 2):
        ids = top[k:k + 3]
        x0, x1 = nodes[ids[0], 0], nodes[ids[2], 0]
        for s_, w_ in zip(g, w):
            shape = np.array([s_ * (s_ - 1) / 2, 1 - s_ * s_, s_ * (s_ + 1) / 2])
            unit[2 * ids + 1] += shape * (W / 2 - (x0 + x1) / 2 - s_ * (x1 - x0) / 2) / (W / 2) * w_ * (x1 - x0) / 2
    M1 = W ** 2 / 6
    rotation = [0.0]
    for k in range(1, steps + 1):
        s.step(1.0, force=unit * peak_stress * k / steps)
        rotation.append(unit @ s.u / M1)
    return s, M1 * peak_stress * np.linspace(0, 1, steps + 1), np.array(rotation)


def k_bend(moment):
    """K of an edge crack in a strip in pure bending (Brown & Srawley), for a/W <= 0.6."""
    x = A / W
    return 6 * moment / W ** 2 * np.sqrt(np.pi * A) * np.polyval([14.0, -13.08, 7.33, -1.40, 1.122], x)


def from_test_record(moment, crack_rotation):
    """J = K**2 / E' + 2 A_pl / (B b) for every load step; ``crack_rotation`` is the total of both ends."""
    area = np.r_[0.0, np.cumsum(0.5 * (moment[1:] + moment[:-1]) * np.diff(crack_rotation))]
    plastic = area - 0.5 * moment ** 2 * crack_rotation[1] / moment[1]
    return k_bend(moment) ** 2 * (1 - NU ** 2) / E + 2 * plastic / (W - A)


def study(peak_stress=200.0, steps=40, points=(8, 16, 24, 28, 32, 36, 40)):
    """(moment at ``points``, J of the field there, J from the record, J of linear elasticity, last PlasticJResult)."""
    _, M, cracked = bend(peak_stress, steps)
    _, _, whole = bend(peak_stress, steps, cracked=False)
    record = from_test_record(M, 2 * (cracked - whole))
    field = []
    for p in points:
        s, _, _ = bend(peak_stress * p / steps, p)
        r = j_integral_plastic(s, (A, 0), RINGS, half=True)
        field.append(r.J)
    i = list(points)
    return M[i], np.array(field), record[i], k_bend(M[i]) ** 2 * (1 - NU ** 2) / E, r


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    M, field, record, elastic, last = study()
    print("moment (N mm/mm)    J field    J from moment-rotation    J linear elastic   (N/mm)")
    for row in zip(M, field, record, elastic):
        print("%14.0f %11.3f %16.3f %20.3f" % row)
    print("rings at the largest load:", ", ".join("%.4f" % q for q in last.rings), " plastic zone reaches %.1f mm" % last.plastic_radius)
    fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
    ax.plot(M / 1000, record, "k", label="from moment and rotation")
    ax.plot(M / 1000, field, "o", color="tab:red", label="j_integral_plastic")
    ax.plot(M / 1000, elastic, "--", color="0.5", label="linear elasticity, K$^2$/E'")
    ax.set(xlabel="moment per thickness (kN mm/mm)", ylabel="J (N/mm)", title="notched bar in bending, plane strain")
    ax.legend()
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=130)


if __name__ == "__main__":
    main()
