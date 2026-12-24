# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
run_validation.py -- the viscoelastic and viscoplastic models against tests on a real epoxy (Guedes & Morais 2025).

  python run_validation.py          compare with the stored parameters, writes epoxy_validation.png      (~15 s)
  python run_validation.py --fit    calibrate again on the three calibration tests first                 (~6 min)

Calibration uses three tests: creep at 6 and 24 MPa for 300 s and a pull at 0.01 per s.  The other seven are predictions.
See README.md for the findings and for how the measured curves were obtained.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from fea_engine import MaxwellMaterial, ViscoelasticCell, ViscoplasticCell, ViscoplasticMaterial
from fea_engine.mesh import rectangle_mesh
from published_models import norton_bailey_steps, rabotnov, schapery_creep, schapery_relaxation

POINT = rectangle_mesh(1, 1, 1, 1)
NU = 0.35                                                                      # assumed; it does not affect uniaxial tests
# linear viscoelastic: sudden modulus (GPa), fraction lost per decade of time from 0.1 s to 1e7 s
LINEAR = (2.521, 0.01364)
# viscoplastic without yield stress: E (GPa), K (MPa s^(1/n)), n, two back-stresses C (GPa), gamma
VISCOPLASTIC = (2.6555, 32.849, 6.575, 20.061, 787.84, 1.4962, 5.0013)


def linear(p):
    return ViscoelasticCell(POINT, MaxwellMaterial.isotropic(1e3 * p[0], NU, [(p[1], p[1], 10.0 ** k) for k in range(-1, 8)]))


def viscoplastic(p):
    E, K, n, C1, g1, C2, g2 = p
    return ViscoplasticCell(POINT, ViscoplasticMaterial(1e3 * E, NU, K=K, n=n, kinematic=((1e3 * C1, g1), (1e3 * C2, g2))))


class Test:
    """``knots`` = (time, value) of the prescribed stress or strain; ``t, y`` = measured points; ``data_error`` in per cent."""

    def __init__(self, control, knots, t, measured, data_error, fitted=False):
        self.control, self.t, self.data_error, self.fitted = control, np.asarray(t, float), data_error, fitted
        self.kt, self.kv = np.array(knots, float).T
        fine = [np.array([0.0])] + [np.linspace(a, b, 401)[1:] if len(knots) == 2 else a + (b - a) * (np.linspace(0, 1, 41)[1:] if b - a < 5 else np.geomspace(1e-4, 1, 600))
                                    for a, b in zip(self.kt[:-1], self.kt[1:])]
        g = np.concatenate(fine)
        self.y = measured(g, np.interp(g, self.kt, self.kv)) if callable(measured) else np.asarray(measured)
        if callable(measured):
            self.y = np.interp(self.t, g, self.y)
        steps = [np.linspace(a, b, 33 if len(knots) == 2 else 9) if len(knots) == 2 or b - a < 5 else a + (b - a) * np.geomspace(1e-3, 1, 14)
                 for a, b in zip(self.kt[:-1], self.kt[1:])]
        self.steps = np.unique(np.concatenate(steps + [self.t, [0.0]]))

    def predict(self, cell):
        out = []
        for t, v in zip(self.steps, np.interp(self.steps, self.kt, self.kv)):
            load = {"stress": [v] + 5 * [0.0]} if self.control == "stress" else {"strain": [v] + 5 * [np.nan]}
            strain, stress = cell.step(max(t - cell.time, 0.0), **load)
            out.append(np.ravel(strain if self.control == "stress" else stress)[0])
        return np.interp(self.t, self.steps, out)

    def error(self, cell):
        return self.predict(cell) / self.y - 1


def creep_knots(levels, dwell, rise=0.6):
    return [(0, 0)] + [q for i, s in enumerate(levels) for q in ((i * dwell + rise, s), ((i + 1) * dwell, s))]


def tests():
    """Per test the published model with the smallest error; that error (rms, %) is the uncertainty of the rebuilt data."""
    out = {}
    for s in (6, 24):
        out["creep %d MPa, 300 s" % s] = Test("stress", creep_knots([s], 300.0), [1, 2, 5, 10, 20, 50, 100, 200, 300], schapery_creep, 0.4, True)
    for rate, err in ((1e-2, 1.3), (1e-3, 1.7), (1e-4, 5.6)):
        T = 0.02 / rate
        out["pull at %g per s" % rate] = Test("strain", [(0, 0), (T, 0.02)], np.linspace(0, T, 17)[1:], lambda t, e: rabotnov(t, strain=e), err, rate == 1e-2)
    out["creep 6 MPa, 24 h"] = Test("stress", creep_knots([6], 86400.0), np.geomspace(1, 86400, 16), lambda t, s: rabotnov(t, stress=s), 3.9)
    for e0, model, err in ((0.0025, lambda t, e: rabotnov(t, strain=e), 0.4), (0.005, lambda t, e: rabotnov(t, strain=e), 1.5), (0.01, schapery_relaxation, 1.4)):
        out["relaxation at %g%% strain" % (100 * e0)] = Test("strain", [(0, 0), (100 * e0, e0), (300 + 100 * e0, e0)],
                                                            100 * e0 + np.r_[0, 1, 2, 5, 10, 20, 50, 100, 200, 300.0], model, err)
    levels, after = [6, 12, 24, 30], np.array([1, 10, 100, 300.0])
    k = creep_knots(levels, 300.0)
    t = np.concatenate([300.0 * i + after for i in range(4)])
    low = Test("stress", k, t, lambda t, s: rabotnov(t, stress=s), 0.0).y           # best for the first two steps
    out["creep in steps 6-12-24-30 MPa"] = Test("stress", k, t, np.r_[low[:8], norton_bailey_steps(levels, 300.0, after)[8:]], 3.2)
    return out


def calibrate(data):
    use = [t for t in data.values() if t.fitted]

    def residual(make, p):
        return np.concatenate([t.error(make(p)) / np.sqrt(len(t.t)) for t in use])
    a = least_squares(lambda p: residual(linear, p), LINEAR, bounds=([1, 0], [5, 0.11]), diff_step=1e-3).x
    b = np.exp(least_squares(lambda p: residual(viscoplastic, np.exp(p)), np.log([2.9, 60, 10, 2, 100, 0.5, 5]), diff_step=1e-3, max_nfev=40).x)
    print("linear viscoelastic", a.round(5), " viscoplastic", b.round(4))
    return a, b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", action="store_true")
    data = tests()
    p, q = calibrate(data) if ap.parse_args().fit else (LINEAR, VISCOPLASTIC)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9), layout="constrained")
    print("%-31s %12s %14s %18s" % ("rms error (%)", "linear", "viscoplastic", "data uncertainty"))
    style = {}
    for name, t in data.items():
        y = [t.predict(linear(p)), t.predict(viscoplastic(q))]
        print("%-31s %12.1f %14.1f %18.1f  %s" % ((name,) + tuple(100 * np.sqrt(np.mean((v / t.y - 1) ** 2)) for v in y) + (t.data_error, "calibration" if t.fitted else "prediction")))
        i = 0 if name.startswith("pull") else 1 if name.startswith("relax") else 2 if "24 h" in name or "steps" in name else None
        if i is None:
            continue
        ax, scale = axes[i], (1.0 if i < 2 else 100.0)
        x = 100 * np.interp(t.t, t.kt, t.kv) if i == 0 else (t.t - t.kt[1] + 1 if i == 1 else t.t)
        c = style.setdefault(i, iter(plt.cm.viridis(np.linspace(0, 0.8, 3))))
        c = next(c)
        ax.plot(x, scale * t.y, "o", mfc="none", ms=5, color=c, label=name + (" (fitted)" if t.fitted else ""))
        ax.plot(x, scale * y[1], color=c)
        ax.plot(x, scale * y[0], ":", color=c, lw=1.2)
    axes[0].set(xlabel="strain (%)", ylabel="stress (MPa)", title="Pull at three speeds")
    axes[1].set(xscale="log", xlabel="time after loading + 1 (s)", ylabel="stress (MPa)", title="Stress relaxation at constant strain", ylim=(0, None))
    axes[2].set(xscale="log", xlabel="time (s)", ylabel="strain (%)", title="Creep", ylim=(0, None))
    for ax in axes:
        ax.legend(fontsize=9)
    fig.suptitle("Epoxy SR 1500: circles = data rebuilt from the paper, solid = viscoplastic model, dotted = linear viscoelastic model")
    fig.savefig(Path(__file__).with_name("epoxy_validation.png"), dpi=110)


if __name__ == "__main__":
    main()
