# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
glassy_polymer_validation.py -- one epoxy model (stress-activated relaxation, pressure) against all three data sets.

  python glassy_polymer_validation.py          stored parameters, writes glassy_polymer_validation.png     (~1.5 min)
  python glassy_polymer_validation.py --fit    fits the four numbers of each resin again first              (~4 min)

Per resin four numbers are fitted (E, slope of the spectrum, g_inf, sigma_0); the pressure coefficient 0.13 is taken from the ratio
of tension and shear strength in the NASA report for all of them.

  SR 1500        fitted: creep at 6 and 24 MPa for 300 s, fastest pull                       predicted: seven other tests
  LY556          fitted: two faster pulls at 23 deg C, creep at 50 deg C                         predicted: slowest pull, T700/LY556 ply in cyclic shear
  E-862, PR-520  fitted: slow pull, change of the storage modulus with frequency              predicted: damping, relaxation, shear at three speeds
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import ly556_validation as ly
import nasa_validation as nasa
import run_validation as sr
from fea_engine import GlassyPolymerMaterial, ViscoplasticCell, fibre_cell_mesh

POINT = sr.POINT
#             E (MPa), slope, g_inf, sigma_0 (MPa)
FITTED = {"SR 1500": (2796.0, 0.0930, 0.238, 1.934), "LY556": (3740.7, -0.01771, 0.0, 7.501), "E-862": (3453.9, 0.1096, 0.0, 2.209), "PR-520": (4244.2, 0.0792, 0.0, 2.903)}
NU = {"SR 1500": 0.35, "LY556": 0.35, "E-862": 0.38, "PR-520": 0.38}
CREEP_FIT = [2.25, 2.39, 2.50, 2.55]                                           # middle of the measured range at the times of ly.CREEP


def material(resin, p=None, a_T=1.0):
    return GlassyPolymerMaterial.from_decades(*((FITTED[resin] if p is None else p)[0], NU[resin]), *(FITTED[resin] if p is None else p)[1:],
                                              decades=range(-6 if resin in nasa.RESINS else -3, 17), a_T=a_T)


def rate_curve(m, component, rate, strain, steps=30):
    x = np.unique(np.r_[0, np.linspace(0, np.max(strain), steps), strain])
    _, S = ViscoplasticCell(POINT, m).run(x / rate, strain=lambda t: np.where(np.arange(6) == component, rate * t, np.nan))
    return np.interp(strain, x, S[:, component])


def ly_pull(m, rate):
    e, s = (np.array(v) for v in ly.PULL[rate])
    return e, s, rate_curve(m, 0, rate / 3.6e5, e / 100, 21)


def ly_creep(m):
    t = np.unique(np.r_[np.linspace(0, 200, 9), np.geomspace(215, 6000, 18)])
    return t, 100 * ly.history(ViscoplasticCell(POINT, m), t, 0, stress=lambda t: 43 * min(t / 200, 1))[0]


def complex_modulus(m, f):
    x = 2j * np.pi * np.asarray(f, float)[..., None] * m.tau
    return m.G * (m.g_inf + (m.g * x / (1 + x)).sum(axis=-1))


def rms(q):
    return 100 * np.sqrt(np.mean(np.square(q)))


def fit(resin):
    if resin == "SR 1500":
        cases = [t for t in sr.tests().values() if t.fitted]

        def residual(m):
            return np.concatenate([t.error(ViscoplasticCell(POINT, m)) / len(t.t) ** 0.5 for t in cases])
    elif resin == "LY556":
        def residual(m, cold=None):
            a = [ly_pull(m, r) for r in (1200, 12000)]
            return np.concatenate([(y / s - 1) / len(s) ** 0.5 for _, s, y in a])
    else:
        r = nasa.RESINS[resin]
        s0, (rate, e, y) = np.array(r["storage"]), r["pull"]

        def residual(m):
            a = complex_modulus(m, nasa.FREQ).real
            return np.r_[1.25 * (a / a.mean() / (s0 / s0.mean()) - 1), (rate_curve(m, 0, rate, np.array(e)) / y - 1) / len(e) ** 0.5]

    def wrapped(p):
        q = (1e3 * p[0], p[1], p[2], p[3])
        out = residual(material(resin, q))
        if resin == "LY556":
            t, x = ly_creep(material(resin, q, ly.SHIFT_50))
            out = np.r_[out, (np.interp(ly.CREEP[:, 0], t, x) / CREEP_FIT - 1) / 2]
        return out
    x = least_squares(wrapped, [3.3, 0.05, 0.03, 5.0], bounds=([2, -1, 0, 1], [6, 1, 0.6, 40]), diff_step=1e-3, x_scale=[1, 0.1, 0.1, 5], max_nfev=25).x
    FITTED[resin] = (1e3 * x[0], x[1], x[2], x[3])
    print("%s fitted: E %.0f MPa, slope %.4f, g_inf %.3f, sigma_0 %.3f MPa" % (resin, *FITTED[resin]), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", action="store_true")
    if ap.parse_args().fit:
        for resin in FITTED:
            fit(resin)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    col = plt.cm.viridis((0.0, 0.4, 0.8))

    print("SR 1500, rms error")
    k = 0
    for name, t in sr.tests().items():
        y = t.predict(ViscoplasticCell(POINT, material("SR 1500")))
        print("   %-32s %.1f%%  %s" % (name, rms(y / t.y - 1), "fitted" if t.fitted else "predicted"))
        if name.startswith("relax") or "24 h" in name or "steps" in name:
            if name.startswith("relax"):
                ax[0, 0].semilogx(t.t - t.kt[1] + 1, t.y, "o", mfc="none", color=col[k], label=name)
                ax[0, 0].semilogx(t.t - t.kt[1] + 1, y, color=col[k])
                k += 1
    ax[0, 0].set(title="SR 1500: relaxation, predicted", xlabel="time after loading + 1 (s)", ylabel="stress (MPa)", ylim=(0, None))

    print("LY556")
    for c, rate in zip(col, ly.PULL):
        e, s, y = ly_pull(material("LY556"), rate)
        print("   pull at %d %%/h: rms error %.1f%%, last point %+.0f%%  %s" % (rate, rms(y / s - 1), 100 * (y[-1] / s[-1] - 1), "predicted" if rate == 120 else "fitted"))
        ax[0, 1].plot(e, s, "o", ms=4, mfc="none", color=c, label="%d %%/h%s" % (rate, "" if rate == 120 else " (fitted)"))
        ax[0, 1].plot(e, y, color=c)
    ax[0, 1].set(title="LY556: pulls at 23 °C", xlabel="strain (%)", ylabel="stress (MPa)", ylim=(0, None))
    t, x = ly_creep(material("LY556", a_T=ly.SHIFT_50))
    print("   creep at 50 deg C, 1000 / 3500 s: %.2f / %.2f%% (tests 2.14-2.64 / 2.30-2.80%%)  fitted" % tuple(np.interp([1000, 3500], t, x)))
    ax[0, 2].fill_between(ly.CREEP[:, 0], ly.CREEP[:, 1], ly.CREEP[:, 2], color="0.8", label="range of the tests")
    ax[0, 2].plot(t, x, color="#2a788e", label="this model (fitted)")
    for name, (Cell, old, c, ls) in ly.MODELS.items():
        ax[0, 2].plot(t, 100 * ly.history(Cell(POINT, old(ly.SHIFT_50)), t, 0, stress=lambda t: 43 * min(t / 200, 1))[0], ls, color="0.5", lw=1, label=name + " model")
    ax[0, 2].set(title="LY556: creep at 43 MPa and 50 °C", xlabel="time (s)", ylabel="strain (%)", ylim=(0, 3))

    mesh, phase = fibre_cell_mesh(ly.FIBRES, "hexagonal", h=0.35)
    a = ax[1, 0]
    ends = ly.LOOP_ENDS
    for j in (1, 2):
        a.plot(np.r_[ends[0, 0], ly.LOOP[:, 0], ends[1, 0]] - ends[0, 0], np.r_[ends[0, 1], ly.LOOP[:, j], ends[1, 1]], color="0.3", label="test, frequency not given" if j == 1 else None)
    for f, n, c in ((6.0, 10, "#2a788e"), (0.01, 4, "#d1495b")):
        t = np.r_[0, np.linspace(0, n / f, 24 * n + 1) + 1 / f]
        g, s = ly.history(ViscoplasticCell(mesh, [material("LY556"), ly.T700], phase), t, 4, stress=lambda t: 20.3 - 16.55 * np.cos(2 * np.pi * f * t))
        g, s = 100 * g[-25:], s[-25:]
        print("   ply in cyclic shear at %g Hz: slope %.2f GPa (test 3.33), area %.2f MPa%% (test 2.37)  predicted" % (f, np.ptp(s) / np.ptp(g) / 10, abs(np.trapezoid(s, g))))
        a.plot(g - g.min(), s, color=c, label="predicted, %g Hz" % f)
    a.set(title="T700/LY556 ply: cyclic shear, predicted", xlabel="shear strain from the lower turning point (%)", ylabel="shear stress (MPa)")

    for name, c in zip(nasa.RESINS, ("#2a788e", "#d1495b")):
        r, m = nasa.RESINS[name], material(name)
        rate, e, y = r["pull"]
        print(name)
        print("   slow pull: rms error %.1f%%  fitted" % rms(rate_curve(m, 0, rate, np.array(e)) / y - 1))
        print("   loss modulus: %.1f MPa (test %.1f)  predicted" % (complex_modulus(m, 1.59).imag, r["loss"]))
        t, s = np.array(r["relaxation"])
        cell = ViscoplasticCell(POINT, m)
        q = np.array([cell.step(v - cell.time, strain=[0.01] + 5 * [np.nan])[1][0] for v in np.r_[0, 0.5, 1, 3, 60 * t]])[4:]
        print("   stress lost in 1 h: %.1f%% (test %.1f%%)  predicted" % (100 * (1 - q[-1] / q[0]), 100 * (1 - s[-1] / s[0])))
        ax[1, 1].semilogx(t, s / s[0], "o", mfc="none", color=c, label=name)
        ax[1, 1].semilogx(t, q / q[0], color=c)
        for i, (rate, y) in enumerate(r["shear"].items()):
            q = rate_curve(m, 3, rate, nasa.GAMMA)
            print("   shear at %.2g per s, stress at 15%% strain: %.1f MPa (test %.1f, %+.0f%%)  predicted" % (rate, q[-1], y[-1], 100 * (q[-1] / y[-1] - 1)))
            if name == "E-862":
                ax[1, 2].plot(100 * nasa.GAMMA, y, "o", mfc="none", color=col[i], label="%.2g per s" % rate)
                ax[1, 2].plot(100 * nasa.GAMMA, q, color=col[i])
    ax[1, 1].set(title="NASA resins: relaxation at 1% strain, predicted", xlabel="time (min)", ylabel="stress / first measured stress", ylim=(0.8, 1.01))
    ax[1, 2].set(title="E-862: shear, predicted from tension and vibration", xlabel="shear strain (%)", ylabel="shear stress (MPa)", ylim=(0, None))
    for x in ax.ravel():
        x.legend(fontsize=9)
    fig.suptitle("Glassy polymer model with four fitted numbers per resin: circles = tests, lines = model")
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=100)


if __name__ == "__main__":
    main()
