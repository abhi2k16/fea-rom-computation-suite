# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
nasa_validation.py -- damping, relaxation and shear against tension: two aerospace epoxies (NASA/TM-2005-213595).

  python nasa_validation.py        writes nasa_validation.png     (~5 s)

Linear viscoelastic model: two numbers fitted to the storage modulus in vibration tests, then damping and one hour of stress
relaxation are predicted.  Viscoplastic model: fitted to the slowest and fastest shear test, then the middle speed and the pull test
are predicted.  The data were extracted from the vector graphics of the report; shear curves are means of 2 to 6 tests.

References (methods in this module are adopted from)
----------------------------------------------------
- A. Gilat, R. K. Goldberg, G. D. Roberts (2005) Strain Rate Sensitivity of Epoxy Resin in Tensile and Shear Loading, NASA/TM-2005-213595:
  Figs. 11, 12, 17, 18, 21 to 26, Table 1.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
from pathlib import Path

import numpy as np

from fea_engine import MaxwellMaterial, ViscoplasticCell, ViscoplasticMaterial
from fea_engine.mesh import rectangle_mesh

NU = 0.38                                                                      # Table 1, given for PR-520; used for both
FREQ = np.geomspace(0.01592, 15.9, 16)                                         # Hz, tests at 30 deg C
GAMMA = np.array([0.02, 0.03, 0.05, 0.075, 0.1, 0.125, 0.15])                   # shear strains at which the curves were read
RESINS = {
    "E-862": dict(
        storage=[1070.7, 1074.3, 1078.6, 1082.9, 1088.0, 1092.3, 1096.6, 1100.2, 1105.9, 1110.2, 1115.3, 1119.6, 1123.9, 1127.5, 1130.4, 1131.8],
        loss=16.5,                                                             # MPa at 1.59 Hz, 30 deg C
        relaxation=([0.102, 0.321, 1.101, 3.368, 10.27, 30.72, 60.0], [11.869, 11.580, 11.401, 11.229, 11.050, 10.830, 10.680]),             # min, MPa
        shear={1.3e-4: [12.4, 17.7, 26.9, 34.3, 39.0, 42.6, 45.1], 2.5: [14.8, 22.0, 33.1, 44.7, 52.5, 57.6, 60.9], 700.0: [25.9, 33.7, 46.0, 58.8, 68.2, 75.0, 79.4]},
        pull=(5.6e-5, [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.055], [14.8, 26.7, 36.3, 43.6, 48.9, 53.1, 56.9, 59.8, 64.0, 65.6]),
        fit=(3204.0, 20.733, 5.013, 4203.0, 54.78), strength=(46.5, 66.0)),        # largest stress in slow shear and slow tension
    "PR-520": dict(
        storage=[1067.8, 1077.4, 1084.1, 1091.9, 1100.4, 1108.2, 1115.3, 1121.7, 1128.8, 1135.2, 1140.9, 1147.2, 1152.9, 1157.9, 1162.1, 1165.0],
        loss=21.5,
        relaxation=([0.113, 0.308, 1.063, 3.339, 10.24, 30.71, 60.0], [12.491, 12.180, 11.860, 11.580, 11.290, 11.010, 10.850]),
        shear={1.3e-4: [13.3, 19.8, 31.2, 42.2, 49.6, 53.8, 55.5], 2.6: [17.2, 25.2, 39.2, 54.1, 64.8, 72.7, 75.6], 700.0: [31.1, 40.6, 55.2, 70.9, 82.2, 90.1, 94.8]},
        pull=(5.1e-5, [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.07], [16.0, 30.6, 41.8, 52.3, 60.5, 66.9, 71.8, 75.1, 78.0, 78.7, 78.2]),
        fit=(4408.0, 9.189, 2.788, 4231.0, 39.379), strength=(55.5, 78.7)),
}


def linear(storage):
    """Shear modulus that loses the same amount in every decade of time, fitted to the storage modulus."""
    tau, w = 10.0 ** np.arange(-4, 7), 2 * np.pi * FREQ
    x = np.outer(w, tau) ** 2
    A = np.c_[np.ones(len(w)), (x / (1 + x)).sum(axis=1)]
    base, step = np.linalg.lstsq(A, storage, rcond=None)[0]
    G0 = base + len(tau) * step
    print("   linear model: sudden shear modulus %.0f MPa, loses %.1f%% per decade, fit error %.2f%%" % (G0, 100 * step / G0, 100 * np.sqrt(np.mean((A @ [base, step] / storage - 1) ** 2))))
    return MaxwellMaterial.isotropic(2 * G0 * (1 + NU), NU, [(step / G0, 0.0, t) for t in tau])


def curve(material, component, rate, strain):
    """Stress at constant strain rate; the other stresses are zero."""
    x = np.unique(np.r_[0, np.linspace(0, np.max(strain), 25), strain])
    _, S = ViscoplasticCell(rectangle_mesh(1, 1, 1, 1), material).run(x / rate, strain=lambda t: np.where(np.arange(6) == component, rate * t, np.nan))
    return np.interp(strain, x, S[:, component])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.9), layout="constrained")
    for (name, r), col in zip(RESINS.items(), ("#2a788e", "#d1495b")):
        print(name)
        m = linear(np.array(r["storage"]))
        loss = m.carson(2j * np.pi * 1.59)[3, 3].imag
        t, s = np.array(r["relaxation"])
        E = np.array([1 / np.linalg.inv(m.relaxation(60 * v))[0, 0] for v in t])
        print("   loss modulus at 1.59 Hz: predicted %.1f, measured %.1f MPa" % (loss, r["loss"]))
        print("   stress lost between %.0f s and 1 h: predicted %.1f%%, measured %.1f%%" % (60 * t[0], 100 * (1 - E[-1] / E[0]), 100 * (1 - s[-1] / s[0])))
        ax[0].semilogx(FREQ, r["storage"], "o", mfc="none", color=col, label=name + ", test")
        ax[0].semilogx(FREQ, [m.carson(2j * np.pi * f)[3, 3].real for f in FREQ], color=col, label=name + ", fitted")
        ax[1].semilogx(t, s / s[0], "o", mfc="none", color=col, label=name + ", test")
        ax[1].semilogx(t, E / E[0], color=col, label=name + ", predicted from vibration")
        p = r["fit"]
        v = ViscoplasticMaterial(p[0], NU, K=p[1], n=p[2], kinematic=((p[3], p[4]),))
        for i, (rate, y) in enumerate(r["shear"].items()):
            q = curve(v, 3, rate, GAMMA)
            k = GAMMA >= (0.05 if rate > 100 else 0.0)                            # the first part of the fast test is disturbed by waves
            print("   shear at %.2g per s (%s): rms error %.1f%%, last point %+.0f%%" % (rate, "predicted" if i == 1 else "fitted", 100 * np.sqrt(np.mean((q / y - 1)[k] ** 2)), 100 * (q[-1] / y[-1] - 1)))
            if name == "PR-520":
                c = plt.cm.viridis(0.4 * i)
                ax[2].plot(100 * GAMMA, y, "o", mfc="none", color=c, label="shear, %.2g per s%s" % (rate, "" if i == 1 else " (fitted)"))
                ax[2].plot(100 * GAMMA, q, color=c)
        rate, e, y = r["pull"]
        q = curve(v, 0, rate, np.array(e))
        print("   slow pull, predicted from shear: rms error %.0f%%, last point %+.0f%%" % (100 * np.sqrt(np.mean((q / y - 1) ** 2)), 100 * (q[-1] / y[-1] - 1)))
        if name == "PR-520":
            ax[2].plot(100 * np.array(e), y, "s", mfc="none", color="#d1495b", label="tension, %.2g per s" % rate)
            ax[2].plot(100 * np.array(e), q, "--", color="#d1495b")
        a = r["strength"]
        print("   strength in tension / shear %.2f; without influence of pressure it would be %.2f; pressure coefficient %.2f" % (a[1] / a[0], np.sqrt(3), a[0] / a[1] - 1 / np.sqrt(3)))
    ax[0].set(xlabel="frequency (Hz)", ylabel="storage modulus in shear (MPa)", title="Vibration tests, 30 °C", ylim=(1000, 1200))
    ax[1].set(xlabel="time (min)", ylabel="stress / first measured stress", title="Relaxation at 1% strain, 30 °C", ylim=(0.8, 1.01))
    ax[2].set(xlabel="strain (%)", ylabel="stress (MPa)", title="PR-520: markers = tests, lines = viscoplastic model")
    for x in ax:
        x.legend(fontsize=9)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=110)


if __name__ == "__main__":
    main()
