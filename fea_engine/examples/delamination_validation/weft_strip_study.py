# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
weft_strip_study.py -- do the weft threads explain the crack jumps in the carbon/epoxy fabric?

  python weft_strip_study.py            spacing test, fit and predictions with beam theory   (~2 min)
  python weft_strip_study.py --fe       also the MMB with the phase-field model               (~4 min more)

Model: toughness ``lo``, with strips of toughness ``hi`` and width ``w`` that end every 10 mm of crack growth.  The 10 mm
is the weft spacing in the fabric photograph (Bru et al., Fig. 1).  lo, hi and w are fitted to dcb1 and dcb2; dcb3, MMB
and ENF are then predicted.  The result is mixed and the model was NOT adopted; see README.md.

References (methods in this module are adopted from)
----------------------------------------------------
- Bru et al. (2016) Data in Brief 6:680 (data).
- ASTM D5528, ASTM D6671 (corrected beam theory).
"""
import argparse
from functools import lru_cache

import numpy as np
from scipy.optimize import differential_evolution

from fea_engine.phase_field_specimens import DelaminationSpecimen, crack_length_correction, mixed_toughness
from materials import CARBON_EPOXY as M, CARBON_EPOXY_TESTS, DCB_GEOMETRY, read_curve

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
SPACING = 10.0
GROWTH = np.arange(0, 60, 0.05)


def strips(lo, hi, w, end=0.0):
    """Toughness against crack growth; strips end at ``end + k * SPACING``."""
    return lambda da: np.where((np.asarray(da, float) - end) % SPACING > SPACING - w, hi, lo)


def smooth(G0, G1, length):
    return lambda da: G1 + (G0 - G1) * np.exp(-np.asarray(da, float) / length)


def calibration(names):
    """``cbrt(delta / P) = m a + c`` from the measured crack lengths."""
    d = np.vstack([read_curve(n) for n in names])
    return np.polyfit(d[:, 2], np.cbrt(d[:, 1] / d[:, 0]), 1)


def drops(P, limit):
    """Start and end index of each uninterrupted fall of the load by more than ``limit``."""
    out, i = [], 0
    while i < len(P) - 1:
        k = i
        while k < len(P) - 1 and P[k + 1] <= P[k] + 1e-9:
            k += 1
        if P[i] > 0 and P[k] < (1 - limit) * P[i]:
            out.append((i, k))
        i = max(k, i + 1)
    return out


def spacing_test(limit, n=10000, seed=0):
    """Chance that randomly placed jumps of the same sizes line up as well with a 10 mm period (free position per specimen)."""
    rng, data = np.random.default_rng(seed), []
    for s in (1, 2, 3):
        (m, c), a0 = calibration(["dcb%d_2" % s]), DCB_GEOMETRY["dcb%d_2" % s][0]
        d = read_curve("dcb%d_1" % s)
        d = d[(d[:, 0] > 0) & (d[:, 1] > 0)]
        a = (np.cbrt(d[:, 1] / d[:, 0]) - c) / m - a0
        ev = drops(d[:, 0], limit)
        data.append((np.array([a[i] for i, _ in ev]), np.array([a[k] - a[i] for i, k in ev]), a[-1]))

    def score(xs):
        return sum(abs(np.exp(2j * np.pi * x / SPACING).sum()) for x in xs) / sum(map(len, xs))

    def shuffled(x, j, end):
        return np.sort(rng.uniform(0, end - j.sum(), len(x))) + np.r_[0, np.cumsum(rng.permutation(j))[:-1]]
    ref = score([x for x, _, _ in data])
    return [x.round(1).tolist() for x, _, _ in data], float(np.mean([score([shuffled(*t) for t in data]) >= ref for _ in range(n)]))


def follow(a, compliance, P_crit, D):
    """Quasi-static crack growth under displacement control: the crack stops at the first length that holds."""
    need = np.maximum.accumulate(P_crit * compliance)
    i = np.searchsorted(need, D)
    ok = i < len(a)
    i = np.minimum(i, len(a) - 1)
    return np.where(ok, D / compliance[i], np.nan), a[i]


def dcb(R, D, a0, b, cal):
    m, c = cal
    a = a0 + GROWTH
    C = (m * a + c) ** 3
    return follow(a, C, np.sqrt(2 * b * R(GROWTH) * (a + c / m) / (3 * C)), D)[0]


@lru_cache(None)
def initial_compliance(kind):
    t = CARBON_EPOXY_TESTS[kind]
    return 1 / DelaminationSpecimen(t["kind"], M, t["a0"], c=t.get("c"), window=(1.5, 4.0)).elastic_stiffness()


def bending(kind, R, mode_II, D):
    """MMB or ENF; ``mode_II``: "scaled" = strips raise both toughnesses, "constant" = mode I only."""
    t, (E, h, b, L) = CARBON_EPOXY_TESTS[kind], (M[k] for k in ("E11", "arm_thickness", "width", "half_span"))
    a0, c, chi = t["a0"], t.get("c"), crack_length_correction(E, M["E33"], M["G13"])
    pI, pII = ((3 * c - L) / (4 * L), (c + L) / L) if c else (0.0, 1.0)
    a = a0 + GROWTH[GROWTH < L - a0]
    GI = 12 * pI ** 2 * (a + chi * h) ** 2 / (b ** 2 * h ** 3 * E)
    GII = 9 * pII ** 2 * (a + 0.42 * chi * h) ** 2 / (16 * b ** 2 * h ** 3 * E)
    g = GI + GII
    C = initial_compliance(kind) + np.r_[0, np.cumsum((g[1:] + g[:-1]) * b * np.diff(a))]
    rI = R(a - a0)
    rII = rI * M["G_IIc"] / M["G_Ic"] if mode_II == "scaled" else np.full(len(a), M["G_IIc"])
    Gc = np.array([float(mixed_toughness(x, i, j, None)) for x, i, j in zip(GII / g, rI, rII)])
    return follow(a, C, np.sqrt(Gc / g), D)[0]


def curve(s):
    """Measured DCB load on an even grid of openings."""
    d = read_curve("dcb%d_1" % s)
    d = d[d[:, 1] > 0.3]
    d = d[np.argsort(d[:, 1], kind="stable")]
    x = np.arange(1.0, min(d[-1, 1], 16.0), 0.02)
    return x, np.interp(x, d[:, 1], d[:, 0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fe", action="store_true")
    o = ap.parse_args()
    for limit in (0.03, 0.05, 0.08, 0.10, 0.15):
        x, p = spacing_test(limit)
        print("drops > %2.0f%%: chance %.4f, starts at growth %s" % (100 * limit, p, x))

    data = {s: curve(s) for s in (1, 2, 3)}
    cal = {1: calibration(["dcb1_2"]), 2: calibration(["dcb2_2"]), 3: calibration(["dcb1_2", "dcb2_2"])}   # dcb3: not its own

    def error(R, s):
        x, P = data[s]
        Q = dcb(R, x, *DCB_GEOMETRY["dcb%d_2" % s], cal[s])
        if np.isnan(Q).any():                                   # crack beyond the 60 mm grid: reject this trial toughness
            return 1e3, np.nan, Q
        return np.sqrt(np.mean((Q - P) ** 2)), Q.max() / P.max() - 1, Q

    def fit(law, bounds):
        r = differential_evolution(lambda q: error(law(*q), 1)[0] ** 2 + error(law(*q), 2)[0] ** 2, bounds, seed=1, tol=1e-8, popsize=25)
        print(law.__name__, "fitted to dcb1 and dcb2:", r.x.round(4))
        return r.x
    q = fit(strips, [(0.1, 0.3), (0.2, 0.6), (0.3, 8.0)])
    laws = {"smooth": smooth(*fit(smooth, [(0.08, 0.35), (0.12, 0.45), (0.3, 30.0)])), "strips": strips(*q)}
    for s in (1, 2, 3):
        for k, R in laws.items():
            e = error(R, s)
            print("dcb%d %-9s %-6s load error %.2f N, peak %+.0f%%" % (s, "predicted" if s == 3 else "fitted", k, e[0], 100 * e[1]))
    D = np.linspace(0.5, 8.0, 3000)
    for kind in ("MMB", "ENF"):
        ref = np.mean([read_curve(f)[:, 0].max() for f in CARBON_EPOXY_TESTS[kind]["files"]])
        for m2 in ("scaled", "constant"):
            print("%s, mode II %-8s: smooth %+.0f%%, strips at the DCB position %+.0f%%, at other positions %+.0f%% to %+.0f%%" % ((kind, m2) + tuple(
                100 * (v / ref - 1) for v in (np.nanmax(bending(kind, laws["smooth"], m2, D)), np.nanmax(bending(kind, laws["strips"], m2, D)),
                                              *(f([np.nanmax(bending(kind, strips(*q, end), m2, D)) for end in range(1, 10)]) for f in (min, max))))))
    if o.fe:
        t, f = CARBON_EPOXY_TESTS["MMB"], laws["strips"]
        s = DelaminationSpecimen("mmb", dict(M, G_Ic=f, G_IIc=lambda da: f(da) * M["G_IIc"] / M["G_Ic"]), t["a0"], c=t["c"], ell=0.5, window=(1.5, t["right"]))
        P = s.run(np.linspace(0, t["end"], 81)[1:], stop_drop=0.8)["P"].max()
        print("MMB with the phase-field model, strips at the DCB position: %.1f N" % P)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for x, s in zip(ax, (1, 2, 3)):
        x.plot(*data[s], color="0.55", label="measured")
        for (k, R), col in zip(laws.items(), ("#2a788e", "#d1495b")):
            x.plot(data[s][0], error(R, s)[2], color=col, label=k)
        x.set(title="dcb%d (%s)" % (s, "predicted" if s == 3 else "fitted"), xlabel="opening (mm)")
    ax[0].set_ylabel("load (N)")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(__file__.replace(".py", ".png"), dpi=110)


if __name__ == "__main__":
    main()
