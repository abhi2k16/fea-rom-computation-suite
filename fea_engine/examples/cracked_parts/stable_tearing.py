# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Stable tearing with a resistance curve, and the 46 measured failure loads again.

    python stable_tearing.py          (a few minutes)

``measured_failure_loads.py`` found that one toughness per sheet is not enough: it rises with the crack length.  A resistance curve gives that rise without
being told to, because a longer crack tears further before it becomes unstable.  Here a curve K_R = C da**n is chosen for every alloy and thickness so that
TWO tests are met, and the other plates are predicted.

The report gives no crack growth, so the curves cannot be compared with measured ones: they are fitted to failure loads, and the growth they predict is not
checked.  With two tests the method also has twice the information of a single toughness; the fair comparison is a power law for the toughness through the
same two tests.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE)]
from fea_engine.fracture_assessment import k_centre_crack, tearing_instability, tearing_modulus, tearing_modulus_yielded, yield_centre_crack  # noqa: E402
from measured_failure_loads import WIDTH, read, toughness  # noqa: E402

PAIRS = {"shortest and longest": lambda a: (a.argmin(), a.argmax()),
         "shortest and middle": lambda a: (a.argsort()[0], a.argsort()[len(a) // 2]),
         "two shortest": lambda a: tuple(a.argsort()[:2])}


def functions(group):
    """(diagram, K for a stress of 1, yield stress on the full section) of a group from `read`."""
    d, fy = group[0], group[1]
    return d, (lambda a: k_centre_crack(1.0, a, WIDTH)), (lambda a: yield_centre_crack(fy, a, WIDTH))


def instability(group, a, C, n):
    """`tearing_instability` of the plate with half crack length ``a`` for K_R = C da**n."""
    d, k, y = functions(group)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                  # trial values of the fit can end beyond da_max; checked below
        return tearing_instability(k, a, lambda da: C * da ** n, min(0.9 * (WIDTH / 2 - a), 20 * a), d, y, n=30)


def fit(group, i, j):
    """(C, n) of the resistance curve that meets the failure stresses of tests ``i`` and ``j``; None if no n < 0.42 does."""
    a, stress = group[2], group[3]

    def C_of(n):                                                          # the load is close to proportional to C, less so near yield
        C0 = stress[i] / instability(group, a[i], 1.0, n).load
        return brentq(lambda C: instability(group, a[i], C, n).load - stress[i], 0.9 * C0, 4 * C0, rtol=1e-7)

    gap = lambda n: instability(group, a[j], C_of(n), n).load / stress[j] - 1
    if gap(1e-3) * gap(0.42) > 0:
        return None
    n = brentq(gap, 1e-3, 0.42, xtol=1e-5)
    C = C_of(n)
    return (C, n) if all(instability(group, q, C, n).reached for q in a) else None


def power_law(group, i, j):
    """Predicted failure stresses with the diagram and a toughness c a**m through tests ``i`` and ``j``."""
    d, k, y = functions(group)
    a, T = group[2], toughness(group)[1]
    m = np.log(T[j] / T[i]) / np.log(a[j] / a[i])
    return np.array([d.failure_load(k, y, q, T[i] * (q / a[i]) ** m) for q in a])


def study(data, pick):
    """{method: predicted / measured of the tests not used for the fit}, {group: (C, n, Instability of every plate)}, all over the groups that can be fitted."""
    out = {"resistance curve": [], "power law": [], "one toughness, shortest": [], "one toughness, longest": []}
    curves = {}
    for key, g in data.items():
        d, k, y = functions(g)
        a, stress, T = g[2], g[3], toughness(g)[1]
        i, j = pick(a)
        c = fit(g, i, j)
        if c is None:
            continue
        runs = [instability(g, q, *c) for q in a]
        curves[key] = c + (runs,)
        for name, p in (("resistance curve", np.array([r.load for r in runs])), ("power law", power_law(g, i, j)),
                        ("one toughness, shortest", d.failure_load(k, y, a, T[a.argmin()])), ("one toughness, longest", d.failure_load(k, y, a, T[a.argmax()]))):
            out[name] += list(np.delete(p / stress, [i, j]))
    return {name: np.array(q) for name, q in out.items()}, curves


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = read()
    results = {}
    for pair, pick in PAIRS.items():
        out, curves = results[pair] = study(data, pick)
        print("\nfitted to the %s crack: %d of %d sheets, %d other tests" % (pair, len(curves), len(data), len(out["power law"])))
        for name, q in out.items():
            print("  %-24s mean %.2f, from %.2f to %.2f, rms error %4.1f %%, more than 5 %% too high: %d" % (name, q.mean(), q.min(), q.max(), 100 * np.sqrt(np.mean((q - 1) ** 2)), (q > 1.05).sum()))
    out, curves = results["shortest and longest"]
    print("\nsheet             n    growth at failure per tip (mm)    tearing modulus at 2 mm")
    for (alloy, t), (C, n, runs) in curves.items():
        d = data[alloy, t][0]
        flow = 0.5 * (d.yield_strength + d.ultimate_strength)
        grow = [r.crack_extension for r in runs]
        print("%s %4.1f mm  %.2f   %5.1f to %5.1f                    %.3f" % (alloy, t, n, min(grow), max(grow), tearing_modulus(lambda da: C * da ** n, 2.0, flow)))
    print("\napplied tearing modulus of a yielded plate, 2 L / W: %.1f for L / W = 3" % tearing_modulus_yielded(3.0, 1.0))

    key = ("7075-T6", 9.7)
    g, (C, n, runs) = data[key], curves[key]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    da = np.linspace(0, 45, 300)
    ax[0].plot(da, C * da ** n / np.sqrt(1000), "k", lw=2, label="resistance curve")
    for i in (g[2].argmin(), len(g[2]) // 2, g[2].argmax()):
        a, r = g[2][i], runs[i]
        line, = ax[0].plot(da, r.load * k_centre_crack(1.0, a + da, WIDTH) / np.sqrt(1000), label="applied K, $a_0$ = %g mm" % a)
        ax[0].plot(r.crack_extension, r.K_resistance / np.sqrt(1000), "o", color=line.get_color())
    ax[0].set(xlabel="crack growth per tip (mm)", ylabel=r"K (MPa$\sqrt{\mathrm{m}}$)", title="7075-T6, %g mm: curves touch at failure" % key[1], ylim=(0, 1.4 * max(r.K_resistance for r in runs) / np.sqrt(1000)))
    ax[0].legend(fontsize=8, loc="lower right")
    for c, (k_, (C, n, runs)) in zip(plt.cm.tab10.colors, curves.items()):
        a, stress = data[k_][2], data[k_][3]
        q = np.linspace(a.min(), a.max(), 25)
        ax[1].plot(a, stress, "o", ms=4, color=c)
        ax[1].plot(q, [instability(data[k_], v, C, n).load for v in q], color=c, label="%s, %g mm" % k_)
    ax[1].set(xlabel="half crack length (mm)", ylabel="failure stress (MPa)", title="measured (points) and predicted", ylim=(0, None))
    ax[1].legend(fontsize=8)
    names = list(out)
    x = np.arange(len(PAIRS))
    for m, (name, col) in enumerate(zip(names, ("tab:red", "tab:green", "0.6", "0.8"))):
        ax[2].bar(x + 0.2 * m - 0.3, [100 * np.sqrt(np.mean((results[p][0][name] - 1) ** 2)) for p in PAIRS], 0.2, color=col, label=name)
    ax[2].set_xticks(x, ["%s\n(%d sheets)" % (p, len(results[p][1])) for p in PAIRS], fontsize=8)
    ax[2].set(ylabel="rms error of the other tests (%)", title="error in failure stress", ylim=(0, 40))
    ax[2].legend(fontsize=8)
    for p, q in zip(x, PAIRS):
        v = 100 * np.sqrt(np.mean((results[q][0]["power law"] - 1) ** 2))
        if v > 40:
            ax[2].text(p - 0.1, 38.5, "%.0f" % v, ha="center", fontsize=8)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=130)


if __name__ == "__main__":
    main()
