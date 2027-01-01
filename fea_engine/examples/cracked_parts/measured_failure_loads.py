# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""The failure assessment diagram against 46 measured failure loads.

    python measured_failure_loads.py

Tests: C. M. Hudson and J. C. Newman, Jr., NASA TN D-7173 (1973), Tables I and IV: plates of the aluminium alloys 7075-T6 and 7178-T6, 292 mm wide and 1.3 to 12.7 mm
thick, each with a fatigue crack in the middle, pulled to failure (data/hudson_newman_1973.csv).  For every alloy and thickness the toughness is taken from ONE test
and the failure stress of the other plates is predicted, with K alone and with the diagram.

Result: the diagram is closer than K alone, but neither is safe if the toughness comes from a long crack.  The toughness of these sheets rises with the crack length.
The usual reason is stable tearing before failure, which was not measured here; the diagram with a single toughness does not contain it.  With the toughness from the shortest crack, almost
all predictions are on the safe side.  The cracks fail at 18 to 61 % of the yield load, so the plastic end of the diagram is not tested.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src")]
from fea_engine.fracture_assessment import FailureDiagram, k_centre_crack, yield_centre_crack  # noqa: E402

WIDTH = 292.1


def read():
    """{(alloy, thickness): (diagram, yield strength, half crack lengths, failure stresses, K printed in the report)}"""
    with open(HERE / "data" / "hudson_newman_1973.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(q for q in f if not q.startswith("#")))
    groups = {}
    for r in rows:
        groups.setdefault((r["alloy"], float(r["thickness_mm"])), []).append([float(r[k]) for k in ("yield_MPa", "ultimate_MPa", "E_GPa", "a_mm", "stress_MPa", "K_MPa_sqrt_m")])
    out = {}
    for g, v in groups.items():
        v = np.array(v)
        out[g] = FailureDiagram(v[0, 0], v[0, 1], E=1e3 * v[0, 2]), v[0, 0], v[:, 3], v[:, 4], v[:, 5]
    return out


def toughness(group):
    """Toughness that each single test gives, with K alone and with the diagram (MPa sqrt(mm))."""
    d, fy, a, stress, _ = group
    K = stress * k_centre_crack(1.0, a, WIDTH)
    return K, K / d.limit(stress / yield_centre_crack(fy, a, WIDTH))


def predict(group, source):
    """Predicted / measured failure stress of the plates, toughness from the test with the ``"longest"`` or ``"shortest"`` crack, which is left out."""
    d, fy, a, stress, _ = group
    i = a.argmax() if source == "longest" else a.argmin()
    alone, diagram = (T[i] for T in toughness(group))
    k, y = (lambda q: k_centre_crack(1.0, q, WIDTH)), (lambda q: yield_centre_crack(fy, q, WIDTH))
    return tuple(np.delete(p / stress, i) for p in (alone / k(a), d.failure_load(k, y, a, diagram)))


def summary():
    """{(source, method): array of predicted / measured over all groups}"""
    data, out = read(), {}
    for source in ("longest", "shortest"):
        r = [predict(g, source) for g in data.values()]
        out[source, "K alone"], out[source, "diagram"] = (np.concatenate(q) for q in zip(*r))
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data, s = read(), summary()
    print("%d tests, load at failure / yield load: %.2f to %.2f" % (sum(len(g[2]) for g in data.values()),
          min((g[3] / yield_centre_crack(g[1], g[2], WIDTH)).min() for g in data.values()), max((g[3] / yield_centre_crack(g[1], g[2], WIDTH)).max() for g in data.values())))
    print("predicted / measured failure stress")
    for (source, method), q in s.items():
        print("toughness from the %-8s crack, %-8s mean %.2f, from %.2f to %.2f; more than 5 %% too high: %d of %d" % (source, method + ":", q.mean(), q.min(), q.max(), (q > 1.05).sum(), len(q)))

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    for c, ((alloy, t), g) in zip(plt.cm.tab10.colors, data.items()):
        d, fy, a, stress, _ = g
        ax[0].plot(a, toughness(g)[1] / np.sqrt(1000), "o-", ms=4, color=c, label="%s, %g mm" % (alloy, t))
        T = toughness(g)[1]
        ax[1].plot(stress / yield_centre_crack(fy, a, WIDTH), stress * k_centre_crack(1.0, a, WIDTH) / T[a.argmin()], "o", ms=5, color=c)
    L = np.linspace(0, 1, 100)
    ax[1].plot(L, d.limit(L), "k", lw=1.2)
    ax[0].set(xlabel="half crack length (mm)", ylabel=r"toughness from one test (MPa$\sqrt{\mathrm{m}}$)", title="toughness rises with the crack length", ylim=(0, None))
    ax[0].legend(fontsize=8)
    ax[1].set(xlabel="$L_r$", ylabel="$K_r$, toughness from the shortest crack", title="46 failures: above the curve = prediction is safe", xlim=(0, 1), ylim=(0, None))
    bins = np.arange(0.55, 1.7, 0.05)
    for (source, method), col in zip(s, ("0.55", "tab:red", "0.8", "tab:green")):
        ax[2].hist(s[source, method], bins, histtype="step", lw=2, color=col, label="%s crack, %s" % (source, method))
    ax[2].axvline(1, color="k", lw=1)
    ax[2].set(xlabel="predicted / measured failure stress", ylabel="number of tests", title="right of 1: unsafe")
    ax[2].legend(fontsize=8, title="toughness from")
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=130)


if __name__ == "__main__":
    main()
