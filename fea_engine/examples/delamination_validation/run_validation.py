# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
run_validation.py -- worked example: delamination tests against experiments.

Predicts DCB, ENF and lever-loaded MMB tests on two composites with the sharp-interface phase-field model:

  python run_validation.py peek            AS4/PEEK: five peak loads, published inputs, nothing fitted  (~2 min)
  python run_validation.py carbon          carbon/epoxy: full load curves; a rising mode I toughness is
                                           fitted to the DCB crack-growth data only, then ENF and MMB are
                                           predicted                                              (~10 min)
  python run_validation.py carbon --quick  the same on a coarser mesh with fewer steps

Writes figures and a table next to this file.  See README.md for the findings and their limits.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from fea_engine.phase_field_specimens import DelaminationSpecimen, RCurve, beam_onset, dcb_toughness
from materials import AS4_PEEK, AS4_PEEK_TESTS, CARBON_EPOXY, CARBON_EPOXY_TESTS, DCB_GEOMETRY, read_curve

HERE = Path(__file__).parent


def peek_case(job):
    name, lever, eta = job
    t = AS4_PEEK_TESTS[name]
    c = t.get("c_" + lever)
    right = 10.0 if t["kind"] == "dcb" else min(10.0, AS4_PEEK["half_span"] - t["a0"] - 0.5)
    s = DelaminationSpecimen(t["kind"], AS4_PEEK, t["a0"], c=c, eta=eta, window=(1.5, right))
    onset, mix = beam_onset(t["kind"], AS4_PEEK, t["a0"], c, eta)
    d0 = onset / s.elastic_stiffness()
    r = s.run(d0 * np.r_[0.4, 0.6, 0.7, np.arange(0.78, 1.2, 0.03), np.arange(1.22, 1.6, 0.05)], stop_drop=0.97)
    return job, r, onset, mix


def carbon_case(job):
    name, label, G_Ic, G_IIc, quick = job
    t = CARBON_EPOXY_TESTS[name]
    s = DelaminationSpecimen(t["kind"], dict(CARBON_EPOXY, G_Ic=G_Ic, G_IIc=G_IIc), t["a0"], c=t.get("c"), ell=0.8 if quick else 0.5,
                             window=(1.5, t["right"]))
    n = {"DCB": 128, "ENF": 68, "MMB": 80}[name] // (2 if quick else 1)
    r = s.run(np.linspace(0, t["end"], n + 1)[1:], stop_drop=0.0)
    return (name, label), r, s.elastic_stiffness(), s.stopped


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("\n".join("  ".join("%s=%s" % kv for kv in r.items()) for r in rows))


def peek(pool, plt):
    jobs = [(n, lever, eta) for n, t in AS4_PEEK_TESTS.items() for lever, eta in ((("test", None), ("test", 2.284), ("model", None))
                                                                                  if t["kind"] == "mmb" else (("test", None),))]
    res = {j: (r, on, mix) for j, r, on, mix in pool.map(peek_case, jobs)}
    rows, fig, ax = [], *plt.subplots(1, 2, figsize=(12, 4.6))
    for (n, t), col in zip(AS4_PEEK_TESTS.items(), plt.cm.viridis(np.linspace(0, 0.85, 5))):
        err = lambda p: round(100 * (p / t["Pmax"] - 1), 1)
        get = lambda *v: next(res[k][0]["P"].max() for k in [(n,) + v, (n, "test", None)] if k in res)
        r = res[n, "test", None]
        rows.append({"test": n, "measured_N": t["Pmax"], "model_N": round(get("test", None), 1), "model_err_%": err(get("test", None)),
                     "BK_err_%": err(get("test", 2.284)), "NASA_lever_err_%": err(get("model", None)), "NASA_model_err_%": err(t["nasa"]),
                     "beam_onset_N": round(r[1], 1)})
        ax[0].plot(r[0]["delta"], r[0]["P"], color=col, label=n)
        ax[0].axhline(t["Pmax"], color=col, ls=":", lw=1)
    write(HERE / "as4_peek_results.csv", rows)
    x = np.arange(5)
    ax[0].set(xlabel="load-point displacement (mm)", ylabel="load (N)", title="AS4/PEEK: prediction (solid), measured peak (dotted)")
    ax[0].legend()
    ax[1].bar(x - 0.2, [r["model_err_%"] for r in rows], 0.38, label="this model, test lever", color="#2a788e")
    ax[1].bar(x + 0.2, [r["NASA_model_err_%"] for r in rows], 0.38, label="NASA cohesive model (2002)", color="#bbbbbb")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xticks(x, list(AS4_PEEK_TESTS))
    ax[1].set(ylabel="error in peak load (%)", title="Error against the measured peak load")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(HERE / "as4_peek_validation.png", dpi=130)


def fit_mode_I():
    """Resistance curve from the three DCB specimens only."""
    da, G = [], []
    for n, (a0, b) in DCB_GEOMETRY.items():
        d = read_curve(n)
        da.append(d[:, 2] - a0)
        G.append(dcb_toughness(d[:, 0], d[:, 1], d[:, 2], b)[0])
    da, G = np.concatenate(da), np.concatenate(G)
    return RCurve.fit(da, G), da, G


def carbon(pool, plt, quick):
    rc, da, G = fit_mode_I()
    print("mode I toughness fitted to the DCB data:", rc)
    GII = CARBON_EPOXY["G_IIc"]
    models = {"constant onset toughness": (CARBON_EPOXY["G_Ic"], GII, "0.45", "--"),
              "rising mode I": (rc, GII, "#2a788e", "-"),
              "rising mode I and II": (rc, rc.scaled(GII / rc.G0), "#d1495b", "-")}
    jobs = [(t, k, v[0], v[1], quick) for t in CARBON_EPOXY_TESTS for k, v in models.items() if not (t == "DCB" and k.endswith("II"))]
    jobs = [j for j in jobs if not (j[0] == "ENF" and j[1] == "rising mode I")]           # pure mode II: same as constant
    res = {k: v for k, *v in pool.map(carbon_case, jobs)}
    rows, fig, ax = [], *plt.subplots(2, 2, figsize=(12, 8.4))
    for x, (name, t) in zip(ax.ravel(), CARBON_EPOXY_TESTS.items()):
        meas = [read_curve(f) for f in t["files"]]
        for i, d in enumerate(meas):
            x.plot(d[:, 1], d[:, 0], color="0.75", lw=1, label="measured" if i == 0 else None)
        peaks = [d[:, 0].max() for d in meas]
        for label, (_a, _b, col, ls) in models.items():
            if (name, label) not in res:
                continue
            r, K, stop = res[name, label]
            x.plot(r["delta"], r["P"], color=col, ls=ls, lw=2, label=label)
            row = {"test": name, "model": label, "peak_N": round(r["P"].max(), 1), "measured_N": "%.0f-%.0f" % (min(peaks), max(peaks)),
                   "err_vs_mean_%": round(100 * (r["P"].max() / np.mean(peaks) - 1), 1), "load_at_same_crack": "", "stopped": stop}
            if "cracks" in t:                                               # measured / model load at the same crack length
                d = np.vstack([read_curve(f) for f in t["cracks"]])
                i = int(np.argmax(r["front"] > t["a0"] + 0.3))
                f, k = np.unique(r["front"][i:], return_index=True)
                q = (d[:, 2] > t["a0"] + 1.0) & (d[:, 2] < f[-1])
                ratio = d[q, 0] / np.interp(d[q, 2], f, r["P"][i:][k])
                row["load_at_same_crack"] = "%.2f +- %.2f (n=%d)" % (ratio.mean(), ratio.std(), q.sum())
            rows.append(row)
        x.set(title="carbon/epoxy " + name, xlabel="displacement (mm)", ylabel="load (N)")
        x.legend(fontsize=9)
    x = ax[1, 1]
    x.plot(da, 1e3 * G, "o", color="0.55", ms=5, label="DCB data (modified beam theory)")
    s = np.linspace(0, 36, 200)
    x.plot(s, 1e3 * rc(s), color="#2a788e", lw=2, label="fit: %.0f to %.0f J/m2, length %.1f mm" % (1e3 * rc.G0, 1e3 * rc.G1, rc.length))
    x.set(title="Mode I toughness, fitted to the DCB only", xlabel="crack growth (mm)", ylabel="toughness (J/m2)")
    x.legend(fontsize=9)
    write(HERE / "carbon_epoxy_results.csv", rows)
    fig.tight_layout()
    fig.savefig(HERE / "carbon_epoxy_validation.png", dpi=130)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("material", choices=["peek", "carbon"])
    a.add_argument("--quick", action="store_true", help="coarser mesh and fewer steps (carbon only)")
    a.add_argument("--workers", type=int, default=4)
    o = a.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with ProcessPoolExecutor(o.workers) as pool:
        peek(pool, plt) if o.material == "peek" else carbon(pool, plt, o.quick)


if __name__ == "__main__":
    main()
