# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
run_validation.py -- worked example: delamination tests against experiments.

Predicts DCB, ENF and lever-loaded MMB tests on two composites with the sharp-interface phase-field model:

  python run_validation.py peek            AS4/PEEK: five peak loads from published inputs, two softening laws,
                                           and a comparison with NASA's own prediction           (~15 min)
  python run_validation.py carbon          carbon/epoxy: full load curves; a rising mode I toughness is
                                           fitted to the DCB crack-growth data only, then ENF and MMB are
                                           predicted                                              (~1.5 h; can be interrupted)
  python run_validation.py carbon --quick  the same on a coarser mesh with fewer steps

Writes figures and a table next to this file.  See README.md for the findings and their limits.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from fea_engine.phase_field_specimens import DelaminationSpecimen, RCurve, beam_onset, dcb_toughness
from materials import (AS4_PEEK, AS4_PEEK_E11_LAB, AS4_PEEK_TESTS, CARBON_EPOXY, CARBON_EPOXY_TESTS, DCB_GEOMETRY, LEVER_WEIGHT,
                       lever_centre_of_gravity, read_curve)

HERE = Path(__file__).parent


PEEK_VARIANTS = {                                         # lever, real test (lab E11, lever weight), B-K exponent, softening exponent p
    "long-tail softening (p = 1.5), linear mixing": ("c_test", True, None, 1.5),
    "linear softening, B-K": ("c_test", True, 2.284, 1.0),
    "linear softening, linear mixing": ("c_test", True, None, 1.0),
    "NASA's inputs and laws": ("c_model", False, 2.284, 1.0),
}
TAIL, LINEAR, LINMIX, CODE = PEEK_VARIANTS
ELEMENTS_PER_ELL = 12                                     # 5 gives peak loads up to 4% too high


def peek_case(job):
    name, variant = job
    store = HERE / "cache" / ("%s_%d.json" % (name.replace(" ", "").replace("%", ""), list(PEEK_VARIANTS).index(variant)))
    if store.exists():                                       # finished in an earlier run; delete the folder to recompute
        r, onset, mix = json.loads(store.read_text())
        return job, {k: np.array(v) for k, v in r.items()}, onset, mix
    lever, real, eta, p = PEEK_VARIANTS[variant]
    t = AS4_PEEK_TESTS[name]
    mat = dict(AS4_PEEK, E11=AS4_PEEK_E11_LAB) if real else AS4_PEEK
    kind, c = t["kind"], t.get(lever)
    if name == "ENF" and real:
        kind, c = "mmb", 0.0                                # run on the MMB apparatus
    lw = (LEVER_WEIGHT, lever_centre_of_gravity(c)) if real and kind == "mmb" else None
    s = DelaminationSpecimen(kind, mat, t["a0"], c=c, eta=eta, ell_over_h=ELEMENTS_PER_ELL, window=(1.5, 6.0 if name in ("MMB 80%", "ENF") else 4.0), lever_weight=lw, p=p)
    onset, mix = beam_onset(kind, mat, t["a0"], c, eta, lever_weight=lw)
    d0 = onset / s.elastic_stiffness()
    r = s.run(d0 * np.r_[0.4, 0.6, 0.8, np.arange(0.9, 1.4, 0.03)], stop_drop=0.97)
    if r["P"].argmax() == len(r["P"]) - 1:
        raise RuntimeError("%s, %s: the load is still rising (%s)" % (name, variant, s.stopped))
    print("  %s, %s: peak %.1f N (%s)" % (name, variant, r["P"].max(), s.stopped), flush=True)
    store.parent.mkdir(exist_ok=True)
    store.write_text(json.dumps(({k: v.tolist() for k, v in r.items()}, onset, mix)))
    return job, r, onset, mix


STATE = ("U", "phi", "w", "_last", "_work")


def carbon_case(job):
    """One load curve.  The state is saved after every step in cache/, so an interrupted run continues where it stopped."""
    name, label, G_Ic, G_IIc, quick = job
    t = CARBON_EPOXY_TESTS[name]
    n_ell = 5 if quick else ELEMENTS_PER_ELL
    store = HERE / "cache" / ("carbon_%s_%s_%d.npz" % (name, label.replace(" ", "_"), n_ell))
    store.parent.mkdir(exist_ok=True)
    s = DelaminationSpecimen(t["kind"], dict(CARBON_EPOXY, G_Ic=G_Ic, G_IIc=G_IIc), t["a0"], c=t.get("c"), ell=0.8 if quick else 0.5, ell_over_h=n_ell,
                             window=(1.5, t["right"]))
    K, stopped = s.elastic_stiffness(), ""
    if store.exists():
        with np.load(store) as f:
            for k in STATE:
                setattr(s.m, k, f[k])
            s.m._set_mix(f["mix"])
            s.curve, stopped = {k: f[k].tolist() for k in s.curve}, str(f["stopped"])
    growth = t["right"] - 2.0                                 # the last steps before the coarse mesh are very slow
    if not stopped and s.front() > t["a0"] + growth:
        stopped = "end of fine mesh"

    def save(*_):
        tmp = store.with_name("tmp_" + store.name)
        np.savez(tmp, mix=s.m.mix, stopped=stopped, **{k: getattr(s.m, k) for k in STATE}, **s.curve)
        tmp.replace(store)
    if not stopped:
        n = {"DCB": 128, "ENF": 68, "MMB": 80}[name] // (2 if quick else 1)
        s.run(np.linspace(0, t["end"], n + 1)[1:], stop_drop=0.0, max_growth=growth, callback=save)
        stopped = s.stopped
        save()
    print("  %s, %s: peak %.1f N (%s)" % (name, label, max(s.curve["P"]), stopped), flush=True)
    return (name, label), s.result(), K, stopped


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("\n".join("  ".join("%s=%s" % kv for kv in r.items()) for r in rows))


def peek(pool, plt):
    jobs = [(n, v) for n in AS4_PEEK_TESTS for v in PEEK_VARIANTS if not (v == LINMIX and not n.startswith("MMB"))]
    res = {job: (r, onset, mix) for job, r, onset, mix in pool.map(peek_case, jobs)}

    def peak(n, v):                                          # the mixing law does not matter in pure mode I or II
        return res.get((n, v), res[n, LINEAR])[0]["P"].max()
    rows, fig, ax = [], *plt.subplots(1, 2, figsize=(13, 4.8))
    for (n, t), col in zip(AS4_PEEK_TESTS.items(), plt.cm.viridis(np.linspace(0, 0.85, 5))):
        r = res[n, LINEAR][0]
        err = {v + " err_%": round(100 * (peak(n, v) / t["Pmax"] - 1), 1) for v in (TAIL, LINEAR, LINMIX)}
        rows.append(dict({"test": n, "measured_N": t["Pmax"]}, **err, **{
            "NASA_2002 err_%": round(100 * (t["nasa"] / t["Pmax"] - 1), 1), "NASA_2002_N": t["nasa"], "same inputs and laws, this model N": round(peak(n, CODE), 1),
            "difference_%": round(100 * (peak(n, CODE) / t["nasa"] - 1), 1)}))
        ax[0].plot(r["delta"], r["P"], color=col, label=n)
        ax[0].axhline(t["Pmax"], color=col, ls=":", lw=1)
    rows.append({k: "mean abs" if k == "test" else round(float(np.mean([abs(r[k]) for r in rows])), 1) if k.endswith("%") else "" for k in rows[0]})
    write(HERE / "as4_peek_results.csv", rows)
    x = np.arange(5)
    ax[0].set(xlabel="load-point displacement (mm)", ylabel="load (N)", title="AS4/PEEK, linear softening: prediction (solid), measured peak (dotted)")
    ax[0].legend()
    for k, (key, lab, col) in enumerate(((TAIL + " err_%", "this model, long-tail softening", "#9fd3c7"), (LINEAR + " err_%", "this model, linear softening (NASA's laws)", "#2a788e"),
                                         ("NASA_2002 err_%", "NASA cohesive model (2002)", "#bbbbbb"))):
        ax[1].bar(x + 0.27 * (k - 1), [r[key] for r in rows[:5]], 0.26, label=lab, color=col)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xticks(x, list(AS4_PEEK_TESTS))
    ax[1].set(ylabel="error in peak load (%)", title="Error against the measured peak load")
    ax[1].legend(fontsize=8.5, loc="lower right")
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
    a.add_argument("--workers", type=int, default=2, help="carbon needs about 2 GB of memory per worker")
    o = a.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with ProcessPoolExecutor(o.workers) as pool:
        peek(pool, plt) if o.material == "peek" else carbon(pool, plt, o.quick)


if __name__ == "__main__":
    main()
