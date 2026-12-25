# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
fit_with_gradients.py -- fit the LY556 epoxy model with polymer_laws_torch.fit and compare with the stored parameters.

  python fit_with_gradients.py                 finite differences, no torch needed        (~1 min)
  python fit_with_gradients.py --torch         exact gradients (needs torch), then finite differences; prints both times

Data: two faster pulls at 23 deg C and creep at 43 MPa and 50 deg C, as in glassy_polymer_validation.py.  The weights and time steps differ
a little from there, so the parameters do too; what counts is the error of the curves.

Measured on a PC (4 parameters, 3 tests, 10 steps each): 36 s with torch, 18 s with finite differences, same result.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
import time

import numpy as np

import ly556_validation as ly
from fea_engine import polymer_laws_torch as pl
from glassy_polymer_validation import CREEP_FIT, FITTED


def tests():
    out = []
    for rate in (1200, 12000):
        e, s = (np.array(v) for v in ly.PULL[rate])
        x = np.unique(np.r_[np.linspace(0, e[-1], 21)[1:], e])
        y = np.full(len(x), np.nan)
        y[np.searchsorted(x, e)] = s
        out.append(dict(times=x / 100 / (rate / 3.6e5), strain=x / 100, data=y))
    t = np.unique(np.r_[np.linspace(25, 200, 8), np.geomspace(215, 6000, 18), ly.CREEP[:, 0]])
    y = np.full(len(t), np.nan)
    y[np.searchsorted(t, ly.CREEP[:, 0])] = np.array(CREEP_FIT) / 100
    out.append(dict(times=t, stress=43 * np.minimum(t / 200, 1), a_T=ly.SHIFT_50, data=y))
    return out


def error(p):
    """rms error (%) of the three tests."""
    out = []
    for t in tests():
        d = t.pop("data")
        use = np.isfinite(d)
        a = {**dict(strain=None, stress=None, component=0, decades=range(-3, 17), a_T=1.0, size=None), **t}
        out.append(100 * np.sqrt(np.mean((np.array(pl._replay(pl._NumpyOps, p, **a))[use] / d[use] - 1) ** 2)))
    return out


def main():
    start = dict(E=3300.0, slope=0.05, g_inf=0.03, sigma_0=5.0)
    bounds = dict(E=(2e3, 6e3), slope=(-1, 1), g_inf=(0, 0.6), sigma_0=(1, 40))
    show = lambda name, p: print("%-20s E %.0f, slope %.4f, g_inf %.3f, sigma_0 %.2f   rms errors %s" % (
        name, p["E"], p["slope"], p["g_inf"], p["sigma_0"], " / ".join("%.1f%%" % v for v in error(p))), flush=True)
    show("start", start)
    show("stored", dict(zip(("E", "slope", "g_inf", "sigma_0"), FITTED["LY556"])))
    for g in (("torch", "difference") if "--torch" in sys.argv else ("difference",)):
        t = time.time()
        p, res = pl.fit(tests(), start, bounds, gradients=g)
        show("fit, " + g, p)
        print("   %.0f s, %d steps, cost %.3e" % (time.time() - t, res.nfev, res.cost), flush=True)


if __name__ == "__main__":
    main()
