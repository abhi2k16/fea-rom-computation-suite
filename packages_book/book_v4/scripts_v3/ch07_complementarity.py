# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""ch07_complementarity.py -- contact law next to a penalty law, and the active-set iteration on a string (figures/ch07_complementarity.pdf)."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / "scripts"))
import palette as pal

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12.5, "pdf.fonttype": 42})
STRING, PENALTY = "#1f6f9f", "#8b5cf6"


def iterate(n=24):
    """Primal-dual active set for a string under load above a floor with two bumps."""
    x = np.linspace(0, 1, n + 2)[1:-1]; h = 1 / (n + 1)
    K = (np.diag(2 * np.ones(n)) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)) / h ** 2 * 0.02
    f = -np.ones(n) / 6.24; c = -0.72 + 0.40 * np.exp(-((x - 0.30) / 0.05) ** 2) + 0.55 * np.exp(-((x - 0.70) / 0.05) ** 2)
    cp = np.mean(np.diag(K)); A = np.zeros(n, bool); hist = []
    for _ in range(8):
        i = np.where(A)[0]; m = len(i); lam = np.zeros(n)
        if m:
            B = np.zeros((m, n)); B[np.arange(m), i] = 1
            s = np.linalg.solve(np.block([[K, -B.T], [B, np.zeros((m, m))]]), np.r_[f, c[i]]); w = s[:n]; lam[i] = s[n:]
        else:
            w = np.linalg.solve(K, f)
        g = w - c; new = (lam - cp * g) > 0; hist.append((A.copy(), w.copy(), g.copy()))
        if (new == A).all():
            break
        A = new
    return x, c, hist


def main():
    x, c, hist = iterate(); print(len(hist), [int(a.sum()) for a, *_ in hist]); sel = [0, 1, 2, len(hist) - 1]
    fig = plt.figure(figsize=(9.8, 5.4)); gs = fig.add_gridspec(2, 3, width_ratios=[1.45, 1, 1], hspace=0.38, wspace=0.12, left=0.04, right=0.995, top=0.93, bottom=0.12)
    a = fig.add_subplot(gs[:, 0]); a.set_title("(a) contact law"); a.fill_between([-1.7, 0], 0, 3.6, color=pal.PINK, alpha=0.18, lw=0)
    a.plot([0, 0], [3.6, 0], color=pal.RED, lw=4, zorder=4); a.plot([0, 3.4], [0, 0], color=pal.RED, lw=4, zorder=4); a.plot([-1.5, 0], [3.0, 0], color=PENALTY, lw=2.4, ls="--"); a.plot([0, 3.4], [0, 2.55], color=pal.INK, lw=1.4, ls=":")
    a.text(-0.85, 3.42, "penetration", ha="center", va="top", color="#b03060"); a.text(-1.62, 0.55, "penalty:\nforce needs\npenetration", color=PENALTY, va="center", fontsize=12, bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.5))
    a.text(0.16, 3.42, "closed: $g=0$, $\\lambda>0$", color=pal.RED, va="top"); a.text(0.62, 2.72, "active", color=pal.INK, va="center"); a.text(3.36, 0.2, "open: $g>0$, $\\lambda=0$", color=pal.RED, ha="right"); a.text(3.3, 1.05, "inactive", color=pal.INK, ha="right", va="center")
    a.text(1.95, 1.72, "$\\lambda=c_p\\,g$", color=pal.INK, ha="right"); a.set(xlim=(-1.7, 3.5), ylim=(-0.12, 3.6), xticks=[], yticks=[], xlabel="gap $g$", ylabel="contact force $\\lambda$")
    [a.spines[s].set_visible(False) for s in ("top", "right")]
    names = ["(b) $k=0$: no point held", "(c) $k=1$: penetrating\npoints held", "(d) $k=2$: pulling\npoints released", f"(e) $k={sel[3]}$: set unchanged"]
    for p, k in enumerate(sel):
        b = fig.add_subplot(gs[p // 2, 1 + p % 2]); A, w, g = hist[k]; bad = g < -1e-9
        b.fill_between(x, c, -1.2, color=pal.LOWER, zorder=1); b.plot(x, c, color=pal.INK, lw=1); b.plot(x, w, color=STRING, lw=2.4, zorder=3); b.plot(x[bad], w[bad], "o", color=pal.RED, ms=5, zorder=4); b.plot(x[A], w[A], "s", color=pal.LOAD, ms=5, zorder=5)
        b.set(xticks=[], yticks=[], ylim=(-1.15, 0.1)); b.set_title(names[p], fontsize=12)
    fig.savefig(BOOK / "figures" / "ch07_complementarity.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
