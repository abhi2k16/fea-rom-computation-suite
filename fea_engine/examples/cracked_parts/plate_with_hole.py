# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""From a finite element model to the life of a cracked part: plate with a hole and two fatigue cracks.

    python plate_with_hole.py

Units: N, mm, MPa.  A steel plate 200 mm wide with a hole of 20 mm is pulled by a stress that changes between 0 and 100 MPa.  A crack of 1 mm has started on each
side of the hole.  Four steps:

1. K for crack lengths of 1 to 60 mm from finite element models (one quarter of the plate; every mesh node on the crack line can be the tip, so one mesh is enough);
   check against known limits: a tiny crack at the edge of a hole, and a long crack, for which the hole does not matter.
2. Failure assessment diagram: is the plate safe today?
3. The crack length at which it fails at 100 MPa.
4. The number of load cycles until then.

Growth law: structural steel BS 4360, Janssen, Zuidema & Wanhill, Fracture Mechanics (2002), Eq. 9.11.  Strengths and toughness are ASSUMED.
For teaching and research only, not a replacement for BS 7910, R6 or API 579.  Takes about half a minute.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.sparse.linalg import spsolve

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src")]
from fea_engine import D_plane_stress, FESystem, Material, fracture_parameters, to_quadratic_mesh  # noqa: E402
from fea_engine.crack_growth import GrowthLaw, fatigue_life  # noqa: E402
from fea_engine.elements import Quad8PlaneStress  # noqa: E402
from fea_engine.fracture_assessment import FailureDiagram, k_centre_crack, yield_centre_crack  # noqa: E402
from fea_engine.mesh import Mesh, rectangle_with_hole_mesh_quarter_full  # noqa: E402

E, NU, W, H, R = 207e3, 0.3, 200.0, 500.0, 10.0
YIELD, ULTIMATE, TOUGHNESS, ROOT_M = 350.0, 500.0, 80 * np.sqrt(1000), np.sqrt(1000)                 # assumed; 80 MPa sqrt(m)
STRESS, FIRST = 100.0, 1.0


def k_table(nr=60, ntheta=32):
    """Crack lengths (from the edge of the hole) and K for a stress of 1 MPa."""
    q = rectangle_with_hole_mesh_quarter_full(W / 2, H / 2, R, nr, ntheta, grade_p=1.9)
    x, e = to_quadratic_mesh(q.nodes, q.elements)
    s = FESystem(Mesh(nodes=x, elements=e, dim=2), Quad8PlaneStress(), thickness=1.0, sparse=True)
    s.assemble_stiffness(D_plane_stress(Material(E=E, nu=NU, rho=1.0)), thickness=1.0)
    K0 = s.K.tocsr()
    top = np.flatnonzero(np.isclose(x[:, 1], H / 2))
    top = top[np.argsort(x[top, 0])]
    F = np.zeros(2 * len(x))
    for k in range(0, len(top) - 2, 2):
        F[2 * top[k:k + 3] + 1] += (x[top[k + 2], 0] - x[top[k], 0]) * np.array([1, 4, 1]) / 6
    line = np.flatnonzero(np.isclose(x[:, 1], 0))
    line = line[np.argsort(x[line, 0])]
    left = np.flatnonzero(np.isclose(x[:, 0], 0))
    corners = line[::2]                                                                                # mid nodes lie between
    a, K = [], []
    for i in range(5, len(corners) - 4):
        tip = x[corners[i]]
        if tip[0] - R > 62.0:
            break
        held = np.r_[2 * left, 2 * line[x[line, 0] > tip[0] - 1e-9] + 1]
        free = np.setdiff1d(np.arange(2 * len(x)), held)
        U = np.zeros(2 * len(x))
        U[free] = spsolve(K0[free][:, free].tocsc(), F[free])
        lower = np.arange(len(x)) + len(x)                                                         # lower half by reflection; only nodes ahead of the tip are shared
        joined = line[x[line, 0] > tip[0] - 1e-9]
        lower[joined] = joined
        nodes, disp = np.r_[x, x * [1, -1]], np.r_[U.reshape(-1, 2), U.reshape(-1, 2) * [1, -1]].ravel()
        below = lower[e][:, [1, 0, 3, 2, 4, 7, 6, 5]]                                                 # reflected elements, counter-clockwise again
        h = x[corners[i + 1], 0] - tip[0]
        ring = dict(E=E, nu=NU, angle=0.0, r_inner=min(1.5 * h, 0.45 * (tip[0] - R)), r_outer=min(3.5 * h, 0.95 * (tip[0] - R)))
        a.append(tip[0] - R)
        K.append(fracture_parameters(nodes, np.r_[e, below], disp, tip, **ring).K_I)
    return np.array(a), np.array(K), (x, e)


def assess(a, K):
    """Everything that follows from the table.  Returns a dictionary."""
    shape = PchipInterpolator(a, K / np.sqrt(a))
    k_unit = lambda v: float(shape(v)) * np.sqrt(v)
    yields = lambda v: yield_centre_crack(YIELD, R + v, W)                                             # the hole and both cracks carry nothing
    d = FailureDiagram(YIELD, ULTIMATE, E=E)
    now = d.assess(STRESS * k_unit(FIRST), STRESS, yields(FIRST), TOUGHNESS)
    last = d.critical_crack(STRESS, k_unit, yields, TOUGHNESS, FIRST, a[-1])
    end = d.assess(STRESS * k_unit(last), STRESS, yields(last), TOUGHNESS)
    law = GrowthLaw(5.01e-12, 3.1, units="m")                                                         # m per cycle and MPa sqrt(m)
    g = fatigue_life(law, lambda v: STRESS * k_unit(v), FIRST, last)
    k_alone = np.interp(TOUGHNESS / STRESS, K, a) if K[-1] * STRESS > TOUGHNESS else np.inf
    return dict(diagram=d, now=now, last=last, end=end, growth=g, k_alone=k_alone, k_unit=k_unit, yields=yields)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a, K, (x, e) = k_table()
    factor = K / np.sqrt(np.pi * a)
    print("K / (stress sqrt(pi a)): %.2f at a = %.1f mm (limit for a tiny crack at a hole: %.2f)" % (factor[0], a[0], 1.122 * 3.14))
    long = K / k_centre_crack(1.0, R + a, W)
    print("long crack, %.0f mm: %.3f times the K of a plain crack of the length 2 (R + a)" % (a[-1], long[-1]))
    r = assess(a, K)
    d, g = r["diagram"], r["growth"]
    print("today: L_r = %.2f, K_r = %.2f, load may grow by a factor %.2f" % (r["now"].L_r, r["now"].K_r, r["now"].load_factor))
    print("critical crack %.1f mm (K alone: %.1f mm), failure by %s" % (r["last"], r["k_alone"], r["end"].mode))
    print("life %.0f cycles; crack after half of it %.1f mm" % (g.life, g.length_at(g.life / 2)))

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
    ax[0].plot(a, STRESS * K / ROOT_M, "o-", ms=3, label="finite elements, hole")
    v = np.linspace(0.5, a[-1], 200)
    ax[0].plot(v, k_centre_crack(STRESS, R + v, W) / ROOT_M, "--", label="plain crack, hole counted as crack")
    ax[0].plot(v[v < 6], 1.122 * 3.14 * STRESS * np.sqrt(np.pi * v[v < 6]) / ROOT_M, ":", label="tiny crack at a hole")
    ax[0].set(xlabel="crack length a (mm)", ylabel=r"K at 100 MPa (MPa$\sqrt{\mathrm{m}}$)", title="1. Load on the crack")
    ax[0].legend(fontsize=8)
    d.plot([r["now"]], ax=ax[1])
    way = [d.assess(STRESS * r["k_unit"](q), STRESS, r["yields"](q), TOUGHNESS) for q in np.linspace(FIRST, r["last"], 60)]
    ax[1].plot([p.L_r for p in way], [p.K_r for p in way], color="tab:red", label="the crack grows")
    ax[1].plot(way[-1].L_r, way[-1].K_r, "X", color="tab:red")
    ax[1].set_title("2. and 3. Safe or not")
    ax[1].legend(fontsize=8)
    ax[2].plot(g.cycles / 1e3, g.a, color="tab:red")
    ax[2].axhline(r["last"], ls="--", color="0.5")
    ax[2].set(xlabel="load cycles (thousands)", ylabel="crack length a (mm)", title="4. Life")
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=130)


if __name__ == "__main__":
    main()
