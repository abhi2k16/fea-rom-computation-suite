# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""A pressure vessel: why K alone gives the wrong crack length here.

    python pressure_vessel.py

Units: N, mm, MPa.  Aluminium vessel, 250 mm in diameter, wall 5 mm, yield strength 330 MPa, toughness K_Ic = 41 MPa sqrt(m), pressure 9.9 MPa (hoop stress 75 % of
yield): worked example of D. Roylance, Introduction to Fracture Mechanics, MIT (2001), https://web.mit.edu/course/3/3.11/www/modules/frac.pdf .  The ultimate
strength (400 MPa) and E (69 GPa) are ASSUMED; they are not part of that example.

The text divides (K_Ic / hoop stress)^2 by pi and gets a tolerable crack of about 9 mm.  Here the same vessel is checked in three steps: is K valid, what does the
assessment diagram say about a crack through the wall, and what about one that is still inside the wall.  For teaching and research only, not a
replacement for BS 7910, R6 or API 579.  Takes a few seconds.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "src")]
from fea_engine.fracture_assessment import (FailureDiagram, check_validity, k_pipe_axial_crack, k_surface_crack,  # noqa: E402
                                            yield_surface_crack)

T, RADIUS, YIELD, ULTIMATE, E, K_IC = 5.0, 125.0, 330.0, 400.0, 69e3, 41 * np.sqrt(1000)
PRESSURE = 0.75 * YIELD * T / RADIUS
HOOP = RADIUS / T                                                                                      # hoop stress for a pressure of 1
DIAGRAM = FailureDiagram(YIELD, ULTIMATE, E=E)


def bulging(a):
    """Factor of Folias: the faces of a crack through the wall of a pipe bend outwards."""
    return k_pipe_axial_crack(1.0, a, RADIUS, T) / (HOOP * np.sqrt(np.pi * a))


def k_through(a):
    """K for a pressure of 1, crack of length 2 a through the wall."""
    return k_pipe_axial_crack(1.0, a, RADIUS, T)


def yield_through(a):
    """Pressure at which the wall beside that crack yields."""
    return YIELD / (HOOP * bulging(a))


def surface(a, ratio=0.5):
    """Failure pressure for a surface crack of depth a and length 2 a / ratio.  K at the deepest point and at the surface, the larger one counts.

    Formula of a flat plate; pressure on the crack faces is added to the hoop stress."""
    K = max(k_surface_crack(HOOP + 1.0, a, a / ratio, T, phi=[0.0, np.pi / 2]))
    return DIAGRAM.assess(K, 1.0, yield_surface_crack(YIELD, a, a / ratio, T) / HOOP, K_IC).load_factor


def results():
    k_alone = (K_IC / (PRESSURE * HOOP)) ** 2 / np.pi
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        valid = check_validity(K_IC, YIELD, k_alone, thickness=T)
    through = DIAGRAM.critical_crack(PRESSURE, k_through, yield_through, K_IC, 0.1, 20.0)
    return dict(k_alone=k_alone, valid=valid, warnings=[str(v.message) for v in w], through=through, at_k_alone=DIAGRAM.failure_load(k_through, yield_through, k_alone, K_IC),
                surface={d: surface(d * T) for d in (0.2, 0.4, 0.6, 0.8)})


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = results()
    print("pressure %.1f MPa, hoop stress %.1f MPa" % (PRESSURE, PRESSURE * HOOP))
    print("K alone, flat plate: a = %.1f mm" % r["k_alone"])
    for text in r["warnings"]:
        print("  warning:", text)
    print("diagram, crack through the wall: a = %.1f mm; a vessel with a = %.1f mm fails at %.1f MPa" % (r["through"], r["k_alone"], r["at_k_alone"]))
    for d, p in r["surface"].items():
        print("surface crack, depth %.0f %% of the wall: fails at %.1f MPa%s" % (100 * d, p, "" if p > PRESSURE else "  < working pressure"))

    a = np.linspace(0.3, 15, 120)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    ax[0].plot(a, np.minimum(K_IC / (HOOP * np.sqrt(np.pi * a)), 30), "--", label="K alone, flat plate")
    ax[0].plot(a, DIAGRAM.failure_load(k_through, yield_through, a, K_IC), label="assessment diagram, vessel")
    ax[0].axhline(PRESSURE, color="0.5", ls=":", label="working pressure")
    ax[0].plot([r["k_alone"], r["through"]], [PRESSURE] * 2, "o", color="tab:red")
    ax[0].set(xlabel="half length a of a crack through the wall (mm)", ylabel="pressure at failure (MPa)", ylim=(0, 25))
    ax[0].legend()
    s = [0.3, r["through"], r["k_alone"]]
    DIAGRAM.plot([DIAGRAM.assess(PRESSURE * k_through(v), PRESSURE, yield_through(v), K_IC) for v in s], ax=ax[1])
    for v in s:
        p = DIAGRAM.assess(PRESSURE * k_through(v), PRESSURE, yield_through(v), K_IC)
        ax[1].annotate("a = %.1f mm" % v, (p.L_r, p.K_r), xytext=(6, -12), textcoords="offset points")
    ax[1].set_title("working pressure, three crack lengths", fontsize=10)
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=130)


if __name__ == "__main__":
    main()
