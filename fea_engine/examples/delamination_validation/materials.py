# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Published inputs and measurements (N, mm, MPa; toughness in N/mm = kJ/m2) and a reader for the raw curves."""
from pathlib import Path

import numpy as np

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
DATA = Path(__file__).parent / "data"

# Camanho & Davila (2002) NASA/TM-2002-211737.  c_test: lever used in the tests; c_model: lever of the NASA
# model, which leaves out the lever weight.
AS4_PEEK = dict(E11=122700.0, E33=10100.0, G13=5500.0, nu12=0.25, nu13=0.25, nu23=0.45, G_Ic=0.969, G_IIc=1.719, sigma_c=80.0,
                tau_c=100.0, width=25.4, arm_thickness=1.56, length=102.0, half_span=51.0)
# From the laboratory that ran the tests: Reeder (1992) NASA TM 104210.  E11 measured in bending (18.7 Msi, Table 1);
# lever weight 1.85 lb with its centre of gravity at 0.38 in + 0.24 c beyond mid-span (Appendix A).  The ENF test was
# run on the same apparatus with c = 0.
AS4_PEEK_E11_LAB = 128900.0
LEVER_WEIGHT = 8.23


def lever_centre_of_gravity(c):
    return 25.4 * 0.38 + 0.24 * c


AS4_PEEK_TESTS = {
    "DCB": dict(kind="dcb", a0=32.9, Pmax=147.11, nasa=153.27),
    "MMB 20%": dict(kind="mmb", a0=33.7, Pmax=108.09, nasa=86.95, c_test=97.4, c_model=109.4),
    "MMB 50%": dict(kind="mmb", a0=34.1, Pmax=275.35, nasa=236.60, c_test=42.2, c_model=44.4),
    "MMB 80%": dict(kind="mmb", a0=31.4, Pmax=518.66, nasa=479.86, c_test=27.6, c_model=28.4),
    "ENF": dict(kind="enf", a0=39.3, Pmax=733.96, nasa=695.94),
}

# Bru et al. (2016) Data in Brief 6:680.  E11, E33, G13: means of the published tension/compression (or
# monotonic/cyclic) values.  G_Ic, G_IIc: means at visually observed onset.  sigma_c was measured on another plate.
# The half span and the lever length are NOT published; both were inferred from the measured stiffness and loads
# and the reported toughness values.
CARBON_EPOXY = dict(E11=136000.0, E33=7700.0, G13=3750.0, nu12=0.28, nu13=0.28, nu23=0.43, G_Ic=0.149, G_IIc=0.690, sigma_c=14.7,
                    tau_c=56.7, width=19.71, arm_thickness=1.52, length=180.0, half_span=50.0)
CARBON_EPOXY_TESTS = {
    "DCB": dict(kind="dcb", a0=48.8, end=16.0, right=36.0, files=["dcb1_1", "dcb2_1", "dcb3_1"], cracks=["dcb1_2", "dcb2_2", "dcb3_2"]),
    "ENF": dict(kind="enf", a0=35.4, end=3.4, right=14.0, files=["enf1", "enf2", "enf3", "enf4", "enf5"]),
    "MMB": dict(kind="mmb", a0=28.1, c=43.7, end=5.0, right=21.0, files=["mmb1_1", "mmb2_1", "mmb3_1", "mmb4_1"],
                cracks=["mmb1_2", "mmb2_2", "mmb3_2", "mmb4_2"]),
}
DCB_GEOMETRY = {"dcb1_2": (48.9, 19.72), "dcb2_2": (48.6, 19.64), "dcb3_2": (48.8, 19.67)}       # initial crack, width


def read_curve(name):
    """Columns load (N), deflection (mm) and, in the ``_2`` files, crack length (mm)."""
    path = DATA / ("specimen_%s.csv" % name)
    if not path.exists():
        raise FileNotFoundError("%s is missing. The raw curves are not stored in the repository: download the supplementary data of "
                                "Bru et al. (2016), https://pmc.ncbi.nlm.nih.gov/articles/PMC4773377/, and copy its specimen_*.csv files to %s"
                                % (path.name, DATA))
    rows = []
    for line in path.read_text(encoding="latin1").splitlines()[1:]:
        try:
            rows.append([float(x) for x in line.split(";") if x.strip()])
        except ValueError:
            pass
    n = max(map(len, rows))
    return np.array([r for r in rows if len(r) == n])
