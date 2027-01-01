# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""The two examples in examples/cracked_parts."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "examples" / "cracked_parts"))
import plate_with_hole as plate  # noqa: E402
import pressure_vessel as vessel  # noqa: E402

from fea_engine.fracture_assessment import k_centre_crack  # noqa: E402


def test_pressure_vessel():
    r = vessel.results()
    assert vessel.PRESSURE == pytest.approx(9.9) and r["k_alone"] == pytest.approx(8.74, abs=0.01)
    assert len(r["warnings"]) == 2 and r["through"] == pytest.approx(5.9, abs=0.05) and r["at_k_alone"] < vessel.PRESSURE
    p = [r["surface"][d] for d in (0.2, 0.4, 0.6, 0.8)]
    assert p == sorted(p, reverse=True) and p[1] > vessel.PRESSURE > p[2]


def test_plate_with_hole():
    a, K, _ = plate.k_table(nr=40, ntheta=24)                                                          # coarser than in the example
    long = (a > 40) & (a < 62)
    assert np.allclose(K[long], k_centre_crack(1.0, plate.R + a[long], plate.W), rtol=0.012)
    assert 2.5 < K[0] / np.sqrt(np.pi * a[0]) < 1.122 * 3.14                                            # below the limit for a tiny crack
    r = plate.assess(a, K)
    assert r["last"] == pytest.approx(54.6, abs=0.3) and r["growth"].life == pytest.approx(229600, rel=0.02) and r["last"] < r["k_alone"]
