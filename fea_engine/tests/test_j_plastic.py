# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""J with plasticity: elastic limit, energy release rate, ring independence, bending record."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import sys
from pathlib import Path

import numpy as np
import pytest

from fea_engine.fracture import fracture_parameters, j_integral_plastic
from fea_engine.viscoplasticity import ViscoplasticMaterial, ViscoplasticStructure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "cracked_parts"))
import plastic_j_integral as bar  # noqa: E402

RINGS = [(3, 6), (6, 10), (10, 16)]
A, W = bar.A, bar.W


def tension(material, kind="plane strain", load=100.0, steps=10, shift=0.0):
    """Edge-cracked half plate in tension; ``shift`` moves the tip by moving the nodes, with the same mesh."""
    nodes, el = bar.mesh(fine=1.0)
    lig = np.flatnonzero((np.abs(nodes[:, 1]) < 1e-9) & (nodes[:, 0] >= A - 1e-9))
    x = nodes[:, 0].copy()
    nodes[:, 0] = np.where(x <= A, x * (A + shift) / A, W - (W - x) * (W - A - shift) / (W - A))
    s = ViscoplasticStructure((nodes, el), [material], np.r_[2 * lig + 1, 2 * lig[np.argmax(nodes[lig, 0])]], kind=kind, quad_order=2)
    top = np.flatnonzero(np.abs(nodes[:, 1] - bar.H) < 1e-9)
    top = top[np.argsort(nodes[top, 0])]
    f = np.zeros(2 * len(nodes))
    for k in range(0, len(top) - 2, 2):
        ids = top[k:k + 3]
        f[2 * ids + 1] += load * (nodes[ids[2], 0] - nodes[ids[0], 0]) * np.array([1.0, 4.0, 1.0]) / 6
    work, old, u = 0.0, 0.0 * f, s.u.copy()
    for k in range(1, steps + 1):
        s.step(1.0, force=f * k / steps)
        work += 0.5 * (f * k / steps + old) @ (s.u - u)
        old, u = f * k / steps, s.u.copy()
    return s, f @ s.u - work                              # structure, complementary energy of the half model


@pytest.mark.parametrize("kind", ["plane strain", "plane stress"])
def test_elastic_equals_linear_routine(kind):
    m = ViscoplasticMaterial(2e5, 0.3, sigma_y=1e9)
    s, _ = tension(m, kind, steps=1)
    r = j_integral_plastic(s, (A, 0), RINGS, half=True)
    assert r.plastic_radius == 0
    for J, (ri, ro) in zip(r.rings, RINGS):
        ref = fracture_parameters(s.nodes, s.elements, s.u, (A, 0), E=2e5, nu=0.3, plane_strain=kind == "plane strain", r_inner=ri, r_outer=ro)
        assert J == pytest.approx(2 * ref.J, rel=2e-3)


@pytest.mark.parametrize("kind,load", [("plane strain", 110.0), ("plane stress", 90.0)])
def test_energy_release_rate(kind, load):
    """J equals the change of the complementary energy with the crack length."""
    m = ViscoplasticMaterial(2e5, 0.3, sigma_y=400, H=2000)
    s, _ = tension(m, kind, load, steps=60)
    r = j_integral_plastic(s, (A, 0), RINGS, half=True)
    U = [tension(m, kind, load, steps=60, shift=h)[1] for h in (-0.02, 0.02)]
    assert r.plastic_radius > 5 and r.spread < 0.01
    assert r.J == pytest.approx((U[1] - U[0]) / 0.02, rel=0.01)           # 2 for the two halves, over 2 * 0.02
    thin, _ = tension(m, kind, load, steps=60)
    assert j_integral_plastic(thin, (A, 0), RINGS, half=True, thickness=2.0).J == pytest.approx(r.J / 2)


def test_bending_record():
    M, field, record, elastic, last = bar.study(peak_stress=200.0, steps=20, points=(10, 20))
    assert field == pytest.approx(record, rel=0.02)
    assert field[-1] > 1.2 * elastic[-1] and last.spread < 0.01


@pytest.mark.parametrize("material", [ViscoplasticMaterial(2e5, 0.3, sigma_y=300, H=1000, Q=100, b=20),
                                      ViscoplasticMaterial(2e5, 0.3, curve=((0, 300), (0.01, 350), (0.1, 420))),
                                      ViscoplasticMaterial(2e5, 0.3, curve=lambda p: (300 + 500 * p, 500 + 0 * p))])
def test_plastic_work_is_the_integral_of_the_yield_stress(material):
    p = np.linspace(1e-4, 0.15, 7)
    h = 1e-6
    slope = (material.plastic_work(p + h) - material.plastic_work(p - h)) / (2 * h)
    assert slope == pytest.approx(material.yield_stress(p), rel=1e-5)
    assert material.plastic_work(0.0) == pytest.approx(0.0)


def test_refused_cases():
    s, _ = tension(ViscoplasticMaterial(2e5, 0.3, sigma_y=400, kinematic=((1000.0, 0.0),)), steps=1)
    with pytest.raises(ValueError):
        j_integral_plastic(s, (A, 0), RINGS)
    s, _ = tension(ViscoplasticMaterial(2e5, 0.3, sigma_y=1e9), steps=1)
    with pytest.raises(ValueError):
        j_integral_plastic(s, (A, 0), [(6, 3)])
