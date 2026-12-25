# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Material that softens and cracks: strength, energy per crack area, tangent, closed cracks, ply cells."""
import numpy as np
import pytest

from fea_engine import (Bond, BondedCell, CrackingMaterial, GlassyPolymerMaterial, Material, ViscoplasticCell, ViscoplasticMaterial,
                        ViscoplasticStructure, fibre_cell_mesh)
from fea_engine.mesh import rectangle_mesh

E, NU, FT, B = 3000.0, 0.35, 75.0, np.sqrt(3) * 0.13
EPOXY = GlassyPolymerMaterial.from_decades(3500.0, NU, 0.05, 0.1, 5.0)
BASES = {"elastic": Material(E, NU), "plastic": ViscoplasticMaterial(E, NU, sigma_y=60, H=500), "glassy": EPOXY}


def pull(material, component, end, steps, size=1.0, rate=1e-3):
    """One element; the other stresses are zero."""
    c = ViscoplasticCell(rectangle_mesh(size, size, 1, 1), [material])
    e = np.linspace(0, end, steps + 1)
    _, s = c.run(e / rate, strain=lambda t: np.where(np.arange(6) == component, t * rate, np.nan))
    return e, s[:, component], c


@pytest.mark.parametrize("base", BASES)
def test_strength_in_tension_and_shear(base):
    m = CrackingMaterial(BASES[base], FT, 100.0)
    assert pull(m, 0, 0.10, 200)[1].max() == pytest.approx(FT, rel=5e-3)
    assert pull(m, 4, 0.20, 200)[1].max() == pytest.approx(FT * (1 + B) / np.sqrt(3), rel=5e-3)


@pytest.mark.parametrize("size", [0.5, 2.0])
@pytest.mark.parametrize("component", [0, 4])
def test_energy_per_crack_area_does_not_depend_on_size_or_direction(size, component):
    G = 10.0
    e, s, c = pull(CrackingMaterial(Material(E, NU), FT, G), component, 1.0 / size * 0.5 if component == 0 else 0.6 / size, 1200, size) if size > 1 else (None,) * 3
    if e is None:                                                              # strains above 0.5 are refused by the cell: test the law itself
        m = CrackingMaterial(Material(E, NU), FT, G).sized(np.array([size]))
        S = np.linalg.inv(m.C)
        x = np.linspace(0, 0.8, 4001)
        state, s = m.virgin(1), np.zeros(len(x))
        d = np.zeros(6)
        for i, v in enumerate(x):
            for _ in range(30):                                                # stress only in the chosen component
                d[component] = v
                sig, T, new = m.update(d[None], state, 0.0)
                o = [j for j in range(6) if j != component]
                if np.abs(sig[0, o]).max() < 1e-9:
                    break
                d[o] -= np.linalg.solve(T[0][np.ix_(o, o)], sig[0, o])
            state, s[i] = new, sig[0, component]
        e = x
        assert S[0, 0] == pytest.approx(1 / E)
    stored = 0.0 if component == 0 else FT ** 2 / (2 * E) - (FT * (1 + B) / np.sqrt(3)) ** 2 * (1 + NU) / E
    assert s[-1] < 0.01 * FT and size * (np.trapezoid(s, e) + stored) == pytest.approx(G, rel=0.02)


@pytest.mark.parametrize("n", [6, 12, 24])
def test_a_weak_strip_absorbs_the_same_energy_on_every_mesh(n):
    """Bar with one slightly weaker column of elements: the crack stays there, work = toughness x height."""
    L, H, G = 10.0, 2.0, 5.0
    mesh = rectangle_mesh(L, H, n + 1, 2)
    weak = (np.abs(mesh.nodes[mesh.elements].mean(axis=1)[:, 0] - L / 2) < 0.4 * L / (n + 1)).astype(int)
    size = np.sqrt(L * H / (2 * (n + 1)))                                       # elements are not square: correct the width
    m = [CrackingMaterial(Material(E, 0.0), f, G * L / (n + 1) / size, alpha=0.0) for f in (FT, 0.97 * FT)]
    x = mesh.nodes
    left, right = np.flatnonzero(x[:, 0] < 1e-9), np.flatnonzero(x[:, 0] > L - 1e-9)
    s = ViscoplasticStructure(mesh, m, np.r_[2 * left, 2 * right, 2 * left[0] + 1], phase=weak, kind="plane stress")
    u, F = np.linspace(0, 0.30, 301), []
    for v in u:
        s.step(1.0, displacement=np.r_[np.zeros(len(left)), np.full(len(right), v), 0])
        F.append(s.reaction[2 * right].sum())
    assert F[-1] < 0.01 * max(F) and max(F) == pytest.approx(0.97 * FT * H, rel=0.01)
    assert np.trapezoid(F, u) == pytest.approx(G * H, rel=0.03)


@pytest.mark.parametrize("base", BASES)
@pytest.mark.parametrize("viscosity", [0.0, 0.5])
def test_consistent_tangent(base, viscosity):
    r, N = np.random.default_rng(1), 200
    m = CrackingMaterial(BASES[base], FT, 5.0, viscosity=viscosity).sized(np.full(N, 1.0))
    eps, state = r.normal(size=(N, 6)) * 0.02, m.virgin(N)
    for f in (0.5, 1.0, 1.3):
        _, _, state = m.update(f * eps, state, 1.0)
    e = 1.5 * eps + r.normal(size=(N, 6)) * 0.004
    _, T, new = m.update(e, state, 1.0)
    assert (new[2] < state[2]).mean() > 0.4
    h = 1e-7
    fd = np.stack([(m.update(e + h * d, state, 1.0)[0] - m.update(e - h * d, state, 1.0)[0]) / (2 * h) for d in np.eye(6)], axis=2)
    assert np.quantile(np.abs(fd - T).max(axis=(1, 2)), 0.98) < 1e-4 * E           # a kink may fall inside the difference


def test_a_closed_crack_carries_pressure_and_does_not_heal():
    m = CrackingMaterial(Material(E, NU), FT, 5.0).sized(np.array([1.0]))
    s, _, state = m.update(np.array([[0.3, 0, 0, 0, 0, 0]]), m.virgin(1), 0.0)
    assert state[2][0] < 0.01
    s, _, state = m.update(np.array([[-0.01, -0.01, -0.01, 0, 0, 0]]), state, 0.0)
    assert s[0, :3] == pytest.approx(-0.01 * E / (1 - 2 * NU))
    s, _, state = m.update(np.array([[0.01, 0, 0, 0, 0, 0]]), state, 0.0)
    assert abs(s).max() < 0.01 * 0.01 * E * 2


def test_without_reaching_the_strength_nothing_changes():
    t = np.linspace(0, 1, 11)
    path = dict(strain=lambda x: np.where(np.arange(6) == 0, 0.015 * x, np.nan))
    a, b = (ViscoplasticCell(rectangle_mesh(1, 1, 1, 1), [m]).run(t, **path)[1] for m in (EPOXY, CrackingMaterial(EPOXY, FT, 100.0)))
    assert b == pytest.approx(a, abs=1e-6)


def test_ply_with_tough_epoxy_reaches_the_limit_load_in_shear():
    """Uniform stress in fibres and epoxy is a possible state, so a tough epoxy cannot fail in shear below its own strength."""
    mesh, phase = fibre_cell_mesh(0.5, "random", h=1.4, radius=3.5, n_fibres=4, seed=0)
    c = BondedCell(mesh, [CrackingMaterial(EPOXY, FT, 1e4), Material(80e3, 0.2)], phase, Bond(1e3, 1e3, 100.0, 1e5))
    s = max(c.step(5.0, strain=np.where(np.arange(6) == 4, e, np.nan), tol=1e-7)[1][4] for e in np.linspace(0, 0.06, 41)[1:])
    own = FT * (1 + B) / np.sqrt(3)
    assert own < s < 1.4 * own


def test_errors():
    with pytest.raises(ValueError):
        CrackingMaterial(EPOXY, 0.0, 1.0)
    with pytest.raises(ValueError):
        CrackingMaterial(EPOXY, FT, 0.01).sized(np.array([10.0]))
