# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Dynamic phase-field fracture, explicit integration and energy ledger (item 233)."""
import numpy as np
import pytest

from fea_engine.phase_field import PhaseFieldFE
from fea_engine.phase_field_dynamic import (kalthoff_winkler, kw_crack_angles, lumped_mass,
                                            solve_dynamic_explicit, stable_dt)


def _bar(nx=40, ny=2, L=40.0, H=2.0, Gc=22.2, **kw):
    xs = np.linspace(0, L, nx + 1); ys = np.linspace(0, H, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    el = [[i * (ny + 1) + j, (i + 1) * (ny + 1) + j, (i + 1) * (ny + 1) + j + 1,
           i * (ny + 1) + j + 1] for i in range(nx) for j in range(ny)]
    nodes = np.c_[X.ravel(), Y.ravel()]
    return PhaseFieldFE(nodes, np.array(el), 190e3, 0.3, Gc, 1.0, split="none", **kw), nodes


def test_lumped_mass_conserves_total_mass():
    m, _ = _bar()
    M = lumped_mass(m, 8e-9)
    assert M[0::2].sum() == pytest.approx(8e-9 * 40.0 * 2.0)
    assert np.all(M > 0)


def test_stable_dt_matches_cfl_and_blows_up_beyond_it():
    m, nodes = _bar(Gc=1e12)          # no damage: pure explicit-stability test
    rho = 8e-9
    dt = stable_dt(m, rho, safety=1.0)
    c = np.sqrt((m.lam + 2 * m.mu) / rho)
    assert 0.5 * (1.0 / c) < dt < 1.2 * (1.0 / c)          # h = 1 (x) ; CFL h/c scale
    left = np.flatnonzero(nodes[:, 0] < 1e-9)
    vel = lambda t: 5e3
    ok = solve_dynamic_explicit(m, rho, 0.9 * dt, 150, 2 * left, vel)
    assert np.all(np.isfinite(ok["U"])) and np.abs(ok["U"]).max() < 10.0
    m2, _ = _bar(Gc=1e12)
    bad = solve_dynamic_explicit(m2, rho, 1.6 * dt, 150, 2 * left, vel)
    assert not np.all(np.isfinite(bad["U"])) or np.abs(bad["U"]).max() > 1e3


def test_elastic_wave_energy_ledger_balances():
    m, nodes = _bar(nx=80, L=80.0)
    rho = 8e-9
    dt = stable_dt(m, rho, safety=0.5)
    left = np.flatnonzero(nodes[:, 0] < 1e-9)
    v0, tr = 2e3, 2e-6
    r = solve_dynamic_explicit(m, rho, dt, 120, 2 * left, lambda t: v0 * min(1.0, t / tr),
                               record_every=10)
    assert r["fracture"].max() < 1e-3 * r["external"][-1]            # essentially elastic (AT2 has no threshold)
    assert np.all(np.abs(r["balance"][3:]) < 0.02) and abs(r["balance"][-1]) < 0.005   # early transient decays
    # equipartition-like sanity: kinetic and elastic energy of the travelling pulse are comparable
    assert 0.3 < r["kinetic"][-1] / r["elastic"][-1] < 3.0
    # the energy is carried by the wave: it has advanced ~ c t
    c = np.sqrt((m.lam + 2 * m.mu) / rho)
    ux = r["U"][0::2].reshape(-1, 3)[:, 1]
    front = nodes[:, 0].reshape(-1, 3)[:, 1][np.argmax(np.abs(ux) < 1e-9 * np.abs(ux).max())]
    assert front == pytest.approx(c * r["t"][-1], rel=0.3)


def test_kalthoff_winkler_builds_and_branches_at_high_speed():
    m, bc, vel, info = kalthoff_winkler(h=2.0, v0=66e3)
    assert info["tips"] == ((50.0, 45.5), (50.0, 54.5))
    assert vel(0.0) == 0.0 and vel(2e-6) == pytest.approx(66e3)
    assert len(bc) >= 4
    rho = 8e-9
    dt = stable_dt(m, rho)
    r = solve_dynamic_explicit(m, rho, dt, int(70e-6 / dt), bc, vel, damage_every=2, record_every=50)
    assert np.all(np.abs(r["balance"][2:]) < 0.02)                  # energy ledger closes
    assert r["fracture"][-1] > 1e3 * 0 + 5e3                        # cracks formed
    up, low = kw_crack_angles(m, info)
    assert up == pytest.approx(-low, abs=1.0)                       # symmetric branches
    assert 60.0 < up < 80.0                                         # experiment ~ 70 deg


def test_kalthoff_winkler_block_is_not_damaged_with_the_stress_split_but_is_with_the_spectral_split():
    """Diagnosis for the nominal 16.5 m/s case: under the compressive pulse the impacted block (between the
    notches) has a Poisson tension that the spectral energy split turns into damage, which drains the load
    path; the stress-based driving force leaves the block intact."""
    out = {}
    for split in ("spectral", "stress"):
        m, bc, vel, info = kalthoff_winkler(h=2.0, v0=16.5e3, split=split)
        rho = 8e-9
        dt = stable_dt(m, rho)
        solve_dynamic_explicit(m, rho, dt, int(40e-6 / dt), bc, vel, damage_every=2, record_every=10 ** 6)
        cen = m.nodes[m.elems].mean(axis=1)
        blk = (cen[:, 1] > 45.5) & (cen[:, 1] < 54.5) & (cen[:, 0] < 45)
        out[split] = float(m.d[m.elems[blk]].mean())
    assert out["spectral"] > 0.05 and out["stress"] < 0.5 * out["spectral"], out


def test_pfczm_explicit_dynamic_run_closes_the_energy_ledger():
    """PF-CZM (strength-controlled) in the explicit driver with the variational spectral split: nonlinear damage
    solve every step; the ledger closes (below 4 %, 0.6 % at the end). With split='stress' it does NOT close once
    damage is large (measured -0.70 of the external work): that driving force is not variational."""
    m, bc, vel, info = kalthoff_winkler(h=2.0, v0=66e3, model="PFCZM", split="spectral", ft=300.0, ell=3.0)
    rho = 8e-9
    dt = stable_dt(m, rho)
    r = solve_dynamic_explicit(m, rho, dt, int(50e-6 / dt), bc, vel, damage_every=2, record_every=40)
    assert np.all(np.abs(r["balance"][2:]) < 0.04) and abs(r["balance"][-1]) < 0.01
    assert r["fracture"][-1] > 1000.0 and m.d.max() > 0.9
