# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Phase-field benchmark set (item 231)."""
import json

import numpy as np
import pytest

from fea_engine.phase_field_benchmarks import (build_sent, crack_path, default_schedule,
                                               griffith_reference, run_sent)


def test_griffith_reference_is_self_consistent():
    g = griffith_reference(30)
    E, nu = 210.0, 0.3
    assert g["K_I_per_unit"] > 0 and abs(g["ratio_KII_KI"]) < 0.05
    # J = K_I^2 (1 - nu^2) / E in plane strain, to the accuracy of the ring integral
    assert g["J_per_unit_sq"] == pytest.approx(g["K_I_per_unit"] ** 2 * (1 - nu ** 2) / E, rel=0.04)
    # elastic stiffness is that of the notched plate: below the intact E*1*1 / 1 = E'
    assert 0 < g["stiffness"] < E / (1 - nu ** 2)
    assert g["force_c"] == pytest.approx(g["stiffness"] * g["amp_c"])


def test_build_sent_boundary_conditions_and_record():
    for loading, comp in (("tension", 1), ("shear", 0)):
        m, fixed, fv, load, pat, rec = build_sent(12, loading)
        assert np.all(load % 2 == comp) and len(load) == 13
        assert rec.h_over_ell == pytest.approx(0.5) and rec.element.startswith("Quad4")
        assert rec.n_elements == 144
    with pytest.raises(ValueError):
        build_sent(12, "torsion")
    d = json.loads(rec.to_json())
    assert d["name"] == "SENT-shear" and d["precrack"].startswith("geometric slit")


def test_run_sent_reports_reproducibility_data_and_griffith_comparison():
    rec, curves, m = run_sent(12, "tension", "staggered",
                              schedule=np.r_[np.linspace(0, 4e-3, 5)[1:],
                                             np.arange(4.5e-3, 9e-3, 5e-4)])
    r = rec.results
    assert not r["failed"] and rec.solver == "staggered"
    assert rec.tolerances["energy"] == 1e-6 and rec.schedule["n_steps"] == len(curves["amp"])
    assert r["total_iterations"] >= r["max_iterations_per_step"] > 0
    # onset within a factor of two of the Griffith value (phase-field overshoot grows with ell/a)
    assert 0.8 < r["peak_amp_over_griffith"] < 2.0
    assert 0.5 < r["peak_force_over_griffith"] < 1.1
    pts, ang = crack_path(m)
    assert len(pts) > 0 and np.isfinite(ang)          # (the crack angle is only meaningful on finer meshes)
    assert json.loads(rec.to_json())["results"]["peak_force"] == pytest.approx(r["peak_force"])
    assert default_schedule("tension")[-1] > default_schedule("tension")[0]


def test_bfgs_monolithic_matches_newton_monolithic_with_bounded_work():
    from fea_engine.phase_field_benchmarks import run_sent
    rn, _, _ = run_sent(n=14, loading="tension", solver="monolithic")
    rb, _, _ = run_sent(n=14, loading="tension", solver="bfgs")
    a, b = rn.results, rb.results
    assert not b["failed"]
    assert abs(b["peak_force"] / a["peak_force"] - 1.0) < 2e-3
    assert abs(b["peak_amp"] / a["peak_amp"] - 1.0) < 2e-2
    # work is counted, not timed: wall-clock comparisons fail at random when tests run in parallel.  A BFGS iteration is cheap
    # (no new factorisation in most of them); on this small mesh both solvers take about the same time.
    assert b["total_iterations"] < 7 * a["total_iterations"]


def test_adaptive_restart_subdivides_the_failure_increment_once():
    import numpy as np
    from fea_engine.phase_field_benchmarks import run_sent, default_schedule
    full = default_schedule("tension", 2.0, 14)
    coarse = np.linspace(full[0], full[-1], 10)
    rec0, c0, _ = run_sent(n=14, loading="tension", solver="staggered", schedule=coarse)
    rec1, c1, _ = run_sent(n=14, loading="tension", solver="staggered", schedule=coarse,
                           run_kw=dict(adaptive=True))
    assert len(c1["amp"]) == len(c0["amp"]) + 9      # one increment redone in 10 pieces
    assert np.all(np.diff(c1["amp"]) > 0)


def test_bfgs_pfczm_matches_staggered_with_positive_definite_preconditioner():
    from fea_engine.phase_field_benchmarks import run_sent
    ra, _, _ = run_sent(n=14, loading="tension", solver="staggered", model="PFCZM", ft=1.0,
                        split="amor", with_reference=False)
    rb, _, _ = run_sent(n=14, loading="tension", solver="bfgs", model="PFCZM", ft=1.0,
                        split="amor", with_reference=False)
    a, b = ra.results, rb.results
    assert not b["failed"]
    assert abs(b["peak_force"] / a["peak_force"] - 1.0) < 0.01
