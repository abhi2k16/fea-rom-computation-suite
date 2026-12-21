# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
test_reduced_track.py -- domain split (154), reduced explicit integrator (155), adaptive controller (156) and history
recovery (158). Fixture: a chain of n unit masses with cubic springs f(eps) = eps + beta eps^3 (node -1 fixed),
loaded at the free end; element e has strain u_e - u_{e-1}. Oracles: exactness of limiting cases (identity basis equals
the plain central difference; the "reduced" mode equals the "full" mode), and error against the full-order run.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest

from rom_engine.domain_split import split_elements
from rom_engine.explicit_reduced_dynamics import ReducedExplicitIntegrator, stable_step, step_operations
from rom_engine.adaptive_rom import (AdaptiveROMController, FixedInterval, IndicatorPolicy, CallablePolicy,
                                     pod_ecsw_builder)
from rom_engine.history_recovery import GappyRecovery, CatchUpRecovery, RefreshRecovery, recovery_error

N, BETA, DT = 60, 200.0, 0.1
ELEM_DOFS = [np.array([0])] + [np.array([e - 1, e]) for e in range(1, N)]


def elem_force(e, ul):
    if e == 0:
        eps = ul[0]
        return np.array([eps + BETA * eps ** 3])
    eps = ul[1] - ul[0]
    f = eps + BETA * eps ** 3
    return np.array([-f, f])


def f_int(u):
    out = np.zeros(N)
    for e in range(N):
        out[ELEM_DOFS[e]] += elem_force(e, u[ELEM_DOFS[e]])
    return out


SHAPE = np.sin(np.pi * (np.arange(N) + 1) / (2 * N + 1))
SHAPE = SHAPE / np.abs(SHAPE).max()


def f_ext(t):
    return 0.02 * np.sin(0.012 * t) * SHAPE      # slow body load with the first mode's shape: smooth, low-rank response


def run_full(n_steps, dt=DT, amp=1.0):
    u = np.zeros(N); u_prev = np.zeros(N)
    out = [u.copy()]
    for k in range(n_steps):
        u_next = 2 * u - u_prev + dt ** 2 * (amp * f_ext(k * dt) - f_int(u))
        u_prev, u = u, u_next
        out.append(u.copy())
    return np.array(out)


def linear_K():
    K = 2.0 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
    K[-1, -1] = 1.0
    return K


# ----------------------------------------------------------------------------- 154
def test_split_by_mask_and_interface_goes_full():
    sp = split_elements(ELEM_DOFS, reduced=lambda e: e < 30)
    assert sp.ratio == 0.5
    assert 29 in sp.interface_dofs                      # shared by element 29 (reduced) and 30 (full)
    assert set(sp.interface_dofs) <= set(sp.full_dofs)  # interface DOFs belong to the full-order side
    assert not set(sp.reduced_dofs) & set(sp.full_dofs)
    assert len(set(sp.reduced_dofs) | set(sp.full_dofs)) == N


def test_split_by_score_ratio_and_keep_full():
    score = np.arange(N, dtype=float)
    sp = split_elements(ELEM_DOFS, score=score, target_ratio=0.75, keep_full_dofs=[0, 1])
    assert 0 not in sp.reduced_elements and 1 not in sp.reduced_elements      # elements touching dofs 0, 1
    assert 2 not in sp.reduced_elements and 3 in sp.reduced_elements          # element 2 has dofs [1, 2]
    assert len(sp.reduced_elements) == 45 - 3           # 45 chosen by score, elements 0, 1, 2 forced back
    sp2 = split_elements(ELEM_DOFS, reduced=np.ones(N, bool), keep_full_elements=[N - 1])
    assert N - 1 in sp2.full_elements and len(sp2.reduced_elements) == N - 1


def test_split_validation():
    with pytest.raises(ValueError):
        split_elements(ELEM_DOFS)
    with pytest.raises(ValueError):
        split_elements(ELEM_DOFS, reduced=np.ones(N, bool), score=np.zeros(N), target_ratio=0.5)
    with pytest.raises(ValueError):
        split_elements(ELEM_DOFS, score=np.zeros(N), target_ratio=1.5)
    with pytest.raises(ValueError):
        split_elements(ELEM_DOFS, reduced=np.ones(3, bool))


# ----------------------------------------------------------------------------- 155
def test_identity_basis_equals_plain_central_difference():
    integ = ReducedExplicitIntegrator(np.eye(N), np.ones(N), f_ext, f_int=f_int)
    X, info = integ.run(np.zeros(N), np.zeros(N), DT, 80)
    ref = run_full(80)
    assert np.abs(X - ref).max() < 1e-12
    assert info["n_steps"] == 80 and info["seconds"] >= 0.0


def test_reduced_mode_equals_full_mode_on_a_subspace():
    w, V = np.linalg.eigh(linear_K())
    Phi = V[:, :8]
    full = ReducedExplicitIntegrator(Phi, np.ones(N), f_ext, f_int=f_int)
    red = ReducedExplicitIntegrator(Phi, np.ones(N), f_ext, f_int_reduced=lambda q: Phi.T @ f_int(Phi @ q))
    Xf, _ = full.run(np.zeros(N), np.zeros(N), DT, 60)
    Xr, _ = red.run(np.zeros(8), np.zeros(8), DT, 60)
    assert np.abs(Xf - Xr @ Phi.T).max() < 1e-10
    assert np.allclose(full.to_reduced(Phi @ np.arange(8.0)), np.arange(8.0))
    # low-mode subspace approximates the full response of this smooth, low-frequency load
    ref = run_full(60)
    assert np.linalg.norm(Xf - ref) / np.linalg.norm(ref) < 0.15


def test_validation_and_mass_matrix_form():
    with pytest.raises(ValueError):
        ReducedExplicitIntegrator(np.eye(N), np.ones(N), f_ext)
    Mfull = np.diag(np.full(N, 2.0))
    a = ReducedExplicitIntegrator(np.eye(N), Mfull, f_ext, f_int=f_int).acceleration(np.zeros(N), 3.0)
    b = ReducedExplicitIntegrator(np.eye(N), np.full(N, 2.0), f_ext, f_int=f_int).acceleration(np.zeros(N), 3.0)
    assert np.allclose(a, b) and np.allclose(a, f_ext(3.0) / 2.0)


def test_stable_step_larger_for_reduced_model_and_operations():
    K = linear_K()
    w, V = np.linalg.eigh(K)
    full = stable_step(K, np.ones(N))
    red = stable_step(K, np.ones(N), Phi=V[:, :8])
    assert full == pytest.approx(2.0 / np.sqrt(w[-1]), rel=1e-9)
    assert red > 2.0 * full                              # excluding the stiffest modes more than doubles the limit
    ops = step_operations(N, 8, element_ops=1000)
    assert ops["projection"] == 2 * N * 8 and ops["total"] == 1000 + 2 * N * 8 + 64 + 3 * N
    assert step_operations(N, 8, 1000, reduced=False)["total"] == 1000 + 4 * N


# ----------------------------------------------------------------------------- 156
def make_controller(policy=None, xi=None, train_steps=100, tol=1e-8):
    def full_step(s):
        u, up, k = s
        un = 2 * u - up + DT ** 2 * (f_ext(k * DT) - f_int(u))
        return (un, u, k + 1)

    def make_step(V, ecsw, info):
        def reduced_step(s):
            u, up, k = s
            q, qp = V.T @ u, V.T @ up
            qn = 2 * q - qp + DT ** 2 * (V.T @ f_ext(k * DT) - ecsw.reduced_force(q))
            return (V @ qn, V @ q, k + 1)
        reduced_step.info = info
        return reduced_step

    builder = pod_ecsw_builder(ELEM_DOFS, elem_force, make_step, energy_threshold=1 - 1e-9, tol=tol)
    return AdaptiveROMController(full_step, lambda s: s[0], builder, train_steps=train_steps, refresh_steps=40,
                                 window=80, policy=policy, xi=xi)


def test_controller_trains_switches_and_matches_full_order():
    ctl = make_controller()
    s = ctl.run((np.zeros(N), np.zeros(N), 0), 300)
    ref = run_full(300)
    assert ctl.n_full == 100 and ctl.n_reduced == 200 and ctl.n_builds == 1
    assert [e["event"] for e in ctl.log] == ["full-order training", "build"]
    err_none = np.linalg.norm(s[0] - ref[300]) / np.linalg.norm(ref[300])
    assert err_none < 5e-3                                     # measured 6e-4
    assert ctl.parameters["train_steps"] == 100 and ctl.parameters["xi"] is None


def test_fixed_interval_refresh_and_xi_participation():
    ctl = make_controller(policy=FixedInterval(60))
    s = ctl.run((np.zeros(N), np.zeros(N), 0), 300)
    ref = run_full(300)
    assert ctl.n_builds >= 3
    assert any(e["event"] == "refresh requested" for e in ctl.log)
    assert ctl.n_full + ctl.n_reduced == 300
    assert np.linalg.norm(s[0] - ref[300]) / np.linalg.norm(ref[300]) < 5e-3
    ctl2 = make_controller(xi=0.75)                      # every 4th increment is full-order after the switch
    ctl2.run((np.zeros(N), np.zeros(N), 0), 200)
    assert ctl2.n_full == 100 + 25 and ctl2.n_reduced == 75


def test_indicator_and_callable_policies():
    p = IndicatorPolicy(lambda s: np.linalg.norm(s[0]), threshold=-1.0, min_gap=5)     # always above: refresh at once
    assert p.should_refresh(10, 5, (np.ones(3),)) and not p.should_refresh(10, 4, (np.ones(3),))
    q = CallablePolicy(lambda step, since, state: step == 7)
    assert q.should_refresh(7, 0, None) and not q.should_refresh(8, 0, None)
    with pytest.raises(ValueError):
        FixedInterval(0)
    with pytest.raises(ValueError):
        make_controller(xi=1.0)
        AdaptiveROMController(None, None, None, train_steps=1, xi=1.0)


# ----------------------------------------------------------------------------- 158
def history(U):
    """Largest strain magnitude per element over the run (monotone history variable)."""
    eps = np.diff(np.hstack([np.zeros((U.shape[0], 1)), U]), axis=1)
    return np.abs(eps).max(axis=0)


def test_catch_up_recovery_error_falls_with_rate_and_is_exact_at_rate_one():
    U = run_full(148)                                   # the history peaks at the end; 148 is not a multiple of 3 or 10
    h_ref = history(U)
    left = np.arange(1, N, 2)
    errs = {}
    for rate in (1, 3, 10):
        pol = CatchUpRecovery(lambda els, u, h: np.maximum(h[els], np.abs(np.diff(np.concatenate([[0.0], u]))[els])),
                              left, rate)
        h = np.zeros(N)
        for k, u in enumerate(U):
            e_all = np.abs(np.diff(np.concatenate([[0.0], u])))
            sel = np.setdiff1d(np.arange(N), left)
            h[sel] = np.maximum(h[sel], e_all[sel])               # selected elements are evaluated every increment
            pol.step(k, u, h)
        errs[rate] = recovery_error(h, h_ref)
    assert errs[1] < 1e-12
    assert errs[10] >= errs[3] >= errs[1]
    assert errs[10] > 1e-4                                        # the missed peaks are visible
    c = CatchUpRecovery(lambda *a: 0, left, 5).cost(100)
    assert c["total_element_updates"] == pytest.approx(len(left) / 5 * 100)


def test_gappy_recovery_of_history_vectors():
    amps = np.linspace(0.6, 1.4, 9)
    H = np.column_stack([history(run_full(150, amp=a)) for a in amps])
    U, S, _ = np.linalg.svd(H, full_matrices=False)
    m = 3
    rec = GappyRecovery(U[:, :m], np.arange(0, N, 6))
    test = history(run_full(150, amp=1.0))
    out = rec.recover(test[rec.indices])
    assert recovery_error(out, test) < 0.1
    assert rec.cost(10)["per_recovery_ops"] == N * m + m * len(rec.indices)
    with pytest.raises(ValueError):
        GappyRecovery(U[:, :5], [0, 1])


def test_refresh_recovery_schedule_and_cost():
    r = RefreshRecovery(25)
    assert [k for k in range(101) if r.needs_full_step(k)] == [0, 25, 50, 75, 100]
    c = r.cost(100, n_elements=60, n_selected=10)
    assert c["full_order_increments"] == 4 and c["extra_element_evaluations"] == 4 * 50
    with pytest.raises(ValueError):
        RefreshRecovery(0)
