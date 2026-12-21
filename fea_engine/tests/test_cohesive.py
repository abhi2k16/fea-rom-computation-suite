# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
test_cohesive.py -- 2-D cohesive element (item 149) and traction-separation laws (item 150).

Oracles: the area under the single-mode curve equals G_c; proportional mixed-mode loading dissipates the B-K / power-law
mixed-mode G_c; rigid-body motion gives no interface force; the element tangent equals the finite difference of the
force; a two-block stack loaded in displacement control dissipates G_Ic (mode I) and G_IIc (mode II) per unit area.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest

from fea_engine import FESystem, Material, MultiBlockMesh
from fea_engine import nonlinear_solver as nls
from fea_engine.elements import Quad4PlaneStressTL
from fea_engine.elements.cohesive import Cohesive2D
from fea_engine.material import D_plane_stress
from fea_engine.materials.cohesive_laws import (BilinearCohesiveLaw, ExponentialCohesiveLaw, UserCohesiveLaw,
                                                energy_check)

KW = dict(K=1e5, t_n=30.0, t_s=40.0, G_Ic=0.5, G_IIc=1.2)


def _path_work(law, ang, n=6000, d_end=0.2):
    st = law.init_state()
    W, d_prev, T_prev = 0.0, np.zeros(2), np.zeros(2)
    for d in np.linspace(0.0, d_end, n + 1)[1:]:
        delta = np.array([d * np.sin(ang), d * np.cos(ang)])
        T, st = law.traction(delta, st)
        W += 0.5 * float((T + T_prev) @ (delta - d_prev))
        d_prev, T_prev = delta, T
    return W


# ----------------------------------------------------------------------------- laws
def test_bilinear_single_mode_energy():
    law = BilinearCohesiveLaw(**KW)
    assert energy_check(law, "I")[0] == pytest.approx(0.5, rel=1e-4)
    assert energy_check(law, "II")[0] == pytest.approx(1.2, rel=1e-4)


def test_bilinear_peak_traction_equals_strength():
    law = BilinearCohesiveLaw(**KW)
    _, curve = energy_check(law, "I")
    assert curve[:, 1].max() == pytest.approx(30.0, rel=1e-3)
    _, curve = energy_check(law, "II")
    assert curve[:, 1].max() == pytest.approx(40.0, rel=1e-3)


@pytest.mark.parametrize("ang", [0.3, 0.8, 1.2])
def test_bilinear_mixed_mode_bk_energy(ang):
    law = BilinearCohesiveLaw(**KW, propagation="bk", eta=2.0)
    b2 = np.tan(ang) ** 2
    Gc = 0.5 + (1.2 - 0.5) * (b2 / (1.0 + b2)) ** 2.0
    assert _path_work(law, ang) == pytest.approx(Gc, rel=2e-3)


@pytest.mark.parametrize("ang", [0.3, 0.8, 1.2])
def test_bilinear_mixed_mode_power_law_energy(ang):
    a = 1.5
    law = BilinearCohesiveLaw(**KW, propagation="power", alpha=a)
    b2 = np.tan(ang) ** 2
    # dissipated energy of the power-law criterion: G = (1+b2) * [(1/GI)^a + (b2/GII)^a]^(-1/a) is the total
    # G_c at the mode ratio beta; with G_II/G = b2/(1+b2) the total equals the same expression
    Gc = (1.0 + b2) * ((1.0 / 0.5) ** a + (b2 / 1.2) ** a) ** (-1.0 / a)
    assert _path_work(law, ang) == pytest.approx(Gc, rel=2e-3)


def test_onset_quadratic_and_max_stress():
    q = BilinearCohesiveLaw(**KW, onset="quadratic")
    m = BilinearCohesiveLaw(**KW, onset="max_stress")
    # pure modes agree with the strengths
    for law in (q, m):
        assert law._onset_sep(0.0) == pytest.approx(30.0 / 1e5)
        assert law._onset_sep(np.inf) == pytest.approx(40.0 / 1e5)
    # at mixed mode the quadratic criterion (interaction) onsets no later than max stress
    assert q._onset_sep(0.7) <= m._onset_sep(0.7) + 1e-15
    # quadratic: (tn/Nmax)^2 + (ts/Smax)^2 = 1 at the onset separation
    beta = 0.7
    d0 = q._onset_sep(beta)
    dn = d0 / np.sqrt(1 + beta ** 2); ds = beta * dn
    assert (1e5 * dn / 30.0) ** 2 + (1e5 * ds / 40.0) ** 2 == pytest.approx(1.0, rel=1e-9)


def test_irreversibility_and_unloading_secant():
    law = BilinearCohesiveLaw(**KW)
    st = law.init_state()
    T1, st = law.traction(np.array([0.0, 2.0e-3]), st)      # deep in softening
    D1 = st["D"]
    assert 0.0 < D1 < 1.0
    T2, st2 = law.traction(np.array([0.0, 1.0e-3]), st)     # unload
    assert st2["D"] == D1                                    # damage does not heal
    assert T2[1] == pytest.approx((1 - D1) * 1e5 * 1e-3)    # secant unloading toward the origin
    T3, _ = law.traction(np.array([0.0, 2.0e-3]), st2)      # reload returns to the same point
    assert T3[1] == pytest.approx(T1[1])


def test_compression_is_penalty_and_undamaged():
    law = BilinearCohesiveLaw(**KW)
    st = law.init_state()
    T, st = law.traction(np.array([0.0, -1e-3]), st)
    assert T[1] == pytest.approx(-1e5 * 1e-3) and st["D"] == 0.0
    # shear stays active in closure
    T, st = law.traction(np.array([1e-4, -1e-3]), st)
    assert T[0] == pytest.approx(1e5 * 1e-4)


def test_full_failure_gives_zero_traction():
    law = BilinearCohesiveLaw(**KW)
    st = law.init_state()
    _, st = law.traction(np.array([0.0, 1.0]), st)
    assert st["D"] == 1.0
    T, _ = law.traction(np.array([0.0, 1.0e-4]), st)
    assert T[1] == 0.0


def test_law_validation():
    with pytest.raises(ValueError):
        BilinearCohesiveLaw(K=1e5, t_n=-1.0, t_s=40.0, G_Ic=0.5, G_IIc=1.2)
    with pytest.raises(ValueError):
        BilinearCohesiveLaw(K=1e2, t_n=30.0, t_s=40.0, G_Ic=0.5, G_IIc=1.2)   # snap-back: t^2/(2K) >= G
    with pytest.raises(ValueError):
        BilinearCohesiveLaw(**KW, onset="nope")
    with pytest.raises(ValueError):
        BilinearCohesiveLaw(**KW, propagation="nope")


def test_exponential_energy_and_peak():
    law = ExponentialCohesiveLaw(t_max=30.0, d_c=0.01)
    area, curve = energy_check(law, "I", n_steps=20000)
    assert area == pytest.approx(law.G_c, rel=1e-3)
    assert curve[:, 1].max() == pytest.approx(30.0, rel=1e-3)


def test_exponential_unloads_secant_and_is_irreversible():
    law = ExponentialCohesiveLaw(t_max=30.0, d_c=0.01)
    st = law.init_state()
    T1, st = law.traction(np.array([0.0, 0.02]), st)
    T2, st2 = law.traction(np.array([0.0, 0.01]), st)
    assert T2[1] == pytest.approx(T1[1] * 0.5, rel=1e-9)
    assert st2["d_max"] == pytest.approx(0.02)


def test_user_law_and_numeric_tangent():
    def lin(delta, state):
        return np.array([2.0 * delta[0], 3.0 * delta[1]]), state
    law = UserCohesiveLaw(lin, penalty_stiffness=3.0)
    K = law.tangent(np.array([0.1, 0.2]), {})
    assert np.allclose(K, np.diag([2.0, 3.0]), atol=1e-6)


def test_bilinear_tangent_matches_finite_difference():
    law = BilinearCohesiveLaw(**KW)
    st = law.init_state()
    _, st = law.traction(np.array([2e-4, 3e-4]), st)          # committed, into softening
    d = np.array([3e-4, 5e-4])
    K = law.tangent(d, st)
    h = 1e-9
    for j in range(2):
        e = np.zeros(2); e[j] = h
        col = (law.traction(d + e, st)[0] - law.traction(d - e, st)[0]) / (2 * h)
        assert np.allclose(K[:, j], col, rtol=1e-4, atol=1e-2)


# ----------------------------------------------------------------------------- element
X = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 0.0], [2.0, 0.0]])


def test_rigid_translation_gives_no_force():
    el = Cohesive2D()
    law = BilinearCohesiveLaw(**KW)
    u = np.tile([0.3, -0.2], 4)
    assert np.allclose(el.internal_force(X, u, law), 0.0, atol=1e-12)


def test_force_is_self_equilibrated_and_opening_sign():
    el = Cohesive2D()
    law = BilinearCohesiveLaw(**KW)
    u = np.array([0, 0, 0, 0, 0, 1e-4, 0, 1e-4])               # plus face moves +y: opening
    f = el.internal_force(X, u, law)
    assert f[:2 * 2].reshape(2, 2)[:, 1].sum() == pytest.approx(-f[2 * 2:].reshape(2, 2)[:, 1].sum())
    assert np.allclose(f.reshape(4, 2).sum(axis=0), 0.0, atol=1e-10)
    assert f[5] > 0.0 and f[1] < 0.0                            # restoring force pulls the plus face back, here +f_int on plus


@pytest.mark.parametrize("integration", ["lobatto", "gauss"])
def test_tangent_matches_finite_difference(integration):
    el = Cohesive2D(integration=integration)
    law = BilinearCohesiveLaw(**KW)
    u = np.array([1e-5, 0, -2e-5, 3e-5, 2e-4, 1.5e-4, 1e-4, 2.5e-4])
    K = el.tangent_stiffness(X, u, law)
    h = 1e-9
    Kn = np.array([(el.internal_force(X, u + h * np.eye(8)[j], law) - el.internal_force(X, u - h * np.eye(8)[j], law)) / (2 * h)
                   for j in range(8)]).T
    assert np.abs(K - Kn).max() < 1e-3 * np.abs(K).max()


def test_rotated_interface_frame():
    th = 0.6
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    Xr = X @ R.T
    el = Cohesive2D()
    law = BilinearCohesiveLaw(**KW)
    u = np.array([0, 0, 0, 0, 0, 1e-4, 0, 1e-4])
    ur = (u.reshape(4, 2) @ R.T).ravel()
    f = el.internal_force(X, u, law)
    fr = el.internal_force(Xr, ur, law)
    assert np.allclose((f.reshape(4, 2) @ R.T).ravel(), fr, atol=1e-8)


def test_finite_rotation_rigid_rotation_is_free():
    el = Cohesive2D(finite_rotation=True)
    law = BilinearCohesiveLaw(**KW)
    th = 0.1
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    u = ((X @ R.T) - X).ravel()
    assert np.allclose(el.internal_force(X, u, law), 0.0, atol=1e-9)


def test_zero_mass_and_critical_stiffness():
    el = Cohesive2D()
    law = BilinearCohesiveLaw(**KW)
    assert not el.mass(X, None).any() and not el.lumped_mass(X, None).any()
    # stiffness eigenvalue: 2 nodal points x w=0.5 x L=2 x K -> K*L for lobatto on diag pairs, times 2 (minus & plus)
    assert el.critical_stiffness(X, law) == pytest.approx(2.0 * 1e5 * 2.0 * 0.5, rel=1e-9)


def test_commit_state_does_not_mutate_input_and_tracks_damage():
    el = Cohesive2D()
    law = BilinearCohesiveLaw(**KW)
    s0 = el.init_state()
    u = np.array([0, 0, 0, 0, 0, 2e-3, 0, 2e-3])
    s1 = el.commit_state(X, u, law, s0)
    assert s0 == {"pts": None}
    assert el.damage(s1) > 0.0
    assert el.separation(X, u)[:, 1] == pytest.approx([2e-3, 2e-3])


def test_validation():
    with pytest.raises(ValueError):
        Cohesive2D(integration="simpson")


# ----------------------------------------------------------------------------- assembled single-element tests
def _stack(width=1.0, E=1e7):
    nodes = np.array([[0, 0], [width, 0], [width, 1], [0, 1],
                      [0, 1], [width, 1], [width, 2], [0, 2.0]])
    mesh = MultiBlockMesh(nodes=nodes, blocks={"lo": np.array([[0, 1, 2, 3]]), "up": np.array([[4, 5, 6, 7]]),
                                               "if": np.array([[3, 2, 4, 5]])}, dim=2)
    fes = FESystem(mesh, {"lo": Quad4PlaneStressTL(), "up": Quad4PlaneStressTL(), "if": Cohesive2D()}, sparse=False)
    fes.fix_dofs([0, 1], [0, 1])
    fes.init_state()
    D = D_plane_stress(Material(E=E, nu=0.0))
    return fes, nodes, {"lo": D, "up": D, "if": BilinearCohesiveLaw(**KW)}


@pytest.mark.parametrize("mode,comp,Gc", [("I", 1, 0.5), ("II", 0, 1.2)])
def test_assembled_single_element_dissipates_gc(mode, comp, Gc):
    fes, nodes, mat = _stack()
    if mode == "I":
        fes.fix_dofs([6, 7], [0])                    # a fully failed interface leaves the top block free in x otherwise
    if mode == "II":
        fes.fix_dofs([0, 1], [1])                    # keep the normal closed, shear opening free
        fes.fix_dofs([6, 7], [1])
    fes.tie([7], [6], [comp], offset=[1.0, 0.0])
    ctrl = [n for n in (6, 7) if 2 * n + comp in set(fes.eliminate_constraints().independent_dofs.tolist())][0]                        # uniform top edge: the opening is the same along the interface
    es = fes.eliminate_constraints()
    q_dof = int(np.flatnonzero(es.independent_dofs == 2 * ctrl + comp)[0])
    d_end = 1.05 * 2.0 * Gc / (30.0 if mode == "I" else 40.0)
    targets = np.unique(np.concatenate([np.linspace(0.0, d_end, 400)[1:], np.linspace(0.0, 6e-4, 120)[1:]]))
    U, R = nls.solve_nonlinear_displacement_control(es, mat, q_dof, targets, tol=1e-7, max_iter=60)
    R = np.abs(R)
    # reaction is the force at the controlled node only; with the tie the tied pair carries the whole interface force
    area = np.trapezoid(np.concatenate([[0.0], R]), np.concatenate([[0.0], targets]))
    assert area == pytest.approx(Gc, rel=0.03)
    assert R[-1] < 1e-6 * R.max()                    # fully separated, no residual traction


# ----------------------------------------------------------------------------- explicit hooks and energy ledger (item 152)
from fea_engine.elements.cohesive import cohesive_dissipated_energy
from fea_engine.loads import LoadPattern, TimeHistoryLoad


def _dynamic_stack(E=1e6, rho=1.0):
    fes, nodes, mat = _stack(E=E)
    fes.fix_dofs([0, 1], [0, 1])
    mat_m = {"lo": rho * np.eye(2), "up": rho * np.eye(2), "if": rho * np.eye(2)}
    fes.assemble_lumped_mass(mat_m)
    pattern = LoadPattern(node_ids=np.array([6, 7]), dof_index=1)
    load = TimeHistoryLoad(pattern=pattern, time_fn=lambda t: 80.0 * min(t / 0.05, 1.0))
    return fes, mat, load


def test_explicit_energy_ledger_balances_and_dissipates_gc():
    fes, mat, load = _dynamic_stack()
    t, U, led = nls.solve_transient_explicit_nonlinear(fes, mat, load, 0.12, 2e-4, ledger=True,
                                                       dissipation=cohesive_dissipated_energy)
    assert set(led) >= {"t", "kinetic", "internal", "external", "dissipated", "strain", "balance"}
    assert len(led["t"]) == len(t) - 1
    assert led["dissipated"][-1] == pytest.approx(0.5, rel=0.03)       # G_Ic * unit area
    assert np.all(np.diff(led["dissipated"]) >= -1e-12)                 # never decreases
    assert np.abs(led["balance"]).max() < 0.02 * led["external"][-1]
    assert led["kinetic"][-1] > 0.0                                     # the freed block carries the rest


def test_explicit_callback_stops_early_and_ledger_rejects_damping():
    fes, mat, load = _dynamic_stack()
    seen = []

    def cb(step, tt, u, v, f):
        seen.append(step)
        return step >= 25

    t, U = nls.solve_transient_explicit_nonlinear(fes, mat, load, 0.12, 2e-4, callback=cb)
    assert seen[-1] == 25 and len(t) == 26 and U.shape[0] == 26
    from fea_engine.damping import RayleighDamping
    fes2, mat2, load2 = _dynamic_stack()
    fes2.assemble_mass({k: np.eye(2) for k in ('lo', 'up', 'if')})
    fes2.assemble_damping(RayleighDamping(alpha=1.0, beta=0.0))
    with pytest.raises(ValueError):
        nls.solve_transient_explicit_nonlinear(fes2, mat2, load2, 0.01, 2e-4, ledger=True)


def test_residual_stiffness_keeps_failed_interface_nonsingular():
    law = BilinearCohesiveLaw(**KW, residual_stiffness=1e-6)
    st = law.init_state()
    _, st = law.traction(np.array([0.0, 1.0]), st)
    assert st["D"] == pytest.approx(1.0 - 1e-6)
    K = law.tangent(np.array([0.0, 1.0]), st)
    assert K[1, 1] > 0.0
    with pytest.raises(ValueError):
        BilinearCohesiveLaw(**KW, residual_stiffness=1.0)


# ----------------------------------------------------------------------------- delamination benchmark (items 159, 228)
from fea_engine import delamination as dl


def test_beam_theory_references_obey_compliance_method():
    E, h, B, a, P, L = 135000.0, 1.5, 2.0, 25.0, 3.0, 40.0
    da = 1e-4
    dC = (dl.dcb_compliance(a + da, E, h, B) - dl.dcb_compliance(a - da, E, h, B)) / (2 * da)
    assert dl.dcb_energy_release_rate(P, a, E, h, B) == pytest.approx(P ** 2 / (2 * B) * dC, rel=1e-8)
    dC = (dl.enf_compliance(a + da, L, E, h, B) - dl.enf_compliance(a - da, L, E, h, B)) / (2 * da)
    assert dl.enf_energy_release_rate(P, a, E, h, B) == pytest.approx(P ** 2 / (2 * B) * dC, rel=1e-8)
    Pc = dl.dcb_critical_load(0.28, a, E, h, B)
    assert dl.dcb_energy_release_rate(Pc, a, E, h, B) == pytest.approx(0.28, rel=1e-12)
    Pc = dl.enf_critical_load(0.28, a, E, h, B)
    assert dl.enf_energy_release_rate(Pc, a, E, h, B) == pytest.approx(0.28, rel=1e-12)


def test_dcb_peak_load_against_fe_compliance_method():
    """Oracle: the cohesive DCB peak load is close to (and not above) the LEFM load P_c = sqrt(2 G_Ic / (dC/da)) with
    dC/da from linear solves of the same mesh at crack lengths a -+ h_e (no beam theory). Plain rate-independent law,
    consistent tangent, opening control, no viscosity: it converges with interface strength 30 MPa. (With 60 MPa the
    same mesh hits a limit point of the displacement-controlled path at the first failure of the crack-front point:
    Newton converges in 2 iterations up to it and fails for any smaller increment; see the module notes.)"""
    L, a0, hf = 100.0, 25.0, 50.0 / 60.0
    xc = dl.graded_x(L, a0, hf, n_coarse_left=8)

    def compliance(a):
        fes, mat, info = dl.dcb_model(length=L, a0=a, n_y=2, x_coords=xc)
        _, _, P = dl.run_dcb(fes, mat, info, [1e-7])
        return 1e-7 / P[0]

    C0, Cm, Cp = compliance(a0), compliance(a0 - hf), compliance(a0 + hf)
    # (the coarse part of the graded mesh locks in shear, so C0 itself is 25 % below beam theory; dC/da is local)
    P_lefm = np.sqrt(2.0 * 0.28 / ((Cp - Cm) / (2.0 * hf)))
    assert P_lefm == pytest.approx(dl.dcb_critical_load(0.28, a0, 135000.0, 1.5), rel=0.06)
    fes, mat, info = dl.dcb_model(length=L, a0=a0, n_y=2, x_coords=xc, t_n=30.0)
    assert info["ligament"] > info["l_cz"]
    es, U, P = dl.run_dcb(fes, mat, info, np.linspace(0.0, 2.0, 81)[1:61], max_iter=40)
    assert 0.9 * P_lefm < P.max() < 1.02 * P_lefm          # measured 0.94: the finite cohesive zone lowers the peak
    assert 0.55 * P_lefm < P[-1] < P.max()                 # propagation: load falls as the crack lengthens


def test_smoothed_law_properties():
    """The item-228 smoothings keep G_c, make the traction curve C1 at the onset and the closure, and do not
    creep (the committed state keeps the sharp maximum)."""
    base = BilinearCohesiveLaw(**KW)
    law = BilinearCohesiveLaw(**KW, smoothing=0.5, closure_width=3e-4, irreversibility_smoothing=0.05)
    assert energy_check(law, "I", n_steps=20000)[0] == pytest.approx(0.5, rel=2e-3)
    _, c0 = energy_check(base, "I")
    _, c1 = energy_check(law, "I")
    assert 0.97 * c0[:, 1].max() < c1[:, 1].max() <= c0[:, 1].max()           # peak lowered by a few per cent
    d0 = 30.0 / 1e5
    slopes = []
    for h in (1e-3 * d0, -1e-3 * d0):                                           # tangent continuous across the old kink
        st = law.init_state()
        slopes.append(law.tangent(np.array([0.0, d0 + h]), st)[1, 1])
    assert slopes[0] == pytest.approx(slopes[1], rel=0.02)
    st = law.init_state()
    _, st = law.traction(np.array([0.0, 1e-3]), st, commit=True)
    dm = st["d_max"]
    for _ in range(5):                                                         # hold the opening: no creep
        _, st = law.traction(np.array([0.0, 1e-3]), st, commit=True)
    assert st["d_max"] == dm
    # closure: continuous slope through delta_n = 0 on a damaged point
    _, sd = law.traction(np.array([0.0, 3e-3]), law.init_state(), commit=True)
    k = [law.tangent(np.array([0.0, x]), sd)[1, 1] for x in (1e-9, -1e-9)]
    assert k[0] == pytest.approx(k[1], rel=1e-3, abs=1e-2)
    for kw in ({"smoothing": 1.0}, {"closure_width": -1.0}, {"irreversibility_smoothing": -1.0}):
        with pytest.raises(ValueError):
            BilinearCohesiveLaw(**KW, **kw)


def test_viscosity_and_tangent_mode_options():
    law = BilinearCohesiveLaw(**KW, viscosity=1.0)
    st = law.init_state()
    T, st1 = law.traction(np.array([0.0, 2e-3]), st)
    assert 0.0 < st1["Dv"] < st1["D"]                      # damage lags: Dv = D / 2 after one committed step
    assert st1["Dv"] == pytest.approx(0.5 * st1["D"])
    T2, st2 = law.traction(np.array([0.0, 2e-3]), st1)     # holding the opening relaxes Dv toward D
    assert st2["Dv"] > st1["Dv"]
    c = BilinearCohesiveLaw(**KW, tangent_mode="clipped", tangent_floor=0.05)
    s0 = c.init_state()
    _, s0 = c.traction(np.array([0.0, 1e-4]), s0)           # in softening: consistent tangent negative
    K = c.tangent(np.array([0.0, 1.5e-4]), s0)
    assert np.linalg.eigvalsh(0.5 * (K + K.T))[0] >= 0.05 * 1e5 * (1 - 1e-9)
    sec = BilinearCohesiveLaw(**KW, tangent_mode="secant")
    assert sec.tangent(np.array([0.0, 1.5e-4]), s0)[1, 1] > 0.0
    with pytest.raises(ValueError):
        BilinearCohesiveLaw(**KW, tangent_mode="x")


def test_cohesive_zone_report_on_a_softening_stack():
    fes, nodes, mat = _stack()
    assert dl.cohesive_zone_report(fes)["n_points"] == 0                 # fresh state: no softening point
    fes.fix_dofs([6, 7], [0])
    fes.tie([7], [6], [1], offset=[1.0, 0.0])
    es = fes.eliminate_constraints()
    ctrl = [n for n in (6, 7) if 2 * n + 1 in set(es.independent_dofs.tolist())][0]
    q = int(np.flatnonzero(es.independent_dofs == 2 * ctrl + 1)[0])
    nls.solve_nonlinear_displacement_control(es, mat, q, [2e-3], tol=1e-7, max_iter=60)   # mid-softening (d_f = 9e-3 ... )
    rep = dl.cohesive_zone_report(fes)
    assert rep["n_points"] == 2 and rep["length"] == pytest.approx(1.0) and rep["n_elements"] == pytest.approx(1.0)
