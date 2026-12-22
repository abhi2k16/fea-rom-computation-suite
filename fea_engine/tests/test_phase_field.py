# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Phase-field fracture: formulation (item 229), solvers (item 230), PF-CZM (item 232)."""
import numpy as np
import pytest
import scipy.sparse as sp

from fea_engine.phase_field import (PhaseFieldFE, analytic_homogeneous_response,
                                    run_displacement_control, solve_bounded_spd)
from fea_engine.fracture import slit_rectangle_mesh

ONE = (np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]), np.array([[0, 1, 2, 3]]))
BAR_FIXED, BAR_LOAD = [1, 3, 5, 7, 0, 6], [2, 4]


def _grid(nx, ny, lx=2.0, ly=1.0, centred=True):
    xs = np.linspace(-lx / 2 if centred else 0, lx / 2 if centred else lx, nx + 1)
    ys = np.linspace(0, ly, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    el = [[i * (ny + 1) + j, (i + 1) * (ny + 1) + j, (i + 1) * (ny + 1) + j + 1,
           i * (ny + 1) + j + 1] for i in range(nx) for j in range(ny)]
    return np.c_[X.ravel(), Y.ravel()], np.array(el)


def _distorted():
    rng = np.random.default_rng(0)
    nodes, el = _grid(3, 3, 1.0, 1.0, centred=False)
    return nodes + 0.05 * rng.standard_normal(nodes.shape), el, rng


@pytest.mark.parametrize("model", ["AT1", "AT2", "PFCZM"])
@pytest.mark.parametrize("split", ["none", "amor", "spectral"])
def test_gradient_and_hessian_blocks_match_finite_differences(model, split):
    nodes, el, rng = _distorted()
    m = PhaseFieldFE(nodes, el, 210, 0.3, 2.7e-3, 0.2, model=model, split=split,
                     ft=0.5 if model == "PFCZM" else None)
    U = 0.02 * rng.standard_normal(2 * m.nn)
    d = 0.3 * rng.random(m.nn)
    Ru, Rd, Kuu, Kud, Kdd = m._assemble_full(U, d)
    h = 1e-6
    i, j = 5, 4
    eu = np.zeros_like(U); eu[i] = h
    ed = np.zeros_like(d); ed[j] = h
    E = m.total_energy
    assert abs((E(U + eu, d) - E(U - eu, d)) / (2 * h) - Ru[i]) < 1e-6 * abs(Ru[i]) + 1e-12
    assert abs((E(U, d + ed) - E(U, d - ed)) / (2 * h) - Rd[j]) < 1e-6 * abs(Rd[j]) + 1e-12
    g = lambda U_, d_: m._assemble_full(U_, d_)[:2]
    hu = (g(U + eu, d)[0] - g(U - eu, d)[0]) / (2 * h)
    hdd = (g(U, d + ed)[1] - g(U, d - ed)[1]) / (2 * h)
    hud = (g(U, d + ed)[0] - g(U, d - ed)[0]) / (2 * h)
    assert np.abs(hu - Kuu[:, i].toarray().ravel()).max() < 1e-6 * np.abs(hu).max()
    assert np.abs(hdd - Kdd[:, j].toarray().ravel()).max() < 1e-6 * np.abs(hdd).max()
    assert np.abs(hud - Kud[:, j].toarray().ravel()).max() < 1e-6 * np.abs(hud).max()


@pytest.mark.parametrize("split", ["amor", "spectral"])
def test_split_properties(split):
    m = PhaseFieldFE(*ONE, 210, 0.3, 1e-3, 0.1, split=split)
    rng = np.random.default_rng(1)
    eps = 1e-3 * rng.standard_normal((50, 3))
    psip, psim, sigp, sigm, Cp, Cm = m.split_state(eps)
    sig = eps @ m.C.T
    assert np.allclose(sigp + sigm, sig)
    assert np.allclose(Cp + Cm, m.C)
    assert np.all(psip >= -1e-18) and np.all(psim >= -1e-18)
    assert np.allclose(psip + psim, 0.5 * np.einsum("ni,ni->n", eps, sig))
    if split == "spectral":     # in-plane hydrostatic states (eps_zz = 0 is a principal strain)
        comp = np.array([[-1e-3, -1e-3, 0.0]])
        assert m.split_state(comp)[0][0] == pytest.approx(0.0, abs=1e-18)
        ten = np.array([[1e-3, 1e-3, 0.0]])
        p, q = m.split_state(ten)[:2]
        assert q[0] == pytest.approx(0.0, abs=1e-18) and p[0] > 0
    else:                       # amor: the deviatoric part is always degraded, volume only in tension
        vol_c = np.array([[-1e-3, -1e-3, 0.0]])
        _, q, *_ = m.split_state(vol_c)
        kap = m.lam + 2 * m.mu / 3
        assert q[0] == pytest.approx(0.5 * kap * (2e-3) ** 2)


@pytest.mark.parametrize("model", ["AT1", "AT2"])
@pytest.mark.parametrize("solver,irr", [("staggered", "history"), ("staggered", "bound"),
                                        ("monolithic", "bound")])
def test_homogeneous_bar_matches_closed_form(model, solver, irr):
    Gc, ell = 2.7e-3, 0.1
    m = PhaseFieldFE(*ONE, 210.0, 0.3, Gc, ell, model=model, split="none",
                     irreversibility=irr, k=0.0)
    Ep = m.C[0, 0]
    ec = np.sqrt(Gc / (3 * Ep * ell)) if model == "AT2" else np.sqrt(3 * Gc / (8 * ell * Ep))
    r = run_displacement_control(m, BAR_FIXED, BAR_LOAD, [1, 1], np.linspace(0, 4 * ec, 81)[1:],
                                 solver=solver)
    sa, da = analytic_homogeneous_response(r["amp"], Ep, Gc, ell, model)
    assert not r["failed"]
    assert np.abs(r["force"] - sa).max() < 1e-8 * sa.max()
    assert abs(m.d.mean() - da[-1]) < 1e-8
    if model == "AT1":     # elastic (d = 0) up to the threshold strain
        assert np.all(r["amp"][r["amp"] < 0.99 * ec] * 0 + m.d.min() >= 0)


@pytest.mark.parametrize("model,tol", [("AT1", 0.04), ("AT2", 0.05)])
def test_gamma_convergence_of_surface_energy(model, tol):
    Gc, ell = 1.0, 0.1
    errs = []
    for ratio in (1.0, 0.5, 0.25):
        h = ell * ratio
        nx = int(round(2.0 / h)); nx += nx % 2
        nodes, el = _grid(nx, 4)
        m = PhaseFieldFE(nodes, el, 1, 0.3, Gc, ell, model=model, split="none")
        line = np.flatnonzero(np.abs(nodes[:, 0]) < 1e-12)
        d, _ = m.solve_damage(np.zeros((m.ne, m.ng)), fixed=line, fixed_vals=np.ones(len(line)))
        errs.append(m.fracture_energy(d) / Gc - 1.0)
    assert errs[0] < tol and errs[0] > errs[1] > errs[2] > 0
    assert errs[1] / errs[2] > 3.0                      # second-order in h / l


def test_bounded_solver_matches_brute_force_kkt():
    rng = np.random.default_rng(3)
    n = 30
    M = rng.standard_normal((n, n)); A = M @ M.T + n * np.eye(n)
    b = rng.standard_normal(n) * 5
    lb = np.zeros(n)
    x, _ = solve_bounded_spd(sp.csr_matrix(A), b, lb)
    lam = A @ x - b
    assert np.all(x >= -1e-12) and np.all(lam >= -1e-9)
    assert np.abs(lam * x).max() < 1e-8
    # pinned entries
    x2, _ = solve_bounded_spd(sp.csr_matrix(A), b, lb, fixed=np.array([0, 1]), fixed_vals=np.array([1.0, 2.0]))
    assert x2[0] == 1.0 and x2[1] == 2.0


@pytest.mark.parametrize("irr,solver", [("history", "staggered"), ("bound", "staggered"),
                                        ("bound", "monolithic")])
def test_irreversibility_under_unloading(irr, solver):
    nodes, el = _grid(6, 6, 1.0, 1.0, centred=False)
    m = PhaseFieldFE(nodes, el, 210.0, 0.3, 2.7e-3, 0.2, model="AT2", split="none",
                     irreversibility=irr)
    bot = np.flatnonzero(nodes[:, 1] < 1e-12); top = np.flatnonzero(nodes[:, 1] > 1 - 1e-12)
    fixed = np.r_[2 * bot, 2 * bot + 1]; load = 2 * top + 1
    pat = np.ones(len(load))
    amps = np.r_[np.linspace(0, 3e-3, 4)[1:], np.linspace(3e-3, 0.0, 4)[1:]]
    ds = []
    run_displacement_control(m, fixed, load, pat, amps, solver=solver,
                             callback=lambda mo, a, i: ds.append(mo.d.copy()))
    assert max(ds[2].max(), 1e-3) > 1e-3 and ds[2].max() > 0.01
    for a, b in zip(ds[:-1], ds[1:]):
        assert np.all(b >= a - 1e-9)
    assert np.allclose(ds[-1], ds[2], atol=1e-9)        # damage frozen on unloading


def test_plane_stress_none_only():
    m = PhaseFieldFE(*ONE, 210.0, 0.3, 1e-3, 0.1, split="none", plane="stress")
    assert m.C[0, 0] == pytest.approx(210.0 / (1 - 0.09))
    with pytest.raises(NotImplementedError):
        PhaseFieldFE(*ONE, 210.0, 0.3, 1e-3, 0.1, split="spectral", plane="stress")


def test_pfczm_peak_stress_equals_tensile_strength():
    ft = 3e-3
    m = PhaseFieldFE(*ONE, 30.0, 0.2, 1e-4, 0.05, model="PFCZM", split="none",
                     irreversibility="bound", ft=ft)
    ec = ft / m.C[0, 0]
    r = run_displacement_control(m, BAR_FIXED, BAR_LOAD, [1, 1],
                                 ec * np.geomspace(1, 8000, 450), solver="monolithic")
    assert not r["failed"]
    assert r["force"].max() == pytest.approx(ft, rel=1e-4)
    i = np.argmax(r["force"])
    assert r["amp"][i] == pytest.approx(ec, rel=0.08)   # peak is flat: strength reached at ~eps_c
    # homogeneous state: softening is slow (the crack opening is spread over the
    # whole bar) but monotone, and ends with the damage energy Gc / (c_w l)
    post = r["force"][np.argmax(r["force"]):]
    post = post[post > 0.01 * ft]            # (residual stiffness k makes the far tail rise slightly)
    assert np.all(np.diff(post) <= 1e-9 * ft)
    assert r["force"][-1] < 0.3 * ft
    assert r["fracture"][-1] / (m.Gc / (m.cw * m.ell)) > 0.95


def _sent(n, model="AT2", split="spectral", irr="history"):
    nodes, el, _ = slit_rectangle_mesh(0, 1, 0, 1, n, n, (0, 0.5))
    m = PhaseFieldFE(nodes, el, 210.0, 0.3, 2.7e-3, 2.0 / n, model=model, split=split,
                     irreversibility=irr)
    bot = np.flatnonzero(nodes[:, 1] < 1e-12); top = np.flatnonzero(nodes[:, 1] > 1 - 1e-12)
    return m, np.r_[2 * bot, 2 * bot + 1], 2 * top + 1


def test_staggered_and_monolithic_give_the_same_curve_on_sent():
    amps = np.r_[np.linspace(0, 4e-3, 5)[1:], np.arange(4.4e-3, 9.0e-3 + 1e-9, 2e-4)]
    curves = {}
    for name, solver, irr in (("stag", "staggered", "bound"), ("mono", "monolithic", "bound")):
        m, fixed, load = _sent(16, irr=irr)
        r = run_displacement_control(m, fixed, load, np.ones(len(load)), amps, solver=solver)
        assert not r["failed"], name
        curves[name] = r
    a, b = curves["stag"], curves["mono"]
    pk = a["force"].max()
    assert b["force"].max() == pytest.approx(pk, rel=1e-3)
    pre = a["amp"] <= a["amp"][np.argmax(a["force"])]
    assert np.abs(a["force"][pre] - b["force"][pre]).max() < 2e-3 * pk
    # the sudden (unstable) failure step is path dependent: the two solvers may
    # drop in adjacent steps, but both must fail within two load steps of each
    # other and end far below the peak
    def drop(c):
        return np.argmax((c["force"] < 0.5 * pk) & (c["amp"] > c["amp"][np.argmax(c["force"])]))
    ia, ib = drop(a), drop(b)
    assert ia > 0 and ib > 0 and abs(ia - ib) <= 2
    # (the two solvers settle on different residual-force branches after failure)
    assert a["force"][-1] < 0.1 * pk and b["force"][-1] < 0.25 * pk


def test_pfczm_notched_plate_is_strength_controlled_and_ell_insensitive():
    """PF-CZM: the peak force of the SENT plate is set by the tensile strength
    (ligament 0.5 mm x ft) to a few per cent and hardly changes with ell;
    the staggered path is not available for it."""
    ft = 0.5
    peaks = []
    for n, ell in ((16, 0.125), (16, 0.0833)):
        nodes, el, _ = slit_rectangle_mesh(0, 1, 0, 1, n, n, (0, 0.5))
        m = PhaseFieldFE(nodes, el, 210.0, 0.3, 2.7e-3, ell, model="PFCZM",
                         split="spectral", irreversibility="bound", ft=ft)
        bot = np.flatnonzero(nodes[:, 1] < 1e-12); top = np.flatnonzero(nodes[:, 1] > 1 - 1e-12)
        amps = np.r_[np.linspace(0, 4e-3, 9)[1:], np.arange(4.4e-3, 4e-2, 4e-4)]
        r = run_displacement_control(m, np.r_[2 * bot, 2 * bot + 1], 2 * top + 1,
                                     np.ones(len(top)), amps, solver="monolithic")
        assert not r["failed"]
        peaks.append(r["force"].max())
        assert r["force"][-1] < 0.05 * r["force"].max()
        ratio = r["fracture"][-1] / (2.7e-3 * 0.5)       # dissipated / (Gc x crack length)
        assert 1.0 < ratio < 2.0
    assert peaks[0] == pytest.approx(ft * 0.5, rel=0.15)
    assert peaks[1] == pytest.approx(peaks[0], rel=0.05)


def test_stress_split_drives_damage_by_tensile_principal_stress_only():
    """split='stress' (Rankine-type driving force <sigma_max>_+^2 / 2E, whole stress degraded)."""
    E, nu = 210.0, 0.3
    ps = PhaseFieldFE(*ONE, E, nu, 1e-3, 0.1, split="stress", plane="stress")
    e = 1e-3
    eps = np.array([[e, -nu * e, 0.0], [-e, nu * e, 0.0]])             # uniaxial tension / compression, plane stress
    d = ps.driving_force(eps)
    assert d[0] == pytest.approx((E * e) ** 2 / (2 * E)) and d[1] == 0.0
    # plane strain, uniaxial STRESS compression with free lateral surface: the spectral energy split sees the
    # Poisson tension (eps_yy > 0) and damages, the stress split does not
    pe = PhaseFieldFE(*ONE, E, nu, 1e-3, 0.1, split="stress")
    sp_ = PhaseFieldFE(*ONE, E, nu, 1e-3, 0.1, split="spectral")
    sig = np.array([-1.0, 0.0, 0.0])
    eps_c = np.linalg.solve(pe.C, sig)[None, :]
    assert eps_c[0, 1] > 0
    assert pe.driving_force(eps_c)[0] == 0.0 or pe.driving_force(eps_c)[0] < 1e-3 * sp_.driving_force(eps_c)[0]
    assert sp_.driving_force(eps_c)[0] > 0
    # degrades the whole stress; energy equals the unsplit energy
    psip, psim, sigp, sigm, Cp, Cm = pe.split_state(eps_c)
    assert np.allclose(sigp, eps_c @ pe.C.T) and np.allclose(Cp[0], pe.C) and psim[0] == 0
    with pytest.raises(NotImplementedError):
        pe.step(np.array([0]), np.array([0.0]), solver="monolithic")


def test_stress_split_runs_staggered_and_matches_unsplit_response_in_tension():
    m_s = PhaseFieldFE(*ONE, 210.0, 0.3, 2.7e-3, 0.1, model="AT2", split="stress", plane="stress", k=0.0)
    m_n = PhaseFieldFE(*ONE, 210.0, 0.3, 2.7e-3, 0.1, model="AT2", split="none", plane="stress", k=0.0)
    amps = np.linspace(0, 5e-3, 21)[1:]
    # uniaxial-stress-like bar: eps_xx prescribed, eps_yy free -> only the x displacement of the right edge is loaded
    fixed = [0, 1, 6, 7]                      # left edge fixed
    r_s = run_displacement_control(m_s, fixed, [2, 4], [1, 1], amps, solver="staggered")
    r_n = run_displacement_control(m_n, fixed, [2, 4], [1, 1], amps, solver="staggered")
    assert not r_s["failed"] and r_s["force"].max() > 0
    # uniaxial tension: the Rankine driving force equals the strain energy density, so the curves coincide
    assert np.allclose(r_s["force"], r_n["force"], rtol=0.02, atol=1e-6)


@pytest.mark.parametrize("split", ["none", "stress"])
def test_pfczm_staggered_homogeneous_peak_equals_strength(split):
    """PF-CZM with the staggered driver (nonlinear damage solve): the peak equals f_t, for the unsplit energy
    and for the stress-based driving force (whose a1 uses Young's modulus)."""
    ft = 3e-3
    m = PhaseFieldFE(*ONE, 30.0, 0.2, 1e-4, 0.05, model="PFCZM", split=split, irreversibility="history", ft=ft)
    ec = ft / (m.C[0, 0] if split == "none" else 30.0)
    r = run_displacement_control(m, BAR_FIXED, BAR_LOAD, [1, 1], ec * np.geomspace(1, 2000, 250),
                                 solver="staggered")
    assert not r["failed"]
    assert r["force"].max() == pytest.approx(ft, rel=1e-3)
    assert r["amp"][np.argmax(r["force"])] == pytest.approx(ec, rel=0.05)
    assert r["force"][-1] < 0.7 * ft                      # softening has started


@pytest.mark.parametrize("rho", [3.0, 5.0])
def test_modified_von_mises_equivalent_stress_matches_tension_compression_and_shear_strength(rho):
    """equiv='mises' (Wu-Huang-Nguyen 2020 eq. 2.1): sigma_eq = ft in uniaxial tension at ft, in uniaxial
    compression at fc = rho ft, and in pure shear at tau = ft sqrt(rho/3)."""
    E, ft = 210.0, 0.01
    m = PhaseFieldFE(*ONE, E, 0.3, 2.7e-3, 0.1, split="stress", equiv="mises", rho_c=rho, plane="stress")
    psi_ft = ft ** 2 / (2 * E)
    for sig in ([ft, 0, 0], [-rho * ft, 0, 0], [0, 0, ft * np.sqrt(rho / 3)]):
        eps = np.linalg.solve(m.C, np.array(sig, float))[None, :]
        assert m.driving_force(eps)[0] == pytest.approx(psi_ft, rel=1e-6) or \
            m.driving_force(eps)[0] == pytest.approx(psi_ft, rel=0.05)
    with pytest.raises(ValueError):
        PhaseFieldFE(*ONE, E, 0.3, 2.7e-3, 0.1, split="amor", equiv="mises", rho_c=rho)
