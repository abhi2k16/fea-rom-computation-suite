# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""3-D phase-field solid, item 250: elastic part, assembly in blocks, iterative solver."""
import numpy as np
import pytest

import fea_engine.phase_field_3d as pf3
from fea_engine import FESystem, Material, Mesh
from fea_engine.elements import Hex8Solid3D
from fea_engine.elements.solids import Tet4Solid3D
from fea_engine.homogenization import orthotropic_solid
from fea_engine.material import D_solid3d
from fea_engine.mesh import box_mesh, rectangle_mesh
from fea_engine.phase_field import PhaseFieldFE, analytic_homogeneous_response, run_displacement_control
from fea_engine.phase_field_3d import PhaseFieldFE3D, shifted_nodes
from fea_engine.phase_field_anisotropic import fibre_tensor, orthotropic_stiffness

E, NU = 210e3, 0.3


def solid(kind, n=(4, 3, 3), distort=0.12):
    m = box_mesh(2.0, 1.0, 1.0, *n)
    x, el = m.nodes.copy(), m.elements
    inner = ((x > 1e-9) & (x < np.array([2, 1, 1]) - 1e-9)).all(axis=1)
    x[inner] += distort * np.random.default_rng(0).uniform(-1, 1, (inner.sum(), 3)) / max(n)
    if kind == "tet":
        el = el[:, [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]]].reshape(-1, 4)
    return x, el


def reference(kind, x, el, D):
    s = FESystem(Mesh(x, el, 3), Hex8Solid3D() if kind == "hex" else Tet4Solid3D(), sparse=True)
    s.assemble_stiffness(D)
    return s


@pytest.mark.parametrize("kind", ["hex", "tet"])
@pytest.mark.parametrize("chunk", [5, 4096])
def test_stiffness_is_that_of_the_solid_elements(kind, chunk, monkeypatch):
    monkeypatch.setattr(pf3, "_CHUNK", chunk)
    x, el = solid(kind)
    for D, kw in ((D_solid3d(Material(E, NU)), dict(E=E, nu=NU)), (orthotropic_solid(140e3, 9e3, 8e3, 5e3, 3e3, 4e3, 0.3, 0.25, 0.4), None)):
        m = PhaseFieldFE3D(x, el, **(kw or dict(C=D)), k=0.0)
        U = np.random.default_rng(1).normal(size=3 * len(x))
        f, K = m.assemble_u(U)
        ref = reference(kind, x, el, D).K
        assert abs(K - ref).max() < 1e-12 * abs(ref).max() and f == pytest.approx(ref @ U, rel=1e-10, abs=1e-10 * abs(f).max())
        assert m.elastic_energy(U) == pytest.approx(0.5 * U @ (ref @ U)) and m.assemble_u(U, want_K=False) == pytest.approx(f)


@pytest.mark.parametrize("kind", ["hex", "tet"])
def test_solution_agrees_with_the_direct_solver(kind):
    x, el = solid(kind, (6, 3, 3))
    s = reference(kind, x, el, D_solid3d(Material(E, NU)))
    root, tip = np.flatnonzero(x[:, 0] < 1e-9), np.flatnonzero(x[:, 0] > 2 - 1e-9)
    s.fix_dofs(root, [0, 1, 2])
    s.add_nodal_force(tip, dof_index=2, total_force=-100.0)
    U = s.solve_static()
    m = PhaseFieldFE3D(x, el, E, NU, k=0.0)
    F = np.zeros(3 * len(x))
    F[3 * tip + 2] = -100.0 / len(tip)
    fixed = (3 * root[:, None] + np.arange(3)).ravel()
    V, R = m.solve_u(fixed, 0.0, force=F, tol=1e-11)
    assert V == pytest.approx(np.asarray(U), abs=1e-8 * abs(V).max())
    assert R[3 * root + 2].sum() == pytest.approx(100.0) and abs(np.delete(R, fixed)).max() < 1e-7


@pytest.mark.parametrize("kind", ["hex", "tet"])
def test_uniform_strain_and_uniform_damage(kind):
    """Displacements of a linear field on the whole surface: the strain is the same everywhere, the stress is reduced by g."""
    x, el = solid(kind)
    H = np.array([[1.0, 0.3, 0.2], [0.1, -0.5, 0.4], [0.0, 0.2, 0.7]]) * 1e-3
    side = np.flatnonzero(((x < 1e-9) | (x > np.array([2, 1, 1]) - 1e-9)).any(axis=1))
    m = PhaseFieldFE3D(x, el, E, NU)
    U, _ = m.solve_u((3 * side[:, None] + np.arange(3)).ravel(), (x[side] @ H.T).ravel(), d=np.full(len(x), 0.4), tol=1e-12)
    e = np.array([H[0, 0], H[1, 1], H[2, 2], H[0, 1] + H[1, 0], H[1, 2] + H[2, 1], H[2, 0] + H[0, 2]])
    assert abs(m.strain(U) - e).max() < 1e-11
    assert m.elastic_energy(U) == pytest.approx((0.36 + 1e-6) * 0.5 * e @ m.C @ e * 2.0)


def test_forces_are_the_derivative_of_the_energy():
    x, el = solid("hex", (2, 2, 2))
    m, r = PhaseFieldFE3D(x, el, E, NU), np.random.default_rng(0)
    U, d, V = r.normal(size=3 * len(x)) * 1e-3, r.uniform(0, 1, len(x)), r.normal(size=3 * len(x)) * 1e-3
    slope = (m.elastic_energy(U + 1e-4 * V, d) - m.elastic_energy(U - 1e-4 * V, d)) / 2e-4
    assert m.assemble_u(U, d, want_K=False) @ V == pytest.approx(slope, rel=1e-8)


def test_a_body_cut_in_two_still_converges():
    """Damage 1 on a whole layer of elements: the force drops to the residual stiffness of that layer."""
    x, el = solid("hex", (15, 4, 4), 0.0)
    m = PhaseFieldFE3D(x, el, E, 0.0, k=1e-6)
    d = (abs(x[:, 0] - 1.0) < 0.09).astype(float)
    ends = np.flatnonzero((x[:, 0] < 1e-9) | (x[:, 0] > 2 - 1e-9))
    fixed = np.r_[3 * ends, 3 * ends + 1, 3 * ends + 2]
    val = np.r_[1e-3 * (x[ends, 0] > 1), np.zeros(2 * len(ends))]
    _, R = m.solve_u(fixed, val, d=d)
    layer = 2.0 / 15
    assert R[3 * ends[x[ends, 0] > 1]].sum() == pytest.approx(E * 1e-6 * 1e-3 / layer, rel=0.02) and m.iterations < 2000


def test_wrong_input_is_refused():
    x, el = solid("hex", (1, 1, 1))
    for bad in (dict(E=E), dict(C=np.eye(5)), dict(E=E, nu=NU, C=np.eye(6)), dict(C=-np.eye(6))):
        with pytest.raises(ValueError):
            PhaseFieldFE3D(x, el, **bad)
    with pytest.raises(ValueError, match="node order"):
        PhaseFieldFE3D(x, el[:, [4, 5, 6, 7, 0, 1, 2, 3]], E, NU)
    with pytest.raises(ValueError, match="no element"):
        PhaseFieldFE3D(np.vstack([x, [9, 9, 9]]), el, E, NU)


# ------------------------------------------------------------------------------------------------------- item 251: damage
@pytest.mark.parametrize("model,irr", [("AT2", "history"), ("AT2", "bound"), ("AT1", "bound")])
def test_a_layer_in_plane_strain_is_the_2d_model(model, irr):
    """Edge crack in tension, upper half of the plate: in the whole plate a running crack may turn up or down, and rounding decides.
    2-D plane strain against one layer of bricks that cannot move sideways, until the plate is broken; toughness differs by element."""
    m2 = rectangle_mesh(1.0, 0.5, 20, 10)
    Gc = np.where(m2.nodes[m2.elements].mean(axis=1)[:, 0] > 0.8, 4e-3, 2.7e-3)
    a = PhaseFieldFE(m2.nodes, m2.elements, 210.0, 0.3, Gc, 0.1, model=model, split="none", irreversibility=irr, k=1e-6)
    nn, x = len(m2.nodes), m2.nodes
    x3 = np.vstack([np.c_[x, np.zeros(nn)], np.c_[x, np.full(nn, 0.25)]])
    b = PhaseFieldFE3D(x3, np.hstack([m2.elements, m2.elements + nn]), 210.0, 0.3, Gc=Gc, ell=0.1, model=model, irreversibility=irr)
    La = a.initialize_crack([0.0, 0.0], [0.5, 0.0])
    assert b.initialize_crack(np.tile((x[:, 1] < 1e-9) & (x[:, 0] < 0.5 + 1e-9), 2)) == pytest.approx(0.25 * La, rel=1e-9)
    low, top = np.flatnonzero((x[:, 1] < 1e-9) & (x[:, 0] > 0.5 + 1e-9)), np.flatnonzero(x[:, 1] > 0.5 - 1e-9)
    p2 = np.r_[2 * low + 1, 2 * top, 2 * top + 1]
    both = lambda i: np.r_[i, i + nn]
    p3 = np.r_[3 * both(low) + 1, 3 * both(top), 3 * both(top) + 1, 3 * np.arange(2 * nn) + 2]
    F = []
    for v in np.linspace(5e-4, 5e-3, 10):
        ia = a.step(p2, np.r_[np.zeros(len(low) + len(top)), np.full(len(top), v)], max_iter=2000)
        ib = b.step(p3, np.r_[np.zeros(2 * (len(low) + len(top))), np.full(2 * len(top), v), np.zeros(2 * nn)], tol_res=1e-11, max_iter=2000)
        assert ia["converged"] and ib["converged"] and ib["iterations"] == ia["iterations"]
        assert ib["energy"] == pytest.approx(0.25 * ia["energy"], rel=1e-6) and ib["fracture"] == pytest.approx(0.25 * ia["fracture"], rel=1e-6)
        assert abs(b.d - np.tile(a.d, 2)).max() < 1e-6 and abs(b.U.reshape(-1, 3)[:nn, :2] - a.U.reshape(-1, 2)).max() < 1e-6 * v
        F.append(ib["reaction"][3 * both(top) + 1].sum())
        assert F[-1] == pytest.approx(0.25 * ia["reaction"][2 * top + 1].sum(), rel=1e-6)
    assert F[-1] < 0.2 * max(F)                                                    # it did break


@pytest.mark.parametrize("model", ["AT2", "AT1"])
@pytest.mark.parametrize("kind", ["hex", "tet"])
def test_uniform_bar_matches_the_closed_form(model, kind):
    x, el = solid(kind)
    m = PhaseFieldFE3D(x, el, 100.0, 0.0, Gc=0.01, ell=0.1, model=model, irreversibility="bound", k=0.0)
    side = np.arange(len(x))
    for e in np.linspace(0.004, 0.05, 12):
        U = np.zeros((len(x), 3))
        U[:, 0] = e * x[:, 0]
        info = m.step((3 * side[:, None] + np.arange(3)).ravel(), U.ravel())
        s, d = analytic_homogeneous_response(e, 100.0, 0.01, 0.1, model)
        end = x[:, 0] > 2 - 1e-9
        assert abs(m.d - d).max() < 2e-4 and info["reaction"][0::3][end].sum() == pytest.approx(s, rel=2e-3)


def test_damage_does_not_heal_and_whole_analyses_run():
    x, el = solid("hex", (8, 2, 2), 0.0)
    for irr in ("history", "bound"):
        m = PhaseFieldFE3D(x, el, 100.0, 0.2, Gc=np.full(len(el), 0.01), ell=0.5, irreversibility=irr)
        a, b = np.flatnonzero(x[:, 0] < 1e-9), np.flatnonzero(x[:, 0] > 2 - 1e-9)
        out = run_displacement_control(m, (3 * a[:, None] + np.arange(3)).ravel(), 3 * b, np.ones(len(b)), [0.01, 0.02, 0.03, 0.005])
        assert not out["failed"] and len(out["force"]) == 4 and m.d.max() > 0.3
        assert out["fracture"][3] >= out["fracture"][2] * (1 - 1e-6) and out["force"][3] < 0.25 * out["force"][1]
    trial = m.step((3 * a[:, None] + np.arange(3)).ravel(), 0.0, commit=False)
    assert "U" in trial and m.U.any()


def test_a_flat_crack_has_its_area():
    m0 = box_mesh(2.0, 2.0, 2.0, 20, 20, 20)
    m = PhaseFieldFE3D(m0.nodes, m0.elements, 1.0, 0.0, Gc=1.0, ell=0.25)
    area = m.initialize_crack(abs(m0.nodes[:, 2] - 1.0) < 1e-9)
    assert area == pytest.approx(4.0, rel=0.04) and m.fracture_energy() == pytest.approx(area)


def test_growth_needs_its_parameters():
    x, el = solid("hex", (1, 1, 1))
    with pytest.raises(ValueError, match="both"):
        PhaseFieldFE3D(x, el, E, NU, Gc=1.0)
    with pytest.raises(ValueError, match="AT1"):
        PhaseFieldFE3D(x, el, E, NU, Gc=1.0, ell=1.0, model="PFCZM")
    with pytest.raises(ValueError, match="Gc and ell"):
        PhaseFieldFE3D(x, el, E, NU).step([0], 0.0)
    with pytest.raises(NotImplementedError):
        PhaseFieldFE3D(x, el, E, NU, Gc=1.0, ell=1.0).step([0], 0.0, solver="bfgs")


# ------------------------------------------------------------------------------- item 252: energy splits, orthotropy, directional toughness
PLY = orthotropic_solid(130.0, 9.0, 9.0, 5.0, 5.0, 3.0, 0.3, 0.3, 0.45, "x")
MATERIALS = {"amor": dict(E=210.0, nu=0.3, split="amor"), "he": dict(E=210.0, nu=0.3, split="he"), "he, ply": dict(C=PLY, split="he")}


@pytest.mark.parametrize("name", MATERIALS)
@pytest.mark.parametrize("kind", ["hex", "tet"])
def test_split_energy_force_and_stiffness_are_consistent(name, kind):
    x, el = solid(kind, (2, 2, 2))
    m, r = PhaseFieldFE3D(x, el, **MATERIALS[name], Gc=1.0, ell=1.0), np.random.default_rng(3)
    U, d, V = r.normal(size=3 * len(x)) * 1e-3, r.uniform(0, 1, len(x)), r.normal(size=3 * len(x)) * 1e-3
    f, K = m.assemble_u(U, d)
    h = 1e-5
    assert f @ V == pytest.approx((m.elastic_energy(U + h * V, d) - m.elastic_energy(U - h * V, d)) / (2 * h), rel=1e-6)
    assert K @ V == pytest.approx((m.assemble_u(U + h * V, d, False) - m.assemble_u(U - h * V, d, False)) / (2 * h), abs=1e-4 * abs(K @ V).max())
    assert abs(K - K.T).max() < 1e-12 * abs(K).max()
    whole = PhaseFieldFE3D(x, el, **{**MATERIALS[name], "split": "none"}, Gc=1.0, ell=1.0)
    e, p, one = m.strain(U), m.psi_plus(U), np.array([1.0, 1, 1, 0, 0, 0])
    assert (p >= 0).all() and (p <= whole.psi_plus(U) * (1 + 1e-12)).all()
    twice = m._mu * (e * (e @ (np.diag([1, 1, 1, 0.5, 0.5, 0.5]) - np.outer(one, one) / 3))).sum(axis=-1) if name == "amor" else 0.0
    assert p + m.psi_plus(-U) == pytest.approx(whole.psi_plus(U) + twice)                  # Amor counts the change of shape in both directions


def test_split_with_equal_principal_values():
    """Pure pressure and pure expansion, where the principal directions are not defined."""
    x, el = solid("hex", (1, 1, 1), 0.0)
    m = PhaseFieldFE3D(x, el, 210.0, 0.3, split="he")
    for sign in (1, -1):
        U = sign * 1e-3 * x.ravel()
        f, K = m.assemble_u(U, np.ones(len(x)))
        full = m.assemble_u(U, np.zeros(len(x)))[0]
        assert np.isfinite(K.data).all() and abs(f - full * (1e-6 if sign > 0 else 1.0)).max() < 1e-5 * abs(full).max()


@pytest.mark.parametrize("split", ["amor", "he"])
def test_split_in_plane_strain_is_the_2d_model(split):
    """Half plate as above, but pulled and sheared, so that parts of it are pressed; fibres at 30 degrees for the ply."""
    m2 = rectangle_mesh(1.0, 0.5, 16, 8)
    nn, x = len(m2.nodes), m2.nodes
    kw = dict(model="AT2", split=split, irreversibility="bound", k=1e-6)
    a = [PhaseFieldFE(m2.nodes, m2.elements, 210.0, 0.3, 2.7e-3, 0.125, **kw)]
    el3 = np.hstack([m2.elements, m2.elements + nn])
    x3 = np.vstack([np.c_[x, np.zeros(nn)], np.c_[x, np.full(nn, 0.25)]])
    b = [PhaseFieldFE3D(x3, el3, 210.0, 0.3, Gc=2.7e-3, ell=0.125, **kw)]
    if split == "he":
        C4, A = orthotropic_stiffness(130.0, 9.0, 9.0, 5.0, 0.3, 0.3, 0.45, 30.0), fibre_tensor(30.0, 3.0)
        a.append(PhaseFieldFE(m2.nodes, m2.elements, 1.0, 0.0, 2.7e-3, 0.125, C=C4, A=A, **kw))
        C = np.zeros((6, 6))
        C[np.ix_([0, 1, 2, 3], [0, 1, 2, 3])], C[4, 4], C[5, 5] = C4, 4.0, 4.0
        b.append(PhaseFieldFE3D(x3, el3, C=C, Gc=2.7e-3, ell=0.125, A=fibre_tensor([np.sqrt(3), 1, 0], 3.0), **kw))
    low, top = np.flatnonzero((x[:, 1] < 1e-9) & (x[:, 0] > 0.5 + 1e-9)), np.flatnonzero(x[:, 1] > 0.5 - 1e-9)
    both = lambda i: np.r_[i, i + nn]
    p2 = np.r_[2 * low, 2 * low + 1, 2 * top, 2 * top + 1]
    p3 = np.r_[3 * both(low), 3 * both(low) + 1, 3 * both(top), 3 * both(top) + 1, 3 * np.arange(2 * nn) + 2]
    for A2, B3 in zip(a, b):
        A2.initialize_crack([0.0, 0.0], [0.5, 0.0])
        B3.initialize_crack(np.tile((x[:, 1] < 1e-9) & (x[:, 0] < 0.5 + 1e-9), 2))
        for v in np.linspace(1e-3, 6e-3, 6):
            ia = A2.step(p2, np.r_[np.zeros(2 * len(low)), np.full(len(top), 1.2 * v), np.full(len(top), 0.6 * v)], max_iter=2000)
            ib = B3.step(p3, np.r_[np.zeros(4 * len(low)), np.full(2 * len(top), 1.2 * v), np.full(2 * len(top), 0.6 * v), np.zeros(2 * nn)],
                         tol_res=1e-11, max_iter=2000)
            assert ia["converged"] and ib["converged"]
            assert ib["energy"] == pytest.approx(0.25 * ia["energy"], rel=1e-6) and abs(B3.d - np.tile(A2.d, 2)).max() < 1e-5
        assert ib["fracture"] > 1.05 * 0.25 * 2.7e-3 * 0.5 and B3.newton >= 1


@pytest.mark.parametrize("name", MATERIALS)
def test_a_closed_crack_carries_pressure_an_open_one_nothing(name):
    x, el = solid("hex", (15, 3, 3), 0.0)
    m = PhaseFieldFE3D(x, el, **MATERIALS[name], k=1e-6)
    d = (abs(x[:, 0] - 1.0) < 0.09).astype(float)
    ends = np.flatnonzero((x[:, 0] < 1e-9) | (x[:, 0] > 2 - 1e-9))
    far, fixed, F = x[ends, 0] > 1, 3 * ends, []
    more = np.flatnonzero((x[:, 1:] < 1e-9).all(axis=1) & (x[:, 0] < 1e-9))[0]
    fixed = np.r_[fixed, 3 * more + 1, 3 * more + 2, 3 * np.flatnonzero((x[:, 0] < 1e-9) & (x[:, 1] > 1 - 1e-9) & (x[:, 2] < 1e-9))[0] + 2]
    for v in (1e-3, -1e-3):
        _, R = m.solve_u(fixed, np.r_[v * far, 0, 0, 0], d=d, tol=1e-7)
        F.append(R[3 * ends[far]].sum())
    stiff = 1 / np.linalg.inv(m.C)[0, 0] / 2 * 1e-3
    assert 0 <= F[0] < 1e-3 * stiff
    assert -F[1] > 0.55 * stiff                                                        # Amor: the shear part is lost, He-Shao keeps nearly all
    if name != "amor":
        assert -F[1] > 0.9 * stiff


def test_directional_toughness():
    """A flat crack along the fibres costs Gc, across them ``ratio`` times as much (its profile is wider and cut off by the block)."""
    m0 = box_mesh(2.0, 2.0, 2.0, 16, 16, 16)
    crack = abs(m0.nodes[:, 2] - 1.0) < 1e-9
    area = [PhaseFieldFE3D(m0.nodes, m0.elements, 1.0, 0.0, Gc=1.0, ell=0.3, A=A).initialize_crack(crack)
            for A in (None, fibre_tensor([1.0, 0, 0], 2.0), fibre_tensor([0, 0, 3.0], 2.0))]
    assert area[1] == pytest.approx(area[0]) and area[2] == pytest.approx(2 * area[0] * np.tanh(1 / 0.6) / np.tanh(1 / 0.3), rel=0.01)
    phase = (m0.nodes[m0.elements].mean(axis=1)[:, 0] > 1).astype(int)
    m = PhaseFieldFE3D(m0.nodes, m0.elements, C=np.stack([PLY, PLY]), phase=phase, Gc=1.0, ell=0.3, split="he",
                       A=np.stack([np.eye(3), fibre_tensor([0, 0, 1.0], 2.0)]))
    assert m.initialize_crack(crack) == pytest.approx(0.5 * (area[0] + area[2]), rel=0.02)


def test_wrong_splits_are_refused():
    x, el = solid("hex", (1, 1, 1))
    for kw in (dict(E=E, nu=NU, split="spectral"), dict(C=PLY, split="amor"), dict(E=E, nu=NU, A=np.eye(2)), dict(E=E, nu=NU, A=-np.eye(3))):
        with pytest.raises(ValueError):
            PhaseFieldFE3D(x, el, **kw)


@pytest.mark.parametrize("kind", ["hex", "tet"])
def test_shifted_nodes_keep_the_body_and_the_elements_valid(kind):
    x, el = solid(kind, (6, 5, 5), 0.0)
    notch = (abs(x[:, 1] - 0.4) < 1e-9) & (x[:, 0] < 0.7)
    y = shifted_nodes(x, el, 0.3 if kind == "hex" else 0.15, keep=notch)
    side = ((x < 1e-9) | (x > np.array([2, 1, 1]) - 1e-9)).any(axis=1)
    assert (y[side | notch] == x[side | notch]).all() and (abs(y - x).max(axis=1)[~(side | notch)] > 1e-4).all()
    m = PhaseFieldFE3D(y, el, E, NU)                                                  # refuses elements that are turned inside out
    assert m.detw.sum() == pytest.approx(2.0)
    assert abs(m.assemble_u((y @ np.random.default_rng(0).normal(size=(3, 3)).T).ravel())[0].reshape(-1, 3)[~side]).max() < 1e-6 * E
    assert (shifted_nodes(x, el, seed=1) != shifted_nodes(x, el, seed=2)).any()
    with pytest.raises(ValueError):
        shifted_nodes(x, el, 0.6)
