# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""3-D phase-field solid, item 250: elastic part, assembly in blocks, iterative solver."""
import numpy as np
import pytest

import fea_engine.phase_field_3d as pf3
from fea_engine import FESystem, Material, Mesh
from fea_engine.elements import Hex8Solid3D
from fea_engine.elements.solids import Tet4Solid3D
from fea_engine.homogenization import orthotropic_stiffness
from fea_engine.material import D_solid3d
from fea_engine.mesh import box_mesh
from fea_engine.phase_field_3d import PhaseFieldFE3D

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
    for D, kw in ((D_solid3d(Material(E, NU)), dict(E=E, nu=NU)), (orthotropic_stiffness(140e3, 9e3, 8e3, 5e3, 3e3, 4e3, 0.3, 0.25, 0.4), None)):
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
