# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""TabulatedPhaseFieldFE against the closed-form homogeneous AT2 bar, and irreversibility."""
import numpy as np
import pytest

from fea_engine.mesh import rectangle_mesh
from fea_engine.phase_field import analytic_homogeneous_response
from fea_engine.phase_field_anisotropic import fibre_tensor
from fea_engine.phase_field_tabulated import TabulatedPhaseFieldFE

E, GC, ELL = 1000.0, 0.1, 0.1
C0 = E * np.diag([1.0, 1.0, 0.5])          # nu = 0


def table(d, derivative=0):
    d = np.asarray(d, float)
    g = ((1 - d) ** 2 + 1e-9, -2 * (1 - d), np.full_like(d, 2.0))[derivative]
    return g[..., None, None] * C0


def _bar():
    mesh = rectangle_mesh(1.0, 1.0, 3, 3)
    nodes, el = np.asarray(mesh.nodes, float), np.asarray(mesh.elements, int)
    x, y = nodes[:, 0] - nodes[:, 0].min(), nodes[:, 1] - nodes[:, 1].min()
    left, right = np.flatnonzero(x < 1e-9), np.flatnonzero(x > x.max() - 1e-9)
    dofs = np.r_[2 * left, 2 * right, 2 * np.flatnonzero(y < 1e-9) + 1]
    return TabulatedPhaseFieldFE(nodes, el, table, GC, ELL), dofs, right


def _values(dofs, right, amp):
    return np.where(np.isin(dofs, 2 * right), amp, 0.0)


def test_homogeneous_bar_follows_closed_form():
    fe, dofs, right = _bar()
    for eps in (0.01, 0.03, 0.05):
        f, it, change = fe.step(dofs, _values(dofs, right, eps), tol=1e-10, max_iter=500)
        stress, damage = analytic_homogeneous_response(eps, E, GC, ELL, "AT2")
        assert change < 1e-10
        np.testing.assert_allclose(fe.d, damage, rtol=1e-6)
        np.testing.assert_allclose(f[2 * right].sum(), stress, rtol=1e-6)


def test_damage_does_not_heal():
    fe, dofs, right = _bar()
    fe.step(dofs, _values(dofs, right, 0.03), tol=1e-10, max_iter=500)
    d = fe.d.copy()
    fe.step(dofs, _values(dofs, right, 0.0), tol=1e-10)
    np.testing.assert_allclose(fe.d, d)


def test_bad_input():
    with pytest.raises(ValueError):
        TabulatedPhaseFieldFE(np.zeros((4, 3)), np.arange(4)[None], table, GC, ELL)


def test_direction_dependent_gradient_term():
    fe, _, _ = _bar()
    A = fibre_tensor(30.0, 3.0)
    mesh_fe = TabulatedPhaseFieldFE(fe.nodes, fe.elements, table, GC, ELL, A=A)
    a = np.array([0.7, -0.4])                       # uniform damage gradient
    d = fe.nodes @ a
    total = np.einsum("ea,eab,eb->", d[fe.elements], mesh_fe.grad, d[fe.elements])
    np.testing.assert_allclose(total, a @ A @ a * mesh_fe.w.sum(), rtol=1e-12)
    with pytest.raises(ValueError):
        TabulatedPhaseFieldFE(fe.nodes, fe.elements, table, GC, ELL, A=np.diag([1.0, -1.0]))
