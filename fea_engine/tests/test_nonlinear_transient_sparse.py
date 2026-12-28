# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""test_nonlinear_transient_sparse.py -- nonlinear time integration of a system built with sparse=True; foundations in a nonlinear run."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest

from fea_engine import FESystem, Material, D_plane_stress, Quad4PlaneStress
from fea_engine import nonlinear_solver as nls
from fea_engine.damping import RayleighDamping
from fea_engine.elements import Quad4PlaneStressTL
from fea_engine.loads import LoadPattern, TimeHistoryLoad
from fea_engine.mesh import rectangle_mesh

D = D_plane_stress(Material(E=1.0e5, nu=0.3, rho=1.0))


def _system(sparse):
    m = rectangle_mesh(4.0, 0.5, 8, 2)
    s = FESystem(m, Quad4PlaneStressTL(), sparse=sparse)
    s.assemble_stiffness(D) if hasattr(Quad4PlaneStressTL, "B_matrix") else None
    s.assemble_mass(np.eye(2)); s.assemble_lumped_mass(np.eye(2))
    s.fix_dofs(m.nodes_on_line(axis=0, value=0.0), [0, 1])
    return s, m


def _load(m):
    return TimeHistoryLoad(LoadPattern(m.nodes_on_line(axis=0, value=4.0), 1), lambda t: -40.0)


@pytest.mark.parametrize("sparse_tangent", [False, True])
def test_implicit_run_is_the_same_for_a_sparse_system(sparse_tangent):
    out = []
    for sparse in (False, True):
        s, m = _system(sparse); s.K = s.M * 0 if s.K is None else s.K; s.assemble_damping(RayleighDamping(0.5, 0.0))
        out.append(nls.solve_nonlinear_transient(s, D, _load(m), 0.05, 0.005, sparse_tangent=sparse_tangent)[1])
    assert abs(out[0]).max() > 1e-4
    np.testing.assert_allclose(out[1], out[0], atol=1e-9 * abs(out[0]).max())


def test_explicit_run_is_the_same_for_a_sparse_system():
    out = []
    for sparse in (False, True):
        s, m = _system(sparse)
        out.append(nls.solve_transient_explicit_nonlinear(s, D, _load(m), 0.01, 1e-4)[1])
    np.testing.assert_allclose(out[1], out[0], atol=1e-9 * abs(out[0]).max())


def test_displacement_control_in_time_is_the_same_for_a_sparse_system():
    out = []
    for sparse in (False, True):
        s, m = _system(sparse); s.K = s.M * 0 if s.K is None else s.K; s.assemble_damping(RayleighDamping(0.5, 0.0))
        c = 2 * int(m.nodes_on_line(axis=0, value=4.0)[0]) + 1
        out.append(nls.solve_transient_displacement_control(s, D, c, lambda t: -t, 0.05, 0.005)[1])
    np.testing.assert_allclose(out[1], out[0], atol=1e-9 * abs(out[0]).max())


def test_foundation_takes_part_in_a_nonlinear_static_run():
    m = rectangle_mesh(1.0, 1.0, 3, 3); s = FESystem(m, Quad4PlaneStress(), sparse=True); s.assemble_stiffness(D)
    m.select_nodes(y=0.0, name="bottom")
    s.add_elastic_foundation("bottom", "uy", 2.0e3); s.fix_dofs(m.nodes_on_line(axis=0, value=0.0), [0])
    s.add_nodal_force(m.nodes_on_line(axis=1, value=1.0), 1, -10.0)
    U = nls.solve_nonlinear_static(s, D, n_steps=1)[1][-1]
    np.testing.assert_allclose(U, np.asarray(s.solve_static()), atol=1e-10)
