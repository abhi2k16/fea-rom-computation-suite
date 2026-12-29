# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
test_absolute_acceptance.py -- the nonlinear drivers warn if a solution was accepted only by the absolute residual test.

A truss of two bars; for a load below ``tol`` the undeformed state passes the absolute test.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import warnings

import numpy as np
import pytest

from fea_engine import FESystem, TrussTL2D
from fea_engine.mesh import Mesh
from fea_engine import nonlinear_solver as ns

BARS = (210e9, 2e-4)


def truss(load):
    s = FESystem(Mesh(np.array([[-1.0, 0.0], [0.0, 0.6], [1.0, 0.0]]), np.array([[0, 1], [1, 2]]), dim=2), TrussTL2D())
    s.fix_dofs([0, 2], [0, 1])
    s.add_nodal_force([1], 1, load)
    return s


def quiet(run):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return run()


def test_static_warns_for_a_load_below_the_tolerance():
    soft = (1e-2, 1e-3)                                          # so soft that 5e-9 N gives a displacement of 1 mm
    with pytest.warns(RuntimeWarning, match="solve_nonlinear_static: a state was accepted only"):
        _, U = ns.solve_nonlinear_static(truss(-5e-9), soft, n_steps=1)
    assert np.all(U[-1] == 0.0)                                  # the behaviour the warning is about
    _, U = quiet(lambda: ns.solve_nonlinear_static(truss(-5e-9), soft, n_steps=1, tol=1e-16))
    _, V = quiet(lambda: ns.solve_nonlinear_static(truss(-5e3), (1e10, 1e-3), n_steps=1))      # the same problem in other units
    assert U[-1][3] == pytest.approx(V[-1][3], rel=1e-5) and -2e-3 < U[-1][3] < -5e-4


def test_static_is_quiet_for_ordinary_loads_and_small_first_steps():
    quiet(lambda: ns.solve_nonlinear_static(truss(-2e6), BARS, n_steps=5))
    quiet(lambda: ns.solve_nonlinear_static(truss(-2e6), BARS, load_factors=np.array([0.0, 1e-15, 0.5, 1.0])))      # first load 2e-9 N
    quiet(lambda: ns.solve_nonlinear_static(truss(0.0), BARS, n_steps=2))                                              # nothing to compare with


def test_displacement_control():
    s = truss(0.0)
    s.F[:] = 0.0
    with pytest.warns(RuntimeWarning, match="solve_nonlinear_displacement_control"):
        ns.solve_nonlinear_displacement_control(weak(s), (1e-7, 1e-3), 3, np.array([-0.01]))
    quiet(lambda: ns.solve_nonlinear_displacement_control(truss(0.0), BARS, 3, np.array([0.0, -0.01, -0.02])))


class Force:
    def __init__(self, scale):
        self.scale = scale

    def force_at(self, t, n_dof, npn):
        f = np.zeros(n_dof)
        f[3] = -self.scale * np.sin(50.0 * t)
        return f


def weak(s):
    """Unequal bars, so that the free horizontal displacement has a residual."""
    s.mesh.nodes[2, 0] = 1.5
    return s


def test_transient():
    def run(scale):
        s = truss(0.0)
        s.M, s.C = np.eye(s.n_dof), np.zeros((s.n_dof, s.n_dof))
        return ns.solve_nonlinear_transient(s, BARS, Force(scale), 0.01, 0.001)
    with pytest.warns(RuntimeWarning, match="solve_nonlinear_transient"):
        run(5e-9)
    quiet(lambda: run(1e4))


def test_the_warning_points_to_the_caller():
    with pytest.warns(RuntimeWarning) as w:
        ns.solve_nonlinear_static(truss(-5e-9), BARS, n_steps=1)
    assert w[0].filename == __file__


def test_nothing_remains_after_an_error():
    with pytest.raises(Exception):
        ns.solve_nonlinear_static(truss(-2e6), BARS, n_steps=1, max_iter=0)
    assert ns._ACCEPTED.runs == []
