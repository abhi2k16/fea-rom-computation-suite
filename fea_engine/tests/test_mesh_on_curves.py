# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Refinement along a true curve, edge swapping, classical error estimate, partitions with constant ratio or given density."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest

from fea_engine import D_plane_stress, Material
from fea_engine.adaptivity import adaptive_refine_solve, arc_boundary, refine_triangle_mesh_longest_edge
from fea_engine.elements import Tri3PlaneStress
from fea_engine.grading import geometric_partition, growth_ratio_of_partition, partition_from_density
from fea_engine.mesh import Mesh, rectangle_mesh, rectangle_with_hole_mesh_quarter
from fea_engine.mesh_optimization import element_quality, make_zz_criterion, optimize_mesh, signed_element_areas, split_quads_to_tri3, swap_edges

D = np.asarray(D_plane_stress(Material(E=1.0, nu=1 / 3, rho=1.0)))


def quarter(n=4):
    m = rectangle_with_hole_mesh_quarter(1.0, 1.0, 0.3, n, 2 * n, 1.0)
    m = m[0] if isinstance(m, tuple) else m
    return split_quads_to_tri3(m, "short")


def outline(m):
    e = np.sort(np.vstack([m.elements[:, [0, 1]], m.elements[:, [1, 2]], m.elements[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    assert c.max() == 2
    return u[c == 1]


def round_edges(m):
    """Radii of the end nodes of the outline edges near the hole, without the two straight edges."""
    x = m.nodes[outline(m)]; r = np.linalg.norm(x, axis=2); return r[(r < 0.35).all(axis=1) & (x > 1e-9).any(axis=1).all(axis=1)]


def test_new_nodes_lie_on_the_arc_and_only_there():
    m = quarter(); exact = 1 - np.pi * 0.09 / 4; err = [abs(signed_element_areas(m).sum() - exact)]
    for _ in range(4):
        m, _ = refine_triangle_mesh_longest_edge(m, np.ones(len(m.elements), bool), boundary=arc_boundary([((0, 0), 0.3)])); err.append(abs(signed_element_areas(m).sum() - exact))
    r = round_edges(m); assert len(r) > 15 and np.allclose(r, 0.3); assert err[-1] < 0.3 * err[0]
    c, _ = refine_triangle_mesh_longest_edge(quarter(), np.ones(len(quarter().elements), bool)); assert np.isclose(signed_element_areas(c).sum(), signed_element_areas(quarter()).sum())   # default unchanged


def test_boundary_function_that_turns_a_triangle_is_refused():
    m = Mesh(np.array([[0.0, 0], [1, 0], [0.5, 0.2]]), np.array([[0, 1, 2]]), 2)
    with pytest.raises(ValueError, match="inside out"):
        refine_triangle_mesh_longest_edge(m, np.array([True]), boundary=lambda p, q: np.array([0.5, 0.3]))


def sheared(k=0.75):
    m = rectangle_mesh(3.0, 1.0, 18, 6); X = m.nodes.copy(); X[:, 0] += k * X[:, 1]; return Mesh(X, m.elements, 2)


def test_swapping_finds_the_shorter_diagonal():
    m = split_quads_to_tri3(sheared()); s, n = swap_edges(m); q = element_quality(s)
    assert np.isclose(element_quality(m).max(), 0.523, atol=1e-3) and n == 108 and len(s.elements) == 216 and q.min() > 0.95
    assert np.allclose(np.sort(q), np.sort(element_quality(split_quads_to_tri3(sheared(), "short")))) and np.isclose(signed_element_areas(s).sum(), 3.0)
    assert swap_edges(s)[1] == 0


def test_swapping_keeps_interfaces():
    m = split_quads_to_tri3(sheared()); mid = m.nodes[m.elements].mean(axis=1); g = (mid[:, 1] > 0.5).astype(int); s, _ = swap_edges(m, groups=g)
    a = signed_element_areas(s); assert np.all(a > 0) and np.isclose(a[g == 1].sum(), 1.5)
    g = np.arange(len(m.elements)); assert swap_edges(m, groups=g)[1] == 0


def cook(n):
    a = np.linspace(0, 1, n + 1); X = np.array([(48 * s, (44 + 16 * t) * s + 44 * t * (1 - s)) for s in a for t in a]); i = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel(); return split_quads_to_tri3(Mesh(X, np.c_[i, i + n + 1, i + n + 2, i + 1], 2))


def cook_setup(s, m):
    X = m.nodes; s.fix_dofs(np.flatnonzero(X[:, 0] < 1e-9), [0, 1]); r = np.flatnonzero(X[:, 0] > 48 - 1e-9); r = r[np.argsort(X[r, 1])]; s.add_consistent_edge_load(list(zip(r[:-1], r[1:])), 1, 1 / 16)


def test_classical_estimate_is_close_to_the_true_error_and_guides_refinement():
    work = 24.0369                                                             # F u of 8-node elements, extrapolated
    from fea_engine import FESystem
    from fea_engine.mesh_optimization import zz1_error, zz_relative_error
    m = cook(24); s = FESystem(m, Tri3PlaneStress(), sparse=True); s.assemble_stiffness(D); cook_setup(s, m); F = np.array(s.F); U = np.asarray(s.solve_static()); true = np.sqrt(1 - F @ U / work); eta, eta_e = zz_relative_error(m, Tri3PlaneStress(), D, U)
    assert 0.8 < eta / true < 1.05 and len(eta_e) == len(m.elements)
    assert 0.8 < np.sqrt(zz1_error(m, Tri3PlaneStress(), D, U)[0]) / true < 1.2                                      # the older number is its square
    out, h = optimize_mesh(cook(6), make_zz_criterion(cook_setup, D, threshold=0.2), max_iter=12); assert h[-1]["converged"] and len(out.elements) < 1100


def test_loop_with_curved_outline():
    h = adaptive_refine_solve(quarter(), Tri3PlaneStress(), D, lambda s, m: (s.fix_dofs(np.flatnonzero(m.nodes[:, 0] < 1e-9), [0]), s.fix_dofs(np.flatnonzero(m.nodes[:, 1] < 1e-9), [1]), s.add_nodal_force(np.flatnonzero(m.nodes[:, 0] > 1 - 1e-9), dof_index=0, total_force=1.0)), max_refinements=6, boundary=arc_boundary([((0, 0), 0.3)]))
    m = h[-1]["mesh"]; r = round_edges(m); assert len(r) > 8 and np.allclose(r, 0.3)


def test_partitions():
    x = geometric_partition(2.0, 5.0, 8, 1.3); h = np.diff(x); assert np.allclose(h[1:] / h[:-1], 1.3) and x[0] == 2 and x[-1] == 5
    assert np.allclose(np.diff(geometric_partition(0, 1, 8, 1.3, "end"))[::-1], np.diff(geometric_partition(0, 1, 8, 1.3))); assert np.isclose(growth_ratio_of_partition(geometric_partition(0, 1, 5)), 1.0)
    assert np.allclose(partition_from_density(lambda s: 0 * s + 2, 1.0, 3.0, 4), [1, 1.5, 2, 2.5, 3]); y = partition_from_density(lambda s: 1 / s, 1.0, 16.0, 4); assert np.allclose(y, [1, 2, 4, 8, 16], rtol=1e-4)
    for bad in (lambda: geometric_partition(0, 1, 4, 0.0), lambda: partition_from_density(lambda s: s, 0.0, 1.0, 3), lambda: geometric_partition(0, 1, 4, 1.2, "middle")):
        with pytest.raises(ValueError):
            bad()
