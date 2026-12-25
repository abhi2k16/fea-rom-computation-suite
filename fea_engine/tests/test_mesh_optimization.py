# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
test_mesh_optimization.py -- triangle quality, ZZ1 relative energy
error, and the optimize_mesh refinement loop (mesh_optimization.py).
Scoped to Tri3PlaneStress, same as adaptivity.py.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest

from fea_engine.mesh import Mesh, rectangle_mesh, weld_meshes
from fea_engine import Tri3PlaneStress, D_plane_stress, Material, FESystem
from fea_engine.mesh_optimization import (
    split_quads_to_tri3,
    element_quality,
    quality_criterion,
    make_quality_criterion,
    zz1_error,
    make_zz1_criterion,
    perturb_interior_nodes,
    optimize_mesh,
    element_areas,
    signed_element_areas,
)


def _equilateral():
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3.0) / 2.0]])
    return Mesh(nodes, np.array([[0, 1, 2]], dtype=int), dim=2)


def _right_triangle():
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    return Mesh(nodes, np.array([[0, 1, 2]], dtype=int), dim=2)


def _l_shape():
    A = rectangle_mesh(2.0, 1.0, 6, 3)
    B = rectangle_mesh(1.0, 1.0, 3, 3, x0=0.0, y0=1.0)
    return split_quads_to_tri3(weld_meshes(A, B))


def _total_area(mesh):
    return float(element_areas(mesh).sum())


class TestQuality:
    def test_equilateral_aspect_is_one(self):
        q = element_quality(_equilateral(), criteria="aspect")
        assert q[0] == pytest.approx(1.0, abs=1e-12)

    def test_equilateral_radius_is_one(self):
        q = element_quality(_equilateral(), criteria="radius")
        assert q[0] == pytest.approx(1.0, abs=1e-12)

    def test_right_triangle_aspect(self):
        q = element_quality(_right_triangle(), criteria="aspect")
        assert q[0] == pytest.approx(np.sqrt(3.0) / 2.0, rel=1e-12)

    def test_inverted_scores_zero(self):
        nodes = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        mesh = Mesh(nodes, np.array([[0, 1, 2]], dtype=int), dim=2)
        assert signed_element_areas(mesh)[0] < 0
        assert element_quality(mesh)[0] == 0.0

    def test_unknown_criteria_raises(self):
        with pytest.raises(ValueError, match="unknown criteria"):
            element_quality(_equilateral(), criteria="skew")

    def test_quality_criterion_on_structured_tris(self):
        mesh = split_quads_to_tri3(rectangle_mesh(1.0, 1.0, 4, 4))
        done, err = quality_criterion(mesh, quality=0.7, ratio=0.5)
        assert done
        assert err.shape == (len(mesh.elements),)
        assert np.all(err >= 0.0)


class TestSplitAndPerturb:
    def test_split_quads_doubles_elements_preserves_area(self):
        q = rectangle_mesh(2.0, 1.0, 4, 2)
        t = split_quads_to_tri3(q)
        assert len(t.elements) == 2 * len(q.elements)
        assert _total_area(t) == pytest.approx(2.0, rel=1e-12)

    def test_split_already_triangles_is_copy(self):
        t0 = split_quads_to_tri3(rectangle_mesh(1.0, 1.0, 2, 2))
        t1 = split_quads_to_tri3(t0)
        assert t1.elements.shape == t0.elements.shape
        np.testing.assert_array_equal(t1.elements, t0.elements)

    def test_perturb_keeps_boundary_and_area_sign(self):
        mesh = split_quads_to_tri3(rectangle_mesh(1.0, 1.0, 6, 6))
        boundary = mesh.compute_boundary_mask(store_as=None)
        moved = perturb_interior_nodes(mesh, amplitude=0.15, rng=0)
        np.testing.assert_allclose(moved.nodes[boundary], mesh.nodes[boundary])
        assert np.all(signed_element_areas(moved) > 0.0)


class TestZZ1:
    def test_zero_on_uniform_tension(self):
        mesh = split_quads_to_tri3(rectangle_mesh(2.0, 0.5, 8, 2))
        mat = Material(E=1000.0, nu=0.3)
        D = D_plane_stress(mat)
        fs = FESystem(mesh, Tri3PlaneStress(), sparse=False)
        fs.assemble_stiffness(D)
        left = mesh.nodes_on_line(0, 0.0)
        right = mesh.nodes_on_line(0, 2.0)
        fs.fix_dofs(left, [0])
        mid_left = left[np.argmin(np.abs(mesh.nodes[left, 1] - 0.25))]
        fs.fix_dofs([mid_left], [1])
        right_sorted = right[np.argsort(mesh.nodes[right, 1])]
        pairs = [
            (right_sorted[i], right_sorted[i + 1])
            for i in range(len(right_sorted) - 1)
        ]
        fs.add_consistent_edge_load(pairs, 0, traction=2000.0, thickness=1.0)
        U = fs.solve_static()
        err, err_e = zz1_error(mesh, Tri3PlaneStress(), D, U)
        assert err < 1e-10
        assert np.max(err_e) < 1e-10

    def test_positive_on_l_shape_bending(self):
        mesh = _l_shape()
        mat = Material(E=1000.0, nu=0.3)
        D = D_plane_stress(mat)
        fs = FESystem(mesh, Tri3PlaneStress(), sparse=False)
        fs.assemble_stiffness(D)
        left = mesh.nodes_on_line(0, 0.0)
        fs.fix_dofs(left, [0, 1])
        top = mesh.nodes_on_line(1, 2.0)
        fs.add_nodal_force(top, 0, 200.0)
        U = fs.solve_static()
        err, err_e = zz1_error(mesh, Tri3PlaneStress(), D, U)
        assert err > 0.0
        assert err_e.shape == (len(mesh.elements),)
        assert np.all(err_e >= 0.0)


class TestOptimizeMesh:
    def test_quality_loop_raises_mean_quality(self):
        mesh0 = perturb_interior_nodes(
            split_quads_to_tri3(rectangle_mesh(1.0, 1.0, 5, 5)),
            amplitude=0.28,
            rng=1,
        )
        q0 = float(element_quality(mesh0).mean())
        mesh1, hist = optimize_mesh(
            mesh0,
            make_quality_criterion(quality=0.85, ratio=0.9),
            max_iter=6,
            fraction=0.35,
        )
        q1 = float(element_quality(mesh1).mean())
        assert hist[0]["n_elements"] >= 1
        assert len(mesh1.elements) >= len(mesh0.elements)
        assert q1 >= q0 - 1e-12
        assert _total_area(mesh1) == pytest.approx(_total_area(mesh0), rel=1e-10)
        assert len(mesh1.elements) < 8 * len(mesh0.elements)

    def test_already_good_mesh_does_not_refine(self):
        mesh0 = split_quads_to_tri3(rectangle_mesh(1.0, 1.0, 3, 3))
        mesh1, hist = optimize_mesh(
            mesh0, make_quality_criterion(quality=0.5, ratio=0.5), max_iter=4
        )
        assert len(hist) == 1
        assert hist[0]["converged"]
        assert len(mesh1.elements) == len(mesh0.elements)

    def test_zz1_loop_refines_l_shape(self):
        mesh0 = _l_shape()
        mat = Material(E=210e9, nu=0.3)
        D = D_plane_stress(mat)

        def setup(fs, mesh):
            fs.fix_dofs(mesh.nodes_on_line(0, 0.0), [0, 1])
            top = mesh.nodes_on_line(1, 2.0)
            fs.add_nodal_force(top, 0, 1.0e4)

        mesh1, hist = optimize_mesh(
            mesh0,
            make_zz1_criterion(setup, D, threshold=1e-12),
            max_iter=2,
            fraction=0.3,
        )
        assert hist[-1]["n_elements"] > hist[0]["n_elements"]
        assert _total_area(mesh1) == pytest.approx(_total_area(mesh0), rel=1e-9)
        # smallest element should shrink (refinement at the corner)
        assert float(element_areas(mesh1).min()) < float(element_areas(mesh0).min())

    def test_criterion_length_mismatch_raises(self):
        mesh = split_quads_to_tri3(rectangle_mesh(1.0, 1.0, 2, 2))

        def bad(m):
            return False, np.array([1.0])

        with pytest.raises(ValueError, match="error_e length"):
            optimize_mesh(mesh, bad, max_iter=1)
