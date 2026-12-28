# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
test_pyvista_model.py -- formulation-aware displacement, beam/shell conversion, loads/supports, line probes and
iso-surfaces in fea_engine.visualization.

Skips without ``pyvista``. Geometry and DOF mapping are checked without a display; PNG screenshots use the
``display`` fixture in conftest.py.

Lines of evidence:

1. Displacement mapping: Beam2DEulerBernoulli uy -> y, Quad4MindlinPlate w -> z, Beam3DEulerBernoulli (ux, uy, uz)
   even when mesh.dim is 1; without a formulation the first mesh.dim components are still used (continuum default).
2. Cell types: 2-node meshes are VTK lines in 2-D/3-D; a 4-node shell in 3-D coordinates is a quad, not a tet; a
   tetrahedron stays a tet.
3. Loads and reactions of a plane-stress cantilever: constrained nodes are the clamped edge; translational reactions
   plus applied loads sum to zero (vertical equilibrium).
4. A line probe of the nodal x-coordinate on a box recovers x along the segment; an iso-surface of x = 1 sits on
   that plane.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest

pytest.importorskip("pyvista")

from fea_engine import (Beam2DEulerBernoulli, Beam3DEulerBernoulli, EI_beam, FESystem, Material, Mesh, Quad4MindlinPlate,
                        Quad4PlaneStress, Section, Shell4MITC, D_plane_stress)
from fea_engine.mesh import box_mesh, line_mesh, rectangle_mesh
from fea_engine.visualization import pyvista_glyphs as vg
from fea_engine.visualization import pyvista_plot as vp
from fea_engine.visualization import pyvista_probes as pr


def _cantilever(nx=16, ny=4):
    mat = Material(E=210e9, nu=0.3, rho=7800.0)
    m = rectangle_mesh(4.0, 1.0, nx, ny)
    s = FESystem(m, Quad4PlaneStress(), thickness=0.1)
    s.assemble_stiffness(D_plane_stress(mat))
    left = m.nodes_on_line(0, 0.0)
    s.fix_dofs(left, [0, 1])
    tip = np.where(np.abs(m.nodes[:, 0] - 4.0) < 1e-9)[0]
    s.add_nodal_force(tip, 1, -1.0e4)
    return m, s, s.solve_static()


class TestFormulationDisplacement:
    def test_continuum_default_unchanged(self):
        m = rectangle_mesh(1.0, 1.0, 2, 2)
        n = len(m.nodes)
        U = np.random.RandomState(1).rand(2 * n)
        v = vp.displacement_vectors(m, U)
        assert v.shape == (n, 3) and np.allclose(v[:, 0], U[0::2]) and np.all(v[:, 2] == 0.0)

    def test_beam2d_euler_uy_goes_to_y(self):
        m = line_mesh(1.0, 4)
        n = len(m.nodes)
        uy = 0.02 * np.linspace(0.0, 1.0, n) ** 2
        U = np.zeros(2 * n)
        U[0::2] = uy
        v = vp.displacement_vectors(m, U, formulation=Beam2DEulerBernoulli())
        assert np.allclose(v[:, 0], 0.0) and np.allclose(v[:, 1], uy) and np.allclose(v[:, 2], 0.0)
        v0 = vp.displacement_vectors(m, U)
        assert np.allclose(v0[:, 0], uy) and np.allclose(v0[:, 1], 0.0)

    def test_plate_w_goes_to_z(self):
        m = rectangle_mesh(1.0, 1.0, 2, 2)
        n = len(m.nodes)
        U = np.zeros((n, 3))
        U[:, 0] = 0.015
        v = vp.displacement_vectors(m, U.ravel(), formulation=Quad4MindlinPlate())
        assert np.allclose(v[:, :2], 0.0) and np.allclose(v[:, 2], 0.015)

    def test_beam3d_keeps_three_translations(self):
        m = Mesh(nodes=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), elements=np.array([[0, 1]]), dim=1)
        U = np.zeros(12)
        U[6:9] = (0.1, 0.2, 0.3)
        v = vp.displacement_vectors(m, U, formulation=Beam3DEulerBernoulli())
        assert np.allclose(v[0], 0.0) and np.allclose(v[1], (0.1, 0.2, 0.3))
        assert np.allclose(vp.displacement_vectors(m, U)[1, 0], 0.1)
        assert np.allclose(vp.displacement_vectors(m, U)[1, 1:], 0.0)

    def test_fesystem_is_accepted(self):
        m = line_mesh(1.0, 8)
        mat, sec = Material(E=210e9, nu=0.3, rho=7800.0), Section(A=1e-3, I=1e-8)
        s = FESystem(m, Beam2DEulerBernoulli())
        s.assemble_stiffness(EI_beam(mat, sec))
        s.fix_dofs([0], [0, 1])
        s.add_nodal_force([len(m.nodes) - 1], 0, -100.0)
        U = s.solve_static()
        v = vp.displacement_vectors(s, U)
        assert v[0, 1] == 0.0 and v[-1, 1] < 0.0 and np.allclose(v[:, 0], 0.0)
        ref = -100.0 * 1.0 ** 3 / (3 * mat.E * sec.I)
        assert np.isclose(U[2 * (len(m.nodes) - 1)], ref, rtol=1e-6)


class TestCellTypes:
    def test_line_in_plane(self):
        m = Mesh(nodes=np.array([[0.0, 0.0], [1.0, 0.5]]), elements=np.array([[0, 1]]), dim=2)
        g = vp.to_pyvista(m)
        assert set(g.celltypes) == {3} and g.n_cells == 1

    def test_shell_quad_is_not_a_tet(self):
        m2 = rectangle_mesh(1.0, 0.2, 2, 1)
        m = Mesh(nodes=np.column_stack([m2.nodes, np.zeros(len(m2.nodes))]), elements=m2.elements, dim=3)
        g = vp.to_pyvista(m, formulation=Shell4MITC())
        assert set(g.celltypes) == {9} and g.n_cells == len(m.elements)
        g2 = vp.to_pyvista(m)
        assert set(g2.celltypes) == {9}

    def test_tet4_stays_a_tet(self):
        m = Mesh(nodes=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]]),
                 elements=np.array([[0, 1, 2, 3]]), dim=3)
        g = vp.to_pyvista(m)
        assert set(g.celltypes) == {10}
        assert np.isclose(g.compute_cell_sizes()["Volume"][0], 1.0 / 6.0)


class TestLoadsAndSupports:
    def test_clamped_edge_and_vertical_equilibrium(self):
        m, s, U = _cantilever()
        left = set(m.nodes_on_line(0, 0.0))
        assert set(vg.constrained_node_ids(s)) == left
        F = vg.nodal_force_vectors(s)
        R = vg.nodal_reaction_vectors(s, U)
        assert np.isclose(F[:, 1].sum(), -1.0e4)
        assert np.isclose(R[:, 1].sum() + F[:, 1].sum(), 0.0, atol=1e-6)
        assert np.allclose(F[:, 0], 0.0) and np.allclose(R[list(left), 0].sum() + F[:, 0].sum(), 0.0, atol=1e-6)


class TestProbeAndIsosurface:
    def test_line_probe_recovers_linear_x(self):
        m = box_mesh(2.0, 1.0, 1.0, 8, 4, 4)
        data = pr.sample_over_line(m, m.nodes[:, 0], (0.0, 0.5, 0.5), (2.0, 0.5, 0.5), n_samples=21)
        assert data["points"].shape == (21, 3)
        assert np.isclose(data["length"], 2.0)
        assert np.allclose(data["values"], data["points"][:, 0], atol=1e-6)
        assert np.allclose(data["distance"], np.linspace(0.0, 2.0, 21), atol=1e-6)

    def test_isosurface_of_x_is_the_cross_section(self):
        m = box_mesh(2.0, 1.0, 1.0, 8, 4, 4)
        iso = pr.contour_field(m, m.nodes[:, 0], 1.0)
        assert iso.n_cells > 0
        assert np.allclose(iso.points[:, 0], 1.0, atol=1e-6)
        assert np.isclose(iso.compute_cell_sizes()["Area"].sum(), 1.0, rtol=0.08)

    def test_empty_iso_values_rejected(self):
        m = box_mesh(1.0, 1.0, 1.0, 2, 2, 2)
        with pytest.raises(ValueError, match="iso-level"):
            pr.contour_field(m, m.nodes[:, 0], [])
        with pytest.raises(ValueError, match="n_samples"):
            pr.sample_over_line(m, m.nodes[:, 0], (0, 0, 0), (1, 0, 0), n_samples=1)


class TestScreenshots:
    def test_model_and_beam_screenshots(self, tmp_path, display):
        m, s, U = _cantilever()
        out = tmp_path / "model.png"
        vg.plot_model(s, U=U, field=s.von_mises(U), component="von_mises", scale="auto", screenshot=out, show=False)
        from PIL import Image
        img = np.asarray(Image.open(out).convert("RGB"))
        assert img.size > 0 and len(np.unique(img.reshape(-1, 3), axis=0)) > 20

        beam = line_mesh(1.0, 10)
        mat, sec = Material(E=210e9, nu=0.3, rho=7800.0), Section(A=1e-3, I=1e-8)
        fs = FESystem(beam, Beam2DEulerBernoulli())
        fs.assemble_stiffness(EI_beam(mat, sec))
        fs.fix_dofs([0], [0, 1])
        fs.add_nodal_force([len(beam.nodes) - 1], 0, -50.0)
        Ub = fs.solve_static()
        outb = tmp_path / "beam.png"
        vp.plot_deformed(fs, Ub, scale="auto", screenshot=outb, show=False, window_size=(900, 400))
        imgb = np.asarray(Image.open(outb).convert("RGB"))
        assert imgb.size > 0 and len(np.unique(imgb.reshape(-1, 3), axis=0)) > 10

    def test_isosurface_screenshot(self, tmp_path, display):
        m = box_mesh(2.0, 1.0, 1.0, 6, 3, 3)
        out = tmp_path / "iso.png"
        pr.plot_isosurface(m, m.nodes[:, 0], [0.7, 1.3], screenshot=out, show=False)
        from PIL import Image
        img = np.asarray(Image.open(out).convert("RGB"))
        assert img.size > 0 and len(np.unique(img.reshape(-1, 3), axis=0)) > 10


def test_line_through_a_hole_gives_nan_inside_it():
    from fea_engine.mesh import box_with_hole_mesh
    from fea_engine.visualization import sample_over_line
    m = box_with_hole_mesh(2.0, 1.0, 0.4, 0.5, 4, 6, 2)
    out = sample_over_line(m, m.nodes[:, 0], (-1.9, 0.01, 0.25), (1.9, 0.01, 0.25), n_samples=39)
    x = -1.9 + out["distance"]
    assert np.isnan(out["values"][abs(x) < 0.35]).all()
    np.testing.assert_allclose(out["values"][abs(x) > 0.45], x[abs(x) > 0.45], atol=1e-6)
