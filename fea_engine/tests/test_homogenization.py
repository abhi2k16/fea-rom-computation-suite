# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Effective stiffness of unit cells: exact laminates, published results, bounds, averages."""
import numpy as np
import pytest

from fea_engine.homogenization import (UnitCell, engineering_constants, fibre_cell_mesh, hashin_shtrikman, laminate_stiffness,
                                       orthotropic_solid, voigt_reuss)
from fea_engine.material import D_plane_stress, D_solid3d, Material
from fea_engine.mesh import box_mesh, rectangle_mesh

EPOXY = Material(3.5, 0.35)
CARBON = (230.0, 15.0, 12.0, 14.0, 11.0, 5.0, 0.20, 0.25, 0.30)


@pytest.mark.parametrize("axis,order", [("x", [0, 1, 2]), ("y", [1, 2, 0]), ("z", [2, 0, 1])])
def test_material_axes_and_engineering_constants(axis, order):
    C = orthotropic_solid(*CARBON, axis)
    assert (1 / np.diag(np.linalg.inv(C)))[order] == pytest.approx(CARBON[:3])
    c = engineering_constants(C, axis)
    assert [c[k] for k in ("E1", "E2", "E3", "G12", "G13", "G23", "nu12", "nu13", "nu23")] == pytest.approx(CARBON)
    assert c["coupling"] < 1e-12
    iso = orthotropic_solid(10, 10, 10, *(3 * [10 / 2.6]), 0.3, 0.3, 0.3, axis)
    assert np.allclose(iso, D_solid3d(Material(10, 0.3)))


@pytest.mark.parametrize("normal,mesh", [("x", rectangle_mesh(1, 1, 10, 3)), ("y", rectangle_mesh(1, 1, 3, 10)),
                                         ("x", box_mesh(1, 1, 1, 10, 2, 2)), ("z", box_mesh(1, 1, 1, 2, 2, 10))])
def test_layered_cell_gives_the_exact_laminate(normal, mesh):
    fibre = orthotropic_solid(*CARBON, "z")
    phase = (mesh.nodes[mesh.elements].mean(axis=1)[:, "xyz".index(normal)] < 0.3).astype(int)
    C = UnitCell(mesh, [EPOXY, fibre], phase).solve()
    assert np.allclose(C, laminate_stiffness([0.7, 0.3], [EPOXY, fibre], normal), atol=1e-9 * C.max())


@pytest.mark.parametrize("bc", ["periodic", "displacement", "traction"])
def test_homogeneous_cell_returns_the_material(bc):
    C = orthotropic_solid(*CARBON, "y")
    for mesh in (rectangle_mesh(2, 1, 3, 2), box_mesh(1, 2, 1, 2, 2, 3)):
        assert np.allclose(UnitCell(mesh, C).solve(bc), C, atol=1e-8 * C.max())
    m = UnitCell(rectangle_mesh(1, 1, 2, 2), EPOXY, kind="plane stress")
    assert np.allclose(m.solve(bc), D_plane_stress(EPOXY))


# square array of circular holes (radius a in a 2 x 2 cell, E = 1, nu = 0.3, plane stress): E, nu, G by boundary elements,
# Table 1 of Qin (2018) Sci. Eng. Compos. Mater. 25:143.  a = 0.4: finite-element row of the same table (0.7224), the
# boundary-element entry 0.7244 does not fit the other digits.
@pytest.mark.parametrize("a,E,nu,G", [(0.2, 0.9139, 0.3010, 0.3481), (0.4, 0.7224, 0.2867, 0.2483), (0.6, 0.5117, 0.2365, 0.1245),
                                      (0.8, 0.3000, 0.1506, 0.0341)])
def test_square_array_of_holes_matches_published_values(a, E, nu, G):
    mesh, _ = fibre_cell_mesh(np.pi * a * a / 4, "square", h=0.06 / a, hole=True)
    S = np.linalg.inv(UnitCell(mesh, Material(1.0, 0.3), kind="plane stress").solve())
    assert (1 / S[0, 0], -S[0, 1] / S[0, 0], 1 / S[2, 2]) == pytest.approx((E, nu, G), abs=2.5e-4)


def test_boundary_conditions_are_ordered_and_within_the_bounds():
    fibre = orthotropic_solid(*CARBON, "z")
    mesh, phase = fibre_cell_mesh(0.55, "square", h=0.2)
    cell = UnitCell(mesh, [EPOXY, fibre], phase)
    assert cell.fractions == pytest.approx([0.45, 0.55])
    voigt, reuss = voigt_reuss([0.45, 0.55], [EPOXY, fibre])
    C = [reuss] + [cell.solve(b) for b in ("traction", "periodic", "displacement")] + [voigt]
    for low, high in zip(C[:-1], C[1:]):
        assert np.linalg.eigvalsh(high - low)[0] > -1e-9 * voigt.max()
    assert C[3][3, 3] > 1.02 * C[1][3, 3]                                      # and they do differ


def test_hexagonal_packing_is_transversely_isotropic_for_all_fractions():
    glass = Material(80.0, 0.2)
    for f in (0.1, 0.5, 0.85):
        mesh, phase = fibre_cell_mesh(f, "hexagonal", h=0.25)
        c = engineering_constants(UnitCell(mesh, [EPOXY, glass], phase).solve())
        assert c["E2"] == pytest.approx(c["E3"], rel=2e-3) and c["G12"] == pytest.approx(c["G13"], rel=2e-3)
        assert c["G23"] == pytest.approx(c["E2"] / (2 * (1 + c["nu23"])), rel=2e-3)
        assert c["E1"] == pytest.approx(f * 80 + (1 - f) * 3.5, rel=2e-3)


def test_averages_and_local_fields():
    mesh, phase = fibre_cell_mesh(0.5, "hexagonal", h=0.3)
    cell = UnitCell(mesh, [EPOXY, orthotropic_solid(*CARBON, "z")], phase)
    C = cell.solve()
    E = np.array([1.0, -0.5, 0.3, 0.8, -0.4, 0.6])
    r, vol = cell.fields(strain=E), cell.w.sum(axis=1)
    assert np.allclose(vol @ r["stress"] / cell.volume, C @ E) and np.allclose(vol @ r["strain"] / cell.volume, E)
    e = (cell.B @ r["u"].ravel()).reshape(cell.w.shape + (6,))
    e = np.einsum("eq,eqi->ei", cell.w, e) / vol[:, None]
    assert np.allclose(np.delete(e, 2, 1), np.delete(r["strain"], 2, 1))      # eps_zz does not come from u in a 2-D cell
    s = cell.fields(stress=[0, 1.0, 0, 0, 0, 0])["stress"]
    assert np.allclose(vol @ s / cell.volume, [0, 1, 0, 0, 0, 0], atol=1e-9)


def test_sphere_in_a_cube_respects_the_hashin_shtrikman_bounds():
    a, b = Material(1.0, 0.3), Material(10.0, 0.2)
    mesh = box_mesh(1, 1, 1, 8, 8, 8)
    phase = (np.linalg.norm(mesh.nodes[mesh.elements].mean(axis=1) - 0.5, axis=1) < 0.36).astype(int)
    cell = UnitCell(mesh, [a, b], phase)
    C = cell.solve()
    (Kl, Kh), (Gl, Gh) = hashin_shtrikman(cell.fractions[1], a, b)
    assert Kl <= C[:3, :3].sum() / 9 <= Kh
    assert Gl <= 0.6 * C[3, 3] + 0.2 * (C[0, 0] - C[0, 1]) <= Gh                # average over directions of a cubic material
    assert np.allclose([C[1, 1], C[2, 2], C[4, 4]], [C[0, 0], C[0, 0], C[3, 3]])


def test_input_checks():
    mesh, phase = fibre_cell_mesh(0.3, "square", h=0.4, hole=True)
    with pytest.raises(ValueError):
        UnitCell(mesh, EPOXY).solve("traction")                               # holes
    with pytest.raises(ValueError):
        fibre_cell_mesh(0.8, "square")
    nodes = rectangle_mesh(1, 1, 4, 4).nodes.copy()
    nodes[(nodes[:, 0] == 1) & (nodes[:, 1] == 0.5), 1] = 0.55
    with pytest.raises(ValueError):
        UnitCell((nodes, rectangle_mesh(1, 1, 4, 4).elements), EPOXY).solve()   # sides do not match
    with pytest.raises(ValueError):
        UnitCell(rectangle_mesh(1, 1, 2, 2), [EPOXY], [0, 0, 0, 1])
