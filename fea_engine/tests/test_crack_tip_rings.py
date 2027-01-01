# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Rings of elements around a crack tip: geometry, accuracy of K in opening and mixed mode, turned crack, second tip, refusals."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fea_engine import D_plane_stress, FESystem, Material, crack_tip_rings, slit_rectangle_mesh, to_quadratic_mesh
from fea_engine.elements import Quad4PlaneStress, Quad8PlaneStress, Tri3PlaneStress, Tri6PlaneStress
from fea_engine.fracture import fracture_parameters
from fea_engine.fracture_assessment import k_centre_crack, k_edge_crack
from fea_engine.mesh import Mesh

ELEMENT = {3: Tri3PlaneStress(), 4: Quad4PlaneStress(), 6: Tri6PlaneStress(), 8: Quad8PlaneStress()}
D = D_plane_stress(Material(E=1.0, nu=0.3, rho=1.0))


def area(nodes, elements):
    x = nodes[elements]; y = np.roll(x, -1, axis=1)
    return 0.5 * (x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]).sum(axis=1)


def triangles(e):
    return np.vstack([e[:, [0, 1, 2]], e[:, [0, 2, 3]]])


def solve(nodes, elements, fixed, values, F):
    I, J, V = [], [], []
    for c in elements:
        k, d = ELEMENT[len(c)].stiffness(nodes[c], D, 1.0), np.stack([2 * c, 2 * c + 1], axis=1).ravel()
        I.append(np.repeat(d, len(d))); J.append(np.tile(d, len(d))); V.append(k.ravel())
    n = 2 * len(nodes)
    K = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(n, n))
    free, U = np.setdiff1d(np.arange(n), fixed), np.zeros(n)
    U[fixed] = values
    U[free] = spla.spsolve(K[free][:, free].tocsc(), (F - K @ U)[free])
    return U


def strip(nodes, elements, tip, r, centre, H=6.0):
    """K of a strip of width 1 in unit tension with a crack from the left: half of a centre-cracked plate, or an edge crack."""
    F = np.zeros(2 * len(nodes))
    for y, sign in ((H / 2, 1.0), (-H / 2, -1.0)):
        i = np.flatnonzero(np.isclose(nodes[:, 1], y)); i = i[np.argsort(nodes[i, 0])]
        for k in range(0, len(i) - 2, 2):
            F[2 * i[k:k + 3] + 1] += sign * (nodes[i[k + 2], 0] - nodes[i[k], 0]) * np.array([1, 4, 1]) / 6
    low = np.flatnonzero(np.isclose(nodes[:, 1], -H / 2)); p, q = low[nodes[low, 0].argmin()], low[nodes[low, 0].argmax()]
    fixed = np.r_[2 * np.flatnonzero(np.isclose(nodes[:, 0], 0)), 2 * p + 1] if centre else np.array([2 * p, 2 * p + 1, 2 * q + 1])
    U = solve(nodes, elements, fixed, 0.0, F)
    return fracture_parameters(nodes, elements, U, tip, E=1.0, nu=0.3, r_inner=0.4 * r, r_outer=0.9 * r)


@pytest.mark.parametrize("kind", [3, 4])
def test_geometry_of_the_new_mesh(kind):
    nodes, elements, tips = slit_rectangle_mesh(0, 1, -1, 1, 10, 20, (0, 0.4))
    elements = triangles(elements) if kind == 3 else elements
    x, e, kept = crack_tip_rings(nodes, elements, tips[0], 0.25, rings=5)
    assert e.shape[1] == kind and np.all(area(x, e) > 0) and area(x, e).sum() == pytest.approx(2.0)
    assert np.array_equal(np.unique(e), np.arange(len(x)))
    assert all(len(set(i)) == kind for i in e)                                        # no element names a node twice
    assert np.allclose(x[e[:len(kept)]], nodes[elements[kept]])                      # what is kept is not touched
    assert np.isclose(np.linalg.norm(x - tips[0], axis=1), 0).sum() == 1             # one node at the tip
    faces = x[(np.abs(x[:, 1]) < 1e-12) & (x[:, 0] < 0.4 - 1e-9)]                    # both faces carry the same points
    assert len(faces) == 2 * len(np.unique(faces[:, 0].round(12)))
    assert np.linalg.norm(x - tips[0], axis=1)[np.linalg.norm(x - tips[0], axis=1) > 0].min() < 0.1 / 5
    q, q8 = to_quadratic_mesh(x, e)
    assert np.array_equal(np.unique(q8), np.arange(len(q)))


@pytest.mark.parametrize("kind", [3, 4])
@pytest.mark.parametrize("centre", [True, False])
def test_rings_make_K_accurate_on_a_coarse_mesh(kind, centre):
    nodes, elements, tips = slit_rectangle_mesh(0, 1, -3, 3, 10, 60, (0, 0.4))
    elements = triangles(elements) if kind == 3 else elements
    exact = k_centre_crack(1.0, 0.4, 2.0) if centre else k_edge_crack(1.0, 0.4, 1.0)
    plain = strip(*to_quadratic_mesh(nodes, elements), tips[0], 0.3, centre).K_I
    x, e, _ = crack_tip_rings(nodes, elements, tips[0], 0.25)
    res = strip(*to_quadratic_mesh(x, e), tips[0], 0.2, centre)
    print(kind, centre, plain / exact - 1, res.K_I / exact - 1)
    assert abs(plain / exact - 1) > 0.005
    assert res.K_I == pytest.approx(exact, rel=0.001 if centre else 0.005)            # edge crack: the formula itself is good to 0.5%
    assert abs(res.K_II) < 2e-3 * res.K_I


@pytest.mark.parametrize("angle", [0.0, 0.7, -2.5])
def test_mixed_mode_and_turned_crack(angle):
    """Displacements of the exact near field on the outline: K_I = 2, K_II = -0.8."""
    nodes, elements, tips = slit_rectangle_mesh(-1, 1, -1, 1, 8, 8, (-1.0, 0.0))
    c, s = np.cos(angle), np.sin(angle); R = np.array([[c, -s], [s, c]])
    x, e, _ = crack_tip_rings(nodes @ R.T, elements, [0.0, 0.0], 0.6, rings=8)
    x, e = to_quadratic_mesh(x, e)
    lower = np.zeros(len(x), bool); local = x @ R
    lower[e[local[e].mean(axis=1)[:, 1] < 0].ravel()] = True
    edge = np.flatnonzero(np.isclose(np.abs(local).max(axis=1), 1.0))
    r, th = np.hypot(*local[edge].T), np.arctan2(*local[edge].T[::-1])
    th[(np.abs(local[edge, 1]) < 1e-12) & (local[edge, 0] < 0) & lower[edge]] = -np.pi
    k, f = (3 - 0.3) / 1.3, 1.3 * np.sqrt(r / (2 * np.pi)); a, b, t = 2.0, -0.8, th / 2
    u = np.stack([f * (a * np.cos(t) * (k - np.cos(th)) + b * np.sin(t) * (k + 2 + np.cos(th))),
                  f * (a * np.sin(t) * (k - np.cos(th)) - b * np.cos(t) * (k - 2 + np.cos(th)))], axis=1) @ R.T
    U = solve(x, e, np.stack([2 * edge, 2 * edge + 1], axis=1).ravel(), u.ravel(), np.zeros(2 * len(x)))
    res = fracture_parameters(x, e, U, [0.0, 0.0], E=1.0, nu=0.3, angle=angle, r_inner=0.2, r_outer=0.5)
    assert res.K_I == pytest.approx(2.0, rel=1e-3) and res.K_II == pytest.approx(-0.8, rel=2e-3)
    assert res.consistency < 2e-3


def test_both_tips_of_one_crack():
    nodes, elements, tips = slit_rectangle_mesh(-1, 1, -1, 1, 20, 20, (-0.4, 0.4))
    x, e, kept = crack_tip_rings(nodes, elements, tips[0], 0.25)
    label = np.arange(len(elements))[kept]
    x, e, kept = crack_tip_rings(x, e, tips[1], 0.25)
    assert area(x, e).sum() == pytest.approx(4.0) and np.all(area(x, e) > 0)
    old = np.flatnonzero(kept < len(label))                                            # elements of the first mesh that are still there
    assert np.allclose(x[e[old]], nodes[elements[label[kept[old]]]])


def test_the_same_K_with_the_solver_of_the_package():
    """FESystem adds element matrices by index: an element that names a node twice would lose stiffness."""
    nodes, elements, tips = slit_rectangle_mesh(0, 1, -1.5, 1.5, 10, 30, (0, 0.4))
    x, e, _ = crack_tip_rings(nodes, elements, tips[0], 0.25)
    x, e = to_quadratic_mesh(x, e)
    low, top = np.flatnonzero(np.isclose(x[:, 1], -1.5)), np.flatnonzero(np.isclose(x[:, 1], 1.5))
    s = FESystem(Mesh(nodes=x, elements=e, dim=2), Quad8PlaneStress(), thickness=1.0)
    s.assemble_stiffness(D, thickness=1.0)
    s.fix_dofs(low, [0, 1]); s.add_nodal_force(top, dof_index=1, total_force=1.0)
    F = np.zeros(2 * len(x)); F[2 * top + 1] = 1.0 / len(top)
    U = solve(x, e, np.r_[2 * low, 2 * low + 1], 0.0, F)
    assert np.allclose(s.solve_static(), U, rtol=1e-8, atol=1e-10)


def test_refusals():
    nodes, elements, tips = slit_rectangle_mesh(0, 1, -1, 1, 10, 20, (0, 0.4))
    for args, text in (((nodes, elements, [0.41, 0.0], 0.25), "must be a node"), ((nodes, elements, [0.7, 0.3], 0.25), "no free edge"), ((*to_quadratic_mesh(nodes, elements), tips[0], 0.25), "Quad4 or Tri3")):
        with pytest.raises(ValueError, match=text):
            crack_tip_rings(*args)
    with pytest.raises(ValueError):
        crack_tip_rings(nodes, elements, tips[0], 0.25, rings=1)
    nodes, elements, tips = slit_rectangle_mesh(-1, 1, -1, 1, 20, 20, (-0.3, 0.3))
    with pytest.raises(ValueError, match="change radius|do not match"):                 # reaches beyond the other tip
        crack_tip_rings(nodes, elements, tips[0], 0.7)
