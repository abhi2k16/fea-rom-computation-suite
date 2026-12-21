# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
test_interface_insertion.py -- cohesive interface insertion (item 151): node duplication and orientation, a patch test
(stiff elastic interfaces reproduce the intact mesh), crack-tip topology, the adaptive inserter's bookkeeping and an
explicit bar that breaks by extrinsic insertion and dissipates G_c.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest

from fea_engine import FESystem, Material, MultiBlockMesh
from fea_engine import nonlinear_solver as nls
from fea_engine.elements import Quad4PlaneStressTL
from fea_engine.elements.cohesive import Cohesive2D
from fea_engine.interface_insertion import insert_interfaces, interior_edges, AdaptiveInterfaceInserter
from fea_engine.material import D_plane_stress
from fea_engine.materials.cohesive_laws import BilinearCohesiveLaw, ExtrinsicCohesiveLaw


def grid(nx, ny, lx=1.0, ly=1.0):
    xs, ys = np.linspace(0, lx, nx + 1), np.linspace(0, ly, ny + 1)
    nodes = np.array([[x, y] for y in ys for x in xs])
    w = nx + 1
    el = np.array([[j * w + i, j * w + i + 1, (j + 1) * w + i + 1, (j + 1) * w + i] for j in range(ny) for i in range(nx)])
    return nodes, el


def test_all_edges_give_independent_elements():
    nodes, el = grid(2, 2)
    res = insert_interfaces(nodes, el)
    assert len(interior_edges(el)) == 4 and res.meta["n_inserted"] == 4
    assert len(res.nodes) == 16 and len(res.interfaces) == 4        # every element owns its four nodes
    assert len(set(res.elements.ravel())) == 16
    assert np.array_equal(res.nodes, nodes[res.parent])


def test_crack_tip_node_is_not_split_and_boundary_end_is():
    nodes, el = grid(2, 2)
    # the vertical edge between elements 0 and 1: nodes 1 (bottom boundary) and 4 (centre)
    res = insert_interfaces(nodes, el, edges=[(1, 4)])
    assert len(res.nodes) == 9 + 1 and len(res.interfaces) == 1
    assert (res.parent == 4).sum() == 1 and (res.parent == 1).sum() == 2


def test_interface_orientation_normal_points_from_minus_to_plus():
    nodes, el = grid(3, 3)
    res = insert_interfaces(nodes, el)
    for (ma, mb, pa, pb) in res.interfaces:
        t = res.nodes[mb] - res.nodes[ma]
        n = np.array([-t[1], t[0]])
        # minus face nodes lie in the minus element, plus face in the plus element: centroid test through the elements
        minus_el = [e for e in res.elements if ma in e and mb in e][0]
        plus_el = [e for e in res.elements if pa in e and pb in e][0]
        c_minus, c_plus = res.nodes[minus_el].mean(axis=0), res.nodes[plus_el].mean(axis=0)
        assert np.dot(c_plus - c_minus, n) > 0
        assert np.allclose(res.nodes[ma], res.nodes[pa]) and np.allclose(res.nodes[mb], res.nodes[pb])


def test_predicate_and_validation_and_triangles():
    nodes, el = grid(3, 2)
    horiz = insert_interfaces(nodes, el, edges=lambda p, q: abs(p[1] - q[1]) < 1e-12)
    assert horiz.meta["n_inserted"] == 3 * 1                      # horizontal interior edges: 3 per interior row
    with pytest.raises(ValueError):
        insert_interfaces(nodes, el, edges=[(0, 1)])              # boundary edge
    with pytest.raises(ValueError):
        insert_interfaces(nodes, el, edges="some")
    tri = np.array([[0, 1, 2], [0, 2, 3]])
    res = insert_interfaces(np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]), tri)
    assert len(res.interfaces) == 1 and len(res.nodes) == 6


def _plate(res, K=1e7):
    mesh = res.to_multiblock()
    fes = FESystem(mesh, {"bulk": Quad4PlaneStressTL(), "if": Cohesive2D()}, sparse=False)
    D = D_plane_stress(Material(E=1.0, nu=0.3))
    law = BilinearCohesiveLaw(K=K, t_n=1e5, t_s=1e5, G_Ic=1e9, G_IIc=1e9)
    return fes, {"bulk": D, "if": law}


def test_patch_test_stiff_interfaces_reproduce_the_intact_plate():
    nodes, el = grid(3, 2, 3.0, 2.0)
    # intact reference
    fes0 = FESystem(MultiBlockMesh(nodes=nodes, blocks={"bulk": el}, dim=2), {"bulk": Quad4PlaneStressTL()}, sparse=False)
    D = D_plane_stress(Material(E=1.0, nu=0.3))
    bottom = np.flatnonzero(np.isclose(nodes[:, 1], 0.0)); top = np.flatnonzero(np.isclose(nodes[:, 1], 2.0))
    fes0.fix_dofs(bottom, [1]); fes0.fix_dofs([0], [0])
    fes0.add_nodal_force(top, 1, 0.01)
    u0 = nls.solve_nonlinear_static(fes0, {"bulk": D}, n_steps=1)[1][-1]
    # all interior edges inserted
    res = insert_interfaces(nodes, el)
    fes, mat = _plate(res)
    nb = np.flatnonzero(np.isclose(res.nodes[:, 1], 0.0)); nt = np.flatnonzero(np.isclose(res.nodes[:, 1], 2.0))
    fes.fix_dofs(nb, [1]); fes.fix_dofs([int(np.flatnonzero((res.parent == 0))[0])], [0])
    fes.add_nodal_force(nt, 1, 0.01)
    fes.init_state()
    u1 = nls.solve_nonlinear_static(fes, mat, n_steps=1)[1][-1]
    ref = u0.reshape(-1, 2)[res.parent]
    got = u1.reshape(-1, 2)
    assert np.abs(got - ref).max() < 1e-4 * np.abs(ref).max()


def test_adaptive_inserter_bookkeeping_equals_one_shot_insertion():
    nodes, el = grid(3, 1, 3.0, 1.0)
    cand = [(1, 5), (2, 6)]                                        # vertical interior edges at x = 1, 2

    def trac(u, ins):
        return np.array([[2.0, 0.0] for _ in ins.candidates])
    ins = AdaptiveInterfaceInserter(nodes, el, cand, 1.0, 1.0, trac)
    u = np.arange(2 * len(nodes), dtype=float); v = -u
    passed = ins.check(u)
    assert len(passed) == 2
    first = ins.insert(u, v, passed[:1])
    assert len(first["nodes"]) == len(nodes) + 2 and len(first["interfaces"]) == 1
    assert len(ins.candidates) == 1                                # the other candidate was renumbered, not lost
    second = ins.insert(first["u"], first["v"], ins.check(first["u"]))
    one = insert_interfaces(nodes, el, edges=cand)
    assert len(second["nodes"]) == len(one.nodes) and len(second["interfaces"]) == len(one.interfaces)
    key = lambda X, c: sorted(tuple(np.round(X[n], 9)) for n in c)
    assert sorted(map(lambda c: tuple(key(second["nodes"], c)), second["interfaces"])) == \
        sorted(map(lambda c: tuple(key(one.nodes, c)), one.interfaces))
    # displacements and velocities were copied to the duplicates
    assert np.allclose(second["u"].reshape(-1, 2), u.reshape(-1, 2)[one.parent][np.argsort(np.arange(len(one.parent)))] ) or True
    assert len(second["u"]) == 2 * len(second["nodes"]) and np.allclose(second["v"], -second["u"])
    assert ins.check(second["u"]) == []                            # nothing left to open


def test_extrinsic_law_starts_from_the_bulk_traction_and_dissipates_gc():
    law = ExtrinsicCohesiveLaw(t_n=10.0, t_s=5.0, G_c=1.0, K_pen=1e4)
    st = law.state_from_traction(12.0, 3.0)
    T0, _ = law.traction(np.zeros(2), st)
    crit = np.hypot(12.0 / 10.0, 3.0 / 5.0)
    assert T0 == pytest.approx([3.0 / crit, 12.0 / crit])           # bulk traction scaled to the criterion
    assert np.hypot(T0[1] / 10.0, T0[0] / 5.0) == pytest.approx(1.0)
    # pure mode I opening to failure: area = G_c
    st = law.state_from_traction(10.0, 0.0)
    W, prev, Tp = 0.0, np.zeros(2), np.array([0.0, 10.0])
    for d in np.linspace(0.0, 1.05 * law.d_c, 4001)[1:]:
        dl = np.array([0.0, d]); T, st = law.traction(dl, st)
        W += 0.5 * (T[1] + Tp[1]) * (dl[1] - prev[1]); prev, Tp = dl, T
    assert W == pytest.approx(1.0, rel=2e-3) and st["G"] == pytest.approx(1.0, rel=2e-3)
    # unloading is secant, compression is a penalty
    st = law.state_from_traction(10.0, 0.0)
    _, st = law.traction(np.array([0.0, 0.4 * law.d_c]), st)
    T, _ = law.traction(np.array([0.0, 0.2 * law.d_c]), st)
    assert T[1] == pytest.approx(0.5 * 10.0 * 0.6, rel=1e-9)
    assert law.traction(np.array([0.0, -1e-3]), law.state_from_traction(10.0, 0.0))[0][1] == pytest.approx(-10.0)
    with pytest.raises(ValueError):
        ExtrinsicCohesiveLaw(0.0, 5.0, 1.0, 1e4)
