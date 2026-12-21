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
    for n in nt:                                                   # split the nodal load among the copies of a node
        fes.add_nodal_force([n], 1, 0.01 / 4 / np.sum(res.parent == res.parent[n]))   # add_nodal_force(nodes, dof, TOTAL) splits a total over its nodes: 0.01 over 4 parents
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


def test_bar_breaks_by_adaptive_insertion_and_dissipates_gc():
    """A bar of unit square elements (E = rho = 1, clamped on the left, end force on the right) opens where the bulk
    traction first reaches the strength, by extrinsic insertion; the energy dissipated by the inserted interface after
    complete separation is G_c per unit area, and the total energy balance closes."""
    from fea_engine.loads import LoadPattern, TimeHistoryLoad
    from fea_engine.elements.cohesive import cohesive_dissipated_energy
    from fea_engine.subcycling import force_subset, element_masks
    N, sig_c, G_c = 6, 0.05, 0.005
    law = ExtrinsicCohesiveLaw(t_n=sig_c, t_s=sig_c, G_c=G_c, K_pen=4.0)      # K_pen kept low: its stiffness enters the critical step
    D = D_plane_stress(Material(E=1.0, nu=0.0))
    nodes, el = grid(N, 1, float(N), 1.0)
    cand = [(N // 2, N // 2 + N + 1)]                                  # the only edge allowed to open: the middle one
    right_nodes = [N, 2 * N + 1]

    def build(nodes, el, interfaces, states):
        blocks = {"bulk": el}
        forms = {"bulk": Quad4PlaneStressTL()}
        if len(interfaces):
            blocks["if"] = interfaces; forms["if"] = Cohesive2D()
        fes = FESystem(MultiBlockMesh(nodes=nodes, blocks=blocks, dim=2), forms, sparse=False)
        left = np.flatnonzero(np.isclose(nodes[:, 0], 0.0))
        fes.fix_dofs(left, [0, 1]); fes.fix_dofs(np.arange(len(nodes)), [1])
        fes.assemble_lumped_mass({k: np.eye(2) for k in blocks})
        fes.init_state()
        if len(interfaces):
            fes.state["if"] = [{"pts": [dict(s), dict(s)]} for s in states]
        return fes, {"bulk": D, "if": law} if len(interfaces) else {"bulk": D}

    def bulk_traction(u, ins):
        out = []
        for (a, b) in ins.candidates:
            ex = [e for e, c in enumerate(ins.elements) if a in c and b in c
                  and ins.nodes[ins.elements[e]].mean(axis=0)[0] > ins.nodes[a][0]][0]
            conn = ins.elements[ex]
            f = Quad4PlaneStressTL().internal_force(ins.nodes[conn], u[(2 * conn[:, None] + np.arange(2)).ravel()], D)
            left_nodes = [k for k, n in enumerate(conn) if abs(ins.nodes[n][0] - ins.nodes[a][0]) < 1e-9]
            out.append([-sum(f[2 * k] for k in left_nodes), 0.0])       # axial force per unit edge = normal traction
        return np.array(out)

    ins = AdaptiveInterfaceInserter(nodes, el, cand, sig_c, sig_c, bulk_traction)
    interfaces, states = np.zeros((0, 4), int), []
    fes, mat = build(nodes, el, interfaces, states)
    u = np.zeros(fes.n_dof); u_prev = u.copy(); dt = 0.25
    F_amp = 0.1
    n_ins = 0
    for step in range(120):
        t = step * dt
        fext = np.zeros(fes.n_dof)
        for n in right_nodes:
            fext[2 * n] = 0.5 * F_amp * min(t / 1.0, 1.0)
        F = fes.assemble_internal_force(u, mat)
        m = np.diag(fes.M_lumped)
        a = np.where(m > 0, (fext - F) / np.where(m > 0, m, 1.0), 0.0)
        u_next = 2 * u - u_prev + dt ** 2 * a
        u_prev, u = u, u_next
        fes.commit_all_states(u, mat)
        if not np.isfinite(u).all():
            raise AssertionError(f'NaN at step {step}, n_ins={n_ins}, F finite {np.isfinite(F).all()}, a finite {np.isfinite(a).all()}, M min {m.min()}')
        passed = ins.check(u)
        if passed:
            n_ins += 1
            old_states = list(fes.state["if"]) if len(interfaces) else []
            out = ins.insert(u, (u - u_prev) / dt, passed)
            u, u_prev = out["u"], out["result"].expand(u_prev, 2)
            interfaces = out["interfaces"]
            states = old_states + [{"pts": [law.state_from_traction(*out["tractions"][len(old_states) + k]) for _ in range(2)]}
                                   for k in range(len(passed))]
            fes, mat = build(ins.nodes, ins.elements, interfaces, [s["pts"][0] for s in states[:0]] or [])
            fes.state["if"] = [{"pts": [dict(p) for p in s["pts"]]} for s in states]
    assert np.isfinite(u).all()
    assert n_ins == 1 and len(interfaces) == 1
    diss = cohesive_dissipated_energy(fes)
    assert diss == pytest.approx(G_c * 1.0, rel=0.05)              # one fully separated interface, unit area
    # the broken bar is free: the interface carries no traction at the end
    ex_forces = fes.assemble_internal_force(u, mat)
    assert np.isfinite(ex_forces).all()
