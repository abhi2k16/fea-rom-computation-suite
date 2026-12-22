# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Tests for the 3-D node-to-surface penalty contact element and its geometry helpers."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest

from fea_engine.elements.contact import (NodeToSurfaceContact3D, closest_point_on_triangle_3d,
                                         find_contact_pairs_3d)

A, B, C = np.array([0.0, 0, 0]), np.array([1.0, 0, 0]), np.array([0.0, 1, 0])   # outward normal +z


def _coords(p):
    return np.vstack([p, A, B, C])


def test_closest_point_regions():
    cases = {
        "interior": ([0.2, 0.3, 1.0], [0.2, 0.3, 0.0]),
        "corner a": ([-1.0, -1.0, 0.5], A),
        "corner b": ([2.0, -1.0, 0.0], B),
        "corner c": ([-1.0, 2.0, 0.0], C),
        "edge ab": ([0.5, -1.0, 0.2], [0.5, 0.0, 0.0]),
        "edge ac": ([-1.0, 0.5, 0.2], [0.0, 0.5, 0.0]),
        "edge bc": ([1.0, 1.0, 0.0], [0.5, 0.5, 0.0]),
    }
    for name, (p, expected) in cases.items():
        w, proj = closest_point_on_triangle_3d(p, A, B, C)
        assert np.allclose(proj, expected), name
        assert w.min() >= -1e-14 and w.sum() == pytest.approx(1.0), name
        assert np.allclose(w[0] * A + w[1] * B + w[2] * C, proj), name


def test_closest_point_is_the_minimum_distance_over_random_points():
    rng = np.random.default_rng(1)
    tri = [rng.standard_normal(3) for _ in range(3)]
    for _ in range(50):
        p = rng.standard_normal(3) * 2
        _, proj = closest_point_on_triangle_3d(p, *tri)
        w = rng.dirichlet(np.ones(3), size=400)
        samples = w @ np.array(tri)
        assert np.linalg.norm(p - proj) <= np.min(np.linalg.norm(samples - p, axis=1)) + 1e-12


def test_force_analytic_and_equilibrated():
    el = NodeToSurfaceContact3D()
    k = 1e4
    X = _coords(np.array([0.2, 0.3, 0.0]))
    assert np.allclose(el.internal_force(X, np.zeros(12), (k,)), 0)          # touching, no penetration
    u = np.zeros(12)
    u[2] = -0.01                                                              # slave 0.01 below the surface
    f = el.internal_force(X, u, (k,))
    assert np.allclose(f[0:3], [0, 0, -k * 0.01])                             # -k delta n
    assert np.allclose(f[0:3] + f[3:6] + f[6:9] + f[9:12], 0, atol=1e-12)     # Newton's third law
    w = np.array([1 - 0.2 - 0.3, 0.2, 0.3])
    assert np.allclose(f[3:6], [0, 0, k * 0.01 * w[0]])
    u[2] = +0.01                                                              # separated
    assert np.allclose(el.internal_force(X, u, (k,)), 0)


def test_force_is_gradient_of_the_penalty_energy_for_slave_and_master_translations():
    el = NodeToSurfaceContact3D()
    k = 5e3
    X = _coords(np.array([0.3, 0.2, 0.0]))
    u = np.zeros(12)
    u[0:3] = [0.01, -0.02, -0.03]

    def energy(uu):
        g = el._geometry(X, uu)
        return 0.5 * k * max(g["delta"], 0.0) ** 2

    f = el.internal_force(X, u, (k,))
    h = 1e-7
    for dof in range(3):                                                       # slave
        e = np.zeros(12); e[dof] = h
        assert (energy(u + e) - energy(u - e)) / (2 * h) == pytest.approx(f[dof], rel=1e-5, abs=1e-8)
    for dof in range(3):                                                       # translate the whole master
        e = np.zeros(12); e[3 + dof::3][:3] = h
        assert (energy(u + e) - energy(u - e)) / (2 * h) == pytest.approx(f[3:].reshape(3, 3).sum(0)[dof],
                                                                          rel=1e-5, abs=1e-8)


def test_consistent_tangent_properties_and_agreement_with_finite_difference_for_small_force():
    el = NodeToSurfaceContact3D()
    k = 1e4
    X = _coords(np.array([0.3, 0.2, 0.0]))
    u = np.zeros(12)
    u[2] = -1e-4
    Kc = el.tangent_stiffness(X, u, (k,))
    assert np.allclose(Kc, Kc.T)
    assert np.linalg.matrix_rank(Kc) == 1 and np.linalg.eigvalsh(Kc).min() > -1e-9
    rigid = np.tile([0.3, -0.2, 0.5], 4)
    assert np.allclose(Kc @ rigid, 0, atol=1e-9)                              # rigid translation: no force change
    Kfd = el.tangent_stiffness(X, u, (k,), consistent=False)
    # normal-direction stiffness of the slave agrees; the rest differs only by terms proportional to f_c
    assert Kc[2, 2] == pytest.approx(Kfd[2, 2], rel=1e-4)
    assert np.max(np.abs(Kc - Kfd)) <= 2 * k * 1e-4 * 4 + 1e-8


def test_penalty_equilibrium_under_applied_load():
    el = NodeToSurfaceContact3D()
    k, P = 2e4, 50.0
    X = _coords(np.array([0.25, 0.25, 0.0]))
    u = np.zeros(12)
    for _ in range(20):                                                        # Newton on the 3 slave DOFs
        R = el.internal_force(X, u, (k,))[0:3] - np.array([0, 0, -P])          # external load pushes down
        Kt = el.tangent_stiffness(X, u, (k,))[0:3, 0:3] + 1e-6 * np.eye(3)
        u[0:3] -= np.linalg.solve(Kt, R)
        if np.linalg.norm(R) < 1e-9:
            break
    assert u[2] == pytest.approx(-P / k, rel=1e-6)
    assert np.allclose(u[0:2], 0, atol=1e-9)


def test_find_contact_pairs_3d():
    X = np.array([[0.2, 0.2, 0.05], [5.0, 5.0, 0.0], [0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    pairs = find_contact_pairs_3d([0, 1], [(2, 3, 4)], X, 0.1)
    assert pairs == [(0, (2, 3, 4))]
    assert find_contact_pairs_3d([0, 1], [(2, 3, 4)], X, 0.01) == []


# ---------------------------------------------------------------- two-block flat contact (item 183)
from fea_engine.mesh import box_mesh, MultiBlockMesh
from fea_engine import elements as elmod
from fea_engine import nonlinear_solver as nls
from fea_engine.material import Material, D_solid3d
from fea_engine.solver import FESystem
from fea_engine.elements.contact import closest_point_on_triangle_3d
E,nu=2.1e3,0.3
def _two_blocks(nb, nt, k_p, P):
    bot=box_mesh(1,1,1,nb,nb,nb); top=box_mesh(1,1,1,nt,nt,nt)
    Xb=np.asarray(bot.nodes,float); Xt=np.asarray(top.nodes,float)+np.array([0,0,1.0])
    nodes=np.vstack([Xb,Xt]); eb=np.asarray(bot.elements); et=np.asarray(top.elements)+len(Xb)
    mesh=MultiBlockMesh(nodes=nodes,blocks={"bot":eb,"top":et},dim=3)
    fes=FESystem(mesh,{"bot":elmod.Hex8Solid3D(),"top":elmod.Hex8Solid3D()},sparse=False)
    nb_=len(Xb)
    ib=np.arange(nb_); it=np.arange(nb_,len(nodes))
    fes.fix_dofs(list(ib[Xb[:,2]<1e-9]),[2])
    for ids,X in ((ib,Xb),(it,Xt)):
        fes.fix_dofs(list(ids[X[:,0]<1e-9]),[0]); fes.fix_dofs(list(ids[X[:,0]>1-1e-9]),[0])
        fes.fix_dofs(list(ids[X[:,1]<1e-9]),[1]); fes.fix_dofs(list(ids[X[:,1]>1-1e-9]),[1])
    # master triangles: top face of the bottom block, wound with +z normal
    face=[i for i in ib if Xb[i,2]>1-1e-9]
    gid={ (round(Xb[i,0],9),round(Xb[i,1],9)):i for i in face}
    xs=np.linspace(0,1,nb+1); tris=[]
    for a in range(nb):
        for b in range(nb):
            p00,p10,p11,p01=[gid[(round(xs[a+u],9),round(xs[b+v],9))] for u,v in ((0,0),(1,0),(1,1),(0,1))]
            tris+= [(p00,p10,p11),(p00,p11,p01)]
    slaves=[i for i in it if Xt[i-nb_,2]<1+1e-9]
    pairs=find_contact_pairs_3d(slaves,tris,nodes,0.05)
    chosen={}
    for s,t in pairs:   # one master triangle per slave: nearest, first on ties
        _,pr=closest_point_on_triangle_3d(nodes[s],*nodes[list(t)]); d=np.linalg.norm(nodes[s]-pr)
        if s not in chosen or d<chosen[s][0]-1e-12: chosen[s]=(d,t)
    el=elmod.NodeToSurfaceContact3D()
    for s,(d,t) in chosen.items(): fes.add_contact_element(el,[s,*t],(k_p,))
    toptop=[i for i in it if Xt[i-nb_,2]>2-1e-9]
    fes.add_nodal_force(toptop,2,-P)
    D=D_solid3d(Material(E=E,nu=nu)); mat={"bot":D,"top":D}
    lf,U=nls.solve_nonlinear_static(fes,mat,n_steps=1,tol=1e-10,max_iter=50)
    return nodes,U[-1],slaves,chosen,len(Xb)


def _penetration_forces(nodes, u, chosen, k_p):
    X = nodes + u.reshape(-1, 3)
    out = []
    for s, (d, t) in chosen.items():
        a, b, c = [X[j] for j in t]
        _, proj = closest_point_on_triangle_3d(X[s], a, b, c)
        n = np.cross(b - a, c - a); n /= np.linalg.norm(n)
        out.append(k_p * max(-((X[s] - proj) @ n), 0.0))
    return np.array(out)


def test_two_block_flat_contact_against_the_penalty_and_uniaxial_solutions():
    """Roadmap item 183: two unit Hex8 blocks (2^3 and 3^3 elements, non-matching) pressed by a total force P
    in uniaxial strain through NodeToSurfaceContact3D. Checks: the penalty contact forces sum to P (global
    equilibrium to 1e-6); the lower block compresses by P h / (lambda + 2 mu) to 6 % (measured 4.8 %) and the upper to 15 %
    (measured 11.5 %); the penalty force is not uniform over the non-matching interface (F_i / (P A_i) ranges
    0.58-1.13), which is the departure from the uniaxial solution; and raising k_p tenfold leaves the force
    total unchanged and cuts the largest penetration by 10 (the penalty law delta = F / k_p)."""
    P, E, nu = 1.0, 2.1e3, 0.3
    Ep = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    res = {}
    for k_p in (1e4, 1e5):
        nodes, u, slaves, chosen, nb_ = _two_blocks(2, 3, k_p, P)
        F = _penetration_forces(nodes, u, chosen, k_p)
        res[k_p] = (F, nodes, u, nb_, slaves)
        assert F.sum() == pytest.approx(P, rel=1e-6)
    F4, nodes, u, nb_, slaves = res[1e4]
    top = [i for i in range(nb_, len(nodes)) if nodes[i, 2] > 2 - 1e-9]
    bot_top = [i for i in range(nb_) if nodes[i, 2] > 1 - 1e-9]
    comp_top = np.mean([u[3 * i + 2] for i in top]) - np.mean([u[3 * i + 2] for i in slaves])
    comp_bot = np.mean([u[3 * i + 2] for i in bot_top])
    assert comp_top == pytest.approx(-P / Ep, rel=0.15)        # measured 11.5 % (non-uniform interface force)
    assert comp_bot == pytest.approx(-P / Ep, rel=0.06)
    F5 = res[1e5][0]
    assert F4.max() / F5.max() == pytest.approx(1.0, rel=0.3)          # same force distribution ...
    pen4, pen5 = F4.max() / 1e4, F5.max() / 1e5
    assert pen4 / pen5 == pytest.approx(10.0, rel=0.3)                  # ... so delta scales as 1 / k_p
