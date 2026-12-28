# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Order of the equations, multigrid preconditioner, automatic backend without PyTorch, fast linear assembly."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import splu, spsolve

from fea_engine import D_plane_stress, D_solid3d, FESystem, Material, NewtonOptions, Quad4PlaneStress
from fea_engine import backend_dispatch, torch_sparse_solver
from fea_engine.elements import Hex8Solid3D, Quad4PlaneStressTL
from fea_engine.equation_ordering import choose_ordering, nested_dissection, node_graph
from fea_engine.iterative_solvers import MultigridPreconditioner, dof_prolongation_matrix, grid_prolongation, preconditioned_cg, restrict_prolongation_to_free_dofs
from fea_engine.mesh import box_mesh, rectangle_mesh
from fea_engine.nonlinear_solver import solve_nonlinear_static

STEEL = Material(E=2.0, nu=0.3, rho=1.0)


def sheet(nx=24, ny=12, roller=False, **kw):
    m = rectangle_mesh(2.0, 1.0, nx, ny); s = FESystem(m, Quad4PlaneStress(), sparse=True, **kw); s.assemble_stiffness(D_plane_stress(STEEL), vectorized=True); left = np.flatnonzero(m.nodes[:, 0] < 1e-9)
    s.fix_dofs(left, [0] if roller else [0, 1])
    if roller:
        s.fix_dofs(left[:1], [1])
    s.add_nodal_force(np.flatnonzero(m.nodes[:, 0] > 2 - 1e-9), 1, 0.1); return s


@pytest.mark.parametrize("roller", [False, True])
def test_every_order_gives_the_solution(roller):
    s = sheet(roller=roller); f = s.free_dofs; K = s.K.tocsr()[f][:, f]; ref = spsolve(K.tocsc(), s.F[f])
    for name in ("column", "minimum degree", "nested dissection"):
        o = choose_ordering(K, f // 2, s.mesh.nodes[np.unique(f // 2)], [name]); assert o.name == name and np.array_equal(np.sort(o.perm), np.arange(len(f)))
        solve = o.factor(K); assert np.allclose(solve(s.F[f]), ref, rtol=1e-9) and solve.pivots.min() > 0 and np.allclose(solve(np.c_[s.F[f], 2 * s.F[f]])[:, 1], 2 * ref)
        if not roller:
            assert abs(solve.entries / o.fill - 1) < 0.35                       # estimate from the graph of the nodes
    for o in (s.equation_ordering(), s.equation_ordering(K)):
        assert o.work == min(w for _, w in o.trials.values()) and np.allclose(o.factor(K)(s.F[f]), ref, rtol=1e-9)
    assert np.allclose(s.solve_static(method="ordered"), s.solve_static(), rtol=1e-9)
    assert np.allclose(s.solve_static(method="ordered", ordering=s.equation_ordering()), s.solve_static(), rtol=1e-9)


def test_nested_dissection_separates():
    m = rectangle_mesh(1.0, 1.0, 40, 40); G = node_graph(sheet(40, 40).K, np.repeat(np.arange(41 * 41), 2)); p = nested_dissection(G, m.nodes); assert np.array_equal(np.sort(p), np.arange(41 * 41))
    full = lambda q: splu(G[q][:, q].tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)).L.nnz
    assert full(p) < 0.65 * full(np.arange(41 * 41))
    m = box_mesh(1.0, 1.0, 1.0, 9, 9, 9); s = FESystem(m, Hex8Solid3D(), sparse=True); s.fix_dofs(np.flatnonzero(m.nodes[:, 0] < 1e-9), [0, 1, 2]); o = s.equation_ordering(); assert o.name == "nested dissection"


def test_wrong_use_of_orderings():
    s = sheet(); o = s.equation_ordering()
    with pytest.raises(ValueError, match="equations"):
        o.factor(sp.eye(5, format="csc"))
    with pytest.raises(ValueError, match="points"):
        choose_ordering(s.K, methods=["nested dissection"])
    with pytest.raises(ValueError, match="unknown method"):
        choose_ordering(s.K, methods=["best"])
    with pytest.raises(TypeError):
        s.solve_static(method="ordered", tol=1)


def test_free_body_falls_back():
    m = rectangle_mesh(2.0, 1.0, 6, 3); s = FESystem(m, Quad4PlaneStress(), sparse=True); s.assemble_stiffness(D_plane_stress(STEEL)); s.F[0], s.F[2 * 27 - 2] = 1.0, 0.0; s.F[:] = 0; right = np.flatnonzero(m.nodes[:, 0] > 2 - 1e-9); left = np.flatnonzero(m.nodes[:, 0] < 1e-9); s.F[2 * right] = 0.25; s.F[2 * left] = -0.25
    assert np.allclose(s.solve_static(method="ordered"), s.solve_static(), atol=1e-8)


def test_newton_with_an_ordering():
    m = rectangle_mesh(4.0, 1.0, 16, 4); out = []
    for order in (None, "own"):
        s = FESystem(m, Quad4PlaneStressTL(), sparse=True); s.fix_dofs(np.flatnonzero(m.nodes[:, 0] < 1e-9), [0, 1]); s.add_nodal_force(np.flatnonzero(m.nodes[:, 0] > 4 - 1e-9), 1, 5e-3); s.batched = True; kw = {} if order is None else dict(lu_ordering=s.equation_ordering()); out.append(np.asarray(solve_nonlinear_static(s, D_plane_stress(STEEL), n_steps=2, tol=1e-9, sparse_tangent=True, **kw)[1]))
        NewtonOptions(sparse_tangent=True, **kw)
    assert np.allclose(*out, atol=1e-9)
    with pytest.raises(ValueError, match="sparse_tangent"):
        solve_nonlinear_static(s, D_plane_stress(STEEL), n_steps=1, **kw)


def test_grid_prolongation_is_exact_for_linear_fields():
    f, c = box_mesh(1.0, 2.0, 1.0, 4, 6, 4).nodes, box_mesh(1.0, 2.0, 1.0, 2, 3, 2).nodes; P = grid_prolongation(f, c); g = lambda x: 1 + 2 * x[:, 0] - x[:, 1] + 3 * x[:, 2]
    assert np.allclose(P @ g(c), g(f)) and np.allclose(P.sum(axis=1), 1) and P.nnz < 8 * len(f)
    from fea_engine.iterative_solvers import node_prolongation_matrix
    assert abs(grid_prolongation(rectangle_mesh(1, 1, 8, 6).nodes, rectangle_mesh(1, 1, 4, 3).nodes) - node_prolongation_matrix(4, 3)).max() < 1e-12
    with pytest.raises(ValueError, match="regular"):
        grid_prolongation(f, c[:-1])
    with pytest.raises(ValueError, match="outside"):
        grid_prolongation(2 * f, c)


def test_multigrid_iterations_do_not_grow():
    count, steps = [], 0
    for n in (8, 16, 32):
        s = sheet(2 * n, n); f = s.free_dofs; K = s.K.tocsr()[f][:, f]; P = []; k = n
        while k > 4:
            a, b = rectangle_mesh(2.0, 1.0, 2 * k, k).nodes, rectangle_mesh(2.0, 1.0, k, k // 2).nodes; free = lambda x: np.flatnonzero(np.repeat(x[:, 0] > 1e-9, 2)); P.append(restrict_prolongation_to_free_dofs(dof_prolongation_matrix(grid_prolongation(a, b), 2), free(a), free(b))); k //= 2
        M = MultigridPreconditioner(K, P); x, it = preconditioned_cg(K, s.F[f], M=M, tol=1e-10); count.append(it); assert np.allclose(x, spsolve(K.tocsc(), s.F[f]), rtol=1e-6)
        r = np.random.default_rng(0).normal(size=(2, len(f))); assert np.isclose(r[0] @ M(r[1]), r[1] @ M(r[0])) and r[0] @ M(r[0]) > 0                 # symmetric, positive
        assert np.allclose(M.update(3 * K)(r[0]), MultigridPreconditioner(K, P)(r[0]) / 3)
    assert max(count) <= 18 and count[-1] <= count[0] + 3
    with pytest.raises(np.linalg.LinAlgError):
        MultigridPreconditioner(-K, P)


def test_auto_backend_without_torch(monkeypatch):
    monkeypatch.setattr(torch_sparse_solver, "_HAS_TORCH", False); monkeypatch.setattr(backend_dispatch.select_backend, "__defaults__", ("cpu", 10))
    assert np.allclose(sheet(backend="auto").solve_static(), sheet().solve_static())


def test_sparse_test_for_positive_definiteness():
    s = sheet(); f = s.free_dofs; K = s.K.tocsr()[f][:, f]; assert backend_dispatch._is_spd(K) and not backend_dispatch._is_spd(K - 1.0 * sp.eye(len(f)))
    assert not backend_dispatch._is_spd(s.K) and not backend_dispatch._is_spd(sp.csr_matrix([[0.0, 1], [1, 0]]))     # free body; zero pivots


def test_vectorized_linear_assembly_equals_the_loop():
    m = box_mesh(1.0, 1.2, 0.8, 3, 2, 2); X = m.nodes; X += 0.03 * np.random.default_rng(0).normal(size=X.shape); D = np.asarray(D_solid3d(STEEL)); K = []
    for v in (False, True):
        s = FESystem(m, Hex8Solid3D(), sparse=True); s.assemble_stiffness(D, vectorized=v); K.append(s.K.toarray())
    assert np.allclose(*K, atol=1e-13)
