# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Order and limit from three meshes; manufactured solutions for quadrilaterals and bricks."""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import pytest

from fea_engine import (D_plane_stress, D_solid3d, FESystem, Hex8Solid3D, Hex20Solid3D, Material, Quad4PlaneStress, Quad8PlaneStress,
                        convergence as cv)
from fea_engine.mesh import Mesh

MAT = Material(E=3.0, nu=0.3, rho=1.0)
P = np.pi


def test_three_mesh_estimate():
    h = np.array([0.4, 0.2, 0.1])
    assert np.allclose(cv.three_mesh_estimate(h, 2 - 3 * h ** 1.7), (1.7, 2.0))
    h = np.array([0.1, 0.35, 0.2])                                             # any order, unequal ratios
    assert np.allclose(cv.three_mesh_estimate(h, 5 + 0.2 * h ** 2.4), (2.4, 5.0))
    assert np.allclose(cv.three_mesh_estimate([1, 1 / 2, 1 / 4], [1 / 4, 5 / 16, 21 / 64]), (2, 1 / 3))   # the bar of the book


@pytest.mark.parametrize("v", [(1.0, 2.0, 1.5), (1.0, 2.0, 4.0), (1.0, 2.0, 3.0), (1.0, 1.0, 1.0)])
def test_three_mesh_estimate_refuses(v):
    with np.errstate(all="ignore"), pytest.raises(ValueError):
        cv.three_mesh_estimate([0.4, 0.2, 0.1], v)


def field2(x):
    s = np.sin(P * x[:, 0]) * np.sin(P * x[:, 1])
    return np.c_[s, 0.5 * s]


def test_body_force_2d_against_the_derivative_by_hand():
    D = np.asarray(D_plane_stress(MAT)); a, b, g = D[0, 0], D[0, 1], D[2, 2]
    x = np.random.default_rng(0).uniform(0, 1, (30, 2)); s = P ** 2 * np.sin(P * x[:, 0]) * np.sin(P * x[:, 1]); c = P ** 2 * np.cos(P * x[:, 0]) * np.cos(P * x[:, 1])
    ref = np.c_[(a + g) * s - 0.5 * (b + g) * c, 0.5 * (a + g) * s - (b + g) * c]
    assert np.abs(cv.manufactured_body_force(field2, D, x) - ref).max() < 1e-8 * np.abs(ref).max()


def test_body_force_3d_isotropic():
    D = np.asarray(D_solid3d(MAT)); mu, lam = D[3, 3], D[0, 1]                 # -b = (lam + mu) grad div u + mu lap u
    k = np.array([1.0, 2.0, -1.5]); amp = np.array([0.3, -0.2, 0.7]); u = lambda x: np.sin(x @ k)[:, None] * amp
    x = np.random.default_rng(1).uniform(0, 1, (20, 3)); ref = np.sin(x @ k)[:, None] * ((lam + mu) * (amp @ k) * k + mu * (k @ k) * amp)
    assert np.abs(cv.manufactured_body_force(u, D, x) - ref).max() < 1e-7 * np.abs(ref).max()
    with pytest.raises(ValueError):
        cv.manufactured_body_force(u, np.eye(3), x)


def grid(n, name, d):
    q = 2 if name in ("Quad8", "Hex20") else 1
    m = q * n; ax = [np.linspace(0, 1, m + 1)] * d; X = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, d)
    idx = np.arange(len(X)).reshape((m + 1,) * d)
    if d == 2:
        loc = [(0, 0), (1, 0), (1, 1), (0, 1)] + ([(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)] if q == 2 else [])
    else:
        c = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]; loc = c
    E = np.array([[idx[tuple(int(q * (i + l)) for i, l in zip(cell, p))] for p in loc] for cell in np.ndindex(*(n,) * d)])
    used, back = np.unique(E, return_inverse=True)
    return Mesh(X[used] + 0.0, back.reshape(E.shape), d)


def l2_error(n, name, u, D, el, d):
    m = grid(n, name, d); X = m.nodes; s = FESystem(m, el, sparse=True); s.assemble_stiffness(D)
    b = np.flatnonzero((X < 1e-9).any(1) | (X > 1 - 1e-9).any(1)); dofs = (d * b[:, None] + np.arange(d)).ravel(); g = u(X).ravel()
    F = cv.body_load(m, el, lambda x: cv.manufactured_body_force(u, D, x)); K = s.K.tocsr(); free = np.setdiff1d(np.arange(X.size), dofs)
    import scipy.sparse.linalg as sl
    v = np.zeros(X.size); v[dofs] = g[dofs]; v[free] = sl.spsolve(K[free][:, free].tocsc(), (F - K @ v)[free])
    return np.sqrt(np.mean((v - g) ** 2))


@pytest.mark.parametrize("name,el,least,ns", [("Quad4", Quad4PlaneStress(), 1.95, (8, 16, 32)), ("Quad8", Quad8PlaneStress(), 2.9, (4, 8, 16))])
def test_manufactured_solution_2d(name, el, least, ns):
    u = lambda x: np.c_[np.sin(P * x[:, 0] + 0.3) * np.cos(P * x[:, 1]), 0.5 * np.exp(x[:, 0]) * np.sin(P * x[:, 1])]
    st = cv.run_study(lambda n: l2_error(n, name, u, np.asarray(D_plane_stress(MAT)), el, 2), ns, exact=0.0)
    assert st.orders[-1] > least


def test_manufactured_solution_3d():
    """Nine different elastic constants, so that a wrong order of the shear components would be seen."""
    from fea_engine.homogenization import orthotropic_solid
    D = np.asarray(orthotropic_solid(9.0, 4.0, 2.0, 1.0, 2.5, 0.6, 0.3, 0.25, 0.35))
    u = lambda x: np.c_[np.sin(2 * x[:, 0] + x[:, 1]), np.cos(x[:, 1] * 2 - x[:, 2]), x[:, 0] * np.sin(2 * x[:, 2])]
    st = cv.run_study(lambda n: l2_error(n, "Hex8", u, D, Hex8Solid3D(), 3), (4, 8, 16), exact=0.0)
    assert st.orders[-1] > 1.9


def test_body_load_total_and_refusal():
    m = grid(3, "Quad8", 2); F = cv.body_load(m, Quad8PlaneStress(), lambda x: np.c_[x[:, 0], 0 * x[:, 0] + 2], thickness=0.5).reshape(-1, 2)
    assert np.allclose(F.sum(axis=0), (0.25, 1.0))
    with pytest.raises(ValueError):
        cv.body_load(m, Hex20Solid3D.__mro__[1](), lambda x: x)
