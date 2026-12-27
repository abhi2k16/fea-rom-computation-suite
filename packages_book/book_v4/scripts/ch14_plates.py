# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""
ch14_plates.py -- the two programs examined in Chapter 20 (verification, file ch14 since version 3), version 4.

``system`` and the checks below it: a small plane-stress program with 4-node elements into which one fault at a time can be planted.
``Panel``: quarter of a square skin panel with a round hole and a bonded ring, solved with the elements of fea_engine.  Units mm, N, MPa.
"""
__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl

from fea_engine import D_plane_stress, FESystem, Material, Quad4PlaneStress, Quad8PlaneStress
from fea_engine import convergence as cv
from fea_engine.mesh import Mesh

NU, G = 0.3, 1 / np.sqrt(3)
FAULTS = ("", "shear", "plane strain", "nu sign", "weight", "jacobian", "one point", "body force", "edge load", "mass", "rom load")


# --------------------------------------------------------------------------------------------------- the small program
def elastic(nu, E=1.0):
    return E / (1 - nu * nu) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])


def grid(n, shake=0.0, L=1.0):
    """n x n elements on a rectangle L x 1, inner nodes moved at random by up to ``shake`` of the spacing."""
    x, y = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1)); X = np.c_[x.ravel(), y.ravel()]
    inner = ((X > 1e-9) & (X < 1 - 1e-9)).all(axis=1); X[inner] += shake / n * np.random.default_rng(n).uniform(-1, 1, (inner.sum(), 2))
    i = np.arange(n * (n + 1)).reshape(n, n + 1)[:, :-1].ravel()
    return X * (L, 1.0), np.c_[i, i + 1, i + n + 2, i + n + 1]


def shape(a, b):
    return 0.25 * np.array([(1 - a) * (1 - b), (1 + a) * (1 - b), (1 + a) * (1 + b), (1 - a) * (1 + b)]), 0.25 * np.array([[-(1 - b), 1 - b, 1 + b, -(1 + b)], [-(1 - a), -(1 + a), 1 + a, 1 - a]])


def system(X, el, fault="", body=None):
    """Stiffness, mass and load vector; E = density = thickness = 1.  ``fault`` names the planted mistake."""
    D = elastic(NU); points = [(a, b, 1.0) for a in (-G, G) for b in (-G, G)]
    if fault == "shear":                                                       # factor one half forgotten
        D[2, 2] *= 2
    if fault == "plane strain":
        D = 1 / ((1 + NU) * (1 - 2 * NU)) * np.array([[1 - NU, NU, 0], [NU, 1 - NU, 0], [0, 0, 0.5 - NU]])
    if fault == "nu sign":
        D = elastic(-NU)
    if fault == "one point":
        points = [(0.0, 0.0, 4.0)]
    if fault == "weight":
        points = [(a, b, 0.98) for a, b, _ in points]
    n = 2 * len(X); K = np.zeros((len(el), 8, 8)); M = np.zeros_like(K); F = np.zeros(n); C = X[el]; dof = np.stack([2 * el, 2 * el + 1], -1).reshape(-1, 8); J0 = np.einsum("ia,eaj->eij", shape(0, 0)[1], C)
    for a, b, w in points:
        s, dn = shape(a, b); J = np.einsum("ia,eaj->eij", dn, C); det = np.linalg.det(J); dN = np.linalg.solve(J0 if fault == "jacobian" else J, np.broadcast_to(dn, (len(el), 2, 4)))
        B = np.zeros((len(el), 3, 8)); B[:, 0, 0::2] = dN[:, 0]; B[:, 1, 1::2] = dN[:, 1]; B[:, 2, 0::2] = dN[:, 1]; B[:, 2, 1::2] = dN[:, 0]
        K += np.einsum("eki,kl,elj,e->eij", B, D, B, det * w)
        for i in range(2):
            M[:, i::2, i::2] += np.einsum("a,b,e->eab", s, s, det * w) * (0.5 if fault == "mass" else 1)
        if body is not None:
            f = body(np.einsum("a,eaj->ej", s, C)); np.add.at(F, dof, (np.einsum("a,ej->eaj", s, f) * (det * w)[:, None, None] * (1.1 if fault == "body force" else 1)).reshape(-1, 8))
    r, c = np.repeat(dof, 8, 1).ravel(), np.tile(dof, (1, 8)).ravel()
    return sp.csr_matrix((K.ravel(), (r, c)), (n, n)), sp.csr_matrix((M.ravel(), (r, c)), (n, n)), F


def solve(K, F, fixed, value=0.0):
    free = np.setdiff1d(np.arange(len(F)), fixed); u = np.zeros(len(F)); u[fixed] = value; u[free] = sl.spsolve(K[free][:, free].tocsc(), (F - K @ u)[free]); return u


def outline(X):
    b = np.flatnonzero((X <= X.min(axis=0) + 1e-9).any(axis=1) | (X >= X.max(axis=0) - 1e-9).any(axis=1)); return np.r_[2 * b, 2 * b + 1]


def edge_load(X, n, total, axis, fault):
    t = np.flatnonzero(X[:, 0] > X[:, 0].max() - 1e-9); w = np.ones(len(t)) / n
    if fault != "edge load":                                                   # the fault: corner nodes get a full share
        w[[0, -1]] /= 2
    F = np.zeros(2 * len(X)); F[2 * t + axis] = total * w; return F, t


# ------------------------------------------------------------------------------------------------------------ its checks
def zero_modes(f):
    X, el = grid(4, 0.25); w = np.linalg.eigvalsh(system(X, el, f)[0].toarray()); return int((np.abs(w) < 1e-9 * w[-1]).sum())


def patch(f):
    """Linear displacement given on the outline: error of the displacement inside and of the mean stress."""
    X, el = grid(4, 0.25); K = system(X, el, f)[0]; g = 1e-3 * np.c_[X[:, 0] + 0.5 * X[:, 1], X[:, 1] + 0.5 * X[:, 0]].ravel(); d = outline(X); u = solve(K, np.zeros(len(g)), d, g[d]); R = (K @ u).reshape(-1, 2)
    s = np.array([X[:, 0] @ R[:, 0], X[:, 1] @ R[:, 1], X[:, 1] @ R[:, 0]]); return float(np.abs(u - g).max() / np.abs(g).max()), float(np.abs(s / (elastic(NU) @ [1e-3, 1e-3, 1e-3]) - 1).max())


def tension(f):
    n = 8; X, el = grid(n, 0.25, 2.0); F, t = edge_load(X, n, 1e-3, 0, f); left = np.flatnonzero(X[:, 0] < 1e-9); u = solve(system(X, el, f)[0], F, np.r_[2 * left, 2 * left[0] + 1]); return float(abs(u[2 * t].mean() / 2e-3 - 1))


def chosen(x):
    s = np.sin(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1]); return np.c_[s, 0.5 * s]


def chosen_force(x):
    return cv.manufactured_body_force(chosen, elastic(NU), x)


def manufactured(f, sizes=(8, 16, 32, 64), shake=0.2):
    e = []
    for n in sizes:
        X, el = grid(n, shake); K, _, F = system(X, el, f, chosen_force); e.append(float(np.sqrt(np.mean((solve(K, F, outline(X)) - chosen(X).ravel()) ** 2))))
    return e


def beam(n, f):
    X, el = grid(n, 0.0, 8.0); K, M, _ = system(X, el, f); F, t = edge_load(X, n, 1.0, 1, f); left = np.flatnonzero(X[:, 0] < 1e-9); return X, el, K, M, F, np.r_[2 * left, 2 * left + 1], t


def beam_tip(n, f):
    X, el, K, M, F, fix, t = beam(n, f); return float(solve(K, F, fix)[2 * t + 1].mean())


def beam_frequency(n, f):
    X, el, K, M, F, fix, t = beam(n, f); q = np.setdiff1d(np.arange(len(F)), fix); return float(np.sqrt(sl.eigsh(K[q][:, q].tocsc(), 1, M[q][:, q].tocsc(), sigma=0)[0][0]))


BEAM_TIP = 8.0 ** 3 / (3 / 12) + 8.0 * 2 * (1 + NU) * 6 / 5                      # Timoshenko, unit load
BEAM_FREQ = 1.8751040687 ** 2 * np.sqrt(1 / 12) / 64                            # Euler-Bernoulli


def reduced(f):
    """Beam with two materials, five solutions as basis: error against the full model at another pair of moduli."""
    X, el, K, M, F, fix, t = beam(16, f); q = np.setdiff1d(np.arange(len(F)), fix); c = X[el].mean(axis=1)[:, 0] < 4; K1, K2 = (system(X, el[k], f)[0][q][:, q] for k in (c, ~c)); F = F[q]; go = lambda a, b: sl.spsolve((a * K1 + b * K2).tocsc(), F)
    V = np.linalg.qr(np.array([go(*p) for p in ((1, 1), (1, 3), (3, 1), (2, 1), (1, 2))]).T)[0]; K = 1.7 * K1 + 2.6 * K2; u = go(1.7, 2.6); v = V @ np.linalg.solve(V.T @ (K @ V), V.T @ F * (0.9 if f == "rom load" else 1)); return float(np.linalg.norm(u - v) / np.linalg.norm(u))


def examine(f):
    e = manufactured(f); tip = [beam_tip(n, f) for n in (16, 32, 64)]
    try:
        order = cv.three_mesh_estimate([1 / 16, 1 / 32, 1 / 64], tip)[0]
    except ValueError:
        order = float("nan")
    p = patch(f); return dict(zero=zero_modes(f), patch_u=p[0], patch_s=p[1], tension=tension(f), mms=e, orders=[float(np.log2(a / b)) for a, b in zip(e, e[1:])], three=order, tip=tip[-1] / BEAM_TIP - 1, freq=beam_frequency(64, f) / BEAM_FREQ - 1, rom=reduced(f))


# ------------------------------------------------------------------------------------------------------- the skin panel
R, RING, W, EMOD = 12.0, 18.0, 60.0, 70e3                                       # hole, outer radius of the ring, half width; aluminium
DMAT = np.asarray(D_plane_stress(Material(E=EMOD, nu=NU, rho=2.7e-9)))


def kirsch(X):
    """Stress (xx, yy, xy) in a large sheet with a hole of radius R under unit tension in x."""
    r, t = np.hypot(*X.T), np.arctan2(X[:, 1], X[:, 0]); k = (R / r) ** 2; c2, c4, s2, s4 = np.cos(2 * t), np.cos(4 * t), np.sin(2 * t), np.sin(4 * t)
    return np.c_[1 - k * (1.5 * c2 + c4) + 1.5 * k ** 2 * c4, -k * (0.5 * c2 - c4) - 1.5 * k ** 2 * c4, -k * (0.5 * s2 + s4) + 1.5 * k ** 2 * s4]


def hole_mesh(n, quadratic=False):
    """Quarter panel: 2n elements around the hole, n/2 through the ring, n outside; rows along rays from the centre."""
    q = 2 if quadratic else 1; nt, nr, no = 2 * n, n // 2, n
    def place(i, j):                                                           # i radial, j angular, in elements
        t = np.pi / 2 * j / nt; edge = W / np.maximum(np.cos(t), np.sin(t)); o = np.clip((i - nr) / no, 0, None); g = (3.0 ** o - 1) / 2
        r = np.where(i <= nr, R + (RING - R) * i / nr, RING + (edge - RING) * g); return np.stack([r * np.cos(t), r * np.sin(t)], -1)
    I, J = np.meshgrid(np.arange(q * (nr + no) + 1) / q, np.arange(q * nt + 1) / q, indexing="ij"); X = place(I, J).reshape(-1, 2); X[np.abs(X) < 1e-9] = 0; idx = np.arange(len(X)).reshape(I.shape)
    a, b = [k.ravel() for k in np.meshgrid(np.arange(nr + no), np.arange(nt), indexing="ij")]; loc = [(0, 0), (1, 0), (1, 1), (0, 1)] + ([(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)] if quadratic else [])
    E = np.stack([idx[(q * (a + u)).astype(int), (q * (b + v)).astype(int)] for u, v in loc], 1); used, back = np.unique(E, return_inverse=True); return Mesh(X[used], back.reshape(E.shape), 2), a < nr


class Panel:
    """K(s) = K_skin + (s - 1) K_ring with s = stiffness of skin and doubler ring relative to the skin; load = tx F[0] + ty F[1]."""

    def __init__(self, n, quadratic=False, mesh=None):
        self.mesh, self.ring = hole_mesh(n, quadratic) if mesh is None else mesh; self.element = Quad8PlaneStress() if quadratic else Quad4PlaneStress(); X, E = self.mesh.nodes, self.mesh.elements; self.n = X.size
        self.fe = FESystem(self.mesh, self.element, sparse=True); self.fe.assemble_stiffness(DMAT); K = self.fe.K.tocsr(); r = FESystem(Mesh(X, E[self.ring], 2), self.element, sparse=True); r.assemble_stiffness(DMAT); Kr = r.K.tocsr()
        tol = 1e-7; fixed = np.r_[2 * np.flatnonzero(X[:, 0] < tol), 2 * np.flatnonzero(X[:, 1] < tol) + 1]; self.free = np.setdiff1d(np.arange(self.n), fixed); f = self.free; self.K0, self.K1 = K[f][:, f].tocsc(), Kr[f][:, f].tocsc(); self.K_all = K, Kr
        self.F = np.array([self.traction(lambda x, m, a=a: np.outer(m[a] > 0.5, np.eye(2)[a]) * 1.0) for a in (0, 1)])
        self.top = self.at(0.0, R)

    def traction(self, t):
        """Nodal forces of the traction t(x, normal) on the two outer edges; both element types, 4 Gauss points per edge."""
        X, E = self.mesh.nodes, self.mesh.elements; F = np.zeros((len(X), 2)); q = E.shape[1] == 8; g, w = np.polynomial.legendre.leggauss(4)
        for a in (0, 1):
            on = X[:, a] > W - 1e-7; e = np.flatnonzero(on[E[:, 1]] & on[E[:, 2]]); m = np.eye(2)[a]          # the edges 1-2 lie outside
            for z, v in zip(g, w):
                N, dN = self.element.shape_and_derivs((1.0, z)); x = np.einsum("a,eaj->ej", N, X[E[e]]); J = np.linalg.norm(np.einsum("a,eaj->ej", dN[1], X[E[e]]), axis=1); T = np.zeros((len(e), 2)) + t(x, m)
                for k in range(E.shape[1]):
                    np.add.at(F, E[e, k], (N[k] * v * J)[:, None] * T)
        return F.ravel()[self.free]

    def at(self, x, y):
        """Rows that give the skin stress (xx, yy, xy) at a corner node, from one element there."""
        X, E = self.mesh.nodes, self.mesh.elements; k = int(np.argmin(np.hypot(X[:, 0] - x, X[:, 1] - y))); e = np.flatnonzero((E[:, :4] == k).any(axis=1))[0]; c = [(-1, -1), (1, -1), (1, 1), (-1, 1)][int(np.flatnonzero(E[e, :4] == k)[0])]
        B, _ = self.element.B_matrix(c, X[E[e]]); A = np.zeros((3, self.n)); A[:, np.stack([2 * E[e], 2 * E[e] + 1], -1).ravel()] = DMAT @ B; return A[:, self.free]

    def K(self, s):
        return (self.K0 + (s - 1) * self.K1).tocsc()

    def solve(self, s, load):
        return sl.spsolve(self.K(s), load)

    def full(self, u):
        z = np.zeros(self.n); z[self.free] = u; return z


def square_cutout(n):
    """Largest von Mises stress at the element centres around a square cut-out of the same size with sharp corners; tension in x."""
    h = R / n; m = int(round(W / R)) * n; X, el = grid(m); X = X * W; c = X[el].mean(axis=1); el = el[(c > R).any(axis=1)]; used, back = np.unique(el, return_inverse=True); X, el = X[used], back.reshape(-1, 4)
    s = FESystem(Mesh(X, el, 2), Quad4PlaneStress(), sparse=True); s.assemble_stiffness(DMAT); K = s.K.tocsr(); F = np.zeros(X.size); e = np.flatnonzero(X[:, 0] > W - 1e-7); w = np.full(len(e), h); w[(X[e, 1] < 1e-7) | (X[e, 1] > W - 1e-7)] /= 2; F[2 * e] = w
    u = solve(K, F, np.r_[2 * np.flatnonzero(X[:, 0] < 1e-7), 2 * np.flatnonzero(X[:, 1] < 1e-7) + 1]); _, dn = shape(0, 0); J = np.einsum("ia,eaj->eij", dn, X[el]); dN = np.linalg.solve(J, np.broadcast_to(dn, (len(el), 2, 4))); U = u.reshape(-1, 2)[el]; g = np.einsum("eia,eaj->eij", dN, U)
    q = np.c_[g[:, 0, 0], g[:, 1, 1], g[:, 0, 1] + g[:, 1, 0]] @ DMAT.T; vm = np.sqrt(q[:, 0] ** 2 - q[:, 0] * q[:, 1] + q[:, 1] ** 2 + 3 * q[:, 2] ** 2); return h, float(vm.max()), float(u[2 * e].mean()), (X, el, vm)
