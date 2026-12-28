# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Local 48 x 48 panel fixture for the empirical cubature examples.

The geometry, assembly, condensation and mass orthogonalization routines
are adapted from the panel study. All inputs are relative to this module.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from fea_engine import Material, D_mindlin_plate, D_plane_stress, FESystem, Quad4Marguerre
from fea_engine.mesh import Mesh, rectangle_mesh


DATA = Path(__file__).resolve().parent / "data" / "cubature_panel"
N, M_RET = 48, 10
KEEP_TOL = 1e-3
LX = LY = 0.2286
H, RISE = 0.000787, 4 * 0.000787
MAT = Material(E=204.8e9, nu=0.3, rho=7870.0)
D = (H * D_plane_stress(MAT), *D_mindlin_plate(MAT, H))
RHO = np.diag([MAT.rho * H] * 3 + [MAT.rho * H**3 / 12] * 2)
OUTPUT_STEP = 15.625e-6
STR = (2 / 3, 5 / 6, 1 / 3, 0.5)
EL = Quad4Marguerre()


def arc(y):
    a = LY / 2
    r = (a**2 + RISE**2) / (2 * RISE)
    return np.sqrt(r**2 - (y - a)**2) - (r - RISE)


def build(n, sparse):
    m2 = rectangle_mesh(LX, LY, n, n)
    xy = m2.nodes
    s = FESystem(Mesh(np.column_stack([xy, arc(xy[:, 1])]), m2.elements, dim=3), EL, sparse=sparse)
    s.assemble_mass(RHO)
    edge = np.where((xy[:, 0] < 1e-12) | (xy[:, 0] > LX - 1e-12) | (xy[:, 1] < 1e-12) | (xy[:, 1] > LY - 1e-12))[0]
    s.fix_dofs(edge, [0, 1, 2, 3, 4])
    return s


def inside(conn, s, box):
    c = s.mesh.nodes[conn][:, :2].mean(axis=0) / np.array([LX, LY])
    return box[0] < c[0] < box[1] and box[2] < c[1] < box[3]


class Assembler:
    def __init__(self, s, D, element=None):
        self.el = element or Quad4Marguerre()
        self.D = D
        self.n = s.n_dof
        conn = np.asarray(s.mesh.elements)
        self.coords = np.asarray(s.mesh.nodes, float)[conn]                     # (E, 4, 3)
        self.dofs = (5 * conn[:, :, None] + np.arange(5)).reshape(len(conn), 20)
        self.free = np.asarray(s.free_dofs)
        loc = -np.ones(self.n, int)
        loc[self.free] = np.arange(len(self.free))
        r = loc[self.dofs][:, :, None].repeat(20, 2)
        c = loc[self.dofs][:, None, :].repeat(20, 1)
        keep = (r >= 0) & (c >= 0)
        nf = len(self.free)
        keys = (r * nf + c)[keep]
        uniq, self._pos = np.unique(keys, return_inverse=True)
        self._keep = keep
        rows = uniq // nf
        self._indices = (uniq % nf).astype(np.int32)
        self._indptr = np.searchsorted(rows, np.arange(nf + 1)).astype(np.int32)
        self._nnz, self.nf = len(uniq), nf
        Mfull = sp.csr_matrix(s.M)
        self.M = Mfull[self.free][:, self.free].tocsr()

    def force(self, u):
        fe = self.el.internal_force_batch(self.coords, u[self.dofs], self.D)
        return np.bincount(self.dofs.ravel(), weights=fe.ravel(), minlength=self.n)

    def tangent(self, u):
        ke = self.el.tangent_stiffness_batch(self.coords, u[self.dofs], self.D)
        data = np.bincount(self._pos, weights=ke[self._keep], minlength=self._nnz)
        return sp.csr_matrix((data, self._indices, self._indptr), shape=(self.nf, self.nf))

    def surface_strain(self, u, mask, h):
        """Area-weighted (2x2 Gauss) average over the elements in `mask` of the top-surface strain (e_xx, e_yy, g_xy) at z = +h/2,
        e(z) = e_membrane - z kappa, as Quad4Marguerre.surface_strain_points. u may be (n_dof,) or (n_t, n_dof)."""
        U2 = np.atleast_2d(u)
        coords = self.coords[mask]
        dN, dA, g0, _ = self.el._batch_geometry(coords, self.D[1], self.D[2])
        A_inv = np.linalg.inv(self.D[0])
        out = []
        for uu in U2:
            ue = uu[self.dofs[mask]]
            _, _, _, n, _ = self.el._batch_membrane(coords, ue, self.D)
            em = n @ A_inv.T
            kx = np.einsum("egia,ea->egi", dN, ue[:, 3::5])
            ky = np.einsum("egia,ea->egi", dN, ue[:, 4::5])
            kap = np.stack([kx[..., 0], ky[..., 1], kx[..., 1] + ky[..., 0]], -1)
            top = em - 0.5 * h * kap
            out.append(np.einsum("egk,eg->k", top, dA) / dA.sum())
        out = np.array(out)
        return out[0] if np.ndim(u) == 1 else out


class Panel:
    def __init__(self):
        s = build(N, sparse=True)
        self.s, self.asm = s, Assembler(s, D)
        self.f = self.asm.free
        self.M, self.K = self.asm.M, self.asm.tangent(np.zeros(self.asm.n))

    def full(self, u_free):
        u = np.zeros(self.asm.n)
        u[self.f] = u_free
        return u

    def internal(self, u_free):
        return self.asm.force(self.full(u_free))[self.f]


def append(M, b, vecs):
    """M-orthogonalize each vector against the current basis, keep it if the residual mass norm exceeds
    KEEP_TOL of the candidate's, normalize."""
    for v in vecs:
        r = v - b @ (b.T @ (M @ v))
        rn, vn = np.sqrt(r @ (M @ r)), np.sqrt(v @ (M @ v))
        kept = rn / vn > KEEP_TOL
        if kept:
            b = np.column_stack([b, r / rn])
    return b


class Condensed:
    def __init__(self, p, basis):
        self.p = p
        comp = p.f % 5
        self.ia, self.it = np.where(comp < 2)[0], np.where(comp >= 2)[0]
        K = p.K
        self.Kaa = splu(K[self.ia][:, self.ia].tocsc())
        Mtt = p.M[self.it][:, self.it]
        T = np.zeros((len(self.it), 0))
        for j in range(basis.shape[1]):
            T = append(Mtt, T, [basis[self.it, j]])
        self.T, self.Mtt = T, Mtt
        Kat = K[self.ia][:, self.it]
        Z = self.Kaa.solve(np.asarray((Kat @ T)))
        self.K_red = T.T @ (K[self.it][:, self.it] @ T) - (Kat @ T).T @ Z
        self.K_red = 0.5 * (self.K_red + self.K_red.T)
        Maa = p.M[self.ia][:, self.ia]
        self.M_inplane = Z.T @ (Maa @ Z)

    def field(self, eta):
        x = np.zeros(len(self.p.f))
        x[self.it] = self.T @ eta
        x[self.ia] = -self.Kaa.solve(self.p.internal(x)[self.ia])
        return x

    def force(self, eta):
        return self.T.T @ self.p.internal(self.field(eta))[self.it]


def orthonormal(Mtt, B):
    G = B.T @ np.asarray(Mtt @ B)
    G = 0.5 * (G + G.T)
    s, V = np.linalg.eigh(G)
    keep = s > 1e-10 * s.max()
    return B @ (V[:, keep] / np.sqrt(s[keep]))


def ranked16_basis():
    """Augment the 40 base vectors with the 16 saved strain-ranked directions."""
    p = Panel()
    with np.load(DATA / "basis.npz", allow_pickle=False) as d:
        base = Condensed(p, d["basis"])
        transverse = orthonormal(base.Mtt, np.hstack([base.T, d["ranked"]]))
    basis = np.zeros((len(p.f), transverse.shape[1]))
    basis[base.it] = transverse
    return p, Condensed(p, basis)


def start_states():
    path = DATA / "startstates.npz"
    meta = json.loads((DATA / "startstates.json").read_text(encoding="utf-8"))
    if sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("Panel start states differ from their recorded hash")
    with np.load(path, allow_pickle=False) as states:
        return dict(states)


def reference(key):
    with np.load(DATA / "reference" / f"ref_{key}_k4.npz", allow_pickle=False) as data:
        np.testing.assert_allclose(data["t"], np.arange(1281)*OUTPUT_STEP, atol=1e-12)
        return data["strain"][:, 1]


def baseline_error(key):
    path = DATA / "baseline" / f"pred_ranked16_{key}.json"
    return json.loads(path.read_text(encoding="utf-8"))["error_pct"]


def release_energy():
    return json.loads((DATA / "preflight.json").read_text(encoding="utf-8"))["E0_J"]
