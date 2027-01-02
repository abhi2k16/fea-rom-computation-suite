# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Effective stiffness of a heterogeneous material from a unit cell (computational homogenization, linear elastic).

The displacement in the cell is ``u = E.x + w``: a uniform macroscopic strain ``E`` and a fluctuation ``w``.  One
solve per strain component gives ``C_eff`` from the average stress.  Conditions on ``w`` (``bc``):

- ``"periodic"``: equal on opposite sides.  Exact for a periodic material, the usual choice.
- ``"displacement"``: zero on the boundary.  Upper bound for a finite sample.
- ``"traction"``: only the average strain is prescribed (uniform boundary traction).  Lower bound for a sample.

Two-dimensional cells (``kind``):

- ``"full"``: the cell is the cross-section of a material that does not change along z, for example fibres along z.  All
  three displacements are solved for, so the 2-D mesh gives the complete 3-D stiffness (6x6).
- ``"plane stress"``: thin sheet, 3x3 stiffness for ``(xx, yy, xy)``.  Plane strain is rows/columns 0, 1, 3 of ``"full"``.

Component order everywhere: ``xx, yy, zz, xy, yz, zx`` with engineering shear strains, as ``material.D_solid3d``.

References (methods in this module are adopted from)
----------------------------------------------------
- Hill (1963) J. Mech. Phys. Solids 11:357 (averages, equality of energies).
- Michel, Moulinec & Suquet (1999) CMAME 172:109 (periodic unit cells).
- Miehe & Koch (2002) Arch. Appl. Mech. 72:300 (the three boundary conditions in discrete form).
- Hashin & Shtrikman (1963) J. Mech. Phys. Solids 11:127 (bounds).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay, cKDTree

from .elements.base import gauss_product, tet_quadrature, tri_quadrature
from .elements.solids import (Hex8Solid3D, Hex20Solid3D, Quad4PlaneStress, Quad8PlaneStress, Tet4Solid3D, Tet10Solid3D,
                              Tri3PlaneStress, Tri6PlaneStress)
from .material import D_solid3d
from .mesh import Mesh, min_angles

__author__ = "Abhijeet <abhijeetshandilya19@gmail.com>"

__all__ = ["UnitCell", "orthotropic_solid", "engineering_constants", "voigt_reuss", "hashin_shtrikman", "laminate_stiffness",
           "fibre_cell_mesh"]

_FORMS = {(2, 3): Tri3PlaneStress, (2, 4): Quad4PlaneStress, (2, 6): Tri6PlaneStress, (2, 8): Quad8PlaneStress,
          (3, 4): Tet4Solid3D, (3, 8): Hex8Solid3D, (3, 10): Tet10Solid3D, (3, 20): Hex20Solid3D}
_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))                  # xx yy zz xy yz zx


# ---------------------------------------------------------------------------------------------- materials
def _stiffness(mat):
    C = D_solid3d(mat) if hasattr(mat, "nu") else np.array(mat, float)
    if C.shape != (6, 6) or not np.allclose(C, C.T) or np.linalg.eigvalsh(C)[0] <= 0:
        raise ValueError("a phase needs a Material or a symmetric positive definite 6x6 stiffness")
    return C


def _reorder(C, axes):
    """Stiffness after renaming the axes: new axis ``i`` is old axis ``axes[i]``."""
    k = [next(j for j, q in enumerate(_PAIRS) if set(q) == {axes[a], axes[b]}) for a, b in _PAIRS]
    return C[np.ix_(k, k)]


_AXES = {"x": (0, 1, 2), "y": (2, 0, 1), "z": (1, 2, 0)}                    # material axis 1 along x, y or z (cyclic)


def orthotropic_solid(E1, E2, E3, G12, G13, G23, nu12, nu13, nu23, axis="z"):
    """6x6 stiffness of an orthotropic material whose direction 1 (fibre) is along ``axis``.

    2 and 3 follow in cyclic order: for ``axis="z"`` they are x and y."""
    S = np.zeros((6, 6))
    S[:3, :3] = [[1 / E1, -nu12 / E1, -nu13 / E1], [-nu12 / E1, 1 / E2, -nu23 / E2], [-nu13 / E1, -nu23 / E2, 1 / E3]]
    S[3, 3], S[4, 4], S[5, 5] = 1 / G12, 1 / G23, 1 / G13
    return _stiffness(_reorder(np.linalg.inv(S), _AXES[axis]))


def engineering_constants(C, axis="z"):
    """``E1 ... nu23`` of a 6x6 stiffness with direction 1 along ``axis`` (inverse of :func:`orthotropic_solid`).

    ``coupling`` is the largest stiffness entry that an orthotropic material would not have, relative to the largest entry."""
    back = np.argsort(_AXES[axis])
    M = _reorder(np.asarray(C, float), tuple(back))
    S = np.linalg.inv(M)
    off = np.abs(M[:3, 3:]).max(), np.abs(M[3:, 3:] - np.diag(np.diag(M[3:, 3:]))).max()
    return {"E1": 1 / S[0, 0], "E2": 1 / S[1, 1], "E3": 1 / S[2, 2], "G12": 1 / S[3, 3], "G13": 1 / S[5, 5], "G23": 1 / S[4, 4],
            "nu12": -S[0, 1] / S[0, 0], "nu13": -S[0, 2] / S[0, 0], "nu23": -S[1, 2] / S[1, 1], "coupling": max(off) / np.abs(M).max()}


# ---------------------------------------------------------------------------------------------- closed forms
def voigt_reuss(fractions, phases):
    """``(C_voigt, C_reuss)``: uniform-strain and uniform-stress averages, bounds for any arrangement."""
    C = [_stiffness(p) for p in phases]
    f = np.asarray(fractions, float)
    if len(f) != len(C) or abs(f.sum() - 1) > 1e-9:
        raise ValueError("one fraction per phase, adding up to 1")
    return sum(a * c for a, c in zip(f, C)), np.linalg.inv(sum(a * np.linalg.inv(c) for a, c in zip(f, C)))


def hashin_shtrikman(f2, mat1, mat2):
    """``((K_low, K_high), (G_low, G_high))`` of an isotropic mixture of two isotropic materials (3-D); ``f2`` = fraction of 2."""
    (K1, G1), (K2, G2) = ((m.E / (3 * (1 - 2 * m.nu)), m.E / (2 * (1 + m.nu))) for m in (mat1, mat2))

    def one(K, G, Ko, Go, f):                                               # reference material (K, G), the other one with fraction f
        k = K if Ko == K else K + f / (1 / (Ko - K) + 3 * (1 - f) / (3 * K + 4 * G))
        g = G if Go == G else G + f / (1 / (Go - G) + 6 * (1 - f) * (K + 2 * G) / (5 * G * (3 * K + 4 * G)))
        return k, g
    a, b = one(K1, G1, K2, G2, f2), one(K2, G2, K1, G1, 1 - f2)
    return (min(a[0], b[0]), max(a[0], b[0])), (min(a[1], b[1]), max(a[1], b[1]))


def laminate_stiffness(fractions, phases, normal="x"):
    """Exact 6x6 stiffness of a stack of flat layers (stress on the layer plane and strain in it are uniform)."""
    n = "xyz".index(normal)
    out = [i for i, p in enumerate(_PAIRS) if n in p]
    ins = [i for i in range(6) if i not in out]
    A, B, D = np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3))
    for f, p in zip(fractions, phases):
        C = _stiffness(p)
        inv = np.linalg.inv(C[np.ix_(out, out)])
        A += f * inv
        B += f * inv @ C[np.ix_(out, ins)]
        D += f * (C[np.ix_(ins, ins)] - C[np.ix_(ins, out)] @ inv @ C[np.ix_(out, ins)])
    R = np.zeros((6, 6))
    Coo = np.linalg.inv(A)
    R[np.ix_(out, out)], R[np.ix_(out, ins)] = Coo, Coo @ B
    R[np.ix_(ins, out)], R[np.ix_(ins, ins)] = B.T @ Coo, D + B.T @ Coo @ B
    return R


# ---------------------------------------------------------------------------------------------- unit cell
class UnitCell:
    """Rectangular (2-D) or box-shaped (3-D) unit cell.

    ``mesh``: ``Mesh`` or ``(nodes, elements)`` with Tri3, Tri6, Quad4, Quad8, Tet4, Tet10, Hex8 or Hex20 elements.
    ``phases``: list of ``Material`` or 6x6 stiffness; ``phase``: index into it, one per element.  Holes are simply not meshed;
    the cell volume is that of the enclosing box.  ``kind``: see the module text (2-D only)."""

    def __init__(self, mesh, phases, phase=None, kind="full", quad_order=None):
        nodes, el = (mesh.nodes, mesh.elements) if hasattr(mesh, "nodes") else mesh
        self.nodes, self.elements = np.asarray(nodes, float), np.asarray(el, int)
        self.dim = self.nodes.shape[1]
        if (self.dim, self.elements.shape[1]) not in _FORMS:
            raise ValueError("unsupported element: %d nodes in %d-D" % (self.elements.shape[1], self.dim))
        if kind not in ("full", "plane stress") or (self.dim == 3 and kind != "full"):
            raise ValueError("kind must be 'full' or, for a 2-D cell, 'plane stress'")
        if hasattr(phases, "nu") or getattr(phases, "ndim", 0) == 2:                # a single phase
            phases = [phases]
        self.phase = np.zeros(len(self.elements), int) if phase is None else np.asarray(phase, int)
        if self.phase.shape != (len(self.elements),) or self.phase.min() < 0 or self.phase.max() >= len(phases):
            raise ValueError("phase needs one index into phases per element")
        self.kind, C = kind, np.array([_stiffness(p) for p in phases])
        if kind == "plane stress":
            k = [0, 1, 3]
            S = np.linalg.inv(C)[:, k][:, :, k]
            C = np.linalg.inv(S)
        self.C, self.nc = C, 3 if kind == "plane stress" else 6              # strain components
        self.nu = 2 if kind == "plane stress" else 3                         # displacements per node
        lo, hi = self.nodes.min(axis=0), self.nodes.max(axis=0)
        self.lo, self.size, self.volume = lo, hi - lo, float(np.prod(hi - lo))
        self._tol = 1e-6 * float(self.size.max())
        self._operators(quad_order)

    def _operators(self, order):
        n = self.elements.shape[1]
        form, simplex = _FORMS[self.dim, n](), n in (3, 6, 10) or (n == 4 and self.dim == 3)
        if simplex:
            linear = n == self.dim + 1
            pts, w = (tri_quadrature if self.dim == 2 else tet_quadrature)(order or (1 if linear else 2))
            w = np.asarray(w) * (0.5 if self.dim == 2 else 1 / 6)
        else:
            pts, w = gauss_product(order or form.gauss_order, self.dim)
        dN = np.array([form.shape_and_derivs(p)[1] for p in pts])                # (q, dim, n)
        J = np.einsum("qkn,enj->eqkj", dN, self.nodes[self.elements])
        det = np.linalg.det(J)
        if (det <= 0).any():
            raise ValueError("element with zero or negative volume (check the node order)")
        G = np.linalg.solve(J, np.broadcast_to(dN, (len(det),) + dN.shape))
        ne, nq = det.shape
        self.w = det * np.asarray(w)
        B = np.zeros((ne, nq, self.nc, self.nu * n))
        pairs = _PAIRS if self.nc == 6 else ((0, 0), (1, 1), (0, 1))
        for r, (a, b) in enumerate(pairs):                                     # d/dz = 0 in a 2-D cell
            if a == b:
                if a < self.dim:
                    B[:, :, r, a::self.nu] = G[:, :, a]
            else:
                if b < self.dim:
                    B[:, :, r, a::self.nu] = G[:, :, b]
                if a < self.dim:
                    B[:, :, r, b::self.nu] = G[:, :, a]
        dofs = (self.nu * self.elements[:, :, None] + np.arange(self.nu)).reshape(ne, -1)
        nd = self.nu * len(self.nodes)
        rows = np.broadcast_to(np.arange(ne * nq * self.nc).reshape(ne, nq, self.nc, 1), B.shape)
        cols = np.broadcast_to(dofs[:, None, None, :], B.shape)
        self.B = sp.csr_matrix((B.ravel(), (rows.ravel(), cols.ravel())), shape=(ne * nq * self.nc, nd))
        self.B.eliminate_zeros()
        CW = self.C[self.phase][:, None] * self.w[:, :, None, None]              # (e, q, nc, nc)
        r = np.arange(ne * nq * self.nc).reshape(ne, nq, self.nc)
        self.D = sp.csr_matrix((CW.ravel(), (np.repeat(r, self.nc, axis=2).ravel(), np.tile(r, (1, 1, self.nc)).ravel())), shape=(r.size,) * 2)
        I = sp.csr_matrix(np.tile(np.eye(self.nc), (ne * nq, 1)))
        self.K, self.F = (self.B.T @ self.D @ self.B).tocsc(), (self.B.T @ self.D @ I).toarray()
        self.mean = (I.T @ self.D @ I).toarray() / self.volume                    # average over the box, holes count as zero
        self.average_strain = (self.B.T @ sp.csr_matrix(np.repeat(self.w.ravel(), self.nc)[:, None] * I.toarray())).toarray()

    @property
    def fractions(self):
        """Volume fraction of each phase in the box; the rest is holes."""
        return np.bincount(self.phase, self.w.sum(axis=1), len(self.C)) / self.volume

    def _masters(self):
        """For each node, the node it must move with (itself if it is independent)."""
        x = (self.nodes - self.lo) / self.size
        tol = self._tol / self.size.min()
        far = x > 1 - tol
        tree = cKDTree(x)
        dist, hit = tree.query(np.where(far, x - 1, x))
        if dist.max() > 10 * tol:
            raise ValueError("the nodes on opposite sides do not match: periodic conditions need the same nodes on both")
        return hit

    def _boundary(self):
        x = self.nodes - self.lo
        return np.flatnonzero(((x < self._tol) | (x > self.size - self._tol)).any(axis=1))

    def solve(self, bc="periodic"):
        """Effective stiffness (6x6, or 3x3 in plane stress).  Keeps the fluctuations ``self.W`` for :meth:`fields`."""
        nn, nu, nd = len(self.nodes), self.nu, self.K.shape[0]
        used = np.zeros(nn, bool)
        used[self.elements] = True
        if not used.all():
            raise ValueError("the mesh has nodes without elements")
        free = np.ones(nn, bool)
        if bc == "periodic":
            m = self._masters()
            free = m == np.arange(nn)
            pos = np.cumsum(free) - 1
            T = sp.csr_matrix((np.ones(nn), (np.arange(nn), pos[m])), shape=(nn, int(free.sum())))
            T = sp.kron(T, sp.identity(nu), format="csc")[:, nu:]                 # first node held: no rigid translation
        elif bc == "displacement":
            free[self._boundary()] = False
            T = sp.identity(nd, format="csc")[:, np.repeat(free, nu)]
        elif bc == "traction":
            if self.w.sum() < (1 - 1e-6) * self.volume:
                raise ValueError("uniform traction needs a cell without holes")
            T = sp.identity(nd, format="csc")[:, self._not_rigid()]
        else:
            raise ValueError("bc must be 'periodic', 'displacement' or 'traction'")
        if T.shape[1] == 0:                                                     # no free node
            self.W = np.zeros((nd, self.nc))
        else:
            K = (T.T @ self.K @ T).tocsc()
            lu = splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
            q = lu.solve(-(T.T @ self.F))
            if bc == "traction":                                               # multipliers keep the average strain of w at zero
                A = T.T @ self.average_strain
                A = A[:, np.abs(A).max(axis=0) > 0]
                Z = lu.solve(A)
                q = q - Z @ np.linalg.solve(A.T @ Z, A.T @ q)
            self.W = T @ q
        C = self.mean + self.W.T @ self.F / self.volume
        self.bc, self.C_eff = bc, 0.5 * (C + C.T)
        return self.C_eff

    def _not_rigid(self):
        """Degrees of freedom left after removing the rigid motions (with uniform traction the sides are free)."""
        keep = np.ones(self.K.shape[0], bool)
        x = self.nodes
        o = int(np.argmin(np.abs(x - self.lo).sum(axis=1)))
        a = int(np.argmin(np.abs(x - self.lo - self.size * np.eye(self.dim)[0]).sum(axis=1)))       # far along x
        nu = self.nu
        keep[nu * o:nu * o + nu] = False
        keep[nu * a + 1] = False                                               # rotation about z
        if self.dim == 3:
            b = int(np.argmin(np.abs(x - self.lo - self.size * np.eye(3)[1]).sum(axis=1)))
            keep[[nu * a + 2, nu * b + 2]] = False
        return np.flatnonzero(keep)

    def fields(self, strain=None, stress=None):
        """Local fields for a macroscopic ``strain`` or ``stress`` after :meth:`solve`.

        Returns a dict: ``u`` (nodes, displacement including the uniform part), ``strain`` and ``stress`` (element averages)
        and ``macro_strain``."""
        if (strain is None) == (stress is None):
            raise ValueError("give either strain or stress")
        E = np.asarray(strain, float) if stress is None else np.linalg.solve(self.C_eff, np.asarray(stress, float))
        w, (ne, nq) = self.W @ E, self.w.shape
        e = (self.B @ w).reshape(ne, nq, self.nc) + E
        e = np.einsum("eq,eqi->ei", self.w, e) / self.w.sum(axis=1)[:, None]
        T = np.zeros((3, 3))
        for v, (a, b) in zip(E, _PAIRS if self.nc == 6 else ((0, 0), (1, 1), (0, 1))):
            T[a, b] = T[b, a] = v if a == b else 0.5 * v
        if self.dim == 2:                                                      # a z-independent field: u_z carries the whole shear
            T[2, :2], T[:2, 2] = 2 * T[2, :2], 0.0
        u = w.reshape(-1, self.nu) + (self.nodes - self.lo) @ T[:self.nu, :self.dim].T
        return {"u": u, "strain": e, "stress": np.einsum("eij,ej->ei", self.C[self.phase], e), "macro_strain": E}


# ---------------------------------------------------------------------------------------------- fibre meshes
def _random_centres(n, fraction, radius, min_gap, seed):
    """Periodic random placement of ``n`` discs of ``radius`` at area ``fraction`` in a square box: ``(box, centres)``."""
    L = np.sqrt(n * np.pi * radius ** 2 / fraction)
    rng = np.random.default_rng(seed)
    nx = int(np.ceil(np.sqrt(n)))
    ny = int(np.ceil(n / nx))
    pts = np.array([[(i + 0.5) / nx, (j + 0.5) / ny] for j in range(ny) for i in range(nx)])[:n] * L
    pts = (pts + rng.uniform(-0.15, 0.15, pts.shape) * radius) % L
    dmin = 2 * radius + min_gap

    def separate(pts, sweeps, shake):
        """Push overlapping discs apart; ``shake`` now and then frees a locked arrangement."""
        for it in range(sweeps):
            if shake and it % 200 == 199:
                pts = (pts + rng.uniform(-0.1, 0.1, pts.shape) * radius) % L
            diff = pts[:, None, :] - pts[None, :, :]
            diff -= L * np.round(diff / L)
            dist = np.linalg.norm(diff, axis=2) + np.eye(n) * 2 * L
            i, j = np.where(dist < dmin * (1 - 1e-9))
            if not len(i):
                return pts, True
            u = diff[i, j] / np.maximum(dist[i, j], 1e-12)[:, None]
            np.add.at(pts, i, 0.55 * (dmin - dist[i, j])[:, None] * u)
            pts %= L
        return pts, False

    def walk(pts, sweeps=400, step=0.4 * radius):
        """Monte Carlo random walk without overlap: realistic close pairs."""
        for _ in range(sweeps):
            for k in range(n):
                cand = (pts[k] + rng.uniform(-step, step, 2)) % L
                if any(abs(min(c, L - c) - radius) < 0.04 * radius for c in cand):
                    continue
                diff = pts - cand
                diff -= L * np.round(diff / L)
                diff[k] = L
                if np.linalg.norm(diff, axis=1).min() >= dmin:
                    pts[k] = cand
        return pts
    pts = walk(separate(pts, 200, False)[0])
    if not separate(pts.copy(), 1, False)[1]:
        pts, ok = separate(pts, 20000, True)
        if not ok:
            raise RuntimeError("could not place the fibres without overlap; use a smaller fraction or min_gap, or another seed")
        pts = walk(pts)

    return np.full(2, L), _off_the_sides(pts, L, radius, rng)


def _off_the_sides(pts, L, radius, rng):
    """A fibre that just grazes a side gives slivers that differ on opposite sides: shift the periodic pattern as a whole, which
    leaves the material unchanged."""
    def clearance(shift):
        """Smallest distance between a fibre outline and a side or a corner of the cell."""
        q = (pts + shift) % L
        d = np.minimum(q, L - q)
        return min(np.abs(d - radius).min(), np.abs(np.hypot(*d.T) - radius).min())
    if clearance(np.zeros(2)) < 0.1 * radius:
        shifts = rng.uniform(0, L, (2000, 2))
        pts = (pts + shifts[int(np.argmax([clearance(v) for v in shifts]))]) % L
    return pts


def _given_centres(centres, fraction, radius):
    """``(box, centres)`` for fibre centres given as fractions of the side of a square cell."""
    c = np.array(centres, float)
    if c.ndim != 2 or c.shape[1] != 2 or len(c) < 1 or not np.isfinite(c).all():
        raise ValueError("centres needs one (x, y) row per fibre, as fractions of the side of the cell")
    L = np.sqrt(len(c) * np.pi * radius ** 2 / fraction)
    pts = (c % 1.0) * L
    if len(c) > 1:
        diff = pts[:, None, :] - pts[None, :, :]
        diff -= L * np.round(diff / L)
        dist = np.linalg.norm(diff, axis=2) + np.eye(len(c)) * 2 * L
        if dist.min() <= 2.02 * radius:
            raise ValueError("fibres overlap or touch: the closest centres are %.3f diameters apart at this fraction" % (dist.min() / (2 * radius)))
    return np.full(2, L), _off_the_sides(pts, L, radius, np.random.default_rng(0))


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _random_outlines(base, centres, L, radius, fraction, h):
    """Polygons for randomly placed fibres: ``(points inside or on the cell, polygons of all images)``.

    The corners include the points where the outline crosses a side of the cell, and are evenly spaced in between, so there are no
    very short edges.  All images of a fibre have the same corners: opposite sides match."""
    step = np.pi / 2 / max(8, int(np.ceil(np.pi * radius / (2 * h))))

    def corners(c, r):
        cuts = [0.0]
        for axis in (0, 1):
            for k in range(-1, 3):
                x = (k * L - c[axis]) / r
                if abs(x) < 1:
                    cuts += [np.arccos(x), -np.arccos(x)] if axis == 0 else [np.arcsin(x), np.pi - np.arcsin(x)]
        cuts = np.sort(np.mod(cuts[1:] or cuts, 2 * np.pi))
        ends = np.r_[cuts[1:], cuts[0] + 2 * np.pi]
        t = np.concatenate([np.linspace(a, b, max(1, int(np.ceil((b - a) / step - 1e-9))) + 1)[:-1] for a, b in zip(cuts, ends)])
        return c + r * np.c_[np.cos(t), np.sin(t)]
    r = radius
    for _ in range(30):                                                         # the polygons together get the requested area
        have = sum(_cross(v, np.roll(v, -1, axis=0)).sum() / 2 for v in (corners(c, r) for c in base)) / L ** 2
        r *= np.sqrt(fraction / have)
        if abs(have / fraction - 1) < 1e-13:
            break
    outlines = [corners(c, r) for c in centres]
    eps = 1e-9 * L
    ring = np.vstack([v[((v > -eps) & (v < L + eps)).all(axis=1)] for v in outlines])
    ring[np.abs(ring) < eps] = 0.0
    ring[np.abs(ring - L) < eps] = L
    return ring, outlines


def _smooth(p, fixed, triangles, found, h, sweeps=40):
    """Move the points inside fibres and matrix to the middle of their triangles (the first ``fixed`` points stay), and take out those
    that keep causing sharp corners.  Returns the points and triangles with the largest smallest angle."""
    best, score = (p, found), -1.0
    for it in range(sweeps):
        now = triangles(p)
        if now is None:
            break
        tri, A, _ = now
        angle = min_angles(p, tri)
        if angle.min() > score:
            best, score = (p, now), angle.min()
        if it % 10 == 9:                                                       # a point too many: remove the worst one of each bad triangle
            bad = tri[angle < 25]
            bad = np.unique(bad.max(axis=1)[bad.max(axis=1) >= fixed])
            if len(bad):
                p = np.delete(p, bad[:max(1, len(bad) // 2)], axis=0)
                continue
        w, x = np.zeros(len(p)), np.zeros_like(p)
        c = p[tri].mean(axis=1)
        for k in range(3):
            np.add.at(w, tri[:, k], A)
            np.add.at(x, tri[:, k], A[:, None] * c)
        q = p.copy()
        q[fixed:] = x[fixed:] / w[fixed:, None]
        p = q
    return best


def fibre_cell_mesh(fraction, packing="square", h=None, radius=1.0, hole=False, quadratic=True,
                    n_fibres=12, seed=0, min_gap=None, centres=None):
    """Cross-section of a unidirectional composite: ``(mesh, phase)`` with phase 0 = matrix, 1 = fibre (along z).

    ``packing``: ``"square"`` (one fibre per cell), ``"hexagonal"`` (rectangular cell with two fibres), or ``"random"``
    (square periodic cell with ``n_fibres`` randomly placed fibres, ``seed`` and ``min_gap``).
    ``centres``: instead of random places, one ``(x, y)`` row per fibre as fractions of the side of a square cell (``packing="random"``).  ``h``: element size
    (default ``radius / 8``, reduced to the gap between the fibres for regular packings).  ``hole=True`` leaves the fibre out.
    Straight-sided triangles whose fibre polygon has the requested area; Tri6 by default.  Random cells are smoothed: the points between
    the outlines move until the triangles are well shaped; ``mesh.check_angles()`` shows the result."""
    top = {"square": np.pi / 4, "hexagonal": np.pi / (2 * np.sqrt(3)), "random": 0.72}
    if packing not in top:
        raise ValueError("packing must be 'square', 'hexagonal' or 'random'")
    if not 0 < fraction < 0.95 * top[packing]:
        raise ValueError("fraction must be between 0 and %.3f for %s packing" % (0.95 * top[packing], packing))
    h = radius / 8 if h is None else float(h)
    if centres is not None and packing != "random":
        raise ValueError('centres needs packing="random"')
    area = np.pi * radius ** 2 / fraction
    if packing == "square":
        L = np.full(2, np.sqrt(area))
        centres = np.array([[0.5, 0.5]]) * L
        h = min(h, L[0] - 2 * radius)                                          # finer where the fibres almost touch
    elif packing == "hexagonal":
        a = np.sqrt(2 * area / np.sqrt(3))
        L = np.array([a, np.sqrt(3) * a])
        centres = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]]) * L
        h = min(h, a - 2 * radius)
    else:
        gap = 0.12 * radius if min_gap is None else float(min_gap)
        if centres is None:
            L, base = _random_centres(int(n_fibres), fraction, radius, gap, seed)
        else:
            L, base = _given_centres(centres, fraction, radius)
        imgs = [base + np.array([i * L[0], j * L[1]]) for i in (-1, 0, 1) for j in (-1, 0, 1)]
        all_c = np.vstack(imgs)
        keep_c = ((all_c > -1.1 * radius - 1e-6 * L) & (all_c < L + 1.1 * radius + 1e-6 * L)).all(axis=1)
        centres = all_c[keep_c]                                              # with the images near the sides
    eps = 1e-9 * L.max()
    if packing == "random":
        ring, outlines = _random_outlines(base, centres, L[0], radius, fraction, h)
    else:
        m = 4 * max(3, int(np.ceil(np.pi * radius / (2 * h))))
        R = radius * np.sqrt(2 * np.pi / (m * np.sin(2 * np.pi / m)))              # polygon area = pi radius^2
        t = 2 * np.pi * np.arange(m) / m
        outlines = [c + R * np.c_[np.cos(t), np.sin(t)] for c in centres]
        ring = np.vstack([v[((v > -eps) & (v < L + eps)).all(axis=1)] for v in outlines])

    def side(length, cuts):                                                    # even spacing between fixed points
        c = np.unique(np.round(np.r_[0.0, cuts, length], 12))
        return np.unique(np.concatenate([np.linspace(p, q, max(1, int(np.ceil((q - p) / h))) + 1) for p, q in zip(c[:-1], c[1:])]))
    on_y = (np.abs(ring[:, 1]) < eps) | (np.abs(ring[:, 1] - L[1]) < eps)
    on_x = (np.abs(ring[:, 0]) < eps) | (np.abs(ring[:, 0] - L[0]) < eps)
    sx = side(L[0], ring[on_y, 0])
    sy = side(L[1], ring[on_x, 1])
    edge = np.vstack([np.c_[sx, 0 * sx], np.c_[sx, 0 * sx + L[1]], np.c_[0 * sy, sy], np.c_[0 * sy + L[0], sy]])
    dy = h * np.sqrt(3) / 2
    ny = max(1, int(round(L[1] / dy)))
    xs = h * np.arange(-1, int(L[0] / h) + 2)
    grid = np.vstack([np.c_[xs + 0.5 * h * (j % 2), np.full(len(xs), j * L[1] / ny)] for j in range(ny + 1)])
    r = radius if packing == "random" else R
    d = np.abs(np.linalg.norm(grid[:, None] - centres[None], axis=2) - r).min(axis=1)
    inside = ((grid > 0.45 * h) & (grid < L - 0.45 * h)).all(axis=1) & (d > 0.55 * h)
    p = np.vstack([ring, edge, grid[inside]])
    first = np.sort(np.unique(np.round(p / (1e-7 * L.max())).astype(np.int64), axis=0, return_index=True)[1])
    p, fixed = p[first], int((first < len(ring) + len(edge)).sum())                  # the points of outlines and sides come first

    def triangles(p):
        """Triangles, their areas and which of them are fibre; None if they do not follow the outlines."""
        tri = Delaunay(p).simplices
        A = _cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]) / 2
        tri[A < 0] = tri[A < 0][:, ::-1]
        ok = np.abs(A) > 1e-6 * h * h
        tri, A = tri[ok], np.abs(A[ok])
        c = p[tri].mean(axis=1)
        fibre = np.zeros(len(tri), bool)
        for v in outlines:                                                      # inside a convex polygon
            i = np.flatnonzero(((c > v.min(axis=0)) & (c < v.max(axis=0))).all(axis=1) & ~fibre)
            fibre[i] = (_cross((np.roll(v, -1, axis=0) - v)[None], c[i][:, None] - v[None]) > 0).all(axis=1)
        good = abs(A[fibre].sum() / L.prod() - fraction) <= 1e-6 and abs(A.sum() - L.prod()) <= 1e-6 * L.prod()
        return (tri, A, fibre) if good else None
    found = triangles(p)
    if packing == "random":
        p, found = _smooth(p, fixed, triangles, found, h)
    if found is None:
        raise RuntimeError("the triangles do not follow the fibre outline; try a smaller h")
    tri, A, fibre = found
    phase = fibre.astype(int)
    if hole:
        tri, phase = tri[~fibre], phase[~fibre]
    keep = np.unique(tri)
    new = np.full(len(p), -1)
    new[keep] = np.arange(len(keep))
    p, tri = p[keep], new[tri]
    if quadratic:
        pairs = np.sort(np.stack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=1).reshape(-1, 2), axis=1)
        e, back = np.unique(pairs, axis=0, return_inverse=True)
        tri = np.c_[tri, len(p) + back.reshape(-1, 3)]
        p = np.vstack([p, p[e].mean(axis=1)])
    return Mesh(p, tri, dim=2), phase
