# Copyright (c) 2026 Abhijeet <abhijeetshandilya19@gmail.com>
# SPDX-License-Identifier: MIT
"""Quad4Marguerre: a 4-node Marguerre-von Karman shallow-shell element.

Kinematics (shallow shell over the x-y plane, initial rise w0(x, y) carried as the z coordinate of each mesh node):
    membrane strain  e_xx = u,x + w0,x w,x + w,x^2 / 2
                     e_yy = v,y + w0,y w,y + w,y^2 / 2
                     g_xy = u,y + v,x + w0,x w,y + w0,y w,x + w,x w,y
    bending/shear    Reissner-Mindlin plate, linear (curvatures of the section rotations betax, betay; shear w,x - betax, w,y - betay)
DOFs per node: ux, uy, w, betax, betay. Bending and membrane terms use
2x2 Gauss integration. MITC4 transverse shear strains are tied at the edge
midpoints and integrated with the same 2x2 rule (Bathe and Dvorkin, 1985,
doi:10.1002/nme.1620210213).
Membrane: 2x2 Gauss, analytic internal force and tangent (material + geometric part). The strain energy is a polynomial of
degree 4 in the nodal values, so the internal force is exactly cubic. Areas and gradients use the projected (x, y) geometry, as the
shallow-shell theory assumes. Validity: shallow reference (|grad w0| << 1) and moderate rotations.

Material argument (`mat` / `D`): a tuple (A, Db, Ds) with A = h * D_plane_stress (membrane stiffness per unit area) and
(Db, Ds) = D_mindlin_plate(material, h).
Mass argument (`rho_matrix`): 5x5, normally diag(rho h, rho h, rho h, rho h^3/12, rho h^3/12).
"""

import numpy as np

from .base import Element, gauss_product


U, V, W, BX, BY = range(5)
GP2 = gauss_product(2, 2)


def _shape(xi, eta):
    N = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
    dN = 0.25 * np.array([[-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)],
                          [-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)]])
    return N, dN


def _global_derivs(dN_nat, xy):
    J = dN_nat @ xy                      # 2x2
    return np.linalg.solve(J, dN_nat), np.linalg.det(J)


class Quad4Marguerre(Element):
    """Four-node shallow shell with nonlinear membrane strain and MITC4 shear."""

    n_nodes, dofs_per_node, dim, gauss_order = 4, 5, 2, 2
    translational_dof_mask = [True, True, True, False, False]
    dof_names = ("ux", "uy", "w", "betax", "betay")
    dof_aliases = {"uz": "w"}

    def __init__(self):
        self._bending_cache = {}

    def shape_and_derivs(self, natural_coords):
        return _shape(*natural_coords)

    @staticmethod
    def idx(component):
        return np.array([5 * a + component for a in range(4)])

    # ---------------------------------------------------------------- pieces
    def _membrane_points(self, elem_coords):
        xy, w0 = np.asarray(elem_coords)[:, :2], (np.asarray(elem_coords)[:, 2] if np.shape(elem_coords)[1] > 2 else np.zeros(4))
        out = []
        for p, wgt in zip(*GP2):
            _, dN_nat = _shape(*p)
            dN, detJ = _global_derivs(dN_nat, xy)
            out.append((dN, detJ * wgt, dN @ w0))
        return out

    def _bending_block(self, elem_coords, Db, Ds):
        """Linear bending + transverse shear stiffness on the plate DOFs (w, betax, betay per node, 12 x 12)."""
        xy = np.asarray(elem_coords)[:, :2]
        plate_dofs = np.array([5 * a + c for a in range(4) for c in (W, BX, BY)])
        key = (tuple(xy.ravel()), tuple(np.ravel(Db)), tuple(np.ravel(Ds)))
        cache = self._bending_cache
        if key in cache:
            return cache[key], plate_dofs
        kp = np.zeros((12, 12))
        for p, wgt in zip(*GP2):
            N, dN_nat = _shape(*p)
            dN, detJ = _global_derivs(dN_nat, xy)
            Bb = np.zeros((3, 12))
            for a in range(4):
                Bb[0, 3 * a + 1] = dN[0, a]
                Bb[1, 3 * a + 2] = dN[1, a]
                Bb[2, 3 * a + 1] = dN[1, a]
                Bb[2, 3 * a + 2] = dN[0, a]
            Bs = self._mitc4_shear(p, xy)
            kp += (Bb.T @ Db @ Bb + Bs.T @ Ds @ Bs) * detJ * wgt
        if len(cache) >= 4096:
            cache.pop(next(iter(cache)))
        cache[key] = kp
        return kp, plate_dofs

    @staticmethod
    def _covariant_row(xi, eta, xy, direction):
        """Row of the covariant shear strain w,r - beta . x,r (r = xi if direction 0 else eta) at (xi, eta), on (w, bx, by) x 4."""
        N, dN_nat = _shape(xi, eta)
        dx = dN_nat[direction] @ xy                       # (x,r, y,r)
        row = np.zeros(12)
        for a in range(4):
            row[3 * a] = dN_nat[direction, a]
            row[3 * a + 1] = -N[a] * dx[0]
            row[3 * a + 2] = -N[a] * dx[1]
        return row

    def _mitc4_shear(self, p, xy):
        """Cartesian transverse shear strain operator (2 x 12) at Gauss point p from MITC4 tied covariant strains."""
        xi, eta = p
        g_xi = 0.5 * (1 - eta) * self._covariant_row(0.0, -1.0, xy, 0) + 0.5 * (1 + eta) * self._covariant_row(0.0, 1.0, xy, 0)
        g_eta = 0.5 * (1 - xi) * self._covariant_row(-1.0, 0.0, xy, 1) + 0.5 * (1 + xi) * self._covariant_row(1.0, 0.0, xy, 1)
        _, dN_nat = _shape(xi, eta)
        J = dN_nat @ xy
        return np.linalg.solve(J, np.vstack([g_xi, g_eta]))

    # ---------------------------------------------------------------- linear stiffness (u = 0)
    def stiffness(self, elem_coords, D, thickness=1.0, **kwargs):
        return self.tangent_stiffness(elem_coords, np.zeros(20), D, thickness)

    # ---------------------------------------------------------------- energy, force, tangent
    def strain_energy(self, elem_coords, u_elem, D, thickness=1.0):
        A, Db, Ds = D
        u_elem = np.asarray(u_elem)
        e = 0.0
        for dN, dA, g0 in self._membrane_points(elem_coords):
            eps = self._strain(dN, g0, u_elem)
            e += 0.5 * eps @ A @ eps * dA
        kp, pd = self._bending_block(elem_coords, Db, Ds)
        return e + 0.5 * u_elem[pd] @ kp @ u_elem[pd]

    def _strain(self, dN, g0, u_elem):
        uu, vv, ww = u_elem[self.idx(U)], u_elem[self.idx(V)], u_elem[self.idx(W)]
        g = dN @ ww
        return np.array([dN[0] @ uu + g0[0] * g[0] + 0.5 * g[0]**2,
                         dN[1] @ vv + g0[1] * g[1] + 0.5 * g[1]**2,
                         dN[1] @ uu + dN[0] @ vv + g0[0] * g[1] + g0[1] * g[0] + g[0] * g[1]])

    def _B(self, dN, g0, u_elem):
        """d(strain)/d(u_elem), 3 x 20."""
        G = g0 + dN @ u_elem[self.idx(W)]
        B = np.zeros((3, 20))
        iu, iv, iw = self.idx(U), self.idx(V), self.idx(W)
        B[0, iu] = dN[0]
        B[1, iv] = dN[1]
        B[2, iu] = dN[1]
        B[2, iv] = dN[0]
        B[0, iw] = G[0] * dN[0]
        B[1, iw] = G[1] * dN[1]
        B[2, iw] = G[0] * dN[1] + G[1] * dN[0]
        return B

    def internal_force(self, elem_coords, u_elem, D, thickness=1.0, **kwargs):
        A, Db, Ds = D
        u_elem = np.asarray(u_elem, float)
        f = np.zeros(20)
        for dN, dA, g0 in self._membrane_points(elem_coords):
            n = A @ self._strain(dN, g0, u_elem)
            f += self._B(dN, g0, u_elem).T @ n * dA
        kp, pd = self._bending_block(elem_coords, Db, Ds)
        f[pd] += kp @ u_elem[pd]
        return f

    def tangent_stiffness(self, elem_coords, u_elem, D, thickness=1.0, **kwargs):
        A, Db, Ds = D
        u_elem = np.asarray(u_elem, float)
        k = np.zeros((20, 20))
        iw = self.idx(W)
        for dN, dA, g0 in self._membrane_points(elem_coords):
            B = self._B(dN, g0, u_elem)
            n = A @ self._strain(dN, g0, u_elem)
            k += B.T @ A @ B * dA
            S = np.array([[n[0], n[2]], [n[2], n[1]]])
            k[np.ix_(iw, iw)] += dN.T @ S @ dN * dA
        kp, pd = self._bending_block(elem_coords, Db, Ds)
        k[np.ix_(pd, pd)] += kp
        return k

    # ---------------------------------------------------------------- surface strain (post-processing)
    def surface_strain_points(self, elem_coords, u_elem, h):
        """At the 2x2 Gauss points: (area weight, top-surface strain (3,), bottom-surface strain (3,), (x, y)).
        Strain vector (e_xx, e_yy, g_xy); surface z = +h/2 (top, +w side) and -h/2: e(z) = e_membrane - z kappa,
        kappa = (betax,x, betay,y, betax,y + betay,x) (u(z) = u - z betax under the Mindlin convention shear = w,x - betax)."""
        xy = np.asarray(elem_coords)[:, :2]
        w0 = np.asarray(elem_coords)[:, 2] if np.shape(elem_coords)[1] > 2 else np.zeros(4)
        u_elem = np.asarray(u_elem, float)
        bx, by = u_elem[self.idx(BX)], u_elem[self.idx(BY)]
        out = []
        for p, wgt in zip(*GP2):
            N, dN_nat = _shape(*p)
            dN, detJ = _global_derivs(dN_nat, xy)
            em = self._strain(dN, dN @ w0, u_elem)
            kap = np.array([dN[0] @ bx, dN[1] @ by, dN[1] @ bx + dN[0] @ by])
            out.append((detJ * wgt, em - 0.5 * h * kap, em + 0.5 * h * kap, N @ xy))
        return out

    # ---------------------------------------------------------------- batched kernels (batched_kernels.py protocol)
    # Same formulas as internal_force / tangent_stiffness, evaluated for all elements of a block at once; the per-element
    # methods stay the reference. The `geometry` argument FESystem passes is not used: the projected (x, y) gradients, the
    # rise gradient g0 and the linear bending/shear block are computed from the 3-D node coordinates and cached per block.
    supports_batch = True
    batch_uses_geometry = False      # FESystem passes only the DOF map (see FESystem._batch_geometry_for)
    _PLATE_DOFS = np.array([5 * a + c for a in range(4) for c in (W, BX, BY)])

    def _batch_geometry(self, coords, Db, Ds):
        coords = np.asarray(coords, float)
        key = (coords.shape, hash(coords.tobytes()), np.asarray(Db).tobytes(), np.asarray(Ds).tobytes())
        cache = self.__dict__.setdefault("_batch_cache", {})
        if key in cache:
            return cache[key]
        xy = coords[:, :, :2]
        w0 = coords[:, :, 2] if coords.shape[2] > 2 else np.zeros(coords.shape[:2])
        dNs, dAs = [], []
        for p, wgt in zip(*GP2):
            _, dN_nat = _shape(*p)
            J = np.einsum("ia,eaj->eij", dN_nat, xy)
            dNs.append(np.linalg.solve(J, np.broadcast_to(dN_nat, (len(xy), 2, 4))))
            dAs.append(np.linalg.det(J) * wgt)
        dN, dA = np.stack(dNs, 1), np.stack(dAs, 1)                       # (E, G, 2, 4), (E, G)
        g0 = np.einsum("egia,ea->egi", dN, w0)
        kp = np.stack([self._bending_block(c, Db, Ds)[0] for c in coords])  # (E, 12, 12)
        if len(cache) > 8:
            cache.clear()
        cache[key] = (dN, dA, g0, kp)
        return cache[key]

    def _batch_membrane(self, coords, u, D):
        A, Db, Ds = D
        dN, dA, g0, kp = self._batch_geometry(coords, Db, Ds)
        n, B = self._membrane_response(dN, g0, u, A)
        return dN, dA, kp, n, B

    @staticmethod
    def _membrane_response(dN, g0, u, A):
        u = np.asarray(u, float)
        gu = np.einsum("egia,ea->egi", dN, u[:, U::5])
        gv = np.einsum("egia,ea->egi", dN, u[:, V::5])
        gw = np.einsum("egia,ea->egi", dN, u[:, W::5])
        G = g0 + gw
        eps = np.stack([gu[..., 0] + g0[..., 0] * gw[..., 0] + 0.5 * gw[..., 0] ** 2,
                        gv[..., 1] + g0[..., 1] * gw[..., 1] + 0.5 * gw[..., 1] ** 2,
                        gu[..., 1] + gv[..., 0] + g0[..., 0] * gw[..., 1] + g0[..., 1] * gw[..., 0] + gw[..., 0] * gw[..., 1]],
                       -1)
        n = eps @ np.asarray(A).T                                          # (E, G, 3)
        E_, G_ = dN.shape[:2]
        B = np.zeros((E_, G_, 3, 20))
        B[:, :, 0, U::5] = dN[:, :, 0]
        B[:, :, 1, V::5] = dN[:, :, 1]
        B[:, :, 2, U::5] = dN[:, :, 1]
        B[:, :, 2, V::5] = dN[:, :, 0]
        B[:, :, 0, W::5] = G[..., 0, None] * dN[:, :, 0]
        B[:, :, 1, W::5] = G[..., 1, None] * dN[:, :, 1]
        B[:, :, 2, W::5] = G[..., 0, None] * dN[:, :, 1] + G[..., 1, None] * dN[:, :, 0]
        return n, B

    def cubature_data(self, coords, mat):
        """Return (area weights, linear blocks, force callback, tangent callback).

        Points are numbered 4*element + local Gauss index. Each callback
        takes (point_ids, local_states) with one 20-DOF row per requested
        point and returns membrane densities without area weights. The
        (E,20,20) bending/shear blocks are integrated separately and exactly.
        """
        A, Db, Ds = mat
        dN, dA, g0, kp = self._batch_geometry(coords, Db, Ds)
        if np.any(dA <= 0):
            raise ValueError("cubature requires positive projected areas")
        gradients = dN.reshape(-1, 1, 2, 4)
        rise = g0.reshape(-1, 1, 2)
        linear = np.zeros((len(coords), 20, 20))
        pd = self._PLATE_DOFS
        linear[:, pd[:, None], pd] = kp

        def response(ids, u):
            grad = gradients[ids]
            n, B = self._membrane_response(grad, rise[ids], u, A)
            return grad[:, 0], n[:, 0], B[:, 0]

        def forces(ids, u):
            _, n, B = response(ids, u)
            return np.einsum("pij,pi->pj", B, n)

        def tangents(ids, u):
            grad, n, B = response(ids, u)
            K = B.transpose(0, 2, 1) @ A @ B
            stress = n[:, [[0, 2], [2, 1]]]
            K[:, W::5, W::5] += grad.transpose(0, 2, 1) @ stress @ grad
            return K

        return dA.flatten(), linear, forces, tangents

    def internal_force_batch(self, coords, u, mat, thickness=1.0, geometry=None, **kwargs):
        """(E, 20) internal forces of a block of elements; coords (E, 4, 3), u (E, 20)."""
        dN, dA, kp, n, B = self._batch_membrane(coords, u, mat)
        f = np.einsum("egkj,egk,eg->ej", B, n, dA)
        f[:, self._PLATE_DOFS] += np.einsum("eij,ej->ei", kp, np.asarray(u, float)[:, self._PLATE_DOFS])
        return f

    def tangent_stiffness_batch(self, coords, u, mat, thickness=1.0, geometry=None, **kwargs):
        """(E, 20, 20) tangent stiffnesses (material + geometric membrane part + linear bending/shear)."""
        A = np.asarray(mat[0])
        dN, dA, kp, n, B = self._batch_membrane(coords, u, mat)
        BA = np.einsum("egki,kl->egli", B, A) * dA[..., None, None]
        k = np.einsum("egli,eglj->eij", BA, B)
        S = np.stack([np.stack([n[..., 0], n[..., 2]], -1), np.stack([n[..., 2], n[..., 1]], -1)], -2)
        k[:, W::5, W::5] += np.einsum("egia,egij,egjb,eg->eab", dN, S, dN, dA)
        k[:, self._PLATE_DOFS[:, None], self._PLATE_DOFS[None, :]] += kp
        return k

    # ---------------------------------------------------------------- mass (projected area)
    def mass(self, elem_coords, rho_matrix, thickness=1.0):
        xy = np.asarray(elem_coords)[:, :2]
        me = np.zeros((20, 20))
        for p, wgt in zip(*GP2):
            N, dN_nat = _shape(*p)
            _, detJ = _global_derivs(dN_nat, xy)
            Nm = np.zeros((5, 20))
            for a in range(4):
                Nm[:, 5 * a:5 * a + 5] = N[a] * np.eye(5)
            me += Nm.T @ rho_matrix @ Nm * detJ * wgt
        return me
